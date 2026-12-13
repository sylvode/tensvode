//! In-process Prefill-to-Decode state handoff protocol (`Audit Section 4.8` / `T14`).
//!
//! Enforces:
//! 1. Target-side pre-reservation of KV pages checked against `(model_version, shard_layout, domain)`.
//! 2. Source-side freeze & integrity digest covering KV pages, recurrent checkpoint, sliding-window
//!    cursor, short-conv history, RNG sampling state, and frontier position.
//! 3. Atomic installation with single-commit first-token idempotency (duplicate receipts never
//!    double-commit or double-emit the first token).
//! 4. Deterministic fault handling: truncated/corrupted payloads reject cleanly and trigger
//!    fallback recomputation; timed-out transfers quarantine source pages until terminal abort is
//!    confirmed, preventing premature page reuse.

use std::collections::{HashMap, HashSet};

use tensvode_core_error::{CoreError, CoreResult};
use tensvode_core_types::{IsolationDomainId, RequestId, TokenId};
use tensvode_loader_manifest::sha2::sha256;

/// Target/source model layout fingerprint that must match before state installation.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct PdLayoutSignature {
    pub model_version_tag: String,
    pub shard_layout_hash: u64,
    pub state_format_version: u32,
}

/// Complete frozen state envelope handed from Prefill node to Decode node.
#[derive(Clone, Debug, PartialEq)]
pub struct PdHandoffEnvelope {
    pub transfer_id: u64,
    pub request_id: RequestId,
    pub domain: IsolationDomainId,
    pub layout: PdLayoutSignature,
    pub prompt_digest: [u8; 32],
    pub frontier_pos: usize,
    pub first_token: TokenId,
    pub kv_pages: Vec<Vec<u8>>,
    pub recurrent_state: Vec<f32>,
    pub swa_pos: usize,
    pub conv_state: Vec<f32>,
    pub rng_state: u64,
    pub envelope_digest: [u8; 32],
}

impl PdHandoffEnvelope {
    /// Computes the canonical SHA-256 commitment over every field of the handoff envelope.
    #[must_use]
    pub fn compute_digest(&self) -> [u8; 32] {
        let mut buf = Vec::new();
        buf.extend_from_slice(&self.transfer_id.to_le_bytes());
        buf.extend_from_slice(&self.request_id.0.to_le_bytes());
        buf.extend_from_slice(&self.domain.raw().to_le_bytes());
        buf.extend_from_slice(self.layout.model_version_tag.as_bytes());
        buf.extend_from_slice(&self.layout.shard_layout_hash.to_le_bytes());
        buf.extend_from_slice(&self.layout.state_format_version.to_le_bytes());
        buf.extend_from_slice(&self.prompt_digest);
        buf.extend_from_slice(&(self.frontier_pos as u64).to_le_bytes());
        buf.extend_from_slice(&self.first_token.0.to_le_bytes());
        buf.extend_from_slice(&(self.kv_pages.len() as u64).to_le_bytes());
        for page in &self.kv_pages {
            buf.extend_from_slice(&(page.len() as u64).to_le_bytes());
            buf.extend_from_slice(page);
        }
        buf.extend_from_slice(&(self.recurrent_state.len() as u64).to_le_bytes());
        for &v in &self.recurrent_state {
            buf.extend_from_slice(&v.to_le_bytes());
        }
        buf.extend_from_slice(&(self.swa_pos as u64).to_le_bytes());
        buf.extend_from_slice(&(self.conv_state.len() as u64).to_le_bytes());
        for &v in &self.conv_state {
            buf.extend_from_slice(&v.to_le_bytes());
        }
        buf.extend_from_slice(&self.rng_state.to_le_bytes());
        sha256(&buf)
    }

    /// Seals `envelope_digest` after source-side device writes complete and state is frozen.
    pub fn seal(&mut self) {
        self.envelope_digest = self.compute_digest();
    }

    /// Verifies digest integrity and finiteness of all floating-point state slices.
    #[must_use]
    pub fn verify_integrity(&self) -> bool {
        self.envelope_digest == self.compute_digest()
            && self.recurrent_state.iter().all(|v| v.is_finite())
            && self.conv_state.iter().all(|v| v.is_finite())
    }
}

/// Lifecycle status of a source-side handoff reservation.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum SourceLeaseState {
    FrozenInFlight,
    ConfirmedDelivered,
    TimedOutQuarantined,
    Released,
}

#[derive(Clone, Debug)]
struct SourceHandoffLease {
    pages: usize,
    state: SourceLeaseState,
}

#[derive(Clone, Debug)]
struct TargetReservation {
    domain: IsolationDomainId,
    pages: usize,
}

/// Outcome returned by `PdHandoffCoordinator::install_at_decode`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum HandoffInstallOutcome {
    /// State installed atomically and first token committed once.
    InstalledFirstCommit {
        transfer_id: u64,
        first_token: TokenId,
        rng_state: u64,
    },
    /// Duplicate receipt ignored idempotently without re-committing first token.
    DuplicateReceiptIgnored { transfer_id: u64 },
}

/// In-process Prefill/Decode handoff coordinator tracking source/target page budgets,
/// atomic installation, duplicate-receipt idempotency, and timeout quarantine (`T14`).
pub struct PdHandoffCoordinator {
    expected_layout: PdLayoutSignature,
    source_total_pages: usize,
    source_used_pages: usize,
    target_total_pages: usize,
    target_used_pages: usize,
    source_leases: HashMap<u64, SourceHandoffLease>,
    target_reservations: HashMap<u64, TargetReservation>,
    installed_envelopes: HashMap<u64, PdHandoffEnvelope>,
    committed_transfers: HashSet<u64>,
    first_token_commits_total: u64,
}

impl PdHandoffCoordinator {
    #[must_use]
    pub fn new(
        expected_layout: PdLayoutSignature,
        source_total_pages: usize,
        target_total_pages: usize,
    ) -> Self {
        Self {
            expected_layout,
            source_total_pages,
            source_used_pages: 0,
            target_total_pages,
            target_used_pages: 0,
            source_leases: HashMap::new(),
            target_reservations: HashMap::new(),
            installed_envelopes: HashMap::new(),
            committed_transfers: HashSet::new(),
            first_token_commits_total: 0,
        }
    }

    /// Reserves source pages on Prefill and target pages on Decode before transfer begins.
    pub fn reserve_handoff(
        &mut self,
        transfer_id: u64,
        domain: IsolationDomainId,
        layout: &PdLayoutSignature,
        num_pages: usize,
    ) -> CoreResult<()> {
        if *layout != self.expected_layout {
            return Err(CoreError::InvalidLayout(
                "P/D handoff model version or shard layout mismatch",
            ));
        }
        if self.source_leases.contains_key(&transfer_id)
            || self.target_reservations.contains_key(&transfer_id)
        {
            return Err(CoreError::InvalidLayout("duplicate P/D transfer_id"));
        }
        if self.source_used_pages + num_pages > self.source_total_pages {
            return Err(CoreError::ResourceExhausted(
                "Prefill source page budget exhausted",
            ));
        }
        if self.target_used_pages + num_pages > self.target_total_pages {
            return Err(CoreError::ResourceExhausted(
                "Decode target page budget exhausted",
            ));
        }
        self.source_used_pages += num_pages;
        self.target_used_pages += num_pages;
        self.source_leases.insert(
            transfer_id,
            SourceHandoffLease {
                pages: num_pages,
                state: SourceLeaseState::FrozenInFlight,
            },
        );
        self.target_reservations.insert(
            transfer_id,
            TargetReservation {
                domain,
                pages: num_pages,
            },
        );
        Ok(())
    }

    /// Atomically verifies and installs `envelope` on the Decode target (`T14`).
    ///
    /// Duplicate receipts return `DuplicateReceiptIgnored` without double-committing `first_token`.
    /// Truncated, corrupted, or cross-domain envelopes reject cleanly and release target reservation
    /// so the caller can fall back to cold recomputation from known-good prefix.
    pub fn install_at_decode(
        &mut self,
        envelope: PdHandoffEnvelope,
    ) -> CoreResult<HandoffInstallOutcome> {
        let tid = envelope.transfer_id;
        if self.committed_transfers.contains(&tid) {
            return Ok(HandoffInstallOutcome::DuplicateReceiptIgnored { transfer_id: tid });
        }
        let Some(res) = self.target_reservations.get(&tid).cloned() else {
            return Err(CoreError::InvalidLayout(
                "missing Decode target page reservation for transfer_id",
            ));
        };
        if envelope.layout != self.expected_layout
            || envelope.domain != res.domain
            || envelope.kv_pages.len() != res.pages
            || !envelope.verify_integrity()
        {
            // Release failed target reservation cleanly; caller falls back to recompute.
            if let Some(removed) = self.target_reservations.remove(&tid) {
                self.target_used_pages = self.target_used_pages.saturating_sub(removed.pages);
            }
            return Err(CoreError::ArtifactCorrupted(
                "P/D handoff envelope failed integrity, domain, or truncation check",
            ));
        }

        let first_token = envelope.first_token;
        let rng_state = envelope.rng_state;
        self.target_reservations.remove(&tid);
        self.installed_envelopes.insert(tid, envelope);
        self.committed_transfers.insert(tid);
        self.first_token_commits_total = self.first_token_commits_total.saturating_add(1);
        if let Some(src) = self.source_leases.get_mut(&tid) {
            src.state = SourceLeaseState::ConfirmedDelivered;
        }
        Ok(HandoffInstallOutcome::InstalledFirstCommit {
            transfer_id: tid,
            first_token,
            rng_state,
        })
    }

    /// Marks an unconfirmed transfer as timed out, quarantining source pages until terminal abort
    /// is explicitly confirmed (pages are NOT prematurely returned to the free pool!).
    pub fn mark_timeout_quarantine(&mut self, transfer_id: u64) -> CoreResult<()> {
        let src = self
            .source_leases
            .get_mut(&transfer_id)
            .ok_or(CoreError::InvalidLayout("unknown source transfer_id"))?;
        if src.state == SourceLeaseState::FrozenInFlight {
            src.state = SourceLeaseState::TimedOutQuarantined;
        }
        if let Some(res) = self.target_reservations.remove(&transfer_id) {
            self.target_used_pages = self.target_used_pages.saturating_sub(res.pages);
        }
        Ok(())
    }

    /// Reclaims source pages ONLY after transfer reaches a confirmed terminal state
    /// (`ConfirmedDelivered` or explicit terminal abort confirmation after quarantine).
    pub fn release_source_pages(
        &mut self,
        transfer_id: u64,
        terminal_abort_confirmed: bool,
    ) -> CoreResult<()> {
        let Some(src) = self.source_leases.get(&transfer_id) else {
            return Err(CoreError::InvalidLayout("unknown source transfer_id"));
        };
        let can_release = match src.state {
            SourceLeaseState::ConfirmedDelivered => true,
            SourceLeaseState::TimedOutQuarantined => terminal_abort_confirmed,
            SourceLeaseState::FrozenInFlight | SourceLeaseState::Released => false,
        };
        if !can_release {
            return Err(CoreError::ResourceExhausted(
                "cannot reclaim source pages before transfer reaches confirmed terminal state",
            ));
        }
        if let Some(removed) = self.source_leases.remove(&transfer_id) {
            self.source_used_pages = self.source_used_pages.saturating_sub(removed.pages);
        }
        Ok(())
    }

    /// Releases an installed Decode envelope once generation finishes.
    pub fn retire_installed(&mut self, transfer_id: u64) -> bool {
        if let Some(env) = self.installed_envelopes.remove(&transfer_id) {
            self.target_used_pages = self.target_used_pages.saturating_sub(env.kv_pages.len());
            true
        } else {
            false
        }
    }

    #[must_use]
    pub fn source_used_pages(&self) -> usize {
        self.source_used_pages
    }

    #[must_use]
    pub fn target_used_pages(&self) -> usize {
        self.target_used_pages
    }

    #[must_use]
    pub fn first_token_commits_total(&self) -> u64 {
        self.first_token_commits_total
    }

    #[must_use]
    pub fn installed(&self, transfer_id: u64) -> Option<&PdHandoffEnvelope> {
        self.installed_envelopes.get(&transfer_id)
    }
}

#[cfg(test)]
#[allow(clippy::unwrap_used)]
mod tests {
    use super::*;

    fn sample_layout() -> PdLayoutSignature {
        PdLayoutSignature {
            model_version_tag: "qwen4-35b-a3b-v1".to_string(),
            shard_layout_hash: 0xDEAD_BEEF_1234_5678,
            state_format_version: 1,
        }
    }

    fn build_envelope(tid: u64, domain: IsolationDomainId, pages: usize) -> PdHandoffEnvelope {
        let mut env = PdHandoffEnvelope {
            transfer_id: tid,
            request_id: RequestId(tid),
            domain,
            layout: sample_layout(),
            prompt_digest: sha256(b"prompt prefix bytes"),
            frontier_pos: pages * 16 - 1,
            first_token: TokenId(4242),
            kv_pages: vec![vec![0xAB_u8; 64]; pages],
            recurrent_state: vec![0.25, -0.5, 0.75, 1.0],
            swa_pos: 15,
            conv_state: vec![0.1, 0.2, 0.3],
            rng_state: 0x9E37_79B9_7F4A_7C15,
            envelope_digest: [0_u8; 32],
        };
        env.seal();
        env
    }

    #[test]
    fn t14_in_process_handoff_handles_roundtrip_duplicate_truncation_and_timeout_quarantine() {
        let dom = IsolationDomainId::authorized_public();
        let layout = sample_layout();
        let mut coord = PdHandoffCoordinator::new(layout.clone(), 8, 8);

        // 1. Clean in-process round-trip + duplicate receipt idempotency (first token committed ONCE).
        coord.reserve_handoff(1, dom, &layout, 2).unwrap();
        let env1 = build_envelope(1, dom, 2);
        let res1 = coord.install_at_decode(env1.clone()).unwrap();
        assert_eq!(
            res1,
            HandoffInstallOutcome::InstalledFirstCommit {
                transfer_id: 1,
                first_token: TokenId(4242),
                rng_state: 0x9E37_79B9_7F4A_7C15,
            }
        );
        // Duplicate receipt must NOT double-commit first token!
        let dup = coord.install_at_decode(env1).unwrap();
        assert_eq!(
            dup,
            HandoffInstallOutcome::DuplicateReceiptIgnored { transfer_id: 1 }
        );
        assert_eq!(coord.first_token_commits_total(), 1);
        assert_eq!(coord.installed(1).unwrap().rng_state, 0x9E37_79B9_7F4A_7C15);

        coord.release_source_pages(1, false).unwrap();
        assert_eq!(coord.source_used_pages(), 0);
        assert!(coord.retire_installed(1));
        assert_eq!(coord.target_used_pages(), 0);

        // 2. Truncated / corrupted payload -> rejected cleanly & target pages freed for fallback recompute.
        coord.reserve_handoff(2, dom, &layout, 2).unwrap();
        let mut truncated = build_envelope(2, dom, 2);
        truncated.kv_pages.pop(); // simulate truncation
        assert!(matches!(
            coord.install_at_decode(truncated),
            Err(CoreError::ArtifactCorrupted(_))
        ));
        assert_eq!(coord.target_used_pages(), 0);
        assert_eq!(coord.first_token_commits_total(), 1);

        // Source cannot release while still FrozenInFlight until timeout quarantine + terminal abort!
        assert!(coord.release_source_pages(2, false).is_err());
        coord.mark_timeout_quarantine(2).unwrap();
        // Still quarantined until terminal abort is explicitly confirmed.
        assert!(coord.release_source_pages(2, false).is_err());
        assert_eq!(coord.source_used_pages(), 2);
        // Confirm terminal abort -> source pages reclaimed cleanly!
        coord.release_source_pages(2, true).unwrap();
        assert_eq!(coord.source_used_pages(), 0);
    }
}
