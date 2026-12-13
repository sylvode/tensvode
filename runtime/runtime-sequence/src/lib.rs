//! `tensvode-runtime-sequence` — Single authoritative owner of `L`, `prompt_len`, `gen_len`, and
//! monotonic `commit_version`, atomically arbitrating speculative commits vs. cancellation.

use tensvode_core_error::{CoreError, CoreResult};
use tensvode_core_types::{IsolationDomainId, PageId, SeqId, TokenId};
use tensvode_decode_core::SequenceFrontierState;
use tensvode_kv_core::PageShareEligibility;
use tensvode_model_state::MaterializedModelState;
use tensvode_runtime_cancel::CancellationToken;

#[derive(Debug)]
pub struct SequenceExecutionSlot {
    pub seq_id: SeqId,
    pub domain: IsolationDomainId,
    pub commit_version: u64,
    pub all_tokens: Vec<TokenId>,
    pub generated_tokens: Vec<TokenId>,
    pub frontier: SequenceFrontierState,
    pub model_state: MaterializedModelState,
    pub staging_pages: Vec<PageId>,
    pub tail_eligibility: PageShareEligibility,
    pub cancel_token: CancellationToken,
}

impl SequenceExecutionSlot {
    #[allow(clippy::too_many_arguments)]
    #[must_use]
    pub fn new(
        seq_id: SeqId,
        domain: IsolationDomainId,
        prompt_tokens: Vec<TokenId>,
        frontier: SequenceFrontierState,
        model_state: MaterializedModelState,
        staging_pages: Vec<PageId>,
        cancel_token: CancellationToken,
    ) -> Self {
        Self {
            seq_id,
            domain,
            commit_version: 0,
            all_tokens: prompt_tokens,
            generated_tokens: Vec::new(),
            frontier,
            model_state,
            staging_pages,
            tail_eligibility: PageShareEligibility::CleanShareable,
            cancel_token,
        }
    }

    /// Atomically arbitrates speculative commit against `cancel_token` and `expected_version`:
    /// if cancelled or stale, rejects the commit immediately and leaves `commit_version` & `all_tokens` untouched!
    pub fn try_commit_versioned_step(
        &mut self,
        expected_version: u64,
        next_frontier: SequenceFrontierState,
        next_model_state: MaterializedModelState,
        emitted_tokens: &[TokenId],
        stop_cropped: bool,
    ) -> CoreResult<u64> {
        self.cancel_token.check()?;
        if self.commit_version != expected_version {
            return Err(CoreError::InvalidLayout(
                "stale speculative commit_version rejected by SequenceExecutionSlot",
            ));
        }
        if stop_cropped {
            self.tail_eligibility = PageShareEligibility::PrivateTainted;
        }
        self.frontier = next_frontier;
        self.model_state = next_model_state;
        self.all_tokens.extend_from_slice(emitted_tokens);
        self.generated_tokens.extend_from_slice(emitted_tokens);
        self.commit_version = self.commit_version.saturating_add(1);
        Ok(self.commit_version)
    }

    /// Drains all in-flight staging pages upon cancellation so the caller hands them directly to `RetireQueue` with zeroize=true.
    pub fn drain_staging_pages_for_retire(&mut self) -> Vec<PageId> {
        self.tail_eligibility = PageShareEligibility::PrivateTainted;
        std::mem::take(&mut self.staging_pages)
    }

    pub fn mark_stop_cropped_tainted(&mut self) {
        self.tail_eligibility = PageShareEligibility::PrivateTainted;
    }

    /// Returns committed token prefix `[0..pub_tokens]` eligible for shared Radix publication.
    /// Refuses publication whenever cancelled or `tail_eligibility == PrivateTainted`!
    #[must_use]
    pub fn shareable_committed_prefix(&self, page_size: usize) -> &[TokenId] {
        if self.cancel_token.is_cancelled()
            || self.tail_eligibility == PageShareEligibility::PrivateTainted
            || page_size == 0
        {
            return &[];
        }
        let full_pages = self.frontier.publishable_full_pages(page_size);
        let tok_end = (full_pages * page_size).min(self.model_state.materialized_len);
        &self.all_tokens[..tok_end]
    }

    pub fn check_not_cancelled(&self) -> CoreResult<()> {
        self.cancel_token.check()
    }
}

#[cfg(test)]
#[allow(clippy::unwrap_used)]
mod tests {
    use super::*;

    #[test]
    fn arbitrates_versioned_commit_vs_cancellation_and_blocks_tainted_publication() {
        let cancel = CancellationToken::new();
        let f0 = SequenceFrontierState::new_running(2, 2, 1, TokenId(8)).unwrap();
        let mut m0 = MaterializedModelState::empty(1, 0, 4);
        m0.materialized_len = 1;
        let mut slot = SequenceExecutionSlot::new(
            SeqId(1),
            IsolationDomainId::authorized_public(),
            vec![TokenId(4), TokenId(8)],
            f0,
            m0,
            vec![PageId(10), PageId(11)],
            cancel.clone(),
        );

        let f1 = SequenceFrontierState::new_running(2, 3, 2, TokenId(9)).unwrap();
        let mut m1 = MaterializedModelState::empty(1, 0, 4);
        m1.materialized_len = 2;
        let v1 = slot
            .try_commit_versioned_step(0, f1, m1.clone(), &[TokenId(9)], false)
            .unwrap();
        assert_eq!(v1, 1);
        assert_eq!(
            slot.shareable_committed_prefix(2),
            &[TokenId(4), TokenId(8)]
        );

        // Cancel before next commit -> commit rejected and shared prefix blocked!
        cancel.cancel(500);
        let f2 = SequenceFrontierState::new_running(2, 4, 3, TokenId(12)).unwrap();
        assert!(matches!(
            slot.try_commit_versioned_step(1, f2, m1, &[TokenId(12)], false),
            Err(CoreError::Cancelled(_))
        ));
        assert!(slot.shareable_committed_prefix(2).is_empty());
        assert_eq!(
            slot.drain_staging_pages_for_retire(),
            vec![PageId(10), PageId(11)]
        );
    }
}
