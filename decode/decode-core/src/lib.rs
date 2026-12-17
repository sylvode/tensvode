//! `tensvode-decode-core` — Three-length (`prompt_len, L, M`) Frontier Token Protocol types,
//! sampling configuration, finish reasons, and deterministic SplitMix64 PRNG.

pub mod quant_draft_commit;
pub use quant_draft_commit::{
    DraftCommitSpec, DraftVerifyCase, DraftVerifyOutcome, greedy_argmax_checked,
    verify_and_commit_draft_prefix, verify_draft_proposal_slices,
};

use tensvode_core_error::{CoreError, CoreResult};
use tensvode_core_types::TokenId;

/// Sampling hyperparameters applied strictly AFTER `decode-grammar` vocabulary masking.
#[derive(Clone, Debug, PartialEq)]
pub struct SamplingParams {
    pub temperature: f64,
    pub top_k: Option<usize>,
    pub top_p: Option<f64>,
    pub min_p: Option<f64>,
    pub repetition_penalty: f64,
    pub seed: u64,
    /// Optional OpenAI `response_format.json_schema.schema` JSON string enforced via `JsonSchemaFsm`.
    pub json_schema: Option<String>,
}

impl Default for SamplingParams {
    fn default() -> Self {
        Self {
            temperature: 0.0,
            top_k: None,
            top_p: None,
            min_p: None,
            repetition_penalty: 1.0,
            seed: 0x5456_2026_0016,
            json_schema: None,
        }
    }
}

/// Canonical sequence termination reasons.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum FinishReason {
    Eos,
    MaxNewTokens,
    StopString,
    Cancelled,
}

/// Three-length (`prompt_len, L, M`) sequence state machine:
/// - `Running`: `prompt_len >= 1` and `logical_len == materialized_len + 1` with unmaterialized `frontier_token`.
/// - `Finished`:
///   - `unmaterialized_tail == false` => `materialized_len == logical_len` (stopped on materialized `c_j`, or `max_new_tokens == 0` guard).
///   - `unmaterialized_tail == true`  => `materialized_len == logical_len - 1` (stopped on unmaterialized `z`).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum SequenceFrontierState {
    Running {
        prompt_len: usize,
        logical_len: usize,
        materialized_len: usize,
        frontier_token: TokenId,
    },
    Finished {
        prompt_len: usize,
        logical_len: usize,
        materialized_len: usize,
        finish_reason: FinishReason,
        unmaterialized_tail: bool,
    },
}

impl SequenceFrontierState {
    pub fn new_running(
        prompt_len: usize,
        logical_len: usize,
        materialized_len: usize,
        frontier_token: TokenId,
    ) -> CoreResult<Self> {
        if prompt_len == 0 || logical_len != materialized_len.saturating_add(1) {
            return Err(CoreError::InvalidLayout(
                "Running frontier state violates prompt_len >= 1 && L == M + 1",
            ));
        }
        Ok(Self::Running {
            prompt_len,
            logical_len,
            materialized_len,
            frontier_token,
        })
    }

    pub fn new_finished(
        prompt_len: usize,
        logical_len: usize,
        materialized_len: usize,
        finish_reason: FinishReason,
        unmaterialized_tail: bool,
    ) -> CoreResult<Self> {
        if prompt_len == 0 {
            return Err(CoreError::InvalidLayout(
                "Finished state requires prompt_len >= 1",
            ));
        }
        let valid = if unmaterialized_tail {
            logical_len == materialized_len.saturating_add(1)
        } else {
            materialized_len == logical_len
        };
        if !valid {
            return Err(CoreError::InvalidLayout(
                "Finished frontier state violates two-branch (M == L vs M == L - 1) invariant",
            ));
        }
        Ok(Self::Finished {
            prompt_len,
            logical_len,
            materialized_len,
            finish_reason,
            unmaterialized_tail,
        })
    }

    #[must_use]
    pub const fn logical_len(&self) -> usize {
        match *self {
            Self::Running { logical_len, .. } | Self::Finished { logical_len, .. } => logical_len,
        }
    }

    #[must_use]
    pub const fn materialized_len(&self) -> usize {
        match *self {
            Self::Running {
                materialized_len, ..
            }
            | Self::Finished {
                materialized_len, ..
            } => materialized_len,
        }
    }

    /// Number of full pages (`0..materialized_len`) eligible for shared Radix publication.
    /// Strictly bounded by `materialized_len / page_size` — NEVER publishes unmaterialized tail `L > M`!
    #[must_use]
    pub const fn publishable_full_pages(&self, page_size: usize) -> usize {
        if page_size == 0 {
            return 0;
        }
        self.materialized_len() / page_size
    }

    #[must_use]
    pub const fn is_finished(&self) -> bool {
        matches!(self, Self::Finished { .. })
    }
}

/// Deterministic SplitMix64 PRNG producing IEEE-754 uniform `[0.0, 1.0)` samples.
#[derive(Clone, Debug)]
pub struct SamplingRng {
    state: u64,
}

impl SamplingRng {
    #[must_use]
    pub const fn new(seed: u64) -> Self {
        Self { state: seed }
    }

    pub fn next_u64(&mut self) -> u64 {
        self.state = self.state.wrapping_add(0x9E37_79B9_7F4A_7C15);
        let mut z = self.state;
        z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
        z ^ (z >> 31)
    }

    /// Uniform double in `[0.0, 1.0)` with 53 bits of significand precision.
    pub fn next_f64_unit(&mut self) -> f64 {
        let top53 = self.next_u64() >> 11;
        (top53 as f64) * (1.0 / ((1_u64 << 53) as f64))
    }
}
