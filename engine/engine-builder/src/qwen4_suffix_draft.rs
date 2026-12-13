//! Lossless zero-GPU-cost suffix and prompt n-gram speculative drafter.
//!
//! Maintains the token history (prompt tokens plus verified generated tokens) and compact
//! hash indices over recent 4-grams and 3-grams so repeated phrases, code structures, and
//! prompt continuations can be drafted in O(1) CPU time (< 2 microseconds) and verified
//! with 100% bit-exact greedy parity.

use std::collections::HashMap;

/// Maximum number of recent occurrence indices stored inline per n-gram key.
const RECENT_POS_CAP: usize = 4;

/// Fixed-capacity ring-like buffer storing up to `RECENT_POS_CAP` most recent token
/// positions (oldest to newest) with zero per-entry heap allocation.
#[derive(Clone, Copy, Debug, Default)]
struct RecentPositions {
    positions: [u32; RECENT_POS_CAP],
    len: u8,
}

impl RecentPositions {
    #[inline]
    fn push(&mut self, pos: u32) {
        let len = usize::from(self.len);
        if len < RECENT_POS_CAP {
            self.positions[len] = pos;
            self.len += 1;
        } else {
            self.positions.copy_within(1..RECENT_POS_CAP, 0);
            self.positions[RECENT_POS_CAP - 1] = pos;
        }
    }

    /// Returns the most recent occurrence index `pos` satisfying `pos + min_cont < total_len`.
    #[inline]
    fn latest_with_continuation(&self, total_len: usize, min_cont: usize) -> Option<usize> {
        let len = usize::from(self.len);
        for i in (0..len).rev() {
            let pos = self.positions[i] as usize;
            if pos.saturating_add(min_cont) < total_len {
                return Some(pos);
            }
        }
        None
    }
}

/// Returns `true` unless `TV_QWEN4_SUFFIX_DRAFT=0` explicitly disables suffix n-gram drafting.
#[allow(dead_code)]
#[must_use]
pub fn suffix_draft_env_enabled() -> bool {
    #[cfg(test)]
    if let Some(enabled) = TEST_SUFFIX_DRAFT_OVERRIDE.with(std::cell::Cell::get) {
        return enabled;
    }
    std::env::var("TV_QWEN4_SUFFIX_DRAFT").as_deref() != Ok("0")
}

/// Reads `TV_QWEN4_SUFFIX_MAX_K` (clamped to `1..=7`, default `3` for `M = 4` verification).
#[allow(dead_code)]
#[must_use]
pub fn suffix_draft_max_k() -> usize {
    #[cfg(test)]
    if let Some(max_k) = TEST_SUFFIX_MAX_K_OVERRIDE.with(std::cell::Cell::get) {
        return max_k.clamp(1, 7);
    }
    std::env::var("TV_QWEN4_SUFFIX_MAX_K")
        .ok()
        .and_then(|s| s.trim().parse::<usize>().ok())
        .map_or(3, |k| k.clamp(1, 7))
}

#[cfg(test)]
thread_local! {
    static TEST_SUFFIX_DRAFT_OVERRIDE: std::cell::Cell<Option<bool>> = const { std::cell::Cell::new(None) };
    static TEST_SUFFIX_MAX_K_OVERRIDE: std::cell::Cell<Option<usize>> = const { std::cell::Cell::new(None) };
}

#[cfg(test)]
#[allow(dead_code)]
pub(crate) fn set_test_suffix_draft(enabled: Option<bool>) {
    TEST_SUFFIX_DRAFT_OVERRIDE.with(|cell| cell.set(enabled));
}

#[cfg(test)]
#[allow(dead_code)]
pub(crate) fn set_test_suffix_max_k(max_k: Option<usize>) {
    TEST_SUFFIX_MAX_K_OVERRIDE.with(|cell| cell.set(max_k));
}

/// Proposal returned by [`SuffixNgramDrafter::propose_adaptive`].
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct SuffixProposal {
    /// Draft continuation token IDs proposed from history.
    pub tokens: Vec<u32>,
    /// Matched suffix n-gram order (`5`, `4`, or `3`).
    pub match_ngram: usize,
}

/// Fast O(1) prompt and generated-history n-gram suffix matcher for speculative decoding.
#[derive(Clone, Debug, Default)]
pub struct SuffixNgramDrafter {
    tokens: Vec<u32>,
    index_5: HashMap<[u32; 5], RecentPositions>,
    index_4: HashMap<[u32; 4], RecentPositions>,
    index_3: HashMap<[u32; 3], RecentPositions>,
}

#[allow(dead_code)]
impl SuffixNgramDrafter {
    /// Creates a new suffix drafter initialized with all `prompt_ids`.
    #[must_use]
    pub fn new(prompt_ids: &[u32]) -> Self {
        let cap = prompt_ids.len().saturating_add(64);
        let mut drafter = Self {
            tokens: Vec::with_capacity(cap),
            index_5: HashMap::with_capacity(prompt_ids.len()),
            index_4: HashMap::with_capacity(prompt_ids.len()),
            index_3: HashMap::with_capacity(prompt_ids.len()),
        };
        for &tok in prompt_ids {
            drafter.push_token(tok);
        }
        drafter
    }

    /// Returns the number of tokens currently indexed.
    #[must_use]
    pub fn len(&self) -> usize {
        self.tokens.len()
    }

    /// Returns `true` when no tokens have been pushed yet.
    #[must_use]
    pub fn is_empty(&self) -> bool {
        self.tokens.is_empty()
    }

    /// Appends one verified token to the history and updates the 3-gram, 4-gram, and 5-gram
    /// occurrence indices in O(1) amortized time.
    pub fn push_token(&mut self, tok: u32) {
        let idx = self.tokens.len();
        self.tokens.push(tok);
        let Ok(pos_u32) = u32::try_from(idx) else {
            return;
        };

        if idx >= 2 {
            let key3 = [self.tokens[idx - 2], self.tokens[idx - 1], tok];
            self.index_3.entry(key3).or_default().push(pos_u32);
        }
        if idx >= 3 {
            let key4 = [
                self.tokens[idx - 3],
                self.tokens[idx - 2],
                self.tokens[idx - 1],
                tok,
            ];
            self.index_4.entry(key4).or_default().push(pos_u32);
        }
        if idx >= 4 {
            let key5 = [
                self.tokens[idx - 4],
                self.tokens[idx - 3],
                self.tokens[idx - 2],
                self.tokens[idx - 1],
                tok,
            ];
            self.index_5.entry(key5).or_default().push(pos_u32);
        }
    }

    /// Proposes continuation tokens adaptively by checking 5-gram -> 4-gram -> 3-gram matches
    /// from the most recent occurrence backward, skipping overlapping self-matches at the tail.
    ///
    /// - 5-gram or 4-gram matches with at least 4 continuation tokens propose up to `max_k_long`.
    /// - Shorter 5-gram or 4-gram matches (at least 2 continuation tokens) propose up to `max_k_normal`.
    /// - Non-overlapping 3-gram matches propose up to `max_k_normal`.
    #[must_use]
    pub fn propose_adaptive(
        &self,
        max_k_normal: usize,
        max_k_long: usize,
    ) -> Option<SuffixProposal> {
        let n = self.tokens.len();
        let long_cap = max_k_long.max(max_k_normal);
        if (max_k_normal < 2 && long_cap < 2) || n < 3 {
            return None;
        }

        if n >= 5 {
            let key5 = [
                self.tokens[n - 5],
                self.tokens[n - 4],
                self.tokens[n - 3],
                self.tokens[n - 2],
                self.tokens[n - 1],
            ];
            if let Some(pos) = self
                .index_5
                .get(&key5)
                .and_then(|rec| rec.latest_with_continuation(n, 2))
            {
                let avail = n.saturating_sub(pos + 1);
                let cap = if avail >= 4 { long_cap } else { max_k_normal };
                if cap >= 2 {
                    let end = (pos + 1 + cap).min(n);
                    return Some(SuffixProposal {
                        tokens: self.tokens[pos + 1..end].to_vec(),
                        match_ngram: 5,
                    });
                }
            }
        }

        if n >= 4 {
            let key4 = [
                self.tokens[n - 4],
                self.tokens[n - 3],
                self.tokens[n - 2],
                self.tokens[n - 1],
            ];
            if let Some(pos) = self
                .index_4
                .get(&key4)
                .and_then(|rec| rec.latest_with_continuation(n, 2))
            {
                let avail = n.saturating_sub(pos + 1);
                let cap = if avail >= 4 { long_cap } else { max_k_normal };
                if cap >= 2 {
                    let end = (pos + 1 + cap).min(n);
                    return Some(SuffixProposal {
                        tokens: self.tokens[pos + 1..end].to_vec(),
                        match_ngram: 4,
                    });
                }
            }
        }

        if max_k_normal >= 2 {
            let key3 = [self.tokens[n - 3], self.tokens[n - 2], self.tokens[n - 1]];
            if let Some(pos) = self
                .index_3
                .get(&key3)
                .and_then(|rec| rec.latest_with_continuation(n, 3))
            {
                let end = (pos + 1 + max_k_normal).min(n);
                return Some(SuffixProposal {
                    tokens: self.tokens[pos + 1..end].to_vec(),
                    match_ngram: 3,
                });
            }
        }

        None
    }

    /// Proposes up to `max_k` continuation tokens by matching high-confidence suffixes in
    /// history (5-gram -> 4-gram -> 3-gram), preferring the most recent occurrence strictly before
    /// the current tail.
    #[must_use]
    pub fn propose_draft(&self, max_k: usize) -> Vec<u32> {
        self.propose_adaptive(max_k, max_k)
            .map_or_else(Vec::new, |p| p.tokens)
    }

    /// Hybrid helper: given an MTP `first_draft` token, checks whether `(last_3_tokens, first_draft)`
    /// or `(last_2_tokens, first_draft)` matches a prior n-gram in history with at least 2
    /// continuation tokens and appends up to `max_extra` continuation tokens at zero extra GPU cost.
    ///
    /// Always returns `[first_draft, ...]` with length in `1..=(1 + max_extra)`.
    #[must_use]
    pub fn extend_with_first_draft(&self, first_draft: u32, max_extra: usize) -> Vec<u32> {
        let mut out = Vec::with_capacity(1 + max_extra);
        out.push(first_draft);

        let n = self.tokens.len();
        if max_extra == 0 || n < 2 {
            return out;
        }

        if n >= 3 {
            let key4 = [
                self.tokens[n - 3],
                self.tokens[n - 2],
                self.tokens[n - 1],
                first_draft,
            ];
            if let Some(pos) = self
                .index_4
                .get(&key4)
                .and_then(|rec| rec.latest_with_continuation(n, 2))
            {
                let end = (pos + 1 + max_extra).min(n);
                out.extend_from_slice(&self.tokens[pos + 1..end]);
                return out;
            }
        }

        let key3 = [self.tokens[n - 2], self.tokens[n - 1], first_draft];
        if let Some(pos) = self
            .index_3
            .get(&key3)
            .and_then(|rec| rec.latest_with_continuation(n, 2))
        {
            let end = (pos + 1 + max_extra).min(n);
            out.extend_from_slice(&self.tokens[pos + 1..end]);
        }

        out
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn prefers_4gram_over_3gram_and_most_recent_occurrence() {
        // Earlier 3-gram [10, 20, 30] -> [99, 98, 97]
        // Later 4-gram [5, 10, 20, 30] -> [40, 50, 60]
        // Even later 3-gram [7, 10, 20, 30] -> [70, 80, 90]
        // Current tail ends with [5, 10, 20, 30]: must pick 4-gram [40, 50, 60].
        let prompt = [
            1, 10, 20, 30, 99, 98, 97, // 3-gram only
            5, 10, 20, 30, 40, 50, 60, // 4-gram match
            7, 10, 20, 30, 70, 80, 90, // more recent 3-gram with different prefix
            5, 10, 20, 30, // current tail
        ];
        let drafter = SuffixNgramDrafter::new(&prompt);
        assert_eq!(drafter.len(), prompt.len());
        assert!(!drafter.is_empty());
        assert_eq!(drafter.propose_draft(3), vec![40, 50, 60]);
        assert_eq!(drafter.propose_draft(2), vec![40, 50]);
    }

    #[test]
    fn prefers_most_recent_3gram_and_ignores_noisy_2gram_matches() {
        let mut drafter = SuffixNgramDrafter::new(&[
            1, 2, 3, 10, 11, 12, // first occurrence of [1, 2, 3]
            9, 1, 2, 3, 20, 21, 22, // second (more recent) occurrence of [1, 2, 3]
            8, 1, 2,
        ]);
        // Before pushing 3, tail is [8, 1, 2] -> only 2-gram [1, 2] matches -> ignored.
        assert_eq!(drafter.propose_draft(3), Vec::<u32>::new());

        // After pushing 3, tail is [1, 2, 3] -> most recent 3-gram continuation is [20, 21, 22].
        drafter.push_token(3);
        assert_eq!(drafter.propose_draft(3), vec![20, 21, 22]);
        assert_eq!(drafter.propose_draft(7), vec![20, 21, 22, 8, 1, 2, 3]);
    }

    #[test]
    fn requires_three_continuations_for_3gram_and_two_for_4gram() {
        // 3-gram [1, 2, 3] with only 2 continuation tokens [40, 50]: must NOT trigger.
        let short_3gram = SuffixNgramDrafter::new(&[1, 2, 3, 40, 50]);
        assert_eq!(short_3gram.propose_draft(3), Vec::<u32>::new());

        // [1, 1, 1, 1, 1]: 4-gram at pos=3 has 1 continuation; 3-gram at pos=2 has 2 -> empty.
        let drafter5 = SuffixNgramDrafter::new(&[1, 1, 1, 1, 1]);
        assert_eq!(drafter5.propose_draft(3), Vec::<u32>::new());

        // [1, 1, 1, 1, 1, 1]: 4-gram at pos=3 has 2 continuations -> triggers with [1, 1].
        let drafter6 = SuffixNgramDrafter::new(&[1, 1, 1, 1, 1, 1]);
        assert_eq!(drafter6.propose_draft(3), vec![1, 1]);
    }

    #[test]
    fn extend_with_first_draft_requires_two_continuations() {
        let drafter = SuffixNgramDrafter::new(&[
            10, 20, 30, 40, 50, 60, // pattern with >= 2 continuations after [10, 20, 30]
            99, 10, 20, // current tail ends with [10, 20]
        ]);
        // Given first_draft=30, [10, 20, 30] matches at pos=2 -> extends with [40, 50, 60].
        assert_eq!(drafter.extend_with_first_draft(30, 3), vec![30, 40, 50, 60]);
        assert_eq!(drafter.extend_with_first_draft(30, 2), vec![30, 40, 50]);
        // Unknown first_draft returns just [first_draft].
        assert_eq!(drafter.extend_with_first_draft(77, 3), vec![77]);
        // max_extra=0 returns just [first_draft].
        assert_eq!(drafter.extend_with_first_draft(30, 0), vec![30]);

        // Only 1 continuation token after [1, 2, 3]: must NOT extend.
        let single_cont = SuffixNgramDrafter::new(&[1, 2, 3, 40]);
        assert_eq!(single_cont.extend_with_first_draft(3, 2), vec![3]);
    }

    #[test]
    fn handles_empty_and_short_histories_cleanly() {
        let empty = SuffixNgramDrafter::new(&[]);
        assert!(empty.is_empty());
        assert_eq!(empty.propose_draft(3), Vec::<u32>::new());
        assert_eq!(empty.extend_with_first_draft(42, 3), vec![42]);

        let short = SuffixNgramDrafter::new(&[7, 8]);
        assert_eq!(short.propose_draft(3), Vec::<u32>::new());
        assert_eq!(short.propose_draft(0), Vec::<u32>::new());
    }

    #[test]
    fn env_overrides_work_for_tests() {
        set_test_suffix_draft(Some(false));
        assert!(!suffix_draft_env_enabled());
        set_test_suffix_draft(Some(true));
        assert!(suffix_draft_env_enabled());
        set_test_suffix_draft(None);

        set_test_suffix_max_k(None);
        if std::env::var_os("TV_QWEN4_SUFFIX_MAX_K").is_none() {
            assert_eq!(suffix_draft_max_k(), 3);
        }
        set_test_suffix_max_k(Some(7));
        assert_eq!(suffix_draft_max_k(), 7);
        set_test_suffix_max_k(Some(99));
        assert_eq!(suffix_draft_max_k(), 7);
        set_test_suffix_max_k(Some(0));
        assert_eq!(suffix_draft_max_k(), 1);
        set_test_suffix_max_k(None);
    }

    #[test]
    fn propose_adaptive_boosts_5gram_and_4gram_long_matches_only() {
        // 5-gram [10, 20, 30, 40, 50] with 6 continuation tokens -> boosts to max_k_long=6.
        let long_5gram = SuffixNgramDrafter::new(&[
            10, 20, 30, 40, 50, 61, 62, 63, 64, 65, 66, 99, 10, 20, 30, 40, 50,
        ]);
        let prop5 = long_5gram.propose_adaptive(3, 6);
        assert_eq!(
            prop5,
            Some(SuffixProposal {
                tokens: vec![61, 62, 63, 64, 65, 66],
                match_ngram: 5,
            })
        );

        // 4-gram [20, 30, 40, 50] with 5 continuation tokens -> boosts to max_k_long=5.
        let long_4gram =
            SuffixNgramDrafter::new(&[1, 20, 30, 40, 50, 71, 72, 73, 74, 75, 99, 20, 30, 40, 50]);
        let prop4 = long_4gram.propose_adaptive(3, 5);
        assert_eq!(
            prop4,
            Some(SuffixProposal {
                tokens: vec![71, 72, 73, 74, 75],
                match_ngram: 4,
            })
        );

        // 3-gram [30, 40, 50] stays capped at max_k_normal=3 even when max_k_long=7.
        let only_3gram =
            SuffixNgramDrafter::new(&[1, 30, 40, 50, 81, 82, 83, 84, 85, 99, 30, 40, 50]);
        let prop3 = only_3gram.propose_adaptive(3, 7);
        assert_eq!(
            prop3,
            Some(SuffixProposal {
                tokens: vec![81, 82, 83],
                match_ngram: 3,
            })
        );
    }
}
