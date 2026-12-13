//! `tensvode-runtime-admission` — Queue depth, memory headroom, and `LengthOverflowPolicy` admission gate.

use tensvode_core_error::{CoreError, CoreResult};
use tensvode_core_types::ByteSize;
use tensvode_runtime_request::{LengthOverflowPolicy, TruncationReport};
use tensvode_runtime_resource::MemoryBudgetLedger;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct AdmissionConfig {
    pub max_context_window: usize,
    pub max_queue_depth: usize,
    pub per_token_kv_bytes: usize,
}

impl Default for AdmissionConfig {
    fn default() -> Self {
        Self {
            max_context_window: 4096,
            max_queue_depth: 256,
            per_token_kv_bytes: 512,
        }
    }
}

/// Evaluates `LengthOverflowPolicy` on `token_len` against `max_context_window`, returning
/// either window slices `Vec<(start, end)>` + `TruncationReport` or `Err(CoreError::InputLengthExceeded)`.
pub fn plan_input_windows(
    token_len: usize,
    max_context_window: usize,
    reserved_gen_tokens: usize,
    policy: LengthOverflowPolicy,
) -> CoreResult<(Vec<(usize, usize)>, TruncationReport)> {
    if token_len == 0 {
        return Err(CoreError::InvalidLayout(
            "input token sequence cannot be empty",
        ));
    }
    let effective_cap = max_context_window
        .saturating_sub(reserved_gen_tokens)
        .max(1);

    if token_len <= effective_cap {
        return Ok((
            vec![(0, token_len)],
            TruncationReport {
                truncated: false,
                original_tokens: token_len,
                effective_token_span: (0, token_len),
                windows_evaluated: 1,
            },
        ));
    }

    match policy {
        LengthOverflowPolicy::RejectOverflow => Err(CoreError::InputLengthExceeded {
            actual_tokens: token_len,
            max_window: effective_cap,
        }),
        LengthOverflowPolicy::ExplicitTruncate {
            max_tokens,
            keep_head,
        } => {
            let keep = max_tokens.min(effective_cap).max(1).min(token_len);
            let span = if keep_head {
                (0, keep)
            } else {
                (token_len - keep, token_len)
            };
            Ok((
                vec![span],
                TruncationReport {
                    truncated: true,
                    original_tokens: token_len,
                    effective_token_span: span,
                    windows_evaluated: 1,
                },
            ))
        }
        LengthOverflowPolicy::SlidingWindowAggregate {
            window_tokens,
            stride_tokens,
            ..
        } => {
            let win = window_tokens.min(effective_cap).max(1);
            let stride = stride_tokens.max(1).min(win);
            let mut windows = Vec::new();
            let mut start = 0_usize;
            while start < token_len {
                let end = (start + win).min(token_len);
                windows.push((start, end));
                if end == token_len {
                    break;
                }
                start += stride;
            }
            let count = windows.len();
            Ok((
                windows,
                TruncationReport {
                    truncated: false,
                    original_tokens: token_len,
                    effective_token_span: (0, token_len),
                    windows_evaluated: count,
                },
            ))
        }
    }
}

pub fn check_queue_and_memory_admission(
    cfg: &AdmissionConfig,
    current_queue_depth: usize,
    required_new_tokens: usize,
    ledger: &MemoryBudgetLedger,
) -> CoreResult<()> {
    if current_queue_depth >= cfg.max_queue_depth {
        return Err(CoreError::ResourceExhausted("admission queue full"));
    }
    let needed = ByteSize(required_new_tokens.saturating_mul(cfg.per_token_kv_bytes));
    if ledger.available_bytes() < needed {
        return Err(CoreError::ResourceExhausted(
            "insufficient KV memory headroom for request admission",
        ));
    }
    Ok(())
}

#[cfg(test)]
#[allow(clippy::unwrap_used)]
mod tests {
    use super::*;
    use tensvode_runtime_request::{TagOverlapResolution, WindowScoreAggregation};

    #[test]
    fn admission_enforces_reject_truncate_and_sliding_window_overflow_policies() {
        assert!(plan_input_windows(120, 64, 0, LengthOverflowPolicy::RejectOverflow).is_err());
        let (wins, rep) = plan_input_windows(
            120,
            64,
            0,
            LengthOverflowPolicy::ExplicitTruncate {
                max_tokens: 48,
                keep_head: false,
            },
        )
        .unwrap();
        assert_eq!(wins, vec![(72, 120)]);
        assert!(rep.truncated);

        let (sw, srep) = plan_input_windows(
            100,
            64,
            0,
            LengthOverflowPolicy::SlidingWindowAggregate {
                window_tokens: 40,
                stride_tokens: 30,
                score_agg: WindowScoreAggregation::MaxAnomalyScore,
                tag_overlap: TagOverlapResolution::SensitiveUnion,
            },
        )
        .unwrap();
        assert_eq!(sw, vec![(0, 40), (30, 70), (60, 100)]);
        assert_eq!(srep.windows_evaluated, 3);
    }
}
