//! `tensvode-runtime-request` — Five security-domain inference task contracts and explicit
//! `LengthOverflowPolicy` forbidding silent prompt truncation.

use tensvode_core_types::{ByteSpan, IsolationDomainId, RequestId};
use tensvode_decode_core::{FinishReason, SamplingParams};

/// Aggregation rule across overlapping windows for `classify / score` on long security logs.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum WindowScoreAggregation {
    /// Security-conservative maximum anomaly score across windows.
    MaxAnomalyScore,
    /// Smooth log-sum-exp pooling across windows.
    LogSumExp,
}

/// Token-level conflict resolution across overlapping windows for `sequence_tag / redact`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum TagOverlapResolution {
    /// Security-first union: if ANY overlapping window tags a byte/token as sensitive (`tag!= 0`), redact it!
    SensitiveUnion,
    /// Choose prediction from the window where the token has maximum interior distance from window edges.
    MaxInteriorMargin,
}

/// Mandatory length overflow policy (zero silent truncation allowed).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum LengthOverflowPolicy {
    /// Fail fast with `CoreError::InputLengthExceeded { actual_tokens, max_window }`.
    /// Default for `generate`, `embed`, and `rerank`.
    RejectOverflow,
    /// Stride overlapping windows across arbitrary-length logs/payloads.
    /// Default for `classify/score` and `sequence_tag/redact`.
    SlidingWindowAggregate {
        window_tokens: usize,
        stride_tokens: usize,
        score_agg: WindowScoreAggregation,
        tag_overlap: TagOverlapResolution,
    },
    /// Caller-opted explicit truncation setting `truncated = true` and `effective_token_span` in response!
    ExplicitTruncate { max_tokens: usize, keep_head: bool },
}

impl LengthOverflowPolicy {
    #[must_use]
    pub const fn default_for_generate() -> Self {
        Self::RejectOverflow
    }

    #[must_use]
    pub const fn default_for_security_scan(max_window: usize) -> Self {
        let stride = if max_window > 4 {
            (max_window * 3) / 4
        } else {
            1
        };
        Self::SlidingWindowAggregate {
            window_tokens: max_window,
            stride_tokens: stride,
            score_agg: WindowScoreAggregation::MaxAnomalyScore,
            tag_overlap: TagOverlapResolution::SensitiveUnion,
        }
    }
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct TruncationReport {
    pub truncated: bool,
    pub original_tokens: usize,
    pub effective_token_span: (usize, usize),
    pub windows_evaluated: usize,
}

#[derive(Clone, Debug)]
pub struct GenerateRequest {
    pub request_id: RequestId,
    pub domain: IsolationDomainId,
    pub prompt: Vec<u8>,
    pub max_new_tokens: usize,
    pub sampling: SamplingParams,
    pub stop_strings: Vec<String>,
    pub draft_k: usize,
    pub overflow_policy: LengthOverflowPolicy,
    pub priority: u8,
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct GenerateResponse {
    pub request_id: RequestId,
    pub text: String,
    pub generated_token_count: usize,
    pub finish_reason: FinishReason,
    pub restored_prefix_tokens: usize,
    pub truncation: TruncationReport,
}

#[derive(Clone, Debug)]
pub struct ClassifyRequest {
    pub request_id: RequestId,
    pub payload: Vec<u8>,
    pub overflow_policy: LengthOverflowPolicy,
}

#[derive(Clone, Debug, PartialEq)]
pub struct ClassifyResponse {
    pub request_id: RequestId,
    pub predicted_label: usize,
    pub calibrated_probabilities: Vec<f32>,
    pub anomaly_score: f32,
    pub is_anomalous: bool,
    pub truncation: TruncationReport,
}

#[derive(Clone, Debug)]
pub struct RedactRequest {
    pub request_id: RequestId,
    pub payload: Vec<u8>,
    pub as_utf8_text: bool,
    pub mask_replacement: String,
    pub overflow_policy: LengthOverflowPolicy,
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct TaggedSpan {
    pub tag_id: usize,
    pub byte_span: ByteSpan,
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct RedactResponse {
    pub request_id: RequestId,
    pub tagged_spans: Vec<TaggedSpan>,
    pub redacted_text: Option<String>,
    pub truncation: TruncationReport,
}

#[derive(Clone, Debug)]
pub struct EmbedRequest {
    pub request_id: RequestId,
    pub payload: Vec<u8>,
    pub overflow_policy: LengthOverflowPolicy,
}

#[derive(Clone, Debug, PartialEq)]
pub struct EmbedResponse {
    pub request_id: RequestId,
    pub embedding_space_id: String,
    pub vector: Vec<f32>,
    pub truncation: TruncationReport,
}

#[derive(Clone, Debug)]
pub struct RerankRequest {
    pub request_id: RequestId,
    pub query: Vec<u8>,
    pub candidates: Vec<Vec<u8>>,
    pub overflow_policy: LengthOverflowPolicy,
}

#[derive(Clone, Debug, PartialEq)]
pub struct RerankItem {
    pub candidate_index: usize,
    pub relevance_score: f32,
}

#[derive(Clone, Debug, PartialEq)]
pub struct RerankResponse {
    pub request_id: RequestId,
    pub ranked: Vec<RerankItem>,
}
