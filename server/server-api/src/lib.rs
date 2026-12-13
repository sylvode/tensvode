//! `tensvode-server-api` — Tensvode native security protocol handlers (`/v1/tv/classify`,
//! `/v1/tv/redact` with half-open `[start, end)` byte intervals, `/v1/tv/embed`, and `/v1/tv/rerank`).

use tensvode_core_error::{CoreError, CoreResult};
use tensvode_core_types::RequestId;
use tensvode_engine_core::TensvodeEngine;
use tensvode_runtime_request::{
    ClassifyRequest, EmbedRequest, LengthOverflowPolicy, RedactRequest, RerankRequest,
};

pub fn handle_tv_classify_json(engine: &TensvodeEngine, body: &[u8]) -> CoreResult<String> {
    let req = ClassifyRequest {
        request_id: RequestId(10),
        payload: body.to_vec(),
        overflow_policy: LengthOverflowPolicy::default_for_security_scan(128),
    };
    let resp = engine.classify(&req)?;
    Ok(format!(
        r#"{{"predicted_label":{},"anomaly_score":{:.6},"is_anomalous":{},"truncated":{},"windows":{}}}"#,
        resp.predicted_label,
        resp.anomaly_score,
        resp.is_anomalous,
        resp.truncation.truncated,
        resp.truncation.windows_evaluated
    ))
}

pub fn handle_tv_redact_json(engine: &TensvodeEngine, body: &[u8]) -> CoreResult<String> {
    let is_utf8 = std::str::from_utf8(body).is_ok();
    let req = RedactRequest {
        request_id: RequestId(11),
        payload: body.to_vec(),
        as_utf8_text: is_utf8,
        mask_replacement: "[REDACTED]".to_string(),
        overflow_policy: LengthOverflowPolicy::default_for_security_scan(128),
    };
    let resp = engine.redact(&req)?;
    let mut spans_json = String::from("[");
    for (i, sp) in resp.tagged_spans.iter().enumerate() {
        if i > 0 {
            spans_json.push(',');
        }
        spans_json.push_str(&format!(
            r#"{{"tag_id":{},"byte_start":{},"byte_end":{}}}"#,
            sp.tag_id, sp.byte_span.start, sp.byte_span.end
        ));
    }
    spans_json.push(']');
    Ok(format!(
        r#"{{"tagged_spans_count":{},"utf8_mode":{},"spans":{}}}"#,
        resp.tagged_spans.len(),
        is_utf8,
        spans_json
    ))
}

pub fn handle_tv_embed_json(engine: &TensvodeEngine, body: &[u8]) -> CoreResult<String> {
    let req = EmbedRequest {
        request_id: RequestId(12),
        payload: body.to_vec(),
        overflow_policy: LengthOverflowPolicy::RejectOverflow,
    };
    let resp = engine.embed(&req)?;
    let mut vec_json = String::from("[");
    for (i, &v) in resp.vector.iter().enumerate() {
        if i > 0 {
            vec_json.push(',');
        }
        vec_json.push_str(&format!("{v:.6}"));
    }
    vec_json.push(']');
    Ok(format!(
        r#"{{"embedding_space_id":"{}","dims":{},"vector":{}}}"#,
        resp.embedding_space_id,
        resp.vector.len(),
        vec_json
    ))
}

/// Parses newline-delimited `query\ncandidate_0\ncandidate_1...` security alerts and returns ranked candidate indices.
pub fn handle_tv_rerank_lines(engine: &TensvodeEngine, body: &[u8]) -> CoreResult<String> {
    let text = std::str::from_utf8(body)
        .map_err(|_| CoreError::InvalidLayout("rerank payload must be UTF-8 newline-separated"))?;
    let mut lines = text.lines().filter(|l| !l.is_empty());
    let query = lines
        .next()
        .ok_or(CoreError::InvalidLayout("rerank requires query on line 0"))?;
    let candidates: Vec<Vec<u8>> = lines.map(|l| l.as_bytes().to_vec()).collect();
    if candidates.is_empty() {
        return Err(CoreError::InvalidLayout(
            "rerank requires at least one candidate line",
        ));
    }
    let req = RerankRequest {
        request_id: RequestId(13),
        query: query.as_bytes().to_vec(),
        candidates,
        overflow_policy: LengthOverflowPolicy::RejectOverflow,
    };
    let resp = engine.rerank(&req)?;
    let mut arr = String::from("[");
    for (i, item) in resp.ranked.iter().enumerate() {
        if i > 0 {
            arr.push(',');
        }
        arr.push_str(&format!(
            r#"{{"candidate_index":{},"score":{:.6}}}"#,
            item.candidate_index, item.relevance_score
        ));
    }
    arr.push(']');
    Ok(format!(r#"{{"ranked":{arr}}}"#))
}
