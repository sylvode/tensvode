//! `tensvode-server-openai` — OpenAI-compatible `/v1/chat/completions`, `/v1/completions`,
//! `/v1/embeddings`, and `/v1/models` endpoints with tenant `IsolationDomainId` binding.

use tensvode_core_error::CoreResult;
use tensvode_core_types::{IsolationDomainId, RequestId};
use tensvode_decode_core::SamplingParams;
use tensvode_engine_core::TensvodeEngine;
use tensvode_runtime_request::{EmbedRequest, GenerateRequest, LengthOverflowPolicy};
use tensvode_server_stream::SseProducer;

#[must_use]
pub fn handle_openai_models_list(engine: &TensvodeEngine) -> String {
    let arch = &engine.model_config().arch_id;
    format!(
        r#"{{"object":"list","data":[{{"id":"{arch}","object":"model","owned_by":"sylvode-tensvode"}}]}}"#
    )
}

pub fn handle_chat_completions_sse(
    engine: &TensvodeEngine,
    prompt: &[u8],
    max_tokens: usize,
    sse: &SseProducer,
) -> CoreResult<String> {
    handle_chat_completions_sse_for_domain(
        engine,
        IsolationDomainId::authorized_public(),
        prompt,
        max_tokens,
        sse,
    )
}

pub fn handle_chat_completions_sse_for_domain(
    engine: &TensvodeEngine,
    domain: IsolationDomainId,
    prompt: &[u8],
    max_tokens: usize,
    sse: &SseProducer,
) -> CoreResult<String> {
    let payload = if prompt.is_empty() {
        b"ALERT".to_vec()
    } else {
        prompt.to_vec()
    };
    let req = GenerateRequest {
        request_id: RequestId(20),
        domain,
        prompt: payload,
        max_new_tokens: max_tokens.max(1),
        sampling: SamplingParams::default(),
        stop_strings: Vec::new(),
        draft_k: 0,
        overflow_policy: LengthOverflowPolicy::RejectOverflow,
        priority: 0,
    };
    let resp = engine.generate_with_callback(&req, sse.cancel_token(), |delta| {
        sse.push_sse_data(&format!(
            r#"{{"object":"chat.completion.chunk","choices":[{{"index":0,"delta":{{"content":{delta:?}}}}}]}}"#
        ))
    })?;
    let _ = sse.push_sse_data("[DONE]");
    Ok(resp.text)
}

pub fn handle_openai_completions_json(
    engine: &TensvodeEngine,
    domain: IsolationDomainId,
    prompt: &[u8],
    max_tokens: usize,
) -> CoreResult<String> {
    let payload = if prompt.is_empty() {
        b"ALERT".to_vec()
    } else {
        prompt.to_vec()
    };
    let req = GenerateRequest {
        request_id: RequestId(22),
        domain,
        prompt: payload,
        max_new_tokens: max_tokens.max(1),
        sampling: SamplingParams::default(),
        stop_strings: Vec::new(),
        draft_k: 0,
        overflow_policy: LengthOverflowPolicy::RejectOverflow,
        priority: 0,
    };
    let resp = engine.generate(&req)?;
    Ok(format!(
        r#"{{"object":"text_completion","choices":[{{"index":0,"text":{:?}}}],"usage":{{"completion_tokens":{}}}}}"#,
        resp.text, resp.generated_token_count
    ))
}

pub fn handle_openai_embeddings(engine: &TensvodeEngine, input: &[u8]) -> CoreResult<String> {
    let payload = if input.is_empty() {
        b"ALERT".to_vec()
    } else {
        input.to_vec()
    };
    let req = EmbedRequest {
        request_id: RequestId(21),
        payload,
        overflow_policy: LengthOverflowPolicy::RejectOverflow,
    };
    let resp = engine.embed(&req)?;
    Ok(format!(
        r#"{{"object":"list","embedding_space_id":"{}","dims":{}}}"#,
        resp.embedding_space_id,
        resp.vector.len()
    ))
}
