//! `tensvode-bench-model` — End-to-end 5-task (`generate`, `classify`, `redact`, `embed`, `rerank`)
//! forward & generation throughput evaluator across context lengths.

use std::time::Instant;
use tensvode_core_error::CoreResult;
use tensvode_core_types::{IsolationDomainId, RequestId};
use tensvode_decode_core::SamplingParams;
use tensvode_engine_sdk::create_tier0_engine;
use tensvode_model_core::HybridSecurityModel;
use tensvode_runtime_request::{
    ClassifyRequest, EmbedRequest, GenerateRequest, LengthOverflowPolicy, RedactRequest,
    RerankRequest,
};

#[derive(Clone, Debug, PartialEq)]
pub struct FiveTaskModelBenchReport {
    pub total_parameters: usize,
    pub generate_tok_per_sec: f64,
    pub classify_us: u64,
    pub redact_us: u64,
    pub embed_us: u64,
    pub rerank_us: u64,
}

#[must_use]
pub fn tier0_parameter_count() -> usize {
    let m = HybridSecurityModel::deterministic_tier0_fixture();
    m.collect_named_tensors()
        .iter()
        .map(|(_, _, v)| v.len())
        .sum()
}

pub fn bench_tier0_all_five_security_tasks(
    gen_tokens: usize,
) -> CoreResult<FiveTaskModelBenchReport> {
    let engine = create_tier0_engine();
    let total_parameters = tier0_parameter_count();

    let t_gen = Instant::now();
    let gen_resp = engine.generate(&GenerateRequest {
        request_id: RequestId(1),
        domain: IsolationDomainId::authorized_public(),
        prompt: b"ALERT sshd brute force".to_vec(),
        max_new_tokens: gen_tokens.max(1),
        sampling: SamplingParams::default(),
        stop_strings: Vec::new(),
        draft_k: 0,
        overflow_policy: LengthOverflowPolicy::RejectOverflow,
        priority: 0,
    })?;
    let gen_sec = t_gen.elapsed().as_secs_f64().max(1e-9);
    let generate_tok_per_sec = (gen_resp.generated_token_count as f64) / gen_sec;

    let t_cls = Instant::now();
    let _ = engine.classify(&ClassifyRequest {
        request_id: RequestId(2),
        payload: b"SELECT * FROM accounts WHERE 1=1 --".to_vec(),
        overflow_policy: LengthOverflowPolicy::default_for_security_scan(128),
    })?;
    let classify_us = t_cls.elapsed().as_micros().max(1) as u64;

    let t_red = Instant::now();
    let _ = engine.redact(&RedactRequest {
        request_id: RequestId(3),
        payload: b"Authorization: Bearer secret_api_key_99".to_vec(),
        as_utf8_text: true,
        mask_replacement: "[REDACTED]".to_string(),
        overflow_policy: LengthOverflowPolicy::default_for_security_scan(128),
    })?;
    let redact_us = t_red.elapsed().as_micros().max(1) as u64;

    let t_emb = Instant::now();
    let _ = engine.embed(&EmbedRequest {
        request_id: RequestId(4),
        payload: b"CVE-2026 kernel privilege escalation".to_vec(),
        overflow_policy: LengthOverflowPolicy::RejectOverflow,
    })?;
    let embed_us = t_emb.elapsed().as_micros().max(1) as u64;

    let t_rrk = Instant::now();
    let _ = engine.rerank(&RerankRequest {
        request_id: RequestId(5),
        query: b"unauthorized sudo escalation".to_vec(),
        candidates: vec![
            b"normal cron heartbeat".to_vec(),
            b"sudoers modified by uid 1004".to_vec(),
        ],
        overflow_policy: LengthOverflowPolicy::RejectOverflow,
    })?;
    let rerank_us = t_rrk.elapsed().as_micros().max(1) as u64;

    Ok(FiveTaskModelBenchReport {
        total_parameters,
        generate_tok_per_sec,
        classify_us,
        redact_us,
        embed_us,
        rerank_us,
    })
}

#[cfg(test)]
#[allow(clippy::unwrap_used)]
mod tests {
    use super::*;

    #[test]
    fn benchmarks_all_five_tier0_tasks_end_to_end() {
        let rep = bench_tier0_all_five_security_tasks(3).unwrap();
        assert!(rep.total_parameters > 100_000);
        assert!(rep.generate_tok_per_sec > 0.0);
        assert!(rep.classify_us >= 1 && rep.embed_us >= 1 && rep.rerank_us >= 1);
    }
}
