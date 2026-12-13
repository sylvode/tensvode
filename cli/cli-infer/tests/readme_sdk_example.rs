//! Verifies that the 5-task embedded Rust SDK code example in `README.md` compiles and passes.

#![allow(clippy::unwrap_used)]

use tensvode_core_types::{IsolationDomainId, RequestId};
use tensvode_decode_core::SamplingParams;
use tensvode_engine_sdk::{EvalInspectionApi, create_tier0_engine};
use tensvode_runtime_request::{
    ClassifyRequest, EmbedRequest, GenerateRequest, LengthOverflowPolicy, RedactRequest,
    RerankRequest, TagOverlapResolution, WindowScoreAggregation,
};

#[test]
fn readme_five_security_tasks_and_eval_inspection_api_work_end_to_end() {
    let engine = create_tier0_engine();
    let tenant_domain = IsolationDomainId::try_private(1001).unwrap();

    let gen_resp = engine
        .generate(&GenerateRequest {
            request_id: RequestId(1),
            domain: tenant_domain,
            prompt: b"ANALYZE_LOG: sshd root failure -> ".to_vec(),
            max_new_tokens: 8,
            sampling: SamplingParams {
                temperature: 0.0,
                ..SamplingParams::default()
            },
            stop_strings: vec!["</stop>".to_string()],
            draft_k: 2,
            overflow_policy: LengthOverflowPolicy::RejectOverflow,
            priority: 0,
        })
        .unwrap();
    assert!(gen_resp.generated_token_count > 0);

    let cls_resp = engine
        .classify(&ClassifyRequest {
            request_id: RequestId(2),
            payload: b"GET /../../etc/passwd HTTP/1.1\r\nAuthorization: Bearer AKIA123456".to_vec(),
            overflow_policy: LengthOverflowPolicy::SlidingWindowAggregate {
                window_tokens: 256,
                stride_tokens: 192,
                score_agg: WindowScoreAggregation::MaxAnomalyScore,
                tag_overlap: TagOverlapResolution::SensitiveUnion,
            },
        })
        .unwrap();
    assert!(cls_resp.anomaly_score.is_finite());

    let red_resp = engine
        .redact(&RedactRequest {
            request_id: RequestId(3),
            payload: "ALERT: detected leaked credential SECRET=prod_9981"
                .as_bytes()
                .to_vec(),
            as_utf8_text: true,
            mask_replacement: "[REDACTED]".to_string(),
            overflow_policy: LengthOverflowPolicy::default_for_security_scan(256),
        })
        .unwrap();
    for span in &red_resp.tagged_spans {
        assert!(span.byte_span.utf8_boundary_aligned);
    }

    let emb_resp = engine
        .embed(&EmbedRequest {
            request_id: RequestId(4),
            payload: b"CVE-2026-1024 pre-auth command injection".to_vec(),
            overflow_policy: LengthOverflowPolicy::RejectOverflow,
        })
        .unwrap();
    assert_eq!(emb_resp.embedding_space_id, "tv-sec-emb-v1");

    let rerank_resp = engine
        .rerank(&RerankRequest {
            request_id: RequestId(5),
            query: b"privilege escalation in linux kernel".to_vec(),
            candidates: vec![
                b"benign cron rotation log".to_vec(),
                b"local root exploit via netfilter UAF".to_vec(),
            ],
            overflow_policy: LengthOverflowPolicy::RejectOverflow,
        })
        .unwrap();
    assert_eq!(rerank_resp.ranked.len(), 2);

    let inspector = EvalInspectionApi::new(&engine, vec![0, 1], 64 * 1024).unwrap();
    let tap = inspector
        .capture_activations(b"probe sample", &[0], true)
        .unwrap();
    assert!(tap.final_norm_hidden.is_some());

    let _ = engine.shutdown().unwrap();
}
