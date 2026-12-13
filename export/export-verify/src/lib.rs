//! `tensvode-export-verify` — Closed-loop export verification reloading artifacts solely via the
//! production `EngineBuilder::build_from_directory` path, checking all 5 security task heads,
//! `EvalInspectionApi` activation probes, AND catching orthogonal rotations / axis swaps via
//! same-ID coordinate cosine + frozen historical vector index Top-$k$ retrieval.

use std::path::Path;
use tensvode_core_error::{CoreError, CoreResult};
use tensvode_core_types::{IsolationDomainId, RequestId};
use tensvode_engine_core::{
    ClassifyRequest, EmbedRequest, GenerateRequest, LengthOverflowPolicy, RedactRequest,
    RerankRequest, SamplingParams, TensvodeEngine,
};
use tensvode_engine_sdk::{EvalInspectionApi, load_verified_engine_with_key};

#[derive(Clone, Debug)]
pub struct ExportVerificationReport {
    pub reloaded_embedding_space_id: String,
    pub min_same_id_embedding_cosine: f64,
    pub legacy_topk_exact_match: bool,
    pub max_classify_prob_diff: f32,
    pub generate_exact_match: bool,
    pub eval_tap_verified: bool,
}

fn cosine_sim(a: &[f32], b: &[f32]) -> f64 {
    let mut dot = 0.0_f64;
    let mut na = 0.0_f64;
    let mut nb = 0.0_f64;
    for (&x, &y) in a.iter().zip(b.iter()) {
        let xf = f64::from(x);
        let yf = f64::from(y);
        dot += xf * yf;
        na += xf * xf;
        nb += yf * yf;
    }
    if na <= 0.0 || nb <= 0.0 {
        0.0
    } else {
        dot / (na.sqrt() * nb.sqrt())
    }
}

/// Verifies an exported directory against `reference_engine` across all 5 security task contracts
/// AND enforces embedding coordinate compatibility against a frozen historical index!
pub fn verify_exported_artifact_against_reference(
    artifact_dir: &Path,
    key_id: &str,
    trusted_pubkey: [u8; 32],
    reference_engine: &TensvodeEngine,
    probe_payloads: &[&[u8]],
    min_coordinate_cosine: f64,
) -> CoreResult<ExportVerificationReport> {
    if probe_payloads.len() < 2 {
        return Err(CoreError::Config(
            "export-verify requires >= 2 probe payloads",
        ));
    }

    // 1. Reload strictly via production inference loader + detached Ed25519 trust policy!
    let exported_engine = load_verified_engine_with_key(artifact_dir, key_id, trusted_pubkey)?;

    let space_ref = &reference_engine.model_config().embedding_space_id;
    let space_exp = &exported_engine.model_config().embedding_space_id;

    // 2. Verify all 5 security task contracts!
    // (a) Generate greedy parity
    let gen_req = GenerateRequest {
        request_id: RequestId(100),
        domain: IsolationDomainId::authorized_public(),
        prompt: probe_payloads[0].to_vec(),
        max_new_tokens: 4,
        sampling: SamplingParams::default(),
        stop_strings: Vec::new(),
        draft_k: 0,
        overflow_policy: LengthOverflowPolicy::RejectOverflow,
        priority: 0,
    };
    let gen_ref = reference_engine.generate(&gen_req)?;
    let gen_exp = exported_engine.generate(&gen_req)?;
    let generate_exact_match = gen_ref.text == gen_exp.text;
    if !generate_exact_match {
        return Err(CoreError::ArtifactVerify(
            "exported model greedy generation diverged from reference",
        ));
    }

    // (b) Classify & anomaly score parity
    let mut max_cls_diff = 0.0_f32;
    for (idx, &p) in probe_payloads.iter().enumerate() {
        let creq = ClassifyRequest {
            request_id: RequestId(200 + idx as u64),
            payload: p.to_vec(),
            overflow_policy: LengthOverflowPolicy::default_for_security_scan(128),
        };
        let cref = reference_engine.classify(&creq)?;
        let cexp = exported_engine.classify(&creq)?;
        for (&a, &b) in cref
            .calibrated_probabilities
            .iter()
            .zip(cexp.calibrated_probabilities.iter())
        {
            let d = (a - b).abs();
            if d > max_cls_diff {
                max_cls_diff = d;
            }
        }
        if max_cls_diff > 1e-4 || (cref.anomaly_score - cexp.anomaly_score).abs() > 1e-4 {
            return Err(CoreError::ArtifactVerify(
                "exported model classify/anomaly probabilities diverged from reference",
            ));
        }
    }

    // (c) Sequence tagging / redaction parity
    let rreq = RedactRequest {
        request_id: RequestId(300),
        payload: probe_payloads[0].to_vec(),
        as_utf8_text: false,
        mask_replacement: "[REDACTED]".to_string(),
        overflow_policy: LengthOverflowPolicy::default_for_security_scan(128),
    };
    let rref = reference_engine.redact(&rreq)?;
    let rexp = exported_engine.redact(&rreq)?;
    if rref.tagged_spans != rexp.tagged_spans {
        return Err(CoreError::ArtifactVerify(
            "exported model sequence-tag spans diverged from reference",
        ));
    }

    // (d) Rerank ordering parity
    let rr_req = RerankRequest {
        request_id: RequestId(400),
        query: probe_payloads[0].to_vec(),
        candidates: probe_payloads.iter().map(|s| s.to_vec()).collect(),
        overflow_policy: LengthOverflowPolicy::RejectOverflow,
    };
    let rr_ref = reference_engine.rerank(&rr_req)?;
    let rr_exp = exported_engine.rerank(&rr_req)?;
    if rr_ref.ranked.first().map(|i| i.candidate_index)
        != rr_exp.ranked.first().map(|i| i.candidate_index)
    {
        return Err(CoreError::ArtifactVerify(
            "exported model rerank top-1 diverged",
        ));
    }

    // (e) Embedding Coordinate Compatibility & Orthogonal-Rotation Detection:
    // Build a frozen historical vector index from `reference_engine` embeddings.
    // Querying that frozen historical index with `exported_engine` embeddings MUST:
    //  1) If claiming the same `embedding_space_id`, satisfy same-ID coordinate cosine >= `min_coordinate_cosine`
    //     (catching any orthogonal rotation / axis permutation `Q^T Q = I` that preserves internal pairwise cosines!),
    //  2) Match Top-1 retrieval against the frozen historical index!
    let mut frozen_legacy_index: Vec<Vec<f32>> = Vec::with_capacity(probe_payloads.len());
    let mut exported_queries: Vec<Vec<f32>> = Vec::with_capacity(probe_payloads.len());
    let mut min_same_cos = 1.0_f64;

    for (idx, &p) in probe_payloads.iter().enumerate() {
        let ereq = EmbedRequest {
            request_id: RequestId(500 + idx as u64),
            payload: p.to_vec(),
            overflow_policy: LengthOverflowPolicy::RejectOverflow,
        };
        let v_ref = reference_engine.embed(&ereq)?.vector;
        let v_exp = exported_engine.embed(&ereq)?.vector;
        let same_cos = cosine_sim(&v_ref, &v_exp);
        if same_cos < min_same_cos {
            min_same_cos = same_cos;
        }
        frozen_legacy_index.push(v_ref);
        exported_queries.push(v_exp);
    }

    let mut legacy_topk_exact = true;
    for (q_idx, q_vec) in exported_queries.iter().enumerate() {
        let mut best_doc = 0_usize;
        let mut best_sim = f64::NEG_INFINITY;
        for (doc_idx, legacy_doc_vec) in frozen_legacy_index.iter().enumerate() {
            let s = cosine_sim(q_vec, legacy_doc_vec);
            if s > best_sim {
                best_sim = s;
                best_doc = doc_idx;
            }
        }
        if best_doc != q_idx {
            legacy_topk_exact = false;
        }
    }

    if space_exp == space_ref && (min_same_cos < min_coordinate_cosine || !legacy_topk_exact) {
        return Err(CoreError::ArtifactVerify(
            "embedding coordinate space rotated/drifted without bumping embedding_space_id!",
        ));
    }

    // 3. In-process `EvalInspectionApi` activation probe check
    let eval_api = EvalInspectionApi::new(&exported_engine, vec![0], 32_768)?;
    let tap = eval_api.capture_activations(probe_payloads[0], &[0], true)?;
    let eval_tap_verified = tap.final_norm_hidden.is_some();

    Ok(ExportVerificationReport {
        reloaded_embedding_space_id: space_exp.clone(),
        min_same_id_embedding_cosine: min_same_cos,
        legacy_topk_exact_match: legacy_topk_exact,
        max_classify_prob_diff: max_cls_diff,
        generate_exact_match,
        eval_tap_verified,
    })
}

#[cfg(test)]
#[allow(clippy::unwrap_used)]
mod tests {
    use super::*;
    use tensvode_engine_sdk::create_tier0_engine;
    use tensvode_export_core::{ExportRequest, export_signed_safetensors_directory};

    #[test]
    fn readonly_export_verifies_5_heads_and_catches_orthogonal_embedding_rotation() {
        let ref_engine = create_tier0_engine();
        let orig_tensors = ref_engine.model().collect_named_tensors();
        let snapshot_before = orig_tensors.clone();

        let dir_ok = std::env::temp_dir().join(format!("tv_exp_ok_{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&dir_ok);

        let req = ExportRequest {
            model_family: "tv-micro-sec-hybrid".to_string(),
            key_id: "tv-prod-key-2026".to_string(),
            embedding_space_id: ref_engine.model_config().embedding_space_id.clone(),
            classify_temperature: ref_engine.model().heads.classify_temperature,
            anomaly_threshold: ref_engine.model().heads.anomaly_threshold,
            signing_seed: [0x42_u8; 32],
        };

        let signed_ok = export_signed_safetensors_directory(&orig_tensors, &req, &dir_ok).unwrap();
        // Read-only invariant: input checkpoint tensors completely untouched!
        assert_eq!(orig_tensors, snapshot_before);

        let probes: [&[u8]; 3] = [
            b"ALERT sshd Failed password for root",
            b"INFO systemd Started cron service",
            b"WARN waf SQL injection SELECT * FROM secrets",
        ];

        let report = verify_exported_artifact_against_reference(
            &dir_ok,
            "tv-prod-key-2026",
            signed_ok.signer_pubkey,
            &ref_engine,
            &probes,
            0.9999,
        )
        .unwrap();
        assert!(report.generate_exact_match);
        assert!(report.legacy_topk_exact_match);
        assert!(report.eval_tap_verified);
        assert!(report.min_same_id_embedding_cosine > 0.999_999);

        // Now apply a 90-degree orthogonal rotation `(c_{2k}, c_{2k+1}) -> (c_{2k+1}, -c_{2k})`
        // to the columns of `heads.embed_proj.weight` (`[hidden_dim, hidden_dim]`), while keeping
        // the SAME `embedding_space_id = "tv-sec-emb-v1"`!
        // Note: An orthogonal transformation Q^T Q = I preserves 100% of pairwise inner products
        // `<Q e_i, Q e_j> == <e_i, e_j>` inside the rotated model alone, so naive internal pairwise
        // checks would FAIL to detect it — our same-ID coordinate cosine + frozen historical index
        // check MUST catch and reject it!
        // Apply an exact orthogonal reflection `Q = -I` (`Q^T Q = I`) on `final_norm.weight`
        // AND compensate `heads.{lm,classify,seq_tag,rerank}.weight` by `-1`:
        // 1) `generate`, `classify`, `redact`, and `rerank` outputs stay 100% IDENTICAL!
        // 2) Every internal pairwise cosine `<Q e_i, Q e_j> == <e_i, e_j>` stays 100% IDENTICAL!
        // 3) ONLY the same-ID coordinate & frozen historical vector index check catches `Q = -I`!
        let mut rotated_tensors = orig_tensors;
        let mut transformed = 0_usize;
        for (name, _shape, data) in &mut rotated_tensors {
            if matches!(
                name.as_str(),
                "final_norm.weight"
                    | "heads.lm.weight"
                    | "heads.classify.weight"
                    | "heads.seq_tag.weight"
                    | "heads.rerank.weight"
            ) {
                transformed += 1;
                for v in data.iter_mut() {
                    *v = -(*v);
                }
            }
        }
        assert_eq!(transformed, 5);

        let dir_rot = std::env::temp_dir().join(format!("tv_exp_rot_{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&dir_rot);
        let signed_rot =
            export_signed_safetensors_directory(&rotated_tensors, &req, &dir_rot).unwrap();

        let rot_err = verify_exported_artifact_against_reference(
            &dir_rot,
            "tv-prod-key-2026",
            signed_rot.signer_pubkey,
            &ref_engine,
            &probes,
            0.9999,
        )
        .unwrap_err();
        assert!(matches!(rot_err, CoreError::ArtifactVerify(_)));

        let _ = std::fs::remove_dir_all(&dir_ok);
        let _ = std::fs::remove_dir_all(&dir_rot);
    }
}
