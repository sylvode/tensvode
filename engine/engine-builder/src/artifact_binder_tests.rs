#![allow(clippy::unwrap_used)]

use std::fs;
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicU64, Ordering};

use tensvode_loader_gguf::{
    GGML_TYPE_F32, SyntheticQwen4Config, build_synthetic_sharded_qwen4_gguf,
};
use tensvode_model_ir::sha256_hex;

use super::{
    ArtifactReadiness, StrictArtifactBinder, bind_artifact_strict, inspect_artifact_strict,
};

static TEST_NONCE: AtomicU64 = AtomicU64::new(1);

fn unique_tmp(tag: &str) -> PathBuf {
    let n = TEST_NONCE.fetch_add(1, Ordering::Relaxed);
    let dir =
        std::env::temp_dir().join(format!("tensvode_a1_02_{tag}_{}_{}", std::process::id(), n));
    let _ = fs::remove_dir_all(&dir);
    fs::create_dir_all(&dir).unwrap();
    dir
}

fn serialize_f32_safetensors(tensors: &[(&str, &[usize], &[f32])]) -> Vec<u8> {
    let mut header = String::from("{");
    let mut payload = Vec::new();
    for (idx, (name, shape, values)) in tensors.iter().enumerate() {
        if idx > 0 {
            header.push(',');
        }
        let start = payload.len();
        for &v in *values {
            payload.extend_from_slice(&v.to_le_bytes());
        }
        let end = payload.len();
        let shape_str = shape
            .iter()
            .map(usize::to_string)
            .collect::<Vec<_>>()
            .join(",");
        header.push_str(&format!(
            "\"{name}\":{{\"dtype\":\"F32\",\"shape\":[{shape_str}],\"data_offsets\":[{start},{end}]}}"
        ));
    }
    header.push('}');
    let hb = header.as_bytes();
    let mut out = Vec::with_capacity(8 + hb.len() + payload.len());
    out.extend_from_slice(&(hb.len() as u64).to_le_bytes());
    out.extend_from_slice(hb);
    out.extend_from_slice(&payload);
    out
}

fn make_hf_tokenizer_json(vocab_size: usize) -> String {
    let mut vocab_entries = Vec::with_capacity(vocab_size);
    for i in 0..vocab_size {
        vocab_entries.push(format!("\"tok_{i}\":{i}"));
    }
    format!(
        "{{\"version\":\"1.0\",\"model\":{{\"type\":\"BPE\",\"vocab\":{{{}}},\"merges\":[]}},\"added_tokens\":[]}}",
        vocab_entries.join(",")
    )
}

fn build_valid_hf_fixture(dir: &Path) {
    let cfg = r#"{
        "model_type": "llama",
        "hidden_size": 8,
        "num_hidden_layers": 2,
        "vocab_size": 16,
        "max_position_embeddings": 2048
    }"#;
    fs::write(dir.join("config.json"), cfg).unwrap();
    fs::write(dir.join("tokenizer.json"), make_hf_tokenizer_json(16)).unwrap();
    fs::write(
        dir.join("tokenizer_config.json"),
        r#"{"chat_template":"{% for m in messages %}{{ m.content }}{% endfor %}"}"#,
    )
    .unwrap();

    let emb = vec![0.1_f32; 16 * 8];
    let l0 = vec![0.2_f32; 8 * 8];
    let l1 = vec![0.3_f32; 8 * 8];
    let norm = vec![1.0_f32; 8];

    let s1 = serialize_f32_safetensors(&[
        ("model.embed_tokens.weight", &[16, 8], &emb),
        ("model.layers.0.self_attn.q_proj.weight", &[8, 8], &l0),
    ]);
    let s2 = serialize_f32_safetensors(&[
        ("model.layers.1.self_attn.q_proj.weight", &[8, 8], &l1),
        ("model.norm.weight", &[8], &norm),
    ]);
    fs::write(dir.join("model-00001-of-00002.safetensors"), s1).unwrap();
    fs::write(dir.join("model-00002-of-00002.safetensors"), s2).unwrap();
    let idx = r#"{
        "weight_map": {
            "model.embed_tokens.weight": "model-00001-of-00002.safetensors",
            "model.layers.0.self_attn.q_proj.weight": "model-00001-of-00002.safetensors",
            "model.layers.1.self_attn.q_proj.weight": "model-00002-of-00002.safetensors",
            "model.norm.weight": "model-00002-of-00002.safetensors"
        }
    }"#;
    fs::write(dir.join("model.safetensors.index.json"), idx).unwrap();
}

#[test]
fn t_a1_02_pos() {
    let root = unique_tmp("pos");

    // 1. Multi-shard GGUF artifact binds EVERY shard & logical parameter with full SHA-256.
    let gguf_dir = root.join("qwen4_sharded");
    let cfg = SyntheticQwen4Config {
        expert_ggml_type: GGML_TYPE_F32,
        ..SyntheticQwen4Config::default()
    };
    let shards = build_synthetic_sharded_qwen4_gguf(&gguf_dir, &cfg).unwrap();
    assert_eq!(shards.len(), 2);

    let inspect_g = inspect_artifact_strict(&gguf_dir).unwrap();
    assert_eq!(inspect_g.readiness, ArtifactReadiness::Executable);
    assert_eq!(inspect_g.declared_context_len, Some(1_048_576));
    assert_eq!(inspect_g.runtime_context_budget, 1_048_576);
    assert_eq!(inspect_g.shards.len(), 2);
    assert_eq!(inspect_g.tokenizer_sha256.as_ref().unwrap().len(), 64);

    let bound_g = bind_artifact_strict(&gguf_dir).unwrap();
    assert_eq!(bound_g.readiness, ArtifactReadiness::Executable);
    assert_eq!(bound_g.shards.len(), 2);
    assert_eq!(bound_g.shards[0].sha256_hex.len(), 64);
    assert_eq!(bound_g.shards[1].sha256_hex.len(), 64);
    assert_ne!(bound_g.shards[0].sha256_hex, bound_g.shards[1].sha256_hex);
    assert_eq!(bound_g.tokenizer_sha256.len(), 64);
    assert!(!bound_g.tensors.is_empty());
    assert_eq!(bound_g.tensors.len(), bound_g.weight_bindings.len());

    // Modifying shard 1 (not shard 0!) MUST change aggregate_content_sha256.
    let orig_agg = bound_g.aggregate_content_sha256.clone();
    let mut s1_bytes = fs::read(&shards[1]).unwrap();
    let last = s1_bytes.len() - 1;
    s1_bytes[last] ^= 0x01;
    fs::write(&shards[1], &s1_bytes).unwrap();
    let bound_g2 = bind_artifact_strict(&gguf_dir).unwrap();
    assert_ne!(bound_g2.aggregate_content_sha256, orig_agg);

    // 2. Multi-shard SafeTensors HF artifact binds every logical parameter + real context.
    let hf_dir = root.join("hf_llama");
    fs::create_dir_all(&hf_dir).unwrap();
    build_valid_hf_fixture(&hf_dir);

    let inspect_h = inspect_artifact_strict(&hf_dir).unwrap();
    assert_eq!(inspect_h.readiness, ArtifactReadiness::Executable);
    assert_eq!(inspect_h.declared_context_len, Some(2048));
    assert_eq!(inspect_h.runtime_context_budget, 1_048_576);
    assert_eq!(inspect_h.shards.len(), 2);
    assert!(inspect_h.chat_template_sha256.is_some());

    let mut bound_h = bind_artifact_strict(&hf_dir).unwrap();
    assert_eq!(bound_h.readiness, ArtifactReadiness::Executable);
    assert_eq!(bound_h.declared_context_len, Some(2048));
    assert_eq!(bound_h.runtime_context_budget, 1_048_576);
    assert_eq!(bound_h.tensors.len(), 4);
    assert_eq!(
        bound_h.tensors["model.embed_tokens.weight"].dims,
        vec![16, 8]
    );
    assert_eq!(
        bound_h.tensors["model.embed_tokens.weight"].byte_len,
        16 * 8 * 4
    );
    bound_h.mark_validated().unwrap();
    assert_eq!(bound_h.readiness, ArtifactReadiness::Validated);

    let _ = fs::remove_dir_all(&root);
}

#[test]
fn t_a1_02_neg() {
    let root = unique_tmp("neg");

    // 1. Empty directory rejected for both inspect and bind.
    let empty_dir = root.join("empty");
    fs::create_dir_all(&empty_dir).unwrap();
    assert!(inspect_artifact_strict(&empty_dir).is_err());
    assert!(bind_artifact_strict(&empty_dir).is_err());

    // 2. Config-only directory returns MetadataOnly on inspect with exact declared_context_len
    //    (2048, NOT 1M!) and zero placeholder tensors, and is STRICTLY REJECTED on bind!
    let cfg_only = root.join("config_only");
    fs::create_dir_all(&cfg_only).unwrap();
    fs::write(
        cfg_only.join("config.json"),
        r#"{"model_type":"llama","hidden_size":8,"num_hidden_layers":2,"vocab_size":16,"max_position_embeddings":2048}"#,
    )
    .unwrap();
    let rep = inspect_artifact_strict(&cfg_only).unwrap();
    assert_eq!(rep.readiness, ArtifactReadiness::MetadataOnly);
    assert_eq!(rep.declared_context_len, Some(2048));
    assert_eq!(rep.runtime_context_budget, 1_048_576);
    assert!(rep.tensors.is_empty());
    assert!(bind_artifact_strict(&cfg_only).is_err());

    // 3. Missing shard rejected for both GGUF and SafeTensors.
    let gguf_missing = root.join("gguf_missing");
    let g_shards = build_synthetic_sharded_qwen4_gguf(
        &gguf_missing,
        &SyntheticQwen4Config {
            expert_ggml_type: GGML_TYPE_F32,
            ..SyntheticQwen4Config::default()
        },
    )
    .unwrap();
    fs::remove_file(&g_shards[1]).unwrap();
    assert!(bind_artifact_strict(&gguf_missing).is_err());

    let hf_missing = root.join("hf_missing");
    fs::create_dir_all(&hf_missing).unwrap();
    build_valid_hf_fixture(&hf_missing);
    fs::remove_file(hf_missing.join("model-00002-of-00002.safetensors")).unwrap();
    assert!(bind_artifact_strict(&hf_missing).is_err());

    // 4. Corrupt/truncated SafeTensors shard and overlapping tensor bounds rejected.
    let hf_trunc = root.join("hf_trunc");
    fs::create_dir_all(&hf_trunc).unwrap();
    build_valid_hf_fixture(&hf_trunc);
    let mut trunc_raw = fs::read(hf_trunc.join("model-00001-of-00002.safetensors")).unwrap();
    trunc_raw.truncate(trunc_raw.len() - 16);
    fs::write(hf_trunc.join("model-00001-of-00002.safetensors"), trunc_raw).unwrap();
    assert!(bind_artifact_strict(&hf_trunc).is_err());

    let hf_overlap = root.join("hf_overlap");
    fs::create_dir_all(&hf_overlap).unwrap();
    build_valid_hf_fixture(&hf_overlap);
    let bad_hdr = br#"{"model.embed_tokens.weight":{"dtype":"F32","shape":[16,8],"data_offsets":[0,512]},"model.layers.0.self_attn.q_proj.weight":{"dtype":"F32","shape":[8,8],"data_offsets":[256,512]}}"#;
    let mut bad_st = Vec::new();
    bad_st.extend_from_slice(&(bad_hdr.len() as u64).to_le_bytes());
    bad_st.extend_from_slice(bad_hdr);
    bad_st.extend_from_slice(&vec![0_u8; 512]);
    fs::write(hf_overlap.join("model-00001-of-00002.safetensors"), bad_st).unwrap();
    assert!(bind_artifact_strict(&hf_overlap).is_err());

    // 5. Wrong/swapped tokenizer (mismatched vocab AND mismatched expected digest) rejected.
    let hf_bad_tok = root.join("hf_bad_tok");
    fs::create_dir_all(&hf_bad_tok).unwrap();
    build_valid_hf_fixture(&hf_bad_tok);
    fs::write(
        hf_bad_tok.join("tokenizer.json"),
        make_hf_tokenizer_json(64),
    )
    .unwrap();
    assert!(bind_artifact_strict(&hf_bad_tok).is_err());

    let hf_swapped = root.join("hf_swapped");
    fs::create_dir_all(&hf_swapped).unwrap();
    build_valid_hf_fixture(&hf_swapped);
    let binder = StrictArtifactBinder::new().with_expected_tokenizer_sha256(sha256_hex(b"other"));
    assert!(binder.bind_artifact_strict(&hf_swapped).is_err());

    let _ = fs::remove_dir_all(&root);
}
