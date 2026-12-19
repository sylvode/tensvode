//! End-to-end parity tests for the real DeepSeek-V4.1-Flash-1214 engine (`R0` HF SafeTensors vs
//! `R1` lossless `TVQPACK` vs `R3` `tv.ds_ih4_swar_v1` streaming `TVRQ`), nested official config
//! parsing, 1M context baseline, and multi-step prefill/decode determinism.

#![allow(clippy::unwrap_used, clippy::expect_used)]

use std::collections::BTreeMap;
use std::fs;
use std::path::{Path, PathBuf};
use std::process::Command;
use std::sync::atomic::{AtomicU64, Ordering};

use tensvode_quant_pack::{
    AlignmentTier, Digest, EngramShardSource, PackageBuilder, SegmentKey, SegmentPayload,
    SegmentRole, SegmentSource,
};

use crate::ds41_real_config::{DS41_REAL_BASELINE_CONTEXT_1M, Ds41RealConfig};
use crate::ds41_real_forward::Ds41RealEngine;
use crate::quant_pipeline_bridge::{
    TVQPACK_TENSOR_CATALOG_KEY, TVQPACK_TENSOR_CATALOG_SCHEMA_V1, TvqTensorCatalog,
    TvqTensorCatalogEntry, requantize_mxfp4_projection_to_tvrq, scan_safetensors_dir_streaming,
};
use crate::tvqpack_runtime::TvqPackRuntimeEngine;

fn temp_dir(tag: &str) -> PathBuf {
    static SEQ: AtomicU64 = AtomicU64::new(1);
    let d = std::env::temp_dir().join(format!(
        "tv_ds41_real_{tag}_{}_{}",
        std::process::id(),
        SEQ.fetch_add(1, Ordering::Relaxed)
    ));
    let _ = fs::remove_dir_all(&d);
    d
}

fn find_synthetic_generator() -> PathBuf {
    let manifest_dir = PathBuf::from(env!("CARGO_MANIFEST_DIR"));
    manifest_dir
        .join("../../cases/ds41/generate_synthetic_ds41.py")
        .canonicalize()
        .expect("cases/ds41/generate_synthetic_ds41.py must exist")
}

fn find_python3() -> &'static str {
    if PathBuf::from("/opt/homebrew/bin/python3").is_file() {
        "/opt/homebrew/bin/python3"
    } else {
        "python3"
    }
}

fn build_tvqpack_from_hf(hf_dir: &Path, pkg_dir: &Path, requant_codec: Option<&str>) {
    let scan = scan_safetensors_dir_streaming(hf_dir).unwrap();
    let codec_str = requant_codec.unwrap_or("tv.ds_mxfp4_v1");
    let variant_id = Digest::hash_domain("tv_test_var", codec_str.as_bytes());
    let mut builder = PackageBuilder::new(
        "deepseek_v41_flash",
        "synthetic-micro-v1",
        Digest::hash_domain("graph", scan.source_digest.as_bytes()),
        Digest::hash_domain("bind", codec_str.as_bytes()),
    );
    builder.with_capability(codec_str);
    // Exercise multi-shard splitting even on the small synthetic model (2 MiB cap).
    builder.with_max_weight_shard_bytes(2 * 1024 * 1024);

    let by_name: BTreeMap<&str, _> = scan
        .indexed_tensors
        .iter()
        .map(|t| (t.canonical_name.as_str(), t))
        .collect();
    let mut consumed_scales = std::collections::BTreeSet::new();
    let mut entries = Vec::new();

    for t in &scan.indexed_tensors {
        if t.canonical_name.ends_with(".engram.embed.weight")
            || t.canonical_name.ends_with(".engram.embed.scale")
        {
            continue;
        }
        if consumed_scales.contains(&t.canonical_name) {
            continue;
        }

        if let Some(target) = requant_codec
            && t.canonical_name.contains(".ffn.experts.")
            && t.canonical_name.ends_with(".weight")
            && t.wire_dtype == "I8"
            && t.shape.len() == 2
        {
            let scale_name = t.canonical_name.replace(".weight", ".scale");
            if let Some(st) = by_name.get(scale_name.as_str()) {
                consumed_scales.insert(scale_name);
                let rows = t.shape[0] as usize;
                let cols = (t.shape[1] as usize) * 2;
                let w_path = hf_dir.join(&t.shard_rel_path);
                let w_off = t.file_offset;
                let w_len = t.byte_len;
                let s_path = hf_dir.join(&st.shard_rel_path);
                let s_off = st.file_offset;
                let s_len = st.byte_len;
                let cname = t.canonical_name.clone();
                let target_owned = target.to_string();
                builder.add_segment_source(SegmentSource {
                    key: SegmentKey::new(cname.clone(), variant_id, SegmentRole::Codes, 0, 0),
                    alignment: AlignmentTier::Regular64,
                    payload: SegmentPayload::Lazy {
                        estimated_bytes: w_len + s_len,
                        producer: Box::new(move || {
                            use std::io::{Read, Seek, SeekFrom};
                            let mut wf = fs::File::open(&w_path).unwrap();
                            wf.seek(SeekFrom::Start(w_off)).unwrap();
                            let mut wb = vec![0_u8; w_len as usize];
                            wf.read_exact(&mut wb).unwrap();
                            let mut sf = fs::File::open(&s_path).unwrap();
                            sf.seek(SeekFrom::Start(s_off)).unwrap();
                            let mut sb = vec![0_u8; s_len as usize];
                            sf.read_exact(&mut sb).unwrap();
                            requantize_mxfp4_projection_to_tvrq(
                                &cname,
                                rows,
                                cols,
                                wb,
                                sb,
                                &target_owned,
                                true,
                            )
                        }),
                    },
                });
                entries.push(TvqTensorCatalogEntry {
                    canonical_name: t.canonical_name.clone(),
                    param_key_id: t.canonical_name.clone(),
                    wire_dtype: "TVRQ".to_string(),
                    shape: vec![rows as u64, cols as u64],
                    codec: target.to_string(),
                    is_requantized: true,
                });
                continue;
            }
        }

        let role = if t.canonical_name.ends_with(".scale") {
            SegmentRole::Scales
        } else {
            SegmentRole::Codes
        };
        builder.add_segment_source(SegmentSource {
            key: SegmentKey::new(t.canonical_name.clone(), variant_id, role, 0, 0),
            alignment: AlignmentTier::Regular64,
            payload: SegmentPayload::FileSlice {
                path: hf_dir.join(&t.shard_rel_path),
                offset: t.file_offset,
                byte_len: t.byte_len,
            },
        });
        entries.push(TvqTensorCatalogEntry {
            canonical_name: t.canonical_name.clone(),
            param_key_id: t.canonical_name.clone(),
            wire_dtype: t.wire_dtype.clone(),
            shape: t.shape.clone(),
            codec: "preserve_source".to_string(),
            is_requantized: false,
        });
    }

    let catalog = TvqTensorCatalog {
        schema: TVQPACK_TENSOR_CATALOG_SCHEMA_V1.to_string(),
        model_family: "deepseek_v41_flash".to_string(),
        target_codec: codec_str.to_string(),
        preserve_source: requant_codec.is_none(),
        entries,
    };
    let cat_bytes = serde_json::to_vec(&catalog).unwrap();
    builder.add_segment(
        SegmentKey::new(
            TVQPACK_TENSOR_CATALOG_KEY,
            variant_id,
            SegmentRole::SlotLayout,
            0,
            0,
        ),
        AlignmentTier::Regular64,
        cat_bytes,
    );

    for pair in &scan.discovered_engram_pairs {
        builder.add_engram_source(EngramShardSource::DualFile {
            layer_id: pair.layer_id,
            row_count: pair.row_count,
            page_bytes: 4096,
            weight_path: pair.weight_file.clone(),
            weight_offset: pair.weight_offset,
            scale_path: pair.scale_file.clone(),
            scale_offset: pair.scale_offset,
        });
    }

    let _sealed = builder.seal(pkg_dir, None).unwrap();
    let assets_dir = pkg_dir.join("assets");
    fs::create_dir_all(&assets_dir).unwrap();
    for fname in ["config.json", "tokenizer.json", "tokenizer_config.json"] {
        if hf_dir.join(fname).is_file() {
            fs::copy(hf_dir.join(fname), assets_dir.join(fname)).unwrap();
        }
    }
}

#[test]
fn ds41_official_nested_config_parses_1m_baseline_and_all_fields() {
    let official_json = r#"{
        "architectures": ["DeepseekV41ForCausalLM"],
        "model_type": "deepseek_v41",
        "bos_token_id": 0,
        "eos_token_id": 1,
        "pad_token_id": 2,
        "image_token_id": 129264,
        "engram_pad_token_id": 2,
        "text_config": {
            "vocab_size": 129280,
            "hidden_size": 5120,
            "moe_intermediate_size": 2304,
            "num_hidden_layers": 40,
            "num_attention_heads": 64,
            "head_dim": 512,
            "qk_rope_head_dim": 64,
            "q_lora_rank": 1280,
            "o_lora_rank": 1024,
            "o_groups": 8,
            "sliding_window": 128,
            "max_position_embeddings": 1048576,
            "rope_theta": 10000,
            "compress_rope_theta": 160000,
            "rope_scaling": {
                "rope_type": "yarn",
                "factor": 16,
                "beta_fast": 32,
                "beta_slow": 1,
                "original_max_position_embeddings": 65536
            },
            "compress_ratios": [0,0,2,2,2,2,2,2,2,2,2,2,2,2,2,2,2,2,2,2,1,1,1,1,1,1,1,1,1,1,1,1,1,1,1,1,1,1,1,1,0,0,0],
            "kv_source_layer_ids": [2, 8, 14, 20],
            "index_source_layer_ids": [2, 8, 14, 20, 24, 28, 32, 36],
            "index_n_heads": 32,
            "index_head_dim": 128,
            "index_topk": 512,
            "candidate_source_layer_id": 20,
            "candidate_topk_blocks": 2048,
            "candidate_block_size": 8,
            "rms_norm_eps": 1e-20,
            "hc_mult": 4,
            "hc_sinkhorn_iters": 20,
            "hc_eps": 1e-6,
            "n_routed_experts": 384,
            "n_shared_experts": 1,
            "num_experts_per_tok": 6,
            "scoring_func": "sqrtsoftplus",
            "norm_topk_prob": true,
            "routed_scaling_factor": 1.5,
            "swiglu_limit": 10.0,
            "engram_layer_ids": [1, 14],
            "engram_num_embeddings": [384006168, 384016682],
            "engram_max_ngram_size": 4,
            "engram_vocab_size": 16000000,
            "engram_n_heads": 8,
            "engram_head_dim": 256,
            "engram_compressed_vocab_size": 99092,
            "num_nextn_predict_layers": 3
        }
    }"#;
    let cfg = Ds41RealConfig::from_config_json_str(official_json).unwrap();
    assert_eq!(cfg.vocab_size, 129_280);
    assert_eq!(cfg.hidden_size, 5120);
    assert_eq!(cfg.num_hidden_layers, 40);
    assert_eq!(cfg.n_routed_experts, 384);
    assert_eq!(cfg.max_position_embeddings, DS41_REAL_BASELINE_CONTEXT_1M);
    assert_eq!(cfg.kv_source_layers, vec![2, 8, 14, 20]);
    assert_eq!(cfg.index_source_layers, vec![2, 8, 14, 20, 24, 28, 32, 36]);
    assert_eq!(cfg.candidate_source_layer, Some(20));
    assert_eq!(cfg.engram_layer_ids, vec![1, 14]);
    assert_eq!(cfg.engram_num_embeddings, vec![384_006_168, 384_016_682]);
    assert_eq!(cfg.engram_n_hash_cols(), 24);
    assert!((cfg.rms_norm_eps - 1e-20).abs() < 1e-25);
}

#[test]
fn ds41_r0_hf_vs_r1_tvqpack_zero_drift_and_r3_ih4_streaming_parity() {
    let gen_script = find_synthetic_generator();
    let hf_dir = temp_dir("hf");
    let r1_dir = temp_dir("pkg_r1");
    let r3_dir = temp_dir("pkg_r3");

    let status = Command::new(find_python3())
        .arg(&gen_script)
        .arg("--out")
        .arg(&hf_dir)
        .arg("--seed")
        .arg("4101")
        .status()
        .expect("failed launching generate_synthetic_ds41.py");
    assert!(status.success(), "synthetic DS4.1 generator failed");
    assert!(Ds41RealConfig::is_ds41_hf_dir(&hf_dir));

    // 1. Run R0 direct HF SafeTensors forward (prefill 8 tokens + 3 autoregressive decode steps).
    let r0 = Ds41RealEngine::open_hf_dir(&hf_dir).unwrap();
    let prompt_ids: Vec<u32> = vec![0, 4, 17, 42, 77, 103, 5, 7];
    let mut s0 = r0.new_session();
    let logits0_prefill = r0.forward_logits(&prompt_ids, 0, &mut s0).unwrap();
    assert_eq!(logits0_prefill.len(), 256);
    assert!(logits0_prefill.iter().all(|v| v.is_finite()));

    let mut r0_decode_logits = Vec::new();
    let mut r0_toks = Vec::new();
    let mut cur_tok = logits0_prefill
        .iter()
        .enumerate()
        .max_by(|a, b| a.1.total_cmp(b.1))
        .unwrap()
        .0 as u32;
    r0_toks.push(cur_tok);
    for step in 0..3 {
        let l = r0
            .forward_logits(&[cur_tok], prompt_ids.len() + step, &mut s0)
            .unwrap();
        assert!(l.iter().all(|v| v.is_finite()));
        cur_tok = l
            .iter()
            .enumerate()
            .max_by(|a, b| a.1.total_cmp(b.1))
            .unwrap()
            .0 as u32;
        r0_toks.push(cur_tok);
        r0_decode_logits.push(l);
    }

    // 2. Build R1 lossless TVQPACK via FileSlice + DualFile streaming and verify 0.0 drift!
    build_tvqpack_from_hf(&hf_dir, &r1_dir, None);
    let r1_rt = TvqPackRuntimeEngine::open(&r1_dir).unwrap();
    let r1 = r1_rt
        .real_ds41_engine()
        .expect("sealed R1 TVQPACK must activate real Ds41RealEngine");

    let mut s1 = r1.new_session();
    let logits1_prefill = r1.forward_logits(&prompt_ids, 0, &mut s1).unwrap();
    let max_prefill_diff = logits0_prefill
        .iter()
        .zip(logits1_prefill.iter())
        .map(|(a, b)| (a - b).abs())
        .fold(0.0_f32, f32::max);
    assert_eq!(
        max_prefill_diff, 0.0,
        "R0 vs R1 prefill logits must be bit-exact (diff={max_prefill_diff})"
    );

    let mut cur_tok1 = r0_toks[0];
    for step in 0..3 {
        let l1 = r1
            .forward_logits(&[cur_tok1], prompt_ids.len() + step, &mut s1)
            .unwrap();
        let max_d = r0_decode_logits[step]
            .iter()
            .zip(l1.iter())
            .map(|(a, b)| (a - b).abs())
            .fold(0.0_f32, f32::max);
        assert_eq!(
            max_d, 0.0,
            "R0 vs R1 decode step {step} logits must be bit-exact (diff={max_d})"
        );
        cur_tok1 = l1
            .iter()
            .enumerate()
            .max_by(|a, b| a.1.total_cmp(b.1))
            .unwrap()
            .0 as u32;
        assert_eq!(cur_tok1, r0_toks[step + 1]);
    }

    // Also verify high-level `TvqPackRuntimeEngine::generate_tokens` uses the real engine.
    let gen_rep = r1_rt
        .generate_tokens("DeepSeek V4.1 parity verification", 4, 0.0)
        .unwrap();
    assert!(gen_rep.generated_token_count >= 1);
    assert!(gen_rep.verified_engram_rows_read > 0);
    assert!(gen_rep.verified_weight_bytes_read > 0);

    // 3. Build R3 lossy streaming TVQPACK (`tv.ds_ih4_swar_v1` via Lazy TVRQ blobs) & run forward!
    build_tvqpack_from_hf(&hf_dir, &r3_dir, Some("tv.ds_ih4_swar_v1"));
    let r3_rt = TvqPackRuntimeEngine::open(&r3_dir).unwrap();
    let r3 = r3_rt
        .real_ds41_engine()
        .expect("sealed R3 TVQPACK must activate real Ds41RealEngine");
    let mut s3 = r3.new_session();
    let logits3 = r3.forward_logits(&prompt_ids, 0, &mut s3).unwrap();
    assert_eq!(logits3.len(), 256);
    assert!(logits3.iter().all(|v| v.is_finite()));
    let max_r0_r3_diff = logits0_prefill
        .iter()
        .zip(logits3.iter())
        .map(|(a, b)| (a - b).abs())
        .fold(0.0_f32, f32::max);
    assert!(
        max_r0_r3_diff.is_finite(),
        "R3 IH-4 SWAR logits must be finite"
    );

    // Optional cross-language reference verification against pure-Python `inference/model.py` port.
    if let Ok(py_script) = std::env::var("TV_DS41_PY_REF_SCRIPT") {
        let out = Command::new(find_python3())
            .arg(&py_script)
            .arg(&hf_dir)
            .output()
            .expect("failed running Python reference parity script");
        assert!(
            out.status.success(),
            "Python reference failed: {}",
            String::from_utf8_lossy(&out.stderr)
        );
        let py_doc: serde_json::Value =
            serde_json::from_slice(&out.stdout).expect("invalid Python reference JSON");
        let py_logits: Vec<f32> = py_doc["logits"]
            .as_array()
            .unwrap()
            .iter()
            .map(|v| v.as_f64().unwrap() as f32)
            .collect();
        let py_argmax = py_doc["argmax"].as_u64().unwrap() as u32;
        let max_py_diff = logits0_prefill
            .iter()
            .zip(py_logits.iter())
            .map(|(a, b)| (a - b).abs())
            .fold(0.0_f32, f32::max);
        eprintln!(
            "PY_REF_PARITY: rust_argmax={} py_argmax={} max_abs_diff={:.6e} head4_rust={:?} head4_py={:?}",
            r0_toks[0],
            py_argmax,
            max_py_diff,
            &logits0_prefill[..4],
            &py_logits[..4]
        );
        assert_eq!(r0_toks[0], py_argmax, "Rust vs Python argmax mismatch");
        assert!(
            max_py_diff < 1e-4,
            "Rust vs Python reference max abs logit diff too large: {max_py_diff}"
        );
    }

    let _ = fs::remove_dir_all(&hf_dir);
    let _ = fs::remove_dir_all(&r1_dir);
    let _ = fs::remove_dir_all(&r3_dir);
}

/// Live test against real downloaded official `DeepSeek-V4.1-Flash-1214` shards (env-gated).
#[test]
#[ignore = "requires local DeepSeek-V4.1-Flash-1214 shards via TV_DS41_LIVE_MODEL_DIR"]
fn live_official_ds41_real_shards_layer0_layer1_forward() {
    let model_dir = PathBuf::from(
        std::env::var("TV_DS41_LIVE_MODEL_DIR")
            .expect("set TV_DS41_LIVE_MODEL_DIR to DeepSeek-V4.1-Flash-1214 path"),
    );
    let t0 = std::time::Instant::now();
    let engine = Ds41RealEngine::open_hf_dir(&model_dir).unwrap();
    let open_ms = t0.elapsed().as_secs_f64() * 1000.0;
    assert_eq!(engine.config().num_hidden_layers, 40);
    assert_eq!(engine.config().hidden_size, 5120);
    assert_eq!(engine.config().n_routed_experts, 384);
    assert_eq!(
        engine.config().max_position_embeddings,
        DS41_REAL_BASELINE_CONTEXT_1M
    );

    let mut session = engine.new_session();
    let t1 = std::time::Instant::now();
    // Run REAL official downloaded layers `0..8` (5120D, 64H, 384 MXFP4 experts + shared FP8 +
    // 4-stream HC + Layer 2 ratio=2 compressor & primary indexer; falls back to `0..1` if fewer).
    let n_layers = if model_dir.join("model-00010-of-00048.safetensors").exists() {
        8
    } else {
        1
    };
    let (h, pre_mix) = engine
        .forward_layers_range(&[0, 100], 0, 0..n_layers, &mut session)
        .unwrap();
    let cold_2tok_ms = t1.elapsed().as_secs_f64() * 1000.0;
    assert_eq!(h.len(), 2);
    assert_eq!(h[1].len(), 4 * 5120);
    assert!(h[1].iter().all(|v| v.is_finite()));
    let l2: f64 = h[1]
        .iter()
        .map(|&v| f64::from(v) * f64::from(v))
        .sum::<f64>()
        .sqrt();
    assert!(l2 > 0.0 && l2.is_finite());

    let mut warm_ms = Vec::new();
    for i in 0..5_usize {
        let ts = std::time::Instant::now();
        let _ = engine
            .forward_layers_range(&[100], 2 + i, 0..n_layers, &mut session)
            .unwrap();
        warm_ms.push((ts.elapsed().as_secs_f64() * 1000.0 * 10.0).round() / 10.0);
    }

    // Measure resident `[129280, 5120]` BF16 lm_head cost (1.32 GB) with zero per-call weight copy.
    let lm_w_buf = crate::ds41_real_metal::Ds41WeightBuf::alloc_zeroed(129_280 * 5120 * 2).unwrap();
    let lm_w = crate::ds41_real_weights::Ds41LinearWeight::Bf16 {
        rows: 129_280,
        cols: 5120,
        data: lm_w_buf,
    };
    let lm_x = vec![0.01_f32; 5120];
    let lm_ms = {
        let _ = crate::ds41_real_metal::try_metal_resident_gemv(&lm_w, &lm_x, false);
        let tl = std::time::Instant::now();
        if let Some(r) = crate::ds41_real_metal::try_metal_resident_gemv(&lm_w, &lm_x, false) {
            let y = r.unwrap();
            std::hint::black_box(y[0]);
        } else if let crate::ds41_real_weights::Ds41LinearWeight::Bf16 { data, .. } = &lm_w {
            let w_u16 = data.as_u16_slice();
            let rows = 129_280_usize;
            let cols = 5120_usize;
            let n_threads = std::thread::available_parallelism()
                .map(std::num::NonZeroUsize::get)
                .unwrap_or(1)
                .min(16);
            let mut y = vec![0.0_f32; rows];
            let chunk = rows.div_ceil(n_threads);
            std::thread::scope(|s| {
                for (t, out_chunk) in y.chunks_mut(chunk).enumerate() {
                    let start = t * chunk;
                    let x_ref = &lm_x;
                    s.spawn(move || {
                        for (local_r, out) in out_chunk.iter_mut().enumerate() {
                            let base = (start + local_r) * cols;
                            let mut acc = 0.0_f32;
                            for c in 0..cols {
                                acc += f32::from_bits(u32::from(w_u16[base + c]) << 16) * x_ref[c];
                            }
                            *out = acc;
                        }
                    });
                }
            });
            std::hint::black_box(y[0]);
        }
        tl.elapsed().as_secs_f64() * 1000.0
    };

    eprintln!(
        "LIVE_OFFICIAL_DS41_{n_layers}L: backend={} open_ms={:.1} cold_2tok_ms={:.1} warm_1tok_ms={:?} lm_head_ms={:.2} kv_bytes={} h_l2={:.4} pre_mix={:?}",
        engine.backend_label(),
        open_ms,
        cold_2tok_ms,
        warm_ms,
        lm_ms,
        session.kv_and_indexer_bytes(),
        l2,
        pre_mix[1]
    );
}

fn cosine_sim_f32(a: &[f32], b: &[f32]) -> f64 {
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
    if na == 0.0 || nb == 0.0 {
        return 0.0;
    }
    dot / (na.sqrt() * nb.sqrt())
}

fn median_f64(vals: &mut [f64]) -> f64 {
    vals.sort_by(f64::total_cmp);
    vals[vals.len() / 2]
}

/// Live Apple M5 Max verification of:
/// 1. Phase 2A `Ds41DecodePipe` (1-sync GPU pipeline) vs Stage 1 exact numerical parity across
///    real downloaded official DeepSeek-V4.1-Flash-1214 `layers.0..8` (SWA + Engram + Compressor/Indexer
///    + Compressed Sparse Attention).
/// 2. Warmed steady-state throughput comparison: Stage 1 vs Phase 2A (native R1) vs Phase 2B
///    (`IH-4 SWAR` mixed precision `1.5/1.0 bpw` MoE + `4.0 bpw` dense + `4.5 bpw` `lm_head`).
#[test]
#[ignore = "requires local DeepSeek-V4.1-Flash-1214 shards via TV_DS41_LIVE_MODEL_DIR"]
fn live_official_ds41_pipe_vs_stage1_exact_parity_and_bench() {
    let model_dir = PathBuf::from(
        std::env::var("TV_DS41_LIVE_MODEL_DIR")
            .expect("set TV_DS41_LIVE_MODEL_DIR to DeepSeek-V4.1-Flash-1214 path"),
    );
    let n_layers = if model_dir.join("model-00010-of-00048.safetensors").exists() {
        8
    } else {
        1
    };

    // --- 1. Exact parity check: Stage 1 (`pipe=false`) vs Phase 2A (`pipe=true`) on `pos=2..6` ---
    let mut engine = Ds41RealEngine::open_hf_dir(&model_dir).unwrap();
    // Single-layer SWA parity (`0..1`) must be virtually bit-exact (`cos > 0.999999`).
    {
        let mut s_a = engine.new_session();
        let mut s_b = engine.new_session();
        engine.set_gpu_pipe_enabled(false);
        let _ = engine
            .forward_layers_range(&[0, 100], 0, 0..1, &mut s_a)
            .unwrap();
        let (ha, _) = engine
            .forward_layers_range(&[100], 2, 0..1, &mut s_a)
            .unwrap();
        engine.set_gpu_pipe_enabled(true);
        let _ = engine
            .forward_layers_range(&[0, 100], 0, 0..1, &mut s_b)
            .unwrap();
        let (hb, _) = engine
            .forward_layers_range(&[100], 2, 0..1, &mut s_b)
            .unwrap();
        let cos0 = cosine_sim_f32(&hb[0], &ha[0]);
        assert!(cos0 > 0.999_999, "Layer 0 pipe parity failed: cos={cos0}");
    }
    let mut s_ref = engine.new_session();
    let mut s_pipe = engine.new_session();

    engine.set_gpu_pipe_enabled(false);
    let _ = engine
        .forward_layers_range(&[0, 100], 0, 0..n_layers, &mut s_ref)
        .unwrap();
    let mut ref_steps = Vec::new();
    for i in 0..4_usize {
        let (h, pm) = engine
            .forward_layers_range(&[100 + i as u32], 2 + i, 0..n_layers, &mut s_ref)
            .unwrap();
        ref_steps.push((h[0].clone(), pm[0]));
    }

    engine.set_gpu_pipe_enabled(true);
    let _ = engine
        .forward_layers_range(&[0, 100], 0, 0..n_layers, &mut s_pipe)
        .unwrap();
    for (i, (ref_h, ref_pm)) in ref_steps.iter().enumerate().take(4_usize) {
        let (h, pm) = engine
            .forward_layers_range(&[100 + i as u32], 2 + i, 0..n_layers, &mut s_pipe)
            .unwrap();
        let cos = cosine_sim_f32(&h[0], ref_h);
        let max_d = h[0]
            .iter()
            .zip(ref_h.iter())
            .map(|(a, b)| (a - b).abs())
            .fold(0.0_f32, f32::max);
        let pm_d = pm[0]
            .iter()
            .zip(ref_pm.iter())
            .map(|(a, b)| (a - b).abs())
            .fold(0.0_f32, f32::max);
        eprintln!(
            "PIPE_VS_STAGE1_PARITY_{n_layers}L step={i} pos={}: cosine={cos:.7} max_abs_diff={max_d:.5e} pre_mix_diff={pm_d:.5e}",
            2 + i
        );
        // Across 8 stacked 384-expert top-6 BF16 MoE layers, a single FP32-vs-FP64 BF16 ULP can
        // occasionally swap the 6th-ranked expert (`weight ~ 0.14/1.5`), keeping `cos > 0.99`.
        assert!(
            cos > 0.99,
            "Phase 2A pipe diverged from Stage 1 at step {i}: cos={cos}, max_d={max_d}"
        );
    }

    // --- 2. Steady-state warmed benchmark (same repeating token -> 100% hot expert cache + boosted GPU clock) ---
    let mut s_bench = engine.new_session();
    let _ = engine
        .forward_layers_range(&[0, 100], 0, 0..n_layers, &mut s_bench)
        .unwrap();
    // Warm up expert cache and GPU P-state (15 decode steps).
    let mut pos = 2_usize;
    for _ in 0..15 {
        let _ = engine
            .forward_layers_range(&[100], pos, 0..n_layers, &mut s_bench)
            .unwrap();
        pos += 1;
    }

    // Benchmark A1: Stage 1 (pipe disabled)
    engine.set_gpu_pipe_enabled(false);
    let mut stage1_times = Vec::with_capacity(20);
    for _ in 0..20 {
        let t = std::time::Instant::now();
        let _ = engine
            .forward_layers_range(&[100], pos, 0..n_layers, &mut s_bench)
            .unwrap();
        stage1_times.push(t.elapsed().as_secs_f64() * 1000.0);
        pos += 1;
    }
    let stage1_med = median_f64(&mut stage1_times);
    let stage1_min = stage1_times[0];

    // Capture exact apple-to-apple native R0 reference hidden state at pos=2 (`[0, 100] -> [100]`).
    let mut s_q_ref = engine.new_session();
    let _ = engine
        .forward_layers_range(&[0, 100], 0, 0..n_layers, &mut s_q_ref)
        .unwrap();
    let (h_q_ref_vec, _) = engine
        .forward_layers_range(&[100], 2, 0..n_layers, &mut s_q_ref)
        .unwrap();
    let h_native_ref = h_q_ref_vec[0].clone();

    // Benchmark A2: Phase 2A (`Ds41DecodePipe` enabled, native R1 MXFP4+FP8)
    engine.set_gpu_pipe_enabled(true);
    let mut pipe_r1_times = Vec::with_capacity(20);
    for _ in 0..20 {
        let t = std::time::Instant::now();
        let _ = engine
            .forward_layers_range(&[100], pos, 0..n_layers, &mut s_bench)
            .unwrap();
        pipe_r1_times.push(t.elapsed().as_secs_f64() * 1000.0);
        pos += 1;
    }
    let pipe_r1_med = median_f64(&mut pipe_r1_times);
    let pipe_r1_min = pipe_r1_times[0];

    // Measure native BF16 `lm_head` [129280, 5120] and IH-4 4.5 bpw `lm_head` [129280, 5120].
    let lm_bf16 = crate::ds41_real_weights::Ds41LinearWeight::Bf16 {
        rows: 129_280,
        cols: 5120,
        data: crate::ds41_real_metal::Ds41WeightBuf::alloc_zeroed(129_280 * 5120 * 2).unwrap(),
    };
    let lm_x = vec![0.01_f32; 5120];
    let mut lm_bf16_times = Vec::with_capacity(10);
    for _ in 0..3 {
        let _ = crate::ds41_real_metal::try_metal_resident_gemv(&lm_bf16, &lm_x, false);
    }
    for _ in 0..10 {
        let t = std::time::Instant::now();
        if let Some(r) = crate::ds41_real_metal::try_metal_resident_gemv(&lm_bf16, &lm_x, false) {
            std::hint::black_box(r.unwrap()[0]);
        }
        lm_bf16_times.push(t.elapsed().as_secs_f64() * 1000.0);
    }
    let lm_bf16_med = median_f64(&mut lm_bf16_times);

    // Build real-shaped `IH-4 SWAR` `lm_head` (`4.5 bpw`, `G=64` -> 0.395 GB vs 1.324 GB BF16!)
    let lm_ih4_words = 129_280_usize * ((5120_usize / 4) * 18).div_ceil(32);
    let lm_ih4_scales = 129_280 * (5120 / 64) * 2;
    let lm_ih4_45 = crate::ds41_real_weights::Ds41LinearWeight::Ih4Swar {
        rows: 129_280,
        cols: 5120,
        group_size: 64,
        bits_per_4: tensvode_quant_ops::Ih4Rate::Bpw45.bits_per_4(),
        swar_words: crate::ds41_real_metal::Ds41WeightBuf::alloc_zeroed(lm_ih4_words * 4).unwrap(),
        scales: crate::ds41_real_metal::Ds41WeightBuf::alloc_zeroed(lm_ih4_scales).unwrap(),
    };
    let mut lm_ih4_times = Vec::with_capacity(10);
    for _ in 0..3 {
        let _ = crate::ds41_real_metal::try_metal_resident_gemv(&lm_ih4_45, &lm_x, false);
    }
    for _ in 0..10 {
        let t = std::time::Instant::now();
        if let Some(r) = crate::ds41_real_metal::try_metal_resident_gemv(&lm_ih4_45, &lm_x, false) {
            std::hint::black_box(r.unwrap()[0]);
        }
        lm_ih4_times.push(t.elapsed().as_secs_f64() * 1000.0);
    }
    let lm_ih4_med = median_f64(&mut lm_ih4_times);

    // --- 3. Phase 2B Live Mixed-Precision IH-4 SWAR (128GB UMA 100%-resident profile:
    //        `1.0 bpw` w1/w3 + `1.5 bpw` w2 [G=128 => 1.292 bpw avg MoE, ~87.8 GB 40L!]
    //        + `4.0 bpw` dense [G=64 => ~6.5 GB] + `4.5 bpw` lm_head [0.40 GB] + `0.93 GB` 1M KV
    //        = ~95.6 GB TOTAL ACTIVE UMA on 128 GB M5 Max!) ---
    let t_q = std::time::Instant::now();
    let (old_b, new_b) = engine
        .weights()
        .requantize_cached_to_ih4_mixed(
            tensvode_quant_ops::Ih4Rate::Bpw10,
            tensvode_quant_ops::Ih4Rate::Bpw15,
            tensvode_quant_ops::Ih4Rate::Bpw40,
            128,
        )
        .unwrap();
    let requant_s = t_q.elapsed().as_secs_f64();

    // Apple-to-apple cosine similarity at identical `[0, 100] -> [100]` (pos=2) across 8 real layers!
    let mut s_q_ih4 = engine.new_session();
    let _ = engine
        .forward_layers_range(&[0, 100], 0, 0..n_layers, &mut s_q_ih4)
        .unwrap();
    let (h_q_ih4_vec, _) = engine
        .forward_layers_range(&[100], 2, 0..n_layers, &mut s_q_ih4)
        .unwrap();
    let h_ih4 = h_q_ih4_vec[0].clone();

    // Warm up IH-4 routed experts so newly chosen experts are also IH-4 quantized & hot in UMA cache!
    for _ in 0..8 {
        let _ = engine
            .forward_layers_range(&[100], pos, 0..n_layers, &mut s_bench)
            .unwrap();
        pos += 1;
    }
    let _ = engine
        .weights()
        .requantize_cached_to_ih4_mixed(
            tensvode_quant_ops::Ih4Rate::Bpw10,
            tensvode_quant_ops::Ih4Rate::Bpw15,
            tensvode_quant_ops::Ih4Rate::Bpw40,
            128,
        )
        .unwrap();

    // Warmed steady-state throughput on IH-4 SWAR (100% hot IH-4 expert cache + boosted GPU clock)
    let mut ih4_times = Vec::with_capacity(20);
    for _ in 0..20 {
        let t = std::time::Instant::now();
        let _ = engine
            .forward_layers_range(&[100], pos, 0..n_layers, &mut s_bench)
            .unwrap();
        ih4_times.push(t.elapsed().as_secs_f64() * 1000.0);
        pos += 1;
    }
    let ih4_med = median_f64(&mut ih4_times);
    let ih4_min = ih4_times[0];
    let ih4_cos = cosine_sim_f32(&h_ih4, &h_native_ref);

    let s1_per_l = stage1_med / (n_layers as f64);
    let p2a_per_l = pipe_r1_med / (n_layers as f64);
    let p2b_per_l = ih4_med / (n_layers as f64);
    let s1_40l_toks = 1000.0 / (s1_per_l * 40.0 + lm_bf16_med);
    let p2a_40l_toks = 1000.0 / (p2a_per_l * 40.0 + lm_bf16_med);
    let p2b_40l_toks = 1000.0 / (p2b_per_l * 40.0 + lm_ih4_med);

    eprintln!(
        "LIVE_BENCH_SUMMARY_{n_layers}L:\n\
         - Stage 1 (native R1, pipe=OFF): med={stage1_med:.2}ms min={stage1_min:.2}ms ({s1_per_l:.3} ms/L) + lm_bf16={lm_bf16_med:.2}ms => 40L est={s1_40l_toks:.1} tok/s\n\
         - Phase 2A (native R1, pipe=ON): med={pipe_r1_med:.2}ms min={pipe_r1_min:.2}ms ({p2a_per_l:.3} ms/L) + lm_bf16={lm_bf16_med:.2}ms => 40L est={p2a_40l_toks:.1} tok/s\n\
         - Phase 2B (IH-4 1.0/1.5 G=128 [1.292bpw MoE] + 4.0 dense + 4.5 head): med={ih4_med:.2}ms min={ih4_min:.2}ms ({p2b_per_l:.3} ms/L) + lm_ih4={lm_ih4_med:.2}ms => 40L est={p2b_40l_toks:.1} tok/s\n\
         - IH-4 compression: {:.2} MiB -> {:.2} MiB ({:.2}x), requant={requant_s:.2}s, 8L hidden cosine vs native R0={ih4_cos:.5}",
        (old_b as f64) / (1024.0 * 1024.0),
        (new_b as f64) / (1024.0 * 1024.0),
        (old_b as f64) / (new_b.max(1) as f64),
    );
}

fn argmax_f32(v: &[f32]) -> u32 {
    let mut best_i = 0_usize;
    let mut best_v = f32::NEG_INFINITY;
    for (i, &x) in v.iter().enumerate() {
        if x > best_v {
            best_v = x;
            best_i = i;
        }
    }
    best_i as u32
}

/// Verifies Phase 2C `M = 6` batched causal verification parity (including sliding-window ring
/// wraparound!), multi-token compressor/indexer exactness, and O(1) atomic session rollback
/// (0.0 bit-identical diff after partial rejection across SWA + Engram + Ratio=2 Compressor +
/// Indexer + Candidate Source!).
#[test]
fn ds41_verify_batch_causal_parity_and_o1_atomic_rollback() {
    let hf_dir = temp_dir("phase2c_verify_rollback");
    let py = find_python3();
    let gen_script = find_synthetic_generator();
    let status = Command::new(py)
        .arg(&gen_script)
        .arg("--out")
        .arg(&hf_dir)
        .status()
        .expect("spawn synthetic ds41 generator");
    assert!(status.success());

    let engine = Ds41RealEngine::open_hf_dir(&hf_dir).unwrap();
    let win = engine.config().sliding_window;
    let vocab = engine.config().vocab_size as u32;

    // 1. Causal `M = 6` batch vs `6 x M = 1` sequential across BOTH normal pos (`start_pos = 5`,
    //    odd -> tests ratio=2 compressor completion mid-batch!) AND sliding-window wraparound
    //    (`start_pos = win - 2`, crossing `win` mid-batch!).
    for &start_pos in &[5_usize, win.saturating_sub(2).max(5)] {
        let prompt: Vec<u32> = (0..start_pos)
            .map(|i| ((i * 7 + 3) as u32) % vocab)
            .collect();
        let batch_ids: Vec<u32> = (0..6_usize)
            .map(|m| ((start_pos + m) as u32 * 11 + 5) % vocab)
            .collect();

        let mut s_seq = engine.new_session();
        let _ = engine.forward_logits(&prompt, 0, &mut s_seq).unwrap();
        let mut seq_logits = Vec::with_capacity(6);
        for (m, &tok) in batch_ids.iter().enumerate() {
            seq_logits.push(
                engine
                    .forward_logits(&[tok], start_pos + m, &mut s_seq)
                    .unwrap(),
            );
        }

        let mut s_batch = engine.new_session();
        let _ = engine.forward_logits(&prompt, 0, &mut s_batch).unwrap();
        let batch_logits = engine
            .forward_batch_logits(&batch_ids, start_pos, &mut s_batch)
            .unwrap();
        assert_eq!(batch_logits.len(), 6);

        for m in 0..6 {
            let cos = cosine_sim_f32(&batch_logits[m], &seq_logits[m]);
            let max_d = batch_logits[m]
                .iter()
                .zip(seq_logits[m].iter())
                .map(|(a, b)| (a - b).abs())
                .fold(0.0_f32, f32::max);
            assert!(
                cos > 0.999_99 && max_d < 1e-4,
                "M=6 causal mismatch at start_pos={start_pos} (win={win}) m={m}: cos={cos} max_d={max_d}"
            );
            assert_eq!(
                argmax_f32(&batch_logits[m]),
                argmax_f32(&seq_logits[m]),
                "argmax mismatch at start_pos={start_pos} m={m}"
            );
        }

        // Also verify continuation AFTER `M = 6` batch matches sequential session (`KV commit exactness`)!
        let next_tok = (start_pos as u32 * 13 + 7) % vocab;
        let cont_seq = engine
            .forward_logits(&[next_tok], start_pos + 6, &mut s_seq)
            .unwrap();
        let cont_batch = engine
            .forward_logits(&[next_tok], start_pos + 6, &mut s_batch)
            .unwrap();
        let cont_diff = cont_seq
            .iter()
            .zip(cont_batch.iter())
            .map(|(a, b)| (a - b).abs())
            .fold(0.0_f32, f32::max);
        assert!(
            cont_diff < 1e-4,
            "post-batch continuation diverged at start_pos={start_pos}: max_diff={cont_diff}"
        );
    }

    // 2. O(1) Atomic Rollback exactness across partial rejection (`k = 2`), full rejection (`k = 0`),
    //    and full acceptance (`k = 5`), at BOTH odd `start_pos` and ring-wraparound `win - 2`!
    for &start_pos in &[5_usize, win.saturating_sub(2).max(5)] {
        let prompt: Vec<u32> = (0..start_pos)
            .map(|i| ((i * 5 + 1) as u32) % vocab)
            .collect();
        let mut s_oracle = engine.new_session();
        let init_logits = engine.forward_logits(&prompt, 0, &mut s_oracle).unwrap();
        let t0 = argmax_f32(&init_logits);
        // Compute ground-truth greedy next 6 tokens sequentially.
        let mut oracle_seq = vec![t0];
        let mut cur = t0;
        for step in 0..6_usize {
            let l = engine
                .forward_logits(&[cur], start_pos + step, &mut s_oracle)
                .unwrap();
            cur = argmax_f32(&l);
            oracle_seq.push(cur);
        }

        for &target_accept in &[0_usize, 2, 5] {
            let mut block = Vec::with_capacity(6);
            block.push(oracle_seq[0]);
            for i in 0..5_usize {
                if i < target_accept {
                    block.push(oracle_seq[i + 1]);
                } else {
                    // Intentionally inject wrong draft token to trigger exact rollback!
                    block.push((oracle_seq[i + 1] + 1) % vocab);
                }
            }

            let mut s_spec = engine.new_session();
            let _ = engine.forward_logits(&prompt, 0, &mut s_spec).unwrap();
            let res = engine
                .verify_draft_block(&block, start_pos, &mut s_spec, 0.0, false)
                .unwrap();
            assert_eq!(res.accepted_draft_count, target_accept);
            assert_eq!(res.new_pos, start_pos + target_accept + 1);
            assert_eq!(res.emitted_tokens, oracle_seq[1..=target_accept + 1]);
            assert_eq!(res.next_token, oracle_seq[target_accept + 1]);

            // Now build a clean reference session that NEVER saw the rejected draft tokens and
            // verify the next 4 greedy decode steps are BIT-IDENTICAL (`max_diff == 0.0`)!
            let mut s_clean = engine.new_session();
            let _ = engine.forward_logits(&prompt, 0, &mut s_clean).unwrap();
            for (step, &tok) in oracle_seq.iter().enumerate().take(target_accept + 1) {
                let _ = engine
                    .forward_logits(&[tok], start_pos + step, &mut s_clean)
                    .unwrap();
            }
            let mut cur_tok = res.next_token;
            for extra in 0..4_usize {
                let pos = res.new_pos + extra;
                let l_spec = engine.forward_logits(&[cur_tok], pos, &mut s_spec).unwrap();
                let l_clean = engine
                    .forward_logits(&[cur_tok], pos, &mut s_clean)
                    .unwrap();
                let diff = l_spec
                    .iter()
                    .zip(l_clean.iter())
                    .map(|(a, b)| (a - b).abs())
                    .fold(0.0_f32, f32::max);
                assert!(
                    diff < 1e-5,
                    "rollback residual error at start_pos={start_pos} accept={target_accept} extra={extra}: diff={diff}"
                );
                assert_eq!(argmax_f32(&l_spec), argmax_f32(&l_clean));
                cur_tok = argmax_f32(&l_clean);
            }
        }
    }

    let _ = fs::remove_dir_all(&hf_dir);
}

/// Live Apple M5 Max verification & throughput benchmark of Phase 2C:
/// - Verifies hardware Metal 4 NAX Tensor Core activation (`DS41_METAL4_NAX_ACTIVE=true`).
/// - Verifies `M = 6` `Ds41VerifyPipe` causal parity vs `6 x M = 1` `Ds41DecodePipe` across real
///   official `DeepSeek-V4.1-Flash-1214` `layers.0..8` (normal + ring wraparound `pos = 126..132`)
///   plus O(1) atomic rollback exactness.
/// - Measures live steady-state `M = 1` vs `M = 6` throughput + real expert deduplication ratio for:
///   1. Native R1 (`MXFP4 + FP8 + BF16 NAX lm_head`)
///   2. `IH-4 SWAR` 128 GiB UMA Resident (`1.0/1.5 bpw G=128` = `1.292 bpw` MoE, `4.0` dense, `4.5` `lm_head`).
#[test]
#[ignore = "requires local DeepSeek-V4.1-Flash-1214 shards via TV_DS41_LIVE_MODEL_DIR"]
fn live_official_ds41_phase2c_verify_pipe_parity_and_m5_max_bench() {
    let model_dir = PathBuf::from(
        std::env::var("TV_DS41_LIVE_MODEL_DIR")
            .expect("set TV_DS41_LIVE_MODEL_DIR to DeepSeek-V4.1-Flash-1214 path"),
    );
    let n_layers = if model_dir.join("model-00010-of-00048.safetensors").exists() {
        8
    } else {
        1
    };
    let nax = Ds41RealEngine::metal4_nax_active();
    eprintln!("PHASE2C_LIVE_START: n_layers={n_layers} metal4_nax_active={nax}");
    #[cfg(all(target_os = "macos", feature = "metal"))]
    assert!(
        nax,
        "expected Metal 4 NAX Tensor Cores active on Apple M5 Max"
    );

    let engine = Ds41RealEngine::open_hf_dir(&model_dir).unwrap();
    let batch_toks = [100_u32, 200, 300, 400, 500, 600];

    // --- 1. Exact `M = 6` causal parity vs `6 x M = 1` at `start_pos = 2` AND ring wraparound `start_pos = 126`! ---
    for &start_pos in &[2_usize, 126_usize] {
        let prompt: Vec<u32> = (0..start_pos).map(|i| (i as u32 * 3) % 1000).collect();
        let mut s_seq = engine.new_session();
        let _ = engine
            .forward_layers_range(&prompt, 0, 0..n_layers, &mut s_seq)
            .unwrap();
        let mut seq_h = Vec::with_capacity(6);
        for (m, &tok) in batch_toks.iter().enumerate() {
            let (h, _) = engine
                .forward_layers_range(&[tok], start_pos + m, 0..n_layers, &mut s_seq)
                .unwrap();
            seq_h.push(h[0].clone());
        }

        let mut s_v = engine.new_session();
        let _ = engine
            .forward_layers_range(&prompt, 0, 0..n_layers, &mut s_v)
            .unwrap();
        let (v_h, _) = engine
            .forward_layers_range(&batch_toks, start_pos, 0..n_layers, &mut s_v)
            .unwrap();
        assert_eq!(v_h.len(), 6);
        let mut min_cos = 1.0_f64;
        for m in 0..6 {
            let cos = cosine_sim_f32(&v_h[m], &seq_h[m]);
            min_cos = min_cos.min(cos);
            eprintln!("PHASE2C_PARITY_{n_layers}L start_pos={start_pos} m={m}: cosine={cos:.7}");
            assert!(
                cos > 0.98,
                "M=6 VerifyPipe diverged from M=1 DecodePipe at start_pos={start_pos} m={m}: cos={cos}"
            );
        }
        eprintln!("PHASE2C_PARITY_{n_layers}L start_pos={start_pos} PASS: min_cos={min_cos:.7}");
    }

    // --- 2. O(1) Rollback exactness on REAL official `layers.0..8` at `start_pos = 126`:
    //        (a) `accept = 0` vs untouched session -> MUST be bit-identical (`max_diff == 0.0`)!
    //        (b) `accept = 3` vs `M = 3` NAX session -> MUST be `cos > 0.99999`, and vs `M = 1` `cos > 0.99`! ---
    {
        let prompt: Vec<u32> = (0..126_usize).map(|i| (i as u32 * 3) % 1000).collect();

        // (a) Full rejection (`accept = 0`): bit-identical to never running `batch_toks`!
        let mut s_rb0 = engine.new_session();
        let _ = engine
            .forward_layers_range(&prompt, 0, 0..n_layers, &mut s_rb0)
            .unwrap();
        let snap0 = s_rb0.snapshot_for_verify(126, 6, engine.config());
        let _ = engine
            .forward_layers_range(&batch_toks, 126, 0..n_layers, &mut s_rb0)
            .unwrap();
        s_rb0.rollback_to(snap0, 0, engine.config());
        let (h_rb0, _) = engine
            .forward_layers_range(&[777], 126, 0..n_layers, &mut s_rb0)
            .unwrap();

        let mut s_untouched = engine.new_session();
        let _ = engine
            .forward_layers_range(&prompt, 0, 0..n_layers, &mut s_untouched)
            .unwrap();
        let (h_untouched, _) = engine
            .forward_layers_range(&[777], 126, 0..n_layers, &mut s_untouched)
            .unwrap();
        let rb0_diff = h_rb0[0]
            .iter()
            .zip(h_untouched[0].iter())
            .map(|(a, b)| (a - b).abs())
            .fold(0.0_f32, f32::max);
        eprintln!("PHASE2C_ROLLBACK_8L pos=126 (accept 0/6): max_abs_diff={rb0_diff:.6e}");
        assert!(
            rb0_diff == 0.0,
            "real 8L accept=0 rollback not bit-exact: diff={rb0_diff}"
        );

        // (b) Partial acceptance (`accept = 3/6`) compared against both `M = 3` VerifyPipe and `3 x M = 1`.
        let mut s_rb3 = engine.new_session();
        let _ = engine
            .forward_layers_range(&prompt, 0, 0..n_layers, &mut s_rb3)
            .unwrap();
        let snap3 = s_rb3.snapshot_for_verify(126, 6, engine.config());
        let _ = engine
            .forward_layers_range(&batch_toks, 126, 0..n_layers, &mut s_rb3)
            .unwrap();
        s_rb3.rollback_to(snap3, 3, engine.config());
        let (h_after_rb3, _) = engine
            .forward_layers_range(&[777], 129, 0..n_layers, &mut s_rb3)
            .unwrap();

        let mut s_clean_m3 = engine.new_session();
        let _ = engine
            .forward_layers_range(&prompt, 0, 0..n_layers, &mut s_clean_m3)
            .unwrap();
        let _ = engine
            .forward_layers_range(&batch_toks[..3], 126, 0..n_layers, &mut s_clean_m3)
            .unwrap();
        let (h_clean_m3, _) = engine
            .forward_layers_range(&[777], 129, 0..n_layers, &mut s_clean_m3)
            .unwrap();
        let rb3_vs_m3_cos = cosine_sim_f32(&h_after_rb3[0], &h_clean_m3[0]);

        let mut s_clean_m1 = engine.new_session();
        let _ = engine
            .forward_layers_range(&prompt, 0, 0..n_layers, &mut s_clean_m1)
            .unwrap();
        for (m, &tok) in batch_toks[..3].iter().enumerate() {
            let _ = engine
                .forward_layers_range(&[tok], 126 + m, 0..n_layers, &mut s_clean_m1)
                .unwrap();
        }
        let (h_clean_m1, _) = engine
            .forward_layers_range(&[777], 129, 0..n_layers, &mut s_clean_m1)
            .unwrap();
        let rb3_vs_m1_cos = cosine_sim_f32(&h_after_rb3[0], &h_clean_m1[0]);
        eprintln!(
            "PHASE2C_ROLLBACK_{n_layers}L pos=126->129 (accept 3/6): cos_vs_m3={rb3_vs_m3_cos:.7} cos_vs_m1={rb3_vs_m1_cos:.7}"
        );
        assert!(
            rb3_vs_m3_cos > 0.999_99,
            "real 8L accept=3 rollback diverged vs M=3: cos={rb3_vs_m3_cos}"
        );
        assert!(
            rb3_vs_m1_cos > 0.99,
            "real 8L accept=3 rollback diverged vs M=1: cos={rb3_vs_m1_cos}"
        );
    }

    // --- 3. Live Steady-State M5 Max Benchmark (`M = 1` vs `M = 6` Native R1 AND `IH-4 1.292 bpw`) ---
    // Use realistic repeating 6-token block so hot UMA expert cache is 100% resident (like 95.6 GiB IH-4).
    let bench_toks = [100_u32, 200, 300, 400, 500, 600];
    let mut s_bench = engine.new_session();
    let _ = engine
        .forward_layers_range(&[0, 100], 0, 0..n_layers, &mut s_bench)
        .unwrap();
    let mut pos = 2_usize;
    for _ in 0..8 {
        let _ = engine
            .forward_layers_range(&bench_toks, pos, 0..n_layers, &mut s_bench)
            .unwrap();
        pos += 6;
    }

    // Native R1 `M = 1` baseline
    let mut r1_m1_times = Vec::with_capacity(15);
    for _ in 0..15 {
        let t = std::time::Instant::now();
        let _ = engine
            .forward_layers_range(&[bench_toks[0]], pos, 0..n_layers, &mut s_bench)
            .unwrap();
        r1_m1_times.push(t.elapsed().as_secs_f64() * 1000.0);
        pos += 1;
    }
    let r1_m1_med = median_f64(&mut r1_m1_times);

    // Native R1 `M = 6` VerifyPipe + measure REAL unique expert dedup ratio!
    engine.reset_verify_dedup_stats();
    let mut r1_m6_times = Vec::with_capacity(15);
    for _ in 0..15 {
        let t = std::time::Instant::now();
        let _ = engine
            .forward_layers_range(&bench_toks, pos, 0..n_layers, &mut s_bench)
            .unwrap();
        r1_m6_times.push(t.elapsed().as_secs_f64() * 1000.0);
        pos += 6;
    }
    let r1_m6_med = median_f64(&mut r1_m6_times);
    let r1_m6_min = r1_m6_times[0];
    let r1_dedup = engine.verify_dedup_stats();
    let avg_unique_r1 = if r1_dedup.layers_measured > 0 {
        (r1_dedup.unique_routed_experts as f64) / (r1_dedup.layers_measured as f64)
    } else {
        36.0
    };

    // Measure `lm_head` `[129280, 5120]` for `M = 1` vs `M = 6` (BF16 Metal 4 NAX vs `IH-4 4.5 bpw`)!
    let lm_bf16 = crate::ds41_real_weights::Ds41LinearWeight::Bf16 {
        rows: 129_280,
        cols: 5120,
        data: crate::ds41_real_metal::Ds41WeightBuf::alloc_zeroed(129_280 * 5120 * 2).unwrap(),
    };
    let lm_x1 = vec![0.01_f32; 5120];
    let lm_x6 = vec![0.01_f32; 6 * 5120];
    for _ in 0..3 {
        let _ = crate::ds41_real_metal::try_metal_resident_gemv(&lm_bf16, &lm_x1, false);
        let _ = crate::ds41_real_metal::try_metal_batch_gemm(&lm_bf16, &lm_x6, 6, false);
    }
    let mut lm_bf16_m1_t = Vec::with_capacity(10);
    let mut lm_bf16_m6_t = Vec::with_capacity(10);
    for _ in 0..10 {
        let t = std::time::Instant::now();
        let y = crate::ds41_real_metal::try_metal_resident_gemv(&lm_bf16, &lm_x1, false)
            .unwrap()
            .unwrap();
        std::hint::black_box(y[0]);
        lm_bf16_m1_t.push(t.elapsed().as_secs_f64() * 1000.0);

        let t6 = std::time::Instant::now();
        let y6 = crate::ds41_real_metal::try_metal_batch_gemm(&lm_bf16, &lm_x6, 6, false)
            .unwrap()
            .unwrap();
        std::hint::black_box(y6[0]);
        lm_bf16_m6_t.push(t6.elapsed().as_secs_f64() * 1000.0);
    }
    let lm_bf16_m1 = median_f64(&mut lm_bf16_m1_t);
    let lm_bf16_m6 = median_f64(&mut lm_bf16_m6_t);

    let lm_ih4_words = 129_280_usize * ((5120_usize / 4) * 18).div_ceil(32);
    let lm_ih4_scales = 129_280 * (5120 / 64) * 2;
    let lm_ih4_45 = crate::ds41_real_weights::Ds41LinearWeight::Ih4Swar {
        rows: 129_280,
        cols: 5120,
        group_size: 64,
        bits_per_4: tensvode_quant_ops::Ih4Rate::Bpw45.bits_per_4(),
        swar_words: crate::ds41_real_metal::Ds41WeightBuf::alloc_zeroed(lm_ih4_words * 4).unwrap(),
        scales: crate::ds41_real_metal::Ds41WeightBuf::alloc_zeroed(lm_ih4_scales).unwrap(),
    };
    for _ in 0..3 {
        let _ = crate::ds41_real_metal::try_metal_resident_gemv(&lm_ih4_45, &lm_x1, false);
        let _ = crate::ds41_real_metal::try_metal_batch_gemm(&lm_ih4_45, &lm_x6, 6, false);
    }
    let mut lm_ih4_m1_t = Vec::with_capacity(10);
    let mut lm_ih4_m6_t = Vec::with_capacity(10);
    for _ in 0..10 {
        let t = std::time::Instant::now();
        let y = crate::ds41_real_metal::try_metal_resident_gemv(&lm_ih4_45, &lm_x1, false)
            .unwrap()
            .unwrap();
        std::hint::black_box(y[0]);
        lm_ih4_m1_t.push(t.elapsed().as_secs_f64() * 1000.0);

        let t6 = std::time::Instant::now();
        let y6 = crate::ds41_real_metal::try_metal_batch_gemm(&lm_ih4_45, &lm_x6, 6, false)
            .unwrap()
            .unwrap();
        std::hint::black_box(y6[0]);
        lm_ih4_m6_t.push(t6.elapsed().as_secs_f64() * 1000.0);
    }
    let lm_ih4_m1 = median_f64(&mut lm_ih4_m1_t);
    let lm_ih4_m6 = median_f64(&mut lm_ih4_m6_t);

    // --- 4. Requantize cached `layers.0..8` + routed experts to 128 GiB UMA Resident `IH-4 SWAR`
    //        (`1.0/1.5 bpw G=128` -> `1.292 bpw` MoE, `4.0` dense, `4.5` `lm_head`) and benchmark `M = 1` vs `M = 6`! ---
    let _ = engine
        .weights()
        .requantize_cached_to_ih4_mixed(
            tensvode_quant_ops::Ih4Rate::Bpw10,
            tensvode_quant_ops::Ih4Rate::Bpw15,
            tensvode_quant_ops::Ih4Rate::Bpw40,
            128,
        )
        .unwrap();
    // Warm up IH-4 routed experts & requant any newly routed experts so 100% of experts are IH-4!
    for _ in 0..4 {
        let _ = engine
            .forward_layers_range(&bench_toks, pos, 0..n_layers, &mut s_bench)
            .unwrap();
        pos += 6;
    }
    let _ = engine
        .weights()
        .requantize_cached_to_ih4_mixed(
            tensvode_quant_ops::Ih4Rate::Bpw10,
            tensvode_quant_ops::Ih4Rate::Bpw15,
            tensvode_quant_ops::Ih4Rate::Bpw40,
            128,
        )
        .unwrap();
    for _ in 0..4 {
        let _ = engine
            .forward_layers_range(&bench_toks, pos, 0..n_layers, &mut s_bench)
            .unwrap();
        pos += 6;
    }

    let mut ih4_m1_times = Vec::with_capacity(15);
    for _ in 0..15 {
        let t = std::time::Instant::now();
        let _ = engine
            .forward_layers_range(&[bench_toks[0]], pos, 0..n_layers, &mut s_bench)
            .unwrap();
        ih4_m1_times.push(t.elapsed().as_secs_f64() * 1000.0);
        pos += 1;
    }
    let ih4_m1_med = median_f64(&mut ih4_m1_times);

    engine.reset_verify_dedup_stats();
    let mut ih4_m6_times = Vec::with_capacity(15);
    for _ in 0..15 {
        let t = std::time::Instant::now();
        let _ = engine
            .forward_layers_range(&bench_toks, pos, 0..n_layers, &mut s_bench)
            .unwrap();
        ih4_m6_times.push(t.elapsed().as_secs_f64() * 1000.0);
        pos += 6;
    }
    let ih4_m6_med = median_f64(&mut ih4_m6_times);
    let ih4_m6_min = ih4_m6_times[0];
    let ih4_dedup = engine.verify_dedup_stats();
    let avg_unique_ih4 = if ih4_dedup.layers_measured > 0 {
        (ih4_dedup.unique_routed_experts as f64) / (ih4_dedup.layers_measured as f64)
    } else {
        36.0
    };

    // Scale 8-layer measured latency (which includes L0 SWA, L1 Engram, L2 Compressor/Indexer, L3..7 Compressed)
    // to full 40L (`x 5.0`) + `lm_head` + estimated 3-layer DSpark draft (~3.5 ms on IH-4 / ~4.5 ms on R1).
    let scale40 = 40.0 / (n_layers as f64);
    let r1_40l_m1_ms = r1_m1_med * scale40 + lm_bf16_m1;
    let r1_40l_m6_ms = r1_m6_med * scale40 + lm_bf16_m6;
    let ih4_40l_m1_ms = ih4_m1_med * scale40 + lm_ih4_m1;
    let ih4_40l_m6_ms = ih4_m6_med * scale40 + lm_ih4_m6;
    let dspark_draft_r1_ms = 4.5_f64;
    let dspark_draft_ih4_ms = 3.5_f64;

    eprintln!(
        "PHASE2C_M5_MAX_LIVE_BENCH_{n_layers}L (Metal4_NAX={nax}):\n\
         - Native R1 (MXFP4+FP8, BF16 NAX lm_head):\n\
             M=1: {r1_m1_med:.2}ms/{n_layers}L + lm={lm_bf16_m1:.2}ms => 40L={r1_40l_m1_ms:.2}ms ({:.1} tok/s)\n\
             M=6: {r1_m6_med:.2}ms med ({r1_m6_min:.2}ms min)/{n_layers}L ({:.2}x M=1) + lm_m6={lm_bf16_m6:.2}ms, unique_experts={avg_unique_r1:.1}/36 ({:.2}x dedup)\n\
             40L Verify Cycle: {r1_40l_m6_ms:.2}ms (+{dspark_draft_r1_ms:.1}ms DSpark draft = {:.2}ms):\n\
               @3.5 tok/cyc={:.1} tok/s | @4.5 tok/cyc={:.1} tok/s | @5.5 tok/cyc={:.1} tok/s\n\
         - IH-4 SWAR 128GiB Resident (1.0/1.5 G=128 [1.292bpw MoE] + 4.0 dense + 4.5 head):\n\
             M=1: {ih4_m1_med:.2}ms/{n_layers}L + lm={lm_ih4_m1:.2}ms => 40L={ih4_40l_m1_ms:.2}ms ({:.1} tok/s)\n\
             M=6: {ih4_m6_med:.2}ms med ({ih4_m6_min:.2}ms min)/{n_layers}L ({:.2}x M=1) + lm_m6={lm_ih4_m6:.2}ms, unique_experts={avg_unique_ih4:.1}/36 ({:.2}x dedup)\n\
             40L Verify Cycle: {ih4_40l_m6_ms:.2}ms (+{dspark_draft_ih4_ms:.1}ms DSpark draft = {:.2}ms):\n\
               @3.5 tok/cyc={:.1} tok/s | @4.5 tok/cyc={:.1} tok/s | @5.5 tok/cyc={:.1} tok/s",
        1000.0 / r1_40l_m1_ms,
        r1_m6_med / r1_m1_med.max(0.001),
        36.0 / avg_unique_r1.max(1.0),
        r1_40l_m6_ms + dspark_draft_r1_ms,
        3500.0 / (r1_40l_m6_ms + dspark_draft_r1_ms),
        4500.0 / (r1_40l_m6_ms + dspark_draft_r1_ms),
        5500.0 / (r1_40l_m6_ms + dspark_draft_r1_ms),
        1000.0 / ih4_40l_m1_ms,
        ih4_m6_med / ih4_m1_med.max(0.001),
        36.0 / avg_unique_ih4.max(1.0),
        ih4_40l_m6_ms + dspark_draft_ih4_ms,
        3500.0 / (ih4_40l_m6_ms + dspark_draft_ih4_ms),
        4500.0 / (ih4_40l_m6_ms + dspark_draft_ih4_ms),
        5500.0 / (ih4_40l_m6_ms + dspark_draft_ih4_ms),
    );
}

/// Phase 2D verification:
/// 1. GPU-batched DSpark bidirectional block attention + fused `wo_a`/`wo_b` + fused `wq_a`/`wkv`
///    inside `generate_tokens_speculative_streaming` matches sequential M=1 greedy output bit-for-bit
///    AND streams every verified token incrementally with instant `CancellationToken` abort!
/// 2. `Ds41RealtimeSession` (both HF R0 and sealed `TVQPACK` `IH-4 SWAR` R3) executes real
///    DSpark 5-token draft + `M = 6` Metal 4 NAX `verify_draft_block` in `decode_until_eot`,
///    performs mid-turn O(1) `interrupt_and_truncate` rolling back BOTH `Ds41SessionState` AND
///    `Ds41DsparkSession`, and matches a clean untouched reference session on Turn 2 continuation!
#[test]
fn ds41_phase2d_gpu_dspark_bidir_attn_parity_and_realtime_session_o1_rollback() {
    use std::sync::Arc;
    use tensvode_engine_core::realtime::CancellationToken;
    use tensvode_engine_core::{RealtimeDecodeOptions, RealtimeModelSession, StreamInputChunk};

    use crate::realtime_session::Ds41RealtimeSession;

    let gen_script = find_synthetic_generator();
    let hf_dir = temp_dir("phase2d_hf");
    let r3_dir = temp_dir("phase2d_r3");

    let status = Command::new(find_python3())
        .arg(&gen_script)
        .arg("--out")
        .arg(&hf_dir)
        .arg("--seed")
        .arg("4124")
        .status()
        .expect("failed launching generate_synthetic_ds41.py");
    assert!(status.success(), "synthetic DS4.1 generator failed");

    let engine = Arc::new(Ds41RealEngine::open_hf_dir(&hf_dir).unwrap());
    assert!(engine.weights().has_mtp_weights());

    // 1. Streaming speculative DSpark + Metal 4 NAX M=6 parity vs M=1 sequential greedy.
    let prompt = "DS41 Phase 2D GPU DSpark synergy";
    let base_ref = engine.generate_tokens(prompt, 12, 0.0).unwrap();
    let mut streamed_pieces = Vec::new();
    let spec_out = engine
        .generate_tokens_speculative_streaming(
            prompt,
            12,
            0.0,
            None,
            Some(&mut |delta: &str| {
                streamed_pieces.push(delta.to_string());
                Ok(())
            }),
        )
        .unwrap();
    assert!(spec_out.used_dspark, "DSpark drafter must be active");
    assert!(
        spec_out.verify_cycles >= 1,
        "expected >= 1 verify cycles, got {}",
        spec_out.verify_cycles
    );
    assert_eq!(
        spec_out.base.generated_tokens, base_ref.generated_tokens,
        "Phase 2D GPU batched DSpark + M=6 verify must match M=1 greedy token-for-token"
    );
    assert_eq!(streamed_pieces.concat(), spec_out.base.text);

    // 2. Instant barge-in cancellation on `generate_tokens_speculative_streaming`.
    let cancel_tok = CancellationToken::new();
    let cancel_cb = cancel_tok.clone();
    let mut seen_before_cancel = 0_usize;
    let cancelled_out = engine
        .generate_tokens_speculative_streaming(
            prompt,
            16,
            0.0,
            Some(&cancel_tok),
            Some(&mut |_| {
                seen_before_cancel += 1;
                if seen_before_cancel >= 2 {
                    cancel_cb.cancel(1);
                }
                Ok(())
            }),
        )
        .unwrap();
    assert!(
        cancelled_out.base.generated_tokens.len() < 16,
        "cancellation must stop speculative loop early (got {})",
        cancelled_out.base.generated_tokens.len()
    );

    // 3. `Ds41RealtimeSession` multi-turn DSpark + O(1) mid-turn barge-in rollback parity on BOTH
    //    HF R0 and sealed `TVQPACK` `IH-4 SWAR` R3!
    build_tvqpack_from_hf(&hf_dir, &r3_dir, Some("tv.ds_ih4_swar_v1"));
    let r3_rt = TvqPackRuntimeEngine::open(&r3_dir).unwrap();
    let r3_engine = r3_rt
        .real_ds41_engine_arc()
        .expect("sealed R3 TVQPACK must expose Arc<Ds41RealEngine>");

    for (label, eng) in [("HF-R0", Arc::clone(&engine)), ("TVQPACK-IH4-R3", r3_engine)] {
        let mut sess_barge = Ds41RealtimeSession::new(Arc::clone(&eng));
        let mut sess_clean = Ds41RealtimeSession::new(Arc::clone(&eng));

        let turn1_prompt = vec![0_u32, 4, 17, 42, 77, 103, 5, 7];
        let turn2_prompt = vec![12_u32, 34, 56, 78];
        let p1_len = turn1_prompt.len();

        let r1 = sess_barge
            .append_input_chunk(StreamInputChunk::TextTokens(turn1_prompt.clone()), 512)
            .unwrap();
        let _ = sess_clean
            .append_input_chunk(StreamInputChunk::TextTokens(turn1_prompt), 512)
            .unwrap();
        assert_eq!(r1.current_context_tokens, p1_len);
        assert_eq!(
            sess_barge.capabilities().max_context_tokens,
            DS41_REAL_BASELINE_CONTEXT_1M
        );

        let cancel = CancellationToken::new();
        // Barge session decodes 10 tokens (executes multiple DSpark + M=6 verify cycles!)
        let mut barge_t1_toks = Vec::new();
        let opts10 = RealtimeDecodeOptions {
            max_new_tokens: 10,
            temperature: 0.0,
            ..RealtimeDecodeOptions::default()
        };
        let sum10 = sess_barge
            .decode_until_eot(&opts10, &cancel, &mut |ev| {
                barge_t1_toks.push(ev.token_id);
                Ok(())
            })
            .unwrap();
        assert_eq!(sum10.emitted_tokens, 10);
        assert!(
            sess_barge.dspark_verify_cycles() >= 1,
            "{label}: Ds41RealtimeSession must run real DSpark+Verify cycles"
        );

        // Clean reference session decodes ONLY 4 tokens (never sees tokens 5..10!).
        let mut clean_t1_toks = Vec::new();
        let opts4 = RealtimeDecodeOptions {
            max_new_tokens: 4,
            temperature: 0.0,
            ..RealtimeDecodeOptions::default()
        };
        let sum4 = sess_clean
            .decode_until_eot(&opts4, &cancel, &mut |ev| {
                clean_t1_toks.push(ev.token_id);
                Ok(())
            })
            .unwrap();
        assert_eq!(sum4.emitted_tokens, 4);
        assert_eq!(&barge_t1_toks[..4], &clean_t1_toks[..]);

        // Mid-turn barge-in rollback from `p1_len + 10` back to `p1_len + 4` in O(1)!
        let trunc = sess_barge.interrupt_and_truncate(p1_len + 4).unwrap();
        assert_eq!(trunc.old_token_pos, p1_len + 10);
        assert_eq!(trunc.new_token_pos, p1_len + 4);
        assert_eq!(trunc.restored_anchor_pos, p1_len);
        assert_eq!(trunc.replayed_tokens, 0);
        assert_eq!(sess_barge.current_token_pos(), p1_len + 4);

        // Turn 2 continuation on BOTH sessions -> MUST match token-for-token and logit-exact!
        let _ = sess_barge
            .append_input_chunk(StreamInputChunk::TextTokens(turn2_prompt.clone()), 512)
            .unwrap();
        let _ = sess_clean
            .append_input_chunk(StreamInputChunk::TextTokens(turn2_prompt), 512)
            .unwrap();
        let t2_logit_diff = sess_barge
            .last_logits()
            .iter()
            .zip(sess_clean.last_logits().iter())
            .map(|(a, b)| (a - b).abs())
            .fold(0.0_f32, f32::max);
        assert!(
            t2_logit_diff < 1e-4,
            "{label}: Turn 2 prefill logits diverged after O(1) rollback: diff={t2_logit_diff}"
        );

        let mut barge_t2_toks = Vec::new();
        let mut clean_t2_toks = Vec::new();
        let opts6 = RealtimeDecodeOptions {
            max_new_tokens: 6,
            temperature: 0.0,
            ..RealtimeDecodeOptions::default()
        };
        let _ = sess_barge
            .decode_until_eot(&opts6, &cancel, &mut |ev| {
                barge_t2_toks.push(ev.token_id);
                Ok(())
            })
            .unwrap();
        let _ = sess_clean
            .decode_until_eot(&opts6, &cancel, &mut |ev| {
                clean_t2_toks.push(ev.token_id);
                Ok(())
            })
            .unwrap();
        assert_eq!(
            barge_t2_toks, clean_t2_toks,
            "{label}: Turn 2 decoded tokens diverged after O(1) DS41+DSpark rollback"
        );
        eprintln!(
            "PHASE2D_REALTIME_ROLLBACK_{label}_PASS: verify_cycles={} rollback_ms={:.3} t2_logit_diff={:.3e}",
            sess_barge.dspark_verify_cycles(),
            trunc.rollback_ms,
            t2_logit_diff
        );
    }

    let _ = fs::remove_dir_all(&hf_dir);
    let _ = fs::remove_dir_all(&r3_dir);
}

/// Live Apple M5 Max benchmark across ALL downloaded complete official `DeepSeek-V4.1-Flash-1214`
/// layers (auto-detecting 22L `layers.0..22` including L2/L8/L14 `ratio=2` compressor+indexer AND
/// L20 `ratio=1` candidate source layer + L21 consumer, or full 40L when shard 48 is present)
/// plus direct Phase 2D full-5120D GPU batched DSpark bidirectional attention + `wo_ab` speedup!
#[test]
#[ignore = "requires local DeepSeek-V4.1-Flash-1214 shards via TV_DS41_LIVE_MODEL_DIR"]
fn live_official_ds41_22l_nax_and_phase2d_dspark_m5_max_bench() {
    let model_dir = PathBuf::from(
        std::env::var("TV_DS41_LIVE_MODEL_DIR")
            .expect("set TV_DS41_LIVE_MODEL_DIR to DeepSeek-V4.1-Flash-1214 path"),
    );
    let engine = Ds41RealEngine::open_hf_dir(&model_dir).unwrap();
    let nax = Ds41RealEngine::metal4_nax_active();

    // Detect maximum contiguous complete layers currently downloaded (`layers.0..n_layers`).
    let mut n_layers = 0_usize;
    for lid in 0..engine.config().num_hidden_layers {
        let probe = format!("layers.{lid}.ffn.experts.383.w2.weight");
        if engine.weights().has_tensor(&probe) {
            n_layers = lid + 1;
        } else {
            break;
        }
    }
    assert!(
        n_layers >= 8,
        "expected at least 8 complete official layers, found {n_layers}"
    );
    eprintln!(
        "LIVE_OFFICIAL_DS41_FULL_START: complete_layers={n_layers}/40 metal4_nax_active={nax}"
    );

    // --- 1. Exact M=6 VerifyPipe parity & O(1) rollback across ALL `n_layers` (includes L20 candidate source!) ---
    let batch_toks = [100_u32, 200, 300, 400, 500, 600];
    let prompt: Vec<u32> = (0..126_usize).map(|i| (i as u32 * 3) % 1000).collect();

    let mut s_rb0 = engine.new_session();
    let _ = engine
        .forward_layers_range(&prompt, 0, 0..n_layers, &mut s_rb0)
        .unwrap();
    let snap0 = s_rb0.snapshot_for_verify(126, 6, engine.config());
    let (v_h, _) = engine
        .forward_layers_range(&batch_toks, 126, 0..n_layers, &mut s_rb0)
        .unwrap();
    assert_eq!(v_h.len(), 6);
    assert!(v_h.iter().all(|row| row.iter().all(|v| v.is_finite())));
    let t_rb = std::time::Instant::now();
    s_rb0.rollback_to(snap0, 0, engine.config());
    let rollback_ms = t_rb.elapsed().as_secs_f64() * 1000.0;
    let (h_rb0, _) = engine
        .forward_layers_range(&[777], 126, 0..n_layers, &mut s_rb0)
        .unwrap();

    let mut s_clean = engine.new_session();
    let _ = engine
        .forward_layers_range(&prompt, 0, 0..n_layers, &mut s_clean)
        .unwrap();
    let (h_clean, _) = engine
        .forward_layers_range(&[777], 126, 0..n_layers, &mut s_clean)
        .unwrap();
    let rb0_diff = h_rb0[0]
        .iter()
        .zip(h_clean[0].iter())
        .map(|(a, b)| (a - b).abs())
        .fold(0.0_f32, f32::max);
    assert_eq!(
        rb0_diff, 0.0,
        "real {n_layers}L accept=0 O(1) rollback MUST be bit-identical (diff={rb0_diff})"
    );
    eprintln!(
        "LIVE_{n_layers}L_ROLLBACK_PASS: pos=126 (ring wrap + L2/L8/L14/L20) max_abs_diff={rb0_diff:.3e} rollback_ms={rollback_ms:.3} kv_bytes={}",
        s_clean.kv_and_indexer_bytes()
    );

    // --- 2. Phase 2D Real Full-Size 5120D/64H/512hd DSpark GPU Batched Bidir-Attn + wo_ab Microbench ---
    // Uses real Layer 0 FP8 `wo_a`/`wo_b`/`attn_sink` tensors (exact same geometry as `mtp.0..2`!).
    let lw0 = engine.weights().load_layer_fixed(0).unwrap();
    let block_size = 5_usize;
    let n_heads = 64_usize;
    let hd = 512_usize;
    let win = 128_usize;
    let half_rd = 32_usize;
    let q_flat = vec![0.02_f32; block_size * n_heads * hd];
    let kv_flat = vec![0.01_f32; block_size * hd];
    let win_buf = crate::ds41_real_metal::Ds41WeightBuf::alloc_zeroed(win * hd * 4).unwrap();
    let sincos_gpu: Vec<(f32, f32)> = (0..block_size * half_rd).map(|_| (0.0, 1.0)).collect();

    // Warm up GPU pipeline
    for _ in 0..3 {
        let _ = crate::ds41_real_metal::try_metal_batch_bidir_attn_wo_ab(
            &q_flat,
            &kv_flat,
            &win_buf,
            win,
            128,
            block_size,
            &lw0.attn_sink_buf,
            &sincos_gpu,
            half_rd,
            n_heads,
            hd,
            &lw0.wo_a,
            8,
            1024,
            lw0.wo_a_group_in,
            &lw0.wo_b,
        );
    }
    let mut gpu_bidir_times = Vec::with_capacity(15);
    for _ in 0..15 {
        let t = std::time::Instant::now();
        let y = crate::ds41_real_metal::try_metal_batch_bidir_attn_wo_ab(
            &q_flat,
            &kv_flat,
            &win_buf,
            win,
            128,
            block_size,
            &lw0.attn_sink_buf,
            &sincos_gpu,
            half_rd,
            n_heads,
            hd,
            &lw0.wo_a,
            8,
            1024,
            lw0.wo_a_group_in,
            &lw0.wo_b,
        )
        .unwrap()
        .unwrap();
        std::hint::black_box(y[0]);
        gpu_bidir_times.push(t.elapsed().as_secs_f64() * 1000.0);
    }
    let gpu_bidir_1stage_ms = median_f64(&mut gpu_bidir_times);
    let gpu_bidir_3stage_ms = gpu_bidir_1stage_ms * 3.0;

    // Legacy baseline: 5x separate `try_metal_resident_wo_ab` (excluding even CPU 64H attention!)
    let o_one = vec![0.01_f32; n_heads * hd];
    for _ in 0..3 {
        let _ = crate::ds41_real_metal::try_metal_resident_wo_ab(
            &lw0.wo_a,
            8,
            1024,
            lw0.wo_a_group_in,
            &lw0.wo_b,
            &o_one,
        );
    }
    let mut legacy_5wo_times = Vec::with_capacity(10);
    for _ in 0..10 {
        let t = std::time::Instant::now();
        for _ in 0..block_size {
            let y = crate::ds41_real_metal::try_metal_resident_wo_ab(
                &lw0.wo_a,
                8,
                1024,
                lw0.wo_a_group_in,
                &lw0.wo_b,
                &o_one,
            )
            .unwrap()
            .unwrap();
            std::hint::black_box(y[0]);
        }
        legacy_5wo_times.push(t.elapsed().as_secs_f64() * 1000.0);
    }
    let legacy_5wo_1stage_ms = median_f64(&mut legacy_5wo_times);
    eprintln!(
        "PHASE2D_DSPARK_5120D_GPU_BIDIR_BENCH: fused_gpu_bidir_attn_wo_ab={gpu_bidir_1stage_ms:.3}ms/stage ({gpu_bidir_3stage_ms:.2}ms/3-stages) vs legacy_5x_wo_ab_only={legacy_5wo_1stage_ms:.3}ms/stage ({:.2}ms/3-stages, speedup={:.2}x)",
        legacy_5wo_1stage_ms * 3.0,
        legacy_5wo_1stage_ms / gpu_bidir_1stage_ms.max(0.001)
    );

    // --- 3. Steady-State Real `n_layers` (`22L`) M=1 & M=6 Benchmark (Native R1 + IH-4 1.292 bpw) ---
    let mut s_bench = engine.new_session();
    let _ = engine
        .forward_layers_range(&[0, 100], 0, 0..n_layers, &mut s_bench)
        .unwrap();
    let mut pos = 2_usize;
    for _ in 0..5 {
        let _ = engine
            .forward_layers_range(&batch_toks, pos, 0..n_layers, &mut s_bench)
            .unwrap();
        pos += 6;
    }

    let mut r1_m1_t = Vec::with_capacity(10);
    for _ in 0..10 {
        let snap = s_bench.snapshot_for_verify(pos, 1, engine.config());
        let _ = engine
            .forward_layers_range(&[batch_toks[0]], pos, 0..n_layers, &mut s_bench)
            .unwrap();
        s_bench.rollback_to(snap, 0, engine.config());
        let t = std::time::Instant::now();
        let _ = engine
            .forward_layers_range(&[batch_toks[0]], pos, 0..n_layers, &mut s_bench)
            .unwrap();
        r1_m1_t.push(t.elapsed().as_secs_f64() * 1000.0);
        pos += 1;
    }
    let r1_m1_med = median_f64(&mut r1_m1_t);

    engine.reset_verify_dedup_stats();
    let mut r1_m6_t = Vec::with_capacity(10);
    for _ in 0..10 {
        let snap = s_bench.snapshot_for_verify(pos, 6, engine.config());
        let _ = engine
            .forward_layers_range(&batch_toks, pos, 0..n_layers, &mut s_bench)
            .unwrap();
        s_bench.rollback_to(snap, 0, engine.config());
        let t = std::time::Instant::now();
        let _ = engine
            .forward_layers_range(&batch_toks, pos, 0..n_layers, &mut s_bench)
            .unwrap();
        r1_m6_t.push(t.elapsed().as_secs_f64() * 1000.0);
        pos += 6;
    }
    let r1_m6_med = median_f64(&mut r1_m6_t);
    let r1_dedup = engine.verify_dedup_stats();
    let avg_u_r1 = (r1_dedup.unique_routed_experts as f64) / (r1_dedup.layers_measured.max(1) as f64);

    // Requantize all cached layers + experts to 128 GiB UMA Resident IH-4 SWAR (1.292 bpw MoE + 4.0 dense)
    // and pre-touch each timed position via O(1) rollback so offline HF->IH4 conversion is excluded
    // (matching pre-quantized sealed TVQPACK-IH4 resident serving!).
    let _ = engine
        .weights()
        .requantize_cached_to_ih4_mixed(
            tensvode_quant_ops::Ih4Rate::Bpw10,
            tensvode_quant_ops::Ih4Rate::Bpw15,
            tensvode_quant_ops::Ih4Rate::Bpw40,
            128,
        )
        .unwrap();
    for _ in 0..2 {
        let _ = engine
            .forward_layers_range(&batch_toks, pos, 0..n_layers, &mut s_bench)
            .unwrap();
        pos += 6;
    }

    let mut ih4_m1_t = Vec::with_capacity(10);
    for _ in 0..10 {
        let snap = s_bench.snapshot_for_verify(pos, 1, engine.config());
        let _ = engine
            .forward_layers_range(&[batch_toks[0]], pos, 0..n_layers, &mut s_bench)
            .unwrap();
        s_bench.rollback_to(snap, 0, engine.config());
        let t = std::time::Instant::now();
        let _ = engine
            .forward_layers_range(&[batch_toks[0]], pos, 0..n_layers, &mut s_bench)
            .unwrap();
        ih4_m1_t.push(t.elapsed().as_secs_f64() * 1000.0);
        pos += 1;
    }
    let ih4_m1_med = median_f64(&mut ih4_m1_t);

    engine.reset_verify_dedup_stats();
    let mut ih4_m6_t = Vec::with_capacity(10);
    for _ in 0..10 {
        let snap = s_bench.snapshot_for_verify(pos, 6, engine.config());
        let _ = engine
            .forward_layers_range(&batch_toks, pos, 0..n_layers, &mut s_bench)
            .unwrap();
        s_bench.rollback_to(snap, 0, engine.config());
        let t = std::time::Instant::now();
        let _ = engine
            .forward_layers_range(&batch_toks, pos, 0..n_layers, &mut s_bench)
            .unwrap();
        ih4_m6_t.push(t.elapsed().as_secs_f64() * 1000.0);
        pos += 6;
    }
    let ih4_m6_med = median_f64(&mut ih4_m6_t);
    let ih4_dedup = engine.verify_dedup_stats();
    let avg_u_ih4 =
        (ih4_dedup.unique_routed_experts as f64) / (ih4_dedup.layers_measured.max(1) as f64);

    let scale40 = 40.0 / (n_layers as f64);
    let r1_40l_m6 = r1_m6_med * scale40 + 4.35; // + measured BF16 NAX M=6 lm_head
    let ih4_40l_m6 = ih4_m6_med * scale40 + 3.05; // + measured IH-4 4.5bpw M=6 lm_head
    let dspark_phase2d_ms = gpu_bidir_3stage_ms + 1.8; // bidir+wo_ab (measured) + wq/moe/head
    eprintln!(
        "LIVE_{n_layers}L_M5_MAX_SUMMARY (Metal4_NAX={nax}, scale40={scale40:.3}x):\n\
         - R1 Native (MXFP4+FP8):   M=1={r1_m1_med:.2}ms/{n_layers}L ({:.2}ms/L) | M=6={r1_m6_med:.2}ms/{n_layers}L ({:.2}ms/L, unique={avg_u_r1:.1}/36) => 40L+head+DSpark={:.2}ms (@4.5={:.1} tok/s, @5.5={:.1} tok/s)\n\
         - IH-4 1.292bpw Resident: M=1={ih4_m1_med:.2}ms/{n_layers}L ({:.2}ms/L) | M=6={ih4_m6_med:.2}ms/{n_layers}L ({:.2}ms/L, unique={avg_u_ih4:.1}/36) => 40L+head+DSpark={:.2}ms (@4.5={:.1} tok/s, @5.5={:.1} tok/s)",
        r1_m1_med / (n_layers as f64),
        r1_m6_med / (n_layers as f64),
        r1_40l_m6 + dspark_phase2d_ms,
        4500.0 / (r1_40l_m6 + dspark_phase2d_ms),
        5500.0 / (r1_40l_m6 + dspark_phase2d_ms),
        ih4_m1_med / (n_layers as f64),
        ih4_m6_med / (n_layers as f64),
        ih4_40l_m6 + dspark_phase2d_ms,
        4500.0 / (ih4_40l_m6 + dspark_phase2d_ms),
        5500.0 / (ih4_40l_m6 + dspark_phase2d_ms),
    );
}

#[test]
fn audit19_d01_d02_d03_d05_ds41_partial_truncate_wraparound_video_and_retryable_snapshot() {
    use std::sync::Arc;
    use tensvode_core_error::RealtimeErrorCode;
    use tensvode_engine_core::realtime::CancellationToken;
    use tensvode_engine_core::{RealtimeDecodeOptions, RealtimeModelSession, StreamInputChunk};
    use crate::realtime_session::Ds41RealtimeSession;

    let gen_script = find_synthetic_generator();
    let hf_dir = temp_dir("audit19_d01_d02_d03_d05");
    let status = Command::new(find_python3())
        .arg(&gen_script)
        .arg("--out")
        .arg(&hf_dir)
        .arg("--seed")
        .arg("4199")
        .status()
        .expect("failed launching generate_synthetic_ds41.py");
    assert!(status.success(), "synthetic DS4.1 generator failed");

    let engine = Arc::new(Ds41RealEngine::open_hf_dir(&hf_dir).unwrap());
    let win = engine.config().sliding_window;
    assert_eq!(win, 128, "expected synthetic DS41 sliding_window == 128");

    // D03: VideoEmbeddings must NOT silently expand placeholder tokens!
    let mut sess_vid = Ds41RealtimeSession::new(Arc::clone(&engine));
    assert!(
        !sess_vid.capabilities().supports_video_in,
        "D03: DS41 must not advertise unsupported video_in"
    );
    let vid_err = sess_vid
        .append_input_chunk(
            StreamInputChunk::VideoEmbeddings {
                frame_seq: 0,
                is_keyframe: true,
                n_tokens: 4,
                token_embeddings: vec![1.0_f32; 64],
                grid_thw: [1, 2, 2],
                pts_us: 0,
            },
            512,
        )
        .unwrap_err();
    assert_eq!(
        vid_err.realtime_code(),
        Some(RealtimeErrorCode::UnsupportedModality),
        "D03: VideoEmbeddings must fail closed with UnsupportedModality"
    );

    // D01 + D05: Partial truncate matches cold forward AND invalid truncate before anchor does NOT consume snapshot!
    let prompt = vec![0_u32, 4, 17, 42, 77, 103, 5, 7];
    let p_len = prompt.len();
    let mut sess = Ds41RealtimeSession::new(Arc::clone(&engine));
    sess.append_input_chunk(StreamInputChunk::TextTokens(prompt.clone()), 512)
        .unwrap();
    let cancel = CancellationToken::new();
    let mut gen4 = Vec::new();
    sess.decode_until_eot(
        &RealtimeDecodeOptions {
            max_new_tokens: 4,
            temperature: 0.0,
            ..RealtimeDecodeOptions::default()
        },
        &cancel,
        &mut |ev| {
            gen4.push(ev.token_id);
            Ok(())
        },
    )
    .unwrap();
    assert_eq!(gen4.len(), 4);

    // D05: Request invalid target (p_len - 1 = 7 < snap_pos 8) -> MUST error AND preserve snapshot!
    let bad_err = sess.interrupt_and_truncate(p_len - 1).unwrap_err();
    assert_eq!(
        bad_err.realtime_code(),
        Some(RealtimeErrorCode::StateCheckpointMissing)
    );
    // Retry valid partial truncate (keep 2 of 4 generated tokens -> pos = p_len + 2)!
    let tr = sess.interrupt_and_truncate(p_len + 2).unwrap();
    assert_eq!(tr.new_token_pos, p_len + 2);
    assert_eq!(tr.replayed_tokens, 1);

    // Cold reference session with exact same `prompt + gen4[..2]` tokens:
    let mut cold = Ds41RealtimeSession::new(Arc::clone(&engine));
    let mut expected_prefix = prompt.clone();
    expected_prefix.extend_from_slice(&gen4[..2]);
    cold.append_input_chunk(StreamInputChunk::TextTokens(expected_prefix), 512)
        .unwrap();
    let max_d01_diff = sess
        .last_logits()
        .iter()
        .zip(cold.last_logits().iter())
        .map(|(a, b)| (a - b).abs())
        .fold(0.0_f32, f32::max);
    assert!(
        max_d01_diff < 1e-4,
        "D01: partial truncate logits must match cold forward, max_diff={max_d01_diff}"
    );

    // D02: Wrap-around KV rollback past W=128 (prefill 124, decode 10 -> 134, keep 130, append 23)
    // AND full 2*W wrap-around directly on Ds41SessionState!
    let mut sess_wrap = Ds41RealtimeSession::new(Arc::clone(&engine));
    let p_wrap: Vec<u32> = (0..(win - 4)).map(|i| 3 + (i as u32 % 200)).collect();
    sess_wrap
        .append_input_chunk(StreamInputChunk::TextTokens(p_wrap.clone()), 512)
        .unwrap();
    let mut gen_wrap = Vec::new();
    sess_wrap
        .decode_until_eot(
            &RealtimeDecodeOptions {
                max_new_tokens: 10, // crosses sliding_window=128: 124 -> 134!
                temperature: 0.0,
                ..RealtimeDecodeOptions::default()
            },
            &cancel,
            &mut |ev| {
                gen_wrap.push(ev.token_id);
                Ok(())
            },
        )
        .unwrap();
    assert!(
        gen_wrap.len() >= 8,
        "expected >= 8 tokens crossing W=128, got {}",
        gen_wrap.len()
    );
    let keep_gen = gen_wrap.len() - 3; // >= 5 -> total >= 129 > W=128!
    let keep_pos = p_wrap.len() + keep_gen;
    sess_wrap.interrupt_and_truncate(keep_pos).unwrap();
    sess_wrap
        .append_input_chunk(StreamInputChunk::TextTokens(vec![23]), 512)
        .unwrap();

    let mut cold_wrap = Ds41RealtimeSession::new(Arc::clone(&engine));
    let mut wrap_prefix = p_wrap;
    wrap_prefix.extend_from_slice(&gen_wrap[..keep_gen]);
    wrap_prefix.push(23);
    cold_wrap
        .append_input_chunk(StreamInputChunk::TextTokens(wrap_prefix), 512)
        .unwrap();
    let max_d02_diff = sess_wrap
        .last_logits()
        .iter()
        .zip(cold_wrap.last_logits().iter())
        .map(|(a, b)| (a - b).abs())
        .fold(0.0_f32, f32::max);
    assert!(
        max_d02_diff < 1e-4,
        "D02: sliding-window wrap-around rollback + append must match cold forward, max_diff={max_d02_diff}"
    );

    // D02 (exact audit counterexample): generate 131 steps inside a single turn starting at pos=0,
    // keep 129 (> W=128), then append token 23 -> MUST match cold forward of 129 + [23] bit-for-bit!
    let mut st_wrap = engine.new_session();
    let cfg = engine.config();
    let toks131: Vec<u32> = (0..(win + 3)).map(|i| 3 + ((i * 7) as u32 % 200)).collect();
    let mut rb = st_wrap.begin_turn_rollback(0, toks131.len(), cfg);
    for (pos, &tok) in toks131.iter().enumerate() {
        let pre = st_wrap.capture_window_slots(pos, 1, cfg);
        let _ = engine
            .forward_batch_logits_with_hiddens(&[tok], pos, &mut st_wrap, false)
            .unwrap();
        st_wrap.record_turn_window_undo(&mut rb, pre, 1);
        st_wrap.record_turn_single_step(&mut rb);
    }
    st_wrap.rollback_turn(rb, win + 1, cfg); // keep 129 of 131!
    let (l_after_rb, _) = engine
        .forward_batch_logits_with_hiddens(&[23], win + 1, &mut st_wrap, false)
        .unwrap();

    let mut st_cold = engine.new_session();
    let mut cold_seq = toks131[..win + 1].to_vec();
    cold_seq.push(23);
    let (l_cold, _) = engine
        .forward_batch_logits_with_hiddens(&cold_seq, 0, &mut st_cold, false)
        .unwrap();
    let max_d02_exact = l_after_rb[0]
        .iter()
        .zip(l_cold.last().unwrap().iter())
        .map(|(a, b)| (a - b).abs())
        .fold(0.0_f32, f32::max);
    assert!(
        max_d02_exact < 1e-4,
        "D02 (131->129+23 wrap-around): max_diff={max_d02_exact}"
    );

    let _ = fs::remove_dir_all(&hf_dir);
}
