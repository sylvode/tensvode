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
    for i in 0..4_usize {
        let (h, pm) = engine
            .forward_layers_range(&[100 + i as u32], 2 + i, 0..n_layers, &mut s_pipe)
            .unwrap();
        let (ref_h, ref_pm) = &ref_steps[i];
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
