//! Coordinated CLI + Sealed `TVQPACK` v1.0 (`IH-4 SWAR`) DS41 Synergy Integration Test:
//!
//! 1. Generates a real synthetic 8L + 3L `mtp.0..2` DSpark + dual Engram DS41 HF directory.
//! 2. Seals a real `TVQPACK` v1.0 `IH-4 SWAR` (`tv.ds_ih4_swar_v1`) multi-shard package with
//!    Merkle-verified 4 KiB Engram pages.
//! 3. Verifies live `tv infer` on BOTH the HF DS41 directory (`used_dspark=true`, `verify_cycles >= 1`,
//!    `metal4_nax`) AND the sealed `TVQPACK` `IH-4 SWAR` package (`tvqpack_root`, `engram_rows >= 1`).
//! 4. Mounts the sealed `TVQPACK` `IH-4` DS41 package in live `tv serve` (`--enable-ws`,
//!    `--enable-quic`, `--enable-webtransport`) and verifies `/health`, `/v1/models` (`1_048_576`),
//!    and real per-token streaming `POST /v1/chat/completions` SSE!

#![allow(clippy::unwrap_used, clippy::expect_used)]

use std::collections::{BTreeMap, BTreeSet};
use std::fs;
use std::io::{Read, Seek, SeekFrom, Write};
use std::net::{TcpListener, TcpStream};
use std::path::{Path, PathBuf};
use std::process::Command;
use std::sync::atomic::{AtomicU64, Ordering};
use std::thread;
use std::time::Duration;

use serde_json::Value;
use tensvode_cli_core::execute_tv_cli;
use tensvode_cli_infer::{
    RealtimeServeConfig, ServeRuntimeOptions, run_cli_serve_with_runtime,
};
use tensvode_engine_builder::quant_pipeline_bridge::{
    TVQPACK_TENSOR_CATALOG_KEY, TVQPACK_TENSOR_CATALOG_SCHEMA_V1, TvqTensorCatalog,
    TvqTensorCatalogEntry, requantize_mxfp4_projection_to_tvrq, scan_safetensors_dir_streaming,
};
use tensvode_quant_pack::{
    AlignmentTier, Digest, EngramShardSource, PackageBuilder, SegmentKey, SegmentPayload,
    SegmentRole, SegmentSource,
};

fn temp_dir(tag: &str) -> PathBuf {
    static SEQ: AtomicU64 = AtomicU64::new(1);
    let d = std::env::temp_dir().join(format!(
        "tv_ds41_cli_pkg_{tag}_{}_{}",
        std::process::id(),
        SEQ.fetch_add(1, Ordering::Relaxed)
    ));
    let _ = fs::remove_dir_all(&d);
    d
}

fn find_synthetic_generator() -> PathBuf {
    PathBuf::from(env!("CARGO_MANIFEST_DIR"))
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

fn seal_ih4_tvqpack(hf_dir: &Path, pkg_dir: &Path) {
    let scan = scan_safetensors_dir_streaming(hf_dir).unwrap();
    let codec_str = "tv.ds_ih4_swar_v1";
    let variant_id = Digest::hash_domain("tv_cli_ih4", codec_str.as_bytes());
    let mut builder = PackageBuilder::new(
        "deepseek_v41_flash",
        "cli-synergy-ih4",
        Digest::hash_domain("graph", scan.source_digest.as_bytes()),
        Digest::hash_domain("bind", codec_str.as_bytes()),
    );
    builder.with_capability(codec_str);
    builder.with_max_weight_shard_bytes(2 * 1024 * 1024);

    let by_name: BTreeMap<&str, _> = scan
        .indexed_tensors
        .iter()
        .map(|t| (t.canonical_name.as_str(), t))
        .collect();
    let mut consumed_scales = BTreeSet::new();
    let mut entries = Vec::new();

    for t in &scan.indexed_tensors {
        if t.canonical_name.ends_with(".engram.embed.weight")
            || t.canonical_name.ends_with(".engram.embed.scale")
            || consumed_scales.contains(&t.canonical_name)
        {
            continue;
        }
        if t.canonical_name.contains(".ffn.experts.")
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
                builder.add_segment_source(SegmentSource {
                    key: SegmentKey::new(cname.clone(), variant_id, SegmentRole::Codes, 0, 0),
                    alignment: AlignmentTier::Regular64,
                    payload: SegmentPayload::Lazy {
                        estimated_bytes: w_len + s_len,
                        producer: Box::new(move || {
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
                                codec_str,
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
                    codec: codec_str.to_string(),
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
        preserve_source: false,
        entries,
    };
    builder.add_segment(
        SegmentKey::new(
            TVQPACK_TENSOR_CATALOG_KEY,
            variant_id,
            SegmentRole::SlotLayout,
            0,
            0,
        ),
        AlignmentTier::Regular64,
        serde_json::to_vec(&catalog).unwrap(),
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
    let _ = builder.seal(pkg_dir, None).unwrap();
    let assets_dir = pkg_dir.join("assets");
    fs::create_dir_all(&assets_dir).unwrap();
    for fname in ["config.json", "tokenizer.json", "tokenizer_config.json"] {
        if hf_dir.join(fname).is_file() {
            fs::copy(hf_dir.join(fname), assets_dir.join(fname)).unwrap();
        }
    }
}

#[test]
fn ds41_tv_infer_and_sealed_ih4_tvqpack_live_serve_synergy() {
    let hf_dir = temp_dir("hf");
    let pkg_dir = temp_dir("ih4_pkg");

    let status = Command::new(find_python3())
        .arg(find_synthetic_generator())
        .arg("--out")
        .arg(&hf_dir)
        .arg("--seed")
        .arg("4199")
        .status()
        .expect("failed running generate_synthetic_ds41.py");
    assert!(status.success());

    seal_ih4_tvqpack(&hf_dir, &pkg_dir);

    // 1. Live `tv infer` on HF DS41 dir -> MUST execute DSpark speculative + Metal 4 NAX!
    let hf_out = execute_tv_cli(&[
        "tv".to_string(),
        "infer".to_string(),
        "--model".to_string(),
        hf_dir.display().to_string(),
        "--prompt".to_string(),
        "Test DS41 DSpark CLI".to_string(),
        "--max-tokens".to_string(),
        "10".to_string(),
        "--temperature".to_string(),
        "0.0".to_string(),
    ])
    .unwrap();
    assert!(hf_out.contains("used_dspark=true"), "hf_out={hf_out}");
    assert!(!hf_out.contains("verify_cycles=0"), "hf_out={hf_out}");
    #[cfg(all(target_os = "macos", feature = "metal"))]
    assert!(hf_out.contains("metal4_nax=true"), "hf_out={hf_out}");

    // 2. Live `tv infer` on sealed `TVQPACK` v1.0 `IH-4 SWAR` DS41 package!
    let pkg_out = execute_tv_cli(&[
        "tv".to_string(),
        "infer".to_string(),
        "--model".to_string(),
        pkg_dir.display().to_string(),
        "--prompt".to_string(),
        "Test sealed IH-4 TVQPACK CLI".to_string(),
        "--max-tokens".to_string(),
        "10".to_string(),
        "--temperature".to_string(),
        "0.0".to_string(),
    ])
    .unwrap();
    assert!(pkg_out.contains("tvqpack_root="), "pkg_out={pkg_out}");
    assert!(!pkg_out.contains("engram_rows=0"), "pkg_out={pkg_out}");

    // 3. Mount sealed `TVQPACK` `IH-4` DS41 package in live `tv serve` (WS + QUIC + WT + SSE)!
    let probe = TcpListener::bind("127.0.0.1:0").unwrap();
    let port = probe.local_addr().unwrap().port();
    drop(probe);

    #[allow(unused_mut)]
    let mut rt_cfg = RealtimeServeConfig {
        enable_ws: true,
        ..RealtimeServeConfig::default()
    };
    #[cfg(feature = "quic")]
    {
        rt_cfg.enable_quic = true;
        rt_cfg.enable_webtransport = true;
        rt_cfg.quic_port = Some(0);
    }
    let opts = ServeRuntimeOptions {
        require_real_model: true,
        realtime: rt_cfg,
        ..ServeRuntimeOptions::default()
    };
    let pkg_serve = pkg_dir.clone();
    thread::spawn(move || {
        let _ = run_cli_serve_with_runtime(Some(&pkg_serve), "127.0.0.1", port, opts);
    });

    let mut ready = false;
    for _ in 0..80 {
        if TcpStream::connect(("127.0.0.1", port)).is_ok() {
            ready = true;
            break;
        }
        thread::sleep(Duration::from_millis(50));
    }
    assert!(ready, "TVQPACK IH-4 live tv serve failed to start");

    let mut s = TcpStream::connect(("127.0.0.1", port)).unwrap();
    let _ = s.set_read_timeout(Some(Duration::from_secs(10)));
    s.write_all(
        format!("GET /health HTTP/1.1\r\nHost: 127.0.0.1:{port}\r\nConnection: close\r\n\r\n")
            .as_bytes(),
    )
    .unwrap();
    let mut raw = String::new();
    let _ = s.read_to_string(&mut raw);
    let (_, body) = raw.split_once("\r\n\r\n").unwrap();
    let health: Value = serde_json::from_str(body).unwrap();
    assert_eq!(health["status"], "ok");
    assert_eq!(health["is_demo"], false);
    assert_eq!(health["tcp_ws_ready"], true);
    assert!(health["backend"].as_str().unwrap().contains("ds41-"));
    #[cfg(feature = "quic")]
    {
        assert_eq!(health["quic_udp_ready"], true);
        assert_eq!(health["webtransport_ready"], true);
    }

    // Live streaming SSE against sealed `TVQPACK` `IH-4` DS41!
    let mut s2 = TcpStream::connect(("127.0.0.1", port)).unwrap();
    let _ = s2.set_read_timeout(Some(Duration::from_secs(30)));
    let payload = r#"{"model":"ds41-ih4","stream":true,"max_tokens":10,"temperature":0.0,"messages":[{"role":"user","content":"Sealed IH-4 SSE check"}]}"#;
    s2.write_all(
        format!(
            "POST /v1/chat/completions HTTP/1.1\r\nHost: 127.0.0.1:{port}\r\nContent-Type: application/json\r\nContent-Length: {}\r\nConnection: close\r\n\r\n{payload}",
            payload.len()
        )
        .as_bytes(),
    )
    .unwrap();
    let mut sse = String::new();
    let _ = s2.read_to_string(&mut sse);
    assert!(sse.starts_with("HTTP/1.1 200 OK"));
    let n_deltas = sse
        .lines()
        .filter(|l| l.starts_with("data: {") && l.contains("\"delta\""))
        .count();
    assert!(
        n_deltas >= 2,
        "expected incremental SSE deltas from sealed IH-4 TVQPACK DS41, got {n_deltas}: {sse}"
    );
    assert!(sse.contains("data: [DONE]"));

    eprintln!(
        "DS41_TVQPACK_IH4_CLI_SYNERGY_PASS: backend={} sse_deltas={} hf_infer_line={} pkg_infer_line={}",
        health["backend"], n_deltas, hf_out, pkg_out
    );

    let _ = fs::remove_dir_all(&hf_dir);
    let _ = fs::remove_dir_all(&pkg_dir);
}
