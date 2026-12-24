//! End-to-end verification for `sd.model-load-plan/1` emission across model import, cache hit,
//! live HTTP hot-swap, and rollback (`UX03`), plus cross-binary `sd model compare`
//! (`sd.model-load-compare/1`) covering `M5-01`..`M5-05`, `R2-07` (all 5 groups), and
//! undeclared / tampered shard negative controls.

#![allow(clippy::unwrap_used, clippy::expect_used)]

use std::io::{Read, Write};
use std::net::{SocketAddr, TcpListener, TcpStream};
use std::path::{Path, PathBuf};
use std::process::Command;

use serde_json::{Value, json};
use tensvode_cli_infer::{ServeRuntimeOptions, serve_model_dir_on_listener_bounded};
use tensvode_engine_sdk::{
    MultiLoraAdapterBundle, MultiLoraTargetEntry, SD_MODEL_LOAD_COMPARE_SCHEMA,
    SD_MODEL_LOAD_PLAN_SCHEMA, SdLoadPlanLifecycle, SdModelLoadPlan, TV_LORA_V2_SCHEMA_VERSION,
    build_sd_model_load_plan, compare_sd_report_json_with_load_plan,
    compute_model_identity_receipt,
};

fn serialize_f32_safetensors(tensors: &[(&str, &[usize], &[f32])]) -> Vec<u8> {
    let mut header_entries = Vec::with_capacity(tensors.len());
    let mut payload = Vec::new();
    for (name, shape, data) in tensors {
        let start = payload.len();
        for &v in *data {
            payload.extend_from_slice(&v.to_le_bytes());
        }
        let end = payload.len();
        let shape_str = shape
            .iter()
            .map(ToString::to_string)
            .collect::<Vec<_>>()
            .join(",");
        header_entries.push(format!(
            r#""{name}":{{"dtype":"F32","shape":[{shape_str}],"data_offsets":[{start},{end}]}}"#
        ));
    }
    let header = format!("{{{}}}", header_entries.join(","));
    let mut out = Vec::with_capacity(8 + header.len() + payload.len());
    out.extend_from_slice(&(header.len() as u64).to_le_bytes());
    out.extend_from_slice(header.as_bytes());
    out.extend_from_slice(&payload);
    out
}

/// Builds a 2-shard indexed 1M-context (`1,048,576`) Qwen2 HF SafeTensors directory plus a
/// cryptographically bound `tv-lora-v2` adapter directory.
fn build_two_shard_hf_1m_and_lora_v2(base_dir: &Path, adapter_dir: &Path) {
    std::fs::create_dir_all(base_dir).unwrap();
    let config_json = r#"{
        "model_type": "qwen2",
        "num_hidden_layers": 1,
        "hidden_size": 8,
        "num_attention_heads": 2,
        "num_key_value_heads": 1,
        "intermediate_size": 12,
        "vocab_size": 16,
        "rms_norm_eps": 1e-6,
        "rope_theta": 1000000.0,
        "max_position_embeddings": 1048576
    }"#;
    std::fs::write(base_dir.join("config.json"), config_json).unwrap();

    let tokenizer_json = r#"{
        "version": "1.0",
        "added_tokens": [
            {"id": 14, "content": "<|im_start|>", "special": true},
            {"id": 15, "content": "<|im_end|>", "special": true}
        ],
        "model": {
            "type": "BPE",
            "vocab": {
                "S": 0, "E": 1, "C": 2, "\u0120": 3, "k": 4, "e": 5, "y": 6,
                "SE": 7, "SEC": 8, "\u0120k": 9, "\u0120ke": 10, "\u0120key": 11,
                "A": 12, "B": 13
            },
            "merges": ["S E", "SE C", "\u0120 k", "\u0120k e", "\u0120ke y"]
        }
    }"#;
    std::fs::write(base_dir.join("tokenizer.json"), tokenizer_json).unwrap();

    let fill = |len: usize, scale: f32| -> Vec<f32> {
        (0..len)
            .map(|i| (((i * 7 + 3) % 13) as f32 - 6.0) * scale)
            .collect()
    };
    let embed = fill(16 * 8, 0.05);
    let final_norm = vec![1.0_f32; 8];
    let lm_head = fill(16 * 8, 0.04);
    let in_norm = vec![1.0_f32; 8];
    let q_w = fill(8 * 8, 0.03);
    let k_w = fill(4 * 8, 0.03);
    let v_w = fill(4 * 8, 0.03);
    let q_b = fill(8, 0.01);
    let k_b = fill(4, 0.01);
    let v_b = fill(4, 0.01);
    let o_w = fill(8 * 8, 0.03);
    let post_norm = vec![1.0_f32; 8];
    let gate_w = fill(12 * 8, 0.03);
    let up_w = fill(12 * 8, 0.03);
    let down_w = fill(8 * 12, 0.03);

    let part1 = serialize_f32_safetensors(&[
        ("model.embed_tokens.weight", &[16, 8], &embed),
        ("model.layers.0.input_layernorm.weight", &[8], &in_norm),
        ("model.layers.0.self_attn.q_proj.weight", &[8, 8], &q_w),
        ("model.layers.0.self_attn.k_proj.weight", &[4, 8], &k_w),
        ("model.layers.0.self_attn.v_proj.weight", &[4, 8], &v_w),
        ("model.layers.0.self_attn.q_proj.bias", &[8], &q_b),
        ("model.layers.0.self_attn.k_proj.bias", &[4], &k_b),
        ("model.layers.0.self_attn.v_proj.bias", &[4], &v_b),
        ("model.layers.0.self_attn.o_proj.weight", &[8, 8], &o_w),
    ]);
    let part2 = serialize_f32_safetensors(&[
        (
            "model.layers.0.post_attention_layernorm.weight",
            &[8],
            &post_norm,
        ),
        ("model.layers.0.mlp.gate_proj.weight", &[12, 8], &gate_w),
        ("model.layers.0.mlp.up_proj.weight", &[12, 8], &up_w),
        ("model.layers.0.mlp.down_proj.weight", &[8, 12], &down_w),
        ("model.norm.weight", &[8], &final_norm),
        ("lm_head.weight", &[16, 8], &lm_head),
    ]);
    std::fs::write(base_dir.join("part1.safetensors"), part1).unwrap();
    std::fs::write(base_dir.join("part2.safetensors"), part2).unwrap();

    let index_json = json!({
        "metadata": { "total_size": 3024 },
        "weight_map": {
            "model.embed_tokens.weight": "part1.safetensors",
            "model.layers.0.input_layernorm.weight": "part1.safetensors",
            "model.layers.0.self_attn.q_proj.weight": "part1.safetensors",
            "model.layers.0.self_attn.k_proj.weight": "part1.safetensors",
            "model.layers.0.self_attn.v_proj.weight": "part1.safetensors",
            "model.layers.0.self_attn.q_proj.bias": "part1.safetensors",
            "model.layers.0.self_attn.k_proj.bias": "part1.safetensors",
            "model.layers.0.self_attn.v_proj.bias": "part1.safetensors",
            "model.layers.0.self_attn.o_proj.weight": "part1.safetensors",
            "model.layers.0.post_attention_layernorm.weight": "part2.safetensors",
            "model.layers.0.mlp.gate_proj.weight": "part2.safetensors",
            "model.layers.0.mlp.up_proj.weight": "part2.safetensors",
            "model.layers.0.mlp.down_proj.weight": "part2.safetensors",
            "model.norm.weight": "part2.safetensors",
            "lm_head.weight": "part2.safetensors"
        }
    });
    std::fs::write(
        base_dir.join("model.safetensors.index.json"),
        serde_json::to_string_pretty(&index_json).unwrap(),
    )
    .unwrap();

    let base_rcpt =
        compute_model_identity_receipt(Some(base_dir), "tiny-qwen2-1m", "tier0-cpu", None, None)
            .unwrap();
    let mut lora = MultiLoraAdapterBundle {
        schema_version: TV_LORA_V2_SCHEMA_VERSION.to_string(),
        artifact_id: "lora-v2-sd-r5".to_string(),
        run_id: "run-sd-r5".to_string(),
        magnitude_mode: "plain_lora".to_string(),
        base_model_id: "tiny-qwen2-1m".to_string(),
        base_sha256: base_rcpt.base_sha256,
        tokenizer_sha256: base_rcpt.tokenizer_sha256,
        registry_sha256: "c".repeat(64),
        weights_sha256: String::new(),
        bundle_sha256: String::new(),
        targets: vec![MultiLoraTargetEntry {
            canonical_key: "gqa_blocks.0.o_proj".to_string(),
            layer_idx: 0,
            in_features: 8,
            out_features: 8,
            rank: 2,
            alpha: 4.0,
            scaling: 2.0,
            lora_a_sha256: String::new(),
            lora_b_sha256: String::new(),
            lora_a: vec![0.05_f32; 16],
            lora_b: vec![0.08_f32; 16],
        }],
    };
    lora.save_to_dir(adapter_dir).unwrap();
}

fn http_json(addr: SocketAddr, method: &str, path: &str, body: Option<&Value>) -> (u16, Value) {
    let payload = body.map(Value::to_string).unwrap_or_default();
    let req = if body.is_some() {
        format!(
            "{method} {path} HTTP/1.1\r\nHost: {addr}\r\nContent-Type: application/json\r\nContent-Length: {}\r\nConnection: close\r\n\r\n{payload}",
            payload.len()
        )
    } else {
        format!("{method} {path} HTTP/1.1\r\nHost: {addr}\r\nConnection: close\r\n\r\n")
    };
    let mut sock = TcpStream::connect(addr).unwrap();
    sock.write_all(req.as_bytes()).unwrap();
    sock.flush().unwrap();
    let mut raw = String::new();
    sock.read_to_string(&mut raw).unwrap();
    let code = raw
        .lines()
        .next()
        .and_then(|l| l.split_whitespace().nth(1))
        .and_then(|s| s.parse::<u16>().ok())
        .unwrap_or(0);
    let json_body = raw.split_once("\r\n\r\n").map(|(_, b)| b).unwrap_or("{}");
    let val: Value = serde_json::from_str(json_body)
        .unwrap_or_else(|e| panic!("invalid JSON from {method} {path} (code={code}): {e}\n{raw}"));
    (code, val)
}

fn assert_valid_load_plan_wire(plan: &Value, expected_source: &str) {
    assert_eq!(plan["schema"].as_str(), Some(SD_MODEL_LOAD_PLAN_SCHEMA));
    assert_eq!(plan["source"].as_str(), Some(expected_source));
    assert_eq!(plan["digest_mode"].as_str(), Some("sha256"));
    assert!(
        plan["plan_id"]
            .as_str()
            .is_some_and(|id| id.starts_with("tvplan-"))
    );
    let objs = plan["objects"].as_array().expect("objects array");
    assert!(!objs.is_empty());
    for obj in objs {
        assert!(obj["relative_path"].as_str().is_some_and(|s| !s.is_empty()));
        assert!(obj["size_bytes"].as_u64().is_some_and(|n| n > 0));
        assert!(obj["sha256"].as_str().is_some_and(|h| h.len() == 64));
        assert!(obj["tensors"].is_array());
        assert!(obj["role"].as_str().is_some_and(|r| !r.is_empty()));
    }
}

fn resolve_optional_sd_binary() -> Option<PathBuf> {
    if let Ok(env_bin) = std::env::var("SD_BIN") {
        let p = PathBuf::from(env_bin.trim());
        if p.is_file() {
            return Some(p);
        }
    }
    // Sibling workspace lookup (`.../worker/sddev/worktrees/next/target/{release,debug}/sd`)
    // derived dynamically from `CARGO_MANIFEST_DIR` so zero machine-specific paths appear in source.
    let worker_root = Path::new(env!("CARGO_MANIFEST_DIR")).ancestors().nth(5)?;
    for rel in [
        "sddev/worktrees/next/target/release/sd",
        "sddev/worktrees/next/target/debug/sd",
    ] {
        let cand = worker_root.join(rel);
        if cand.is_file() {
            return Some(cand);
        }
    }
    None
}

#[test]
fn sd_r5_lifecycle_import_cache_hit_hot_swap_rollback_and_tamper_abort_e2e() {
    let root = std::env::temp_dir().join(format!("tv_sd_r5_lifecycle_{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&root);
    let base_dir = root.join("hf_base_1m");
    let adapter_dir = root.join("lora_v2");
    build_two_shard_hf_1m_and_lora_v2(&base_dir, &adapter_dir);

    // Verify cache-hit lifecycle detection when `tensvode-pull.meta` is present in a cached model dir.
    let cached_clone = root.join("cached_hf");
    std::fs::create_dir_all(&cached_clone).unwrap();
    for name in [
        "config.json",
        "tokenizer.json",
        "model.safetensors.index.json",
        "part1.safetensors",
        "part2.safetensors",
    ] {
        std::fs::copy(base_dir.join(name), cached_clone.join(name)).unwrap();
    }
    std::fs::write(
        cached_clone.join("tensvode-pull.meta"),
        "slug=tiny-qwen2-1m\n",
    )
    .unwrap();
    let cache_plan = build_sd_model_load_plan(
        &cached_clone,
        None,
        tensvode_engine_sdk::detect_initial_load_plan_lifecycle(&cached_clone),
        None,
    )
    .unwrap();
    assert_eq!(cache_plan.source, "tv.cache_hit");

    // Start live HTTP `tv serve` on `base_dir` (11 bounded HTTP requests).
    let listener = TcpListener::bind("127.0.0.1:0").unwrap();
    let addr = listener.local_addr().unwrap();
    let base_for_srv = base_dir.clone();
    let srv = std::thread::spawn(move || {
        serve_model_dir_on_listener_bounded(
            &listener,
            &base_for_srv,
            ServeRuntimeOptions {
                allow_builtin_jev: true,
                ..ServeRuntimeOptions::default()
            },
            11,
        )
        .unwrap()
    });

    // Req 1: Startup `GET /v1/tensvode/load-plan` -> `tv.import` with 2 indexed shards & real tensors!
    let (c1, plan_import) = http_json(addr, "GET", "/v1/tensvode/load-plan", None);
    assert_eq!(c1, 200, "{plan_import}");
    assert_valid_load_plan_wire(&plan_import, "tv.import");
    assert_eq!(plan_import["objects"].as_array().unwrap().len(), 2);
    assert!(
        !plan_import["objects"][0]["tensors"]
            .as_array()
            .unwrap()
            .is_empty()
    );

    // Save clean base plan as an approved baseline plan on disk.
    let approved_base_plan_path = root.join("approved_base_plan.json");
    std::fs::write(
        &approved_base_plan_path,
        serde_json::to_string_pretty(&plan_import).unwrap(),
    )
    .unwrap();

    // Req 2: `POST /v1/tensvode/adapter/stage` -> cold stage emits `tv.hot_swap` load plan.
    let (c2, stage_res) = http_json(
        addr,
        "POST",
        "/v1/tensvode/adapter/stage",
        Some(&json!({ "adapter_dir": adapter_dir.to_string_lossy() })),
    );
    assert_eq!(c2, 200, "{stage_res}");
    let snap_id = stage_res["snapshot_id"].as_str().unwrap().to_string();
    assert_valid_load_plan_wire(&stage_res["load_plan"], "tv.hot_swap");

    // Req 3 (Negative Control — Undeclared 3rd shard `M5-02` before activate):
    // Drop `rogue.safetensors` into `base_dir` -> activate MUST abort with 409 (`object_set`)
    // and preserve `base-g0`!
    let rogue_path = base_dir.join("rogue.safetensors");
    std::fs::write(
        &rogue_path,
        serialize_f32_safetensors(&[("rogue.w", &[1], &[1.0_f32])]),
    )
    .unwrap();
    let (c3, err_rogue) = http_json(
        addr,
        "POST",
        "/v1/tensvode/adapter/activate",
        Some(&json!({ "snapshot_id": snap_id })),
    );
    assert_eq!(c3, 409, "{err_rogue}");
    assert!(
        err_rogue["error"]["message"]
            .as_str()
            .unwrap()
            .contains("rogue.safetensors"),
        "{err_rogue}"
    );
    std::fs::remove_file(&rogue_path).unwrap();

    // Req 4: Confirm active snapshot is STILL `base-g0` after aborted hot-swap!
    let (c4, st_after_rogue) = http_json(addr, "GET", "/v1/tensvode/adapter/status", None);
    assert_eq!(c4, 200);
    assert_eq!(
        st_after_rogue["active_snapshot_id"].as_str(),
        Some("base-g0")
    );

    // Req 5 (Negative Control — Tampered shard before activate):
    // Flip 1 byte in `part2.safetensors` -> activate MUST abort with 409 (`digest_mismatch`)!
    let p2_path = base_dir.join("part2.safetensors");
    let orig_p2 = std::fs::read(&p2_path).unwrap();
    let mut tampered_p2 = orig_p2.clone();
    let last_idx = tampered_p2.len() - 1;
    tampered_p2[last_idx] ^= 0x5A;
    std::fs::write(&p2_path, &tampered_p2).unwrap();
    let (c5, err_tamper) = http_json(
        addr,
        "POST",
        "/v1/tensvode/adapter/activate",
        Some(&json!({ "snapshot_id": snap_id })),
    );
    assert_eq!(c5, 409, "{err_tamper}");
    assert!(
        err_tamper["error"]["message"]
            .as_str()
            .unwrap()
            .contains("digest_mismatch"),
        "{err_tamper}"
    );
    std::fs::write(&p2_path, &orig_p2).unwrap();

    // Req 6: Clean `POST /v1/tensvode/adapter/activate` with `approved_load_plan_path` -> 200 OK (`tv.hot_swap`).
    let (c6, act_ok) = http_json(
        addr,
        "POST",
        "/v1/tensvode/adapter/activate",
        Some(&json!({
            "snapshot_id": snap_id,
            "approved_load_plan_path": approved_base_plan_path.to_string_lossy()
        })),
    );
    assert_eq!(c6, 200, "{act_ok}");
    assert_eq!(
        act_ok["active_snapshot_id"].as_str(),
        Some(snap_id.as_str())
    );
    assert_valid_load_plan_wire(&act_ok["load_plan"], "tv.hot_swap");

    // Req 7 (Negative Control — Tampered base shard before rollback):
    // Flip 1 byte in `part1.safetensors` -> rollback MUST abort with 409 and keep `snap_id` active!
    let p1_path = base_dir.join("part1.safetensors");
    let orig_p1 = std::fs::read(&p1_path).unwrap();
    let mut tampered_p1 = orig_p1.clone();
    let p1_last = tampered_p1.len() - 1;
    tampered_p1[p1_last] ^= 0x3C;
    std::fs::write(&p1_path, &tampered_p1).unwrap();
    let (c7, rb_err) = http_json(
        addr,
        "POST",
        "/v1/tensvode/adapter/rollback",
        Some(&json!({ "snapshot_id": "base-g0" })),
    );
    assert_eq!(c7, 409, "{rb_err}");
    assert!(
        rb_err["error"]["message"]
            .as_str()
            .unwrap()
            .contains("part1.safetensors"),
        "{rb_err}"
    );
    std::fs::write(&p1_path, &orig_p1).unwrap();

    // Req 8: Confirm `snap_id` remained active after aborted rollback!
    let (c8, st_after_rb_err) = http_json(addr, "GET", "/v1/tensvode/adapter/status", None);
    assert_eq!(c8, 200);
    assert_eq!(
        st_after_rb_err["active_snapshot_id"].as_str(),
        Some(snap_id.as_str())
    );

    // Req 9: Clean `POST /v1/tensvode/adapter/rollback` -> 200 OK, emits `tv.rollback`!
    let (c9, rb_ok) = http_json(
        addr,
        "POST",
        "/v1/tensvode/adapter/rollback",
        Some(&json!({
            "snapshot_id": "base-g0",
            "approved_load_plan_path": approved_base_plan_path.to_string_lossy()
        })),
    );
    assert_eq!(c9, 200, "{rb_ok}");
    assert_eq!(rb_ok["active_snapshot_id"].as_str(), Some("base-g0"));
    assert_valid_load_plan_wire(&rb_ok["load_plan"], "tv.rollback");

    // Req 10: Re-staging the same verified adapter hits warm snapshot cache -> emits `tv.cache_hit`!
    let (c10, warm_stage) = http_json(
        addr,
        "POST",
        "/v1/tensvode/adapter/stage",
        Some(&json!({ "adapter_dir": adapter_dir.to_string_lossy() })),
    );
    assert_eq!(c10, 200, "{warm_stage}");
    assert_valid_load_plan_wire(&warm_stage["load_plan"], "tv.cache_hit");

    // Req 11: `GET /v1/tensvode/load-plan` reflects the latest `tv.cache_hit` emission.
    let (c11, latest_plan) = http_json(addr, "GET", "/v1/tensvode/load-plan", None);
    assert_eq!(c11, 200);
    assert_valid_load_plan_wire(&latest_plan, "tv.cache_hit");

    assert_eq!(srv.join().unwrap(), 11);
    let _ = std::fs::remove_dir_all(&root);
}

#[test]
fn sd_r5_real_binary_compare_m5_01_to_05_and_r2_07_with_negative_controls() {
    let root = std::env::temp_dir().join(format!("tv_sd_r5_compare_matrix_{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&root);
    let sd_state = root.join("sd_state");
    std::fs::create_dir_all(&sd_state).unwrap();
    let sd_bin = resolve_optional_sd_binary();
    if let Some(ref bin) = sd_bin {
        eprintln!(
            "[sd-r5] executing real cross-binary sd CLI: {}",
            bin.display()
        );
    } else {
        eprintln!(
            "NOT_EXECUTED: external sd binary absent on this runner; verifying built-in sd.model-load-compare/1 parity"
        );
    }

    let run_sd_scan_and_compare =
        |case_id: &str, scan_target: &Path, plan: &SdModelLoadPlan, synth_report: Value| -> Value {
            let plan_file = root.join(format!("{case_id}.plan.json"));
            std::fs::write(&plan_file, plan.to_json_string_pretty().unwrap()).unwrap();

            let report_raw = if let Some(ref bin) = sd_bin {
                let out = Command::new(bin)
                    .arg("--data-dir")
                    .arg(&sd_state)
                    .args(["model", "scan"])
                    .arg(scan_target)
                    .args(["--verify-content", "--json"])
                    .output()
                    .expect("invoke `sd model scan`");
                assert!(
                    out.status.success(),
                    "`sd model scan` failed on {case_id}: {}",
                    String::from_utf8_lossy(&out.stderr)
                );
                String::from_utf8(out.stdout).unwrap()
            } else {
                serde_json::to_string_pretty(&synth_report).unwrap()
            };

            let report_file = root.join(format!("{case_id}.report.json"));
            std::fs::write(&report_file, &report_raw).unwrap();

            let builtin_cmp = compare_sd_report_json_with_load_plan(&report_raw, plan).unwrap();
            let builtin_val: Value =
                serde_json::from_str(&builtin_cmp.to_json_string().unwrap()).unwrap();

            if let Some(ref bin) = sd_bin {
                let cmp_out = Command::new(bin)
                    .arg("--data-dir")
                    .arg(&sd_state)
                    .args(["model", "compare"])
                    .arg(&report_file)
                    .arg(&plan_file)
                    .arg("--json")
                    .output()
                    .expect("invoke `sd model compare`");
                assert!(
                    cmp_out.status.success(),
                    "`sd model compare` failed on {case_id}: {}",
                    String::from_utf8_lossy(&cmp_out.stderr)
                );
                let sd_val: Value = serde_json::from_slice(&cmp_out.stdout).unwrap();
                assert_eq!(
                    sd_val["schema"].as_str(),
                    Some(SD_MODEL_LOAD_COMPARE_SCHEMA)
                );
                assert_eq!(sd_val["decision"], builtin_val["decision"], "{case_id}");
                assert_eq!(sd_val["reason"], builtin_val["reason"], "{case_id}");
                assert_eq!(
                    sd_val["missing_from_scan"], builtin_val["missing_from_scan"],
                    "{case_id}"
                );
                assert_eq!(
                    sd_val["missing_from_plan"], builtin_val["missing_from_plan"],
                    "{case_id}"
                );
                assert_eq!(
                    sd_val["digest_mismatches"], builtin_val["digest_mismatches"],
                    "{case_id}"
                );
                return sd_val;
            }
            builtin_val
        };

    // --- R2-07 Group 1: `single_alone` -> eligible / match ---
    let g1_dir = root.join("r2_07_single_alone");
    std::fs::create_dir_all(&g1_dir).unwrap();
    let g1_file = g1_dir.join("s1.safetensors");
    std::fs::write(
        &g1_file,
        serialize_f32_safetensors(&[("a", &[1], &[1.0_f32])]),
    )
    .unwrap();
    let plan_g1 = build_sd_model_load_plan(
        &g1_file,
        None,
        SdLoadPlanLifecycle::Import,
        Some("r2-07-g1"),
    )
    .unwrap();
    let cmp_g1 = run_sd_scan_and_compare(
        "r2_07_g1",
        &g1_file,
        &plan_g1,
        json!({
            "schema": "sd.model-report/1",
            "target": g1_file.to_string_lossy(),
            "checked": ["s1.safetensors"],
            "discovery_scope": "single_file",
            "coverage": "complete",
            "shard_sha256": { "s1.safetensors": plan_g1.objects[0].sha256 }
        }),
    );
    assert_eq!(cmp_g1["decision"], "eligible");
    assert_eq!(cmp_g1["reason"], "match");

    // --- M5-01 & R2-07 Group 2: `single_with_config` -> review / object_set (`config.json` unselected in single-file scan) ---
    let m5_01_dir = root.join("m5_01_single_with_config");
    std::fs::create_dir_all(&m5_01_dir).unwrap();
    let m5_01_file = m5_01_dir.join("s1.safetensors");
    std::fs::write(
        &m5_01_file,
        serialize_f32_safetensors(&[("a", &[1], &[1.0_f32])]),
    )
    .unwrap();
    std::fs::write(
        m5_01_dir.join("config.json"),
        r#"{"model_type":"qwen2","max_position_embeddings":1048576}"#,
    )
    .unwrap();
    let plan_m5_01 = build_sd_model_load_plan(
        &m5_01_file,
        None,
        SdLoadPlanLifecycle::Import,
        Some("plan-m5-01"),
    )
    .unwrap();
    let cmp_m5_01 = run_sd_scan_and_compare(
        "m5_01",
        &m5_01_file,
        &plan_m5_01,
        json!({
            "schema": "sd.model-report/1",
            "target": m5_01_file.to_string_lossy(),
            "checked": ["s1.safetensors"],
            "discovery_scope": "single_file",
            "coverage": "complete",
            "shard_sha256": { "s1.safetensors": plan_m5_01.objects[0].sha256 }
        }),
    );
    assert_eq!(cmp_m5_01["decision"], "review");
    assert_eq!(cmp_m5_01["reason"], "object_set");
    assert_eq!(cmp_m5_01["missing_from_scan"], json!(["config.json"]));

    // --- R2-07 Group 3: `directory_with_config` (unindexed directory) -> eligible / match ---
    let plan_dir_cfg = build_sd_model_load_plan(
        &m5_01_dir,
        None,
        SdLoadPlanLifecycle::CacheHit,
        Some("r2-07-dir-cfg"),
    )
    .unwrap();
    let mut dir_cfg_shas = serde_json::Map::new();
    for o in &plan_dir_cfg.objects {
        dir_cfg_shas.insert(
            o.relative_path.clone(),
            Value::String(o.sha256.clone().unwrap()),
        );
    }
    let cmp_dir_cfg = run_sd_scan_and_compare(
        "r2_07_dir_cfg",
        &m5_01_dir,
        &plan_dir_cfg,
        json!({
            "schema": "sd.model-report/1",
            "target": m5_01_dir.to_string_lossy(),
            "checked": ["config.json", "s1.safetensors"],
            "coverage": "complete",
            "shard_sha256": dir_cfg_shas
        }),
    );
    assert_eq!(cmp_dir_cfg["decision"], "eligible");
    assert_eq!(cmp_dir_cfg["reason"], "match");

    // --- M5-05 & R2-07 Group 4: `indexed_pair` (with reversed object order too!) -> eligible / match ---
    let m5_05_dir = root.join("m5_05_indexed_pair");
    std::fs::create_dir_all(&m5_05_dir).unwrap();
    std::fs::write(
        m5_05_dir.join("s1.safetensors"),
        serialize_f32_safetensors(&[("a", &[1], &[1.0_f32])]),
    )
    .unwrap();
    std::fs::write(
        m5_05_dir.join("s2.safetensors"),
        serialize_f32_safetensors(&[("b", &[1], &[2.0_f32])]),
    )
    .unwrap();
    std::fs::write(
        m5_05_dir.join("config.json"),
        r#"{"model_type":"qwen2","max_position_embeddings":1048576}"#,
    )
    .unwrap();
    std::fs::write(
        m5_05_dir.join("model.safetensors.index.json"),
        r#"{"metadata":{"total_size":8},"weight_map":{"a":"s1.safetensors","b":"s2.safetensors"}}"#,
    )
    .unwrap();
    let mut plan_m5_05 = build_sd_model_load_plan(
        &m5_05_dir,
        None,
        SdLoadPlanLifecycle::HotSwap,
        Some("plan-m5-05"),
    )
    .unwrap();
    plan_m5_05.objects.reverse(); // Verify order-independence (`M5-05`).
    let mut idx_shas = serde_json::Map::new();
    for o in &plan_m5_05.objects {
        idx_shas.insert(
            o.relative_path.clone(),
            Value::String(o.sha256.clone().unwrap()),
        );
    }
    let cmp_m5_05 = run_sd_scan_and_compare(
        "m5_05",
        &m5_05_dir,
        &plan_m5_05,
        json!({
            "schema": "sd.model-report/1",
            "target": m5_05_dir.to_string_lossy(),
            "checked": ["s1.safetensors", "s2.safetensors"],
            "coverage": "complete",
            "shard_sha256": idx_shas.clone()
        }),
    );
    assert_eq!(cmp_m5_05["decision"], "eligible");
    assert_eq!(cmp_m5_05["reason"], "match");

    // --- M5-02 & R2-07 Group 5: `indexed_with_third_file` -> review / object_set (`s3.safetensors`) ---
    std::fs::write(
        m5_05_dir.join("s3.safetensors"),
        serialize_f32_safetensors(&[("c", &[1], &[3.0_f32])]),
    )
    .unwrap();
    let plan_m5_02 = build_sd_model_load_plan(
        &m5_05_dir,
        None,
        SdLoadPlanLifecycle::HotSwap,
        Some("plan-m5-02"),
    )
    .unwrap();
    let cmp_m5_02 = run_sd_scan_and_compare(
        "m5_02",
        &m5_05_dir,
        &plan_m5_02,
        json!({
            "schema": "sd.model-report/1",
            "target": m5_05_dir.to_string_lossy(),
            "checked": ["s1.safetensors", "s2.safetensors"],
            "coverage": "complete",
            "shard_sha256": idx_shas.clone()
        }),
    );
    assert_eq!(cmp_m5_02["decision"], "review");
    assert_eq!(cmp_m5_02["reason"], "object_set");
    assert_eq!(cmp_m5_02["missing_from_scan"], json!(["s3.safetensors"]));

    // --- Negative Control: Tampered shard digest (`s2.safetensors` modified after plan emission) -> review / digest_mismatch ---
    std::fs::remove_file(m5_05_dir.join("s3.safetensors")).unwrap();
    std::fs::write(
        m5_05_dir.join("s2.safetensors"),
        serialize_f32_safetensors(&[("b", &[1], &[999.0_f32])]),
    )
    .unwrap();
    let tampered_sha =
        build_sd_model_load_plan(&m5_05_dir, None, SdLoadPlanLifecycle::Rollback, None)
            .unwrap()
            .objects[1]
            .sha256
            .clone()
            .unwrap();
    let mut tampered_map = idx_shas;
    tampered_map.insert("s2.safetensors".to_string(), Value::String(tampered_sha));
    let cmp_tamper = run_sd_scan_and_compare(
        "neg_tampered_shard",
        &m5_05_dir,
        &plan_m5_05,
        json!({
            "schema": "sd.model-report/1",
            "target": m5_05_dir.to_string_lossy(),
            "checked": ["s1.safetensors", "s2.safetensors"],
            "coverage": "complete",
            "shard_sha256": tampered_map
        }),
    );
    assert_eq!(cmp_tamper["decision"], "review");
    assert_eq!(cmp_tamper["reason"], "digest_mismatch");
    assert_eq!(cmp_tamper["digest_mismatches"], json!(["s2.safetensors"]));

    // --- M5-03: Exact matching objects + digests, but undeclared tensor in shard header -> review / structure ---
    let m5_03_dir = root.join("m5_03_undeclared_tensor");
    std::fs::create_dir_all(&m5_03_dir).unwrap();
    std::fs::write(
        m5_03_dir.join("s1.safetensors"),
        serialize_f32_safetensors(&[("a", &[1], &[1.0_f32]), ("hidden_b", &[1], &[7.0_f32])]),
    )
    .unwrap();
    std::fs::write(
        m5_03_dir.join("model.safetensors.index.json"),
        r#"{"weight_map":{"a":"s1.safetensors"}}"#,
    )
    .unwrap();
    let plan_m5_03 = build_sd_model_load_plan(
        &m5_03_dir,
        None,
        SdLoadPlanLifecycle::Import,
        Some("plan-m5-03"),
    )
    .unwrap();
    assert_eq!(
        plan_m5_03.objects[0].tensors,
        vec!["a".to_string(), "hidden_b".to_string()]
    );
    let cmp_m5_03 = run_sd_scan_and_compare(
        "m5_03",
        &m5_03_dir,
        &plan_m5_03,
        json!({
            "schema": "sd.model-report/1",
            "target": m5_03_dir.to_string_lossy(),
            "checked": ["s1.safetensors"],
            "coverage": "complete",
            "undeclared_tensors": ["hidden_b"],
            "shard_sha256": { "s1.safetensors": plan_m5_03.objects[0].sha256 }
        }),
    );
    assert_eq!(cmp_m5_03["decision"], "review");
    assert_eq!(cmp_m5_03["reason"], "structure");
    assert!(
        !cmp_m5_03["structure_warnings"]
            .as_array()
            .unwrap()
            .is_empty()
    );

    // --- M5-04: Root weights + unscanned child directory -> review / partial ---
    let m5_04_dir = root.join("m5_04_unscanned_child");
    std::fs::create_dir_all(m5_04_dir.join("adapter_child")).unwrap();
    std::fs::write(
        m5_04_dir.join("s1.safetensors"),
        serialize_f32_safetensors(&[("w", &[1], &[1.0_f32])]),
    )
    .unwrap();
    std::fs::write(
        m5_04_dir.join("adapter_child/extra.safetensors"),
        serialize_f32_safetensors(&[("e", &[1], &[2.0_f32])]),
    )
    .unwrap();
    let plan_m5_04 = build_sd_model_load_plan(
        &m5_04_dir,
        None,
        SdLoadPlanLifecycle::Import,
        Some("plan-m5-04"),
    )
    .unwrap();
    let cmp_m5_04 = run_sd_scan_and_compare(
        "m5_04",
        &m5_04_dir,
        &plan_m5_04,
        json!({
            "schema": "sd.model-report/1",
            "target": m5_04_dir.to_string_lossy(),
            "checked": ["s1.safetensors"],
            "coverage": "partial",
            "unscanned_subdirs": ["adapter_child"],
            "shard_sha256": { "s1.safetensors": plan_m5_04.objects[0].sha256 }
        }),
    );
    assert_eq!(cmp_m5_04["decision"], "review");
    assert_eq!(cmp_m5_04["reason"], "partial");

    let _ = std::fs::remove_dir_all(&root);
}
