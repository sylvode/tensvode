#![allow(clippy::unwrap_used)]

use super::*;

#[test]
fn routes_all_tv_subcommands_and_maps_structured_exit_codes() {
    let s = |v: &[&str]| -> Vec<String> { v.iter().map(|x| (*x).to_string()).collect() };
    assert!(
        execute_tv_cli(&s(&["tv", "infer", "ALERT"]))
            .unwrap()
            .contains("generated_tokens=")
    );
    assert!(
        execute_tv_cli(&s(&["tv", "embed", "ALERT"]))
            .unwrap()
            .contains("space=")
    );
    assert!(
        execute_tv_cli(&s(&["tv", "rerank", "ALERT"]))
            .unwrap()
            .contains("top_candidate=")
    );
    assert!(
        execute_tv_cli(&s(&["tv", "inspect"]))
            .unwrap()
            .contains("backend=")
    );

    let err = execute_tv_cli(&s(&["tv", "nonexistent"])).unwrap_err();
    assert_eq!(map_error_to_exit_code(&err), 2);
    let conn = execute_tv_cli(&s(&[
        "tv",
        "connect",
        "claude-code",
        "--url",
        "http://127.0.0.1:8080",
        "--alias",
        "gemma-4-voice",
    ]))
    .unwrap();
    assert!(conn.contains("ANTHROPIC_BASE_URL"));
    assert!(conn.contains("gemma-4-voice"));
    assert!(execute_tv_cli(&s(&["tv", "connect", "unknown-client"])).is_err());
    assert_eq!(
        map_error_to_exit_code(&CoreError::ArtifactVerify("bad sig")),
        3
    );
}

#[test]
fn parses_model_and_sampling_flags_in_any_order_preserving_positional_compat() {
    let s = |v: &[&str]| -> Vec<String> { v.iter().map(|x| (*x).to_string()).collect() };

    // Existing positional call remains 100% compatible.
    assert!(
        execute_tv_cli(&s(&["tv", "infer", "ALERT", "4", "0"]))
            .unwrap()
            .contains("generated_tokens=")
    );

    // Flags in any order alongside positional arguments.
    assert!(
        execute_tv_cli(&s(&[
            "tv",
            "infer",
            "--max-tokens",
            "2",
            "ALERT",
            "--draft-k=0",
            "--temperature",
            "0.0"
        ]))
        .unwrap()
        .contains("generated_tokens=")
    );

    // Nonexistent --model directory cleanly returns CoreError::IoError.
    let missing_err = execute_tv_cli(&s(&[
        "tv",
        "infer",
        "--model",
        "/nonexistent/tensvode/hf_model_dir_does_not_exist",
        "hello",
    ]))
    .unwrap_err();
    assert!(matches!(missing_err, CoreError::IoError(_)));

    // --model=<path> syntax also propagates CoreError::IoError.
    let missing_eq_err = execute_tv_cli(&s(&[
        "tv",
        "classify",
        "--model=/nonexistent/tensvode/hf_model_dir_does_not_exist",
        "SELECT 1=1",
    ]))
    .unwrap_err();
    assert!(matches!(missing_eq_err, CoreError::IoError(_)));

    // Help output documents --model flag.
    let help = execute_tv_cli(&s(&["tv", "--help"])).unwrap();
    assert!(help.contains("[--model <hf-dir>]"));
}

#[test]
fn routes_bench_kv_subcommand_and_reports_mflashkv_metrics() {
    let s = |v: &[&str]| -> Vec<String> { v.iter().map(|x| (*x).to_string()).collect() };
    let output = execute_tv_cli(&s(&["tv", "bench", "kv", "64", "16"])).unwrap();
    assert!(output.contains("blocks: 64"));
    assert!(output.contains("top_k: 16"));
    assert!(output.contains("async_slab_read_mb_per_sec:"));
    assert!(output.contains("cross_domain_zeroize_verified: true"));
    assert!(output.contains("wrong_branch_rejected: true"));
}

#[test]
fn routes_bench_p1p6_subcommand_and_formats_markdown_table() {
    let s = |v: &[&str]| -> Vec<String> { v.iter().map(|x| (*x).to_string()).collect() };

    // Running against the built-in tier0 fixture executes all 6 P1-P6 scenarios.
    let md = execute_tv_cli(&s(&["tv", "bench", "p1p6", "--max-tokens", "2"])).unwrap();
    assert!(md.contains("| Scenario | Prompt Tok | Gen Tok | TTFT (ms) | ITL (ms) | Decode (tok/s) | Output Snippet |"));
    assert!(md.contains("P1_prose"));
    assert!(md.contains("P2_rust_code"));
    assert!(md.contains("P3_cot_security"));
    assert!(md.contains("P4_sarif_json"));
    assert!(md.contains("P5_multiturn_prefix"));
    assert!(md.contains("P6_multidoc_rag"));

    // Nonexistent --model returns CoreError::IoError.
    let err = execute_tv_cli(&s(&[
        "tv",
        "bench",
        "p1p6",
        "--model",
        "/nonexistent/tensvode/p1p6_model_dir",
        "--max-tokens=4",
    ]))
    .unwrap_err();
    assert!(matches!(err, CoreError::IoError(_)));

    // --suite code-tools routes to the 6 coding & tool-calling scenarios.
    let code_md = execute_tv_cli(&s(&[
        "tv",
        "bench",
        "p1p6",
        "--suite",
        "code-tools",
        "--max-tokens",
        "2",
    ]))
    .unwrap();
    assert!(code_md.contains("# Code & Tool-Calling Benchmark Suite"));
    assert!(code_md.contains("C1_tool_call_single"));
    assert!(code_md.contains("C2_tool_call_multi"));
    assert!(code_md.contains("C3_rust_struct_edit"));
    assert!(code_md.contains("C4_rust_bugfix_patch"));
    assert!(code_md.contains("C5_json_schema_extract"));
    assert!(code_md.contains("C6_code_impl_scratch"));

    // --suite agent-multiturn routes to the 3-turn prefix-reuse coding agent suite.
    let agent_md = execute_tv_cli(&s(&[
        "tv",
        "bench",
        "p1p6",
        "--suite",
        "agent-multiturn",
        "--max-tokens",
        "2",
    ]))
    .unwrap();
    assert!(agent_md.contains("# Multi-Turn Coding Agent Prefix-Reuse Benchmark Suite"));
    assert!(agent_md.contains("| Scenario | Prompt Tok | Restored Tok | Gen Tok | TTFT (ms) | ITL (ms) | Decode (tok/s) | Output Snippet |"));
    assert!(agent_md.contains("A1_turn1_cold_repo"));
    assert!(agent_md.contains("A2_turn2_shared_prefix_edit"));
    assert!(agent_md.contains("A3_turn3_shared_prefix_tool"));
    assert!(agent_md.contains("total_restored_prefix="));

    // --suite=agent-multiturn syntax also works.
    let agent_eq = execute_tv_cli(&s(&[
        "tv",
        "bench",
        "p1p6",
        "--suite=agent-multiturn",
        "--max-tokens=2",
    ]))
    .unwrap();
    assert!(agent_eq.contains("A1_turn1_cold_repo"));

    // Metric parser preserves restored_prefix from infer output lines.
    let (parsed_load, parsed_row) = parse_infer_metrics_for_p1p6(
        "A2_turn2_shared_prefix_edit",
        "shared prompt",
        "generated_tokens=16 finish_reason=Stop restored_prefix=480 load_ms=12.5 ttft_ms=5.2 itl_ms=4.0 decode_tok_s=250.0 output=\"ok\"",
    );
    assert!((parsed_load - 12.5).abs() < 1e-6);
    assert_eq!(parsed_row.restored_prefix, 480);
    assert_eq!(parsed_row.generated_tokens, 16);

    // --suite=p1p6 syntax also works, while unknown suite returns Config error (exit 2).
    let p1_eq = execute_tv_cli(&s(&[
        "tv",
        "bench",
        "p1p6",
        "--suite=p1p6",
        "--max-tokens=2",
    ]))
    .unwrap();
    assert!(p1_eq.contains("P1_prose"));
    let bad_suite =
        execute_tv_cli(&s(&["tv", "bench", "p1p6", "--suite", "invalid-suite"])).unwrap_err();
    assert!(matches!(bad_suite, CoreError::Config(_)));
    assert_eq!(map_error_to_exit_code(&bad_suite), 2);
}

#[test]
fn parses_draft_model_flag_and_rejects_target_mismatch() {
    let s = |v: &[&str]| -> Vec<String> { v.iter().map(|x| (*x).to_string()).collect() };

    // Help output documents --draft-model flag.
    let help = execute_tv_cli(&s(&["tv", "--help"])).unwrap();
    assert!(help.contains("--draft-model"));

    // Missing or empty --draft-model returns CoreError::Config.
    let missing_val = execute_tv_cli(&s(&["tv", "infer", "--draft-model"])).unwrap_err();
    assert!(matches!(missing_val, CoreError::Config(_)));
    let empty_eq = execute_tv_cli(&s(&["tv", "infer", "--draft-model="])).unwrap_err();
    assert!(matches!(empty_eq, CoreError::Config(_)));

    // Nonexistent --draft-model directory returns CoreError::IoError.
    let missing_dir = execute_tv_cli(&s(&[
        "tv",
        "infer",
        "--draft-model",
        "/nonexistent/tensvode/dflash2_dir_does_not_exist",
        "hello",
    ]))
    .unwrap_err();
    assert!(matches!(missing_dir, CoreError::IoError(_)));

    // Valid and mismatched temporary draft checkpoints.
    let base = std::env::temp_dir().join(format!(
        "tensvode_cli_core_dflash2_test_{}",
        std::process::id()
    ));
    let valid_dir = base.join("valid_draft");
    let mismatch_dir = base.join("mismatch_draft");
    let _ = std::fs::remove_dir_all(&base);
    std::fs::create_dir_all(&valid_dir).unwrap();
    std::fs::create_dir_all(&mismatch_dir).unwrap();

    let valid_cfg = r#"{
  "architectures": ["DFlash2DraftModel"],
  "hidden_size": 128,
  "num_hidden_layers": 2,
  "num_target_layers": 3,
  "num_attention_heads": 4,
  "num_key_value_heads": 2,
  "head_dim": 32,
  "intermediate_size": 256,
  "vocab_size": 1024,
  "is_causal": false,
  "eos_token_id": 1023,
  "dflash_config": {
"block_size": 4,
"conv_group_size": 4,
"conv_kernel_size": 2,
"mask_token_id": 1020,
"selector_rank": 16,
"selector_top_k": 4,
"target_layer_ids": [0, 2]
  }
}"#;
    std::fs::write(valid_dir.join("config.json"), valid_cfg).unwrap();
    std::fs::write(valid_dir.join("model.safetensors"), b"stub").unwrap();

    let mismatch_cfg = valid_cfg.replace("\"vocab_size\": 1024", "\"vocab_size\": 248320");
    std::fs::write(mismatch_dir.join("config.json"), mismatch_cfg).unwrap();
    std::fs::write(mismatch_dir.join("model.safetensors"), b"stub").unwrap();

    let valid_arg = format!("--draft-model={}", valid_dir.display());
    let out = execute_tv_cli(&s(&["tv", "infer", &valid_arg, "ALERT", "--max-tokens=2"])).unwrap();
    assert!(out.contains("generated_tokens="));
    assert!(out.contains("dflash2_block_size=4"));
    assert!(out.contains("dflash2_taps=[0,2]"));

    let mismatch_path = mismatch_dir.to_string_lossy().into_owned();
    let mismatch_err = execute_tv_cli(&s(&[
        "tv",
        "infer",
        "--draft-model",
        &mismatch_path,
        "ALERT",
    ]))
    .unwrap_err();
    assert!(matches!(mismatch_err, CoreError::Config(_)));
    assert_eq!(map_error_to_exit_code(&mismatch_err), 2);

    let _ = std::fs::remove_dir_all(&base);
}

#[test]
fn parses_serve_subcommand_flags_and_validates_host_port_and_model() {
    let s = |v: &[&str]| -> Vec<String> { v.iter().map(|x| (*x).to_string()).collect() };

    let help = execute_tv_cli(&s(&["tv", "--help"])).unwrap();
    assert!(help.contains("serve"));
    assert!(help.contains("--host"));
    assert!(help.contains("--port"));

    let parsed = parse_subcommand_options(&s(&[
        "--model",
        "/tmp/qwen4",
        "--host=0.0.0.0",
        "--port",
        "9090",
    ]))
    .unwrap();
    assert_eq!(parsed.model_dir.as_deref(), Some(Path::new("/tmp/qwen4")));
    assert_eq!(parsed.host.as_deref(), Some("0.0.0.0"));
    assert_eq!(parsed.port, Some(9090));

    let parsed_eq = parse_subcommand_options(&s(&["--host", "127.0.0.1", "--port=8081"])).unwrap();
    assert_eq!(parsed_eq.host.as_deref(), Some("127.0.0.1"));
    assert_eq!(parsed_eq.port, Some(8081));

    let bad_port = execute_tv_cli(&s(&["tv", "serve", "--port", "99999"])).unwrap_err();
    assert!(matches!(bad_port, CoreError::Config(_)));
    assert_eq!(map_error_to_exit_code(&bad_port), 2);

    let empty_host = execute_tv_cli(&s(&["tv", "serve", "--host="])).unwrap_err();
    assert!(matches!(empty_host, CoreError::Config(_)));

    let missing_model = execute_tv_cli(&s(&[
        "tv",
        "serve",
        "--model",
        "/nonexistent/tensvode/serve_model_dir",
        "--port=0",
    ]))
    .unwrap_err();
    assert!(matches!(missing_model, CoreError::IoError(_)));

    // --alias <name> and --alias=<name> parsing and validation.
    assert!(help.contains("[--alias <name>]"));
    let with_alias =
        parse_subcommand_options(&s(&["--alias", "gemma-4-e4b", "--port", "8080"])).unwrap();
    assert_eq!(with_alias.alias.as_deref(), Some("gemma-4-e4b"));
    let with_alias_eq = parse_subcommand_options(&s(&["--alias=voice-translator"])).unwrap();
    assert_eq!(with_alias_eq.alias.as_deref(), Some("voice-translator"));
    for bad_args in [
        vec!["tv", "serve", "--alias"],
        vec!["tv", "serve", "--alias", ""],
        vec!["tv", "serve", "--alias", "   "],
        vec!["tv", "serve", "--alias="],
        vec!["tv", "serve", "--alias=   "],
    ] {
        let err = execute_tv_cli(&s(&bad_args)).unwrap_err();
        assert!(
            matches!(
                err,
                CoreError::Config("expected non-empty model alias after --alias")
            ),
            "unexpected error for {bad_args:?}: {err:?}"
        );
        assert_eq!(map_error_to_exit_code(&err), 2);
    }
}

#[test]
fn parses_serve_security_and_kv_cache_flags_and_rejects_invalid_values() {
    let s = |v: &[&str]| -> Vec<String> { v.iter().map(|x| (*x).to_string()).collect() };

    let help = execute_tv_cli(&s(&["tv", "--help"])).unwrap();
    assert!(help.contains("[--access local|lan]"));
    assert!(help.contains("[--api-key <key>]"));
    assert!(help.contains("[--cors-origin <origin>]"));
    assert!(help.contains("[--kv-cache-dir <dir>]"));
    assert!(help.contains("[--kv-cache-max-mib <mib>]"));

    let parsed = parse_subcommand_options(&s(&[
        "--access",
        "lan",
        "--api-key",
        "tvk_test_secret_key",
        "--cors-origin",
        "https://console.tensvode.local",
        "--kv-cache-dir",
        "/tmp/tv-kv-cache",
        "--kv-cache-max-mib",
        "2048",
    ]))
    .unwrap();
    assert_eq!(parsed.access, Some(ServeAccessMode::Lan));
    assert_eq!(parsed.access.unwrap().default_bind_host(), "0.0.0.0");
    assert_eq!(parsed.api_key.as_deref(), Some("tvk_test_secret_key"));
    assert_eq!(
        parsed.cors_origin.as_deref(),
        Some("https://console.tensvode.local")
    );
    assert_eq!(
        parsed.kv_cache_dir.as_deref(),
        Some(Path::new("/tmp/tv-kv-cache"))
    );
    assert_eq!(parsed.kv_cache_max_mib, Some(2048));

    let parsed_eq = parse_subcommand_options(&s(&[
        "--access=local",
        "--api-key=tvk_eq_key",
        "--cors-origin=https://app.example.com",
        "--kv-cache-dir=/var/cache/tv-kv",
        "--kv-cache-max-mib=512",
    ]))
    .unwrap();
    assert_eq!(parsed_eq.access, Some(ServeAccessMode::Local));
    assert_eq!(parsed_eq.access.unwrap().default_bind_host(), "127.0.0.1");
    assert_eq!(parsed_eq.api_key.as_deref(), Some("tvk_eq_key"));
    assert_eq!(
        parsed_eq.cors_origin.as_deref(),
        Some("https://app.example.com")
    );
    assert_eq!(
        parsed_eq.kv_cache_dir.as_deref(),
        Some(Path::new("/var/cache/tv-kv"))
    );
    assert_eq!(parsed_eq.kv_cache_max_mib, Some(512));

    for bad_args in [
        vec!["tv", "serve", "--access", "public"],
        vec!["tv", "serve", "--access=wan"],
        vec!["tv", "serve", "--access"],
        vec!["tv", "serve", "--api-key"],
        vec!["tv", "serve", "--api-key="],
        vec!["tv", "serve", "--cors-origin"],
        vec!["tv", "serve", "--cors-origin=   "],
        vec!["tv", "serve", "--kv-cache-dir"],
        vec!["tv", "serve", "--kv-cache-dir="],
        vec!["tv", "serve", "--kv-cache-max-mib", "0"],
        vec!["tv", "serve", "--kv-cache-max-mib=0"],
        vec!["tv", "serve", "--kv-cache-max-mib=abc"],
    ] {
        let err = execute_tv_cli(&s(&bad_args)).unwrap_err();
        assert!(
            matches!(err, CoreError::Config(_)),
            "expected Config error for {bad_args:?}, got {err:?}"
        );
        assert_eq!(map_error_to_exit_code(&err), 2);
    }
}

#[test]
fn routes_bench_prefill_subcommand_and_validates_tokens_and_model() {
    let s = |v: &[&str]| -> Vec<String> { v.iter().map(|x| (*x).to_string()).collect() };

    let parsed = parse_subcommand_options(&s(&[
        "--model",
        "/tmp/qwen4",
        "--tokens",
        "1024,4096,16384",
    ]))
    .unwrap();
    assert_eq!(parsed.model_dir.as_deref(), Some(Path::new("/tmp/qwen4")));
    assert_eq!(parsed.tokens.as_deref(), Some(&[1024, 4096, 16384][..]));

    let parsed_eq = parse_subcommand_options(&s(&["--tokens=512, 2048"])).unwrap();
    assert_eq!(parsed_eq.tokens.as_deref(), Some(&[512, 2048][..]));

    let missing_model = execute_tv_cli(&s(&["tv", "bench", "prefill"])).unwrap_err();
    assert!(matches!(missing_model, CoreError::Config(_)));
    assert_eq!(map_error_to_exit_code(&missing_model), 2);

    let zero_tokens = execute_tv_cli(&s(&[
        "tv",
        "bench",
        "prefill",
        "--model",
        "/tmp/qwen4",
        "--tokens=512,0",
    ]))
    .unwrap_err();
    assert!(matches!(zero_tokens, CoreError::Config(_)));

    let bad_tokens = execute_tv_cli(&s(&[
        "tv",
        "bench",
        "prefill",
        "--model",
        "/tmp/qwen4",
        "--tokens",
        "abc",
    ]))
    .unwrap_err();
    assert!(matches!(bad_tokens, CoreError::Config(_)));

    let missing_dir = execute_tv_cli(&s(&[
        "tv",
        "bench",
        "prefill",
        "--model",
        "/nonexistent/tensvode/prefill_model_dir",
        "--tokens=512,2048",
    ]))
    .unwrap_err();
    assert!(matches!(missing_dir, CoreError::IoError(_)));
}

#[test]
fn tv_version_flag_outputs_package_version() {
    let s = |xs: &[&str]| xs.iter().map(|v| (*v).to_string()).collect::<Vec<_>>();
    let expected = concat!("tv ", env!("CARGO_PKG_VERSION"));
    assert_eq!(execute_tv_cli(&s(&["tv", "--version"])).unwrap(), expected);
    assert_eq!(execute_tv_cli(&s(&["tv", "-V"])).unwrap(), expected);
    assert_eq!(execute_tv_cli(&s(&["tv", "version"])).unwrap(), expected);
    assert!(expected.ends_with("0.6.3"));
}
