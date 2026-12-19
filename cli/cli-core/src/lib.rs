//! `tensvode-cli-core` -- Top-level command router, redacted audit logger initialization,
//! and standardized exit-code mapper for the `tv` binary (`default-members = ["cli/cli-core"]`).

#[allow(clippy::collapsible_if, clippy::manual_is_multiple_of)]
pub mod bench_tune;
#[allow(clippy::collapsible_if, clippy::manual_is_multiple_of)]
pub mod component_cli;
#[allow(clippy::collapsible_if, clippy::manual_is_multiple_of)]
pub(crate) mod component_gguf_rewrite;
#[allow(clippy::collapsible_if, clippy::manual_is_multiple_of)]
pub(crate) mod component_inkling2;
#[allow(clippy::collapsible_if, clippy::manual_is_multiple_of)]
pub(crate) mod component_safety;
#[allow(clippy::collapsible_if, clippy::manual_is_multiple_of)]
pub(crate) mod component_txn;
pub mod compose_cli;
pub mod quant_cli;
mod realtime_cli_opts;

use std::path::{Path, PathBuf};
use tensvode_cli_bench::{
    BenchmarkSuite, DEFAULT_PREFILL_TOKEN_TARGETS, P1P6ScenarioResult, estimate_prompt_tokens,
    run_benchmark_suite_with_runner, run_cli_bench_mflashkv, run_cli_bench_smoke,
    run_prefill_benchmark,
};
use tensvode_cli_infer::openai_serve::ServeAccessMode;
use tensvode_cli_infer::{
    PdServeRole, RealtimeServeConfig, ServePdOptions, ServeRuntimeOptions, run_cli_chat,
    run_cli_classify_with_model, run_cli_embed_with_model, run_cli_infer_with_images,
    run_cli_infer_with_options, run_cli_redact_with_model, run_cli_rerank_with_model,
    run_cli_serve_with_runtime,
};
use tensvode_cli_inspect::run_cli_inspect;
use tensvode_cli_model::{
    discover_default_ollama_models, format_connect_config, probe_model_dir_cli, resolve_model_path,
    resolve_ollama_manifest_gguf, run_cli_list, run_cli_model_info, run_cli_pull, run_cli_rm,
    verify_safetensors_file_cli,
};
use tensvode_core_error::{CoreError, CoreResult};
use tensvode_core_tracing::{AuditTraceSink, RedactedAuditEvent, TraceLevel};

#[derive(Default)]
struct SubcommandOptions {
    model_dir: Option<PathBuf>,
    draft_model_dir: Option<PathBuf>,
    suite: Option<String>,
    host: Option<String>,
    port: Option<u16>,
    max_tokens: Option<usize>,
    tokens: Option<Vec<usize>>,
    draft_k: Option<usize>,
    temperature: Option<f32>,
    prompt: Option<String>,
    images: Vec<String>,
    mmproj: Option<PathBuf>,
    effort: Option<String>,
    think_budget: Option<usize>,
    with_extras: bool,
    pd_role: Option<PdServeRole>,
    pd_listen: Option<String>,
    pd_peer: Option<String>,
    adapter_dir: Option<PathBuf>,
    require_real_model: bool,
    run_id: Option<String>,
    alias: Option<String>,
    url: Option<String>,
    access: Option<ServeAccessMode>,
    api_key: Option<String>,
    cors_origin: Option<String>,
    kv_cache_dir: Option<PathBuf>,
    kv_cache_max_mib: Option<usize>,
    realtime: RealtimeServeConfig,
    jev_head_path: Option<PathBuf>,
    allow_builtin_jev: bool,
    positionals: Vec<String>,
}

fn parse_subcommand_options(raw_args: &[String]) -> CoreResult<SubcommandOptions> {
    let mut opts = SubcommandOptions::default();
    let mut i = 0;
    while i < raw_args.len() {
        let arg = &raw_args[i];
        if arg == "--" {
            opts.positionals.extend(raw_args[i + 1..].iter().cloned());
            break;
        }
        if arg == "--model" {
            let val = raw_args
                .get(i + 1)
                .ok_or(CoreError::Config("expected path after --model"))?;
            if val.is_empty() {
                return Err(CoreError::Config("expected non-empty path after --model"));
            }
            opts.model_dir = Some(resolve_model_or_ollama_manifest(val));
            i += 2;
            continue;
        }
        if let Some(val) = arg.strip_prefix("--model=") {
            if val.is_empty() {
                return Err(CoreError::Config("expected non-empty path after --model="));
            }
            opts.model_dir = Some(resolve_model_or_ollama_manifest(val));
            i += 1;
            continue;
        }
        if arg == "--url" {
            let val = raw_args
                .get(i + 1)
                .ok_or(CoreError::Config("expected URL after --url"))?;
            if val.trim().is_empty() {
                return Err(CoreError::Config("expected non-empty URL after --url"));
            }
            opts.url = Some(val.trim().to_string());
            i += 2;
            continue;
        }
        if let Some(val) = arg.strip_prefix("--url=") {
            if val.trim().is_empty() {
                return Err(CoreError::Config("expected non-empty URL after --url="));
            }
            opts.url = Some(val.trim().to_string());
            i += 1;
            continue;
        }
        if arg == "--draft-model" {
            let val = raw_args
                .get(i + 1)
                .ok_or(CoreError::Config("expected path after --draft-model"))?;
            if val.is_empty() {
                return Err(CoreError::Config(
                    "expected non-empty path after --draft-model",
                ));
            }
            opts.draft_model_dir = Some(PathBuf::from(val));
            i += 2;
            continue;
        }
        if let Some(val) = arg.strip_prefix("--draft-model=") {
            if val.is_empty() {
                return Err(CoreError::Config(
                    "expected non-empty path after --draft-model=",
                ));
            }
            opts.draft_model_dir = Some(PathBuf::from(val));
            i += 1;
            continue;
        }
        if arg == "--suite" {
            let val = raw_args
                .get(i + 1)
                .ok_or(CoreError::Config("expected suite name after --suite"))?;
            if val.is_empty() {
                return Err(CoreError::Config(
                    "expected non-empty suite name after --suite",
                ));
            }
            opts.suite = Some(val.clone());
            i += 2;
            continue;
        }
        if let Some(val) = arg.strip_prefix("--suite=") {
            if val.is_empty() {
                return Err(CoreError::Config(
                    "expected non-empty suite name after --suite=",
                ));
            }
            opts.suite = Some(val.to_string());
            i += 1;
            continue;
        }
        if arg == "--max-tokens" {
            let val = raw_args
                .get(i + 1)
                .ok_or(CoreError::Config("expected integer after --max-tokens"))?;
            let parsed = val
                .parse::<usize>()
                .map_err(|_| CoreError::Config("invalid --max-tokens integer value"))?;
            opts.max_tokens = Some(parsed);
            i += 2;
            continue;
        }
        if let Some(val) = arg.strip_prefix("--max-tokens=") {
            let parsed = val
                .parse::<usize>()
                .map_err(|_| CoreError::Config("invalid --max-tokens integer value"))?;
            opts.max_tokens = Some(parsed);
            i += 1;
            continue;
        }
        if arg == "--draft-k" {
            let val = raw_args
                .get(i + 1)
                .ok_or(CoreError::Config("expected integer after --draft-k"))?;
            let parsed = val
                .parse::<usize>()
                .map_err(|_| CoreError::Config("invalid --draft-k integer value"))?;
            opts.draft_k = Some(parsed);
            i += 2;
            continue;
        }
        if let Some(val) = arg.strip_prefix("--draft-k=") {
            let parsed = val
                .parse::<usize>()
                .map_err(|_| CoreError::Config("invalid --draft-k integer value"))?;
            opts.draft_k = Some(parsed);
            i += 1;
            continue;
        }
        if arg == "--temperature" {
            let val = raw_args
                .get(i + 1)
                .ok_or(CoreError::Config("expected float after --temperature"))?;
            let parsed = val
                .parse::<f32>()
                .map_err(|_| CoreError::Config("invalid --temperature float value"))?;
            opts.temperature = Some(parsed);
            i += 2;
            continue;
        }
        if let Some(val) = arg.strip_prefix("--temperature=") {
            let parsed = val
                .parse::<f32>()
                .map_err(|_| CoreError::Config("invalid --temperature float value"))?;
            opts.temperature = Some(parsed);
            i += 1;
            continue;
        }
        if arg == "--adapter" {
            let val = raw_args
                .get(i + 1)
                .ok_or(CoreError::Config("expected path after --adapter"))?;
            if val.is_empty() {
                return Err(CoreError::Config("expected non-empty path after --adapter"));
            }
            opts.adapter_dir = Some(PathBuf::from(val));
            i += 2;
            continue;
        }
        if let Some(val) = arg.strip_prefix("--adapter=") {
            if val.is_empty() {
                return Err(CoreError::Config(
                    "expected non-empty path after --adapter=",
                ));
            }
            opts.adapter_dir = Some(PathBuf::from(val));
            i += 1;
            continue;
        }
        if arg == "--require-real-model" {
            opts.require_real_model = true;
            i += 1;
            continue;
        }
        if arg == "--jev-head" {
            let val = raw_args
                .get(i + 1)
                .ok_or(CoreError::Config("expected path after --jev-head"))?;
            if val.trim().is_empty() {
                return Err(CoreError::Config(
                    "expected non-empty path after --jev-head",
                ));
            }
            opts.jev_head_path = Some(PathBuf::from(val.trim()));
            i += 2;
            continue;
        }
        if let Some(val) = arg.strip_prefix("--jev-head=") {
            if val.trim().is_empty() {
                return Err(CoreError::Config(
                    "expected non-empty path after --jev-head=",
                ));
            }
            opts.jev_head_path = Some(PathBuf::from(val.trim()));
            i += 1;
            continue;
        }
        if arg == "--allow-builtin-jev" {
            opts.allow_builtin_jev = true;
            i += 1;
            continue;
        }
        if arg == "--run-id" {
            let val = raw_args
                .get(i + 1)
                .ok_or(CoreError::Config("expected value after --run-id"))?;
            if val.is_empty() {
                return Err(CoreError::Config("expected non-empty value after --run-id"));
            }
            opts.run_id = Some(val.clone());
            i += 2;
            continue;
        }
        if let Some(val) = arg.strip_prefix("--run-id=") {
            if val.is_empty() {
                return Err(CoreError::Config(
                    "expected non-empty value after --run-id=",
                ));
            }
            opts.run_id = Some(val.to_string());
            i += 1;
            continue;
        }
        if arg == "--alias" {
            let val = raw_args.get(i + 1).ok_or(CoreError::Config(
                "expected non-empty model alias after --alias",
            ))?;
            let trimmed = val.trim();
            if trimmed.is_empty() {
                return Err(CoreError::Config(
                    "expected non-empty model alias after --alias",
                ));
            }
            opts.alias = Some(trimmed.to_string());
            i += 2;
            continue;
        }
        if let Some(val) = arg.strip_prefix("--alias=") {
            let trimmed = val.trim();
            if trimmed.is_empty() {
                return Err(CoreError::Config(
                    "expected non-empty model alias after --alias",
                ));
            }
            opts.alias = Some(trimmed.to_string());
            i += 1;
            continue;
        }
        if arg == "--host" {
            let val = raw_args
                .get(i + 1)
                .ok_or(CoreError::Config("expected host address after --host"))?;
            if val.is_empty() {
                return Err(CoreError::Config("expected non-empty host after --host"));
            }
            opts.host = Some(val.clone());
            i += 2;
            continue;
        }
        if let Some(val) = arg.strip_prefix("--host=") {
            if val.is_empty() {
                return Err(CoreError::Config("expected non-empty host after --host="));
            }
            opts.host = Some(val.to_string());
            i += 1;
            continue;
        }
        if arg == "--port" {
            let val = raw_args
                .get(i + 1)
                .ok_or(CoreError::Config("expected integer port after --port"))?;
            let parsed = val
                .parse::<u16>()
                .map_err(|_| CoreError::Config("invalid --port integer value"))?;
            opts.port = Some(parsed);
            i += 2;
            continue;
        }
        if let Some(val) = arg.strip_prefix("--port=") {
            let parsed = val
                .parse::<u16>()
                .map_err(|_| CoreError::Config("invalid --port integer value"))?;
            opts.port = Some(parsed);
            i += 1;
            continue;
        }
        if arg == "--tokens" {
            let val = raw_args.get(i + 1).ok_or(CoreError::Config(
                "expected comma-separated list after --tokens",
            ))?;
            opts.tokens = Some(parse_token_targets(val)?);
            i += 2;
            continue;
        }
        if let Some(val) = arg.strip_prefix("--tokens=") {
            opts.tokens = Some(parse_token_targets(val)?);
            i += 1;
            continue;
        }
        if arg == "--prompt" || arg == "-p" {
            let val = raw_args
                .get(i + 1)
                .ok_or(CoreError::Config("expected text after --prompt"))?;
            opts.prompt = Some(val.clone());
            i += 2;
            continue;
        }
        if let Some(val) = arg.strip_prefix("--prompt=") {
            opts.prompt = Some(val.to_string());
            i += 1;
            continue;
        }
        if arg == "--image" || arg == "-i" {
            let val = raw_args.get(i + 1).ok_or(CoreError::Config(
                "expected image path or URI after --image",
            ))?;
            if val.is_empty() {
                return Err(CoreError::Config("expected non-empty path after --image"));
            }
            opts.images.push(val.clone());
            i += 2;
            continue;
        }
        if let Some(val) = arg.strip_prefix("--image=") {
            if val.is_empty() {
                return Err(CoreError::Config("expected non-empty path after --image="));
            }
            opts.images.push(val.to_string());
            i += 1;
            continue;
        }
        if arg == "--mmproj" {
            let val = raw_args
                .get(i + 1)
                .ok_or(CoreError::Config("expected path after --mmproj"))?;
            if val.is_empty() {
                return Err(CoreError::Config("expected non-empty path after --mmproj"));
            }
            opts.mmproj = Some(PathBuf::from(val));
            i += 2;
            continue;
        }
        if let Some(val) = arg.strip_prefix("--mmproj=") {
            if val.is_empty() {
                return Err(CoreError::Config("expected non-empty path after --mmproj="));
            }
            opts.mmproj = Some(PathBuf::from(val));
            i += 1;
            continue;
        }
        if arg == "--effort" {
            let val = raw_args
                .get(i + 1)
                .ok_or(CoreError::Config("expected level after --effort"))?;
            opts.effort = Some(val.clone());
            i += 2;
            continue;
        }
        if let Some(val) = arg.strip_prefix("--effort=") {
            opts.effort = Some(val.to_string());
            i += 1;
            continue;
        }
        if arg == "--think-budget" {
            let val = raw_args
                .get(i + 1)
                .ok_or(CoreError::Config("expected integer after --think-budget"))?;
            let n = val
                .parse::<usize>()
                .map_err(|_| CoreError::Config("invalid --think-budget integer value"))?;
            opts.think_budget = Some(n);
            i += 2;
            continue;
        }
        if let Some(val) = arg.strip_prefix("--think-budget=") {
            let n = val
                .parse::<usize>()
                .map_err(|_| CoreError::Config("invalid --think-budget= integer value"))?;
            opts.think_budget = Some(n);
            i += 1;
            continue;
        }
        if arg == "--with-extras" {
            opts.with_extras = true;
            i += 1;
            continue;
        }
        if arg == "--pd-role" {
            let val = raw_args
                .get(i + 1)
                .ok_or(CoreError::Config("expected prefill|decode after --pd-role"))?;
            opts.pd_role = Some(PdServeRole::parse(val).ok_or(CoreError::Config(
                "invalid --pd-role value; expected `prefill` or `decode`",
            ))?);
            i += 2;
            continue;
        }
        if let Some(val) = arg.strip_prefix("--pd-role=") {
            opts.pd_role = Some(PdServeRole::parse(val).ok_or(CoreError::Config(
                "invalid --pd-role value; expected `prefill` or `decode`",
            ))?);
            i += 1;
            continue;
        }
        if arg == "--pd-listen" {
            let val = raw_args
                .get(i + 1)
                .ok_or(CoreError::Config("expected host:port after --pd-listen"))?;
            if val.is_empty() {
                return Err(CoreError::Config(
                    "expected non-empty address after --pd-listen",
                ));
            }
            opts.pd_listen = Some(val.clone());
            i += 2;
            continue;
        }
        if let Some(val) = arg.strip_prefix("--pd-listen=") {
            if val.is_empty() {
                return Err(CoreError::Config(
                    "expected non-empty address after --pd-listen=",
                ));
            }
            opts.pd_listen = Some(val.to_string());
            i += 1;
            continue;
        }
        if arg == "--pd-peer" {
            let val = raw_args
                .get(i + 1)
                .ok_or(CoreError::Config("expected host:port after --pd-peer"))?;
            if val.is_empty() {
                return Err(CoreError::Config(
                    "expected non-empty address after --pd-peer",
                ));
            }
            opts.pd_peer = Some(val.clone());
            i += 2;
            continue;
        }
        if let Some(val) = arg.strip_prefix("--pd-peer=") {
            if val.is_empty() {
                return Err(CoreError::Config(
                    "expected non-empty address after --pd-peer=",
                ));
            }
            opts.pd_peer = Some(val.to_string());
            i += 1;
            continue;
        }
        if arg == "--access" {
            let val = raw_args
                .get(i + 1)
                .ok_or(CoreError::Config("expected local|lan after --access"))?;
            opts.access = Some(ServeAccessMode::parse(val).ok_or(CoreError::Config(
                "invalid --access value; expected `local` or `lan`",
            ))?);
            i += 2;
            continue;
        }
        if let Some(val) = arg.strip_prefix("--access=") {
            opts.access = Some(ServeAccessMode::parse(val).ok_or(CoreError::Config(
                "invalid --access value; expected `local` or `lan`",
            ))?);
            i += 1;
            continue;
        }
        if arg == "--api-key" {
            let val = raw_args
                .get(i + 1)
                .ok_or(CoreError::Config("expected non-empty key after --api-key"))?;
            let trimmed = val.trim();
            if trimmed.is_empty() {
                return Err(CoreError::Config("expected non-empty key after --api-key"));
            }
            opts.api_key = Some(trimmed.to_string());
            i += 2;
            continue;
        }
        if let Some(val) = arg.strip_prefix("--api-key=") {
            let trimmed = val.trim();
            if trimmed.is_empty() {
                return Err(CoreError::Config("expected non-empty key after --api-key"));
            }
            opts.api_key = Some(trimmed.to_string());
            i += 1;
            continue;
        }
        if arg == "--cors-origin" {
            let val = raw_args.get(i + 1).ok_or(CoreError::Config(
                "expected non-empty origin after --cors-origin",
            ))?;
            let trimmed = val.trim();
            if trimmed.is_empty() {
                return Err(CoreError::Config(
                    "expected non-empty origin after --cors-origin",
                ));
            }
            opts.cors_origin = Some(trimmed.to_string());
            i += 2;
            continue;
        }
        if let Some(val) = arg.strip_prefix("--cors-origin=") {
            let trimmed = val.trim();
            if trimmed.is_empty() {
                return Err(CoreError::Config(
                    "expected non-empty origin after --cors-origin",
                ));
            }
            opts.cors_origin = Some(trimmed.to_string());
            i += 1;
            continue;
        }
        if arg == "--kv-cache-dir" {
            let val = raw_args.get(i + 1).ok_or(CoreError::Config(
                "expected directory path after --kv-cache-dir",
            ))?;
            let trimmed = val.trim();
            if trimmed.is_empty() {
                return Err(CoreError::Config(
                    "expected non-empty directory path after --kv-cache-dir",
                ));
            }
            opts.kv_cache_dir = Some(PathBuf::from(trimmed));
            i += 2;
            continue;
        }
        if let Some(val) = arg.strip_prefix("--kv-cache-dir=") {
            let trimmed = val.trim();
            if trimmed.is_empty() {
                return Err(CoreError::Config(
                    "expected non-empty directory path after --kv-cache-dir",
                ));
            }
            opts.kv_cache_dir = Some(PathBuf::from(trimmed));
            i += 1;
            continue;
        }
        if arg == "--kv-cache-max-mib" {
            let val = raw_args.get(i + 1).ok_or(CoreError::Config(
                "expected positive integer after --kv-cache-max-mib",
            ))?;
            let parsed =
                val.trim()
                    .parse::<usize>()
                    .ok()
                    .filter(|&n| n > 0)
                    .ok_or(CoreError::Config(
                        "invalid --kv-cache-max-mib integer value (must be >= 1)",
                    ))?;
            opts.kv_cache_max_mib = Some(parsed);
            i += 2;
            continue;
        }
        if let Some(val) = arg.strip_prefix("--kv-cache-max-mib=") {
            let parsed =
                val.trim()
                    .parse::<usize>()
                    .ok()
                    .filter(|&n| n > 0)
                    .ok_or(CoreError::Config(
                        "invalid --kv-cache-max-mib integer value (must be >= 1)",
                    ))?;
            opts.kv_cache_max_mib = Some(parsed);
            i += 1;
            continue;
        }
        if realtime_cli_opts::try_parse_realtime_serve_flag(raw_args, &mut i, &mut opts.realtime)? {
            continue;
        }
        opts.positionals.push(arg.clone());
        i += 1;
    }
    Ok(opts)
}

fn parse_token_targets(raw: &str) -> CoreResult<Vec<usize>> {
    let mut targets = Vec::new();
    for part in raw.split(',') {
        let trimmed = part.trim();
        if trimmed.is_empty() {
            return Err(CoreError::Config(
                "invalid --tokens comma-separated integer list",
            ));
        }
        let val = trimmed
            .parse::<usize>()
            .map_err(|_| CoreError::Config("invalid --tokens integer value"))?;
        if val == 0 {
            return Err(CoreError::Config("--tokens values must be >= 1"));
        }
        targets.push(val);
    }
    if targets.is_empty() {
        return Err(CoreError::Config(
            "expected at least one token target in --tokens",
        ));
    }
    Ok(targets)
}

fn parse_infer_metrics_for_p1p6(
    scenario_id: &'static str,
    prompt: &str,
    raw_output: &str,
) -> (f64, P1P6ScenarioResult) {
    let (metrics_part, output_part) = match raw_output.split_once(" output=") {
        Some((head, tail)) => (head, tail),
        None => (raw_output, ""),
    };

    let mut generated_tokens = 0_usize;
    let mut restored_prefix = 0_usize;
    let mut load_ms = 0.0_f64;
    let mut ttft_ms = 0.0_f64;
    let mut itl_ms = 0.0_f64;
    let mut decode_tok_s = 0.0_f64;

    for token in metrics_part.split_whitespace() {
        if let Some((key, val)) = token.split_once('=') {
            match key {
                "generated_tokens" => {
                    if let Ok(v) = val.parse::<usize>() {
                        generated_tokens = v;
                    }
                }
                "restored_prefix" => {
                    if let Ok(v) = val.parse::<usize>() {
                        restored_prefix = v;
                    }
                }
                "load_ms" => {
                    if let Ok(v) = val.parse::<f64>() {
                        load_ms = v;
                    }
                }
                "ttft_ms" => {
                    if let Ok(v) = val.parse::<f64>() {
                        ttft_ms = v;
                    }
                }
                "itl_ms" => {
                    if let Ok(v) = val.parse::<f64>() {
                        itl_ms = v;
                    }
                }
                "decode_tok_s" => {
                    if let Ok(v) = val.parse::<f64>() {
                        decode_tok_s = v;
                    }
                }
                _ => {}
            }
        }
    }

    let trimmed = output_part.trim();
    let snippet = trimmed
        .strip_prefix('"')
        .and_then(|s| s.strip_suffix('"'))
        .unwrap_or(trimmed)
        .to_string();

    (
        load_ms,
        P1P6ScenarioResult {
            scenario_id,
            prompt_tokens: estimate_prompt_tokens(prompt),
            restored_prefix,
            generated_tokens,
            ttft_ms,
            itl_ms,
            decode_tok_s,
            output_snippet: snippet,
        },
    )
}

const fn const_bytes_contains(hay: &[u8], needle: &[u8]) -> bool {
    let mut i = 0;
    while !needle.is_empty() && i + needle.len() <= hay.len() {
        let mut j = 0;
        while j < needle.len() && hay[i + j] == needle[j] {
            j += 1;
        }
        if j == needle.len() {
            return true;
        }
        i += 1;
    }
    false
}

/// Standardized POSIX / CI exit codes distinguishing usage, artifact signature, and runtime errors.
#[must_use]
pub const fn map_error_to_exit_code(err: &CoreError) -> u8 {
    match err {
        CoreError::Compose(diag) => diag.code.exit_code(),
        CoreError::Quant(diag) => diag.code.exit_code(),
        CoreError::Realtime(diag) => diag.code.exit_code(),
        CoreError::ArtifactVerify(msg)
            if const_bytes_contains(msg.as_bytes(), b"HOLDOUT_EXPOSED") =>
        {
            32
        }
        CoreError::ArtifactVerify(msg)
            if const_bytes_contains(msg.as_bytes(), b"delta parent")
                || const_bytes_contains(msg.as_bytes(), b"parent_dependency") =>
        {
            tensvode_quant_pack::DELTA_PARENT_VERIFY_EXIT_CODE
        }
        CoreError::Config(_) => 2,
        CoreError::ArtifactVerify(_) | CoreError::ArtifactCorrupted(_) => 3,
        CoreError::InputLengthExceeded { .. } | CoreError::GrammarDeadlock(_) => 4,
        CoreError::ResourceExhausted(_) => 5,
        CoreError::Cancelled(_) => 130,
        _ => 1,
    }
}

pub fn execute_tv_cli(args: &[String]) -> CoreResult<String> {
    let sink = AuditTraceSink::new(32, TraceLevel::Info);
    let sub = args.get(1).map_or("info", String::as_str);
    sink.emit_event(RedactedAuditEvent::info(
        "cli-core",
        None,
        None,
        0,
        format!("dispatching tv subcommand `{sub}`"),
    ));

    match sub {
        "component" => component_cli::execute_tv_component(args),
        "compose" => compose_cli::execute_tv_compose(args),
        "quant" => quant_cli::execute_tv_quant(args),
        "pull" => {
            let opts = parse_subcommand_options(args.get(2..).unwrap_or(&[]))?;
            let spec = opts
                .positionals
                .first()
                .ok_or(CoreError::Config(
                    "expected model alias or org/repo[:quant] after `tv pull`",
                ))?;
            run_cli_pull(spec, opts.with_extras)
        }
        "list" | "ls" => {
            let mut out = run_cli_list()?;
            let ollama = discover_default_ollama_models();
            if !ollama.is_empty() {
                out.push_str("\n\nDiscovered local Ollama GGUF models (read-only zero-copy):");
                for m in ollama {
                    out.push_str(&format!(
                        "\n  - {} ({:.1} MiB) -> {}",
                        m.display_ref(),
                        (m.size_bytes as f64) / (1024.0 * 1024.0),
                        m.gguf_blob_path.display()
                    ));
                }
            }
            Ok(out)
        }
        "connect" => {
            let opts = parse_subcommand_options(args.get(2..).unwrap_or(&[]))?;
            let client = opts
                .positionals
                .first()
                .map_or("all", String::as_str);
            let url = opts.url.as_deref().unwrap_or("http://127.0.0.1:8080");
            let alias = opts.alias.as_deref().unwrap_or("tensvode-local");
            format_connect_config(client, url, alias, opts.api_key.as_deref())
        }
        "rm" | "remove" => {
            let opts = parse_subcommand_options(args.get(2..).unwrap_or(&[]))?;
            let spec = opts
                .positionals
                .first()
                .ok_or(CoreError::Config("expected model name after `tv rm`"))?;
            run_cli_rm(spec)
        }
        "chat" => {
            let opts = parse_subcommand_options(args.get(2..).unwrap_or(&[]))?;
            let model_path = if let Some(p) = opts.model_dir {
                p
            } else if let Some(spec) = opts.positionals.first() {
                resolve_model_path(spec)
            } else {
                return Err(CoreError::Config(
                    "expected model alias or path (e.g. `tv chat inkling2-mini` or `tv chat --model <path>`)",
                ));
            };
            let max_tokens = opts.max_tokens.unwrap_or(512);
            run_cli_chat(
                &model_path,
                max_tokens,
                opts.effort.as_deref(),
                opts.think_budget,
            )
        }
        "infer" => {
            let opts = parse_subcommand_options(args.get(2..).unwrap_or(&[]))?;
            let prompt = opts
                .prompt
                .as_deref()
                .or_else(|| opts.positionals.first().map(String::as_str))
                .unwrap_or("ALERT sshd root");
            let max_tokens = opts.max_tokens.unwrap_or_else(|| {
                opts.positionals
                    .get(1)
                    .and_then(|s| s.parse::<usize>().ok())
                    .unwrap_or(4)
            });
            let draft_k = opts.draft_k.unwrap_or_else(|| {
                opts.positionals
                    .get(2)
                    .and_then(|s| s.parse::<usize>().ok())
                    .unwrap_or(0)
            });
            let temperature = opts.temperature.unwrap_or(0.0);
            run_cli_infer_with_images(
                opts.model_dir.as_deref(),
                opts.draft_model_dir.as_deref(),
                &opts.images,
                opts.mmproj.as_deref(),
                prompt,
                max_tokens,
                draft_k,
                temperature,
            )
        }
        "classify" => {
            let opts = parse_subcommand_options(args.get(2..).unwrap_or(&[]))?;
            let payload = opts
                .positionals
                .first()
                .map_or("SELECT * FROM users WHERE 1=1", String::as_str);
            run_cli_classify_with_model(opts.model_dir.as_deref(), payload)
        }
        "redact" => {
            let opts = parse_subcommand_options(args.get(2..).unwrap_or(&[]))?;
            let payload = opts
                .positionals
                .first()
                .map_or("token=tv_secret_1234", String::as_str);
            run_cli_redact_with_model(opts.model_dir.as_deref(), payload)
        }
        "embed" => {
            let opts = parse_subcommand_options(args.get(2..).unwrap_or(&[]))?;
            let payload = opts
                .positionals
                .first()
                .map_or("CVE-2026 privilege escalation", String::as_str);
            run_cli_embed_with_model(opts.model_dir.as_deref(), payload)
        }
        "rerank" => {
            let opts = parse_subcommand_options(args.get(2..).unwrap_or(&[]))?;
            let query = opts
                .positionals
                .first()
                .map_or("unauthorized root shell", String::as_str);
            let candidates: Vec<&str> = opts
                .positionals
                .iter()
                .skip(1)
                .map(String::as_str)
                .collect();
            run_cli_rerank_with_model(opts.model_dir.as_deref(), query, &candidates)
        }
        "model" | "info" => {
            if args.get(2).map(String::as_str) == Some("verify-safetensors") {
                let p = args
                    .get(3)
                    .ok_or(CoreError::Config("expected path after verify-safetensors"))?;
                return verify_safetensors_file_cli(Path::new(p));
            }
            Ok(run_cli_model_info())
        }
        "inspect" => Ok(run_cli_inspect()),
        "probe" => {
            let opts = parse_subcommand_options(args.get(2..).unwrap_or(&[]))?;
            let target = opts
                .model_dir
                .or_else(|| opts.positionals.first().map(|s| resolve_model_path(s)))
                .ok_or(CoreError::Config(
                    "expected model path or alias after `tv probe`",
                ))?;
            probe_model_dir_cli(&target)
        }
        "bench" => match args.get(2).map(String::as_str) {
            None => run_cli_bench_smoke(),
            Some("smoke") => {
                if args.len() > 3 {
                    return Err(CoreError::Config(
                        "unexpected arguments after `tv bench smoke`",
                    ));
                }
                run_cli_bench_smoke()
            }
            Some("tune") => bench_tune::execute_tv_bench_tune(args.get(3..).unwrap_or(&[])),
            Some("realtime") => {
                realtime_cli_opts::execute_tv_bench_realtime(args.get(3..).unwrap_or(&[]))
            }
            Some("kv") => {
                if args.len() > 5 {
                    return Err(CoreError::Config(
                        "unexpected extra arguments after `tv bench kv [num_blocks] [top_k]`",
                    ));
                }
                let num_blocks = match args.get(3) {
                    Some(raw) => raw
                        .parse::<usize>()
                        .map_err(|_| CoreError::Config("invalid num_blocks integer value"))?,
                    None => 256,
                };
                let top_k = match args.get(4) {
                    Some(raw) => raw
                        .parse::<usize>()
                        .map_err(|_| CoreError::Config("invalid top_k integer value"))?,
                    None => 32,
                };
                run_cli_bench_mflashkv(num_blocks, top_k)
            }
            Some("p1p6") => {
                let opts = parse_subcommand_options(args.get(3..).unwrap_or(&[]))?;
                let suite_name = opts.suite.as_deref().unwrap_or("p1p6");
                let suite = BenchmarkSuite::parse(suite_name).ok_or(CoreError::Config(
                    "invalid --suite value; expected `p1p6`, `code-tools`, or `agent-multiturn`",
                ))?;
                let max_tokens = opts.max_tokens.unwrap_or(32);
                let temperature = opts.temperature.unwrap_or(0.0);
                let model_dir = opts.model_dir.as_deref();
                run_benchmark_suite_with_runner(
                    suite,
                    model_dir,
                    max_tokens,
                    temperature,
                    |scenario, max_tok, temp| {
                        // Built-in tier0 fixture uses a 512-byte context window; real `--model`
                        // paths always execute the full unmodified scenario prompt.
                        let effective_prompt = if model_dir.is_none() {
                            let budget = 512_usize.saturating_sub(max_tok).min(480);
                            if scenario.prompt.len() > budget {
                                let mut end = budget;
                                while end > 0 && !scenario.prompt.is_char_boundary(end) {
                                    end -= 1;
                                }
                                &scenario.prompt[..end]
                            } else {
                                scenario.prompt
                            }
                        } else {
                            scenario.prompt
                        };
                        let raw = run_cli_infer_with_options(
                            model_dir,
                            effective_prompt,
                            max_tok,
                            0,
                            temp,
                        )?;
                        Ok(parse_infer_metrics_for_p1p6(
                            scenario.id,
                            scenario.prompt,
                            &raw,
                        ))
                    },
                )
            }
            Some("prefill") => {
                let opts = parse_subcommand_options(args.get(3..).unwrap_or(&[]))?;
                let model_dir = opts.model_dir.as_deref().ok_or(CoreError::Config(
                    "expected --model <dir> for `tv bench prefill`",
                ))?;
                let targets = opts
                    .tokens
                    .unwrap_or_else(|| DEFAULT_PREFILL_TOKEN_TARGETS.to_vec());
                run_prefill_benchmark(model_dir, &targets)
            }
            Some(_) => Err(CoreError::Config(
                "unknown `tv bench` subcommand; expected `tune`, `realtime`, `kv`, `p1p6`, `prefill`, or `smoke`",
            )),
        },
        "serve" => {
            let opts = parse_subcommand_options(args.get(2..).unwrap_or(&[]))?;
            let access = opts.access.unwrap_or(ServeAccessMode::Local);
            let host = opts
                .host
                .as_deref()
                .unwrap_or_else(|| access.default_bind_host());
            let port = opts.port.unwrap_or(8080);
            let runtime_opts = ServeRuntimeOptions {
                pd: ServePdOptions {
                    role: opts.pd_role,
                    pd_listen: opts.pd_listen,
                    pd_peer: opts.pd_peer,
                },
                adapter_dir: opts.adapter_dir,
                require_real_model: opts.require_real_model,
                run_id: opts.run_id,
                alias: opts.alias.clone(),
                access,
                api_key: opts.api_key,
                cors_origin: opts.cors_origin,
                kv_cache_dir: opts.kv_cache_dir,
                kv_cache_max_mib: opts.kv_cache_max_mib,
                realtime: opts.realtime,
                jev_head_path: opts.jev_head_path,
                allow_builtin_jev: opts.allow_builtin_jev,
            };
            run_cli_serve_with_runtime(opts.model_dir.as_deref(), host, port, runtime_opts)
        }
        "--version" | "-V" | "version" => {
            Ok(concat!("tv ", env!("CARGO_PKG_VERSION")).to_string())
        }
        "--help" | "-h" | "help" => Ok(concat!(
            "tv (Tensvode ",
            env!("CARGO_PKG_VERSION"),
            ") -- subcommands: infer | chat | serve | connect | probe | pull | list | rm | classify | redact | embed | rerank | model | inspect | bench | component | compose | quant [--model <hf-dir>] [--alias <name>] [--url <addr>] [--adapter <lora-dir>] [--jev-head <dir>] [--allow-builtin-jev] [--require-real-model] [--run-id <id>] [--image <path>] [--mmproj <gguf>] [--draft-model <dflash2-dir>] [--host <addr>] [--port <port>] [--access local|lan] [--api-key <key>] [--cors-origin <origin>] [--kv-cache-dir <dir>] [--kv-cache-max-mib <mib>] [--pd-role prefill|decode] [--pd-listen <addr>] [--pd-peer <addr>]"
        )
        .to_string()),
        _ => Err(CoreError::Config("unknown tv subcommand; run `tv --help`")),
    }
}

fn resolve_model_or_ollama_manifest(spec: &str) -> PathBuf {
    let resolved = resolve_model_path(spec);
    if resolved.is_file()
        && let Ok(blob) = resolve_ollama_manifest_gguf(&resolved)
    {
        return blob;
    }
    resolved
}

#[cfg(test)]
#[allow(clippy::unwrap_used)]
mod tests {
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
        let out =
            execute_tv_cli(&s(&["tv", "infer", &valid_arg, "ALERT", "--max-tokens=2"])).unwrap();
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

        let parsed_eq =
            parse_subcommand_options(&s(&["--host", "127.0.0.1", "--port=8081"])).unwrap();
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
        assert!(expected.ends_with("0.5.0"));
    }
}
