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
pub mod compose_native_cli;
pub mod jam_component_cli;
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
    PdServeRole, RealtimeServeConfig, ServePdOptions, ServeRuntimeOptions,
    run_cli_chat_with_execution, run_cli_classify_with_execution, run_cli_embed_with_execution,
    run_cli_infer_with_execution, run_cli_redact_with_execution, run_cli_rerank_with_execution,
    run_cli_serve_with_runtime_and_execution, validate_requested_execution_config,
};
use tensvode_cli_inspect::{run_cli_inspect, run_cli_inspect_json};
use tensvode_cli_model::{
    discover_default_ollama_models, format_connect_config, probe_model_dir_cli, resolve_model_path,
    resolve_ollama_manifest_gguf, run_cli_list, run_cli_model_info, run_cli_pull_with_options,
    run_cli_rm, verify_safetensors_file_cli,
};
use tensvode_core_error::{CoreError, CoreResult};
use tensvode_core_tracing::{AuditTraceSink, RedactedAuditEvent, TraceLevel};
use tensvode_engine_sdk::{BackendSelectionPolicy, DeviceExecutionMode, RequestedExecutionConfig};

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
    revision: Option<String>,
    profile: Option<String>,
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
    native_bundle_dir: Option<PathBuf>,
    strict_native: bool,
    execution_config: RequestedExecutionConfig,
    json_output: bool,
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
        if arg == "--native-bundle" {
            let val = raw_args
                .get(i + 1)
                .ok_or(CoreError::Config("expected path after --native-bundle"))?;
            if val.trim().is_empty() {
                return Err(CoreError::Config(
                    "expected non-empty path after --native-bundle",
                ));
            }
            opts.native_bundle_dir = Some(PathBuf::from(val.trim()));
            i += 2;
            continue;
        }
        if let Some(val) = arg.strip_prefix("--native-bundle=") {
            if val.trim().is_empty() {
                return Err(CoreError::Config(
                    "expected non-empty path after --native-bundle=",
                ));
            }
            opts.native_bundle_dir = Some(PathBuf::from(val.trim()));
            i += 1;
            continue;
        }
        if arg == "--strict" {
            opts.strict_native = true;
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
        if arg == "--revision" {
            let val = raw_args.get(i + 1).ok_or(CoreError::Config(
                "expected commit revision after --revision",
            ))?;
            if val.trim().is_empty() {
                return Err(CoreError::Config(
                    "expected non-empty revision after --revision",
                ));
            }
            opts.revision = Some(val.trim().to_string());
            i += 2;
            continue;
        }
        if let Some(val) = arg.strip_prefix("--revision=") {
            if val.trim().is_empty() {
                return Err(CoreError::Config(
                    "expected non-empty revision after --revision=",
                ));
            }
            opts.revision = Some(val.trim().to_string());
            i += 1;
            continue;
        }
        if arg == "--profile" {
            let val = raw_args
                .get(i + 1)
                .ok_or(CoreError::Config("expected profile name after --profile"))?;
            if val.trim().is_empty() {
                return Err(CoreError::Config(
                    "expected non-empty profile after --profile",
                ));
            }
            opts.profile = Some(val.trim().to_string());
            i += 2;
            continue;
        }
        if let Some(val) = arg.strip_prefix("--profile=") {
            if val.trim().is_empty() {
                return Err(CoreError::Config(
                    "expected non-empty profile after --profile=",
                ));
            }
            opts.profile = Some(val.trim().to_string());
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
        if arg == "--backend" {
            let val = raw_args.get(i + 1).ok_or(CoreError::Config(
                "expected auto|cpu|cuda|metal|cann|rocm after --backend",
            ))?;
            opts.execution_config.backend = parse_backend_cli_flag(val)?;
            i += 2;
            continue;
        }
        if let Some(val) = arg.strip_prefix("--backend=") {
            opts.execution_config.backend = parse_backend_cli_flag(val)?;
            i += 1;
            continue;
        }
        if arg == "--device" {
            let val = raw_args.get(i + 1).ok_or(CoreError::Config(
                "expected integer device ordinal after --device",
            ))?;
            let ord = val.trim().parse::<u16>().map_err(|_| {
                CoreError::Config("invalid --device ordinal integer value (expected 0..=65535)")
            })?;
            opts.execution_config.device_ordinal = ord;
            i += 2;
            continue;
        }
        if let Some(val) = arg.strip_prefix("--device=") {
            let ord = val.trim().parse::<u16>().map_err(|_| {
                CoreError::Config("invalid --device ordinal integer value (expected 0..=65535)")
            })?;
            opts.execution_config.device_ordinal = ord;
            i += 1;
            continue;
        }
        if arg == "--execution" {
            let val = raw_args.get(i + 1).ok_or(CoreError::Config(
                "expected resident|streamed|hybrid after --execution",
            ))?;
            opts.execution_config.execution_mode = DeviceExecutionMode::parse_strict(val)?;
            opts.execution_config.execution_mode_explicit = true;
            i += 2;
            continue;
        }
        if let Some(val) = arg.strip_prefix("--execution=") {
            opts.execution_config.execution_mode = DeviceExecutionMode::parse_strict(val)?;
            opts.execution_config.execution_mode_explicit = true;
            i += 1;
            continue;
        }
        if arg == "--json" {
            opts.json_output = true;
            i += 1;
            continue;
        }
        if arg.starts_with("--") {
            return Err(CoreError::Config(
                "unknown CLI option flag; use `--` before positional prompt text starting with `--`",
            ));
        }
        opts.positionals.push(arg.clone());
        i += 1;
    }
    Ok(opts)
}

fn parse_backend_cli_flag(raw: &str) -> CoreResult<BackendSelectionPolicy> {
    let norm = raw.trim().to_ascii_lowercase();
    if !matches!(
        norm.as_str(),
        "auto" | "cpu" | "cuda" | "metal" | "cann" | "rocm"
    ) {
        return Err(CoreError::Config(
            "invalid --backend value; expected `auto`, `cpu`, `cuda`, `metal`, `cann`, or `rocm`",
        ));
    }
    BackendSelectionPolicy::parse_strict(&norm)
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
            if const_bytes_contains(msg.as_bytes(), b"TV_MATH_EXIT_4_INVALID_REFERENCE") =>
        {
            4
        }
        CoreError::ArtifactVerify(msg)
            if const_bytes_contains(msg.as_bytes(), b"TV_MATH_EXIT_3_BLOCKED") =>
        {
            3
        }
        CoreError::ArtifactVerify(msg)
            if const_bytes_contains(msg.as_bytes(), b"TV_MATH_EXIT_1_FAIL") =>
        {
            1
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
            run_cli_pull_with_options(
                spec,
                opts.with_extras,
                opts.revision.as_deref(),
                opts.profile.as_deref(),
            )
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
            run_cli_chat_with_execution(
                &model_path,
                max_tokens,
                opts.effort.as_deref(),
                opts.think_budget,
                opts.execution_config,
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
            run_cli_infer_with_execution(
                opts.model_dir.as_deref(),
                opts.draft_model_dir.as_deref(),
                &opts.images,
                opts.mmproj.as_deref(),
                prompt,
                max_tokens,
                draft_k,
                temperature,
                opts.execution_config,
            )
        }
        "classify" => {
            let opts = parse_subcommand_options(args.get(2..).unwrap_or(&[]))?;
            let payload = opts
                .positionals
                .first()
                .map_or("SELECT * FROM users WHERE 1=1", String::as_str);
            run_cli_classify_with_execution(
                opts.model_dir.as_deref(),
                payload,
                opts.execution_config,
            )
        }
        "redact" => {
            let opts = parse_subcommand_options(args.get(2..).unwrap_or(&[]))?;
            let payload = opts
                .positionals
                .first()
                .map_or("token=tv_secret_1234", String::as_str);
            run_cli_redact_with_execution(
                opts.model_dir.as_deref(),
                payload,
                opts.execution_config,
            )
        }
        "embed" => {
            let opts = parse_subcommand_options(args.get(2..).unwrap_or(&[]))?;
            let payload = opts
                .positionals
                .first()
                .map_or("CVE-2026 privilege escalation", String::as_str);
            run_cli_embed_with_execution(
                opts.model_dir.as_deref(),
                payload,
                opts.execution_config,
            )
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
            run_cli_rerank_with_execution(
                opts.model_dir.as_deref(),
                query,
                &candidates,
                opts.execution_config,
            )
        }
        "model" | "info" => match args.get(2).map(String::as_str) {
            Some("verify-safetensors") => {
                let p = args
                    .get(3)
                    .ok_or(CoreError::Config("expected path after verify-safetensors"))?;
                verify_safetensors_file_cli(Path::new(p))
            }
            Some("load-plan") => {
                tensvode_cli_model::run_cli_model_load_plan(args.get(3..).unwrap_or(&[]))
            }
            Some("check-load-plan" | "compare-load-plan") => {
                tensvode_cli_model::run_cli_model_check_load_plan(args.get(3..).unwrap_or(&[]))
            }
            _ => Ok(run_cli_model_info()),
        },
        "inspect" => {
            let opts = parse_subcommand_options(args.get(2..).unwrap_or(&[]))?;
            if opts.json_output {
                Ok(run_cli_inspect_json(&opts.execution_config))
            } else {
                Ok(run_cli_inspect())
            }
        }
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
            Some("math") => tensvode_cli_bench::math_cli::execute_tv_bench_math(
                args.get(3..).unwrap_or(&[]),
            ),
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
                        let raw = run_cli_infer_with_execution(
                            model_dir,
                            None,
                            &[],
                            None,
                            effective_prompt,
                            max_tok,
                            0,
                            temp,
                            opts.execution_config,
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
                validate_requested_execution_config(&opts.execution_config)?;
                let model_dir = opts.model_dir.as_deref().ok_or(CoreError::Config(
                    "expected --model <dir> for `tv bench prefill`",
                ))?;
                let targets = opts
                    .tokens
                    .unwrap_or_else(|| DEFAULT_PREFILL_TOKEN_TARGETS.to_vec());
                run_prefill_benchmark(model_dir, &targets)
            }
            Some(_) => Err(CoreError::Config(
                "unknown `tv bench` subcommand; expected `tune`, `math`, `realtime`, `kv`, `p1p6`, `prefill`, or `smoke`",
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
                require_real_model: opts.require_real_model || opts.strict_native,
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
                native_bundle_path: opts.native_bundle_dir,
                strict_native: opts.strict_native,
            };
            run_cli_serve_with_runtime_and_execution(
                opts.model_dir.as_deref(),
                host,
                port,
                runtime_opts,
                opts.execution_config,
            )
        }
        "--version" | "-V" | "version" => {
            Ok(concat!("tv ", env!("CARGO_PKG_VERSION")).to_string())
        }
        "--help" | "-h" | "help" => Ok(concat!(
            "tv (Tensvode ",
            env!("CARGO_PKG_VERSION"),
            ") -- subcommands: infer | chat | serve | connect | probe | pull | list | rm | classify | redact | embed | rerank | model | inspect | bench | component | compose | quant [--model <hf-dir>] [--backend auto|cpu|cuda|metal|cann|rocm] [--device <ordinal>] [--execution resident|streamed|hybrid] [--alias <name>] [--url <addr>] [--adapter <lora-dir>] [--jev-head <dir>] [--allow-builtin-jev] [--require-real-model] [--run-id <id>] [--image <path>] [--mmproj <gguf>] [--draft-model <dflash2-dir>] [--host <addr>] [--port <port>] [--access local|lan] [--api-key <key>] [--cors-origin <origin>] [--kv-cache-dir <dir>] [--kv-cache-max-mib <mib>] [--pd-role prefill|decode] [--pd-listen <addr>] [--pd-peer <addr>]"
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
#[path = "cli_core_tests.rs"]
mod tests;

#[cfg(test)]
#[allow(clippy::unwrap_used)]
mod d14_execution_cli_tests {
    use super::*;
    use tensvode_engine_sdk::BackendKind;

    #[test]
    fn d14_parses_backend_device_execution_and_rejects_unknown_flags_before_double_dash() {
        let s = |v: &[&str]| -> Vec<String> { v.iter().map(|x| (*x).to_string()).collect() };

        let parsed = parse_subcommand_options(&s(&[
            "--backend",
            "rocm",
            "--device",
            "0",
            "--execution",
            "resident",
            "--max-tokens",
            "8",
        ]))
        .unwrap();
        assert_eq!(
            parsed.execution_config.backend,
            BackendSelectionPolicy::Explicit(BackendKind::Rocm)
        );
        assert_eq!(parsed.execution_config.device_ordinal, 0);
        assert_eq!(
            parsed.execution_config.execution_mode,
            DeviceExecutionMode::Resident
        );
        assert!(parsed.execution_config.execution_mode_explicit);

        let parsed_eq = parse_subcommand_options(&s(&[
            "--backend=rocm",
            "--device=1",
            "--execution=streamed",
        ]))
        .unwrap();
        assert_eq!(
            parsed_eq.execution_config.backend,
            BackendSelectionPolicy::Explicit(BackendKind::Rocm)
        );
        assert_eq!(parsed_eq.execution_config.device_ordinal, 1);
        assert_eq!(
            parsed_eq.execution_config.execution_mode,
            DeviceExecutionMode::Streamed
        );
        assert!(parsed_eq.execution_config.execution_mode_explicit);

        // Negative control 1: unknown `--*` flags BEFORE `--` MUST fail closed with exit code 2!
        for bad in [
            vec!["tv", "infer", "--bogus-flag", "ALERT"],
            vec!["tv", "infer", "--rocm-magic=1", "ALERT"],
            vec!["tv", "serve", "--bogus-serve-opt"],
            vec!["tv", "infer", "--backend=rocm-magic", "ALERT"],
            vec!["tv", "infer", "--execution=magic", "ALERT"],
            vec!["tv", "infer", "--device=abc", "ALERT"],
            vec!["tv", "inspect", "--bogus-inspect"],
        ] {
            let err = execute_tv_cli(&s(&bad)).unwrap_err();
            assert!(
                matches!(err, CoreError::Config(_)),
                "expected Config error for {bad:?}, got {err:?}"
            );
            assert_eq!(map_error_to_exit_code(&err), 2);
        }

        // Positive control: `-- --bogus-positional` succeeds verbatim as positional prompt text!
        let pos_opts =
            parse_subcommand_options(&s(&["--max-tokens", "2", "--", "--bogus-positional"]))
                .unwrap();
        assert_eq!(pos_opts.positionals, vec!["--bogus-positional".to_string()]);
        let out = execute_tv_cli(&s(&[
            "tv",
            "infer",
            "--max-tokens",
            "2",
            "--",
            "--bogus-positional",
        ]))
        .unwrap();
        assert!(out.contains("generated_tokens="));

        // JSON inspect supports `--backend rocm --device 0 --json`.
        let insp_json = execute_tv_cli(&s(&[
            "tv",
            "inspect",
            "--backend",
            "rocm",
            "--device",
            "0",
            "--json",
        ]))
        .unwrap();
        assert!(insp_json.contains("\"requested_backend\":\"rocm\""));
        assert!(insp_json.contains("\"requested_device_ordinal\":0"));
    }

    #[test]
    fn d14_explicit_rocm_backend_never_silently_falls_back_to_cpu_on_non_rocm_host() {
        let s = |v: &[&str]| -> Vec<String> { v.iter().map(|x| (*x).to_string()).collect() };
        if cfg!(not(feature = "rocm"))
            || !cfg!(target_os = "linux")
            || !Path::new("/dev/kfd").exists()
        {
            let err = execute_tv_cli(&s(&[
                "tv",
                "infer",
                "--backend",
                "rocm",
                "--device",
                "0",
                "--execution",
                "resident",
                "ALERT",
            ]))
            .unwrap_err();
            assert!(matches!(err, CoreError::Unsupported(_)), "got {err:?}");
            assert_ne!(map_error_to_exit_code(&err), 0);
        }
    }
}
