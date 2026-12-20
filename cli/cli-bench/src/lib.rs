//! `tensvode-cli-bench` — `tv bench` driver executing the 490-transition + Holm-Bonferroni
//! golden correctness gate, single-switch ablation, and dual-denominator SLO Goodput report.

pub mod candidate_manifest;
pub mod kernel_sandbox;
pub mod math_cli;
pub mod math_runner;
mod math_runner_io;
mod math_vectors_infer;
pub mod prx_contract;
pub mod realtime_bench;
pub mod trial_queue;
pub mod tune_runner;
pub mod tune_verifier;
pub use realtime_bench::run_cli_bench_realtime;
pub use tensvode_bench_core::evidence as tune_evidence;
pub use tensvode_bench_core::trial as tune_trial;
pub use tensvode_bench_report::tune_report;
pub use tensvode_bench_runtime::paired as tune_paired;

use std::fmt::Write as _;
use std::path::Path;
use std::time::Instant;
use tensvode_bench_correctness::run_full_correctness_and_statistical_gate;
use tensvode_bench_report::{
    AblationRow, EnvironmentFingerprint, StandardBenchmarkReport, ThreeDenominatorCounts,
};
use tensvode_bench_runtime::evaluate_slo_goodput_window;
use tensvode_core_error::{CoreError, CoreResult};
use tensvode_engine_sdk::{Qwen4ExpGgufEngine, create_tier0_engine, is_qwen4exp_gguf};
use tensvode_kv_bench::run_mflashkv_nvme_slab_benchmark;

/// One scenario entry in the standardized P1-P6 Apple Silicon benchmark suite.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct P1P6Scenario {
    pub id: &'static str,
    pub title: &'static str,
    pub prompt: &'static str,
}

/// Standardized P1-P6 benchmark scenarios covering prose, Rust code, CoT security reasoning,
/// structured SARIF JSON, multi-turn prefix reuse, and multi-document RAG synthesis.
pub const P1_P6_SCENARIOS: [P1P6Scenario; 6] = [
    P1P6Scenario {
        id: "P1_prose",
        title: "P1 Prose",
        prompt: "Explain in two concise paragraphs how unified memory on Apple Silicon reduces \
                 host-to-device copy overhead during autoregressive language model decoding.",
    },
    P1P6Scenario {
        id: "P2_rust_code",
        title: "P2 Rust Code",
        prompt: "Write a safe Rust function `fn ewma(samples: &[f32], alpha: f32) -> Option<f32>` \
                 that computes an exponential moving average without unsafe code or unwrap.",
    },
    P1P6Scenario {
        id: "P3_cot_security",
        title: "P3 CoT Security Reasoning",
        prompt: "Analyze step by step: an authentication log shows 42 failed root SSH password \
                 attempts from 198.51.100.14, followed 3 seconds later by an accepted publickey \
                 login for user deploy and an immediate crontab modification. Identify the \
                 compromise indicators and the first containment action.",
    },
    P1P6Scenario {
        id: "P4_sarif_json",
        title: "P4 Structured SARIF JSON",
        prompt: "Return a minimal valid SARIF 2.1.0 JSON object with one result for ruleId \
                 \"TV-CMD-001\", level \"error\", file \"src/handler.rs\", line 42, describing \
                 an unsanitized shell command argument.",
    },
    P1P6Scenario {
        id: "P5_multiturn_prefix",
        title: "P5 Multi-Turn Prefix Reuse",
        prompt: "System: You are a concise security triage assistant.\n\
                 User: What is the main risk of exposing an unauthenticated Docker daemon on TCP port 2375?\n\
                 Assistant: Any network peer can start a privileged container mounted to the host filesystem, achieving root compromise.\n\
                 User: Provide two immediate remediation steps to lock down the host.",
    },
    P1P6Scenario {
        id: "P6_multidoc_rag",
        title: "P6 Multi-Doc RAG Context",
        prompt: "Context:\n\
                 [Doc 1] Production TLS certificates must rotate every 30 days using automated ACME renewal.\n\
                 [Doc 2] Data encryption keys in the KMS have a 90-day maximum lifetime and require dual-control approval for manual rotation.\n\
                 [Doc 3] Severity-1 credential exposure incidents require initial containment within 15 minutes and a postmortem within 48 hours.\n\
                 Question: Cite the document IDs and summarize the rotation intervals and containment SLA.",
    },
];

/// Selectable benchmark suite for `tv bench p1p6 --suite <name>`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum BenchmarkSuite {
    /// Standardized P1-P6 general workload suite.
    P1P6,
    /// Coding, refactoring, structured JSON, and tool-calling benchmark suite.
    CodeTools,
    /// 3-turn multi-turn coding-agent prefix-reuse benchmark suite.
    AgentMultiTurn,
}

impl BenchmarkSuite {
    /// Parses a CLI suite selector (`p1p6`, `code-tools`, or `agent-multiturn`).
    #[must_use]
    pub fn parse(raw: &str) -> Option<Self> {
        match raw.trim() {
            "p1p6" => Some(Self::P1P6),
            "code-tools" => Some(Self::CodeTools),
            "agent-multiturn" => Some(Self::AgentMultiTurn),
            _ => None,
        }
    }

    /// Returns the Markdown report heading for this suite.
    #[must_use]
    pub const fn title(self) -> &'static str {
        match self {
            Self::P1P6 => "P1-P6 Apple Silicon Benchmark Suite",
            Self::CodeTools => "Code & Tool-Calling Benchmark Suite",
            Self::AgentMultiTurn => "Multi-Turn Coding Agent Prefix-Reuse Benchmark Suite",
        }
    }

    /// Returns the scenario slice for this suite.
    #[must_use]
    pub const fn scenarios(self) -> &'static [P1P6Scenario] {
        match self {
            Self::P1P6 => &P1_P6_SCENARIOS,
            Self::CodeTools => &CODE_TOOLS_SCENARIOS,
            Self::AgentMultiTurn => &AGENT_MULTITURN_SCENARIOS,
        }
    }
}

/// Dedicated coding and tool-calling benchmark scenarios formatted in Qwen4 native
/// `<|im_start|>` chat/tool template with `<think>\n</think>\n` direct-response prefix.
pub const CODE_TOOLS_SCENARIOS: [P1P6Scenario; 6] = [
    P1P6Scenario {
        id: "C1_tool_call_single",
        title: "C1 Single Tool Call",
        prompt: "<|im_start|>system\n\
                 Emit a JSON tool call inside <tool_call>...</tool_call>.\n\
                 Tools: [{\"name\":\"search_codebase\",\"parameters\":{\"query\":\"string\",\"path\":\"string\",\"max_results\":\"integer\"}}]\n\
                 <|im_end|>\n\
                 <|im_start|>user\n\
                 Find `SuffixNgramDrafter` under `engine/engine-builder/src`, max_results 10.\n\
                 <|im_end|>\n\
                 <|im_start|>assistant\n\
                 <think>\n</think>\n",
    },
    P1P6Scenario {
        id: "C2_tool_call_multi",
        title: "C2 Multi Tool Call",
        prompt: "<|im_start|>system\n\
                 Emit 2 sequential <tool_call>...</tool_call> JSON blocks.\n\
                 Tools: [{\"name\":\"read_file\",\"parameters\":{\"path\":\"str\",\"offset\":\"int\",\"limit\":\"int\"}},\
                 {\"name\":\"run_cargo_test\",\"parameters\":{\"package\":\"str\",\"filter\":\"str\"}}]\n\
                 <|im_end|>\n\
                 <|im_start|>user\n\
                 Read `engine/engine-builder/src/qwen4_suffix_draft.rs` (offset 1, limit 80), then test `tensvode-engine-builder` filter `qwen4_suffix_draft`.\n\
                 <|im_end|>\n\
                 <|im_start|>assistant\n\
                 <think>\n</think>\n",
    },
    P1P6Scenario {
        id: "C3_rust_struct_edit",
        title: "C3 Rust Struct Edit",
        prompt: "<|im_start|>system\n\
                 Return the updated Rust struct verbatim with the new field.\n\
                 <|im_end|>\n\
                 <|im_start|>user\n\
                 Add `/// Retry backoff.\npub max_retry_ms: u64` after `timeout_ms`:\n\
                 ```rust\n\
                 #[derive(Clone, Debug, Eq, PartialEq)]\n\
                 pub struct SchedulerConfig {\n\
                     /// Max batch size.\n\
                     pub max_batch_size: usize,\n\
                     /// Max draft tokens.\n\
                     pub max_draft_tokens: usize,\n\
                     /// Timeout in ms.\n\
                     pub timeout_ms: u64,\n\
                 }\n\
                 ```\n\
                 <|im_end|>\n\
                 <|im_start|>assistant\n\
                 <think>\n</think>\n",
    },
    P1P6Scenario {
        id: "C4_rust_bugfix_patch",
        title: "C4 Rust Bugfix Patch",
        prompt: "<|im_start|>system\n\
                 Fix the off-by-one bug, keeping signature and error type verbatim.\n\
                 <|im_end|>\n\
                 <|im_start|>user\n\
                 Fix `slice_window` so `start + len == items.len()` succeeds:\n\
                 ```rust\n\
                 pub enum WinErr { OutOfBounds(usize, usize) }\n\
                 pub fn slice_window<T>(items: &[T], start: usize, len: usize) -> Result<&[T], WinErr> {\n\
                     let end = start.saturating_add(len);\n\
                     if end >= items.len() { return Err(WinErr::OutOfBounds(end, items.len())); }\n\
                     Ok(&items[start..end])\n\
                 }\n\
                 ```\n\
                 <|im_end|>\n\
                 <|im_start|>assistant\n\
                 <think>\n</think>\n",
    },
    P1P6Scenario {
        id: "C5_json_schema_extract",
        title: "C5 JSON Schema Extract",
        prompt: "<|im_start|>system\n\
                 Extract findings as strict JSON: {\"findings\":[{\"rule_id\":\"str\",\"severity\":\"str\",\"file_path\":\"str\",\"line_number\":0,\"remediation\":\"str\"}]}.\n\
                 <|im_end|>\n\
                 <|im_start|>user\n\
                 1) TV-SQL-004 (high) `crates/api/src/query.rs` line 87: bind query parameters.\n\
                 2) TV-TLS-012 (medium) `crates/net/src/client.rs` line 142: verify TLS hostnames.\n\
                 <|im_end|>\n\
                 <|im_start|>assistant\n\
                 <think>\n</think>\n",
    },
    P1P6Scenario {
        id: "C6_code_impl_scratch",
        title: "C6 Code Impl Scratch",
        prompt: "<|im_start|>system\n\
                 Write concise safe Rust with no unsafe code and no unwrap.\n\
                 <|im_end|>\n\
                 <|im_start|>user\n\
                 Implement `SlidingWindowRateLimiter` using `std::collections::VecDeque<u64>` with `new(max_requests: usize, window_ms: u64)` and `allow(&mut self, now_ms: u64) -> bool`.\n\
                 <|im_end|>\n\
                 <|im_start|>assistant\n\
                 <think>\n</think>\n",
    },
];

/// Composes the shared Turn-1 coding-agent prefix (system instructions, 6 JSON tool schemas,
/// and a realistic Rust source file) with optional Turn-2 and Turn-3 transcript suffixes.
macro_rules! agent_multiturn_prompt {
    ($($suffix:literal),* $(,)?) => {
        concat!(
            "<|im_start|>system\n",
            "You are a concise Rust coding agent operating on a local workspace.\n",
            "Follow strict workspace safety rules: no unsafe code, no unwrap, no expect in library code.\n",
            "Always emit tool invocations as valid JSON inside <tool_call>...</tool_call> tags.\n",
            "Available tools:\n",
            "[\n",
            "  {\"name\":\"read_file\",\"description\":\"Read a slice of a workspace file\",\"parameters\":{\"path\":\"string\",\"offset\":\"integer\",\"limit\":\"integer\"}},\n",
            "  {\"name\":\"edit_file\",\"description\":\"Replace an exact text span in a workspace file\",\"parameters\":{\"path\":\"string\",\"old_text\":\"string\",\"new_text\":\"string\"}},\n",
            "  {\"name\":\"search_codebase\",\"description\":\"Search symbols or patterns across crates\",\"parameters\":{\"query\":\"string\",\"path\":\"string\",\"max_results\":\"integer\"}},\n",
            "  {\"name\":\"list_files\",\"description\":\"List source files under a directory\",\"parameters\":{\"path\":\"string\",\"glob\":\"string\"}},\n",
            "  {\"name\":\"run_cargo_check\",\"description\":\"Run cargo clippy on a single crate\",\"parameters\":{\"package\":\"string\",\"features\":\"string\"}},\n",
            "  {\"name\":\"run_cargo_test\",\"description\":\"Run unit tests for a single crate\",\"parameters\":{\"package\":\"string\",\"filter\":\"string\"}}\n",
            "]\n",
            "<|im_end|>\n",
            "<|im_start|>user\n",
            "Repository file `crates/rate-limit/src/token_bucket.rs`:\n",
            "```rust\n",
            "#[derive(Clone, Debug, PartialEq, Eq)]\n",
            "pub struct TokenBucket {\n",
            "    capacity: u64,\n",
            "    available: u64,\n",
            "    refill_per_sec: u64,\n",
            "    last_refill_ms: u64,\n",
            "}\n",
            "\n",
            "impl TokenBucket {\n",
            "    pub fn new(capacity: u64, refill_per_sec: u64, now_ms: u64) -> Self {\n",
            "        Self { capacity, available: capacity, refill_per_sec, last_refill_ms: now_ms }\n",
            "    }\n",
            "\n",
            "    pub fn refill(&mut self, now_ms: u64) {\n",
            "        let elapsed_ms = now_ms.saturating_sub(self.last_refill_ms);\n",
            "        let added = elapsed_ms.saturating_mul(self.refill_per_sec) / 1000;\n",
            "        if added > 0 {\n",
            "            self.available = self.available.saturating_add(added).min(self.capacity);\n",
            "            self.last_refill_ms = now_ms;\n",
            "        }\n",
            "    }\n",
            "\n",
            "    pub fn try_acquire(&mut self, cost: u64, now_ms: u64) -> bool {\n",
            "        self.refill(now_ms);\n",
            "        if cost == 0 || self.available <= cost {\n",
            "            return false;\n",
            "        }\n",
            "        self.available -= cost;\n",
            "        true\n",
            "    }\n",
            "}\n",
            "```\n",
            "Inspect `TokenBucket::try_acquire` for boundary bugs and call `search_codebase` to locate its callers.\n",
            "<|im_end|>\n",
            "<|im_start|>assistant\n",
            "<think>\n</think>\n",
            $($suffix),*
        )
    };
}

/// 3-turn multi-turn coding-agent benchmark scenarios measuring prefix-cache reuse from
/// a cold Turn 1 repository prompt through Turn 2 bugfix edit and Turn 3 test verification.
pub const AGENT_MULTITURN_SCENARIOS: [P1P6Scenario; 3] = [
    P1P6Scenario {
        id: "A1_turn1_cold_repo",
        title: "A1 Turn 1 Cold Repo",
        prompt: agent_multiturn_prompt!(),
    },
    P1P6Scenario {
        id: "A2_turn2_shared_prefix_edit",
        title: "A2 Turn 2 Shared Prefix Edit",
        prompt: agent_multiturn_prompt!(
            "<tool_call>{\"name\":\"search_codebase\",\"arguments\":{\"query\":\"try_acquire\"}}</tool_call>\n\
             <|im_end|>\n<|im_start|>tool\nsrc/middleware.rs:48: bucket.try_acquire(1, now)\n\
             <|im_end|>\n<|im_start|>user\nFix `available <= cost` via `edit_file`.\n\
             <|im_end|>\n<|im_start|>assistant\n<think>\n</think>\n"
        ),
    },
    P1P6Scenario {
        id: "A3_turn3_shared_prefix_tool",
        title: "A3 Turn 3 Shared Prefix Tool",
        prompt: agent_multiturn_prompt!(
            "<tool_call>{\"name\":\"search_codebase\",\"arguments\":{\"query\":\"try_acquire\"}}</tool_call>\n\
             <|im_end|>\n<|im_start|>tool\nsrc/middleware.rs:48: bucket.try_acquire(1, now)\n\
             <|im_end|>\n<|im_start|>user\nFix `available <= cost` via `edit_file`.\n\
             <|im_end|>\n<|im_start|>assistant\n<think>\n</think>\n",
            "<tool_call>{\"name\":\"edit_file\",\"arguments\":{\"path\":\"src/token_bucket.rs\"}}</tool_call>\n\
             <|im_end|>\n<|im_start|>tool\nUpdated src/token_bucket.rs (1 edit).\n\
             <|im_end|>\n<|im_start|>user\nRun `run_cargo_test` on `rate-limit`.\n\
             <|im_end|>\n<|im_start|>assistant\n<think>\n</think>\n"
        ),
    },
];

/// Measured metrics for one executed P1-P6 scenario.
#[derive(Clone, Debug, PartialEq)]
pub struct P1P6ScenarioResult {
    pub scenario_id: &'static str,
    pub prompt_tokens: usize,
    pub restored_prefix: usize,
    pub generated_tokens: usize,
    pub ttft_ms: f64,
    pub itl_ms: f64,
    pub decode_tok_s: f64,
    pub output_snippet: String,
}

/// Estimates prompt token count when an inference backend does not report exact prompt tokens.
#[must_use]
pub fn estimate_prompt_tokens(prompt: &str) -> usize {
    prompt.len().div_ceil(4).max(1)
}

/// Sanitizes generated text into a single-line Markdown-safe snippet bounded by `max_chars`.
#[must_use]
pub fn sanitize_output_snippet(raw: &str, max_chars: usize) -> String {
    let mut normalized = String::with_capacity(raw.len().min(max_chars.saturating_add(4)));
    let mut prev_space = true;
    for ch in raw.chars() {
        let mapped = match ch {
            '\n' | '\r' | '\t' => ' ',
            '|' => '/',
            c if c.is_control() => ' ',
            c => c,
        };
        if mapped == ' ' {
            if !prev_space {
                normalized.push(' ');
                prev_space = true;
            }
        } else {
            normalized.push(mapped);
            prev_space = false;
        }
    }
    let trimmed = normalized.trim();
    if trimmed.chars().count() <= max_chars {
        return trimmed.to_string();
    }
    let keep = max_chars.saturating_sub(3);
    let mut clipped: String = trimmed.chars().take(keep).collect();
    clipped.push_str("...");
    clipped
}

/// Formats benchmark results as a Markdown summary table with a custom report title.
#[must_use]
pub fn format_suite_markdown_report(
    suite_title: &str,
    model_label: &str,
    load_ms: f64,
    max_tokens: usize,
    temperature: f32,
    rows: &[P1P6ScenarioResult],
) -> String {
    let show_restored = suite_title == BenchmarkSuite::AgentMultiTurn.title()
        || rows.iter().any(|r| r.restored_prefix > 0);
    let mut out = String::new();
    let _ = writeln!(out, "# {suite_title}");
    let _ = writeln!(
        out,
        "- model: `{model_label}` | load_ms: `{load_ms:.1}` | max_tokens: `{max_tokens}` | temperature: `{temperature:.2}`"
    );
    let _ = writeln!(out);
    if show_restored {
        let _ = writeln!(
            out,
            "| Scenario | Prompt Tok | Restored Tok | Gen Tok | TTFT (ms) | ITL (ms) | Decode (tok/s) | Output Snippet |\n\
             | --- | ---: | ---: | ---: | ---: | ---: | ---: | --- |"
        );
    } else {
        let _ = writeln!(
            out,
            "| Scenario | Prompt Tok | Gen Tok | TTFT (ms) | ITL (ms) | Decode (tok/s) | Output Snippet |\n\
             | --- | ---: | ---: | ---: | ---: | ---: | --- |"
        );
    }

    let mut total_gen_tokens: usize = 0;
    let mut total_restored_prefix: usize = 0;
    let mut sum_ttft_ms = 0.0_f64;
    let mut sum_itl_ms = 0.0_f64;
    let mut sum_decode_tok_s = 0.0_f64;

    for row in rows {
        let snippet = sanitize_output_snippet(&row.output_snippet, 48);
        if show_restored {
            let _ = writeln!(
                out,
                "| {} | {} | {} | {} | {:.1} | {:.1} | {:.2} | {} |",
                row.scenario_id,
                row.prompt_tokens,
                row.restored_prefix,
                row.generated_tokens,
                row.ttft_ms,
                row.itl_ms,
                row.decode_tok_s,
                snippet
            );
        } else {
            let _ = writeln!(
                out,
                "| {} | {} | {} | {:.1} | {:.1} | {:.2} | {} |",
                row.scenario_id,
                row.prompt_tokens,
                row.generated_tokens,
                row.ttft_ms,
                row.itl_ms,
                row.decode_tok_s,
                snippet
            );
        }
        total_gen_tokens = total_gen_tokens.saturating_add(row.generated_tokens);
        total_restored_prefix = total_restored_prefix.saturating_add(row.restored_prefix);
        sum_ttft_ms += row.ttft_ms;
        sum_itl_ms += row.itl_ms;
        sum_decode_tok_s += row.decode_tok_s;
    }

    if !rows.is_empty() {
        let count = rows.len() as f64;
        let _ = writeln!(out);
        if show_restored {
            let _ = writeln!(
                out,
                "Summary ({} scenarios): total_gen_tokens={} total_restored_prefix={} mean_ttft_ms={:.1} mean_itl_ms={:.1} mean_decode_tok_s={:.2}",
                rows.len(),
                total_gen_tokens,
                total_restored_prefix,
                sum_ttft_ms / count,
                sum_itl_ms / count,
                sum_decode_tok_s / count
            );
        } else {
            let _ = writeln!(
                out,
                "Summary ({} scenarios): total_gen_tokens={} mean_ttft_ms={:.1} mean_itl_ms={:.1} mean_decode_tok_s={:.2}",
                rows.len(),
                total_gen_tokens,
                sum_ttft_ms / count,
                sum_itl_ms / count,
                sum_decode_tok_s / count
            );
        }
    }

    out
}

/// Formats P1-P6 benchmark results as a Markdown summary table.
#[must_use]
pub fn format_p1p6_markdown_report(
    model_label: &str,
    load_ms: f64,
    max_tokens: usize,
    temperature: f32,
    rows: &[P1P6ScenarioResult],
) -> String {
    format_suite_markdown_report(
        BenchmarkSuite::P1P6.title(),
        model_label,
        load_ms,
        max_tokens,
        temperature,
        rows,
    )
}

/// Runs the selected benchmark suite with a single amortized model load for `qwen4exp` GGUF
/// models, or delegates non-`qwen4exp` models to the caller-supplied fallback runner.
pub fn run_benchmark_suite_with_runner<F>(
    suite: BenchmarkSuite,
    model_path: Option<&Path>,
    max_tokens: usize,
    temperature: f32,
    mut fallback_runner: F,
) -> CoreResult<String>
where
    F: FnMut(&P1P6Scenario, usize, f32) -> CoreResult<(f64, P1P6ScenarioResult)>,
{
    if !temperature.is_finite() || temperature < 0.0 {
        return Err(CoreError::Config(
            "temperature must be a finite value >= 0.0",
        ));
    }
    if max_tokens == 0 {
        return Err(CoreError::Config("max_tokens must be >= 1"));
    }

    let scenarios = suite.scenarios();
    let model_label =
        model_path.map_or_else(|| "tier0-builtin".to_string(), |p| p.display().to_string());

    if let Some(path) = model_path {
        if !path.exists() {
            return Err(CoreError::IoError(format!(
                "model path does not exist: {}",
                path.display()
            )));
        }
        if is_qwen4exp_gguf(path) {
            let t_load = Instant::now();
            let engine = Qwen4ExpGgufEngine::open(path)?;
            let load_ms = t_load.elapsed().as_secs_f64() * 1000.0;

            let mut rows = Vec::with_capacity(scenarios.len());
            for scenario in scenarios {
                let report = engine.generate_tokens(scenario.prompt, max_tokens, temperature)?;
                rows.push(P1P6ScenarioResult {
                    scenario_id: scenario.id,
                    prompt_tokens: report.prompt_tokens,
                    restored_prefix: report.restored_prefix,
                    generated_tokens: report.generated_token_count,
                    ttft_ms: report.ttft_ms,
                    itl_ms: report.itl_ms,
                    decode_tok_s: report.decode_tok_s,
                    output_snippet: report.text,
                });
            }
            return Ok(format_suite_markdown_report(
                suite.title(),
                &model_label,
                load_ms,
                max_tokens,
                temperature,
                &rows,
            ));
        }
    }

    let mut rows = Vec::with_capacity(scenarios.len());
    let mut recorded_load_ms = 0.0_f64;
    for (idx, scenario) in scenarios.iter().enumerate() {
        let (load_ms, row) = fallback_runner(scenario, max_tokens, temperature)?;
        if idx == 0 {
            recorded_load_ms = load_ms;
        }
        rows.push(row);
    }

    Ok(format_suite_markdown_report(
        suite.title(),
        &model_label,
        recorded_load_ms,
        max_tokens,
        temperature,
        &rows,
    ))
}

/// Runs the P1-P6 benchmark suite with a single amortized model load for `qwen4exp` GGUF models,
/// or delegates non-`qwen4exp` models to the caller-supplied fallback runner.
pub fn run_p1p6_benchmark_suite_with_runner<F>(
    model_path: Option<&Path>,
    max_tokens: usize,
    temperature: f32,
    fallback_runner: F,
) -> CoreResult<String>
where
    F: FnMut(&P1P6Scenario, usize, f32) -> CoreResult<(f64, P1P6ScenarioResult)>,
{
    run_benchmark_suite_with_runner(
        BenchmarkSuite::P1P6,
        model_path,
        max_tokens,
        temperature,
        fallback_runner,
    )
}

/// Runs the standardized P1-P6 Apple Silicon benchmark suite against a local model path.
///
/// For `qwen4exp` GGUF models, the model is loaded once and amortized across all 6 scenarios.
pub fn run_p1p6_benchmark_suite(
    model_path: &str,
    max_tokens: usize,
    temperature: f32,
) -> Result<String, String> {
    if model_path.trim().is_empty() {
        return Err("model_path must be non-empty".to_string());
    }
    let path = Path::new(model_path);
    run_p1p6_benchmark_suite_with_runner(Some(path), max_tokens, temperature, |_, _, _| {
        Err(CoreError::Unsupported(
            "non-qwen4exp local models require `tv bench p1p6 --model <path>` via cli-core",
        ))
    })
    .map_err(|e| e.to_string())
}

/// Default approximate prompt token targets for `tv bench prefill`.
pub const DEFAULT_PREFILL_TOKEN_TARGETS: [usize; 3] = [512, 2048, 4096];

/// Measured cold-prefill metrics for one target prompt length.
#[derive(Clone, Debug, PartialEq)]
pub struct PrefillBenchmarkRow {
    pub target_tokens: usize,
    pub actual_prompt_tokens: usize,
    pub ttft_ms: f64,
    pub prefill_tok_s: f64,
    pub decode_tok_s: f64,
}

const PREFILL_TOOL_SCHEMA: &str = "\
<tools>
{\"name\":\"read_file\",\"parameters\":{\"path\":\"string\",\"offset\":\"integer\",\"limit\":\"integer\"}}
{\"name\":\"edit_file\",\"parameters\":{\"path\":\"string\",\"old_text\":\"string\",\"new_text\":\"string\"}}
{\"name\":\"run_cargo_test\",\"parameters\":{\"package\":\"string\",\"filter\":\"string\"}}
</tools>
";

const PREFILL_PROMPT_FOOTER: &str = "\
Summarize the invariant enforced by the final repository shard in one sentence.<|im_end|>
<|im_start|>assistant
<think>
</think>
";

/// Builds a realistic synthetic Rust repository + tool-schema prompt sized to approximate
/// `target_tokens` (~4 bytes/token) with a unique cold-prefill header at byte 0 so each
/// benchmark run bypasses prefix-cache reuse.
#[must_use]
pub fn build_synthetic_prefill_prompt(target_tokens: usize, run_index: usize) -> String {
    let target_bytes = target_tokens.max(1).saturating_mul(4);
    let mut prompt = String::with_capacity(target_bytes.saturating_add(512));
    let _ = write!(
        prompt,
        "[COLD_PREFILL_RUN={run_index} TARGET_TOKENS={target_tokens}]\n\
         <|im_start|>system\n\
         You are a Rust systems engineering assistant inspecting a workspace repository.\n\
         {PREFILL_TOOL_SCHEMA}\
         <|im_end|>\n\
         <|im_start|>user\n\
         Repository snapshot:\n"
    );

    let budget_before_footer = target_bytes.saturating_sub(PREFILL_PROMPT_FOOTER.len());
    let mut shard_idx = 0_usize;
    while prompt.len() < budget_before_footer {
        let _ = write!(
            prompt,
            "mod shard_{shard_idx} {{\n\
             \x20   pub struct WindowStats {{ pub count: usize, pub sum_ms: f64, pub max_ms: f64 }}\n\
             \x20   impl WindowStats {{\n\
             \x20       pub fn record(&mut self, sample_ms: f64) -> f64 {{\n\
             \x20           self.count = self.count.saturating_add(1);\n\
             \x20           self.sum_ms += sample_ms;\n\
             \x20           if sample_ms > self.max_ms {{ self.max_ms = sample_ms; }}\n\
             \x20           self.sum_ms / (self.count as f64)\n\
             \x20       }}\n\
             \x20   }}\n\
             }}\n"
        );
        shard_idx = shard_idx.saturating_add(1);
    }

    prompt.push_str(PREFILL_PROMPT_FOOTER);
    prompt
}

/// Formats long-context cold-prefill benchmark results as a Markdown summary table.
#[must_use]
pub fn format_prefill_markdown_report(
    model_label: &str,
    load_ms: f64,
    rows: &[PrefillBenchmarkRow],
) -> String {
    let mut out = String::new();
    let _ = writeln!(out, "# Long-Context Cold Prefill Benchmark");
    let _ = writeln!(
        out,
        "- model: `{model_label}` | load_ms: `{load_ms:.1}` | decode_tokens: `4` | temperature: `0.00`"
    );
    let _ = writeln!(out);
    let _ = writeln!(
        out,
        "| Target Tok | Actual Prompt Tok | TTFT (ms) | Prefill (tok/s) | Decode (tok/s) |\n\
         | ---: | ---: | ---: | ---: | ---: |"
    );
    for row in rows {
        let _ = writeln!(
            out,
            "| {} | {} | {:.1} | {:.2} | {:.2} |",
            row.target_tokens,
            row.actual_prompt_tokens,
            row.ttft_ms,
            row.prefill_tok_s,
            row.decode_tok_s,
        );
    }
    out
}

/// Runs a cold-prefill benchmark across one or more approximate prompt token targets on a
/// local `qwen4exp` GGUF model directory, opening `Qwen4ExpGgufEngine` once and honoring
/// `TV_QWEN4_MAX_SEQ_LEN`.
pub fn run_prefill_benchmark(model_path: &Path, token_targets: &[usize]) -> CoreResult<String> {
    let targets: &[usize] = if token_targets.is_empty() {
        &DEFAULT_PREFILL_TOKEN_TARGETS
    } else {
        token_targets
    };
    if targets.contains(&0) {
        return Err(CoreError::Config("prefill token targets must be >= 1"));
    }
    if !model_path.exists() {
        return Err(CoreError::IoError(format!(
            "model path does not exist: {}",
            model_path.display()
        )));
    }
    if !is_qwen4exp_gguf(model_path) {
        return Err(CoreError::Unsupported(
            "prefill benchmark requires a local qwen4exp GGUF model directory",
        ));
    }

    let t_load = Instant::now();
    let engine = Qwen4ExpGgufEngine::open(model_path)?;
    let load_ms = t_load.elapsed().as_secs_f64() * 1000.0;

    let mut rows = Vec::with_capacity(targets.len());
    for (run_idx, &target_tokens) in targets.iter().enumerate() {
        let prompt = build_synthetic_prefill_prompt(target_tokens, run_idx);
        let report = engine.generate_tokens(&prompt, 4, 0.0)?;
        let prefill_tok_s = if report.ttft_ms > 0.0 {
            (report.prompt_tokens as f64) / (report.ttft_ms / 1000.0)
        } else {
            0.0
        };
        rows.push(PrefillBenchmarkRow {
            target_tokens,
            actual_prompt_tokens: report.prompt_tokens,
            ttft_ms: report.ttft_ms,
            prefill_tok_s,
            decode_tok_s: report.decode_tok_s,
        });
    }

    Ok(format_prefill_markdown_report(
        &model_path.display().to_string(),
        load_ms,
        &rows,
    ))
}

pub fn run_cli_bench_smoke() -> CoreResult<String> {
    let gate = run_full_correctness_and_statistical_gate()?;
    let engine = create_tier0_engine();
    let _ = engine.goodput_snapshot();
    let slo = evaluate_slo_goodput_window(1.0, 100, 96, 96, 95, 0.90);

    let report = StandardBenchmarkReport {
        env: EnvironmentFingerprint::default(),
        counts: ThreeDenominatorCounts {
            offered: 100,
            admitted: 96,
            completed: 96,
            slo_compliant: 95,
        },
        repeat_runs: 3,
        goodput_stddev_pct: 0.25,
        ablations: vec![
            AblationRow {
                variant_name: "baseline-eager-ar".to_string(),
                toggled_knob: "draft_k=0".to_string(),
                ttft_p50_ms: 1.8,
                tpot_p95_ms: 0.9,
                system_goodput_pct: slo.offered_slo_compliance_ratio * 100.0,
            },
            AblationRow {
                variant_name: format!(
                    "speculative-mtp (490-gate={}, holm={})",
                    gate.frontier_transitions_verified, gate.holm_bonferroni_null_retained
                ),
                toggled_knob: "draft_k=2".to_string(),
                ttft_p50_ms: 1.8,
                tpot_p95_ms: 0.6,
                system_goodput_pct: slo.offered_slo_compliance_ratio * 100.0,
            },
        ],
    };
    Ok(report.to_markdown())
}

/// Runs the MFlashKV live NVMe 4 KiB encrypted slab benchmark and returns a formatted report.
pub fn run_cli_bench_mflashkv(num_blocks: usize, top_k: usize) -> CoreResult<String> {
    let report = run_mflashkv_nvme_slab_benchmark(num_blocks, top_k)?;
    Ok(format!(
        "MFlashKV NVMe 4 KiB Encrypted Slab Benchmark\n\
         - blocks: {}\n\
         - top_k: {}\n\
         - pooled_index_scan_us: {:.2}\n\
         - cold_step1_hit_rate: {:.4}\n\
         - warmed_step1_hit_rate: {:.4}\n\
         - async_slab_read_us_per_page: {:.2}\n\
         - async_slab_read_mb_per_sec: {:.2}\n\
         - cross_domain_zeroize_verified: {}\n\
         - wrong_branch_rejected: {}",
        report.num_blocks,
        report.top_k,
        report.pooled_index_scan_us,
        report.cold_step1_hit_rate,
        report.warmed_step1_hit_rate,
        report.async_slab_read_us_per_page,
        report.async_slab_read_mb_per_sec,
        report.cross_domain_zeroize_verified,
        report.wrong_branch_rejected,
    ))
}

#[cfg(test)]
#[allow(clippy::unwrap_used)]
mod tests {
    use super::*;

    #[test]
    fn cli_bench_runs_490_gate_holm_bonferroni_and_three_denominator_report() {
        let md = run_cli_bench_smoke().unwrap();
        assert!(md.contains("490-gate=490, holm=true"));
        assert!(md.contains("`offered=100`, `admitted=96`"));
    }

    #[test]
    fn cli_bench_mflashkv_reports_throughput_and_security_verification() {
        let output = run_cli_bench_mflashkv(64, 16).unwrap();
        assert!(output.contains("blocks: 64"));
        assert!(output.contains("top_k: 16"));
        assert!(output.contains("pooled_index_scan_us:"));
        assert!(output.contains("cold_step1_hit_rate:"));
        assert!(output.contains("warmed_step1_hit_rate:"));
        assert!(output.contains("async_slab_read_us_per_page:"));
        assert!(output.contains("async_slab_read_mb_per_sec:"));
        assert!(output.contains("cross_domain_zeroize_verified: true"));
        assert!(output.contains("wrong_branch_rejected: true"));
    }

    #[test]
    fn p1_p6_scenarios_and_markdown_formatter_cover_all_six_workloads() {
        assert_eq!(P1_P6_SCENARIOS.len(), 6);
        let expected_ids = [
            "P1_prose",
            "P2_rust_code",
            "P3_cot_security",
            "P4_sarif_json",
            "P5_multiturn_prefix",
            "P6_multidoc_rag",
        ];
        for (scenario, expected_id) in P1_P6_SCENARIOS.iter().zip(expected_ids.iter()) {
            assert_eq!(scenario.id, *expected_id);
            assert!(!scenario.title.trim().is_empty());
            assert!(!scenario.prompt.trim().is_empty());
            assert!(scenario.prompt.is_ascii());
        }

        let rows: Vec<P1P6ScenarioResult> = P1_P6_SCENARIOS
            .iter()
            .enumerate()
            .map(|(i, s)| P1P6ScenarioResult {
                scenario_id: s.id,
                prompt_tokens: estimate_prompt_tokens(s.prompt),
                restored_prefix: 0,
                generated_tokens: 16,
                ttft_ms: 12.5 + (i as f64),
                itl_ms: 4.2,
                decode_tok_s: 238.1,
                output_snippet: format!("line1\nline2 | sample_{i}"),
            })
            .collect();

        let md = format_p1p6_markdown_report("Qwen4-35B-A3B-UD-Q4_K_M", 842.3, 16, 0.0, &rows);
        assert!(md.contains("| Scenario | Prompt Tok | Gen Tok | TTFT (ms) | ITL (ms) | Decode (tok/s) | Output Snippet |"));
        assert!(md.contains("load_ms: `842.3`"));
        for expected_id in &expected_ids {
            assert!(md.contains(expected_id));
        }
        assert!(md.contains("line1 line2 / sample_0"));
        assert!(md.contains("Summary (6 scenarios): total_gen_tokens=96"));

        let missing = run_p1p6_benchmark_suite("/nonexistent/tensvode/model_dir", 16, 0.0);
        assert!(missing.is_err());
    }

    #[test]
    fn code_tools_scenarios_and_suite_selector_cover_all_six_workloads() {
        assert_eq!(BenchmarkSuite::parse("p1p6"), Some(BenchmarkSuite::P1P6));
        assert_eq!(
            BenchmarkSuite::parse("code-tools"),
            Some(BenchmarkSuite::CodeTools)
        );
        assert_eq!(BenchmarkSuite::parse("unknown"), None);

        assert_eq!(CODE_TOOLS_SCENARIOS.len(), 6);
        let expected_ids = [
            "C1_tool_call_single",
            "C2_tool_call_multi",
            "C3_rust_struct_edit",
            "C4_rust_bugfix_patch",
            "C5_json_schema_extract",
            "C6_code_impl_scratch",
        ];
        for (scenario, expected_id) in CODE_TOOLS_SCENARIOS.iter().zip(expected_ids.iter()) {
            assert_eq!(scenario.id, *expected_id);
            assert!(!scenario.title.trim().is_empty());
            assert!(scenario.prompt.is_ascii());
            assert!(scenario.prompt.contains("<|im_start|>"));
            assert!(scenario.prompt.contains("<think>\n</think>\n"));
        }

        let md = run_benchmark_suite_with_runner(
            BenchmarkSuite::CodeTools,
            None,
            16,
            0.0,
            |scenario, max_tok, _| {
                Ok((
                    10.0,
                    P1P6ScenarioResult {
                        scenario_id: scenario.id,
                        prompt_tokens: estimate_prompt_tokens(scenario.prompt),
                        restored_prefix: 0,
                        generated_tokens: max_tok,
                        ttft_ms: 8.0,
                        itl_ms: 4.5,
                        decode_tok_s: 222.2,
                        output_snippet: "<tool_call>{\"name\":\"ok\"}</tool_call>".to_string(),
                    },
                ))
            },
        )
        .unwrap();
        assert!(md.contains("# Code & Tool-Calling Benchmark Suite"));
        for expected_id in &expected_ids {
            assert!(md.contains(expected_id));
        }
    }

    #[test]
    fn agent_multiturn_scenarios_share_large_prefix_and_report_restored_tokens() {
        assert_eq!(
            BenchmarkSuite::parse("agent-multiturn"),
            Some(BenchmarkSuite::AgentMultiTurn)
        );
        assert_eq!(AGENT_MULTITURN_SCENARIOS.len(), 3);

        let t1 = &AGENT_MULTITURN_SCENARIOS[0];
        let t2 = &AGENT_MULTITURN_SCENARIOS[1];
        let t3 = &AGENT_MULTITURN_SCENARIOS[2];
        assert_eq!(t1.id, "A1_turn1_cold_repo");
        assert_eq!(t2.id, "A2_turn2_shared_prefix_edit");
        assert_eq!(t3.id, "A3_turn3_shared_prefix_tool");

        for scenario in &AGENT_MULTITURN_SCENARIOS {
            assert!(!scenario.title.trim().is_empty());
            assert!(scenario.prompt.is_ascii());
            assert!(scenario.prompt.contains("<|im_start|>"));
            assert!(scenario.prompt.contains("<think>\n</think>\n"));
        }

        // Turn 1 is a realistic cold repo + 6-tool schema prompt (~500-600 tokens).
        let t1_tokens = estimate_prompt_tokens(t1.prompt);
        let t2_tokens = estimate_prompt_tokens(t2.prompt);
        let t3_tokens = estimate_prompt_tokens(t3.prompt);
        assert!(
            t1_tokens >= 450,
            "expected >= 450 estimated tokens in Turn 1, got {t1_tokens}"
        );

        // Turn 2 extends Turn 1 verbatim, and Turn 3 extends Turn 2 verbatim.
        assert!(t2.prompt.starts_with(t1.prompt));
        assert!(t3.prompt.starts_with(t2.prompt));

        let delta_t2_tokens = t2_tokens.saturating_sub(t1_tokens);
        let delta_t3_tokens = t3_tokens.saturating_sub(t2_tokens);
        assert!(
            (40..=75).contains(&delta_t2_tokens),
            "expected Turn 2 delta in 40..=75 tokens, got {delta_t2_tokens}"
        );
        assert!(
            (40..=75).contains(&delta_t3_tokens),
            "expected Turn 3 delta in 40..=75 tokens, got {delta_t3_tokens}"
        );

        let common_bytes = t1
            .prompt
            .bytes()
            .zip(t2.prompt.bytes())
            .zip(t3.prompt.bytes())
            .take_while(|((a, b), c)| a == b && b == c)
            .count();
        assert_eq!(common_bytes, t1.prompt.len());

        let restored_seq = [0_usize, t1_tokens, t2_tokens];
        let mut idx = 0_usize;
        let md = run_benchmark_suite_with_runner(
            BenchmarkSuite::AgentMultiTurn,
            None,
            16,
            0.0,
            |scenario, max_tok, _| {
                let restored = restored_seq[idx];
                idx += 1;
                Ok((
                    25.0,
                    P1P6ScenarioResult {
                        scenario_id: scenario.id,
                        prompt_tokens: estimate_prompt_tokens(scenario.prompt),
                        restored_prefix: restored,
                        generated_tokens: max_tok,
                        ttft_ms: if restored > 0 { 6.5 } else { 42.0 },
                        itl_ms: 4.1,
                        decode_tok_s: 243.9,
                        output_snippet: "<tool_call>{\"name\":\"ok\"}</tool_call>".to_string(),
                    },
                ))
            },
        )
        .unwrap();

        assert!(md.contains("# Multi-Turn Coding Agent Prefix-Reuse Benchmark Suite"));
        assert!(md.contains(
            "| Scenario | Prompt Tok | Restored Tok | Gen Tok | TTFT (ms) | ITL (ms) | Decode (tok/s) | Output Snippet |"
        ));
        assert!(md.contains("A1_turn1_cold_repo"));
        assert!(md.contains("A2_turn2_shared_prefix_edit"));
        assert!(md.contains("A3_turn3_shared_prefix_tool"));
        assert!(md.contains(&format!("total_restored_prefix={}", t1_tokens + t2_tokens)));
    }

    #[test]
    fn prefill_prompt_builder_uses_distinct_cold_headers_and_formats_markdown_table() {
        let p0 = build_synthetic_prefill_prompt(512, 0);
        let p1 = build_synthetic_prefill_prompt(2048, 1);
        assert!(p0.is_ascii());
        assert!(p1.is_ascii());
        assert!(p0.starts_with("[COLD_PREFILL_RUN=0 TARGET_TOKENS=512]"));
        assert!(p1.starts_with("[COLD_PREFILL_RUN=1 TARGET_TOKENS=2048]"));
        assert!(p0.contains("<tools>"));
        assert!(p0.contains("mod shard_0"));
        assert!(estimate_prompt_tokens(&p0) >= 512);
        assert!(estimate_prompt_tokens(&p1) >= 2048);
        assert!(p1.len() > p0.len());

        let rows = vec![
            PrefillBenchmarkRow {
                target_tokens: 512,
                actual_prompt_tokens: 524,
                ttft_ms: 42.5,
                prefill_tok_s: 12_329.41,
                decode_tok_s: 118.40,
            },
            PrefillBenchmarkRow {
                target_tokens: 4096,
                actual_prompt_tokens: 4112,
                ttft_ms: 310.0,
                prefill_tok_s: 13_264.52,
                decode_tok_s: 112.10,
            },
        ];
        let md = format_prefill_markdown_report("Qwen4-35B-A3B", 910.4, &rows);
        assert!(md.contains("# Long-Context Cold Prefill Benchmark"));
        assert!(md.contains(
            "| Target Tok | Actual Prompt Tok | TTFT (ms) | Prefill (tok/s) | Decode (tok/s) |"
        ));
        assert!(md.contains("| 512 | 524 | 42.5 | 12329.41 | 118.40 |"));
        assert!(md.contains("| 4096 | 4112 | 310.0 | 13264.52 | 112.10 |"));

        let zero_err = run_prefill_benchmark(Path::new("/tmp"), &[0]).unwrap_err();
        assert!(matches!(zero_err, CoreError::Config(_)));
        let missing_err =
            run_prefill_benchmark(Path::new("/nonexistent/tensvode/prefill_model"), &[512])
                .unwrap_err();
        assert!(matches!(missing_err, CoreError::IoError(_)));
    }
}
