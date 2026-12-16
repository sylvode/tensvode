//! Interactive multi-turn terminal chat REPL (`tv chat`) with real-time token streaming,
//! stateful KV prefix reuse, and slash commands for `Qwen4`, `Inkling 2`, and generic models.

use std::io::{self, BufRead, Write};
use std::path::Path;
use std::time::Instant;

use tensvode_core_error::{CoreError, CoreResult};
use tensvode_core_types::{IsolationDomainId, RequestId};
use tensvode_decode_core::SamplingParams;
use tensvode_engine_core::TensvodeEngine;
use tensvode_engine_sdk::{
    DenseGgufArch, Gemma4GgufEngine, Inkling2ChatSession, Inkling2GgufEngine, Qwen4ExpGgufEngine,
    Qwen4GenerateOptions, detect_dense_gguf_arch, format_inkling2_turn_prompt,
    is_inkling2_loop_gguf, is_qwen4exp_gguf, load_local_model_engine,
};
use tensvode_runtime_request::{GenerateRequest, LengthOverflowPolicy};

enum ChatBackend {
    Inkling2 {
        engine: Box<Inkling2GgufEngine>,
        session: Inkling2ChatSession,
        effort: String,
    },
    Qwen4 {
        engine: Box<Qwen4ExpGgufEngine>,
        history: Vec<(String, String)>,
        system_prompt: String,
        think_budget: Option<usize>,
    },
    Gemma4 {
        engine: Box<Gemma4GgufEngine>,
        history: Vec<(String, String)>,
        system_prompt: String,
    },
    Generic {
        engine: Box<TensvodeEngine>,
        history: Vec<(String, String)>,
    },
}

#[derive(Default)]
struct LastTurnStats {
    generated_tokens: usize,
    restored_prefix: usize,
    ttft_ms: f64,
    itl_ms: f64,
    decode_tok_s: f64,
    total_ms: f64,
}

impl ChatBackend {
    fn open(
        model_path: &Path,
        effort: &str,
        think_budget: Option<usize>,
    ) -> CoreResult<(Self, &'static str, f64)> {
        let t0 = Instant::now();
        if is_inkling2_loop_gguf(model_path) {
            let engine = Inkling2GgufEngine::open(model_path)?;
            let session = engine.start_chat_session();
            let load_ms = t0.elapsed().as_secs_f64() * 1000.0;
            return Ok((
                Self::Inkling2 {
                    engine: Box::new(engine),
                    session,
                    effort: effort.to_string(),
                },
                "inkling2_loop",
                load_ms,
            ));
        }
        if is_qwen4exp_gguf(model_path) {
            let engine = Qwen4ExpGgufEngine::open(model_path)?;
            let load_ms = t0.elapsed().as_secs_f64() * 1000.0;
            return Ok((
                Self::Qwen4 {
                    engine: Box::new(engine),
                    history: Vec::new(),
                    system_prompt: "You are a concise, accurate systems engineering assistant."
                        .to_string(),
                    think_budget,
                },
                "qwen4exp",
                load_ms,
            ));
        }
        if let Some(arch) = detect_dense_gguf_arch(model_path) {
            let engine = Gemma4GgufEngine::open(model_path)?;
            let load_ms = t0.elapsed().as_secs_f64() * 1000.0;
            return Ok((
                Self::Gemma4 {
                    engine: Box::new(engine),
                    history: Vec::new(),
                    system_prompt: "You are a concise, accurate assistant.".to_string(),
                },
                arch.gguf_arch_str(),
                load_ms,
            ));
        }
        let engine = load_local_model_engine(model_path)?;
        let load_ms = t0.elapsed().as_secs_f64() * 1000.0;
        Ok((
            Self::Generic {
                engine: Box::new(engine),
                history: Vec::new(),
            },
            "generic",
            load_ms,
        ))
    }

    fn clear(&mut self) {
        match self {
            Self::Inkling2 {
                engine, session, ..
            } => {
                *session = engine.start_chat_session();
            }
            Self::Qwen4 { history, .. }
            | Self::Gemma4 { history, .. }
            | Self::Generic { history, .. } => {
                history.clear();
            }
        }
    }

    fn set_effort_or_budget(&mut self, val: &str) -> String {
        match self {
            Self::Inkling2 {
                engine,
                session,
                effort,
            } => {
                *effort = val.trim().to_string();
                *session = engine.start_chat_session();
                format!("reasoning effort set to `{effort}` (conversation reset)")
            }
            Self::Qwen4 { think_budget, .. } => match val.trim().parse::<usize>() {
                Ok(0) => {
                    *think_budget = None;
                    "thinking budget disabled (unlimited)".to_string()
                }
                Ok(n) => {
                    *think_budget = Some(n);
                    format!("thinking budget set to {n} tokens")
                }
                Err(_) => "expected integer token budget (or 0 to disable)".to_string(),
            },
            Self::Gemma4 { .. } | Self::Generic { .. } => {
                "effort/thinking budget not applicable to this model".to_string()
            }
        }
    }

    fn run_turn<W: Write>(
        &mut self,
        user_text: &str,
        max_tokens: usize,
        out: &mut W,
    ) -> CoreResult<LastTurnStats> {
        match self {
            Self::Inkling2 {
                engine,
                session,
                effort,
            } => {
                let include_header = !session.system_initialized;
                let chunk = format_inkling2_turn_prompt(user_text, effort, include_header);
                session.system_initialized = true;
                let mut cb = |delta: &str| {
                    let _ = out.write_all(delta.as_bytes());
                    let _ = out.flush();
                };
                let report =
                    engine.generate_in_session(session, &chunk, max_tokens, &[], &mut cb)?;
                Ok(LastTurnStats {
                    generated_tokens: report.generated_token_count,
                    restored_prefix: report.restored_prefix,
                    ttft_ms: report.ttft_ms,
                    itl_ms: report.itl_ms,
                    decode_tok_s: report.decode_tok_s,
                    total_ms: report.total_ms,
                })
            }
            Self::Qwen4 {
                engine,
                history,
                system_prompt,
                think_budget,
            } => {
                let mut prompt = format!("<|im_start|>system\n{system_prompt}<|im_end|>\n");
                for (u, a) in history.iter() {
                    prompt.push_str("<|im_start|>user\n");
                    prompt.push_str(u);
                    prompt.push_str("<|im_end|>\n<|im_start|>assistant\n");
                    prompt.push_str(a);
                    prompt.push_str("<|im_end|>\n");
                }
                prompt.push_str("<|im_start|>user\n");
                prompt.push_str(user_text);
                prompt.push_str("<|im_end|>\n<|im_start|>assistant\n");

                let opts = Qwen4GenerateOptions {
                    max_tokens,
                    think_budget_tokens: *think_budget,
                    ..Qwen4GenerateOptions::default()
                };
                let mut cb = |delta: &str| -> CoreResult<()> {
                    let _ = out.write_all(delta.as_bytes());
                    let _ = out.flush();
                    Ok(())
                };
                let report = engine.generate_with_callback(&prompt, &opts, &mut cb)?;
                history.push((user_text.to_string(), report.text));
                Ok(LastTurnStats {
                    generated_tokens: report.generated_token_count,
                    restored_prefix: report.restored_prefix,
                    ttft_ms: report.ttft_ms,
                    itl_ms: report.itl_ms,
                    decode_tok_s: report.decode_tok_s,
                    total_ms: report.total_ms,
                })
            }
            Self::Gemma4 {
                engine,
                history,
                system_prompt,
            } => {
                let (prompt, shared_prefix, stop_seq) = match engine.arch() {
                    DenseGgufArch::Gemma4 => {
                        let sys_pfx = format!("<|turn>system\n{system_prompt}<turn|>\n");
                        let mut p = sys_pfx.clone();
                        for (u, a) in history.iter() {
                            p.push_str("<|turn>user\n");
                            p.push_str(u);
                            p.push_str("<turn|>\n<|turn>model\n");
                            p.push_str(a);
                            p.push_str("<turn|>\n");
                        }
                        p.push_str("<|turn>user\n");
                        p.push_str(user_text);
                        p.push_str("<turn|>\n<|turn>model\n");
                        (p, sys_pfx, "<turn|>".to_string())
                    }
                    DenseGgufArch::Gemma3 => {
                        let sys_pfx = format!("<start_of_turn>user\n{system_prompt}\n\n");
                        let mut p = String::new();
                        let mut sys_used = false;
                        for (u, a) in history.iter() {
                            if !sys_used {
                                p.push_str(&sys_pfx);
                                sys_used = true;
                            } else {
                                p.push_str("<start_of_turn>user\n");
                            }
                            p.push_str(u);
                            p.push_str("<end_of_turn>\n<start_of_turn>model\n");
                            p.push_str(a);
                            p.push_str("<end_of_turn>\n");
                        }
                        if !sys_used {
                            p.push_str(&sys_pfx);
                        } else {
                            p.push_str("<start_of_turn>user\n");
                        }
                        p.push_str(user_text);
                        p.push_str("<end_of_turn>\n<start_of_turn>model\n");
                        (p, sys_pfx, "<end_of_turn>".to_string())
                    }
                    DenseGgufArch::HunyuanDense if engine.uses_hunyuan_extra_template() => {
                        let sys_pfx = format!("<|startoftext|>{system_prompt}<|extra_4|>");
                        let mut p = sys_pfx.clone();
                        for (idx, (u, a)) in history.iter().enumerate() {
                            if idx > 0 {
                                p.push_str("<|startoftext|>");
                            }
                            p.push_str(u);
                            p.push_str("<|extra_0|>");
                            p.push_str(a);
                            p.push_str("<|eos|>");
                        }
                        if !history.is_empty() {
                            p.push_str("<|startoftext|>");
                        }
                        p.push_str(user_text);
                        p.push_str("<|extra_0|>");
                        (p, sys_pfx, "<|eos|>".to_string())
                    }
                    DenseGgufArch::HunyuanDense => {
                        let bos = "<\u{FF5C}hy_begin\u{2581}of\u{2581}sentence\u{FF5C}>";
                        let sys_end = "<\u{FF5C}hy_place\u{2581}holder\u{2581}no\u{2581}3\u{FF5C}>";
                        let usr = "<\u{FF5C}hy_User\u{FF5C}>";
                        let asst = "<\u{FF5C}hy_Assistant\u{FF5C}>";
                        let eos = "<\u{FF5C}hy_place\u{2581}holder\u{2581}no\u{2581}2\u{FF5C}>";
                        let sys_pfx = format!("{bos}{system_prompt}{sys_end}");
                        let mut p = sys_pfx.clone();
                        for (u, a) in history.iter() {
                            p.push_str(usr);
                            p.push_str(u);
                            p.push_str(asst);
                            p.push_str(a);
                            p.push_str(eos);
                        }
                        p.push_str(usr);
                        p.push_str(user_text);
                        p.push_str(asst);
                        (p, sys_pfx, eos.to_string())
                    }
                    DenseGgufArch::Qwen3 => {
                        let sys_pfx = format!("<|im_start|>system\n{system_prompt}<|im_end|>\n");
                        let mut p = sys_pfx.clone();
                        for (u, a) in history.iter() {
                            p.push_str("<|im_start|>user\n");
                            p.push_str(u);
                            p.push_str("<|im_end|>\n<|im_start|>assistant\n");
                            p.push_str(a);
                            p.push_str("<|im_end|>\n");
                        }
                        p.push_str("<|im_start|>user\n");
                        p.push_str(user_text);
                        p.push_str("<|im_end|>\n<|im_start|>assistant\n<think>\n\n</think>\n\n");
                        (p, sys_pfx, "<|im_end|>".to_string())
                    }
                };
                let opts = Qwen4GenerateOptions {
                    max_tokens,
                    shared_prefix_hint: Some(shared_prefix),
                    stop_sequences: vec![stop_seq],
                    ..Qwen4GenerateOptions::default()
                };
                let mut cb = |delta: &str| -> CoreResult<()> {
                    let _ = out.write_all(delta.as_bytes());
                    let _ = out.flush();
                    Ok(())
                };
                let report = engine.generate_with_callback(&prompt, &opts, None, &mut cb)?;
                history.push((user_text.to_string(), report.text));
                Ok(LastTurnStats {
                    generated_tokens: report.generated_token_count,
                    restored_prefix: report.restored_prefix,
                    ttft_ms: report.ttft_ms,
                    itl_ms: report.itl_ms,
                    decode_tok_s: report.decode_tok_s,
                    total_ms: report.total_ms,
                })
            }
            Self::Generic { engine, history } => {
                let mut prompt = String::new();
                for (u, a) in history.iter() {
                    prompt.push_str("User: ");
                    prompt.push_str(u);
                    prompt.push_str("\nAssistant: ");
                    prompt.push_str(a);
                    prompt.push('\n');
                }
                prompt.push_str("User: ");
                prompt.push_str(user_text);
                prompt.push_str("\nAssistant: ");

                let t0 = Instant::now();
                let req = GenerateRequest {
                    request_id: RequestId(history.len() as u64 + 1),
                    domain: IsolationDomainId::authorized_public(),
                    prompt: prompt.into_bytes(),
                    max_new_tokens: max_tokens,
                    sampling: SamplingParams {
                        temperature: 0.0,
                        ..SamplingParams::default()
                    },
                    draft_k: 0,
                    overflow_policy: LengthOverflowPolicy::RejectOverflow,
                    stop_strings: vec!["\nUser:".to_string()],
                    priority: 0,
                };
                let resp = engine.generate(&req)?;
                let _ = out.write_all(resp.text.as_bytes());
                let _ = out.flush();
                let total_ms = t0.elapsed().as_secs_f64() * 1000.0;
                let n = resp.generated_token_count;
                let tok_s = if total_ms > 0.0 {
                    (n as f64) / (total_ms / 1000.0)
                } else {
                    0.0
                };
                history.push((user_text.to_string(), resp.text));
                Ok(LastTurnStats {
                    generated_tokens: n,
                    restored_prefix: 0,
                    ttft_ms: total_ms,
                    itl_ms: if n > 0 { total_ms / (n as f64) } else { 0.0 },
                    decode_tok_s: tok_s,
                    total_ms,
                })
            }
        }
    }
}

/// Runs an interactive or piped multi-turn terminal chat session (`tv chat`).
pub fn run_cli_chat(
    model_path: &Path,
    max_tokens: usize,
    effort: Option<&str>,
    think_budget: Option<usize>,
) -> CoreResult<String> {
    let eff = effort.unwrap_or("none");
    let (mut backend, arch_name, load_ms) = ChatBackend::open(model_path, eff, think_budget)?;
    let stdin = io::stdin();
    let stdout = io::stdout();
    let mut reader = stdin.lock();
    let mut writer = stdout.lock();
    run_chat_loop(
        &mut backend,
        arch_name,
        model_path,
        load_ms,
        max_tokens.max(1),
        &mut reader,
        &mut writer,
    )
}

fn run_chat_loop<R: BufRead, W: Write>(
    backend: &mut ChatBackend,
    arch_name: &str,
    model_path: &Path,
    load_ms: f64,
    initial_max_tokens: usize,
    reader: &mut R,
    writer: &mut W,
) -> CoreResult<String> {
    let mut max_tokens = initial_max_tokens;
    let mut turns_completed = 0_usize;
    let mut last_stats = LastTurnStats::default();

    let _ = writeln!(
        writer,
        "Tensvode Chat | model={} | arch={arch_name} | loaded in {load_ms:.1} ms",
        model_path.display()
    );
    let _ = writeln!(
        writer,
        "Commands: /help  /clear  /stats  /max <N>  /effort <none|low|medium|high>  /think <N>  /exit"
    );
    let _ = writer.flush();

    let mut line = String::new();
    loop {
        line.clear();
        let _ = write!(writer, "\n> ");
        let _ = writer.flush();
        let read_n = reader
            .read_line(&mut line)
            .map_err(|e| CoreError::IoError(e.to_string()))?;
        if read_n == 0 {
            break;
        }
        let input = line.trim();
        if input.is_empty() {
            continue;
        }
        if input == "/exit" || input == "/quit" {
            break;
        }
        if input == "/help" {
            let _ = writeln!(
                writer,
                "Commands:\n  /clear             Reset conversation KV cache\n  /stats             Show last turn TTFT, ITL, decode tok/s, and cached prefix\n  /max <N>           Set max tokens per turn (current: {max_tokens})\n  /effort <level>    Set Inkling2 reasoning effort (none|minimal|low|medium|high)\n  /think <N>         Set Qwen4 thinking token budget (0 to disable)\n  /exit              Quit chat session"
            );
            continue;
        }
        if input == "/clear" {
            backend.clear();
            let _ = writeln!(writer, "[chat] conversation cleared.");
            continue;
        }
        if input == "/stats" {
            let _ = writeln!(
                writer,
                "[stats] turns={turns_completed} last_gen={} restored_prefix={} ttft_ms={:.1} itl_ms={:.1} decode_tok_s={:.2} total_ms={:.1}",
                last_stats.generated_tokens,
                last_stats.restored_prefix,
                last_stats.ttft_ms,
                last_stats.itl_ms,
                last_stats.decode_tok_s,
                last_stats.total_ms
            );
            continue;
        }
        if let Some(rest) = input.strip_prefix("/max ") {
            match rest.trim().parse::<usize>() {
                Ok(n) if n > 0 => {
                    max_tokens = n;
                    let _ = writeln!(writer, "[chat] max_tokens={max_tokens}");
                }
                _ => {
                    let _ = writeln!(
                        writer,
                        "[chat] invalid max tokens (expected positive integer)"
                    );
                }
            }
            continue;
        }
        if let Some(rest) = input
            .strip_prefix("/effort ")
            .or_else(|| input.strip_prefix("/think "))
        {
            let msg = backend.set_effort_or_budget(rest);
            let _ = writeln!(writer, "[chat] {msg}");
            continue;
        }

        let stats = backend.run_turn(input, max_tokens, writer)?;
        turns_completed += 1;
        let _ = writeln!(
            writer,
            "\n[turn {turns_completed} | gen={} tok | cached={} tok | ttft={:.1} ms | {:.2} tok/s]",
            stats.generated_tokens, stats.restored_prefix, stats.ttft_ms, stats.decode_tok_s
        );
        let _ = writer.flush();
        last_stats = stats;
    }

    Ok(format!(
        "chat_session_closed=true arch={arch_name} turns={turns_completed} last_decode_tok_s={:.2}",
        last_stats.decode_tok_s
    ))
}

#[cfg(test)]
#[allow(clippy::unwrap_used)]
mod tests {
    use super::*;
    use std::io::Cursor;
    use tensvode_engine_sdk::create_tier0_engine;

    #[test]
    fn chat_repl_handles_commands_and_multiturn_piped_input() {
        let mut backend = ChatBackend::Generic {
            engine: Box::new(create_tier0_engine()),
            history: Vec::new(),
        };
        let input = "/help\n/max 4\nhello world\n/stats\n/clear\n/exit\n";
        let mut reader = Cursor::new(input.as_bytes());
        let mut output = Vec::new();

        let summary = run_chat_loop(
            &mut backend,
            "generic",
            Path::new("tier0"),
            1.2,
            8,
            &mut reader,
            &mut output,
        )
        .unwrap();
        let text = String::from_utf8(output).unwrap();
        assert!(text.contains("Tensvode Chat"));
        assert!(text.contains("max_tokens=4"));
        assert!(text.contains("[turn 1 |"));
        assert!(text.contains("[stats] turns=1"));
        assert!(text.contains("conversation cleared"));
        assert!(summary.contains("turns=1"));
    }
}
