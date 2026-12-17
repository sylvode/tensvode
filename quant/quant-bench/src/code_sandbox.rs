//! Deterministic code compilation & execution sandbox gate (`Q79`, `DS10`).
//!
//! Supports:
//! - [`CodeExecCheckKind::StructuralRustCheck`]: balanced delimiter & signature structural check.
//! - [`CodeExecCheckKind::DeterministicExprEval`]: pure-Rust integer expression evaluator over test vectors.
//! - [`CodeExecCheckKind::RustcUnitTest`]: isolated temporary-directory `rustc --test` compile-and-run
//!   sandbox with guaranteed RAII cleanup (zero temp-file leakage).

use serde::{Deserialize, Serialize};
use std::collections::BTreeMap;
use std::fs;
use std::io::Read;
use std::path::{Path, PathBuf};
use std::process::{Command, Stdio};
use std::sync::atomic::{AtomicU64, Ordering};
use std::time::{Duration, Instant};
use tensvode_quant_core::{CancelToken, CoreError, CoreResult, QuantErrorCode};
use tensvode_quant_ir::{validate_no_host_path, validate_non_empty_id};

static SANDBOX_COUNTER: AtomicU64 = AtomicU64::new(0);
const SANDBOX_COMPILE_TIMEOUT: Duration = Duration::from_secs(15);
const SANDBOX_EXEC_TIMEOUT: Duration = Duration::from_secs(5);
const MAX_CAPTURED_OUTPUT_BYTES: usize = 64 * 1024;

/// Verifiable check strategy executed by the code compilation/execution sandbox gate (`Q79`, `DS10`).
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub enum CodeExecCheckKind {
    /// Pure-Rust deterministic syntactic balance + required signatures + forbidden crash fragments.
    StructuralRustCheck {
        required_signatures: Vec<String>,
        forbidden_fragments: Vec<String>,
    },
    /// Pure-Rust deterministic integer expression parser & evaluator over test vectors.
    DeterministicExprEval {
        test_vectors: Vec<(Vec<(String, i64)>, i64)>,
    },
    /// Isolated temporary-directory `rustc --test` compile-and-run sandbox with guaranteed cleanup.
    RustcUnitTest { test_harness: String },
}

/// Single code generation verification task (`Q79`, `DS10`).
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct CodeExecTask {
    pub task_id: String,
    pub generated_code: String,
    pub check: CodeExecCheckKind,
}

/// Outcome for one [`CodeExecTask`].
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct CodeExecOutcome {
    pub task_id: String,
    pub passed: bool,
    pub detail: String,
}

/// Aggregate result of [`evaluate_code_exec_tasks`].
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct CodeExecSummary {
    pub total_tasks: usize,
    pub passed_tasks: usize,
    pub pass_rate: f64,
    pub outcomes: Vec<CodeExecOutcome>,
}

/// Executes all [`CodeExecTask`] items deterministically and returns pass-rate telemetry (`Q79`).
pub fn evaluate_code_exec_tasks(
    tasks: &[CodeExecTask],
    cancel: &CancelToken,
) -> CoreResult<CodeExecSummary> {
    cancel.check("evaluate_code_exec_tasks")?;
    if tasks.is_empty() {
        return Err(CoreError::quant(
            QuantErrorCode::ClosureIncomplete,
            "evaluate_code_exec_tasks",
            "code_exec_tasks must be non-empty; Top-1 alone cannot substitute for code execution checks",
        ));
    }
    let mut outcomes = Vec::with_capacity(tasks.len());
    let mut passed_tasks = 0_usize;

    for task in tasks {
        cancel.check("evaluate_code_exec_tasks")?;
        validate_non_empty_id("CodeExecTask.task_id", &task.task_id)?;
        validate_no_host_path("CodeExecTask.task_id", &task.task_id)?;

        let (passed, detail) = match &task.check {
            CodeExecCheckKind::StructuralRustCheck {
                required_signatures,
                forbidden_fragments,
            } => run_structural_rust_check(
                &task.generated_code,
                required_signatures,
                forbidden_fragments,
            ),
            CodeExecCheckKind::DeterministicExprEval { test_vectors } => {
                run_deterministic_expr_eval(&task.generated_code, test_vectors)
            }
            CodeExecCheckKind::RustcUnitTest { test_harness } => run_rustc_unit_test_sandbox(
                &task.task_id,
                &task.generated_code,
                test_harness,
                cancel,
            )?,
        };
        if passed {
            passed_tasks += 1;
        }
        outcomes.push(CodeExecOutcome {
            task_id: task.task_id.clone(),
            passed,
            detail,
        });
    }

    let pass_rate = (passed_tasks as f64) / (tasks.len() as f64);
    Ok(CodeExecSummary {
        total_tasks: tasks.len(),
        passed_tasks,
        pass_rate,
        outcomes,
    })
}

fn run_structural_rust_check(
    code: &str,
    required_signatures: &[String],
    forbidden_fragments: &[String],
) -> (bool, String) {
    if code.trim().is_empty() {
        return (false, "generated code is empty".to_string());
    }
    for bad in forbidden_fragments {
        if code.contains(bad.as_str()) {
            return (false, format!("contains forbidden fragment `{bad}`"));
        }
    }
    for req in required_signatures {
        if !code.contains(req.as_str()) {
            return (false, format!("missing required signature `{req}`"));
        }
    }
    let bytes = code.as_bytes();
    let len = bytes.len();
    let mut i = 0_usize;
    let mut stack: Vec<char> = Vec::new();
    let mut block_comment_depth: usize = 0;

    while i < len {
        let b = bytes[i];
        if block_comment_depth > 0 {
            if b == b'/' && i + 1 < len && bytes[i + 1] == b'*' {
                block_comment_depth += 1;
                i += 2;
            } else if b == b'*' && i + 1 < len && bytes[i + 1] == b'/' {
                block_comment_depth -= 1;
                i += 2;
            } else {
                i += 1;
            }
            continue;
        }
        // Line comment `// ...`
        if b == b'/' && i + 1 < len && bytes[i + 1] == b'/' {
            i += 2;
            while i < len && bytes[i] != b'\n' {
                i += 1;
            }
            continue;
        }
        // Nested block comment `/* ... */`
        if b == b'/' && i + 1 < len && bytes[i + 1] == b'*' {
            block_comment_depth = 1;
            i += 2;
            continue;
        }
        // Raw string literals `r"..."`, `r#"..."#`, `br#"..."#`, `cr#"..."#`
        if (b == b'r' || ((b == b'b' || b == b'c') && i + 1 < len && bytes[i + 1] == b'r'))
            && (i == 0 || !(bytes[i - 1].is_ascii_alphanumeric() || bytes[i - 1] == b'_'))
        {
            let r_pos = if b == b'r' { i } else { i + 1 };
            let mut j = r_pos + 1;
            let mut hashes = 0_usize;
            while j < len && bytes[j] == b'#' {
                hashes += 1;
                j += 1;
            }
            if j < len && bytes[j] == b'"' {
                j += 1;
                let mut closed = false;
                while j < len {
                    if bytes[j] == b'"' {
                        let mut k = 0_usize;
                        while k < hashes && j + 1 + k < len && bytes[j + 1 + k] == b'#' {
                            k += 1;
                        }
                        if k == hashes {
                            i = j + 1 + hashes;
                            closed = true;
                            break;
                        }
                    }
                    j += 1;
                }
                if !closed {
                    return (false, "unterminated raw string literal".to_string());
                }
                continue;
            }
        }
        // Normal string literal `"..."`
        if b == b'"' {
            i += 1;
            let mut closed = false;
            while i < len {
                if bytes[i] == b'\\' {
                    i = (i + 2).min(len);
                    continue;
                }
                if bytes[i] == b'"' {
                    i += 1;
                    closed = true;
                    break;
                }
                i += 1;
            }
            if !closed {
                return (false, "unterminated string literal".to_string());
            }
            continue;
        }
        // Char or byte-char literal `'a'`, `'\''`, `'('`, `'\u{...}'` vs lifetime `'a`
        if b == b'\'' {
            if i + 1 < len && bytes[i + 1] == b'\\' {
                let mut j = i + 2;
                let mut closed = false;
                while j < len && j <= i + 16 {
                    if bytes[j] == b'\'' {
                        i = j + 1;
                        closed = true;
                        break;
                    }
                    if bytes[j] == b'\n' {
                        break;
                    }
                    j += 1;
                }
                if closed {
                    continue;
                }
            } else if i + 1 < len {
                if let Some(ch) = code[i + 1..].chars().next() {
                    let end = i + 1 + ch.len_utf8();
                    if end < len && bytes[end] == b'\'' {
                        i = end + 1;
                        continue;
                    }
                }
            }
        }
        match b {
            b'(' | b'{' | b'[' => stack.push(b as char),
            b')' | b'}' | b']' => {
                let expected = match b {
                    b')' => '(',
                    b'}' => '{',
                    _ => '[',
                };
                if stack.pop() != Some(expected) {
                    return (
                        false,
                        format!("unbalanced closing delimiter `{}`", b as char),
                    );
                }
            }
            _ => {}
        }
        i += 1;
    }
    if block_comment_depth > 0 {
        return (false, "unterminated block comment".to_string());
    }
    if !stack.is_empty() {
        return (false, format!("unclosed delimiters remaining: {stack:?}"));
    }
    (true, "structural check passed".to_string())
}

fn run_deterministic_expr_eval(
    code: &str,
    test_vectors: &[(Vec<(String, i64)>, i64)],
) -> (bool, String) {
    if test_vectors.is_empty() {
        return (false, "no test vectors provided".to_string());
    }
    let expr_src = code.trim();
    if expr_src.is_empty() {
        return (false, "empty expression".to_string());
    }
    for (idx, (bindings, expected)) in test_vectors.iter().enumerate() {
        let env: BTreeMap<&str, i64> = bindings.iter().map(|(k, v)| (k.as_str(), *v)).collect();
        let mut parser = ExprParser::new(expr_src, &env);
        match parser.parse_all() {
            Ok(actual) if actual == *expected => {}
            Ok(actual) => {
                return (
                    false,
                    format!("vector {idx} mismatch: actual={actual} != expected={expected}"),
                );
            }
            Err(msg) => {
                return (false, format!("vector {idx} parse/eval error: {msg}"));
            }
        }
    }
    (true, format!("all {} vectors passed", test_vectors.len()))
}

struct TempSandboxDir {
    path: PathBuf,
}

impl Drop for TempSandboxDir {
    fn drop(&mut self) {
        let _ = fs::remove_dir_all(&self.path);
    }
}

enum BoundedExecOutcome {
    Exited {
        success: bool,
        stdout: Vec<u8>,
        stderr: Vec<u8>,
    },
    TimedOut,
    Cancelled,
    SpawnError(String),
}

fn read_pipe_bounded<R: Read + Send + 'static>(mut pipe: R) -> std::thread::JoinHandle<Vec<u8>> {
    std::thread::spawn(move || {
        let mut buf = Vec::new();
        let mut limited = (&mut pipe).take(MAX_CAPTURED_OUTPUT_BYTES as u64);
        let _ = limited.read_to_end(&mut buf);
        // Drain any remaining bytes so the child never blocks on a full pipe.
        let mut sink = [0_u8; 4096];
        while let Ok(n) = pipe.read(&mut sink) {
            if n == 0 {
                break;
            }
        }
        buf
    })
}

fn run_command_bounded(
    mut cmd: Command,
    timeout: Duration,
    cancel: &CancelToken,
) -> BoundedExecOutcome {
    cmd.stdin(Stdio::null())
        .stdout(Stdio::piped())
        .stderr(Stdio::piped());
    let mut child = match cmd.spawn() {
        Ok(c) => c,
        Err(err) => return BoundedExecOutcome::SpawnError(err.to_string()),
    };
    let out_handle = child.stdout.take().map(read_pipe_bounded);
    let err_handle = child.stderr.take().map(read_pipe_bounded);
    let start = Instant::now();
    loop {
        if cancel.is_cancelled() {
            let _ = child.kill();
            let _ = child.wait();
            if let Some(h) = out_handle {
                let _ = h.join();
            }
            if let Some(h) = err_handle {
                let _ = h.join();
            }
            return BoundedExecOutcome::Cancelled;
        }
        match child.try_wait() {
            Ok(Some(status)) => {
                let stdout = out_handle.and_then(|h| h.join().ok()).unwrap_or_default();
                let stderr = err_handle.and_then(|h| h.join().ok()).unwrap_or_default();
                return BoundedExecOutcome::Exited {
                    success: status.success(),
                    stdout,
                    stderr,
                };
            }
            Ok(None) => {
                if start.elapsed() >= timeout {
                    let _ = child.kill();
                    let _ = child.wait();
                    if let Some(h) = out_handle {
                        let _ = h.join();
                    }
                    if let Some(h) = err_handle {
                        let _ = h.join();
                    }
                    return BoundedExecOutcome::TimedOut;
                }
                std::thread::sleep(Duration::from_millis(10));
            }
            Err(err) => {
                let _ = child.kill();
                let _ = child.wait();
                return BoundedExecOutcome::SpawnError(err.to_string());
            }
        }
    }
}

fn build_confined_exec_command(bin_path: &Path, work_dir: &Path) -> Command {
    #[cfg(target_os = "macos")]
    {
        let seatbelt = Path::new("/usr/bin/sandbox-exec");
        if seatbelt.is_file() {
            let canonical_dir =
                fs::canonicalize(work_dir).unwrap_or_else(|_| work_dir.to_path_buf());
            let dir_escaped = canonical_dir
                .to_string_lossy()
                .replace('\\', "\\\\")
                .replace('"', "\\\"");
            let raw_escaped = work_dir
                .to_string_lossy()
                .replace('\\', "\\\\")
                .replace('"', "\\\"");
            // Deny all network, deny all host writes (except /dev/null), and block reading /Users
            // outside the isolated per-task temp directory.
            let profile = format!(
                "(version 1)(allow default)(deny network*)(deny file-write*)(allow file-write* (literal \"/dev/null\"))(deny file-read* (subpath \"/Users\"))(allow file-read* (subpath \"{dir_escaped}\"))(allow file-read* (subpath \"{raw_escaped}\"))"
            );
            let mut cmd = Command::new(seatbelt);
            cmd.arg("-p")
                .arg(profile)
                .arg(bin_path)
                .env_clear()
                .env("TMPDIR", work_dir)
                .env("RUST_TEST_THREADS", "1")
                .current_dir(work_dir);
            return cmd;
        }
    }
    let mut cmd = Command::new(bin_path);
    cmd.env_clear()
        .env("TMPDIR", work_dir)
        .env("RUST_TEST_THREADS", "1")
        .current_dir(work_dir);
    cmd
}

fn run_rustc_unit_test_sandbox(
    task_id: &str,
    generated_code: &str,
    test_harness: &str,
    cancel: &CancelToken,
) -> CoreResult<(bool, String)> {
    cancel.check("run_rustc_unit_test_sandbox")?;
    let seq = SANDBOX_COUNTER.fetch_add(1, Ordering::Relaxed);
    let sanitized_id: String = task_id
        .chars()
        .map(|c| if c.is_ascii_alphanumeric() { c } else { '_' })
        .collect();
    let dir_path = std::env::temp_dir().join(format!(
        "tv_q79_sandbox_{}_{}_{}",
        std::process::id(),
        seq,
        sanitized_id
    ));
    if let Err(err) = fs::create_dir_all(&dir_path) {
        return Ok((false, format!("sandbox mkdir failed: {err}")));
    }
    let _guard = TempSandboxDir {
        path: dir_path.clone(),
    };
    let src_path = dir_path.join("candidate.rs");
    let bin_path = dir_path.join("candidate_test_bin");
    let combined = format!("{generated_code}\n\n{test_harness}\n");
    if let Err(err) = fs::write(&src_path, combined.as_bytes()) {
        return Ok((false, format!("sandbox write failed: {err}")));
    }
    let mut compile_cmd = Command::new("rustc");
    compile_cmd
        .env_clear()
        .env("TMPDIR", &dir_path)
        .current_dir(&dir_path)
        .arg("--edition=2021")
        .arg("--test")
        .arg(&src_path)
        .arg("-o")
        .arg(&bin_path);
    for passthrough in [
        "PATH",
        "HOME",
        "RUSTUP_HOME",
        "RUSTUP_TOOLCHAIN",
        "CARGO_HOME",
    ] {
        if let Ok(val) = std::env::var(passthrough) {
            compile_cmd.env(passthrough, val);
        }
    }
    match run_command_bounded(compile_cmd, SANDBOX_COMPILE_TIMEOUT, cancel) {
        BoundedExecOutcome::Exited { success: true, .. } => {}
        BoundedExecOutcome::Exited { stderr, .. } => {
            let s = String::from_utf8_lossy(&stderr);
            let snippet: String = s.chars().take(240).collect();
            return Ok((false, format!("rustc compile failed: {snippet}")));
        }
        BoundedExecOutcome::TimedOut => {
            return Ok((false, "rustc compile timed out".to_string()));
        }
        BoundedExecOutcome::Cancelled => {
            return Err(CoreError::Cancelled(
                "run_rustc_unit_test_sandbox compile cancelled",
            ));
        }
        BoundedExecOutcome::SpawnError(err) => {
            return Ok((false, format!("failed to invoke rustc: {err}")));
        }
    }
    let run_cmd = build_confined_exec_command(&bin_path, &dir_path);
    match run_command_bounded(run_cmd, SANDBOX_EXEC_TIMEOUT, cancel) {
        BoundedExecOutcome::Exited { success: true, .. } => {
            Ok((true, "rustc unit tests passed".to_string()))
        }
        BoundedExecOutcome::Exited { stdout, .. } => {
            let s = String::from_utf8_lossy(&stdout);
            let snippet: String = s.chars().take(240).collect();
            Ok((false, format!("unit test execution failed: {snippet}")))
        }
        BoundedExecOutcome::TimedOut => Ok((
            false,
            format!(
                "sandbox execution timed out after {}s",
                SANDBOX_EXEC_TIMEOUT.as_secs()
            ),
        )),
        BoundedExecOutcome::Cancelled => Err(CoreError::Cancelled(
            "run_rustc_unit_test_sandbox execution cancelled",
        )),
        BoundedExecOutcome::SpawnError(err) => {
            Ok((false, format!("failed to execute sandbox binary: {err}")))
        }
    }
}

struct ExprParser<'a> {
    bytes: &'a [u8],
    pos: usize,
    env: &'a BTreeMap<&'a str, i64>,
}

impl<'a> ExprParser<'a> {
    fn new(src: &'a str, env: &'a BTreeMap<&'a str, i64>) -> Self {
        Self {
            bytes: src.as_bytes(),
            pos: 0,
            env,
        }
    }

    fn skip_ws(&mut self) {
        while self.pos < self.bytes.len() && self.bytes[self.pos].is_ascii_whitespace() {
            self.pos += 1;
        }
    }

    fn parse_all(&mut self) -> Result<i64, String> {
        let val = self.parse_add_sub()?;
        self.skip_ws();
        if self.pos != self.bytes.len() {
            return Err(format!("unexpected trailing token at byte {}", self.pos));
        }
        Ok(val)
    }

    fn parse_add_sub(&mut self) -> Result<i64, String> {
        let mut acc = self.parse_mul_div()?;
        loop {
            self.skip_ws();
            let op = match self.bytes.get(self.pos) {
                Some(&b'+') => b'+',
                Some(&b'-') => b'-',
                _ => break,
            };
            self.pos += 1;
            let rhs = self.parse_mul_div()?;
            acc = if op == b'+' {
                acc.checked_add(rhs).ok_or_else(|| "overflow".to_string())?
            } else {
                acc.checked_sub(rhs).ok_or_else(|| "overflow".to_string())?
            };
        }
        Ok(acc)
    }

    fn parse_mul_div(&mut self) -> Result<i64, String> {
        let mut acc = self.parse_unary()?;
        loop {
            self.skip_ws();
            let op = match self.bytes.get(self.pos) {
                Some(&b'*') => b'*',
                Some(&b'/') => b'/',
                Some(&b'%') => b'%',
                _ => break,
            };
            self.pos += 1;
            let rhs = self.parse_unary()?;
            acc = match op {
                b'*' => acc.checked_mul(rhs).ok_or_else(|| "overflow".to_string())?,
                b'/' => {
                    if rhs == 0 {
                        return Err("division by zero".to_string());
                    }
                    acc.checked_div(rhs).ok_or_else(|| "overflow".to_string())?
                }
                _ => {
                    if rhs == 0 {
                        return Err("modulo by zero".to_string());
                    }
                    acc.checked_rem(rhs).ok_or_else(|| "overflow".to_string())?
                }
            };
        }
        Ok(acc)
    }

    fn parse_unary(&mut self) -> Result<i64, String> {
        self.skip_ws();
        if self.bytes.get(self.pos) == Some(&b'-') {
            self.pos += 1;
            let v = self.parse_unary()?;
            return v.checked_neg().ok_or_else(|| "overflow".to_string());
        }
        if self.bytes.get(self.pos) == Some(&b'+') {
            self.pos += 1;
            return self.parse_unary();
        }
        self.parse_atom()
    }

    fn parse_atom(&mut self) -> Result<i64, String> {
        self.skip_ws();
        let Some(&b) = self.bytes.get(self.pos) else {
            return Err("unexpected end of expression".to_string());
        };
        if b == b'(' {
            self.pos += 1;
            let val = self.parse_add_sub()?;
            self.skip_ws();
            if self.bytes.get(self.pos) != Some(&b')') {
                return Err("missing closing ')'".to_string());
            }
            self.pos += 1;
            return Ok(val);
        }
        if b.is_ascii_digit() {
            let start = self.pos;
            while self.pos < self.bytes.len() && self.bytes[self.pos].is_ascii_digit() {
                self.pos += 1;
            }
            let s = std::str::from_utf8(&self.bytes[start..self.pos])
                .map_err(|_| "invalid utf8".to_string())?;
            return s.parse::<i64>().map_err(|_| "integer overflow".to_string());
        }
        if b.is_ascii_alphabetic() || b == b'_' {
            let start = self.pos;
            while self.pos < self.bytes.len()
                && (self.bytes[self.pos].is_ascii_alphanumeric() || self.bytes[self.pos] == b'_')
            {
                self.pos += 1;
            }
            let ident = std::str::from_utf8(&self.bytes[start..self.pos])
                .map_err(|_| "invalid utf8".to_string())?;
            return self
                .env
                .get(ident)
                .copied()
                .ok_or_else(|| format!("unknown variable `{ident}`"));
        }
        Err(format!("unexpected byte 0x{b:02x} at pos {}", self.pos))
    }
}
