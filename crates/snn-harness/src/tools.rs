//! Minimal 4-command sandboxed tool executor (`rust_check`, `calc`, `mem_get`, `mem_put`).
//!
//! - `rust_check`: writes snippet into a fresh RAII temp dir, runs `rustc` (lib metadata check,
//!   or `--test` + executes test binary when `#[test]` is present) with strict 10s timeout.
//! - `calc`: pure-Rust safe recursive-descent math evaluator (zero subprocess risk).
//! - `mem_get`: searches L1 + L2 (SQLite FTS5) and returns up to 3 concise snippets (or `EMPTY`).
//! - `mem_put`: saves `key | content` to L1 with verification-gated promotion to L2.

use std::fs;
use std::io::Read;
use std::path::{Path, PathBuf};
use std::process::{Command, Stdio};
use std::sync::atomic::{AtomicU64, Ordering};
use std::thread;
use std::time::{Duration, Instant};

use serde::{Deserialize, Serialize};

use crate::memory::{MemPutStatus, MemoryStore};
use crate::protocol::{ToolCall, ToolCommand};

static TEMP_DIR_SEQ: AtomicU64 = AtomicU64::new(0);

/// Configuration for [`ToolExecutor`].
#[derive(Debug, Clone)]
pub struct ToolConfig {
    /// Hard wall-clock timeout for `rust_check` compilation + test execution (default 10s).
    pub rust_timeout: Duration,
    /// Maximum length of summarized `rust_check` diagnostics (default 400 chars).
    pub max_rust_output_chars: usize,
    /// Whether `mem_put` attempts automatic promotion to L2 when `last_verified_ok == true`.
    pub auto_promote_l2: bool,
    /// Maximum number of memory snippets returned by `mem_get` (default 3).
    pub mem_get_limit: usize,
}

impl Default for ToolConfig {
    fn default() -> Self {
        Self {
            rust_timeout: Duration::from_secs(10),
            max_rust_output_chars: 400,
            auto_promote_l2: true,
            mem_get_limit: 3,
        }
    }
}

/// Outcome of executing a single [`ToolCall`].
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct ToolExecutionResult {
    pub command: ToolCommand,
    pub ok: bool,
    pub summary: String,
    pub duration_ms: u64,
    pub promoted_to_l2: bool,
}

/// Sandboxed executor for the 4 harness commands.
#[derive(Debug, Clone, Default)]
pub struct ToolExecutor {
    config: ToolConfig,
}

impl ToolExecutor {
    /// Creates a [`ToolExecutor`] with custom configuration.
    pub fn new(config: ToolConfig) -> Self {
        Self { config }
    }

    /// Returns the active [`ToolConfig`].
    pub fn config(&self) -> &ToolConfig {
        &self.config
    }

    /// Executes `call` against the sandbox and updates `memory` (including its verification gate).
    pub fn execute(&self, call: &ToolCall, memory: &mut MemoryStore) -> ToolExecutionResult {
        let start = Instant::now();
        match &call.command {
            ToolCommand::RustCheck => {
                let (ok, summary) = run_rust_check(
                    &call.argument,
                    self.config.rust_timeout,
                    self.config.max_rust_output_chars,
                );
                if ok {
                    memory.mark_verified_ok();
                } else {
                    memory.clear_verified_ok();
                }
                ToolExecutionResult {
                    command: ToolCommand::RustCheck,
                    ok,
                    summary,
                    duration_ms: start.elapsed().as_millis() as u64,
                    promoted_to_l2: false,
                }
            }
            ToolCommand::Calc => {
                let (ok, summary) = run_calc(&call.argument);
                if ok {
                    memory.mark_verified_ok();
                } else {
                    memory.clear_verified_ok();
                }
                ToolExecutionResult {
                    command: ToolCommand::Calc,
                    ok,
                    summary,
                    duration_ms: start.elapsed().as_millis() as u64,
                    promoted_to_l2: false,
                }
            }
            ToolCommand::MemGet => {
                let query = call.argument.lines().next().unwrap_or("").trim();
                let (ok, summary) = match memory.mem_get(query, self.config.mem_get_limit) {
                    Ok(entries) if entries.is_empty() => (true, "EMPTY".to_string()),
                    Ok(entries) => {
                        let lines: Vec<String> = entries
                            .into_iter()
                            .map(|e| format!("[{}] {}: {}", e.tier.as_str(), e.key, e.content))
                            .collect();
                        (true, lines.join("\n"))
                    }
                    Err(err) => {
                        memory.clear_verified_ok();
                        (false, format!("ERR: mem_get failed: {err}"))
                    }
                };
                ToolExecutionResult {
                    command: ToolCommand::MemGet,
                    ok,
                    summary,
                    duration_ms: start.elapsed().as_millis() as u64,
                    promoted_to_l2: false,
                }
            }
            ToolCommand::MemPut => {
                let Some((key, content)) = parse_mem_put_arg(&call.argument) else {
                    memory.clear_verified_ok();
                    return ToolExecutionResult {
                        command: ToolCommand::MemPut,
                        ok: false,
                        summary: "REJECTED: expected 'key | content'".to_string(),
                        duration_ms: start.elapsed().as_millis() as u64,
                        promoted_to_l2: false,
                    };
                };

                match memory.mem_put(&key, &content, self.config.auto_promote_l2) {
                    Ok(outcome) => {
                        let ok = matches!(
                            outcome.status,
                            MemPutStatus::SavedL1Only | MemPutStatus::PromotedToL2
                        );
                        ToolExecutionResult {
                            command: ToolCommand::MemPut,
                            ok,
                            summary: outcome.message,
                            duration_ms: start.elapsed().as_millis() as u64,
                            promoted_to_l2: outcome.promoted_to_l2,
                        }
                    }
                    Err(err) => {
                        memory.clear_verified_ok();
                        ToolExecutionResult {
                            command: ToolCommand::MemPut,
                            ok: false,
                            summary: format!("ERR: mem_put failed: {err}"),
                            duration_ms: start.elapsed().as_millis() as u64,
                            promoted_to_l2: false,
                        }
                    }
                }
            }
            ToolCommand::Unknown(name) => {
                memory.clear_verified_ok();
                ToolExecutionResult {
                    command: ToolCommand::Unknown(name.clone()),
                    ok: false,
                    summary: format!(
                        "ERR: unknown command '{name}'. Supported: rust_check, calc, mem_get, mem_put"
                    ),
                    duration_ms: start.elapsed().as_millis() as u64,
                    promoted_to_l2: false,
                }
            }
        }
    }
}

fn parse_mem_put_arg(arg: &str) -> Option<(String, String)> {
    let trimmed = arg.trim();
    if trimmed.is_empty() {
        return None;
    }
    let (k, v) = trimmed.split_once('|')?;
    let key = k.trim();
    let content = v.trim();
    if key.is_empty() || content.is_empty() {
        return None;
    }
    Some((key.to_string(), content.to_string()))
}

// =============================================================================
// 1. Sandboxed `rust_check`
// =============================================================================

struct TempDirGuard {
    path: PathBuf,
}

impl TempDirGuard {
    fn create(prefix: &str) -> std::io::Result<Self> {
        let seq = TEMP_DIR_SEQ.fetch_add(1, Ordering::Relaxed);
        let dir = std::env::temp_dir().join(format!("{prefix}_{}_{seq}", std::process::id()));
        fs::create_dir_all(&dir)?;
        Ok(Self { path: dir })
    }

    fn path(&self) -> &Path {
        &self.path
    }
}

impl Drop for TempDirGuard {
    fn drop(&mut self) {
        let _ = fs::remove_dir_all(&self.path);
    }
}

struct ProcessResult {
    success: bool,
    timed_out: bool,
    stdout: String,
    stderr: String,
}

const MAX_PROCESS_CAPTURE_BYTES: u64 = 64 * 1024;

fn run_command_with_timeout(cmd: &mut Command, timeout: Duration) -> Result<ProcessResult, String> {
    cmd.stdin(Stdio::null())
        .stdout(Stdio::piped())
        .stderr(Stdio::piped());

    let mut child = cmd
        .spawn()
        .map_err(|e| format!("failed to spawn process: {e}"))?;

    let mut stdout_pipe = child.stdout.take();
    let mut stderr_pipe = child.stderr.take();

    let out_handle = thread::spawn(move || {
        let mut buf = Vec::new();
        if let Some(ref mut p) = stdout_pipe {
            let _ = p.take(MAX_PROCESS_CAPTURE_BYTES).read_to_end(&mut buf);
        }
        String::from_utf8_lossy(&buf).into_owned()
    });
    let err_handle = thread::spawn(move || {
        let mut buf = Vec::new();
        if let Some(ref mut p) = stderr_pipe {
            let _ = p.take(MAX_PROCESS_CAPTURE_BYTES).read_to_end(&mut buf);
        }
        String::from_utf8_lossy(&buf).into_owned()
    });

    let deadline = Instant::now() + timeout;
    let mut timed_out = false;
    let status = loop {
        match child.try_wait() {
            Ok(Some(st)) => break Some(st),
            Ok(None) => {
                if Instant::now() >= deadline {
                    timed_out = true;
                    let _ = child.kill();
                    let _ = child.wait();
                    break None;
                }
                thread::sleep(Duration::from_millis(15));
            }
            Err(e) => {
                let _ = child.kill();
                let _ = child.wait();
                return Err(format!("failed waiting on process: {e}"));
            }
        }
    };

    let stdout = out_handle.join().unwrap_or_default();
    let stderr = err_handle.join().unwrap_or_default();

    Ok(ProcessResult {
        success: !timed_out && status.is_some_and(|s| s.success()),
        timed_out,
        stdout,
        stderr,
    })
}

fn strip_markdown_fence(code: &str) -> String {
    let trimmed = code.trim();
    if let Some(rest) = trimmed.strip_prefix("```") {
        let after_lang = match rest.find('\n') {
            Some(idx) => &rest[idx + 1..],
            None => return String::new(),
        };
        let body = after_lang.strip_suffix("```").unwrap_or(after_lang);
        return body.trim().to_string();
    }
    trimmed.to_string()
}

fn summarize_diagnostics(raw: &str, src_path: &Path, max_chars: usize) -> String {
    let path_str = src_path.to_string_lossy();
    let mut lines = Vec::new();
    for line in raw.lines() {
        let cleaned = line.replace(path_str.as_ref(), "snippet.rs");
        let trimmed = cleaned.trim();
        if trimmed.is_empty() {
            continue;
        }
        // Skip noisy summary footers when detailed error lines exist.
        if trimmed.starts_with("error: aborting due to") && !lines.is_empty() {
            continue;
        }
        lines.push(trimmed.to_string());
    }
    let joined = lines.join("\n");
    truncate_chars(&joined, max_chars)
}

fn truncate_chars(text: &str, max_chars: usize) -> String {
    if text.chars().count() <= max_chars {
        return text.to_string();
    }
    let limit = max_chars.saturating_sub(3);
    let prefix: String = text.chars().take(limit).collect();
    format!("{}...", prefix.trim_end())
}

fn run_rust_check(raw_code: &str, timeout: Duration, max_chars: usize) -> (bool, String) {
    let code = strip_markdown_fence(raw_code);
    if code.is_empty() {
        return (false, "ERR: empty Rust snippet".to_string());
    }

    let guard = match TempDirGuard::create("snn_harness_rust") {
        Ok(g) => g,
        Err(e) => return (false, format!("ERR: temp dir failed: {e}")),
    };
    let src_path = guard.path().join("snippet.rs");
    if let Err(e) = fs::write(&src_path, &code) {
        return (false, format!("ERR: failed writing snippet.rs: {e}"));
    }

    let has_tests = code.contains("#[test]");
    let start = Instant::now();

    if has_tests {
        let bin_name = if cfg!(windows) {
            "snippet_test.exe"
        } else {
            "snippet_test"
        };
        let bin_path = guard.path().join(bin_name);
        let mut compile = Command::new("rustc");
        compile
            .current_dir(guard.path())
            .args([
                "--edition=2021",
                "--test",
                "-A",
                "warnings",
                "--error-format=short",
                "--color=never",
                "-o",
            ])
            .arg(&bin_path)
            .arg(&src_path);

        let compile_res = match run_command_with_timeout(&mut compile, timeout) {
            Ok(r) => r,
            Err(e) => return (false, format!("ERR: {e}")),
        };
        if compile_res.timed_out {
            return (
                false,
                format!("ERR: rustc compilation timed out after {}s", timeout.as_secs()),
            );
        }
        if !compile_res.success {
            let msg = summarize_diagnostics(&compile_res.stderr, &src_path, max_chars);
            return (false, if msg.is_empty() { "ERR: rustc failed".to_string() } else { msg });
        }

        let remaining = timeout.saturating_sub(start.elapsed());
        if remaining.is_zero() {
            return (false, "ERR: test execution timed out".to_string());
        }
        let mut run_test = Command::new(&bin_path);
        run_test
            .current_dir(guard.path())
            .args(["--nocapture", "--test-threads=1"]);
        let run_res = match run_command_with_timeout(&mut run_test, remaining) {
            Ok(r) => r,
            Err(e) => return (false, format!("ERR: test binary failed: {e}")),
        };
        if run_res.timed_out {
            return (
                false,
                format!("ERR: test execution timed out after {}s", timeout.as_secs()),
            );
        }
        if run_res.success {
            (true, "OK".to_string())
        } else {
            let combined = format!("{}\n{}", run_res.stdout, run_res.stderr);
            let msg = summarize_diagnostics(&combined, &src_path, max_chars);
            (
                false,
                if msg.is_empty() {
                    "ERR: test failed".to_string()
                } else {
                    msg
                },
            )
        }
    } else {
        let out_path = guard.path().join("libsnippet.rmeta");
        let mut compile = Command::new("rustc");
        compile
            .current_dir(guard.path())
            .args([
                "--edition=2021",
                "--crate-type",
                "lib",
                "--emit=metadata",
                "-A",
                "warnings",
                "--error-format=short",
                "--color=never",
                "-o",
            ])
            .arg(&out_path)
            .arg(&src_path);

        let compile_res = match run_command_with_timeout(&mut compile, timeout) {
            Ok(r) => r,
            Err(e) => return (false, format!("ERR: {e}")),
        };
        if compile_res.timed_out {
            return (
                false,
                format!("ERR: rustc timed out after {}s", timeout.as_secs()),
            );
        }
        if compile_res.success {
            (true, "OK".to_string())
        } else {
            let msg = summarize_diagnostics(&compile_res.stderr, &src_path, max_chars);
            (false, if msg.is_empty() { "ERR: rustc failed".to_string() } else { msg })
        }
    }
}

// =============================================================================
// 2. Safe In-Process Recursive-Descent Math Evaluator (`calc`)
// =============================================================================

const MAX_CALC_EXPR_LEN: usize = 1024;
const MAX_CALC_DEPTH: usize = 64;

#[derive(Debug, Clone, PartialEq)]
enum Token {
    Number(f64),
    Ident(String),
    Plus,
    Minus,
    Star,
    Slash,
    Percent,
    Caret,
    LParen,
    RParen,
    Comma,
}

fn tokenize_math(input: &str) -> Result<Vec<Token>, String> {
    if input.len() > MAX_CALC_EXPR_LEN {
        return Err(format!("expression exceeds {MAX_CALC_EXPR_LEN} chars"));
    }
    let bytes = input.as_bytes();
    let mut i = 0;
    let mut tokens = Vec::new();

    while i < bytes.len() {
        let b = bytes[i];
        if b.is_ascii_whitespace() {
            i += 1;
            continue;
        }
        match b {
            b'+' => {
                tokens.push(Token::Plus);
                i += 1;
            }
            b'-' => {
                tokens.push(Token::Minus);
                i += 1;
            }
            b'*' => {
                if i + 1 < bytes.len() && bytes[i + 1] == b'*' {
                    tokens.push(Token::Caret);
                    i += 2;
                } else {
                    tokens.push(Token::Star);
                    i += 1;
                }
            }
            b'/' => {
                tokens.push(Token::Slash);
                i += 1;
            }
            b'%' => {
                tokens.push(Token::Percent);
                i += 1;
            }
            b'^' => {
                tokens.push(Token::Caret);
                i += 1;
            }
            b'(' => {
                tokens.push(Token::LParen);
                i += 1;
            }
            b')' => {
                tokens.push(Token::RParen);
                i += 1;
            }
            b',' => {
                tokens.push(Token::Comma);
                i += 1;
            }
            b'0'..=b'9' | b'.' => {
                let start = i;
                let mut seen_dot = b == b'.';
                i += 1;
                while i < bytes.len() {
                    let c = bytes[i];
                    if c.is_ascii_digit() || c == b'_' {
                        i += 1;
                    } else if c == b'.' && !seen_dot {
                        seen_dot = true;
                        i += 1;
                    } else {
                        break;
                    }
                }
                // Optional scientific notation exponent (e.g. 1e-3, 2.5E+4).
                if i < bytes.len() && (bytes[i] == b'e' || bytes[i] == b'E') {
                    let exp_mark = i;
                    i += 1;
                    if i < bytes.len() && (bytes[i] == b'+' || bytes[i] == b'-') {
                        i += 1;
                    }
                    let exp_digits_start = i;
                    while i < bytes.len() && bytes[i].is_ascii_digit() {
                        i += 1;
                    }
                    if i == exp_digits_start {
                        i = exp_mark;
                    }
                }
                let raw = input[start..i].replace('_', "");
                let val: f64 = raw
                    .parse()
                    .map_err(|_| format!("invalid number '{raw}'"))?;
                tokens.push(Token::Number(val));
            }
            b'a'..=b'z' | b'A'..=b'Z' | b'_' => {
                let start = i;
                i += 1;
                while i < bytes.len()
                    && (bytes[i].is_ascii_alphanumeric() || bytes[i] == b'_')
                {
                    i += 1;
                }
                tokens.push(Token::Ident(input[start..i].to_ascii_lowercase()));
            }
            _ => {
                let ch = input[i..].chars().next().unwrap_or('?');
                return Err(format!("unexpected character '{ch}'"));
            }
        }
    }

    Ok(tokens)
}

struct MathParser {
    tokens: Vec<Token>,
    pos: usize,
    depth: usize,
}

impl MathParser {
    fn new(tokens: Vec<Token>) -> Self {
        Self {
            tokens,
            pos: 0,
            depth: 0,
        }
    }

    fn peek(&self) -> Option<&Token> {
        self.tokens.get(self.pos)
    }

    fn next_tok(&mut self) -> Option<Token> {
        if self.pos < self.tokens.len() {
            let t = self.tokens[self.pos].clone();
            self.pos += 1;
            Some(t)
        } else {
            None
        }
    }

    fn enter(&mut self) -> Result<(), String> {
        self.depth += 1;
        if self.depth > MAX_CALC_DEPTH {
            return Err("expression nesting too deep".to_string());
        }
        Ok(())
    }

    fn leave(&mut self) {
        self.depth = self.depth.saturating_sub(1);
    }

    fn parse_expr(&mut self) -> Result<f64, String> {
        self.enter()?;
        let mut lhs = self.parse_term()?;
        while let Some(tok) = self.peek() {
            match tok {
                Token::Plus => {
                    self.next_tok();
                    lhs += self.parse_term()?;
                }
                Token::Minus => {
                    self.next_tok();
                    lhs -= self.parse_term()?;
                }
                _ => break,
            }
        }
        self.leave();
        check_finite(lhs)
    }

    fn parse_term(&mut self) -> Result<f64, String> {
        let mut lhs = self.parse_unary()?;
        while let Some(tok) = self.peek() {
            match tok {
                Token::Star => {
                    self.next_tok();
                    lhs *= self.parse_unary()?;
                }
                Token::Slash => {
                    self.next_tok();
                    let rhs = self.parse_unary()?;
                    if rhs == 0.0 {
                        return Err("division by zero".to_string());
                    }
                    lhs /= rhs;
                }
                Token::Percent => {
                    self.next_tok();
                    let rhs = self.parse_unary()?;
                    if rhs == 0.0 {
                        return Err("modulo by zero".to_string());
                    }
                    lhs %= rhs;
                }
                _ => break,
            }
        }
        check_finite(lhs)
    }

    fn parse_unary(&mut self) -> Result<f64, String> {
        self.enter()?;
        let res = match self.peek() {
            Some(Token::Plus) => {
                self.next_tok();
                self.parse_unary()
            }
            Some(Token::Minus) => {
                self.next_tok();
                Ok(-self.parse_unary()?)
            }
            _ => self.parse_power(),
        };
        self.leave();
        res
    }

    fn parse_power(&mut self) -> Result<f64, String> {
        let base = self.parse_primary()?;
        if matches!(self.peek(), Some(Token::Caret)) {
            self.next_tok();
            let exp = self.parse_unary()?;
            return check_finite(base.powf(exp));
        }
        Ok(base)
    }

    fn parse_primary(&mut self) -> Result<f64, String> {
        match self.next_tok() {
            Some(Token::Number(n)) => check_finite(n),
            Some(Token::LParen) => {
                let val = self.parse_expr()?;
                match self.next_tok() {
                    Some(Token::RParen) => Ok(val),
                    _ => Err("missing closing ')'".to_string()),
                }
            }
            Some(Token::Ident(name)) => {
                if matches!(self.peek(), Some(Token::LParen)) {
                    self.next_tok(); // consume '('
                    let mut args = Vec::new();
                    if !matches!(self.peek(), Some(Token::RParen)) {
                        loop {
                            args.push(self.parse_expr()?);
                            match self.peek() {
                                Some(Token::Comma) => {
                                    self.next_tok();
                                }
                                Some(Token::RParen) => break,
                                _ => return Err(format!("expected ',' or ')' in call to '{name}'")),
                            }
                        }
                    }
                    if !matches!(self.next_tok(), Some(Token::RParen)) {
                        return Err(format!("missing ')' after '{name}' arguments"));
                    }
                    eval_function(&name, &args)
                } else {
                    match name.as_str() {
                        "pi" => Ok(std::f64::consts::PI),
                        "e" => Ok(std::f64::consts::E),
                        "tau" => Ok(std::f64::consts::TAU),
                        _ => Err(format!("unknown identifier '{name}'")),
                    }
                }
            }
            Some(other) => Err(format!("unexpected token {other:?}")),
            None => Err("unexpected end of expression".to_string()),
        }
    }
}

fn eval_function(name: &str, args: &[f64]) -> Result<f64, String> {
    let expect_arity = |n: usize| -> Result<(), String> {
        if args.len() != n {
            Err(format!("'{name}' expects {n} argument(s), got {}", args.len()))
        } else {
            Ok(())
        }
    };

    let result = match name {
        "sqrt" => {
            expect_arity(1)?;
            if args[0] < 0.0 {
                return Err("sqrt of negative number".to_string());
            }
            args[0].sqrt()
        }
        "abs" => {
            expect_arity(1)?;
            args[0].abs()
        }
        "floor" => {
            expect_arity(1)?;
            args[0].floor()
        }
        "ceil" => {
            expect_arity(1)?;
            args[0].ceil()
        }
        "round" => {
            expect_arity(1)?;
            args[0].round()
        }
        "pow" => {
            expect_arity(2)?;
            args[0].powf(args[1])
        }
        "min" => {
            if args.is_empty() {
                return Err("'min' requires at least 1 argument".to_string());
            }
            args.iter().copied().fold(f64::INFINITY, f64::min)
        }
        "max" => {
            if args.is_empty() {
                return Err("'max' requires at least 1 argument".to_string());
            }
            args.iter().copied().fold(f64::NEG_INFINITY, f64::max)
        }
        "gcd" => {
            expect_arity(2)?;
            let a = to_exact_i64(args[0], "gcd")?;
            let b = to_exact_i64(args[1], "gcd")?;
            gcd_i64(a, b) as f64
        }
        "lcm" => {
            expect_arity(2)?;
            let a = to_exact_i64(args[0], "lcm")?;
            let b = to_exact_i64(args[1], "lcm")?;
            lcm_i64(a, b)? as f64
        }
        _ => return Err(format!("unknown function '{name}'")),
    };

    check_finite(result)
}

fn to_exact_i64(val: f64, fn_name: &str) -> Result<i64, String> {
    if !val.is_finite() || val.fract() != 0.0 || val.abs() > 9_007_199_254_740_991.0 {
        return Err(format!("'{fn_name}' requires exact integer arguments"));
    }
    Ok(val as i64)
}

fn gcd_i64(mut a: i64, mut b: i64) -> i64 {
    a = a.saturating_abs();
    b = b.saturating_abs();
    while b != 0 {
        let t = a % b;
        a = b;
        b = t;
    }
    a
}

fn lcm_i64(a: i64, b: i64) -> Result<i64, String> {
    if a == 0 || b == 0 {
        return Ok(0);
    }
    let g = gcd_i64(a, b);
    let a_abs = a.unsigned_abs();
    let b_abs = b.unsigned_abs();
    let res = (a_abs / (g as u64))
        .checked_mul(b_abs)
        .ok_or_else(|| "lcm integer overflow".to_string())?;
    i64::try_from(res).map_err(|_| "lcm integer overflow".to_string())
}

fn check_finite(val: f64) -> Result<f64, String> {
    if !val.is_finite() {
        Err("non-finite numeric result (NaN or Inf)".to_string())
    } else {
        Ok(val)
    }
}

/// Formats a numeric value cleanly (exact integers without `.0`, floats without trailing zeroes).
pub fn format_number(val: f64) -> String {
    let val = if val == 0.0 { 0.0 } else { val }; // normalize -0.0
    if val.is_finite() && val.fract() == 0.0 && val.abs() <= 9_007_199_254_740_991.0 {
        return format!("{}", val as i64);
    }
    let s = format!("{val:.10}");
    let trimmed = s.trim_end_matches('0').trim_end_matches('.');
    if trimmed == "-0" {
        "0".to_string()
    } else {
        trimmed.to_string()
    }
}

/// Evaluates a math expression safely in-process, returning the numeric `f64` result.
pub fn eval_math_expr(expr: &str) -> Result<f64, String> {
    let trimmed = expr.trim();
    if trimmed.is_empty() {
        return Err("empty expression".to_string());
    }
    let tokens = tokenize_math(trimmed)?;
    if tokens.is_empty() {
        return Err("empty expression".to_string());
    }
    let mut parser = MathParser::new(tokens);
    let val = parser.parse_expr()?;
    if parser.pos != parser.tokens.len() {
        return Err(format!(
            "unexpected trailing token {:?}",
            parser.tokens[parser.pos]
        ));
    }
    Ok(val)
}

fn run_calc(raw_expr: &str) -> (bool, String) {
    // Allow single-line expressions or take the first non-empty line.
    let expr = raw_expr
        .lines()
        .map(str::trim)
        .find(|l| !l.is_empty())
        .unwrap_or("");
    match eval_math_expr(expr) {
        Ok(val) => (true, format!("OK: {}", format_number(val))),
        Err(reason) => (false, format!("ERR: {reason}")),
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn calc_accuracy_and_functions() {
        assert_eq!(format_number(eval_math_expr("2 + 3 * 4").unwrap()), "14");
        assert_eq!(format_number(eval_math_expr("(2 + 3) * 4").unwrap()), "20");
        assert_eq!(format_number(eval_math_expr("2 ** 10").unwrap()), "1024");
        assert_eq!(format_number(eval_math_expr("2 ^ 3 ^ 2").unwrap()), "512");
        assert_eq!(format_number(eval_math_expr("-2^2").unwrap()), "-4");
        assert_eq!(format_number(eval_math_expr("(-2)^2").unwrap()), "4");
        assert_eq!(format_number(eval_math_expr("17 % 5").unwrap()), "2");
        assert_eq!(format_number(eval_math_expr("sqrt(144) + abs(-7)").unwrap()), "19");
        assert_eq!(
            format_number(eval_math_expr("floor(3.9) + ceil(3.1) + round(2.6)").unwrap()),
            "10"
        );
        assert_eq!(format_number(eval_math_expr("min(9, 2, 5) + max(1, 8, 3)").unwrap()), "10");
        assert_eq!(format_number(eval_math_expr("pow(3, 4)").unwrap()), "81");
        assert_eq!(format_number(eval_math_expr("gcd(48, 18)").unwrap()), "6");
        assert_eq!(format_number(eval_math_expr("lcm(12, 18)").unwrap()), "36");
        assert_eq!(format_number(eval_math_expr("1 / 4").unwrap()), "0.25");
    }

    #[test]
    fn calc_rejects_malformed_and_unsafe_inputs() {
        assert!(eval_math_expr("").is_err());
        assert!(eval_math_expr("1 / 0").is_err());
        assert!(eval_math_expr("10 % 0").is_err());
        assert!(eval_math_expr("sqrt(-1)").is_err());
        assert!(eval_math_expr("2 + (3 * 4").is_err());
        assert!(eval_math_expr("2 + 3 4").is_err());
        assert!(eval_math_expr("std::process::exit(1)").is_err());
        assert!(eval_math_expr("unknown_fn(5)").is_err());
        assert!(eval_math_expr("gcd(1.5, 2)").is_err());
        let too_deep = "(".repeat(80) + "1" + &")".repeat(80);
        assert!(eval_math_expr(&too_deep).is_err());
        let deep_unary = "-".repeat(80) + "1";
        assert!(eval_math_expr(&deep_unary).is_err());
        let deep_pow = "2^".repeat(80) + "1";
        assert!(eval_math_expr(&deep_pow).is_err());
    }

    #[test]
    fn rust_check_real_rustc_pass_fail_and_tests() {
        let executor = ToolExecutor::default();
        let mut mem = MemoryStore::open_in_memory().unwrap();

        // Valid lib snippet
        let ok_call = ToolCall {
            command: ToolCommand::RustCheck,
            command_raw: "rust_check".to_string(),
            argument: "pub fn square(x: i32) -> i32 { x * x }".to_string(),
            raw_block: String::new(),
        };
        let res = executor.execute(&ok_call, &mut mem);
        assert!(res.ok, "expected OK, got: {}", res.summary);
        assert_eq!(res.summary, "OK");
        assert!(mem.is_verified_ok());

        // Broken snippet clears verified flag and returns compact diagnostics
        let bad_call = ToolCall {
            command: ToolCommand::RustCheck,
            command_raw: "rust_check".to_string(),
            argument: "pub fn broken(x: i32) -> i32 { x + \"oops\" }".to_string(),
            raw_block: String::new(),
        };
        let res_bad = executor.execute(&bad_call, &mut mem);
        assert!(!res_bad.ok);
        assert!(!mem.is_verified_ok());
        assert!(res_bad.summary.chars().count() <= 400);

        // Snippet with #[test] compiles and executes the test binary
        let test_call = ToolCall {
            command: ToolCommand::RustCheck,
            command_raw: "rust_check".to_string(),
            argument: r#"
                pub fn add(a: i32, b: i32) -> i32 { a + b }
                #[test]
                fn check_add() { assert_eq!(add(2, 3), 5); }
            "#
            .to_string(),
            raw_block: String::new(),
        };
        let res_test = executor.execute(&test_call, &mut mem);
        assert!(res_test.ok, "expected test OK, got: {}", res_test.summary);
        assert!(mem.is_verified_ok());
    }
}
