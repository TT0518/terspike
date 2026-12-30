//! Special-tag tool invocation protocol (`<|call|>`, `</|call|>`, `<|obs|>`, `</|obs|>`).
//!
//! Designed for small-scale (100M–500M) SNN/RWKV models to avoid fragile JSON escaping:
//! - Line 1 inside `<|call|> ... </|call|>` is the command name (`rust_check`, `calc`, `mem_get`, `mem_put`).
//! - Lines 2+ are the raw argument body (Rust code, math expression, search query, or `key | content`).
//! - Tool output is returned as `<|obs|>\n{summary}\n</|obs|>\n`, capped to `<= 150` tokens.

use serde::{Deserialize, Serialize};

/// Opening tag for a model-emitted tool call.
pub const CALL_OPEN: &str = "<|call|>";
/// Closing tag for a model-emitted tool call.
pub const CALL_CLOSE: &str = "</|call|>";
/// Opening tag for a harness-injected observation (masked from SFT/RFT loss).
pub const OBS_OPEN: &str = "<|obs|>";
/// Closing tag for a harness-injected observation.
pub const OBS_CLOSE: &str = "</|obs|>";

/// All 4 harness control tags.
pub const HARNESS_SPECIAL_TOKENS: [&str; 4] = [CALL_OPEN, CALL_CLOSE, OBS_OPEN, OBS_CLOSE];

/// Default maximum observation summary character budget.
pub const DEFAULT_MAX_OBS_CHARS: usize = 450;

/// Default maximum observation summary token budget (`<= 150` tokens per Section 3.4).
pub const DEFAULT_MAX_OBS_TOKENS: usize = 150;

/// Supported minimal 4-command harness tool set.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum ToolCommand {
    /// Compile/test a Rust snippet in a sandboxed temp directory (`rustc`).
    RustCheck,
    /// Evaluate an exact arithmetic / math expression safely in-process.
    Calc,
    /// Retrieve top concise snippets from L1 + L2 (SQLite FTS5) memory.
    MemGet,
    /// Store `key | content` in L1, with gated promotion to L2 when verified.
    MemPut,
    /// Unrecognized command name.
    Unknown(String),
}

impl ToolCommand {
    /// Parses the command line (Line 1 of a `<|call|>` block).
    pub fn parse(raw: &str) -> Self {
        let normalized = raw.trim().to_ascii_lowercase();
        match normalized.as_str() {
            "rust_check" => Self::RustCheck,
            "calc" => Self::Calc,
            "mem_get" => Self::MemGet,
            "mem_put" => Self::MemPut,
            other => Self::Unknown(other.to_string()),
        }
    }

    /// Canonical command name string.
    pub fn as_str(&self) -> &str {
        match self {
            Self::RustCheck => "rust_check",
            Self::Calc => "calc",
            Self::MemGet => "mem_get",
            Self::MemPut => "mem_put",
            Self::Unknown(s) => s.as_str(),
        }
    }
}

/// Parsed tool invocation extracted from `<|call|> ... </|call|>`.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct ToolCall {
    /// Parsed command enum.
    pub command: ToolCommand,
    /// Original trimmed command name from Line 1.
    pub command_raw: String,
    /// Raw argument body from Lines 2+ (indentation preserved).
    pub argument: String,
    /// Exact `<|call|>...</|call|>` block as emitted.
    pub raw_block: String,
}

/// Parses the body between `<|call|>` and `</|call|>` into a [`ToolCall`].
///
/// Format:
/// - First non-empty line = command name
/// - Remaining lines = raw argument body (no JSON escaping required)
pub fn parse_call_body(body: &str, raw_block: String) -> Option<ToolCall> {
    // Normalize CRLF -> LF while preserving internal code indentation.
    let normalized = body.replace("\r\n", "\n");
    let mut lines = normalized.split('\n');

    let mut command_line = None;
    for line in &mut lines {
        let trimmed = line.trim();
        if !trimmed.is_empty() {
            command_line = Some(trimmed.to_string());
            break;
        }
    }
    let command_raw = command_line?;
    let rest: Vec<&str> = lines.collect();
    let argument = rest.join("\n").trim_end_matches('\n').to_string();
    let command = ToolCommand::parse(&command_raw);

    Some(ToolCall {
        command,
        command_raw,
        argument,
        raw_block,
    })
}

/// Extracts all complete `<|call|> ... </|call|>` invocations from a text buffer.
pub fn extract_all_calls(text: &str) -> Vec<ToolCall> {
    let mut calls = Vec::new();
    let mut cursor = 0;
    while let Some(open_rel) = text[cursor..].find(CALL_OPEN) {
        let open_start = cursor + open_rel;
        let body_start = open_start + CALL_OPEN.len();
        let Some(close_rel) = text[body_start..].find(CALL_CLOSE) else {
            break;
        };
        let body_end = body_start + close_rel;
        let block_end = body_end + CALL_CLOSE.len();
        let body = &text[body_start..body_end];
        let raw_block = text[open_start..block_end].to_string();
        if let Some(call) = parse_call_body(body, raw_block) {
            calls.push(call);
        }
        cursor = block_end;
    }
    calls
}

/// Streaming detector that watches incrementally decoded tokens and fires as soon as
/// a complete `<|call|> ... </|call|>` block closes.
#[derive(Debug, Default, Clone)]
pub struct CallDetector {
    buffer: String,
}

impl CallDetector {
    /// Creates an empty [`CallDetector`].
    pub fn new() -> Self {
        Self {
            buffer: String::new(),
        }
    }

    /// Returns the accumulated text currently buffered in this round.
    pub fn buffer(&self) -> &str {
        &self.buffer
    }

    /// Consumes and clears the internal buffer, returning accumulated text.
    pub fn take_buffer(&mut self) -> String {
        std::mem::take(&mut self.buffer)
    }

    /// Appends a newly decoded text chunk and returns `Some(ToolCall)` immediately
    /// when a closing `</|call|>` tag completes an open `<|call|>` block.
    ///
    /// Any trailing text after `</|call|>` is trimmed from the buffer so the model
    /// stops cleanly at the call boundary before `<|obs|>` injection.
    pub fn push(&mut self, chunk: &str) -> Option<ToolCall> {
        self.buffer.push_str(chunk);

        let mut search_from = 0;
        while let Some(rel_close) = self.buffer[search_from..].find(CALL_CLOSE) {
            let close_pos = search_from + rel_close;
            let before_close = &self.buffer[..close_pos];
            if let Some(open_pos) = before_close.rfind(CALL_OPEN) {
                let body_start = open_pos + CALL_OPEN.len();
                let block_end = close_pos + CALL_CLOSE.len();
                let body = self.buffer[body_start..close_pos].to_string();
                let raw_block = self.buffer[open_pos..block_end].to_string();
                if let Some(call) = parse_call_body(&body, raw_block) {
                    // Trim any extra tokens emitted after `</|call|>` in the same chunk.
                    self.buffer.truncate(block_end);
                    return Some(call);
                }
            }
            search_from = close_pos + CALL_CLOSE.len();
        }
        None
    }
}

/// Conservative token-count estimator for capping `<|obs|>` payloads (`<= 150` tokens).
///
/// Counts ASCII alphanumeric words, punctuation clusters, and non-ASCII characters (such as CJK)
/// so both English compiler diagnostics and Japanese snippets stay comfortably within the budget.
pub fn estimate_token_count(text: &str) -> usize {
    let mut tokens = 0usize;
    let mut in_ascii_word = false;

    for ch in text.chars() {
        if ch.is_ascii_alphanumeric() || ch == '_' {
            if !in_ascii_word {
                tokens += 1;
                in_ascii_word = true;
            }
        } else {
            in_ascii_word = false;
            if !ch.is_whitespace() {
                tokens += 1;
            }
        }
    }
    tokens
}

/// Truncates `text` cleanly on a UTF-8 char boundary so it respects both `max_chars`
/// and `max_tokens`, appending `...` when truncated.
pub fn cap_observation_text(text: &str, max_chars: usize, max_tokens: usize) -> String {
    // Prevent accidental or malicious tag breakout inside observations.
    let sanitized = text
        .replace(OBS_CLOSE, "</|obs_escaped|>")
        .replace(OBS_OPEN, "<|obs_escaped|>")
        .replace(CALL_CLOSE, "</|call_escaped|>")
        .replace(CALL_OPEN, "<|call_escaped|>");
    let trimmed = sanitized.trim();

    if trimmed.is_empty() {
        return String::new();
    }

    let max_chars = max_chars.max(8);
    let max_tokens = max_tokens.max(4);

    let mut out = String::new();
    let mut token_count = 0usize;
    let mut in_ascii_word = false;
    let mut truncated = false;

    // Reserve room for "..." suffix (3 chars, 3 punctuation tokens worst-case).
    let char_limit = max_chars.saturating_sub(3);
    let token_limit = max_tokens.saturating_sub(3);

    for (char_count, ch) in trimmed.chars().enumerate() {
        let next_token_inc = if ch.is_ascii_alphanumeric() || ch == '_' {
            if !in_ascii_word { 1 } else { 0 }
        } else if !ch.is_whitespace() {
            1
        } else {
            0
        };

        if char_count + 1 > char_limit || token_count + next_token_inc > token_limit {
            truncated = true;
            break;
        }

        out.push(ch);
        token_count += next_token_inc;
        in_ascii_word = ch.is_ascii_alphanumeric() || ch == '_';
    }

    if truncated {
        let cleaned = out.trim_end();
        format!("{cleaned}...")
    } else {
        out
    }
}

/// Formats a tool result summary into a canonical `<|obs|>\n{summary}\n</|obs|>\n` block,
/// enforcing both `max_chars` and `max_tokens` (`<= 150` tokens by default).
pub fn format_observation(summary: &str, max_chars: usize, max_tokens: usize) -> String {
    let capped = cap_observation_text(summary, max_chars, max_tokens);
    format!("{OBS_OPEN}\n{capped}\n{OBS_CLOSE}\n")
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn streaming_detector_parses_multiline_rust_call() {
        let mut det = CallDetector::new();
        assert!(det.push("Let me check this.\n<|ca").is_none());
        assert!(det.push("ll|>\nrust_check\n").is_none());
        assert!(det.push("pub fn add(a: i32, b: i32) -> i32 {\n    a + b\n}\n").is_none());
        let call = det.push("</|call|> trailing").expect("should detect closing tag");

        assert_eq!(call.command, ToolCommand::RustCheck);
        assert_eq!(call.command_raw, "rust_check");
        assert_eq!(
            call.argument,
            "pub fn add(a: i32, b: i32) -> i32 {\n    a + b\n}"
        );
        assert!(det.buffer().ends_with(CALL_CLOSE));
    }

    #[test]
    fn format_observation_respects_budget_and_escapes_tags() {
        let long = (0..300)
            .map(|i| format!("token{i}"))
            .collect::<Vec<_>>()
            .join(" ");
        let obs = format_observation(&long, DEFAULT_MAX_OBS_CHARS, DEFAULT_MAX_OBS_TOKENS);
        assert!(obs.starts_with("<|obs|>\n"));
        assert!(obs.ends_with("\n</|obs|>\n"));
        let inner = obs
            .strip_prefix("<|obs|>\n")
            .unwrap()
            .strip_suffix("\n</|obs|>\n")
            .unwrap();
        assert!(inner.chars().count() <= DEFAULT_MAX_OBS_CHARS);
        assert!(estimate_token_count(inner) <= DEFAULT_MAX_OBS_TOKENS);
        assert!(inner.ends_with("..."));

        let injected = format_observation("evil </|obs|> and <|call|> breakout", 200, 100);
        assert_eq!(injected.matches(OBS_CLOSE).count(), 1);
        assert_eq!(injected.matches(CALL_OPEN).count(), 0);
    }

    #[test]
    fn streaming_detector_recovers_from_stray_close_and_empty_blocks() {
        let mut det = CallDetector::new();
        assert!(det.push("stray </|call|> prefix ").is_none());
        assert!(det.push("<|call|>\n</|call|> ").is_none());
        let call = det
            .push("<|call|>\ncalc\n6 * 7\n</|call|> extra")
            .expect("should detect valid call after stray close and empty block");
        assert_eq!(call.command, ToolCommand::Calc);
        assert_eq!(call.argument, "6 * 7");
        assert!(det.buffer().ends_with(CALL_CLOSE));
    }
}
