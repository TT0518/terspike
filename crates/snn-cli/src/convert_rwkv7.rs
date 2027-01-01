//! CLI subcommands for RWKV-7 Ternary-Spike PTQ conversion (`convert-rwkv7`) and
//! `SNNP0003` CPU inference (`infer-rwkv7`).
//!
//! Invoked via top-level subcommand dispatch in `main.rs` before `CliArgs::parse()` so
//! all existing flat-flag `snn-cli` invocations remain 100% backward-compatible:
//! - `snn-cli convert-rwkv7 --input <safetensors> --output <snnp> [options]`
//! - `snn-cli infer-rwkv7 --snnp <snnp> [options]`

use std::collections::HashMap;
use std::ffi::OsString;
use std::fs::{self, File};
use std::io::{self, BufRead, BufReader, IsTerminal, Write};
use std::path::{Path, PathBuf};
use std::time::Instant;

use anyhow::{Context, Result, anyhow, bail};
use clap::Parser;
use rand::rngs::StdRng;
use rand::{Rng, SeedableRng};
use serde::{Deserialize, Serialize};
use snn_kernels::cpu_fast::default_cpu_threads;
use snn_model::rwkv7_engine::{Rwkv7InferenceEngine, Rwkv7StepMetrics};
use snn_model::rwkv7_format::{Rwkv7QuantScope, Rwkv7SpikeMode};
use snn_model::rwkv7_ptq::{
    LazySafetensorsReader, Rwkv7ConvertConfig, Rwkv7ConvertReport, Rwkv7Converter,
};

use crate::CliArgs;

/// CLI arguments for `snn-cli convert-rwkv7`.
#[derive(Parser, Debug, Clone)]
#[command(
    name = "snn-cli convert-rwkv7",
    about = "Convert an RWKV-7 .safetensors checkpoint into an SNNP0003 Ternary-Spike .snnp file"
)]
pub struct ConvertRwkv7Args {
    /// Input RWKV-7 `.safetensors` checkpoint path.
    #[arg(long)]
    pub input: PathBuf,

    /// Calibration dataset path (`.jsonl` with `text`/`prompt`/`content` keys, or plain `.txt`).
    /// When omitted, uses deterministic synthetic calibration sequences.
    #[arg(long)]
    pub calib_data: Option<PathBuf>,

    /// Number of calibration sequences to sample (default `128`).
    #[arg(long, default_value_t = 128)]
    pub calib_samples: usize,

    /// Maximum sequence length in tokens per calibration sequence (default `512`).
    #[arg(long, default_value_t = 512)]
    pub calib_seq_len: usize,

    /// Quantization scope: `ffn-ternary` (Stage 1), `full-ternary` (Stage 2), or `hybrid`.
    #[arg(long, default_value = "ffn-ternary")]
    pub quant_scope: String,

    /// Optional half-open layer range `<start>..<end>` (e.g. `2..30`) for `hybrid` scope
    /// specifying which layers attempt Attention ternary quantization.
    #[arg(long)]
    pub att_ternary_layers: Option<String>,

    /// Minimum Attention output cosine similarity threshold before auto-falling back to INT8
    /// in `full-ternary` / `hybrid` mode (default `0.96`; `0.0` disables fallback).
    #[arg(long, default_value_t = 0.96)]
    pub fallback_cos_sim: f32,

    /// FFN spike activation mode: `isn2`, `bipolar`, or `relu2` (default `isn2`).
    #[arg(long, default_value = "isn2")]
    pub spike_mode: String,

    /// SmoothQuant channel-scaling migration strength `alpha` in `[0.0, 1.0]` (default `0.5`).
    #[arg(long, default_value_t = 0.5)]
    pub smooth_alpha: f32,

    /// Block-wise Walsh-Hadamard rotation size (`0` = disabled, `64`, or `128`).
    #[arg(long, default_value_t = 0)]
    pub hadamard_block_size: usize,

    /// Quantize `head.weight` (LM head) to symmetric per-row INT8 (default `true`;
    /// pass `--no-lm-head-int8` or `--lm-head-int8=false` to keep FP32).
    #[arg(
        long,
        default_value_t = true,
        num_args = 0..=1,
        default_missing_value = "true",
        action = clap::ArgAction::Set,
        overrides_with = "no_lm_head_int8"
    )]
    pub lm_head_int8: bool,

    /// Disable per-row INT8 quantization for `head.weight` (keep FP32).
    #[arg(long, default_value_t = false, overrides_with = "lm_head_int8")]
    pub no_lm_head_int8: bool,

    /// Worker thread count (default: auto-detected CPU threads).
    #[arg(long)]
    pub threads: Option<usize>,

    /// Output `SNNP0003` `.snnp` path.
    #[arg(long)]
    pub output: PathBuf,

    /// Optional JSON output path for pretty-printed `Rwkv7ConvertReport`.
    #[arg(long)]
    pub report: Option<PathBuf>,

    /// Optional directory to export calibrated FP32 latent weights for QAT/fine-tuning.
    #[arg(long)]
    pub export_latent_ckpt: Option<PathBuf>,

    /// Optional RWKV World vocabulary file (`rwkv_vocab_v20230424.json` or `.txt`).
    /// Falls back cleanly to UTF-8 byte / modulo-`vocab_size` tokenization when omitted.
    #[arg(long)]
    pub vocab: Option<PathBuf>,
}

impl ConvertRwkv7Args {
    /// Effective `--lm-head-int8` boolean taking `--no-lm-head-int8` into account.
    pub fn lm_head_int8_enabled(&self) -> bool {
        self.lm_head_int8 && !self.no_lm_head_int8
    }

    /// Effective CPU worker thread count.
    pub fn resolved_threads(&self) -> usize {
        self.threads.unwrap_or_else(default_cpu_threads).max(1)
    }
}

/// CLI arguments for `snn-cli infer-rwkv7`.
#[derive(Parser, Debug, Clone)]
#[command(
    name = "snn-cli infer-rwkv7",
    about = "Run O(1)-state CPU inference on an SNNP0003 RWKV-7 Ternary-Spike checkpoint"
)]
pub struct InferRwkv7Args {
    /// Path to `SNNP0003` `.snnp` checkpoint.
    #[arg(long)]
    pub snnp: PathBuf,

    /// Optional RWKV World vocabulary file (`rwkv_vocab_v20230424.json` or `.txt`).
    #[arg(long)]
    pub vocab: Option<PathBuf>,

    /// Prompt text to condition generation on (default `"Hello"`).
    #[arg(long, default_value = "Hello")]
    pub prompt: String,

    /// Maximum number of tokens to generate (default `64`).
    #[arg(long, default_value_t = 64)]
    pub max_tokens: usize,

    /// Sampling temperature (`0.0` = deterministic greedy argmax).
    #[arg(long, default_value_t = 0.0)]
    pub temperature: f32,

    /// Top-k cutoff when `temperature > 0.0` (`0` = disabled, default `40`).
    #[arg(long, default_value_t = 40)]
    pub top_k: usize,

    /// Nucleus top-p cutoff when `temperature > 0.0` (`1.0` = disabled, e.g. `0.7`).
    #[arg(long, default_value_t = 1.0)]
    pub top_p: f32,

    /// Min-p threshold relative to top probability when `temperature > 0.0` (`0.0` = disabled).
    #[arg(long, default_value_t = 0.0)]
    pub min_p: f32,

    /// Keskar repetition penalty over recent tokens (`1.0` = disabled, e.g. `1.15`).
    #[arg(long, alias = "rep-penalty", default_value_t = 1.0)]
    pub repetition_penalty: f32,

    /// RWKV-style additive presence penalty on already-generated tokens (`0.0` = disabled, e.g. `0.3`).
    #[arg(long, default_value_t = 0.0)]
    pub presence_penalty: f32,

    /// RWKV-style additive frequency penalty per occurrence in generated window (`0.0` = disabled, e.g. `0.3`).
    #[arg(long, default_value_t = 0.0)]
    pub frequency_penalty: f32,

    /// Number of most recent tokens considered for repetition/presence/frequency penalties (default `128`).
    #[arg(long, default_value_t = 128)]
    pub penalty_window: usize,

    /// Deterministic RNG seed (default `42`).
    #[arg(long, default_value_t = 42)]
    pub seed: u64,

    /// Worker thread count (default: auto-detected CPU threads).
    #[arg(long)]
    pub threads: Option<usize>,

    /// Stop generation immediately when any specified sequence appears (repeatable;
    /// supports `\n`, `\r`, `\t`, `\\` escapes, e.g. `--stop "User:" --stop "\nUser:"`).
    /// The matched stop sequence itself is NOT emitted.
    #[arg(long = "stop")]
    pub stop: Vec<String>,

    /// Run interactive multi-turn chat mode preserving the O(1) `Rwkv7State` across turns.
    /// Supports `/reset`, `/stats`, and `/quit` / `/exit`.
    #[arg(long, default_value_t = false)]
    pub chat: bool,

    /// Suppress `<think>...</think>` chain-of-thought preamble by formatting turns as
    /// `User: <input>\n\nAssistant: <think>\n</think>\n`.
    #[arg(long, default_value_t = false)]
    pub no_think: bool,
}

/// Default stop sequences automatically enabled in `infer-rwkv7 --chat` mode
/// unless the user specifies explicit `--stop` sequences.
pub const DEFAULT_CHAT_STOP_SEQUENCES: &[&str] = &["\nUser:", "User:", "\n\nUser:"];

/// Unescape CLI escape sequences (`\n`, `\r`, `\t`, `\\`) in `--stop` values.
pub fn unescape_stop_sequence(raw: &str) -> String {
    let mut out = String::with_capacity(raw.len());
    let mut chars = raw.chars();
    while let Some(c) = chars.next() {
        if c == '\\' {
            match chars.next() {
                Some('n') => out.push('\n'),
                Some('r') => out.push('\r'),
                Some('t') => out.push('\t'),
                Some('\\') => out.push('\\'),
                Some(other) => {
                    out.push('\\');
                    out.push(other);
                }
                None => out.push('\\'),
            }
        } else {
            out.push(c);
        }
    }
    out
}

/// Format a user turn for RWKV-7 chat mode.
///
/// - Standard (`no_think = false`): `User: <input>\n\nAssistant:`
/// - No-think (`no_think = true`): `User: <input>\n\nAssistant: <think>\n</think>\n`
pub fn format_rwkv7_chat_turn(user_input: &str, no_think: bool) -> String {
    let trimmed = user_input.trim();
    if no_think {
        format!("User: {trimmed}\n\nAssistant: <think>\n</think>\n")
    } else {
        format!("User: {trimmed}\n\nAssistant:")
    }
}

/// Format a single-shot prompt when `--no-think` is passed (100% verbatim when `no_think == false`).
pub fn format_rwkv7_single_prompt(prompt: &str, no_think: bool) -> String {
    if !no_think || prompt.contains("<think>") {
        return prompt.to_string();
    }
    let trimmed_end = prompt.trim_end();
    if trimmed_end.ends_with("Assistant:") {
        format!("{trimmed_end} <think>\n</think>\n")
    } else {
        format_rwkv7_chat_turn(prompt, true)
    }
}

impl InferRwkv7Args {
    /// Effective CPU worker thread count.
    pub fn resolved_threads(&self) -> usize {
        self.threads.unwrap_or_else(default_cpu_threads).max(1)
    }

    /// Resolve active unescaped stop sequences (non-empty, deduplicated).
    ///
    /// In `--chat` mode, defaults to [`DEFAULT_CHAT_STOP_SEQUENCES`] when `--stop` is omitted.
    pub fn resolved_stop_sequences(&self) -> Vec<String> {
        let raw_list: Vec<String> = if !self.stop.is_empty() {
            self.stop.iter().map(|s| unescape_stop_sequence(s)).collect()
        } else if self.chat {
            DEFAULT_CHAT_STOP_SEQUENCES
                .iter()
                .map(|s| (*s).to_string())
                .collect()
        } else {
            Vec::new()
        };
        let mut out = Vec::new();
        for s in raw_list {
            if !s.is_empty() && !out.contains(&s) {
                out.push(s);
            }
        }
        out
    }
}

/// Incremental UTF-8 streaming decoder with stop-sequence holdback buffer.
///
/// Guarantees:
/// - Multi-byte UTF-8 characters (e.g. 3-byte Japanese characters) split across token
///   boundaries are buffered cleanly without emitting spurious replacement characters.
/// - Holds back at least `max_stop_len - 1` bytes (aligned to a UTF-8 char boundary)
///   while streaming so no prefix of a matched stop sequence is ever emitted.
/// - Truncates at the earliest matching stop sequence start index and strips it completely.
#[derive(Debug, Clone)]
pub struct StopStreamDecoder {
    stop_seqs: Vec<String>,
    max_stop_bytes: usize,
    pending_bytes: Vec<u8>,
    text_buf: String,
    emitted_bytes: usize,
    matched_stop: Option<String>,
}

impl StopStreamDecoder {
    /// Create a new streaming decoder with the given stop sequences.
    pub fn new(stop_seqs: Vec<String>) -> Self {
        let filtered: Vec<String> = stop_seqs.into_iter().filter(|s| !s.is_empty()).collect();
        let max_stop_bytes = filtered.iter().map(String::len).max().unwrap_or(0);
        Self {
            stop_seqs: filtered,
            max_stop_bytes,
            pending_bytes: Vec::new(),
            text_buf: String::new(),
            emitted_bytes: 0,
            matched_stop: None,
        }
    }

    /// Whether a stop sequence has been matched.
    pub fn is_stopped(&self) -> bool {
        self.matched_stop.is_some()
    }

    /// The stop sequence that triggered termination, if any.
    pub fn matched_stop(&self) -> Option<&str> {
        self.matched_stop.as_deref()
    }

    /// Full accumulated clean UTF-8 output (with any matched stop sequence excluded).
    pub fn output(&self) -> &str {
        &self.text_buf
    }

    fn flush_valid_utf8(&mut self) {
        while !self.pending_bytes.is_empty() {
            match std::str::from_utf8(&self.pending_bytes) {
                Ok(valid) => {
                    self.text_buf.push_str(valid);
                    self.pending_bytes.clear();
                    break;
                }
                Err(e) => {
                    let valid_up_to = e.valid_up_to();
                    if valid_up_to > 0 {
                        let valid =
                            std::str::from_utf8(&self.pending_bytes[..valid_up_to]).unwrap();
                        self.text_buf.push_str(valid);
                    }
                    if let Some(err_len) = e.error_len() {
                        self.text_buf.push('\u{FFFD}');
                        self.pending_bytes.drain(..valid_up_to + err_len);
                    } else {
                        self.pending_bytes.drain(..valid_up_to);
                        break;
                    }
                }
            }
        }
    }

    fn find_earliest_stop(&self) -> Option<(usize, String)> {
        if self.stop_seqs.is_empty() {
            return None;
        }
        let haystack = &self.text_buf[self.emitted_bytes..];
        let mut best: Option<(usize, &str)> = None;
        for stop in &self.stop_seqs {
            if let Some(rel_idx) = haystack.find(stop.as_str()) {
                let abs_idx = self.emitted_bytes + rel_idx;
                let replace = match best {
                    None => true,
                    Some((best_idx, best_s)) => {
                        abs_idx < best_idx || (abs_idx == best_idx && stop.len() > best_s.len())
                    }
                };
                if replace {
                    best = Some((abs_idx, stop.as_str()));
                }
            }
        }
        best.map(|(idx, s)| (idx, s.to_string()))
    }

    /// Push raw decoded bytes for the next token.
    ///
    /// Returns `(safe_chunk_to_emit_now, stopped)`.
    pub fn push_bytes(&mut self, bytes: &[u8]) -> (String, bool) {
        if self.matched_stop.is_some() {
            return (String::new(), true);
        }
        self.pending_bytes.extend_from_slice(bytes);
        self.flush_valid_utf8();

        if let Some((cut_idx, stop_str)) = self.find_earliest_stop() {
            self.text_buf.truncate(cut_idx);
            self.pending_bytes.clear();
            let emit = self.text_buf[self.emitted_bytes..].to_string();
            self.emitted_bytes = self.text_buf.len();
            self.matched_stop = Some(stop_str);
            return (emit, true);
        }

        let holdback = self.max_stop_bytes.saturating_sub(1);
        let mut safe_end = self.text_buf.len().saturating_sub(holdback);
        if safe_end <= self.emitted_bytes {
            return (String::new(), false);
        }
        while safe_end > self.emitted_bytes && !self.text_buf.is_char_boundary(safe_end) {
            safe_end -= 1;
        }
        if safe_end <= self.emitted_bytes {
            return (String::new(), false);
        }
        let emit = self.text_buf[self.emitted_bytes..safe_end].to_string();
        self.emitted_bytes = safe_end;
        (emit, false)
    }

    /// Finalize generation and emit all remaining held-back text.
    pub fn finish(&mut self) -> String {
        if self.matched_stop.is_some() {
            return String::new();
        }
        if !self.pending_bytes.is_empty() {
            let lossy = String::from_utf8_lossy(&self.pending_bytes).into_owned();
            self.text_buf.push_str(&lossy);
            self.pending_bytes.clear();
            if let Some((cut_idx, stop_str)) = self.find_earliest_stop() {
                self.text_buf.truncate(cut_idx);
                self.matched_stop = Some(stop_str);
            }
        }
        let emit = self.text_buf[self.emitted_bytes..].to_string();
        self.emitted_bytes = self.text_buf.len();
        emit
    }
}

/// Per-turn summary returned inside [`InferRwkv7ChatSummary`].
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct InferRwkv7ChatTurn {
    pub user_input: String,
    pub formatted_prompt: String,
    pub prefill_tokens: usize,
    pub generated_tokens: Vec<usize>,
    pub assistant_text: String,
    pub matched_stop: Option<String>,
    pub tok_per_sec: f64,
    pub fire_rate: f32,
    pub eff_ops: f32,
    pub state_mb: f64,
    pub nan_count: usize,
}

/// Session summary returned by [`run_infer_rwkv7_chat_with_io`].
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct InferRwkv7ChatSummary {
    pub turns: Vec<InferRwkv7ChatTurn>,
    pub resets: usize,
    pub state_bytes_fp32: usize,
    pub state_bytes_fp16: usize,
}

/// Summary returned by [`run_infer_rwkv7`] for programmatic callers & tests.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct InferRwkv7Result {
    pub prompt_tokens: Vec<usize>,
    pub generated_tokens: Vec<usize>,
    pub generated_text: String,
    pub tok_per_sec: f64,
    pub fire_rate: f32,
    pub w_zero: f32,
    pub eff_ops: f32,
    pub state_bytes_fp32: usize,
    pub state_bytes_fp16: usize,
    pub nan_count: usize,
}

/// Parse `<start>..<end>` layer range (e.g. `2..30`).
pub fn parse_layer_range(spec: &str) -> Result<(usize, usize)> {
    let trimmed = spec.trim();
    let (start_s, end_s) = trimmed
        .split_once("..")
        .ok_or_else(|| anyhow!("invalid --att-ternary-layers '{spec}': expected '<start>..<end>' (e.g. '2..30')"))?;
    let start: usize = start_s
        .trim()
        .parse()
        .with_context(|| format!("invalid start layer in --att-ternary-layers '{spec}'"))?;
    let end: usize = end_s
        .trim()
        .parse()
        .with_context(|| format!("invalid end layer in --att-ternary-layers '{spec}'"))?;
    if start >= end {
        bail!(
            "invalid --att-ternary-layers '{spec}': start ({start}) must be < end ({end})"
        );
    }
    Ok((start, end))
}

/// Minimal byte-trie node for greedy longest-match RWKV World tokenization.
#[derive(Default)]
struct ByteTrieNode {
    children: HashMap<u8, usize>,
    token_id: Option<usize>,
}

/// RWKV World vocabulary tokenizer with clean UTF-8 byte fallback.
pub struct RwkvWorldTokenizer {
    vocab_size: usize,
    id_to_bytes: HashMap<usize, Vec<u8>>,
    trie: Vec<ByteTrieNode>,
    is_byte_fallback: bool,
    tokenizer_id: String,
}

impl RwkvWorldTokenizer {
    /// Construct a UTF-8 byte / modulo-`vocab_size` fallback tokenizer.
    pub fn byte_fallback(vocab_size: usize) -> Self {
        Self {
            vocab_size: vocab_size.max(1),
            id_to_bytes: HashMap::new(),
            trie: Vec::new(),
            is_byte_fallback: true,
            tokenizer_id: format!("utf8-byte-fallback(v={})", vocab_size.max(1)),
        }
    }

    /// Load an RWKV World vocabulary from `.json` or `.txt`, or return byte fallback if `None`.
    pub fn from_optional_path(path: Option<&Path>, vocab_size: usize) -> Result<Self> {
        let Some(p) = path else {
            return Ok(Self::byte_fallback(vocab_size));
        };
        let raw = fs::read_to_string(p)
            .with_context(|| format!("failed to read vocab file '{}'", p.display()))?;
        let mut id_to_bytes: HashMap<usize, Vec<u8>> = HashMap::new();

        let is_json = p
            .extension()
            .and_then(|e| e.to_str())
            .is_some_and(|e| e.eq_ignore_ascii_case("json"))
            || raw.trim_start().starts_with('{');

        if is_json {
            let val: serde_json::Value = serde_json::from_str(&raw)
                .with_context(|| format!("failed to parse JSON vocab '{}'", p.display()))?;
            // Support:
            // 1) { "1": "a", "2": "b", ... } (id -> token)
            // 2) { "a": 1, "b": 2, ... } (token -> id)
            // 3) HuggingFace tokenizer.json { "model": { "vocab": { "tok": id } } }
            if let Some(hf_vocab) = val
                .get("model")
                .and_then(|m| m.get("vocab"))
                .and_then(|v| v.as_object())
            {
                for (tok, id_v) in hf_vocab {
                    if let Some(id) = id_v.as_u64() {
                        id_to_bytes.insert(id as usize, tok.as_bytes().to_vec());
                    }
                }
            } else if let Some(obj) = val.as_object() {
                for (k, v) in obj {
                    if let (Ok(id), Some(tok_str)) = (k.parse::<usize>(), v.as_str()) {
                        id_to_bytes.insert(id, tok_str.as_bytes().to_vec());
                    } else if let Some(id) = v.as_u64() {
                        id_to_bytes.insert(id as usize, k.as_bytes().to_vec());
                    }
                }
            }
        } else {
            // Standard `rwkv_vocab_v20230424.txt` line format:
            // `<id> <python-literal> <byte_len>`
            for line in raw.lines() {
                let line = line.trim();
                if line.is_empty() {
                    continue;
                }
                let Some((id_str, rest)) = line.split_once(' ') else {
                    continue;
                };
                let Ok(id) = id_str.parse::<usize>() else {
                    continue;
                };
                let Some((lit_part, _len_part)) = rest.rsplit_once(' ') else {
                    continue;
                };
                if let Some(bytes) = parse_python_vocab_literal(lit_part.trim()) {
                    id_to_bytes.insert(id, bytes);
                }
            }
        }

        if id_to_bytes.is_empty() {
            bail!(
                "vocab file '{}' contained 0 parseable entries",
                p.display()
            );
        }

        let mut trie = vec![ByteTrieNode::default()];
        for (&id, bytes) in &id_to_bytes {
            if id >= vocab_size || bytes.is_empty() {
                continue;
            }
            let mut node = 0usize;
            for &b in bytes {
                let next = if let Some(&existing) = trie[node].children.get(&b) {
                    existing
                } else {
                    let new_idx = trie.len();
                    trie.push(ByteTrieNode::default());
                    trie[node].children.insert(b, new_idx);
                    new_idx
                };
                node = next;
            }
            trie[node].token_id = Some(id);
        }

        let file_name = p
            .file_name()
            .and_then(|s| s.to_str())
            .unwrap_or("rwkv_world_vocab")
            .to_string();

        Ok(Self {
            vocab_size: vocab_size.max(1),
            id_to_bytes,
            trie,
            is_byte_fallback: false,
            tokenizer_id: file_name,
        })
    }

    pub fn tokenizer_id(&self) -> &str {
        &self.tokenizer_id
    }

    pub fn is_byte_fallback(&self) -> bool {
        self.is_byte_fallback
    }

    /// Whether `tok` is the RWKV World `<|endoftext|>` EOS token (`0` when using a
    /// loaded vocabulary that does not assign literal bytes to token `0`).
    pub fn is_eos_token(&self, tok: usize) -> bool {
        !self.is_byte_fallback && tok == 0 && !self.id_to_bytes.contains_key(&0)
    }

    /// Append the raw UTF-8/byte sequence for a single token to `out`.
    pub fn extend_token_bytes(&self, token: usize, out: &mut Vec<u8>) {
        if self.is_byte_fallback {
            out.push((token % 256) as u8);
        } else if let Some(bs) = self.id_to_bytes.get(&token) {
            out.extend_from_slice(bs);
        } else {
            out.push((token % 256) as u8);
        }
    }

    /// Return the raw byte sequence for a single token.
    pub fn token_bytes(&self, token: usize) -> Vec<u8> {
        let mut out = Vec::new();
        self.extend_token_bytes(token, &mut out);
        out
    }

    pub fn encode(&self, text: &str) -> Vec<usize> {
        let bytes = text.as_bytes();
        if self.is_byte_fallback || self.trie.is_empty() {
            return bytes
                .iter()
                .map(|&b| (b as usize) % self.vocab_size)
                .collect();
        }
        let mut out = Vec::new();
        let mut i = 0usize;
        while i < bytes.len() {
            let mut node = 0usize;
            let mut best_id: Option<usize> = None;
            let mut best_end = i;
            let mut j = i;
            while j < bytes.len() {
                if let Some(&next) = self.trie[node].children.get(&bytes[j]) {
                    node = next;
                    j += 1;
                    if let Some(tid) = self.trie[node].token_id {
                        best_id = Some(tid);
                        best_end = j;
                    }
                } else {
                    break;
                }
            }
            if let Some(tid) = best_id {
                out.push(tid);
                i = best_end;
            } else {
                out.push((bytes[i] as usize) % self.vocab_size);
                i += 1;
            }
        }
        out
    }

    pub fn decode(&self, tokens: &[usize]) -> String {
        if self.is_byte_fallback {
            let bytes: Vec<u8> = tokens.iter().map(|&t| (t % 256) as u8).collect();
            return String::from_utf8_lossy(&bytes).into_owned();
        }
        let mut buf = Vec::new();
        for &t in tokens {
            if let Some(bs) = self.id_to_bytes.get(&t) {
                buf.extend_from_slice(bs);
            } else {
                buf.push((t % 256) as u8);
            }
        }
        String::from_utf8_lossy(&buf).into_owned()
    }
}

/// Parse a simple Python string/bytes literal as found in `rwkv_vocab_v20230424.txt`.
fn parse_python_vocab_literal(lit: &str) -> Option<Vec<u8>> {
    let (is_bytes, inner_with_quotes) = if let Some(rest) = lit.strip_prefix('b') {
        (true, rest)
    } else {
        (false, lit)
    };
    let quote = inner_with_quotes.chars().next()?;
    if (quote != '\'' && quote != '"') || !inner_with_quotes.ends_with(quote) || inner_with_quotes.len() < 2 {
        return None;
    }
    let body = &inner_with_quotes[1..inner_with_quotes.len() - 1];
    let mut out = Vec::with_capacity(body.len());
    let mut chars = body.chars().peekable();
    while let Some(c) = chars.next() {
        if c != '\\' {
            if is_bytes {
                out.push(c as u8);
            } else {
                let mut utf8 = [0u8; 4];
                out.extend_from_slice(c.encode_utf8(&mut utf8).as_bytes());
            }
            continue;
        }
        match chars.next()? {
            'n' => out.push(b'\n'),
            'r' => out.push(b'\r'),
            't' => out.push(b'\t'),
            '\\' => out.push(b'\\'),
            '\'' => out.push(b'\''),
            '"' => out.push(b'"'),
            '0' => out.push(0),
            'x' => {
                let h1 = chars.next()?;
                let h2 = chars.next()?;
                let hex = format!("{h1}{h2}");
                let val = u8::from_str_radix(&hex, 16).ok()?;
                out.push(val);
            }
            'u' => {
                let mut hex = String::with_capacity(4);
                for _ in 0..4 {
                    hex.push(chars.next()?);
                }
                let cp = u32::from_str_radix(&hex, 16).ok()?;
                let ch = char::from_u32(cp)?;
                let mut utf8 = [0u8; 4];
                out.extend_from_slice(ch.encode_utf8(&mut utf8).as_bytes());
            }
            other => {
                let mut utf8 = [0u8; 4];
                out.extend_from_slice(other.encode_utf8(&mut utf8).as_bytes());
            }
        }
    }
    Some(out)
}

/// Extract text from a JSONL line (supports `text`, `prompt`, `content` keys).
fn extract_jsonl_text(line: &str) -> Result<Option<String>> {
    let val: serde_json::Value = serde_json::from_str(line)
        .with_context(|| "invalid JSON object in calibration .jsonl")?;
    let Some(obj) = val.as_object() else {
        return Ok(None);
    };
    for key in ["text", "prompt", "content"] {
        if let Some(s) = obj.get(key).and_then(|v| v.as_str())
            && !s.trim().is_empty()
        {
            return Ok(Some(s.to_string()));
        }
    }
    Ok(None)
}

/// Load calibration token sequences from `.jsonl` / `.txt` (or synthetic fallback when omitted).
pub fn load_calib_sequences(
    calib_path: Option<&Path>,
    tokenizer: &RwkvWorldTokenizer,
    calib_samples: usize,
    calib_seq_len: usize,
    vocab_size: usize,
) -> Result<Vec<Vec<usize>>> {
    if calib_samples == 0 {
        bail!("--calib-samples must be >= 1");
    }
    if calib_seq_len < 2 {
        bail!("--calib-seq-len must be >= 2");
    }

    let Some(path) = calib_path else {
        let n_seqs = calib_samples.clamp(2, 16);
        let seq_len = calib_seq_len.clamp(4, 32);
        let mut seqs = Vec::with_capacity(n_seqs);
        for s in 0..n_seqs {
            let mut seq = Vec::with_capacity(seq_len);
            for t in 0..seq_len {
                let tok = (s * 31 + t * 7 + 32) % vocab_size.max(1);
                seq.push(tok);
            }
            seqs.push(seq);
        }
        return Ok(seqs);
    };

    let file = File::open(path)
        .with_context(|| format!("failed to open calibration file '{}'", path.display()))?;
    let reader = BufReader::new(file);
    let is_jsonl = path
        .extension()
        .and_then(|e| e.to_str())
        .is_some_and(|e| e.eq_ignore_ascii_case("jsonl"));

    let mut sequences: Vec<Vec<usize>> = Vec::new();
    let mut all_tokens_fallback: Vec<usize> = Vec::new();

    for line_res in reader.lines() {
        let line = line_res
            .with_context(|| format!("failed reading calibration file '{}'", path.display()))?;
        let trimmed = line.trim();
        if trimmed.is_empty() {
            continue;
        }
        let text = if is_jsonl || trimmed.starts_with('{') {
            match extract_jsonl_text(trimmed) {
                Ok(Some(t)) => t,
                Ok(None) => continue,
                Err(_) if !is_jsonl => trimmed.to_string(),
                Err(e) => return Err(e),
            }
        } else {
            trimmed.to_string()
        };

        let mut toks = tokenizer.encode(&text);
        if toks.len() >= 2 {
            if toks.len() > calib_seq_len {
                toks.truncate(calib_seq_len);
            }
            all_tokens_fallback.extend_from_slice(&toks);
            sequences.push(toks);
            if sequences.len() >= calib_samples {
                break;
            }
        } else {
            all_tokens_fallback.extend_from_slice(&toks);
        }
    }

    // If a plain text file had very few long lines, chunk the token stream cleanly
    if sequences.is_empty() && all_tokens_fallback.len() >= 2 {
        for chunk in all_tokens_fallback.chunks(calib_seq_len) {
            if chunk.len() >= 2 {
                sequences.push(chunk.to_vec());
                if sequences.len() >= calib_samples {
                    break;
                }
            }
        }
    }

    if sequences.is_empty() {
        bail!(
            "calibration file '{}' yielded 0 valid sequences (need at least 2 tokens)",
            path.display()
        );
    }

    Ok(sequences)
}

/// Apply Keskar repetition penalty plus RWKV-style presence/frequency penalties in place.
fn apply_rwkv7_penalties(
    logits: &mut [f32],
    recent_all_tokens: &[usize],
    generated_tokens: &[usize],
    repetition_penalty: f32,
    presence_penalty: f32,
    frequency_penalty: f32,
    window: usize,
) {
    let win = window.max(1);
    if repetition_penalty > 1.0 {
        let start = recent_all_tokens.len().saturating_sub(win);
        let mut seen = std::collections::HashSet::with_capacity(recent_all_tokens.len() - start);
        for &tok in &recent_all_tokens[start..] {
            if tok < logits.len() && seen.insert(tok) {
                let v = &mut logits[tok];
                if *v > 0.0 {
                    *v /= repetition_penalty;
                } else {
                    *v *= repetition_penalty;
                }
            }
        }
    }
    if presence_penalty > 0.0 || frequency_penalty > 0.0 {
        let start = generated_tokens.len().saturating_sub(win);
        let mut counts: HashMap<usize, u32> = HashMap::new();
        for &tok in &generated_tokens[start..] {
            if tok < logits.len() {
                *counts.entry(tok).or_insert(0) += 1;
            }
        }
        for (tok, cnt) in counts {
            logits[tok] -= presence_penalty + frequency_penalty * (cnt as f32);
        }
    }
}

/// Sample next token from logits (`temperature <= 0.0` = deterministic greedy argmax).
fn sample_token_from_logits(
    logits: &[f32],
    temperature: f32,
    top_k: usize,
    top_p: f32,
    min_p: f32,
    rng: &mut StdRng,
) -> Result<(usize, usize)> {
    if logits.is_empty() {
        bail!("model produced empty logits vector");
    }
    let nan_count = logits.iter().filter(|x| !x.is_finite()).count();
    if nan_count > 0 {
        bail!("detected {nan_count} non-finite logits during RWKV-7 inference");
    }

    if temperature <= 0.0 {
        let mut best_idx = 0usize;
        let mut best_val = f32::NEG_INFINITY;
        for (idx, &v) in logits.iter().enumerate() {
            if v > best_val {
                best_val = v;
                best_idx = idx;
            }
        }
        return Ok((best_idx, 0));
    }

    let inv_temp = 1.0 / temperature;
    let mut pairs: Vec<(usize, f32)> = logits
        .iter()
        .enumerate()
        .map(|(i, &v)| (i, v * inv_temp))
        .collect();
    if top_k > 0 && top_k < pairs.len() {
        pairs.select_nth_unstable_by(top_k, |a, b| b.1.total_cmp(&a.1));
        pairs.truncate(top_k);
    }
    pairs.sort_unstable_by(|a, b| b.1.total_cmp(&a.1));
    let max_logit = pairs[0].1;
    let mut probs: Vec<f64> = Vec::with_capacity(pairs.len());
    let mut sum = 0.0f64;
    for &(_, v) in &pairs {
        let p = ((v - max_logit) as f64).exp();
        probs.push(p);
        sum += p;
    }
    if sum <= 0.0 || !sum.is_finite() {
        return Ok((pairs[0].0, 0));
    }

    // Apply min-p and/or top-p truncation on sorted probabilities (always keeping top-1)
    let mut keep = pairs.len();
    if min_p > 0.0 {
        let thresh = probs[0] * (min_p as f64);
        keep = probs.iter().take_while(|&&p| p >= thresh).count().max(1);
    }
    if top_p > 0.0 && top_p < 1.0 {
        let target = sum * (top_p as f64);
        let mut cum = 0.0f64;
        let mut p_keep = 0usize;
        for &p in &probs[..keep] {
            cum += p;
            p_keep += 1;
            if cum >= target {
                break;
            }
        }
        keep = p_keep.max(1);
    }
    let kept_sum: f64 = probs[..keep].iter().sum();
    let r: f64 = rng.random::<f64>() * kept_sum;
    let mut acc = 0.0f64;
    for i in 0..keep {
        acc += probs[i];
        if r <= acc {
            return Ok((pairs[i].0, 0));
        }
    }
    Ok((pairs[keep - 1].0, 0))
}

/// Core implementation of `snn-cli convert-rwkv7`.
pub fn run_convert_rwkv7(args: &ConvertRwkv7Args) -> Result<Rwkv7ConvertReport> {
    let quant_scope = Rwkv7QuantScope::from_str_opt(&args.quant_scope).ok_or_else(|| {
        anyhow!(
            "invalid --quant-scope '{}' (expected ffn-ternary | full-ternary | hybrid)",
            args.quant_scope
        )
    })?;
    let spike_mode = Rwkv7SpikeMode::from_str_opt(&args.spike_mode).ok_or_else(|| {
        anyhow!(
            "invalid --spike-mode '{}' (expected isn2 | bipolar | relu2)",
            args.spike_mode
        )
    })?;
    if !matches!(args.hadamard_block_size, 0 | 64 | 128) {
        bail!(
            "invalid --hadamard-block-size {} (expected 0, 64, or 128)",
            args.hadamard_block_size
        );
    }
    if !(0.0..=1.0).contains(&args.smooth_alpha) || !args.smooth_alpha.is_finite() {
        bail!(
            "invalid --smooth-alpha {} (expected finite value in [0.0, 1.0])",
            args.smooth_alpha
        );
    }
    if !args.fallback_cos_sim.is_finite() || !(0.0..=1.0).contains(&args.fallback_cos_sim) {
        bail!(
            "invalid --fallback-cos-sim {} (expected finite value in [0.0, 1.0])",
            args.fallback_cos_sim
        );
    }
    let att_ternary_layers = match args.att_ternary_layers.as_deref() {
        Some(spec) => Some(parse_layer_range(spec)?),
        None => None,
    };
    if let Some(0) = args.threads {
        bail!("--threads must be >= 1");
    }

    // Peek architecture metadata from the input `.safetensors` header (zero tensor load)
    let reader = LazySafetensorsReader::open(&args.input)
        .map_err(|e| anyhow!("failed to open input safetensors '{}': {e}", args.input.display()))?;
    let detected_cfg = reader
        .detect_rwkv7_config()
        .map_err(|e| anyhow!("failed to detect RWKV-7 config from '{}': {e}", args.input.display()))?;

    let tokenizer =
        RwkvWorldTokenizer::from_optional_path(args.vocab.as_deref(), detected_cfg.vocab_size)?;
    let calib_sequences = load_calib_sequences(
        args.calib_data.as_deref(),
        &tokenizer,
        args.calib_samples,
        args.calib_seq_len,
        detected_cfg.vocab_size,
    )?;

    let cfg = Rwkv7ConvertConfig {
        input_path: args.input.clone(),
        output_path: args.output.clone(),
        report_path: args.report.clone(),
        quant_scope,
        att_ternary_layers,
        fallback_cos_sim: args.fallback_cos_sim,
        spike_mode,
        smooth_alpha: args.smooth_alpha,
        hadamard_block_size: args.hadamard_block_size,
        lm_head_int8: args.lm_head_int8_enabled(),
        threads: args.resolved_threads(),
        tokenizer_id: tokenizer.tokenizer_id().to_string(),
        export_latent_ckpt: args.export_latent_ckpt.clone(),
        ..Rwkv7ConvertConfig::default()
    };

    if let Some(parent) = args.output.parent()
        && !parent.as_os_str().is_empty()
    {
        fs::create_dir_all(parent)
            .with_context(|| format!("failed to create output directory '{}'", parent.display()))?;
    }
    if let Some(report_path) = args.report.as_deref()
        && let Some(parent) = report_path.parent()
        && !parent.as_os_str().is_empty()
    {
        fs::create_dir_all(parent)
            .with_context(|| format!("failed to create report directory '{}'", parent.display()))?;
    }

    let report = Rwkv7Converter::convert_streaming(&cfg, &calib_sequences)
        .map_err(|e| anyhow!("RWKV-7 PTQ conversion failed: {e}"))?;

    println!(
        "[convert-rwkv7] output={} | scope={} spike={} lm_head_int8={} hadamard={} | \
         L={} D={} D_ffn={} H={}x{} V={} | snnp={:.2} MiB ({:.2}x) | \
         fp_ppl={:.3} quant_ppl={:.3} delta_ppl={:+.3} ({:+.2}%) | fallback_layers={:?} | eff_ops={:.4}",
        args.output.display(),
        quant_scope.as_str(),
        spike_mode.as_str(),
        cfg.lm_head_int8,
        cfg.hadamard_block_size,
        detected_cfg.n_layers,
        detected_cfg.d_model,
        detected_cfg.d_ffn,
        detected_cfg.n_heads,
        detected_cfg.head_size,
        detected_cfg.vocab_size,
        report.output_bytes as f64 / (1024.0 * 1024.0),
        report.compression_ratio,
        report.fp_ppl,
        report.quant_ppl,
        report.delta_ppl,
        report.rel_delta_ppl_pct,
        report.fallback_layers,
        report.avg_eff_ops,
    );

    Ok(report)
}

fn validate_infer_rwkv7_args(args: &InferRwkv7Args) -> Result<()> {
    if let Some(0) = args.threads {
        bail!("--threads must be >= 1");
    }
    if !args.temperature.is_finite() || args.temperature < 0.0 {
        bail!("--temperature must be finite and >= 0.0");
    }
    if !args.repetition_penalty.is_finite() || args.repetition_penalty < 1.0 {
        bail!("--repetition-penalty must be finite and >= 1.0");
    }
    if !args.presence_penalty.is_finite() || args.presence_penalty < 0.0 {
        bail!("--presence-penalty must be finite and >= 0.0");
    }
    if !args.frequency_penalty.is_finite() || args.frequency_penalty < 0.0 {
        bail!("--frequency-penalty must be finite and >= 0.0");
    }
    if !args.top_p.is_finite() || args.top_p <= 0.0 || args.top_p > 1.0 {
        bail!("--top-p must be finite and in (0.0, 1.0]");
    }
    if !args.min_p.is_finite() || !(0.0..1.0).contains(&args.min_p) {
        bail!("--min-p must be finite and in [0.0, 1.0)");
    }
    Ok(())
}

/// Read one line from `reader` with lossy UTF-8 decoding (safe for non-UTF8 piped input).
fn read_line_lossy<R: BufRead>(reader: &mut R, raw_buf: &mut Vec<u8>) -> Result<Option<String>> {
    raw_buf.clear();
    let n = reader
        .read_until(b'\n', raw_buf)
        .context("failed to read chat input line")?;
    if n == 0 {
        return Ok(None);
    }
    while matches!(raw_buf.last(), Some(b'\n' | b'\r')) {
        raw_buf.pop();
    }
    Ok(Some(String::from_utf8_lossy(raw_buf).into_owned()))
}

/// Core implementation of `snn-cli infer-rwkv7` (single-shot mode).
pub fn run_infer_rwkv7(args: &InferRwkv7Args) -> Result<InferRwkv7Result> {
    validate_infer_rwkv7_args(args)?;

    let threads = args.resolved_threads();
    let engine = Rwkv7InferenceEngine::load(&args.snnp, threads)
        .map_err(|e| anyhow!("failed to load SNNP0003 '{}': {e}", args.snnp.display()))?;
    let hdr = engine.header().clone();
    let tokenizer = RwkvWorldTokenizer::from_optional_path(args.vocab.as_deref(), hdr.vocab_size)?;

    let effective_prompt = format_rwkv7_single_prompt(&args.prompt, args.no_think);
    let mut prompt_tokens = tokenizer.encode(&effective_prompt);
    if prompt_tokens.is_empty() {
        prompt_tokens.push(0);
    }

    let mut state = engine.init_state();
    let state_bytes_fp32 = state.state_bytes();
    let state_bytes_fp16 = state.state_bytes_fp16();

    let mut last_logits = Vec::new();
    let mut fire_sum = 0.0f64;
    let mut w_zero_sum = 0.0f64;
    let mut eff_ops_sum = 0.0f64;
    let mut metric_steps = 0usize;
    let mut total_nans = 0usize;

    let mut record_metrics = |m: Rwkv7StepMetrics| {
        fire_sum += m.fire_rate as f64;
        w_zero_sum += m.w_zero as f64;
        eff_ops_sum += m.eff_ops as f64;
        metric_steps += 1;
    };

    // Prefill prompt tokens
    for &tok in &prompt_tokens {
        let (logits, m) = engine.forward_step(tok, &mut state);
        total_nans += logits.iter().filter(|x| !x.is_finite()).count();
        record_metrics(m);
        last_logits = logits;
    }

    // Autoregressive decode with optional `--stop` sequence holdback & exact truncation
    let stop_seqs = args.resolved_stop_sequences();
    let mut stop_decoder = StopStreamDecoder::new(stop_seqs);
    let mut rng = StdRng::seed_from_u64(args.seed);
    let mut generated_tokens = Vec::with_capacity(args.max_tokens);
    let mut all_tokens = prompt_tokens.clone();
    let mut tok_bytes = Vec::new();
    let decode_start = Instant::now();
    for _ in 0..args.max_tokens {
        if args.repetition_penalty > 1.0
            || args.presence_penalty > 0.0
            || args.frequency_penalty > 0.0
        {
            apply_rwkv7_penalties(
                &mut last_logits,
                &all_tokens,
                &generated_tokens,
                args.repetition_penalty,
                args.presence_penalty,
                args.frequency_penalty,
                args.penalty_window,
            );
        }
        let (next_tok, nans) = sample_token_from_logits(
            &last_logits,
            args.temperature,
            args.top_k,
            args.top_p,
            args.min_p,
            &mut rng,
        )?;
        total_nans += nans;

        tok_bytes.clear();
        tokenizer.extend_token_bytes(next_tok, &mut tok_bytes);
        let (_chunk, stopped) = stop_decoder.push_bytes(&tok_bytes);
        if stopped {
            break;
        }

        generated_tokens.push(next_tok);
        all_tokens.push(next_tok);
        let (logits, m) = engine.forward_step(next_tok, &mut state);
        total_nans += logits.iter().filter(|x| !x.is_finite()).count();
        record_metrics(m);
        last_logits = logits;
    }
    let _ = stop_decoder.finish();
    let decode_secs = decode_start.elapsed().as_secs_f64();
    let tok_per_sec = if generated_tokens.is_empty() || decode_secs <= 0.0 {
        0.0
    } else {
        generated_tokens.len() as f64 / decode_secs
    };

    let denom = metric_steps.max(1) as f64;
    let fire_rate = (fire_sum / denom) as f32;
    let w_zero = (w_zero_sum / denom) as f32;
    let eff_ops = (eff_ops_sum / denom) as f32;
    let generated_text = stop_decoder.output().to_string();

    println!(
        "[infer-rwkv7] arch={} L={} D={} D_ffn={} H={}x{} V={} | quant_scope={} spike_mode={} \
         lm_head_int8={} hadamard={} | O(1)_state={} B (fp16={} B)",
        hdr.arch_kind,
        hdr.n_layers,
        hdr.d_model,
        hdr.d_ffn,
        hdr.n_heads,
        hdr.head_size,
        hdr.vocab_size,
        hdr.quant_scope.as_str(),
        hdr.spike_mode.as_str(),
        hdr.lm_head_int8,
        hdr.hadamard_block_size,
        state_bytes_fp32,
        state_bytes_fp16,
    );
    println!("generated: {generated_text}");
    println!(
        "metrics: tok/s={tok_per_sec:.2} fire_rate={fire_rate:.4} w_zero={w_zero:.4} eff_ops={eff_ops:.4}"
    );

    Ok(InferRwkv7Result {
        prompt_tokens,
        generated_tokens,
        generated_text,
        tok_per_sec,
        fire_rate,
        w_zero,
        eff_ops,
        state_bytes_fp32,
        state_bytes_fp16,
        nan_count: total_nans,
    })
}

/// Interactive multi-turn chat mode for `snn-cli infer-rwkv7 --chat` using stdin/stdout.
pub fn run_infer_rwkv7_chat(args: &InferRwkv7Args) -> Result<InferRwkv7ChatSummary> {
    let interactive = io::stdin().is_terminal();
    let stdin = io::stdin();
    let stdout = io::stdout();
    let mut reader = stdin.lock();
    let mut writer = stdout.lock();
    run_infer_rwkv7_chat_with_io(args, &mut reader, &mut writer, interactive)
}

/// Testable core for `snn-cli infer-rwkv7 --chat` preserving the `O(1)` `Rwkv7State` across turns.
pub fn run_infer_rwkv7_chat_with_io<R: BufRead, W: Write>(
    args: &InferRwkv7Args,
    reader: &mut R,
    writer: &mut W,
    interactive: bool,
) -> Result<InferRwkv7ChatSummary> {
    validate_infer_rwkv7_args(args)?;

    let threads = args.resolved_threads();
    let engine = Rwkv7InferenceEngine::load(&args.snnp, threads)
        .map_err(|e| anyhow!("failed to load SNNP0003 '{}': {e}", args.snnp.display()))?;
    let hdr = engine.header().clone();
    let tokenizer = RwkvWorldTokenizer::from_optional_path(args.vocab.as_deref(), hdr.vocab_size)?;

    let mut state = engine.init_state();
    let state_bytes_fp32 = state.state_bytes();
    let state_bytes_fp16 = state.state_bytes_fp16();
    let state_mb = state_bytes_fp32 as f64 / (1024.0 * 1024.0);
    let stop_seqs = args.resolved_stop_sequences();

    writeln!(
        writer,
        "[infer-rwkv7 chat] arch={} L={} D={} D_ffn={} H={}x{} V={} | quant_scope={} spike_mode={} \
         lm_head_int8={} hadamard={} | O(1)_state={state_mb:.2} MiB ({state_bytes_fp32} B fp32, \
         {state_bytes_fp16} B fp16) | no_think={} | stops={:?}",
        hdr.arch_kind,
        hdr.n_layers,
        hdr.d_model,
        hdr.d_ffn,
        hdr.n_heads,
        hdr.head_size,
        hdr.vocab_size,
        hdr.quant_scope.as_str(),
        hdr.spike_mode.as_str(),
        hdr.lm_head_int8,
        hdr.hadamard_block_size,
        args.no_think,
        stop_seqs,
    )?;
    writeln!(writer, "Commands: /reset, /stats, /quit, /exit")?;
    writer.flush()?;

    let mut rng = StdRng::seed_from_u64(args.seed);
    let mut raw_buf = Vec::new();
    let mut turns: Vec<InferRwkv7ChatTurn> = Vec::new();
    let mut resets = 0usize;
    let mut has_history = false;
    let mut last_fed_tail = String::new();
    let mut all_tokens: Vec<usize> = Vec::new();
    let mut total_prefill_tokens = 0usize;
    let mut total_gen_tokens = 0usize;
    let mut total_decode_secs = 0.0f64;
    let mut total_fire_sum = 0.0f64;
    let mut total_eff_ops_sum = 0.0f64;
    let mut total_metric_steps = 0usize;
    let mut tok_bytes = Vec::new();

    loop {
        if interactive {
            write!(writer, "User> ")?;
            writer.flush()?;
        }
        let Some(user_input) = read_line_lossy(reader, &mut raw_buf)? else {
            break;
        };
        let trimmed = user_input.trim();
        if trimmed.is_empty() {
            continue;
        }
        if trimmed == "/quit" || trimmed == "/exit" {
            break;
        }
        if trimmed == "/reset" {
            state.reset();
            has_history = false;
            last_fed_tail.clear();
            all_tokens.clear();
            resets += 1;
            writeln!(
                writer,
                "[state reset | state_mb={state_mb:.2} ({state_bytes_fp32} B fp32, {state_bytes_fp16} B fp16)]"
            )?;
            writer.flush()?;
            continue;
        }
        if trimmed == "/stats" {
            let avg_tps = if total_gen_tokens == 0 || total_decode_secs <= 0.0 {
                0.0
            } else {
                total_gen_tokens as f64 / total_decode_secs
            };
            let denom = total_metric_steps.max(1) as f64;
            let avg_fire = total_fire_sum / denom;
            let avg_eff = total_eff_ops_sum / denom;
            writeln!(
                writer,
                "[stats] turns={} resets={} prefill_tokens={} gen_tokens={} avg_tok/s={avg_tps:.2} \
                 avg_fire_rate={avg_fire:.4} avg_eff_ops={avg_eff:.4} state_mb={state_mb:.2} \
                 ({state_bytes_fp32} B fp32, {state_bytes_fp16} B fp16)",
                turns.len(),
                resets,
                total_prefill_tokens,
                total_gen_tokens,
            )?;
            writer.flush()?;
            continue;
        }

        // Format incremental user turn preserving O(1) Rwkv7State (zero state reset!)
        let base_turn = format_rwkv7_chat_turn(trimmed, args.no_think);
        let turn_prompt = if !has_history || last_fed_tail.ends_with("\n\n") {
            base_turn
        } else if last_fed_tail.ends_with('\n') {
            format!("\n{base_turn}")
        } else {
            format!("\n\n{base_turn}")
        };

        let mut prefill_tokens = tokenizer.encode(&turn_prompt);
        if prefill_tokens.is_empty() {
            prefill_tokens.push(0);
        }

        let mut turn_fire_sum = 0.0f64;
        let mut turn_eff_ops_sum = 0.0f64;
        let mut turn_metric_steps = 0usize;
        let mut turn_nans = 0usize;
        let mut last_logits = Vec::new();

        for &tok in &prefill_tokens {
            let (logits, m) = engine.forward_step(tok, &mut state);
            turn_nans += logits.iter().filter(|x| !x.is_finite()).count();
            turn_fire_sum += m.fire_rate as f64;
            turn_eff_ops_sum += m.eff_ops as f64;
            turn_metric_steps += 1;
            all_tokens.push(tok);
            last_logits = logits;
        }
        total_prefill_tokens += prefill_tokens.len();

        write!(writer, "Assistant: ")?;
        writer.flush()?;

        let mut stop_decoder = StopStreamDecoder::new(stop_seqs.clone());
        let mut turn_generated_tokens = Vec::with_capacity(args.max_tokens);
        let mut turn_fed_bytes: Vec<u8> = Vec::new();
        let decode_start = Instant::now();

        for _ in 0..args.max_tokens {
            if args.repetition_penalty > 1.0
                || args.presence_penalty > 0.0
                || args.frequency_penalty > 0.0
            {
                apply_rwkv7_penalties(
                    &mut last_logits,
                    &all_tokens,
                    &turn_generated_tokens,
                    args.repetition_penalty,
                    args.presence_penalty,
                    args.frequency_penalty,
                    args.penalty_window,
                );
            }
            let (next_tok, nans) = sample_token_from_logits(
                &last_logits,
                args.temperature,
                args.top_k,
                args.top_p,
                args.min_p,
                &mut rng,
            )?;
            turn_nans += nans;

            if tokenizer.is_eos_token(next_tok) {
                break;
            }

            tok_bytes.clear();
            tokenizer.extend_token_bytes(next_tok, &mut tok_bytes);
            let (chunk, stopped) = stop_decoder.push_bytes(&tok_bytes);
            if !chunk.is_empty() {
                write!(writer, "{chunk}")?;
                writer.flush()?;
            }
            if stopped {
                break;
            }

            turn_generated_tokens.push(next_tok);
            all_tokens.push(next_tok);
            turn_fed_bytes.extend_from_slice(&tok_bytes);

            let (logits, m) = engine.forward_step(next_tok, &mut state);
            turn_nans += logits.iter().filter(|x| !x.is_finite()).count();
            turn_fire_sum += m.fire_rate as f64;
            turn_eff_ops_sum += m.eff_ops as f64;
            turn_metric_steps += 1;
            last_logits = logits;
        }

        let tail_chunk = stop_decoder.finish();
        if !tail_chunk.is_empty() {
            write!(writer, "{tail_chunk}")?;
        }
        writeln!(writer)?;

        let decode_secs = decode_start.elapsed().as_secs_f64();
        let turn_tps = if turn_generated_tokens.is_empty() || decode_secs <= 0.0 {
            0.0
        } else {
            turn_generated_tokens.len() as f64 / decode_secs
        };
        let denom = turn_metric_steps.max(1) as f64;
        let turn_fire_rate = (turn_fire_sum / denom) as f32;
        let turn_eff_ops = (turn_eff_ops_sum / denom) as f32;

        total_gen_tokens += turn_generated_tokens.len();
        total_decode_secs += decode_secs;
        total_fire_sum += turn_fire_sum;
        total_eff_ops_sum += turn_eff_ops_sum;
        total_metric_steps += turn_metric_steps;

        // Keep penalty history bounded to maintain strict O(1) memory across unlimited turns
        let keep_hist = args.penalty_window.max(256);
        if all_tokens.len() > keep_hist {
            let drain_n = all_tokens.len() - keep_hist;
            all_tokens.drain(..drain_n);
        }

        has_history = true;
        if turn_fed_bytes.is_empty() {
            last_fed_tail = turn_prompt
                .chars()
                .rev()
                .take(8)
                .collect::<String>()
                .chars()
                .rev()
                .collect();
        } else {
            let tail_start = turn_fed_bytes.len().saturating_sub(16);
            last_fed_tail = String::from_utf8_lossy(&turn_fed_bytes[tail_start..]).into_owned();
        }

        let turn_idx = turns.len() + 1;
        writeln!(
            writer,
            "[turn {turn_idx} | tok/s={turn_tps:.2} fire_rate={turn_fire_rate:.4} \
             eff_ops={turn_eff_ops:.4} state_mb={state_mb:.2} gen_tokens={}]",
            turn_generated_tokens.len(),
        )?;
        writer.flush()?;

        turns.push(InferRwkv7ChatTurn {
            user_input: trimmed.to_string(),
            formatted_prompt: turn_prompt,
            prefill_tokens: prefill_tokens.len(),
            generated_tokens: turn_generated_tokens,
            assistant_text: stop_decoder.output().to_string(),
            matched_stop: stop_decoder.matched_stop().map(str::to_string),
            tok_per_sec: turn_tps,
            fire_rate: turn_fire_rate,
            eff_ops: turn_eff_ops,
            state_mb,
            nan_count: turn_nans,
        });
    }

    Ok(InferRwkv7ChatSummary {
        turns,
        resets,
        state_bytes_fp32,
        state_bytes_fp16,
    })
}

/// Strip the subcommand token at index 1 while preserving `argv[0]` for `clap::Parser`.
fn strip_subcommand_arg<I, T>(args_iter: I) -> Vec<OsString>
where
    I: IntoIterator<Item = T>,
    T: Into<OsString>,
{
    let mut raw: Vec<OsString> = args_iter.into_iter().map(Into::into).collect();
    if raw.len() >= 2 {
        raw.remove(1);
    }
    raw
}

/// Entry point called from `main.rs` when `argv[1] == "convert-rwkv7"`.
pub fn run_convert_rwkv7_cli<I, T>(args_iter: I) -> Result<()>
where
    I: IntoIterator<Item = T>,
    T: Into<OsString>,
{
    let args = ConvertRwkv7Args::parse_from(strip_subcommand_arg(args_iter));
    let _ = run_convert_rwkv7(&args)?;
    Ok(())
}

/// Entry point called from `main.rs` when `argv[1] == "infer-rwkv7"`.
pub fn run_infer_rwkv7_cli<I, T>(args_iter: I) -> Result<()>
where
    I: IntoIterator<Item = T>,
    T: Into<OsString>,
{
    let args = InferRwkv7Args::parse_from(strip_subcommand_arg(args_iter));
    if args.chat {
        let _ = run_infer_rwkv7_chat(&args)?;
    } else {
        let _ = run_infer_rwkv7(&args)?;
    }
    Ok(())
}

/// Direct `SNNP0003` dispatch helper when a user runs
/// `snn-cli --generate --load-packed <v3.snnp>` or `snn-cli --chat --load-packed <v3.snnp>`.
pub fn run_infer_rwkv7_from_load_packed(args: &CliArgs, snnp_path: &Path) -> Result<()> {
    let infer_args = InferRwkv7Args {
        snnp: snnp_path.to_path_buf(),
        vocab: args.tokenizer.clone(),
        prompt: if args.prompt.is_empty() {
            "Hello".to_string()
        } else {
            args.prompt.clone()
        },
        max_tokens: args.max_tokens,
        temperature: args.temperature,
        top_k: args.top_k,
        top_p: 1.0,
        min_p: 0.0,
        repetition_penalty: args.rep_penalty,
        presence_penalty: 0.0,
        frequency_penalty: 0.0,
        penalty_window: crate::REP_PENALTY_WINDOW,
        seed: args.seed,
        threads: args.threads,
        stop: Vec::new(),
        chat: args.chat,
        no_think: !args.show_think,
    };
    if infer_args.chat {
        let _ = run_infer_rwkv7_chat(&infer_args)?;
    } else {
        let _ = run_infer_rwkv7(&infer_args)?;
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    use snn_model::rwkv7_format::{SNNP_MAGIC_V3, is_snnp_v3_file};
    use snn_model::rwkv7_ptq::write_synthetic_mini_rwkv7_safetensors;
    use std::sync::atomic::{AtomicU64, Ordering};

    static TEST_ID: AtomicU64 = AtomicU64::new(0);

    fn unique_tmp_dir(tag: &str) -> PathBuf {
        let id = TEST_ID.fetch_add(1, Ordering::Relaxed);
        let dir = std::env::temp_dir().join(format!(
            "snn_cli_rwkv7_{tag}_{}_{id}",
            std::process::id()
        ));
        fs::create_dir_all(&dir).expect("create temp test dir");
        dir
    }

    #[test]
    fn convert_rwkv7_stage1_and_stage2_e2e_and_infer_deterministic() {
        let tmp = unique_tmp_dir("e2e");
        let st_path = tmp.join("mini_rwkv7.safetensors");
        let calib_path = tmp.join("calib.jsonl");

        let cfg = write_synthetic_mini_rwkv7_safetensors(&st_path, 42)
            .expect("write synthetic mini rwkv7 safetensors");
        assert_eq!(cfg.n_layers, 2);
        assert_eq!(cfg.d_model, 64);

        let calib_lines = [
            r#"{"text": "Hello neuromorphic RWKV-7 ternary spiking language model."}"#,
            r#"{"prompt": "Spiking neural networks achieve constant O(1) recurrent memory."}"#,
            r#"{"content": "Stage 1 quantizes FFN to 2-bit ternary while keeping attention INT8."}"#,
            r#"{"text": "Stage 2 enables full ternary attention with automatic cosine fallback."}"#,
        ]
        .join("\n");
        fs::write(&calib_path, calib_lines).expect("write calib.jsonl");

        // 1) Stage 1: ffn-ternary
        let stage1_snnp = tmp.join("stage1.snnp");
        let stage1_report_path = tmp.join("stage1_report.json");
        let stage1_args = ConvertRwkv7Args::parse_from([
            "snn-cli",
            "--input",
            st_path.to_str().unwrap(),
            "--calib-data",
            calib_path.to_str().unwrap(),
            "--calib-samples",
            "4",
            "--calib-seq-len",
            "32",
            "--quant-scope",
            "ffn-ternary",
            "--spike-mode",
            "isn2",
            "--smooth-alpha",
            "0.5",
            "--hadamard-block-size",
            "0",
            "--lm-head-int8",
            "--threads",
            "2",
            "--output",
            stage1_snnp.to_str().unwrap(),
            "--report",
            stage1_report_path.to_str().unwrap(),
        ]);
        let r1 = run_convert_rwkv7(&stage1_args).expect("Stage 1 convert-rwkv7 must succeed");
        assert!(is_snnp_v3_file(&stage1_snnp), "Stage 1 output must have SNNP0003 magic");
        let raw_magic1 = fs::read(&stage1_snnp).expect("read stage1 snnp");
        assert_eq!(&raw_magic1[..8], SNNP_MAGIC_V3);
        let parsed_r1: Rwkv7ConvertReport = serde_json::from_str(
            &fs::read_to_string(&stage1_report_path).expect("read stage1 report json"),
        )
        .expect("parse stage1 report json");
        assert_eq!(parsed_r1.layers.len(), 2);
        assert!(r1.fallback_layers.is_empty());

        // 2) Stage 2: full-ternary --fallback-cos-sim 0.96
        let stage2_snnp = tmp.join("stage2.snnp");
        let stage2_report_path = tmp.join("stage2_report.json");
        let stage2_args = ConvertRwkv7Args::parse_from([
            "snn-cli",
            "--input",
            st_path.to_str().unwrap(),
            "--calib-data",
            calib_path.to_str().unwrap(),
            "--calib-samples",
            "4",
            "--calib-seq-len",
            "32",
            "--quant-scope",
            "full-ternary",
            "--fallback-cos-sim",
            "0.96",
            "--spike-mode",
            "isn2",
            "--smooth-alpha",
            "0.5",
            "--lm-head-int8",
            "--threads",
            "2",
            "--output",
            stage2_snnp.to_str().unwrap(),
            "--report",
            stage2_report_path.to_str().unwrap(),
        ]);
        let _r2 = run_convert_rwkv7(&stage2_args).expect("Stage 2 convert-rwkv7 must succeed");
        assert!(is_snnp_v3_file(&stage2_snnp), "Stage 2 output must have SNNP0003 magic");
        let raw_magic2 = fs::read(&stage2_snnp).expect("read stage2 snnp");
        assert_eq!(&raw_magic2[..8], SNNP_MAGIC_V3);
        let parsed_r2: Rwkv7ConvertReport = serde_json::from_str(
            &fs::read_to_string(&stage2_report_path).expect("read stage2 report json"),
        )
        .expect("parse stage2 report json");
        assert_eq!(parsed_r2.layers.len(), 2);

        // 3) Run infer-rwkv7 on BOTH .snnp files and verify non-empty deterministic output with 0 NaNs
        for snnp_path in [&stage1_snnp, &stage2_snnp] {
            let infer_args = InferRwkv7Args::parse_from([
                "snn-cli",
                "--snnp",
                snnp_path.to_str().unwrap(),
                "--prompt",
                "Hello",
                "--max-tokens",
                "16",
                "--temperature",
                "0.0",
                "--top-k",
                "40",
                "--seed",
                "42",
                "--threads",
                "2",
            ]);
            let out_a = run_infer_rwkv7(&infer_args).expect("infer-rwkv7 run A must succeed");
            let out_b = run_infer_rwkv7(&infer_args).expect("infer-rwkv7 run B must succeed");
            assert_eq!(out_a.generated_tokens.len(), 16);
            assert_eq!(out_a.nan_count, 0);
            assert_eq!(out_b.nan_count, 0);
            assert_eq!(
                out_a.generated_tokens, out_b.generated_tokens,
                "greedy infer-rwkv7 must be deterministic"
            );
            assert!(!out_a.generated_text.is_empty());
            assert!(out_a.state_bytes_fp32 > 0);
        }

        let _ = fs::remove_dir_all(&tmp);
    }

    #[test]
    fn convert_rwkv7_cli_subcommand_dispatch_txt_and_synthetic_fallback() {
        let tmp = unique_tmp_dir("cli_dispatch");
        let st_path = tmp.join("mini_rwkv7.safetensors");
        let txt_path = tmp.join("calib.txt");
        let out_snnp = tmp.join("out_hybrid.snnp");
        let report_path = tmp.join("out_hybrid.json");
        let latent_dir = tmp.join("latent_ckpt");

        write_synthetic_mini_rwkv7_safetensors(&st_path, 7)
            .expect("write synthetic mini rwkv7 safetensors");
        fs::write(
            &txt_path,
            "Spiking RWKV-7 plain text calibration line one.\nPlain text line two for hybrid quantization.\n",
        )
        .expect("write calib.txt");

        run_convert_rwkv7_cli([
            "snn-cli",
            "convert-rwkv7",
            "--input",
            st_path.to_str().unwrap(),
            "--calib-data",
            txt_path.to_str().unwrap(),
            "--calib-samples",
            "2",
            "--calib-seq-len",
            "24",
            "--quant-scope",
            "hybrid",
            "--att-ternary-layers",
            "0..1",
            "--fallback-cos-sim",
            "0.96",
            "--spike-mode",
            "bipolar",
            "--smooth-alpha",
            "0.5",
            "--hadamard-block-size",
            "64",
            "--no-lm-head-int8",
            "--threads",
            "2",
            "--output",
            out_snnp.to_str().unwrap(),
            "--report",
            report_path.to_str().unwrap(),
            "--export-latent-ckpt",
            latent_dir.to_str().unwrap(),
        ])
        .expect("run_convert_rwkv7_cli must succeed");

        assert!(is_snnp_v3_file(&out_snnp));
        assert!(report_path.is_file());
        assert!(latent_dir.is_dir());

        run_infer_rwkv7_cli([
            "snn-cli",
            "infer-rwkv7",
            "--snnp",
            out_snnp.to_str().unwrap(),
            "--prompt",
            "Hi",
            "--max-tokens",
            "8",
            "--temperature",
            "0.0",
            "--threads",
            "2",
        ])
        .expect("run_infer_rwkv7_cli must succeed");

        let _ = fs::remove_dir_all(&tmp);
    }

    #[test]
    fn convert_rwkv7_arg_parsers_and_vocab_txt_work() {
        assert_eq!(parse_layer_range("2..30").unwrap(), (2, 30));
        assert!(parse_layer_range("30..2").is_err());
        assert!(parse_layer_range("invalid").is_err());

        let tmp = unique_tmp_dir("vocab");
        let vocab_txt = tmp.join("rwkv_vocab.txt");
        fs::write(&vocab_txt, "1 'a' 1\n2 'ab' 2\n3 '\\n' 1\n4 b'\\x41' 1\n")
            .expect("write mini vocab");
        let tok = RwkvWorldTokenizer::from_optional_path(Some(&vocab_txt), 256)
            .expect("load mini vocab");
        assert_eq!(tok.encode("ab\nA"), vec![2, 3, 4]);
        assert_eq!(tok.decode(&[2, 3, 4]), "ab\nA");
        let _ = fs::remove_dir_all(&tmp);
    }

    #[test]
    fn infer_rwkv7_penalties_and_sampling_work() {
        let mut logits = vec![4.0_f32, -2.0, 3.0, 1.0];
        apply_rwkv7_penalties(&mut logits, &[0, 1, 0], &[0, 0], 2.0, 0.5, 0.25, 16);
        // tok 0: 4.0 / 2.0 - (0.5 + 2*0.25) = 2.0 - 1.0 = 1.0
        // tok 1: -2.0 * 2.0 = -4.0 (not in generated_tokens)
        // tok 2: untouched = 3.0
        assert!((logits[0] - 1.0).abs() < 1e-5, "got {}", logits[0]);
        assert!((logits[1] + 4.0).abs() < 1e-5, "got {}", logits[1]);
        assert!((logits[2] - 3.0).abs() < 1e-5, "got {}", logits[2]);

        let mut rng = StdRng::seed_from_u64(42);
        let (tok, nans) = sample_token_from_logits(&logits, 0.7, 4, 0.8, 0.05, &mut rng).unwrap();
        assert_eq!(nans, 0);
        assert!(tok < logits.len());
    }

    #[test]
    fn stop_sequence_unescape_and_arg_resolution_work() {
        assert_eq!(unescape_stop_sequence(r"\nUser:"), "\nUser:");
        assert_eq!(unescape_stop_sequence(r"\n\nUser:"), "\n\nUser:");
        assert_eq!(unescape_stop_sequence(r"a\tb\r\nc\\d"), "a\tb\r\nc\\d");
        assert_eq!(unescape_stop_sequence("\nUser:"), "\nUser:");
        assert_eq!(unescape_stop_sequence(r"keep\xunknown\"), r"keep\xunknown\");

        // Single-shot defaults to no stops
        let single_default = InferRwkv7Args::parse_from(["snn-cli", "--snnp", "m.snnp"]);
        assert!(single_default.resolved_stop_sequences().is_empty());

        // Single-shot repeatable --stop unescapes and deduplicates
        let single_stops = InferRwkv7Args::parse_from([
            "snn-cli",
            "--snnp",
            "m.snnp",
            "--stop",
            "User:",
            "--stop",
            r"\nUser:",
            "--stop",
            "\nUser:",
            "--stop",
            "",
        ]);
        assert_eq!(
            single_stops.resolved_stop_sequences(),
            vec!["User:".to_string(), "\nUser:".to_string()]
        );

        // --chat automatically enables default chat stops
        let chat_default = InferRwkv7Args::parse_from(["snn-cli", "--snnp", "m.snnp", "--chat"]);
        assert_eq!(
            chat_default.resolved_stop_sequences(),
            vec![
                "\nUser:".to_string(),
                "User:".to_string(),
                "\n\nUser:".to_string()
            ]
        );

        // Explicit --stop overrides default chat stops
        let chat_custom = InferRwkv7Args::parse_from([
            "snn-cli",
            "--snnp",
            "m.snnp",
            "--chat",
            "--stop",
            r"\nEND",
        ]);
        assert_eq!(
            chat_custom.resolved_stop_sequences(),
            vec!["\nEND".to_string()]
        );
    }

    #[test]
    fn no_think_prompt_formatting_works() {
        assert_eq!(
            format_rwkv7_chat_turn("  日本の首都は？  ", false),
            "User: 日本の首都は？\n\nAssistant:"
        );
        assert_eq!(
            format_rwkv7_chat_turn("  日本の首都は？  ", true),
            "User: 日本の首都は？\n\nAssistant: <think>\n</think>\n"
        );
        assert_eq!(
            format_rwkv7_single_prompt("Hello", false),
            "Hello"
        );
        assert_eq!(
            format_rwkv7_single_prompt("Hello", true),
            "User: Hello\n\nAssistant: <think>\n</think>\n"
        );
        assert_eq!(
            format_rwkv7_single_prompt("User: Hello\n\nAssistant:", true),
            "User: Hello\n\nAssistant: <think>\n</think>\n"
        );
        assert_eq!(
            format_rwkv7_single_prompt("User: Hello\n\nAssistant: <think>\n</think>\n", true),
            "User: Hello\n\nAssistant: <think>\n</think>\n"
        );
    }

    #[test]
    fn stop_stream_decoder_multitoken_overlap_and_japanese_utf8_boundaries() {
        // 1) Multi-token stop `\n\nUser:` vs `\nUser:` vs `User:` — picks earliest match,
        //    emits zero bytes of the stop string.
        let mut dec = StopStreamDecoder::new(vec![
            "\nUser:".to_string(),
            "User:".to_string(),
            "\n\nUser:".to_string(),
        ]);
        let mut streamed = String::new();
        let tokens: &[&[u8]] = &[
            b"Hello ",
            b"world!",
            b"\n",
            b"\n",
            b"Use",
            b"r:",
            b" trailing should not appear",
        ];
        let mut stopped_at = None;
        for (i, &tok) in tokens.iter().enumerate() {
            let (chunk, stopped) = dec.push_bytes(tok);
            streamed.push_str(&chunk);
            if stopped {
                stopped_at = Some(i);
                break;
            }
        }
        streamed.push_str(&dec.finish());
        assert_eq!(stopped_at, Some(5));
        assert_eq!(dec.matched_stop(), Some("\n\nUser:"));
        assert_eq!(streamed, "Hello world!");
        assert_eq!(dec.output(), "Hello world!");

        // 2) Japanese multi-byte UTF-8 split across 1-byte/2-byte token boundaries,
        //    with holdback landing mid-character + multi-token `\nUser:` stop.
        let mut dec_ja = StopStreamDecoder::new(vec!["\nUser:".to_string()]);
        let mut streamed_ja = String::new();
        let ja_full = "東京は日本の首都です\nUser: 次の質問".as_bytes();
        // Feed 1 byte at a time to stress-test every single UTF-8 & char-boundary edge!
        let mut stopped_ja = false;
        for &b in ja_full {
            let (chunk, stopped) = dec_ja.push_bytes(&[b]);
            streamed_ja.push_str(&chunk);
            if stopped {
                stopped_ja = true;
                break;
            }
        }
        streamed_ja.push_str(&dec_ja.finish());
        assert!(stopped_ja);
        assert_eq!(dec_ja.matched_stop(), Some("\nUser:"));
        assert_eq!(streamed_ja, "東京は日本の首都です");
        assert_eq!(dec_ja.output(), "東京は日本の首都です");
        assert!(!streamed_ja.contains('\u{FFFD}'));

        // 3) Japanese UTF-8 stop sequence itself
        let mut dec_ja_stop = StopStreamDecoder::new(vec!["ユーザー:".to_string()]);
        let mut streamed_ja_stop = String::new();
        for chunk_bytes in "答えは42です。\nユーザー: ありがとう".as_bytes().chunks(2) {
            let (chunk, stopped) = dec_ja_stop.push_bytes(chunk_bytes);
            streamed_ja_stop.push_str(&chunk);
            if stopped {
                break;
            }
        }
        streamed_ja_stop.push_str(&dec_ja_stop.finish());
        assert_eq!(dec_ja_stop.matched_stop(), Some("ユーザー:"));
        assert_eq!(streamed_ja_stop, "答えは42です。\n");

        // 4) Non-matching partial suffix flushed cleanly on finish()
        let mut dec_partial = StopStreamDecoder::new(vec!["User:".to_string()]);
        let mut streamed_partial = String::new();
        for tok in [b"Hi ".as_slice(), b"Use".as_slice()] {
            let (chunk, stopped) = dec_partial.push_bytes(tok);
            assert!(!stopped);
            streamed_partial.push_str(&chunk);
        }
        streamed_partial.push_str(&dec_partial.finish());
        assert_eq!(dec_partial.matched_stop(), None);
        assert_eq!(streamed_partial, "Hi Use");
        assert_eq!(dec_partial.output(), "Hi Use");
    }

    #[test]
    fn infer_rwkv7_stop_and_chat_multiturn_o1_state_e2e() {
        let tmp = unique_tmp_dir("stop_chat_e2e");
        let st_path = tmp.join("mini_rwkv7.safetensors");
        let snnp_path = tmp.join("mini_stage1.snnp");

        write_synthetic_mini_rwkv7_safetensors(&st_path, 99)
            .expect("write synthetic mini rwkv7 safetensors");
        let conv_args = ConvertRwkv7Args::parse_from([
            "snn-cli",
            "--input",
            st_path.to_str().unwrap(),
            "--calib-samples",
            "2",
            "--calib-seq-len",
            "16",
            "--quant-scope",
            "ffn-ternary",
            "--threads",
            "2",
            "--output",
            snnp_path.to_str().unwrap(),
        ]);
        run_convert_rwkv7(&conv_args).expect("convert mini rwkv7");

        // 1) Single-shot baseline vs --stop truncation
        let base_args = InferRwkv7Args::parse_from([
            "snn-cli",
            "--snnp",
            snnp_path.to_str().unwrap(),
            "--prompt",
            "Hello",
            "--max-tokens",
            "16",
            "--temperature",
            "0.0",
            "--seed",
            "42",
            "--threads",
            "2",
        ]);
        let base_out = run_infer_rwkv7(&base_args).expect("baseline infer-rwkv7");
        assert_eq!(base_out.generated_tokens.len(), 16);

        // Pick a non-empty 2-char slice from the middle of baseline output as a stop sequence
        let chars: Vec<char> = base_out.generated_text.chars().collect();
        if chars.len() >= 6 {
            let stop_pat: String = chars[3..5].iter().collect();
            let expected_prefix = base_out
                .generated_text
                .split_once(&stop_pat)
                .map(|(p, _)| p.to_string())
                .unwrap();
            let stop_args = InferRwkv7Args::parse_from([
                "snn-cli",
                "--snnp",
                snnp_path.to_str().unwrap(),
                "--prompt",
                "Hello",
                "--max-tokens",
                "16",
                "--temperature",
                "0.0",
                "--seed",
                "42",
                "--threads",
                "2",
                "--stop",
                &stop_pat,
            ]);
            let stop_out = run_infer_rwkv7(&stop_args).expect("stopped infer-rwkv7");
            assert!(stop_out.generated_tokens.len() < 16);
            assert_eq!(stop_out.generated_text, expected_prefix);
            assert!(!stop_out.generated_text.contains(&stop_pat));
        }

        // 2) Interactive --chat multi-turn preserving O(1) Rwkv7State, /stats, /reset, --no-think, /exit
        let chat_args = InferRwkv7Args::parse_from([
            "snn-cli",
            "--snnp",
            snnp_path.to_str().unwrap(),
            "--chat",
            "--no-think",
            "--max-tokens",
            "6",
            "--temperature",
            "0.0",
            "--seed",
            "42",
            "--threads",
            "2",
        ]);
        let script = "Hello\nSecond turn\n/stats\n/reset\nHello\n/exit\nignored\n";
        let mut reader = io::Cursor::new(script.as_bytes());
        let mut out_buf = Vec::new();
        let summary = run_infer_rwkv7_chat_with_io(&chat_args, &mut reader, &mut out_buf, false)
            .expect("chat session must succeed");

        assert_eq!(summary.turns.len(), 3);
        assert_eq!(summary.resets, 1);
        assert!(summary.state_bytes_fp32 > 0);
        assert_eq!(
            summary.turns[0].formatted_prompt,
            "User: Hello\n\nAssistant: <think>\n</think>\n"
        );
        assert!(
            summary.turns[1]
                .formatted_prompt
                .ends_with("User: Second turn\n\nAssistant: <think>\n</think>\n")
        );
        // After /reset, Turn 3 has the exact same input from zeroed Rwkv7State as Turn 1,
        // so deterministic greedy generation must match Turn 1 identically!
        assert_eq!(
            summary.turns[0].generated_tokens,
            summary.turns[2].generated_tokens,
            "/reset must restore identical zeroed O(1) Rwkv7State"
        );
        assert_eq!(summary.turns[0].nan_count, 0);
        assert_eq!(summary.turns[1].nan_count, 0);
        assert_eq!(summary.turns[2].nan_count, 0);

        let transcript = String::from_utf8(out_buf).expect("valid utf8 chat transcript");
        assert!(transcript.contains("[infer-rwkv7 chat]"));
        assert!(transcript.contains("tok/s="));
        assert!(transcript.contains("fire_rate="));
        assert!(transcript.contains("eff_ops="));
        assert!(transcript.contains("state_mb="));
        assert!(transcript.contains("[stats] turns=2 resets=0"));
        assert!(transcript.contains("[state reset | state_mb="));
        assert!(!transcript.contains("ignored"));

        let _ = fs::remove_dir_all(&tmp);
    }
}
