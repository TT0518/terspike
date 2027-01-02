//! Text tokenization (UTF-8 byte mode + optional HuggingFace `tokenizer.json` BPE/WordPiece)
//! and deterministic sequence batch sampling for Burn 0.22.

use std::collections::HashSet;
use std::fs::{self, File};
use std::io::{BufRead, BufReader, BufWriter, Read, Seek, SeekFrom, Write};
use std::path::{Path, PathBuf};
use std::sync::Arc;
use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};
use std::sync::mpsc::{self, Receiver};
use std::thread::{self, JoinHandle};
use std::time::Instant;

use anyhow::{Context, Result, bail};
use burn::prelude::*;
use rand::{Rng, SeedableRng};
use rand::rngs::StdRng;
use serde::{Deserialize, Serialize};
use tokenizers::decoders::byte_level::ByteLevel as ByteLevelDecoder;
use tokenizers::models::bpe::{BPE, BpeTrainerBuilder};
use tokenizers::pre_tokenizers::byte_level::ByteLevel as ByteLevelPreTokenizer;
use tokenizers::{AddedToken, NormalizerWrapper, PostProcessorWrapper, TokenizerBuilder};

/// Default validation split ratio (90% train / 10% val).
pub const DEFAULT_VAL_RATIO: f64 = 0.1;

/// Legacy/default magic header for pre-tokenized `u32` binary dataset files (`.bin`).
pub const BIN_DATASET_MAGIC: &[u8; 8] = b"SNNT0001";

/// Compact v2 magic header for pre-tokenized `u16` little-endian binary dataset files (`.bin`)
/// supporting `vocab_size <= 65536` (token IDs `0..=65535`) at half the disk footprint.
pub const BIN_DATASET_MAGIC_V2: &[u8; 8] = b"SNNT0002";

/// Maximum vocabulary size supported by [`BIN_DATASET_MAGIC_V2`] (`u16` token IDs `0..=65535`).
pub const BIN_DATASET_V2_MAX_VOCAB_SIZE: usize = 65_536;

/// Binary token stream format selector for `.bin` dataset files.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum BinDatasetFormat {
    /// `SNNT0001`: 20-byte header + raw little-endian `u32` token IDs (4 bytes/token).
    #[default]
    Snnt0001,
    /// `SNNT0002`: 20-byte header + raw little-endian `u16` token IDs (2 bytes/token, `vocab_size <= 65536`).
    Snnt0002,
}

impl BinDatasetFormat {
    /// 8-byte magic header for this format.
    #[inline]
    pub const fn magic(self) -> &'static [u8; 8] {
        match self {
            Self::Snnt0001 => BIN_DATASET_MAGIC,
            Self::Snnt0002 => BIN_DATASET_MAGIC_V2,
        }
    }

    /// Payload width in bytes per token (`4` for `SNNT0001`, `2` for `SNNT0002`).
    #[inline]
    pub const fn bytes_per_token(self) -> usize {
        match self {
            Self::Snnt0001 => 4,
            Self::Snnt0002 => 2,
        }
    }
}

/// Binary dataset header length in bytes: 8B magic + 4B `vocab_size` + 8B `num_tokens`.
pub const BIN_DATASET_HEADER_BYTES: usize = 8 + 4 + 8;

/// Default streaming chunk size (~8 MiB) for `--prepare-data`.
const PREPARE_CHUNK_BYTES: usize = 8 * 1024 * 1024;

/// Default maximum corpus slice size (in MiB) streamed when training a BPE tokenizer.
pub const DEFAULT_TRAIN_TOKENIZER_MAX_MB: usize = 128;

/// TerSpike v2 atomic special tokens for chat formatting, `<|think|>` reasoning,
/// and Phase 3 verification harness tool calls / observations (Section 3.4).
pub const SPECIAL_TOKENS: [&str; 10] = [
    "<|bos|>",
    "<|eos|>",
    "<|user|>",
    "<|assistant|>",
    "<|think|>",
    "<|/think|>",
    "<|call|>",
    "</|call|>",
    "<|obs|>",
    "</|obs|>",
];

/// Opening and closing tags for harness observation spans that MUST be masked out
/// of cross-entropy loss (`loss_mask == 0.0`) during SFT / RFT / GRPO training.
pub const OBS_OPEN_TAG: &str = "<|obs|>";
pub const OBS_CLOSE_TAG: &str = "</|obs|>";

/// Resolved token IDs for [`SPECIAL_TOKENS`] in a [`TextTokenizer`].
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub struct SpecialTokenIds {
    pub bos: Option<u32>,
    pub eos: Option<u32>,
    pub user: Option<u32>,
    pub assistant: Option<u32>,
    pub think_open: Option<u32>,
    pub think_close: Option<u32>,
    pub call_open: Option<u32>,
    pub call_close: Option<u32>,
    pub obs_open: Option<u32>,
    pub obs_close: Option<u32>,
}

static TEMP_FILE_COUNTER: AtomicU64 = AtomicU64::new(0);

/// RAII cleanup guard for temporary files (slices / atomic write staging files).
struct TempFileGuard {
    path: Option<PathBuf>,
}

impl TempFileGuard {
    fn new(path: PathBuf) -> Self {
        Self { path: Some(path) }
    }

    fn disarm(&mut self) {
        self.path = None;
    }
}

impl Drop for TempFileGuard {
    fn drop(&mut self) {
        if let Some(path) = self.path.take() {
            let _ = fs::remove_file(path);
        }
    }
}

/// Serializable metadata recorded alongside checkpoints so `--generate` can
/// reconstruct the exact tokenizer configuration used during training.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct TokenizerMetadata {
    /// `"byte"` or `"bpe"`.
    pub kind: String,
    /// Optional path to `tokenizer.json` when `kind == "bpe"`.
    pub path: Option<String>,
    /// Effective vocabulary size used by the model.
    pub vocab_size: usize,
}

/// Unified tokenizer supporting backward-compatible UTF-8 byte mode (`vocab_size = 256`)
/// and optional HuggingFace `tokenizers::Tokenizer` loaded from a `tokenizer.json` file.
#[derive(Clone, Debug)]
pub enum TextTokenizer {
    /// Raw UTF-8 byte tokenizer (`vocab_size = 256`).
    Byte,
    /// Subword tokenizer loaded from a `tokenizer.json` file (BPE, WordPiece, Unigram, etc.).
    Bpe {
        tokenizer: Box<tokenizers::Tokenizer>,
        source_path: Option<PathBuf>,
    },
}

impl TextTokenizer {
    /// Construct the default UTF-8 byte-level tokenizer (`vocab_size = 256`).
    pub fn byte() -> Self {
        Self::Byte
    }

    /// Load a HuggingFace `tokenizer.json` file.
    pub fn from_file(path: impl AsRef<Path>) -> Result<Self> {
        let path_ref = path.as_ref();
        let tokenizer = tokenizers::Tokenizer::from_file(path_ref).map_err(|err| {
            anyhow::anyhow!(
                "failed to load tokenizer from '{}': {err}",
                path_ref.display()
            )
        })?;
        Ok(Self::Bpe {
            tokenizer: Box::new(tokenizer),
            source_path: Some(path_ref.to_path_buf()),
        })
    }

    /// Load a tokenizer from an optional path, defaulting to UTF-8 byte mode when `None`.
    pub fn from_optional_file(path: Option<&Path>) -> Result<Self> {
        match path {
            Some(p) => Self::from_file(p),
            None => Ok(Self::Byte),
        }
    }

    /// Encode text into token IDs.
    pub fn encode(&self, text: &str) -> Vec<u32> {
        match self {
            Self::Byte => text.as_bytes().iter().map(|&b| b as u32).collect(),
            Self::Bpe { tokenizer, .. } => tokenizer
                .encode(text, false)
                .expect("tokenizers::Tokenizer::encode should succeed for valid UTF-8 input")
                .get_ids()
                .to_vec(),
        }
    }

    /// Fallible version of [`Self::encode`].
    pub fn try_encode(&self, text: &str) -> Result<Vec<u32>> {
        match self {
            Self::Byte => Ok(text.as_bytes().iter().map(|&b| b as u32).collect()),
            Self::Bpe { tokenizer, .. } => {
                let encoding = tokenizer
                    .encode(text, false)
                    .map_err(|err| anyhow::anyhow!("tokenizer encode failed: {err}"))?;
                Ok(encoding.get_ids().to_vec())
            }
        }
    }

    /// Decode token IDs back into a UTF-8 string (preserving special tokens so
    /// `<|think|>`, `<|/think|>`, and `<|eos|>` round-trip faithfully).
    pub fn decode(&self, ids: &[u32]) -> String {
        self.decode_with_options(ids, false)
    }

    /// Decode token IDs back into a UTF-8 string with explicit `skip_special_tokens` control.
    pub fn decode_with_options(&self, ids: &[u32], skip_special_tokens: bool) -> String {
        match self {
            Self::Byte => {
                let bytes: Vec<u8> = ids
                    .iter()
                    .filter_map(|&id| u8::try_from(id).ok())
                    .collect();
                String::from_utf8_lossy(&bytes).into_owned()
            }
            Self::Bpe { tokenizer, .. } => tokenizer
                .decode(ids, skip_special_tokens)
                .unwrap_or_default(),
        }
    }

    /// Look up the atomic token ID for an exact vocabulary or special token string.
    pub fn token_to_id(&self, tok: &str) -> Option<u32> {
        match self {
            Self::Byte => None,
            Self::Bpe { tokenizer, .. } => tokenizer.token_to_id(tok),
        }
    }

    /// Resolve all TerSpike v2 reasoning, chat, and harness special token IDs if present in the vocabulary.
    pub fn special_tokens(&self) -> SpecialTokenIds {
        SpecialTokenIds {
            bos: self.token_to_id("<|bos|>"),
            eos: self.token_to_id("<|eos|>"),
            user: self.token_to_id("<|user|>"),
            assistant: self.token_to_id("<|assistant|>"),
            think_open: self.token_to_id("<|think|>"),
            think_close: self.token_to_id("<|/think|>"),
            call_open: self.token_to_id("<|call|>"),
            call_close: self.token_to_id("</|call|>"),
            obs_open: self.token_to_id("<|obs|>"),
            obs_close: self.token_to_id("</|obs|>"),
        }
    }

    /// Total vocabulary size (`256` for byte mode, `get_vocab_size(true)` for BPE).
    pub fn vocab_size(&self) -> usize {
        match self {
            Self::Byte => 256,
            Self::Bpe { tokenizer, .. } => tokenizer.get_vocab_size(true),
        }
    }

    /// Returns `true` when using a loaded `tokenizer.json` file.
    pub fn is_bpe(&self) -> bool {
        matches!(self, Self::Bpe { .. })
    }

    /// Short string label for logging and metadata (`"byte"` or `"bpe"`).
    pub fn kind_name(&self) -> &'static str {
        match self {
            Self::Byte => "byte",
            Self::Bpe { .. } => "bpe",
        }
    }

    /// Original path if constructed via [`Self::from_file`].
    pub fn source_path(&self) -> Option<&Path> {
        match self {
            Self::Byte => None,
            Self::Bpe { source_path, .. } => source_path.as_deref(),
        }
    }

    /// Build serializable checkpoint metadata describing this tokenizer.
    pub fn metadata(&self) -> TokenizerMetadata {
        TokenizerMetadata {
            kind: self.kind_name().to_string(),
            path: self
                .source_path()
                .map(|p| p.to_string_lossy().into_owned()),
            vocab_size: self.vocab_size(),
        }
    }
}

/// Summary returned by [`train_bpe_tokenizer`] and [`train_bpe_tokenizer_with_max_mb`].
#[derive(Debug, Clone)]
pub struct TrainedTokenizerSummary {
    /// Final output path where the trained `tokenizer.json` was atomically written.
    pub out_path: PathBuf,
    /// Actual vocabulary size of the trained tokenizer (including base alphabet & special tokens).
    pub vocab_size: usize,
    /// Total size of the source corpus file on disk in bytes.
    pub corpus_bytes: u64,
    /// Number of bytes actually fed to the BPE trainer (`<= max_mb` when sliced).
    pub trained_bytes: u64,
    /// `true` when the corpus exceeded `max_mb` and was streamed into a bounded temp slice.
    pub was_sliced: bool,
    /// Corpus sample string used for round-trip verification.
    pub sample_text: String,
    /// Number of tokens produced when encoding `sample_text`.
    pub sample_token_count: usize,
    /// Decoded text produced from `sample_text` tokens.
    pub sample_decoded: String,
    /// `true` iff both the corpus sample and a multi-script UTF-8/Japanese probe round-tripped identically.
    pub roundtrip_exact: bool,
}

/// Statistics returned by [`prepare_binary_dataset`].
#[derive(Debug, Clone)]
pub struct PreparedDatasetStats {
    /// Final output path of the pre-tokenized `.bin` dataset.
    pub output_path: PathBuf,
    /// Vocabulary size recorded in the binary header.
    pub vocab_size: usize,
    /// Total number of `u32` tokens written.
    pub num_tokens: u64,
    /// Number of input bytes streamed from `input_path`.
    pub input_bytes: u64,
    /// Total size of the written `.bin` file in bytes (`20 + num_tokens * 4`).
    pub output_bytes: u64,
    /// Wall-clock preparation duration in seconds.
    pub elapsed_secs: f64,
}

/// Returns `true` if `path` starts with [`BIN_DATASET_MAGIC`] (`b"SNNT0001"`) or
/// [`BIN_DATASET_MAGIC_V2`] (`b"SNNT0002"`), or carries a `.bin` file extension.
pub fn is_bin_dataset_file(path: &Path) -> bool {
    if let Ok(mut file) = File::open(path) {
        let mut magic = [0u8; 8];
        if file.read_exact(&mut magic).is_ok()
            && (&magic == BIN_DATASET_MAGIC || &magic == BIN_DATASET_MAGIC_V2)
        {
            return true;
        }
    }
    path.extension()
        .and_then(|ext| ext.to_str())
        .is_some_and(|ext| ext.eq_ignore_ascii_case("bin"))
}

/// Streams `input_path` in ~8 MiB chunks, encodes tokens with `tokenizer`, writes the
/// binary header (`b"SNNT0001"` + `u32` `vocab_size` LE + `u64` `num_tokens` LE) followed
/// by raw little-endian `u32` token IDs to `<output_path>.tmp`, and atomically renames to
/// `output_path`.
pub fn prepare_binary_dataset(
    input_path: &Path,
    tokenizer: &TextTokenizer,
    output_path: &Path,
) -> Result<PreparedDatasetStats> {
    prepare_binary_dataset_with_format(
        input_path,
        tokenizer,
        output_path,
        BinDatasetFormat::Snnt0001,
    )
}

/// Streams `input_path` in ~8 MiB chunks and atomically writes a pre-tokenized `.bin` dataset
/// in either `SNNT0001` (`u32` LE) or `SNNT0002` (`u16` LE, `vocab_size <= 65536`) format.
pub fn prepare_binary_dataset_with_format(
    input_path: &Path,
    tokenizer: &TextTokenizer,
    output_path: &Path,
    format: BinDatasetFormat,
) -> Result<PreparedDatasetStats> {
    prepare_binary_dataset_with_chunk_bytes_and_format(
        input_path,
        tokenizer,
        output_path,
        PREPARE_CHUNK_BYTES,
        format,
    )
}

#[cfg(test)]
fn prepare_binary_dataset_with_chunk_bytes(
    input_path: &Path,
    tokenizer: &TextTokenizer,
    output_path: &Path,
    chunk_bytes: usize,
) -> Result<PreparedDatasetStats> {
    prepare_binary_dataset_with_chunk_bytes_and_format(
        input_path,
        tokenizer,
        output_path,
        chunk_bytes,
        BinDatasetFormat::Snnt0001,
    )
}

fn prepare_binary_dataset_with_chunk_bytes_and_format(
    input_path: &Path,
    tokenizer: &TextTokenizer,
    output_path: &Path,
    chunk_bytes: usize,
    format: BinDatasetFormat,
) -> Result<PreparedDatasetStats> {
    let started = Instant::now();
    let chunk_limit = chunk_bytes.max(1);
    let vocab_size = tokenizer.vocab_size();
    let vocab_size_u32 = u32::try_from(vocab_size)
        .with_context(|| format!("tokenizer vocab_size ({vocab_size}) exceeds u32::MAX"))?;
    if format == BinDatasetFormat::Snnt0002 && vocab_size > BIN_DATASET_V2_MAX_VOCAB_SIZE {
        bail!(
            "SNNT0002 u16 format requires vocab_size <= {}, got {vocab_size}",
            BIN_DATASET_V2_MAX_VOCAB_SIZE
        );
    }

    if let Some(parent) = output_path.parent()
        && !parent.as_os_str().is_empty()
    {
        fs::create_dir_all(parent).with_context(|| {
            format!(
                "failed to create output directory '{}'",
                parent.display()
            )
        })?;
    }

    let mut tmp_os = output_path.as_os_str().to_os_string();
    tmp_os.push(".tmp");
    let tmp_path = PathBuf::from(tmp_os);
    let mut tmp_guard = TempFileGuard::new(tmp_path.clone());

    let input_file = File::open(input_path).with_context(|| {
        format!(
            "failed to open input dataset '{}'",
            input_path.display()
        )
    })?;
    let out_file = File::create(&tmp_path).with_context(|| {
        format!(
            "failed to create temporary binary dataset '{}'",
            tmp_path.display()
        )
    })?;
    let mut writer = BufWriter::with_capacity(1024 * 1024, out_file);

    // Reserve the 20-byte header at offset 0; backfilled with final num_tokens before rename.
    writer
        .write_all(&[0u8; BIN_DATASET_HEADER_BYTES])
        .with_context(|| {
            format!(
                "failed to write placeholder header to '{}'",
                tmp_path.display()
            )
        })?;

    let mut input_bytes = 0u64;
    let mut num_tokens = 0u64;
    let mut encoded_bytes_buf: Vec<u8> = Vec::new();
    let bytes_per_token = format.bytes_per_token();

    match tokenizer {
        TextTokenizer::Byte => {
            let mut reader = BufReader::with_capacity(1024 * 1024, input_file);
            let mut raw_buf = vec![0u8; chunk_limit];
            loop {
                let n = reader.read(&mut raw_buf).with_context(|| {
                    format!("failed reading bytes from '{}'", input_path.display())
                })?;
                if n == 0 {
                    break;
                }
                input_bytes += n as u64;
                num_tokens += n as u64;
                encoded_bytes_buf.clear();
                encoded_bytes_buf.reserve(n * bytes_per_token);
                match format {
                    BinDatasetFormat::Snnt0001 => {
                        for &b in &raw_buf[..n] {
                            encoded_bytes_buf.extend_from_slice(&u32::from(b).to_le_bytes());
                        }
                    }
                    BinDatasetFormat::Snnt0002 => {
                        for &b in &raw_buf[..n] {
                            encoded_bytes_buf.extend_from_slice(&u16::from(b).to_le_bytes());
                        }
                    }
                }
                writer.write_all(&encoded_bytes_buf).with_context(|| {
                    format!(
                        "failed writing token payload to '{}'",
                        tmp_path.display()
                    )
                })?;
            }
        }
        TextTokenizer::Bpe { .. } => {
            let mut reader = BufReader::with_capacity(1024 * 1024, input_file);
            let mut line = String::new();
            let mut chunk = String::with_capacity(chunk_limit.min(8 * 1024 * 1024));
            let hard_cap = chunk_limit.saturating_mul(2);

            let flush_chunk = |chunk_str: &mut String,
                               encoded_buf: &mut Vec<u8>,
                               w: &mut BufWriter<File>,
                               total_tokens: &mut u64|
             -> Result<()> {
                if chunk_str.is_empty() {
                    return Ok(());
                }
                let ids = tokenizer.try_encode(chunk_str)?;
                *total_tokens += ids.len() as u64;
                encoded_buf.clear();
                encoded_buf.reserve(ids.len() * bytes_per_token);
                match format {
                    BinDatasetFormat::Snnt0001 => {
                        for id in ids {
                            encoded_buf.extend_from_slice(&id.to_le_bytes());
                        }
                    }
                    BinDatasetFormat::Snnt0002 => {
                        for id in ids {
                            let id_u16 = u16::try_from(id).with_context(|| {
                                format!("token ID {id} exceeds u16::MAX for SNNT0002 format")
                            })?;
                            encoded_buf.extend_from_slice(&id_u16.to_le_bytes());
                        }
                    }
                }
                w.write_all(encoded_buf).with_context(|| {
                    format!(
                        "failed writing encoded token chunk to '{}'",
                        tmp_path.display()
                    )
                })?;
                chunk_str.clear();
                Ok(())
            };

            loop {
                line.clear();
                let n = reader.read_line(&mut line).with_context(|| {
                    format!(
                        "failed reading UTF-8 line from '{}'",
                        input_path.display()
                    )
                })?;
                if n == 0 {
                    break;
                }
                input_bytes += n as u64;
                chunk.push_str(&line);

                if chunk.len() >= chunk_limit {
                    // Avoid splitting inside consecutive whitespace runs (e.g. `\n\n`) so
                    // ByteLevel regex pre-tokenization preserves exact full-text parity.
                    let next_is_ws = reader
                        .fill_buf()
                        .ok()
                        .and_then(|b| b.first().copied())
                        .is_some_and(|b| matches!(b, b' ' | b'\t' | b'\r' | b'\n'));
                    if !next_is_ws || chunk.len() >= hard_cap {
                        flush_chunk(&mut chunk, &mut encoded_bytes_buf, &mut writer, &mut num_tokens)?;
                    }
                }
            }

            flush_chunk(&mut chunk, &mut encoded_bytes_buf, &mut writer, &mut num_tokens)?;
        }
    }

    if num_tokens < 2 {
        bail!(
            "input dataset '{}' produced {} token(s); at least 2 tokens are required",
            input_path.display(),
            num_tokens
        );
    }

    let mut out_file = writer
        .into_inner()
        .map_err(|err| anyhow::anyhow!("failed flushing '{}': {}", tmp_path.display(), err.error()))?;
    out_file.seek(SeekFrom::Start(0)).with_context(|| {
        format!(
            "failed seeking to header of '{}'",
            tmp_path.display()
        )
    })?;

    let mut header = [0u8; BIN_DATASET_HEADER_BYTES];
    header[0..8].copy_from_slice(format.magic());
    header[8..12].copy_from_slice(&vocab_size_u32.to_le_bytes());
    header[12..20].copy_from_slice(&num_tokens.to_le_bytes());
    out_file.write_all(&header).with_context(|| {
        format!("failed writing header to '{}'", tmp_path.display())
    })?;
    out_file.flush().with_context(|| {
        format!("failed flushing header of '{}'", tmp_path.display())
    })?;
    drop(out_file);

    fs::rename(&tmp_path, output_path).with_context(|| {
        format!(
            "failed to atomically rename '{}' to '{}'",
            tmp_path.display(),
            output_path.display()
        )
    })?;
    tmp_guard.disarm();

    let output_bytes = (BIN_DATASET_HEADER_BYTES as u64) + num_tokens * (bytes_per_token as u64);
    Ok(PreparedDatasetStats {
        output_path: output_path.to_path_buf(),
        vocab_size,
        num_tokens,
        input_bytes,
        output_bytes,
        elapsed_secs: started.elapsed().as_secs_f64(),
    })
}

/// Trains a pure-Rust ByteLevel BPE tokenizer on `corpus_path` (streaming at most
/// [`DEFAULT_TRAIN_TOKENIZER_MAX_MB`] MiB if the file is larger), saves it atomically
/// (`<out>.tmp` -> rename to `<out>`), reloads it via [`TextTokenizer::from_file`],
/// and verifies lossless UTF-8 round-trip encoding/decoding (zero `<unk>` loss).
pub fn train_bpe_tokenizer(
    corpus_path: impl AsRef<Path>,
    vocab_size: usize,
    min_frequency: u64,
    out_path: impl AsRef<Path>,
) -> Result<TrainedTokenizerSummary> {
    train_bpe_tokenizer_with_max_mb(
        corpus_path,
        vocab_size,
        min_frequency,
        out_path,
        DEFAULT_TRAIN_TOKENIZER_MAX_MB,
    )
}

/// Trains a pure-Rust ByteLevel BPE tokenizer on `corpus_path`, streaming at most `max_mb`
/// MiB (cut cleanly on a newline boundary into a temporary slice file) when `corpus_path`
/// exceeds `max_mb` MiB (`max_mb == 0` disables slicing).
pub fn train_bpe_tokenizer_with_max_mb(
    corpus_path: impl AsRef<Path>,
    vocab_size: usize,
    min_frequency: u64,
    out_path: impl AsRef<Path>,
    max_mb: usize,
) -> Result<TrainedTokenizerSummary> {
    let max_bytes = (max_mb > 0).then(|| max_mb.saturating_mul(1024 * 1024));
    train_bpe_tokenizer_with_max_bytes(corpus_path, vocab_size, min_frequency, out_path, max_bytes)
}

fn train_bpe_tokenizer_with_max_bytes(
    corpus_path: impl AsRef<Path>,
    vocab_size: usize,
    min_frequency: u64,
    out_path: impl AsRef<Path>,
    max_bytes: Option<usize>,
) -> Result<TrainedTokenizerSummary> {
    let corpus_ref = corpus_path.as_ref();
    let out_ref = out_path.as_ref();

    if vocab_size < 256 {
        bail!(
            "--vocab-size must be >= 256 for ByteLevel BPE (256 byte-level symbols), got {vocab_size}"
        );
    }

    let corpus_bytes = fs::metadata(corpus_ref)
        .with_context(|| {
            format!(
                "failed to stat UTF-8 training corpus '{}'",
                corpus_ref.display()
            )
        })?
        .len();
    if corpus_bytes == 0 {
        bail!("training corpus '{}' is empty", corpus_ref.display());
    }

    let mut _slice_guard: Option<TempFileGuard> = None;
    let mut sample_text = String::new();
    let (train_input_path, trained_bytes, was_sliced) =
        if let Some(limit) = max_bytes.filter(|&lim| corpus_bytes > lim as u64) {
            let unique_id = TEMP_FILE_COUNTER.fetch_add(1, Ordering::Relaxed);
            let slice_path = std::env::temp_dir().join(format!(
                "snn_cli_tok_slice_{}_{unique_id}.txt",
                std::process::id()
            ));
            let guard = TempFileGuard::new(slice_path.clone());

            let src_file = File::open(corpus_ref).with_context(|| {
                format!(
                    "failed to open UTF-8 training corpus '{}'",
                    corpus_ref.display()
                )
            })?;
            let mut reader = BufReader::with_capacity(1024 * 1024, src_file);
            let dst_file = File::create(&slice_path).with_context(|| {
                format!(
                    "failed to create tokenizer slice temp file '{}'",
                    slice_path.display()
                )
            })?;
            let mut writer = BufWriter::with_capacity(1024 * 1024, dst_file);

            let mut line = String::new();
            let mut written = 0usize;
            loop {
                line.clear();
                let n = reader.read_line(&mut line).with_context(|| {
                    format!(
                        "failed reading UTF-8 training corpus '{}'",
                        corpus_ref.display()
                    )
                })?;
                if n == 0 {
                    break;
                }
                if sample_text.is_empty() && !line.trim().is_empty() {
                    sample_text = line
                        .trim_end_matches(['\r', '\n'])
                        .chars()
                        .take(80)
                        .collect();
                }

                if written > 0 && written.saturating_add(n) > limit {
                    break;
                }

                if written == 0 && n > limit {
                    // Single huge line without newlines: cut cleanly on a UTF-8 char boundary.
                    let mut cut = limit;
                    while cut > 0 && !line.is_char_boundary(cut) {
                        cut -= 1;
                    }
                    let slice = &line[..cut];
                    writer.write_all(slice.as_bytes()).with_context(|| {
                        format!(
                            "failed writing tokenizer slice '{}'",
                            slice_path.display()
                        )
                    })?;
                    written += slice.len();
                    break;
                }

                writer.write_all(line.as_bytes()).with_context(|| {
                    format!(
                        "failed writing tokenizer slice '{}'",
                        slice_path.display()
                    )
                })?;
                written += n;
            }
            writer.flush().with_context(|| {
                format!(
                    "failed flushing tokenizer slice '{}'",
                    slice_path.display()
                )
            })?;
            drop(writer);

            if written == 0 || sample_text.is_empty() {
                bail!(
                    "training corpus '{}' is empty within the first {} bytes",
                    corpus_ref.display(),
                    limit
                );
            }

            _slice_guard = Some(guard);
            (slice_path, written as u64, true)
        } else {
            // Stream only enough lines to confirm non-empty UTF-8 content and pick a round-trip sample.
            let src_file = File::open(corpus_ref).with_context(|| {
                format!(
                    "failed to open UTF-8 training corpus '{}'",
                    corpus_ref.display()
                )
            })?;
            let mut reader = BufReader::with_capacity(64 * 1024, src_file);
            let mut line = String::new();
            loop {
                line.clear();
                let n = reader.read_line(&mut line).with_context(|| {
                    format!(
                        "failed reading UTF-8 training corpus '{}'",
                        corpus_ref.display()
                    )
                })?;
                if n == 0 {
                    break;
                }
                if !line.trim().is_empty() {
                    sample_text = line
                        .trim_end_matches(['\r', '\n'])
                        .chars()
                        .take(80)
                        .collect();
                    break;
                }
            }
            if sample_text.is_empty() {
                bail!("training corpus '{}' is empty", corpus_ref.display());
            }
            (corpus_ref.to_path_buf(), corpus_bytes, false)
        };

    let corpus_str = train_input_path
        .to_str()
        .with_context(|| {
            format!(
                "corpus path '{}' is not valid UTF-8",
                train_input_path.display()
            )
        })?
        .to_string();

    // ByteLevel with `add_prefix_space = false` ensures exact byte-for-byte UTF-8 round-trip
    // for any ASCII, Japanese, emoji, or whitespace input without injecting a leading space.
    let byte_level_pre = ByteLevelPreTokenizer::new(false, true, true);
    let byte_level_dec = ByteLevelDecoder::new(false, true, true);

    let mut tokenizer = TokenizerBuilder::new()
        .with_model(BPE::default())
        .with_normalizer(Option::<NormalizerWrapper>::None)
        .with_pre_tokenizer(Some(byte_level_pre))
        .with_post_processor(Option::<PostProcessorWrapper>::None)
        .with_decoder(Some(byte_level_dec))
        .build()
        .map_err(|err| anyhow::anyhow!("failed to construct ByteLevel BPE tokenizer: {err}"))?;

    let initial_alphabet: HashSet<char> = ByteLevelPreTokenizer::alphabet().into_iter().collect();
    let special_tokens: Vec<AddedToken> = SPECIAL_TOKENS
        .iter()
        .map(|&tok| AddedToken::from(tok, true))
        .collect();

    let mut trainer = BpeTrainerBuilder::new()
        .vocab_size(vocab_size)
        .min_frequency(min_frequency)
        .show_progress(false)
        .special_tokens(special_tokens)
        .initial_alphabet(initial_alphabet)
        .build();

    tokenizer
        .train_from_files(&mut trainer, vec![corpus_str])
        .map_err(|err| {
            anyhow::anyhow!(
                "ByteLevel BPE training failed on '{}': {err}",
                corpus_ref.display()
            )
        })?;

    if let Some(parent) = out_ref.parent()
        && !parent.as_os_str().is_empty()
    {
        fs::create_dir_all(parent).with_context(|| {
            format!(
                "failed to create output directory '{}'",
                parent.display()
            )
        })?;
    }

    // Atomic save: `<out>.tmp` -> rename to `<out>`
    let mut tmp_os = out_ref.as_os_str().to_os_string();
    tmp_os.push(".tmp");
    let tmp_path = PathBuf::from(tmp_os);
    let mut out_tmp_guard = TempFileGuard::new(tmp_path.clone());

    tokenizer.save(&tmp_path, true).map_err(|err| {
        anyhow::anyhow!(
            "failed to write temporary tokenizer '{}': {err}",
            tmp_path.display()
        )
    })?;
    fs::rename(&tmp_path, out_ref).with_context(|| {
        format!(
            "failed to atomically rename '{}' to '{}'",
            tmp_path.display(),
            out_ref.display()
        )
    })?;
    out_tmp_guard.disarm();

    // Reload from disk via `TextTokenizer::from_file` to verify full serialization round-trip.
    let reloaded = TextTokenizer::from_file(out_ref)?;
    let trained_vocab_size = reloaded.vocab_size();

    let sample_ids = reloaded.try_encode(&sample_text)?;
    let sample_decoded = reloaded.decode(&sample_ids);

    // Also probe unseen multi-script UTF-8 + Japanese text and atomic special tokens
    // to verify zero `<unk>` byte-level coverage and single-token special IDs.
    let utf8_probe = "Hello, Spiking-RWKV! 吾輩は猫である。名前はまだ無い。\n🚀";
    let probe_ids = reloaded.try_encode(utf8_probe)?;
    let probe_decoded = reloaded.decode(&probe_ids);

    for &special_tok in &SPECIAL_TOKENS {
        let tok_id = reloaded.token_to_id(special_tok).with_context(|| {
            format!("trained tokenizer is missing required special token '{special_tok}'")
        })?;
        let encoded = reloaded.try_encode(special_tok)?;
        if encoded != [tok_id] {
            bail!(
                "special token '{special_tok}' did not encode as atomic single token ID [{tok_id}], got {encoded:?}"
            );
        }
    }

    let roundtrip_exact = sample_decoded == sample_text && probe_decoded == utf8_probe;
    if !roundtrip_exact {
        bail!(
            "trained BPE tokenizer failed lossless UTF-8 round-trip verification (sample: {:?} -> {:?}, probe: {:?} -> {:?})",
            sample_text,
            sample_decoded,
            utf8_probe,
            probe_decoded
        );
    }

    Ok(TrainedTokenizerSummary {
        out_path: out_ref.to_path_buf(),
        vocab_size: trained_vocab_size,
        corpus_bytes,
        trained_bytes,
        was_sliced,
        sample_text,
        sample_token_count: sample_ids.len(),
        sample_decoded,
        roundtrip_exact,
    })
}

/// Dataset split selector.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum DatasetSplit {
    Train,
    Val,
}

/// Compact contiguous storage for token IDs (`u16` for `SNNT0002` saving 50% host RAM,
/// `u32` for `SNNT0001` and general text datasets).
#[derive(Debug, Clone)]
enum TokenStorage {
    U16(Vec<u16>),
    U32(Vec<u32>),
}

impl TokenStorage {
    #[inline]
    fn len(&self) -> usize {
        match self {
            Self::U16(v) => v.len(),
            Self::U32(v) => v.len(),
        }
    }

    #[inline]
    fn as_slice(&self) -> TokenSlice<'_> {
        match self {
            Self::U16(v) => TokenSlice::U16(v.as_slice()),
            Self::U32(v) => TokenSlice::U32(v.as_slice()),
        }
    }

    #[inline]
    fn byte_len(&self) -> usize {
        match self {
            Self::U16(v) => v.len().saturating_mul(std::mem::size_of::<u16>()),
            Self::U32(v) => v.len().saturating_mul(std::mem::size_of::<u32>()),
        }
    }

    /// Eagerly touches one element per 4 KiB OS memory page (plus the final element) so all
    /// anonymous pages are faulted into physical RAM cleanly without being optimized away.
    fn touch_pages(&self) -> usize {
        const PAGE_BYTES: usize = 4096;
        let mut acc: u64 = 0;
        match self {
            Self::U16(v) => {
                let stride = (PAGE_BYTES / std::mem::size_of::<u16>()).max(1);
                for idx in (0..v.len()).step_by(stride) {
                    acc = acc.wrapping_add(u64::from(v[idx]));
                }
                if let Some(&last) = v.last() {
                    acc = acc.wrapping_add(u64::from(last));
                }
            }
            Self::U32(v) => {
                let stride = (PAGE_BYTES / std::mem::size_of::<u32>()).max(1);
                for idx in (0..v.len()).step_by(stride) {
                    acc = acc.wrapping_add(u64::from(v[idx]));
                }
                if let Some(&last) = v.last() {
                    acc = acc.wrapping_add(u64::from(last));
                }
            }
        }
        std::hint::black_box(acc);
        self.byte_len()
    }
}

/// Borrowed view over compact (`u16`) or full (`u32`) token IDs.
#[derive(Debug, Clone, Copy)]
pub enum TokenSlice<'a> {
    U16(&'a [u16]),
    U32(&'a [u32]),
}

impl<'a> TokenSlice<'a> {
    #[inline]
    pub fn len(&self) -> usize {
        match self {
            Self::U16(s) => s.len(),
            Self::U32(s) => s.len(),
        }
    }

    #[inline]
    pub fn is_empty(&self) -> bool {
        self.len() == 0
    }

    #[inline]
    pub fn get_u32(&self, idx: usize) -> u32 {
        match self {
            Self::U16(s) => u32::from(s[idx]),
            Self::U32(s) => s[idx],
        }
    }

    #[inline]
    pub fn extend_i64_range(&self, start: usize, len: usize, dst: &mut Vec<i64>) {
        match self {
            Self::U16(s) => dst.extend(s[start..start + len].iter().map(|&id| i64::from(id))),
            Self::U32(s) => dst.extend(s[start..start + len].iter().map(|&id| i64::from(id))),
        }
    }
}

impl PartialEq for TokenSlice<'_> {
    fn eq(&self, other: &Self) -> bool {
        if self.len() != other.len() {
            return false;
        }
        match (self, other) {
            (Self::U16(a), Self::U16(b)) => a == b,
            (Self::U32(a), Self::U32(b)) => a == b,
            (Self::U16(a), Self::U32(b)) => a.iter().zip(b.iter()).all(|(&x, &y)| u32::from(x) == y),
            (Self::U32(a), Self::U16(b)) => a.iter().zip(b.iter()).all(|(&x, &y)| x == u32::from(y)),
        }
    }
}

impl Eq for TokenSlice<'_> {}

impl PartialEq<&[u32]> for TokenSlice<'_> {
    fn eq(&self, other: &&[u32]) -> bool {
        *self == TokenSlice::U32(other)
    }
}

impl PartialEq<&Vec<u32>> for TokenSlice<'_> {
    fn eq(&self, other: &&Vec<u32>) -> bool {
        *self == TokenSlice::U32(other.as_slice())
    }
}

/// Tokenized language-modeling dataset with contiguous train/val split and
/// seeded random next-token batch sampling.
#[derive(Debug, Clone)]
pub struct TokenDataset {
    train: TokenStorage,
    val: TokenStorage,
    vocab_size: usize,
}

/// Backward-compatible alias for [`TokenDataset`].
pub type ByteDataset = TokenDataset;

impl TokenDataset {
    /// Load a UTF-8 text file, tokenize once with `tokenizer`, and split into train/val.
    pub fn from_file(
        path: impl AsRef<Path>,
        tokenizer: &TextTokenizer,
        val_ratio: f64,
    ) -> Result<Self> {
        let path_ref = path.as_ref();
        let tokens = match tokenizer {
            TextTokenizer::Byte => {
                let raw = fs::read(path_ref).with_context(|| {
                    format!("failed to read dataset file '{}'", path_ref.display())
                })?;
                raw.into_iter().map(u32::from).collect()
            }
            TextTokenizer::Bpe { .. } => {
                let text = fs::read_to_string(path_ref).with_context(|| {
                    format!(
                        "failed to read UTF-8 dataset file '{}'",
                        path_ref.display()
                    )
                })?;
                tokenizer.try_encode(&text)?
            }
        };

        Self::from_tokens(tokens, tokenizer.vocab_size(), val_ratio)
    }

    /// Fast loader for pre-tokenized `.bin` datasets supporting both:
    /// - `SNNT0001`: 20-byte header (`b"SNNT0001"` + `u32` LE `vocab_size` + `u64` LE `num_tokens`)
    ///   + raw little-endian `u32` token IDs (4 bytes/token).
    /// - `SNNT0002`: 20-byte header (`b"SNNT0002"` + `u32` LE `vocab_size` + `u64` LE `num_tokens`)
    ///   + raw little-endian `u16` token IDs (2 bytes/token, for `vocab_size <= 65536`).
    ///
    /// Streams in 4 MiB buffers directly into a pre-allocated `Vec<u32>` so peak RAM is 1x
    /// payload size and 200M-token corpora load in `< 0.5s`.
    pub fn from_bin_file(path: &Path, val_ratio: f32) -> Result<(Self, usize)> {
        let mut file = File::open(path).with_context(|| {
            format!(
                "failed to open binary dataset file '{}'",
                path.display()
            )
        })?;
        let file_len = file
            .metadata()
            .with_context(|| {
                format!(
                    "failed to stat binary dataset file '{}'",
                    path.display()
                )
            })?
            .len();

        if file_len < BIN_DATASET_HEADER_BYTES as u64 {
            bail!(
                "binary dataset '{}' is too short ({} bytes, need at least {} bytes for header)",
                path.display(),
                file_len,
                BIN_DATASET_HEADER_BYTES
            );
        }

        let mut header = [0u8; BIN_DATASET_HEADER_BYTES];
        file.read_exact(&mut header).with_context(|| {
            format!(
                "failed to read binary dataset header from '{}'",
                path.display()
            )
        })?;

        let format = if &header[0..8] == BIN_DATASET_MAGIC {
            BinDatasetFormat::Snnt0001
        } else if &header[0..8] == BIN_DATASET_MAGIC_V2 {
            BinDatasetFormat::Snnt0002
        } else {
            bail!(
                "binary dataset '{}' has invalid magic {:?} (expected {:?} or {:?})",
                path.display(),
                &header[0..8],
                BIN_DATASET_MAGIC,
                BIN_DATASET_MAGIC_V2
            );
        };

        let vocab_size =
            u32::from_le_bytes(header[8..12].try_into().expect("4-byte vocab_size")) as usize;
        let num_tokens_u64 =
            u64::from_le_bytes(header[12..20].try_into().expect("8-byte num_tokens"));

        if vocab_size == 0 {
            bail!("binary dataset '{}' declares vocab_size=0", path.display());
        }
        if format == BinDatasetFormat::Snnt0002 && vocab_size > BIN_DATASET_V2_MAX_VOCAB_SIZE {
            bail!(
                "binary dataset '{}' (SNNT0002) declares vocab_size={} > {}",
                path.display(),
                vocab_size,
                BIN_DATASET_V2_MAX_VOCAB_SIZE
            );
        }

        let bytes_per_token = format.bytes_per_token() as u64;
        let payload_bytes = num_tokens_u64
            .checked_mul(bytes_per_token)
            .context("binary dataset payload byte length overflow")?;
        let expected_len = (BIN_DATASET_HEADER_BYTES as u64)
            .checked_add(payload_bytes)
            .context("binary dataset total byte length overflow")?;
        if file_len != expected_len {
            bail!(
                "binary dataset '{}' size mismatch: file is {} bytes, header expects {} bytes ({} tokens x {} B)",
                path.display(),
                file_len,
                expected_len,
                num_tokens_u64,
                bytes_per_token
            );
        }

        let num_tokens = usize::try_from(num_tokens_u64)
            .context("binary dataset num_tokens exceeds usize::MAX")?;

        // Stream in 4 MiB chunks (divisible by both 4 and 2 bytes).
        // Keep `SNNT0002` natively as `Vec<u16>` (2 B/token) to save 50% host RAM
        // (e.g. 9.31 GiB instead of 18.63 GiB for 5B-token corpora).
        let mut buf = vec![0u8; 4 * 1024 * 1024];
        let dataset = match format {
            BinDatasetFormat::Snnt0001 => {
                let mut tokens = Vec::with_capacity(num_tokens);
                loop {
                    let mut filled = 0usize;
                    while filled < buf.len() {
                        let n = file.read(&mut buf[filled..]).with_context(|| {
                            format!(
                                "failed reading token payload from '{}'",
                                path.display()
                            )
                        })?;
                        if n == 0 {
                            break;
                        }
                        filled += n;
                    }
                    if filled == 0 {
                        break;
                    }
                    let (chunks, remainder) = buf[..filled].as_chunks::<4>();
                    if !remainder.is_empty() {
                        bail!(
                            "binary dataset '{}' payload is not 4-byte aligned (trailing {} bytes)",
                            path.display(),
                            remainder.len()
                        );
                    }
                    tokens.extend(chunks.iter().map(|c| u32::from_le_bytes(*c)));
                }
                if tokens.len() != num_tokens {
                    bail!(
                        "binary dataset '{}' read {} tokens, expected {}",
                        path.display(),
                        tokens.len(),
                        num_tokens
                    );
                }
                Self::from_tokens(tokens, vocab_size, f64::from(val_ratio))?
            }
            BinDatasetFormat::Snnt0002 => {
                let mut tokens: Vec<u16> = Vec::with_capacity(num_tokens);
                loop {
                    let mut filled = 0usize;
                    while filled < buf.len() {
                        let n = file.read(&mut buf[filled..]).with_context(|| {
                            format!(
                                "failed reading token payload from '{}'",
                                path.display()
                            )
                        })?;
                        if n == 0 {
                            break;
                        }
                        filled += n;
                    }
                    if filled == 0 {
                        break;
                    }
                    let (chunks, remainder) = buf[..filled].as_chunks::<2>();
                    if !remainder.is_empty() {
                        bail!(
                            "binary dataset '{}' payload is not 2-byte aligned (trailing {} bytes)",
                            path.display(),
                            remainder.len()
                        );
                    }
                    tokens.extend(chunks.iter().map(|c| u16::from_le_bytes(*c)));
                }
                if tokens.len() != num_tokens {
                    bail!(
                        "binary dataset '{}' read {} tokens, expected {}",
                        path.display(),
                        tokens.len(),
                        num_tokens
                    );
                }
                Self::from_tokens_u16(tokens, vocab_size, f64::from(val_ratio))?
            }
        };

        Ok((dataset, vocab_size))
    }

    /// Loads a pre-tokenized `.bin` dataset and, when `ram_resident` is `true`, eagerly
    /// touches every 4 KiB page of both `train` and `val` token buffers into physical RAM
    /// (`--ram-resident`). Returns `(dataset, vocab_size, loaded_mib)`.
    pub fn from_bin_file_with_ram_resident(
        path: &Path,
        val_ratio: f32,
        ram_resident: bool,
    ) -> Result<(Self, usize, f64)> {
        let (dataset, vocab_size) = Self::from_bin_file(path, val_ratio)?;
        let loaded_mib = if ram_resident {
            dataset.preload_ram_resident()
        } else {
            (dataset.resident_bytes() as f64) / (1024.0 * 1024.0)
        };
        Ok((dataset, vocab_size, loaded_mib))
    }

    /// Total payload size in bytes currently held in host RAM across `train` and `val`.
    #[inline]
    pub fn resident_bytes(&self) -> usize {
        self.train.byte_len().saturating_add(self.val.byte_len())
    }

    /// Eagerly touches every 4 KiB OS page of the loaded `train` and `val` token buffers so
    /// the dataset is faulted into physical RAM prior to the training loop (`--ram-resident`).
    /// Returns the total MiB preloaded into RAM.
    pub fn preload_ram_resident(&self) -> f64 {
        let touched_bytes = self
            .train
            .touch_pages()
            .saturating_add(self.val.touch_pages());
        (touched_bytes as f64) / (1024.0 * 1024.0)
    }

    /// Convenience loader for byte-level datasets using the default 90%/10% split.
    pub fn from_bytes_file(path: impl AsRef<Path>) -> Result<Self> {
        Self::from_file(path, &TextTokenizer::Byte, DEFAULT_VAL_RATIO)
    }

    /// Tokenize an in-memory string and split into train/val.
    pub fn from_text(text: &str, tokenizer: &TextTokenizer, val_ratio: f64) -> Result<Self> {
        let tokens = tokenizer.try_encode(text)?;
        Self::from_tokens(tokens, tokenizer.vocab_size(), val_ratio)
    }

    /// Build a dataset directly from pre-tokenized IDs.
    pub fn from_tokens(tokens: Vec<u32>, vocab_size: usize, val_ratio: f64) -> Result<Self> {
        if !(0.0..1.0).contains(&val_ratio) {
            bail!("val_ratio must be in [0.0, 1.0), got {val_ratio}");
        }
        if tokens.len() < 2 {
            bail!(
                "dataset must contain at least 2 tokens, got {}",
                tokens.len()
            );
        }

        let train_len = if val_ratio == 0.0 {
            tokens.len()
        } else {
            let computed = ((tokens.len() as f64) * (1.0 - val_ratio)).round() as usize;
            computed.clamp(1, tokens.len().saturating_sub(1))
        };

        let mut train = tokens;
        let val = train.split_off(train_len);

        Ok(Self {
            train: TokenStorage::U32(train),
            val: TokenStorage::U32(val),
            vocab_size,
        })
    }

    /// Build a compact `u16` dataset directly from pre-tokenized `SNNT0002` IDs.
    pub fn from_tokens_u16(tokens: Vec<u16>, vocab_size: usize, val_ratio: f64) -> Result<Self> {
        if !(0.0..1.0).contains(&val_ratio) {
            bail!("val_ratio must be in [0.0, 1.0), got {val_ratio}");
        }
        if tokens.len() < 2 {
            bail!(
                "dataset must contain at least 2 tokens, got {}",
                tokens.len()
            );
        }

        let train_len = if val_ratio == 0.0 {
            tokens.len()
        } else {
            let computed = ((tokens.len() as f64) * (1.0 - val_ratio)).round() as usize;
            computed.clamp(1, tokens.len().saturating_sub(1))
        };

        let mut train = tokens;
        let val = train.split_off(train_len);

        Ok(Self {
            train: TokenStorage::U16(train),
            val: TokenStorage::U16(val),
            vocab_size,
        })
    }

    /// Number of tokens in the training split.
    pub fn train_len(&self) -> usize {
        self.train.len()
    }

    /// Number of tokens in the validation split.
    pub fn val_len(&self) -> usize {
        self.val.len()
    }

    /// Total number of tokens across train and val.
    pub fn total_len(&self) -> usize {
        self.train.len() + self.val.len()
    }

    /// Vocabulary size associated with this dataset.
    pub fn vocab_size(&self) -> usize {
        self.vocab_size
    }

    /// Slice view of training tokens (`u16` or `u32`).
    pub fn train_tokens(&self) -> TokenSlice<'_> {
        self.train.as_slice()
    }

    /// Slice view of validation tokens (`u16` or `u32`).
    pub fn val_tokens(&self) -> TokenSlice<'_> {
        self.val.as_slice()
    }

    /// Sample `(inputs, targets)` of shape `[batch_size, seq_len]` where
    /// `targets[b, t] == inputs[b, t + 1]` from the underlying token stream.
    pub fn sample_batch(
        &self,
        split: DatasetSplit,
        batch_size: usize,
        seq_len: usize,
        rng: &mut impl Rng,
        device: &Device,
    ) -> Result<(Tensor<2, Int>, Tensor<2, Int>)> {
        if batch_size == 0 || seq_len == 0 {
            bail!("batch_size ({batch_size}) and seq_len ({seq_len}) must be > 0");
        }

        let tokens = match split {
            DatasetSplit::Train => self.train.as_slice(),
            DatasetSplit::Val => self.val.as_slice(),
        };

        if tokens.len() <= seq_len {
            bail!(
                "{split:?} split has {} tokens, which is too short for seq_len={seq_len} (need at least {})",
                tokens.len(),
                seq_len + 1
            );
        }

        let max_start = tokens.len() - seq_len - 1;
        let total_elems = batch_size * seq_len;
        let mut input_ids = Vec::with_capacity(total_elems);
        let mut target_ids = Vec::with_capacity(total_elems);

        for _ in 0..batch_size {
            let start = rng.random_range(0..=max_start);
            tokens.extend_i64_range(start, seq_len, &mut input_ids);
            tokens.extend_i64_range(start + 1, seq_len, &mut target_ids);
        }

        let inputs = Tensor::<2, Int>::from_data(
            TensorData::new(input_ids, [batch_size, seq_len]),
            device,
        );
        let targets = Tensor::<2, Int>::from_data(
            TensorData::new(target_ids, [batch_size, seq_len]),
            device,
        );
        Ok((inputs, targets))
    }

    /// Sample a batch from the training split.
    pub fn sample_train_batch(
        &self,
        batch_size: usize,
        seq_len: usize,
        rng: &mut impl Rng,
        device: &Device,
    ) -> Result<(Tensor<2, Int>, Tensor<2, Int>)> {
        self.sample_batch(DatasetSplit::Train, batch_size, seq_len, rng, device)
    }

    /// Sample a batch from the validation split.
    pub fn sample_val_batch(
        &self,
        batch_size: usize,
        seq_len: usize,
        rng: &mut impl Rng,
        device: &Device,
    ) -> Result<(Tensor<2, Int>, Tensor<2, Int>)> {
        self.sample_batch(DatasetSplit::Val, batch_size, seq_len, rng, device)
    }
}

/// Single turn inside a multi-turn SFT / tool-trace JSONL record (`"turns"` or `"messages"`).
#[derive(Debug, Clone, PartialEq, Eq, Deserialize)]
pub struct SftTurn {
    /// Turn role: `"user"`, `"assistant"`, `"obs"` / `"tool"`, or `"system"`.
    pub role: String,
    /// Turn text content (may contain embedded `<|call|>...</|call|>` and `<|obs|>...</|obs|>` spans).
    #[serde(default)]
    pub content: String,
    /// Optional assistant reasoning text wrapped in `<|think|>...<|/think|>`.
    #[serde(default)]
    pub think: Option<String>,
}

/// Raw JSONL schema accepted by [`SftDataset`].
///
/// Supports:
/// - Primary chat+reasoning schema: `{"user", "think"?, "assistant"}`
/// - Alpaca-style fallback: `{"instruction", "input"?, "output", "think"?}`
/// - Multi-turn / tool-trace schema: `{"turns": [...]}` (or `"messages": [...]`)
#[derive(Debug, Clone, Deserialize)]
struct RawSftRecord {
    user: Option<String>,
    think: Option<String>,
    assistant: Option<String>,
    instruction: Option<String>,
    input: Option<String>,
    output: Option<String>,
    turns: Option<Vec<SftTurn>>,
    messages: Option<Vec<SftTurn>>,
}

/// Normalized single or multi-turn SFT record parsed from JSONL.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct SftRecord {
    pub user: String,
    pub think: Option<String>,
    pub assistant: String,
    /// Non-empty when parsed from a multi-turn `"turns"` / `"messages"` JSONL object.
    pub turns: Vec<SftTurn>,
}

/// Splits `text` into contiguous `(segment, mask)` slices enforcing Section 3.4 & 5.5's
/// strict observation loss-masking rule:
/// - Every character inside `<|obs|> ... </|obs|>` (INCLUDING both `<|obs|>` and `</|obs|>` tags,
///   as well as any unclosed trailing `<|obs|>...`) receives `mask = 0.0`.
/// - All text outside `<|obs|> ... </|obs|>` (including `<|call|> ... </|call|>` and post-`</|obs|>`
///   continuations) receives `default_mask`.
pub fn split_obs_masked_segments(text: &str, default_mask: f32) -> Vec<(String, f32)> {
    let mut out = Vec::new();
    if text.is_empty() {
        return out;
    }
    if default_mask == 0.0 {
        out.push((text.to_string(), 0.0));
        return out;
    }

    let mut rest = text;
    while let Some(open_idx) = rest.find(OBS_OPEN_TAG) {
        if open_idx > 0 {
            out.push((rest[..open_idx].to_string(), default_mask));
        }
        let after_open = &rest[open_idx + OBS_OPEN_TAG.len()..];
        if let Some(close_rel) = after_open.find(OBS_CLOSE_TAG) {
            let obs_end = open_idx + OBS_OPEN_TAG.len() + close_rel + OBS_CLOSE_TAG.len();
            out.push((rest[open_idx..obs_end].to_string(), 0.0));
            rest = &rest[obs_end..];
        } else {
            // Unclosed `<|obs|>` — mask remainder conservatively to prevent hallucinated observations.
            out.push((rest[open_idx..].to_string(), 0.0));
            rest = "";
            break;
        }
    }
    if !rest.is_empty() {
        out.push((rest.to_string(), default_mask));
    }
    out
}

impl SftRecord {
    /// Parse one JSONL line into an [`SftRecord`].
    pub fn from_json_line(line: &str) -> Result<Self> {
        let raw: RawSftRecord = serde_json::from_str(line)
            .with_context(|| format!("invalid SFT JSON object: {line}"))?;

        let think = raw.think.filter(|t| !t.trim().is_empty());

        if let Some(turns) = raw.turns.or(raw.messages) {
            if turns.is_empty() {
                bail!("SFT JSONL \"turns\"/\"messages\" array must not be empty");
            }
            return Ok(Self {
                user: String::new(),
                think: None,
                assistant: String::new(),
                turns,
            });
        }

        if let (Some(user), Some(assistant)) = (raw.user, raw.assistant) {
            return Ok(Self {
                user,
                think,
                assistant,
                turns: Vec::new(),
            });
        }

        if let (Some(instruction), Some(output)) = (raw.instruction, raw.output) {
            let user = match raw.input {
                Some(inp) if !inp.trim().is_empty() => format!("{instruction}\n{inp}"),
                _ => instruction,
            };
            return Ok(Self {
                user,
                think,
                assistant: output,
                turns: Vec::new(),
            });
        }

        bail!(
            "SFT JSONL line must contain (\"user\", \"assistant\"), (\"instruction\", \"output\"), or (\"turns\"/\"messages\")"
        );
    }

    /// Format a single-turn record into `(prompt_prefix, response_suffix)` strings:
    /// - Prompt (`mask = 0.0`): `<|bos|><|user|>\n{user}\n<|assistant|>\n`
    /// - Response (`mask = 1.0`, except `<|obs|>...</|obs|>` spans which get `0.0`):
    ///   `<|think|>\n{think}\n<|/think|>\n{assistant}<|eos|>` if `think` is non-empty,
    ///   else `{assistant}<|eos|>`.
    pub fn format_parts(&self) -> (String, String) {
        let prompt = format!("<|bos|><|user|>\n{}\n<|assistant|>\n", self.user);
        let response = match self.think.as_deref() {
            Some(thought) if !thought.trim().is_empty() => {
                format!("<|think|>\n{thought}\n<|/think|>\n{}<|eos|>", self.assistant)
            }
            _ => format!("{}<|eos|>", self.assistant),
        };
        (prompt, response)
    }

    /// Builds ordered `(text_segment, loss_mask)` spans for tokenization.
    ///
    /// - Prompt / user / system / header tokens (`<|bos|>`, `<|user|>`, `<|assistant|>\n`) get `0.0`.
    /// - Assistant reasoning (`<|think|>...<|/think|>`), tool calls (`<|call|>...</|call|>`),
    ///   answers, and `<|eos|>` get `1.0`.
    /// - EVERY `<|obs|> ... </|obs|>` span (including tags themselves) and any `"obs"`/`"tool"`
    ///   role turn ALWAYS gets `0.0`.
    pub fn build_masked_segments(&self) -> Result<Vec<(String, f32)>> {
        if self.turns.is_empty() {
            let (prompt, response) = self.format_parts();
            let mut segments = vec![(prompt, 0.0f32)];
            segments.extend(split_obs_masked_segments(&response, 1.0f32));
            return Ok(segments);
        }

        let mut segments: Vec<(String, f32)> = Vec::new();
        let mut is_first_turn = true;
        let mut in_assistant_turn = false;

        for (idx, turn) in self.turns.iter().enumerate() {
            let role = turn.role.trim().to_ascii_lowercase();
            let next_is_obs = self
                .turns
                .get(idx + 1)
                .is_some_and(|t| matches!(t.role.trim().to_ascii_lowercase().as_str(), "obs" | "tool"));

            match role.as_str() {
                "system" => {
                    let prefix = if is_first_turn { "<|bos|>" } else { "" };
                    segments.push((format!("{prefix}{}\n", turn.content), 0.0));
                    is_first_turn = false;
                    in_assistant_turn = false;
                }
                "user" => {
                    let prefix = if is_first_turn {
                        "<|bos|><|user|>\n"
                    } else {
                        "<|user|>\n"
                    };
                    segments.push((format!("{prefix}{}\n", turn.content), 0.0));
                    is_first_turn = false;
                    in_assistant_turn = false;
                }
                "obs" | "tool" => {
                    let trimmed = turn.content.trim();
                    let wrapped = if trimmed.starts_with(OBS_OPEN_TAG) && trimmed.ends_with(OBS_CLOSE_TAG) {
                        turn.content.clone()
                    } else {
                        format!("{OBS_OPEN_TAG}\n{}\n{OBS_CLOSE_TAG}\n", turn.content)
                    };
                    segments.push((wrapped, 0.0));
                    is_first_turn = false;
                    // Observation sits inside an ongoing assistant tool-use turn.
                }
                "assistant" => {
                    if !in_assistant_turn {
                        let prefix = if is_first_turn {
                            "<|bos|><|assistant|>\n"
                        } else {
                            "<|assistant|>\n"
                        };
                        segments.push((prefix.to_string(), 0.0));
                        is_first_turn = false;
                        in_assistant_turn = true;
                    }
                    let mut body = match turn.think.as_deref() {
                        Some(thought) if !thought.trim().is_empty() => {
                            format!("<|think|>\n{thought}\n<|/think|>\n{}", turn.content)
                        }
                        _ => turn.content.clone(),
                    };
                    // Emit `<|eos|>` only at the end of a completed assistant turn (not right before an `"obs"` turn).
                    if !next_is_obs {
                        body.push_str("<|eos|>");
                        in_assistant_turn = false;
                    }
                    segments.extend(split_obs_masked_segments(&body, 1.0f32));
                }
                other => {
                    bail!("unsupported SFT turn role '{other}' (expected user, assistant, obs, tool, or system)");
                }
            }
        }

        Ok(segments)
    }
}

/// Pre-tokenized SFT example storing the concatenated token IDs, the initial `prompt_len`
/// boundary, and the exact per-token target `token_mask` (`1.0` for trainable response/think/call/eos
/// targets, `0.0` for prompt tokens and every `<|obs|> ... </|obs|>` token including tags).
#[derive(Debug, Clone, PartialEq)]
pub struct SftSample {
    pub tokens: Vec<u32>,
    pub prompt_len: usize,
    pub token_mask: Vec<f32>,
}

/// Supervised Fine-Tuning (SFT) dataset loaded from JSONL with deterministic train/val split
/// and masked next-token batch sampling (`loss_mask == 1.0` ONLY on response+think+eos targets).
#[derive(Debug, Clone)]
pub struct SftDataset {
    train: Vec<SftSample>,
    val: Vec<SftSample>,
    vocab_size: usize,
    pad_id: u32,
}

impl SftDataset {
    /// Load and tokenize an SFT JSONL file with train/val split.
    pub fn from_jsonl_file(
        path: impl AsRef<Path>,
        tokenizer: &TextTokenizer,
        val_ratio: f64,
    ) -> Result<Self> {
        let path_ref = path.as_ref();
        let file = File::open(path_ref).with_context(|| {
            format!("failed to open SFT JSONL file '{}'", path_ref.display())
        })?;
        let reader = BufReader::new(file);
        Self::from_jsonl_reader(reader, tokenizer, val_ratio).with_context(|| {
            format!("failed to parse SFT JSONL file '{}'", path_ref.display())
        })
    }

    /// Parse and tokenize SFT JSONL records from an in-memory string.
    pub fn from_jsonl_str(
        content: &str,
        tokenizer: &TextTokenizer,
        val_ratio: f64,
    ) -> Result<Self> {
        Self::from_jsonl_reader(content.as_bytes(), tokenizer, val_ratio)
    }

    fn from_jsonl_reader<R: BufRead>(
        reader: R,
        tokenizer: &TextTokenizer,
        val_ratio: f64,
    ) -> Result<Self> {
        if !(0.0..1.0).contains(&val_ratio) {
            bail!("val_ratio must be in [0.0, 1.0), got {val_ratio}");
        }

        let mut samples = Vec::new();
        for (line_idx, line_res) in reader.lines().enumerate() {
            let line = line_res.with_context(|| format!("failed reading line {}", line_idx + 1))?;
            let trimmed = line.trim();
            if trimmed.is_empty() {
                continue;
            }
            let record = SftRecord::from_json_line(trimmed)
                .with_context(|| format!("error on JSONL line {}", line_idx + 1))?;
            let segments = record
                .build_masked_segments()
                .with_context(|| format!("error formatting SFT line {}", line_idx + 1))?;

            let mut tokens = Vec::new();
            let mut token_mask = Vec::new();
            for (seg_text, seg_mask) in segments {
                if seg_text.is_empty() {
                    continue;
                }
                let seg_ids = tokenizer.try_encode(&seg_text)?;
                token_mask.resize(token_mask.len() + seg_ids.len(), seg_mask);
                tokens.extend_from_slice(&seg_ids);
            }

            let prompt_len = token_mask
                .iter()
                .position(|&m| m > 0.0)
                .unwrap_or(tokens.len());
            let trainable_tokens = token_mask.iter().filter(|&&m| m > 0.0).count();
            if prompt_len == 0 || trainable_tokens == 0 {
                bail!(
                    "SFT line {} produced empty prompt ({}) or trainable response ({}) tokens",
                    line_idx + 1,
                    prompt_len,
                    trainable_tokens
                );
            }
            samples.push(SftSample {
                tokens,
                prompt_len,
                token_mask,
            });
        }

        if samples.is_empty() {
            bail!("SFT JSONL dataset contains no valid records");
        }

        let train_len = if val_ratio == 0.0 || samples.len() == 1 {
            samples.len()
        } else {
            let computed = ((samples.len() as f64) * (1.0 - val_ratio)).round() as usize;
            computed.clamp(1, samples.len().saturating_sub(1))
        };

        let mut train = samples;
        let val = train.split_off(train_len);
        let pad_id = tokenizer.special_tokens().eos.unwrap_or(0);

        Ok(Self {
            train,
            val,
            vocab_size: tokenizer.vocab_size(),
            pad_id,
        })
    }

    /// Number of SFT examples in the training split.
    pub fn train_len(&self) -> usize {
        self.train.len()
    }

    /// Number of SFT examples in the validation split.
    pub fn val_len(&self) -> usize {
        self.val.len()
    }

    /// Total number of SFT examples across train and val.
    pub fn total_len(&self) -> usize {
        self.train.len() + self.val.len()
    }

    /// Vocabulary size associated with this dataset.
    pub fn vocab_size(&self) -> usize {
        self.vocab_size
    }

    /// Token ID used for right-padding sequences shorter than `seq_len`.
    pub fn pad_id(&self) -> u32 {
        self.pad_id
    }

    /// Slice of tokenized training examples.
    pub fn train_samples(&self) -> &[SftSample] {
        &self.train
    }

    /// Slice of tokenized validation examples.
    pub fn val_samples(&self) -> &[SftSample] {
        &self.val
    }

    /// Sample `(inputs, targets, loss_mask)` of shape `[batch_size, seq_len]` where:
    /// - `targets[b, t] == inputs[b, t + 1]` on non-padded positions
    /// - `loss_mask[b, t] == 1.0` ONLY when `targets[b, t]` belongs to the response/think/eos suffix
    /// - `loss_mask[b, t] == 0.0` on all prompt targets and right-padded positions.
    pub fn sample_batch(
        &self,
        split: DatasetSplit,
        batch_size: usize,
        seq_len: usize,
        rng: &mut impl Rng,
        device: &Device,
    ) -> Result<(Tensor<2, Int>, Tensor<2, Int>, Tensor<2>)> {
        if batch_size == 0 || seq_len == 0 {
            bail!("batch_size ({batch_size}) and seq_len ({seq_len}) must be > 0");
        }

        let samples = match split {
            DatasetSplit::Train => &self.train,
            DatasetSplit::Val => &self.val,
        };

        if samples.is_empty() {
            bail!("{split:?} SFT split is empty");
        }

        let total_elems = batch_size * seq_len;
        let mut input_ids = Vec::with_capacity(total_elems);
        let mut target_ids = Vec::with_capacity(total_elems);
        let mut mask_vals = Vec::with_capacity(total_elems);

        for _ in 0..batch_size {
            let idx = rng.random_range(0..samples.len());
            let sample = &samples[idx];
            let pairs = sample.tokens.len().saturating_sub(1).min(seq_len);

            for t in 0..pairs {
                input_ids.push(sample.tokens[t] as i64);
                target_ids.push(sample.tokens[t + 1] as i64);
                // Target is at index `t + 1`; use per-token mask (0.0 on prompt & `<|obs|>...</|obs|>`).
                mask_vals.push(sample.token_mask[t + 1]);
            }

            for _ in pairs..seq_len {
                input_ids.push(self.pad_id as i64);
                target_ids.push(self.pad_id as i64);
                mask_vals.push(0.0f32);
            }
        }

        let inputs = Tensor::<2, Int>::from_data(
            TensorData::new(input_ids, [batch_size, seq_len]),
            device,
        );
        let targets = Tensor::<2, Int>::from_data(
            TensorData::new(target_ids, [batch_size, seq_len]),
            device,
        );
        let loss_mask = Tensor::<2>::from_data(
            TensorData::new(mask_vals, [batch_size, seq_len]),
            device,
        );
        Ok((inputs, targets, loss_mask))
    }

    /// Sample a masked training batch.
    pub fn sample_train_batch(
        &self,
        batch_size: usize,
        seq_len: usize,
        rng: &mut impl Rng,
        device: &Device,
    ) -> Result<(Tensor<2, Int>, Tensor<2, Int>, Tensor<2>)> {
        self.sample_batch(DatasetSplit::Train, batch_size, seq_len, rng, device)
    }

    /// Sample a masked validation batch.
    pub fn sample_val_batch(
        &self,
        batch_size: usize,
        seq_len: usize,
        rng: &mut impl Rng,
        device: &Device,
    ) -> Result<(Tensor<2, Int>, Tensor<2, Int>, Tensor<2>)> {
        self.sample_batch(DatasetSplit::Val, batch_size, seq_len, rng, device)
    }
}

/// Single candidate response in a [`GrpoPromptRecord`].
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct GrpoResponse {
    /// Model-generated response text (may contain `<|think|>`, `<|call|>`, and `<|obs|>...`).
    pub text: String,
    /// Optional pre-computed scalar reward (e.g. from `snn-harness --rft-rollout` / L3).
    /// When `None`, [`score_verifiable_response`] computes an online verifiable reward.
    #[serde(default)]
    pub reward: Option<f32>,
}

/// Raw GRPO JSONL prompt group:
/// `{"user", "expected_answer"?, "rust_test"?, "responses": [{"text", "reward"?}]?}`.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct GrpoPromptRecord {
    pub user: String,
    #[serde(default)]
    pub expected_answer: Option<String>,
    #[serde(default)]
    pub rust_test: Option<String>,
    #[serde(default)]
    pub responses: Vec<GrpoResponse>,
}

/// Computes exact GRPO Group-Relative Advantages:
/// `A_i = (r_i - mean(r)) / (std(r) + 1e-6)`.
pub fn compute_group_advantages(rewards: &[f32]) -> Vec<f32> {
    if rewards.is_empty() {
        return Vec::new();
    }
    let n = rewards.len() as f64;
    let mean = rewards.iter().map(|&r| r as f64).sum::<f64>() / n;
    let var = rewards
        .iter()
        .map(|&r| {
            let d = (r as f64) - mean;
            d * d
        })
        .sum::<f64>()
        / n;
    let denom = var.sqrt() + 1e-6;
    rewards
        .iter()
        .map(|&r| (((r as f64) - mean) / denom) as f32)
        .collect()
}

/// Extracts the final answer portion of a response (stripping `<|think|>...<|/think|>` and
/// `<|obs|>...</|obs|>` blocks) for verifiable exact/numeric matching.
fn extract_final_answer_text(response_text: &str) -> String {
    let mut text = response_text.to_string();
    // Strip `<|think|>...<|/think|>` if closed
    while let Some(s) = text.find("<|think|>") {
        let after = &text[s + "<|think|>".len()..];
        if let Some(e) = after.find("<|/think|>") {
            let end = s + "<|think|>".len() + e + "<|/think|>".len();
            text.replace_range(s..end, "");
        } else {
            break;
        }
    }
    // Strip `<|call|>...</|call|>` and `<|obs|>...</|obs|>` blocks
    for (open, close) in [("<|call|>", "</|call|>"), (OBS_OPEN_TAG, OBS_CLOSE_TAG)] {
        while let Some(s) = text.find(open) {
            let after = &text[s + open.len()..];
            if let Some(e) = after.find(close) {
                let end = s + open.len() + e + close.len();
                text.replace_range(s..end, "");
            } else {
                break;
            }
        }
    }
    text.replace("<|eos|>", "").trim().to_string()
}

/// Computes an online verifiable scalar reward for a GRPO rollout candidate when no
/// pre-computed `"reward"` is supplied:
/// - `+0.1` format bonus if `<|think|>` and `<|/think|>` are properly paired in order.
/// - `+1.0` if `expected_answer` matches the extracted final answer (exact trimmed match,
///   exact numeric match within `1e-6`, or last-token numeric match).
/// - `+1.0` if `rust_test` is present and an `<|obs|>` block reported `OK`.
pub fn score_verifiable_response(
    response_text: &str,
    expected_answer: Option<&str>,
    rust_test: Option<&str>,
) -> f32 {
    let mut reward = 0.0f32;

    // 1. `<|think|>...<|/think|>` format adherence bonus
    if let Some(t_open) = response_text.find("<|think|>")
        && let Some(t_close_rel) = response_text[t_open + "<|think|>".len()..].find("<|/think|>")
        && t_close_rel > 0
    {
        reward += 0.1;
    }

    // 2. Verifiable answer check (calc / math / exact QA)
    if let Some(expected_raw) = expected_answer {
        let expected = expected_raw.trim();
        if !expected.is_empty() {
            let final_ans = extract_final_answer_text(response_text);
            let mut matched = final_ans == expected
                || final_ans.lines().last().is_some_and(|l| l.trim() == expected);
            if !matched && let Ok(exp_num) = expected.parse::<f64>() {
                // Check final numeric token in the extracted answer
                let last_num = final_ans
                    .split(|c: char| !(c.is_ascii_digit() || c == '.' || c == '-'))
                    .filter(|tok| !tok.is_empty() && *tok != "-" && *tok != ".")
                    .filter_map(|tok| tok.parse::<f64>().ok())
                    .next_back();
                if let Some(got_num) = last_num
                    && (got_num - exp_num).abs() <= 1e-6 * exp_num.abs().max(1.0)
                {
                    matched = true;
                }
            }
            if matched {
                reward += 1.0;
            }
        }
    }

    // 3. Verifiable rust_check observation check (if prompt includes rust_test)
    if rust_test.is_some_and(|s| !s.trim().is_empty()) {
        let mut rest = response_text;
        while let Some(s) = rest.find(OBS_OPEN_TAG) {
            let after = &rest[s + OBS_OPEN_TAG.len()..];
            if let Some(e) = after.find(OBS_CLOSE_TAG) {
                let obs_body = after[..e].trim();
                if obs_body == "OK" || obs_body.starts_with("OK\n") || obs_body.starts_with("OK:") {
                    reward += 1.0;
                    break;
                }
                rest = &after[e + OBS_CLOSE_TAG.len()..];
            } else {
                break;
            }
        }
    }

    reward
}

/// Tokenized prompt + single candidate response with exact per-token loss mask
/// (`0.0` on prompt tokens and every `<|obs|> ... </|obs|>` token including tags).
#[derive(Debug, Clone)]
pub struct TokenizedGrpoCandidate {
    pub tokens: Vec<u32>,
    pub token_mask: Vec<f32>,
    pub reward: f32,
}

/// Tokenizes a `(user_prompt, response_text)` pair for GRPO with strict `<|obs|>...</|obs|>`
/// loss masking (`0.0` on prompt and observation tokens, `1.0` on trainable response tokens).
pub fn tokenize_grpo_candidate(
    user_prompt: &str,
    response_text: &str,
    reward: f32,
    tokenizer: &TextTokenizer,
) -> Result<TokenizedGrpoCandidate> {
    let prompt_str = format!("<|bos|><|user|>\n{user_prompt}\n<|assistant|>\n");
    let response_with_eos = if response_text.ends_with("<|eos|>") {
        response_text.to_string()
    } else {
        format!("{response_text}<|eos|>")
    };

    let mut tokens = tokenizer.try_encode(&prompt_str)?;
    let mut token_mask = vec![0.0f32; tokens.len()];

    for (seg_text, seg_mask) in split_obs_masked_segments(&response_with_eos, 1.0f32) {
        if seg_text.is_empty() {
            continue;
        }
        let seg_ids = tokenizer.try_encode(&seg_text)?;
        token_mask.resize(token_mask.len() + seg_ids.len(), seg_mask);
        tokens.extend_from_slice(&seg_ids);
    }

    Ok(TokenizedGrpoCandidate {
        tokens,
        token_mask,
        reward,
    })
}

/// GRPO RLVR dataset loaded from JSONL prompt groups.
#[derive(Debug, Clone)]
pub struct GrpoDataset {
    records: Vec<GrpoPromptRecord>,
    pad_id: u32,
    vocab_size: usize,
}

impl GrpoDataset {
    /// Load GRPO prompt groups from a JSONL file.
    pub fn from_jsonl_file(path: impl AsRef<Path>, tokenizer: &TextTokenizer) -> Result<Self> {
        let path_ref = path.as_ref();
        let file = File::open(path_ref).with_context(|| {
            format!("failed to open GRPO JSONL file '{}'", path_ref.display())
        })?;
        Self::from_jsonl_reader(BufReader::new(file), tokenizer)
            .with_context(|| format!("failed to parse GRPO JSONL file '{}'", path_ref.display()))
    }

    /// Parse GRPO prompt groups from an in-memory JSONL string.
    pub fn from_jsonl_str(content: &str, tokenizer: &TextTokenizer) -> Result<Self> {
        Self::from_jsonl_reader(content.as_bytes(), tokenizer)
    }

    fn from_jsonl_reader<R: BufRead>(reader: R, tokenizer: &TextTokenizer) -> Result<Self> {
        let mut records = Vec::new();
        for (line_idx, line_res) in reader.lines().enumerate() {
            let line = line_res.with_context(|| format!("failed reading line {}", line_idx + 1))?;
            let trimmed = line.trim();
            if trimmed.is_empty() {
                continue;
            }
            let rec: GrpoPromptRecord = serde_json::from_str(trimmed)
                .with_context(|| format!("invalid GRPO JSONL object on line {}", line_idx + 1))?;
            if rec.user.trim().is_empty() {
                bail!("GRPO JSONL line {} has empty \"user\" prompt", line_idx + 1);
            }
            records.push(rec);
        }
        if records.is_empty() {
            bail!("GRPO JSONL dataset contains no valid prompt groups");
        }
        let pad_id = tokenizer.special_tokens().eos.unwrap_or(0);
        Ok(Self {
            records,
            pad_id,
            vocab_size: tokenizer.vocab_size(),
        })
    }

    pub fn len(&self) -> usize {
        self.records.len()
    }

    pub fn is_empty(&self) -> bool {
        self.records.is_empty()
    }

    pub fn pad_id(&self) -> u32 {
        self.pad_id
    }

    pub fn vocab_size(&self) -> usize {
        self.vocab_size
    }

    pub fn records(&self) -> &[GrpoPromptRecord] {
        &self.records
    }

    /// Packs a group of [`TokenizedGrpoCandidate`]s into padded tensors
    /// `(inputs [G, T], targets [G, T], loss_mask [G, T], advantages [G])`.
    pub fn collate_group(
        &self,
        candidates: &[TokenizedGrpoCandidate],
        max_seq_len: usize,
        device: &Device,
    ) -> Result<(Tensor<2, Int>, Tensor<2, Int>, Tensor<2>, Tensor<1>)> {
        if candidates.is_empty() {
            bail!("GRPO group must contain at least 1 candidate");
        }
        if max_seq_len == 0 {
            bail!("max_seq_len must be > 0");
        }

        let g = candidates.len();
        let max_pairs = candidates
            .iter()
            .map(|c| c.tokens.len().saturating_sub(1))
            .max()
            .unwrap_or(1)
            .clamp(1, max_seq_len);

        let rewards: Vec<f32> = candidates.iter().map(|c| c.reward).collect();
        let advantages = compute_group_advantages(&rewards);

        let mut input_ids = Vec::with_capacity(g * max_pairs);
        let mut target_ids = Vec::with_capacity(g * max_pairs);
        let mut mask_vals = Vec::with_capacity(g * max_pairs);

        for cand in candidates {
            let pairs = cand.tokens.len().saturating_sub(1).min(max_pairs);
            for t in 0..pairs {
                input_ids.push(cand.tokens[t] as i64);
                target_ids.push(cand.tokens[t + 1] as i64);
                mask_vals.push(cand.token_mask[t + 1]);
            }
            for _ in pairs..max_pairs {
                input_ids.push(self.pad_id as i64);
                target_ids.push(self.pad_id as i64);
                mask_vals.push(0.0f32);
            }
        }

        let inputs = Tensor::<2, Int>::from_data(TensorData::new(input_ids, [g, max_pairs]), device);
        let targets =
            Tensor::<2, Int>::from_data(TensorData::new(target_ids, [g, max_pairs]), device);
        let loss_mask = Tensor::<2>::from_data(TensorData::new(mask_vals, [g, max_pairs]), device);
        let adv_tensor = Tensor::<1>::from_data(TensorData::new(advantages, [g]), device);
        Ok((inputs, targets, loss_mask, adv_tensor))
    }
}

/// Default double-buffer capacity (`2` in-flight host batches) for [`PrefetchBatchSampler`].
pub const DEFAULT_PREFETCH_BUFFER_CAPACITY: usize = 2;

/// Host-prepared microbatch produced by [`PrefetchBatchSampler`] on a background worker thread.
#[derive(Debug, Clone, PartialEq)]
pub struct PrefetchedBatch {
    /// Batch dimension `B`.
    pub batch_size: usize,
    /// Sequence length `T`.
    pub seq_len: usize,
    /// Flattened `[batch_size * seq_len]` input token IDs (`i64`).
    pub inputs: Vec<i64>,
    /// Flattened `[batch_size * seq_len]` shifted next-token target IDs (`i64`).
    pub targets: Vec<i64>,
    /// Optional flattened `[batch_size * seq_len]` FP32 target loss mask (`Some` for SFT, `None` for LM).
    pub loss_mask: Option<Vec<f32>>,
}

impl PrefetchedBatch {
    /// Converts host vectors into `(input_data, target_data, optional_mask_data)` [`TensorData`] buffers.
    pub fn into_tensor_data(self) -> (TensorData, TensorData, Option<TensorData>) {
        let shape = [self.batch_size, self.seq_len];
        let input_data = TensorData::new(self.inputs, shape);
        let target_data = TensorData::new(self.targets, shape);
        let mask_data = self.loss_mask.map(|m| TensorData::new(m, shape));
        (input_data, target_data, mask_data)
    }

    /// Uploads `(inputs, targets)` directly onto `device` as `[batch_size, seq_len]` integer tensors.
    pub fn into_lm_tensors(self, device: &Device) -> (Tensor<2, Int>, Tensor<2, Int>) {
        let (in_data, tgt_data, _) = self.into_tensor_data();
        (
            Tensor::<2, Int>::from_data(in_data, device),
            Tensor::<2, Int>::from_data(tgt_data, device),
        )
    }

    /// Uploads `(inputs, targets, optional_loss_mask)` directly onto `device`.
    pub fn into_tensors(
        self,
        device: &Device,
    ) -> (Tensor<2, Int>, Tensor<2, Int>, Option<Tensor<2>>) {
        let (in_data, tgt_data, mask_data) = self.into_tensor_data();
        (
            Tensor::<2, Int>::from_data(in_data, device),
            Tensor::<2, Int>::from_data(tgt_data, device),
            mask_data.map(|m| Tensor::<2>::from_data(m, device)),
        )
    }
}

/// Shared dataset source backing [`PrefetchBatchSampler`] across LM (`SNNT0001`/`SNNT0002`/text)
/// and masked SFT modes.
#[derive(Clone, Debug)]
pub enum PrefetchDatasetSource {
    /// Pre-tokenized LM token dataset (`SNNT0002` `u16`, `SNNT0001` `u32`, or text corpus).
    Lm(Arc<TokenDataset>),
    /// Masked SFT dataset.
    Sft(Arc<SftDataset>),
}

/// Double-buffered background batch prefetcher overlapping host token window slicing and
/// `TensorData` preparation with GPU/CPU forward-backward execution (`--train-fast`).
///
/// Guarantees **exact bit-for-bit RNG batch sequence parity** with synchronous
/// [`TokenDataset::sample_train_batch`] and [`SftDataset::sample_train_batch`] when initialized
/// with the same `seed`.
pub struct PrefetchBatchSampler {
    rx: Option<Receiver<PrefetchedBatch>>,
    stop: Arc<AtomicBool>,
    worker: Option<JoinHandle<()>>,
    batch_size: usize,
    seq_len: usize,
    buffer_capacity: usize,
}

impl PrefetchBatchSampler {
    /// Spawns a double-buffered (`capacity = 2`) prefetcher for a [`TokenDataset`].
    pub fn from_token_dataset(
        dataset: Arc<TokenDataset>,
        batch_size: usize,
        seq_len: usize,
        seed: u64,
    ) -> Result<Self> {
        Self::with_capacity(
            PrefetchDatasetSource::Lm(dataset),
            batch_size,
            seq_len,
            seed,
            DEFAULT_PREFETCH_BUFFER_CAPACITY,
        )
    }

    /// Spawns a double-buffered (`capacity = 2`) prefetcher for an [`SftDataset`].
    pub fn from_sft_dataset(
        dataset: Arc<SftDataset>,
        batch_size: usize,
        seq_len: usize,
        seed: u64,
    ) -> Result<Self> {
        Self::with_capacity(
            PrefetchDatasetSource::Sft(dataset),
            batch_size,
            seq_len,
            seed,
            DEFAULT_PREFETCH_BUFFER_CAPACITY,
        )
    }

    /// Spawns a background prefetcher with explicit bounded channel `buffer_capacity` (`>= 1`).
    pub fn with_capacity(
        source: PrefetchDatasetSource,
        batch_size: usize,
        seq_len: usize,
        seed: u64,
        buffer_capacity: usize,
    ) -> Result<Self> {
        if batch_size == 0 || seq_len == 0 {
            bail!("batch_size ({batch_size}) and seq_len ({seq_len}) must be > 0");
        }
        let cap = buffer_capacity.max(1);

        match &source {
            PrefetchDatasetSource::Lm(ds) => {
                if ds.train_len() <= seq_len {
                    bail!(
                        "Train split has {} tokens, which is too short for seq_len={seq_len} (need at least {})",
                        ds.train_len(),
                        seq_len + 1
                    );
                }
            }
            PrefetchDatasetSource::Sft(ds) => {
                if ds.train_samples().is_empty() {
                    bail!("Train SFT split is empty");
                }
            }
        }

        let (tx, rx) = mpsc::sync_channel::<PrefetchedBatch>(cap);
        let stop = Arc::new(AtomicBool::new(false));
        let worker_stop = Arc::clone(&stop);

        let worker = thread::Builder::new()
            .name("snn-data-prefetch".to_string())
            .spawn(move || {
                let mut rng = StdRng::seed_from_u64(seed);
                let total_elems = batch_size * seq_len;
                while !worker_stop.load(Ordering::Relaxed) {
                    let batch = match &source {
                        PrefetchDatasetSource::Lm(ds) => {
                            let tokens = ds.train_tokens();
                            let max_start = tokens.len() - seq_len - 1;
                            let mut inputs = Vec::with_capacity(total_elems);
                            let mut targets = Vec::with_capacity(total_elems);
                            for _ in 0..batch_size {
                                let start = rng.random_range(0..=max_start);
                                tokens.extend_i64_range(start, seq_len, &mut inputs);
                                tokens.extend_i64_range(start + 1, seq_len, &mut targets);
                            }
                            PrefetchedBatch {
                                batch_size,
                                seq_len,
                                inputs,
                                targets,
                                loss_mask: None,
                            }
                        }
                        PrefetchDatasetSource::Sft(ds) => {
                            let samples = ds.train_samples();
                            let pad_id = ds.pad_id();
                            let mut inputs = Vec::with_capacity(total_elems);
                            let mut targets = Vec::with_capacity(total_elems);
                            let mut mask_vals = Vec::with_capacity(total_elems);
                            for _ in 0..batch_size {
                                let idx = rng.random_range(0..samples.len());
                                let sample = &samples[idx];
                                let pairs = sample.tokens.len().saturating_sub(1).min(seq_len);
                                for t in 0..pairs {
                                    inputs.push(sample.tokens[t] as i64);
                                    targets.push(sample.tokens[t + 1] as i64);
                                    mask_vals.push(sample.token_mask[t + 1]);
                                }
                                for _ in pairs..seq_len {
                                    inputs.push(pad_id as i64);
                                    targets.push(pad_id as i64);
                                    mask_vals.push(0.0f32);
                                }
                            }
                            PrefetchedBatch {
                                batch_size,
                                seq_len,
                                inputs,
                                targets,
                                loss_mask: Some(mask_vals),
                            }
                        }
                    };
                    if tx.send(batch).is_err() {
                        break;
                    }
                }
            })
            .context("failed to spawn background data prefetch thread")?;

        Ok(Self {
            rx: Some(rx),
            stop,
            worker: Some(worker),
            batch_size,
            seq_len,
            buffer_capacity: cap,
        })
    }

    /// Configured micro-batch size `B`.
    #[inline]
    pub fn batch_size(&self) -> usize {
        self.batch_size
    }

    /// Configured sequence length `T`.
    #[inline]
    pub fn seq_len(&self) -> usize {
        self.seq_len
    }

    /// Bounded double-buffer capacity (`2` by default).
    #[inline]
    pub fn buffer_capacity(&self) -> usize {
        self.buffer_capacity
    }

    /// Pops the next pre-sampled host [`PrefetchedBatch`] from the double buffer.
    pub fn next_batch(&self) -> Result<PrefetchedBatch> {
        let rx = self
            .rx
            .as_ref()
            .context("PrefetchBatchSampler has already been closed")?;
        rx.recv()
            .map_err(|_| anyhow::anyhow!("background PrefetchBatchSampler thread terminated unexpectedly"))
    }

    /// Pops the next pre-sampled LM `(inputs, targets)` tensors directly onto `device`.
    pub fn next_lm_batch(&self, device: &Device) -> Result<(Tensor<2, Int>, Tensor<2, Int>)> {
        Ok(self.next_batch()?.into_lm_tensors(device))
    }

    /// Pops the next pre-sampled `(inputs, targets, optional_loss_mask)` tensors onto `device`.
    pub fn next_tensors(
        &self,
        device: &Device,
    ) -> Result<(Tensor<2, Int>, Tensor<2, Int>, Option<Tensor<2>>)> {
        Ok(self.next_batch()?.into_tensors(device))
    }
}

impl Drop for PrefetchBatchSampler {
    fn drop(&mut self) {
        self.stop.store(true, Ordering::Relaxed);
        // Drop receiver first so any blocked `sync_channel::send` wakes immediately with `Err`.
        drop(self.rx.take());
        if let Some(handle) = self.worker.take() {
            let _ = handle.join();
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use rand::SeedableRng;
    use rand::rngs::StdRng;

    fn test_device() -> Device {
        crate::select_inference_device().0
    }

    fn int_tensor_to_i64_vec(t: &Tensor<2, Int>) -> Vec<i64> {
        t.clone()
            .into_data()
            .convert::<i64>()
            .try_to_vec::<i64>()
            .expect("Int tensor should convert to Vec<i64>")
    }

    #[test]
    fn byte_tokenizer_round_trip_ascii_and_japanese_utf8() {
        let tok = TextTokenizer::byte();
        assert_eq!(tok.vocab_size(), 256);
        assert!(!tok.is_bpe());
        assert_eq!(tok.kind_name(), "byte");

        let sample = "Hello, Spiking-RWKV! 吾輩は猫である。名前はまだ無い。\n🚀 BitNet b1.58";
        let ids = tok.encode(sample);
        assert_eq!(ids.len(), sample.len());
        assert!(ids.iter().all(|&id| id < 256));

        let decoded = tok.decode(&ids);
        assert_eq!(decoded, sample);
    }

    #[test]
    fn dataset_split_and_batch_target_shift_are_exact_and_deterministic() {
        let device = test_device();
        let tok = TextTokenizer::byte();
        let tokens: Vec<u32> = (0..100).map(|i| (i % 256) as u32).collect();
        let ds = ByteDataset::from_tokens(tokens.clone(), tok.vocab_size(), DEFAULT_VAL_RATIO)
            .expect("dataset creation should succeed");

        assert_eq!(ds.train_len(), 90);
        assert_eq!(ds.val_len(), 10);
        assert_eq!(ds.total_len(), 100);
        assert_eq!(ds.train_tokens(), &tokens[..90]);
        assert_eq!(ds.val_tokens(), &tokens[90..]);

        let batch_size = 4;
        let seq_len = 8;
        let mut rng_a = StdRng::seed_from_u64(42);
        let mut rng_b = StdRng::seed_from_u64(42);

        let (in_a, tgt_a) = ds
            .sample_train_batch(batch_size, seq_len, &mut rng_a, &device)
            .expect("train batch sampling should succeed");
        let (in_b, tgt_b) = ds
            .sample_train_batch(batch_size, seq_len, &mut rng_b, &device)
            .expect("deterministic train batch sampling should succeed");

        assert_eq!(in_a.dims(), [batch_size, seq_len]);
        assert_eq!(tgt_a.dims(), [batch_size, seq_len]);

        let in_vals_a = int_tensor_to_i64_vec(&in_a);
        let tgt_vals_a = int_tensor_to_i64_vec(&tgt_a);
        let in_vals_b = int_tensor_to_i64_vec(&in_b);
        let tgt_vals_b = int_tensor_to_i64_vec(&tgt_b);

        // Deterministic seed yields identical batches
        assert_eq!(in_vals_a, in_vals_b);
        assert_eq!(tgt_vals_a, tgt_vals_b);

        // Verify target[b, t] == input[b, t + 1] and matches contiguous source tokens
        for b in 0..batch_size {
            let row_in = &in_vals_a[b * seq_len..(b + 1) * seq_len];
            let row_tgt = &tgt_vals_a[b * seq_len..(b + 1) * seq_len];
            for t in 0..(seq_len - 1) {
                assert_eq!(
                    row_tgt[t],
                    row_in[t + 1],
                    "target[{b}, {t}] must equal input[{b}, {}]",
                    t + 1
                );
            }
            // Also verify the final shifted token continues the sequence (+1 in our 0..90 ramp)
            assert_eq!(row_tgt[seq_len - 1], row_in[seq_len - 1] + 1);
        }

        // Validation split sampling works for seq_len < val_len
        let (val_in, val_tgt) = ds
            .sample_val_batch(2, 4, &mut rng_a, &device)
            .expect("val batch sampling should succeed");
        assert_eq!(val_in.dims(), [2, 4]);
        let val_in_vals = int_tensor_to_i64_vec(&val_in);
        let val_tgt_vals = int_tensor_to_i64_vec(&val_tgt);
        for b in 0..2 {
            for t in 0..3 {
                assert_eq!(val_tgt_vals[b * 4 + t], val_in_vals[b * 4 + t + 1]);
            }
            assert!(val_in_vals[b * 4] >= 90 && val_in_vals[b * 4] < 100);
        }
    }

    #[test]
    fn bpe_tokenizer_json_round_trip_and_dataset_loading() {
        // Minimal valid BPE tokenizer.json with Metaspace pre-tokenizer/decoder and Japanese token
        let bpe_json = r#"{
  "version": "1.0",
  "truncation": null,
  "padding": null,
  "added_tokens": [
    {
      "id": 0,
      "content": "<unk>",
      "single_word": false,
      "lstrip": false,
      "rstrip": false,
      "normalized": false,
      "special": true
    }
  ],
  "normalizer": null,
  "pre_tokenizer": {
    "type": "Metaspace",
    "replacement": "▁",
    "prepend_scheme": "always"
  },
  "post_processor": null,
  "decoder": {
    "type": "Metaspace",
    "replacement": "▁",
    "prepend_scheme": "always"
  },
  "model": {
    "type": "BPE",
    "dropout": null,
    "unk_token": "<unk>",
    "continuing_subword_prefix": null,
    "end_of_word_suffix": null,
    "fuse_unk": false,
    "byte_fallback": false,
    "ignore_merges": false,
    "vocab": {
      "<unk>": 0,
      "▁": 1,
      "h": 2,
      "e": 3,
      "l": 4,
      "o": 5,
      "w": 6,
      "r": 7,
      "d": 8,
      "▁h": 9,
      "▁he": 10,
      "▁hel": 11,
      "▁hell": 12,
      "▁hello": 13,
      "▁w": 14,
      "▁wo": 15,
      "▁wor": 16,
      "▁worl": 17,
      "▁world": 18,
      "猫": 19,
      "▁猫": 20
    },
    "merges": [
      ["▁", "h"],
      ["▁h", "e"],
      ["▁he", "l"],
      ["▁hel", "l"],
      ["▁hell", "o"],
      ["▁", "w"],
      ["▁w", "o"],
      ["▁wo", "r"],
      ["▁wor", "l"],
      ["▁worl", "d"],
      ["▁", "猫"]
    ]
  }
}"#;

        let temp_dir = std::env::temp_dir().join(format!(
            "snn_cli_bpe_test_{}",
            std::process::id()
        ));
        fs::create_dir_all(&temp_dir).expect("create temp test dir");
        let tok_path = temp_dir.join("tokenizer.json");
        let data_path = temp_dir.join("corpus.txt");
        fs::write(&tok_path, bpe_json).expect("write temp tokenizer.json");
        fs::write(&data_path, "hello world 猫 hello world 猫 hello world 猫 hello world 猫")
            .expect("write temp corpus");

        let tok = TextTokenizer::from_file(&tok_path).expect("load BPE tokenizer.json");
        assert!(tok.is_bpe());
        assert_eq!(tok.kind_name(), "bpe");
        assert_eq!(tok.vocab_size(), 21);

        let ids = tok.encode("hello world 猫");
        assert_eq!(ids, vec![13, 18, 20]);
        assert_eq!(tok.decode(&ids), "hello world 猫");

        let ds = TokenDataset::from_file(&data_path, &tok, 0.25)
            .expect("load dataset with BPE tokenizer");
        assert_eq!(ds.vocab_size(), 21);
        assert_eq!(ds.total_len(), 12);
        assert_eq!(ds.train_len(), 9);
        assert_eq!(ds.val_len(), 3);

        let mut rng = StdRng::seed_from_u64(7);
        let (inp, tgt) = ds
            .sample_train_batch(2, 4, &mut rng, &test_device())
            .expect("sample BPE train batch");
        assert_eq!(inp.dims(), [2, 4]);
        assert_eq!(tgt.dims(), [2, 4]);

        let _ = fs::remove_dir_all(&temp_dir);
    }

    #[test]
    fn train_bpe_tokenizer_atomic_save_and_japanese_utf8_exact_roundtrip() {
        let temp_dir = std::env::temp_dir().join(format!(
            "snn_cli_train_bpe_test_{}",
            std::process::id()
        ));
        fs::create_dir_all(&temp_dir).expect("create temp dir");
        let corpus_path = temp_dir.join("ja_corpus.txt");
        let out_path = temp_dir.join("ja_bpe.json");

        let corpus = "吾輩は猫である。名前はまだ無い。\nどこで生れたかとんと見当がつかぬ。\n\
                      Spiking-RWKV with BitNet b1.58 achieves multiplication-free inference!\n"
            .repeat(40);
        fs::write(&corpus_path, &corpus).expect("write corpus");

        let summary = train_bpe_tokenizer(&corpus_path, 384, 2, &out_path)
            .expect("BPE tokenizer training should succeed");
        assert!(summary.roundtrip_exact);
        assert!(summary.vocab_size >= 257 && summary.vocab_size <= 384);
        assert!(out_path.exists());
        let mut tmp_os = out_path.as_os_str().to_os_string();
        tmp_os.push(".tmp");
        assert!(!PathBuf::from(tmp_os).exists(), "atomic .tmp file must be renamed away");

        // Reload and verify exact lossless UTF-8 round-trip across Japanese, ASCII, symbols, and unseen kanji/emoji
        let tok = TextTokenizer::from_file(&out_path).expect("reload trained tokenizer");
        assert_eq!(tok.vocab_size(), summary.vocab_size);
        let samples = [
            "吾輩は猫である。名前はまだ無い。",
            "Spiking-RWKV × BitNet b1.58 (位相4B) — 漢字・ひらがな・カタカナ・🚀\n\t ",
            "未見の文字列：春夏秋冬、花鳥風月、東京タワー12345!",
        ];
        for s in samples {
            let ids = tok.try_encode(s).expect("encode sample");
            assert!(!ids.is_empty());
            assert_eq!(
                tok.decode(&ids),
                s,
                "ByteLevel BPE must round-trip '{s}' with zero <unk> loss"
            );
        }

        // Trained BPE should compress repeated Japanese text into strictly fewer tokens than raw UTF-8 bytes
        let ja_line = "吾輩は猫である。名前はまだ無い。";
        let ja_ids = tok.encode(ja_line);
        assert!(
            ja_ids.len() < ja_line.len(),
            "BPE should compress repeated Japanese text ({} tokens vs {} UTF-8 bytes)",
            ja_ids.len(),
            ja_line.len()
        );

        let _ = fs::remove_dir_all(&temp_dir);
    }

    #[test]
    fn prepare_binary_dataset_and_from_bin_file_exact_parity_byte_and_bpe() {
        let temp_dir = std::env::temp_dir().join(format!(
            "snn_cli_bin_ds_test_{}",
            std::process::id()
        ));
        fs::create_dir_all(&temp_dir).expect("create temp dir");
        let corpus_path = temp_dir.join("corpus.txt");
        let tok_path = temp_dir.join("ja_bpe.json");
        let byte_bin_path = temp_dir.join("byte_ds.bin");
        let bpe_bin_path = temp_dir.join("bpe_ds.dat"); // intentionally non-.bin to verify magic auto-detect

        let corpus = "吾輩は猫である。名前はまだ無い。\nどこで生れたかとんと見当がつかぬ。\n\
                      Spiking-RWKV x BitNet b1.58 streaming binary dataset parity test!\n"
            .repeat(24);
        fs::write(&corpus_path, &corpus).expect("write corpus");

        // 1. Byte tokenizer: prepare with small chunk size (256 B) to exercise multi-chunk streaming
        let byte_tok = TextTokenizer::byte();
        let byte_stats = prepare_binary_dataset_with_chunk_bytes(
            &corpus_path,
            &byte_tok,
            &byte_bin_path,
            256,
        )
        .expect("prepare byte .bin");
        assert_eq!(byte_stats.vocab_size, 256);
        assert_eq!(byte_stats.num_tokens as usize, corpus.len());
        assert_eq!(
            byte_stats.output_bytes,
            (BIN_DATASET_HEADER_BYTES as u64) + byte_stats.num_tokens * 4
        );
        assert!(is_bin_dataset_file(&byte_bin_path));
        assert!(!is_bin_dataset_file(&corpus_path));

        let ds_text_byte =
            TokenDataset::from_file(&corpus_path, &byte_tok, 0.2).expect("text byte dataset");
        let (ds_bin_byte, vocab_byte) =
            TokenDataset::from_bin_file(&byte_bin_path, 0.2).expect("bin byte dataset");
        assert_eq!(vocab_byte, 256);
        assert_eq!(ds_bin_byte.train_tokens(), ds_text_byte.train_tokens());
        assert_eq!(ds_bin_byte.val_tokens(), ds_text_byte.val_tokens());

        // 2. Trained ByteLevel BPE tokenizer: multi-chunk prepare -> non-.bin filename magic detect -> exact parity
        train_bpe_tokenizer(&corpus_path, 384, 2, &tok_path).expect("train bpe");
        let bpe_tok = TextTokenizer::from_file(&tok_path).expect("load bpe");
        let bpe_stats = prepare_binary_dataset_with_chunk_bytes(
            &corpus_path,
            &bpe_tok,
            &bpe_bin_path,
            256,
        )
        .expect("prepare bpe .bin");
        assert_eq!(bpe_stats.vocab_size, bpe_tok.vocab_size());
        assert!(
            is_bin_dataset_file(&bpe_bin_path),
            "magic header SNNT0001 must auto-detect binary datasets regardless of extension"
        );

        let ds_text_bpe =
            TokenDataset::from_file(&corpus_path, &bpe_tok, 0.2).expect("text bpe dataset");
        let (ds_bin_bpe, vocab_bpe) =
            TokenDataset::from_bin_file(&bpe_bin_path, 0.2).expect("bin bpe dataset");
        assert_eq!(vocab_bpe, bpe_tok.vocab_size());
        assert_eq!(ds_bin_bpe.train_tokens(), ds_text_bpe.train_tokens());
        assert_eq!(ds_bin_bpe.val_tokens(), ds_text_bpe.val_tokens());

        // Verify raw header layout matches spec: b"SNNT0001" + u32 vocab_size LE + u64 num_tokens LE
        let raw_header = &fs::read(&bpe_bin_path).expect("read raw bin")[..BIN_DATASET_HEADER_BYTES];
        assert_eq!(&raw_header[0..8], b"SNNT0001");
        assert_eq!(
            u32::from_le_bytes(raw_header[8..12].try_into().unwrap()) as usize,
            bpe_tok.vocab_size()
        );
        assert_eq!(
            u64::from_le_bytes(raw_header[12..20].try_into().unwrap()),
            bpe_stats.num_tokens
        );

        // 3. Corrupted magic / truncated payload must fail cleanly
        let bad_bin = temp_dir.join("bad.bin");
        fs::write(&bad_bin, b"BADMAGIC\x00\x01\x00\x00\x02\x00\x00\x00\x00\x00\x00\x00").unwrap();
        assert!(TokenDataset::from_bin_file(&bad_bin, 0.1).is_err());

        let _ = fs::remove_dir_all(&temp_dir);
    }

    #[test]
    fn train_bpe_tokenizer_max_bytes_slices_cleanly_on_newline_boundary() {
        let temp_dir = std::env::temp_dir().join(format!(
            "snn_cli_train_bpe_slice_test_{}",
            std::process::id()
        ));
        fs::create_dir_all(&temp_dir).expect("create temp dir");
        let corpus_path = temp_dir.join("large_ja.txt");
        let out_path = temp_dir.join("sliced_bpe.json");

        let line = "吾輩は猫である。名前はまだ無い。Spiking-RWKV BitNet b1.58!\n";
        let corpus = line.repeat(300); // > 20 KB
        fs::write(&corpus_path, &corpus).expect("write corpus");

        let limit = 4096usize;
        let summary = train_bpe_tokenizer_with_max_bytes(
            &corpus_path,
            320,
            2,
            &out_path,
            Some(limit),
        )
        .expect("sliced BPE training must succeed");

        assert!(summary.was_sliced);
        assert_eq!(summary.corpus_bytes, corpus.len() as u64);
        assert!(summary.trained_bytes > 0 && summary.trained_bytes <= limit as u64);
        assert_eq!(
            summary.trained_bytes % (line.len() as u64),
            0,
            "slice must cut cleanly on a newline boundary"
        );
        assert!(summary.roundtrip_exact);
        assert!(out_path.exists());

        let _ = fs::remove_dir_all(&temp_dir);
    }

    #[test]
    fn train_bpe_tokenizer_includes_all_atomic_special_tokens_and_roundtrips_chat_think() {
        let temp_dir = std::env::temp_dir().join(format!(
            "snn_cli_special_tok_test_{}",
            std::process::id()
        ));
        fs::create_dir_all(&temp_dir).expect("create temp dir");
        let corpus_path = temp_dir.join("corpus.txt");
        let out_path = temp_dir.join("v2_bpe.json");

        let corpus = "吾輩は猫である。1 + 2 = 3.\ndef fib(n): return n\n<|eos|>\n".repeat(40);
        fs::write(&corpus_path, &corpus).expect("write corpus");

        let summary = train_bpe_tokenizer(&corpus_path, 384, 2, &out_path)
            .expect("v2 BPE tokenizer training must succeed");
        assert!(summary.roundtrip_exact);

        let tok = TextTokenizer::from_file(&out_path).expect("reload v2 tokenizer");
        let st = tok.special_tokens();
        let all_ids = [
            st.bos,
            st.eos,
            st.user,
            st.assistant,
            st.think_open,
            st.think_close,
            st.call_open,
            st.call_close,
            st.obs_open,
            st.obs_close,
        ];
        assert_eq!(SPECIAL_TOKENS.len(), 10);
        for (sym, id_opt) in SPECIAL_TOKENS.iter().zip(all_ids.iter()) {
            let id = id_opt.unwrap_or_else(|| panic!("missing special token {sym}"));
            assert_eq!(tok.token_to_id(sym), Some(id));
            assert_eq!(
                tok.try_encode(sym).expect("encode special token"),
                vec![id],
                "{sym} must encode as a single atomic token ID"
            );
            assert_eq!(tok.decode(&[id]), *sym);
        }

        // All 10 special token IDs must be distinct
        let unique: HashSet<u32> = all_ids.into_iter().flatten().collect();
        assert_eq!(unique.len(), SPECIAL_TOKENS.len());

        // Byte tokenizer returns None for special token lookups
        assert_eq!(TextTokenizer::byte().special_tokens(), SpecialTokenIds::default());
        assert_eq!(TextTokenizer::byte().token_to_id("<|eos|>"), None);

        // Full chat + think + harness call/obs sequence round-trips cleanly with exact atomic IDs
        let formatted = "<|bos|><|user|>\n2 + 3は？\n<|assistant|>\n<|think|>\n<|call|>\ncalc\n2 + 3\n</|call|><|obs|>\n5\n</|obs|>\n答えは5。\n<|/think|>\n5です。<|eos|>";
        let ids = tok.try_encode(formatted).expect("encode formatted chat");
        assert_eq!(ids.first().copied(), st.bos);
        assert_eq!(ids.last().copied(), st.eos);
        assert!(ids.contains(&st.user.unwrap()));
        assert!(ids.contains(&st.assistant.unwrap()));
        assert!(ids.contains(&st.think_open.unwrap()));
        assert!(ids.contains(&st.think_close.unwrap()));
        assert!(ids.contains(&st.call_open.unwrap()));
        assert!(ids.contains(&st.call_close.unwrap()));
        assert!(ids.contains(&st.obs_open.unwrap()));
        assert!(ids.contains(&st.obs_close.unwrap()));
        assert_eq!(tok.decode(&ids), formatted);

        let _ = fs::remove_dir_all(&temp_dir);
    }

    #[test]
    fn sft_dataset_parses_jsonl_schemas_and_applies_exact_response_only_loss_mask() {
        let temp_dir = std::env::temp_dir().join(format!(
            "snn_cli_sft_ds_test_{}",
            std::process::id()
        ));
        fs::create_dir_all(&temp_dir).expect("create temp dir");
        let corpus_path = temp_dir.join("corpus.txt");
        let tok_path = temp_dir.join("v2_bpe.json");

        let corpus = "Question Answer 1 + 1 = 2 step by step 吾輩は猫である。\n".repeat(40);
        fs::write(&corpus_path, &corpus).expect("write corpus");
        train_bpe_tokenizer(&corpus_path, 384, 2, &tok_path).expect("train v2 bpe");
        let tok = TextTokenizer::from_file(&tok_path).expect("load v2 bpe");
        let st = tok.special_tokens();

        let jsonl = "\
{\"user\": \"What is 1+1?\", \"think\": \"Add 1 and 1 to get 2.\", \"assistant\": \"2\"}\n\
\n\
{\"user\": \"Say hi\", \"assistant\": \"Hello!\"}\n\
{\"instruction\": \"Translate\", \"input\": \"猫\", \"output\": \"cat\"}\n\
{\"instruction\": \"Ping\", \"output\": \"Pong\", \"think\": \"Simple echo.\"}\n";

        let ds = SftDataset::from_jsonl_str(jsonl, &tok, 0.25).expect("parse SFT JSONL");
        assert_eq!(ds.total_len(), 4);
        assert_eq!(ds.train_len(), 3);
        assert_eq!(ds.val_len(), 1);
        assert_eq!(ds.pad_id(), st.eos.unwrap());

        // Inspect sample 0 (with think) exact boundary
        let s0 = &ds.train_samples()[0];
        let (p0, r0) = SftRecord {
            user: "What is 1+1?".to_string(),
            think: Some("Add 1 and 1 to get 2.".to_string()),
            assistant: "2".to_string(),
            turns: Vec::new(),
        }
        .format_parts();
        let p0_ids = tok.encode(&p0);
        let r0_ids = tok.encode(&r0);
        assert_eq!(s0.prompt_len, p0_ids.len());
        assert_eq!(s0.tokens.len(), p0_ids.len() + r0_ids.len());
        assert_eq!(s0.tokens[s0.prompt_len], st.think_open.unwrap());
        assert_eq!(*s0.tokens.last().unwrap(), st.eos.unwrap());

        // Inspect sample 1 (no think) does not inject <|think|>
        let s1 = &ds.train_samples()[1];
        assert!(!s1.tokens.contains(&st.think_open.unwrap()));
        assert_eq!(*s1.tokens.last().unwrap(), st.eos.unwrap());

        // Inspect sample 2 (instruction+input fallback)
        let s2 = &ds.train_samples()[2];
        let decoded_s2 = tok.decode(&s2.tokens);
        assert!(decoded_s2.contains("Translate\n猫"));
        assert!(decoded_s2.contains("cat<|eos|>"));

        // Sample deterministic batch with padding (seq_len larger than all samples)
        let device = test_device();
        let seq_len = 64;
        let single_ds = SftDataset::from_jsonl_str(
            "{\"user\": \"What is 1+1?\", \"think\": \"Add 1 and 1.\", \"assistant\": \"2\"}\n",
            &tok,
            0.0,
        )
        .expect("single sample SFT ds");
        let sample = &single_ds.train_samples()[0];
        let pairs = sample.tokens.len() - 1;
        assert!(pairs < seq_len, "test expects right padding");

        let mut rng_a = StdRng::seed_from_u64(42);
        let mut rng_b = StdRng::seed_from_u64(42);
        let (in_a, tgt_a, mask_a) = single_ds
            .sample_train_batch(2, seq_len, &mut rng_a, &device)
            .expect("sample train batch a");
        let (in_b, tgt_b, mask_b) = single_ds
            .sample_train_batch(2, seq_len, &mut rng_b, &device)
            .expect("sample train batch b");

        let in_vals = int_tensor_to_i64_vec(&in_a);
        let tgt_vals = int_tensor_to_i64_vec(&tgt_a);
        let mask_vals: Vec<f32> = mask_a
            .into_data()
            .try_to_vec::<f32>()
            .expect("mask to vec");
        assert_eq!(in_vals, int_tensor_to_i64_vec(&in_b));
        assert_eq!(tgt_vals, int_tensor_to_i64_vec(&tgt_b));
        assert_eq!(
            mask_vals,
            mask_b.into_data().try_to_vec::<f32>().expect("mask_b")
        );

        // Verify EVERY position in row 0:
        // - 0 .. (prompt_len - 1): prompt targets -> mask == 0.0
        // - (prompt_len - 1) .. pairs: response + think + eos targets -> mask == 1.0
        // - pairs .. seq_len: right-padded -> pad_id and mask == 0.0
        for t in 0..seq_len {
            if t < pairs {
                assert_eq!(in_vals[t], sample.tokens[t] as i64);
                assert_eq!(tgt_vals[t], sample.tokens[t + 1] as i64);
                if t + 1 < sample.prompt_len {
                    assert_eq!(mask_vals[t], 0.0, "prompt target at t={t} must have mask 0.0");
                } else {
                    assert_eq!(mask_vals[t], 1.0, "response/think/eos target at t={t} must have mask 1.0");
                }
            } else {
                assert_eq!(in_vals[t], single_ds.pad_id() as i64);
                assert_eq!(tgt_vals[t], single_ds.pad_id() as i64);
                assert_eq!(mask_vals[t], 0.0, "pad position at t={t} must have mask 0.0");
            }
        }
        // First masked=1.0 target must be <|think|>, last masked=1.0 target must be <|eos|>
        assert_eq!(tgt_vals[sample.prompt_len - 1], st.think_open.unwrap() as i64);
        assert_eq!(tgt_vals[pairs - 1], st.eos.unwrap() as i64);

        // Invalid JSONL line fails cleanly
        assert!(SftDataset::from_jsonl_str("{\"foo\": \"bar\"}\n", &tok, 0.1).is_err());

        let _ = fs::remove_dir_all(&temp_dir);
    }

    #[test]
    fn sft_dataset_masks_every_obs_token_and_preserves_call_and_answer_loss_mask() {
        let temp_dir = std::env::temp_dir().join(format!(
            "snn_cli_obs_mask_test_{}",
            std::process::id()
        ));
        fs::create_dir_all(&temp_dir).expect("create temp dir");
        let corpus_path = temp_dir.join("corpus.txt");
        let tok_path = temp_dir.join("v2_harness_bpe.json");

        let corpus = "calc 123 * 456 = 56088 rust_check fn main() OK mem_get answer final\n".repeat(40);
        fs::write(&corpus_path, &corpus).expect("write corpus");
        train_bpe_tokenizer(&corpus_path, 384, 2, &tok_path).expect("train v2 bpe");
        let tok = TextTokenizer::from_file(&tok_path).expect("load v2 bpe");
        let st = tok.special_tokens();

        // 1. Single-turn JSONL with TWO <|call|>...<|obs|>... cycles (one in think, one in assistant)
        let jsonl = serde_json::json!({
            "user": "Compute 123 * 456 and verify",
            "think": "Use calc first.\n<|call|>\ncalc\n123 * 456\n</|call|><|obs|>\n56088\n</|obs|>\nResult is 56088.",
            "assistant": "<|call|>\nrust_check\nfn main() {}\n</|call|><|obs|>\nOK\n</|obs|>\nThe answer is 56088."
        })
        .to_string()
            + "\n";

        let ds = SftDataset::from_jsonl_str(&jsonl, &tok, 0.0).expect("parse tool-trace SFT");
        let sample = &ds.train_samples()[0];
        assert_eq!(sample.tokens.len(), sample.token_mask.len());

        let device = test_device();
        let seq_len = sample.tokens.len() + 4;
        let mut rng = StdRng::seed_from_u64(7);
        let (_inp, tgt, mask) = ds
            .sample_train_batch(1, seq_len, &mut rng, &device)
            .expect("sample obs-masked batch");
        let tgt_vals = int_tensor_to_i64_vec(&tgt);
        let mask_vals: Vec<f32> = mask.into_data().try_to_vec::<f32>().expect("mask vec");

        let obs_open_id = st.obs_open.unwrap() as i64;
        let obs_close_id = st.obs_close.unwrap() as i64;
        let call_open_id = st.call_open.unwrap() as i64;
        let call_close_id = st.call_close.unwrap() as i64;
        let eos_id = st.eos.unwrap() as i64;

        let mut inside_obs = false;
        let mut inside_call = false;
        let mut obs_tokens_checked = 0usize;
        let mut call_tokens_checked = 0usize;
        let mut post_obs_answer_checked = 0usize;
        let mut seen_obs_blocks = 0usize;

        let pairs = sample.tokens.len() - 1;
        for t in 0..pairs {
            let tok_id = tgt_vals[t];
            let m = mask_vals[t];
            if t + 1 < sample.prompt_len {
                assert_eq!(m, 0.0, "prompt target at t={t} must have mask 0.0");
                continue;
            }
            if tok_id == obs_open_id {
                inside_obs = true;
                seen_obs_blocks += 1;
            }
            if tok_id == call_open_id {
                inside_call = true;
            }

            if inside_obs {
                assert_eq!(
                    m, 0.0,
                    "EVERY token inside <|obs|>...</|obs|> (including tags) must have loss_mask == 0.0 (t={t}, tok={tok_id})"
                );
                obs_tokens_checked += 1;
            } else {
                assert_eq!(
                    m, 1.0,
                    "Every assistant/think/call/answer/eos token outside <|obs|> must have loss_mask == 1.0 (t={t}, tok={tok_id})"
                );
                if inside_call {
                    call_tokens_checked += 1;
                } else if seen_obs_blocks == 2 {
                    post_obs_answer_checked += 1;
                }
            }

            if tok_id == obs_close_id {
                inside_obs = false;
            }
            if tok_id == call_close_id {
                inside_call = false;
            }
        }

        assert_eq!(seen_obs_blocks, 2, "must observe both <|obs|> blocks");
        assert!(obs_tokens_checked >= 6, "must verify tags + payload inside <|obs|>");
        assert!(call_tokens_checked >= 6, "must verify <|call|>...</|call|> tokens have mask 1.0");
        assert!(post_obs_answer_checked >= 3, "must verify post-</|obs|> continuation + <|eos|> have mask 1.0");
        assert_eq!(tgt_vals[pairs - 1], eos_id);
        assert_eq!(mask_vals[pairs - 1], 1.0);

        // 2. Multi-turn JSONL (`turns` schema) with explicit `"obs"` role turn + second user/assistant turn
        let multi_turn_jsonl = serde_json::json!({
            "turns": [
                {"role": "user", "content": "Check code"},
                {"role": "assistant", "content": "<|call|>\nrust_check\nfn main(){}\n</|call|>"},
                {"role": "obs", "content": "OK"},
                {"role": "assistant", "content": "Compiles cleanly!"},
                {"role": "user", "content": "Thanks"},
                {"role": "assistant", "content": "You are welcome."}
            ]
        })
        .to_string()
            + "\n";

        let mt_ds = SftDataset::from_jsonl_str(&multi_turn_jsonl, &tok, 0.0)
            .expect("parse multi-turn tool-trace SFT");
        let mt_sample = &mt_ds.train_samples()[0];
        let mut in_obs = false;
        let mut saw_obs = false;
        let mut saw_trainable_after_obs = false;
        for (&id, &m) in mt_sample.tokens.iter().zip(mt_sample.token_mask.iter()) {
            if Some(id) == st.obs_open {
                in_obs = true;
                saw_obs = true;
            }
            if in_obs {
                assert_eq!(m, 0.0, "multi-turn obs token must have mask 0.0");
            } else if saw_obs && m == 1.0 {
                saw_trainable_after_obs = true;
            }
            if Some(id) == st.obs_close {
                in_obs = false;
            }
        }
        assert!(saw_obs && saw_trainable_after_obs);

        // 3. Unclosed `<|obs|>` must conservatively mask trailing tokens to 0.0
        let segs = split_obs_masked_segments("before<|obs|>unclosed payload", 1.0);
        assert_eq!(
            segs,
            vec![
                ("before".to_string(), 1.0),
                ("<|obs|>unclosed payload".to_string(), 0.0)
            ]
        );

        // 4. Byte tokenizer (no special token IDs) STILL masks `<|obs|>...</|obs|>` byte-accurately!
        let byte_ds = SftDataset::from_jsonl_str(&jsonl, &TextTokenizer::byte(), 0.0)
            .expect("byte tokenizer obs-masked SFT");
        let bs = &byte_ds.train_samples()[0];
        let full_bytes: Vec<u8> = bs.tokens.iter().map(|&id| id as u8).collect();
        let full_str = String::from_utf8(full_bytes).expect("valid utf-8");
        let first_obs_start = full_str.find(OBS_OPEN_TAG).unwrap();
        let first_obs_end = full_str[first_obs_start..].find(OBS_CLOSE_TAG).unwrap()
            + first_obs_start
            + OBS_CLOSE_TAG.len();
        for (offset, &mask_val) in bs.token_mask[first_obs_start..first_obs_end]
            .iter()
            .enumerate()
        {
            let pos = first_obs_start + offset;
            assert_eq!(mask_val, 0.0, "byte obs pos {pos} must be masked 0.0");
        }
        let first_call_start = full_str.find("<|call|>").unwrap();
        assert_eq!(bs.token_mask[first_call_start], 1.0);

        let _ = fs::remove_dir_all(&temp_dir);
    }

    #[test]
    fn grpo_group_advantages_verifiable_rewards_and_obs_masking() {
        // 1. Exact Group-Relative Advantage A_i = (r_i - mean) / (std + 1e-6)
        let adv = compute_group_advantages(&[1.0, 0.0, 1.0, 0.0]);
        assert_eq!(adv.len(), 4);
        assert!((adv[0] - 1.0).abs() < 1e-4);
        assert!((adv[1] + 1.0).abs() < 1e-4);
        let sum: f32 = adv.iter().sum();
        assert!(sum.abs() < 1e-5, "advantages must be zero-mean, got sum={sum}");

        // Uniform rewards -> zero advantage without NaN/Inf
        let zero_adv = compute_group_advantages(&[0.5, 0.5, 0.5]);
        assert!(zero_adv.iter().all(|&a| a.is_finite() && a.abs() < 1e-6));

        // 2. Online verifiable reward scoring
        let good = "<|think|>\n6 * 7 = 42\n<|/think|>\n42";
        let wrong = "<|think|>\n6 * 7 = 43\n<|/think|>\n43";
        let rust_ok = "<|call|>\nrust_check\nfn main(){}\n</|call|><|obs|>\nOK\n</|obs|>\nDone";
        let r_good = score_verifiable_response(good, Some("42"), None);
        let r_wrong = score_verifiable_response(wrong, Some("42"), None);
        let r_rust = score_verifiable_response(rust_ok, None, Some("assert!(true)"));
        assert!((r_good - 1.1).abs() < 1e-5, "expected 1.1, got {r_good}");
        assert!((r_wrong - 0.1).abs() < 1e-5, "expected 0.1, got {r_wrong}");
        assert!((r_rust - 1.0).abs() < 1e-5, "expected 1.0, got {r_rust}");

        // 3. GRPO tokenization masks prompt + `<|obs|>...</|obs|>` to 0.0
        let tok = TextTokenizer::byte();
        let cand = tokenize_grpo_candidate("Test", rust_ok, r_rust, &tok).expect("tokenize grpo");
        let text = String::from_utf8(cand.tokens.iter().map(|&id| id as u8).collect()).unwrap();
        let obs_s = text.find(OBS_OPEN_TAG).unwrap();
        let obs_e = text[obs_s..].find(OBS_CLOSE_TAG).unwrap() + obs_s + OBS_CLOSE_TAG.len();
        for (offset, &mask_val) in cand.token_mask[obs_s..obs_e].iter().enumerate() {
            let p = obs_s + offset;
            assert_eq!(mask_val, 0.0, "GRPO obs byte {p} must have mask 0.0");
        }
        let call_s = text.find("<|call|>").unwrap();
        assert_eq!(cand.token_mask[call_s], 1.0);
        assert_eq!(*cand.token_mask.last().unwrap(), 1.0);
    }

    #[test]
    fn snnt0002_u16_and_snnt0001_u32_roundtrip_and_validation() {
        let unique_id = TEMP_FILE_COUNTER.fetch_add(1, Ordering::Relaxed);
        let dir = std::env::temp_dir().join(format!(
            "snn_cli_snnt0002_test_{}_{unique_id}",
            std::process::id()
        ));
        fs::create_dir_all(&dir).expect("create temp dir");

        let corpus_path = dir.join("corpus.txt");
        let text = "Hello TerSpike v2! 日本語のSNNT0002 u16バイナリテスト。\n".repeat(12);
        fs::write(&corpus_path, &text).expect("write corpus");

        let tok = TextTokenizer::byte();
        let bin_v1 = dir.join("tokens_v1.bin");
        let bin_v2 = dir.join("tokens_v2.dat"); // intentionally non-.bin ext to verify magic detection

        let stats_v1 = prepare_binary_dataset(&corpus_path, &tok, &bin_v1).expect("write SNNT0001");
        let stats_v2 = prepare_binary_dataset_with_format(
            &corpus_path,
            &tok,
            &bin_v2,
            BinDatasetFormat::Snnt0002,
        )
        .expect("write SNNT0002");

        assert_eq!(stats_v1.num_tokens, stats_v2.num_tokens);
        assert_eq!(
            stats_v1.output_bytes,
            (BIN_DATASET_HEADER_BYTES as u64) + stats_v1.num_tokens * 4
        );
        assert_eq!(
            stats_v2.output_bytes,
            (BIN_DATASET_HEADER_BYTES as u64) + stats_v2.num_tokens * 2
        );
        assert!(is_bin_dataset_file(&bin_v1));
        assert!(is_bin_dataset_file(&bin_v2));

        let (ds_v1, vocab_v1) = TokenDataset::from_bin_file(&bin_v1, 0.1).expect("load SNNT0001");
        let (ds_v2, vocab_v2) = TokenDataset::from_bin_file(&bin_v2, 0.1).expect("load SNNT0002");
        assert_eq!(vocab_v1, 256);
        assert_eq!(vocab_v2, 256);
        assert_eq!(ds_v1.train_tokens(), ds_v2.train_tokens());
        assert_eq!(ds_v1.val_tokens(), ds_v2.val_tokens());

        // Manually craft a high-ID (16384 vocab) SNNT0002 file matching Python `struct.pack("<8sIQ", ...)`
        let custom_v2 = dir.join("bpe16k_v2.bin");
        let expected_ids: Vec<u16> = vec![0, 1, 255, 256, 4096, 16383, 12345, 999];
        let mut raw = Vec::with_capacity(BIN_DATASET_HEADER_BYTES + expected_ids.len() * 2);
        raw.extend_from_slice(b"SNNT0002");
        raw.extend_from_slice(&16384u32.to_le_bytes());
        raw.extend_from_slice(&(expected_ids.len() as u64).to_le_bytes());
        for &id in &expected_ids {
            raw.extend_from_slice(&id.to_le_bytes());
        }
        fs::write(&custom_v2, &raw).expect("write custom SNNT0002");
        let (ds_custom, vocab_custom) =
            TokenDataset::from_bin_file(&custom_v2, 0.0).expect("load custom SNNT0002");
        assert_eq!(vocab_custom, 16384);
        assert_eq!(
            ds_custom.train_tokens(),
            &expected_ids.iter().map(|&x| u32::from(x)).collect::<Vec<_>>()
        );

        // Reject vocab_size > 65536 for SNNT0002
        let bad_vocab_v2 = dir.join("bad_vocab_v2.bin");
        let mut bad_raw = Vec::new();
        bad_raw.extend_from_slice(b"SNNT0002");
        bad_raw.extend_from_slice(&70_000u32.to_le_bytes());
        bad_raw.extend_from_slice(&2u64.to_le_bytes());
        bad_raw.extend_from_slice(&[0u8; 4]);
        fs::write(&bad_vocab_v2, &bad_raw).expect("write bad vocab SNNT0002");
        assert!(TokenDataset::from_bin_file(&bad_vocab_v2, 0.0).is_err());

        // Reject truncated SNNT0002 payload
        let trunc_v2 = dir.join("trunc_v2.bin");
        fs::write(&trunc_v2, &raw[..raw.len() - 2]).expect("write truncated SNNT0002");
        assert!(TokenDataset::from_bin_file(&trunc_v2, 0.0).is_err());

        let _ = fs::remove_dir_all(&dir);
    }

    #[test]
    fn prefetch_batch_sampler_double_buffered_rng_parity_snnt0001_snnt0002_and_sft() {
        let unique_id = TEMP_FILE_COUNTER.fetch_add(1, Ordering::Relaxed);
        let dir = std::env::temp_dir().join(format!(
            "snn_cli_prefetch_test_{}_{unique_id}",
            std::process::id()
        ));
        fs::create_dir_all(&dir).expect("create temp dir");
        let device = test_device();

        let corpus_path = dir.join("corpus.txt");
        let text = "TerSpike v2 double-buffered PrefetchBatchSampler deterministic parity! 吾輩は猫である。\n"
            .repeat(16);
        fs::write(&corpus_path, &text).expect("write corpus");

        let tok = TextTokenizer::byte();
        let bin_v1 = dir.join("ds_v1.bin");
        let bin_v2 = dir.join("ds_v2.bin");
        prepare_binary_dataset(&corpus_path, &tok, &bin_v1).expect("prepare SNNT0001");
        prepare_binary_dataset_with_format(&corpus_path, &tok, &bin_v2, BinDatasetFormat::Snnt0002)
            .expect("prepare SNNT0002");

        let (ds_v1, _) = TokenDataset::from_bin_file(&bin_v1, 0.1).expect("load SNNT0001");
        let (ds_v2, _) = TokenDataset::from_bin_file(&bin_v2, 0.1).expect("load SNNT0002");
        let ds_v1_arc = Arc::new(ds_v1);
        let ds_v2_arc = Arc::new(ds_v2);

        // Validation checks fail synchronously before spawning worker
        assert!(
            PrefetchBatchSampler::from_token_dataset(Arc::clone(&ds_v1_arc), 0, 8, 42).is_err()
        );
        assert!(
            PrefetchBatchSampler::from_token_dataset(Arc::clone(&ds_v1_arc), 4, 0, 42).is_err()
        );
        assert!(
            PrefetchBatchSampler::from_token_dataset(
                Arc::clone(&ds_v1_arc),
                2,
                ds_v1_arc.train_len(),
                42
            )
            .is_err()
        );

        let seed = 2026_1229u64;
        let batch_size = 4usize;
        let seq_len = 16usize;
        let prefetcher_v1 = PrefetchBatchSampler::from_token_dataset(
            Arc::clone(&ds_v1_arc),
            batch_size,
            seq_len,
            seed,
        )
        .expect("spawn SNNT0001 prefetcher");
        let prefetcher_v2 = PrefetchBatchSampler::from_token_dataset(
            Arc::clone(&ds_v2_arc),
            batch_size,
            seq_len,
            seed,
        )
        .expect("spawn SNNT0002 prefetcher");
        assert_eq!(
            prefetcher_v2.buffer_capacity(),
            DEFAULT_PREFETCH_BUFFER_CAPACITY
        );

        let mut sync_rng = StdRng::seed_from_u64(seed);
        for step in 0..24 {
            let (exp_in, exp_tgt) = ds_v1_arc
                .sample_train_batch(batch_size, seq_len, &mut sync_rng, &device)
                .expect("sync train batch");
            let (got_v1_in, got_v1_tgt) = prefetcher_v1
                .next_lm_batch(&device)
                .expect("prefetch SNNT0001 batch");
            let (got_v2_in, got_v2_tgt) = prefetcher_v2
                .next_lm_batch(&device)
                .expect("prefetch SNNT0002 batch");

            let exp_in_v = int_tensor_to_i64_vec(&exp_in);
            let exp_tgt_v = int_tensor_to_i64_vec(&exp_tgt);
            assert_eq!(
                int_tensor_to_i64_vec(&got_v1_in),
                exp_in_v,
                "SNNT0001 prefetcher inputs diverged at step {step}"
            );
            assert_eq!(
                int_tensor_to_i64_vec(&got_v1_tgt),
                exp_tgt_v,
                "SNNT0001 prefetcher targets diverged at step {step}"
            );
            assert_eq!(
                int_tensor_to_i64_vec(&got_v2_in),
                exp_in_v,
                "SNNT0002 prefetcher inputs diverged at step {step}"
            );
            assert_eq!(
                int_tensor_to_i64_vec(&got_v2_tgt),
                exp_tgt_v,
                "SNNT0002 prefetcher targets diverged at step {step}"
            );
        }
        // Early drop joins worker thread cleanly without hang
        drop(prefetcher_v1);
        drop(prefetcher_v2);

        // SFT masked prefetcher exact parity
        let jsonl = "\
{\"user\": \"Compute 6*7\", \"think\": \"6*7=42\", \"assistant\": \"42\"}\n\
{\"user\": \"Tool test\", \"assistant\": \"<|call|>\\ncalc\\n1+1\\n</|call|><|obs|>\\n2\\n</|obs|>\\n2\"}\n";
        let sft_ds = Arc::new(
            SftDataset::from_jsonl_str(jsonl, &tok, 0.0).expect("parse SFT dataset for prefetch"),
        );
        let sft_prefetcher =
            PrefetchBatchSampler::from_sft_dataset(Arc::clone(&sft_ds), 2, 32, seed)
                .expect("spawn SFT prefetcher");
        let mut sft_sync_rng = StdRng::seed_from_u64(seed);
        for step in 0..12 {
            let (exp_in, exp_tgt, exp_mask) = sft_ds
                .sample_train_batch(2, 32, &mut sft_sync_rng, &device)
                .expect("sync SFT batch");
            let (got_in, got_tgt, got_mask_opt) = sft_prefetcher
                .next_tensors(&device)
                .expect("prefetch SFT batch");
            let got_mask = got_mask_opt.expect("SFT prefetcher must emit loss_mask");
            assert_eq!(
                int_tensor_to_i64_vec(&got_in),
                int_tensor_to_i64_vec(&exp_in),
                "SFT inputs diverged at step {step}"
            );
            assert_eq!(
                int_tensor_to_i64_vec(&got_tgt),
                int_tensor_to_i64_vec(&exp_tgt),
                "SFT targets diverged at step {step}"
            );
            assert_eq!(
                got_mask.into_data().try_to_vec::<f32>().unwrap(),
                exp_mask.into_data().try_to_vec::<f32>().unwrap(),
                "SFT loss_mask diverged at step {step}"
            );
        }
        drop(sft_prefetcher);

        let _ = fs::remove_dir_all(&dir);
    }

    #[test]
    fn ram_resident_preload_touches_u16_and_u32_bin_datasets() {
        let dir = std::env::temp_dir().join(format!(
            "snn_cli_ram_resident_test_{}",
            std::process::id()
        ));
        let _ = fs::remove_dir_all(&dir);
        fs::create_dir_all(&dir).expect("create temp dir");

        let txt_path = dir.join("corpus.txt");
        let bin_v1 = dir.join("corpus_v1.bin");
        let bin_v2 = dir.join("corpus_v2.bin");
        // > 8192 bytes so multiple 4 KiB pages are touched across train & val splits.
        let text = "Spiking-RWKV BitNet b1.58 zero-stall RAM resident preloading!\n".repeat(400);
        fs::write(&txt_path, &text).expect("write temp corpus");

        let tok = TextTokenizer::byte();
        prepare_binary_dataset_with_format(&txt_path, &tok, &bin_v1, BinDatasetFormat::Snnt0001)
            .expect("prepare SNNT0001");
        prepare_binary_dataset_with_format(&txt_path, &tok, &bin_v2, BinDatasetFormat::Snnt0002)
            .expect("prepare SNNT0002");

        let (ds_v1, vocab_v1, mib_v1) =
            TokenDataset::from_bin_file_with_ram_resident(&bin_v1, 0.1, true)
                .expect("load SNNT0001 ram-resident");
        let (ds_v2, vocab_v2, mib_v2) =
            TokenDataset::from_bin_file_with_ram_resident(&bin_v2, 0.1, true)
                .expect("load SNNT0002 ram-resident");

        assert_eq!(vocab_v1, 256);
        assert_eq!(vocab_v2, 256);
        assert_eq!(ds_v1.total_len(), text.len());
        assert_eq!(ds_v2.total_len(), text.len());
        assert_eq!(ds_v1.resident_bytes(), text.len() * 4);
        assert_eq!(ds_v2.resident_bytes(), text.len() * 2);
        let expected_v1_mib = (text.len() * 4) as f64 / (1024.0 * 1024.0);
        let expected_v2_mib = (text.len() * 2) as f64 / (1024.0 * 1024.0);
        assert!((mib_v1 - expected_v1_mib).abs() < 1e-12);
        assert!((mib_v2 - expected_v2_mib).abs() < 1e-12);
        assert!((ds_v2.preload_ram_resident() - expected_v2_mib).abs() < 1e-12);

        let _ = fs::remove_dir_all(&dir);
    }
}
