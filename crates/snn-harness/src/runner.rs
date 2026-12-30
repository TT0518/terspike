//! Stateful inference loop (`HarnessEngine`) maintaining `PackedRwkvState` across
//! `<|call|> ... </|call|>` -> sandboxed tool execution -> `<|obs|> ... </|obs|>` injection.
//!
//! Supports:
//! - [`PackedCpuGenerator`] backed by `snn_model::PackedSpikingRwkv`
//! - [`PackedGpuGenerator`] backed by `snn_model::GpuPackedSpikingRwkv`
//! - [`MockGenerator`] for deterministic end-to-end tests and `--mock` Cockpit UI exploration

use std::collections::VecDeque;
use std::path::Path;

use anyhow::{Context, Result};
use rand::rngs::StdRng;
use rand::{Rng, SeedableRng};
use serde::{Deserialize, Serialize};
use snn_model::{GpuPackedSpikingRwkv, PackedRwkvState, PackedSpikingRwkv};

use crate::analytics::{L3AnalyticsStore, SessionTrace, ToolCallTrace};
use crate::memory::{MemoryEntry, MemoryStore, now_iso8601_utc};
use crate::protocol::{
    CallDetector, DEFAULT_MAX_OBS_CHARS, DEFAULT_MAX_OBS_TOKENS, OBS_CLOSE, ToolCall, ToolCommand,
    format_observation,
};
use crate::salience::{SalienceConfig, SalienceSpan, SalienceTracker};
use crate::tools::ToolExecutor;

/// Lightweight tokenizer wrapper (UTF-8 byte mode or HuggingFace `tokenizer.json`).
#[derive(Clone, Debug)]
pub enum HarnessTokenizer {
    Byte,
    Bpe(Box<tokenizers::Tokenizer>),
}

impl HarnessTokenizer {
    /// UTF-8 byte-level tokenizer (`vocab_size = 256`).
    pub fn byte() -> Self {
        Self::Byte
    }

    /// Loads a HuggingFace `tokenizer.json` file.
    pub fn from_file(path: impl AsRef<Path>) -> Result<Self> {
        let p = path.as_ref();
        let tok = tokenizers::Tokenizer::from_file(p)
            .map_err(|e| anyhow::anyhow!("failed to load tokenizer '{}': {e}", p.display()))?;
        Ok(Self::Bpe(Box::new(tok)))
    }

    /// Loads optional tokenizer path, defaulting to UTF-8 byte mode.
    pub fn from_optional_file(path: Option<&Path>) -> Result<Self> {
        match path {
            Some(p) => Self::from_file(p),
            None => Ok(Self::Byte),
        }
    }

    /// Encodes text into token IDs.
    pub fn encode(&self, text: &str) -> Result<Vec<u32>> {
        match self {
            Self::Byte => Ok(text.as_bytes().iter().map(|&b| b as u32).collect()),
            Self::Bpe(tok) => {
                let enc = tok
                    .encode(text, false)
                    .map_err(|e| anyhow::anyhow!("tokenizer encode failed: {e}"))?;
                Ok(enc.get_ids().to_vec())
            }
        }
    }

    /// Decodes token IDs into UTF-8 text (preserving special tags `<|call|>`, `<|obs|>`, etc.).
    pub fn decode(&self, ids: &[u32]) -> String {
        match self {
            Self::Byte => {
                let bytes: Vec<u8> = ids.iter().filter_map(|&id| u8::try_from(id).ok()).collect();
                String::from_utf8_lossy(&bytes).into_owned()
            }
            Self::Bpe(tok) => tok.decode(ids, false).unwrap_or_default(),
        }
    }

    /// Resolves a single token string to its ID if present in vocabulary.
    pub fn token_to_id(&self, token: &str) -> Option<u32> {
        match self {
            Self::Byte => None,
            Self::Bpe(tok) => tok.token_to_id(token),
        }
    }

    /// Returns the `<|eos|>` token ID if present.
    pub fn eos_token_id(&self) -> Option<u32> {
        self.token_to_id("<|eos|>")
    }

    /// Returns the `<|user|>` token ID if present.
    pub fn user_token_id(&self) -> Option<u32> {
        self.token_to_id("<|user|>")
    }
}

/// Generation and harness loop hyperparameters.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct GenerationConfig {
    pub max_tokens_per_round: usize,
    pub max_tool_rounds: usize,
    pub temperature: f32,
    pub top_k: usize,
    pub top_p: f32,
    pub rep_penalty: f32,
    pub rep_window: usize,
    pub max_obs_chars: usize,
    pub max_obs_tokens: usize,
}

impl Default for GenerationConfig {
    fn default() -> Self {
        Self {
            max_tokens_per_round: 256,
            max_tool_rounds: 4,
            temperature: 0.7,
            top_k: 40,
            top_p: 0.9,
            rep_penalty: 1.15,
            rep_window: 64,
            max_obs_chars: DEFAULT_MAX_OBS_CHARS,
            max_obs_tokens: DEFAULT_MAX_OBS_TOKENS,
        }
    }
}

/// Output produced by one generation segment (up to a `</|call|>` or stop condition).
#[derive(Debug, Clone)]
pub struct GenerationChunk {
    /// Text emitted by the model during this segment.
    pub emitted_text: String,
    /// Parsed tool call if generation paused on `</|call|>`.
    pub tool_call: Option<ToolCall>,
    /// Number of tokens generated in this segment.
    pub tokens_generated: usize,
}

/// Output of Prefill Semantic Salience tracking over a generator's ingested tokens.
#[derive(Debug, Clone, Default)]
pub struct PrefillSalience {
    /// Salient spans extracted by [`SalienceTracker::extract_spans`].
    pub spans: Vec<SalienceSpan>,
    /// Token IDs aligned 1:1 with observation indices in [`Self::spans`].
    pub observed_tokens: Vec<u32>,
}

/// Trait abstracting stateful autoregressive token generation across CPU packed models,
/// GPU packed models, and deterministic mock generators.
pub trait TokenGenerator: Send {
    /// Resets the recurrent `PackedRwkvState` (leaving external L1/L2 memory intact).
    fn reset_state(&mut self);

    /// Feeds prompt or `<|obs|>...</|obs|>` text into the live recurrent state.
    fn ingest_text(&mut self, text: &str) -> Result<()>;

    /// Decodes a token ID slice using the generator's tokenizer (empty for non-tokenized mocks).
    fn decode_tokens(&self, _ids: &[u32]) -> String {
        String::new()
    }

    /// Feeds prompt text into the live recurrent state while optionally tracking per-token
    /// prefill logits via [`SalienceTracker`].
    ///
    /// Default implementation delegates to [`Self::ingest_text`] and returns an empty
    /// [`PrefillSalience`] (for backends without raw prefill logits such as [`MockGenerator`]).
    fn ingest_text_with_salience(
        &mut self,
        text: &str,
        _salience_cfg: Option<&SalienceConfig>,
    ) -> Result<PrefillSalience> {
        self.ingest_text(text)?;
        Ok(PrefillSalience::default())
    }

    /// Autoregressively generates tokens until a complete `<|call|>...</|call|>` is detected,
    /// an EOS stop token is hit, or `cfg.max_tokens_per_round` is reached.
    fn generate_until_call_or_stop(&mut self, cfg: &GenerationConfig) -> Result<GenerationChunk>;

    /// Current `O(1)` recurrent state payload size in bytes.
    fn state_bytes(&self) -> usize;

    /// Human-readable backend identifier.
    fn backend_label(&self) -> String;

    /// Number of tokens ingested since the last `reset_state()`.
    fn active_state_tokens(&self) -> usize;

    /// Reseeds the generator's RNG for reproducible multi-sample RFT rollouts.
    fn reseed(&mut self, _seed: u64) {}
}

// =============================================================================
// Sampling Helpers (Keskar et al. Repetition Penalty + Top-K / Top-P)
// =============================================================================

fn apply_repetition_penalty(logits: &mut [f32], recent: &[u32], rep_penalty: f32) {
    if (rep_penalty - 1.0).abs() < 1e-6 || recent.is_empty() {
        return;
    }
    for &tok in recent {
        let idx = tok as usize;
        if let Some(val) = logits.get_mut(idx) {
            if *val > 0.0 {
                *val /= rep_penalty;
            } else {
                *val *= rep_penalty;
            }
        }
    }
}

fn sample_token(
    raw_logits: &[f32],
    recent: &[u32],
    cfg: &GenerationConfig,
    rng: &mut StdRng,
) -> usize {
    if raw_logits.is_empty() {
        return 0;
    }
    let mut logits = raw_logits.to_vec();
    let window_start = recent.len().saturating_sub(cfg.rep_window);
    apply_repetition_penalty(&mut logits, &recent[window_start..], cfg.rep_penalty);

    if cfg.temperature <= 1e-5 {
        return logits
            .iter()
            .enumerate()
            .max_by(|a, b| a.1.total_cmp(b.1))
            .map(|(i, _)| i)
            .unwrap_or(0);
    }

    let inv_temp = 1.0 / cfg.temperature;
    let mut indexed: Vec<(usize, f32)> = logits
        .iter()
        .enumerate()
        .map(|(i, &l)| (i, l * inv_temp))
        .collect();
    indexed.sort_by(|a, b| b.1.total_cmp(&a.1));

    if cfg.top_k > 0 && cfg.top_k < indexed.len() {
        indexed.truncate(cfg.top_k);
    }

    let max_logit = indexed.first().map(|x| x.1).unwrap_or(0.0);
    let mut probs: Vec<(usize, f64)> = indexed
        .into_iter()
        .map(|(idx, l)| (idx, ((l - max_logit) as f64).exp()))
        .collect();
    let total: f64 = probs.iter().map(|x| x.1).sum();
    if total <= 0.0 || !total.is_finite() {
        return probs.first().map(|x| x.0).unwrap_or(0);
    }
    for p in &mut probs {
        p.1 /= total;
    }

    // Nucleus (top-p) truncation.
    if cfg.top_p > 0.0 && cfg.top_p < 1.0 {
        let mut cum = 0.0;
        let mut keep = 0usize;
        for &(_, p) in &probs {
            cum += p;
            keep += 1;
            if cum >= cfg.top_p as f64 {
                break;
            }
        }
        probs.truncate(keep.max(1));
        let renorm: f64 = probs.iter().map(|x| x.1).sum();
        if renorm > 0.0 {
            for p in &mut probs {
                p.1 /= renorm;
            }
        }
    }

    let r: f64 = rng.random();
    let mut acc = 0.0;
    for &(idx, p) in &probs {
        acc += p;
        if r <= acc {
            return idx;
        }
    }
    probs.last().map(|x| x.0).unwrap_or(0)
}

#[allow(clippy::too_many_arguments)]
fn generate_packed_loop<F>(
    mut step_fn: F,
    tokenizer: &HarnessTokenizer,
    vocab_size: usize,
    last_logits: &mut Option<Vec<f32>>,
    recent_tokens: &mut Vec<u32>,
    active_tokens: &mut usize,
    rng: &mut StdRng,
    cfg: &GenerationConfig,
) -> Result<GenerationChunk>
where
    F: FnMut(usize) -> (Vec<f32>, f32),
{
    let eos_id = tokenizer.eos_token_id();
    let user_id = tokenizer.user_token_id();

    let mut detector = CallDetector::new();
    let mut generated_ids: Vec<u32> = Vec::new();
    let mut decoded_prev_len = 0usize;

    for _ in 0..cfg.max_tokens_per_round {
        let logits_ref = match last_logits.as_ref() {
            Some(l) => l,
            None => {
                // Bootstrap with token 0 if nothing was ingested yet.
                let (logits, _) = step_fn(0);
                *active_tokens += 1;
                *last_logits = Some(logits);
                last_logits.as_ref().expect("just set")
            }
        };

        let next_tok = sample_token(logits_ref, recent_tokens, cfg, rng);
        let next_u32 = next_tok as u32;

        if eos_id == Some(next_u32) || user_id == Some(next_u32) {
            break;
        }

        // Advance persistent PackedRwkvState with the generated token.
        if next_tok < vocab_size {
            let (next_logits, _) = step_fn(next_tok);
            *last_logits = Some(next_logits);
            *active_tokens += 1;
        }

        recent_tokens.push(next_u32);
        generated_ids.push(next_u32);

        // Incremental UTF-8 safe decoding of the accumulated generated tokens.
        let full_decoded = tokenizer.decode(&generated_ids);
        if full_decoded.len() > decoded_prev_len && full_decoded.is_char_boundary(decoded_prev_len)
        {
            let delta = &full_decoded[decoded_prev_len..];
            decoded_prev_len = full_decoded.len();

            if let Some(call) = detector.push(delta) {
                return Ok(GenerationChunk {
                    emitted_text: detector.take_buffer(),
                    tool_call: Some(call),
                    tokens_generated: generated_ids.len(),
                });
            }

            if detector.buffer().contains("<|eos|>") || detector.buffer().contains("<|user|>") {
                let cleaned = detector
                    .take_buffer()
                    .split("<|eos|>")
                    .next()
                    .unwrap_or("")
                    .split("<|user|>")
                    .next()
                    .unwrap_or("")
                    .to_string();
                return Ok(GenerationChunk {
                    emitted_text: cleaned,
                    tool_call: None,
                    tokens_generated: generated_ids.len(),
                });
            }
        }
    }

    Ok(GenerationChunk {
        emitted_text: detector.take_buffer(),
        tool_call: None,
        tokens_generated: generated_ids.len(),
    })
}

// =============================================================================
// 1. CPU Packed Generator (`PackedSpikingRwkv`)
// =============================================================================

/// Stateful CPU bit-packed (`AND + POPCNT`) token generator maintaining [`PackedRwkvState`].
pub struct PackedCpuGenerator {
    model: PackedSpikingRwkv,
    state: PackedRwkvState,
    tokenizer: HarnessTokenizer,
    last_logits: Option<Vec<f32>>,
    recent_tokens: Vec<u32>,
    active_tokens: usize,
    rng: StdRng,
}

impl PackedCpuGenerator {
    /// Wraps a loaded [`PackedSpikingRwkv`] model and [`HarnessTokenizer`].
    pub fn new(model: PackedSpikingRwkv, tokenizer: HarnessTokenizer, seed: u64) -> Self {
        let state = model.init_packed_state();
        Self {
            model,
            state,
            tokenizer,
            last_logits: None,
            recent_tokens: Vec::new(),
            active_tokens: 0,
            rng: StdRng::seed_from_u64(seed),
        }
    }

    /// Loads a `.snnp` checkpoint from disk directly into [`PackedCpuGenerator`].
    pub fn from_snnp_file(
        snnp_path: impl AsRef<Path>,
        tokenizer: HarnessTokenizer,
        seed: u64,
    ) -> Result<Self> {
        let model = PackedSpikingRwkv::load_packed(snnp_path.as_ref()).with_context(|| {
            format!(
                "failed to load .snnp packed model '{}'",
                snnp_path.as_ref().display()
            )
        })?;
        Ok(Self::new(model, tokenizer, seed))
    }
}

impl TokenGenerator for PackedCpuGenerator {
    fn reset_state(&mut self) {
        self.state = self.model.init_packed_state();
        self.last_logits = None;
        self.recent_tokens.clear();
        self.active_tokens = 0;
    }

    fn ingest_text(&mut self, text: &str) -> Result<()> {
        let vocab = self.model.config().vocab_size;
        let ids = self.tokenizer.encode(text)?;
        for id in ids {
            let tok = id as usize;
            if tok < vocab {
                let (logits, _) = self.model.forward_step_packed(tok, &mut self.state);
                self.last_logits = Some(logits);
                self.recent_tokens.push(id);
                self.active_tokens += 1;
            }
        }
        Ok(())
    }

    fn decode_tokens(&self, ids: &[u32]) -> String {
        self.tokenizer.decode(ids)
    }

    fn ingest_text_with_salience(
        &mut self,
        text: &str,
        salience_cfg: Option<&SalienceConfig>,
    ) -> Result<PrefillSalience> {
        let Some(cfg) = salience_cfg else {
            self.ingest_text(text)?;
            return Ok(PrefillSalience::default());
        };
        let vocab = self.model.config().vocab_size;
        let ids = self.tokenizer.encode(text)?;
        let mut tracker = SalienceTracker::new(cfg.clone());
        let mut observed_tokens = Vec::with_capacity(ids.len());
        for id in ids {
            let tok = id as usize;
            if tok < vocab {
                if let Some(prev_logits) = self.last_logits.as_deref() {
                    tracker.observe_logits(prev_logits, tok);
                    observed_tokens.push(id);
                }
                let (logits, _) = self.model.forward_step_packed(tok, &mut self.state);
                self.last_logits = Some(logits);
                self.recent_tokens.push(id);
                self.active_tokens += 1;
            }
        }
        Ok(PrefillSalience {
            spans: tracker.extract_spans(),
            observed_tokens,
        })
    }

    fn generate_until_call_or_stop(&mut self, cfg: &GenerationConfig) -> Result<GenerationChunk> {
        let vocab = self.model.config().vocab_size;
        let model = &self.model;
        let state = &mut self.state;
        generate_packed_loop(
            |tok| model.forward_step_packed(tok, state),
            &self.tokenizer,
            vocab,
            &mut self.last_logits,
            &mut self.recent_tokens,
            &mut self.active_tokens,
            &mut self.rng,
            cfg,
        )
    }

    fn state_bytes(&self) -> usize {
        self.state.memory_bytes()
    }

    fn backend_label(&self) -> String {
        format!(
            "packed-cpu (d={}, L={})",
            self.model.config().d_model,
            self.model.config().n_layers
        )
    }

    fn active_state_tokens(&self) -> usize {
        self.active_tokens
    }

    fn reseed(&mut self, seed: u64) {
        self.rng = StdRng::seed_from_u64(seed);
    }
}

// =============================================================================
// 2. GPU Packed Generator (`GpuPackedSpikingRwkv`)
// =============================================================================

/// Stateful GPU bit-packed (`AND + POPCNT`) token generator maintaining [`PackedRwkvState`].
pub struct PackedGpuGenerator {
    model: GpuPackedSpikingRwkv,
    state: PackedRwkvState,
    tokenizer: HarnessTokenizer,
    last_logits: Option<Vec<f32>>,
    recent_tokens: Vec<u32>,
    active_tokens: usize,
    rng: StdRng,
}

impl PackedGpuGenerator {
    /// Wraps a [`GpuPackedSpikingRwkv`] model and [`HarnessTokenizer`].
    pub fn new(model: GpuPackedSpikingRwkv, tokenizer: HarnessTokenizer, seed: u64) -> Self {
        let state = model.init_packed_state();
        Self {
            model,
            state,
            tokenizer,
            last_logits: None,
            recent_tokens: Vec::new(),
            active_tokens: 0,
            rng: StdRng::seed_from_u64(seed),
        }
    }
}

impl TokenGenerator for PackedGpuGenerator {
    fn reset_state(&mut self) {
        self.state = self.model.init_packed_state();
        self.last_logits = None;
        self.recent_tokens.clear();
        self.active_tokens = 0;
    }

    fn ingest_text(&mut self, text: &str) -> Result<()> {
        let vocab = self.model.config().vocab_size;
        let ids = self.tokenizer.encode(text)?;
        for id in ids {
            let tok = id as usize;
            if tok < vocab {
                let (logits, _) = self.model.forward_step_packed(tok, &mut self.state);
                self.last_logits = Some(logits);
                self.recent_tokens.push(id);
                self.active_tokens += 1;
            }
        }
        Ok(())
    }

    fn decode_tokens(&self, ids: &[u32]) -> String {
        self.tokenizer.decode(ids)
    }

    fn ingest_text_with_salience(
        &mut self,
        text: &str,
        salience_cfg: Option<&SalienceConfig>,
    ) -> Result<PrefillSalience> {
        let Some(cfg) = salience_cfg else {
            self.ingest_text(text)?;
            return Ok(PrefillSalience::default());
        };
        let vocab = self.model.config().vocab_size;
        let ids = self.tokenizer.encode(text)?;
        let mut tracker = SalienceTracker::new(cfg.clone());
        let mut observed_tokens = Vec::with_capacity(ids.len());
        for id in ids {
            let tok = id as usize;
            if tok < vocab {
                if let Some(prev_logits) = self.last_logits.as_deref() {
                    tracker.observe_logits(prev_logits, tok);
                    observed_tokens.push(id);
                }
                let (logits, _) = self.model.forward_step_packed(tok, &mut self.state);
                self.last_logits = Some(logits);
                self.recent_tokens.push(id);
                self.active_tokens += 1;
            }
        }
        Ok(PrefillSalience {
            spans: tracker.extract_spans(),
            observed_tokens,
        })
    }

    fn generate_until_call_or_stop(&mut self, cfg: &GenerationConfig) -> Result<GenerationChunk> {
        let vocab = self.model.config().vocab_size;
        let model = &self.model;
        let state = &mut self.state;
        generate_packed_loop(
            |tok| model.forward_step_packed(tok, state),
            &self.tokenizer,
            vocab,
            &mut self.last_logits,
            &mut self.recent_tokens,
            &mut self.active_tokens,
            &mut self.rng,
            cfg,
        )
    }

    fn state_bytes(&self) -> usize {
        self.state.memory_bytes()
    }

    fn backend_label(&self) -> String {
        format!(
            "packed-gpu:{} (d={}, L={})",
            self.model.backend_name(),
            self.model.config().d_model,
            self.model.config().n_layers
        )
    }

    fn active_state_tokens(&self) -> usize {
        self.active_tokens
    }

    fn reseed(&mut self, seed: u64) {
        self.rng = StdRng::seed_from_u64(seed);
    }
}

// =============================================================================
// 3. Deterministic & Interactive Mock Generator
// =============================================================================

type MockResponder = Box<dyn FnMut(&[String]) -> String + Send>;

enum MockBehavior {
    Scripted(VecDeque<String>),
    Callback(MockResponder),
    InteractiveDemo,
}

/// Deterministic mock [`TokenGenerator`] for unit/integration tests and `--mock` Web Cockpit mode.
pub struct MockGenerator {
    behavior: MockBehavior,
    /// Active context buffer representing live recurrent state (wiped on `reset_state()`).
    context_buffer: Vec<String>,
    active_tokens: usize,
    simulated_state_bytes: usize,
}

impl MockGenerator {
    /// Emits pre-scripted responses sequentially (one per generation round).
    pub fn scripted<I, S>(responses: I) -> Self
    where
        I: IntoIterator<Item = S>,
        S: Into<String>,
    {
        Self {
            behavior: MockBehavior::Scripted(responses.into_iter().map(Into::into).collect()),
            context_buffer: Vec::new(),
            active_tokens: 0,
            simulated_state_bytes: 294_912,
        }
    }

    /// Uses a custom closure receiving all ingested segments since the last `/reset`.
    pub fn with_callback<F>(f: F) -> Self
    where
        F: FnMut(&[String]) -> String + Send + 'static,
    {
        Self {
            behavior: MockBehavior::Callback(Box::new(f)),
            context_buffer: Vec::new(),
            active_tokens: 0,
            simulated_state_bytes: 294_912,
        }
    }

    /// Interactive demo mode used by `snn-harness --mock` to exercise real `rust_check`,
    /// `calc`, `mem_get`, and `mem_put` from the Web Cockpit UI without a `.snnp` file.
    pub fn interactive_demo() -> Self {
        Self {
            behavior: MockBehavior::InteractiveDemo,
            context_buffer: Vec::new(),
            active_tokens: 0,
            simulated_state_bytes: 294_912,
        }
    }

    fn next_response(&mut self) -> String {
        match &mut self.behavior {
            MockBehavior::Scripted(queue) => queue
                .pop_front()
                .unwrap_or_else(|| "Done.".to_string()),
            MockBehavior::Callback(cb) => cb(&self.context_buffer),
            MockBehavior::InteractiveDemo => interactive_demo_reply(&self.context_buffer),
        }
    }
}

fn interactive_demo_reply(context: &[String]) -> String {
    let last = context.last().map(String::as_str).unwrap_or("");

    // Locate the current turn's `<|user|>...<|assistant|>` prompt and count observations in this turn.
    let turn_start_idx = context
        .iter()
        .rposition(|s| s.contains("<|user|>"))
        .unwrap_or(0);
    let turn_slice = &context[turn_start_idx..];
    let turn_prompt = turn_slice.first().map(String::as_str).unwrap_or(last);
    let user_msg = turn_prompt
        .split("<|user|>")
        .last()
        .and_then(|s| s.split("<|assistant|>").next())
        .unwrap_or(turn_prompt)
        .trim();
    let lower = user_msg.to_ascii_lowercase();
    let obs_count = turn_slice.iter().filter(|s| s.contains("<|obs|>")).count();

    let last_obs_body = if last.contains("<|obs|>") {
        Some(
            last.split("<|obs|>")
                .nth(1)
                .and_then(|s| s.split(OBS_CLOSE).next())
                .unwrap_or("")
                .trim(),
        )
    } else {
        None
    };

    // Scripted multi-step demo: broken Rust -> real rustc error -> self-correct -> OK -> verified L2 promotion.
    let is_rust_fix_demo = matches!(
        lower.as_str(),
        "demo rust_fix" | "demo self-correct" | "demo self_correct" | "rust_fix"
    );
    if is_rust_fix_demo {
        return match obs_count {
            0 => "Trying initial Rust implementation...\n<|call|>\nrust_check\npub fn add(a: i32, b: i32) -> i32 {\n    a + \"oops\"\n}\n</|call|>".to_string(),
            1 => {
                let err_preview = last_obs_body.unwrap_or("compile error");
                format!(
                    "Caught rustc diagnostic ({err_preview}); fixing type mismatch and re-checking...\n\
                     <|call|>\nrust_check\npub fn add(a: i32, b: i32) -> i32 {{\n    a + b\n}}\n</|call|>"
                )
            }
            2 => "rustc returned OK (L2 verification gate unlocked). Saving verified pattern with mem_put...\n\
                  <|call|>\nmem_put\nverified_add | pub fn add(a: i32, b: i32) -> i32 { a + b }\n</|call|>"
                .to_string(),
            _ => {
                let final_obs = last_obs_body.unwrap_or("PROMOTED (L2)");
                format!(
                    "Self-correction succeeded: Round 1 failed rustc, Round 2 passed `rust_check` (OK), \
                     and Round 3 stored `verified_add` ({final_obs})."
                )
            }
        };
    }

    // If the last ingested segment was a tool observation, summarize it cleanly.
    if let Some(obs_body) = last_obs_body {
        return format!("Verified tool output:\n{obs_body}");
    }

    // Additional one-word demo triggers for quick Cockpit UI exploration.
    if lower == "demo calc" {
        return "<|call|>\ncalc\n(12 + 8) * 7\n</|call|>".to_string();
    }
    if lower == "demo rust_test" {
        return "<|call|>\nrust_check\npub fn mul(a: i32, b: i32) -> i32 { a * b }\n#[test]\nfn test_mul() { assert_eq!(mul(6, 7), 42); }\n</|call|>"
            .to_string();
    }
    if lower == "demo mem_put" {
        return "<|call|>\nmem_put\nsecret_pin | ALPHA-9482-Z\n</|call|>".to_string();
    }
    if lower == "demo mem_get" {
        return "<|call|>\nmem_get\nsecret_pin\n</|call|>".to_string();
    }

    if let Some(expr) = user_msg
        .strip_prefix("calc ")
        .or_else(|| user_msg.strip_prefix("CALC "))
    {
        return format!("<|call|>\ncalc\n{}\n</|call|>", expr.trim());
    }
    if let Some(code) = user_msg
        .strip_prefix("rust ")
        .or_else(|| user_msg.strip_prefix("rust_check "))
    {
        return format!("<|call|>\nrust_check\n{}\n</|call|>", code.trim());
    }
    if user_msg.contains("fn ") && user_msg.contains('{') {
        return format!("<|call|>\nrust_check\n{user_msg}\n</|call|>");
    }
    if let Some(kv) = user_msg
        .strip_prefix("remember ")
        .or_else(|| user_msg.strip_prefix("mem_put "))
    {
        return format!("<|call|>\nmem_put\n{}\n</|call|>", kv.trim());
    }
    if let Some(q) = user_msg
        .strip_prefix("recall ")
        .or_else(|| user_msg.strip_prefix("mem_get "))
    {
        return format!("<|call|>\nmem_get\n{}\n</|call|>", q.trim());
    }
    if lower.starts_with("what is ") && lower.chars().any(|c| c.is_ascii_digit()) {
        let expr = user_msg[8..].trim().trim_end_matches('?');
        return format!("<|call|>\ncalc\n{expr}\n</|call|>");
    }

    format!(
        "[mock-snn] Received: \"{user_msg}\". Try: `demo rust_fix`, `demo rust_test`, \
         `calc (12 + 8) * 7`, `rust pub fn add(a: i32, b: i32) -> i32 {{ a + b }}`, \
         `remember secret_pin | ALPHA-9482-Z`, `/reset`, or `recall secret_pin`."
    )
}

impl TokenGenerator for MockGenerator {
    fn reset_state(&mut self) {
        self.context_buffer.clear();
        self.active_tokens = 0;
    }

    fn ingest_text(&mut self, text: &str) -> Result<()> {
        self.active_tokens += text.split_whitespace().count().max(1);
        self.context_buffer.push(text.to_string());
        Ok(())
    }

    fn generate_until_call_or_stop(&mut self, _cfg: &GenerationConfig) -> Result<GenerationChunk> {
        let raw = self.next_response();
        let mut detector = CallDetector::new();
        let call = detector.push(&raw);
        let emitted = detector.take_buffer();
        let tokens = emitted.split_whitespace().count().max(1);
        self.active_tokens += tokens;
        self.context_buffer.push(emitted.clone());

        Ok(GenerationChunk {
            emitted_text: emitted,
            tool_call: call,
            tokens_generated: tokens,
        })
    }

    fn state_bytes(&self) -> usize {
        self.simulated_state_bytes
    }

    fn backend_label(&self) -> String {
        "mock-generator".to_string()
    }

    fn active_state_tokens(&self) -> usize {
        self.active_tokens
    }
}

// =============================================================================
// 4. Stateful Harness Engine
// =============================================================================

/// Structured response returned by [`HarnessEngine::handle_turn`].
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct TurnResponse {
    pub trace_id: String,
    pub final_answer: String,
    pub full_trajectory: String,
    pub tool_calls: Vec<ToolCallTrace>,
    pub accepted_for_rft: bool,
    pub verified_ok: bool,
    pub state_bytes: usize,
    pub active_state_tokens: usize,
    pub backend: String,
    pub was_reset: bool,
    #[serde(default)]
    pub auto_salience_pinned: usize,
}

/// Complete stateful inference & verification harness engine.
pub struct HarnessEngine {
    generator: Box<dyn TokenGenerator>,
    memory: MemoryStore,
    tools: ToolExecutor,
    analytics: L3AnalyticsStore,
    gen_config: GenerationConfig,
    auto_salience: bool,
    salience_config: SalienceConfig,
    turn_counter: u64,
}

impl HarnessEngine {
    /// Constructs a new [`HarnessEngine`] with Semantic Salience Auto-Pinning enabled by default.
    pub fn new(
        generator: Box<dyn TokenGenerator>,
        memory: MemoryStore,
        tools: ToolExecutor,
        analytics: L3AnalyticsStore,
        gen_config: GenerationConfig,
    ) -> Self {
        Self {
            generator,
            memory,
            tools,
            analytics,
            gen_config,
            auto_salience: true,
            salience_config: SalienceConfig::default(),
            turn_counter: 0,
        }
    }

    /// Builder method enabling or disabling Prefill Semantic Salience Auto-Pinning into L1.
    pub fn with_auto_salience(mut self, enabled: bool) -> Self {
        self.auto_salience = enabled;
        self
    }

    /// Builder method overriding the [`SalienceConfig`] used during Prefill auto-pinning.
    pub fn with_salience_config(mut self, config: SalienceConfig) -> Self {
        self.salience_config = config;
        self
    }

    /// Enables or disables Prefill Semantic Salience Auto-Pinning into L1.
    pub fn set_auto_salience(&mut self, enabled: bool) {
        self.auto_salience = enabled;
    }

    /// Returns whether Prefill Semantic Salience Auto-Pinning into L1 is enabled.
    pub fn auto_salience_enabled(&self) -> bool {
        self.auto_salience
    }

    /// Updates the [`SalienceConfig`] used for Prefill Semantic Salience Auto-Pinning.
    pub fn set_salience_config(&mut self, config: SalienceConfig) {
        self.salience_config = config;
    }

    /// Returns a reference to the active [`SalienceConfig`].
    pub fn salience_config(&self) -> &SalienceConfig {
        &self.salience_config
    }

    /// Helper hook for feeding externally captured prefill `(logits, next_token_id)` steps and
    /// aligned `observed_tokens` through [`SalienceTracker`] and auto-pinning extracted spans
    /// strictly into L1 (`source = "auto_salience"`).
    ///
    /// When `auto_salience` is disabled, returns empty vectors without mutating L1 or L2.
    pub fn observe_and_pin_prefill_logits<T, F>(
        &mut self,
        prefill_steps: &[(&[f32], usize)],
        observed_tokens: &[T],
        decode: F,
    ) -> Result<(Vec<SalienceSpan>, Vec<MemoryEntry>)>
    where
        F: Fn(&[T]) -> String,
    {
        if !self.auto_salience {
            return Ok((Vec::new(), Vec::new()));
        }
        let mut tracker = SalienceTracker::new(self.salience_config.clone());
        for &(logits, next_token_id) in prefill_steps {
            tracker.observe_logits(logits, next_token_id);
        }
        let spans = tracker.extract_spans();
        if spans.is_empty() {
            return Ok((spans, Vec::new()));
        }
        let pinned = self
            .memory
            .pin_salience_spans(&spans, observed_tokens, decode)?;
        Ok((spans, pinned))
    }

    /// Immutable reference to the 2-tier [`MemoryStore`].
    pub fn memory(&self) -> &MemoryStore {
        &self.memory
    }

    /// Mutable reference to the 2-tier [`MemoryStore`].
    pub fn memory_mut(&mut self) -> &mut MemoryStore {
        &mut self.memory
    }

    /// Immutable reference to the L3 [`L3AnalyticsStore`].
    pub fn analytics(&self) -> &L3AnalyticsStore {
        &self.analytics
    }

    /// Immutable reference to the underlying [`TokenGenerator`].
    pub fn generator(&self) -> &dyn TokenGenerator {
        self.generator.as_ref()
    }

    /// Resets the recurrent `PackedRwkvState` and clears the verification gate
    /// while keeping L1 scratchpad & L2 persistent RAG completely intact.
    pub fn reset_recurrent_state(&mut self) {
        self.generator.reset_state();
        self.memory.clear_verified_ok();
    }

    /// Updates the active [`GenerationConfig`] (used by RFT rollouts).
    pub fn set_gen_config(&mut self, cfg: GenerationConfig) {
        self.gen_config = cfg;
    }

    /// Returns a reference to the current [`GenerationConfig`].
    pub fn gen_config(&self) -> &GenerationConfig {
        &self.gen_config
    }

    /// Reseeds the underlying [`TokenGenerator`] for deterministic multi-sample rollouts.
    pub fn reseed_generator(&mut self, seed: u64) {
        self.generator.reseed(seed);
    }

    /// Runs a full user turn with stateful `<|call|>` -> tool execution -> `<|obs|>` injection
    /// and records the resulting [`SessionTrace`] to L3.
    pub fn handle_turn(&mut self, user_input: &str) -> Result<TurnResponse> {
        let (resp, maybe_trace) = self.execute_turn_unlogged(user_input)?;
        if let Some(trace) = maybe_trace {
            self.analytics.record_trace(&trace)?;
        }
        Ok(resp)
    }

    /// Executes a user turn without immediately writing to L3, returning both the
    /// [`TurnResponse`] and optional [`SessionTrace`] (`None` for `/reset`) so callers
    /// such as the RFT rollout verifier can apply task-specific acceptance checks before logging.
    pub fn execute_turn_unlogged(
        &mut self,
        user_input: &str,
    ) -> Result<(TurnResponse, Option<SessionTrace>)> {
        let trimmed = user_input.trim();
        self.turn_counter += 1;
        let trace_id = format!("trace-{}-{}", std::process::id(), self.turn_counter);

        // Slash command `/reset`: wipe recurrent RWKV state while keeping L1 intact.
        if trimmed.eq_ignore_ascii_case("/reset") {
            self.reset_recurrent_state();
            return Ok((
                TurnResponse {
                    trace_id,
                    final_answer: "Recurrent PackedRwkvState reset (L1 scratchpad preserved)."
                        .to_string(),
                    full_trajectory: String::new(),
                    tool_calls: Vec::new(),
                    accepted_for_rft: false,
                    verified_ok: self.memory.is_verified_ok(),
                    state_bytes: self.generator.state_bytes(),
                    active_state_tokens: self.generator.active_state_tokens(),
                    backend: self.generator.backend_label(),
                    was_reset: true,
                    auto_salience_pinned: 0,
                },
                None,
            ));
        }

        // Anti-poisoning: every fresh turn starts unverified until a tool passes.
        self.memory.clear_verified_ok();

        let prompt = format!("<|user|>\n{trimmed}\n<|assistant|>\n");
        let auto_salience_pinned = if self.auto_salience {
            let prefill = self
                .generator
                .ingest_text_with_salience(&prompt, Some(&self.salience_config))?;
            if prefill.spans.is_empty() {
                0
            } else {
                let generator_ref = self.generator.as_ref();
                let pinned = self.memory.pin_salience_spans(
                    &prefill.spans,
                    &prefill.observed_tokens,
                    |ids| generator_ref.decode_tokens(ids),
                )?;
                pinned.len()
            }
        } else {
            self.generator.ingest_text(&prompt)?;
            0
        };

        let mut full_trajectory = String::new();
        let mut tool_calls: Vec<ToolCallTrace> = Vec::new();
        let mut rust_check_ok: Option<bool> = None;
        let mut calc_ok: Option<bool> = None;
        let mut last_answer_segment = String::new();

        for round in 1..=self.gen_config.max_tool_rounds.max(1) {
            let chunk = self
                .generator
                .generate_until_call_or_stop(&self.gen_config)?;
            full_trajectory.push_str(&chunk.emitted_text);

            let Some(call) = chunk.tool_call else {
                last_answer_segment = chunk.emitted_text.trim().to_string();
                break;
            };

            let exec_res = self.tools.execute(&call, &mut self.memory);
            match exec_res.command {
                ToolCommand::RustCheck => rust_check_ok = Some(exec_res.ok),
                ToolCommand::Calc => calc_ok = Some(exec_res.ok),
                _ => {}
            }

            let obs_block = format_observation(
                &exec_res.summary,
                self.gen_config.max_obs_chars,
                self.gen_config.max_obs_tokens,
            );
            full_trajectory.push_str(&obs_block);

            // Inject `<|obs|>...` into the SAME live PackedRwkvState without resetting!
            self.generator.ingest_text(&obs_block)?;

            tool_calls.push(ToolCallTrace {
                round,
                command: call.command.as_str().to_string(),
                argument: call.argument,
                observation: exec_res.summary,
                ok: exec_res.ok,
                duration_ms: exec_res.duration_ms,
            });

            // If we hit the final allowed tool round, give the model one wrap-up generation
            // segment without further tool execution so it can present the final answer.
            if round == self.gen_config.max_tool_rounds {
                let final_chunk = self
                    .generator
                    .generate_until_call_or_stop(&self.gen_config)?;
                full_trajectory.push_str(&final_chunk.emitted_text);
                last_answer_segment = final_chunk.emitted_text.trim().to_string();
            }
        }

        let final_answer = if !last_answer_segment.is_empty() {
            last_answer_segment
        } else {
            extract_final_answer(&full_trajectory)
        };

        // Determine RFT acceptance: requires at least one verified tool pass (`rust_check` or `calc`)
        // whose final status is OK, and no failing final verification tool.
        let any_verifier_ran = rust_check_ok.is_some() || calc_ok.is_some();
        let all_verifiers_ok = rust_check_ok.unwrap_or(true) && calc_ok.unwrap_or(true);
        let accepted_for_rft = any_verifier_ran && all_verifiers_ok && !final_answer.is_empty();

        let trace = SessionTrace {
            trace_id: trace_id.clone(),
            timestamp: now_iso8601_utc(),
            user_prompt: trimmed.to_string(),
            full_trajectory: full_trajectory.clone(),
            tool_calls: tool_calls.clone(),
            rust_check_ok,
            calc_ok,
            final_answer: final_answer.clone(),
            accepted_for_rft,
        };

        let resp = TurnResponse {
            trace_id,
            final_answer,
            full_trajectory,
            tool_calls,
            accepted_for_rft,
            verified_ok: self.memory.is_verified_ok(),
            state_bytes: self.generator.state_bytes(),
            active_state_tokens: self.generator.active_state_tokens(),
            backend: self.generator.backend_label(),
            was_reset: false,
            auto_salience_pinned,
        };

        Ok((resp, Some(trace)))
    }
}

fn extract_final_answer(trajectory: &str) -> String {
    if let Some(pos) = trajectory.rfind(OBS_CLOSE) {
        trajectory[pos + OBS_CLOSE.len()..].trim().to_string()
    } else {
        trajectory.trim().to_string()
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::fs;
    use std::sync::atomic::{AtomicUsize, Ordering};

    fn temp_l3_path(tag: &str) -> std::path::PathBuf {
        static SEQ: AtomicUsize = AtomicUsize::new(0);
        let id = SEQ.fetch_add(1, Ordering::Relaxed);
        std::env::temp_dir().join(format!(
            "snn_harness_runner_{tag}_{}_{id}.jsonl",
            std::process::id()
        ))
    }

    #[test]
    fn real_rust_check_two_round_self_correction_and_verified_l2_promotion() {
        let l3_path = temp_l3_path("self_correct");
        let _ = fs::remove_file(&l3_path);

        // Dynamic mock: Round 1 emits broken Rust -> sees real rustc error in <|obs|> ->
        // Round 2 emits fixed Rust -> sees OK in <|obs|> ->
        // Round 3 calls mem_put -> gets PROMOTED (L2) ->
        // Round 4 emits final answer.
        let mut step = 0usize;
        let mock = MockGenerator::with_callback(move |ctx| {
            step += 1;
            match step {
                1 => "<|call|>\nrust_check\npub fn add(a: i32, b: i32) -> i32 { a + \"bad\" }\n</|call|>".to_string(),
                2 => {
                    let last_obs = ctx.last().cloned().unwrap_or_default();
                    assert!(
                        last_obs.contains("<|obs|>") && !last_obs.contains("\nOK\n"),
                        "round 2 should receive real rustc diagnostic in <|obs|>, got: {last_obs}"
                    );
                    "<|call|>\nrust_check\npub fn add(a: i32, b: i32) -> i32 { a + b }\n</|call|>".to_string()
                }
                3 => {
                    let last_obs = ctx.last().cloned().unwrap_or_default();
                    assert!(
                        last_obs.contains("OK"),
                        "round 3 should see rust_check OK, got: {last_obs}"
                    );
                    "<|call|>\nmem_put\nadd_fn | pub fn add(a: i32, b: i32) -> i32 { a + b }\n</|call|>".to_string()
                }
                _ => {
                    let last_obs = ctx.last().cloned().unwrap_or_default();
                    assert!(
                        last_obs.contains("PROMOTED (L2)"),
                        "round 4 should confirm verified L2 promotion, got: {last_obs}"
                    );
                    "Fixed the type error and saved the verified add function to L2.".to_string()
                }
            }
        });

        let memory = MemoryStore::open_in_memory().unwrap();
        let tools = ToolExecutor::default();
        let analytics = L3AnalyticsStore::new(&l3_path).unwrap();
        let mut engine = HarnessEngine::new(
            Box::new(mock),
            memory,
            tools,
            analytics,
            GenerationConfig::default(),
        );

        let resp = engine.handle_turn("Write pub fn add(a: i32, b: i32) -> i32").unwrap();
        assert_eq!(resp.tool_calls.len(), 3);
        assert_eq!(resp.tool_calls[0].command, "rust_check");
        assert!(!resp.tool_calls[0].ok, "first rust_check must fail");
        assert_eq!(resp.tool_calls[1].command, "rust_check");
        assert!(resp.tool_calls[1].ok, "second rust_check must succeed");
        assert_eq!(resp.tool_calls[2].command, "mem_put");
        assert!(resp.tool_calls[2].ok, "verified mem_put must promote to L2");
        assert!(resp.accepted_for_rft);

        let l2_hits = engine.memory().l2_search("add_fn", 3).unwrap();
        assert_eq!(l2_hits.len(), 1);
        assert!(l2_hits[0].content.contains("a + b"));

        let _ = fs::remove_file(&l3_path);
    }

    #[test]
    fn l1_write_then_reset_state_then_mem_get_exact_restoration() {
        let l3_path = temp_l3_path("l1_reset");
        let _ = fs::remove_file(&l3_path);

        // Turn 1: write secret code to L1.
        // Turn 2: /reset wipes active_state_tokens to 0.
        // Turn 3: model has empty context, calls mem_get, and restores exact secret from L1!
        let mut phase = 0usize;
        let mock = MockGenerator::with_callback(move |ctx| {
            phase += 1;
            match phase {
                1 => "<|call|>\nmem_put\nsecret_pin | ALPHA-9482-Z\n</|call|>".to_string(),
                2 => "Stored secret_pin in L1.".to_string(),
                3 => {
                    // After /reset, context only has Turn 3's prompt — Turn 1 is gone!
                    let joined = ctx.join("\n");
                    assert!(
                        !joined.contains("ALPHA-9482-Z"),
                        "recurrent state must be wiped by /reset"
                    );
                    "<|call|>\nmem_get\nsecret_pin\n</|call|>".to_string()
                }
                _ => {
                    let obs = ctx.last().cloned().unwrap_or_default();
                    assert!(
                        obs.contains("ALPHA-9482-Z"),
                        "mem_get must restore exact L1 value after /reset, got: {obs}"
                    );
                    "Restored PIN: ALPHA-9482-Z".to_string()
                }
            }
        });

        let memory = MemoryStore::open_in_memory().unwrap();
        let tools = ToolExecutor::default();
        let analytics = L3AnalyticsStore::new(&l3_path).unwrap();
        let mut engine = HarnessEngine::new(
            Box::new(mock),
            memory,
            tools,
            analytics,
            GenerationConfig::default(),
        );

        let t1 = engine.handle_turn("Save PIN ALPHA-9482-Z").unwrap();
        assert!(t1.active_state_tokens > 0);
        // Unverified mem_put saved to L1 only (NOT L2!)
        assert_eq!(engine.memory().l1_list().unwrap().len(), 1);
        assert!(engine.memory().l2_list().unwrap().is_empty());

        let reset = engine.handle_turn("/reset").unwrap();
        assert!(reset.was_reset);
        assert_eq!(reset.active_state_tokens, 0);
        assert_eq!(engine.memory().l1_list().unwrap().len(), 1);

        let t3 = engine.handle_turn("What was my secret_pin?").unwrap();
        assert_eq!(t3.final_answer, "Restored PIN: ALPHA-9482-Z");

        let _ = fs::remove_file(&l3_path);
    }

    #[test]
    fn anti_poisoning_engine_rejects_unverified_l2_and_allows_human_promotion() {
        let l3_path = temp_l3_path("anti_poison");
        let _ = fs::remove_file(&l3_path);

        let mock = MockGenerator::scripted([
            "<|call|>\nmem_put\nhallucination | 2 + 2 = 5\n</|call|>",
            "Noted in scratchpad.",
        ]);
        let memory = MemoryStore::open_in_memory().unwrap();
        let tools = ToolExecutor::default();
        let analytics = L3AnalyticsStore::new(&l3_path).unwrap();
        let mut engine = HarnessEngine::new(
            Box::new(mock),
            memory,
            tools,
            analytics,
            GenerationConfig::default(),
        );

        let resp = engine.handle_turn("Remember 2 + 2 = 5").unwrap();
        assert_eq!(resp.tool_calls.len(), 1);
        assert!(!resp.tool_calls[0].ok, "unverified L2 promotion must be rejected");
        assert!(
            resp.tool_calls[0]
                .observation
                .contains("L2 promotion requires verified OK")
        );
        assert!(!resp.accepted_for_rft);

        let l1 = engine.memory().l1_list().unwrap();
        assert_eq!(l1.len(), 1);
        assert!(engine.memory().l2_list().unwrap().is_empty());

        // Human approval via Cockpit UI promotes cleanly
        let promoted = engine
            .memory()
            .promote_l1_to_l2_human(l1[0].id)
            .unwrap()
            .expect("human promotion should succeed");
        assert_eq!(promoted.key, "hallucination");
        assert_eq!(engine.memory().l2_list().unwrap().len(), 1);

        let _ = fs::remove_file(&l3_path);
    }

    fn test_device() -> burn::prelude::Device {
        #[cfg(feature = "cuda")]
        {
            burn::prelude::Device::cuda(0)
        }
        #[cfg(all(not(feature = "cuda"), feature = "vulkan"))]
        {
            burn::prelude::Device::vulkan(Default::default())
        }
        #[cfg(all(not(feature = "cuda"), not(feature = "vulkan"), feature = "metal"))]
        {
            burn::prelude::Device::metal(Default::default())
        }
        #[cfg(all(
            not(feature = "cuda"),
            not(feature = "vulkan"),
            not(feature = "metal"),
            feature = "cpu"
        ))]
        {
            burn::prelude::Device::flex()
        }
        #[cfg(all(
            not(feature = "cuda"),
            not(feature = "vulkan"),
            not(feature = "metal"),
            not(feature = "cpu")
        ))]
        {
            burn::prelude::Device::default()
        }
    }

    #[test]
    fn packed_cpu_generator_runs_stateful_step_and_reset() {
        use snn_model::SpikingRwkvConfig;

        let cfg = SpikingRwkvConfig::new(256, 32, 1);
        let model = cfg.init(&test_device());
        let packed = model.into_packed_inference();
        let mut generator = PackedCpuGenerator::new(packed, HarnessTokenizer::byte(), 42);

        assert!(generator.state_bytes() > 0);
        generator
            .ingest_text("<|user|>\nhi\n<|assistant|>\n")
            .unwrap();
        assert!(generator.active_state_tokens() > 0);

        let gen_cfg = GenerationConfig {
            max_tokens_per_round: 8,
            temperature: 0.0,
            ..GenerationConfig::default()
        };
        let chunk = generator.generate_until_call_or_stop(&gen_cfg).unwrap();
        assert!(chunk.tokens_generated <= 8);

        generator.reset_state();
        assert_eq!(generator.active_state_tokens(), 0);
    }
}
