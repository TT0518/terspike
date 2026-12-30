//! Layer B: Adaptive Entropy-Gated Trie Logit Bias (`TokenTrie`, `TrieBiasConfig`,
//! and `logits_entropy_bits`).
//!
//! Boosts verbatim continuation tokens for salient spans, L1 pinned entries, and
//! extracted code identifiers ONLY when:
//! 1. The model is uncertain (`entropy_bits > entropy_low_bits`), AND
//! 2. At least `min_match_len` (>= 2) trailing tokens match a registered sequence.
//!
//! Pure `std` implementation (plus existing `serde` derives) with sub-microsecond
//! lookup overhead and bounded memory footprint.

use std::collections::{HashSet, VecDeque};

use serde::{Deserialize, Serialize};

use crate::salience::SalienceSpan;

/// Cutoff below which `exp(x - max)` contributes negligibly to `f64` sums
/// while avoiding x86 subnormals and `0.0 * -inf = NaN` (matches `salience.rs`).
const EXP_CUTOFF: f64 = -88.0_f64;

/// Numerically stable 1-pass Shannon entropy $H(P_t)$ in bits over raw logits,
/// using online max-shifted log-sum-exp in `f64` precision (matching `salience.rs`).
pub fn logits_entropy_bits(logits: &[f32]) -> f32 {
    let mut max_logit = f64::NEG_INFINITY;
    let mut z = 0.0_f64;
    let mut weighted = 0.0_f64;
    let mut seen_finite = false;

    for &raw in logits {
        if !raw.is_finite() {
            continue;
        }
        let x = f64::from(raw);
        if !seen_finite {
            max_logit = x;
            z = 1.0_f64;
            weighted = 0.0_f64;
            seen_finite = true;
            continue;
        }

        if x <= max_logit {
            let d = x - max_logit;
            if d > EXP_CUTOFF {
                let e = d.exp();
                z += e;
                weighted += d * e;
            }
        } else {
            let shift = max_logit - x; // < 0.0
            if shift > EXP_CUTOFF {
                let scale = shift.exp();
                weighted = scale * (weighted + shift * z);
                z = scale * z + 1.0_f64;
            } else {
                weighted = 0.0_f64;
                z = 1.0_f64;
            }
            max_logit = x;
        }
    }

    if !seen_finite || z <= 0.0_f64 || !z.is_finite() {
        return 0.0_f32;
    }

    let h_nats = z.ln() - (weighted / z);
    ((h_nats * std::f64::consts::LOG2_E).max(0.0_f64)) as f32
}

/// Configuration parameters for [`TokenTrie`] adaptive logit biasing.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct TrieBiasConfig {
    /// Minimum matching suffix length required before emitting any bias (default `2`).
    pub min_match_len: usize,
    /// Maximum additive logit bias at full entropy gate and full length/recency weight
    /// (default `1.5`, conservative per StateSMix to avoid distorting base distributions).
    pub max_bias: f32,
    /// Entropy floor in bits at or below which zero bias is applied (default `0.5`).
    pub entropy_low_bits: f32,
    /// Entropy ceiling in bits at which the entropy gate saturates to `1.0` (default `3.0`).
    pub entropy_high_bits: f32,
    /// Maximum number of registered sequences retained in FIFO/recency order (default `256`).
    pub max_entries: usize,
    /// Maximum trailing suffix length checked against the trie per step (default `16`).
    pub max_suffix_len: usize,
}

impl Default for TrieBiasConfig {
    fn default() -> Self {
        Self {
            min_match_len: 2,
            max_bias: 1.5_f32,
            entropy_low_bits: 0.5_f32,
            entropy_high_bits: 3.0_f32,
            max_entries: 256,
            max_suffix_len: 16,
        }
    }
}

/// Returns `true` when `text` is empty, whitespace/punctuation only, or a high-frequency
/// Japanese/English/French function word (particle, article, conjunction, preposition)
/// that should NOT trigger Layer C Auto-Recall (DRAGIN / QuCo-RAG lesson).
pub fn is_function_word_or_punct(text: &str) -> bool {
    let trimmed = text.trim();
    if trimmed.is_empty() {
        return true;
    }
    if trimmed
        .chars()
        .all(|c| c.is_whitespace() || c.is_ascii_punctuation() || is_cjk_punct(c))
    {
        return true;
    }

    const JA_FUNC_WORDS: &[&str] = &[
        "の", "は", "が", "を", "に", "で", "と", "も", "へ", "や", "か", "ね", "よ", "な", "て",
        "だ", "です", "ます", "た", "する", "ある", "いる", "こと", "もの", "これ", "それ", "あれ",
        "から", "まで", "より", "など", "また", "および", "ため", "よう", "ので", "のに", "だけ",
        "ほど", "くらい", "ぐらい",
    ];
    if JA_FUNC_WORDS.contains(&trimmed) {
        return true;
    }

    let lower = trimmed.to_ascii_lowercase();
    const EN_FUNC_WORDS: &[&str] = &[
        "the", "a", "an", "of", "to", "in", "on", "at", "by", "for", "with", "and", "or", "but",
        "is", "are", "was", "were", "be", "been", "being", "it", "its", "as", "that", "this",
        "these", "those", "from", "if", "then", "else", "not", "no", "so", "do", "does", "did",
        "has", "have", "had", "can", "will", "would", "could", "should", "may", "might", "he",
        "she", "we", "they", "you", "i", "il", "le", "la", "les", "de", "du", "des", "un", "une",
    ];
    EN_FUNC_WORDS.contains(&lower.as_str())
}

#[inline]
fn is_cjk_punct(c: char) -> bool {
    matches!(
        c,
        '、' | '。'
            | '・'
            | '！'
            | '？'
            | '「'
            | '」'
            | '『'
            | '』'
            | '（'
            | '）'
            | '【'
            | '】'
            | '：'
            | '；'
            | '，'
            | '．'
            | 'ー'
            | '…'
            | '　'
    )
}

/// Returns the indices of the `k` largest finite logits in descending order without sorting
/// the entire vocabulary (used by Layer C function-word filtering).
pub fn top_k_logit_indices(logits: &[f32], k: usize) -> Vec<usize> {
    if k == 0 || logits.is_empty() {
        return Vec::new();
    }
    let mut top: Vec<(usize, f32)> = Vec::with_capacity(k);
    for (idx, &val) in logits.iter().enumerate() {
        if !val.is_finite() {
            continue;
        }
        if top.len() < k {
            top.push((idx, val));
            top.sort_by(|a, b| b.1.total_cmp(&a.1).then_with(|| a.0.cmp(&b.0)));
        } else if let Some(&last) = top.last()
            && val > last.1
        {
            top.pop();
            top.push((idx, val));
            top.sort_by(|a, b| b.1.total_cmp(&a.1).then_with(|| a.0.cmp(&b.0)));
        }
    }
    top.into_iter().map(|(idx, _)| idx).collect()
}

/// Configuration for Layer C Auto-Recall trigger gating (incorporating DRAGIN / QuCo-RAG
/// function-word filtering, BeyondUncertainty relative EMA entropy spikes, and
/// State Tuning / stateswap per-turn fork budgets).
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct RecallGateConfig {
    /// Absolute entropy threshold (bits) used as fallback on step 0 or when
    /// `relative_delta_bits <= 0.0` (default `3.5`).
    pub abs_entropy_threshold: f32,
    /// Minimum relative entropy excess over the running EMA (`H_t - ema_H >= relative_delta_bits`)
    /// required to trigger Layer C (default `1.2` bits; `0.0` disables relative mode and uses
    /// `abs_entropy_threshold` directly).
    pub relative_delta_bits: f32,
    /// Minimum entropy floor (bits) in relative mode so tiny spikes on near-deterministic
    /// distributions do not trigger unnecessarily (default `1.5` bits).
    pub relative_entropy_floor_bits: f32,
    /// Exponential moving average smoothing factor `alpha in (0, 1]` (default `0.15`).
    pub ema_alpha: f32,
    /// Minimum decode steps between consecutive Layer C fork attempts (default `16`).
    pub cooldown_steps: usize,
    /// Maximum Layer C state forks allowed within a single generation turn (default `4`;
    /// `0` disables the per-turn cap).
    pub max_forks_per_turn: usize,
    /// When `true` (default), skip triggering when Top-K candidate predictions (or the
    /// preceding token) consist solely of function words / punctuation.
    pub skip_function_words: bool,
}

impl Default for RecallGateConfig {
    fn default() -> Self {
        Self {
            abs_entropy_threshold: 3.5_f32,
            relative_delta_bits: 1.2_f32,
            relative_entropy_floor_bits: 1.5_f32,
            ema_alpha: 0.15_f32,
            cooldown_steps: 16,
            max_forks_per_turn: 4,
            skip_function_words: true,
        }
    }
}

/// Gate decision returned by [`RecallGate::observe_and_check`].
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum RecallGateDecision {
    Trigger,
    SkippedCooldown,
    SkippedMaxForks,
    SkippedEntropy,
    SkippedFunctionWord,
}

/// Stateful per-turn trigger gate for Layer C Hesitation-Triggered Auto-Recall.
#[derive(Debug, Clone)]
pub struct RecallGate {
    cfg: RecallGateConfig,
    ema_entropy: Option<f32>,
    steps_since_recall: usize,
    forks_this_turn: usize,
}

impl RecallGate {
    pub fn new(cfg: RecallGateConfig) -> Self {
        Self {
            cfg,
            ema_entropy: None,
            steps_since_recall: cfg.cooldown_steps,
            forks_this_turn: 0,
        }
    }

    /// Resets per-turn fork count, cooldown, and EMA entropy (call at the start of each turn).
    pub fn reset_turn(&mut self) {
        self.ema_entropy = None;
        self.steps_since_recall = self.cfg.cooldown_steps;
        self.forks_this_turn = 0;
    }

    /// Advances the cooldown counter by one decode step.
    pub fn tick_step(&mut self) {
        self.steps_since_recall = self.steps_since_recall.saturating_add(1);
    }

    /// Records that a Layer C state fork was actually executed, consuming one turn budget slot
    /// and resetting the cooldown counter.
    pub fn record_fork(&mut self) {
        self.forks_this_turn = self.forks_this_turn.saturating_add(1);
        self.steps_since_recall = 0;
    }

    /// Returns the current running EMA entropy (bits), if at least one step was observed.
    pub fn ema_entropy(&self) -> Option<f32> {
        self.ema_entropy
    }

    /// Returns the number of state forks executed so far in this turn.
    pub fn forks_this_turn(&self) -> usize {
        self.forks_this_turn
    }

    /// Observes `entropy_bits` for the current decode step, evaluates cooldown / per-turn cap /
    /// relative-or-absolute entropy spike / function-word filter, and updates the EMA *after*
    /// comparing against the prior baseline so a sudden spike is never self-diluted.
    pub fn observe_and_check(
        &mut self,
        entropy_bits: f32,
        prev_token_text: &str,
        top_candidate_texts: &[String],
    ) -> RecallGateDecision {
        let prev_ema = self.ema_entropy;
        let alpha = self.cfg.ema_alpha.clamp(0.01_f32, 1.0_f32);
        let next_ema = match prev_ema {
            Some(e) => (1.0_f32 - alpha) * e + alpha * entropy_bits,
            None => entropy_bits,
        };
        self.ema_entropy = Some(next_ema);

        if self.cfg.max_forks_per_turn > 0 && self.forks_this_turn >= self.cfg.max_forks_per_turn {
            return RecallGateDecision::SkippedMaxForks;
        }
        if self.steps_since_recall < self.cfg.cooldown_steps {
            return RecallGateDecision::SkippedCooldown;
        }

        let entropy_triggered = if self.cfg.relative_delta_bits > 0.0_f32 {
            let floor = self
                .cfg
                .relative_entropy_floor_bits
                .min(self.cfg.abs_entropy_threshold);
            match prev_ema {
                Some(ema) => {
                    entropy_bits >= floor
                        && (entropy_bits - ema) >= self.cfg.relative_delta_bits
                }
                None => entropy_bits > self.cfg.abs_entropy_threshold,
            }
        } else {
            entropy_bits > self.cfg.abs_entropy_threshold
        };

        if !entropy_triggered {
            return RecallGateDecision::SkippedEntropy;
        }

        if self.cfg.skip_function_words {
            let top_all_func = !top_candidate_texts.is_empty()
                && top_candidate_texts
                    .iter()
                    .all(|t| is_function_word_or_punct(t));
            let prev_only_punct = !prev_token_text.is_empty()
                && prev_token_text
                    .chars()
                    .all(|c| c.is_whitespace() || c.is_ascii_punctuation() || is_cjk_punct(c));
            if top_all_func || (top_candidate_texts.is_empty() && prev_only_punct) {
                return RecallGateDecision::SkippedFunctionWord;
            }
        }

        RecallGateDecision::Trigger
    }
}

#[derive(Debug, Clone)]
struct TrieEntry {
    tokens: Vec<u32>,
    weight: f32,
    generation: u64,
}

#[derive(Debug, Clone, Default)]
struct TrieNode {
    /// Sorted by `token_id` for compact cache-friendly binary search.
    children: Vec<(u32, u32)>,
    /// Best normalized entry weight reaching this continuation token.
    weight: f32,
    /// Recency generation associated with `weight`.
    generation: u64,
}

/// Compact arena-backed token suffix trie that computes entropy-gated logit biases
/// for verbatim recall of salient spans, L1 entries, and code identifiers.
#[derive(Debug, Clone)]
pub struct TokenTrie {
    config: TrieBiasConfig,
    entries: VecDeque<TrieEntry>,
    nodes: Vec<TrieNode>,
    generation: u64,
}

impl Default for TokenTrie {
    fn default() -> Self {
        Self::new(TrieBiasConfig::default())
    }
}

impl TokenTrie {
    /// Creates an empty [`TokenTrie`] with the given [`TrieBiasConfig`].
    pub fn new(config: TrieBiasConfig) -> Self {
        Self {
            config,
            entries: VecDeque::new(),
            nodes: vec![TrieNode::default()],
            generation: 0,
        }
    }

    /// Returns a reference to the active [`TrieBiasConfig`].
    pub fn config(&self) -> &TrieBiasConfig {
        &self.config
    }

    /// Returns a mutable reference to the active [`TrieBiasConfig`].
    pub fn config_mut(&mut self) -> &mut TrieBiasConfig {
        &mut self.config
    }

    /// Number of currently registered token sequences.
    pub fn entry_count(&self) -> usize {
        self.entries.len()
    }

    /// Returns `true` if no sequences are registered.
    pub fn is_empty(&self) -> bool {
        self.entries.is_empty()
    }

    /// Removes all registered sequences and resets the trie to a single root node.
    pub fn clear(&mut self) {
        self.entries.clear();
        self.nodes.clear();
        self.nodes.push(TrieNode::default());
        self.generation = 0;
    }

    /// Registers a token sequence with a recency generation counter and normalized weight.
    ///
    /// Ignores sequences with `tokens.len() <= config.min_match_len` or `weight <= 0.0`.
    /// Enforces `config.max_entries` by evicting the oldest entries and cleanly pruning
    /// the arena trie.
    pub fn register_tokens(&mut self, tokens: &[u32], weight: f32) {
        let min_k = self.effective_min_match_len();
        if self.config.max_entries == 0
            || tokens.len() <= min_k
            || !weight.is_finite()
            || weight <= 0.0_f32
        {
            return;
        }

        let norm_weight = weight.clamp(0.0_f32, 1.0_f32);
        self.generation = self.generation.saturating_add(1);
        let generation = self.generation;

        // Deduplicate exact token sequence in-place, refreshing recency to latest.
        if let Some(pos) = self.entries.iter().position(|e| e.tokens.as_slice() == tokens) {
            let mut existing = self.entries.remove(pos).expect("valid position");
            existing.weight = existing.weight.max(norm_weight);
            existing.generation = generation;
            self.entries.push_back(existing);
            self.rebuild_trie();
            return;
        }

        let mut evicted = false;
        while self.entries.len() >= self.config.max_entries {
            self.entries.pop_front();
            evicted = true;
        }

        let entry = TrieEntry {
            tokens: tokens.to_vec(),
            weight: norm_weight,
            generation,
        };
        if evicted {
            self.entries.push_back(entry);
            self.rebuild_trie();
        } else {
            self.insert_entry_into_nodes(&entry);
            self.entries.push_back(entry);
        }
    }

    /// Extracts token slices from `prompt_tokens` covered by `spans` and registers them
    /// with score-normalized weights.
    pub fn register_salience_spans(&mut self, prompt_tokens: &[u32], spans: &[SalienceSpan]) {
        if prompt_tokens.is_empty() || spans.is_empty() {
            return;
        }

        let max_score = spans
            .iter()
            .filter(|s| s.score.is_finite() && s.score > 0.0_f32)
            .map(|s| s.score)
            .fold(0.0_f32, f32::max);

        if max_score <= 0.0_f32 {
            return;
        }

        let total = prompt_tokens.len();
        for span in spans {
            if !span.score.is_finite() || span.score <= 0.0_f32 {
                continue;
            }
            let start = span.start.min(total);
            let end = span.end.min(total);
            if start >= end {
                continue;
            }
            let norm = (0.5_f32 + 0.5_f32 * (span.score / max_score)).clamp(0.0_f32, 1.0_f32);
            self.register_tokens(&prompt_tokens[start..end], norm);
        }
    }

    /// Encodes and registers text entries, skipping tiny fragments and common stopwords.
    pub fn register_text_entries<F>(&mut self, texts: &[&str], mut encode: F, weight: f32)
    where
        F: FnMut(&str) -> Vec<u32>,
    {
        if !weight.is_finite() || weight <= 0.0_f32 {
            return;
        }
        for &raw in texts {
            let trimmed = raw.trim();
            if trimmed.len() < 3 {
                continue;
            }
            if is_stopword_ascii(trimmed) {
                continue;
            }
            let tokens = encode(trimmed);
            self.register_tokens(&tokens, weight);
        }
    }

    /// Pure-`std` extractor for structured code identifiers (`snake_case`, `camelCase`,
    /// `PascalCase`, `SCREAMING_SNAKE`), filtering common English/Rust/Python stopwords
    /// and deduplicating in first-seen order.
    pub fn extract_code_identifiers(text: &str) -> Vec<String> {
        let mut out = Vec::new();
        let mut seen = HashSet::new();

        let bytes = text.as_bytes();
        let len = bytes.len();
        let mut i = 0usize;

        while i < len {
            let b = bytes[i];
            if b.is_ascii_alphabetic() || b == b'_' {
                let start = i;
                i += 1;
                while i < len && (bytes[i].is_ascii_alphanumeric() || bytes[i] == b'_') {
                    i += 1;
                }
                let raw = &text[start..i];
                let trimmed = raw.trim_matches('_');
                if trimmed.len() >= 4
                    && !is_symbol_alias(trimmed)
                    && !is_stopword_ascii(trimmed)
                    && is_structured_code_identifier(trimmed)
                    && seen.insert(trimmed.to_string())
                {
                    out.push(trimmed.to_string());
                }
            } else {
                let ch = text[i..].chars().next().expect("valid UTF-8 boundary");
                i += ch.len_utf8();
            }
        }

        out
    }

    /// Computes entropy-gated additive logit biases for candidate next tokens given
    /// `recent_tokens` and the current step's Shannon entropy `entropy_bits`.
    ///
    /// Returns an empty `Vec` immediately when confident (`entropy_bits <= entropy_low_bits`)
    /// or when fewer than `min_match_len` (>= 2) trailing tokens are available.
    /// Results are sorted deterministically by `token_id`.
    pub fn compute_logit_biases(
        &self,
        recent_tokens: &[u32],
        entropy_bits: f32,
    ) -> Vec<(u32, f32)> {
        let min_k = self.effective_min_match_len();
        if self.entries.is_empty()
            || !entropy_bits.is_finite()
            || entropy_bits <= self.config.entropy_low_bits
            || self.config.max_bias <= 0.0_f32
            || recent_tokens.len() < min_k
        {
            return Vec::new();
        }

        let denom = self.config.entropy_high_bits - self.config.entropy_low_bits;
        let gate = if denom <= 0.0_f32 {
            1.0_f32
        } else {
            ((entropy_bits - self.config.entropy_low_bits) / denom).clamp(0.0_f32, 1.0_f32)
        };
        if gate <= 0.0_f32 {
            return Vec::new();
        }

        let max_k = recent_tokens.len().min(self.config.max_suffix_len);
        if max_k < min_k {
            return Vec::new();
        }

        let mut biases: Vec<(u32, f32)> = Vec::new();

        for k in min_k..=max_k {
            let suffix = &recent_tokens[recent_tokens.len() - k..];
            let Some(node_idx) = self.walk_prefix(suffix) else {
                continue;
            };
            let len_weight = if k == 2 { 0.5_f32 } else { 1.0_f32 };
            let scale = len_weight * gate * self.config.max_bias;

            for &(next_tok, child_idx) in &self.nodes[node_idx].children {
                let child = &self.nodes[child_idx as usize];
                if child.weight <= 0.0_f32 {
                    continue;
                }
                let recency = recency_factor(child.generation, self.generation);
                let bias = (child.weight * recency * scale).clamp(0.0_f32, self.config.max_bias);
                if bias <= 0.0_f32 {
                    continue;
                }

                if let Some((_, existing)) = biases.iter_mut().find(|(t, _)| *t == next_tok) {
                    if bias > *existing {
                        *existing = bias;
                    }
                } else {
                    biases.push((next_tok, bias));
                }
            }
        }

        biases.sort_unstable_by_key(|&(tok, _)| tok);
        biases
    }

    /// Applies [`Self::compute_logit_biases`] in-place to `logits`, returning the number
    /// of vocabulary entries biased (`0` when gated off or no suffix matches).
    pub fn apply_logit_biases(
        &self,
        logits: &mut [f32],
        recent_tokens: &[u32],
        entropy_bits: f32,
    ) -> usize {
        let biases = self.compute_logit_biases(recent_tokens, entropy_bits);
        let mut applied = 0usize;
        for (token_id, bias) in biases {
            if let Some(slot) = logits.get_mut(token_id as usize) {
                *slot += bias;
                applied += 1;
            }
        }
        applied
    }

    #[inline]
    fn effective_min_match_len(&self) -> usize {
        // Safety invariant: NEVER fire on 1-token matches.
        self.config.min_match_len.max(2)
    }

    fn walk_prefix(&self, prefix: &[u32]) -> Option<usize> {
        let mut node_idx = 0usize;
        for &tok in prefix {
            let children = &self.nodes[node_idx].children;
            let pos = children.binary_search_by_key(&tok, |&(t, _)| t).ok()?;
            node_idx = children[pos].1 as usize;
        }
        Some(node_idx)
    }

    fn rebuild_trie(&mut self) {
        self.nodes.clear();
        self.nodes.push(TrieNode::default());
        let entries: Vec<TrieEntry> = self.entries.iter().cloned().collect();
        for entry in &entries {
            self.insert_entry_into_nodes(entry);
        }
    }

    fn insert_entry_into_nodes(&mut self, entry: &TrieEntry) {
        let min_k = self.effective_min_match_len();
        let max_depth = self.config.max_suffix_len.saturating_add(1);
        let seq = &entry.tokens;
        if seq.len() <= min_k || max_depth <= min_k {
            return;
        }

        // Insert every suffix starting position that can provide at least `min_k` context
        // tokens plus 1 continuation token, bounded by `max_suffix_len + 1`.
        let max_start = seq.len() - min_k;
        for start in 0..max_start {
            let slice_end = (start + max_depth).min(seq.len());
            let mut node_idx = 0usize;
            for (depth, &tok) in seq[start..slice_end].iter().enumerate() {
                let child_idx = match self.nodes[node_idx]
                    .children
                    .binary_search_by_key(&tok, |&(t, _)| t)
                {
                    Ok(pos) => self.nodes[node_idx].children[pos].1 as usize,
                    Err(insert_pos) => {
                        let new_idx = self.nodes.len();
                        self.nodes.push(TrieNode::default());
                        self.nodes[node_idx]
                            .children
                            .insert(insert_pos, (tok, new_idx as u32));
                        new_idx
                    }
                };

                // Only tokens at depth >= min_k act as continuation targets after a match of length >= min_k.
                if depth >= min_k {
                    let cur_gen = self.generation;
                    let child = &mut self.nodes[child_idx];
                    let old_score = child.weight * recency_factor(child.generation, cur_gen);
                    let new_score = entry.weight * recency_factor(entry.generation, cur_gen);
                    if new_score >= old_score {
                        child.weight = entry.weight;
                        child.generation = entry.generation;
                    }
                }
                node_idx = child_idx;
            }
        }
    }
}

/// Smooth recency decay in `[0.5, 1.0]`, returning exact `1.0` for the newest entry.
#[inline]
fn recency_factor(entry_gen: u64, latest_gen: u64) -> f32 {
    if latest_gen <= 1 || entry_gen >= latest_gen {
        return 1.0_f32;
    }
    let age = (latest_gen - entry_gen) as f32;
    0.5_f32 + 0.5_f32 / (1.0_f32 + 0.1_f32 * age)
}

fn is_symbol_alias(ident: &str) -> bool {
    let Some(rest) = ident.strip_prefix("ID_") else {
        return false;
    };
    !rest.is_empty() && rest.bytes().all(|b| b.is_ascii_digit())
}

fn is_structured_code_identifier(ident: &str) -> bool {
    let bytes = ident.as_bytes();
    if bytes.is_empty() || bytes[0].is_ascii_digit() {
        return false;
    }

    if ident.contains('_') {
        let mut non_empty_parts = 0usize;
        let mut has_alpha = false;
        for part in ident.split('_') {
            if !part.is_empty() {
                non_empty_parts += 1;
                if part.bytes().any(|b| b.is_ascii_alphabetic()) {
                    has_alpha = true;
                }
            }
        }
        // Matches `snake_case`, `SCREAMING_SNAKE`, and mixed underscore code identifiers.
        return non_empty_parts >= 2 && has_alpha;
    }

    // No underscore: check `camelCase` or `PascalCase`.
    let has_lower = bytes.iter().any(u8::is_ascii_lowercase);
    let upper_count = bytes.iter().filter(|b| b.is_ascii_uppercase()).count();

    if !has_lower || upper_count == 0 {
        return false;
    }

    if bytes[0].is_ascii_lowercase() {
        // `camelCase`: starts lowercase and contains at least one uppercase letter.
        true
    } else {
        // `PascalCase`: require >= 2 uppercase letters (e.g. `TokenTrie`, `HTTPServer`)
        // to avoid ordinary capitalized English words at sentence starts (`The`, `Compute`).
        upper_count >= 2
    }
}

/// Sorted lowercase ASCII stopword list (common English + Rust + Python keywords).
const STOPWORDS: &[&str] = &[
    "about", "after", "again", "all", "also", "and", "any", "are", "assert", "async", "await",
    "because", "been", "before", "being", "between", "both", "break", "but", "can", "class",
    "const", "continue", "could", "crate", "def", "del", "did", "does", "done", "each", "elif",
    "else", "enum", "except", "extern", "false", "finally", "fn", "for", "from", "global", "had",
    "has", "have", "her", "here", "him", "his", "how", "if", "impl", "import", "in", "into", "is",
    "it", "its", "just", "lambda", "let", "like", "loop", "made", "make", "match", "may", "mod",
    "more", "most", "move", "must", "mut", "new", "none", "nonlocal", "not", "now", "of", "off",
    "on", "one", "only", "or", "other", "our", "out", "over", "pass", "print", "pub", "raise",
    "ref", "return", "same", "self", "set", "she", "should", "some", "static", "struct", "such",
    "super", "than", "that", "the", "their", "them", "then", "there", "these", "they", "this",
    "those", "through", "to", "trait", "true", "try", "type", "under", "unsafe", "use", "using",
    "var", "very", "was", "way", "we", "were", "what", "when", "where", "which", "while", "who",
    "why", "will", "with", "would", "yield", "you", "your",
];

fn is_stopword_ascii(word: &str) -> bool {
    if !word.is_ascii() || word.len() > 16 {
        return false;
    }
    let lower = word.to_ascii_lowercase();
    STOPWORDS.binary_search(&lower.as_str()).is_ok()
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::salience::{SalienceAxis, SalienceTracker};
    use std::time::Instant;

    #[test]
    fn stopwords_table_is_strictly_sorted() {
        for pair in STOPWORDS.windows(2) {
            assert!(
                pair[0] < pair[1],
                "STOPWORDS must be strictly sorted: {:?} >= {:?}",
                pair[0],
                pair[1]
            );
        }
    }

    #[test]
    fn logits_entropy_bits_sanity_and_matches_salience() {
        assert_eq!(logits_entropy_bits(&[]), 0.0);

        // Uniform over 8 classes -> exactly 3.0 bits.
        let uniform8 = [1.5_f32; 8];
        let h_u8 = logits_entropy_bits(&uniform8);
        assert!((h_u8 - 3.0_f32).abs() < 1e-5, "got {h_u8}");

        // Sharp peak -> ~0.0 bits.
        let peaked = [100.0_f32, 0.0, 0.0, 0.0];
        assert!(logits_entropy_bits(&peaked) < 1e-4);

        // Arbitrary mixed logits (including negative and large values) match SalienceTracker.
        let mixed = [-12.5_f32, 4.2, 4.7, 3.1, 0.0, 5.8, -30.0, 2.4, 5.8, 1.1];
        let h_fast = logits_entropy_bits(&mixed);
        let mut tracker = SalienceTracker::with_default();
        tracker.observe_logits(&mixed, 5);
        let h_salience = tracker.records()[0].entropy_bits;
        assert!(
            (h_fast - h_salience).abs() < 1e-5,
            "1-pass entropy {h_fast} diverged from salience {h_salience}"
        );
    }

    #[test]
    fn token_trie_gating_and_length_weights() {
        let mut trie = TokenTrie::new(TrieBiasConfig::default());
        // Sequence length 4: [10, 20, 30, 40].
        trie.register_tokens(&[10, 20, 30, 40], 1.0);
        // Sequence length 2 (<= min_match_len) is ignored.
        trie.register_tokens(&[99, 100], 1.0);
        assert_eq!(trie.entry_count(), 1);

        // Low entropy (<= 0.5 bits) -> ZERO bias!
        assert!(trie.compute_logit_biases(&[10, 20, 30], 0.5).is_empty());
        assert!(trie.compute_logit_biases(&[10, 20, 30], 0.1).is_empty());

        // k == 1 match NEVER fires even at high entropy!
        assert!(trie.compute_logit_biases(&[10], 4.0).is_empty());
        assert!(trie.compute_logit_biases(&[999, 10], 4.0).is_empty());

        // k == 2 match at full entropy (>= 3.0 bits) -> 0.5 * max_bias (1.5) = 0.75.
        let b2 = trie.compute_logit_biases(&[10, 20], 3.5);
        assert_eq!(b2.len(), 1);
        assert_eq!(b2[0].0, 30);
        assert!((b2[0].1 - 0.75_f32).abs() < 1e-5, "got {}", b2[0].1);

        // k == 3 match at full entropy (>= 3.0 bits) -> 1.0 * max_bias = 1.5.
        let b3 = trie.compute_logit_biases(&[10, 20, 30], 3.5);
        assert_eq!(b3.len(), 1);
        assert_eq!(b3[0].0, 40);
        assert!((b3[0].1 - 1.5_f32).abs() < 1e-5, "got {}", b3[0].1);

        // Midpoint entropy (1.75 bits = 50% gate) with k == 3 -> 0.5 * 1.5 = 0.75.
        let b_mid = trie.compute_logit_biases(&[10, 20, 30], 1.75);
        assert_eq!(b_mid.len(), 1);
        assert!((b_mid[0].1 - 0.75_f32).abs() < 1e-5, "got {}", b_mid[0].1);

        // apply_logit_biases modifies logits in-place and returns count.
        let mut logits = [0.0_f32; 64];
        let count = trie.apply_logit_biases(&mut logits, &[10, 20, 30], 3.5);
        assert_eq!(count, 1);
        assert!((logits[40] - 1.5_f32).abs() < 1e-5);
    }

    #[test]
    fn token_trie_recency_and_max_entries_eviction() {
        let cfg = TrieBiasConfig {
            max_entries: 3,
            ..TrieBiasConfig::default()
        };
        let mut trie = TokenTrie::new(cfg);

        // Register older continuation 100, then newer continuation 200 for the same prefix [1, 2].
        trie.register_tokens(&[1, 2, 100], 1.0);
        trie.register_tokens(&[1, 2, 200], 1.0);

        let biases = trie.compute_logit_biases(&[1, 2], 4.0);
        assert_eq!(biases.len(), 2);
        assert_eq!(biases[0].0, 100);
        assert_eq!(biases[1].0, 200);
        assert!(
            biases[1].1 > biases[0].1,
            "newer entry ({}) must outweigh older entry ({})",
            biases[1].1,
            biases[0].1
        );

        // Fill past max_entries=3 -> oldest [1, 2, 100] must be evicted cleanly.
        trie.register_tokens(&[3, 4, 300], 1.0);
        trie.register_tokens(&[5, 6, 400], 1.0);
        assert_eq!(trie.entry_count(), 3);

        let after_evict = trie.compute_logit_biases(&[1, 2], 4.0);
        assert_eq!(after_evict.len(), 1);
        assert_eq!(after_evict[0].0, 200);
    }

    #[test]
    fn token_trie_salience_spans_and_code_identifiers() {
        let code = concat!(
            "pub fn calculate_membrane_decay(self, mut x: f32) -> TokenTrie {\n",
            "    let the_flag = true;\n",
            "    // return MAX_BIAS_VAL and computeLogitBiases for ID_1\n",
            "    The function should return SymbolTable::new();\n",
            "}\n"
        );
        let idents = TokenTrie::extract_code_identifiers(code);
        assert!(idents.contains(&"calculate_membrane_decay".to_string()));
        assert!(idents.contains(&"TokenTrie".to_string()));
        assert!(idents.contains(&"the_flag".to_string()));
        assert!(idents.contains(&"MAX_BIAS_VAL".to_string()));
        assert!(idents.contains(&"computeLogitBiases".to_string()));
        assert!(idents.contains(&"SymbolTable".to_string()));

        // Stopwords, plain English capitalized words, and aliases are excluded.
        for excluded in ["pub", "fn", "self", "mut", "let", "true", "return", "The", "should", "ID_1"] {
            assert!(
                !idents.contains(&excluded.to_string()),
                "unexpectedly extracted {excluded:?}"
            );
        }

        let mut trie = TokenTrie::default();
        let prompt_tokens = [10, 11, 12, 13, 14, 15, 16, 17];
        let spans = [SalienceSpan {
            start: 1,
            end: 6,
            score: 18.0,
            axis: SalienceAxis::Macro,
        }];
        trie.register_salience_spans(&prompt_tokens, &spans);
        assert_eq!(trie.entry_count(), 1);

        let b = trie.compute_logit_biases(&[11, 12, 13], 3.5);
        assert_eq!(b.len(), 1);
        assert_eq!(b[0].0, 14);
        assert!((b[0].1 - 1.5).abs() < 1e-5);

        // register_text_entries skips stopwords & tiny fragments.
        trie.register_text_entries(
            &["the", "fn", "ab", "calculate_membrane_decay"],
            |s| s.bytes().map(u32::from).collect(),
            1.0,
        );
        assert_eq!(trie.entry_count(), 2);
    }

    #[test]
    fn benchmark_token_trie_compute_logit_biases_256_entries() {
        let mut trie = TokenTrie::new(TrieBiasConfig::default());
        for i in 0..256u32 {
            // Mix shared prefixes and distinct identifiers (6 tokens each).
            let group = i % 32;
            let seq = [
                1000 + group,
                2000 + (i % 64),
                3000 + i,
                4000 + i,
                5000 + i,
                6000 + i,
            ];
            trie.register_tokens(&seq, 1.0);
        }
        assert_eq!(trie.entry_count(), 256);

        let recent_hit = [99, 1000, 2000, 3000, 4000];
        let recent_miss = [1, 2, 3, 4, 5, 6, 7, 8];

        let iters = 10_000usize;
        let t0 = Instant::now();
        let mut total_hits = 0usize;
        for step in 0..iters {
            let recent = if step % 2 == 0 {
                &recent_hit[..]
            } else {
                &recent_miss[..]
            };
            let biases = trie.compute_logit_biases(recent, 2.5);
            total_hits += biases.len();
        }
        let elapsed_us = t0.elapsed().as_secs_f64() * 1e6;
        let mean_us = elapsed_us / (iters as f64);
        eprintln!(
            "[bench] TokenTrie::compute_logit_biases (256 entries, {} steps): mean = {:.3} us/step (total_hits={})",
            iters, mean_us, total_hits
        );
        assert!(total_hits > 0);
    }

    #[test]
    fn recall_gate_relative_ema_function_word_and_max_forks() {
        assert!(is_function_word_or_punct("の"));
        assert!(is_function_word_or_punct("は"));
        assert!(is_function_word_or_punct("、"));
        assert!(is_function_word_or_punct(" the "));
        assert!(is_function_word_or_punct("Il"));
        assert!(!is_function_word_or_punct("calculate_membrane_decay"));
        assert!(!is_function_word_or_punct("DENY"));

        let top3 = top_k_logit_indices(&[0.1, 4.5, -1.0, 9.2, 4.5, 7.0], 3);
        assert_eq!(top3, vec![3, 5, 1]);

        let cfg = RecallGateConfig {
            abs_entropy_threshold: 3.5,
            relative_delta_bits: 1.2,
            relative_entropy_floor_bits: 1.5,
            ema_alpha: 0.15,
            cooldown_steps: 2,
            max_forks_per_turn: 2,
            skip_function_words: true,
        };
        let mut gate = RecallGate::new(cfg);

        // Steady-state flat entropy (e.g. 500M/3B baseline 1.8 bits): never triggers.
        let content_cands = vec!["ALLOW".to_string(), "DENY".to_string()];
        for _ in 0..5 {
            assert_eq!(
                gate.observe_and_check(1.8, "policy", &content_cands),
                RecallGateDecision::SkippedEntropy
            );
            gate.tick_step();
        }

        // Relative spike (+1.3 bits -> 3.1 bits < abs 3.5!) on Japanese particles -> SkippedFunctionWord.
        let func_cands = vec!["の".to_string(), "は".to_string(), "、".to_string()];
        assert_eq!(
            gate.observe_and_check(3.1, "設定", &func_cands),
            RecallGateDecision::SkippedFunctionWord
        );
        gate.tick_step();

        // Relative spike on real content candidates -> Trigger!
        assert_eq!(
            gate.observe_and_check(3.3, "policy", &content_cands),
            RecallGateDecision::Trigger
        );
        gate.record_fork();

        // Cooldown blocks immediate retry.
        assert_eq!(
            gate.observe_and_check(5.0, "policy", &content_cands),
            RecallGateDecision::SkippedCooldown
        );
        gate.tick_step();
        gate.tick_step();

        // Second fork succeeds and hits max_forks_per_turn = 2.
        assert_eq!(
            gate.observe_and_check(5.0, "policy", &content_cands),
            RecallGateDecision::Trigger
        );
        gate.record_fork();
        gate.tick_step();
        gate.tick_step();

        // Third fork is strictly blocked by max_forks_per_turn = 2.
        assert_eq!(
            gate.observe_and_check(6.0, "policy", &content_cands),
            RecallGateDecision::SkippedMaxForks
        );
    }
}
