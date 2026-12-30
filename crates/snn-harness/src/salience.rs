//! Clean-room, pure-Rust information-theoretic Semantic Salience Detector.
//!
//! Detects high-information spans during autoregressive prefill / decoding using
//! only 4 per-token scalars (`surprisal_bits`, `entropy_bits`, `fork_score`,
//! `violation_ratio`) across three complementary information-theoretic axes:
//!
//! - **Axis 1 (`Macro` / `Micro`)**: Cold-start-safe excess surprisal over
//!   flanking-context baselines capped by a global median threshold, aggregated
//!   over macro and micro sliding windows.
//! - **Axis 2a (`Fork`)**: Low-entropy bimodal / oligomodal branching points
//!   where probability mass concentrates on 2..=K competing alternatives.
//! - **Axis 2b (`Violation`)**: Violated-expectation ratio capturing single-token
//!   betrayals during confident low-entropy predictions.

use std::cmp::Ordering;
use std::fmt;

use serde::{Deserialize, Serialize};

/// Stack buffer capacity for Top-K logit extraction without heap allocation.
const STACK_TOPK_CAP: usize = 64;

/// Cutoff below which `exp(x - max)` contributes negligibly to `f64` sums
/// while avoiding x86 subnormals and `0.0 * -inf = NaN`.
const EXP_CUTOFF: f32 = -88.0_f32;

/// Configuration parameters for [`SalienceTracker`].
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct SalienceConfig {
    pub topk: usize,
    pub bimodal_power: f32,
    pub oligomodal_power: f32,
    pub fork_threshold: f32,
    pub fork_max_entropy_bits: f32,
    pub fork_min_p2: f32,
    pub violation_min_surprisal: f32,
    pub violation_entropy_floor: f32,
    pub violation_ratio_threshold: f32,
    pub macro_window: usize,
    pub micro_window: usize,
    pub macro_min_bits: f32,
    pub micro_min_bits: f32,
    pub flank_inner: usize,
    pub flank_outer: usize,
    pub cold_start_median_scale: f32,
    pub cold_start_floor_bits: f32,
    pub expand_spike_bits: f32,
    pub expand_fork_floor: f32,
    pub expand_violation_floor: f32,
    pub expand_gap_bridge: usize,
    pub context_pad_tokens: usize,
    pub min_span_tokens: usize,
    pub max_span_tokens: usize,
    pub max_merge_tokens: usize,
    pub merge_adjacent_gap: usize,
    pub dedup_overlap_ratio: f32,
    pub max_candidates: usize,
}

impl Default for SalienceConfig {
    fn default() -> Self {
        Self {
            topk: 4,
            bimodal_power: 2.0_f32,
            oligomodal_power: 3.0_f32,
            fork_threshold: 0.42_f32,
            fork_max_entropy_bits: 4.5_f32,
            fork_min_p2: 0.10_f32,
            violation_min_surprisal: 4.0_f32,
            violation_entropy_floor: 0.25_f32,
            violation_ratio_threshold: 8.0_f32,
            macro_window: 24,
            micro_window: 6,
            macro_min_bits: 18.0_f32,
            micro_min_bits: 10.0_f32,
            flank_inner: 16,
            flank_outer: 64,
            cold_start_median_scale: 1.5_f32,
            cold_start_floor_bits: 2.0_f32,
            expand_spike_bits: 1.5_f32,
            expand_fork_floor: 0.38_f32,
            expand_violation_floor: 6.0_f32,
            expand_gap_bridge: 4,
            context_pad_tokens: 3,
            min_span_tokens: 3,
            max_span_tokens: 40,
            max_merge_tokens: 64,
            merge_adjacent_gap: 3,
            dedup_overlap_ratio: 0.45_f32,
            max_candidates: 64,
        }
    }
}

/// Information-theoretic axis that triggered a [`SalienceSpan`].
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub enum SalienceAxis {
    Macro,
    Micro,
    Fork,
    Violation,
}

impl SalienceAxis {
    /// Human-readable static label for this axis.
    pub fn as_str(&self) -> &'static str {
        match self {
            Self::Macro => "Macro",
            Self::Micro => "Micro",
            Self::Fork => "Fork",
            Self::Violation => "Violation",
        }
    }

    fn rank(self) -> u8 {
        match self {
            Self::Violation => 0,
            Self::Macro => 1,
            Self::Micro => 2,
            Self::Fork => 3,
        }
    }
}

impl fmt::Display for SalienceAxis {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(self.as_str())
    }
}

/// Extracted salient span over observed token indices (`start..end`, half-open).
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct SalienceSpan {
    pub start: usize,
    pub end: usize,
    pub score: f32,
    pub axis: SalienceAxis,
}

impl SalienceSpan {
    /// Number of observed tokens covered by this span.
    pub fn len(&self) -> usize {
        self.end.saturating_sub(self.start)
    }

    /// Returns `true` if `start >= end`.
    pub fn is_empty(&self) -> bool {
        self.start >= self.end
    }
}

/// Minimal 4-scalar salience record stored per observed token.
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct TokenSalience {
    pub surprisal_bits: f32,
    pub entropy_bits: f32,
    pub fork_score: f32,
    pub violation_ratio: f32,
}

impl TokenSalience {
    const ZERO: Self = Self {
        surprisal_bits: 0.0_f32,
        entropy_bits: 0.0_f32,
        fork_score: 0.0_f32,
        violation_ratio: 0.0_f32,
    };
}

/// Stateful per-sequence tracker recording 4 salience scalars per token
/// and extracting non-overlapping salient token spans.
#[derive(Debug, Clone)]
pub struct SalienceTracker {
    config: SalienceConfig,
    records: Vec<TokenSalience>,
    /// Pre-allocated fallback scratch buffer used only when `config.topk > STACK_TOPK_CAP`.
    topk_scratch: Vec<f32>,
}

impl Default for SalienceTracker {
    fn default() -> Self {
        Self::with_default()
    }
}

impl SalienceTracker {
    /// Creates a new tracker with the given [`SalienceConfig`].
    pub fn new(config: SalienceConfig) -> Self {
        let scratch_len = if config.topk > STACK_TOPK_CAP {
            config.topk
        } else {
            0
        };
        Self {
            config,
            records: Vec::new(),
            topk_scratch: vec![f32::NEG_INFINITY; scratch_len],
        }
    }

    /// Creates a new tracker with [`SalienceConfig::default()`].
    pub fn with_default() -> Self {
        Self::new(SalienceConfig::default())
    }

    /// Clears all observed token records while retaining allocated capacity.
    pub fn reset(&mut self) {
        self.records.clear();
    }

    /// Number of observed tokens recorded so far.
    pub fn len(&self) -> usize {
        self.records.len()
    }

    /// Returns `true` if no tokens have been observed yet.
    pub fn is_empty(&self) -> bool {
        self.records.is_empty()
    }

    /// Returns a reference to the active [`SalienceConfig`].
    pub fn config(&self) -> &SalienceConfig {
        &self.config
    }

    /// Returns the recorded per-token salience scalars.
    pub fn records(&self) -> &[TokenSalience] {
        &self.records
    }

    /// Observes a single step's raw logits and the actual next token ID,
    /// computing and storing the 4 salience scalars with zero per-token heap allocations.
    pub fn observe_logits(&mut self, logits: &[f32], next_token_id: usize) {
        if logits.is_empty() {
            self.records.push(TokenSalience::ZERO);
            return;
        }

        let effective_k = self.config.topk.max(1).min(logits.len());
        let mut stack_top = [f32::NEG_INFINITY; STACK_TOPK_CAP];
        let top: &mut [f32] = if effective_k <= STACK_TOPK_CAP {
            &mut stack_top[..effective_k]
        } else {
            if self.topk_scratch.len() < effective_k {
                self.topk_scratch.resize(effective_k, f32::NEG_INFINITY);
            }
            let slice = &mut self.topk_scratch[..effective_k];
            slice.fill(f32::NEG_INFINITY);
            slice
        };

        // Pass 1: find maximum finite logit and Top-K finite logits in descending order.
        let mut threshold = f32::NEG_INFINITY;
        for &x in logits {
            if x > threshold && x.is_finite() {
                let mut i = effective_k - 1;
                while i > 0 && x > top[i - 1] {
                    top[i] = top[i - 1];
                    i -= 1;
                }
                top[i] = x;
                threshold = top[effective_k - 1];
            }
        }

        let max_logit = top[0];
        if !max_logit.is_finite() {
            self.records.push(TokenSalience::ZERO);
            return;
        }

        // Pass 2: numerically stable max-shifted partition function Z and weighted sum.
        let mut z = 0.0_f64;
        let mut weighted = 0.0_f64;
        for &x in logits {
            if x.is_finite() {
                let d = x - max_logit;
                if d > EXP_CUTOFF {
                    let e = f64::from(d.exp());
                    z += e;
                    weighted += e * f64::from(d);
                }
            }
        }

        if z <= 0.0_f64 || !z.is_finite() {
            self.records.push(TokenSalience::ZERO);
            return;
        }

        let ln_z = z.ln();
        let inv_ln2 = std::f64::consts::LOG2_E;

        let entropy_bits = (((ln_z - weighted / z) * inv_ln2).max(0.0_f64)) as f32;

        let surprisal_bits = match logits.get(next_token_id).copied() {
            Some(next_logit) if next_logit.is_finite() => {
                let s = ((f64::from(max_logit) - f64::from(next_logit)) + ln_z) * inv_ln2;
                if s.is_finite() {
                    s.clamp(0.0_f64, f64::from(f32::MAX)) as f32
                } else {
                    0.0_f32
                }
            }
            _ => 0.0_f32,
        };

        // Axis 2a: Bimodal & oligomodal Fork Score.
        let fork_score = if self.config.topk >= 2
            && effective_k >= 2
            && entropy_bits <= self.config.fork_max_entropy_bits
            && top[1].is_finite()
        {
            let p1 = prob_from_shifted(top[0] - max_logit, z);
            let p2 = prob_from_shifted(top[1] - max_logit, z);
            if (p2 as f32) >= self.config.fork_min_p2 {
                let m2 = p1 + p2;
                let f_bi = if m2 > 0.0_f64 {
                    m2.powf(f64::from(self.config.bimodal_power)) * binary_entropy_bits(p2 / m2)
                } else {
                    0.0_f64
                };

                let mut mk = 0.0_f64;
                for &t in top.iter() {
                    if t.is_finite() {
                        mk += prob_from_shifted(t - max_logit, z);
                    }
                }
                let f_oligo = if mk > 0.0_f64 && effective_k >= 2 {
                    let mut h_k = 0.0_f64;
                    for &t in top.iter() {
                        if t.is_finite() {
                            let q = prob_from_shifted(t - max_logit, z) / mk;
                            if q > 0.0_f64 {
                                h_k -= q * q.log2();
                            }
                        }
                    }
                    let denom = (effective_k as f64).log2();
                    mk.powf(f64::from(self.config.oligomodal_power)) * (h_k / denom)
                } else {
                    0.0_f64
                };

                f_bi.max(f_oligo).max(0.0_f64) as f32
            } else {
                0.0_f32
            }
        } else {
            0.0_f32
        };

        // Axis 2b: Violated-Expectation Ratio.
        let violation_excess = (surprisal_bits - self.config.violation_min_surprisal).max(0.0_f32);
        let violation_denom = entropy_bits.max(self.config.violation_entropy_floor);
        let violation_ratio = if violation_excess > 0.0_f32 && violation_denom > 0.0_f32 {
            violation_excess / violation_denom
        } else {
            0.0_f32
        };

        self.records.push(TokenSalience {
            surprisal_bits,
            entropy_bits,
            fork_score,
            violation_ratio,
        });
    }

    /// Extracts salient token spans across Macro, Micro, Fork, and Violation axes.
    pub fn extract_spans(&self) -> Vec<SalienceSpan> {
        let len = self.records.len();
        if len == 0 || self.config.max_candidates == 0 {
            return Vec::new();
        }

        let cfg = &self.config;

        // Prefix sums of surprisal_bits for O(1) flanking baseline queries.
        let mut surprisal_prefix = Vec::with_capacity(len + 1);
        surprisal_prefix.push(0.0_f64);
        let mut sorted_surprisal = Vec::with_capacity(len);
        let mut running = 0.0_f64;
        for rec in &self.records {
            let s = rec.surprisal_bits;
            running += f64::from(s);
            surprisal_prefix.push(running);
            sorted_surprisal.push(s);
        }

        sorted_surprisal.sort_unstable_by(f32::total_cmp);
        let median_surprisal = if len % 2 == 1 {
            sorted_surprisal[len / 2]
        } else {
            0.5_f32 * (sorted_surprisal[len / 2 - 1] + sorted_surprisal[len / 2])
        };
        let global_cap =
            (median_surprisal * cfg.cold_start_median_scale).max(cfg.cold_start_floor_bits);

        // Cold-start-safe excess surprisal and per-token expansion mask.
        let mut excess = Vec::with_capacity(len);
        let mut excess_prefix = Vec::with_capacity(len + 1);
        excess_prefix.push(0.0_f64);
        let mut active = Vec::with_capacity(len);
        let mut excess_running = 0.0_f64;

        for (t, rec) in self.records.iter().enumerate() {
            let l_start = t.saturating_sub(cfg.flank_outer);
            let l_end = t.saturating_sub(cfg.flank_inner);
            let l_mean = if l_end > l_start {
                Some(((surprisal_prefix[l_end] - surprisal_prefix[l_start]) / (l_end - l_start) as f64) as f32)
            } else {
                None
            };

            let r_start = t.saturating_add(cfg.flank_inner).min(len);
            let r_end = t.saturating_add(cfg.flank_outer).min(len);
            let r_mean = if r_end > r_start {
                Some(((surprisal_prefix[r_end] - surprisal_prefix[r_start]) / (r_end - r_start) as f64) as f32)
            } else {
                None
            };

            let flank_baseline = match (l_mean, r_mean) {
                (Some(l), Some(r)) => l.min(r),
                (Some(l), None) => l,
                (None, Some(r)) => r,
                (None, None) => global_cap,
            };
            let ambient = flank_baseline.min(global_cap);
            let ex = (rec.surprisal_bits - ambient).max(0.0_f32);
            excess.push(ex);
            excess_running += f64::from(ex);
            excess_prefix.push(excess_running);

            let is_active = ex >= cfg.expand_spike_bits
                || rec.fork_score >= cfg.expand_fork_floor
                || rec.violation_ratio >= cfg.expand_violation_floor;
            active.push(is_active);
        }

        let mut candidates = Vec::new();

        // Axis 1: Macro & Micro sliding window candidates.
        self.collect_window_candidates(
            &excess,
            &excess_prefix,
            &active,
            cfg.macro_window,
            cfg.macro_min_bits,
            SalienceAxis::Macro,
            &mut candidates,
        );
        self.collect_window_candidates(
            &excess,
            &excess_prefix,
            &active,
            cfg.micro_window,
            cfg.micro_min_bits,
            SalienceAxis::Micro,
            &mut candidates,
        );

        // Axis 2a: Fork point candidates.
        self.collect_point_candidates(
            &active,
            SalienceAxis::Fork,
            cfg.fork_threshold,
            |rec| rec.fork_score,
            &mut candidates,
        );

        // Axis 2b: Violated-expectation point candidates.
        self.collect_point_candidates(
            &active,
            SalienceAxis::Violation,
            cfg.violation_ratio_threshold,
            |rec| rec.violation_ratio,
            &mut candidates,
        );

        if candidates.is_empty() {
            return candidates;
        }

        // Merge adjacent / overlapping spans within `merge_adjacent_gap` up to `max_merge_tokens`.
        candidates.sort_unstable_by(|a, b| {
            a.start
                .cmp(&b.start)
                .then_with(|| a.end.cmp(&b.end))
                .then_with(|| b.score.total_cmp(&a.score))
        });

        let mut merged: Vec<SalienceSpan> = Vec::with_capacity(candidates.len());
        for cand in candidates {
            if let Some(last) = merged.last_mut() {
                let within_gap = cand.start <= last.end.saturating_add(cfg.merge_adjacent_gap);
                let new_start = last.start.min(cand.start);
                let new_end = last.end.max(cand.end);
                let new_len = new_end - new_start;
                if within_gap && new_len <= cfg.max_merge_tokens {
                    last.start = new_start;
                    last.end = new_end;
                    if cand.score > last.score {
                        last.score = cand.score;
                        last.axis = cand.axis;
                    }
                    continue;
                }
            }
            merged.push(cand);
        }

        // Sort by score descending (deterministic tie-break) and deduplicate overlapping spans.
        merged.sort_unstable_by(compare_spans_desc);

        let mut deduped = Vec::with_capacity(merged.len().min(cfg.max_candidates));
        for cand in merged {
            let is_dup = deduped
                .iter()
                .any(|kept| span_overlap_ratio(kept, &cand) >= cfg.dedup_overlap_ratio);
            if !is_dup {
                deduped.push(cand);
                if deduped.len() >= cfg.max_candidates {
                    break;
                }
            }
        }

        deduped
    }

    #[allow(clippy::too_many_arguments)]
    fn collect_window_candidates(
        &self,
        excess: &[f32],
        excess_prefix: &[f64],
        active: &[bool],
        window: usize,
        min_bits: f32,
        axis: SalienceAxis,
        out: &mut Vec<SalienceSpan>,
    ) {
        let len = excess.len();
        if window == 0 || len == 0 {
            return;
        }
        let w = window.min(len);
        let num_windows = len - w + 1;

        let mut qualifying: Vec<(usize, f32)> = Vec::new();
        for start in 0..num_windows {
            let sum = (excess_prefix[start + w] - excess_prefix[start]) as f32;
            if sum >= min_bits {
                qualifying.push((start, sum));
            }
        }

        if qualifying.is_empty() {
            return;
        }

        qualifying.sort_unstable_by(|a, b| b.1.total_cmp(&a.1).then_with(|| a.0.cmp(&b.0)));

        let mut covered = vec![false; len];
        for (win_start, score) in qualifying {
            let win_end = win_start + w;
            let peak_t = select_window_peak(excess, win_start, win_end);
            if covered[peak_t] {
                continue;
            }

            let (exp_start, exp_end) = self.expand_active_core(active, peak_t);
            let span = self.finalize_span(exp_start, exp_end, peak_t, score, axis, len);
            out.push(span);

            if active[peak_t] {
                covered[exp_start..exp_end].fill(true);
            } else {
                // Diffuse excess region without a single spike token: suppress the whole window.
                covered[win_start..win_end].fill(true);
            }
        }
    }

    fn collect_point_candidates(
        &self,
        active: &[bool],
        axis: SalienceAxis,
        threshold: f32,
        score_fn: impl Fn(&TokenSalience) -> f32,
        out: &mut Vec<SalienceSpan>,
    ) {
        let len = self.records.len();
        let mut peaks: Vec<(usize, f32)> = self
            .records
            .iter()
            .enumerate()
            .filter_map(|(t, rec)| {
                let s = score_fn(rec);
                if s >= threshold { Some((t, s)) } else { None }
            })
            .collect();

        if peaks.is_empty() {
            return;
        }

        peaks.sort_unstable_by(|a, b| b.1.total_cmp(&a.1).then_with(|| a.0.cmp(&b.0)));

        let mut covered = vec![false; len];
        for (peak_t, score) in peaks {
            if covered[peak_t] {
                continue;
            }

            let (exp_start, exp_end) = self.expand_active_core(active, peak_t);
            let span = self.finalize_span(exp_start, exp_end, peak_t, score, axis, len);
            out.push(span);

            covered[exp_start..exp_end].fill(true);
        }
    }

    fn expand_active_core(&self, active: &[bool], peak_t: usize) -> (usize, usize) {
        let len = active.len();
        let max_gap = self.config.expand_gap_bridge;

        let mut left = peak_t;
        let mut gap = 0usize;
        let mut scan = peak_t;
        while scan > 0 {
            scan -= 1;
            if active[scan] {
                left = scan;
                gap = 0;
            } else {
                gap += 1;
                if gap > max_gap {
                    break;
                }
            }
        }

        let mut right = peak_t;
        gap = 0;
        scan = peak_t;
        while scan + 1 < len {
            scan += 1;
            if active[scan] {
                right = scan;
                gap = 0;
            } else {
                gap += 1;
                if gap > max_gap {
                    break;
                }
            }
        }

        (left, right + 1)
    }

    fn finalize_span(
        &self,
        core_start: usize,
        core_end: usize,
        peak_t: usize,
        score: f32,
        axis: SalienceAxis,
        len: usize,
    ) -> SalienceSpan {
        let cfg = &self.config;

        let mut start = core_start.saturating_sub(cfg.context_pad_tokens);
        let mut end = core_end.saturating_add(cfg.context_pad_tokens).min(len);

        let min_len = cfg.min_span_tokens.min(len);
        if end - start < min_len {
            let deficit = min_len - (end - start);
            let pad_left = deficit / 2;
            let pad_right = deficit - pad_left;
            start = start.saturating_sub(pad_left);
            end = (end + pad_right).min(len);
            if end - start < min_len {
                if start == 0 {
                    end = (start + min_len).min(len);
                } else {
                    start = end.saturating_sub(min_len);
                }
            }
        }

        if cfg.max_span_tokens > 0 && end - start > cfg.max_span_tokens {
            let max_len = cfg.max_span_tokens.max(1);
            let half = max_len / 2;
            let mut new_start = peak_t.saturating_sub(half);
            let mut new_end = new_start.saturating_add(max_len);
            if new_end > end {
                new_end = end;
                new_start = new_end.saturating_sub(max_len);
            }
            if new_start < start {
                new_start = start;
                new_end = (new_start + max_len).min(end);
            }
            start = new_start;
            end = new_end;
        }

        SalienceSpan {
            start,
            end,
            score,
            axis,
        }
    }
}

#[inline]
fn prob_from_shifted(shifted_logit: f32, z: f64) -> f64 {
    if shifted_logit > EXP_CUTOFF {
        f64::from(shifted_logit.exp()) / z
    } else {
        0.0_f64
    }
}

#[inline]
fn binary_entropy_bits(q: f64) -> f64 {
    if q <= 0.0_f64 || q >= 1.0_f64 {
        0.0_f64
    } else {
        -q * q.log2() - (1.0_f64 - q) * (1.0_f64 - q).log2()
    }
}

fn select_window_peak(excess: &[f32], win_start: usize, win_end: usize) -> usize {
    let mut sum_w = 0.0_f64;
    let mut weighted_pos = 0.0_f64;
    let mut max_ex = f32::NEG_INFINITY;

    for (offset, &ex) in excess[win_start..win_end].iter().enumerate() {
        let t = win_start + offset;
        if ex > max_ex {
            max_ex = ex;
        }
        let w = f64::from(ex);
        sum_w += w;
        weighted_pos += w * (t as f64);
    }

    let centroid = if sum_w > 0.0_f64 {
        weighted_pos / sum_w
    } else {
        0.5_f64 * ((win_start + win_end - 1) as f64)
    };

    let mut best_t = win_start;
    let mut best_dist = f64::INFINITY;
    let tol = 1e-5_f32;
    for (offset, &ex) in excess[win_start..win_end].iter().enumerate() {
        if ex + tol >= max_ex {
            let t = win_start + offset;
            let dist = ((t as f64) - centroid).abs();
            if dist < best_dist {
                best_dist = dist;
                best_t = t;
            }
        }
    }
    best_t
}

fn span_overlap_ratio(a: &SalienceSpan, b: &SalienceSpan) -> f32 {
    let inter = a.end.min(b.end).saturating_sub(a.start.max(b.start));
    if inter == 0 {
        return 0.0_f32;
    }
    let min_len = a.len().min(b.len());
    if min_len == 0 {
        0.0_f32
    } else {
        (inter as f32) / (min_len as f32)
    }
}

fn compare_spans_desc(a: &SalienceSpan, b: &SalienceSpan) -> Ordering {
    b.score
        .total_cmp(&a.score)
        .then_with(|| a.start.cmp(&b.start))
        .then_with(|| a.end.cmp(&b.end))
        .then_with(|| a.axis.rank().cmp(&b.axis.rank()))
}

#[cfg(test)]
mod tests {
    use std::time::Instant;

    use super::*;

    /// Synthesizes a logit vector whose softmax produces `peaks` with exact
    /// probabilities and spreads the remaining probability mass uniformly over
    /// all other tokens. Adds a constant shift to test max-shift invariance.
    fn make_logits_from_probs(vocab: usize, peaks: &[(usize, f32)], shift: f32) -> Vec<f32> {
        let mut peak_sum = 0.0_f64;
        for &(_, p) in peaks {
            peak_sum += f64::from(p);
        }
        let rem_count = vocab.saturating_sub(peaks.len());
        let bg_prob = if rem_count > 0 {
            ((1.0_f64 - peak_sum).max(1e-12_f64)) / (rem_count as f64)
        } else {
            1e-12_f64
        };
        let bg_logit = (bg_prob.ln() as f32) + shift;
        let mut logits = vec![bg_logit; vocab];
        for &(tok, p) in peaks {
            logits[tok] = (f64::from(p).max(1e-12_f64).ln() as f32) + shift;
        }
        logits
    }

    /// Synthesizes a uniform high-entropy distribution over `support` tokens.
    fn make_uniform_support_logits(vocab: usize, support: usize, shift: f32) -> Vec<f32> {
        let p = (1.0_f64 / (support as f64)) as f32;
        let mut logits = vec![-40.0_f32 + shift; vocab];
        let peak_logit = (f64::from(p).ln() as f32) + shift;
        for slot in logits.iter_mut().take(support.min(vocab)) {
            *slot = peak_logit;
        }
        logits
    }

    #[test]
    fn boilerplate_produces_zero_spans() {
        let vocab = 256;
        let logits = make_logits_from_probs(vocab, &[(0, 0.99_f32)], 5.0_f32);
        let mut tracker = SalienceTracker::with_default();

        for _ in 0..128 {
            tracker.observe_logits(&logits, 0);
        }

        assert_eq!(tracker.len(), 128);
        for rec in tracker.records() {
            assert!(rec.surprisal_bits < 0.05_f32, "surprisal={}", rec.surprisal_bits);
            assert_eq!(rec.fork_score, 0.0_f32);
            assert_eq!(rec.violation_ratio, 0.0_f32);
        }

        let spans = tracker.extract_spans();
        assert!(spans.is_empty(), "expected 0 spans for boilerplate, got {spans:?}");
    }

    #[test]
    fn isolated_high_entropy_span_extracted_by_axis1() {
        let vocab = 256;
        let boilerplate = make_logits_from_probs(vocab, &[(0, 0.98_f32)], 2.0_f32);
        // Uniform over 64 tokens -> ~6.0 bits entropy & surprisal; low fork/violation.
        let uuid_logits = make_uniform_support_logits(vocab, 64, 2.0_f32);

        // (a) 16-token UUID-like span -> Macro axis.
        let mut tracker = SalienceTracker::with_default();
        for t in 0..160 {
            if (70..86).contains(&t) {
                tracker.observe_logits(&uuid_logits, t % 64);
            } else {
                tracker.observe_logits(&boilerplate, 0);
            }
        }

        let spans = tracker.extract_spans();
        assert!(!spans.is_empty(), "expected UUID span to be extracted");
        let top = &spans[0];
        assert!(
            matches!(top.axis, SalienceAxis::Macro | SalienceAxis::Micro),
            "expected Axis 1 (Macro/Micro), got {:?}",
            top.axis
        );
        assert!(
            top.start <= 70 && top.end >= 86,
            "extracted span {:?} did not cover 70..86",
            top
        );
        assert!(
            top.start >= 64 && top.end <= 92,
            "extracted span {:?} was unexpectedly wide",
            top
        );

        // (b) Short 3-token high-entropy code (~16.5 excess bits: >= micro 10.0, < macro 18.0) -> Micro axis.
        let mut short_tracker = SalienceTracker::with_default();
        for t in 0..128 {
            if (60..63).contains(&t) {
                short_tracker.observe_logits(&uuid_logits, t % 64);
            } else {
                short_tracker.observe_logits(&boilerplate, 0);
            }
        }
        let short_spans = short_tracker.extract_spans();
        assert_eq!(short_spans.len(), 1, "expected 1 micro span, got {short_spans:?}");
        assert_eq!(short_spans[0].axis, SalienceAxis::Micro);
        assert!(short_spans[0].start <= 60 && short_spans[0].end >= 63);
    }

    #[test]
    fn bimodal_fork_detected_by_axis2a() {
        let vocab = 256;
        let boilerplate = make_logits_from_probs(vocab, &[(0, 0.99_f32)], 0.0_f32);
        let fork_logits =
            make_logits_from_probs(vocab, &[(0, 0.52_f32), (1, 0.46_f32)], 3.0_f32);

        let mut tracker = SalienceTracker::with_default();
        for t in 0..128 {
            if t == 64 {
                tracker.observe_logits(&fork_logits, 0);
            } else {
                tracker.observe_logits(&boilerplate, 0);
            }
        }

        let rec = tracker.records()[64];
        assert!(
            rec.fork_score > 0.90_f32,
            "expected bimodal fork_score > 0.90, got {}",
            rec.fork_score
        );
        assert_eq!(rec.violation_ratio, 0.0_f32);

        let spans = tracker.extract_spans();
        assert_eq!(spans.len(), 1, "expected 1 fork span, got {spans:?}");
        assert_eq!(spans[0].axis, SalienceAxis::Fork);
        assert!(spans[0].start <= 64 && spans[0].end > 64);
    }

    #[test]
    fn single_token_betrayal_detected_by_axis2b() {
        let vocab = 256;
        // Confident low-entropy prediction: p(0) = 0.995, remaining 0.005 over 255 tokens (~1.96e-5 each).
        let confident = make_logits_from_probs(vocab, &[(0, 0.995_f32)], -1.0_f32);

        let mut tracker = SalienceTracker::with_default();
        for t in 0..128 {
            let next_tok = if t == 64 { 42 } else { 0 };
            tracker.observe_logits(&confident, next_tok);
        }

        let rec = tracker.records()[64];
        assert!(
            rec.surprisal_bits > 14.0_f32,
            "expected high betrayal surprisal, got {}",
            rec.surprisal_bits
        );
        assert!(
            rec.violation_ratio >= tracker.config().violation_ratio_threshold,
            "expected violation_ratio >= 8.0, got {}",
            rec.violation_ratio
        );

        let spans = tracker.extract_spans();
        assert_eq!(spans.len(), 1, "expected 1 violation span, got {spans:?}");
        assert_eq!(spans[0].axis, SalienceAxis::Violation);
        assert!(spans[0].start <= 64 && spans[0].end > 64);
    }

    #[test]
    fn cold_start_salient_span_at_document_start_not_suppressed() {
        let vocab = 256;
        let boilerplate = make_logits_from_probs(vocab, &[(0, 0.98_f32)], 1.0_f32);
        let salient_logits = make_uniform_support_logits(vocab, 64, 1.0_f32);

        let mut tracker = SalienceTracker::with_default();
        for t in 0..128 {
            if t < 12 {
                tracker.observe_logits(&salient_logits, t % 64);
            } else {
                tracker.observe_logits(&boilerplate, 0);
            }
        }

        let spans = tracker.extract_spans();
        assert!(
            !spans.is_empty(),
            "cold-start salient span at t=0..12 must not be suppressed"
        );
        assert!(
            spans.iter().any(|s| s.start == 0 && s.end >= 12),
            "expected span starting at 0 covering 0..12, got {spans:?}"
        );
    }

    #[test]
    fn micro_benchmark_seq512_vocab16384() {
        const SEQ_LEN: usize = 512;
        const VOCAB: usize = 16_384;

        let boilerplate = make_logits_from_probs(VOCAB, &[(10, 0.99_f32)], 0.0_f32);
        let uuid_logits = make_uniform_support_logits(VOCAB, 64, 0.0_f32);
        let fork_logits =
            make_logits_from_probs(VOCAB, &[(10, 0.52_f32), (20, 0.46_f32)], 0.0_f32);

        let mut tracker = SalienceTracker::with_default();

        let t_obs = Instant::now();
        for t in 0..SEQ_LEN {
            if (100..112).contains(&t) {
                tracker.observe_logits(&uuid_logits, t % 64);
            } else if t == 256 {
                tracker.observe_logits(&fork_logits, 10);
            } else if t == 384 {
                tracker.observe_logits(&boilerplate, 999);
            } else {
                tracker.observe_logits(&boilerplate, 10);
            }
        }
        let obs_elapsed = t_obs.elapsed();

        let t_ext = Instant::now();
        let spans = tracker.extract_spans();
        let ext_elapsed = t_ext.elapsed();

        let per_tok_us = (obs_elapsed.as_secs_f64() * 1e6_f64) / (SEQ_LEN as f64);
        let obs_total_ms = obs_elapsed.as_secs_f64() * 1e3_f64;
        let ext_total_us = ext_elapsed.as_secs_f64() * 1e6_f64;

        eprintln!(
            "[salience bench] seq_len={SEQ_LEN} vocab={VOCAB} | observe_logits: total={obs_total_ms:.2} ms ({per_tok_us:.1} us/tok) | extract_spans: {ext_total_us:.1} us | spans={}",
            spans.len()
        );

        assert_eq!(tracker.len(), SEQ_LEN);
        assert!(
            spans.len() >= 3,
            "expected UUID + Fork + Violation spans, got {spans:?}"
        );
    }

    #[test]
    fn edge_cases_and_oligomodal_fork() {
        // Empty tracker & empty / non-finite / out-of-bounds logits.
        let mut tracker = SalienceTracker::with_default();
        assert!(tracker.is_empty());
        assert!(tracker.extract_spans().is_empty());

        tracker.observe_logits(&[], 0);
        tracker.observe_logits(&[f32::NAN, f32::INFINITY, f32::NEG_INFINITY], 0);
        tracker.observe_logits(&[1.0_f32, 2.0_f32, 3.0_f32], 99);
        tracker.observe_logits(&[1e30_f32, -1e30_f32, 1e30_f32], 0);
        assert_eq!(tracker.len(), 4);
        for rec in tracker.records() {
            assert!(rec.surprisal_bits.is_finite());
            assert!(rec.entropy_bits.is_finite());
            assert!(rec.fork_score.is_finite());
            assert!(rec.violation_ratio.is_finite());
        }

        tracker.reset();
        assert!(tracker.is_empty());

        // Oligomodal fork (4 competing branches at 0.24 each) & topk < 2 guard.
        let oligo = make_logits_from_probs(
            128,
            &[(0, 0.24_f32), (1, 0.24_f32), (2, 0.24_f32), (3, 0.24_f32)],
            0.0_f32,
        );
        tracker.observe_logits(&oligo, 0);
        assert!(
            tracker.records()[0].fork_score > 0.85_f32,
            "expected oligomodal fork_score > 0.85, got {}",
            tracker.records()[0].fork_score
        );

        let mut no_fork = SalienceTracker::new(SalienceConfig {
            topk: 1,
            ..SalienceConfig::default()
        });
        no_fork.observe_logits(&oligo, 0);
        assert_eq!(no_fork.records()[0].fork_score, 0.0_f32);

        // Display / as_str / serde round-trip.
        assert_eq!(SalienceAxis::Macro.to_string(), "Macro");
        assert_eq!(SalienceAxis::Micro.as_str(), "Micro");
        assert_eq!(SalienceAxis::Fork.to_string(), "Fork");
        assert_eq!(SalienceAxis::Violation.as_str(), "Violation");

        let span = SalienceSpan {
            start: 10,
            end: 20,
            score: 12.5_f32,
            axis: SalienceAxis::Micro,
        };
        let json = serde_json::to_string(&span).expect("serialize span");
        let parsed: SalienceSpan = serde_json::from_str(&json).expect("deserialize span");
        assert_eq!(parsed, span);
        assert_eq!(span.len(), 10);
        assert!(!span.is_empty());
    }
}
