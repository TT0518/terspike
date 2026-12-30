//! Fast CPU inference engine ([`FastPackedSpikingRwkv`]) and layer-wise 1-token CPU profiler
//! ([`CpuStepProfile`], [`CpuProfileAccumulator`]).
//!
//! Converts a loaded [`PackedSpikingRwkv`] at load time into SIMD + column-major event-driven +
//! fixed thread-pool kernels from `snn_kernels::cpu_fast`, reusing pre-allocated per-token
//! scratch buffers to avoid heap allocations inside the layer loop.

use std::fmt::Write as _;
use std::sync::Mutex;
use std::time::Instant;

use serde::{Deserialize, Serialize};
use snn_kernels::cpu_fast::{
    CpuThreadPool, FastColMajorBitLinear, FastInt8BitLinear, FastLmHeadF32, FastLmHeadInt8,
    active_simd_isa,
};

use crate::hybrid_swa::FastSwaTimeMix;
use crate::hybrid_ttt::FastTttTimeMix;
use crate::{
    CpuLayerNorm, CpuLinear, DecayDiagnosticsReport, PackedBlockTimeMix, PackedContProj,
    PackedDynamicDecay, PackedMemoryReport, PackedRwkvLayerState, PackedRwkvState,
    PackedSpikeProj, PackedSpikingRwkv, PackedTimeMixState, SpikingRwkvConfig,
    build_decay_diagnostics_report, lif_step_scalar, mix_vec_into, sigmoid_f32,
};

// ============================================================================
// Layer-Wise 1-Token CPU Profiler
// ============================================================================

/// Per-token (or mean per-token) breakdown of 1-token CPU inference latency in microseconds.
#[derive(Clone, Copy, Debug, Default, PartialEq, Serialize, Deserialize)]
pub struct CpuStepProfile {
    /// `BitLinear` spike-input projections (`time_mix.o_proj`, `channel_mix.v_proj`).
    pub bit_linear_us: f64,
    /// `Int8BitLinear` continuous-input projections (`time_mix.{r,k,v}_proj`, `channel_mix.{k,r}_proj`).
    pub int8_bit_linear_us: f64,
    /// LIF neuron membrane update & firing in TimeMix and ChannelMix.
    pub lif_us: f64,
    /// RWKV token-shift mix, optional dynamic decay LoRA, state decay/update, and sigmoid gating.
    pub rwkv_state_us: f64,
    /// Grafted GQA Sliding Window Attention (RoPE + ring KV cache + q/k/v/o projections).
    #[serde(default)]
    pub swa_us: f64,
    /// Grafted Multi-Head TTT-Linear (Sherman-Morrison fast-weight update + projections + norm).
    #[serde(default)]
    pub ttt_us: f64,
    /// Output vocabulary `lm_head` projection (both tied and untied).
    pub lm_head_us: f64,
    /// Embedding lookup, `LayerNorm`s, and remaining step/sampling overhead.
    pub other_us: f64,
}

impl CpuStepProfile {
    /// Returns the total latency across all categories in microseconds.
    #[inline]
    pub fn total_us(&self) -> f64 {
        self.bit_linear_us
            + self.int8_bit_linear_us
            + self.lif_us
            + self.rwkv_state_us
            + self.swa_us
            + self.ttt_us
            + self.lm_head_us
            + self.other_us
    }

    /// Returns effective throughput in tokens/sec (`1e6 / total_us`), or `0.0` if `total_us <= 0`.
    #[inline]
    pub fn tokens_per_sec(&self) -> f64 {
        let total = self.total_us();
        if total > 0.0 { 1e6 / total } else { 0.0 }
    }

    /// Accumulates another [`CpuStepProfile`] into `self`.
    #[inline]
    pub fn add_assign(&mut self, other: &CpuStepProfile) {
        self.bit_linear_us += other.bit_linear_us;
        self.int8_bit_linear_us += other.int8_bit_linear_us;
        self.lif_us += other.lif_us;
        self.rwkv_state_us += other.rwkv_state_us;
        self.swa_us += other.swa_us;
        self.ttt_us += other.ttt_us;
        self.lm_head_us += other.lm_head_us;
        self.other_us += other.other_us;
    }
}

/// Accumulator for layer-wise 1-token CPU profiling across prefill and generation tokens.
#[derive(Clone, Debug, Default, PartialEq, Serialize, Deserialize)]
pub struct CpuProfileAccumulator {
    /// Total number of profiled forward steps (tokens).
    pub tokens: usize,
    /// Cumulative microseconds spent in each category across all `tokens`.
    pub total: CpuStepProfile,
}

impl CpuProfileAccumulator {
    /// Creates an empty [`CpuProfileAccumulator`].
    pub fn new() -> Self {
        Self::default()
    }

    /// Records a single token's [`CpuStepProfile`] into the accumulator.
    #[inline]
    pub fn record_step(&mut self, step: CpuStepProfile) {
        self.tokens += 1;
        self.total.add_assign(&step);
    }

    /// Adds external overhead (e.g. sampling / repetition penalty) into `other_us` without
    /// incrementing the token counter.
    #[inline]
    pub fn add_other_us(&mut self, us: f64) {
        if us > 0.0 && us.is_finite() {
            self.total.other_us += us;
        }
    }

    /// Returns the mean per-token [`CpuStepProfile`] across all recorded tokens.
    pub fn mean_step(&self) -> CpuStepProfile {
        if self.tokens == 0 {
            return CpuStepProfile::default();
        }
        let inv = 1.0 / (self.tokens as f64);
        CpuStepProfile {
            bit_linear_us: self.total.bit_linear_us * inv,
            int8_bit_linear_us: self.total.int8_bit_linear_us * inv,
            lif_us: self.total.lif_us * inv,
            rwkv_state_us: self.total.rwkv_state_us * inv,
            swa_us: self.total.swa_us * inv,
            ttt_us: self.total.ttt_us * inv,
            lm_head_us: self.total.lm_head_us * inv,
            other_us: self.total.other_us * inv,
        }
    }

    /// Returns cumulative profiled time across all tokens in microseconds.
    #[inline]
    pub fn total_us(&self) -> f64 {
        self.total.total_us()
    }

    /// Returns mean latency per token in microseconds.
    #[inline]
    pub fn mean_total_us(&self) -> f64 {
        self.mean_step().total_us()
    }

    /// Returns mean throughput in tokens/sec (`1e6 / mean_total_us`).
    #[inline]
    pub fn tokens_per_sec(&self) -> f64 {
        self.mean_step().tokens_per_sec()
    }

    /// Formats a clean Markdown/ASCII profiling breakdown table showing mean `us/tok`,
    /// `%` share of total, total `us/tok`, and effective `tok/s`.
    pub fn format_table(&self, label: &str) -> String {
        let mean = self.mean_step();
        let total = mean.total_us();
        let pct = |v: f64| -> f64 {
            if total > 0.0 {
                (v / total) * 100.0
            } else {
                0.0
            }
        };

        let mut out = String::new();
        let _ = writeln!(
            out,
            "=== CPU 1-Token Profile ({label}, {} tokens) ===",
            self.tokens
        );
        let _ = writeln!(out, "| Category            |  Mean (us/tok) |  Share |");
        let _ = writeln!(out, "|---------------------|---------------:|-------:|");
        let mut rows: Vec<(&str, f64)> = vec![
            ("BitLinear (spike)", mean.bit_linear_us),
            ("Int8BitLinear", mean.int8_bit_linear_us),
            ("LIF", mean.lif_us),
            ("RwkvState", mean.rwkv_state_us),
        ];
        if mean.swa_us > 0.0 {
            rows.push(("SWA (GQA+RoPE)", mean.swa_us));
        }
        if mean.ttt_us > 0.0 {
            rows.push(("TTT-Linear", mean.ttt_us));
        }
        rows.push(("LM Head", mean.lm_head_us));
        rows.push(("Other (LN/embed)", mean.other_us));
        for (name, us) in rows {
            let _ = writeln!(out, "| {:<19} | {:>14.2} | {:>5.1}% |", name, us, pct(us));
        }
        let _ = writeln!(out, "|---------------------|---------------:|-------:|");
        let _ = writeln!(out, "| {:<19} | {:>14.2} | {:>5.1}% |", "Total", total, 100.0);
        let _ = writeln!(
            out,
            "Throughput (profiled): {:.2} tok/s ({:.2} ms/tok)",
            mean.tokens_per_sec(),
            total / 1000.0
        );
        out
    }
}

// ============================================================================
// FastPackedSpikingRwkv: Column-Major Event-Driven + SIMD + ThreadPool Engine
// ============================================================================

#[derive(Debug)]
enum FastSpikeProj {
    Bit(FastColMajorBitLinear),
    Dense {
        linear: FastLmHeadF32,
        bias: Option<Vec<f32>>,
    },
}

impl FastSpikeProj {
    fn from_packed(proj: &PackedSpikeProj) -> Self {
        match proj {
            PackedSpikeProj::Bit(b) => Self::Bit(FastColMajorBitLinear::from_packed_parts(
                b.d_in(),
                b.d_out(),
                b.words_per_col(),
                b.gamma(),
                b.pos_masks(),
                b.neg_masks(),
            )),
            PackedSpikeProj::Dense(lin) => Self::Dense {
                linear: FastLmHeadF32::from_col_major_linear(&lin.weight, lin.d_in, lin.d_out),
                bias: lin.bias.clone(),
            },
        }
    }

    fn forward_spikes_into(
        &self,
        spikes: &[f32],
        max_spike_level: u32,
        bipolar: bool,
        out: &mut [f32],
        pool: &CpuThreadPool,
    ) {
        match self {
            Self::Bit(fast) => {
                fast.forward_spikes_into(spikes, max_spike_level, bipolar, out, Some(pool));
            }
            Self::Dense { linear, bias } => {
                linear.forward_into(spikes, out, Some(pool));
                if let Some(b) = bias {
                    for (dst, &bv) in out.iter_mut().zip(b.iter()) {
                        *dst += bv;
                    }
                }
            }
        }
    }

    fn weight_bytes(&self) -> usize {
        match self {
            Self::Bit(fast) => fast.weight_bytes(),
            Self::Dense { linear, bias } => {
                linear.weight_bytes()
                    + bias.as_ref().map_or(0, |b| b.len() * std::mem::size_of::<f32>())
            }
        }
    }
}

#[derive(Debug)]
enum FastContProj {
    Int8Bit(FastInt8BitLinear),
    Dense {
        linear: FastLmHeadF32,
        bias: Option<Vec<f32>>,
    },
}

impl FastContProj {
    fn from_packed(proj: &PackedContProj) -> Self {
        match proj {
            PackedContProj::Int8Bit(b) => Self::Int8Bit(FastInt8BitLinear::from_packed_parts(
                b.d_in(),
                b.d_out(),
                b.words_per_col(),
                b.gamma(),
                b.pos_masks(),
                b.neg_masks(),
            )),
            PackedContProj::Dense(lin) => Self::Dense {
                linear: FastLmHeadF32::from_col_major_linear(&lin.weight, lin.d_in, lin.d_out),
                bias: lin.bias.clone(),
            },
        }
    }

    fn forward_into(&self, x: &[f32], out: &mut [f32], pool: &CpuThreadPool) {
        match self {
            Self::Int8Bit(fast) => {
                fast.forward_into(x, out, Some(pool));
            }
            Self::Dense { linear, bias } => {
                linear.forward_into(x, out, Some(pool));
                if let Some(b) = bias {
                    for (dst, &bv) in out.iter_mut().zip(b.iter()) {
                        *dst += bv;
                    }
                }
            }
        }
    }

    fn weight_bytes(&self) -> usize {
        match self {
            Self::Int8Bit(fast) => fast.weight_bytes(),
            Self::Dense { linear, bias } => {
                linear.weight_bytes()
                    + bias.as_ref().map_or(0, |b| b.len() * std::mem::size_of::<f32>())
            }
        }
    }
}

#[derive(Debug)]
enum FastLmHead {
    F32 {
        head: FastLmHeadF32,
        bias: Option<Vec<f32>>,
    },
    Int8 {
        head: FastLmHeadInt8,
        bias: Option<Vec<f32>>,
    },
}

impl FastLmHead {
    fn from_tied(
        embed_weight: &[f32],
        vocab_size: usize,
        d_model: usize,
        lm_head_int8: bool,
    ) -> Self {
        if lm_head_int8 {
            Self::Int8 {
                head: FastLmHeadInt8::from_row_major(embed_weight, vocab_size, d_model),
                bias: None,
            }
        } else {
            Self::F32 {
                head: FastLmHeadF32::from_row_major(embed_weight, vocab_size, d_model),
                bias: None,
            }
        }
    }

    fn from_untied(lin: &CpuLinear, lm_head_int8: bool) -> Self {
        if lm_head_int8 {
            Self::Int8 {
                head: FastLmHeadInt8::from_col_major_linear(&lin.weight, lin.d_in, lin.d_out),
                bias: lin.bias.clone(),
            }
        } else {
            Self::F32 {
                head: FastLmHeadF32::from_col_major_linear(&lin.weight, lin.d_in, lin.d_out),
                bias: lin.bias.clone(),
            }
        }
    }

    fn forward_into(&self, x: &[f32], out: &mut [f32], pool: &CpuThreadPool) {
        match self {
            Self::F32 { head, bias } => {
                head.forward_into(x, out, Some(pool));
                if let Some(b) = bias {
                    for (dst, &bv) in out.iter_mut().zip(b.iter()) {
                        *dst += bv;
                    }
                }
            }
            Self::Int8 { head, bias } => {
                head.forward_into(x, out, Some(pool));
                if let Some(b) = bias {
                    for (dst, &bv) in out.iter_mut().zip(b.iter()) {
                        *dst += bv;
                    }
                }
            }
        }
    }

    #[inline]
    fn is_int8(&self) -> bool {
        matches!(self, Self::Int8 { .. })
    }

    fn weight_bytes(&self) -> usize {
        match self {
            Self::F32 { head, bias } => {
                head.weight_bytes()
                    + bias.as_ref().map_or(0, |b| b.len() * std::mem::size_of::<f32>())
            }
            Self::Int8 { head, bias } => {
                head.weight_bytes()
                    + bias.as_ref().map_or(0, |b| b.len() * std::mem::size_of::<f32>())
            }
        }
    }
}

#[derive(Debug)]
struct FastDynamicDecay {
    time_decay_raw: Vec<f32>,
    time_mix_w: Vec<f32>,
    decay_w1: FastLmHeadF32,
    decay_w1_bias: Option<Vec<f32>>,
    decay_w2: FastLmHeadF32,
    decay_w2_bias: Option<Vec<f32>>,
}

impl FastDynamicDecay {
    fn from_packed(dd: &PackedDynamicDecay) -> Self {
        Self {
            time_decay_raw: dd.time_decay_raw.clone(),
            time_mix_w: dd.time_mix_w.clone(),
            decay_w1: FastLmHeadF32::from_col_major_linear(
                &dd.decay_w1.weight,
                dd.decay_w1.d_in,
                dd.decay_w1.d_out,
            ),
            decay_w1_bias: dd.decay_w1.bias.clone(),
            decay_w2: FastLmHeadF32::from_col_major_linear(
                &dd.decay_w2.weight,
                dd.decay_w2.d_in,
                dd.decay_w2.d_out,
            ),
            decay_w2_bias: dd.decay_w2.bias.clone(),
        }
    }

    #[allow(clippy::too_many_arguments)]
    fn step_decay_and_scale_into(
        &self,
        h1: &[f32],
        prev_x: &[f32],
        xw: &mut [f32],
        h_lora: &mut [f32],
        delta_w: &mut [f32],
        decay_out: &mut [f32],
        scale_out: &mut [f32],
    ) {
        mix_vec_into(h1, prev_x, &self.time_mix_w, xw);
        self.decay_w1.forward_into(xw, h_lora, None);
        if let Some(b) = &self.decay_w1_bias {
            for (v, &bv) in h_lora.iter_mut().zip(b.iter()) {
                *v += bv;
            }
        }
        for v in h_lora.iter_mut() {
            *v = v.tanh();
        }
        self.decay_w2.forward_into(h_lora, delta_w, None);
        if let Some(b) = &self.decay_w2_bias {
            for (v, &bv) in delta_w.iter_mut().zip(b.iter()) {
                *v += bv;
            }
        }
        for (((&base_w, &dw), d_dst), s_dst) in self
            .time_decay_raw
            .iter()
            .zip(delta_w.iter())
            .zip(decay_out.iter_mut())
            .zip(scale_out.iter_mut())
        {
            let w = (base_w + dw).clamp(-8.0_f32, 2.0_f32);
            let d = (-w.exp()).exp();
            let s = (1.0_f32 - d * d).max(1e-6_f32).sqrt();
            *d_dst = d;
            *s_dst = s;
        }
    }
}

#[derive(Debug)]
struct FastTimeMix {
    time_decay: Vec<f32>,
    state_norm_scale: Vec<f32>,
    time_mix_r: Vec<f32>,
    time_mix_k: Vec<f32>,
    time_mix_v: Vec<f32>,
    dynamic_decay: Option<FastDynamicDecay>,
    r_proj: FastContProj,
    k_proj: FastContProj,
    v_proj: FastContProj,
    o_proj: FastSpikeProj,
}

#[derive(Debug)]
struct FastChannelMix {
    time_mix_k: Vec<f32>,
    time_mix_r: Vec<f32>,
    k_proj: FastContProj,
    r_proj: FastContProj,
    v_proj: FastSpikeProj,
}

#[derive(Debug)]
enum FastBlockTimeMix {
    Rwkv(Box<FastTimeMix>),
    Swa(FastSwaTimeMix),
    Ttt(FastTttTimeMix),
}

#[derive(Debug)]
struct FastRwkvBlock {
    ln1: CpuLayerNorm,
    time_mix: FastBlockTimeMix,
    ln2: CpuLayerNorm,
    channel_mix: FastChannelMix,
}

#[derive(Debug)]
struct FastScratch {
    x: Vec<f32>,
    h: Vec<f32>,
    xr: Vec<f32>,
    xk: Vec<f32>,
    xv: Vec<f32>,
    r_raw: Vec<f32>,
    k_raw: Vec<f32>,
    v_buf: Vec<f32>,
    lif_in: Vec<f32>,
    time_spikes: Vec<f32>,
    o_out: Vec<f32>,
    k_ffn: Vec<f32>,
    chan_spikes: Vec<f32>,
    kv_out: Vec<f32>,
    r_ch: Vec<f32>,
    xw: Vec<f32>,
    h_lora: Vec<f32>,
    delta_w: Vec<f32>,
    dyn_decay: Vec<f32>,
    dyn_scale: Vec<f32>,
    // Hybrid SWA scratch (allocated only when swa_layers non-empty)
    swa_q: Vec<f32>,
    swa_k: Vec<f32>,
    swa_v: Vec<f32>,
    swa_scores: Vec<f32>,
    swa_ctx: Vec<f32>,
    // Hybrid TTT scratch (allocated only when ttt_layers non-empty)
    ttt_q: Vec<f32>,
    ttt_k: Vec<f32>,
    ttt_v: Vec<f32>,
    ttt_gate: Vec<f32>,
    ttt_pred: Vec<f32>,
    ttt_u: Vec<f32>,
    ttt_o_raw: Vec<f32>,
    ttt_o_norm: Vec<f32>,
}

impl FastScratch {
    fn new(cfg: &SpikingRwkvConfig) -> Self {
        let d_model = cfg.d_model;
        let max_d_ffn = cfg.max_d_ffn();
        let dyn_d = if cfg.use_dynamic_decay { d_model } else { 0 };
        let dyn_r = if cfg.use_dynamic_decay {
            cfg.decay_lora_rank
        } else {
            0
        };
        let has_swa = !cfg.hybrid.swa_layers.is_empty();
        let swa_kv_dim = if has_swa {
            cfg.hybrid.swa_kv_heads * (d_model / cfg.hybrid.swa_q_heads)
        } else {
            0
        };
        let swa_win = if has_swa { cfg.hybrid.swa_window } else { 0 };
        let has_ttt = !cfg.hybrid.ttt_layers.is_empty();
        let ttt_heads = if has_ttt { cfg.hybrid.ttt_heads } else { 0 };
        let ttt_hd = if has_ttt {
            d_model / cfg.hybrid.ttt_heads
        } else {
            0
        };
        Self {
            x: vec![0.0; d_model],
            h: vec![0.0; d_model],
            xr: vec![0.0; d_model],
            xk: vec![0.0; d_model],
            xv: vec![0.0; d_model],
            r_raw: vec![0.0; d_model],
            k_raw: vec![0.0; d_model],
            v_buf: vec![0.0; d_model],
            lif_in: vec![0.0; d_model],
            time_spikes: vec![0.0; d_model],
            o_out: vec![0.0; d_model],
            k_ffn: vec![0.0; max_d_ffn],
            chan_spikes: vec![0.0; max_d_ffn],
            kv_out: vec![0.0; d_model],
            r_ch: vec![0.0; d_model],
            xw: vec![0.0; dyn_d],
            h_lora: vec![0.0; dyn_r],
            delta_w: vec![0.0; dyn_d],
            dyn_decay: vec![0.0; dyn_d],
            dyn_scale: vec![0.0; dyn_d],
            swa_q: vec![0.0; if has_swa { d_model } else { 0 }],
            swa_k: vec![0.0; swa_kv_dim],
            swa_v: vec![0.0; swa_kv_dim],
            swa_scores: vec![0.0; swa_win],
            swa_ctx: vec![0.0; if has_swa { d_model } else { 0 }],
            ttt_q: vec![0.0; if has_ttt { d_model } else { 0 }],
            ttt_k: vec![0.0; if has_ttt { d_model } else { 0 }],
            ttt_v: vec![0.0; if has_ttt { d_model } else { 0 }],
            ttt_gate: vec![0.0; ttt_heads],
            ttt_pred: vec![0.0; ttt_hd],
            ttt_u: vec![0.0; ttt_hd],
            ttt_o_raw: vec![0.0; if has_ttt { d_model } else { 0 }],
            ttt_o_norm: vec![0.0; if has_ttt { d_model } else { 0 }],
        }
    }
}

/// High-throughput CPU inference engine created from [`PackedSpikingRwkv::into_cpu_fast`].
///
/// Combines:
/// - Column-major event-driven `BitLinear` (`FastColMajorBitLinear`, skipping zero spikes)
/// - SIMD-accelerated `Int8BitLinear` (`FastInt8BitLinear`)
/// - SIMD + multithreaded FP32 or load-time per-row INT8 `lm_head`
/// - Persistent [`CpuThreadPool`] and reusable [`FastScratch`] buffers (zero allocations in block loop)
#[derive(Debug)]
pub struct FastPackedSpikingRwkv {
    config: SpikingRwkvConfig,
    memory_report: PackedMemoryReport,
    packed_weight_bytes: usize,
    avg_w_zero: f32,
    embed_weight: Vec<f32>,
    blocks: Vec<FastRwkvBlock>,
    ln_out: CpuLayerNorm,
    lm_head: FastLmHead,
    pool: CpuThreadPool,
    scratch: Mutex<FastScratch>,
}

impl FastPackedSpikingRwkv {
    /// Converts a loaded [`PackedSpikingRwkv`] into a [`FastPackedSpikingRwkv`] engine.
    pub fn from_packed(
        packed: &PackedSpikingRwkv,
        num_threads: usize,
        lm_head_int8: bool,
    ) -> Self {
        let num_threads = num_threads.max(1);
        let pool = CpuThreadPool::new(num_threads);

        let blocks = packed
            .blocks
            .iter()
            .map(|b| {
                let time_mix = match &b.time_mix {
                    PackedBlockTimeMix::Rwkv(tm) => {
                        FastBlockTimeMix::Rwkv(Box::new(FastTimeMix {
                            time_decay: tm.time_decay.clone(),
                            state_norm_scale: tm.state_norm_scale.clone(),
                            time_mix_r: tm.time_mix_r.clone(),
                            time_mix_k: tm.time_mix_k.clone(),
                            time_mix_v: tm.time_mix_v.clone(),
                            dynamic_decay: tm
                                .dynamic_decay
                                .as_ref()
                                .map(FastDynamicDecay::from_packed),
                            r_proj: FastContProj::from_packed(&tm.r_proj),
                            k_proj: FastContProj::from_packed(&tm.k_proj),
                            v_proj: FastContProj::from_packed(&tm.v_proj),
                            o_proj: FastSpikeProj::from_packed(&tm.o_proj),
                        }))
                    }
                    PackedBlockTimeMix::Swa(swa) => {
                        FastBlockTimeMix::Swa(FastSwaTimeMix::from_packed(swa))
                    }
                    PackedBlockTimeMix::Ttt(ttt) => {
                        FastBlockTimeMix::Ttt(FastTttTimeMix::from_packed(ttt))
                    }
                };
                FastRwkvBlock {
                    ln1: b.ln1.clone(),
                    time_mix,
                    ln2: b.ln2.clone(),
                    channel_mix: FastChannelMix {
                        time_mix_k: b.channel_mix.time_mix_k.clone(),
                        time_mix_r: b.channel_mix.time_mix_r.clone(),
                        k_proj: FastContProj::from_packed(&b.channel_mix.k_proj),
                        r_proj: FastContProj::from_packed(&b.channel_mix.r_proj),
                        v_proj: FastSpikeProj::from_packed(&b.channel_mix.v_proj),
                    },
                }
            })
            .collect();

        let lm_head = match &packed.lm_head {
            Some(lin) => FastLmHead::from_untied(lin, lm_head_int8),
            None => FastLmHead::from_tied(
                &packed.embed_weight,
                packed.config.vocab_size,
                packed.config.d_model,
                lm_head_int8,
            ),
        };

        let scratch = Mutex::new(FastScratch::new(&packed.config));

        Self {
            config: packed.config.clone(),
            memory_report: packed.memory_report(),
            packed_weight_bytes: packed.packed_weight_bytes(),
            avg_w_zero: packed.avg_w_zero(),
            embed_weight: packed.embed_weight.clone(),
            blocks,
            ln_out: packed.ln_out.clone(),
            lm_head,
            pool,
            scratch,
        }
    }

    /// Returns a reference to the model configuration.
    #[inline]
    pub fn config(&self) -> &SpikingRwkvConfig {
        &self.config
    }

    /// Computes per-layer and aggregate `time_decay` half-life diagnostics across all RWKV layers
    /// (skipping grafted SWA/TTT layers).
    pub fn decay_diagnostics(&self) -> DecayDiagnosticsReport {
        let per_layer_decays: Vec<(usize, Vec<f32>)> = self
            .blocks
            .iter()
            .enumerate()
            .filter_map(|(idx, b)| match &b.time_mix {
                FastBlockTimeMix::Rwkv(tm) => Some((idx, tm.time_decay.clone())),
                FastBlockTimeMix::Swa(_) | FastBlockTimeMix::Ttt(_) => None,
            })
            .collect();
        build_decay_diagnostics_report(&self.config, &per_layer_decays)
    }

    /// Returns live memory accounting matching [`PackedSpikingRwkv::memory_report`].
    #[inline]
    pub fn memory_report(&self) -> PackedMemoryReport {
        self.memory_report.clone()
    }

    /// Returns the original 2-bit packed bitplane byte count.
    #[inline]
    pub fn packed_weight_bytes(&self) -> usize {
        self.packed_weight_bytes
    }

    /// Returns the total byte footprint of the repacked fast CPU kernels (`BitLinear`,
    /// `Int8BitLinear`, SWA/TTT SIMD projections, and `lm_head`).
    pub fn fast_weight_bytes(&self) -> usize {
        let mut total = self.lm_head.weight_bytes();
        for b in &self.blocks {
            match &b.time_mix {
                FastBlockTimeMix::Rwkv(tm) => {
                    total += tm.r_proj.weight_bytes();
                    total += tm.k_proj.weight_bytes();
                    total += tm.v_proj.weight_bytes();
                    total += tm.o_proj.weight_bytes();
                }
                FastBlockTimeMix::Swa(swa) => {
                    total += swa.weight_bytes();
                }
                FastBlockTimeMix::Ttt(ttt) => {
                    total += ttt.weight_bytes();
                }
            }
            total += b.channel_mix.k_proj.weight_bytes();
            total += b.channel_mix.r_proj.weight_bytes();
            total += b.channel_mix.v_proj.weight_bytes();
        }
        total
    }

    /// Returns the element-weighted ternary weight zero ratio across all packed layers.
    #[inline]
    pub fn avg_w_zero(&self) -> f32 {
        self.avg_w_zero
    }

    /// Returns the number of worker threads in the persistent [`CpuThreadPool`].
    #[inline]
    pub fn num_threads(&self) -> usize {
        self.pool.num_threads()
    }

    /// Returns the active SIMD instruction set (`"avx2"`, `"neon"`, or `"scalar"`).
    #[inline]
    pub fn simd_isa(&self) -> &'static str {
        active_simd_isa()
    }

    /// Returns `true` when load-time per-row INT8 `lm_head` quantization is active.
    #[inline]
    pub fn is_lm_head_int8(&self) -> bool {
        self.lm_head.is_int8()
    }

    /// Initializes a pure-CPU `O(1)` [`PackedRwkvState`] for autoregressive generation.
    pub fn init_packed_state(&self) -> PackedRwkvState {
        let d_model = self.config.d_model;
        let layers = self
            .blocks
            .iter()
            .enumerate()
            .map(|(layer_idx, b)| {
                let d_ffn = self.config.d_ffn_for_layer(layer_idx);
                let time = match &b.time_mix {
                    FastBlockTimeMix::Rwkv(_) => PackedTimeMixState::Rwkv {
                        time_state: vec![0.0f32; d_model],
                        time_lif_v: vec![0.0f32; d_model],
                        time_prev_x: vec![0.0f32; d_model],
                    },
                    FastBlockTimeMix::Swa(swa) => {
                        let kv_elems = swa.kv_cache_elems();
                        PackedTimeMixState::Swa {
                            k_cache: vec![0u16; kv_elems],
                            v_cache: vec![0u16; kv_elems],
                            pos: 0,
                            len: 0,
                        }
                    }
                    FastBlockTimeMix::Ttt(ttt) => PackedTimeMixState::Ttt {
                        fast_w: ttt.w_init().to_vec(),
                    },
                };
                PackedRwkvLayerState {
                    time,
                    channel_lif_v: vec![0.0f32; d_ffn],
                    channel_prev_x: vec![0.0f32; d_model],
                }
            })
            .collect();
        PackedRwkvState { layers }
    }

    /// Single-token `O(1)` fast CPU inference step.
    ///
    /// Returns `(logits, avg_fire_rate)` where `logits.len() == config.vocab_size`.
    pub fn forward_step_packed(
        &self,
        token_id: usize,
        state: &mut PackedRwkvState,
    ) -> (Vec<f32>, f32) {
        let mut logits = vec![0.0f32; self.config.vocab_size];
        let fire = self.forward_step_inner::<false>(token_id, state, &mut logits, None);
        (logits, fire)
    }

    /// Single-token `O(1)` fast CPU inference step with optional layer-wise profiling.
    ///
    /// When `profile` is `None`, compiles out all timing measurements with zero overhead.
    pub fn forward_step_packed_profiled(
        &self,
        token_id: usize,
        state: &mut PackedRwkvState,
        profile: Option<&mut CpuProfileAccumulator>,
    ) -> (Vec<f32>, f32) {
        let mut logits = vec![0.0f32; self.config.vocab_size];
        let fire = self.forward_step_packed_into(token_id, state, &mut logits, profile);
        (logits, fire)
    }

    /// Zero-allocation single-token `O(1)` fast CPU inference step writing logits directly into
    /// `logits_out` (`len == config.vocab_size`).
    pub fn forward_step_packed_into(
        &self,
        token_id: usize,
        state: &mut PackedRwkvState,
        logits_out: &mut [f32],
        profile: Option<&mut CpuProfileAccumulator>,
    ) -> f32 {
        match profile {
            Some(acc) => self.forward_step_inner::<true>(token_id, state, logits_out, Some(acc)),
            None => self.forward_step_inner::<false>(token_id, state, logits_out, None),
        }
    }

    fn forward_step_inner<const PROFILED: bool>(
        &self,
        token_id: usize,
        state: &mut PackedRwkvState,
        logits_out: &mut [f32],
        profile: Option<&mut CpuProfileAccumulator>,
    ) -> f32 {
        assert!(
            token_id < self.config.vocab_size,
            "token_id {token_id} out of range for vocab_size {}",
            self.config.vocab_size
        );
        assert_eq!(state.layers.len(), self.blocks.len());
        assert_eq!(
            logits_out.len(),
            self.config.vocab_size,
            "logits_out len {} != vocab_size {}",
            logits_out.len(),
            self.config.vocab_size
        );

        let step_start = PROFILED.then(Instant::now);
        let mut prof = CpuStepProfile::default();

        let d_model = self.config.d_model;
        let lif = &self.config.lif;
        let pool = &self.pool;

        let mut sc = self
            .scratch
            .lock()
            .expect("FastPackedSpikingRwkv scratch mutex poisoned");
        let sc = &mut *sc;

        sc.x.copy_from_slice(&self.embed_weight[token_id * d_model..(token_id + 1) * d_model]);
        let mut active_spikes: usize = 0;
        let mut total_neurons: usize = 0;

        for (block, layer_state) in self.blocks.iter().zip(state.layers.iter_mut()) {
            // 1. TimeMix (Spiking-RWKV / GQA-SWA / TTT-Linear)
            block.ln1.forward_into(&sc.x, &mut sc.h);

            match (&block.time_mix, &mut layer_state.time) {
                (
                    FastBlockTimeMix::Rwkv(tm),
                    PackedTimeMixState::Rwkv {
                        time_state,
                        time_lif_v,
                        time_prev_x,
                    },
                ) => {
                    let t_rwkv_shift = PROFILED.then(Instant::now);
                    mix_vec_into(&sc.h, time_prev_x, &tm.time_mix_r, &mut sc.xr);
                    mix_vec_into(&sc.h, time_prev_x, &tm.time_mix_k, &mut sc.xk);
                    mix_vec_into(&sc.h, time_prev_x, &tm.time_mix_v, &mut sc.xv);
                    let has_dyn = if let Some(dd) = &tm.dynamic_decay {
                        dd.step_decay_and_scale_into(
                            &sc.h,
                            time_prev_x,
                            &mut sc.xw,
                            &mut sc.h_lora,
                            &mut sc.delta_w,
                            &mut sc.dyn_decay,
                            &mut sc.dyn_scale,
                        );
                        true
                    } else {
                        false
                    };
                    time_prev_x.copy_from_slice(&sc.h);
                    if let Some(t0) = t_rwkv_shift {
                        prof.rwkv_state_us += t0.elapsed().as_secs_f64() * 1e6;
                    }

                    let t_int8_tm = PROFILED.then(Instant::now);
                    tm.r_proj.forward_into(&sc.xr, &mut sc.r_raw, pool);
                    tm.k_proj.forward_into(&sc.xk, &mut sc.k_raw, pool);
                    tm.v_proj.forward_into(&sc.xv, &mut sc.v_buf, pool);
                    if let Some(t0) = t_int8_tm {
                        prof.int8_bit_linear_us += t0.elapsed().as_secs_f64() * 1e6;
                    }

                    let (decay_slice, scale_slice): (&[f32], &[f32]) = if has_dyn {
                        (&sc.dyn_decay, &sc.dyn_scale)
                    } else {
                        (tm.time_decay.as_slice(), tm.state_norm_scale.as_slice())
                    };

                    if PROFILED {
                        let t_state = Instant::now();
                        for c in 0..d_model {
                            let next_s = time_state[c] * decay_slice[c]
                                + sigmoid_f32(sc.k_raw[c]) * sc.v_buf[c];
                            time_state[c] = next_s;
                            sc.lif_in[c] = next_s * scale_slice[c];
                        }
                        prof.rwkv_state_us += t_state.elapsed().as_secs_f64() * 1e6;

                        let t_lif = Instant::now();
                        for (c, lif_v) in time_lif_v.iter_mut().enumerate().take(d_model) {
                            let lif_in = sc.lif_in[c];
                            if self.config.use_dense_baseline {
                                sc.time_spikes[c] = lif_in * sigmoid_f32(lif_in);
                                active_spikes += 1;
                            } else {
                                let (s, next_v) = lif_step_scalar(lif_in, *lif_v, lif);
                                *lif_v = next_v;
                                sc.time_spikes[c] = s;
                                if s.abs() > 0.0 {
                                    active_spikes += 1;
                                }
                            }
                        }
                        prof.lif_us += t_lif.elapsed().as_secs_f64() * 1e6;
                    } else {
                        for c in 0..d_model {
                            let next_s = time_state[c] * decay_slice[c]
                                + sigmoid_f32(sc.k_raw[c]) * sc.v_buf[c];
                            time_state[c] = next_s;
                            let lif_in = next_s * scale_slice[c];
                            if self.config.use_dense_baseline {
                                sc.time_spikes[c] = lif_in * sigmoid_f32(lif_in);
                                active_spikes += 1;
                            } else {
                                let (s, next_v) = lif_step_scalar(lif_in, time_lif_v[c], lif);
                                time_lif_v[c] = next_v;
                                sc.time_spikes[c] = s;
                                if s.abs() > 0.0 {
                                    active_spikes += 1;
                                }
                            }
                        }
                    }
                    total_neurons += d_model;

                    let t_bit_o = PROFILED.then(Instant::now);
                    tm.o_proj.forward_spikes_into(
                        &sc.time_spikes,
                        lif.max_spike_level,
                        lif.bipolar,
                        &mut sc.o_out,
                        pool,
                    );
                    if let Some(t0) = t_bit_o {
                        prof.bit_linear_us += t0.elapsed().as_secs_f64() * 1e6;
                    }

                    let t_gate_tm = PROFILED.then(Instant::now);
                    for c in 0..d_model {
                        sc.x[c] += sigmoid_f32(sc.r_raw[c]) * sc.o_out[c];
                    }
                    if let Some(t0) = t_gate_tm {
                        prof.rwkv_state_us += t0.elapsed().as_secs_f64() * 1e6;
                    }
                }
                (
                    FastBlockTimeMix::Swa(swa),
                    PackedTimeMixState::Swa {
                        k_cache,
                        v_cache,
                        pos,
                        len,
                    },
                ) => {
                    let t_swa = PROFILED.then(Instant::now);
                    swa.forward_step_into(
                        &sc.h,
                        k_cache,
                        v_cache,
                        pos,
                        len,
                        &mut sc.swa_q,
                        &mut sc.swa_k,
                        &mut sc.swa_v,
                        &mut sc.swa_scores,
                        &mut sc.swa_ctx,
                        &mut sc.o_out,
                        pool,
                    );
                    for c in 0..d_model {
                        sc.x[c] += sc.o_out[c];
                    }
                    if let Some(t0) = t_swa {
                        prof.swa_us += t0.elapsed().as_secs_f64() * 1e6;
                    }
                }
                (FastBlockTimeMix::Ttt(ttt), PackedTimeMixState::Ttt { fast_w }) => {
                    let t_ttt = PROFILED.then(Instant::now);
                    ttt.forward_step_into(
                        &sc.h,
                        fast_w,
                        &mut sc.ttt_q,
                        &mut sc.ttt_k,
                        &mut sc.ttt_v,
                        &mut sc.ttt_gate,
                        &mut sc.ttt_pred,
                        &mut sc.ttt_u,
                        &mut sc.ttt_o_raw,
                        &mut sc.ttt_o_norm,
                        &mut sc.o_out,
                        pool,
                    );
                    for c in 0..d_model {
                        sc.x[c] += sc.o_out[c];
                    }
                    if let Some(t0) = t_ttt {
                        prof.ttt_us += t0.elapsed().as_secs_f64() * 1e6;
                    }
                }
                _ => panic!("PackedRwkvLayerState variant does not match FastBlockTimeMix"),
            }

            // 2. SpikingChannelMix
            block.ln2.forward_into(&sc.x, &mut sc.h);

            let t_ch_shift = PROFILED.then(Instant::now);
            mix_vec_into(
                &sc.h,
                &layer_state.channel_prev_x,
                &block.channel_mix.time_mix_k,
                &mut sc.xk,
            );
            mix_vec_into(
                &sc.h,
                &layer_state.channel_prev_x,
                &block.channel_mix.time_mix_r,
                &mut sc.xr,
            );
            layer_state.channel_prev_x.copy_from_slice(&sc.h);
            if let Some(t0) = t_ch_shift {
                prof.rwkv_state_us += t0.elapsed().as_secs_f64() * 1e6;
            }

            let d_ffn = layer_state.channel_lif_v.len();
            let t_int8_ch = PROFILED.then(Instant::now);
            block
                .channel_mix
                .k_proj
                .forward_into(&sc.xk, &mut sc.k_ffn[..d_ffn], pool);
            block
                .channel_mix
                .r_proj
                .forward_into(&sc.xr, &mut sc.r_ch, pool);
            if let Some(t0) = t_int8_ch {
                prof.int8_bit_linear_us += t0.elapsed().as_secs_f64() * 1e6;
            }

            let t_lif_ch = PROFILED.then(Instant::now);
            for c in 0..d_ffn {
                if self.config.use_dense_baseline {
                    let r = sc.k_ffn[c].max(0.0);
                    sc.chan_spikes[c] = r * r;
                    active_spikes += 1;
                } else {
                    let (s, next_v) =
                        lif_step_scalar(sc.k_ffn[c], layer_state.channel_lif_v[c], lif);
                    layer_state.channel_lif_v[c] = next_v;
                    sc.chan_spikes[c] = s;
                    if s.abs() > 0.0 {
                        active_spikes += 1;
                    }
                }
            }
            if let Some(t0) = t_lif_ch {
                prof.lif_us += t0.elapsed().as_secs_f64() * 1e6;
            }
            total_neurons += d_ffn;

            let t_bit_v = PROFILED.then(Instant::now);
            block.channel_mix.v_proj.forward_spikes_into(
                &sc.chan_spikes[..d_ffn],
                lif.max_spike_level,
                lif.bipolar,
                &mut sc.kv_out,
                pool,
            );
            if let Some(t0) = t_bit_v {
                prof.bit_linear_us += t0.elapsed().as_secs_f64() * 1e6;
            }

            let t_gate_ch = PROFILED.then(Instant::now);
            for c in 0..d_model {
                sc.x[c] += sigmoid_f32(sc.r_ch[c]) * sc.kv_out[c];
            }
            if let Some(t0) = t_gate_ch {
                prof.rwkv_state_us += t0.elapsed().as_secs_f64() * 1e6;
            }
        }

        self.ln_out.forward_into(&sc.x, &mut sc.h);

        let t_lm = PROFILED.then(Instant::now);
        self.lm_head.forward_into(&sc.h, logits_out, pool);
        if let Some(t0) = t_lm {
            prof.lm_head_us += t0.elapsed().as_secs_f64() * 1e6;
        }

        if let (Some(t_step), Some(acc)) = (step_start, profile) {
            let step_total_us = t_step.elapsed().as_secs_f64() * 1e6;
            let accounted_us = prof.bit_linear_us
                + prof.int8_bit_linear_us
                + prof.lif_us
                + prof.rwkv_state_us
                + prof.swa_us
                + prof.ttt_us
                + prof.lm_head_us;
            prof.other_us = (step_total_us - accounted_us).max(0.0);
            acc.record_step(prof);
        }

        if total_neurons > 0 {
            (active_spikes as f32) / (total_neurons as f32)
        } else {
            0.0
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::{SpikingRwkv, SpikingRwkvConfig};
    use burn::module::{Param, ParamId};
    use burn::prelude::*;
    use snn_core::LifConfig;

    fn test_device() -> Device {
        #[cfg(feature = "cuda")]
        {
            Device::cuda(0)
        }
        #[cfg(all(not(feature = "cuda"), feature = "vulkan"))]
        {
            Device::vulkan(Default::default())
        }
        #[cfg(all(not(feature = "cuda"), not(feature = "vulkan"), feature = "metal"))]
        {
            Device::metal(Default::default())
        }
        #[cfg(all(
            not(feature = "cuda"),
            not(feature = "vulkan"),
            not(feature = "metal")
        ))]
        {
            Device::flex()
        }
    }

    struct SplitMix64(u64);

    impl SplitMix64 {
        fn new(seed: u64) -> Self {
            Self(seed)
        }

        fn next_u64(&mut self) -> u64 {
            self.0 = self.0.wrapping_add(0x9e3779b97f4a7c15);
            let mut z = self.0;
            z = (z ^ (z >> 30)).wrapping_mul(0xbf58476d1ce4e5b9);
            z = (z ^ (z >> 27)).wrapping_mul(0x94d049bb133111eb);
            z ^ (z >> 31)
        }

        fn next_f32_signed(&mut self) -> f32 {
            let u = ((self.next_u64() >> 40) as f32) / ((1u32 << 24) as f32);
            u * 2.0 - 1.0
        }
    }

    fn det_param_2d(
        rng: &mut SplitMix64,
        rows: usize,
        cols: usize,
        scale: f32,
        device: &Device,
    ) -> Param<Tensor<2>> {
        let data: Vec<f32> = (0..rows * cols)
            .map(|_| rng.next_f32_signed() * scale)
            .collect();
        Param::initialized(
            ParamId::new(),
            Tensor::<2>::from_data(TensorData::new(data, [rows, cols]), device),
        )
        .set_require_grad(true)
    }

    fn deterministic_model(cfg: &SpikingRwkvConfig, seed: u64) -> SpikingRwkv {
        let device = test_device();
        let mut model = cfg.init(&device);
        let mut rng = SplitMix64::new(seed);
        model.embed.weight = det_param_2d(&mut rng, cfg.vocab_size, cfg.d_model, 0.6, &device);
        let base_scale = 1.0f32 / (cfg.d_model as f32).sqrt();
        for block in &mut model.blocks {
            if let Some(tm) = &mut block.time_mix {
                if let Some(w1) = &mut tm.decay_w1 {
                    let [r, c] = w1.weight.val().dims();
                    w1.weight = det_param_2d(&mut rng, r, c, base_scale, &device);
                }
                if let Some(w2) = &mut tm.decay_w2 {
                    let [r, c] = w2.weight.val().dims();
                    w2.weight = det_param_2d(&mut rng, r, c, 0.3, &device);
                }
                for l in [&mut tm.r_proj, &mut tm.k_proj, &mut tm.v_proj]
                    .into_iter()
                    .flatten()
                {
                    let [r, c] = l.weight.val().dims();
                    l.weight = det_param_2d(&mut rng, r, c, base_scale, &device);
                }
                for b in [&mut tm.r_proj_bit, &mut tm.k_proj_bit, &mut tm.v_proj_bit]
                    .into_iter()
                    .flatten()
                {
                    b.weight = det_param_2d(&mut rng, b.d_in, b.d_out, base_scale, &device);
                }
                if let Some(b) = &mut tm.o_proj.bit {
                    let s = 1.0f32 / (b.d_in as f32).sqrt();
                    b.weight = det_param_2d(&mut rng, b.d_in, b.d_out, s, &device);
                }
                if let Some(l) = &mut tm.o_proj.dense {
                    let [r, c] = l.weight.val().dims();
                    let s = 1.0f32 / (r as f32).sqrt();
                    l.weight = det_param_2d(&mut rng, r, c, s, &device);
                }
            }
            if let Some(swa) = &mut block.swa_time_mix {
                for l in [
                    &mut swa.q_proj,
                    &mut swa.k_proj,
                    &mut swa.v_proj,
                    &mut swa.o_proj,
                ] {
                    let [r, c] = l.weight.val().dims();
                    l.weight = det_param_2d(&mut rng, r, c, base_scale, &device);
                }
            }
            if let Some(ttt) = &mut block.ttt_time_mix {
                for l in [
                    &mut ttt.q_proj,
                    &mut ttt.k_proj,
                    &mut ttt.v_proj,
                    &mut ttt.o_proj,
                    &mut ttt.gate_proj,
                ] {
                    let [r, c] = l.weight.val().dims();
                    l.weight = det_param_2d(&mut rng, r, c, base_scale, &device);
                }
            }
            for l in [&mut block.channel_mix.k_proj, &mut block.channel_mix.r_proj]
                .into_iter()
                .flatten()
            {
                let [r, c] = l.weight.val().dims();
                l.weight = det_param_2d(&mut rng, r, c, base_scale, &device);
            }
            for b in [
                &mut block.channel_mix.k_proj_bit,
                &mut block.channel_mix.r_proj_bit,
            ]
            .into_iter()
            .flatten()
            {
                b.weight = det_param_2d(&mut rng, b.d_in, b.d_out, base_scale, &device);
            }
            if let Some(b) = &mut block.channel_mix.v_proj.bit {
                let s = 1.0f32 / (b.d_in as f32).sqrt();
                b.weight = det_param_2d(&mut rng, b.d_in, b.d_out, s, &device);
            }
            if let Some(l) = &mut block.channel_mix.v_proj.dense {
                let [r, c] = l.weight.val().dims();
                let s = 1.0f32 / (r as f32).sqrt();
                l.weight = det_param_2d(&mut rng, r, c, s, &device);
            }
        }
        if let Some(lm) = &mut model.lm_head {
            let [r, c] = lm.weight.val().dims();
            lm.weight = det_param_2d(&mut rng, r, c, base_scale, &device);
        }
        model
    }

    fn assert_fast_parity(cfg: SpikingRwkvConfig, seed: u64, threads: usize) {
        let model = deterministic_model(&cfg, seed);
        let packed = model.into_packed_inference();
        let fast = packed.into_cpu_fast(threads, false);

        assert_eq!(fast.num_threads(), threads.max(1));
        assert!(matches!(fast.simd_isa(), "avx2" | "neon" | "scalar"));
        assert!(!fast.is_lm_head_int8());
        assert_eq!(fast.packed_weight_bytes(), packed.packed_weight_bytes());
        assert!(fast.fast_weight_bytes() > 0);

        let mut st_base = packed.init_packed_state();
        let mut st_fast = fast.init_packed_state();
        let mut max_diff = 0.0f32;

        for step in 0..8 {
            let tok = (step * 7 + 3) % cfg.vocab_size;
            let (l_base, fire_base) = packed.forward_step_packed(tok, &mut st_base);
            let (l_fast, fire_fast) = fast.forward_step_packed(tok, &mut st_fast);
            assert_eq!(l_base.len(), l_fast.len());
            assert!(
                (fire_base - fire_fast).abs() <= 1e-6,
                "fire rate mismatch at step {step}: base={fire_base} fast={fire_fast}"
            );
            for (a, b) in l_base.iter().zip(l_fast.iter()) {
                max_diff = max_diff.max((a - b).abs());
            }
        }
        assert!(
            max_diff < 1e-5,
            "FastPackedSpikingRwkv parity max_abs_diff={max_diff:.6e} >= 1e-5 for cfg={cfg:?}, threads={threads}"
        );
    }

    #[test]
    fn fast_packed_parity_binary_tied_dynamic_decay() {
        let cfg = SpikingRwkvConfig::new(128, 64, 2)
            .with_ffn_mult(2)
            .with_bitlinear_all(true)
            .with_dynamic_decay(true)
            .with_decay_lora_rank(16)
            .with_tie_embeddings(true);
        assert_fast_parity(cfg.clone(), 101, 1);
        assert_fast_parity(cfg, 101, 4);
    }

    #[test]
    fn fast_packed_parity_isn_untied_non_aligned() {
        let lif = LifConfig::default().with_max_spike_level(2);
        let cfg = SpikingRwkvConfig::new(97, 50, 2)
            .with_ffn_mult(2)
            .with_lif(lif)
            .with_bitlinear_all(true)
            .with_dynamic_decay(false)
            .with_tie_embeddings(false);
        assert_fast_parity(cfg, 202, 2);
    }

    #[test]
    fn fast_packed_parity_bipolar_and_dense_fallback() {
        let lif_bi1 = LifConfig::default().with_bipolar(true).with_max_spike_level(1);
        let cfg_bi1 = SpikingRwkvConfig::new(64, 48, 2)
            .with_ffn_mult(2)
            .with_lif(lif_bi1)
            .with_bitlinear_all(false)
            .with_tie_embeddings(true);
        assert_fast_parity(cfg_bi1, 303, 2);

        let lif_bi2 = LifConfig::default().with_bipolar(true).with_max_spike_level(2);
        let cfg_bi2 = SpikingRwkvConfig::new(64, 64, 2)
            .with_ffn_mult(2)
            .with_lif(lif_bi2)
            .with_bitlinear_all(true)
            .with_dynamic_decay(true)
            .with_decay_lora_rank(16);
        assert_fast_parity(cfg_bi2, 404, 2);
    }

    #[test]
    fn fast_packed_parity_dense_baseline() {
        let cfg = SpikingRwkvConfig::new(64, 32, 2)
            .with_ffn_mult(2)
            .with_dense_baseline(true)
            .with_tie_embeddings(false);
        assert_fast_parity(cfg, 505, 2);
    }

    #[test]
    fn fast_packed_lm_head_int8_close_logits_and_top1_agreement() {
        for tie in [true, false] {
            let lif = LifConfig::default().with_max_spike_level(2);
            let cfg = SpikingRwkvConfig::new(256, 64, 2)
                .with_ffn_mult(2)
                .with_lif(lif)
                .with_bitlinear_all(true)
                .with_dynamic_decay(true)
                .with_decay_lora_rank(16)
                .with_tie_embeddings(tie);
            let model = deterministic_model(&cfg, if tie { 606 } else { 707 });
            let packed = model.into_packed_inference();
            let fast_f32 = packed.into_cpu_fast(2, false);
            let fast_i8 = packed.into_cpu_fast(2, true);
            assert!(fast_i8.is_lm_head_int8());

            let mut st_f32 = fast_f32.init_packed_state();
            let mut st_i8 = fast_i8.init_packed_state();
            let mut top1_matches = 0usize;
            let steps = 12usize;

            for step in 0..steps {
                let tok = (step * 13 + 5) % cfg.vocab_size;
                let (l_f32, _) = fast_f32.forward_step_packed(tok, &mut st_f32);
                let (l_i8, _) = fast_i8.forward_step_packed(tok, &mut st_i8);
                assert!(l_i8.iter().all(|v| v.is_finite()));
                let max_diff = l_f32
                    .iter()
                    .zip(l_i8.iter())
                    .map(|(a, b)| (a - b).abs())
                    .fold(0.0f32, f32::max);
                assert!(
                    max_diff < 0.25,
                    "lm_head_int8 diff too large (tie={tie}, step={step}): {max_diff}"
                );
                let argmax_f32 = l_f32
                    .iter()
                    .enumerate()
                    .max_by(|a, b| a.1.total_cmp(b.1))
                    .unwrap()
                    .0;
                let argmax_i8 = l_i8
                    .iter()
                    .enumerate()
                    .max_by(|a, b| a.1.total_cmp(b.1))
                    .unwrap()
                    .0;
                if argmax_f32 == argmax_i8 {
                    top1_matches += 1;
                }
            }
            assert!(
                top1_matches * 10 >= steps * 8,
                "lm_head_int8 top1 agreement too low (tie={tie}): {top1_matches}/{steps}"
            );
        }
    }

    #[test]
    fn cpu_profiler_nonzero_accounting_and_table_formatting() {
        let lif = LifConfig::default().with_max_spike_level(2);
        let cfg = SpikingRwkvConfig::new(256, 64, 2)
            .with_ffn_mult(2)
            .with_lif(lif)
            .with_bitlinear_all(true)
            .with_dynamic_decay(true)
            .with_decay_lora_rank(16)
            .with_tie_embeddings(true);
        let model = deterministic_model(&cfg, 808);
        let packed = model.into_packed_inference();
        let fast = packed.into_cpu_fast(2, false);

        let mut base_prof = CpuProfileAccumulator::new();
        let mut base_state = packed.init_packed_state();
        let mut fast_prof = CpuProfileAccumulator::new();
        let mut fast_state = fast.init_packed_state();

        let steps = 8usize;
        for step in 0..steps {
            let tok = (step * 11 + 1) % cfg.vocab_size;
            let _ = packed.forward_step_packed_profiled(tok, &mut base_state, Some(&mut base_prof));
            let _ = fast.forward_step_packed_profiled(tok, &mut fast_state, Some(&mut fast_prof));
        }

        for (label, prof) in [("baseline", &base_prof), ("cpu-fast", &fast_prof)] {
            assert_eq!(prof.tokens, steps);
            assert!(prof.total_us() > 0.0, "{label}: total_us must be > 0");
            assert!(
                prof.tokens_per_sec() > 0.0,
                "{label}: tok/s must be > 0"
            );
            let mean = prof.mean_step();
            assert!(mean.bit_linear_us >= 0.0 && mean.bit_linear_us.is_finite());
            assert!(mean.int8_bit_linear_us >= 0.0 && mean.int8_bit_linear_us.is_finite());
            assert!(mean.lif_us >= 0.0 && mean.lif_us.is_finite());
            assert!(mean.rwkv_state_us >= 0.0 && mean.rwkv_state_us.is_finite());
            assert!(mean.lm_head_us >= 0.0 && mean.lm_head_us.is_finite());
            assert!(mean.other_us >= 0.0 && mean.other_us.is_finite());
            assert!(
                mean.bit_linear_us + mean.int8_bit_linear_us + mean.lm_head_us > 0.0,
                "{label}: core matmul categories must be > 0"
            );
            let table = prof.format_table(label);
            assert!(table.contains("CPU 1-Token Profile"));
            assert!(table.contains("BitLinear (spike)"));
            assert!(table.contains("Int8BitLinear"));
            assert!(table.contains("LIF"));
            assert!(table.contains("RwkvState"));
            assert!(table.contains("LM Head"));
            assert!(table.contains("Other (LN/embed)"));
            assert!(table.contains("Total"));
            assert!(table.contains("tok/s"));
        }
    }
}

