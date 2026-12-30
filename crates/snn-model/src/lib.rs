//! Spiking-RWKV × BitNet b1.58 model definitions.
//!
//! Implements Tasks 1, 2, and the model layer of Task 3 from `design_snn_bitnet.md`:
//! - [`BitLinear`] and [`PackedBitLinear`] (`AND + POPCNT` multiplication-free inference)
//! - [`SpikingTimeMix`] with per-channel learnable multiscale decay `exp(-exp(w_c))`
//!   and `O(1)` recurrent state + LIF spiking output projection
//! - [`SpikingChannelMix`] with `ffn_mult * d_model` hidden dim and LIF spikes feeding `v_proj`
//! - [`SpikingRwkv`] with sequence `forward`, `O(1)` [`RwkvState`] `forward_step`,
//!   and [`PackedSpikingRwkv`] via [`SpikingRwkv::into_packed_inference`]

pub mod bit_linear;
pub mod cpu_fast_engine;
pub mod gpu_fast_engine;
pub mod hybrid_swa;
pub mod hybrid_ttt;
pub mod presets;
pub mod topology;
pub mod train_fast_ctx;

pub use bit_linear::{
    BITLINEAR_GAMMA_EPS, BitLinear, BitLinearConfig, INT8_ACT_EPS, INT8_ACT_QMAX, Int8BitLinear,
    Int8BitLinearConfig, PackedBitLinear, PackedInt8BitLinear,
};
pub use cpu_fast_engine::{CpuProfileAccumulator, CpuStepProfile, FastPackedSpikingRwkv};
pub use hybrid_swa::{HybridSwaTimeMix, SwaLayerState, bf16_bits_to_f32, f32_to_bf16_bits};
pub use hybrid_ttt::{TttLayerState, TttLinearTimeMix};
pub use presets::{
    BITPLANE_CHANNEL_ALIGN, FastVramOptions, GpuFitStatus, InferenceFootprint, ModelPreset,
    ModelPresetSpec, PRESET_MAX_SPIKE_LEVEL, PRESET_VOCAB_SIZE, ParamBreakdown, TargetGpuVerdict,
    TrainingActivationVram, TrainingStaticVram, VramEstimate, count_parameters, estimate_memory,
    estimate_memory_with_fast, format_vram_report, format_vram_report_with_ddp,
    format_vram_report_with_ddp_and_fast, reference_7b_config,
};
pub use topology::*;
pub use train_fast_ctx::{
    CachedTernaryEntry, ChunkedCeOutput, DEFAULT_CE_CHUNK_TOKENS, DeviceMetricsAccumulator,
    StepWeightCache, TernaryQuantOutput, TrainFastBackwardOutput, TrainFastStepTimings,
    chunked_fused_ce_forward_backward,
};

use std::fs::{self, File};
use std::io::{self, BufReader, BufWriter, Read, Write};
use std::path::{Path, PathBuf};

use burn::module::{Module, ModuleMapper, ModuleVisitor, Param, ParamId};
use burn::nn::{
    Embedding, EmbeddingConfig, Initializer, LayerNorm, LayerNormConfig, Linear, LinearConfig,
};
use burn::optim::{GradientsAccumulator, GradientsParams};
use burn::prelude::*;
use burn::tensor::FloatDType;
use burn::tensor::activation::{relu, sigmoid, silu};
use hybrid_swa::{PackedSwaTimeMix, compute_rope_inv_freq};
use hybrid_ttt::PackedTttTimeMix;
use serde::{Deserialize, Serialize};
use snn_core::{LifConfig, effective_synapse_rate, firing_rate_tensor, lif_step};
use snn_kernels::{
    GpuPackedBitLinear, GpuPackedInt8BitLinear, default_gpu_client_with_name,
    fused_lif_forward_seq, fused_time_decay_scan, fused_time_decay_scan_dynamic,
};

const LAYER_NORM_EPS: f32 = 1e-5;

/// Legacy v1 binary magic header (`"SNNP0001"`) accepted by [`PackedSpikingRwkv::load_packed`].
pub const SNNP_MAGIC_V1: &[u8; 8] = b"SNNP0001";

/// Binary magic header (`"SNNP0002"`) written by [`PackedSpikingRwkv::save_packed`] for
/// pure-RWKV models, supporting optional dynamic decay LoRA weights and tied embeddings.
pub const SNNP_MAGIC_V2: &[u8; 8] = b"SNNP0002";

/// Binary magic header (`"SNNP0003"`) written by [`PackedSpikingRwkv::save_packed`] when
/// [`HybridLayerConfig::is_enabled`] is `true` (per-block `TimeMixKind` dispatch with BF16
/// SWA/TTT linear projections and FP32 norms/`w_init`).
pub const SNNP_MAGIC_V3: &[u8; 8] = b"SNNP0003";

/// Current default pure-RWKV binary magic header (`"SNNP0002"`).
pub const SNNP_MAGIC: &[u8; 8] = SNNP_MAGIC_V2;

fn default_ffn_mult() -> usize {
    4
}

fn default_true() -> bool {
    true
}

fn default_decay_lora_rank() -> usize {
    64
}

fn default_swa_window() -> usize {
    512
}

fn default_swa_q_heads() -> usize {
    10
}

fn default_swa_kv_heads() -> usize {
    2
}

fn default_rope_theta() -> f32 {
    10_000.0
}

fn default_ttt_heads() -> usize {
    10
}

fn default_ttt_chunk_size() -> usize {
    16
}

fn default_ttt_ridge_lambda() -> f32 {
    1.0
}

/// TimeMix architecture kind for each residual block in [`SpikingRwkv`].
#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "lowercase")]
pub enum TimeMixKind {
    /// Standard Spiking-RWKV multiscale decay + LIF TimeMix.
    Rwkv,
    /// Grafted Grouped-Query Sliding Window Attention (GQA-SWA) with RoPE.
    Swa,
    /// Grafted Multi-Head TTT-Linear (Woodbury chunk-parallel / Sherman-Morrison).
    Ttt,
}

/// Optional hybrid layer grafting configuration for [`SpikingRwkvConfig`].
///
/// Defaults to empty `ttt_layers` / `swa_layers` so all existing pure-RWKV configs and
/// checkpoints deserialize and execute with 100% backward compatibility.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct HybridLayerConfig {
    /// 0-based layer indices whose `TimeMix` is replaced with [`TttLinearTimeMix`].
    #[serde(default)]
    pub ttt_layers: Vec<usize>,
    /// 0-based layer indices whose `TimeMix` is replaced with [`HybridSwaTimeMix`].
    #[serde(default)]
    pub swa_layers: Vec<usize>,
    /// Sliding attention window size `W` for SWA layers (default `512`).
    #[serde(default = "default_swa_window")]
    pub swa_window: usize,
    /// Number of query heads for SWA layers (default `10`; `d_model % swa_q_heads == 0`).
    #[serde(default = "default_swa_q_heads")]
    pub swa_q_heads: usize,
    /// Number of key/value heads for SWA GQA (default `2`; `swa_q_heads % swa_kv_heads == 0`).
    #[serde(default = "default_swa_kv_heads")]
    pub swa_kv_heads: usize,
    /// RoPE base frequency `theta` for SWA layers (default `10_000.0`).
    #[serde(default = "default_rope_theta")]
    pub rope_theta: f32,
    /// Number of heads for TTT-Linear layers (default `10`; `d_model % ttt_heads == 0`).
    #[serde(default = "default_ttt_heads")]
    pub ttt_heads: usize,
    /// Woodbury chunk size `C` for TTT-Linear training (default `16`).
    #[serde(default = "default_ttt_chunk_size")]
    pub ttt_chunk_size: usize,
    /// Implicit ridge regularization parameter `lambda` for TTT-Linear (default `1.0`).
    #[serde(default = "default_ttt_ridge_lambda")]
    pub ttt_ridge_lambda: f32,
}

impl Default for HybridLayerConfig {
    fn default() -> Self {
        Self {
            ttt_layers: Vec::new(),
            swa_layers: Vec::new(),
            swa_window: default_swa_window(),
            swa_q_heads: default_swa_q_heads(),
            swa_kv_heads: default_swa_kv_heads(),
            rope_theta: default_rope_theta(),
            ttt_heads: default_ttt_heads(),
            ttt_chunk_size: default_ttt_chunk_size(),
            ttt_ridge_lambda: default_ttt_ridge_lambda(),
        }
    }
}

impl HybridLayerConfig {
    /// Returns `true` when at least one layer is configured as TTT-Linear or SWA.
    #[inline]
    pub fn is_enabled(&self) -> bool {
        !self.ttt_layers.is_empty() || !self.swa_layers.is_empty()
    }

    /// Official TerSpike v2 500M hybrid grafting preset (`18 RWKV + 2 TTT + 2 SWA`):
    /// `ttt_layers = [6, 13]`, `swa_layers = [19, 21]`, `W = 512`, `10Q/2KV`, `10 TTT heads`,
    /// `chunk = 16`, `lambda = 1.0`.
    pub fn preset_500m() -> Self {
        Self {
            ttt_layers: vec![6, 13],
            swa_layers: vec![19, 21],
            swa_window: 512,
            swa_q_heads: 10,
            swa_kv_heads: 2,
            rope_theta: 10_000.0,
            ttt_heads: 10,
            ttt_chunk_size: 16,
            ttt_ridge_lambda: 1.0,
        }
    }

    /// Returns the [`TimeMixKind`] assigned to `layer_idx`.
    #[inline]
    pub fn layer_kind(&self, layer_idx: usize) -> TimeMixKind {
        if self.swa_layers.contains(&layer_idx) {
            TimeMixKind::Swa
        } else if self.ttt_layers.contains(&layer_idx) {
            TimeMixKind::Ttt
        } else {
            TimeMixKind::Rwkv
        }
    }

    /// Validates all hybrid layer invariants against `(n_layers, d_model)`, returning a
    /// descriptive error message on failure.
    pub fn try_validate(&self, n_layers: usize, d_model: usize) -> Result<(), String> {
        if !self.is_enabled() {
            return Ok(());
        }

        // Check bounds & duplicates in ttt_layers
        for (i, &idx) in self.ttt_layers.iter().enumerate() {
            if idx >= n_layers {
                return Err(format!(
                    "hybrid ttt_layers index {idx} out of bounds for n_layers={n_layers}"
                ));
            }
            if self.ttt_layers[..i].contains(&idx) {
                return Err(format!("duplicate layer index {idx} in hybrid ttt_layers"));
            }
        }
        // Check bounds, duplicates, and disjointness in swa_layers
        for (i, &idx) in self.swa_layers.iter().enumerate() {
            if idx >= n_layers {
                return Err(format!(
                    "hybrid swa_layers index {idx} out of bounds for n_layers={n_layers}"
                ));
            }
            if self.swa_layers[..i].contains(&idx) {
                return Err(format!("duplicate layer index {idx} in hybrid swa_layers"));
            }
            if self.ttt_layers.contains(&idx) {
                return Err(format!(
                    "layer index {idx} cannot appear in both ttt_layers and swa_layers"
                ));
            }
        }

        if !self.swa_layers.is_empty() {
            if self.swa_window == 0 {
                return Err("hybrid swa_window must be > 0".to_string());
            }
            if self.swa_q_heads == 0 {
                return Err("hybrid swa_q_heads must be > 0".to_string());
            }
            if self.swa_kv_heads == 0 {
                return Err("hybrid swa_kv_heads must be > 0".to_string());
            }
            if !d_model.is_multiple_of(self.swa_q_heads) {
                return Err(format!(
                    "d_model ({d_model}) must be divisible by swa_q_heads ({})",
                    self.swa_q_heads
                ));
            }
            let head_dim = d_model / self.swa_q_heads;
            if !head_dim.is_multiple_of(2) {
                return Err(format!(
                    "SWA head_dim ({head_dim} = d_model / swa_q_heads) must be even for RoPE"
                ));
            }
            if !self.swa_q_heads.is_multiple_of(self.swa_kv_heads) {
                return Err(format!(
                    "swa_q_heads ({}) must be divisible by swa_kv_heads ({})",
                    self.swa_q_heads, self.swa_kv_heads
                ));
            }
            if !self.rope_theta.is_finite() || self.rope_theta <= 0.0 {
                return Err(format!(
                    "hybrid rope_theta ({}) must be finite and > 0",
                    self.rope_theta
                ));
            }
        }

        if !self.ttt_layers.is_empty() {
            if self.ttt_heads == 0 {
                return Err("hybrid ttt_heads must be > 0".to_string());
            }
            if !d_model.is_multiple_of(self.ttt_heads) {
                return Err(format!(
                    "d_model ({d_model}) must be divisible by ttt_heads ({})",
                    self.ttt_heads
                ));
            }
            if self.ttt_chunk_size == 0 {
                return Err("hybrid ttt_chunk_size must be > 0".to_string());
            }
            if !self.ttt_ridge_lambda.is_finite() || self.ttt_ridge_lambda <= 0.0 {
                return Err(format!(
                    "hybrid ttt_ridge_lambda ({}) must be finite and > 0",
                    self.ttt_ridge_lambda
                ));
            }
        }

        Ok(())
    }

    /// Validates all hybrid layer invariants against `(n_layers, d_model)`, panicking on error.
    pub fn validate(&self, n_layers: usize, d_model: usize) {
        if let Err(msg) = self.try_validate(n_layers, d_model) {
            panic!("{msg}");
        }
    }
}

/// Compute precision mode for mixed-precision training and forward passes (Section 5 Autocast).
///
/// Master weights (`Param<Tensor<D>>`) and AdamW optimizer moments ALWAYS remain **FP32**
/// so BitNet b1.58 STE latent weight updates never vanish under BF16 quantization.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "lowercase")]
pub enum PrecisionMode {
    /// Full FP32 compute everywhere (default, 100% backward-compatible).
    #[default]
    Fp32,
    /// BF16 Mixed Precision (Autocast): casts linear / `BitLinear` / `Int8BitLinear` matmuls
    /// and large `[B, T, C]` activation regions (including fused LIF & TimeDecay scan I/O) to
    /// `DType::BF16`, while keeping master weights, AdamW moments, `LayerNorm` reductions,
    /// AbsMean `gamma` / AbsMax `alpha` scales, `time_decay_raw` & `exp(-exp(w))`, and
    /// cross-entropy / softmax losses strictly in **FP32**.
    Bf16,
}

impl PrecisionMode {
    /// Short lowercase label (`"fp32"` or `"bf16"`).
    #[inline]
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::Fp32 => "fp32",
            Self::Bf16 => "bf16",
        }
    }

    /// Returns `true` when BF16 mixed precision is selected.
    #[inline]
    pub const fn is_bf16(self) -> bool {
        matches!(self, Self::Bf16)
    }

    /// Constructs a [`PrecisionMode`] from a boolean flag (`true` -> `Bf16`, `false` -> `Fp32`).
    #[inline]
    pub const fn from_bf16_flag(enabled: bool) -> Self {
        if enabled { Self::Bf16 } else { Self::Fp32 }
    }
}

impl std::fmt::Display for PrecisionMode {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str(self.as_str())
    }
}

/// Resolved runtime Mixed-Precision (Autocast) policy for a specific Burn [`Device`].
///
/// Uses Burn 0.22.1's `Device::supports_dtype(FloatDType::BF16)` capability check so
/// backends without general BF16 arithmetic automatically fall back to FP32 cleanly.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct AmpPolicy {
    /// User/config requested precision mode.
    pub requested: PrecisionMode,
    /// Effective active precision mode on the target device.
    pub active: PrecisionMode,
    /// `true` when `Bf16` was requested but the device does not report general `DType::BF16`
    /// support, causing a graceful fallback to `Fp32`.
    pub fallback_to_fp32: bool,
}

impl AmpPolicy {
    /// Resolves `requested` against `device`'s hardware/backend `DType::BF16` support.
    pub fn resolve(requested: PrecisionMode, device: &Device) -> Self {
        match requested {
            PrecisionMode::Fp32 => Self {
                requested,
                active: PrecisionMode::Fp32,
                fallback_to_fp32: false,
            },
            PrecisionMode::Bf16 => {
                if device.supports_dtype(FloatDType::BF16) {
                    Self {
                        requested,
                        active: PrecisionMode::Bf16,
                        fallback_to_fp32: false,
                    }
                } else {
                    Self {
                        requested,
                        active: PrecisionMode::Fp32,
                        fallback_to_fp32: true,
                    }
                }
            }
        }
    }

    /// Returns `true` when native `DType::BF16` autocast compute is active on this device.
    #[inline]
    pub const fn is_bf16_active(&self) -> bool {
        self.active.is_bf16()
    }

    /// Casts `tensor` to the active compute dtype (`BF16` when active, zero-cost no-op in `FP32`).
    #[inline]
    pub fn cast_compute<const D: usize>(&self, tensor: Tensor<D>) -> Tensor<D> {
        if self.is_bf16_active() {
            tensor.cast(FloatDType::BF16)
        } else {
            tensor
        }
    }

    /// Ensures `tensor` is in `FP32` (zero-cost no-op if already `FP32`).
    #[inline]
    pub fn cast_fp32<const D: usize>(&self, tensor: Tensor<D>) -> Tensor<D> {
        tensor.cast(FloatDType::F32)
    }

    /// Returns a human-readable precision label for CLI banners and diagnostics.
    #[inline]
    pub const fn label(&self) -> &'static str {
        if self.is_bf16_active() {
            "bf16(autocast, fp32_master)"
        } else if self.fallback_to_fp32 {
            "fp32(bf16-fallback)"
        } else {
            "fp32"
        }
    }
}

/// Top-level configuration for [`SpikingRwkv`].
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct SpikingRwkvConfig {
    /// Vocabulary size (`256` for UTF-8 byte mode, or BPE vocab size).
    pub vocab_size: usize,
    /// Model hidden dimension `d_model`.
    pub d_model: usize,
    /// Number of Spiking-RWKV residual blocks.
    pub n_layers: usize,
    /// ChannelMix FFN expansion multiplier (default `4` -> `4 * d_model`).
    #[serde(default = "default_ffn_mult")]
    pub ffn_mult: usize,
    /// Token-as-Time LIF neuron configuration shared across layers.
    #[serde(default)]
    pub lif: LifConfig,
    /// Whether `SpikingChannelMix::v_proj` uses [`BitLinear`] (default `true`; `false` = dense `Linear`).
    #[serde(default = "default_true")]
    pub use_bitlinear_v_proj: bool,
    /// Whether `SpikingTimeMix::o_proj` uses [`BitLinear`] (default `true`; `false` = dense `Linear`).
    #[serde(default = "default_true")]
    pub use_bitlinear_o_proj: bool,
    /// Phase 3 full-block BitNet b1.58: when `true`, continuous-activation projections
    /// (`r_proj`, `k_proj`, `v_proj` in TimeMix; `k_proj`, `r_proj` in ChannelMix) use
    /// [`Int8BitLinear`] (packed into 2-bit [`PackedInt8BitLinear`]), while `embed` and
    /// `lm_head` stay high-precision. Defaults to `false` for backward compatibility.
    #[serde(default)]
    pub use_bitlinear_all: bool,
    /// TerSpike v2 RWKV-6-style data-dependent dynamic decay via low-rank LoRA
    /// (`time_mix_w`, `decay_w1`, `decay_w2`) in [`SpikingTimeMix`]. Defaults to `false`
    /// for 100% backward compatibility with v1 checkpoints and configs.
    #[serde(default)]
    pub use_dynamic_decay: bool,
    /// Bottleneck rank for dynamic decay LoRA projections (default `64`).
    #[serde(default = "default_decay_lora_rank")]
    pub decay_lora_rank: usize,
    /// Ties `lm_head` weights to the token embedding matrix `embed.weight`
    /// (`logits = ln_out(h) @ embed.weight^T`), saving `vocab_size * d_model` parameters.
    /// Defaults to `false` for backward compatibility.
    #[serde(default)]
    pub tie_embeddings: bool,
    /// Enables gradient checkpointing (block-level activation recomputation during backward)
    /// to reduce peak activation VRAM from `O(n_layers)` to `O(1)` blocks for 500M+ training.
    /// Defaults to `false` for backward compatibility.
    #[serde(default)]
    pub grad_checkpoint: bool,
    /// Task 8 ablation baseline: replaces LIF spikes with continuous `silu` (TimeMix) and
    /// `relu(x)^2` (ChannelMix) and uses dense FP32 `Linear` projections across all layers
    /// for apples-to-apples dense RWKV vs Spiking-RWKV × BitNet comparison.
    /// Defaults to `false` for backward compatibility.
    #[serde(default)]
    pub use_dense_baseline: bool,
    /// Fixed-Anchor Multiscale Decay: when `true`, `SpikingTimeMix::time_decay_raw` stores
    /// learnable deltas around the fixed multiscale anchor `w_c = -0.37 .. -5.50`
    /// (`effective_w_c = base_w_c + delta_c`), so AdamW weight decay pulls deltas toward `0`
    /// (preserving the full ~170-token multiscale half-life spectrum) instead of collapsing
    /// negative `time_decay_raw` toward `0`. Defaults to `false` for 100% backward compatibility.
    #[serde(default)]
    pub anchored_decay: bool,
    /// Enables BF16 Mixed Precision (Autocast) during forward/backward passes while keeping
    /// all `Param<Tensor<D>>` master weights, AdamW moments, LayerNorm reductions,
    /// AbsMean/AbsMax quantization scales, `time_decay_raw`/`exp(-exp(w))`, and cross-entropy
    /// losses strictly in FP32. Defaults to `false` for 100% backward compatibility with all
    /// existing FP32 checkpoints and configs.
    #[serde(default)]
    pub mixed_precision_bf16: bool,
    /// Optional per-layer ChannelMix FFN hidden widths (`d_ffn[l]`).
    ///
    /// When `None` (default), every layer uses `ffn_mult * d_model` for 100% backward
    /// compatibility with existing `115m` / `500m` / `3b` configs and `.snnp` checkpoints.
    /// When `Some(widths)`, `widths.len() == n_layers` and every `w` must satisfy
    /// `w % 32 == 0` and `w >= max(128, d_model)` (or `w > 0` for tiny unit-test configs
    /// when constructed explicitly via `with_d_ffn_per_layer`).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub d_ffn_per_layer: Option<Vec<usize>>,
    /// Optional hybrid TTT-Linear + GQA SWA layer grafting configuration.
    /// Defaults to disabled (empty `ttt_layers`/`swa_layers`) for 100% backward compatibility.
    #[serde(default)]
    pub hybrid: HybridLayerConfig,
}

impl Default for SpikingRwkvConfig {
    fn default() -> Self {
        Self::new(256, 256, 4)
    }
}

impl SpikingRwkvConfig {
    /// Creates a default Spiking-RWKV × BitNet b1.58 configuration.
    pub fn new(vocab_size: usize, d_model: usize, n_layers: usize) -> Self {
        Self {
            vocab_size,
            d_model,
            n_layers,
            ffn_mult: 4,
            lif: LifConfig::default(),
            use_bitlinear_v_proj: true,
            use_bitlinear_o_proj: true,
            use_bitlinear_all: false,
            use_dynamic_decay: false,
            decay_lora_rank: default_decay_lora_rank(),
            tie_embeddings: false,
            grad_checkpoint: false,
            use_dense_baseline: false,
            anchored_decay: false,
            mixed_precision_bf16: false,
            d_ffn_per_layer: None,
            hybrid: HybridLayerConfig::default(),
        }
    }

    /// Sets the FFN expansion multiplier (`d_ffn = ffn_mult * d_model`).
    pub fn with_ffn_mult(mut self, ffn_mult: usize) -> Self {
        self.ffn_mult = ffn_mult;
        self
    }

    /// Sets the [`LifConfig`] used by all LIF layers in the model.
    pub fn with_lif(mut self, lif: LifConfig) -> Self {
        self.lif = lif;
        self
    }

    /// Enables or disables ternary [`BitLinear`] on `SpikingChannelMix::v_proj`.
    pub fn with_bitlinear_v_proj(mut self, use_bitlinear: bool) -> Self {
        self.use_bitlinear_v_proj = use_bitlinear;
        self
    }

    /// Enables or disables ternary [`BitLinear`] on `SpikingTimeMix::o_proj`.
    pub fn with_bitlinear_o_proj(mut self, use_bitlinear: bool) -> Self {
        self.use_bitlinear_o_proj = use_bitlinear;
        self
    }

    /// Enables or disables Phase 3 full-block [`Int8BitLinear`] on all continuous-activation
    /// block projections (`TimeMix::{r,k,v}_proj`, `ChannelMix::{k,r}_proj`).
    pub fn with_bitlinear_all(mut self, enabled: bool) -> Self {
        self.use_bitlinear_all = enabled;
        self
    }

    /// Enables or disables TerSpike v2 RWKV-6-style data-dependent dynamic decay.
    pub fn with_dynamic_decay(mut self, enabled: bool) -> Self {
        self.use_dynamic_decay = enabled;
        self
    }

    /// Sets the LoRA bottleneck rank used when [`Self::use_dynamic_decay`] is enabled.
    pub fn with_decay_lora_rank(mut self, rank: usize) -> Self {
        self.decay_lora_rank = rank;
        self
    }

    /// Enables or disables weight tying between `embed` and `lm_head`.
    pub fn with_tie_embeddings(mut self, enabled: bool) -> Self {
        self.tie_embeddings = enabled;
        self
    }

    /// Enables or disables gradient checkpointing (block-level activation recomputation).
    pub fn with_grad_checkpoint(mut self, enabled: bool) -> Self {
        self.grad_checkpoint = enabled;
        self
    }

    /// Enables or disables dense RWKV baseline mode (`silu` / `relu^2` + dense `Linear` layers).
    pub fn with_dense_baseline(mut self, enabled: bool) -> Self {
        self.use_dense_baseline = enabled;
        self
    }

    /// Enables or disables Fixed-Anchor Multiscale Decay (`anchored_decay`).
    pub fn with_anchored_decay(mut self, enabled: bool) -> Self {
        self.anchored_decay = enabled;
        self
    }

    /// Enables or disables BF16 Mixed Precision (Autocast).
    pub fn with_mixed_precision_bf16(mut self, enabled: bool) -> Self {
        self.mixed_precision_bf16 = enabled;
        self
    }

    /// Sets the [`PrecisionMode`] (`Fp32` or `Bf16`).
    pub fn with_precision(mut self, mode: PrecisionMode) -> Self {
        self.mixed_precision_bf16 = mode.is_bf16();
        self
    }

    /// Configures hybrid TTT-Linear + GQA SWA layers on this model config.
    pub fn with_hybrid(mut self, hybrid: HybridLayerConfig) -> Self {
        self.hybrid = hybrid;
        self
    }

    /// Returns the configured [`PrecisionMode`].
    #[inline]
    pub fn precision_mode(&self) -> PrecisionMode {
        PrecisionMode::from_bf16_flag(self.mixed_precision_bf16)
    }

    /// Sets explicit per-layer ChannelMix FFN hidden widths (`d_ffn[l]`).
    pub fn with_d_ffn_per_layer(mut self, widths: Vec<usize>) -> Self {
        self.d_ffn_per_layer = Some(widths);
        self
    }

    /// Returns the default ChannelMix hidden dimension `ffn_mult * d_model`.
    #[inline]
    pub fn d_ffn(&self) -> usize {
        self.ffn_mult * self.d_model
    }

    /// Returns the ChannelMix hidden dimension for layer `layer_idx`, falling back to
    /// `self.d_ffn()` when `d_ffn_per_layer` is `None`.
    #[inline]
    pub fn d_ffn_for_layer(&self, layer_idx: usize) -> usize {
        match &self.d_ffn_per_layer {
            Some(widths) => widths[layer_idx],
            None => self.d_ffn(),
        }
    }

    /// Returns the resolved vector of per-layer FFN widths (length `n_layers`).
    pub fn resolved_d_ffn_per_layer(&self) -> Vec<usize> {
        match &self.d_ffn_per_layer {
            Some(widths) => widths.clone(),
            None => vec![self.d_ffn(); self.n_layers],
        }
    }

    /// Returns the maximum ChannelMix hidden width across all layers.
    #[inline]
    pub fn max_d_ffn(&self) -> usize {
        match &self.d_ffn_per_layer {
            Some(widths) => widths.iter().copied().max().unwrap_or_else(|| self.d_ffn()),
            None => self.d_ffn(),
        }
    }

    /// Validates `d_ffn_per_layer` invariants (`len == n_layers`, `w % 32 == 0`,
    /// `w >= max(128, d_model)` when `enforce_topology_floor` is `true`, otherwise `w > 0`).
    pub fn try_validate_d_ffn_per_layer(&self, enforce_topology_floor: bool) -> Result<(), String> {
        let Some(widths) = &self.d_ffn_per_layer else {
            return Ok(());
        };
        if widths.len() != self.n_layers {
            return Err(format!(
                "d_ffn_per_layer length ({}) != n_layers ({})",
                widths.len(),
                self.n_layers
            ));
        }
        let min_floor = if enforce_topology_floor {
            topology::min_ffn_width_for_model(self.d_model)
        } else {
            topology::FFN_CHANNEL_ALIGN
        };
        for (l, &w) in widths.iter().enumerate() {
            if w == 0 || !w.is_multiple_of(topology::FFN_CHANNEL_ALIGN) {
                return Err(format!(
                    "d_ffn_per_layer[{l}]={w} must be a non-zero multiple of {}",
                    topology::FFN_CHANNEL_ALIGN
                ));
            }
            if w < min_floor {
                return Err(format!(
                    "d_ffn_per_layer[{l}]={w} must be >= {min_floor} (d_model={})",
                    self.d_model
                ));
            }
        }
        Ok(())
    }

    /// Computes standard Transformer FP16/BF16 KV-cache storage in bytes at `context_len`:
    /// `2 (K, V) * n_layers * context_len * d_model * 2 bytes`.
    #[inline]
    pub fn transformer_kv_cache_bytes(&self, context_len: usize) -> u64 {
        4u64.saturating_mul(self.n_layers as u64)
            .saturating_mul(context_len as u64)
            .saturating_mul(self.d_model as u64)
    }

    /// Estimates exact parameter count, FP32 vs 2-bit packed weight storage, `O(1)` recurrent
    /// state size, and standard Transformer KV-cache comparison at `context_len` without
    /// allocating model tensors (for 15M / 50M / 1B / 3B / 7B scaling analysis).
    pub fn estimate_memory_budget(&self, context_len: usize) -> ScaleMemoryEstimate {
        self.validate();
        let d = self.d_model as u64;
        let v = self.vocab_size as u64;
        let l = self.n_layers as u64;
        let widths: Vec<u64> = (0..self.n_layers)
            .map(|idx| self.d_ffn_for_layer(idx) as u64)
            .collect();
        let sum_d_ffn: u64 = widths.iter().copied().sum();

        let d_words = d.div_ceil(32);

        let n_swa = self.hybrid.swa_layers.len() as u64;
        let n_ttt = self.hybrid.ttt_layers.len() as u64;
        let n_rwkv = l.saturating_sub(n_swa.saturating_add(n_ttt));

        // Embeddings, LM head (bias=false, skipped when tie_embeddings=true), and final LayerNorm (gamma + beta)
        let embed_params = v.saturating_mul(d);
        let lm_head_params = if self.tie_embeddings {
            0
        } else {
            d.saturating_mul(v)
        };
        let ln_out_params = 2u64.saturating_mul(d);

        // Per-layer common (all L layers): ln1(2d) + ln2(2d) + chan_mix_{k,r}(2d) = 6d
        let common_scalar_params = l.saturating_mul(6u64.saturating_mul(d));
        // Per-RWKV-TimeMix scalar params: time_decay(d) + time_mix_{r,k,v}(3d) = 4d
        let rwkv_scalar_params = n_rwkv.saturating_mul(4u64.saturating_mul(d));

        // Optional v2 dynamic decay LoRA params (RWKV layers only): time_mix_w(d) + decay_w1(d * rank) + decay_w2(rank * d)
        let dynamic_decay_params = if self.use_dynamic_decay {
            let r = self.decay_lora_rank as u64;
            n_rwkv.saturating_mul(
                2u64.saturating_mul(d)
                    .saturating_mul(r)
                    .saturating_add(d),
            )
        } else {
            0
        };

        let o_proj_params = d.saturating_mul(d);
        let sum_v_proj_ch_params = sum_d_ffn.saturating_mul(d);
        let tm_rkv_params = 3u64.saturating_mul(d).saturating_mul(d);
        let sum_ch_k_params = d.saturating_mul(sum_d_ffn);
        let sum_ch_r_params = l.saturating_mul(d.saturating_mul(d));

        let swa_params = if n_swa > 0 {
            let hd = d / (self.hybrid.swa_q_heads as u64);
            let kv_dim = (self.hybrid.swa_kv_heads as u64).saturating_mul(hd);
            let per_swa = 2u64
                .saturating_mul(d)
                .saturating_mul(d)
                .saturating_add(2u64.saturating_mul(d).saturating_mul(kv_dim));
            n_swa.saturating_mul(per_swa)
        } else {
            0
        };

        let ttt_params = if n_ttt > 0 {
            let h = self.hybrid.ttt_heads as u64;
            let hd = d / h;
            let per_ttt = 4u64
                .saturating_mul(d)
                .saturating_mul(d)
                .saturating_add(d.saturating_mul(h))
                .saturating_add(h.saturating_mul(hd).saturating_mul(hd))
                .saturating_add(2u64.saturating_mul(d));
            n_ttt.saturating_mul(per_ttt)
        } else {
            0
        };

        let rwkv_tm_proj_params = n_rwkv.saturating_mul(o_proj_params.saturating_add(tm_rkv_params));
        let ch_proj_params = sum_v_proj_ch_params
            .saturating_add(sum_ch_k_params)
            .saturating_add(sum_ch_r_params);

        let total_params = embed_params
            .saturating_add(lm_head_params)
            .saturating_add(ln_out_params)
            .saturating_add(common_scalar_params)
            .saturating_add(rwkv_scalar_params)
            .saturating_add(dynamic_decay_params)
            .saturating_add(rwkv_tm_proj_params)
            .saturating_add(ch_proj_params)
            .saturating_add(swa_params)
            .saturating_add(ttt_params);

        let mut ternary_params = 0u64;
        let mut packed_ternary_bytes = 0u64;

        // 2 bit-planes (pos_masks + neg_masks) * d_out * words_per_col * 4 bytes/u32
        let packed_bytes_for = |d_in_words: u64, d_out: u64| -> u64 {
            2u64.saturating_mul(d_out)
                .saturating_mul(d_in_words)
                .saturating_mul(4)
        };

        if !self.use_dense_baseline {
            if self.use_bitlinear_o_proj {
                ternary_params = ternary_params.saturating_add(n_rwkv.saturating_mul(o_proj_params));
                packed_ternary_bytes = packed_ternary_bytes
                    .saturating_add(n_rwkv.saturating_mul(packed_bytes_for(d_words, d)));
            }
            if self.use_bitlinear_v_proj {
                ternary_params = ternary_params.saturating_add(sum_v_proj_ch_params);
                for &d_ffn_l in &widths {
                    let ffn_words_l = d_ffn_l.div_ceil(32);
                    packed_ternary_bytes =
                        packed_ternary_bytes.saturating_add(packed_bytes_for(ffn_words_l, d));
                }
            }
            if self.use_bitlinear_all {
                ternary_params = ternary_params
                    .saturating_add(n_rwkv.saturating_mul(tm_rkv_params))
                    .saturating_add(sum_ch_k_params.saturating_add(sum_ch_r_params));
                packed_ternary_bytes = packed_ternary_bytes
                    .saturating_add(
                        n_rwkv.saturating_mul(3u64.saturating_mul(packed_bytes_for(d_words, d))),
                    )
                    .saturating_add(l.saturating_mul(packed_bytes_for(d_words, d)));
                for &d_ffn_l in &widths {
                    packed_ternary_bytes =
                        packed_ternary_bytes.saturating_add(packed_bytes_for(d_words, d_ffn_l));
                }
            }
        }

        let dense_params = total_params.saturating_sub(ternary_params);
        let fp32_weight_bytes = total_params.saturating_mul(4);
        let dense_weight_bytes = dense_params.saturating_mul(4);
        let total_packed_bytes = packed_ternary_bytes.saturating_add(dense_weight_bytes);
        let compression_ratio = if total_packed_bytes > 0 {
            (fp32_weight_bytes as f64) / (total_packed_bytes as f64)
        } else {
            1.0
        };

        // O(1) recurrent state: RWKV TimeMix (3d FP32) + ChannelMix (L*d + sum(d_ffn[l]) FP32)
        // + SWA Ring KV (2 * W * kv_h * d_h BF16) + TTT FastW (H * d_h^2 FP32).
        let rwkv_tm_state = n_rwkv.saturating_mul(3u64.saturating_mul(d)).saturating_mul(4);
        let chan_state = l
            .saturating_mul(d)
            .saturating_add(sum_d_ffn)
            .saturating_mul(4);
        let swa_state = if n_swa > 0 {
            let hd = d / (self.hybrid.swa_q_heads as u64);
            n_swa
                .saturating_mul(2)
                .saturating_mul(self.hybrid.swa_window as u64)
                .saturating_mul(self.hybrid.swa_kv_heads as u64)
                .saturating_mul(hd)
                .saturating_mul(2)
        } else {
            0
        };
        let ttt_state = if n_ttt > 0 {
            let h = self.hybrid.ttt_heads as u64;
            let hd = d / h;
            n_ttt
                .saturating_mul(h)
                .saturating_mul(hd)
                .saturating_mul(hd)
                .saturating_mul(4)
        } else {
            0
        };
        let state_bytes_o1 = rwkv_tm_state
            .saturating_add(chan_state)
            .saturating_add(swa_state)
            .saturating_add(ttt_state);

        let transformer_kv_cache_fp16_bytes = self.transformer_kv_cache_bytes(context_len);
        let transformer_kv_cache_fp32_bytes = transformer_kv_cache_fp16_bytes.saturating_mul(2);
        let kv_cache_savings_ratio_fp16 = if state_bytes_o1 > 0 {
            (transformer_kv_cache_fp16_bytes as f64) / (state_bytes_o1 as f64)
        } else {
            0.0
        };

        ScaleMemoryEstimate {
            context_len,
            total_params,
            ternary_params,
            dense_params,
            fp32_weight_bytes,
            packed_ternary_bytes,
            dense_weight_bytes,
            total_packed_bytes,
            compression_ratio,
            state_bytes_o1,
            transformer_kv_cache_fp16_bytes,
            transformer_kv_cache_fp32_bytes,
            kv_cache_savings_ratio_fp16,
        }
    }

    /// Validates configuration invariants.
    pub fn validate(&self) {
        assert!(self.vocab_size > 0, "vocab_size must be > 0");
        assert!(self.d_model > 0, "d_model must be > 0");
        assert!(self.n_layers > 0, "n_layers must be > 0");
        assert!(self.ffn_mult > 0, "ffn_mult must be > 0");
        if self.use_dynamic_decay {
            assert!(
                self.decay_lora_rank > 0,
                "decay_lora_rank must be > 0 when use_dynamic_decay is enabled"
            );
        }
        if let Err(msg) = self.try_validate_d_ffn_per_layer(true) {
            panic!("{msg}");
        }
        self.lif.validate();
        self.hybrid.validate(self.n_layers, self.d_model);
    }

    /// Initializes a [`SpikingRwkv`] model on `device`.
    pub fn init(&self, device: &Device) -> SpikingRwkv {
        SpikingRwkv::new(self.clone(), device)
    }
}

/// Analytical memory budget estimate for scaling analysis (15M / 50M / 1B / 3B / 7B)
/// computed by [`SpikingRwkvConfig::estimate_memory_budget`].
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct ScaleMemoryEstimate {
    /// Context length used for standard Transformer KV-cache comparison.
    pub context_len: usize,
    /// Total scalar parameter count across the entire model.
    pub total_params: u64,
    /// Number of ternary-quantized (`BitLinear` + `Int8BitLinear`) weight parameters.
    pub ternary_params: u64,
    /// Number of high-precision dense FP32 parameters (`embed`, `lm_head`, norms, non-ternary layers).
    pub dense_params: u64,
    /// Equivalent all-FP32 weight storage in bytes (`total_params * 4`).
    pub fp32_weight_bytes: u64,
    /// Packed 2-bit bitplane storage (`pos_masks` + `neg_masks`) in bytes.
    pub packed_ternary_bytes: u64,
    /// Dense FP32 parameter storage in bytes (`dense_params * 4`).
    pub dense_weight_bytes: u64,
    /// Total packed model weight storage in bytes (`packed_ternary_bytes + dense_weight_bytes`).
    pub total_packed_bytes: u64,
    /// Weight compression ratio (`fp32_weight_bytes / total_packed_bytes`).
    pub compression_ratio: f64,
    /// Exact `O(1)` recurrent state size in bytes (`n_layers * (4 * d_model + d_ffn) * 4`).
    pub state_bytes_o1: u64,
    /// Standard Transformer FP16/BF16 KV-cache bytes at `context_len` (`2 * L * T * D * 2`).
    pub transformer_kv_cache_fp16_bytes: u64,
    /// Standard Transformer FP32 KV-cache bytes at `context_len` (`2 * L * T * D * 4`).
    pub transformer_kv_cache_fp32_bytes: u64,
    /// Memory savings ratio of `O(1)` SNN state vs FP16 Transformer KV-cache at `context_len`.
    pub kv_cache_savings_ratio_fp16: f64,
}

/// Live memory accounting report for a [`PackedSpikingRwkv`] instance returned by
/// [`PackedSpikingRwkv::memory_report`].
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct PackedMemoryReport {
    /// Total scalar parameters in the model.
    pub total_params: usize,
    /// Number of ternary-quantized parameters (`PackedBitLinear` + `PackedInt8BitLinear`).
    pub ternary_params: usize,
    /// Total packed 2-bit bitplane bytes (`pos_masks` + `neg_masks`).
    pub packed_weight_bytes: usize,
    /// Total dense FP32 parameter bytes (embeddings, LM head, norms, non-ternary projections).
    pub dense_weight_bytes: usize,
    /// Total model weight bytes (`packed_weight_bytes + dense_weight_bytes`).
    pub total_model_bytes: usize,
    /// Equivalent all-FP32 weight bytes (`total_params * 4`).
    pub fp32_equivalent_bytes: usize,
    /// Weight compression ratio (`fp32_equivalent_bytes / total_model_bytes`).
    pub compression_ratio: f64,
    /// Exact `O(1)` recurrent state size in bytes for batch size 1.
    pub state_bytes_o1: usize,
}

/// Labels for the 5 half-life histogram buckets reported in [`LayerDecayDiagnostics`] and
/// [`DecayDiagnosticsReport`].
pub const HALF_LIFE_BUCKET_LABELS: [&str; 5] = ["<2", "2-8", "8-32", "32-128", ">=128"];

/// Per-layer diagnostic summary of `SpikingTimeMix` multiscale decay channels
/// (`decay_c = exp(-exp(time_decay_raw_c))`, half-life `t_1/2 = ln(2) / (-ln(decay_c))`).
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct LayerDecayDiagnostics {
    /// 0-based layer index.
    pub layer: usize,
    /// Number of channels (`d_model`) in this layer.
    pub num_channels: usize,
    /// Minimum channel decay `min(decay_c)`.
    pub min_decay: f32,
    /// Maximum channel decay `max(decay_c)`.
    pub max_decay: f32,
    /// Arithmetic mean channel decay `mean(decay_c)`.
    pub mean_decay: f32,
    /// Median channel half-life in tokens (`ln(2) / (-ln(decay))`).
    pub median_half_life: f32,
    /// Maximum channel half-life in tokens.
    pub max_half_life: f32,
    /// Fraction of channels with `decay >= 0.95` (half-life >= ~13.5 tokens).
    pub long_range_ratio_95: f32,
    /// Fraction of channels with `decay >= 0.99` (half-life >= ~69.0 tokens).
    pub long_range_ratio_99: f32,
    /// Channel counts across the 5 half-life buckets: `[<2, 2-8, 8-32, 32-128, >=128]`.
    pub half_life_histogram: [usize; 5],
}

/// Model-wide diagnostic report for `time_decay_raw` half-life distribution across all layers.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct DecayDiagnosticsReport {
    /// Number of Spiking-RWKV layers.
    pub n_layers: usize,
    /// Hidden channel dimension per layer (`d_model`).
    pub d_model: usize,
    /// Total channels across all layers (`n_layers * d_model`).
    pub total_channels: usize,
    /// Whether dynamic RWKV-6 LoRA decay is enabled in the model config.
    pub use_dynamic_decay: bool,
    /// Overall mean decay across all channels in all layers.
    pub overall_mean_decay: f32,
    /// Overall median half-life across all channels in all layers.
    pub overall_median_half_life: f32,
    /// Overall maximum half-life across all channels in all layers.
    pub overall_max_half_life: f32,
    /// Overall fraction of channels with `decay >= 0.95` (long-decay channel survival rate).
    pub overall_long_range_ratio_95: f32,
    /// Overall fraction of channels with `decay >= 0.99`.
    pub overall_long_range_ratio_99: f32,
    /// Aggregate channel counts across the 5 half-life buckets: `[<2, 2-8, 8-32, 32-128, >=128]`.
    pub overall_half_life_histogram: [usize; 5],
    /// Per-layer decay diagnostics.
    pub layers: Vec<LayerDecayDiagnostics>,
}

/// Converts a single decay value `d in (0, 1)` into its half-life in steps: `ln(2) / (-ln(d))`.
#[inline]
pub fn decay_to_half_life(decay: f32) -> f64 {
    let d = (decay as f64).clamp(1e-30, 1.0 - 1e-12);
    std::f64::consts::LN_2 / (-d.ln())
}

#[inline]
fn half_life_bucket_index(half_life: f64) -> usize {
    if half_life < 2.0 {
        0
    } else if half_life < 8.0 {
        1
    } else if half_life < 32.0 {
        2
    } else if half_life < 128.0 {
        3
    } else {
        4
    }
}

fn median_f64(sorted: &[f64]) -> f64 {
    if sorted.is_empty() {
        return 0.0;
    }
    let mid = sorted.len() / 2;
    if sorted.len() % 2 == 1 {
        sorted[mid]
    } else {
        0.5 * (sorted[mid - 1] + sorted[mid])
    }
}

pub(crate) fn build_decay_diagnostics_report(
    config: &SpikingRwkvConfig,
    per_layer_decays: &[(usize, Vec<f32>)],
) -> DecayDiagnosticsReport {
    let mut layers = Vec::with_capacity(per_layer_decays.len());
    let mut all_half_lives: Vec<f64> = Vec::with_capacity(per_layer_decays.len() * config.d_model);
    let mut overall_decay_sum = 0.0f64;
    let mut overall_cnt_95 = 0usize;
    let mut overall_cnt_99 = 0usize;
    let mut overall_hist = [0usize; 5];

    for (layer_idx, decays) in per_layer_decays {
        let layer_idx = *layer_idx;
        let n = decays.len();
        let mut min_d = f32::INFINITY;
        let mut max_d = f32::NEG_INFINITY;
        let mut sum_d = 0.0f64;
        let mut cnt_95 = 0usize;
        let mut cnt_99 = 0usize;
        let mut hist = [0usize; 5];
        let mut half_lives = Vec::with_capacity(n);

        for &d in decays {
            if d < min_d {
                min_d = d;
            }
            if d > max_d {
                max_d = d;
            }
            sum_d += d as f64;
            if d >= 0.95 {
                cnt_95 += 1;
            }
            if d >= 0.99 {
                cnt_99 += 1;
            }
            let hl = decay_to_half_life(d);
            hist[half_life_bucket_index(hl)] += 1;
            half_lives.push(hl);
        }

        half_lives.sort_by(f64::total_cmp);
        let median_hl = median_f64(&half_lives);
        let max_hl = half_lives.last().copied().unwrap_or(0.0);

        overall_decay_sum += sum_d;
        overall_cnt_95 += cnt_95;
        overall_cnt_99 += cnt_99;
        for (dst, src) in overall_hist.iter_mut().zip(hist.iter()) {
            *dst += *src;
        }
        all_half_lives.extend_from_slice(&half_lives);

        let denom = (n.max(1)) as f64;
        layers.push(LayerDecayDiagnostics {
            layer: layer_idx,
            num_channels: n,
            min_decay: if n > 0 { min_d } else { 0.0 },
            max_decay: if n > 0 { max_d } else { 0.0 },
            mean_decay: (sum_d / denom) as f32,
            median_half_life: median_hl as f32,
            max_half_life: max_hl as f32,
            long_range_ratio_95: (cnt_95 as f64 / denom) as f32,
            long_range_ratio_99: (cnt_99 as f64 / denom) as f32,
            half_life_histogram: hist,
        });
    }

    all_half_lives.sort_by(f64::total_cmp);
    let total_channels = all_half_lives.len();
    let total_denom = (total_channels.max(1)) as f64;

    DecayDiagnosticsReport {
        n_layers: config.n_layers,
        d_model: config.d_model,
        total_channels,
        use_dynamic_decay: config.use_dynamic_decay,
        overall_mean_decay: (overall_decay_sum / total_denom) as f32,
        overall_median_half_life: median_f64(&all_half_lives) as f32,
        overall_max_half_life: all_half_lives.last().copied().unwrap_or(0.0) as f32,
        overall_long_range_ratio_95: (overall_cnt_95 as f64 / total_denom) as f32,
        overall_long_range_ratio_99: (overall_cnt_99 as f64 / total_denom) as f32,
        overall_half_life_histogram: overall_hist,
        layers,
    }
}

/// Projection layer accepting LIF spikes, configurable between ternary [`BitLinear`]
/// and dense [`Linear`] for ablation studies.
///
/// Uses explicit `Option` slots so Burn's `SafetensorsStore` snapshot keys remain
/// deterministic and flat across checkpoint save/load roundtrips.
#[derive(Module, Debug)]
pub struct SpikeProj {
    /// Ternary BitNet b1.58 projection (active when `use_bitlinear == true`).
    pub bit: Option<BitLinear>,
    /// Dense FP32 linear projection (active when `use_bitlinear == false`).
    pub dense: Option<Linear>,
    #[module(skip)]
    pub(crate) d_in: usize,
    #[module(skip)]
    pub(crate) d_out: usize,
}

impl SpikeProj {
    /// Initializes either a [`BitLinear`] or a bias-free [`Linear`] projection.
    pub fn new(d_in: usize, d_out: usize, use_bitlinear: bool, device: &Device) -> Self {
        if use_bitlinear {
            Self {
                bit: Some(BitLinear::new(d_in, d_out, device)),
                dense: None,
                d_in,
                d_out,
            }
        } else {
            Self {
                bit: None,
                dense: Some(
                    LinearConfig::new(d_in, d_out)
                        .with_bias(false)
                        .init(device),
                ),
                d_in,
                d_out,
            }
        }
    }

    /// Returns `true` if this projection uses [`BitLinear`].
    #[inline]
    pub fn is_bitlinear(&self) -> bool {
        self.bit.is_some()
    }

    /// Returns total number of weight parameters (`d_in * d_out`).
    #[inline]
    pub fn num_weights(&self) -> usize {
        self.d_in * self.d_out
    }

    /// Sequence forward `[B, T, d_in] -> ([B, T, d_out], Option<w_zero_tensor>)`.
    pub fn forward_3d_with_zero_tensor(&self, x: Tensor<3>) -> (Tensor<3>, Option<Tensor<1>>) {
        self.forward_3d_with_zero_tensor_precision(x, false)
    }

    /// Precision-aware sequence forward `[B, T, d_in] -> ([B, T, d_out], Option<w_zero_tensor>)`.
    pub fn forward_3d_with_zero_tensor_precision(
        &self,
        x: Tensor<3>,
        use_bf16: bool,
    ) -> (Tensor<3>, Option<Tensor<1>>) {
        if let Some(bit) = &self.bit {
            let (y, wz) = bit.forward_3d_with_zero_tensor_precision(x, use_bf16);
            (y, Some(wz))
        } else if let Some(dense) = &self.dense {
            (linear_forward_precision(dense, x, use_bf16), None)
        } else {
            unreachable!("SpikeProj must hold either bit or dense")
        }
    }

    /// Fast training sequence forward `[B, T, d_in] -> ([B, T, d_out], Option<w_zero_tensor>)`
    /// using [`StepWeightCache`] when `self.bit` is active.
    pub fn forward_3d_fast(
        &self,
        x: Tensor<3>,
        cache: &StepWeightCache,
        use_bf16: bool,
    ) -> (Tensor<3>, Option<Tensor<1>>) {
        if let Some(bit) = &self.bit {
            let (y, wz) = bit.forward_3d_fast(x, cache, use_bf16);
            (y, Some(wz))
        } else if let Some(dense) = &self.dense {
            (linear_forward_precision(dense, x, use_bf16), None)
        } else {
            unreachable!("SpikeProj must hold either bit or dense")
        }
    }

    /// Single-step forward `[B, d_in] -> [B, d_out]`.
    pub fn forward_2d(&self, x: Tensor<2>) -> Tensor<2> {
        self.forward_2d_precision(x, false)
    }

    /// Precision-aware single-step forward `[B, d_in] -> [B, d_out]`.
    pub fn forward_2d_precision(&self, x: Tensor<2>, use_bf16: bool) -> Tensor<2> {
        if let Some(bit) = &self.bit {
            bit.forward_2d_precision(x, use_bf16)
        } else if let Some(dense) = &self.dense {
            linear_forward_precision(dense, x, use_bf16)
        } else {
            unreachable!("SpikeProj must hold either bit or dense")
        }
    }

    fn to_packed(&self) -> PackedSpikeProj {
        if let Some(bit) = &self.bit {
            PackedSpikeProj::Bit(PackedBitLinear::from_bit_linear(bit))
        } else if let Some(dense) = &self.dense {
            PackedSpikeProj::Dense(CpuLinear::from_burn_linear(dense))
        } else {
            unreachable!("SpikeProj must hold either bit or dense")
        }
    }
}

/// Computes the logarithmic multiscale anchor vector `w_c` for `SpikingTimeMix` (Section 2.2):
///
/// `w_c = -0.37 - 5.13 * (c / (d_model - 1))` for `d_model > 1` (and `-0.37` for `d_model == 1`),
/// so `decay_c = exp(-exp(w_c))` spans `~0.50` at `c = 0` to `~0.996` (~170-token half-life)
/// at `c = d_model - 1`.
pub fn multiscale_decay_raw_vec(d_model: usize) -> Vec<f32> {
    assert!(d_model > 0, "d_model must be > 0");
    if d_model == 1 {
        return vec![-0.37f32];
    }
    let denom = (d_model - 1) as f32;
    (0..d_model)
        .map(|c| -0.37f32 - 5.13f32 * (c as f32) / denom)
        .collect()
}

/// Computes the logarithmic multiscale initialization vector `w_c` for `SpikingTimeMix`
/// (alias for [`multiscale_decay_raw_vec`]).
pub fn multiscale_time_decay_init_raw(d_model: usize) -> Vec<f32> {
    multiscale_decay_raw_vec(d_model)
}

/// Computes the 1-step shifted sequence `x_prev` for RWKV token shift:
/// `x_prev[:, 0, :] = 0`, `x_prev[:, t, :] = x[:, t - 1, :]` for `t >= 1`.
fn token_shift_seq(x: &Tensor<3>) -> Tensor<3> {
    let [batch, seq_len, channels] = x.dims();
    let device = x.device();
    if seq_len == 0 {
        return Tensor::<3>::zeros([batch, 0, channels], &device);
    }
    let zero_first = Tensor::<3>::zeros([batch, 1, channels], &device);
    if seq_len == 1 {
        return zero_first;
    }
    let shifted = x.clone().slice([0..batch, 0..seq_len - 1, 0..channels]);
    Tensor::cat(vec![zero_first, shifted], 1)
}

/// Computes `x * mix + x_prev * (1 - mix)` with `mix: [C]` broadcast over `[B, T, C]`.
fn mix_seq(x: &Tensor<3>, x_prev: &Tensor<3>, mix: Tensor<1>) -> Tensor<3> {
    let m = mix.unsqueeze_dim::<2>(0).unsqueeze_dim::<3>(0);
    let one_minus_m = m.clone().neg() + 1.0;
    x.clone() * m + x_prev.clone() * one_minus_m
}

/// Computes `x * mix + x_prev * (1 - mix)` with `mix: [C]` broadcast over `[B, C]`.
fn mix_step(x: &Tensor<2>, x_prev: &Tensor<2>, mix: Tensor<1>) -> Tensor<2> {
    let m = mix.unsqueeze_dim::<2>(0);
    let one_minus_m = m.clone().neg() + 1.0;
    x.clone() * m + x_prev.clone() * one_minus_m
}

fn init_mix_param(d_model: usize, value: f32, device: &Device) -> Param<Tensor<1>> {
    Param::initialized(
        ParamId::new(),
        Tensor::<1>::from_data(TensorData::new(vec![value; d_model], [d_model]), device),
    )
    .set_require_grad(true)
}

pub(crate) fn linear_forward_precision<const D: usize>(
    layer: &Linear,
    x: Tensor<D>,
    use_bf16: bool,
) -> Tensor<D> {
    if !use_bf16 {
        return layer.forward(x);
    }
    let x_bf16 = x.cast(FloatDType::BF16);
    let w_bf16 = layer.weight.val().cast(FloatDType::BF16);
    let b_bf16 = layer.bias.as_ref().map(|b| b.val().cast(FloatDType::BF16));
    burn::tensor::module::linear(x_bf16, w_bf16, b_bf16)
}

fn forward_cont_3d_precision(
    dense: &Option<Linear>,
    bit: &Option<Int8BitLinear>,
    x: Tensor<3>,
    use_bf16: bool,
) -> (Tensor<3>, Option<(Tensor<1>, usize)>) {
    if let Some(layer) = bit {
        let (y, wz) = layer.forward_3d_with_zero_tensor_precision(x, use_bf16);
        (y, Some((wz, layer.d_in() * layer.d_out())))
    } else if let Some(layer) = dense {
        (linear_forward_precision(layer, x, use_bf16), None)
    } else {
        unreachable!("continuous projection must hold either dense Linear or Int8BitLinear")
    }
}

fn forward_cont_3d_fast(
    dense: &Option<Linear>,
    bit: &Option<Int8BitLinear>,
    x: Tensor<3>,
    cache: &StepWeightCache,
    use_bf16: bool,
) -> (Tensor<3>, Option<(Tensor<1>, usize)>) {
    if let Some(layer) = bit {
        let (y, wz) = layer.forward_3d_fast(x, cache, use_bf16);
        (y, Some((wz, layer.d_in() * layer.d_out())))
    } else if let Some(layer) = dense {
        (linear_forward_precision(layer, x, use_bf16), None)
    } else {
        unreachable!("continuous projection must hold either dense Linear or Int8BitLinear")
    }
}

fn forward_cont_2d_precision(
    dense: &Option<Linear>,
    bit: &Option<Int8BitLinear>,
    x: Tensor<2>,
    use_bf16: bool,
) -> Tensor<2> {
    if let Some(layer) = bit {
        layer.forward_2d_precision(x, use_bf16)
    } else if let Some(layer) = dense {
        linear_forward_precision(layer, x, use_bf16)
    } else {
        unreachable!("continuous projection must hold either dense Linear or Int8BitLinear")
    }
}

fn combine_weighted_w_zero(items: &[Option<(Tensor<1>, usize)>]) -> Option<Tensor<1>> {
    let mut sum: Option<Tensor<1>> = None;
    let mut total_weights = 0usize;
    for item in items.iter().flatten() {
        let (wz, n) = item;
        let weighted = wz.clone() * (*n as f32);
        sum = Some(match sum {
            Some(acc) => acc + weighted,
            None => weighted,
        });
        total_weights += *n;
    }
    if total_weights == 0 {
        None
    } else {
        sum.map(|s| s / (total_weights as f32))
    }
}

fn pack_cont_proj(dense: &Option<Linear>, bit: &Option<Int8BitLinear>) -> PackedContProj {
    if let Some(layer) = bit {
        PackedContProj::Int8Bit(PackedInt8BitLinear::from_int8_bit_linear(layer))
    } else if let Some(layer) = dense {
        PackedContProj::Dense(CpuLinear::from_burn_linear(layer))
    } else {
        unreachable!("continuous projection must hold either dense Linear or Int8BitLinear")
    }
}

/// Spiking-RWKV TimeMix layer with per-channel learnable multiscale decay,
/// 1-step RWKV token shift, variance-normalized `O(1)` recurrent state, and
/// LIF spiking output projection.
///
/// Forward equations (Sections 2.2 & 3.2):
/// - `x_r, x_k, x_v = mix(x_t, x_{t-1})` (learnable per-channel token shift)
/// - `decay = exp(-exp(time_decay_raw))` in `(0, 1)^{d_model}`
/// - `state_t = state_{t-1} * decay + sigmoid(k_t) * v_t`
/// - `s_t = LIF(state_t * sqrt(1 - decay^2))` (unit-variance across all timescales, pure 0/1 or ISN spikes)
/// - `out_t = sigmoid(r_t) * o_proj(s_t)` (`o_proj` takes pure LIF spikes; `BitLinear` by default)
#[derive(Module, Debug)]
pub struct SpikingTimeMix {
    /// Learnable raw log-log decay parameters `w_c` of shape `[d_model]`.
    pub time_decay_raw: Param<Tensor<1>>,
    /// Learnable token-shift interpolation for receptance `[d_model]`.
    pub time_mix_r: Param<Tensor<1>>,
    /// Learnable token-shift interpolation for key `[d_model]`.
    pub time_mix_k: Param<Tensor<1>>,
    /// Learnable token-shift interpolation for value `[d_model]`.
    pub time_mix_v: Param<Tensor<1>>,
    /// Learnable token-shift interpolation for dynamic decay `[d_model]`
    /// (active when `use_dynamic_decay == true`).
    pub time_mix_w: Option<Param<Tensor<1>>>,
    /// Dynamic decay LoRA down-projection `d_model -> rank`, bias-free
    /// (active when `use_dynamic_decay == true`).
    pub decay_w1: Option<Linear>,
    /// Dynamic decay LoRA up-projection `rank -> d_model`, bias-free
    /// (active when `use_dynamic_decay == true`).
    pub decay_w2: Option<Linear>,
    /// Dense receptance projection `d_model -> d_model` (active when `use_bitlinear_all == false`).
    pub r_proj: Option<Linear>,
    /// Dense key projection `d_model -> d_model` (active when `use_bitlinear_all == false`).
    pub k_proj: Option<Linear>,
    /// Dense value projection `d_model -> d_model` (active when `use_bitlinear_all == false`).
    pub v_proj: Option<Linear>,
    /// Phase 3 INT8+ternary receptance projection (active when `use_bitlinear_all == true`).
    pub r_proj_bit: Option<Int8BitLinear>,
    /// Phase 3 INT8+ternary key projection (active when `use_bitlinear_all == true`).
    pub k_proj_bit: Option<Int8BitLinear>,
    /// Phase 3 INT8+ternary value projection (active when `use_bitlinear_all == true`).
    pub v_proj_bit: Option<Int8BitLinear>,
    /// Output projection taking LIF spikes (`BitLinear` or `Linear`).
    pub o_proj: SpikeProj,
    /// Token-as-Time LIF neuron configuration.
    #[module(skip)]
    pub lif: LifConfig,
    /// Model channel dimension `d_model`.
    #[module(skip)]
    pub d_model: usize,
    /// When `true`, replaces LIF spiking with continuous `silu` for dense RWKV baseline ablation.
    #[module(skip)]
    pub use_dense_baseline: bool,
    /// When `true`, `time_decay_raw` stores learnable deltas around `multiscale_decay_raw_vec(d_model)`.
    #[module(skip)]
    pub anchored_decay: bool,
    /// When `true`, enables BF16 mixed-precision autocast on matmuls and activation regions
    /// while keeping master weights, `time_decay_raw`, and `exp(-exp(w))` in FP32.
    #[module(skip)]
    pub mixed_precision_bf16: bool,
}

/// Output of [`SpikingTimeMix::forward`].
#[derive(Clone, Debug)]
pub struct TimeMixOutput {
    /// Layer output `[B, T, d_model]`.
    pub out: Tensor<3>,
    /// On-device `[1]` firing rate `mean(S > 0)`.
    pub fire_rate_tensor: Tensor<1>,
    /// On-device `[1]` weight zero ratio if `o_proj` is `BitLinear`.
    pub w_zero_tensor: Option<Tensor<1>>,
}

/// Output of [`SpikingTimeMix::forward_step`].
#[derive(Clone, Debug)]
pub struct TimeMixStepOutput {
    /// Layer output `[B, d_model]`.
    pub out: Tensor<2>,
    /// Updated recurrent RWKV state `[B, d_model]`.
    pub next_state: Tensor<2>,
    /// Updated LIF membrane potential `[B, d_model]`.
    pub next_lif_v: Tensor<2>,
    /// Current input stored as next step's `prev_x` `[B, d_model]`.
    pub next_prev_x: Tensor<2>,
    /// On-device `[1]` step firing rate `mean(S > 0)`.
    pub fire_rate_tensor: Tensor<1>,
}

impl SpikingTimeMix {
    /// Initializes a [`SpikingTimeMix`] layer with multiscale decay initialization
    /// (dense continuous projections, `use_bitlinear_all = false`).
    pub fn new(
        d_model: usize,
        lif: LifConfig,
        use_bitlinear_o_proj: bool,
        device: &Device,
    ) -> Self {
        Self::new_with_bitlinear_all(d_model, lif, use_bitlinear_o_proj, false, device)
    }

    /// Initializes a [`SpikingTimeMix`] layer with optional Phase 3 full-block
    /// [`Int8BitLinear`] on `r_proj`, `k_proj`, and `v_proj` (`use_dynamic_decay = false`).
    pub fn new_with_bitlinear_all(
        d_model: usize,
        lif: LifConfig,
        use_bitlinear_o_proj: bool,
        use_bitlinear_all: bool,
        device: &Device,
    ) -> Self {
        Self::new_with_options(
            d_model,
            lif,
            use_bitlinear_o_proj,
            use_bitlinear_all,
            false,
            default_decay_lora_rank(),
            device,
        )
    }

    /// Initializes a [`SpikingTimeMix`] layer with full TerSpike v2 options, including
    /// Phase 3 [`Int8BitLinear`] projections and RWKV-6-style dynamic decay LoRA.
    pub fn new_with_options(
        d_model: usize,
        lif: LifConfig,
        use_bitlinear_o_proj: bool,
        use_bitlinear_all: bool,
        use_dynamic_decay: bool,
        decay_lora_rank: usize,
        device: &Device,
    ) -> Self {
        Self::new_with_full_options(
            d_model,
            lif,
            use_bitlinear_o_proj,
            use_bitlinear_all,
            use_dynamic_decay,
            decay_lora_rank,
            false,
            device,
        )
    }

    /// Initializes a [`SpikingTimeMix`] layer with full TerSpike v2 options including dense RWKV baseline mode.
    #[allow(clippy::too_many_arguments)]
    pub fn new_with_full_options(
        d_model: usize,
        lif: LifConfig,
        use_bitlinear_o_proj: bool,
        use_bitlinear_all: bool,
        use_dynamic_decay: bool,
        decay_lora_rank: usize,
        use_dense_baseline: bool,
        device: &Device,
    ) -> Self {
        Self::new_with_all_options(
            d_model,
            lif,
            use_bitlinear_o_proj,
            use_bitlinear_all,
            use_dynamic_decay,
            decay_lora_rank,
            use_dense_baseline,
            false,
            device,
        )
    }

    /// Initializes a [`SpikingTimeMix`] layer with all TerSpike v2 options including
    /// dense RWKV baseline mode and Fixed-Anchor Multiscale Decay (`anchored_decay`).
    #[allow(clippy::too_many_arguments)]
    pub fn new_with_all_options(
        d_model: usize,
        lif: LifConfig,
        use_bitlinear_o_proj: bool,
        use_bitlinear_all: bool,
        use_dynamic_decay: bool,
        decay_lora_rank: usize,
        use_dense_baseline: bool,
        anchored_decay: bool,
        device: &Device,
    ) -> Self {
        let effective_bitlinear_o = use_bitlinear_o_proj && !use_dense_baseline;
        let effective_bitlinear_all = use_bitlinear_all && !use_dense_baseline;
        lif.validate();
        let time_decay_raw = if anchored_decay {
            Param::initialized(ParamId::new(), Tensor::<1>::zeros([d_model], device))
                .set_require_grad(true)
        } else {
            let raw_init = multiscale_decay_raw_vec(d_model);
            Param::initialized(
                ParamId::new(),
                Tensor::<1>::from_data(TensorData::new(raw_init, [d_model]), device),
            )
            .set_require_grad(true)
        };
        let time_mix_r = init_mix_param(d_model, 0.5, device);
        let time_mix_k = init_mix_param(d_model, 0.5, device);
        let time_mix_v = init_mix_param(d_model, 0.5, device);

        let (time_mix_w, decay_w1, decay_w2) = if use_dynamic_decay {
            assert!(
                decay_lora_rank > 0,
                "decay_lora_rank must be > 0 when use_dynamic_decay is enabled"
            );
            let w1_std = 1.0 / (d_model as f64).sqrt();
            (
                Some(init_mix_param(d_model, 0.5, device)),
                Some(
                    LinearConfig::new(d_model, decay_lora_rank)
                        .with_bias(false)
                        .with_initializer(Initializer::Normal {
                            mean: 0.0,
                            std: w1_std,
                        })
                        .init(device),
                ),
                Some(
                    LinearConfig::new(decay_lora_rank, d_model)
                        .with_bias(false)
                        .with_initializer(Initializer::Normal {
                            mean: 0.0,
                            std: 1e-3,
                        })
                        .init(device),
                ),
            )
        } else {
            (None, None, None)
        };

        let v_std = 1.5 / (d_model as f64).sqrt();

        let (r_proj, k_proj, v_proj, r_proj_bit, k_proj_bit, v_proj_bit) =
            if effective_bitlinear_all {
                (
                    None,
                    None,
                    None,
                    Some(Int8BitLinear::new(d_model, d_model, device)),
                    Some(Int8BitLinear::new(d_model, d_model, device)),
                    Some(Int8BitLinear::new_with_std(d_model, d_model, v_std, device)),
                )
            } else {
                (
                    Some(
                        LinearConfig::new(d_model, d_model)
                            .with_bias(false)
                            .init(device),
                    ),
                    Some(
                        LinearConfig::new(d_model, d_model)
                            .with_bias(false)
                            .init(device),
                    ),
                    Some(
                        LinearConfig::new(d_model, d_model)
                            .with_bias(false)
                            .with_initializer(Initializer::Normal {
                                mean: 0.0,
                                std: v_std,
                            })
                            .init(device),
                    ),
                    None,
                    None,
                    None,
                )
            };
        let o_proj = SpikeProj::new(d_model, d_model, effective_bitlinear_o, device);

        Self {
            time_decay_raw,
            time_mix_r,
            time_mix_k,
            time_mix_v,
            time_mix_w,
            decay_w1,
            decay_w2,
            r_proj,
            k_proj,
            v_proj,
            r_proj_bit,
            k_proj_bit,
            v_proj_bit,
            o_proj,
            lif,
            d_model,
            use_dense_baseline,
            anchored_decay,
            mixed_precision_bf16: false,
        }
    }

    #[inline]
    fn bf16_active(&self, device: &Device) -> bool {
        self.mixed_precision_bf16 && device.supports_dtype(FloatDType::BF16)
    }

    /// Migrates a legacy (`anchored_decay == false`) `SpikingTimeMix` to Fixed-Anchor
    /// Multiscale Decay (`anchored_decay == true`) with zero output discontinuity by setting
    /// `time_decay_raw <- loaded_w - base_w_c` (preserving `ParamId` and autodiff gradient flow).
    pub fn convert_to_anchored_decay(mut self) -> Self {
        if self.anchored_decay {
            return self;
        }
        let old_id = self.time_decay_raw.id;
        let loaded_w = self.time_decay_raw.val();
        let device = loaded_w.device();
        let base_w = Tensor::<1>::from_data(
            TensorData::new(multiscale_decay_raw_vec(self.d_model), [self.d_model]),
            &device,
        );
        let mut delta_w = (loaded_w - base_w).detach();
        if delta_w.is_autodiff() {
            delta_w = delta_w.set_require_grad(true);
        }
        self.time_decay_raw = Param::initialized(old_id, delta_w).set_require_grad(true);
        self.anchored_decay = true;
        self
    }

    /// Returns the total number of ternary weights (`BitLinear` + `Int8BitLinear`) in this layer.
    pub fn ternary_num_weights(&self) -> usize {
        let mut total = 0usize;
        if self.o_proj.is_bitlinear() {
            total += self.o_proj.num_weights();
        }
        if let Some(r) = &self.r_proj_bit {
            total += r.d_in() * r.d_out();
        }
        if let Some(k) = &self.k_proj_bit {
            total += k.d_in() * k.d_out();
        }
        if let Some(v) = &self.v_proj_bit {
            total += v.d_in() * v.d_out();
        }
        total
    }

    /// Returns the effective raw log-log decay vector `w_c` of shape `[d_model]`.
    ///
    /// When `anchored_decay == true`, returns `base_w_c + self.time_decay_raw.val()`,
    /// where `base_w_c = multiscale_decay_raw_vec(d_model)`. Otherwise returns
    /// `self.time_decay_raw.val()` directly.
    pub fn effective_time_decay_raw(&self) -> Tensor<1> {
        let raw = self.time_decay_raw.val();
        if self.anchored_decay {
            let device = raw.device();
            let base_w = Tensor::<1>::from_data(
                TensorData::new(multiscale_decay_raw_vec(self.d_model), [self.d_model]),
                &device,
            );
            base_w + raw
        } else {
            raw
        }
    }

    /// Computes per-channel decay `decay_c = exp(-exp(w_c))` of shape `[d_model]`.
    pub fn time_decay(&self) -> Tensor<1> {
        self.effective_time_decay_raw().exp().neg().exp()
    }

    /// Computes variance-preserving steady-state scale `sqrt(max(1 - decay^2, 1e-6))`
    /// so all decay timescales (`0.50 .. 0.996`) enter LIF with balanced unit gain.
    fn state_norm_scale<const D: usize>(decay: &Tensor<D>) -> Tensor<D> {
        (decay.clone().powi_scalar(2).neg() + 1.0)
            .clamp_min(1e-6)
            .sqrt()
    }

    /// Sequence forward pass over `[B, T, d_model]`, starting from zero recurrent state
    /// and zero LIF membrane potential.
    pub fn forward(&self, x: Tensor<3>) -> TimeMixOutput {
        let device = x.device();
        let use_bf16 = self.bf16_active(&device);
        let x_prev = token_shift_seq(&x);
        let xr = mix_seq(&x, &x_prev, self.time_mix_r.val());
        let xk = mix_seq(&x, &x_prev, self.time_mix_k.val());
        let xv = mix_seq(&x, &x_prev, self.time_mix_v.val());

        let (r_raw, r_wz) = forward_cont_3d_precision(&self.r_proj, &self.r_proj_bit, xr, use_bf16);
        let (k_raw, k_wz) = forward_cont_3d_precision(&self.k_proj, &self.k_proj_bit, xk, use_bf16);
        let (v, v_wz) = forward_cont_3d_precision(&self.v_proj, &self.v_proj_bit, xv, use_bf16);
        let r = sigmoid(r_raw);
        let k = sigmoid(k_raw);
        let kv = k * v;

        let lif_in = if let (Some(time_mix_w), Some(decay_w1), Some(decay_w2)) =
            (&self.time_mix_w, &self.decay_w1, &self.decay_w2)
        {
            let xw = mix_seq(&x, &x_prev, time_mix_w.val());
            let lora_h = linear_forward_precision(decay_w1, xw, use_bf16).tanh();
            // Keep time_decay_raw, delta_w, exp(-exp(w_t)), and norm_scale strictly in FP32
            // so long-range decays (e.g. 0.996 / 0.9985) never round to 1.0 or 0.992 in BF16.
            let delta_w = linear_forward_precision(decay_w2, lora_h, use_bf16).cast(FloatDType::F32);
            let base_w = self
                .effective_time_decay_raw()
                .unsqueeze_dim::<2>(0)
                .unsqueeze_dim::<3>(0);
            let w_t = (base_w + delta_w).clamp(-8.0, 2.0);
            let decay_t = w_t.exp().neg().exp();
            let norm_scale = Self::state_norm_scale(&decay_t);
            let state_seq = fused_time_decay_scan_dynamic(kv, decay_t);
            let norm_scale = if use_bf16 {
                norm_scale.cast(FloatDType::BF16)
            } else {
                norm_scale
            };
            state_seq * norm_scale
        } else {
            let decay = self.time_decay(); // [d_model] strictly FP32
            let norm_scale = Self::state_norm_scale(&decay)
                .unsqueeze_dim::<2>(0)
                .unsqueeze_dim::<3>(0); // [1, 1, d_model] FP32
            let state_seq = fused_time_decay_scan(kv, decay);
            let norm_scale = if use_bf16 {
                norm_scale.cast(FloatDType::BF16)
            } else {
                norm_scale
            };
            state_seq * norm_scale
        };

        let (act, fire_rate_tensor) = if self.use_dense_baseline {
            (silu(lif_in), Tensor::<1>::ones([1], &device))
        } else {
            let spikes = fused_lif_forward_seq(lif_in, &self.lif);
            let fr = firing_rate_tensor(&spikes).cast(FloatDType::F32);
            (spikes, fr)
        };
        let (o_out, o_wz) = self
            .o_proj
            .forward_3d_with_zero_tensor_precision(act, use_bf16);
        let out = r * o_out;

        let w_zero_tensor = combine_weighted_w_zero(&[
            r_wz,
            k_wz,
            v_wz,
            o_wz.map(|wz| (wz, self.o_proj.num_weights())),
        ]);

        TimeMixOutput {
            out,
            fire_rate_tensor,
            w_zero_tensor,
        }
    }

    /// Fast training sequence forward pass over `[B, T, d_model]` using [`StepWeightCache`]
    /// (zero per-microstep weight quantizations; skips redundant per-layer `w_zero` reduction
    /// when `cache.cached_w_zero_tensor()` is already precomputed).
    pub fn forward_train_fast(&self, x: Tensor<3>, cache: &StepWeightCache) -> TimeMixOutput {
        self.forward_train_fast_with_prequant_r(x, None, cache)
    }

    fn forward_train_fast_with_prequant_r(
        &self,
        x: Tensor<3>,
        prequant_r: Option<(Tensor<3>, Tensor<3>)>,
        cache: &StepWeightCache,
    ) -> TimeMixOutput {
        let device = x.device();
        let use_bf16 = self.bf16_active(&device);
        let x_prev = token_shift_seq(&x);
        let xk = mix_seq(&x, &x_prev, self.time_mix_k.val());
        let xv = mix_seq(&x, &x_prev, self.time_mix_v.val());

        let (r_raw, r_wz) = match (prequant_r, &self.r_proj_bit) {
            (Some((x_q_ste, act_scale)), Some(r_bit)) => {
                let (y, wz) =
                    r_bit.forward_3d_fast_prequantized(x_q_ste, act_scale, cache, use_bf16);
                (y, Some((wz, r_bit.d_in() * r_bit.d_out())))
            }
            _ => {
                let xr = mix_seq(&x, &x_prev, self.time_mix_r.val());
                forward_cont_3d_fast(&self.r_proj, &self.r_proj_bit, xr, cache, use_bf16)
            }
        };
        let (k_raw, k_wz) =
            forward_cont_3d_fast(&self.k_proj, &self.k_proj_bit, xk, cache, use_bf16);
        let (v, v_wz) = forward_cont_3d_fast(&self.v_proj, &self.v_proj_bit, xv, cache, use_bf16);
        let r = sigmoid(r_raw);
        let k = sigmoid(k_raw);
        let kv = k * v;

        let lif_in = if let (Some(time_mix_w), Some(decay_w1), Some(decay_w2)) =
            (&self.time_mix_w, &self.decay_w1, &self.decay_w2)
        {
            let xw = mix_seq(&x, &x_prev, time_mix_w.val());
            let lora_h = linear_forward_precision(decay_w1, xw, use_bf16).tanh();
            let delta_w =
                linear_forward_precision(decay_w2, lora_h, use_bf16).cast(FloatDType::F32);
            let base_w = self
                .effective_time_decay_raw()
                .unsqueeze_dim::<2>(0)
                .unsqueeze_dim::<3>(0);
            let w_t = (base_w + delta_w).clamp(-8.0, 2.0);
            let decay_t = w_t.exp().neg().exp();
            let norm_scale = Self::state_norm_scale(&decay_t);
            let state_seq = fused_time_decay_scan_dynamic(kv, decay_t);
            let norm_scale = if use_bf16 {
                norm_scale.cast(FloatDType::BF16)
            } else {
                norm_scale
            };
            state_seq * norm_scale
        } else {
            let decay = self.time_decay();
            let norm_scale = Self::state_norm_scale(&decay)
                .unsqueeze_dim::<2>(0)
                .unsqueeze_dim::<3>(0);
            let state_seq = fused_time_decay_scan(kv, decay);
            let norm_scale = if use_bf16 {
                norm_scale.cast(FloatDType::BF16)
            } else {
                norm_scale
            };
            state_seq * norm_scale
        };

        let (act, fire_rate_tensor) = if self.use_dense_baseline {
            let inner_dev = x.clone().without_autodiff().device();
            (silu(lif_in), Tensor::<1>::ones([1], &inner_dev))
        } else {
            let spikes = fused_lif_forward_seq(lif_in, &self.lif);
            let fr = firing_rate_tensor(&spikes.clone().without_autodiff()).cast(FloatDType::F32);
            (spikes, fr)
        };
        let (o_out, o_wz) = self.o_proj.forward_3d_fast(act, cache, use_bf16);
        let out = r * o_out;

        let w_zero_tensor = if cache.cached_w_zero_tensor().is_some() {
            None
        } else {
            combine_weighted_w_zero(&[
                r_wz,
                k_wz,
                v_wz,
                o_wz.map(|wz| (wz, self.o_proj.num_weights())),
            ])
        };

        TimeMixOutput {
            out,
            fire_rate_tensor,
            w_zero_tensor,
        }
    }

    /// Single-step `O(1)` recurrent forward pass over `[B, d_model]`.
    pub fn forward_step(
        &self,
        x: Tensor<2>,
        time_state: Tensor<2>,
        lif_v: Tensor<2>,
        prev_x: Tensor<2>,
    ) -> TimeMixStepOutput {
        let device = x.device();
        let use_bf16 = self.bf16_active(&device);
        let xr = mix_step(&x, &prev_x, self.time_mix_r.val());
        let xk = mix_step(&x, &prev_x, self.time_mix_k.val());
        let xv = mix_step(&x, &prev_x, self.time_mix_v.val());

        let r = sigmoid(forward_cont_2d_precision(
            &self.r_proj,
            &self.r_proj_bit,
            xr,
            use_bf16,
        ));
        let k = sigmoid(forward_cont_2d_precision(
            &self.k_proj,
            &self.k_proj_bit,
            xk,
            use_bf16,
        ))
        .cast(FloatDType::F32);
        let v = forward_cont_2d_precision(&self.v_proj, &self.v_proj_bit, xv, use_bf16)
            .cast(FloatDType::F32);

        let (next_state, lif_in) = if let (Some(time_mix_w), Some(decay_w1), Some(decay_w2)) =
            (&self.time_mix_w, &self.decay_w1, &self.decay_w2)
        {
            let xw = mix_step(&x, &prev_x, time_mix_w.val());
            let lora_h = linear_forward_precision(decay_w1, xw, use_bf16).tanh();
            let delta_w = linear_forward_precision(decay_w2, lora_h, use_bf16).cast(FloatDType::F32);
            let base_w = self.effective_time_decay_raw().unsqueeze_dim::<2>(0);
            let w_t = (base_w + delta_w).clamp(-8.0, 2.0);
            let decay_t = w_t.exp().neg().exp();
            let norm_scale = Self::state_norm_scale(&decay_t);
            let next_state = time_state * decay_t + k * v;
            let lif_in = next_state.clone() * norm_scale;
            (next_state, lif_in)
        } else {
            let decay_1d = self.time_decay();
            let norm_scale = Self::state_norm_scale(&decay_1d).unsqueeze_dim::<2>(0); // [1, d_model]
            let decay = decay_1d.unsqueeze_dim::<2>(0); // [1, d_model]
            let next_state = time_state * decay + k * v;
            let lif_in = next_state.clone() * norm_scale;
            (next_state, lif_in)
        };

        let (act, next_lif_v, fire_rate_tensor) = if self.use_dense_baseline {
            (silu(lif_in), lif_v, Tensor::<1>::ones([1], &device))
        } else {
            let (spikes, next_v) = lif_step(lif_in, lif_v, &self.lif);
            let fr = firing_rate_tensor(&spikes).cast(FloatDType::F32);
            (spikes, next_v, fr)
        };
        let o_out = self.o_proj.forward_2d_precision(act, use_bf16);
        let out = (r * o_out).cast(FloatDType::F32);

        TimeMixStepOutput {
            out,
            next_state,
            next_lif_v,
            next_prev_x: x,
            fire_rate_tensor,
        }
    }
}

/// Spiking-RWKV ChannelMix (FFN) layer with 1-step token shift and LIF spikes feeding ternary `v_proj`.
///
/// Forward equations (Section 3.2):
/// - `x_k, x_r = mix(x_t, x_{t-1})` (learnable per-channel token shift)
/// - `k_t = k_proj(x_k)` (`d_model -> d_ffn`)
/// - `s_t = LIF(k_t)` (pure 0/1 or ISN spikes of width `d_ffn = ffn_mult * d_model`)
/// - `out_t = sigmoid(r_proj(x_r)) * v_proj(s_t)` (`v_proj` is `BitLinear` by default)
#[derive(Module, Debug)]
pub struct SpikingChannelMix {
    /// Learnable token-shift interpolation for key `[d_model]`.
    pub time_mix_k: Param<Tensor<1>>,
    /// Learnable token-shift interpolation for receptance `[d_model]`.
    pub time_mix_r: Param<Tensor<1>>,
    /// Dense expansion projection `d_model -> d_ffn` (active when `use_bitlinear_all == false`).
    pub k_proj: Option<Linear>,
    /// Dense output receptance gate `d_model -> d_model` (active when `use_bitlinear_all == false`).
    pub r_proj: Option<Linear>,
    /// Phase 3 INT8+ternary expansion projection (active when `use_bitlinear_all == true`).
    pub k_proj_bit: Option<Int8BitLinear>,
    /// Phase 3 INT8+ternary receptance gate (active when `use_bitlinear_all == true`).
    pub r_proj_bit: Option<Int8BitLinear>,
    /// Value projection taking LIF spikes `d_ffn -> d_model` (`BitLinear` by default).
    pub v_proj: SpikeProj,
    /// Token-as-Time LIF neuron configuration.
    #[module(skip)]
    pub lif: LifConfig,
    /// Model dimension `d_model`.
    #[module(skip)]
    pub d_model: usize,
    /// Expanded FFN dimension `d_ffn = ffn_mult * d_model`.
    #[module(skip)]
    pub d_ffn: usize,
    /// When `true`, replaces LIF spiking with continuous `relu(x)^2` for dense RWKV baseline ablation.
    #[module(skip)]
    pub use_dense_baseline: bool,
    /// When `true`, enables BF16 mixed-precision autocast on matmuls and FFN LIF activations.
    #[module(skip)]
    pub mixed_precision_bf16: bool,
}

/// Output of [`SpikingChannelMix::forward`].
#[derive(Clone, Debug)]
pub struct ChannelMixOutput {
    /// Layer output `[B, T, d_model]`.
    pub out: Tensor<3>,
    /// On-device `[1]` firing rate `mean(S > 0)`.
    pub fire_rate_tensor: Tensor<1>,
    /// On-device `[1]` weight zero ratio if `v_proj` is `BitLinear`.
    pub w_zero_tensor: Option<Tensor<1>>,
}

/// Output of [`SpikingChannelMix::forward_step`].
#[derive(Clone, Debug)]
pub struct ChannelMixStepOutput {
    /// Layer output `[B, d_model]`.
    pub out: Tensor<2>,
    /// Updated LIF membrane potential `[B, d_ffn]`.
    pub next_lif_v: Tensor<2>,
    /// Current input stored as next step's `prev_x` `[B, d_model]`.
    pub next_prev_x: Tensor<2>,
    /// On-device `[1]` step firing rate `mean(S > 0)`.
    pub fire_rate_tensor: Tensor<1>,
}

impl SpikingChannelMix {
    /// Initializes a [`SpikingChannelMix`] layer (dense continuous projections,
    /// `use_bitlinear_all = false`).
    pub fn new(
        d_model: usize,
        d_ffn: usize,
        lif: LifConfig,
        use_bitlinear_v_proj: bool,
        device: &Device,
    ) -> Self {
        Self::new_with_bitlinear_all(d_model, d_ffn, lif, use_bitlinear_v_proj, false, device)
    }

    /// Initializes a [`SpikingChannelMix`] layer with optional Phase 3 full-block
    /// [`Int8BitLinear`] on `k_proj` and `r_proj`.
    pub fn new_with_bitlinear_all(
        d_model: usize,
        d_ffn: usize,
        lif: LifConfig,
        use_bitlinear_v_proj: bool,
        use_bitlinear_all: bool,
        device: &Device,
    ) -> Self {
        Self::new_with_options(
            d_model,
            d_ffn,
            lif,
            use_bitlinear_v_proj,
            use_bitlinear_all,
            false,
            device,
        )
    }

    /// Initializes a [`SpikingChannelMix`] layer with optional full-block ternary projections
    /// and dense RWKV baseline mode.
    pub fn new_with_options(
        d_model: usize,
        d_ffn: usize,
        lif: LifConfig,
        use_bitlinear_v_proj: bool,
        use_bitlinear_all: bool,
        use_dense_baseline: bool,
        device: &Device,
    ) -> Self {
        let effective_bitlinear_v = use_bitlinear_v_proj && !use_dense_baseline;
        let effective_bitlinear_all = use_bitlinear_all && !use_dense_baseline;
        lif.validate();
        let time_mix_k = init_mix_param(d_model, 0.5, device);
        let time_mix_r = init_mix_param(d_model, 0.5, device);
        let (k_proj, r_proj, k_proj_bit, r_proj_bit) = if effective_bitlinear_all {
            (
                None,
                None,
                Some(Int8BitLinear::new(d_model, d_ffn, device)),
                Some(Int8BitLinear::new(d_model, d_model, device)),
            )
        } else {
            (
                Some(
                    LinearConfig::new(d_model, d_ffn)
                        .with_bias(false)
                        .init(device),
                ),
                Some(
                    LinearConfig::new(d_model, d_model)
                        .with_bias(false)
                        .init(device),
                ),
                None,
                None,
            )
        };
        let v_proj = SpikeProj::new(d_ffn, d_model, effective_bitlinear_v, device);

        Self {
            time_mix_k,
            time_mix_r,
            k_proj,
            r_proj,
            k_proj_bit,
            r_proj_bit,
            v_proj,
            lif,
            d_model,
            d_ffn,
            use_dense_baseline,
            mixed_precision_bf16: false,
        }
    }

    #[inline]
    fn bf16_active(&self, device: &Device) -> bool {
        self.mixed_precision_bf16 && device.supports_dtype(FloatDType::BF16)
    }

    /// Returns the total number of ternary weights (`BitLinear` + `Int8BitLinear`) in this layer.
    pub fn ternary_num_weights(&self) -> usize {
        let mut total = 0usize;
        if self.v_proj.is_bitlinear() {
            total += self.v_proj.num_weights();
        }
        if let Some(k) = &self.k_proj_bit {
            total += k.d_in() * k.d_out();
        }
        if let Some(r) = &self.r_proj_bit {
            total += r.d_in() * r.d_out();
        }
        total
    }

    /// Sequence forward pass over `[B, T, d_model]`.
    pub fn forward(&self, x: Tensor<3>) -> ChannelMixOutput {
        let device = x.device();
        let use_bf16 = self.bf16_active(&device);
        let x_prev = token_shift_seq(&x);
        let xk = mix_seq(&x, &x_prev, self.time_mix_k.val());
        let xr = mix_seq(&x, &x_prev, self.time_mix_r.val());

        let (k, k_wz) = forward_cont_3d_precision(&self.k_proj, &self.k_proj_bit, xk, use_bf16);
        let (act, fire_rate_tensor) = if self.use_dense_baseline {
            (relu(k).powi_scalar(2), Tensor::<1>::ones([1], &device))
        } else {
            let spikes = fused_lif_forward_seq(k, &self.lif);
            let fr = firing_rate_tensor(&spikes).cast(FloatDType::F32);
            (spikes, fr)
        };
        let (kv, v_wz) = self
            .v_proj
            .forward_3d_with_zero_tensor_precision(act, use_bf16);
        let (r_raw, r_wz) = forward_cont_3d_precision(&self.r_proj, &self.r_proj_bit, xr, use_bf16);
        let r = sigmoid(r_raw);
        let out = r * kv;

        let w_zero_tensor = combine_weighted_w_zero(&[
            k_wz,
            r_wz,
            v_wz.map(|wz| (wz, self.v_proj.num_weights())),
        ]);

        ChannelMixOutput {
            out,
            fire_rate_tensor,
            w_zero_tensor,
        }
    }

    /// No-grad validation forward pass returning `(out [B, T, d_model], per_channel_fire_sum [d_ffn])`
    /// where `per_channel_fire_sum[i]` is the total number of firing tokens across `[B, T]` for channel `i`.
    pub(crate) fn forward_with_channel_fire_sum(&self, x: Tensor<3>) -> (Tensor<3>, Vec<f32>) {
        let device = x.device();
        let use_bf16 = self.bf16_active(&device);
        let x_prev = token_shift_seq(&x);
        let xk = mix_seq(&x, &x_prev, self.time_mix_k.val());
        let xr = mix_seq(&x, &x_prev, self.time_mix_r.val());

        let (k, _) = forward_cont_3d_precision(&self.k_proj, &self.k_proj_bit, xk, use_bf16);
        let (act, fire_sum_vec) = if self.use_dense_baseline {
            let a = relu(k).powi_scalar(2);
            let counts = a
                .clone()
                .detach()
                .greater_elem(0.0)
                .float()
                .cast(FloatDType::F32)
                .sum_dim(0)
                .sum_dim(1)
                .reshape([self.d_ffn])
                .into_data()
                .try_to_vec::<f32>()
                .expect("dense channel fire_sum must convert to Vec<f32>");
            (a, counts)
        } else {
            let spikes = fused_lif_forward_seq(k, &self.lif);
            let counts = spikes
                .clone()
                .detach()
                .abs()
                .greater_elem(0.0)
                .float()
                .cast(FloatDType::F32)
                .sum_dim(0)
                .sum_dim(1)
                .reshape([self.d_ffn])
                .into_data()
                .try_to_vec::<f32>()
                .expect("LIF channel fire_sum must convert to Vec<f32>");
            (spikes, counts)
        };
        let (kv, _) = self
            .v_proj
            .forward_3d_with_zero_tensor_precision(act, use_bf16);
        let (r_raw, _) = forward_cont_3d_precision(&self.r_proj, &self.r_proj_bit, xr, use_bf16);
        let r = sigmoid(r_raw);
        let out = r * kv;
        (out, fire_sum_vec)
    }

    /// Fast training sequence forward pass over `[B, T, d_model]` using [`StepWeightCache`].
    pub fn forward_train_fast(&self, x: Tensor<3>, cache: &StepWeightCache) -> ChannelMixOutput {
        self.forward_train_fast_with_prequant_k(x, None, cache)
    }

    fn forward_train_fast_with_prequant_k(
        &self,
        x: Tensor<3>,
        prequant_k: Option<(Tensor<3>, Tensor<3>)>,
        cache: &StepWeightCache,
    ) -> ChannelMixOutput {
        let device = x.device();
        let use_bf16 = self.bf16_active(&device);
        let x_prev = token_shift_seq(&x);
        let xr = mix_seq(&x, &x_prev, self.time_mix_r.val());

        let (k, k_wz) = match (prequant_k, &self.k_proj_bit) {
            (Some((x_q_ste, act_scale)), Some(k_bit)) => {
                let (y, wz) =
                    k_bit.forward_3d_fast_prequantized(x_q_ste, act_scale, cache, use_bf16);
                (y, Some((wz, k_bit.d_in() * k_bit.d_out())))
            }
            _ => {
                let xk = mix_seq(&x, &x_prev, self.time_mix_k.val());
                forward_cont_3d_fast(&self.k_proj, &self.k_proj_bit, xk, cache, use_bf16)
            }
        };
        let (act, fire_rate_tensor) = if self.use_dense_baseline {
            let inner_dev = x.clone().without_autodiff().device();
            (relu(k).powi_scalar(2), Tensor::<1>::ones([1], &inner_dev))
        } else {
            let spikes = fused_lif_forward_seq(k, &self.lif);
            let fr = firing_rate_tensor(&spikes.clone().without_autodiff()).cast(FloatDType::F32);
            (spikes, fr)
        };
        let (kv, v_wz) = self.v_proj.forward_3d_fast(act, cache, use_bf16);
        let (r_raw, r_wz) =
            forward_cont_3d_fast(&self.r_proj, &self.r_proj_bit, xr, cache, use_bf16);
        let r = sigmoid(r_raw);
        let out = r * kv;

        let w_zero_tensor = if cache.cached_w_zero_tensor().is_some() {
            None
        } else {
            combine_weighted_w_zero(&[
                k_wz,
                r_wz,
                v_wz.map(|wz| (wz, self.v_proj.num_weights())),
            ])
        };

        ChannelMixOutput {
            out,
            fire_rate_tensor,
            w_zero_tensor,
        }
    }

    /// Single-step `O(1)` forward pass over `[B, d_model]`.
    pub fn forward_step(
        &self,
        x: Tensor<2>,
        lif_v: Tensor<2>,
        prev_x: Tensor<2>,
    ) -> ChannelMixStepOutput {
        let device = x.device();
        let use_bf16 = self.bf16_active(&device);
        let xk = mix_step(&x, &prev_x, self.time_mix_k.val());
        let xr = mix_step(&x, &prev_x, self.time_mix_r.val());

        let k = forward_cont_2d_precision(&self.k_proj, &self.k_proj_bit, xk, use_bf16)
            .cast(FloatDType::F32);
        let (act, next_lif_v, fire_rate_tensor) = if self.use_dense_baseline {
            (relu(k).powi_scalar(2), lif_v, Tensor::<1>::ones([1], &device))
        } else {
            let (spikes, next_v) = lif_step(k, lif_v, &self.lif);
            let fr = firing_rate_tensor(&spikes).cast(FloatDType::F32);
            (spikes, next_v, fr)
        };
        let kv = self.v_proj.forward_2d_precision(act, use_bf16);
        let r = sigmoid(forward_cont_2d_precision(
            &self.r_proj,
            &self.r_proj_bit,
            xr,
            use_bf16,
        ));
        let out = (r * kv).cast(FloatDType::F32);

        ChannelMixStepOutput {
            out,
            next_lif_v,
            next_prev_x: x,
            fire_rate_tensor,
        }
    }
}

/// Pre-LayerNorm residual Spiking-RWKV (or grafted SWA / TTT-Linear) block (`TimeMix` + `ChannelMix`).
///
/// Uses explicit `Option` slots so Burn's `SafetensorsStore` key paths (`blocks.i.time_mix.*`)
/// remain 100% backward-compatible with all pure-RWKV checkpoints.
#[derive(Module, Debug)]
pub struct SpikingRwkvBlock {
    /// Pre-TimeMix LayerNorm.
    pub ln1: LayerNorm,
    /// Spiking-RWKV TimeMix sub-layer (`Some` for RWKV layers, `None` for grafted SWA/TTT layers).
    pub time_mix: Option<SpikingTimeMix>,
    /// Grafted GQA Sliding Window Attention TimeMix sub-layer (`Some` for SWA layers).
    pub swa_time_mix: Option<HybridSwaTimeMix>,
    /// Grafted Multi-Head TTT-Linear TimeMix sub-layer (`Some` for TTT layers).
    pub ttt_time_mix: Option<TttLinearTimeMix>,
    /// Pre-ChannelMix LayerNorm.
    pub ln2: LayerNorm,
    /// Spiking ChannelMix sub-layer.
    pub channel_mix: SpikingChannelMix,
}

/// Output of a single [`SpikingRwkvBlock::forward`] call.
#[derive(Clone, Debug)]
pub struct BlockOutput {
    /// Residual block output `[B, T, d_model]`.
    pub out: Tensor<3>,
    /// Optional on-device `[1]` TimeMix firing rate (`Some` for RWKV layers, `None` for SWA/TTT).
    pub time_fire_rate: Option<Tensor<1>>,
    /// On-device `[1]` ChannelMix firing rate.
    pub chan_fire_rate: Tensor<1>,
    /// Optional on-device `[1]` TimeMix ternary weight zero ratio.
    pub time_w_zero: Option<Tensor<1>>,
    /// Optional on-device `[1]` ChannelMix ternary weight zero ratio.
    pub chan_w_zero: Option<Tensor<1>>,
}

impl SpikingRwkvBlock {
    /// Initializes a pure-RWKV [`SpikingRwkvBlock`] (or layer 0 according to `config.hybrid`).
    pub fn new(config: &SpikingRwkvConfig, device: &Device) -> Self {
        Self::new_for_layer(config, 0, device)
    }

    /// Initializes a [`SpikingRwkvBlock`] for `layer_idx`, dispatching `TimeMix` according to
    /// `config.hybrid.layer_kind(layer_idx)` and ChannelMix width according to `config.d_ffn_for_layer(layer_idx)`.
    pub fn new_for_layer(config: &SpikingRwkvConfig, layer_idx: usize, device: &Device) -> Self {
        let d_model = config.d_model;
        let d_ffn = config.d_ffn_for_layer(layer_idx);
        let (time_mix, swa_time_mix, ttt_time_mix) = match config.hybrid.layer_kind(layer_idx) {
            TimeMixKind::Rwkv => {
                let mut tm = SpikingTimeMix::new_with_all_options(
                    d_model,
                    config.lif.clone(),
                    config.use_bitlinear_o_proj,
                    config.use_bitlinear_all,
                    config.use_dynamic_decay,
                    config.decay_lora_rank,
                    config.use_dense_baseline,
                    config.anchored_decay,
                    device,
                );
                tm.mixed_precision_bf16 = config.mixed_precision_bf16;
                (Some(tm), None, None)
            }
            TimeMixKind::Swa => {
                let swa = HybridSwaTimeMix::new(
                    d_model,
                    config.hybrid.swa_q_heads,
                    config.hybrid.swa_kv_heads,
                    config.hybrid.swa_window,
                    config.hybrid.rope_theta,
                    false,
                    config.mixed_precision_bf16,
                    device,
                );
                (None, Some(swa), None)
            }
            TimeMixKind::Ttt => {
                let ttt = TttLinearTimeMix::new(
                    d_model,
                    config.hybrid.ttt_heads,
                    config.hybrid.ttt_chunk_size,
                    config.hybrid.ttt_ridge_lambda,
                    false,
                    config.mixed_precision_bf16,
                    device,
                );
                (None, None, Some(ttt))
            }
        };
        let mut channel_mix = SpikingChannelMix::new_with_options(
            d_model,
            d_ffn,
            config.lif.clone(),
            config.use_bitlinear_v_proj,
            config.use_bitlinear_all,
            config.use_dense_baseline,
            device,
        );
        channel_mix.mixed_precision_bf16 = config.mixed_precision_bf16;
        Self {
            ln1: LayerNormConfig::new(d_model).init(device),
            time_mix,
            swa_time_mix,
            ttt_time_mix,
            ln2: LayerNormConfig::new(d_model).init(device),
            channel_mix,
        }
    }

    /// Initializes a pure-RWKV [`SpikingRwkvBlock`] with an explicit ChannelMix width `d_ffn`
    /// (used by [`crate::topology::grow_depth`]).
    pub(crate) fn new_rwkv_with_d_ffn(
        config: &SpikingRwkvConfig,
        d_ffn: usize,
        device: &Device,
    ) -> Self {
        let d_model = config.d_model;
        let mut tm = SpikingTimeMix::new_with_all_options(
            d_model,
            config.lif.clone(),
            config.use_bitlinear_o_proj,
            config.use_bitlinear_all,
            config.use_dynamic_decay,
            config.decay_lora_rank,
            config.use_dense_baseline,
            config.anchored_decay,
            device,
        );
        tm.mixed_precision_bf16 = config.mixed_precision_bf16;
        let mut channel_mix = SpikingChannelMix::new_with_options(
            d_model,
            d_ffn,
            config.lif.clone(),
            config.use_bitlinear_v_proj,
            config.use_bitlinear_all,
            config.use_dense_baseline,
            device,
        );
        channel_mix.mixed_precision_bf16 = config.mixed_precision_bf16;
        Self {
            ln1: LayerNormConfig::new(d_model).init(device),
            time_mix: Some(tm),
            swa_time_mix: None,
            ttt_time_mix: None,
            ln2: LayerNormConfig::new(d_model).init(device),
            channel_mix,
        }
    }

    /// Returns the active [`TimeMixKind`] of this block.
    #[inline]
    pub fn time_mix_kind(&self) -> TimeMixKind {
        match (&self.time_mix, &self.swa_time_mix, &self.ttt_time_mix) {
            (Some(_), None, None) => TimeMixKind::Rwkv,
            (None, Some(_), None) => TimeMixKind::Swa,
            (None, None, Some(_)) => TimeMixKind::Ttt,
            _ => panic!("SpikingRwkvBlock must have exactly one TimeMix variant active"),
        }
    }

    /// Returns the number of ternary weights in this block's TimeMix (`0` for SWA/TTT).
    #[inline]
    pub fn time_mix_ternary_num_weights(&self) -> usize {
        self.time_mix
            .as_ref()
            .map_or(0, SpikingTimeMix::ternary_num_weights)
    }

    /// Sets the runtime [`PrecisionMode`] on the active TimeMix and `channel_mix`.
    pub fn set_precision(&mut self, mode: PrecisionMode) {
        let bf16 = mode.is_bf16();
        if let Some(tm) = &mut self.time_mix {
            tm.mixed_precision_bf16 = bf16;
        }
        if let Some(swa) = &mut self.swa_time_mix {
            swa.mixed_precision_bf16 = bf16;
        }
        if let Some(ttt) = &mut self.ttt_time_mix {
            ttt.mixed_precision_bf16 = bf16;
        }
        self.channel_mix.mixed_precision_bf16 = bf16;
    }

    /// Executes one full Pre-LayerNorm residual block (`TimeMix` + `ChannelMix`).
    ///
    /// Residual stream `x` and `LayerNorm` (`ln1`, `ln2`) stay in FP32 to prevent deep residual
    /// drift while `TimeMix` and `ChannelMix` execute matmuls/activations in BF16 when enabled.
    pub fn forward(&self, x: Tensor<3>) -> BlockOutput {
        let h1 = self.ln1.forward(x.clone());
        let (tm_delta, time_fire_rate, time_w_zero) = if let Some(tm) = &self.time_mix {
            let tm_out = tm.forward(h1);
            (
                tm_out.out.cast(FloatDType::F32),
                Some(tm_out.fire_rate_tensor),
                tm_out.w_zero_tensor,
            )
        } else if let Some(swa) = &self.swa_time_mix {
            (swa.forward(h1).cast(FloatDType::F32), None, None)
        } else if let Some(ttt) = &self.ttt_time_mix {
            (ttt.forward(h1).cast(FloatDType::F32), None, None)
        } else {
            unreachable!("SpikingRwkvBlock must hold one active TimeMix")
        };
        let x = x + tm_delta;
        let cm_out = self.channel_mix.forward(self.ln2.forward(x.clone()));
        let out = x + cm_out.out.cast(FloatDType::F32);
        BlockOutput {
            out,
            time_fire_rate,
            chan_fire_rate: cm_out.fire_rate_tensor,
            time_w_zero,
            chan_w_zero: cm_out.w_zero_tensor,
        }
    }

    /// Executes one full Pre-LayerNorm residual block (`TimeMix` + `ChannelMix`) using
    /// [`StepWeightCache`] and custom 1-node STE projections for `--train-fast`.
    ///
    /// Uses Burn's native FP32 `LayerNorm` (`ln1` / `ln2`) rather than the experimental
    /// `fused_ln_tokenshift_ste` CubeCL kernel, which exhibited intermittent NaNs at large
    /// `B*T >= 4096` sequences under CUDA/WSL2.
    pub fn forward_train_fast(&self, x: Tensor<3>, cache: &StepWeightCache) -> BlockOutput {
        let (tm_delta, time_fire_rate, time_w_zero) = if let Some(tm) = &self.time_mix {
            let h1 = self.ln1.forward(x.clone());
            let tm_out = tm.forward_train_fast(h1, cache);
            (
                tm_out.out.cast(FloatDType::F32),
                Some(tm_out.fire_rate_tensor),
                tm_out.w_zero_tensor,
            )
        } else if let Some(swa) = &self.swa_time_mix {
            let h1 = self.ln1.forward(x.clone());
            (swa.forward(h1).cast(FloatDType::F32), None, None)
        } else if let Some(ttt) = &self.ttt_time_mix {
            let h1 = self.ln1.forward(x.clone());
            (ttt.forward(h1).cast(FloatDType::F32), None, None)
        } else {
            unreachable!("SpikingRwkvBlock must hold one active TimeMix")
        };
        let x = x + tm_delta;
        let cm_out = self
            .channel_mix
            .forward_train_fast(self.ln2.forward(x.clone()), cache);
        let out = x + cm_out.out.cast(FloatDType::F32);
        BlockOutput {
            out,
            time_fire_rate,
            chan_fire_rate: cm_out.fire_rate_tensor,
            time_w_zero,
            chan_w_zero: cm_out.w_zero_tensor,
        }
    }

    /// Migrates this block's `SpikingTimeMix` (if present) to Fixed-Anchor Multiscale Decay.
    /// Non-RWKV (`swa`/`ttt`) blocks are returned unchanged.
    pub fn convert_to_anchored_decay(mut self) -> Self {
        self.time_mix = self
            .time_mix
            .map(SpikingTimeMix::convert_to_anchored_decay);
        self
    }
}

/// Per-layer TimeMix `O(1)` state variant for [`SpikingRwkv::forward_step`].
#[allow(clippy::large_enum_variant)]
#[derive(Clone, Debug)]
pub enum TimeMixState {
    /// Spiking-RWKV recurrent state + LIF membrane + token shift.
    Rwkv {
        /// Recurrent TimeMix state `[B, d_model]`.
        time_state: Tensor<2>,
        /// TimeMix LIF membrane potential `[B, d_model]`.
        time_lif_v: Tensor<2>,
        /// Previous normalized input for TimeMix token shift `[B, d_model]`.
        time_prev_x: Tensor<2>,
    },
    /// Grafted GQA-SWA fixed ring-buffer KV cache.
    Swa(SwaLayerState),
    /// Grafted TTT-Linear per-head fast weights `W_t`.
    Ttt(TttLayerState),
}

/// Per-layer `O(1)` recurrent state for [`SpikingRwkv::forward_step`].
#[derive(Clone, Debug)]
pub struct RwkvLayerState {
    /// TimeMix-specific `O(1)` state (RWKV / SWA ring buffer / TTT fast weights).
    pub time: TimeMixState,
    /// ChannelMix LIF membrane potential `[B, d_ffn]`.
    pub channel_lif_v: Tensor<2>,
    /// Previous normalized input for ChannelMix token shift `[B, d_model]`.
    pub channel_prev_x: Tensor<2>,
}

/// Complete `O(1)` recurrent state across all layers for autoregressive inference.
#[derive(Clone, Debug)]
pub struct RwkvState {
    /// Per-layer states (`layers.len() == n_layers`).
    pub layers: Vec<RwkvLayerState>,
}

impl RwkvState {
    /// Returns the number of layers in this state.
    #[inline]
    pub fn n_layers(&self) -> usize {
        self.layers.len()
    }

    /// Returns the batch size `B` of this state (or `0` if empty).
    #[inline]
    pub fn batch_size(&self) -> usize {
        self.layers
            .first()
            .map(|l| l.channel_lif_v.dims()[0])
            .unwrap_or(0)
    }
}

/// Output of [`SpikingRwkv::forward`].
#[derive(Clone, Debug)]
pub struct ForwardOutput {
    /// Next-token prediction logits of shape `[B, T, vocab_size]`.
    pub logits: Tensor<3>,
    /// Element-weighted average spike firing rate `r_spike = mean(S > 0)` across all LIF layers.
    pub avg_fire_rate: f32,
    /// Element-weighted average quantized weight zero ratio `w_zero = mean(W_q == 0)` across all
    /// `BitLinear` layers (`0.0` if no `BitLinear` layers are enabled).
    pub avg_w_zero: f32,
    /// Effective active synapse rate `eff_ops = avg_fire_rate * (1 - avg_w_zero)`.
    pub eff_ops: f32,
}

/// Output of [`SpikingRwkv::forward_step`].
#[derive(Clone, Debug)]
pub struct StepOutput {
    /// Next-token logits of shape `[B, vocab_size]`.
    pub logits: Tensor<2>,
    /// Element-weighted average spike firing rate `r_spike = mean(S > 0)` for this step.
    pub avg_fire_rate: f32,
}

/// Output of [`SpikingRwkv::forward_backward_checkpointed`].
#[derive(Debug)]
pub struct CheckpointedBackwardOutput {
    /// Scalar unscaled loss returned by `loss_fn`.
    pub loss: f32,
    /// Element-weighted average spike firing rate `r_spike = mean(S > 0)` across all LIF layers.
    pub avg_fire_rate: f32,
    /// Element-weighted average quantized weight zero ratio `w_zero = mean(W_q == 0)`.
    pub avg_w_zero: f32,
    /// Effective active synapse rate `eff_ops = avg_fire_rate * (1 - avg_w_zero)`.
    pub eff_ops: f32,
    /// Accumulated parameter gradients equivalent to `(loss * loss_scale).backward()`.
    pub grads: GradientsParams,
}

/// Full Spiking-RWKV × BitNet b1.58 language model.
#[derive(Module, Debug)]
pub struct SpikingRwkv {
    /// Token embedding table `[vocab_size, d_model]`.
    pub embed: Embedding,
    /// Residual Spiking-RWKV blocks.
    pub blocks: Vec<SpikingRwkvBlock>,
    /// Final LayerNorm before LM head.
    pub ln_out: LayerNorm,
    /// Output language modeling head `d_model -> vocab_size` (`None` when `tie_embeddings == true`,
    /// reusing `embed.weight` without duplicating parameters).
    pub lm_head: Option<Linear>,
    /// Model configuration metadata.
    #[module(skip)]
    pub config: SpikingRwkvConfig,
}

struct RequireGradMapper {
    require_grad: bool,
}

impl ModuleMapper for RequireGradMapper {
    fn map_float<const D: usize>(&mut self, param: Param<Tensor<D>>) -> Param<Tensor<D>> {
        param.set_require_grad(self.require_grad)
    }
}

fn set_module_require_grad<M: Module>(module: M, require_grad: bool) -> M {
    let mut mapper = RequireGradMapper { require_grad };
    module.map(&mut mapper)
}

impl SpikingRwkv {
    /// Initializes a [`SpikingRwkv`] model from `config` on `device`.
    pub fn new(config: SpikingRwkvConfig, device: &Device) -> Self {
        config.validate();

        let embed = EmbeddingConfig::new(config.vocab_size, config.d_model)
            .with_initializer(Initializer::Normal {
                mean: 0.0,
                std: 0.02,
            })
            .init(device);

        let blocks = (0..config.n_layers)
            .map(|layer_idx| SpikingRwkvBlock::new_for_layer(&config, layer_idx, device))
            .collect();

        let ln_out = LayerNormConfig::new(config.d_model).init(device);
        let lm_head = if config.tie_embeddings {
            None
        } else {
            Some(
                LinearConfig::new(config.d_model, config.vocab_size)
                    .with_bias(false)
                    .init(device),
            )
        };

        Self {
            embed,
            blocks,
            ln_out,
            lm_head,
            config,
        }
    }

    /// Returns a reference to the model configuration.
    #[inline]
    pub fn config(&self) -> &SpikingRwkvConfig {
        &self.config
    }

    /// Resolves the active [`AmpPolicy`] for `device` based on `self.config.precision_mode()`.
    #[inline]
    pub fn amp_policy(&self, device: &Device) -> AmpPolicy {
        AmpPolicy::resolve(self.config.precision_mode(), device)
    }

    /// Updates the runtime [`PrecisionMode`] on the model config and all blocks without
    /// modifying any FP32 master weights or `ParamId`s (enabling seamless FP32 <-> BF16
    /// checkpoint resume/fine-tuning).
    pub fn set_precision(&mut self, mode: PrecisionMode) {
        self.config.mixed_precision_bf16 = mode.is_bf16();
        for block in &mut self.blocks {
            block.set_precision(mode);
        }
    }

    /// Builder variant of [`Self::set_precision`].
    pub fn with_precision(mut self, mode: PrecisionMode) -> Self {
        self.set_precision(mode);
        self
    }

    fn lm_head_forward_3d(&self, h: Tensor<3>, use_bf16: bool) -> Tensor<3> {
        if use_bf16 {
            let h_bf16 = h.cast(FloatDType::BF16);
            let logits_bf16 = if let Some(lm_head) = &self.lm_head {
                linear_forward_precision(lm_head, h_bf16, true)
            } else {
                let w_t = self
                    .embed
                    .weight
                    .val()
                    .cast(FloatDType::BF16)
                    .transpose()
                    .unsqueeze_dim::<3>(0);
                h_bf16.matmul(w_t)
            };
            // Always return FP32 logits so CrossEntropyLoss / log_softmax / GRPO / KD run in FP32.
            logits_bf16.cast(FloatDType::F32)
        } else if let Some(lm_head) = &self.lm_head {
            lm_head.forward(h)
        } else {
            let w_t = self.embed.weight.val().transpose().unsqueeze_dim::<3>(0);
            h.matmul(w_t)
        }
    }

    fn lm_head_forward_2d(&self, h: Tensor<2>, use_bf16: bool) -> Tensor<2> {
        if use_bf16 {
            let h_bf16 = h.cast(FloatDType::BF16);
            let logits_bf16 = if let Some(lm_head) = &self.lm_head {
                linear_forward_precision(lm_head, h_bf16, true)
            } else {
                let w_t = self.embed.weight.val().cast(FloatDType::BF16).transpose();
                h_bf16.matmul(w_t)
            };
            logits_bf16.cast(FloatDType::F32)
        } else if let Some(lm_head) = &self.lm_head {
            lm_head.forward(h)
        } else {
            h.matmul(self.embed.weight.val().transpose())
        }
    }

    /// Migrates a legacy (`anchored_decay == false`) model to Fixed-Anchor Multiscale Decay
    /// (`anchored_decay == true`) with zero output discontinuity.
    ///
    /// If `self.config.anchored_decay` is already `true`, returns `self` unchanged.
    /// Otherwise, converts every layer's `time_decay_raw` into `loaded_w - base_w_c`
    /// while preserving `ParamId`s and autodiff gradient flow, and updates
    /// `self.config.anchored_decay = true`.
    pub fn convert_to_anchored_decay(mut self) -> Self {
        if self.config.anchored_decay {
            return self;
        }
        self.blocks = self
            .blocks
            .into_iter()
            .map(SpikingRwkvBlock::convert_to_anchored_decay)
            .collect();
        self.config.anchored_decay = true;
        self
    }

    /// Returns the total number of learnable scalar parameters in this model.
    pub fn num_params(&self) -> usize {
        burn::module::Module::num_params(self)
    }

    /// Replaces the `TimeMix` sub-layers at `hybrid_cfg.ttt_layers` / `hybrid_cfg.swa_layers`
    /// with freshly initialized [`TttLinearTimeMix`] / [`HybridSwaTimeMix`] modules while
    /// preserving `embed`, `ln_out`, `lm_head`, all `ln1`/`ln2`/`channel_mix`, and all untouched
    /// `SpikingTimeMix` blocks verbatim.
    ///
    /// When `zero_init_o_proj == true`, each grafted layer's `o_proj.weight` is initialized to
    /// exact zeros (`require_grad = true`) for smooth residual grafting.
    pub fn graft_hybrid_layers(
        mut self,
        hybrid_cfg: HybridLayerConfig,
        zero_init_o_proj: bool,
        device: &Device,
    ) -> Self {
        hybrid_cfg.validate(self.config.n_layers, self.config.d_model);
        let d_model = self.config.d_model;
        let bf16 = self.config.mixed_precision_bf16;

        for (layer_idx, block) in self.blocks.iter_mut().enumerate() {
            match hybrid_cfg.layer_kind(layer_idx) {
                TimeMixKind::Swa => {
                    let swa = HybridSwaTimeMix::new(
                        d_model,
                        hybrid_cfg.swa_q_heads,
                        hybrid_cfg.swa_kv_heads,
                        hybrid_cfg.swa_window,
                        hybrid_cfg.rope_theta,
                        zero_init_o_proj,
                        bf16,
                        device,
                    );
                    block.time_mix = None;
                    block.ttt_time_mix = None;
                    block.swa_time_mix = Some(swa);
                }
                TimeMixKind::Ttt => {
                    let ttt = TttLinearTimeMix::new(
                        d_model,
                        hybrid_cfg.ttt_heads,
                        hybrid_cfg.ttt_chunk_size,
                        hybrid_cfg.ttt_ridge_lambda,
                        zero_init_o_proj,
                        bf16,
                        device,
                    );
                    block.time_mix = None;
                    block.swa_time_mix = None;
                    block.ttt_time_mix = Some(ttt);
                }
                TimeMixKind::Rwkv => {
                    if block.time_mix.is_none() {
                        let mut tm = SpikingTimeMix::new_with_all_options(
                            d_model,
                            self.config.lif.clone(),
                            self.config.use_bitlinear_o_proj,
                            self.config.use_bitlinear_all,
                            self.config.use_dynamic_decay,
                            self.config.decay_lora_rank,
                            self.config.use_dense_baseline,
                            self.config.anchored_decay,
                            device,
                        );
                        tm.mixed_precision_bf16 = bf16;
                        block.time_mix = Some(tm);
                        block.swa_time_mix = None;
                        block.ttt_time_mix = None;
                    }
                }
            }
        }

        self.config.hybrid = hybrid_cfg;
        self
    }

    /// Freezes all non-grafted parameters (`embed`, `lm_head`, `ln_out`, all `ln2`/`channel_mix`,
    /// and all untouched `SpikingTimeMix` layers + their `ln1`), keeping `require_grad = true`
    /// ONLY on the grafted `swa_time_mix` / `ttt_time_mix` sub-layers and their corresponding `ln1`.
    pub fn freeze_non_grafted_layers(mut self) -> Self {
        self.embed = set_module_require_grad(self.embed, false);
        self.ln_out = set_module_require_grad(self.ln_out, false);
        self.lm_head = self.lm_head.map(|lm| set_module_require_grad(lm, false));
        self.blocks = self
            .blocks
            .into_iter()
            .map(|mut block| {
                let is_grafted = block.swa_time_mix.is_some() || block.ttt_time_mix.is_some();
                block.ln1 = set_module_require_grad(block.ln1, is_grafted);
                block.time_mix = block.time_mix.map(|tm| set_module_require_grad(tm, false));
                block.swa_time_mix = block
                    .swa_time_mix
                    .map(|swa| set_module_require_grad(swa, true));
                block.ttt_time_mix = block
                    .ttt_time_mix
                    .map(|ttt| set_module_require_grad(ttt, true));
                block.ln2 = set_module_require_grad(block.ln2, false);
                block.channel_mix = set_module_require_grad(block.channel_mix, false);
                block
            })
            .collect();
        self
    }

    /// Restores `require_grad = true` on all trainable parameters in the model.
    pub fn unfreeze_all_layers(self) -> Self {
        set_module_require_grad(self, true)
    }

    /// Counts `(trainable_params, frozen_params)` across all floating-point parameters in `self`.
    pub fn trainable_param_counts(&self) -> (usize, usize) {
        struct CountVisitor {
            trainable: usize,
            frozen: usize,
        }
        impl ModuleVisitor for CountVisitor {
            fn visit_float<const D: usize>(&mut self, param: &Param<Tensor<D>>) {
                let n: usize = param.val().dims().iter().product();
                if param.is_require_grad() {
                    self.trainable += n;
                } else {
                    self.frozen += n;
                }
            }
        }
        let mut v = CountVisitor {
            trainable: 0,
            frozen: 0,
        };
        self.visit(&mut v);
        (v.trainable, v.frozen)
    }

    /// Initializes `O(1)` recurrent/ring-buffer/fast-weight states for `batch_size` sequences on `device`.
    pub fn init_state(&self, batch_size: usize, device: &Device) -> RwkvState {
        let d_model = self.config.d_model;
        let layers = self
            .blocks
            .iter()
            .map(|block| {
                let d_ffn = block.channel_mix.d_ffn;
                let time = if block.time_mix.is_some() {
                    TimeMixState::Rwkv {
                        time_state: Tensor::<2>::zeros([batch_size, d_model], device),
                        time_lif_v: Tensor::<2>::zeros([batch_size, d_model], device),
                        time_prev_x: Tensor::<2>::zeros([batch_size, d_model], device),
                    }
                } else if let Some(swa) = &block.swa_time_mix {
                    TimeMixState::Swa(swa.init_state(batch_size, device))
                } else if let Some(ttt) = &block.ttt_time_mix {
                    TimeMixState::Ttt(ttt.init_state(batch_size))
                } else {
                    unreachable!("SpikingRwkvBlock must hold one active TimeMix")
                };
                RwkvLayerState {
                    time,
                    channel_lif_v: Tensor::<2>::zeros([batch_size, d_ffn], device),
                    channel_prev_x: Tensor::<2>::zeros([batch_size, d_model], device),
                }
            })
            .collect();
        RwkvState { layers }
    }

    /// Sequence forward pass for training and evaluation over `tokens: [B, T]`.
    ///
    /// Aggregates firing rate and ternary weight zero ratio on-device across all blocks
    /// so at most two scalar host reads occur per forward pass.
    pub fn forward(&self, tokens: Tensor<2, Int>) -> ForwardOutput {
        self.forward_with_hidden(tokens).0
    }

    /// Sequence forward pass returning both [`ForwardOutput`] and the final post-`ln_out`
    /// hidden representations `[B, T, d_model]` (used for Task 7 Stage C Knowledge Distillation).
    pub fn forward_with_hidden(&self, tokens: Tensor<2, Int>) -> (ForwardOutput, Tensor<3>) {
        let device = tokens.device();
        let mut x = self.embed.forward(tokens);

        let d_model_f = self.config.d_model as f32;

        let mut fire_weighted_sum = Tensor::<1>::zeros([1], &device);
        let mut fire_weight_total = 0.0f32;

        let mut w_zero_weighted_sum = Tensor::<1>::zeros([1], &device);
        let mut w_zero_weight_total = 0.0f32;

        for block in &self.blocks {
            let d_ffn_f = block.channel_mix.d_ffn as f32;
            let blk = block.forward(x);
            x = blk.out;
            if let Some(t_fr) = blk.time_fire_rate {
                fire_weighted_sum = fire_weighted_sum + t_fr * d_model_f;
                fire_weight_total += d_model_f;
            }
            fire_weighted_sum = fire_weighted_sum + blk.chan_fire_rate * d_ffn_f;
            fire_weight_total += d_ffn_f;
            if let Some(wz) = blk.time_w_zero {
                let w_cnt = block.time_mix_ternary_num_weights() as f32;
                w_zero_weighted_sum = w_zero_weighted_sum + wz * w_cnt;
                w_zero_weight_total += w_cnt;
            }
            if let Some(wz) = blk.chan_w_zero {
                let w_cnt = block.channel_mix.ternary_num_weights() as f32;
                w_zero_weighted_sum = w_zero_weighted_sum + wz * w_cnt;
                w_zero_weight_total += w_cnt;
            }
        }

        let use_bf16 = self.amp_policy(&device).is_bf16_active();
        let h = self.ln_out.forward(x);
        let logits = self.lm_head_forward_3d(h.clone(), use_bf16);

        let avg_fire_rate = if fire_weight_total > 0.0 {
            (fire_weighted_sum / fire_weight_total).into_scalar::<f32>()
        } else {
            0.0
        };
        let avg_w_zero = if w_zero_weight_total > 0.0 {
            (w_zero_weighted_sum / w_zero_weight_total).into_scalar::<f32>()
        } else {
            0.0
        };
        let eff_ops = effective_synapse_rate(avg_fire_rate, avg_w_zero);

        (
            ForwardOutput {
                logits,
                avg_fire_rate,
                avg_w_zero,
                eff_ops,
            },
            h,
        )
    }

    /// Executes forward + backward with optional **block-level gradient checkpointing**
    /// (controlled by `self.config.grad_checkpoint`).
    pub fn forward_backward_checkpointed<F>(
        &self,
        tokens: Tensor<2, Int>,
        loss_scale: f32,
        loss_fn: F,
    ) -> CheckpointedBackwardOutput
    where
        F: FnOnce(Tensor<3>) -> Tensor<1>,
    {
        self.forward_backward_checkpointed_with_hidden(tokens, loss_scale, |logits, _hidden| {
            loss_fn(logits)
        })
    }

    /// Executes forward + backward with optional **block-level gradient checkpointing**,
    /// passing `(logits [B, T, V], hidden [B, T, d_model])` to `loss_fn` (supporting both
    /// standard CE/SFT/GRPO and hidden-state Knowledge Distillation with `--grad-checkpoint`).
    pub fn forward_backward_checkpointed_with_hidden<F>(
        &self,
        tokens: Tensor<2, Int>,
        loss_scale: f32,
        loss_fn: F,
    ) -> CheckpointedBackwardOutput
    where
        F: FnOnce(Tensor<3>, Tensor<3>) -> Tensor<1>,
    {
        if !self.config.grad_checkpoint || !self.embed.weight.val().is_autodiff() {
            let (out, hidden) = self.forward_with_hidden(tokens);
            let raw_loss = loss_fn(out.logits, hidden);
            let loss = raw_loss.clone().into_scalar::<f32>();
            let scaled = if (loss_scale - 1.0).abs() < f32::EPSILON {
                raw_loss
            } else {
                raw_loss.mul_scalar(loss_scale)
            };
            let grads = GradientsParams::from_grads(scaled.backward(), self);
            return CheckpointedBackwardOutput {
                loss,
                avg_fire_rate: out.avg_fire_rate,
                avg_w_zero: out.avg_w_zero,
                eff_ops: out.eff_ops,
                grads,
            };
        }

        let ad_strategy = self.embed.weight.val().gradient_checkpointing_strategy();
        let to_ad = |t: Tensor<3>| -> Tensor<3> {
            let t = t.autodiff();
            match ad_strategy {
                Some(strategy) => t.with_gradient_checkpointing_strategy(strategy),
                None => t,
            }
        };

        // 1. No-grad forward pass: store only `[B, T, d_model]` block boundary activations.
        let valid_model = self.valid();
        let tokens_inner = tokens.clone().without_autodiff();
        let inner_device = tokens_inner.device();

        let mut x_inner = valid_model.embed.forward(tokens_inner);
        let mut block_inputs: Vec<Tensor<3>> = Vec::with_capacity(self.blocks.len() + 1);
        block_inputs.push(x_inner.clone());

        let d_model_f = self.config.d_model as f32;
        let mut fire_weighted_sum = Tensor::<1>::zeros([1], &inner_device);
        let mut fire_weight_total = 0.0f32;
        let mut w_zero_weighted_sum = Tensor::<1>::zeros([1], &inner_device);
        let mut w_zero_weight_total = 0.0f32;

        for block in &valid_model.blocks {
            let d_ffn_f = block.channel_mix.d_ffn as f32;
            let blk = block.forward(x_inner);
            x_inner = blk.out;
            block_inputs.push(x_inner.clone());
            if let Some(t_fr) = blk.time_fire_rate {
                fire_weighted_sum = fire_weighted_sum + t_fr * d_model_f;
                fire_weight_total += d_model_f;
            }
            fire_weighted_sum = fire_weighted_sum + blk.chan_fire_rate * d_ffn_f;
            fire_weight_total += d_ffn_f;
            if let Some(wz) = blk.time_w_zero {
                let w_cnt = block.time_mix_ternary_num_weights() as f32;
                w_zero_weighted_sum = w_zero_weighted_sum + wz * w_cnt;
                w_zero_weight_total += w_cnt;
            }
            if let Some(wz) = blk.chan_w_zero {
                let w_cnt = block.channel_mix.ternary_num_weights() as f32;
                w_zero_weighted_sum = w_zero_weighted_sum + wz * w_cnt;
                w_zero_weight_total += w_cnt;
            }
        }
        drop(valid_model);

        let avg_fire_rate = if fire_weight_total > 0.0 {
            (fire_weighted_sum / fire_weight_total).into_scalar::<f32>()
        } else {
            0.0
        };
        let avg_w_zero = if w_zero_weight_total > 0.0 {
            (w_zero_weighted_sum / w_zero_weight_total).into_scalar::<f32>()
        } else {
            0.0
        };
        let eff_ops = effective_synapse_rate(avg_fire_rate, avg_w_zero);

        // 2. Autodiff head (`ln_out` + `lm_head` / tied `embed`) + loss backward.
        let x_final_inner = block_inputs.pop().expect("final hidden state must exist");
        let x_final = to_ad(x_final_inner).require_grad();
        let use_bf16 = self.amp_policy(&x_final.device()).is_bf16_active();
        let h = self.ln_out.forward(x_final.clone());
        let logits = self.lm_head_forward_3d(h.clone(), use_bf16);
        let raw_loss = loss_fn(logits, h);
        let loss = raw_loss.clone().into_scalar::<f32>();
        let scaled_loss = if (loss_scale - 1.0).abs() < f32::EPSILON {
            raw_loss
        } else {
            raw_loss.mul_scalar(loss_scale)
        };
        let mut head_grads = scaled_loss.backward();
        let mut d_x = x_final
            .grad_remove(&mut head_grads)
            .expect("head backward must produce gradient wrt final hidden state");

        let mut grad_accum = GradientsAccumulator::<SpikingRwkv>::new();
        let head_gp = GradientsParams::from_grads(head_grads, self);
        grad_accum.accumulate(self, head_gp);

        // 3. Reverse per-block recomputation + VJP backward (O(1) active block tape).
        for i in (0..self.blocks.len()).rev() {
            let x_in_inner = block_inputs.pop().expect("saved block input must exist");
            let x_in = to_ad(x_in_inner).require_grad();
            let blk = self.blocks[i].forward(x_in.clone());
            let vjp = (blk.out * to_ad(d_x)).sum();
            let mut blk_grads = vjp.backward();
            d_x = x_in
                .grad_remove(&mut blk_grads)
                .expect("block backward must produce gradient wrt block input");
            let blk_gp = GradientsParams::from_grads(blk_grads, &self.blocks[i]);
            grad_accum.accumulate(self, blk_gp);
        }

        // 4. Embedding backward (accumulates onto tied lm_head embed grad when tie_embeddings=true).
        // Skip when `embed` is frozen (e.g. during `--freeze-backbone` hybrid grafting warmup).
        if self.embed.weight.is_require_grad() {
            let emb_out = self.embed.forward(tokens);
            let emb_vjp = (emb_out * to_ad(d_x)).sum();
            let emb_grads = emb_vjp.backward();
            let emb_gp = GradientsParams::from_grads(emb_grads, &self.embed);
            grad_accum.accumulate(self, emb_gp);
        }

        CheckpointedBackwardOutput {
            loss,
            avg_fire_rate,
            avg_w_zero,
            eff_ops,
            grads: grad_accum.grads(),
        }
    }

    /// Runs the hidden backbone forward (`embed -> blocks -> ln_out -> h_norm [B, T, d_model]`)
    /// using [`StepWeightCache`], returning `(h_norm, fire_rate_tensor, w_zero_tensor)` with
    /// **zero** host synchronization and **zero** `[B, T, vocab_size]` logit materialization.
    pub fn forward_hidden_train_fast(
        &self,
        tokens: Tensor<2, Int>,
        cache: &StepWeightCache,
    ) -> (Tensor<3>, Tensor<1>, Tensor<1>) {
        let inner_device = tokens.clone().without_autodiff().device();
        let mut x = self.embed.forward(tokens);

        let d_model_f = self.config.d_model as f32;

        let mut fire_weighted_sum = Tensor::<1>::zeros([1], &inner_device);
        let mut fire_weight_total = 0.0f32;

        let precomputed_wz = cache.cached_w_zero_tensor();
        let mut w_zero_weighted_sum = Tensor::<1>::zeros([1], &inner_device);
        let mut w_zero_weight_total = 0.0f32;

        for block in &self.blocks {
            let d_ffn_f = block.channel_mix.d_ffn as f32;
            let blk = block.forward_train_fast(x, cache);
            x = blk.out;
            if let Some(t_fr) = blk.time_fire_rate {
                fire_weighted_sum =
                    fire_weighted_sum + t_fr.without_autodiff().mul_scalar(d_model_f);
                fire_weight_total += d_model_f;
            }
            fire_weighted_sum =
                fire_weighted_sum + blk.chan_fire_rate.without_autodiff().mul_scalar(d_ffn_f);
            fire_weight_total += d_ffn_f;

            if precomputed_wz.is_none() {
                if let Some(wz) = blk.time_w_zero {
                    let w_cnt = block.time_mix_ternary_num_weights() as f32;
                    w_zero_weighted_sum =
                        w_zero_weighted_sum + wz.without_autodiff().mul_scalar(w_cnt);
                    w_zero_weight_total += w_cnt;
                }
                if let Some(wz) = blk.chan_w_zero {
                    let w_cnt = block.channel_mix.ternary_num_weights() as f32;
                    w_zero_weighted_sum =
                        w_zero_weighted_sum + wz.without_autodiff().mul_scalar(w_cnt);
                    w_zero_weight_total += w_cnt;
                }
            }
        }

        let h_norm = self.ln_out.forward(x);
        let fire_rate_tensor = if fire_weight_total > 0.0 {
            fire_weighted_sum.div_scalar(fire_weight_total)
        } else {
            Tensor::<1>::zeros([1], &inner_device)
        };
        let w_zero_tensor = match precomputed_wz {
            Some(wz) => wz.without_autodiff().cast(FloatDType::F32),
            None => {
                if w_zero_weight_total > 0.0 {
                    w_zero_weighted_sum.div_scalar(w_zero_weight_total)
                } else {
                    Tensor::<1>::zeros([1], &inner_device)
                }
            }
        };

        (h_norm, fire_rate_tensor, w_zero_tensor)
    }

    /// End-to-end `--train-fast` forward + Chunked Fused `Linear + CrossEntropy` + backward
    /// (with optional block-level `--grad-checkpoint` recomputation and exact Tied Embedding
    /// input+output gradient accumulation).
    ///
    /// - Never materializes full `[B, T, vocab_size]` logits (peak logit memory bounded to
    ///   `min(B * T, chunk_tokens.max(1)) * vocab_size`).
    /// - Never re-quantizes ternary weights across `grad_accum` microsteps or `--grad-checkpoint`
    ///   block recomputations when `cache` has been refreshed via [`StepWeightCache::refresh`].
    /// - Keeps `loss_tensor`, `fire_rate_tensor`, and `w_zero_tensor` device-resident (`[1]` FP32).
    pub fn forward_backward_train_fast(
        &self,
        tokens: Tensor<2, Int>,
        targets: Tensor<2, Int>,
        loss_mask: Option<Tensor<2>>,
        cache: &StepWeightCache,
        chunk_tokens: usize,
        loss_scale: f32,
    ) -> TrainFastBackwardOutput {
        let inject_lm_head_grad = |grads: &mut GradientsParams, grad_lm_w: Tensor<2>| {
            if let Some(lm_head) = &self.lm_head {
                if lm_head.weight.is_require_grad() {
                    let g_total = match grads.remove::<2>(lm_head.weight.id) {
                        Some(prev) => prev.cast(FloatDType::F32) + grad_lm_w,
                        None => grad_lm_w,
                    };
                    grads.register::<2>(lm_head.weight.id, g_total);
                }
            } else if self.embed.weight.is_require_grad() {
                let g_total = match grads.remove::<2>(self.embed.weight.id) {
                    Some(g_embed_in) => g_embed_in.cast(FloatDType::F32) + grad_lm_w,
                    None => grad_lm_w,
                };
                grads.register::<2>(self.embed.weight.id, g_total);
            }
        };

        if !self.config.grad_checkpoint || !self.embed.weight.val().is_autodiff() {
            let fwd_start = std::time::Instant::now();
            let (h_norm, fire_rate_tensor, w_zero_tensor) =
                self.forward_hidden_train_fast(tokens, cache);
            let forward_ms = fwd_start.elapsed().as_secs_f64() * 1000.0;

            let ce_start = std::time::Instant::now();
            let use_bf16 = self.amp_policy(&h_norm.device()).is_bf16_active();
            let (lm_weight_det, weight_is_vocab_by_d) = match &self.lm_head {
                Some(lm) => (lm.weight.val().without_autodiff(), false),
                None => (self.embed.weight.val().without_autodiff(), true),
            };
            let ce_out = chunked_fused_ce_forward_backward(
                h_norm.clone().without_autodiff(),
                lm_weight_det,
                weight_is_vocab_by_d,
                targets.without_autodiff(),
                loss_mask.map(|m| m.without_autodiff()),
                chunk_tokens,
                use_bf16,
                loss_scale,
            );
            let ce_loss_ms = ce_start.elapsed().as_secs_f64() * 1000.0;

            let bwd_start = std::time::Instant::now();
            let grads = if h_norm.is_autodiff() {
                let ad_strategy = h_norm.gradient_checkpointing_strategy();
                let grad_h_ad = {
                    let g = ce_out.grad_h_norm_f32.autodiff();
                    match ad_strategy {
                        Some(s) => g.with_gradient_checkpointing_strategy(s),
                        None => g,
                    }
                };
                let vjp = (h_norm.cast(FloatDType::F32) * grad_h_ad).sum();
                let mut gp = GradientsParams::from_grads(vjp.backward(), self);
                inject_lm_head_grad(&mut gp, ce_out.grad_lm_weight_f32);
                gp
            } else {
                GradientsParams::new()
            };
            let backward_ms = bwd_start.elapsed().as_secs_f64() * 1000.0;

            return TrainFastBackwardOutput {
                loss_tensor: ce_out.loss_f32,
                fire_rate_tensor,
                w_zero_tensor,
                grads,
                timings: TrainFastStepTimings {
                    forward_ms,
                    ce_loss_ms,
                    backward_ms,
                },
            };
        }

        // Block-level Gradient Checkpointing (`self.config.grad_checkpoint == true`)
        let ad_strategy = self.embed.weight.val().gradient_checkpointing_strategy();
        let to_ad = |t: Tensor<3>| -> Tensor<3> {
            let t = t.without_autodiff().autodiff();
            match ad_strategy {
                Some(strategy) => t.with_gradient_checkpointing_strategy(strategy),
                None => t,
            }
        };

        // 1. No-grad forward pass using `StepWeightCache`: store only `[B, T, d_model]` block boundaries.
        let fwd_start = std::time::Instant::now();
        let valid_model = self.valid();
        let tokens_inner = tokens.clone().without_autodiff();
        let inner_device = tokens_inner.device();

        let mut x_inner = valid_model.embed.forward(tokens_inner);
        let mut block_inputs: Vec<Tensor<3>> = Vec::with_capacity(self.blocks.len());

        let d_model_f = self.config.d_model as f32;
        let mut fire_weighted_sum = Tensor::<1>::zeros([1], &inner_device);
        let mut fire_weight_total = 0.0f32;
        let precomputed_wz = cache.cached_w_zero_tensor();
        let mut w_zero_weighted_sum = Tensor::<1>::zeros([1], &inner_device);
        let mut w_zero_weight_total = 0.0f32;

        for block in &valid_model.blocks {
            let d_ffn_f = block.channel_mix.d_ffn as f32;
            block_inputs.push(x_inner.clone());
            let blk = block.forward_train_fast(x_inner, cache);
            x_inner = blk.out;
            if let Some(t_fr) = blk.time_fire_rate {
                fire_weighted_sum = fire_weighted_sum + t_fr.mul_scalar(d_model_f);
                fire_weight_total += d_model_f;
            }
            fire_weighted_sum = fire_weighted_sum + blk.chan_fire_rate.mul_scalar(d_ffn_f);
            fire_weight_total += d_ffn_f;
            if precomputed_wz.is_none() {
                if let Some(wz) = blk.time_w_zero {
                    let w_cnt = block.time_mix_ternary_num_weights() as f32;
                    w_zero_weighted_sum = w_zero_weighted_sum + wz.mul_scalar(w_cnt);
                    w_zero_weight_total += w_cnt;
                }
                if let Some(wz) = blk.chan_w_zero {
                    let w_cnt = block.channel_mix.ternary_num_weights() as f32;
                    w_zero_weighted_sum = w_zero_weighted_sum + wz.mul_scalar(w_cnt);
                    w_zero_weight_total += w_cnt;
                }
            }
        }
        let h_norm_inner = valid_model.ln_out.forward(x_inner.clone());
        drop(valid_model);

        let fire_rate_tensor = if fire_weight_total > 0.0 {
            fire_weighted_sum.div_scalar(fire_weight_total)
        } else {
            Tensor::<1>::zeros([1], &inner_device)
        };
        let w_zero_tensor = match precomputed_wz {
            Some(wz) => wz.without_autodiff().cast(FloatDType::F32),
            None => {
                if w_zero_weight_total > 0.0 {
                    w_zero_weighted_sum.div_scalar(w_zero_weight_total)
                } else {
                    Tensor::<1>::zeros([1], &inner_device)
                }
            }
        };
        let forward_ms = fwd_start.elapsed().as_secs_f64() * 1000.0;

        // 2. Chunked Fused Linear + CrossEntropy on detached `h_norm_inner` (0 `[B, T, V]` allocations).
        let ce_start = std::time::Instant::now();
        let use_bf16 = self.amp_policy(&inner_device).is_bf16_active();
        let (lm_weight_det, weight_is_vocab_by_d) = match &self.lm_head {
            Some(lm) => (lm.weight.val().without_autodiff(), false),
            None => (self.embed.weight.val().without_autodiff(), true),
        };
        let ce_out = chunked_fused_ce_forward_backward(
            h_norm_inner,
            lm_weight_det,
            weight_is_vocab_by_d,
            targets.without_autodiff(),
            loss_mask.map(|m| m.without_autodiff()),
            chunk_tokens,
            use_bf16,
            loss_scale,
        );
        let ce_loss_ms = ce_start.elapsed().as_secs_f64() * 1000.0;

        // 3. Seeded `ln_out` backward + reverse block-by-block recomputation (using `cache` with 0 re-quantizations!).
        let bwd_start = std::time::Instant::now();
        let x_final = to_ad(x_inner).require_grad();
        let h_ad = self.ln_out.forward(x_final.clone());
        let ln_vjp = (h_ad.cast(FloatDType::F32) * to_ad(ce_out.grad_h_norm_f32)).sum();
        let mut ln_grads = ln_vjp.backward();
        let mut d_x = x_final
            .grad_remove(&mut ln_grads)
            .expect("ln_out backward must produce gradient wrt final block output");

        let mut grad_accum = GradientsAccumulator::<SpikingRwkv>::new();
        let ln_gp = GradientsParams::from_grads(ln_grads, &self.ln_out);
        grad_accum.accumulate(self, ln_gp);

        for i in (0..self.blocks.len()).rev() {
            let x_in_inner = block_inputs.pop().expect("saved block input must exist");
            let x_in = to_ad(x_in_inner).require_grad();
            let blk = self.blocks[i].forward_train_fast(x_in.clone(), cache);
            let vjp = (blk.out * to_ad(d_x)).sum();
            let mut blk_grads = vjp.backward();
            d_x = x_in
                .grad_remove(&mut blk_grads)
                .expect("block backward must produce gradient wrt block input");
            let blk_gp = GradientsParams::from_grads(blk_grads, &self.blocks[i]);
            grad_accum.accumulate(self, blk_gp);
        }

        if self.embed.weight.is_require_grad() {
            let emb_out = self.embed.forward(tokens);
            let emb_vjp = (emb_out * to_ad(d_x)).sum();
            let emb_grads = emb_vjp.backward();
            let emb_gp = GradientsParams::from_grads(emb_grads, &self.embed);
            grad_accum.accumulate(self, emb_gp);
        }

        let mut grads = grad_accum.grads();
        inject_lm_head_grad(&mut grads, ce_out.grad_lm_weight_f32);
        let backward_ms = bwd_start.elapsed().as_secs_f64() * 1000.0;

        TrainFastBackwardOutput {
            loss_tensor: ce_out.loss_f32,
            fire_rate_tensor,
            w_zero_tensor,
            grads,
            timings: TrainFastStepTimings {
                forward_ms,
                ce_loss_ms,
                backward_ms,
            },
        }
    }

    /// Computes per-layer and aggregate `time_decay_raw` half-life diagnostics across all RWKV layers
    /// (cleanly skipping grafted SWA/TTT layers).
    pub fn decay_diagnostics(&self) -> DecayDiagnosticsReport {
        let per_layer_decays: Vec<(usize, Vec<f32>)> = self
            .blocks
            .iter()
            .enumerate()
            .filter_map(|(idx, b)| {
                b.time_mix.as_ref().map(|tm| {
                    let v = tm
                        .time_decay()
                        .into_data()
                        .try_to_vec::<f32>()
                        .expect("time_decay must convert to Vec<f32>");
                    (idx, v)
                })
            })
            .collect();
        build_decay_diagnostics_report(&self.config, &per_layer_decays)
    }

    /// Single-step `O(1)` autoregressive forward pass over `token_ids: [B]`.
    pub fn forward_step(&self, token_ids: Tensor<1, Int>, state: &mut RwkvState) -> StepOutput {
        assert_eq!(
            state.layers.len(),
            self.blocks.len(),
            "RwkvState layer count {} != model n_layers {}",
            state.layers.len(),
            self.blocks.len()
        );
        let device = token_ids.device();
        let mut x: Tensor<2> = self
            .embed
            .forward(token_ids.unsqueeze_dim::<2>(1))
            .squeeze_dim::<2>(1);

        let d_model_f = self.config.d_model as f32;
        let mut fire_weighted_sum = Tensor::<1>::zeros([1], &device);
        let mut fire_weight_total = 0.0f32;

        for (block, layer_state) in self.blocks.iter().zip(state.layers.iter_mut()) {
            let d_ffn_f = block.channel_mix.d_ffn as f32;
            let tm_in = block.ln1.forward(x.clone());
            match (
                &block.time_mix,
                &block.swa_time_mix,
                &block.ttt_time_mix,
                &mut layer_state.time,
            ) {
                (
                    Some(tm),
                    None,
                    None,
                    TimeMixState::Rwkv {
                        time_state,
                        time_lif_v,
                        time_prev_x,
                    },
                ) => {
                    let tm_step = tm.forward_step(
                        tm_in,
                        time_state.clone(),
                        time_lif_v.clone(),
                        time_prev_x.clone(),
                    );
                    *time_state = tm_step.next_state;
                    *time_lif_v = tm_step.next_lif_v;
                    *time_prev_x = tm_step.next_prev_x;
                    x = x + tm_step.out;
                    fire_weighted_sum = fire_weighted_sum + tm_step.fire_rate_tensor * d_model_f;
                    fire_weight_total += d_model_f;
                }
                (None, Some(swa), None, TimeMixState::Swa(swa_state)) => {
                    let out = swa.forward_step(tm_in, swa_state);
                    x = x + out;
                }
                (None, None, Some(ttt), TimeMixState::Ttt(ttt_state)) => {
                    let out = ttt.forward_step(tm_in, ttt_state);
                    x = x + out;
                }
                _ => panic!("RwkvLayerState TimeMixState variant does not match block TimeMixKind"),
            }

            let cm_in = block.ln2.forward(x.clone());
            let cm_step = block.channel_mix.forward_step(
                cm_in,
                layer_state.channel_lif_v.clone(),
                layer_state.channel_prev_x.clone(),
            );
            layer_state.channel_lif_v = cm_step.next_lif_v;
            layer_state.channel_prev_x = cm_step.next_prev_x;
            x = x + cm_step.out;
            fire_weighted_sum = fire_weighted_sum + cm_step.fire_rate_tensor * d_ffn_f;
            fire_weight_total += d_ffn_f;
        }

        let use_bf16 = self.amp_policy(&device).is_bf16_active();
        let h = self.ln_out.forward(x);
        let logits = self.lm_head_forward_2d(h, use_bf16);
        let avg_fire_rate = if fire_weight_total > 0.0 {
            (fire_weighted_sum / fire_weight_total).into_scalar::<f32>()
        } else {
            0.0
        };

        StepOutput {
            logits,
            avg_fire_rate,
        }
    }

    /// Converts this model into a [`PackedSpikingRwkv`] inference engine where every
    /// [`BitLinear`] layer is packed into a 2-bit-plane [`PackedBitLinear`] using pure
    /// `AND + POPCNT` execution.
    pub fn into_packed_inference(&self) -> PackedSpikingRwkv {
        PackedSpikingRwkv::from_model(self)
    }
}

// ============================================================================
// PackedSpikingRwkv: Multiplication-Free BitPlane Inference Engine
// ============================================================================

#[derive(Clone, Debug)]
pub(crate) struct CpuLinear {
    pub(crate) d_in: usize,
    pub(crate) d_out: usize,
    /// Row-major `[d_in, d_out]` weights matching Burn's `LinearLayout::Row`.
    pub(crate) weight: Vec<f32>,
    pub(crate) bias: Option<Vec<f32>>,
}

impl CpuLinear {
    pub(crate) fn from_burn_linear(linear: &Linear) -> Self {
        let w = linear.weight.val();
        let [d_in, d_out] = w.dims();
        let weight = w
            .into_data()
            .try_to_vec::<f32>()
            .expect("Linear weight must convert to Vec<f32>");
        let bias = linear.bias.as_ref().map(|b| {
            b.val()
                .into_data()
                .try_to_vec::<f32>()
                .expect("Linear bias must convert to Vec<f32>")
        });
        Self {
            d_in,
            d_out,
            weight,
            bias,
        }
    }

    #[inline]
    pub(crate) fn num_params(&self) -> usize {
        self.weight.len() + self.bias.as_ref().map_or(0, Vec::len)
    }

    #[allow(dead_code)]
    pub(crate) fn forward_into(&self, x: &[f32], out: &mut [f32]) {
        assert_eq!(x.len(), self.d_in);
        assert_eq!(out.len(), self.d_out);
        match &self.bias {
            Some(b) => out.copy_from_slice(b),
            None => out.fill(0.0),
        }
        for (i, &xi) in x.iter().enumerate() {
            if xi == 0.0 {
                continue;
            }
            let row = &self.weight[i * self.d_out..(i + 1) * self.d_out];
            for (o, &w) in out.iter_mut().zip(row.iter()) {
                *o += xi * w;
            }
        }
    }

    fn forward_vec(&self, x: &[f32]) -> Vec<f32> {
        let mut out = vec![0.0f32; self.d_out];
        self.forward_into(x, &mut out);
        out
    }
}

#[derive(Clone, Debug)]
pub(crate) struct CpuLayerNorm {
    pub(crate) gamma: Vec<f32>,
    pub(crate) beta: Option<Vec<f32>>,
    pub(crate) eps: f32,
}

impl CpuLayerNorm {
    pub(crate) fn from_burn_layer_norm(ln: &LayerNorm) -> Self {
        let gamma = ln
            .gamma
            .val()
            .into_data()
            .try_to_vec::<f32>()
            .expect("LayerNorm gamma must convert to Vec<f32>");
        let beta = ln.beta.as_ref().map(|b| {
            b.val()
                .into_data()
                .try_to_vec::<f32>()
                .expect("LayerNorm beta must convert to Vec<f32>")
        });
        Self {
            gamma,
            beta,
            eps: LAYER_NORM_EPS,
        }
    }

    #[inline]
    pub(crate) fn num_params(&self) -> usize {
        self.gamma.len() + self.beta.as_ref().map_or(0, Vec::len)
    }

    pub(crate) fn forward_into(&self, x: &[f32], out: &mut [f32]) {
        let n = x.len();
        assert_eq!(n, self.gamma.len());
        assert_eq!(n, out.len());
        let mean = x.iter().copied().sum::<f32>() / (n as f32);
        let var = x
            .iter()
            .map(|&v| {
                let d = v - mean;
                d * d
            })
            .sum::<f32>()
            / (n as f32);
        let inv_std = 1.0f32 / (var + self.eps).sqrt();

        if let Some(beta) = &self.beta {
            for (((&xi, &gi), &bi), dst) in x
                .iter()
                .zip(self.gamma.iter())
                .zip(beta.iter())
                .zip(out.iter_mut())
            {
                *dst = (xi - mean) * inv_std * gi + bi;
            }
        } else {
            for ((&xi, &gi), dst) in x.iter().zip(self.gamma.iter()).zip(out.iter_mut()) {
                *dst = (xi - mean) * inv_std * gi;
            }
        }
    }

    fn forward_vec(&self, x: &[f32]) -> Vec<f32> {
        let mut out = vec![0.0f32; x.len()];
        self.forward_into(x, &mut out);
        out
    }
}

#[derive(Clone, Debug)]
pub(crate) enum PackedSpikeProj {
    Bit(PackedBitLinear),
    Dense(CpuLinear),
}

impl PackedSpikeProj {
    fn forward_spikes(&self, spikes: &[f32], max_spike_level: u32, bipolar: bool) -> Vec<f32> {
        match self {
            Self::Bit(packed) => {
                if bipolar {
                    packed.forward_spikes_bipolar(spikes, max_spike_level)
                } else {
                    packed.forward_spikes(spikes, max_spike_level)
                }
            }
            Self::Dense(dense) => dense.forward_vec(spikes),
        }
    }

    #[inline]
    fn num_params(&self) -> usize {
        match self {
            Self::Bit(packed) => packed.d_in() * packed.d_out(),
            Self::Dense(dense) => dense.num_params(),
        }
    }

    #[inline]
    fn ternary_params(&self) -> usize {
        match self {
            Self::Bit(packed) => packed.d_in() * packed.d_out(),
            Self::Dense(_) => 0,
        }
    }

    #[inline]
    fn packed_bytes(&self) -> usize {
        match self {
            Self::Bit(packed) => packed.packed_bytes(),
            Self::Dense(_) => 0,
        }
    }

    #[inline]
    fn weight_zero_info(&self) -> Option<(f32, usize)> {
        match self {
            Self::Bit(packed) => Some((packed.weight_zero_ratio(), packed.d_in() * packed.d_out())),
            Self::Dense(_) => None,
        }
    }
}

#[derive(Clone, Debug)]
pub(crate) enum PackedContProj {
    Int8Bit(PackedInt8BitLinear),
    Dense(CpuLinear),
}

impl PackedContProj {
    fn forward_vec(&self, x: &[f32]) -> Vec<f32> {
        match self {
            Self::Int8Bit(packed) => packed.forward_packed_int8(x),
            Self::Dense(dense) => dense.forward_vec(x),
        }
    }

    #[inline]
    fn num_params(&self) -> usize {
        match self {
            Self::Int8Bit(packed) => packed.d_in() * packed.d_out(),
            Self::Dense(dense) => dense.num_params(),
        }
    }

    #[inline]
    fn ternary_params(&self) -> usize {
        match self {
            Self::Int8Bit(packed) => packed.d_in() * packed.d_out(),
            Self::Dense(_) => 0,
        }
    }

    #[inline]
    fn packed_bytes(&self) -> usize {
        match self {
            Self::Int8Bit(packed) => packed.packed_bytes(),
            Self::Dense(_) => 0,
        }
    }

    #[inline]
    fn weight_zero_info(&self) -> Option<(f32, usize)> {
        match self {
            Self::Int8Bit(packed) => {
                Some((packed.weight_zero_ratio(), packed.d_in() * packed.d_out()))
            }
            Self::Dense(_) => None,
        }
    }
}

#[derive(Clone, Debug)]
pub(crate) struct PackedDynamicDecay {
    /// Learnable base raw decay `w_c` (`d_model`).
    pub(crate) time_decay_raw: Vec<f32>,
    /// Token-shift interpolation for dynamic decay (`d_model`).
    pub(crate) time_mix_w: Vec<f32>,
    /// LoRA down-projection `d_model -> rank` (bias-free).
    pub(crate) decay_w1: CpuLinear,
    /// LoRA up-projection `rank -> d_model` (bias-free).
    pub(crate) decay_w2: CpuLinear,
}

impl PackedDynamicDecay {
    #[inline]
    fn num_extra_params(&self) -> usize {
        self.time_mix_w.len() + self.decay_w1.num_params() + self.decay_w2.num_params()
    }

    fn step_decay_and_scale(&self, h1: &[f32], prev_x: &[f32]) -> (Vec<f32>, Vec<f32>) {
        let xw = mix_vec_cpu(h1, prev_x, &self.time_mix_w);
        let mut h_lora = self.decay_w1.forward_vec(&xw);
        for v in &mut h_lora {
            *v = v.tanh();
        }
        let delta_w = self.decay_w2.forward_vec(&h_lora);
        let d_model = self.time_decay_raw.len();
        let mut decay = Vec::with_capacity(d_model);
        let mut scale = Vec::with_capacity(d_model);
        for (&base_w, &dw) in self.time_decay_raw.iter().zip(delta_w.iter()) {
            let w = (base_w + dw).clamp(-8.0_f32, 2.0_f32);
            let d = (-w.exp()).exp();
            let s = (1.0_f32 - d * d).max(1e-6_f32).sqrt();
            decay.push(d);
            scale.push(s);
        }
        (decay, scale)
    }
}

fn tied_lm_head_forward(
    embed_weight: &[f32],
    x: &[f32],
    vocab_size: usize,
    d_model: usize,
) -> Vec<f32> {
    debug_assert_eq!(x.len(), d_model);
    debug_assert_eq!(embed_weight.len(), vocab_size * d_model);
    let mut logits = Vec::with_capacity(vocab_size);
    for v in 0..vocab_size {
        let row = &embed_weight[v * d_model..(v + 1) * d_model];
        let mut acc = 0.0_f32;
        for (&xi, &wi) in x.iter().zip(row.iter()) {
            acc += xi * wi;
        }
        logits.push(acc);
    }
    logits
}

#[derive(Clone, Debug)]
pub(crate) struct PackedTimeMix {
    pub(crate) time_decay: Vec<f32>,
    pub(crate) state_norm_scale: Vec<f32>,
    pub(crate) time_mix_r: Vec<f32>,
    pub(crate) time_mix_k: Vec<f32>,
    pub(crate) time_mix_v: Vec<f32>,
    pub(crate) dynamic_decay: Option<PackedDynamicDecay>,
    pub(crate) r_proj: PackedContProj,
    pub(crate) k_proj: PackedContProj,
    pub(crate) v_proj: PackedContProj,
    pub(crate) o_proj: PackedSpikeProj,
}

#[derive(Clone, Debug)]
pub(crate) struct PackedChannelMix {
    pub(crate) time_mix_k: Vec<f32>,
    pub(crate) time_mix_r: Vec<f32>,
    pub(crate) k_proj: PackedContProj,
    pub(crate) r_proj: PackedContProj,
    pub(crate) v_proj: PackedSpikeProj,
}

#[derive(Clone, Debug)]
pub(crate) enum PackedBlockTimeMix {
    Rwkv(PackedTimeMix),
    Swa(PackedSwaTimeMix),
    Ttt(PackedTttTimeMix),
}

#[derive(Clone, Debug)]
pub(crate) struct PackedRwkvBlock {
    pub(crate) ln1: CpuLayerNorm,
    pub(crate) time_mix: PackedBlockTimeMix,
    pub(crate) ln2: CpuLayerNorm,
    pub(crate) channel_mix: PackedChannelMix,
}

/// Pure-CPU per-layer TimeMix `O(1)` state variant for [`PackedSpikingRwkv`] and [`FastPackedSpikingRwkv`].
#[derive(Clone, Debug)]
pub enum PackedTimeMixState {
    /// Spiking-RWKV recurrent state + LIF membrane + token shift (`3 * d_model` FP32).
    Rwkv {
        /// Recurrent TimeMix state (`d_model`).
        time_state: Vec<f32>,
        /// TimeMix LIF membrane potential (`d_model`).
        time_lif_v: Vec<f32>,
        /// Previous normalized input for TimeMix token shift (`d_model`).
        time_prev_x: Vec<f32>,
    },
    /// Grafted GQA-SWA fixed ring-buffer KV cache stored as raw BF16 `u16` bits (`O(1)`).
    Swa {
        /// Ring buffer K cache `[window_size * n_kv_heads * head_dim]` as raw BF16 `u16` bits.
        k_cache: Vec<u16>,
        /// Ring buffer V cache `[window_size * n_kv_heads * head_dim]` as raw BF16 `u16` bits.
        v_cache: Vec<u16>,
        /// Cumulative absolute token position (for RoPE).
        pos: usize,
        /// Number of valid populated slots (`0..=window_size`).
        len: usize,
    },
    /// Grafted TTT-Linear per-head fast weights `[n_heads * head_dim * head_dim]` in FP32 (`O(1)`).
    Ttt {
        /// Per-head fast weights `W_t` (`n_heads * head_dim * head_dim` FP32).
        fast_w: Vec<f32>,
    },
}

/// Pure-CPU per-layer recurrent state for [`PackedSpikingRwkv::forward_step_packed`].
#[derive(Clone, Debug)]
pub struct PackedRwkvLayerState {
    /// TimeMix-specific `O(1)` state (RWKV / SWA ring buffer / TTT fast weights).
    pub time: PackedTimeMixState,
    /// ChannelMix LIF membrane potential (`d_ffn`).
    pub channel_lif_v: Vec<f32>,
    /// Previous normalized input for ChannelMix token shift (`d_model`).
    pub channel_prev_x: Vec<f32>,
}

/// Pure-CPU `O(1)` recurrent state for zero-tensor-overhead packed inference.
#[derive(Clone, Debug)]
pub struct PackedRwkvState {
    /// Per-layer states (`layers.len() == n_layers`).
    pub layers: Vec<PackedRwkvLayerState>,
}

impl PackedRwkvState {
    /// Returns the exact `O(1)` recurrent/ring-buffer/fast-weight state payload size in bytes
    /// across all layers (including RWKV states, BF16 SWA ring KV caches, and FP32 TTT fast
    /// weights). Strictly independent of sequence/context length.
    pub fn memory_bytes(&self) -> usize {
        self.layers
            .iter()
            .map(|l| {
                let time_bytes = match &l.time {
                    PackedTimeMixState::Rwkv {
                        time_state,
                        time_lif_v,
                        time_prev_x,
                    } => {
                        (time_state.len() + time_lif_v.len() + time_prev_x.len())
                            * std::mem::size_of::<f32>()
                    }
                    PackedTimeMixState::Swa {
                        k_cache, v_cache, ..
                    } => (k_cache.len() + v_cache.len()) * std::mem::size_of::<u16>(),
                    PackedTimeMixState::Ttt { fast_w } => {
                        fast_w.len() * std::mem::size_of::<f32>()
                    }
                };
                let chan_bytes = (l.channel_lif_v.len() + l.channel_prev_x.len())
                    * std::mem::size_of::<f32>();
                time_bytes + chan_bytes
            })
            .sum()
    }

    /// Converts a batch-1 Burn [`RwkvState`] into a [`PackedRwkvState`].
    pub fn from_rwkv_state(state: &RwkvState) -> Self {
        assert_eq!(
            state.batch_size(),
            1,
            "PackedSpikingRwkv supports batch_size == 1, got {}",
            state.batch_size()
        );
        let layers = state
            .layers
            .iter()
            .map(|l| {
                let time = match &l.time {
                    TimeMixState::Rwkv {
                        time_state,
                        time_lif_v,
                        time_prev_x,
                    } => PackedTimeMixState::Rwkv {
                        time_state: time_state
                            .clone()
                            .into_data()
                            .try_to_vec::<f32>()
                            .expect("time_state must convert to Vec<f32>"),
                        time_lif_v: time_lif_v
                            .clone()
                            .into_data()
                            .try_to_vec::<f32>()
                            .expect("time_lif_v must convert to Vec<f32>"),
                        time_prev_x: time_prev_x
                            .clone()
                            .into_data()
                            .try_to_vec::<f32>()
                            .expect("time_prev_x must convert to Vec<f32>"),
                    },
                    TimeMixState::Swa(swa) => {
                        let k_f32 = swa
                            .k_cache
                            .clone()
                            .into_data()
                            .try_to_vec::<f32>()
                            .expect("swa k_cache must convert to Vec<f32>");
                        let v_f32 = swa
                            .v_cache
                            .clone()
                            .into_data()
                            .try_to_vec::<f32>()
                            .expect("swa v_cache must convert to Vec<f32>");
                        PackedTimeMixState::Swa {
                            k_cache: k_f32.into_iter().map(f32_to_bf16_bits).collect(),
                            v_cache: v_f32.into_iter().map(f32_to_bf16_bits).collect(),
                            pos: swa.pos,
                            len: swa.len,
                        }
                    }
                    TimeMixState::Ttt(ttt) => PackedTimeMixState::Ttt {
                        fast_w: ttt
                            .fast_w
                            .clone()
                            .into_data()
                            .try_to_vec::<f32>()
                            .expect("ttt fast_w must convert to Vec<f32>"),
                    },
                };
                PackedRwkvLayerState {
                    time,
                    channel_lif_v: l
                        .channel_lif_v
                        .clone()
                        .into_data()
                        .try_to_vec::<f32>()
                        .expect("channel_lif_v must convert to Vec<f32>"),
                    channel_prev_x: l
                        .channel_prev_x
                        .clone()
                        .into_data()
                        .try_to_vec::<f32>()
                        .expect("channel_prev_x must convert to Vec<f32>"),
                }
            })
            .collect();
        Self { layers }
    }

    /// Writes this pure-CPU state back into a batch-1 Burn [`RwkvState`] on its device.
    pub fn write_into_rwkv_state(&self, dst: &mut RwkvState) {
        assert_eq!(self.layers.len(), dst.layers.len());
        for (src_l, dst_l) in self.layers.iter().zip(dst.layers.iter_mut()) {
            let device = dst_l.channel_lif_v.device();
            let d_model = src_l.channel_prev_x.len();
            let d_ffn = src_l.channel_lif_v.len();
            match (&src_l.time, &mut dst_l.time) {
                (
                    PackedTimeMixState::Rwkv {
                        time_state: s_ts,
                        time_lif_v: s_lv,
                        time_prev_x: s_px,
                    },
                    TimeMixState::Rwkv {
                        time_state: d_ts,
                        time_lif_v: d_lv,
                        time_prev_x: d_px,
                    },
                ) => {
                    *d_ts = Tensor::<2>::from_data(
                        TensorData::new(s_ts.clone(), [1, d_model]),
                        &device,
                    );
                    *d_lv = Tensor::<2>::from_data(
                        TensorData::new(s_lv.clone(), [1, d_model]),
                        &device,
                    );
                    *d_px = Tensor::<2>::from_data(
                        TensorData::new(s_px.clone(), [1, d_model]),
                        &device,
                    );
                }
                (
                    PackedTimeMixState::Swa {
                        k_cache,
                        v_cache,
                        pos,
                        len,
                    },
                    TimeMixState::Swa(d_swa),
                ) => {
                    let shape = d_swa.k_cache.dims();
                    let k_f32: Vec<f32> = k_cache.iter().copied().map(bf16_bits_to_f32).collect();
                    let v_f32: Vec<f32> = v_cache.iter().copied().map(bf16_bits_to_f32).collect();
                    d_swa.k_cache = Tensor::<4>::from_data(TensorData::new(k_f32, shape), &device);
                    d_swa.v_cache = Tensor::<4>::from_data(TensorData::new(v_f32, shape), &device);
                    d_swa.pos = *pos;
                    d_swa.len = *len;
                }
                (PackedTimeMixState::Ttt { fast_w }, TimeMixState::Ttt(d_ttt)) => {
                    let shape = d_ttt.fast_w.dims();
                    d_ttt.fast_w =
                        Tensor::<4>::from_data(TensorData::new(fast_w.clone(), shape), &device);
                }
                _ => panic!("PackedTimeMixState variant mismatch in write_into_rwkv_state"),
            }
            dst_l.channel_lif_v = Tensor::<2>::from_data(
                TensorData::new(src_l.channel_lif_v.clone(), [1, d_ffn]),
                &device,
            );
            dst_l.channel_prev_x = Tensor::<2>::from_data(
                TensorData::new(src_l.channel_prev_x.clone(), [1, d_model]),
                &device,
            );
        }
    }
}

#[inline]
pub(crate) fn mix_vec_into(x: &[f32], prev_x: &[f32], mix: &[f32], out: &mut [f32]) {
    debug_assert_eq!(x.len(), prev_x.len());
    debug_assert_eq!(x.len(), mix.len());
    debug_assert_eq!(x.len(), out.len());
    for (((&xi, &pi), &m), dst) in x
        .iter()
        .zip(prev_x.iter())
        .zip(mix.iter())
        .zip(out.iter_mut())
    {
        *dst = xi * m + pi * (1.0 - m);
    }
}

#[inline]
pub(crate) fn mix_vec_cpu(x: &[f32], prev_x: &[f32], mix: &[f32]) -> Vec<f32> {
    x.iter()
        .zip(prev_x.iter())
        .zip(mix.iter())
        .map(|((&xi, &pi), &m)| xi * m + pi * (1.0 - m))
        .collect()
}

#[inline]
pub(crate) fn sigmoid_f32(x: f32) -> f32 {
    1.0f32 / (1.0f32 + (-x).exp())
}

#[inline]
pub(crate) fn lif_step_scalar(input: f32, v_prev: f32, cfg: &LifConfig) -> (f32, f32) {
    let v = v_prev * cfg.beta + input;
    let spike = if cfg.bipolar {
        if cfg.max_spike_level == 1 {
            let pos = if (v - cfg.v_th) >= 0.0 { 1.0 } else { 0.0 };
            let neg = if (-v - cfg.v_th) >= 0.0 { 1.0 } else { 0.0 };
            pos - neg
        } else {
            let max_d = cfg.max_spike_level as f32;
            let pos = (v / cfg.v_th).floor().clamp(0.0, max_d);
            let neg = (-v / cfg.v_th).floor().clamp(0.0, max_d);
            pos - neg
        }
    } else if cfg.max_spike_level == 1 {
        if (v - cfg.v_th) >= 0.0 { 1.0 } else { 0.0 }
    } else {
        (v / cfg.v_th)
            .floor()
            .clamp(0.0, cfg.max_spike_level as f32)
    };
    let v_next = if cfg.hard_reset {
        let fired = spike.abs().clamp(0.0, 1.0);
        v * (1.0 - fired)
    } else {
        v - spike * cfg.v_th
    };
    (spike, v_next)
}

/// Bit-packed inference engine created from [`SpikingRwkv::into_packed_inference`].
///
/// Replaces every [`BitLinear`] layer with a 2-bit-plane [`PackedBitLinear`] and runs
/// `O(1)` single-token generation using pure `AND + POPCNT` on all packed spiking layers.
#[derive(Clone, Debug)]
pub struct PackedSpikingRwkv {
    pub(crate) config: SpikingRwkvConfig,
    /// Flattened `[vocab_size, d_model]` embedding table.
    pub(crate) embed_weight: Vec<f32>,
    pub(crate) blocks: Vec<PackedRwkvBlock>,
    pub(crate) ln_out: CpuLayerNorm,
    /// Untied LM head (`None` when `config.tie_embeddings == true`, reusing `embed_weight`).
    pub(crate) lm_head: Option<CpuLinear>,
}

impl PackedSpikingRwkv {
    /// Extracts weights from `model` and packs all [`BitLinear`] layers into [`PackedBitLinear`].
    pub fn from_model(model: &SpikingRwkv) -> Self {
        let embed_weight = model
            .embed
            .weight
            .val()
            .into_data()
            .try_to_vec::<f32>()
            .expect("Embedding weight must convert to Vec<f32>");

        let blocks = model
            .blocks
            .iter()
            .map(|b| {
                let time_mix = if let Some(tm) = &b.time_mix {
                    let time_decay_raw = tm
                        .effective_time_decay_raw()
                        .into_data()
                        .try_to_vec::<f32>()
                        .expect("effective_time_decay_raw must convert to Vec<f32>");
                    let time_decay = tm
                        .time_decay()
                        .into_data()
                        .try_to_vec::<f32>()
                        .expect("time_decay must convert to Vec<f32>");
                    let state_norm_scale: Vec<f32> = time_decay
                        .iter()
                        .map(|&d| (1.0f32 - d * d).max(1e-6).sqrt())
                        .collect();
                    let time_mix_r = tm
                        .time_mix_r
                        .val()
                        .into_data()
                        .try_to_vec::<f32>()
                        .expect("time_mix_r must convert to Vec<f32>");
                    let time_mix_k = tm
                        .time_mix_k
                        .val()
                        .into_data()
                        .try_to_vec::<f32>()
                        .expect("time_mix_k must convert to Vec<f32>");
                    let time_mix_v = tm
                        .time_mix_v
                        .val()
                        .into_data()
                        .try_to_vec::<f32>()
                        .expect("time_mix_v must convert to Vec<f32>");
                    let dynamic_decay = if let (Some(time_mix_w), Some(decay_w1), Some(decay_w2)) =
                        (&tm.time_mix_w, &tm.decay_w1, &tm.decay_w2)
                    {
                        let time_mix_w = time_mix_w
                            .val()
                            .into_data()
                            .try_to_vec::<f32>()
                            .expect("time_mix_w must convert to Vec<f32>");
                        Some(PackedDynamicDecay {
                            time_decay_raw,
                            time_mix_w,
                            decay_w1: CpuLinear::from_burn_linear(decay_w1),
                            decay_w2: CpuLinear::from_burn_linear(decay_w2),
                        })
                    } else {
                        None
                    };
                    PackedBlockTimeMix::Rwkv(PackedTimeMix {
                        time_decay,
                        state_norm_scale,
                        time_mix_r,
                        time_mix_k,
                        time_mix_v,
                        dynamic_decay,
                        r_proj: pack_cont_proj(&tm.r_proj, &tm.r_proj_bit),
                        k_proj: pack_cont_proj(&tm.k_proj, &tm.k_proj_bit),
                        v_proj: pack_cont_proj(&tm.v_proj, &tm.v_proj_bit),
                        o_proj: tm.o_proj.to_packed(),
                    })
                } else if let Some(swa) = &b.swa_time_mix {
                    PackedBlockTimeMix::Swa(swa.to_packed())
                } else if let Some(ttt) = &b.ttt_time_mix {
                    PackedBlockTimeMix::Ttt(ttt.to_packed())
                } else {
                    unreachable!("SpikingRwkvBlock must hold one active TimeMix")
                };

                let ch_mix_k = b
                    .channel_mix
                    .time_mix_k
                    .val()
                    .into_data()
                    .try_to_vec::<f32>()
                    .expect("channel time_mix_k must convert to Vec<f32>");
                let ch_mix_r = b
                    .channel_mix
                    .time_mix_r
                    .val()
                    .into_data()
                    .try_to_vec::<f32>()
                    .expect("channel time_mix_r must convert to Vec<f32>");
                PackedRwkvBlock {
                    ln1: CpuLayerNorm::from_burn_layer_norm(&b.ln1),
                    time_mix,
                    ln2: CpuLayerNorm::from_burn_layer_norm(&b.ln2),
                    channel_mix: PackedChannelMix {
                        time_mix_k: ch_mix_k,
                        time_mix_r: ch_mix_r,
                        k_proj: pack_cont_proj(&b.channel_mix.k_proj, &b.channel_mix.k_proj_bit),
                        r_proj: pack_cont_proj(&b.channel_mix.r_proj, &b.channel_mix.r_proj_bit),
                        v_proj: b.channel_mix.v_proj.to_packed(),
                    },
                }
            })
            .collect();

        let ln_out = CpuLayerNorm::from_burn_layer_norm(&model.ln_out);
        let lm_head = model.lm_head.as_ref().map(CpuLinear::from_burn_linear);

        Self {
            config: model.config.clone(),
            embed_weight,
            blocks,
            ln_out,
            lm_head,
        }
    }

    /// Returns a reference to the model configuration.
    #[inline]
    pub fn config(&self) -> &SpikingRwkvConfig {
        &self.config
    }

    /// Computes per-layer and aggregate `time_decay` half-life diagnostics across all RWKV layers
    /// (matching [`SpikingRwkv::decay_diagnostics`] identically and skipping grafted SWA/TTT layers).
    pub fn decay_diagnostics(&self) -> DecayDiagnosticsReport {
        let per_layer_decays: Vec<(usize, Vec<f32>)> = self
            .blocks
            .iter()
            .enumerate()
            .filter_map(|(idx, b)| match &b.time_mix {
                PackedBlockTimeMix::Rwkv(tm) => Some((idx, tm.time_decay.clone())),
                PackedBlockTimeMix::Swa(_) | PackedBlockTimeMix::Ttt(_) => None,
            })
            .collect();
        build_decay_diagnostics_report(&self.config, &per_layer_decays)
    }

    /// Initializes a pure-CPU [`PackedRwkvState`] for zero-tensor-overhead autoregressive rollout.
    pub fn init_packed_state(&self) -> PackedRwkvState {
        let d_model = self.config.d_model;
        let layers = self
            .blocks
            .iter()
            .enumerate()
            .map(|(layer_idx, b)| {
                let d_ffn = self.config.d_ffn_for_layer(layer_idx);
                let time = match &b.time_mix {
                    PackedBlockTimeMix::Rwkv(_) => PackedTimeMixState::Rwkv {
                        time_state: vec![0.0f32; d_model],
                        time_lif_v: vec![0.0f32; d_model],
                        time_prev_x: vec![0.0f32; d_model],
                    },
                    PackedBlockTimeMix::Swa(swa) => {
                        let kv_elems = swa.kv_cache_elems();
                        PackedTimeMixState::Swa {
                            k_cache: vec![0u16; kv_elems],
                            v_cache: vec![0u16; kv_elems],
                            pos: 0,
                            len: 0,
                        }
                    }
                    PackedBlockTimeMix::Ttt(ttt) => PackedTimeMixState::Ttt {
                        fast_w: ttt.w_init.clone(),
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

    /// Returns the total size in bytes of all packed 2-bit bit-planes (`pos_masks` + `neg_masks`)
    /// across both [`PackedBitLinear`] and [`PackedInt8BitLinear`] layers.
    pub fn packed_weight_bytes(&self) -> usize {
        let mut total = 0usize;
        for b in &self.blocks {
            if let PackedBlockTimeMix::Rwkv(tm) = &b.time_mix {
                total += tm.r_proj.packed_bytes();
                total += tm.k_proj.packed_bytes();
                total += tm.v_proj.packed_bytes();
                total += tm.o_proj.packed_bytes();
            }
            total += b.channel_mix.k_proj.packed_bytes();
            total += b.channel_mix.r_proj.packed_bytes();
            total += b.channel_mix.v_proj.packed_bytes();
        }
        total
    }

    /// Computes exact live memory accounting for this [`PackedSpikingRwkv`] instance.
    pub fn memory_report(&self) -> PackedMemoryReport {
        let mut total_params = self.embed_weight.len()
            + self.ln_out.num_params()
            + self.lm_head.as_ref().map_or(0, CpuLinear::num_params);
        let mut ternary_params = 0usize;
        let mut packed_weight_bytes = 0usize;

        for b in &self.blocks {
            total_params += b.ln1.num_params()
                + b.ln2.num_params()
                + b.channel_mix.time_mix_k.len()
                + b.channel_mix.time_mix_r.len();

            match &b.time_mix {
                PackedBlockTimeMix::Rwkv(tm) => {
                    // Note: state_norm_scale is derived from time_decay, and
                    // dynamic_decay.time_decay_raw aliases the same d_model param counted by time_decay.
                    total_params += tm.time_decay.len()
                        + tm.time_mix_r.len()
                        + tm.time_mix_k.len()
                        + tm.time_mix_v.len()
                        + tm.dynamic_decay
                            .as_ref()
                            .map_or(0, PackedDynamicDecay::num_extra_params);
                    for p in [&tm.r_proj, &tm.k_proj, &tm.v_proj] {
                        total_params += p.num_params();
                        ternary_params += p.ternary_params();
                        packed_weight_bytes += p.packed_bytes();
                    }
                    total_params += tm.o_proj.num_params();
                    ternary_params += tm.o_proj.ternary_params();
                    packed_weight_bytes += tm.o_proj.packed_bytes();
                }
                PackedBlockTimeMix::Swa(swa) => {
                    total_params += swa.num_params();
                }
                PackedBlockTimeMix::Ttt(ttt) => {
                    total_params += ttt.num_params();
                }
            }

            for p in [&b.channel_mix.k_proj, &b.channel_mix.r_proj] {
                total_params += p.num_params();
                ternary_params += p.ternary_params();
                packed_weight_bytes += p.packed_bytes();
            }
            total_params += b.channel_mix.v_proj.num_params();
            ternary_params += b.channel_mix.v_proj.ternary_params();
            packed_weight_bytes += b.channel_mix.v_proj.packed_bytes();
        }

        let dense_params = total_params.saturating_sub(ternary_params);
        let dense_weight_bytes = dense_params * std::mem::size_of::<f32>();
        let total_model_bytes = packed_weight_bytes + dense_weight_bytes;
        let fp32_equivalent_bytes = total_params * std::mem::size_of::<f32>();
        let compression_ratio = if total_model_bytes > 0 {
            (fp32_equivalent_bytes as f64) / (total_model_bytes as f64)
        } else {
            1.0
        };
        let state_bytes_o1 = self.init_packed_state().memory_bytes();

        PackedMemoryReport {
            total_params,
            ternary_params,
            packed_weight_bytes,
            dense_weight_bytes,
            total_model_bytes,
            fp32_equivalent_bytes,
            compression_ratio,
            state_bytes_o1,
        }
    }

    /// Computes the exact element-weighted ternary weight zero ratio across all packed
    /// [`PackedBitLinear`] and [`PackedInt8BitLinear`] layers (`0.0` if none).
    pub fn avg_w_zero(&self) -> f32 {
        let mut zero_weighted = 0.0f64;
        let mut total_weights = 0usize;
        let mut add = |info: Option<(f32, usize)>| {
            if let Some((wz, n)) = info {
                zero_weighted += (wz as f64) * (n as f64);
                total_weights += n;
            }
        };
        for b in &self.blocks {
            if let PackedBlockTimeMix::Rwkv(tm) = &b.time_mix {
                add(tm.r_proj.weight_zero_info());
                add(tm.k_proj.weight_zero_info());
                add(tm.v_proj.weight_zero_info());
                add(tm.o_proj.weight_zero_info());
            }
            add(b.channel_mix.k_proj.weight_zero_info());
            add(b.channel_mix.r_proj.weight_zero_info());
            add(b.channel_mix.v_proj.weight_zero_info());
        }
        if total_weights == 0 {
            0.0
        } else {
            (zero_weighted / (total_weights as f64)) as f32
        }
    }

    /// Atomically serializes this [`PackedSpikingRwkv`] into a compact `.snnp` binary file:
    /// - Pure-RWKV (`!config.hybrid.is_enabled()`): writes exact `SNNP0002` format (100% backward-compatible).
    /// - Hybrid (`config.hybrid.is_enabled()`): writes `SNNP0003` format with per-block
    ///   `TimeMixKind` tag (`0=Rwkv`, `1=Swa`, `2=Ttt`), storing SWA/TTT linear projections as
    ///   BF16 raw `u16` bits and TTT `w_init` / `ttt_norm` in FP32.
    ///
    /// Writes to `<path>.tmp` and atomically renames into `path` so interrupted writes
    /// never corrupt an existing checkpoint.
    pub fn save_packed(&self, path: impl AsRef<Path>) -> io::Result<()> {
        let path = path.as_ref();
        if let Some(parent) = path.parent()
            && !parent.as_os_str().is_empty()
        {
            fs::create_dir_all(parent)?;
        }

        let mut tmp_os = path.as_os_str().to_os_string();
        tmp_os.push(".tmp");
        let tmp_path = PathBuf::from(tmp_os);
        let is_hybrid = self.config.hybrid.is_enabled();

        let write_result = (|| -> io::Result<()> {
            let file = File::create(&tmp_path)?;
            let mut w = BufWriter::new(file);

            // 1. Magic header (SNNP0002 for pure RWKV, SNNP0003 for hybrid)
            if is_hybrid {
                w.write_all(SNNP_MAGIC_V3)?;
            } else {
                w.write_all(SNNP_MAGIC_V2)?;
            }

            // 2. Config JSON
            let cfg_bytes = serde_json::to_vec(&self.config)
                .map_err(|e| io::Error::new(io::ErrorKind::InvalidData, e))?;
            let cfg_len = u32::try_from(cfg_bytes.len()).map_err(|_| {
                io::Error::new(io::ErrorKind::InvalidData, "config JSON exceeds u32::MAX")
            })?;
            write_u32(&mut w, cfg_len)?;
            w.write_all(&cfg_bytes)?;

            // 3. Embedding table
            write_f32_vec(&mut w, &self.embed_weight)?;

            // 4. Residual blocks
            write_u64(&mut w, self.blocks.len() as u64)?;
            for b in &self.blocks {
                write_layer_norm(&mut w, &b.ln1)?;
                match &b.time_mix {
                    PackedBlockTimeMix::Rwkv(tm) => {
                        if is_hybrid {
                            write_u8(&mut w, TIME_MIX_TAG_RWKV)?;
                        }
                        write_f32_vec(&mut w, &tm.time_decay)?;
                        write_f32_vec(&mut w, &tm.state_norm_scale)?;
                        write_f32_vec(&mut w, &tm.time_mix_r)?;
                        write_f32_vec(&mut w, &tm.time_mix_k)?;
                        write_f32_vec(&mut w, &tm.time_mix_v)?;
                        match &tm.dynamic_decay {
                            Some(dd) => {
                                write_u8(&mut w, 1)?;
                                write_f32_vec(&mut w, &dd.time_decay_raw)?;
                                write_f32_vec(&mut w, &dd.time_mix_w)?;
                                write_cpu_linear(&mut w, &dd.decay_w1)?;
                                write_cpu_linear(&mut w, &dd.decay_w2)?;
                            }
                            None => write_u8(&mut w, 0)?,
                        }
                        write_cont_proj(&mut w, &tm.r_proj)?;
                        write_cont_proj(&mut w, &tm.k_proj)?;
                        write_cont_proj(&mut w, &tm.v_proj)?;
                        write_spike_proj(&mut w, &tm.o_proj)?;
                    }
                    PackedBlockTimeMix::Swa(swa) => {
                        debug_assert!(is_hybrid);
                        write_u8(&mut w, TIME_MIX_TAG_SWA)?;
                        write_bf16_linear(&mut w, &swa.q_proj)?;
                        write_bf16_linear(&mut w, &swa.k_proj)?;
                        write_bf16_linear(&mut w, &swa.v_proj)?;
                        write_bf16_linear(&mut w, &swa.o_proj)?;
                    }
                    PackedBlockTimeMix::Ttt(ttt) => {
                        debug_assert!(is_hybrid);
                        write_u8(&mut w, TIME_MIX_TAG_TTT)?;
                        write_bf16_linear(&mut w, &ttt.q_proj)?;
                        write_bf16_linear(&mut w, &ttt.k_proj)?;
                        write_bf16_linear(&mut w, &ttt.v_proj)?;
                        write_bf16_linear(&mut w, &ttt.o_proj)?;
                        write_bf16_linear(&mut w, &ttt.gate_proj)?;
                        write_f32_vec(&mut w, &ttt.w_init)?;
                        write_layer_norm(&mut w, &ttt.ttt_norm)?;
                    }
                }

                write_layer_norm(&mut w, &b.ln2)?;
                write_f32_vec(&mut w, &b.channel_mix.time_mix_k)?;
                write_f32_vec(&mut w, &b.channel_mix.time_mix_r)?;
                write_cont_proj(&mut w, &b.channel_mix.k_proj)?;
                write_cont_proj(&mut w, &b.channel_mix.r_proj)?;
                write_spike_proj(&mut w, &b.channel_mix.v_proj)?;
            }

            // 5. Final LayerNorm & optional LM head (skipped when tied)
            write_layer_norm(&mut w, &self.ln_out)?;
            match &self.lm_head {
                Some(lm_head) => {
                    write_u8(&mut w, 1)?;
                    write_cpu_linear(&mut w, lm_head)?;
                }
                None => write_u8(&mut w, 0)?,
            }

            w.flush()?;
            Ok(())
        })();

        if let Err(err) = write_result {
            let _ = fs::remove_file(&tmp_path);
            return Err(err);
        }

        fs::rename(&tmp_path, path)?;
        Ok(())
    }

    /// Loads a compact `.snnp` binary checkpoint (`SNNP0001`, `SNNP0002`, or `SNNP0003`) directly
    /// into [`PackedSpikingRwkv`] with zero Burn FP32 weight allocation.
    pub fn load_packed(path: impl AsRef<Path>) -> io::Result<Self> {
        let file = File::open(path.as_ref())?;
        let mut r = BufReader::new(file);

        // 1. Validate magic header (accept SNNP0001, SNNP0002, and SNNP0003)
        let mut magic = [0u8; 8];
        r.read_exact(&mut magic)?;
        let version: u8 = if &magic == SNNP_MAGIC_V1 {
            1
        } else if &magic == SNNP_MAGIC_V2 {
            2
        } else if &magic == SNNP_MAGIC_V3 {
            3
        } else {
            return Err(io::Error::new(
                io::ErrorKind::InvalidData,
                format!(
                    "invalid .snnp magic header: expected {:?}, {:?}, or {:?}, got {:?}",
                    SNNP_MAGIC_V1, SNNP_MAGIC_V2, SNNP_MAGIC_V3, magic
                ),
            ));
        };

        // 2. Parse config JSON
        let cfg_len = read_u32(&mut r)? as usize;
        if cfg_len == 0 || cfg_len > 16 * 1024 * 1024 {
            return Err(io::Error::new(
                io::ErrorKind::InvalidData,
                format!("invalid config JSON length {cfg_len}"),
            ));
        }
        let mut cfg_bytes = vec![0u8; cfg_len];
        r.read_exact(&mut cfg_bytes)?;
        let config: SpikingRwkvConfig = serde_json::from_slice(&cfg_bytes)
            .map_err(|e| io::Error::new(io::ErrorKind::InvalidData, e))?;
        if config.vocab_size == 0
            || config.d_model == 0
            || config.n_layers == 0
            || config.ffn_mult == 0
            || (config.use_dynamic_decay && config.decay_lora_rank == 0)
            || !config.lif.beta.is_finite()
            || !(0.0..=1.0).contains(&config.lif.beta)
            || !config.lif.v_th.is_finite()
            || config.lif.v_th <= 0.0
            || !config.lif.surrogate_alpha.is_finite()
            || config.lif.surrogate_alpha <= 0.0
            || config.lif.max_spike_level == 0
        {
            return Err(io::Error::new(
                io::ErrorKind::InvalidData,
                "invalid SpikingRwkvConfig in .snnp header",
            ));
        }
        config
            .try_validate_d_ffn_per_layer(true)
            .map_err(|e| io::Error::new(io::ErrorKind::InvalidData, e))?;
        config
            .hybrid
            .try_validate(config.n_layers, config.d_model)
            .map_err(|e| io::Error::new(io::ErrorKind::InvalidData, e))?;
        if version == 1 && (config.use_dynamic_decay || config.tie_embeddings) {
            return Err(io::Error::new(
                io::ErrorKind::InvalidData,
                "SNNP0001 checkpoint cannot enable v2 use_dynamic_decay or tie_embeddings",
            ));
        }
        if version < 3 && config.hybrid.is_enabled() {
            return Err(io::Error::new(
                io::ErrorKind::InvalidData,
                format!("SNNP000{version} checkpoint cannot contain hybrid layers (requires SNNP0003)"),
            ));
        }

        let d_model = config.d_model;
        let vocab_size = config.vocab_size;

        // 3. Embedding table
        let embed_weight = read_f32_vec_exact(&mut r, vocab_size * d_model)?;

        // 4. Residual blocks
        let n_blocks = read_u64_usize(&mut r)?;
        if n_blocks != config.n_layers {
            return Err(io::Error::new(
                io::ErrorKind::InvalidData,
                format!(
                    ".snnp block count {n_blocks} != config.n_layers {}",
                    config.n_layers
                ),
            ));
        }
        let mut blocks = Vec::with_capacity(n_blocks);
        for layer_idx in 0..n_blocks {
            let ln1 = read_layer_norm(&mut r, d_model)?;
            let kind_tag = if version >= 3 {
                read_u8(&mut r)?
            } else {
                TIME_MIX_TAG_RWKV
            };
            let expected_kind = config.hybrid.layer_kind(layer_idx);
            let time_mix = match kind_tag {
                TIME_MIX_TAG_RWKV => {
                    if expected_kind != TimeMixKind::Rwkv {
                        return Err(io::Error::new(
                            io::ErrorKind::InvalidData,
                            format!(
                                "SNNP0003 layer {layer_idx} tag Rwkv disagrees with config {expected_kind:?}"
                            ),
                        ));
                    }
                    let time_decay = read_f32_vec_exact(&mut r, d_model)?;
                    let state_norm_scale = read_f32_vec_exact(&mut r, d_model)?;
                    let time_mix_r = read_f32_vec_exact(&mut r, d_model)?;
                    let time_mix_k = read_f32_vec_exact(&mut r, d_model)?;
                    let time_mix_v = read_f32_vec_exact(&mut r, d_model)?;
                    let dynamic_decay = if version >= 2 {
                        match read_u8(&mut r)? {
                            0 => {
                                if config.use_dynamic_decay {
                                    return Err(io::Error::new(
                                        io::ErrorKind::InvalidData,
                                        "SNNP missing dynamic decay payload while config.use_dynamic_decay=true",
                                    ));
                                }
                                None
                            }
                            1 => {
                                if !config.use_dynamic_decay {
                                    return Err(io::Error::new(
                                        io::ErrorKind::InvalidData,
                                        "SNNP contains dynamic decay payload while config.use_dynamic_decay=false",
                                    ));
                                }
                                let rank = config.decay_lora_rank;
                                let time_decay_raw = read_f32_vec_exact(&mut r, d_model)?;
                                let time_mix_w = read_f32_vec_exact(&mut r, d_model)?;
                                let decay_w1 = read_cpu_linear(&mut r, d_model, rank)?;
                                let decay_w2 = read_cpu_linear(&mut r, rank, d_model)?;
                                Some(PackedDynamicDecay {
                                    time_decay_raw,
                                    time_mix_w,
                                    decay_w1,
                                    decay_w2,
                                })
                            }
                            other => {
                                return Err(io::Error::new(
                                    io::ErrorKind::InvalidData,
                                    format!("invalid SNNP dynamic_decay flag {other}"),
                                ));
                            }
                        }
                    } else {
                        None
                    };
                    let r_proj = read_cont_proj(&mut r, d_model, d_model)?;
                    let k_proj = read_cont_proj(&mut r, d_model, d_model)?;
                    let v_proj = read_cont_proj(&mut r, d_model, d_model)?;
                    let o_proj = read_spike_proj(&mut r, d_model, d_model)?;
                    PackedBlockTimeMix::Rwkv(PackedTimeMix {
                        time_decay,
                        state_norm_scale,
                        time_mix_r,
                        time_mix_k,
                        time_mix_v,
                        dynamic_decay,
                        r_proj,
                        k_proj,
                        v_proj,
                        o_proj,
                    })
                }
                TIME_MIX_TAG_SWA => {
                    if expected_kind != TimeMixKind::Swa {
                        return Err(io::Error::new(
                            io::ErrorKind::InvalidData,
                            format!(
                                "SNNP0003 layer {layer_idx} tag Swa disagrees with config {expected_kind:?}"
                            ),
                        ));
                    }
                    let n_q = config.hybrid.swa_q_heads;
                    let n_kv = config.hybrid.swa_kv_heads;
                    let head_dim = d_model / n_q;
                    let kv_dim = n_kv * head_dim;
                    let q_proj = read_bf16_linear(&mut r, d_model, d_model)?;
                    let k_proj = read_bf16_linear(&mut r, d_model, kv_dim)?;
                    let v_proj = read_bf16_linear(&mut r, d_model, kv_dim)?;
                    let o_proj = read_bf16_linear(&mut r, d_model, d_model)?;
                    PackedBlockTimeMix::Swa(PackedSwaTimeMix {
                        q_proj,
                        k_proj,
                        v_proj,
                        o_proj,
                        d_model,
                        n_q_heads: n_q,
                        n_kv_heads: n_kv,
                        head_dim,
                        window_size: config.hybrid.swa_window,
                        rope_inv_freq: compute_rope_inv_freq(head_dim, config.hybrid.rope_theta),
                    })
                }
                TIME_MIX_TAG_TTT => {
                    if expected_kind != TimeMixKind::Ttt {
                        return Err(io::Error::new(
                            io::ErrorKind::InvalidData,
                            format!(
                                "SNNP0003 layer {layer_idx} tag Ttt disagrees with config {expected_kind:?}"
                            ),
                        ));
                    }
                    let n_heads = config.hybrid.ttt_heads;
                    let head_dim = d_model / n_heads;
                    let q_proj = read_bf16_linear(&mut r, d_model, d_model)?;
                    let k_proj = read_bf16_linear(&mut r, d_model, d_model)?;
                    let v_proj = read_bf16_linear(&mut r, d_model, d_model)?;
                    let o_proj = read_bf16_linear(&mut r, d_model, d_model)?;
                    let gate_proj = read_bf16_linear(&mut r, d_model, n_heads)?;
                    let w_init = read_f32_vec_exact(&mut r, n_heads * head_dim * head_dim)?;
                    let ttt_norm = read_layer_norm(&mut r, d_model)?;
                    PackedBlockTimeMix::Ttt(PackedTttTimeMix {
                        q_proj,
                        k_proj,
                        v_proj,
                        o_proj,
                        gate_proj,
                        w_init,
                        ttt_norm,
                        d_model,
                        n_heads,
                        head_dim,
                        ridge_lambda: config.hybrid.ttt_ridge_lambda,
                    })
                }
                other => {
                    return Err(io::Error::new(
                        io::ErrorKind::InvalidData,
                        format!("invalid SNNP0003 TimeMix tag {other} at layer {layer_idx}"),
                    ));
                }
            };

            let ln2 = read_layer_norm(&mut r, d_model)?;
            let ch_mix_k = read_f32_vec_exact(&mut r, d_model)?;
            let ch_mix_r = read_f32_vec_exact(&mut r, d_model)?;
            let d_ffn_l = config.d_ffn_for_layer(layer_idx);
            let ch_k_proj = read_cont_proj(&mut r, d_model, d_ffn_l)?;
            let ch_r_proj = read_cont_proj(&mut r, d_model, d_model)?;
            let ch_v_proj = read_spike_proj(&mut r, d_ffn_l, d_model)?;

            blocks.push(PackedRwkvBlock {
                ln1,
                time_mix,
                ln2,
                channel_mix: PackedChannelMix {
                    time_mix_k: ch_mix_k,
                    time_mix_r: ch_mix_r,
                    k_proj: ch_k_proj,
                    r_proj: ch_r_proj,
                    v_proj: ch_v_proj,
                },
            });
        }

        // 5. Final LayerNorm & LM head (always present in SNNP0001; optional in SNNP0002/SNNP0003)
        let ln_out = read_layer_norm(&mut r, d_model)?;
        let lm_head = if version >= 2 {
            match read_u8(&mut r)? {
                0 => {
                    if !config.tie_embeddings {
                        return Err(io::Error::new(
                            io::ErrorKind::InvalidData,
                            "SNNP missing lm_head payload while config.tie_embeddings=false",
                        ));
                    }
                    None
                }
                1 => {
                    if config.tie_embeddings {
                        return Err(io::Error::new(
                            io::ErrorKind::InvalidData,
                            "SNNP contains lm_head payload while config.tie_embeddings=true",
                        ));
                    }
                    Some(read_cpu_linear(&mut r, d_model, vocab_size)?)
                }
                other => {
                    return Err(io::Error::new(
                        io::ErrorKind::InvalidData,
                        format!("invalid SNNP lm_head flag {other}"),
                    ));
                }
            }
        } else {
            Some(read_cpu_linear(&mut r, d_model, vocab_size)?)
        };

        Ok(Self {
            config,
            embed_weight,
            blocks,
            ln_out,
            lm_head,
        })
    }

    /// Single-token `O(1)` packed inference step using a pure-CPU [`PackedRwkvState`].
    ///
    /// Returns `(logits, avg_fire_rate)` where `logits.len() == config.vocab_size`.
    pub fn forward_step_packed(
        &self,
        token_id: usize,
        state: &mut PackedRwkvState,
    ) -> (Vec<f32>, f32) {
        self.forward_step_packed_inner::<false>(token_id, state, None)
    }

    /// Single-token `O(1)` packed inference step with optional layer-wise CPU profiling.
    ///
    /// When `profile` is `None`, delegates to the unprofiled fast path with zero timing overhead.
    pub fn forward_step_packed_profiled(
        &self,
        token_id: usize,
        state: &mut PackedRwkvState,
        profile: Option<&mut CpuProfileAccumulator>,
    ) -> (Vec<f32>, f32) {
        match profile {
            Some(acc) => self.forward_step_packed_inner::<true>(token_id, state, Some(acc)),
            None => self.forward_step_packed_inner::<false>(token_id, state, None),
        }
    }

    /// Converts this [`PackedSpikingRwkv`] into a [`FastPackedSpikingRwkv`] engine using
    /// column-major event-driven `BitLinear`, SIMD-accelerated `Int8BitLinear`, a persistent
    /// CPU thread pool of `num_threads` threads, and an FP32 or INT8 `lm_head`.
    pub fn into_cpu_fast(&self, num_threads: usize, lm_head_int8: bool) -> FastPackedSpikingRwkv {
        FastPackedSpikingRwkv::from_packed(self, num_threads, lm_head_int8)
    }

    fn forward_step_packed_inner<const PROFILED: bool>(
        &self,
        token_id: usize,
        state: &mut PackedRwkvState,
        profile: Option<&mut CpuProfileAccumulator>,
    ) -> (Vec<f32>, f32) {
        use std::time::Instant;

        assert!(
            token_id < self.config.vocab_size,
            "token_id {token_id} out of range for vocab_size {}",
            self.config.vocab_size
        );
        assert_eq!(state.layers.len(), self.blocks.len());

        let step_start = PROFILED.then(Instant::now);
        let mut prof = CpuStepProfile::default();

        let d_model = self.config.d_model;
        let max_d_ffn = self.config.max_d_ffn();
        let lif = &self.config.lif;

        let mut x = self.embed_weight[token_id * d_model..(token_id + 1) * d_model].to_vec();
        let mut active_spikes: usize = 0;
        let mut total_neurons: usize = 0;

        let mut lif_in_buf = if PROFILED {
            vec![0.0f32; d_model]
        } else {
            Vec::new()
        };
        let mut time_spikes = vec![0.0f32; d_model];
        let mut chan_spikes = vec![0.0f32; max_d_ffn];

        for (block, layer_state) in self.blocks.iter().zip(state.layers.iter_mut()) {
            // 1. TimeMix (Spiking-RWKV / GQA-SWA / TTT-Linear)
            let h1 = block.ln1.forward_vec(&x);

            match (&block.time_mix, &mut layer_state.time) {
                (
                    PackedBlockTimeMix::Rwkv(tm),
                    PackedTimeMixState::Rwkv {
                        time_state,
                        time_lif_v,
                        time_prev_x,
                    },
                ) => {
                    let t_rwkv_shift = PROFILED.then(Instant::now);
                    let xr = mix_vec_cpu(&h1, time_prev_x, &tm.time_mix_r);
                    let xk = mix_vec_cpu(&h1, time_prev_x, &tm.time_mix_k);
                    let xv = mix_vec_cpu(&h1, time_prev_x, &tm.time_mix_v);
                    let dyn_step = tm
                        .dynamic_decay
                        .as_ref()
                        .map(|dd| dd.step_decay_and_scale(&h1, time_prev_x));
                    time_prev_x.copy_from_slice(&h1);
                    if let Some(t0) = t_rwkv_shift {
                        prof.rwkv_state_us += t0.elapsed().as_secs_f64() * 1e6;
                    }

                    let t_int8_tm = PROFILED.then(Instant::now);
                    let r_raw = tm.r_proj.forward_vec(&xr);
                    let k_raw = tm.k_proj.forward_vec(&xk);
                    let v = tm.v_proj.forward_vec(&xv);
                    if let Some(t0) = t_int8_tm {
                        prof.int8_bit_linear_us += t0.elapsed().as_secs_f64() * 1e6;
                    }

                    let (decay_slice, scale_slice): (&[f32], &[f32]) = match &dyn_step {
                        Some((d, s)) => (d.as_slice(), s.as_slice()),
                        None => (tm.time_decay.as_slice(), tm.state_norm_scale.as_slice()),
                    };

                    if PROFILED {
                        let t_state = Instant::now();
                        for c in 0..d_model {
                            let next_s =
                                time_state[c] * decay_slice[c] + sigmoid_f32(k_raw[c]) * v[c];
                            time_state[c] = next_s;
                            lif_in_buf[c] = next_s * scale_slice[c];
                        }
                        prof.rwkv_state_us += t_state.elapsed().as_secs_f64() * 1e6;

                        let t_lif = Instant::now();
                        for c in 0..d_model {
                            let lif_in = lif_in_buf[c];
                            if self.config.use_dense_baseline {
                                time_spikes[c] = lif_in * sigmoid_f32(lif_in);
                                active_spikes += 1;
                            } else {
                                let (s, next_v) = lif_step_scalar(lif_in, time_lif_v[c], lif);
                                time_lif_v[c] = next_v;
                                time_spikes[c] = s;
                                if s.abs() > 0.0 {
                                    active_spikes += 1;
                                }
                            }
                        }
                        prof.lif_us += t_lif.elapsed().as_secs_f64() * 1e6;
                    } else {
                        for c in 0..d_model {
                            let next_s =
                                time_state[c] * decay_slice[c] + sigmoid_f32(k_raw[c]) * v[c];
                            time_state[c] = next_s;
                            let lif_in = next_s * scale_slice[c];
                            if self.config.use_dense_baseline {
                                time_spikes[c] = lif_in * sigmoid_f32(lif_in);
                                active_spikes += 1;
                            } else {
                                let (s, next_v) = lif_step_scalar(lif_in, time_lif_v[c], lif);
                                time_lif_v[c] = next_v;
                                time_spikes[c] = s;
                                if s.abs() > 0.0 {
                                    active_spikes += 1;
                                }
                            }
                        }
                    }
                    total_neurons += d_model;

                    let t_bit_o = PROFILED.then(Instant::now);
                    let o_out = tm.o_proj.forward_spikes(
                        &time_spikes,
                        lif.max_spike_level,
                        lif.bipolar,
                    );
                    if let Some(t0) = t_bit_o {
                        prof.bit_linear_us += t0.elapsed().as_secs_f64() * 1e6;
                    }

                    let t_gate_tm = PROFILED.then(Instant::now);
                    for c in 0..d_model {
                        x[c] += sigmoid_f32(r_raw[c]) * o_out[c];
                    }
                    if let Some(t0) = t_gate_tm {
                        prof.rwkv_state_us += t0.elapsed().as_secs_f64() * 1e6;
                    }
                }
                (
                    PackedBlockTimeMix::Swa(swa),
                    PackedTimeMixState::Swa {
                        k_cache,
                        v_cache,
                        pos,
                        len,
                    },
                ) => {
                    let t_swa = PROFILED.then(Instant::now);
                    let o_out = swa.forward_step_vec(&h1, k_cache, v_cache, pos, len);
                    for c in 0..d_model {
                        x[c] += o_out[c];
                    }
                    if let Some(t0) = t_swa {
                        prof.swa_us += t0.elapsed().as_secs_f64() * 1e6;
                    }
                }
                (PackedBlockTimeMix::Ttt(ttt), PackedTimeMixState::Ttt { fast_w }) => {
                    let t_ttt = PROFILED.then(Instant::now);
                    let o_out = ttt.forward_step_vec(&h1, fast_w);
                    for c in 0..d_model {
                        x[c] += o_out[c];
                    }
                    if let Some(t0) = t_ttt {
                        prof.ttt_us += t0.elapsed().as_secs_f64() * 1e6;
                    }
                }
                _ => panic!("PackedRwkvLayerState variant does not match PackedBlockTimeMix"),
            }

            // 2. SpikingChannelMix
            let h2 = block.ln2.forward_vec(&x);

            let t_ch_shift = PROFILED.then(Instant::now);
            let ch_xk = mix_vec_cpu(
                &h2,
                &layer_state.channel_prev_x,
                &block.channel_mix.time_mix_k,
            );
            let ch_xr = mix_vec_cpu(
                &h2,
                &layer_state.channel_prev_x,
                &block.channel_mix.time_mix_r,
            );
            layer_state.channel_prev_x.copy_from_slice(&h2);
            if let Some(t0) = t_ch_shift {
                prof.rwkv_state_us += t0.elapsed().as_secs_f64() * 1e6;
            }

            let t_int8_ch = PROFILED.then(Instant::now);
            let k_ffn = block.channel_mix.k_proj.forward_vec(&ch_xk);
            let r_ch = block.channel_mix.r_proj.forward_vec(&ch_xr);
            if let Some(t0) = t_int8_ch {
                prof.int8_bit_linear_us += t0.elapsed().as_secs_f64() * 1e6;
            }

            let t_lif_ch = PROFILED.then(Instant::now);
            let d_ffn = k_ffn.len();
            assert_eq!(layer_state.channel_lif_v.len(), d_ffn);
            for c in 0..d_ffn {
                if self.config.use_dense_baseline {
                    let r = k_ffn[c].max(0.0);
                    chan_spikes[c] = r * r;
                    active_spikes += 1;
                } else {
                    let (s, next_v) = lif_step_scalar(k_ffn[c], layer_state.channel_lif_v[c], lif);
                    layer_state.channel_lif_v[c] = next_v;
                    chan_spikes[c] = s;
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
            let kv = block.channel_mix.v_proj.forward_spikes(
                &chan_spikes[..d_ffn],
                lif.max_spike_level,
                lif.bipolar,
            );
            if let Some(t0) = t_bit_v {
                prof.bit_linear_us += t0.elapsed().as_secs_f64() * 1e6;
            }

            let t_gate_ch = PROFILED.then(Instant::now);
            for c in 0..d_model {
                x[c] += sigmoid_f32(r_ch[c]) * kv[c];
            }
            if let Some(t0) = t_gate_ch {
                prof.rwkv_state_us += t0.elapsed().as_secs_f64() * 1e6;
            }
        }

        let x_norm = self.ln_out.forward_vec(&x);

        let t_lm = PROFILED.then(Instant::now);
        let logits = if let Some(lm_head) = &self.lm_head {
            lm_head.forward_vec(&x_norm)
        } else {
            tied_lm_head_forward(&self.embed_weight, &x_norm, self.config.vocab_size, d_model)
        };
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

        let avg_fire_rate = if total_neurons > 0 {
            (active_spikes as f32) / (total_neurons as f32)
        } else {
            0.0
        };

        (logits, avg_fire_rate)
    }

    /// Single-token `O(1)` packed inference step updating a batch-1 Burn [`RwkvState`] in place.
    ///
    /// Returns `(logits, avg_fire_rate)` where `logits.len() == config.vocab_size`.
    pub fn forward_step(&self, token_id: usize, state: &mut RwkvState) -> (Vec<f32>, f32) {
        let mut packed_state = PackedRwkvState::from_rwkv_state(state);
        let result = self.forward_step_packed(token_id, &mut packed_state);
        packed_state.write_into_rwkv_state(state);
        result
    }

    /// Uploads all packed 2-bit bit-plane layers ([`PackedBitLinear`] -> [`GpuPackedBitLinear`]
    /// and [`PackedInt8BitLinear`] -> [`GpuPackedInt8BitLinear`]) once to the active CubeCL GPU
    /// device (`cuda`, `vulkan`, or `metal`) and returns a [`GpuPackedSpikingRwkv`] engine.
    ///
    /// Returns `None` when built without GPU features (e.g. `--features cpu`) or when no
    /// compatible GPU device is available.
    pub fn into_gpu_packed(&self) -> Option<GpuPackedSpikingRwkv> {
        let (client, backend_name) = default_gpu_client_with_name()?;

        let upload_spike_proj = |proj: &PackedSpikeProj| -> GpuSpikeProj {
            match proj {
                PackedSpikeProj::Bit(b) => {
                    GpuSpikeProj::Bit(Box::new(GpuPackedBitLinear::from_packed_parts(
                        client.clone(),
                        b.d_in(),
                        b.d_out(),
                        b.words_per_col(),
                        b.gamma(),
                        b.pos_masks(),
                        b.neg_masks(),
                    )))
                }
                PackedSpikeProj::Dense(d) => GpuSpikeProj::Dense(d.clone()),
            }
        };

        let upload_cont_proj = |proj: &PackedContProj| -> GpuContProj {
            match proj {
                PackedContProj::Int8Bit(b) => {
                    GpuContProj::Int8Bit(Box::new(GpuPackedInt8BitLinear::from_packed_parts(
                        client.clone(),
                        b.d_in(),
                        b.d_out(),
                        b.words_per_col(),
                        b.gamma(),
                        b.pos_masks(),
                        b.neg_masks(),
                    )))
                }
                PackedContProj::Dense(d) => GpuContProj::Dense(d.clone()),
            }
        };

        let blocks = self
            .blocks
            .iter()
            .map(|b| {
                let time_mix = match &b.time_mix {
                    PackedBlockTimeMix::Rwkv(tm) => GpuPackedBlockTimeMix::Rwkv(GpuPackedTimeMix {
                        time_decay: tm.time_decay.clone(),
                        state_norm_scale: tm.state_norm_scale.clone(),
                        time_mix_r: tm.time_mix_r.clone(),
                        time_mix_k: tm.time_mix_k.clone(),
                        time_mix_v: tm.time_mix_v.clone(),
                        dynamic_decay: tm.dynamic_decay.clone(),
                        r_proj: upload_cont_proj(&tm.r_proj),
                        k_proj: upload_cont_proj(&tm.k_proj),
                        v_proj: upload_cont_proj(&tm.v_proj),
                        o_proj: upload_spike_proj(&tm.o_proj),
                    }),
                    PackedBlockTimeMix::Swa(swa) => GpuPackedBlockTimeMix::Swa(swa.clone()),
                    PackedBlockTimeMix::Ttt(ttt) => GpuPackedBlockTimeMix::Ttt(ttt.clone()),
                };
                GpuPackedRwkvBlock {
                    ln1: b.ln1.clone(),
                    time_mix,
                    ln2: b.ln2.clone(),
                    channel_mix: GpuPackedChannelMix {
                        time_mix_k: b.channel_mix.time_mix_k.clone(),
                        time_mix_r: b.channel_mix.time_mix_r.clone(),
                        k_proj: upload_cont_proj(&b.channel_mix.k_proj),
                        r_proj: upload_cont_proj(&b.channel_mix.r_proj),
                        v_proj: upload_spike_proj(&b.channel_mix.v_proj),
                    },
                }
            })
            .collect();

        Some(GpuPackedSpikingRwkv {
            config: self.config.clone(),
            backend_name,
            memory_report: self.memory_report(),
            avg_w_zero: self.avg_w_zero(),
            embed_weight: self.embed_weight.clone(),
            blocks,
            ln_out: self.ln_out.clone(),
            lm_head: self.lm_head.clone(),
        })
    }
}

// ============================================================================
// Phase 4B: GpuPackedSpikingRwkv (GPU-Resident 2-Bit BitPlane Inference)
// ============================================================================

#[derive(Clone, Debug)]
enum GpuSpikeProj {
    Bit(Box<GpuPackedBitLinear>),
    Dense(CpuLinear),
}

impl GpuSpikeProj {
    fn forward_spikes(&self, spikes: &[f32], max_spike_level: u32, bipolar: bool) -> Vec<f32> {
        match self {
            Self::Bit(gpu) => {
                if bipolar {
                    let pos: Vec<f32> = spikes.iter().map(|&s| s.max(0.0)).collect();
                    let neg: Vec<f32> = spikes.iter().map(|&s| (-s).max(0.0)).collect();
                    let out_pos = gpu.forward_spikes(&pos, max_spike_level);
                    let out_neg = gpu.forward_spikes(&neg, max_spike_level);
                    out_pos
                        .into_iter()
                        .zip(out_neg)
                        .map(|(p, n)| p - n)
                        .collect()
                } else {
                    gpu.forward_spikes(spikes, max_spike_level)
                }
            }
            Self::Dense(dense) => dense.forward_vec(spikes),
        }
    }

    #[inline]
    fn packed_bytes(&self) -> usize {
        match self {
            Self::Bit(gpu) => gpu.packed_bytes(),
            Self::Dense(_) => 0,
        }
    }
}

#[derive(Clone, Debug)]
enum GpuContProj {
    Int8Bit(Box<GpuPackedInt8BitLinear>),
    Dense(CpuLinear),
}

impl GpuContProj {
    fn forward_vec(&self, x: &[f32]) -> Vec<f32> {
        match self {
            Self::Int8Bit(gpu) => gpu.forward(x),
            Self::Dense(dense) => dense.forward_vec(x),
        }
    }

    #[inline]
    fn packed_bytes(&self) -> usize {
        match self {
            Self::Int8Bit(gpu) => gpu.packed_bytes(),
            Self::Dense(_) => 0,
        }
    }
}

#[derive(Clone, Debug)]
struct GpuPackedTimeMix {
    time_decay: Vec<f32>,
    state_norm_scale: Vec<f32>,
    time_mix_r: Vec<f32>,
    time_mix_k: Vec<f32>,
    time_mix_v: Vec<f32>,
    dynamic_decay: Option<PackedDynamicDecay>,
    r_proj: GpuContProj,
    k_proj: GpuContProj,
    v_proj: GpuContProj,
    o_proj: GpuSpikeProj,
}

#[derive(Clone, Debug)]
struct GpuPackedChannelMix {
    time_mix_k: Vec<f32>,
    time_mix_r: Vec<f32>,
    k_proj: GpuContProj,
    r_proj: GpuContProj,
    v_proj: GpuSpikeProj,
}

#[derive(Clone, Debug)]
enum GpuPackedBlockTimeMix {
    Rwkv(GpuPackedTimeMix),
    Swa(PackedSwaTimeMix),
    Ttt(PackedTttTimeMix),
}

#[derive(Clone, Debug)]
struct GpuPackedRwkvBlock {
    ln1: CpuLayerNorm,
    time_mix: GpuPackedBlockTimeMix,
    ln2: CpuLayerNorm,
    channel_mix: GpuPackedChannelMix,
}

/// GPU-resident bit-packed inference engine created via [`PackedSpikingRwkv::into_gpu_packed`].
///
/// Keeps all 2-bit ternary bit-planes resident on the active CubeCL GPU (`cuda`, `vulkan`, or
/// `metal`) and dispatches:
/// - Spike-input projections (`o_proj`, `v_proj`) to [`GpuPackedBitLinear::forward_spikes`]
///   (pure `AND + POPCNT` for binary `D = 1` and fused bit-sliced ISN for `D > 1`).
/// - Continuous-activation ternary projections (`r_proj`, `k_proj`, `v_proj` in TimeMix and
///   `k_proj`, `r_proj` in ChannelMix when `use_bitlinear_all == true`) to
///   [`GpuPackedInt8BitLinear::forward`].
#[derive(Clone, Debug)]
pub struct GpuPackedSpikingRwkv {
    config: SpikingRwkvConfig,
    backend_name: &'static str,
    memory_report: PackedMemoryReport,
    avg_w_zero: f32,
    embed_weight: Vec<f32>,
    blocks: Vec<GpuPackedRwkvBlock>,
    ln_out: CpuLayerNorm,
    lm_head: Option<CpuLinear>,
}

impl GpuPackedSpikingRwkv {
    /// Returns a reference to the model configuration.
    #[inline]
    pub fn config(&self) -> &SpikingRwkvConfig {
        &self.config
    }

    /// Computes per-layer and aggregate `time_decay` half-life diagnostics across all RWKV layers
    /// (matching [`SpikingRwkv::decay_diagnostics`] identically and skipping grafted SWA/TTT layers).
    pub fn decay_diagnostics(&self) -> DecayDiagnosticsReport {
        let per_layer_decays: Vec<(usize, Vec<f32>)> = self
            .blocks
            .iter()
            .enumerate()
            .filter_map(|(idx, b)| match &b.time_mix {
                GpuPackedBlockTimeMix::Rwkv(tm) => Some((idx, tm.time_decay.clone())),
                GpuPackedBlockTimeMix::Swa(_) | GpuPackedBlockTimeMix::Ttt(_) => None,
            })
            .collect();
        build_decay_diagnostics_report(&self.config, &per_layer_decays)
    }

    /// Returns the active GPU backend name (`"cuda"`, `"vulkan"`, or `"metal"`).
    #[inline]
    pub fn backend_name(&self) -> &'static str {
        self.backend_name
    }

    /// Returns live memory accounting matching [`PackedSpikingRwkv::memory_report`].
    #[inline]
    pub fn memory_report(&self) -> PackedMemoryReport {
        self.memory_report.clone()
    }

    /// Returns the total size in bytes of all GPU-resident 2-bit bit-planes.
    pub fn packed_weight_bytes(&self) -> usize {
        let mut total = 0usize;
        for b in &self.blocks {
            if let GpuPackedBlockTimeMix::Rwkv(tm) = &b.time_mix {
                total += tm.r_proj.packed_bytes();
                total += tm.k_proj.packed_bytes();
                total += tm.v_proj.packed_bytes();
                total += tm.o_proj.packed_bytes();
            }
            total += b.channel_mix.k_proj.packed_bytes();
            total += b.channel_mix.r_proj.packed_bytes();
            total += b.channel_mix.v_proj.packed_bytes();
        }
        total
    }

    /// Returns the element-weighted ternary weight zero ratio across all packed layers.
    #[inline]
    pub fn avg_w_zero(&self) -> f32 {
        self.avg_w_zero
    }

    /// Initializes an `O(1)` [`PackedRwkvState`] for autoregressive GPU-packed inference.
    pub fn init_packed_state(&self) -> PackedRwkvState {
        let d_model = self.config.d_model;
        let layers = self
            .blocks
            .iter()
            .enumerate()
            .map(|(layer_idx, b)| {
                let d_ffn = self.config.d_ffn_for_layer(layer_idx);
                let time = match &b.time_mix {
                    GpuPackedBlockTimeMix::Rwkv(_) => PackedTimeMixState::Rwkv {
                        time_state: vec![0.0f32; d_model],
                        time_lif_v: vec![0.0f32; d_model],
                        time_prev_x: vec![0.0f32; d_model],
                    },
                    GpuPackedBlockTimeMix::Swa(swa) => {
                        let kv_elems = swa.kv_cache_elems();
                        PackedTimeMixState::Swa {
                            k_cache: vec![0u16; kv_elems],
                            v_cache: vec![0u16; kv_elems],
                            pos: 0,
                            len: 0,
                        }
                    }
                    GpuPackedBlockTimeMix::Ttt(ttt) => PackedTimeMixState::Ttt {
                        fast_w: ttt.w_init.clone(),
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

    /// Single-token `O(1)` GPU-accelerated packed inference step.
    ///
    /// Returns `(logits, avg_fire_rate)` where `logits.len() == config.vocab_size`.
    pub fn forward_step_packed(
        &self,
        token_id: usize,
        state: &mut PackedRwkvState,
    ) -> (Vec<f32>, f32) {
        assert!(
            token_id < self.config.vocab_size,
            "token_id {token_id} out of range for vocab_size {}",
            self.config.vocab_size
        );
        assert_eq!(state.layers.len(), self.blocks.len());

        let d_model = self.config.d_model;
        let max_d_ffn = self.config.max_d_ffn();
        let lif = &self.config.lif;

        let mut x = self.embed_weight[token_id * d_model..(token_id + 1) * d_model].to_vec();
        let mut active_spikes: usize = 0;
        let mut total_neurons: usize = 0;

        let mut time_spikes = vec![0.0f32; d_model];
        let mut chan_spikes = vec![0.0f32; max_d_ffn];

        for (block, layer_state) in self.blocks.iter().zip(state.layers.iter_mut()) {
            // 1. TimeMix (Spiking-RWKV / GQA-SWA / TTT-Linear)
            let h1 = block.ln1.forward_vec(&x);
            match (&block.time_mix, &mut layer_state.time) {
                (
                    GpuPackedBlockTimeMix::Rwkv(tm),
                    PackedTimeMixState::Rwkv {
                        time_state,
                        time_lif_v,
                        time_prev_x,
                    },
                ) => {
                    let xr = mix_vec_cpu(&h1, time_prev_x, &tm.time_mix_r);
                    let xk = mix_vec_cpu(&h1, time_prev_x, &tm.time_mix_k);
                    let xv = mix_vec_cpu(&h1, time_prev_x, &tm.time_mix_v);
                    let dyn_step = tm
                        .dynamic_decay
                        .as_ref()
                        .map(|dd| dd.step_decay_and_scale(&h1, time_prev_x));
                    time_prev_x.copy_from_slice(&h1);

                    let r_raw = tm.r_proj.forward_vec(&xr);
                    let k_raw = tm.k_proj.forward_vec(&xk);
                    let v = tm.v_proj.forward_vec(&xv);

                    let (decay_slice, scale_slice): (&[f32], &[f32]) = match &dyn_step {
                        Some((d, s)) => (d.as_slice(), s.as_slice()),
                        None => (tm.time_decay.as_slice(), tm.state_norm_scale.as_slice()),
                    };

                    for c in 0..d_model {
                        let next_s =
                            time_state[c] * decay_slice[c] + sigmoid_f32(k_raw[c]) * v[c];
                        time_state[c] = next_s;
                        let lif_in = next_s * scale_slice[c];
                        if self.config.use_dense_baseline {
                            time_spikes[c] = lif_in * sigmoid_f32(lif_in);
                            active_spikes += 1;
                        } else {
                            let (s, next_v) = lif_step_scalar(lif_in, time_lif_v[c], lif);
                            time_lif_v[c] = next_v;
                            time_spikes[c] = s;
                            if s.abs() > 0.0 {
                                active_spikes += 1;
                            }
                        }
                    }
                    total_neurons += d_model;

                    let o_out = tm.o_proj.forward_spikes(
                        &time_spikes,
                        lif.max_spike_level,
                        lif.bipolar,
                    );
                    for c in 0..d_model {
                        x[c] += sigmoid_f32(r_raw[c]) * o_out[c];
                    }
                }
                (
                    GpuPackedBlockTimeMix::Swa(swa),
                    PackedTimeMixState::Swa {
                        k_cache,
                        v_cache,
                        pos,
                        len,
                    },
                ) => {
                    let o_out = swa.forward_step_vec(&h1, k_cache, v_cache, pos, len);
                    for c in 0..d_model {
                        x[c] += o_out[c];
                    }
                }
                (GpuPackedBlockTimeMix::Ttt(ttt), PackedTimeMixState::Ttt { fast_w }) => {
                    let o_out = ttt.forward_step_vec(&h1, fast_w);
                    for c in 0..d_model {
                        x[c] += o_out[c];
                    }
                }
                _ => panic!("PackedRwkvLayerState variant does not match GpuPackedBlockTimeMix"),
            }

            // 2. SpikingChannelMix
            let h2 = block.ln2.forward_vec(&x);
            let ch_xk = mix_vec_cpu(
                &h2,
                &layer_state.channel_prev_x,
                &block.channel_mix.time_mix_k,
            );
            let ch_xr = mix_vec_cpu(
                &h2,
                &layer_state.channel_prev_x,
                &block.channel_mix.time_mix_r,
            );
            layer_state.channel_prev_x.copy_from_slice(&h2);

            let k_ffn = block.channel_mix.k_proj.forward_vec(&ch_xk);
            let d_ffn = k_ffn.len();
            assert_eq!(layer_state.channel_lif_v.len(), d_ffn);
            for c in 0..d_ffn {
                if self.config.use_dense_baseline {
                    let r = k_ffn[c].max(0.0);
                    chan_spikes[c] = r * r;
                    active_spikes += 1;
                } else {
                    let (s, next_v) = lif_step_scalar(k_ffn[c], layer_state.channel_lif_v[c], lif);
                    layer_state.channel_lif_v[c] = next_v;
                    chan_spikes[c] = s;
                    if s.abs() > 0.0 {
                        active_spikes += 1;
                    }
                }
            }
            total_neurons += d_ffn;

            let kv = block.channel_mix.v_proj.forward_spikes(
                &chan_spikes[..d_ffn],
                lif.max_spike_level,
                lif.bipolar,
            );
            let r_ch = block.channel_mix.r_proj.forward_vec(&ch_xr);
            for c in 0..d_model {
                x[c] += sigmoid_f32(r_ch[c]) * kv[c];
            }
        }

        let x_norm = self.ln_out.forward_vec(&x);
        let logits = if let Some(lm_head) = &self.lm_head {
            lm_head.forward_vec(&x_norm)
        } else {
            tied_lm_head_forward(&self.embed_weight, &x_norm, self.config.vocab_size, d_model)
        };
        let avg_fire_rate = if total_neurons > 0 {
            (active_spikes as f32) / (total_neurons as f32)
        } else {
            0.0
        };

        (logits, avg_fire_rate)
    }

    /// Single-token `O(1)` GPU-accelerated packed inference step updating a batch-1 Burn
    /// [`RwkvState`] in place.
    pub fn forward_step(&self, token_id: usize, state: &mut RwkvState) -> (Vec<f32>, f32) {
        let mut packed_state = PackedRwkvState::from_rwkv_state(state);
        let result = self.forward_step_packed(token_id, &mut packed_state);
        packed_state.write_into_rwkv_state(state);
        result
    }
}

// ============================================================================
// Phase 4: .snnp Compact Binary Serialization Helpers
// ============================================================================

const PROJ_TAG_DENSE: u8 = 0;
const PROJ_TAG_TERNARY: u8 = 1;

const TIME_MIX_TAG_RWKV: u8 = 0;
const TIME_MIX_TAG_SWA: u8 = 1;
const TIME_MIX_TAG_TTT: u8 = 2;

fn write_u8(w: &mut impl Write, v: u8) -> io::Result<()> {
    w.write_all(&[v])
}

fn read_u8(r: &mut impl Read) -> io::Result<u8> {
    let mut buf = [0u8; 1];
    r.read_exact(&mut buf)?;
    Ok(buf[0])
}

fn write_u32(w: &mut impl Write, v: u32) -> io::Result<()> {
    w.write_all(&v.to_le_bytes())
}

fn read_u32(r: &mut impl Read) -> io::Result<u32> {
    let mut buf = [0u8; 4];
    r.read_exact(&mut buf)?;
    Ok(u32::from_le_bytes(buf))
}

fn write_u64(w: &mut impl Write, v: u64) -> io::Result<()> {
    w.write_all(&v.to_le_bytes())
}

fn read_u64_usize(r: &mut impl Read) -> io::Result<usize> {
    let mut buf = [0u8; 8];
    r.read_exact(&mut buf)?;
    let raw = u64::from_le_bytes(buf);
    usize::try_from(raw)
        .map_err(|_| io::Error::new(io::ErrorKind::InvalidData, "u64 length exceeds usize::MAX"))
}

fn write_f32(w: &mut impl Write, v: f32) -> io::Result<()> {
    w.write_all(&v.to_le_bytes())
}

fn read_f32(r: &mut impl Read) -> io::Result<f32> {
    let mut buf = [0u8; 4];
    r.read_exact(&mut buf)?;
    Ok(f32::from_le_bytes(buf))
}

fn write_f32_vec(w: &mut impl Write, data: &[f32]) -> io::Result<()> {
    write_u64(w, data.len() as u64)?;
    let mut buf = Vec::with_capacity(data.len().min(4096) * 4);
    for chunk in data.chunks(4096) {
        buf.clear();
        for &v in chunk {
            buf.extend_from_slice(&v.to_le_bytes());
        }
        w.write_all(&buf)?;
    }
    Ok(())
}

fn read_f32_vec_exact(r: &mut impl Read, expected_len: usize) -> io::Result<Vec<f32>> {
    let len = read_u64_usize(r)?;
    if len != expected_len {
        return Err(io::Error::new(
            io::ErrorKind::InvalidData,
            format!(".snnp f32 vector len {len} != expected {expected_len}"),
        ));
    }
    let mut out = Vec::with_capacity(len);
    let mut buf = vec![0u8; len.min(4096) * 4];
    let mut remaining = len;
    while remaining > 0 {
        let take = remaining.min(4096);
        let slice = &mut buf[..take * 4];
        r.read_exact(slice)?;
        for &bytes in slice.as_chunks::<4>().0 {
            out.push(f32::from_le_bytes(bytes));
        }
        remaining -= take;
    }
    Ok(out)
}

fn write_u32_vec(w: &mut impl Write, data: &[u32]) -> io::Result<()> {
    write_u64(w, data.len() as u64)?;
    let mut buf = Vec::with_capacity(data.len().min(4096) * 4);
    for chunk in data.chunks(4096) {
        buf.clear();
        for &v in chunk {
            buf.extend_from_slice(&v.to_le_bytes());
        }
        w.write_all(&buf)?;
    }
    Ok(())
}

fn read_u32_vec_exact(r: &mut impl Read, expected_len: usize) -> io::Result<Vec<u32>> {
    let len = read_u64_usize(r)?;
    if len != expected_len {
        return Err(io::Error::new(
            io::ErrorKind::InvalidData,
            format!(".snnp u32 vector len {len} != expected {expected_len}"),
        ));
    }
    let mut out = Vec::with_capacity(len);
    let mut buf = vec![0u8; len.min(4096) * 4];
    let mut remaining = len;
    while remaining > 0 {
        let take = remaining.min(4096);
        let slice = &mut buf[..take * 4];
        r.read_exact(slice)?;
        for &bytes in slice.as_chunks::<4>().0 {
            out.push(u32::from_le_bytes(bytes));
        }
        remaining -= take;
    }
    Ok(out)
}

fn write_layer_norm(w: &mut impl Write, ln: &CpuLayerNorm) -> io::Result<()> {
    write_f32_vec(w, &ln.gamma)?;
    match &ln.beta {
        Some(beta) => {
            write_u8(w, 1)?;
            write_f32_vec(w, beta)?;
        }
        None => write_u8(w, 0)?,
    }
    write_f32(w, ln.eps)
}

fn read_layer_norm(r: &mut impl Read, expected_dim: usize) -> io::Result<CpuLayerNorm> {
    let gamma = read_f32_vec_exact(r, expected_dim)?;
    let has_beta = read_u8(r)?;
    let beta = match has_beta {
        0 => None,
        1 => Some(read_f32_vec_exact(r, expected_dim)?),
        other => {
            return Err(io::Error::new(
                io::ErrorKind::InvalidData,
                format!("invalid LayerNorm beta flag {other}"),
            ));
        }
    };
    let eps = read_f32(r)?;
    Ok(CpuLayerNorm { gamma, beta, eps })
}

fn write_cpu_linear(w: &mut impl Write, lin: &CpuLinear) -> io::Result<()> {
    write_u64(w, lin.d_in as u64)?;
    write_u64(w, lin.d_out as u64)?;
    write_f32_vec(w, &lin.weight)?;
    match &lin.bias {
        Some(bias) => {
            write_u8(w, 1)?;
            write_f32_vec(w, bias)?;
        }
        None => write_u8(w, 0)?,
    }
    Ok(())
}

fn read_cpu_linear(
    r: &mut impl Read,
    expected_d_in: usize,
    expected_d_out: usize,
) -> io::Result<CpuLinear> {
    let d_in = read_u64_usize(r)?;
    let d_out = read_u64_usize(r)?;
    if d_in != expected_d_in || d_out != expected_d_out {
        return Err(io::Error::new(
            io::ErrorKind::InvalidData,
            format!(
                ".snnp CpuLinear dims ({d_in}, {d_out}) != expected ({expected_d_in}, {expected_d_out})"
            ),
        ));
    }
    let weight = read_f32_vec_exact(r, d_in * d_out)?;
    let has_bias = read_u8(r)?;
    let bias = match has_bias {
        0 => None,
        1 => Some(read_f32_vec_exact(r, d_out)?),
        other => {
            return Err(io::Error::new(
                io::ErrorKind::InvalidData,
                format!("invalid CpuLinear bias flag {other}"),
            ));
        }
    };
    Ok(CpuLinear {
        d_in,
        d_out,
        weight,
        bias,
    })
}

fn write_bf16_linear(w: &mut impl Write, lin: &CpuLinear) -> io::Result<()> {
    write_u64(w, lin.d_in as u64)?;
    write_u64(w, lin.d_out as u64)?;
    write_u64(w, lin.weight.len() as u64)?;
    let mut buf = Vec::with_capacity(lin.weight.len().min(4096) * 2);
    for chunk in lin.weight.chunks(4096) {
        buf.clear();
        for &v in chunk {
            buf.extend_from_slice(&f32_to_bf16_bits(v).to_le_bytes());
        }
        w.write_all(&buf)?;
    }
    match &lin.bias {
        Some(bias) => {
            write_u8(w, 1)?;
            write_f32_vec(w, bias)?;
        }
        None => write_u8(w, 0)?,
    }
    Ok(())
}

fn read_bf16_linear(
    r: &mut impl Read,
    expected_d_in: usize,
    expected_d_out: usize,
) -> io::Result<CpuLinear> {
    let d_in = read_u64_usize(r)?;
    let d_out = read_u64_usize(r)?;
    if d_in != expected_d_in || d_out != expected_d_out {
        return Err(io::Error::new(
            io::ErrorKind::InvalidData,
            format!(
                ".snnp BF16 linear dims ({d_in}, {d_out}) != expected ({expected_d_in}, {expected_d_out})"
            ),
        ));
    }
    let expected_len = d_in * d_out;
    let len = read_u64_usize(r)?;
    if len != expected_len {
        return Err(io::Error::new(
            io::ErrorKind::InvalidData,
            format!(".snnp BF16 linear weight len {len} != expected {expected_len}"),
        ));
    }
    let mut weight = Vec::with_capacity(len);
    let mut buf = vec![0u8; len.min(4096) * 2];
    let mut remaining = len;
    while remaining > 0 {
        let take = remaining.min(4096);
        let slice = &mut buf[..take * 2];
        r.read_exact(slice)?;
        for &bytes in slice.as_chunks::<2>().0 {
            weight.push(bf16_bits_to_f32(u16::from_le_bytes(bytes)));
        }
        remaining -= take;
    }
    let has_bias = read_u8(r)?;
    let bias = match has_bias {
        0 => None,
        1 => Some(read_f32_vec_exact(r, d_out)?),
        other => {
            return Err(io::Error::new(
                io::ErrorKind::InvalidData,
                format!("invalid BF16 linear bias flag {other}"),
            ));
        }
    };
    Ok(CpuLinear {
        d_in,
        d_out,
        weight,
        bias,
    })
}

fn write_bitplane_payload(
    w: &mut impl Write,
    d_in: usize,
    d_out: usize,
    words_per_col: usize,
    gamma: f32,
    pos_masks: &[u32],
    neg_masks: &[u32],
) -> io::Result<()> {
    write_u64(w, d_in as u64)?;
    write_u64(w, d_out as u64)?;
    write_u64(w, words_per_col as u64)?;
    write_f32(w, gamma)?;
    write_u32_vec(w, pos_masks)?;
    write_u32_vec(w, neg_masks)
}

struct BitplanePayload {
    d_in: usize,
    d_out: usize,
    gamma: f32,
    pos_masks: Vec<u32>,
    neg_masks: Vec<u32>,
}

fn read_bitplane_payload(
    r: &mut impl Read,
    expected_d_in: usize,
    expected_d_out: usize,
) -> io::Result<BitplanePayload> {
    let d_in = read_u64_usize(r)?;
    let d_out = read_u64_usize(r)?;
    let words_per_col = read_u64_usize(r)?;
    let expected_wpc = expected_d_in.div_ceil(32);
    if d_in != expected_d_in || d_out != expected_d_out || words_per_col != expected_wpc {
        return Err(io::Error::new(
            io::ErrorKind::InvalidData,
            format!(
                ".snnp bitplane dims ({d_in}, {d_out}, wpc={words_per_col}) != expected ({expected_d_in}, {expected_d_out}, wpc={expected_wpc})"
            ),
        ));
    }
    let gamma = read_f32(r)?;
    let total_words = d_out * words_per_col;
    let pos_masks = read_u32_vec_exact(r, total_words)?;
    let neg_masks = read_u32_vec_exact(r, total_words)?;
    Ok(BitplanePayload {
        d_in,
        d_out,
        gamma,
        pos_masks,
        neg_masks,
    })
}

fn write_spike_proj(w: &mut impl Write, proj: &PackedSpikeProj) -> io::Result<()> {
    match proj {
        PackedSpikeProj::Dense(lin) => {
            write_u8(w, PROJ_TAG_DENSE)?;
            write_cpu_linear(w, lin)
        }
        PackedSpikeProj::Bit(bit) => {
            write_u8(w, PROJ_TAG_TERNARY)?;
            write_bitplane_payload(
                w,
                bit.d_in(),
                bit.d_out(),
                bit.words_per_col(),
                bit.gamma(),
                bit.pos_masks(),
                bit.neg_masks(),
            )
        }
    }
}

fn read_spike_proj(
    r: &mut impl Read,
    expected_d_in: usize,
    expected_d_out: usize,
) -> io::Result<PackedSpikeProj> {
    match read_u8(r)? {
        PROJ_TAG_DENSE => Ok(PackedSpikeProj::Dense(read_cpu_linear(
            r,
            expected_d_in,
            expected_d_out,
        )?)),
        PROJ_TAG_TERNARY => {
            let p = read_bitplane_payload(r, expected_d_in, expected_d_out)?;
            Ok(PackedSpikeProj::Bit(PackedBitLinear::from_raw_parts(
                p.d_in,
                p.d_out,
                p.gamma,
                p.pos_masks,
                p.neg_masks,
            )))
        }
        other => Err(io::Error::new(
            io::ErrorKind::InvalidData,
            format!("invalid PackedSpikeProj tag {other}"),
        )),
    }
}

fn write_cont_proj(w: &mut impl Write, proj: &PackedContProj) -> io::Result<()> {
    match proj {
        PackedContProj::Dense(lin) => {
            write_u8(w, PROJ_TAG_DENSE)?;
            write_cpu_linear(w, lin)
        }
        PackedContProj::Int8Bit(bit) => {
            write_u8(w, PROJ_TAG_TERNARY)?;
            write_bitplane_payload(
                w,
                bit.d_in(),
                bit.d_out(),
                bit.words_per_col(),
                bit.gamma(),
                bit.pos_masks(),
                bit.neg_masks(),
            )
        }
    }
}

fn read_cont_proj(
    r: &mut impl Read,
    expected_d_in: usize,
    expected_d_out: usize,
) -> io::Result<PackedContProj> {
    match read_u8(r)? {
        PROJ_TAG_DENSE => Ok(PackedContProj::Dense(read_cpu_linear(
            r,
            expected_d_in,
            expected_d_out,
        )?)),
        PROJ_TAG_TERNARY => {
            let p = read_bitplane_payload(r, expected_d_in, expected_d_out)?;
            Ok(PackedContProj::Int8Bit(
                PackedInt8BitLinear::from_raw_parts(
                    p.d_in,
                    p.d_out,
                    p.gamma,
                    p.pos_masks,
                    p.neg_masks,
                ),
            ))
        }
        other => Err(io::Error::new(
            io::ErrorKind::InvalidData,
            format!("invalid PackedContProj tag {other}"),
        )),
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use burn::store::{ModuleSnapshot, SafetensorsStore};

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

    /// Deterministic lightweight PRNG (SplitMix64) for reproducible tests with no extra deps.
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

        fn next_prob(&mut self) -> f32 {
            ((self.next_u64() >> 40) as f32) / ((1u32 << 24) as f32)
        }
    }

    fn deterministic_param_2d(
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

    fn set_deterministic_linear(
        lin: &mut Linear,
        rng: &mut SplitMix64,
        scale: f32,
        device: &Device,
    ) {
        let [d_in, d_out] = lin.weight.val().dims();
        lin.weight = deterministic_param_2d(rng, d_in, d_out, scale, device);
    }

    fn set_deterministic_cont_proj(
        dense: &mut Option<Linear>,
        bit: &mut Option<Int8BitLinear>,
        rng: &mut SplitMix64,
        scale: f32,
        device: &Device,
    ) {
        if let Some(lin) = dense {
            set_deterministic_linear(lin, rng, scale, device);
        }
        if let Some(b) = bit {
            let [d_in, d_out] = b.weight.val().dims();
            b.weight = deterministic_param_2d(rng, d_in, d_out, scale, device);
        }
    }

    fn set_deterministic_spike_proj(
        proj: &mut SpikeProj,
        rng: &mut SplitMix64,
        device: &Device,
    ) {
        let scale = 1.0f32 / (proj.d_in as f32).sqrt();
        if let Some(b) = &mut proj.bit {
            b.weight = deterministic_param_2d(rng, b.d_in, b.d_out, scale, device);
        }
        if let Some(lin) = &mut proj.dense {
            set_deterministic_linear(lin, rng, scale, device);
        }
    }

    fn populate_deterministic_time_mix(
        tm: &mut SpikingTimeMix,
        rng: &mut SplitMix64,
        device: &Device,
    ) {
        let base_scale = 1.0f32 / (tm.d_model as f32).sqrt();
        let v_scale = 1.5f32 / (tm.d_model as f32).sqrt();
        if let Some(w1) = &mut tm.decay_w1 {
            set_deterministic_linear(w1, rng, base_scale, device);
        }
        if let Some(w2) = &mut tm.decay_w2 {
            // Non-trivial deterministic scale in tests so dynamic decay varies meaningfully across tokens.
            set_deterministic_linear(w2, rng, 0.35, device);
        }
        set_deterministic_cont_proj(&mut tm.r_proj, &mut tm.r_proj_bit, rng, base_scale, device);
        set_deterministic_cont_proj(&mut tm.k_proj, &mut tm.k_proj_bit, rng, base_scale, device);
        set_deterministic_cont_proj(&mut tm.v_proj, &mut tm.v_proj_bit, rng, v_scale, device);
        set_deterministic_spike_proj(&mut tm.o_proj, rng, device);
    }

    fn populate_deterministic_channel_mix(
        cm: &mut SpikingChannelMix,
        rng: &mut SplitMix64,
        device: &Device,
    ) {
        let scale = 1.0f32 / (cm.d_model as f32).sqrt();
        set_deterministic_cont_proj(&mut cm.k_proj, &mut cm.k_proj_bit, rng, scale, device);
        set_deterministic_cont_proj(&mut cm.r_proj, &mut cm.r_proj_bit, rng, scale, device);
        set_deterministic_spike_proj(&mut cm.v_proj, rng, device);
    }

    /// Initializes a [`SpikingRwkv`] with fully deterministic CPU-generated weights so parallel
    /// test threads never race on Burn's global backend RNG state.
    fn deterministic_spiking_rwkv(
        cfg: &SpikingRwkvConfig,
        seed: u64,
        device: &Device,
    ) -> SpikingRwkv {
        device.seed(seed);
        let mut model = cfg.init(device);
        let mut rng = SplitMix64::new(seed);
        model.embed.weight =
            deterministic_param_2d(&mut rng, cfg.vocab_size, cfg.d_model, 0.5, device);
        for block in &mut model.blocks {
            if let Some(tm) = &mut block.time_mix {
                populate_deterministic_time_mix(tm, &mut rng, device);
            }
            if let Some(swa) = &mut block.swa_time_mix {
                let s = 1.0f32 / (swa.d_model as f32).sqrt();
                set_deterministic_linear(&mut swa.q_proj, &mut rng, s, device);
                set_deterministic_linear(&mut swa.k_proj, &mut rng, s, device);
                set_deterministic_linear(&mut swa.v_proj, &mut rng, s, device);
                set_deterministic_linear(&mut swa.o_proj, &mut rng, s, device);
            }
            if let Some(ttt) = &mut block.ttt_time_mix {
                let s = 1.0f32 / (ttt.d_model as f32).sqrt();
                set_deterministic_linear(&mut ttt.q_proj, &mut rng, s, device);
                set_deterministic_linear(&mut ttt.k_proj, &mut rng, s, device);
                set_deterministic_linear(&mut ttt.v_proj, &mut rng, s, device);
                set_deterministic_linear(&mut ttt.o_proj, &mut rng, s, device);
                set_deterministic_linear(&mut ttt.gate_proj, &mut rng, s, device);
            }
            populate_deterministic_channel_mix(&mut block.channel_mix, &mut rng, device);
        }
        if let Some(lm_head) = &mut model.lm_head {
            let lm_scale = 1.0f32 / (cfg.d_model as f32).sqrt();
            set_deterministic_linear(lm_head, &mut rng, lm_scale, device);
        }
        model
    }

    /// Computes `(min_margin, fire_rate)` across all LIF layers and tokens in `tokens`,
    /// where `min_margin = min |v_pre - k * v_th|` over `k in 1..=max_spike_level`.
    /// Used in tests to guarantee deterministic fixtures stay cleanly away from LIF threshold
    /// discontinuities under TF32/FP32 backend rounding.
    fn lif_threshold_margin_and_fire_rate(
        packed: &PackedSpikingRwkv,
        tokens: &[usize],
    ) -> (f32, f32) {
        let d_model = packed.config.d_model;
        let max_d_ffn = packed.config.max_d_ffn();
        let lif = &packed.config.lif;
        let mut state = packed.init_packed_state();
        let mut min_margin = f32::INFINITY;
        let mut active_spikes = 0usize;
        let mut total_neurons = 0usize;

        let mut check_v = |v_pre: f32| {
            for k in 1..=lif.max_spike_level {
                let dist = (v_pre - (k as f32) * lif.v_th).abs();
                if dist < min_margin {
                    min_margin = dist;
                }
            }
        };

        let mut time_spikes = vec![0.0f32; d_model];
        let mut chan_spikes = vec![0.0f32; max_d_ffn];

        for &token_id in tokens {
            let mut x = packed.embed_weight[token_id * d_model..(token_id + 1) * d_model].to_vec();
            for (block, layer_state) in packed.blocks.iter().zip(state.layers.iter_mut()) {
                let h1 = block.ln1.forward_vec(&x);
                match (&block.time_mix, &mut layer_state.time) {
                    (
                        PackedBlockTimeMix::Rwkv(tm),
                        PackedTimeMixState::Rwkv {
                            time_state,
                            time_lif_v,
                            time_prev_x,
                        },
                    ) => {
                        let xr = mix_vec_cpu(&h1, time_prev_x, &tm.time_mix_r);
                        let xk = mix_vec_cpu(&h1, time_prev_x, &tm.time_mix_k);
                        let xv = mix_vec_cpu(&h1, time_prev_x, &tm.time_mix_v);
                        let dyn_step = tm
                            .dynamic_decay
                            .as_ref()
                            .map(|dd| dd.step_decay_and_scale(&h1, time_prev_x));
                        time_prev_x.copy_from_slice(&h1);

                        let r_raw = tm.r_proj.forward_vec(&xr);
                        let k_raw = tm.k_proj.forward_vec(&xk);
                        let v = tm.v_proj.forward_vec(&xv);

                        let (decay_slice, scale_slice): (&[f32], &[f32]) = match &dyn_step {
                            Some((d, s)) => (d.as_slice(), s.as_slice()),
                            None => (tm.time_decay.as_slice(), tm.state_norm_scale.as_slice()),
                        };

                        for c in 0..d_model {
                            let next_s =
                                time_state[c] * decay_slice[c] + sigmoid_f32(k_raw[c]) * v[c];
                            time_state[c] = next_s;
                            let lif_in = next_s * scale_slice[c];
                            let v_pre = time_lif_v[c] * lif.beta + lif_in;
                            check_v(v_pre);
                            let (s, next_v) = lif_step_scalar(lif_in, time_lif_v[c], lif);
                            time_lif_v[c] = next_v;
                            time_spikes[c] = s;
                            if s > 0.0 {
                                active_spikes += 1;
                            }
                        }
                        total_neurons += d_model;

                        let o_out = tm.o_proj.forward_spikes(
                            &time_spikes,
                            lif.max_spike_level,
                            lif.bipolar,
                        );
                        for c in 0..d_model {
                            x[c] += sigmoid_f32(r_raw[c]) * o_out[c];
                        }
                    }
                    (
                        PackedBlockTimeMix::Swa(swa),
                        PackedTimeMixState::Swa {
                            k_cache,
                            v_cache,
                            pos,
                            len,
                        },
                    ) => {
                        let o_out = swa.forward_step_vec(&h1, k_cache, v_cache, pos, len);
                        for c in 0..d_model {
                            x[c] += o_out[c];
                        }
                    }
                    (PackedBlockTimeMix::Ttt(ttt), PackedTimeMixState::Ttt { fast_w }) => {
                        let o_out = ttt.forward_step_vec(&h1, fast_w);
                        for c in 0..d_model {
                            x[c] += o_out[c];
                        }
                    }
                    _ => unreachable!(),
                }

                let h2 = block.ln2.forward_vec(&x);
                let ch_xk = mix_vec_cpu(
                    &h2,
                    &layer_state.channel_prev_x,
                    &block.channel_mix.time_mix_k,
                );
                let ch_xr = mix_vec_cpu(
                    &h2,
                    &layer_state.channel_prev_x,
                    &block.channel_mix.time_mix_r,
                );
                layer_state.channel_prev_x.copy_from_slice(&h2);

                let k_ffn = block.channel_mix.k_proj.forward_vec(&ch_xk);
                let d_ffn = k_ffn.len();
                for c in 0..d_ffn {
                    let v_pre = layer_state.channel_lif_v[c] * lif.beta + k_ffn[c];
                    check_v(v_pre);
                    let (s, next_v) = lif_step_scalar(k_ffn[c], layer_state.channel_lif_v[c], lif);
                    layer_state.channel_lif_v[c] = next_v;
                    chan_spikes[c] = s;
                    if s > 0.0 {
                        active_spikes += 1;
                    }
                }
                total_neurons += d_ffn;

                let kv = block.channel_mix.v_proj.forward_spikes(
                    &chan_spikes[..d_ffn],
                    lif.max_spike_level,
                    lif.bipolar,
                );
                let r_ch = block.channel_mix.r_proj.forward_vec(&ch_xr);
                for c in 0..d_model {
                    x[c] += sigmoid_f32(r_ch[c]) * kv[c];
                }
            }
        }

        let fire_rate = if total_neurons > 0 {
            (active_spikes as f32) / (total_neurons as f32)
        } else {
            0.0
        };
        (min_margin, fire_rate)
    }

    /// Selects a deterministic `SpikingRwkv` starting from `base_seed` whose LIF membrane
    /// potentials across `tokens` stay at least `min_margin` away from every threshold `k * v_th`
    /// while exercising non-trivial spike firing (`fire_rate > 0`).
    fn deterministic_spiking_rwkv_away_from_threshold(
        cfg: &SpikingRwkvConfig,
        tokens: &[usize],
        base_seed: u64,
        min_margin: f32,
        device: &Device,
    ) -> SpikingRwkv {
        for offset in 0..256u64 {
            let model = deterministic_spiking_rwkv(cfg, base_seed.wrapping_add(offset), device);
            let packed = model.into_packed_inference();
            let (margin, fire_rate) = lif_threshold_margin_and_fire_rate(&packed, tokens);
            if margin >= min_margin && fire_rate > 0.0 {
                return model;
            }
        }
        panic!(
            "failed to find deterministic SpikingRwkv with LIF margin >= {min_margin} from seed {base_seed:#x}"
        );
    }

    #[test]
    fn bit_linear_vs_packed_bit_linear_parity_across_dimensions() {
        let device = test_device();
        let mut rng = SplitMix64::new(0xB17_1E42_2026);

        // Include non-multiples of 32 (1, 17, 37, 100) and multiples (32, 64, 256, 1024).
        let shapes = [
            (1, 5),
            (17, 13),
            (32, 16),
            (37, 29),
            (64, 64),
            (100, 48),
            (256, 128),
            (1024, 256),
        ];

        for &(d_in, d_out) in &shapes {
            let weights: Vec<f32> = (0..d_in * d_out).map(|_| rng.next_f32_signed() * 0.5).collect();
            let w_tensor = Tensor::<2>::from_data(TensorData::new(weights, [d_in, d_out]), &device);
            let bit_linear = BitLinear::from_weight(w_tensor);
            let packed = PackedBitLinear::from_bit_linear(&bit_linear);

            // Check exact weight_zero_ratio agreement between dense and packed
            let (_w_ste, dense_w_zero) = bit_linear.quantized_weight_ste();
            let packed_w_zero = packed.weight_zero_ratio();
            assert!(
                (dense_w_zero - packed_w_zero).abs() < 1e-6,
                "w_zero mismatch for ({d_in}, {d_out}): dense={dense_w_zero}, packed={packed_w_zero}"
            );

            // Test multiple sparsity levels including all-zeros (triggers zero-word skip) and sparse (~15%)
            for &fire_prob in &[0.0f32, 0.15, 0.5, 1.0] {
                let spikes: Vec<f32> = (0..d_in)
                    .map(|_| if rng.next_prob() < fire_prob { 1.0 } else { 0.0 })
                    .collect();

                let x_tensor = Tensor::<2>::from_data(TensorData::new(spikes.clone(), [1, d_in]), &device);
                let dense_out = bit_linear
                    .forward_2d(x_tensor)
                    .into_data()
                    .try_to_vec::<f32>()
                    .expect("dense_out must convert to Vec<f32>");

                let spike_words = PackedBitLinear::pack_spikes(&spikes);
                let packed_out = packed.forward_packed(&spike_words);

                assert_eq!(dense_out.len(), d_out);
                assert_eq!(packed_out.len(), d_out);

                let max_err = dense_out
                    .iter()
                    .zip(packed_out.iter())
                    .map(|(a, b)| (a - b).abs())
                    .fold(0.0f32, f32::max);

                assert!(
                    max_err < 1e-5,
                    "BitLinear vs PackedBitLinear max error {max_err} >= 1e-5 for ({d_in}, {d_out}), p={fire_prob}"
                );
            }
        }
    }

    #[test]
    fn packed_bit_linear_isn_mode_parity() {
        let device = test_device();
        let mut rng = SplitMix64::new(0x154_501E);
        let (d_in, d_out) = (73, 41);
        let max_level = 5u32;

        let weights: Vec<f32> = (0..d_in * d_out).map(|_| rng.next_f32_signed()).collect();
        let bit_linear = BitLinear::from_weight(Tensor::<2>::from_data(
            TensorData::new(weights, [d_in, d_out]),
            &device,
        ));
        let packed = PackedBitLinear::from_bit_linear(&bit_linear);

        let spikes: Vec<f32> = (0..d_in)
            .map(|_| (rng.next_u64() % ((max_level + 1) as u64)) as f32)
            .collect();
        let x = Tensor::<2>::from_data(TensorData::new(spikes.clone(), [1, d_in]), &device);
        let dense_out = bit_linear
            .forward_2d(x)
            .into_data()
            .try_to_vec::<f32>()
            .unwrap();
        let packed_out = packed.forward_spikes(&spikes, max_level);

        let max_err = dense_out
            .iter()
            .zip(packed_out.iter())
            .map(|(a, b)| (a - b).abs())
            .fold(0.0f32, f32::max);
        assert!(
            max_err < 1e-5,
            "ISN BitLinear vs PackedBitLinear max error {max_err} >= 1e-5"
        );
    }

    #[test]
    fn bit_linear_autodiff_ste_gradient_flow() {
        let device = test_device().autodiff();
        let mut rng = SplitMix64::new(0x57E_62AD);
        let (d_in, d_out) = (16, 8);

        let w_data: Vec<f32> = (0..d_in * d_out).map(|_| rng.next_f32_signed() * 0.4).collect();
        let w_init = Tensor::<2>::from_data(TensorData::new(w_data, [d_in, d_out]), &device)
            .require_grad();
        let layer = BitLinear::from_weight(w_init);

        let x_data: Vec<f32> = (0..2 * 3 * d_in)
            .map(|_| if rng.next_prob() < 0.35 { 1.0 } else { 0.0 })
            .collect();
        let x = Tensor::<3>::from_data(TensorData::new(x_data, [2, 3, d_in]), &device);

        let (y, zero_ratio) = layer.forward_3d(x.clone());
        assert_eq!(y.dims(), [2, 3, d_out]);
        assert!((0.0..=1.0).contains(&zero_ratio));

        // Exact analytical STE check: for L = sum(y), dL/dW[i, j] = sum_{b,t} x[b, t, i]
        let loss = y.sum();
        let grads = loss.backward();
        let w_grad = layer
            .weight
            .grad(&grads)
            .expect("STE gradient on BitLinear latent weight must exist");
        let grad_vals = w_grad
            .into_data()
            .try_to_vec::<f32>()
            .expect("grad must convert to Vec<f32>");

        let x_sum: Vec<f32> = x
            .sum_dim(0)
            .sum_dim(1)
            .reshape([d_in])
            .into_data()
            .try_to_vec::<f32>()
            .unwrap();
        #[cfg(feature = "cuda")]
        let ste_grad_tol = 2e-3f32;
        #[cfg(not(feature = "cuda"))]
        let ste_grad_tol = 1e-4f32;

        assert_eq!(grad_vals.len(), d_in * d_out);
        for i in 0..d_in {
            for j in 0..d_out {
                let g = grad_vals[i * d_out + j];
                assert!(g.is_finite(), "STE gradient must be finite");
                assert!(
                    (g - x_sum[i]).abs() < ste_grad_tol,
                    "STE gradient mismatch at ({i},{j}): got {g}, expected {} (tol={ste_grad_tol})",
                    x_sum[i]
                );
            }
        }
        assert!(
            grad_vals.iter().any(|g| g.abs() > 1e-6),
            "STE gradients must be non-zero: {grad_vals:?}"
        );
    }

    #[test]
    fn spiking_time_mix_multiscale_decay_init_and_seq_vs_step_equivalence() {
        let device = test_device();

        // 1. Safe d_model == 1 handling
        let tm1 = SpikingTimeMix::new(1, LifConfig::default(), true, &device);
        let d1 = tm1.time_decay().into_data().try_to_vec::<f32>().unwrap();
        assert_eq!(d1.len(), 1);
        assert!((d1[0] - 0.501208).abs() < 1e-3, "d_model=1 decay={}", d1[0]);

        // 2. Multiscale decay bounds across d_model = 64
        let d_model = 64;
        let mut tm_rng = SplitMix64::new(0x71E_DEC4);
        let mut tm = SpikingTimeMix::new(d_model, LifConfig::default(), true, &device);
        populate_deterministic_time_mix(&mut tm, &mut tm_rng, &device);
        let decays = tm.time_decay().into_data().try_to_vec::<f32>().unwrap();
        assert_eq!(decays.len(), d_model);
        assert!(
            (decays[0] - 0.50).abs() < 0.01,
            "c=0 decay should be ~0.50, got {}",
            decays[0]
        );
        assert!(
            (decays[d_model - 1] - 0.996).abs() < 0.002,
            "c=d_model-1 decay should be ~0.996, got {}",
            decays[d_model - 1]
        );
        for w in decays.windows(2) {
            assert!(w[1] > w[0], "multiscale decay must be strictly increasing");
        }

        // 3. Sequence forward vs iterated forward_step equivalence
        let batch = 2usize;
        let seq_len = 8usize;
        let mut rng = SplitMix64::new(0x71E_57E9);
        let x_data: Vec<f32> = (0..batch * seq_len * d_model)
            .map(|_| rng.next_f32_signed() * 1.5)
            .collect();
        let x = Tensor::<3>::from_data(TensorData::new(x_data, [batch, seq_len, d_model]), &device);

        let seq_out = tm.forward(x.clone());
        let mut state = Tensor::<2>::zeros([batch, d_model], &device);
        let mut lif_v = Tensor::<2>::zeros([batch, d_model], &device);
        let mut prev_x = Tensor::<2>::zeros([batch, d_model], &device);
        let mut step_outs = Vec::with_capacity(seq_len);

        for t in 0..seq_len {
            let x_t = x
                .clone()
                .slice([0..batch, t..t + 1, 0..d_model])
                .squeeze_dim::<2>(1);
            let step = tm.forward_step(x_t, state, lif_v, prev_x);
            state = step.next_state;
            lif_v = step.next_lif_v;
            prev_x = step.next_prev_x;
            step_outs.push(step.out);
        }
        let stepped = Tensor::stack::<3>(step_outs, 1);

        let a = seq_out.out.into_data().try_to_vec::<f32>().unwrap();
        let b = stepped.into_data().try_to_vec::<f32>().unwrap();
        let max_err = a
            .iter()
            .zip(b.iter())
            .map(|(u, v)| (u - v).abs())
            .fold(0.0f32, f32::max);
        #[cfg(feature = "cuda")]
        let seq_step_tol = 2e-3f32;
        #[cfg(not(feature = "cuda"))]
        let seq_step_tol = 1e-4f32;
        assert!(
            max_err < seq_step_tol,
            "SpikingTimeMix forward vs forward_step max_err = {max_err} >= {seq_step_tol}"
        );
    }

    #[test]
    fn spiking_rwkv_forward_vs_step_and_packed_rollout_equivalence() {
        let device = test_device();

        let configs = [
            SpikingRwkvConfig::new(64, 37, 2) // non-multiple-of-32 d_model, both BitLinear
                .with_ffn_mult(4)
                .with_bitlinear_v_proj(true)
                .with_bitlinear_o_proj(true),
            SpikingRwkvConfig::new(64, 32, 2) // v_proj BitLinear only, o_proj dense Linear
                .with_ffn_mult(4)
                .with_bitlinear_v_proj(true)
                .with_bitlinear_o_proj(false),
        ];

        for (cfg_idx, cfg) in configs.iter().enumerate() {
            let tokens_vec: Vec<i64> = vec![3, 17, 42, 5, 61, 12, 28, 9];
            let tokens_usize: Vec<usize> = tokens_vec.iter().map(|&t| t as usize).collect();
            let seq_len = tokens_vec.len();
            // Deterministic CPU-generated weights (immune to parallel Burn RNG seeding) with a
            // verified LIF membrane margin away from v_th so TF32/FP32 rounding never flips spikes.
            let model = deterministic_spiking_rwkv_away_from_threshold(
                cfg,
                &tokens_usize,
                0x501E_0001u64.wrapping_add((cfg_idx as u64) * 1024),
                5e-3,
                &device,
            );

            // 1. Sequence forward
            let tokens_2d = Tensor::<2, Int>::from_data(
                TensorData::new(tokens_vec.clone(), [1, seq_len]),
                &device,
            );
            let seq_out = model.forward(tokens_2d);
            assert_eq!(seq_out.logits.dims(), [1, seq_len, cfg.vocab_size]);
            assert!((0.0..=1.0).contains(&seq_out.avg_fire_rate));
            assert!((0.0..=1.0).contains(&seq_out.avg_w_zero));
            assert!(
                (seq_out.eff_ops - seq_out.avg_fire_rate * (1.0 - seq_out.avg_w_zero)).abs()
                    < 1e-6
            );
            let seq_logits = seq_out.logits.into_data().try_to_vec::<f32>().unwrap();

            // 2. Iterated SpikingRwkv::forward_step
            let mut state_dense = model.init_state(1, &device);
            let mut step_logits_all = Vec::with_capacity(seq_len * cfg.vocab_size);
            for &tok in &tokens_vec {
                let tok_1d = Tensor::<1, Int>::from_data(TensorData::new(vec![tok], [1]), &device);
                let step = model.forward_step(tok_1d, &mut state_dense);
                assert_eq!(step.logits.dims(), [1, cfg.vocab_size]);
                let vals = step.logits.into_data().try_to_vec::<f32>().unwrap();
                step_logits_all.extend_from_slice(&vals);
            }

            #[cfg(feature = "cuda")]
            let equivalence_tol = 2e-3f32;
            #[cfg(not(feature = "cuda"))]
            let equivalence_tol = 1e-4f32;

            let seq_vs_step_err = seq_logits
                .iter()
                .zip(step_logits_all.iter())
                .map(|(a, b)| (a - b).abs())
                .fold(0.0f32, f32::max);
            assert!(
                seq_vs_step_err < equivalence_tol,
                "SpikingRwkv forward vs forward_step max_err = {seq_vs_step_err} >= {equivalence_tol}"
            );

            // 3. Multi-step PackedSpikingRwkv rollout (both Burn RwkvState & PackedRwkvState APIs)
            let packed = model.into_packed_inference();
            assert!(
                (packed.avg_w_zero() - seq_out.avg_w_zero).abs() < 1e-5,
                "packed avg_w_zero {} != forward avg_w_zero {}",
                packed.avg_w_zero(),
                seq_out.avg_w_zero
            );
            assert!(packed.packed_weight_bytes() > 0);

            let mut state_packed_burn = model.init_state(1, &device);
            let mut state_packed_cpu = packed.init_packed_state();
            let mut packed_logits_all = Vec::with_capacity(seq_len * cfg.vocab_size);

            for &tok in &tokens_vec {
                let (logits_burn_state, fire_a) =
                    packed.forward_step(tok as usize, &mut state_packed_burn);
                let (logits_cpu_state, fire_b) =
                    packed.forward_step_packed(tok as usize, &mut state_packed_cpu);

                assert!((fire_a - fire_b).abs() < 1e-6);
                let api_err = logits_burn_state
                    .iter()
                    .zip(logits_cpu_state.iter())
                    .map(|(a, b)| (a - b).abs())
                    .fold(0.0f32, f32::max);
                assert!(api_err < 1e-6, "packed state APIs diverged by {api_err}");

                packed_logits_all.extend_from_slice(&logits_burn_state);
            }

            let dense_vs_packed_err = step_logits_all
                .iter()
                .zip(packed_logits_all.iter())
                .map(|(a, b)| (a - b).abs())
                .fold(0.0f32, f32::max);
            assert!(
                dense_vs_packed_err < equivalence_tol,
                "SpikingRwkv::forward_step vs PackedSpikingRwkv::forward_step max_err = {dense_vs_packed_err} >= {equivalence_tol}"
            );
        }
    }

    #[test]
    fn spiking_rwkv_autodiff_training_step_gradients() {
        let device = test_device().autodiff();
        device.seed(123);

        let cfg = SpikingRwkvConfig::new(32, 24, 2);
        let model = cfg.init(&device);
        let tokens = Tensor::<2, Int>::from_data(
            TensorData::new(
                vec![
                    1i64, 5, 12, 3, 20, 7, 15, 2, 9, 18, 4, 27, 11, 6, 22, 14,
                ],
                [2, 8],
            ),
            &device,
        );

        let out = model.forward(tokens);
        let loss = out.logits.powi_scalar(2).mean();
        let grads = loss.backward();

        // Verify gradients flow into time_decay_raw, BitLinear v_proj, and BitLinear o_proj
        let decay_grad = model.blocks[0]
            .time_mix
            .as_ref()
            .unwrap()
            .time_decay_raw
            .grad(&grads)
            .expect("time_decay_raw must receive gradient");
        let decay_vals = decay_grad.into_data().try_to_vec::<f32>().unwrap();
        assert!(decay_vals.iter().all(|g| g.is_finite()));
        assert!(decay_vals.iter().any(|g| g.abs() > 1e-8));

        let v_bit = model.blocks[0]
            .channel_mix
            .v_proj
            .bit
            .as_ref()
            .expect("v_proj must be BitLinear");
        let v_grad = v_bit
            .weight
            .grad(&grads)
            .expect("ChannelMix BitLinear v_proj weight must receive STE gradient");
        let v_vals = v_grad.into_data().try_to_vec::<f32>().unwrap();
        assert!(v_vals.iter().all(|g| g.is_finite()));
        let o_bit = model.blocks[0]
            .time_mix
            .as_ref()
            .unwrap()
            .o_proj
            .bit
            .as_ref()
            .expect("o_proj must be BitLinear");
        let o_grad = o_bit
            .weight
            .grad(&grads)
            .expect("TimeMix BitLinear o_proj weight must receive STE gradient");
        let o_vals = o_grad.into_data().try_to_vec::<f32>().unwrap();
        assert!(o_vals.iter().all(|g| g.is_finite()));
        assert!(o_vals.iter().any(|g| g.abs() > 1e-8));

        // Verify GradientsParams + AdamW step updates model cleanly
        let decay_before = model.blocks[0]
            .time_mix
            .as_ref()
            .unwrap()
            .time_decay_raw
            .val()
            .into_data()
            .try_to_vec::<f32>()
            .unwrap();
        let grads_params = burn::optim::GradientsParams::from_grads(grads, &model);
        let mut optim = burn::optim::AdamWConfig::new().init();
        let updated_model = optim.step(1e-2, model, grads_params);
        let decay_after = updated_model.blocks[0]
            .time_mix
            .as_ref()
            .unwrap()
            .time_decay_raw
            .val()
            .into_data()
            .try_to_vec::<f32>()
            .unwrap();
        assert!(
            decay_before
                .iter()
                .zip(decay_after.iter())
                .any(|(a, b)| (a - b).abs() > 1e-6),
            "AdamW step must update time_decay_raw"
        );
    }

    #[test]
    fn safetensors_store_save_and_reload_roundtrip() {
        let device = test_device();
        device.seed(777);

        let cfg = SpikingRwkvConfig::new(32, 16, 2)
            .with_bitlinear_v_proj(true)
            .with_bitlinear_o_proj(true);
        let model_a = cfg.init(&device);

        let tmp_dir = std::env::temp_dir().join(format!(
            "snn_model_st_test_{}",
            std::process::id()
        ));
        std::fs::create_dir_all(&tmp_dir).unwrap();
        let tmp_path = tmp_dir.join("latest.tmp.safetensors");
        let final_path = tmp_dir.join("latest.safetensors");
        let _ = std::fs::remove_file(&tmp_path);
        let _ = std::fs::remove_file(&final_path);

        // Atomic save per Section 5.4
        let mut save_store = SafetensorsStore::from_file(&tmp_path);
        model_a
            .save_into(&mut save_store)
            .expect("SafetensorsStore save must succeed");
        std::fs::rename(&tmp_path, &final_path).expect("atomic rename must succeed");

        // Reload into a freshly initialized model with different seed
        device.seed(999);
        let mut model_b = cfg.init(&device);
        let mut load_store = SafetensorsStore::from_file(&final_path);
        model_b
            .load_from(&mut load_store)
            .expect("SafetensorsStore load must succeed");

        let tokens = Tensor::<2, Int>::from_data(
            TensorData::new(vec![2i64, 9, 14, 27, 4], [1, 5]),
            &device,
        );
        let out_a = model_a
            .forward(tokens.clone())
            .logits
            .into_data()
            .try_to_vec::<f32>()
            .unwrap();
        let out_b = model_b
            .forward(tokens)
            .logits
            .into_data()
            .try_to_vec::<f32>()
            .unwrap();

        let max_err = out_a
            .iter()
            .zip(out_b.iter())
            .map(|(a, b)| (a - b).abs())
            .fold(0.0f32, f32::max);
        assert!(
            max_err < 1e-6,
            "SafetensorsStore reload logits mismatch: {max_err}"
        );

        let _ = std::fs::remove_file(&final_path);
        let _ = std::fs::remove_dir(&tmp_dir);
    }

    #[test]
    fn safetensors_store_backward_compat_keys_and_bitlinear_all_roundtrip() {
        let device = test_device();
        device.seed(888);

        let tmp_dir = std::env::temp_dir().join(format!(
            "snn_model_st_compat_test_{}",
            std::process::id()
        ));
        std::fs::create_dir_all(&tmp_dir).unwrap();

        // 1. Verify legacy checkpoint keys (`blocks.0.time_mix.r_proj.weight`, etc.) when use_bitlinear_all == false
        let cfg_legacy = SpikingRwkvConfig::new(32, 16, 1).with_bitlinear_all(false);
        let model_legacy = cfg_legacy.init(&device);
        let legacy_path = tmp_dir.join("legacy.safetensors");
        let _ = std::fs::remove_file(&legacy_path);
        let mut save_store = SafetensorsStore::from_file(&legacy_path);
        model_legacy
            .save_into(&mut save_store)
            .expect("legacy save must succeed");
        let raw_bytes = std::fs::read(&legacy_path).unwrap();
        let header_len = u64::from_le_bytes(raw_bytes[..8].try_into().unwrap()) as usize;
        let header_str = std::str::from_utf8(&raw_bytes[8..8 + header_len]).unwrap();
        for expected_key in [
            "embed.weight",
            "lm_head.weight",
            "blocks.0.time_mix.r_proj.weight",
            "blocks.0.time_mix.k_proj.weight",
            "blocks.0.time_mix.v_proj.weight",
            "blocks.0.time_mix.o_proj.bit.weight",
            "blocks.0.channel_mix.k_proj.weight",
            "blocks.0.channel_mix.r_proj.weight",
            "blocks.0.channel_mix.v_proj.bit.weight",
        ] {
            assert!(
                header_str.contains(expected_key),
                "missing backward-compatible safetensors key '{expected_key}' in header"
            );
        }
        // Dynamic decay v2 keys must NOT appear when use_dynamic_decay == false
        for forbidden_key in [
            "blocks.0.time_mix.time_mix_w",
            "blocks.0.time_mix.decay_w1",
            "blocks.0.time_mix.decay_w2",
        ] {
            assert!(
                !header_str.contains(forbidden_key),
                "v1 checkpoint must not contain v2 key '{forbidden_key}'"
            );
        }
        let _ = std::fs::remove_file(&legacy_path);

        // 2. Verify full-block Int8BitLinear (use_bitlinear_all == true) Safetensors roundtrip
        let cfg_all = SpikingRwkvConfig::new(32, 24, 2).with_bitlinear_all(true);
        let model_a = cfg_all.init(&device);
        let all_path = tmp_dir.join("bitlinear_all.safetensors");
        let _ = std::fs::remove_file(&all_path);
        let mut save_all = SafetensorsStore::from_file(&all_path);
        model_a
            .save_into(&mut save_all)
            .expect("bitlinear_all save must succeed");

        device.seed(999);
        let mut model_b = cfg_all.init(&device);
        let mut load_all = SafetensorsStore::from_file(&all_path);
        model_b
            .load_from(&mut load_all)
            .expect("bitlinear_all load must succeed");

        let tokens = Tensor::<2, Int>::from_data(
            TensorData::new(vec![1i64, 7, 15, 22, 3], [1, 5]),
            &device,
        );
        let out_a = model_a
            .forward(tokens.clone())
            .logits
            .into_data()
            .try_to_vec::<f32>()
            .unwrap();
        let out_b = model_b
            .forward(tokens)
            .logits
            .into_data()
            .try_to_vec::<f32>()
            .unwrap();
        let max_err = out_a
            .iter()
            .zip(out_b.iter())
            .map(|(a, b)| (a - b).abs())
            .fold(0.0f32, f32::max);
        assert!(
            max_err < 1e-6,
            "bitlinear_all SafetensorsStore reload logits mismatch: {max_err}"
        );

        let _ = std::fs::remove_file(&all_path);
        let _ = std::fs::remove_dir(&tmp_dir);
    }

    #[test]
    fn int8_bit_linear_vs_packed_int8_parity_across_dimensions() {
        let device = test_device();
        let mut rng = SplitMix64::new(0x0187_8B17_2026);

        // Non-multiples of 32 and multiples of 32
        let shapes: [(usize, usize); 8] = [
            (1, 5),
            (17, 13),
            (32, 16),
            (37, 29),
            (64, 64),
            (100, 48),
            (256, 128),
            (512, 256),
        ];

        for &(d_in, d_out) in &shapes {
            let weights: Vec<f32> = (0..d_in * d_out)
                .map(|_| rng.next_f32_signed() * 0.5)
                .collect();
            let w_tensor =
                Tensor::<2>::from_data(TensorData::new(weights, [d_in, d_out]), &device);
            let layer = Int8BitLinear::from_weight(w_tensor);
            let packed = PackedInt8BitLinear::from_int8_bit_linear(&layer);

            // Exact 2-bit/weight bitplane storage check & weight_zero_ratio parity
            assert_eq!(
                packed.packed_bytes(),
                2 * d_out * d_in.div_ceil(32) * std::mem::size_of::<u32>()
            );
            let (_w_ste, dense_w_zero) = layer.quantized_weight_ste();
            assert!(
                (dense_w_zero - packed.weight_zero_ratio()).abs() < 1e-6,
                "Int8BitLinear w_zero mismatch for ({d_in}, {d_out})"
            );

            // Test continuous random vectors, scaled vectors, and all-zeros
            let test_inputs: Vec<Vec<f32>> = vec![
                vec![0.0f32; d_in],
                (0..d_in).map(|_| rng.next_f32_signed() * 2.5).collect(),
                (0..d_in).map(|_| rng.next_f32_signed() * 1e-3).collect(),
                (0..d_in)
                    .map(|i| if i % 7 == 0 { 0.0 } else { rng.next_f32_signed() * 10.0 })
                    .collect(),
            ];

            for x_vec in &test_inputs {
                let x_tensor =
                    Tensor::<2>::from_data(TensorData::new(x_vec.clone(), [1, d_in]), &device);
                let dense_out = layer
                    .forward_2d(x_tensor)
                    .into_data()
                    .try_to_vec::<f32>()
                    .expect("dense_out must convert to Vec<f32>");
                let packed_out = packed.forward_packed_int8(x_vec);

                assert_eq!(dense_out.len(), d_out);
                assert_eq!(packed_out.len(), d_out);

                let max_err = dense_out
                    .iter()
                    .zip(packed_out.iter())
                    .map(|(a, b)| (a - b).abs())
                    .fold(0.0f32, f32::max);
                assert!(
                    max_err < 1e-5,
                    "Int8BitLinear vs PackedInt8BitLinear max error {max_err} >= 1e-5 for ({d_in}, {d_out})"
                );
            }
        }
    }

    #[test]
    fn int8_bit_linear_autodiff_ste_gradient_flow() {
        let device = test_device().autodiff();
        let mut rng = SplitMix64::new(0x0187_857E);
        let (d_in, d_out) = (21, 11);

        let w_data: Vec<f32> = (0..d_in * d_out)
            .map(|_| rng.next_f32_signed() * 0.5)
            .collect();
        let w_init = Tensor::<2>::from_data(TensorData::new(w_data, [d_in, d_out]), &device)
            .require_grad();
        let layer = Int8BitLinear::from_weight(w_init);

        let x_data: Vec<f32> = (0..2 * 4 * d_in)
            .map(|_| rng.next_f32_signed() * 1.7)
            .collect();
        let x = Tensor::<3>::from_data(TensorData::new(x_data, [2, 4, d_in]), &device)
            .require_grad();

        let (y, zero_ratio) = layer.forward_3d(x.clone());
        assert_eq!(y.dims(), [2, 4, d_out]);
        assert!((0.0..=1.0).contains(&zero_ratio));

        // Analytical STE check for L = sum(y):
        // - dL/dW[i, j] = sum_{b,t} x_deq[b, t, i]
        // - dL/dx[b, t, i] = sum_j W_quant[i, j]
        let loss = y.sum();
        let grads = loss.backward();

        let w_grad = layer
            .weight
            .grad(&grads)
            .expect("STE gradient on Int8BitLinear weight must exist")
            .into_data()
            .try_to_vec::<f32>()
            .unwrap();
        let x_grad = x
            .grad(&grads)
            .expect("STE gradient on Int8BitLinear input x must exist")
            .into_data()
            .try_to_vec::<f32>()
            .unwrap();

        // Expected dL/dx from W_quant
        let (w_q, gamma) = layer.ternary_weights_and_gamma();
        let w_quant_row_sum: Vec<f32> = (w_q * gamma.unsqueeze_dim::<2>(0))
            .sum_dim(1)
            .reshape([d_in])
            .into_data()
            .try_to_vec::<f32>()
            .unwrap();

        // Expected dL/dW from x_deq
        let x_det = x.clone().detach();
        let alpha = x_det.clone().abs().max_dim(2).clamp_min(INT8_ACT_EPS);
        let x_deq = ((x_det * INT8_ACT_QMAX) / alpha.clone())
            .round()
            .clamp(-128.0, 127.0)
            * (alpha / INT8_ACT_QMAX);
        let x_deq_sum: Vec<f32> = x_deq
            .sum_dim(0)
            .sum_dim(1)
            .reshape([d_in])
            .into_data()
            .try_to_vec::<f32>()
            .unwrap();

        #[cfg(feature = "cuda")]
        let tol = 2e-3f32;
        #[cfg(not(feature = "cuda"))]
        let tol = 1e-4f32;

        for i in 0..d_in {
            for j in 0..d_out {
                let g = w_grad[i * d_out + j];
                assert!(g.is_finite());
                assert!(
                    (g - x_deq_sum[i]).abs() < tol,
                    "Int8BitLinear dL/dW mismatch at ({i},{j}): got {g}, expected {}",
                    x_deq_sum[i]
                );
            }
        }
        assert!(w_grad.iter().any(|g| g.abs() > 1e-5));

        for bt in 0..(2 * 4) {
            for i in 0..d_in {
                let g = x_grad[bt * d_in + i];
                assert!(g.is_finite());
                assert!(
                    (g - w_quant_row_sum[i]).abs() < tol,
                    "Int8BitLinear dL/dx mismatch at ({bt},{i}): got {g}, expected {}",
                    w_quant_row_sum[i]
                );
            }
        }
        assert!(x_grad.iter().any(|g| g.abs() > 1e-5));
    }

    #[test]
    fn spiking_rwkv_bitlinear_all_parity_training_and_config_compat() {
        // 1. Legacy JSON without `use_bitlinear_all` deserializes with `use_bitlinear_all == false`
        let legacy_json = r#"{
            "vocab_size": 256,
            "d_model": 64,
            "n_layers": 2,
            "ffn_mult": 4,
            "use_bitlinear_v_proj": true,
            "use_bitlinear_o_proj": true
        }"#;
        let parsed: SpikingRwkvConfig =
            serde_json::from_str(legacy_json).expect("legacy config.json must parse");
        assert!(!parsed.use_bitlinear_all);

        // 2. Forward vs forward_step vs PackedSpikingRwkv rollout parity with use_bitlinear_all = true
        let device = test_device();

        let cfg = SpikingRwkvConfig::new(64, 37, 2)
            .with_ffn_mult(4)
            .with_bitlinear_all(true);
        assert!(cfg.use_bitlinear_all);
        let tokens_vec: Vec<i64> = vec![4, 19, 51, 2, 33, 60, 11, 27];
        let tokens_usize: Vec<usize> = tokens_vec.iter().map(|&t| t as usize).collect();
        let seq_len = tokens_vec.len();
        let model = deterministic_spiking_rwkv_away_from_threshold(
            &cfg,
            &tokens_usize,
            0xB17A_1100,
            5e-3,
            &device,
        );

        // Ensure embed and lm_head remain high-precision while all block projections are ternary
        assert!(model.blocks[0].time_mix.as_ref().unwrap().r_proj.is_none());
        assert!(model.blocks[0].time_mix.as_ref().unwrap().r_proj_bit.is_some());
        assert!(model.blocks[0].channel_mix.k_proj.is_none());
        assert!(model.blocks[0].channel_mix.k_proj_bit.is_some());

        let tokens_2d = Tensor::<2, Int>::from_data(
            TensorData::new(tokens_vec.clone(), [1, seq_len]),
            &device,
        );
        let seq_out = model.forward(tokens_2d);
        let seq_logits = seq_out.logits.into_data().try_to_vec::<f32>().unwrap();

        let mut state = model.init_state(1, &device);
        let mut step_logits = Vec::with_capacity(seq_len * cfg.vocab_size);
        for &tok in &tokens_vec {
            let t = Tensor::<1, Int>::from_data(TensorData::new(vec![tok], [1]), &device);
            let step = model.forward_step(t, &mut state);
            step_logits.extend_from_slice(&step.logits.into_data().try_to_vec::<f32>().unwrap());
        }

        #[cfg(feature = "cuda")]
        let packed_tol = 2e-3f32;
        #[cfg(not(feature = "cuda"))]
        let packed_tol = 1e-4f32;

        let seq_vs_step = seq_logits
            .iter()
            .zip(step_logits.iter())
            .map(|(a, b)| (a - b).abs())
            .fold(0.0f32, f32::max);
        assert!(
            seq_vs_step < packed_tol,
            "use_bitlinear_all forward vs forward_step max_err = {seq_vs_step} >= {packed_tol}"
        );

        let packed = model.into_packed_inference();
        assert!(
            (packed.avg_w_zero() - seq_out.avg_w_zero).abs() < 1e-5,
            "use_bitlinear_all packed avg_w_zero {} != forward avg_w_zero {}",
            packed.avg_w_zero(),
            seq_out.avg_w_zero
        );

        let mut packed_state = packed.init_packed_state();
        let mut packed_logits = Vec::with_capacity(seq_len * cfg.vocab_size);
        for &tok in &tokens_vec {
            let (logits, _) = packed.forward_step_packed(tok as usize, &mut packed_state);
            packed_logits.extend_from_slice(&logits);
        }

        let step_vs_packed = step_logits
            .iter()
            .zip(packed_logits.iter())
            .map(|(a, b)| (a - b).abs())
            .fold(0.0f32, f32::max);
        assert!(
            step_vs_packed < packed_tol,
            "use_bitlinear_all forward_step vs PackedSpikingRwkv max_err = {step_vs_packed} >= {packed_tol}"
        );

        // 3. AdamW autodiff training step with use_bitlinear_all = true
        let ad_device = test_device().autodiff();
        ad_device.seed(27182);
        let ad_cfg = SpikingRwkvConfig::new(32, 24, 2).with_bitlinear_all(true);
        let ad_model = ad_cfg.init(&ad_device);
        let ad_tokens = Tensor::<2, Int>::from_data(
            TensorData::new(
                vec![
                    3i64, 10, 21, 7, 15, 29, 4, 18, 2, 12, 25, 8, 19, 31, 6, 14,
                ],
                [2, 8],
            ),
            &ad_device,
        );
        let out = ad_model.forward(ad_tokens);
        let loss = out.logits.powi_scalar(2).mean();
        let grads = loss.backward();

        let r_bit = ad_model.blocks[0]
            .time_mix
            .as_ref()
            .unwrap()
            .r_proj_bit
            .as_ref()
            .expect("r_proj_bit must exist");
        let r_grad = r_bit
            .weight
            .grad(&grads)
            .expect("Int8BitLinear r_proj_bit must receive STE gradient")
            .into_data()
            .try_to_vec::<f32>()
            .unwrap();
        assert!(r_grad.iter().all(|g| g.is_finite()));
        assert!(r_grad.iter().any(|g| g.abs() > 1e-8));

        let k_before = ad_model.blocks[0]
            .channel_mix
            .k_proj_bit
            .as_ref()
            .unwrap()
            .weight
            .val()
            .into_data()
            .try_to_vec::<f32>()
            .unwrap();
        let grads_params = burn::optim::GradientsParams::from_grads(grads, &ad_model);
        let mut optim = burn::optim::AdamWConfig::new().init();
        let updated = optim.step(1e-2, ad_model, grads_params);
        let k_after = updated.blocks[0]
            .channel_mix
            .k_proj_bit
            .as_ref()
            .unwrap()
            .weight
            .val()
            .into_data()
            .try_to_vec::<f32>()
            .unwrap();
        assert!(
            k_before
                .iter()
                .zip(k_after.iter())
                .any(|(a, b)| (a - b).abs() > 1e-6),
            "AdamW step must update Int8BitLinear weights"
        );
    }

    #[test]
    fn snnp_save_load_roundtrip_exact_zero_diff_and_memory_accounting() {
        let device = test_device();
        device.seed(2026);

        let configs = [
            SpikingRwkvConfig::new(48, 37, 2)
                .with_bitlinear_v_proj(true)
                .with_bitlinear_o_proj(true)
                .with_bitlinear_all(false),
            SpikingRwkvConfig::new(48, 37, 2)
                .with_bitlinear_v_proj(true)
                .with_bitlinear_o_proj(true)
                .with_bitlinear_all(true),
        ];

        let tmp_dir = std::env::temp_dir().join(format!(
            "snn_model_snnp_test_{}",
            std::process::id()
        ));
        std::fs::create_dir_all(&tmp_dir).unwrap();

        for (idx, cfg) in configs.iter().enumerate() {
            let model = cfg.init(&device);
            let packed = model.into_packed_inference();
            let snnp_path = tmp_dir.join(format!("model_{idx}.snnp"));

            packed
                .save_packed(&snnp_path)
                .expect("save_packed must succeed");

            // Ensure no stale .tmp file remains
            let mut tmp_os = snnp_path.as_os_str().to_os_string();
            tmp_os.push(".tmp");
            assert!(!PathBuf::from(tmp_os).exists());

            // Verify magic header bytes directly on disk
            let raw_bytes = std::fs::read(&snnp_path).unwrap();
            assert_eq!(&raw_bytes[..8], SNNP_MAGIC);

            let reloaded =
                PackedSpikingRwkv::load_packed(&snnp_path).expect("load_packed must succeed");
            assert_eq!(reloaded.config(), packed.config());

            // Exact 0.0 logit equality across multi-step rollout
            let mut state_a = packed.init_packed_state();
            let mut state_b = reloaded.init_packed_state();
            assert_eq!(state_a.memory_bytes(), state_b.memory_bytes());
            let expected_state_bytes =
                cfg.n_layers * (4 * cfg.d_model + cfg.d_ffn()) * std::mem::size_of::<f32>();
            assert_eq!(state_a.memory_bytes(), expected_state_bytes);

            for &tok in &[1usize, 17, 42, 0, 31, 9, 25] {
                let (logits_a, fire_a) = packed.forward_step_packed(tok, &mut state_a);
                let (logits_b, fire_b) = reloaded.forward_step_packed(tok, &mut state_b);
                assert_eq!(fire_a, fire_b);
                let max_diff = logits_a
                    .iter()
                    .zip(logits_b.iter())
                    .map(|(a, b)| (a - b).abs())
                    .fold(0.0f32, f32::max);
                assert_eq!(
                    max_diff, 0.0,
                    "save_packed/load_packed must produce exact 0.0 logit diff (got {max_diff})"
                );
                // State bytes remain strictly O(1) across steps
                assert_eq!(state_a.memory_bytes(), expected_state_bytes);
            }

            // Cross-verify live PackedMemoryReport vs analytical ScaleMemoryEstimate vs Burn num_params
            let report = reloaded.memory_report();
            let est = cfg.estimate_memory_budget(65_536);

            assert_eq!(report.total_params, model.num_params());
            assert_eq!(est.total_params, report.total_params as u64);
            assert_eq!(est.ternary_params, report.ternary_params as u64);
            assert_eq!(est.packed_ternary_bytes, report.packed_weight_bytes as u64);
            assert_eq!(est.dense_weight_bytes, report.dense_weight_bytes as u64);
            assert_eq!(est.total_packed_bytes, report.total_model_bytes as u64);
            assert_eq!(est.fp32_weight_bytes, report.fp32_equivalent_bytes as u64);
            assert_eq!(est.state_bytes_o1, report.state_bytes_o1 as u64);
            assert_eq!(report.state_bytes_o1, expected_state_bytes);
            assert!((est.compression_ratio - report.compression_ratio).abs() < 1e-12);
            assert!(report.compression_ratio > 1.0);

            if cfg.use_bitlinear_all {
                // Full-block ternary must compress substantially more than v_proj+o_proj only
                assert!(report.ternary_params > report.total_params * 7 / 10);
            }

            let _ = std::fs::remove_file(&snnp_path);
        }

        // Invalid magic header must fail cleanly with InvalidData
        let bad_path = tmp_dir.join("corrupt.snnp");
        std::fs::write(&bad_path, b"BADMAGIC12345678").unwrap();
        let err = PackedSpikingRwkv::load_packed(&bad_path).unwrap_err();
        assert_eq!(err.kind(), io::ErrorKind::InvalidData);
        let _ = std::fs::remove_file(&bad_path);
        let _ = std::fs::remove_dir(&tmp_dir);

        // 7B scale analytical check (no tensor allocation!)
        let cfg_7b = SpikingRwkvConfig::new(32_000, 4096, 32).with_bitlinear_all(true);
        let est_7b = cfg_7b.estimate_memory_budget(65_536);
        assert!(est_7b.total_params > 7_000_000_000);
        // Full-block 2-bit weights should be ~10x smaller than FP32 (~2.8 GB vs ~29 GB)
        assert!(est_7b.compression_ratio > 8.0);
        // O(1) state is 4 MiB vs 32 GiB FP16 KV-cache at 64k context (~8192x smaller)
        assert_eq!(est_7b.state_bytes_o1, 4 * 1024 * 1024);
        assert_eq!(est_7b.transformer_kv_cache_fp16_bytes, 32 * 1024 * 1024 * 1024);
        assert!((est_7b.kv_cache_savings_ratio_fp16 - 8192.0).abs() < 1e-6);
    }

    #[test]
    fn gpu_packed_spiking_rwkv_parity_phase15_phase3_and_isn() {
        let device = test_device();
        let tokens: [usize; 8] = [3, 19, 41, 7, 55, 12, 28, 4];

        let configs = [
            // Phase 1.5: BitLinear v_proj + o_proj, dense continuous projections, binary spikes
            SpikingRwkvConfig::new(64, 37, 2)
                .with_ffn_mult(4)
                .with_bitlinear_v_proj(true)
                .with_bitlinear_o_proj(true)
                .with_bitlinear_all(false),
            // Phase 3: Full-block BitNet (Int8BitLinear + BitLinear), binary spikes
            SpikingRwkvConfig::new(64, 37, 2)
                .with_ffn_mult(4)
                .with_bitlinear_v_proj(true)
                .with_bitlinear_o_proj(true)
                .with_bitlinear_all(true),
            // Phase 1.5 + ISN D=2: bit-sliced integer spikes
            SpikingRwkvConfig::new(64, 37, 2)
                .with_ffn_mult(4)
                .with_lif(LifConfig::default().with_max_spike_level(2))
                .with_bitlinear_v_proj(true)
                .with_bitlinear_o_proj(true)
                .with_bitlinear_all(false),
            // Phase 3 + ISN D=2: full-block Int8BitLinear + bit-sliced integer spikes
            SpikingRwkvConfig::new(64, 37, 2)
                .with_ffn_mult(4)
                .with_lif(LifConfig::default().with_max_spike_level(2))
                .with_bitlinear_v_proj(true)
                .with_bitlinear_o_proj(true)
                .with_bitlinear_all(true),
        ];

        for (idx, cfg) in configs.iter().enumerate() {
            let model = deterministic_spiking_rwkv_away_from_threshold(
                cfg,
                &tokens,
                0x6900_4B00u64.wrapping_add((idx as u64) * 1024),
                5e-3,
                &device,
            );
            let packed = model.into_packed_inference();
            let maybe_gpu = packed.into_gpu_packed();

            #[cfg(all(not(feature = "cuda"), not(feature = "vulkan"), not(feature = "metal")))]
            {
                assert!(
                    maybe_gpu.is_none(),
                    "into_gpu_packed must return None cleanly on CPU feature"
                );
            }

            #[cfg(any(feature = "cuda", feature = "vulkan", feature = "metal"))]
            {
                let gpu = maybe_gpu
                    .expect("into_gpu_packed must return Some(GpuPackedSpikingRwkv) on GPU build");
                assert_eq!(gpu.config(), packed.config());
                assert!(matches!(gpu.backend_name(), "cuda" | "vulkan" | "metal"));
                assert_eq!(gpu.memory_report(), packed.memory_report());
                assert_eq!(gpu.packed_weight_bytes(), packed.packed_weight_bytes());
                assert!((gpu.avg_w_zero() - packed.avg_w_zero()).abs() < 1e-6);

                let mut cpu_state = packed.init_packed_state();
                let mut gpu_state = gpu.init_packed_state();
                assert_eq!(cpu_state.memory_bytes(), gpu_state.memory_bytes());

                for &tok in &tokens {
                    let (cpu_logits, cpu_fire) = packed.forward_step_packed(tok, &mut cpu_state);
                    let (gpu_logits, gpu_fire) = gpu.forward_step_packed(tok, &mut gpu_state);
                    assert_eq!(cpu_state.memory_bytes(), gpu_state.memory_bytes());
                    assert!(
                        (cpu_fire - gpu_fire).abs() < 1e-6,
                        "cfg[{idx}] fire rate mismatch: cpu={cpu_fire} gpu={gpu_fire}"
                    );
                    let max_err = cpu_logits
                        .iter()
                        .zip(gpu_logits.iter())
                        .map(|(a, b)| (a - b).abs())
                        .fold(0.0f32, f32::max);
                    assert!(
                        max_err < 1e-4,
                        "cfg[{idx}] GpuPackedSpikingRwkv vs PackedSpikingRwkv max_err = {max_err} >= 1e-4"
                    );
                }
            }
        }
    }

    #[test]
    fn v2_dynamic_decay_and_weight_tying_parity_accounting_and_safetensors() {
        // 1. Legacy v1 config.json without v2 fields must deserialize with v1 defaults
        let legacy_v1_json = r#"{
            "vocab_size": 256,
            "d_model": 64,
            "n_layers": 2,
            "ffn_mult": 4,
            "use_bitlinear_v_proj": true,
            "use_bitlinear_o_proj": true,
            "use_bitlinear_all": true
        }"#;
        let parsed: SpikingRwkvConfig =
            serde_json::from_str(legacy_v1_json).expect("v1 config.json must deserialize");
        assert!(!parsed.use_dynamic_decay);
        assert_eq!(parsed.decay_lora_rank, 64);
        assert!(!parsed.tie_embeddings);

        // 2. Full v2 combo: dynamic decay + tied embeddings + full-block BitNet + ISN D=2
        let device = test_device();
        let tokens_i64: Vec<i64> = vec![5, 21, 47, 3, 58, 14, 33, 9];
        let tokens_usize: Vec<usize> = tokens_i64.iter().map(|&t| t as usize).collect();
        let seq_len = tokens_i64.len();

        let cfg = SpikingRwkvConfig::new(64, 37, 2)
            .with_ffn_mult(4)
            .with_lif(LifConfig::default().with_max_spike_level(2))
            .with_bitlinear_v_proj(true)
            .with_bitlinear_o_proj(true)
            .with_bitlinear_all(true)
            .with_dynamic_decay(true)
            .with_decay_lora_rank(16)
            .with_tie_embeddings(true);

        let model = deterministic_spiking_rwkv_away_from_threshold(
            &cfg,
            &tokens_usize,
            0x2026_0002,
            5e-3,
            &device,
        );
        assert!(model.lm_head.is_none());
        assert!(model.blocks[0].time_mix.as_ref().unwrap().time_mix_w.is_some());
        assert!(model.blocks[0].time_mix.as_ref().unwrap().decay_w1.is_some());
        assert!(model.blocks[0].time_mix.as_ref().unwrap().decay_w2.is_some());

        // Parameter accounting: compare against v1 baseline with identical dims
        let cfg_v1 = SpikingRwkvConfig::new(64, 37, 2)
            .with_ffn_mult(4)
            .with_lif(LifConfig::default().with_max_spike_level(2))
            .with_bitlinear_v_proj(true)
            .with_bitlinear_o_proj(true)
            .with_bitlinear_all(true);
        let est_v1 = cfg_v1.estimate_memory_budget(4096);
        let est_v2 = cfg.estimate_memory_budget(4096);
        let expected_lora_params =
            (cfg.n_layers * (2 * cfg.d_model * cfg.decay_lora_rank + cfg.d_model)) as u64;
        let expected_tied_savings = (cfg.vocab_size * cfg.d_model) as u64;
        assert_eq!(
            est_v2.total_params + expected_tied_savings,
            est_v1.total_params + expected_lora_params
        );
        assert_eq!(est_v2.total_params, model.num_params() as u64);

        // Sequence forward
        let tokens_2d = Tensor::<2, Int>::from_data(
            TensorData::new(tokens_i64.clone(), [1, seq_len]),
            &device,
        );
        let seq_out = model.forward(tokens_2d);
        assert_eq!(seq_out.logits.dims(), [1, seq_len, cfg.vocab_size]);
        let seq_logits = seq_out.logits.into_data().try_to_vec::<f32>().unwrap();
        assert!(seq_logits.iter().all(|v| v.is_finite()));

        // Iterated forward_step
        let mut state = model.init_state(1, &device);
        let mut step_logits = Vec::with_capacity(seq_len * cfg.vocab_size);
        for &tok in &tokens_i64 {
            let t = Tensor::<1, Int>::from_data(TensorData::new(vec![tok], [1]), &device);
            let step = model.forward_step(t, &mut state);
            step_logits.extend_from_slice(&step.logits.into_data().try_to_vec::<f32>().unwrap());
        }

        #[cfg(feature = "cuda")]
        let tol = 2e-3f32;
        #[cfg(not(feature = "cuda"))]
        let tol = 1e-4f32;

        let seq_vs_step = seq_logits
            .iter()
            .zip(step_logits.iter())
            .map(|(a, b)| (a - b).abs())
            .fold(0.0f32, f32::max);
        assert!(
            seq_vs_step < tol,
            "v2 forward vs forward_step max_err = {seq_vs_step} >= {tol}"
        );

        // PackedSpikingRwkv parity + memory report consistency
        let packed = model.into_packed_inference();
        let report = packed.memory_report();
        assert_eq!(report.total_params, model.num_params());
        assert_eq!(report.total_params as u64, est_v2.total_params);
        assert_eq!(report.ternary_params as u64, est_v2.ternary_params);
        assert_eq!(report.packed_weight_bytes as u64, est_v2.packed_ternary_bytes);
        assert_eq!(report.dense_weight_bytes as u64, est_v2.dense_weight_bytes);
        assert_eq!(report.total_model_bytes as u64, est_v2.total_packed_bytes);

        let mut packed_state = packed.init_packed_state();
        let mut packed_logits = Vec::with_capacity(seq_len * cfg.vocab_size);
        for &tok in &tokens_usize {
            let (logits, _) = packed.forward_step_packed(tok, &mut packed_state);
            packed_logits.extend_from_slice(&logits);
        }

        let step_vs_packed = step_logits
            .iter()
            .zip(packed_logits.iter())
            .map(|(a, b)| (a - b).abs())
            .fold(0.0f32, f32::max);
        assert!(
            step_vs_packed < tol,
            "v2 forward_step vs PackedSpikingRwkv max_err = {step_vs_packed} >= {tol}"
        );

        // GpuPackedSpikingRwkv parity on GPU builds
        let maybe_gpu = packed.into_gpu_packed();
        #[cfg(any(feature = "cuda", feature = "vulkan", feature = "metal"))]
        {
            let gpu = maybe_gpu.expect("into_gpu_packed must return Some on GPU build");
            assert_eq!(gpu.memory_report(), report);
            let mut gpu_state = gpu.init_packed_state();
            let mut gpu_logits = Vec::with_capacity(seq_len * cfg.vocab_size);
            for &tok in &tokens_usize {
                let (logits, _) = gpu.forward_step_packed(tok, &mut gpu_state);
                gpu_logits.extend_from_slice(&logits);
            }
            let cpu_vs_gpu = packed_logits
                .iter()
                .zip(gpu_logits.iter())
                .map(|(a, b)| (a - b).abs())
                .fold(0.0f32, f32::max);
            assert!(
                cpu_vs_gpu < tol,
                "v2 PackedSpikingRwkv vs GpuPackedSpikingRwkv max_err = {cpu_vs_gpu} >= {tol}"
            );
        }
        #[cfg(all(not(feature = "cuda"), not(feature = "vulkan"), not(feature = "metal")))]
        {
            assert!(maybe_gpu.is_none());
        }

        // Safetensors save/load roundtrip for v2 (verifying lm_head omitted and LoRA keys present)
        let tmp_dir = std::env::temp_dir().join(format!(
            "snn_model_v2_st_test_{}",
            std::process::id()
        ));
        std::fs::create_dir_all(&tmp_dir).unwrap();
        let st_path = tmp_dir.join("v2.safetensors");
        let _ = std::fs::remove_file(&st_path);
        let mut save_store = SafetensorsStore::from_file(&st_path);
        model
            .save_into(&mut save_store)
            .expect("v2 SafetensorsStore save must succeed");

        let raw_bytes = std::fs::read(&st_path).unwrap();
        let header_len = u64::from_le_bytes(raw_bytes[..8].try_into().unwrap()) as usize;
        let header_str = std::str::from_utf8(&raw_bytes[8..8 + header_len]).unwrap();
        assert!(
            !header_str.contains("lm_head.weight"),
            "tied-embedding v2 checkpoint must not save lm_head.weight"
        );
        for key in [
            "embed.weight",
            "blocks.0.time_mix.time_mix_w",
            "blocks.0.time_mix.decay_w1.weight",
            "blocks.0.time_mix.decay_w2.weight",
        ] {
            assert!(
                header_str.contains(key),
                "v2 checkpoint missing expected key '{key}'"
            );
        }

        device.seed(4242);
        let mut reloaded = cfg.init(&device);
        let mut load_store = SafetensorsStore::from_file(&st_path);
        reloaded
            .load_from(&mut load_store)
            .expect("v2 SafetensorsStore load must succeed");
        let tokens_reload = Tensor::<2, Int>::from_data(
            TensorData::new(tokens_i64, [1, seq_len]),
            &device,
        );
        let reloaded_logits = reloaded
            .forward(tokens_reload)
            .logits
            .into_data()
            .try_to_vec::<f32>()
            .unwrap();
        let st_err = seq_logits
            .iter()
            .zip(reloaded_logits.iter())
            .map(|(a, b)| (a - b).abs())
            .fold(0.0f32, f32::max);
        assert!(st_err < 1e-6, "v2 SafetensorsStore reload mismatch: {st_err}");

        let _ = std::fs::remove_file(&st_path);
        let _ = std::fs::remove_dir(&tmp_dir);
    }

    #[test]
    fn v2_dynamic_decay_and_weight_tying_autodiff_gradient_flow() {
        let device = test_device().autodiff();
        device.seed(202602);

        let cfg = SpikingRwkvConfig::new(48, 32, 2)
            .with_ffn_mult(4)
            .with_lif(LifConfig::default().with_max_spike_level(2))
            .with_bitlinear_all(true)
            .with_dynamic_decay(true)
            .with_decay_lora_rank(16)
            .with_tie_embeddings(true);
        let model = cfg.init(&device);
        assert!(model.lm_head.is_none());

        let tokens = Tensor::<2, Int>::from_data(
            TensorData::new(
                vec![
                    2i64, 11, 27, 4, 39, 15, 8, 42, 6, 19, 31, 1, 45, 22, 13, 36,
                ],
                [2, 8],
            ),
            &device,
        );
        let out = model.forward(tokens);
        assert_eq!(out.logits.dims(), [2, 8, 48]);
        let loss = out.logits.powi_scalar(2).mean();
        let grads = loss.backward();

        // Check gradients on decay_w1, decay_w2, time_mix_w, time_decay_raw, and tied embed.weight
        let check_non_zero_finite = |name: &str, vals: &[f32]| {
            assert!(!vals.is_empty(), "{name} gradient must be non-empty");
            assert!(
                vals.iter().all(|g| g.is_finite()),
                "{name} gradient contains non-finite value"
            );
            assert!(
                vals.iter().any(|g| g.abs() > 1e-8),
                "{name} gradient is all zeros"
            );
        };

        let tm0 = model.blocks[0].time_mix.as_ref().unwrap();
        let w1_grad = tm0
            .decay_w1
            .as_ref()
            .unwrap()
            .weight
            .grad(&grads)
            .expect("decay_w1 must receive gradient")
            .into_data()
            .try_to_vec::<f32>()
            .unwrap();
        check_non_zero_finite("decay_w1", &w1_grad);

        let w2_grad = tm0
            .decay_w2
            .as_ref()
            .unwrap()
            .weight
            .grad(&grads)
            .expect("decay_w2 must receive gradient")
            .into_data()
            .try_to_vec::<f32>()
            .unwrap();
        check_non_zero_finite("decay_w2", &w2_grad);

        let mix_w_grad = tm0
            .time_mix_w
            .as_ref()
            .unwrap()
            .grad(&grads)
            .expect("time_mix_w must receive gradient")
            .into_data()
            .try_to_vec::<f32>()
            .unwrap();
        check_non_zero_finite("time_mix_w", &mix_w_grad);

        let raw_grad = tm0
            .time_decay_raw
            .grad(&grads)
            .expect("time_decay_raw must receive gradient")
            .into_data()
            .try_to_vec::<f32>()
            .unwrap();
        check_non_zero_finite("time_decay_raw", &raw_grad);

        let embed_grad = model
            .embed
            .weight
            .grad(&grads)
            .expect("tied embed.weight must receive gradient")
            .into_data()
            .try_to_vec::<f32>()
            .unwrap();
        check_non_zero_finite("embed.weight (tied)", &embed_grad);

        // Verify AdamW step updates dynamic decay LoRA and tied embedding weights
        let w2_before = tm0
            .decay_w2
            .as_ref()
            .unwrap()
            .weight
            .val()
            .into_data()
            .try_to_vec::<f32>()
            .unwrap();
        let embed_before = model
            .embed
            .weight
            .val()
            .into_data()
            .try_to_vec::<f32>()
            .unwrap();
        let grads_params = burn::optim::GradientsParams::from_grads(grads, &model);
        let mut optim = burn::optim::AdamWConfig::new().init();
        let updated = optim.step(1e-2, model, grads_params);
        let w2_after = updated.blocks[0]
            .time_mix
            .as_ref()
            .unwrap()
            .decay_w2
            .as_ref()
            .unwrap()
            .weight
            .val()
            .into_data()
            .try_to_vec::<f32>()
            .unwrap();
        let embed_after = updated
            .embed
            .weight
            .val()
            .into_data()
            .try_to_vec::<f32>()
            .unwrap();
        assert!(
            w2_before
                .iter()
                .zip(w2_after.iter())
                .any(|(a, b)| (a - b).abs() > 1e-6),
            "AdamW must update decay_w2"
        );
        assert!(
            embed_before
                .iter()
                .zip(embed_after.iter())
                .any(|(a, b)| (a - b).abs() > 1e-6),
            "AdamW must update tied embed.weight"
        );
    }

    #[test]
    fn snnp_v2_save_load_tied_size_savings_and_v1_backward_compat() {
        let device = test_device();
        let tmp_dir = std::env::temp_dir().join(format!(
            "snn_model_snnp_v2_test_{}",
            std::process::id()
        ));
        std::fs::create_dir_all(&tmp_dir).unwrap();

        // 1. SNNP0002 roundtrip with dynamic decay + tied embeddings + bitlinear_all + ISN D=2
        let cfg_tied = SpikingRwkvConfig::new(256, 64, 2)
            .with_ffn_mult(4)
            .with_lif(LifConfig::default().with_max_spike_level(2))
            .with_bitlinear_all(true)
            .with_dynamic_decay(true)
            .with_decay_lora_rank(16)
            .with_tie_embeddings(true);
        let cfg_untied = cfg_tied.clone().with_tie_embeddings(false);

        let model_tied = deterministic_spiking_rwkv(&cfg_tied, 0x5449_4544, &device);
        let model_untied = deterministic_spiking_rwkv(&cfg_untied, 0x554E_5449, &device);
        let packed_tied = model_tied.into_packed_inference();
        let packed_untied = model_untied.into_packed_inference();

        let tied_path = tmp_dir.join("v2_tied.snnp");
        let untied_path = tmp_dir.join("v2_untied.snnp");
        packed_tied.save_packed(&tied_path).expect("save tied v2");
        packed_untied
            .save_packed(&untied_path)
            .expect("save untied v2");

        let tied_bytes = std::fs::read(&tied_path).unwrap();
        let untied_bytes = std::fs::read(&untied_path).unwrap();
        assert_eq!(&tied_bytes[..8], SNNP_MAGIC_V2);
        assert_eq!(&untied_bytes[..8], SNNP_MAGIC_V2);

        // Tied .snnp file must save at least vocab_size * d_model * 4 bytes (duplicate lm_head)
        let lm_head_bytes = cfg_tied.vocab_size * cfg_tied.d_model * std::mem::size_of::<f32>();
        assert!(
            untied_bytes.len() >= tied_bytes.len() + lm_head_bytes,
            "tied .snnp ({} B) must be at least {lm_head_bytes} B smaller than untied ({} B)",
            tied_bytes.len(),
            untied_bytes.len()
        );

        // Exact 0.0 diff reload for tied + dynamic decay SNNP0002
        let reloaded_tied =
            PackedSpikingRwkv::load_packed(&tied_path).expect("load tied SNNP0002");
        assert_eq!(reloaded_tied.config(), packed_tied.config());
        let mut st_a = packed_tied.init_packed_state();
        let mut st_b = reloaded_tied.init_packed_state();
        for &tok in &[3usize, 42, 128, 7, 255, 19, 88] {
            let (la, fa) = packed_tied.forward_step_packed(tok, &mut st_a);
            let (lb, fb) = reloaded_tied.forward_step_packed(tok, &mut st_b);
            assert_eq!(fa, fb);
            let diff = la
                .iter()
                .zip(lb.iter())
                .map(|(a, b)| (a - b).abs())
                .fold(0.0f32, f32::max);
            assert_eq!(diff, 0.0, "SNNP0002 tied reload diff = {diff}");
        }

        // 2. Legacy SNNP0001 backward-compatible reader test
        let cfg_v1 = SpikingRwkvConfig::new(48, 37, 2)
            .with_ffn_mult(4)
            .with_bitlinear_all(true);
        let model_v1 = deterministic_spiking_rwkv(&cfg_v1, 0x5631_0001, &device);
        let packed_v1 = model_v1.into_packed_inference();
        let v1_path = tmp_dir.join("legacy_v1.snnp");

        // Write exact legacy SNNP0001 wire layout (no dynamic_decay flag, no lm_head flag)
        {
            let file = File::create(&v1_path).unwrap();
            let mut w = BufWriter::new(file);
            w.write_all(SNNP_MAGIC_V1).unwrap();
            let cfg_bytes = serde_json::to_vec(&packed_v1.config).unwrap();
            write_u32(&mut w, cfg_bytes.len() as u32).unwrap();
            w.write_all(&cfg_bytes).unwrap();
            write_f32_vec(&mut w, &packed_v1.embed_weight).unwrap();
            write_u64(&mut w, packed_v1.blocks.len() as u64).unwrap();
            for b in &packed_v1.blocks {
                let PackedBlockTimeMix::Rwkv(tm) = &b.time_mix else {
                    unreachable!("v1 test must be pure RWKV");
                };
                write_layer_norm(&mut w, &b.ln1).unwrap();
                write_f32_vec(&mut w, &tm.time_decay).unwrap();
                write_f32_vec(&mut w, &tm.state_norm_scale).unwrap();
                write_f32_vec(&mut w, &tm.time_mix_r).unwrap();
                write_f32_vec(&mut w, &tm.time_mix_k).unwrap();
                write_f32_vec(&mut w, &tm.time_mix_v).unwrap();
                write_cont_proj(&mut w, &tm.r_proj).unwrap();
                write_cont_proj(&mut w, &tm.k_proj).unwrap();
                write_cont_proj(&mut w, &tm.v_proj).unwrap();
                write_spike_proj(&mut w, &tm.o_proj).unwrap();
                write_layer_norm(&mut w, &b.ln2).unwrap();
                write_f32_vec(&mut w, &b.channel_mix.time_mix_k).unwrap();
                write_f32_vec(&mut w, &b.channel_mix.time_mix_r).unwrap();
                write_cont_proj(&mut w, &b.channel_mix.k_proj).unwrap();
                write_cont_proj(&mut w, &b.channel_mix.r_proj).unwrap();
                write_spike_proj(&mut w, &b.channel_mix.v_proj).unwrap();
            }
            write_layer_norm(&mut w, &packed_v1.ln_out).unwrap();
            write_cpu_linear(&mut w, packed_v1.lm_head.as_ref().unwrap()).unwrap();
            w.flush().unwrap();
        }

        let loaded_v1 =
            PackedSpikingRwkv::load_packed(&v1_path).expect("SNNP0001 must load cleanly");
        assert_eq!(loaded_v1.config(), packed_v1.config());
        let mut st_v1_a = packed_v1.init_packed_state();
        let mut st_v1_b = loaded_v1.init_packed_state();
        for &tok in &[1usize, 15, 33, 0, 47, 12] {
            let (la, fa) = packed_v1.forward_step_packed(tok, &mut st_v1_a);
            let (lb, fb) = loaded_v1.forward_step_packed(tok, &mut st_v1_b);
            assert_eq!(fa, fb);
            let diff = la
                .iter()
                .zip(lb.iter())
                .map(|(a, b)| (a - b).abs())
                .fold(0.0f32, f32::max);
            assert_eq!(diff, 0.0, "SNNP0001 backward-compat reload diff = {diff}");
        }

        let _ = std::fs::remove_file(&tied_path);
        let _ = std::fs::remove_file(&untied_path);
        let _ = std::fs::remove_file(&v1_path);
        let _ = std::fs::remove_dir(&tmp_dir);
    }

    #[test]
    fn decay_diagnostics_multiscale_init_and_packed_parity() {
        let device = test_device();
        let cfg = SpikingRwkvConfig::new(32, 64, 3).with_ffn_mult(2);
        let model = deterministic_spiking_rwkv(&cfg, 0xDEC0_0001, &device);
        let packed = model.into_packed_inference();

        let report_std = model.decay_diagnostics();
        let report_packed = packed.decay_diagnostics();
        assert_eq!(
            report_std, report_packed,
            "SpikingRwkv and PackedSpikingRwkv decay_diagnostics must match identically"
        );

        assert_eq!(report_std.n_layers, 3);
        assert_eq!(report_std.d_model, 64);
        assert_eq!(report_std.total_channels, 192);
        assert!(!report_std.use_dynamic_decay);
        assert_eq!(report_std.layers.len(), 3);

        // Multiscale init spans decay ~0.50 (half-life ~1.0) to ~0.9959 (half-life ~169.6)
        for (idx, layer) in report_std.layers.iter().enumerate() {
            assert_eq!(layer.layer, idx);
            assert_eq!(layer.num_channels, 64);
            assert!(
                (layer.min_decay - 0.501).abs() < 0.02,
                "unexpected min_decay: {}",
                layer.min_decay
            );
            assert!(
                (layer.max_decay - 0.9959).abs() < 0.005,
                "unexpected max_decay: {}",
                layer.max_decay
            );
            assert!(layer.mean_decay > layer.min_decay && layer.mean_decay < layer.max_decay);
            assert!(layer.median_half_life > 5.0 && layer.median_half_life < 30.0);
            assert!(
                layer.max_half_life > 150.0 && layer.max_half_life < 200.0,
                "unexpected max_half_life: {}",
                layer.max_half_life
            );
            assert!(layer.long_range_ratio_95 > 0.3 && layer.long_range_ratio_95 < 0.7);
            assert!(layer.long_range_ratio_99 > 0.05 && layer.long_range_ratio_99 < 0.35);
            let hist_sum: usize = layer.half_life_histogram.iter().sum();
            assert_eq!(hist_sum, 64);
            // All 5 buckets must be populated by logarithmic multiscale init
            for (b_idx, &count) in layer.half_life_histogram.iter().enumerate() {
                assert!(
                    count > 0,
                    "bucket {} ({}) should be populated on multiscale init",
                    b_idx,
                    HALF_LIFE_BUCKET_LABELS[b_idx]
                );
            }
        }

        let overall_hist_sum: usize = report_std.overall_half_life_histogram.iter().sum();
        assert_eq!(overall_hist_sum, 192);
        assert!(report_std.overall_long_range_ratio_95 > 0.3);
        assert!(report_std.overall_long_range_ratio_99 > 0.05);

        // JSON serialization round-trip
        let json = serde_json::to_string(&report_std).expect("serialize DecayDiagnosticsReport");
        let parsed: DecayDiagnosticsReport =
            serde_json::from_str(&json).expect("deserialize DecayDiagnosticsReport");
        assert_eq!(parsed, report_std);
    }

    #[test]
    fn grad_checkpoint_matches_standard_loss_and_all_parameter_gradients() {
        use burn::module::{Module, ModuleVisitor, Param};

        struct ParamGradCollector<'a> {
            grads: &'a GradientsParams,
            entries: Vec<(ParamId, Vec<f32>)>,
        }

        impl ModuleVisitor for ParamGradCollector<'_> {
            fn visit_float<const D: usize>(&mut self, param: &Param<Tensor<D>>) {
                let g = self
                    .grads
                    .get::<D>(param.id)
                    .unwrap_or_else(|| panic!("missing gradient for param {:?}", param.id));
                let vals = g
                    .into_data()
                    .try_to_vec::<f32>()
                    .expect("grad tensor to Vec<f32>");
                self.entries.push((param.id, vals));
            }
        }

        let configs = [
            (
                "standard_untied",
                SpikingRwkvConfig::new(24, 16, 3).with_ffn_mult(2),
                false,
            ),
            (
                "tied_dynamic_bitlinear_all_balanced",
                SpikingRwkvConfig::new(24, 16, 3)
                    .with_ffn_mult(2)
                    .with_bitlinear_all(true)
                    .with_dynamic_decay(true)
                    .with_decay_lora_rank(8)
                    .with_tie_embeddings(true),
                true,
            ),
        ];

        for (label, base_cfg, use_balanced_device) in configs {
            let ad_device_std = test_device().autodiff();
            let ad_device_ckpt = if use_balanced_device {
                test_device().autodiff().gradient_checkpointing()
            } else {
                test_device().autodiff()
            };

            let model_std = deterministic_spiking_rwkv(
                &base_cfg.clone().with_grad_checkpoint(false),
                0xC4EC_0001,
                &ad_device_std,
            );
            let model_ckpt = deterministic_spiking_rwkv(
                &base_cfg.clone().with_grad_checkpoint(true),
                0xC4EC_0001,
                &ad_device_ckpt,
            );

            let token_data = vec![1i64, 5, 12, 3, 19, 7, 0, 23, 2, 14, 9, 6];
            let tokens_std = Tensor::<2, Int>::from_data(
                TensorData::new(token_data.clone(), [2, 6]),
                &ad_device_std,
            );
            let tokens_ckpt = Tensor::<2, Int>::from_data(
                TensorData::new(token_data, [2, 6]),
                &ad_device_ckpt,
            );

            let out_std = model_std.forward_backward_checkpointed(tokens_std, 0.5, |logits| {
                // Smooth differentiable scalar loss over all logits
                let sq = logits.clone() * logits;
                sq.mean()
            });
            let out_ckpt = model_ckpt.forward_backward_checkpointed(tokens_ckpt, 0.5, |logits| {
                let sq = logits.clone() * logits;
                sq.mean()
            });

            assert!(
                (out_std.loss - out_ckpt.loss).abs() < 1e-5,
                "[{label}] loss mismatch: std={} ckpt={}",
                out_std.loss,
                out_ckpt.loss
            );
            assert!(
                (out_std.avg_fire_rate - out_ckpt.avg_fire_rate).abs() < 1e-6,
                "[{label}] fire_rate mismatch: std={} ckpt={}",
                out_std.avg_fire_rate,
                out_ckpt.avg_fire_rate
            );
            assert!(
                (out_std.avg_w_zero - out_ckpt.avg_w_zero).abs() < 1e-6,
                "[{label}] w_zero mismatch: std={} ckpt={}",
                out_std.avg_w_zero,
                out_ckpt.avg_w_zero
            );

            let mut col_std = ParamGradCollector {
                grads: &out_std.grads,
                entries: Vec::new(),
            };
            model_std.visit(&mut col_std);

            let mut col_ckpt = ParamGradCollector {
                grads: &out_ckpt.grads,
                entries: Vec::new(),
            };
            model_ckpt.visit(&mut col_ckpt);

            assert_eq!(
                col_std.entries.len(),
                col_ckpt.entries.len(),
                "[{label}] parameter count mismatch"
            );
            assert!(!col_std.entries.is_empty());

            let mut max_grad_diff = 0.0f32;
            let mut non_zero_params = 0usize;
            for (p_idx, ((_, g_std), (_, g_ckpt))) in col_std
                .entries
                .iter()
                .zip(col_ckpt.entries.iter())
                .enumerate()
            {
                assert_eq!(g_std.len(), g_ckpt.len(), "[{label}] param #{p_idx} len mismatch");
                let mut any_nz = false;
                for (&a, &b) in g_std.iter().zip(g_ckpt.iter()) {
                    assert!(a.is_finite() && b.is_finite(), "[{label}] non-finite grad at param #{p_idx}");
                    let diff = (a - b).abs();
                    if diff > max_grad_diff {
                        max_grad_diff = diff;
                    }
                    if a.abs() > 1e-9 {
                        any_nz = true;
                    }
                }
                if any_nz {
                    non_zero_params += 1;
                }
            }
            assert!(
                non_zero_params > 0,
                "[{label}] expected non-zero gradients across model parameters"
            );
            assert!(
                max_grad_diff < 1e-4,
                "[{label}] grad_checkpoint gradient mismatch: max_abs_diff={max_grad_diff:.6e} >= 1e-4"
            );
        }
    }

    #[test]
    fn dense_rwkv_baseline_seq_step_packed_parity_and_hidden_forward() {
        let device = test_device();
        let cfg = SpikingRwkvConfig::new(24, 16, 2)
            .with_ffn_mult(2)
            .with_bitlinear_all(true) // must be overridden to dense when use_dense_baseline=true
            .with_dense_baseline(true);
        let model = deterministic_spiking_rwkv(&cfg, 0xDE11_5E01, &device);
        let packed = model.into_packed_inference();

        // Dense baseline has zero ternary weights and 100% fire / eff_ops
        assert_eq!(packed.packed_weight_bytes(), 0);
        assert_eq!(packed.avg_w_zero(), 0.0);
        let est = cfg.estimate_memory_budget(1024);
        assert_eq!(est.ternary_params, 0);

        let toks = [2usize, 7, 15, 3, 19, 11];
        let tok_tensor = Tensor::<2, Int>::from_data(
            TensorData::new(toks.iter().map(|&t| t as i64).collect::<Vec<_>>(), [1, toks.len()]),
            &device,
        );
        let (fwd_out, hidden) = model.forward_with_hidden(tok_tensor);
        assert_eq!(hidden.dims(), [1, toks.len(), 16]);
        assert!((fwd_out.avg_fire_rate - 1.0).abs() < 1e-6);
        assert_eq!(fwd_out.avg_w_zero, 0.0);
        assert!((fwd_out.eff_ops - 1.0).abs() < 1e-6);

        let seq_logits = fwd_out
            .logits
            .into_data()
            .try_to_vec::<f32>()
            .expect("seq logits");
        let mut st_burn = model.init_state(1, &device);
        let mut st_packed = packed.init_packed_state();
        for (t, &tok) in toks.iter().enumerate() {
            let t_in = Tensor::<1, Int>::from_data(TensorData::new(vec![tok as i64], [1]), &device);
            let step_burn = model.forward_step(t_in, &mut st_burn);
            let burn_logits = step_burn
                .logits
                .into_data()
                .try_to_vec::<f32>()
                .expect("step burn logits");
            let (packed_logits, packed_fire) = packed.forward_step_packed(tok, &mut st_packed);
            assert!((packed_fire - 1.0).abs() < 1e-6);

            let seq_slice = &seq_logits[t * 24..(t + 1) * 24];
            let diff_seq_step = seq_slice
                .iter()
                .zip(burn_logits.iter())
                .map(|(a, b)| (a - b).abs())
                .fold(0.0f32, f32::max);
            let diff_packed = burn_logits
                .iter()
                .zip(packed_logits.iter())
                .map(|(a, b)| (a - b).abs())
                .fold(0.0f32, f32::max);
            #[cfg(feature = "cuda")]
            let packed_tol = 2e-3f32;
            #[cfg(not(feature = "cuda"))]
            let packed_tol = 1e-4f32;
            assert!(
                diff_seq_step < packed_tol,
                "dense baseline seq vs step diff={diff_seq_step} >= {packed_tol}"
            );
            assert!(
                diff_packed < packed_tol,
                "dense baseline step vs packed diff={diff_packed} >= {packed_tol}"
            );
        }
    }

    #[test]
    fn bipolar_packed_bitlinear_and_spiking_rwkv_exact_parity() {
        let device = test_device();

        // 1. Direct PackedBitLinear bipolar AND+POPCNT vs BitLinear::forward_2d (< 1e-5)
        for &(d_in, d_out, max_d) in &[(37usize, 19usize, 1u32), (65, 23, 3)] {
            let weights: Vec<f32> = (0..(d_in * d_out))
                .map(|i| (((i * 37 + 11) % 29) as f32 - 14.0) * 0.08)
                .collect();
            let w_tensor = Tensor::<2>::from_data(TensorData::new(weights, [d_in, d_out]), &device);
            let bit = BitLinear::from_weight(w_tensor);
            let packed = PackedBitLinear::from_bit_linear(&bit);

            let spikes: Vec<f32> = (0..d_in)
                .map(|i| {
                    let span = (2 * max_d + 1) as usize;
                    ((i * 5 + 1) % span) as f32 - (max_d as f32)
                })
                .collect();
            assert!(spikes.iter().any(|&s| s < 0.0) && spikes.iter().any(|&s| s > 0.0));

            let x = Tensor::<2>::from_data(TensorData::new(spikes.clone(), [1, d_in]), &device);
            let dense_out = bit
                .forward_2d(x)
                .into_data()
                .try_to_vec::<f32>()
                .expect("dense out");
            let packed_out = packed.forward_spikes_bipolar(&spikes, max_d);
            let auto_out = packed.forward_spikes(&spikes, max_d);
            assert_eq!(packed_out, auto_out);

            let max_diff = dense_out
                .iter()
                .zip(packed_out.iter())
                .map(|(a, b)| (a - b).abs())
                .fold(0.0f32, f32::max);
            assert!(
                max_diff < 1e-5,
                "bipolar PackedBitLinear ({d_in}->{d_out}, D={max_d}) diff={max_diff:.6e}"
            );
        }

        // 2. Full SpikingRwkv (bipolar binary D=1 & bipolar ISN D=3) seq vs step vs PackedSpikingRwkv
        for &max_d in &[1u32, 3u32] {
            let lif = LifConfig::default()
                .with_max_spike_level(max_d)
                .with_bipolar(true);
            let cfg = SpikingRwkvConfig::new(24, 16, 2)
                .with_ffn_mult(2)
                .with_lif(lif)
                .with_bitlinear_all(true)
                .with_dynamic_decay(true)
                .with_decay_lora_rank(8)
                .with_tie_embeddings(true);
            let model = deterministic_spiking_rwkv(&cfg, 0xB190_0000 + max_d as u64, &device);
            let packed = model.into_packed_inference();

            let toks = [1usize, 9, 4, 17, 22, 6];
            let tok_tensor = Tensor::<2, Int>::from_data(
                TensorData::new(toks.iter().map(|&t| t as i64).collect::<Vec<_>>(), [1, toks.len()]),
                &device,
            );
            let seq_out = model.forward(tok_tensor);
            let seq_logits = seq_out
                .logits
                .into_data()
                .try_to_vec::<f32>()
                .expect("bipolar seq logits");

            let mut st_burn = model.init_state(1, &device);
            let mut st_packed = packed.init_packed_state();
            for (t, &tok) in toks.iter().enumerate() {
                let t_in =
                    Tensor::<1, Int>::from_data(TensorData::new(vec![tok as i64], [1]), &device);
                let step_burn = model.forward_step(t_in, &mut st_burn);
                let burn_logits = step_burn
                    .logits
                    .into_data()
                    .try_to_vec::<f32>()
                    .expect("bipolar step logits");
                let (packed_logits, _packed_fire) = packed.forward_step_packed(tok, &mut st_packed);

                let seq_slice = &seq_logits[t * 24..(t + 1) * 24];
                let diff_seq_step = seq_slice
                    .iter()
                    .zip(burn_logits.iter())
                    .map(|(a, b)| (a - b).abs())
                    .fold(0.0f32, f32::max);
                let diff_packed = burn_logits
                    .iter()
                    .zip(packed_logits.iter())
                    .map(|(a, b)| (a - b).abs())
                    .fold(0.0f32, f32::max);
                #[cfg(feature = "cuda")]
                let packed_tol = 2e-3f32;
                #[cfg(not(feature = "cuda"))]
                let packed_tol = 1e-4f32;
                assert!(
                    diff_seq_step < packed_tol,
                    "bipolar (D={max_d}) seq vs step diff={diff_seq_step} >= {packed_tol}"
                );
                assert!(
                    diff_packed < packed_tol,
                    "bipolar (D={max_d}) step vs packed diff={diff_packed} >= {packed_tol}"
                );
            }
        }
    }

    #[test]
    fn anchored_decay_zero_discontinuity_migration_and_adamw_protection() {
        use burn::optim::AdamWConfig;

        let device = test_device();

        // 0. Fresh initialization with anchored_decay = true stores zeros in time_decay_raw
        //    and resolves effective_time_decay_raw() == multiscale_decay_raw_vec(d_model).
        let fresh_cfg = SpikingRwkvConfig::new(24, 32, 2)
            .with_ffn_mult(2)
            .with_anchored_decay(true);
        let fresh_model = fresh_cfg.init(&device);
        assert!(fresh_model.config().anchored_decay);
        let expected_anchor = multiscale_decay_raw_vec(32);
        for block in &fresh_model.blocks {
            let tm = block.time_mix.as_ref().unwrap();
            assert!(tm.anchored_decay);
            let raw_delta = tm
                .time_decay_raw
                .val()
                .into_data()
                .try_to_vec::<f32>()
                .expect("raw delta vec");
            assert!(
                raw_delta.iter().all(|&v| v == 0.0),
                "fresh anchored_decay model must initialize time_decay_raw to exact zeros"
            );
            let eff = tm
                .effective_time_decay_raw()
                .into_data()
                .try_to_vec::<f32>()
                .expect("effective decay raw vec");
            for (a, b) in eff.iter().zip(expected_anchor.iter()) {
                assert!((a - b).abs() < 1e-6, "effective raw {a} != anchor {b}");
            }
        }

        // Backward-compat config JSON without `anchored_decay` field defaults to false.
        let legacy_json = r#"{"vocab_size":32,"d_model":16,"n_layers":1}"#;
        let parsed_legacy: SpikingRwkvConfig =
            serde_json::from_str(legacy_json).expect("deserialize legacy config");
        assert!(!parsed_legacy.anchored_decay);

        // 1. Exact < 1e-5 logit & decay_diagnostics parity before vs after convert_to_anchored_decay()
        //    across both static and dynamic decay configs, starting from shifted/shrunk legacy weights.
        for &use_dyn in &[false, true] {
            let legacy_cfg = SpikingRwkvConfig::new(24, 32, 2)
                .with_ffn_mult(2)
                .with_bitlinear_all(true)
                .with_dynamic_decay(use_dyn)
                .with_decay_lora_rank(8)
                .with_tie_embeddings(true);
            let mut legacy =
                deterministic_spiking_rwkv(&legacy_cfg, 0xA11C_0001 + use_dyn as u64, &device);
            // Simulate a trained legacy checkpoint whose time_decay_raw drifted away from init
            for (l_idx, block) in legacy.blocks.iter_mut().enumerate() {
                let drifted: Vec<f32> = (0..32)
                    .map(|c| -0.5 - 3.2 * (c as f32 / 31.0) - 0.1 * l_idx as f32)
                    .collect();
                let tm = block.time_mix.as_mut().unwrap();
                let old_id = tm.time_decay_raw.id;
                tm.time_decay_raw = Param::initialized(
                    old_id,
                    Tensor::<1>::from_data(TensorData::new(drifted, [32]), &device),
                )
                .set_require_grad(true);
            }

            let tokens_vec = vec![1i64, 7, 13, 4, 21, 9, 2, 18];
            let tokens = Tensor::<2, Int>::from_data(TensorData::new(tokens_vec, [2, 4]), &device);

            let out_before = legacy.forward(tokens.clone());
            let logits_before = out_before
                .logits
                .into_data()
                .try_to_vec::<f32>()
                .expect("logits before");
            let diag_before = legacy.decay_diagnostics();

            let migrated = legacy.convert_to_anchored_decay();
            assert!(migrated.config().anchored_decay);
            assert!(
                migrated
                    .blocks
                    .iter()
                    .all(|b| b.time_mix.as_ref().unwrap().anchored_decay)
            );

            // Idempotency: calling convert_to_anchored_decay() again must be a no-op
            let migrated = migrated.convert_to_anchored_decay();
            assert!(migrated.config().anchored_decay);

            let out_after = migrated.forward(tokens);
            let logits_after = out_after
                .logits
                .into_data()
                .try_to_vec::<f32>()
                .expect("logits after");
            let diag_after = migrated.decay_diagnostics();

            let max_logit_diff = logits_before
                .iter()
                .zip(logits_after.iter())
                .map(|(a, b)| (a - b).abs())
                .fold(0.0f32, f32::max);
            assert!(
                max_logit_diff < 1e-5,
                "convert_to_anchored_decay (dynamic={use_dyn}) logit diff = {max_logit_diff:.6e} >= 1e-5"
            );

            assert!((diag_before.overall_mean_decay - diag_after.overall_mean_decay).abs() < 1e-5);
            assert!(
                (diag_before.overall_median_half_life - diag_after.overall_median_half_life).abs()
                    < 1e-5
            );
            assert!(
                (diag_before.overall_max_half_life - diag_after.overall_max_half_life).abs() < 1e-5
            );
            for (lb, la) in diag_before.layers.iter().zip(diag_after.layers.iter()) {
                assert!((lb.min_decay - la.min_decay).abs() < 1e-5);
                assert!((lb.max_decay - la.max_decay).abs() < 1e-5);
                assert!((lb.mean_decay - la.mean_decay).abs() < 1e-5);
                assert!((lb.max_half_life - la.max_half_life).abs() < 1e-5);
            }
        }

        // 2. Autodiff gradient flow after migration (both standard autodiff and grad_checkpoint)
        for &use_gc in &[false, true] {
            let ad_device = if use_gc {
                test_device().autodiff().gradient_checkpointing()
            } else {
                test_device().autodiff()
            };
            let cfg = SpikingRwkvConfig::new(24, 16, 2)
                .with_ffn_mult(2)
                .with_dynamic_decay(true)
                .with_decay_lora_rank(8)
                .with_grad_checkpoint(use_gc);
            let legacy = deterministic_spiking_rwkv(&cfg, 0xA11C_1000 + use_gc as u64, &ad_device);
            let migrated = legacy.convert_to_anchored_decay();

            let tokens = Tensor::<2, Int>::from_data(
                TensorData::new(vec![1i64, 5, 11, 3, 19, 7, 2, 14], [2, 4]),
                &ad_device,
            );
            let before_deltas: Vec<Vec<f32>> = migrated
                .blocks
                .iter()
                .map(|b| {
                    b.time_mix
                        .as_ref()
                        .unwrap()
                        .time_decay_raw
                        .val()
                        .into_data()
                        .try_to_vec::<f32>()
                        .expect("before delta")
                })
                .collect();

            let bw = migrated.forward_backward_checkpointed(tokens, 1.0, |logits| {
                (logits.clone() * logits).mean()
            });
            for (l_idx, block) in migrated.blocks.iter().enumerate() {
                let g = bw
                    .grads
                    .get::<1>(block.time_mix.as_ref().unwrap().time_decay_raw.id)
                    .unwrap_or_else(|| {
                        panic!("layer {l_idx} time_decay_raw must receive gradient after migration (gc={use_gc})")
                    });
                let g_vec = g.into_data().try_to_vec::<f32>().expect("grad vec");
                assert!(
                    g_vec.iter().all(|v| v.is_finite()),
                    "layer {l_idx} time_decay_raw grad must be finite"
                );
                let l1: f32 = g_vec.iter().map(|v| v.abs()).sum();
                assert!(
                    l1 > 0.0,
                    "layer {l_idx} time_decay_raw grad must be non-zero after migration (gc={use_gc})"
                );
            }

            let mut optim = AdamWConfig::new().with_weight_decay(0.01).init();
            let updated = optim.step(1e-2, migrated, bw.grads);
            for (l_idx, block) in updated.blocks.iter().enumerate() {
                let after = block
                    .time_mix
                    .as_ref()
                    .unwrap()
                    .time_decay_raw
                    .val()
                    .into_data()
                    .try_to_vec::<f32>()
                    .expect("after delta");
                let max_step = before_deltas[l_idx]
                    .iter()
                    .zip(after.iter())
                    .map(|(a, b)| (a - b).abs())
                    .fold(0.0f32, f32::max);
                assert!(
                    max_step > 0.0,
                    "AdamW step must update migrated time_decay_raw at layer {l_idx} (gc={use_gc})"
                );
            }
        }

        // 3. Direct AdamW protection demonstration:
        //    Starting from shrunk w_c = -4.0 (max_hl ~ 37.8 tok), 30 AdamW steps with
        //    weight_decay = 0.1 shrink max_hl further when anchored_decay=false, whereas
        //    anchored_decay=true restores/protects max_hl toward ~170 tok!
        {
            let ad_device = test_device().autodiff();
            let cfg = SpikingRwkvConfig::new(24, 32, 2).with_ffn_mult(2);

            let make_shrunk_model = |anchored: bool| {
                let mut m = deterministic_spiking_rwkv(&cfg, 0xA11C_2000, &ad_device);
                for block in &mut m.blocks {
                    let tm = block.time_mix.as_mut().unwrap();
                    let old_id = tm.time_decay_raw.id;
                    let shrunk = vec![-4.0f32; 32];
                    tm.time_decay_raw = Param::initialized(
                        old_id,
                        Tensor::<1>::from_data(TensorData::new(shrunk, [32]), &ad_device),
                    )
                    .set_require_grad(true);
                }
                if anchored {
                    m.convert_to_anchored_decay()
                } else {
                    m
                }
            };

            let mut m_unanchored = make_shrunk_model(false);
            let mut m_anchored = make_shrunk_model(true);

            let init_hl_unanchored = m_unanchored.decay_diagnostics().overall_max_half_life;
            let init_hl_anchored = m_anchored.decay_diagnostics().overall_max_half_life;
            assert!(
                (init_hl_unanchored - init_hl_anchored).abs() < 1e-4,
                "initial max_hl must match: {init_hl_unanchored} vs {init_hl_anchored}"
            );
            assert!(
                (init_hl_unanchored - 37.84).abs() < 1.0,
                "expected shrunk initial max_hl ~ 37.84, got {init_hl_unanchored}"
            );

            let mut opt_unanchored = AdamWConfig::new().with_weight_decay(0.1).init();
            let mut opt_anchored = AdamWConfig::new().with_weight_decay(0.1).init();
            let tokens = Tensor::<2, Int>::from_data(
                TensorData::new(vec![1i64, 4, 9, 15, 2, 8, 13, 20], [2, 4]),
                &ad_device,
            );

            // Use zero-mean / negligible gradient so decoupled AdamW weight decay isolates
            // the systematic drift on time_decay_raw over 30 steps.
            for _ in 0..30 {
                let out_u = m_unanchored.forward(tokens.clone());
                let loss_u = (out_u.logits * 0.0).sum();
                let grads_u = GradientsParams::from_grads(loss_u.backward(), &m_unanchored);
                m_unanchored = opt_unanchored.step(0.05, m_unanchored, grads_u);

                let out_a = m_anchored.forward(tokens.clone());
                let loss_a = (out_a.logits * 0.0).sum();
                let grads_a = GradientsParams::from_grads(loss_a.backward(), &m_anchored);
                m_anchored = opt_anchored.step(0.05, m_anchored, grads_a);
            }

            let final_hl_unanchored = m_unanchored.decay_diagnostics().overall_max_half_life;
            let final_hl_anchored = m_anchored.decay_diagnostics().overall_max_half_life;
            assert!(
                final_hl_unanchored < init_hl_unanchored - 5.0,
                "unanchored AdamW weight_decay=0.1 must shrink max_hl below {init_hl_unanchored:.2}, got {final_hl_unanchored:.2}"
            );
            assert!(
                final_hl_anchored > init_hl_unanchored + 5.0 && final_hl_anchored < 175.0,
                "anchored_decay=true must restore max_hl toward ~170 tok from {init_hl_unanchored:.2}, got {final_hl_anchored:.2}"
            );
        }

        // 4. Full forward / forward_step / PackedSpikingRwkv / SNNP0002 roundtrip (< 1e-4)
        {
            let cfg = SpikingRwkvConfig::new(24, 32, 2)
                .with_ffn_mult(2)
                .with_bitlinear_all(true)
                .with_dynamic_decay(true)
                .with_decay_lora_rank(8)
                .with_tie_embeddings(true)
                .with_anchored_decay(true);
            let mut model = deterministic_spiking_rwkv(&cfg, 0xA11C_3000, &device);
            // Set non-zero deltas so packed export truly resolves base_w + delta
            for (l_idx, block) in model.blocks.iter_mut().enumerate() {
                let deltas: Vec<f32> = (0..32)
                    .map(|c| 0.25 * ((c as f32 / 31.0) - 0.5) + 0.05 * l_idx as f32)
                    .collect();
                let tm = block.time_mix.as_mut().unwrap();
                let old_id = tm.time_decay_raw.id;
                tm.time_decay_raw = Param::initialized(
                    old_id,
                    Tensor::<1>::from_data(TensorData::new(deltas, [32]), &device),
                )
                .set_require_grad(true);
            }

            let packed = model.into_packed_inference();
            let tmp_dir = std::env::temp_dir().join(format!(
                "snn_model_anchored_snnp_{}",
                std::process::id()
            ));
            let snnp_path = tmp_dir.join("anchored.snnp");
            packed.save_packed(&snnp_path).expect("save SNNP0002");
            let reloaded = PackedSpikingRwkv::load_packed(&snnp_path).expect("load SNNP0002");

            assert!(reloaded.config().anchored_decay);
            assert_eq!(model.decay_diagnostics(), packed.decay_diagnostics());
            assert_eq!(model.decay_diagnostics(), reloaded.decay_diagnostics());

            let toks = [2usize, 11, 5, 19, 8, 14];
            let tok_tensor = Tensor::<2, Int>::from_data(
                TensorData::new(
                    toks.iter().map(|&t| t as i64).collect::<Vec<_>>(),
                    [1, toks.len()],
                ),
                &device,
            );
            let seq_logits = model
                .forward(tok_tensor)
                .logits
                .into_data()
                .try_to_vec::<f32>()
                .expect("seq logits");

            let mut st_burn = model.init_state(1, &device);
            let mut st_packed = packed.init_packed_state();
            let mut st_reloaded = reloaded.init_packed_state();
            for (t, &tok) in toks.iter().enumerate() {
                let t_in =
                    Tensor::<1, Int>::from_data(TensorData::new(vec![tok as i64], [1]), &device);
                let step_logits = model
                    .forward_step(t_in, &mut st_burn)
                    .logits
                    .into_data()
                    .try_to_vec::<f32>()
                    .expect("step logits");
                let (packed_logits, _) = packed.forward_step_packed(tok, &mut st_packed);
                let (reloaded_logits, _) = reloaded.forward_step_packed(tok, &mut st_reloaded);

                let seq_slice = &seq_logits[t * 24..(t + 1) * 24];
                let diff_seq_step = seq_slice
                    .iter()
                    .zip(step_logits.iter())
                    .map(|(a, b)| (a - b).abs())
                    .fold(0.0f32, f32::max);
                let diff_packed = step_logits
                    .iter()
                    .zip(packed_logits.iter())
                    .map(|(a, b)| (a - b).abs())
                    .fold(0.0f32, f32::max);
                let diff_reloaded = packed_logits
                    .iter()
                    .zip(reloaded_logits.iter())
                    .map(|(a, b)| (a - b).abs())
                    .fold(0.0f32, f32::max);

                #[cfg(feature = "cuda")]
                let packed_tol = 2e-3f32;
                #[cfg(not(feature = "cuda"))]
                let packed_tol = 1e-4f32;
                assert!(
                    diff_seq_step < packed_tol,
                    "anchored_decay seq vs step diff={diff_seq_step:.6e} >= {packed_tol}"
                );
                assert!(
                    diff_packed < packed_tol,
                    "anchored_decay step vs packed diff={diff_packed:.6e} >= {packed_tol}"
                );
                assert_eq!(
                    diff_reloaded, 0.0,
                    "SNNP0002 reload must be bit-identical, got {diff_reloaded:.6e}"
                );
            }

            let _ = std::fs::remove_file(&snnp_path);
            let _ = std::fs::remove_dir(&tmp_dir);
        }
    }

    #[test]
    fn bf16_autocast_forward_backward_adamw_and_fp32_master_weights() {
        use burn::optim::AdamWConfig;
        use burn::tensor::DType;

        let device = test_device();
        let policy = AmpPolicy::resolve(PrecisionMode::Bf16, &device);
        assert!(
            policy.is_bf16_active(),
            "burn/flex CPU backend in Burn 0.22.1 must natively support DType::BF16"
        );
        assert!(!policy.fallback_to_fp32);

        // 0. Legacy config JSON without `mixed_precision_bf16` deserializes to false (FP32)
        let legacy_json = r#"{"vocab_size":32,"d_model":16,"n_layers":1}"#;
        let parsed: SpikingRwkvConfig =
            serde_json::from_str(legacy_json).expect("deserialize legacy config");
        assert!(!parsed.mixed_precision_bf16);
        assert_eq!(parsed.precision_mode(), PrecisionMode::Fp32);

        // 1. Direct BitLinear & Int8BitLinear BF16 compute check:
        //    - output is DType::BF16
        //    - master weight Param stays DType::F32
        //    - backward produces finite non-zero DType::F32 gradients
        let ad_dev = test_device().autodiff();
        let bit = BitLinear::new(16, 16, &ad_dev);
        let int8 = Int8BitLinear::new(16, 16, &ad_dev);
        assert_eq!(bit.weight.val().dtype(), DType::F32);
        assert_eq!(int8.weight.val().dtype(), DType::F32);

        let x_data: Vec<f32> = (0..(2 * 6 * 16))
            .map(|i| ((i as f32) * 0.37).sin() * 1.2)
            .collect();
        let x = Tensor::<3>::from_data(TensorData::new(x_data, [2, 6, 16]), &ad_dev).require_grad();

        let (y_bit, wz_bit) = bit.forward_3d_with_zero_tensor_precision(x.clone(), true);
        assert_eq!(y_bit.dtype(), DType::BF16);
        assert_eq!(wz_bit.dtype(), DType::F32);

        let (y_int8, wz_int8) = int8.forward_3d_with_zero_tensor_precision(x.clone(), true);
        assert_eq!(y_int8.dtype(), DType::BF16);
        assert_eq!(wz_int8.dtype(), DType::F32);

        let loss = (y_bit.cast(FloatDType::F32) + y_int8.cast(FloatDType::F32))
            .powi_scalar(2)
            .mean();
        let grads = loss.backward();
        let g_bit = bit
            .weight
            .grad(&grads)
            .expect("BitLinear weight must receive grad under BF16");
        let g_int8 = int8
            .weight
            .grad(&grads)
            .expect("Int8BitLinear weight must receive grad under BF16");
        assert_eq!(g_bit.dtype(), DType::F32);
        assert_eq!(g_int8.dtype(), DType::F32);
        let g_bit_vec = g_bit.into_data().try_to_vec::<f32>().expect("g_bit vec");
        let g_int8_vec = g_int8.into_data().try_to_vec::<f32>().expect("g_int8 vec");
        assert!(g_bit_vec.iter().all(|v| v.is_finite()));
        assert!(g_int8_vec.iter().all(|v| v.is_finite()));
        assert!(g_bit_vec.iter().any(|v| v.abs() > 0.0));
        assert!(g_int8_vec.iter().any(|v| v.abs() > 0.0));

        // 2. Full SpikingRwkv with ALL v2 flags enabled:
        //    bitlinear_all + dynamic_decay + tie_embeddings + anchored_decay + grad_checkpoint
        //    Verify BF16 vs FP32 forward parity, checkpointed vs non-checkpointed BF16 gradient
        //    parity, FP32 master weights, and AdamW convergence!
        for &use_gc in &[false, true] {
            let dev = if use_gc {
                test_device().autodiff().gradient_checkpointing()
            } else {
                test_device().autodiff()
            };
            let base_cfg = SpikingRwkvConfig::new(24, 32, 2)
                .with_ffn_mult(2)
                .with_bitlinear_all(true)
                .with_dynamic_decay(true)
                .with_decay_lora_rank(8)
                .with_tie_embeddings(true)
                .with_anchored_decay(true)
                .with_grad_checkpoint(use_gc);
            let bf16_cfg = base_cfg.clone().with_precision(PrecisionMode::Bf16);

            let mut m_fp32 = deterministic_spiking_rwkv(&base_cfg, 0xBF16_0001, &dev);
            let mut m_bf16 = deterministic_spiking_rwkv(&bf16_cfg, 0xBF16_0001, &dev);

            // Confirm all master weights remain FP32
            assert_eq!(m_bf16.embed.weight.val().dtype(), DType::F32);
            assert_eq!(m_bf16.ln_out.gamma.val().dtype(), DType::F32);
            for blk in &m_bf16.blocks {
                let tm = blk.time_mix.as_ref().unwrap();
                assert_eq!(blk.ln1.gamma.val().dtype(), DType::F32);
                assert_eq!(tm.time_decay_raw.val().dtype(), DType::F32);
                assert_eq!(
                    tm.o_proj.bit.as_ref().unwrap().weight.val().dtype(),
                    DType::F32
                );
                assert_eq!(
                    tm.r_proj_bit.as_ref().unwrap().weight.val().dtype(),
                    DType::F32
                );
            }

            let tokens = Tensor::<2, Int>::from_data(
                TensorData::new(
                    vec![
                        1i64, 5, 11, 3, 19, 7, 2, 14, 9, 22, 4, 17, 6, 12, 8, 20,
                    ],
                    [2, 8],
                ),
                &dev,
            );

            // Forward logits must always be FP32 and closely match FP32 baseline
            let out_fp32 = m_fp32.forward(tokens.clone());
            let out_bf16 = m_bf16.forward(tokens.clone());
            assert_eq!(out_bf16.logits.dtype(), DType::F32);
            assert!(
                (out_fp32.avg_w_zero - out_bf16.avg_w_zero).abs() < 1e-6,
                "initial w_zero must match exactly: fp32={} bf16={}",
                out_fp32.avg_w_zero,
                out_bf16.avg_w_zero
            );
            let l_fp32 = out_fp32
                .logits
                .into_data()
                .try_to_vec::<f32>()
                .expect("fp32 logits");
            let l_bf16 = out_bf16
                .logits
                .into_data()
                .try_to_vec::<f32>()
                .expect("bf16 logits");
            assert!(l_bf16.iter().all(|v| v.is_finite()));
            let mean_abs_diff = l_fp32
                .iter()
                .zip(l_bf16.iter())
                .map(|(a, b)| (a - b).abs())
                .sum::<f32>()
                / (l_fp32.len() as f32);
            assert!(
                mean_abs_diff < 0.05,
                "BF16 vs FP32 forward mean abs logit diff too high (gc={use_gc}): {mean_abs_diff:.6}"
            );

            // Run 5 AdamW optimization steps and verify loss decreases & tracks FP32
            let mut opt_fp32 = AdamWConfig::new().with_weight_decay(0.01).init();
            let mut opt_bf16 = AdamWConfig::new().with_weight_decay(0.01).init();
            let targets = Tensor::<2, Int>::from_data(
                TensorData::new(
                    vec![
                        5i64, 11, 3, 19, 7, 2, 14, 1, 22, 4, 17, 6, 12, 8, 20, 9,
                    ],
                    [2, 8],
                ),
                &dev,
            );
            let loss_fn = burn::nn::loss::CrossEntropyLossConfig::new().init(&dev);
            let mut first_bf16_loss = 0.0f32;
            let mut last_bf16_loss = 0.0f32;
            let mut last_fp32_loss = 0.0f32;

            for step in 0..5 {
                let bw_f = m_fp32.forward_backward_checkpointed(tokens.clone(), 1.0, |logits| {
                    loss_fn.forward(logits.reshape([16, 24]), targets.clone().reshape([16]))
                });
                let bw_b = m_bf16.forward_backward_checkpointed(tokens.clone(), 1.0, |logits| {
                    assert_eq!(logits.dtype(), DType::F32);
                    loss_fn.forward(logits.reshape([16, 24]), targets.clone().reshape([16]))
                });
                assert!(bw_b.loss.is_finite(), "BF16 loss must be finite at step {step}");
                if step == 0 {
                    first_bf16_loss = bw_b.loss;
                }
                last_fp32_loss = bw_f.loss;
                last_bf16_loss = bw_b.loss;

                m_fp32 = opt_fp32.step(5e-3, m_fp32, bw_f.grads);
                m_bf16 = opt_bf16.step(5e-3, m_bf16, bw_b.grads);
                // Master weights stay FP32 after AdamW step
                assert_eq!(m_bf16.embed.weight.val().dtype(), DType::F32);
                assert_eq!(
                    m_bf16.blocks[0]
                        .time_mix
                        .as_ref()
                        .unwrap()
                        .time_decay_raw
                        .val()
                        .dtype(),
                    DType::F32
                );
            }
            assert!(
                last_bf16_loss < first_bf16_loss,
                "BF16 AdamW must decrease loss (gc={use_gc}): first={first_bf16_loss:.4} last={last_bf16_loss:.4}"
            );
            assert!(
                (last_bf16_loss - last_fp32_loss).abs() < 0.15,
                "BF16 vs FP32 loss diverged after 5 steps (gc={use_gc}): bf16={last_bf16_loss:.4} fp32={last_fp32_loss:.4}"
            );
        }
    }

    #[test]
    fn bf16_long_range_decay_0996_and_09985_over_t256_preserves_fp32_memory() {
        // Explicit user-mandated test: verify that decay = 0.996 and decay = 0.9985 over T = 256
        // in SpikingTimeMix under BF16 mixed precision do NOT suffer BF16 decay quantization
        // (in BF16, 0.9985 rounds to 1.0 -> state explosion, and 0.994 rounds to 0.992 -> 50% HL error).
        let dev = test_device().autodiff();
        let d_model = 8usize;
        let seq_len = 256usize;

        // Target exact decays including 0.996, 0.9985, 0.994, 0.990, 0.95, 0.90, 0.75, 0.50
        let target_decays = [
            0.9985_f32, 0.9960_f32, 0.9940_f32, 0.9900_f32, 0.9500_f32, 0.9000_f32, 0.7500_f32,
            0.5000_f32,
        ];
        // w_c = ln(-ln(decay_c)) so exp(-exp(w_c)) == decay_c
        let raw_w: Vec<f32> = target_decays
            .iter()
            .map(|&d| (-d.ln()).ln())
            .collect();

        for &use_dyn in &[false, true] {
            let mut tm_fp32 = SpikingTimeMix::new_with_all_options(
                d_model,
                LifConfig::default(),
                true,
                true,
                use_dyn,
                4,
                false,
                false,
                &dev,
            );
            // Set identical deterministic weights & target_decays on FP32 and BF16 copies
            let set_w = |w: &mut Param<Tensor<1>>| {
                let id = w.id;
                *w = Param::initialized(
                    id,
                    Tensor::<1>::from_data(TensorData::new(raw_w.clone(), [d_model]), &dev),
                )
                .set_require_grad(true);
            };
            set_w(&mut tm_fp32.time_decay_raw);

            // Clone via deterministic re-init + exact weight copy from tm_fp32
            let mut tm_bf16 = tm_fp32.clone();
            tm_bf16.mixed_precision_bf16 = true;

            // Verify actual time_decay() is strictly FP32 with exact 0.9985 and 0.9960 values
            let decays_bf16 = tm_bf16
                .time_decay()
                .into_data()
                .try_to_vec::<f32>()
                .expect("decays vec");
            assert!((decays_bf16[0] - 0.9985).abs() < 1e-5, "decay[0]={}", decays_bf16[0]);
            assert!((decays_bf16[1] - 0.9960).abs() < 1e-5, "decay[1]={}", decays_bf16[1]);
            assert!((decays_bf16[2] - 0.9940).abs() < 1e-5, "decay[2]={}", decays_bf16[2]);

            // Impulse at t = 0 followed by small sustained inputs across T = 256
            let mut x_raw = vec![0.0_f32; seq_len * d_model];
            for (c, slot) in x_raw.iter_mut().take(d_model).enumerate() {
                *slot = 1.5 + 0.1 * (c as f32);
            }
            for t in 1..seq_len {
                for c in 0..d_model {
                    x_raw[t * d_model + c] = 0.05 * (((t * 13 + c * 7) as f32) * 0.17).sin();
                }
            }
            let x = Tensor::<3>::from_data(TensorData::new(x_raw, [1, seq_len, d_model]), &dev)
                .require_grad();

            let out_fp32 = tm_fp32.forward(x.clone());
            let out_bf16 = tm_bf16.forward(x);
            assert_eq!(out_bf16.out.dtype(), burn::tensor::DType::BF16);

            let v_fp32 = out_fp32
                .out
                .clone()
                .into_data()
                .try_to_vec::<f32>()
                .expect("fp32 out");
            let v_bf16 = out_bf16
                .out
                .clone()
                .cast(FloatDType::F32)
                .into_data()
                .try_to_vec::<f32>()
                .expect("bf16 out");
            assert!(v_bf16.iter().all(|v| v.is_finite()));

            // Check tail window (t = 200..256): BF16 output must closely match FP32 without
            // exploding (which would happen if 0.9985 rounded to 1.0) or collapsing.
            let tail_start = 200 * d_model;
            let tail_mae = v_fp32[tail_start..]
                .iter()
                .zip(v_bf16[tail_start..].iter())
                .map(|(a, b)| (a - b).abs())
                .sum::<f32>()
                / ((v_fp32.len() - tail_start) as f32);
            assert!(
                tail_mae < 0.05,
                "T=256 long-range tail MAE too large (dynamic={use_dyn}): {tail_mae:.6}"
            );

            // Backward through BF16 TimeMix must produce finite FP32 gradients on time_decay_raw
            let loss_b = out_bf16.out.cast(FloatDType::F32).powi_scalar(2).mean();
            let grads_b = loss_b.backward();
            let g_decay = tm_bf16
                .time_decay_raw
                .grad(&grads_b)
                .expect("time_decay_raw must receive gradient under BF16");
            assert_eq!(g_decay.dtype(), burn::tensor::DType::F32);
            let g_vec = g_decay.into_data().try_to_vec::<f32>().expect("g_decay vec");
            assert!(
                g_vec.iter().all(|v| v.is_finite()),
                "time_decay_raw grad must be finite over T=256 (dynamic={use_dyn}): {g_vec:?}"
            );
        }
    }

    #[test]
    fn bf16_resume_from_fp32_checkpoint_safetensors_roundtrip() {
        use burn::store::{ModuleSnapshot, SafetensorsStore};
        use burn::tensor::DType;

        let dev = test_device().autodiff();
        let fp32_cfg = SpikingRwkvConfig::new(24, 32, 2)
            .with_ffn_mult(2)
            .with_bitlinear_all(true)
            .with_dynamic_decay(true)
            .with_decay_lora_rank(8)
            .with_tie_embeddings(true)
            .with_anchored_decay(true);

        let fp32_model = deterministic_spiking_rwkv(&fp32_cfg, 0xBF16_5AFE, &dev);
        let tmp_path = std::env::temp_dir().join(format!(
            "snn_model_bf16_resume_{}.safetensors",
            std::process::id()
        ));
        let mut save_store = SafetensorsStore::from_file(&tmp_path);
        fp32_model
            .valid()
            .save_into(&mut save_store)
            .expect("save FP32 checkpoint");

        // Reload FP32 weights directly into a BF16-enabled model with zero Safetensors errors
        let bf16_cfg = fp32_cfg.clone().with_precision(PrecisionMode::Bf16);
        let mut bf16_model = bf16_cfg.init(&dev);
        let mut load_store = SafetensorsStore::from_file(&tmp_path);
        bf16_model
            .load_from(&mut load_store)
            .expect("FP32 Safetensors checkpoint must load seamlessly into BF16 model");

        assert!(bf16_model.config().mixed_precision_bf16);
        assert_eq!(bf16_model.embed.weight.val().dtype(), DType::F32);

        let tokens = Tensor::<2, Int>::from_data(
            TensorData::new(vec![1i64, 4, 9, 15, 2, 8, 13, 20], [2, 4]),
            &dev,
        );
        let out_fp32 = fp32_model.forward(tokens.clone());
        let out_bf16 = bf16_model.forward(tokens);
        assert_eq!(out_bf16.logits.dtype(), DType::F32);
        assert!(
            (out_fp32.avg_w_zero - out_bf16.avg_w_zero).abs() < 1e-6,
            "step-0 w_zero parity failed: fp32={} bf16={}",
            out_fp32.avg_w_zero,
            out_bf16.avg_w_zero
        );

        let _ = std::fs::remove_file(&tmp_path);
    }

    // ========================================================================
    // Hybrid TTT-Linear + GQA SWA Grafting Unit Tests
    // ========================================================================

    #[test]
    fn hybrid_swa_seq_vs_ring_buffer_step_wraparound_and_zero_init() {
        let device = test_device();
        let d_model = 32;
        let n_q_heads = 4;
        let n_kv_heads = 2;
        let window_size = 8;
        let seq_len = 24; // 3x window_size -> explicitly exercises ring-buffer wraparound!
        let batch = 2;

        // 1. Zero-init o_proj produces exact 0.0 output at step 0
        let swa_zero = HybridSwaTimeMix::new(
            d_model,
            n_q_heads,
            n_kv_heads,
            window_size,
            10_000.0,
            true,
            false,
            &device,
        );
        let mut rng = SplitMix64::new(0x5AA0_0001);
        let x_data: Vec<f32> = (0..batch * seq_len * d_model)
            .map(|_| rng.next_f32_signed() * 0.7)
            .collect();
        let x = Tensor::<3>::from_data(TensorData::new(x_data, [batch, seq_len, d_model]), &device);
        let y_zero = swa_zero
            .forward(x.clone())
            .into_data()
            .try_to_vec::<f32>()
            .unwrap();
        assert!(
            y_zero.iter().all(|&v| v == 0.0),
            "zero_init_o_proj == true must produce exact 0.0 output"
        );

        // 2. Non-zero weights: seq forward vs 1-token ring-buffer forward_step across T=24, W=8
        let mut swa = HybridSwaTimeMix::new(
            d_model,
            n_q_heads,
            n_kv_heads,
            window_size,
            10_000.0,
            false,
            false,
            &device,
        );
        let scale = 1.0f32 / (d_model as f32).sqrt();
        set_deterministic_linear(&mut swa.q_proj, &mut rng, scale, &device);
        set_deterministic_linear(&mut swa.k_proj, &mut rng, scale, &device);
        set_deterministic_linear(&mut swa.v_proj, &mut rng, scale, &device);
        set_deterministic_linear(&mut swa.o_proj, &mut rng, scale, &device);

        let seq_out = swa
            .forward(x.clone())
            .into_data()
            .try_to_vec::<f32>()
            .unwrap();

        let mut state = swa.init_state(batch, &device);
        let mut step_outs = Vec::with_capacity(seq_len);
        for t in 0..seq_len {
            let x_t = x
                .clone()
                .slice([0..batch, t..t + 1, 0..d_model])
                .squeeze_dim::<2>(1);
            let y_t = swa.forward_step(x_t, &mut state);
            assert_eq!(state.pos, t + 1);
            assert_eq!(state.len, (t + 1).min(window_size));
            step_outs.push(y_t);
        }
        let stepped = Tensor::stack::<3>(step_outs, 1)
            .into_data()
            .try_to_vec::<f32>()
            .unwrap();

        let max_diff = seq_out
            .iter()
            .zip(stepped.iter())
            .map(|(a, b)| (a - b).abs())
            .fold(0.0f32, f32::max);
        assert!(
            max_diff < 1e-4,
            "HybridSwaTimeMix seq vs ring-buffer step (T={seq_len}, W={window_size}) max_abs_diff = {max_diff:.6e} >= 1e-4"
        );

        // 3. Verify pure-Rust BF16 roundtrip helper accuracy
        for &val in &[0.0f32, -0.0, 1.0, -3.5, 0.015625, 1234.5, -0.000123] {
            let rt = bf16_bits_to_f32(f32_to_bf16_bits(val));
            if val == 0.0 {
                assert_eq!(rt, 0.0);
            } else {
                assert!(((rt - val) / val).abs() < 0.01);
            }
        }
    }

    #[test]
    fn hybrid_ttt_sherman_morrison_parity_woodbury_autodiff_and_zero_init() {
        let device = test_device();
        let d_model = 24;
        let n_heads = 3;
        let head_dim = d_model / n_heads;
        let batch = 2;
        let seq_len = 10;

        let mut rng = SplitMix64::new(0x7770_0001);
        let x_data: Vec<f32> = (0..batch * seq_len * d_model)
            .map(|_| rng.next_f32_signed() * 0.8)
            .collect();
        let x = Tensor::<3>::from_data(TensorData::new(x_data.clone(), [batch, seq_len, d_model]), &device);

        // 1. Zero-init o_proj produces exact 0.0 output
        let ttt_zero = TttLinearTimeMix::new(d_model, n_heads, 4, 1.0, true, false, &device);
        let y_zero = ttt_zero
            .forward(x.clone())
            .into_data()
            .try_to_vec::<f32>()
            .unwrap();
        assert!(
            y_zero.iter().all(|&v| v == 0.0),
            "TttLinearTimeMix zero_init_o_proj == true must produce exact 0.0"
        );

        // 2. C = 1 chunk forward vs O(1) Sherman-Morrison forward_step (< 1e-5)
        let mut ttt_c1 = TttLinearTimeMix::new(d_model, n_heads, 1, 1.0, false, false, &device);
        let scale = 1.0f32 / (d_model as f32).sqrt();
        set_deterministic_linear(&mut ttt_c1.q_proj, &mut rng, scale, &device);
        set_deterministic_linear(&mut ttt_c1.k_proj, &mut rng, scale, &device);
        set_deterministic_linear(&mut ttt_c1.v_proj, &mut rng, scale, &device);
        set_deterministic_linear(&mut ttt_c1.o_proj, &mut rng, scale, &device);
        set_deterministic_linear(&mut ttt_c1.gate_proj, &mut rng, scale, &device);
        let w_init_data: Vec<f32> = (0..n_heads * head_dim * head_dim)
            .map(|_| rng.next_f32_signed() * 0.05)
            .collect();
        ttt_c1.w_init = Param::initialized(
            ttt_c1.w_init.id,
            Tensor::<3>::from_data(TensorData::new(w_init_data, [n_heads, head_dim, head_dim]), &device),
        )
        .set_require_grad(true);

        let seq_out_c1 = ttt_c1
            .forward(x.clone())
            .into_data()
            .try_to_vec::<f32>()
            .unwrap();

        let mut state = ttt_c1.init_state(batch);
        let mut step_outs = Vec::with_capacity(seq_len);
        for t in 0..seq_len {
            let x_t = x
                .clone()
                .slice([0..batch, t..t + 1, 0..d_model])
                .squeeze_dim::<2>(1);
            step_outs.push(ttt_c1.forward_step(x_t, &mut state));
        }
        let stepped = Tensor::stack::<3>(step_outs, 1)
            .into_data()
            .try_to_vec::<f32>()
            .unwrap();

        let max_diff = seq_out_c1
            .iter()
            .zip(stepped.iter())
            .map(|(a, b)| (a - b).abs())
            .fold(0.0f32, f32::max);
        #[cfg(feature = "cuda")]
        const TTT_PARITY_TOL: f32 = 2e-3;
        #[cfg(not(feature = "cuda"))]
        const TTT_PARITY_TOL: f32 = 1e-5;
        assert!(
            max_diff < TTT_PARITY_TOL,
            "TttLinearTimeMix C=1 forward vs forward_step Sherman-Morrison max_abs_diff = {max_diff:.6e} >= {TTT_PARITY_TOL:.0e}"
        );

        // 3. C = 4 Woodbury chunk-parallel forward (T=10 -> 2 full chunks + 1 partial chunk of 2)
        //    + Autodiff backward gradient check across ALL parameters (finite & non-zero, zero NaNs)
        let ad_dev = test_device().autodiff();
        let ttt_c4 = TttLinearTimeMix::new(d_model, n_heads, 4, 1.0, false, false, &ad_dev);
        let x_ad = Tensor::<3>::from_data(TensorData::new(x_data, [batch, seq_len, d_model]), &ad_dev)
            .require_grad();
        let out_c4 = ttt_c4.forward(x_ad.clone());
        assert_eq!(out_c4.dims(), [batch, seq_len, d_model]);
        let loss = out_c4.powi_scalar(2).mean();
        let grads = loss.backward();

        let check_grad = |name: &str, vals: Vec<f32>| {
            assert!(!vals.is_empty(), "{name} grad empty");
            assert!(
                vals.iter().all(|g| g.is_finite()),
                "{name} grad has NaN/Inf"
            );
            assert!(
                vals.iter().any(|g| g.abs() > 1e-9),
                "{name} grad is all zeros"
            );
        };

        check_grad(
            "q_proj",
            ttt_c4.q_proj.weight.grad(&grads).unwrap().into_data().try_to_vec::<f32>().unwrap(),
        );
        check_grad(
            "k_proj",
            ttt_c4.k_proj.weight.grad(&grads).unwrap().into_data().try_to_vec::<f32>().unwrap(),
        );
        check_grad(
            "v_proj",
            ttt_c4.v_proj.weight.grad(&grads).unwrap().into_data().try_to_vec::<f32>().unwrap(),
        );
        check_grad(
            "o_proj",
            ttt_c4.o_proj.weight.grad(&grads).unwrap().into_data().try_to_vec::<f32>().unwrap(),
        );
        check_grad(
            "gate_proj",
            ttt_c4.gate_proj.weight.grad(&grads).unwrap().into_data().try_to_vec::<f32>().unwrap(),
        );
        check_grad(
            "w_init",
            ttt_c4.w_init.grad(&grads).unwrap().into_data().try_to_vec::<f32>().unwrap(),
        );
        check_grad(
            "ttt_norm.gamma",
            ttt_c4.ttt_norm.gamma.grad(&grads).unwrap().into_data().try_to_vec::<f32>().unwrap(),
        );
        check_grad(
            "x_input",
            x_ad.grad(&grads).unwrap().into_data().try_to_vec::<f32>().unwrap(),
        );
    }

    #[test]
    fn hybrid_grafting_and_freeze_backbone_updates_only_grafted_layers() {
        use burn::optim::AdamWConfig;

        for &use_gc in &[false, true] {
            let ad_dev = if use_gc {
                test_device().autodiff().gradient_checkpointing()
            } else {
                test_device().autodiff()
            };

            let base_cfg = SpikingRwkvConfig::new(32, 32, 6)
                .with_ffn_mult(2)
                .with_bitlinear_all(true)
                .with_dynamic_decay(true)
                .with_decay_lora_rank(8)
                .with_anchored_decay(true)
                .with_grad_checkpoint(use_gc);
            let pure_model = deterministic_spiking_rwkv(&base_cfg, 0x67AF_7001, &ad_dev);

            // Snapshot untouched layer weights before grafting
            let embed_before = pure_model
                .embed
                .weight
                .val()
                .into_data()
                .try_to_vec::<f32>()
                .unwrap();
            let blk0_r_before = pure_model.blocks[0]
                .time_mix
                .as_ref()
                .unwrap()
                .r_proj_bit
                .as_ref()
                .unwrap()
                .weight
                .val()
                .into_data()
                .try_to_vec::<f32>()
                .unwrap();
            let blk1_ch_before = pure_model.blocks[1]
                .channel_mix
                .v_proj
                .bit
                .as_ref()
                .unwrap()
                .weight
                .val()
                .into_data()
                .try_to_vec::<f32>()
                .unwrap();
            let blk2_ln1_before = pure_model.blocks[2]
                .ln1
                .gamma
                .val()
                .into_data()
                .try_to_vec::<f32>()
                .unwrap();

            // Graft TTT at layer 1 and SWA at layers 3 & 5 with zero_init_o_proj = true
            let hybrid_cfg = HybridLayerConfig {
                ttt_layers: vec![1],
                swa_layers: vec![3, 5],
                swa_window: 8,
                swa_q_heads: 4,
                swa_kv_heads: 2,
                rope_theta: 10_000.0,
                ttt_heads: 4,
                ttt_chunk_size: 4,
                ttt_ridge_lambda: 1.0,
            };
            let grafted = pure_model.graft_hybrid_layers(hybrid_cfg.clone(), true, &ad_dev);
            assert_eq!(grafted.config().hybrid, hybrid_cfg);
            assert_eq!(grafted.blocks[0].time_mix_kind(), TimeMixKind::Rwkv);
            assert_eq!(grafted.blocks[1].time_mix_kind(), TimeMixKind::Ttt);
            assert_eq!(grafted.blocks[2].time_mix_kind(), TimeMixKind::Rwkv);
            assert_eq!(grafted.blocks[3].time_mix_kind(), TimeMixKind::Swa);
            assert_eq!(grafted.blocks[4].time_mix_kind(), TimeMixKind::Rwkv);
            assert_eq!(grafted.blocks[5].time_mix_kind(), TimeMixKind::Swa);

            // Freeze non-grafted backbone
            let mut model = grafted.freeze_non_grafted_layers();
            let (trainable_n, frozen_n) = model.trainable_param_counts();
            assert!(trainable_n > 0 && frozen_n > 0);
            assert_eq!(trainable_n + frozen_n, model.num_params());

            // Snapshot grafted o_proj & ln1 weights before training
            let ttt1_o_before = model.blocks[1]
                .ttt_time_mix
                .as_ref()
                .unwrap()
                .o_proj
                .weight
                .val()
                .into_data()
                .try_to_vec::<f32>()
                .unwrap();
            assert!(ttt1_o_before.iter().all(|&v| v == 0.0));
            let swa3_o_before = model.blocks[3]
                .swa_time_mix
                .as_ref()
                .unwrap()
                .o_proj
                .weight
                .val()
                .into_data()
                .try_to_vec::<f32>()
                .unwrap();
            assert!(swa3_o_before.iter().all(|&v| v == 0.0));
            let swa5_ln1_before = model.blocks[5]
                .ln1
                .gamma
                .val()
                .into_data()
                .try_to_vec::<f32>()
                .unwrap();

            let tokens = Tensor::<2, Int>::from_data(
                TensorData::new(
                    vec![
                        1i64, 7, 13, 4, 21, 9, 2, 18, 5, 11, 25, 6, 15, 29, 3, 19,
                    ],
                    [2, 8],
                ),
                &ad_dev,
            );
            let targets = Tensor::<2, Int>::from_data(
                TensorData::new(
                    vec![
                        7i64, 13, 4, 21, 9, 2, 18, 1, 11, 25, 6, 15, 29, 3, 19, 5,
                    ],
                    [2, 8],
                ),
                &ad_dev,
            );
            let loss_fn = burn::nn::loss::CrossEntropyLossConfig::new().init(&ad_dev);
            let mut optim = AdamWConfig::new().with_weight_decay(0.05).init();

            // Run 2 AdamW steps (Step 1 moves zero-init o_proj away from 0, Step 2 flows grads into q/k/v/ln1)
            for _step in 0..2 {
                let bw = model.forward_backward_checkpointed(tokens.clone(), 1.0, |logits| {
                    loss_fn.forward(logits.reshape([16, 32]), targets.clone().reshape([16]))
                });
                assert!(bw.loss.is_finite());
                model = optim.step(1e-2, model, bw.grads);
            }

            let max_diff = |a: &[f32], b: &[f32]| -> f32 {
                a.iter()
                    .zip(b.iter())
                    .map(|(x, y)| (x - y).abs())
                    .fold(0.0f32, f32::max)
            };

            // Assert ALL frozen layers have EXACT 0.0 weight diff (not even AdamW weight decay!)
            let embed_after = model
                .embed
                .weight
                .val()
                .into_data()
                .try_to_vec::<f32>()
                .unwrap();
            assert_eq!(
                max_diff(&embed_before, &embed_after),
                0.0,
                "frozen embed must have exact 0.0 diff (gc={use_gc})"
            );
            let blk0_r_after = model.blocks[0]
                .time_mix
                .as_ref()
                .unwrap()
                .r_proj_bit
                .as_ref()
                .unwrap()
                .weight
                .val()
                .into_data()
                .try_to_vec::<f32>()
                .unwrap();
            assert_eq!(
                max_diff(&blk0_r_before, &blk0_r_after),
                0.0,
                "frozen RWKV block 0 must have exact 0.0 diff (gc={use_gc})"
            );
            let blk1_ch_after = model.blocks[1]
                .channel_mix
                .v_proj
                .bit
                .as_ref()
                .unwrap()
                .weight
                .val()
                .into_data()
                .try_to_vec::<f32>()
                .unwrap();
            assert_eq!(
                max_diff(&blk1_ch_before, &blk1_ch_after),
                0.0,
                "frozen channel_mix in grafted block 1 must have exact 0.0 diff (gc={use_gc})"
            );
            let blk2_ln1_after = model.blocks[2]
                .ln1
                .gamma
                .val()
                .into_data()
                .try_to_vec::<f32>()
                .unwrap();
            assert_eq!(
                max_diff(&blk2_ln1_before, &blk2_ln1_after),
                0.0,
                "frozen RWKV block 2 ln1 must have exact 0.0 diff (gc={use_gc})"
            );

            // Assert grafted TTT & SWA + their ln1 STRICTLY updated (> 0)
            let ttt1_o_after = model.blocks[1]
                .ttt_time_mix
                .as_ref()
                .unwrap()
                .o_proj
                .weight
                .val()
                .into_data()
                .try_to_vec::<f32>()
                .unwrap();
            assert!(
                max_diff(&ttt1_o_before, &ttt1_o_after) > 0.0,
                "grafted TTT layer 1 o_proj must strictly update (gc={use_gc})"
            );
            let swa3_o_after = model.blocks[3]
                .swa_time_mix
                .as_ref()
                .unwrap()
                .o_proj
                .weight
                .val()
                .into_data()
                .try_to_vec::<f32>()
                .unwrap();
            assert!(
                max_diff(&swa3_o_before, &swa3_o_after) > 0.0,
                "grafted SWA layer 3 o_proj must strictly update (gc={use_gc})"
            );
            let swa5_ln1_after = model.blocks[5]
                .ln1
                .gamma
                .val()
                .into_data()
                .try_to_vec::<f32>()
                .unwrap();
            assert!(
                max_diff(&swa5_ln1_before, &swa5_ln1_after) > 0.0,
                "grafted SWA layer 5 ln1 must strictly update (gc={use_gc})"
            );

            // Unfreeze all layers and confirm zero frozen params remain
            let unfrozen = model.unfreeze_all_layers();
            let (t_all, f_all) = unfrozen.trainable_param_counts();
            assert_eq!(f_all, 0);
            assert_eq!(t_all, unfrozen.num_params());
        }
    }

    #[test]
    fn hybrid_snnp_v3_roundtrip_fast_packed_parity_state_bytes_and_cpu_profiler() {
        let device = test_device();
        let hybrid_cfg = HybridLayerConfig {
            ttt_layers: vec![1],
            swa_layers: vec![3],
            swa_window: 8,
            swa_q_heads: 4,
            swa_kv_heads: 2,
            rope_theta: 10_000.0,
            ttt_heads: 4,
            ttt_chunk_size: 1, // C=1 so full sequence forward also matches 1-step Sherman-Morrison!
            ttt_ridge_lambda: 1.0,
        };
        let cfg = SpikingRwkvConfig::new(64, 32, 4)
            .with_ffn_mult(2)
            .with_lif(LifConfig::default().with_max_spike_level(2))
            .with_bitlinear_all(true)
            .with_dynamic_decay(true)
            .with_decay_lora_rank(8)
            .with_tie_embeddings(true)
            .with_anchored_decay(true)
            .with_hybrid(hybrid_cfg);

        // 16 tokens > swa_window=8 to exercise SWA ring-buffer wraparound across all engines!
        let tokens: Vec<usize> = vec![3, 19, 7, 42, 11, 55, 2, 28, 61, 14, 9, 33, 47, 5, 22, 38];
        let model = deterministic_spiking_rwkv_away_from_threshold(
            &cfg,
            &tokens,
            0x544E_5003,
            1e-2,
            &device,
        );

        // Decay diagnostics must cleanly skip SWA/TTT layers and report only RWKV layers [0, 2]
        let diag_burn = model.decay_diagnostics();
        assert_eq!(diag_burn.layers.len(), 2);
        assert_eq!(diag_burn.layers[0].layer, 0);
        assert_eq!(diag_burn.layers[1].layer, 2);
        assert_eq!(diag_burn.total_channels, 2 * cfg.d_model);

        // Pack & save as SNNP0003
        let packed = model.into_packed_inference();
        assert_eq!(packed.decay_diagnostics(), diag_burn);

        let tmp_dir = std::env::temp_dir().join(format!(
            "snn_model_snnp_v3_test_{}",
            std::process::id()
        ));
        std::fs::create_dir_all(&tmp_dir).unwrap();
        let snnp_path = tmp_dir.join("hybrid_v3.snnp");
        packed.save_packed(&snnp_path).expect("save SNNP0003");

        let raw_bytes = std::fs::read(&snnp_path).unwrap();
        assert_eq!(&raw_bytes[..8], SNNP_MAGIC_V3);

        let reloaded = PackedSpikingRwkv::load_packed(&snnp_path).expect("load SNNP0003");
        assert_eq!(reloaded.config(), packed.config());
        assert_eq!(reloaded.decay_diagnostics(), diag_burn);
        assert_eq!(reloaded.memory_report(), packed.memory_report());

        let fast = reloaded.into_cpu_fast(2, false);
        assert_eq!(fast.decay_diagnostics(), diag_burn);

        // Verify exact O(1) PackedRwkvState::memory_bytes()
        // 2 RWKV layers: 2 * 3 * 32 * 4 = 768 B
        // 4 ChannelMix layers: 4 * (32 + 64) * 4 = 1536 B
        // 1 SWA layer (W=8, 2KV, hd=8, BF16): 2 * 8 * 2 * 8 * 2 = 512 B
        // 1 TTT layer (4H, hd=8, FP32): 4 * 8 * 8 * 4 = 1024 B
        let expected_state_bytes = 768 + 1536 + 512 + 1024;
        let mut st_burn = model.init_state(1, &device);
        let mut st_packed = packed.init_packed_state();
        let mut st_reloaded = reloaded.init_packed_state();
        let mut st_fast = fast.init_packed_state();
        assert_eq!(st_packed.memory_bytes(), expected_state_bytes);
        assert_eq!(st_reloaded.memory_bytes(), expected_state_bytes);
        assert_eq!(st_fast.memory_bytes(), expected_state_bytes);
        assert_eq!(packed.memory_report().state_bytes_o1, expected_state_bytes);

        let mut prof_packed = CpuProfileAccumulator::new();
        let mut prof_fast = CpuProfileAccumulator::new();
        let mut max_burn_vs_packed = 0.0f32;
        let mut max_packed_vs_reloaded = 0.0f32;
        let mut max_reloaded_vs_fast = 0.0f32;

        for &tok in &tokens {
            let t_in =
                Tensor::<1, Int>::from_data(TensorData::new(vec![tok as i64], [1]), &device);
            let burn_logits = model
                .forward_step(t_in, &mut st_burn)
                .logits
                .into_data()
                .try_to_vec::<f32>()
                .unwrap();
            let (packed_logits, _) =
                packed.forward_step_packed_profiled(tok, &mut st_packed, Some(&mut prof_packed));
            let (reloaded_logits, _) = reloaded.forward_step_packed(tok, &mut st_reloaded);
            let (fast_logits, _) =
                fast.forward_step_packed_profiled(tok, &mut st_fast, Some(&mut prof_fast));

            // O(1) state memory must remain strictly constant across all tokens including past W=8
            assert_eq!(st_fast.memory_bytes(), expected_state_bytes);

            for i in 0..cfg.vocab_size {
                max_burn_vs_packed = max_burn_vs_packed.max((burn_logits[i] - packed_logits[i]).abs());
                max_packed_vs_reloaded =
                    max_packed_vs_reloaded.max((packed_logits[i] - reloaded_logits[i]).abs());
                max_reloaded_vs_fast =
                    max_reloaded_vs_fast.max((reloaded_logits[i] - fast_logits[i]).abs());
            }
        }

        // Packed vs FastPacked must match tightly (< 1e-4)
        assert!(
            max_reloaded_vs_fast < 1e-4,
            "SNNP0003 Packed vs FastPacked max_diff = {max_reloaded_vs_fast:.6e} >= 1e-4"
        );
        // Burn FP32 vs Packed (BF16 SWA KV) & Packed vs SNNP0003 (BF16 SWA/TTT weights) must be close
        assert!(
            max_burn_vs_packed < 5e-2,
            "Burn vs Packed (BF16 SWA KV) max_diff = {max_burn_vs_packed:.6e}"
        );
        assert!(
            max_packed_vs_reloaded < 5e-2,
            "Packed vs SNNP0003 (BF16 weights) max_diff = {max_packed_vs_reloaded:.6e}"
        );

        // Verify --profile-cpu reports non-zero swa_us and ttt_us and formats them cleanly
        for (label, prof) in [("packed-hybrid", &prof_packed), ("fast-hybrid", &prof_fast)] {
            assert_eq!(prof.tokens, tokens.len());
            let mean = prof.mean_step();
            assert!(
                mean.swa_us > 0.0 && mean.swa_us.is_finite(),
                "{label}: expected swa_us > 0, got {}",
                mean.swa_us
            );
            assert!(
                mean.ttt_us > 0.0 && mean.ttt_us.is_finite(),
                "{label}: expected ttt_us > 0, got {}",
                mean.ttt_us
            );
            let table = prof.format_table(label);
            assert!(table.contains("SWA (GQA+RoPE)"), "{label} table missing SWA row:\n{table}");
            assert!(table.contains("TTT-Linear"), "{label} table missing TTT row:\n{table}");
        }

        let _ = std::fs::remove_file(&snnp_path);
        let _ = std::fs::remove_dir(&tmp_dir);
    }

    #[test]
    fn hybrid_safetensors_backward_compat_and_config_default() {
        let device = test_device();
        // Legacy JSON config without `hybrid` field must deserialize with hybrid disabled
        let legacy_json = r#"{"vocab_size":32,"d_model":37,"n_layers":2}"#;
        let cfg: SpikingRwkvConfig = serde_json::from_str(legacy_json).unwrap();
        assert!(!cfg.hybrid.is_enabled());
        cfg.validate(); // Must NOT fail even though d_model=37 is not divisible by default swa_q_heads=10!

        // Pure-RWKV model saves with exact `blocks.i.time_mix.*` keys and reloads cleanly
        let model = cfg.init(&device);
        let tmp_path = std::env::temp_dir().join(format!(
            "snn_model_hybrid_compat_{}.safetensors",
            std::process::id()
        ));
        let mut save_store = SafetensorsStore::from_file(&tmp_path);
        model.save_into(&mut save_store).unwrap();

        let raw = std::fs::read(&tmp_path).unwrap();
        let hlen = u64::from_le_bytes(raw[..8].try_into().unwrap()) as usize;
        let header = std::str::from_utf8(&raw[8..8 + hlen]).unwrap();
        assert!(header.contains("blocks.0.time_mix.time_decay_raw"));
        assert!(header.contains("blocks.1.time_mix.o_proj.bit.weight"));
        assert!(!header.contains("swa_time_mix"));
        assert!(!header.contains("ttt_time_mix"));

        let mut reloaded = cfg.init(&device);
        let mut load_store = SafetensorsStore::from_file(&tmp_path);
        reloaded.load_from(&mut load_store).unwrap();
        let _ = std::fs::remove_file(&tmp_path);
    }
}
