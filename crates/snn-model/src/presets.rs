//! Official TerSpike v2 model presets (`115m`, `500m`, `3b`) and zero-allocation
//! analytical training/inference VRAM estimation (`--dry-run-vram`).
//!
//! All presets enforce `d_model % 32 == 0` for BitPlane 32-channel `u32` packing
//! alignment and assume `v2_bpe16k.json` (`vocab_size = 16384`) with TerSpike v2
//! defaults (`bitlinear_all = true`, `dynamic_decay = true`, `anchored_decay = true`,
//! `tie_embeddings = true`, ISN `max_spike_level = 2`).

use std::fmt;
use std::str::FromStr;

use serde::{Deserialize, Serialize};
use snn_core::LifConfig;

use crate::{PrecisionMode, SpikingRwkvConfig};

/// Default vocabulary size for TerSpike v2 presets (`v2_bpe16k.json`).
pub const PRESET_VOCAB_SIZE: usize = 16_384;

/// Default ISN maximum spike level (`D = 2`) for TerSpike v2 presets.
pub const PRESET_MAX_SPIKE_LEVEL: u32 = 2;

/// BitPlane channel packing alignment requirement (`32` channels per `u32` word).
pub const BITPLANE_CHANNEL_ALIGN: usize = 32;

const GIB: f64 = 1024.0 * 1024.0 * 1024.0;
const MIB: f64 = 1024.0 * 1024.0;
const KIB: f64 = 1024.0;

/// Official TerSpike v2 scaling presets.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "lowercase")]
pub enum ModelPreset {
    /// TerSpike v2 115M (exact 105.9M tied / 118.5M untied): `d_model=768, n_layers=12, ffn_mult=4`.
    #[serde(rename = "115m")]
    P115m,
    /// TerSpike v2 500M (exact 493.5M tied / 514.4M untied): `d_model=1280, n_layers=22, ffn_mult=4`.
    #[serde(rename = "500m")]
    P500m,
    /// TerSpike v2 3B (exact 2.96B tied / 3.00B untied): `d_model=2560, n_layers=34, ffn_mult=4`.
    #[serde(rename = "3b")]
    P3b,
}

impl ModelPreset {
    /// All official presets in ascending parameter-count order.
    pub const ALL: [ModelPreset; 3] = [ModelPreset::P115m, ModelPreset::P500m, ModelPreset::P3b];

    /// Short canonical lowercase identifier (`"115m"`, `"500m"`, or `"3b"`).
    #[inline]
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::P115m => "115m",
            Self::P500m => "500m",
            Self::P3b => "3b",
        }
    }

    /// Parses `"115m"`, `"500m"`, or `"3b"` (case-insensitive, trimmed).
    pub fn parse(s: &str) -> Option<Self> {
        match s.trim().to_ascii_lowercase().as_str() {
            "115m" => Some(Self::P115m),
            "500m" => Some(Self::P500m),
            "3b" => Some(Self::P3b),
            _ => None,
        }
    }

    /// Returns the full architectural & recommended training specification for this preset.
    pub const fn spec(self) -> ModelPresetSpec {
        match self {
            Self::P115m => ModelPresetSpec {
                preset: Self::P115m,
                name: "115m",
                display_name: "TerSpike v2 115M (105.9M tied)",
                vocab_size: PRESET_VOCAB_SIZE,
                d_model: 768,
                n_layers: 12,
                ffn_mult: 4,
                decay_lora_rank: 64,
                max_spike_level: PRESET_MAX_SPIKE_LEVEL,
                tie_embeddings: true,
                use_bitlinear_v_proj: true,
                use_bitlinear_o_proj: true,
                use_bitlinear_all: true,
                use_dynamic_decay: true,
                anchored_decay: true,
                default_batch_size: 8,
                default_seq_len: 512,
            },
            Self::P500m => ModelPresetSpec {
                preset: Self::P500m,
                name: "500m",
                display_name: "TerSpike v2 500M (493.5M tied)",
                vocab_size: PRESET_VOCAB_SIZE,
                d_model: 1280,
                n_layers: 22,
                ffn_mult: 4,
                decay_lora_rank: 64,
                max_spike_level: PRESET_MAX_SPIKE_LEVEL,
                tie_embeddings: true,
                use_bitlinear_v_proj: true,
                use_bitlinear_o_proj: true,
                use_bitlinear_all: true,
                use_dynamic_decay: true,
                anchored_decay: true,
                default_batch_size: 4,
                default_seq_len: 1024,
            },
            Self::P3b => ModelPresetSpec {
                preset: Self::P3b,
                name: "3b",
                display_name: "TerSpike v2 3B (2.96B tied)",
                vocab_size: PRESET_VOCAB_SIZE,
                d_model: 2560,
                n_layers: 34,
                ffn_mult: 4,
                decay_lora_rank: 128,
                max_spike_level: PRESET_MAX_SPIKE_LEVEL,
                tie_embeddings: true,
                use_bitlinear_v_proj: true,
                use_bitlinear_o_proj: true,
                use_bitlinear_all: true,
                use_dynamic_decay: true,
                anchored_decay: true,
                default_batch_size: 1,
                default_seq_len: 1024,
            },
        }
    }

    /// Builds a [`SpikingRwkvConfig`] from this preset with official TerSpike v2 defaults.
    pub fn to_config(self) -> SpikingRwkvConfig {
        self.spec().to_config()
    }
}

impl fmt::Display for ModelPreset {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(self.as_str())
    }
}

impl FromStr for ModelPreset {
    type Err = String;

    fn from_str(s: &str) -> Result<Self, Self::Err> {
        Self::parse(s).ok_or_else(|| {
            format!("unknown model preset '{s}' (expected one of: 115m, 500m, 3b)")
        })
    }
}

/// Complete architectural specification for an official [`ModelPreset`].
#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct ModelPresetSpec {
    /// Preset enum variant.
    pub preset: ModelPreset,
    /// Short lowercase preset name (`"115m"`, `"500m"`, `"3b"`).
    pub name: &'static str,
    /// Human-readable display label.
    pub display_name: &'static str,
    /// Default vocabulary size (`16384` for `v2_bpe16k.json`).
    pub vocab_size: usize,
    /// Model hidden dimension `d_model` (strictly divisible by 32 for BitPlane packing).
    pub d_model: usize,
    /// Number of residual Spiking-RWKV blocks.
    pub n_layers: usize,
    /// ChannelMix FFN expansion multiplier (`d_ffn = ffn_mult * d_model`).
    pub ffn_mult: usize,
    /// RWKV-6 dynamic decay LoRA bottleneck rank.
    pub decay_lora_rank: usize,
    /// ISN maximum integer spike level (`D = 2`).
    pub max_spike_level: u32,
    /// Tie `embed` and `lm_head` weights.
    pub tie_embeddings: bool,
    /// Enable ternary `BitLinear` on ChannelMix `v_proj`.
    pub use_bitlinear_v_proj: bool,
    /// Enable ternary `BitLinear` on TimeMix `o_proj`.
    pub use_bitlinear_o_proj: bool,
    /// Enable full-block `Int8BitLinear` on continuous block projections.
    pub use_bitlinear_all: bool,
    /// Enable RWKV-6 data-dependent dynamic decay LoRA.
    pub use_dynamic_decay: bool,
    /// Enable Fixed-Anchor Multiscale Decay (`anchored_decay`).
    pub anchored_decay: bool,
    /// Recommended default micro-batch size for this scale.
    pub default_batch_size: usize,
    /// Recommended default training sequence length for this scale.
    pub default_seq_len: usize,
}

impl ModelPresetSpec {
    /// Converts this preset specification into a [`SpikingRwkvConfig`].
    pub fn to_config(&self) -> SpikingRwkvConfig {
        let lif = LifConfig::default().with_max_spike_level(self.max_spike_level);
        SpikingRwkvConfig::new(self.vocab_size, self.d_model, self.n_layers)
            .with_ffn_mult(self.ffn_mult)
            .with_lif(lif)
            .with_bitlinear_v_proj(self.use_bitlinear_v_proj)
            .with_bitlinear_o_proj(self.use_bitlinear_o_proj)
            .with_bitlinear_all(self.use_bitlinear_all)
            .with_dynamic_decay(self.use_dynamic_decay)
            .with_decay_lora_rank(self.decay_lora_rank)
            .with_tie_embeddings(self.tie_embeddings)
            .with_anchored_decay(self.anchored_decay)
    }

    /// Returns `true` when `d_model` satisfies the BitPlane 32-channel alignment requirement.
    #[inline]
    pub const fn is_bitplane_aligned(&self) -> bool {
        self.d_model > 0 && self.d_model.is_multiple_of(BITPLANE_CHANNEL_ALIGN)
    }
}

/// Exact analytical parameter breakdown matching [`crate::SpikingRwkv::num_params`].
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct ParamBreakdown {
    /// Total learnable scalar parameters across the entire model.
    pub total_params: u64,
    /// Token embedding table parameters (`vocab_size * d_model`).
    pub embedding_params: u64,
    /// Separate LM head parameters (`0` when `tie_embeddings == true`, else `d_model * vocab_size`).
    pub lm_head_params: u64,
    /// Spike-input ternary [`crate::BitLinear`] parameters (`o_proj`, `v_proj`).
    pub ternary_spike_bitlinear_params: u64,
    /// Continuous-input INT8-activation ternary [`crate::Int8BitLinear`] parameters
    /// (`TimeMix::{r,k,v}_proj`, `ChannelMix::{k,r}_proj`).
    pub ternary_int8_bitlinear_params: u64,
    /// Total ternary-quantized parameters (`ternary_spike_bitlinear_params + ternary_int8_bitlinear_params`).
    pub ternary_total_params: u64,
    /// LayerNorm (`ln1`, `ln2`, `ln_out`) scalar parameters (`(4 * n_layers + 2) * d_model`).
    pub layernorm_params: u64,
    /// Per-channel decay and token-shift mixing parameters (`(6 + dynamic_decay) * n_layers * d_model`).
    pub decay_and_mix_params: u64,
    /// Dynamic decay LoRA projection parameters (`2 * n_layers * d_model * decay_lora_rank`).
    pub dynamic_decay_lora_params: u64,
    /// Non-ternary dense block projection parameters (non-zero when `use_dense_baseline` or
    /// partial BitLinear ablations are active).
    pub dense_block_proj_params: u64,
    /// Total continuous non-embedding, non-LM-head, non-ternary parameters
    /// (`layernorm_params + decay_and_mix_params + dynamic_decay_lora_params + dense_block_proj_params`).
    pub continuous_params: u64,
    /// Number of ternary projection matrices (each stores 1 FP32 `gamma` scale in `.snnp`).
    pub num_ternary_projections: u64,
}

impl ParamBreakdown {
    /// Fraction of total parameters that are ternary-quantized in `[0.0, 1.0]`.
    pub fn ternary_ratio(&self) -> f64 {
        if self.total_params == 0 {
            0.0
        } else {
            (self.ternary_total_params as f64) / (self.total_params as f64)
        }
    }

    /// Combined embedding + optional untied LM head parameters.
    #[inline]
    pub const fn embed_and_head_params(&self) -> u64 {
        self.embedding_params.saturating_add(self.lm_head_params)
    }
}

/// Fast training and 8-bit optimizer analytical VRAM options (`--train-fast`, `--optim-8bit`,
/// `--ce-chunk-tokens`).
#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct FastVramOptions {
    /// Enables `--train-fast` (`StepWeightCache` 1 B/param `i8` ternary weight cache + Chunked Fused CE).
    pub train_fast: bool,
    /// Enables `--optim-8bit` (Blockwise 8-bit AdamW with 128-elem blocks: `256 + 8` bytes/block ≈ `2.0625 B/param`, FP32 master weights).
    pub optim_8bit: bool,
    /// Chunk token count `C` for Chunked Fused `Linear + CrossEntropy` (default `1024`).
    pub ce_chunk_tokens: usize,
}

impl Default for FastVramOptions {
    fn default() -> Self {
        Self {
            train_fast: false,
            optim_8bit: false,
            ce_chunk_tokens: 1024,
        }
    }
}

/// Official TerSpike v2 7B reference configuration (`d_model = 4096, n_layers = 32,
/// ffn_mult = 4, vocab_size = 16384`, `tie_embeddings = true`, `use_bitlinear_all = true`,
/// `use_dynamic_decay = true`, `anchored_decay = true`, `mixed_precision_bf16 = true`,
/// `grad_checkpoint = true` ≈ `6.99B` ternary / `7.06B` total parameters).
pub fn reference_7b_config() -> SpikingRwkvConfig {
    let lif = LifConfig::default().with_max_spike_level(PRESET_MAX_SPIKE_LEVEL);
    SpikingRwkvConfig::new(PRESET_VOCAB_SIZE, 4096, 32)
        .with_ffn_mult(4)
        .with_lif(lif)
        .with_bitlinear_v_proj(true)
        .with_bitlinear_o_proj(true)
        .with_bitlinear_all(true)
        .with_dynamic_decay(true)
        .with_anchored_decay(true)
        .with_tie_embeddings(true)
        .with_mixed_precision_bf16(true)
        .with_grad_checkpoint(true)
}

/// Static training VRAM breakdown (master weights, gradients, AdamW moments, BF16 cast weights).
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct TrainingStaticVram {
    /// FP32 master weights (`4 B/param` — always FP32 to prevent BitNet Stuck Weights).
    pub fp32_master_weights_bytes: u64,
    /// FP32 parameter gradients (`4 B/param`).
    pub fp32_gradients_bytes: u64,
    /// FP32 AdamW first and second moments `m` & `v` (`8 B/param`).
    pub fp32_adamw_moments_bytes: u64,
    /// Optional BF16 working/cast weight copies during mixed-precision forward/backward (`2 B/param`
    /// when `--bf16` is active, `0` in pure FP32).
    pub bf16_working_weights_bytes: u64,
    /// Total static training VRAM (`master + grads + adamw + bf16_working`).
    pub total_static_bytes: u64,
}

/// Training activation VRAM breakdown for `(batch_size, seq_len, grad_checkpoint, precision)`.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct TrainingActivationVram {
    /// Estimated activation memory of a single residual block (in bytes).
    pub per_block_bytes: u64,
    /// Saved residual checkpoint boundary tensors (`[B, T, d_model]` per layer when
    /// `grad_checkpoint == true`, else `0`).
    pub checkpoint_boundaries_bytes: u64,
    /// Active residual block activations (`n_layers * per_block_bytes` without checkpointing,
    /// or `2 * per_block_bytes` active forward/backward recomputation window with checkpointing).
    pub block_activations_bytes: u64,
    /// Final LayerNorm + FP32 logits & CrossEntropy/softmax buffers (`[B, T, vocab_size]`).
    pub logits_and_loss_bytes: u64,
    /// Total estimated activation VRAM (`boundaries + block_activations + logits_and_loss`).
    pub total_activation_bytes: u64,
}

/// Inference `.snnp` storage and `O(1)` recurrent state footprint breakdown.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct InferenceFootprint {
    /// Packed 2-bit BitPlane ternary weights (`pos_masks` + `neg_masks`).
    pub packed_ternary_bytes: u64,
    /// Per-layer FP32 AbsMean `gamma` scales (`4 bytes * num_ternary_projections`).
    pub ternary_scales_bytes: u64,
    /// Embedding (+ untied LM head) size stored in FP32 (current `SNNP0002` disk format).
    pub embed_and_head_fp32_bytes: u64,
    /// Embedding (+ untied LM head) size if stored in BF16/FP16 (`2 B/param`).
    pub embed_and_head_bf16_bytes: u64,
    /// Continuous non-embedding parameters (LayerNorms, LoRA decay, token-mix, dense projs) in FP32.
    pub continuous_fp32_bytes: u64,
    /// Total `.snnp` inference footprint with FP32 embeddings (exact current `SNNP0002` weight payload).
    pub snnp_total_fp32_embed_bytes: u64,
    /// Total `.snnp` inference footprint with BF16/FP16 embeddings.
    pub snnp_total_bf16_embed_bytes: u64,
    /// Equivalent unquantized FP32 model weight size (`total_params * 4`).
    pub fp32_equivalent_bytes: u64,
    /// Exact `O(1)` recurrent [`crate::RwkvState`] bytes for batch size 1:
    /// `n_layers * (4 * d_model + d_ffn) * 4` (`time_state`, `time_lif_v`, `time_prev_x`,
    /// `channel_prev_x`, `channel_lif_v`).
    pub rwkv_state_o1_bytes: u64,
    /// Breakdown of `time_state` across all layers (`n_layers * d_model * 4`).
    pub state_time_bytes: u64,
    /// Breakdown of token-shift caches (`time_prev_x` + `channel_prev_x` = `2 * n_layers * d_model * 4`).
    pub state_token_shift_bytes: u64,
    /// Breakdown of LIF membrane potentials (`time_lif_v` + `channel_lif_v`).
    pub state_lif_membrane_bytes: u64,
    /// Breakdown of grafted SWA ring-buffer KV cache (`2 * n_swa * W * n_kv_heads * head_dim * 2B`, BF16).
    #[serde(default)]
    pub state_swa_kv_bytes: u64,
    /// Breakdown of grafted TTT-Linear fast weights (`n_ttt * n_heads * head_dim^2 * 4B`, FP32).
    #[serde(default)]
    pub state_ttt_fast_w_bytes: u64,
}

impl InferenceFootprint {
    /// Compression ratio of `SNNP0002` (FP32 embed) relative to all-FP32 weights.
    pub fn compression_ratio_fp32_embed(&self) -> f64 {
        if self.snnp_total_fp32_embed_bytes == 0 {
            1.0
        } else {
            (self.fp32_equivalent_bytes as f64) / (self.snnp_total_fp32_embed_bytes as f64)
        }
    }

    /// Compression ratio of `.snnp` with BF16/FP16 embeddings relative to all-FP32 weights.
    pub fn compression_ratio_bf16_embed(&self) -> f64 {
        if self.snnp_total_bf16_embed_bytes == 0 {
            1.0
        } else {
            (self.fp32_equivalent_bytes as f64) / (self.snnp_total_bf16_embed_bytes as f64)
        }
    }
}

/// Target GPU feasibility classification for training.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub enum GpuFitStatus {
    /// Fits directly with the currently selected flags (`batch_size`, `seq_len`, `bf16`, `grad_checkpoint`).
    Ok,
    /// Exceeds VRAM as configured, but fits once `--grad-checkpoint` is enabled.
    OkWithGradCheckpoint,
    /// Exceeds VRAM as configured, but fits with `--bf16 --grad-checkpoint`.
    OkWithBf16AndGradCheckpoint,
    /// Fits on a single GPU only by also reducing micro-batch size to `bs=1` with `--bf16 --grad-checkpoint`.
    OkWithSmallerBatch,
    /// Static weights/optimizer + minimal activations exceed single-GPU VRAM; requires multi-GPU / ZeRO / offload.
    ImpossibleSingleGpu,
}

impl GpuFitStatus {
    /// Concise Japanese/technical verdict label matching `--dry-run-vram` table conventions.
    #[inline]
    pub const fn label(self) -> &'static str {
        match self {
            Self::Ok => "OK",
            Self::OkWithGradCheckpoint => "OK (要 --grad-checkpoint)",
            Self::OkWithBf16AndGradCheckpoint => "OK (要 --bf16 --grad-checkpoint)",
            Self::OkWithSmallerBatch => "OK (要 bs=1 + --bf16 --grad-checkpoint)",
            Self::ImpossibleSingleGpu => "単一GPU不可",
        }
    }

    /// Returns `true` if the current configuration fits directly without flag changes.
    #[inline]
    pub const fn fits_as_configured(self) -> bool {
        matches!(self, Self::Ok)
    }

    /// Returns `true` if trainable on this single GPU (either as configured or with GC/BF16/bs=1).
    #[inline]
    pub const fn fits_single_gpu(self) -> bool {
        !matches!(self, Self::ImpossibleSingleGpu)
    }
}

/// Feasibility verdict for one target GPU tier.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct TargetGpuVerdict {
    /// Display name of the GPU (e.g. `"RTX 5060 Ti (16 GB)"`).
    pub gpu_name: String,
    /// Nominal VRAM capacity in GiB (`16`, `24`, `40`, `80`).
    pub capacity_gib: u64,
    /// Practical usable VRAM budget in bytes (accounting for driver/OS/Colab reservation).
    pub usable_bytes: u64,
    /// Feasibility verdict status.
    pub status: GpuFitStatus,
    /// Estimated total VRAM with current settings (bytes).
    pub current_vram_bytes: u64,
    /// Estimated total VRAM with `--grad-checkpoint` enabled on current settings (bytes).
    pub with_grad_checkpoint_vram_bytes: u64,
    /// Estimated minimum single-GPU VRAM (`bs=1`, `--bf16`, `--grad-checkpoint`, current `seq_len`).
    pub min_single_gpu_vram_bytes: u64,
    /// Actionable explanatory note (headroom or required adjustment).
    pub note: String,
}

/// Complete zero-allocation analytical memory report returned by [`estimate_memory`].
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct VramEstimate {
    /// Optional preset name if selected (`"115m"`, `"500m"`, `"3b"`).
    pub preset: Option<ModelPreset>,
    /// Model configuration evaluated.
    pub config: SpikingRwkvConfig,
    /// Micro-batch size evaluated.
    pub batch_size: usize,
    /// Sequence length evaluated.
    pub seq_len: usize,
    /// Exact parameter breakdown.
    pub params: ParamBreakdown,
    /// Static training VRAM breakdown.
    pub training_static: TrainingStaticVram,
    /// Dynamic activation VRAM breakdown.
    pub training_activations: TrainingActivationVram,
    /// Estimated CUDA/CubeCL context, cuBLAS workspace, and allocator fragmentation overhead.
    pub runtime_overhead_bytes: u64,
    /// Total estimated training VRAM (`static + activations + runtime_overhead`).
    pub total_training_vram_bytes: u64,
    /// Inference `.snnp` and `O(1)` state footprint breakdown.
    pub inference: InferenceFootprint,
    /// Target GPU feasibility table (`16 GB`, `24 GB`, `40 GB`, `80 GB`).
    pub gpu_verdicts: Vec<TargetGpuVerdict>,
}

/// Computes the exact analytical [`ParamBreakdown`] for `config` without allocating any tensors.
///
/// Guaranteed to match [`crate::SpikingRwkv::num_params`] identically for every combination of
/// `tie_embeddings`, `use_bitlinear_all`, `use_bitlinear_v_proj`, `use_bitlinear_o_proj`,
/// `use_dynamic_decay`, `anchored_decay`, and `use_dense_baseline`.
pub fn count_parameters(config: &SpikingRwkvConfig) -> ParamBreakdown {
    config.validate();

    let d = config.d_model as u64;
    let sum_d_ffn: u64 = (0..config.n_layers)
        .map(|i| config.d_ffn_for_layer(i) as u64)
        .sum();
    let v = config.vocab_size as u64;
    let l = config.n_layers as u64;

    let n_swa = config.hybrid.swa_layers.len() as u64;
    let n_ttt = config.hybrid.ttt_layers.len() as u64;
    let n_rwkv = l.saturating_sub(n_swa.saturating_add(n_ttt));

    let embedding_params = v.saturating_mul(d);
    let lm_head_params = if config.tie_embeddings {
        0
    } else {
        d.saturating_mul(v)
    };

    // LayerNorm: ln1 (2d) + ln2 (2d) per layer + ln_out (2d) + ttt_norm (2d per TTT layer)
    let layernorm_params = l
        .saturating_mul(4u64.saturating_mul(d))
        .saturating_add(2u64.saturating_mul(d))
        .saturating_add(n_ttt.saturating_mul(2u64.saturating_mul(d)));

    // Per-layer non-LN scalar vectors:
    // ChannelMix (all L layers): chan_mix_{k,r} (2d)
    // RWKV TimeMix (n_rwkv layers): time_decay_raw (d) + time_mix_{r,k,v} (3d) [+ time_mix_w (d)]
    let rwkv_tm_mix = if config.use_dynamic_decay {
        5u64.saturating_mul(d)
    } else {
        4u64.saturating_mul(d)
    };
    let decay_and_mix_params = l
        .saturating_mul(2u64.saturating_mul(d))
        .saturating_add(n_rwkv.saturating_mul(rwkv_tm_mix));

    // Dynamic decay LoRA (RWKV layers only): decay_w1 (d * r) + decay_w2 (r * d) per layer
    let dynamic_decay_lora_params = if config.use_dynamic_decay {
        let r = config.decay_lora_rank as u64;
        n_rwkv.saturating_mul(2u64.saturating_mul(d).saturating_mul(r))
    } else {
        0
    };

    // Block projection parameter sizes (all bias=false):
    let o_proj_params = d.saturating_mul(d);
    let sum_v_proj_ch_params = sum_d_ffn.saturating_mul(d);
    let tm_rkv_params = 3u64.saturating_mul(d).saturating_mul(d);
    let sum_ch_k_params = d.saturating_mul(sum_d_ffn);
    let sum_ch_r_params = l.saturating_mul(d.saturating_mul(d));
    let sum_ch_cont_proj_params = sum_ch_k_params.saturating_add(sum_ch_r_params);

    let mut rwkv_tm_spike_ternary = 0u64;
    let mut rwkv_tm_int8_ternary = 0u64;
    let mut rwkv_tm_dense_proj = 0u64;
    let mut rwkv_tm_ternary_projs = 0u64;

    let mut total_ch_spike_ternary = 0u64;
    let mut total_ch_int8_ternary = 0u64;
    let mut total_ch_dense_proj = 0u64;
    let mut ch_ternary_projs = 0u64;

    if config.use_dense_baseline {
        rwkv_tm_dense_proj = o_proj_params.saturating_add(tm_rkv_params);
        total_ch_dense_proj = sum_v_proj_ch_params.saturating_add(sum_ch_cont_proj_params);
    } else {
        if config.use_bitlinear_o_proj {
            rwkv_tm_spike_ternary = rwkv_tm_spike_ternary.saturating_add(o_proj_params);
            rwkv_tm_ternary_projs += 1;
        } else {
            rwkv_tm_dense_proj = rwkv_tm_dense_proj.saturating_add(o_proj_params);
        }

        if config.use_bitlinear_v_proj {
            total_ch_spike_ternary = total_ch_spike_ternary.saturating_add(sum_v_proj_ch_params);
            ch_ternary_projs += 1;
        } else {
            total_ch_dense_proj = total_ch_dense_proj.saturating_add(sum_v_proj_ch_params);
        }

        if config.use_bitlinear_all {
            rwkv_tm_int8_ternary = rwkv_tm_int8_ternary.saturating_add(tm_rkv_params);
            rwkv_tm_ternary_projs += 3;
            total_ch_int8_ternary = total_ch_int8_ternary.saturating_add(sum_ch_cont_proj_params);
            ch_ternary_projs += 2;
        } else {
            rwkv_tm_dense_proj = rwkv_tm_dense_proj.saturating_add(tm_rkv_params);
            total_ch_dense_proj = total_ch_dense_proj.saturating_add(sum_ch_cont_proj_params);
        }
    }

    // Grafted SWA & TTT continuous projection / meta-weight params
    let swa_proj_params = if n_swa > 0 {
        let hd = d / (config.hybrid.swa_q_heads as u64);
        let kv_dim = (config.hybrid.swa_kv_heads as u64).saturating_mul(hd);
        let per_swa = 2u64
            .saturating_mul(d)
            .saturating_mul(d)
            .saturating_add(2u64.saturating_mul(d).saturating_mul(kv_dim));
        n_swa.saturating_mul(per_swa)
    } else {
        0
    };
    let ttt_proj_and_winit_params = if n_ttt > 0 {
        let h = config.hybrid.ttt_heads as u64;
        let hd = d / h;
        let per_ttt = 4u64
            .saturating_mul(d)
            .saturating_mul(d)
            .saturating_add(d.saturating_mul(h))
            .saturating_add(h.saturating_mul(hd).saturating_mul(hd));
        n_ttt.saturating_mul(per_ttt)
    } else {
        0
    };

    let ternary_spike_bitlinear_params = n_rwkv
        .saturating_mul(rwkv_tm_spike_ternary)
        .saturating_add(total_ch_spike_ternary);
    let ternary_int8_bitlinear_params = n_rwkv
        .saturating_mul(rwkv_tm_int8_ternary)
        .saturating_add(total_ch_int8_ternary);
    let ternary_total_params =
        ternary_spike_bitlinear_params.saturating_add(ternary_int8_bitlinear_params);
    let dense_block_proj_params = n_rwkv
        .saturating_mul(rwkv_tm_dense_proj)
        .saturating_add(total_ch_dense_proj)
        .saturating_add(swa_proj_params)
        .saturating_add(ttt_proj_and_winit_params);
    let num_ternary_projections = n_rwkv
        .saturating_mul(rwkv_tm_ternary_projs)
        .saturating_add(l.saturating_mul(ch_ternary_projs));

    let continuous_params = layernorm_params
        .saturating_add(decay_and_mix_params)
        .saturating_add(dynamic_decay_lora_params)
        .saturating_add(dense_block_proj_params);

    let total_params = embedding_params
        .saturating_add(lm_head_params)
        .saturating_add(ternary_total_params)
        .saturating_add(continuous_params);

    ParamBreakdown {
        total_params,
        embedding_params,
        lm_head_params,
        ternary_spike_bitlinear_params,
        ternary_int8_bitlinear_params,
        ternary_total_params,
        layernorm_params,
        decay_and_mix_params,
        dynamic_decay_lora_params,
        dense_block_proj_params,
        continuous_params,
        num_ternary_projections,
    }
}

fn estimate_static_vram_with_fast(
    params: &ParamBreakdown,
    bf16: bool,
    fast: FastVramOptions,
) -> TrainingStaticVram {
    let fp32_master_weights_bytes = params.total_params.saturating_mul(4);
    let fp32_gradients_bytes = params.total_params.saturating_mul(4);
    let fp32_adamw_moments_bytes = if fast.optim_8bit {
        params
            .total_params
            .div_ceil(128)
            .saturating_mul(256 + 8)
    } else {
        params.total_params.saturating_mul(8)
    };
    let bf16_working_weights_bytes = if fast.train_fast {
        let non_ternary = params
            .total_params
            .saturating_sub(params.ternary_total_params);
        let non_ternary_working = if bf16 {
            non_ternary.saturating_mul(2)
        } else {
            0
        };
        let step_weight_cache_bytes = params
            .ternary_total_params
            .saturating_add(params.num_ternary_projections.saturating_mul(8));
        non_ternary_working.saturating_add(step_weight_cache_bytes)
    } else if bf16 {
        params.total_params.saturating_mul(2)
    } else {
        0
    };
    let total_static_bytes = fp32_master_weights_bytes
        .saturating_add(fp32_gradients_bytes)
        .saturating_add(fp32_adamw_moments_bytes)
        .saturating_add(bf16_working_weights_bytes);

    TrainingStaticVram {
        fp32_master_weights_bytes,
        fp32_gradients_bytes,
        fp32_adamw_moments_bytes,
        bf16_working_weights_bytes,
        total_static_bytes,
    }
}

fn estimate_activation_vram_with_fast(
    config: &SpikingRwkvConfig,
    batch_size: usize,
    seq_len: usize,
    fast: FastVramOptions,
) -> TrainingActivationVram {
    let bt = (batch_size as u64).saturating_mul(seq_len as u64);
    let d = config.d_model as u64;
    let max_d_ffn = config.max_d_ffn() as u64;
    let v = config.vocab_size as u64;
    let l = config.n_layers as u64;

    let compute_elem_bytes: u64 = if config.mixed_precision_bf16 { 2 } else { 4 };

    // Per-block saved autodiff activations in compute dtype (BF16 or FP32):
    // - TimeMix: token shifts, r/k/v/sigmoid(r), LIF (v_pre, spikes) or silu, o_proj, gate -> 11*d
    // - ChannelMix: ln2/shifts, r_proj/sigmoid(r), v_proj -> 7*d, plus k_proj + LIF (v_pre, spikes) -> 3*d_ffn
    // - Dynamic decay LoRA: tanh(x_w @ w1) [B,T,r] + w_dyn [B,T,d]
    // - Full-block Int8BitLinear: quantized activation intermediates for r/k/v (3*d)
    let fp32_elems_per_tok = 4u64.saturating_mul(d);
    let block_bytes_for = |d_ffn_l: u64| -> u64 {
        let mut compute_elems_per_tok = 18u64
            .saturating_mul(d)
            .saturating_add(3u64.saturating_mul(d_ffn_l));
        if config.use_dynamic_decay {
            compute_elems_per_tok = compute_elems_per_tok
                .saturating_add(d)
                .saturating_add(config.decay_lora_rank as u64);
        }
        if !config.use_dense_baseline && config.use_bitlinear_all {
            compute_elems_per_tok = compute_elems_per_tok.saturating_add(3u64.saturating_mul(d));
        }
        bt.saturating_mul(
            compute_elems_per_tok
                .saturating_mul(compute_elem_bytes)
                .saturating_add(fp32_elems_per_tok.saturating_mul(4)),
        )
    };

    let per_block_bytes = block_bytes_for(max_d_ffn);

    // Optional hybrid SWA attention score/softmax matrix `[B, n_q_heads, T, T]` (FP32)
    let swa_extra_per_block = if !config.hybrid.swa_layers.is_empty() {
        let t = seq_len as u64;
        (batch_size as u64)
            .saturating_mul(config.hybrid.swa_q_heads as u64)
            .saturating_mul(t)
            .saturating_mul(t)
            .saturating_mul(8) // scores + softmax probs in FP32
    } else {
        0
    };
    let max_block_bytes = per_block_bytes.saturating_add(swa_extra_per_block);

    let (checkpoint_boundaries_bytes, block_activations_bytes) = if config.grad_checkpoint {
        // Store 1 residual input tensor [B, T, d_model] per block boundary,
        // and keep at most ~2 blocks' activations live during forward/backward recomputation.
        let boundaries = l
            .saturating_mul(bt)
            .saturating_mul(d)
            .saturating_mul(compute_elem_bytes);
        let active_blocks = l.min(2).saturating_mul(max_block_bytes);
        (boundaries, active_blocks)
    } else {
        let n_swa = config.hybrid.swa_layers.len() as u64;
        let sum_block_bytes: u64 = (0..config.n_layers)
            .map(|i| block_bytes_for(config.d_ffn_for_layer(i) as u64))
            .sum();
        let total_blocks = sum_block_bytes.saturating_add(n_swa.saturating_mul(swa_extra_per_block));
        (0, total_blocks)
    };

    // Final LayerNorm [B, T, d_model] (FP32) + FP32 logits & softmax/CrossEntropy grad buffer (2 * [tokens, V] * 4B)
    let ln_out_bytes = bt.saturating_mul(d).saturating_mul(4);
    let logits_tokens = if fast.train_fast {
        bt.min((fast.ce_chunk_tokens.max(1)) as u64)
    } else {
        bt
    };
    let logits_bytes = logits_tokens.saturating_mul(v).saturating_mul(8);
    let logits_and_loss_bytes = ln_out_bytes.saturating_add(logits_bytes);

    let total_activation_bytes = checkpoint_boundaries_bytes
        .saturating_add(block_activations_bytes)
        .saturating_add(logits_and_loss_bytes);

    TrainingActivationVram {
        per_block_bytes,
        checkpoint_boundaries_bytes,
        block_activations_bytes,
        logits_and_loss_bytes,
        total_activation_bytes,
    }
}

fn estimate_runtime_overhead(static_bytes: u64, activation_bytes: u64) -> u64 {
    // Base CUDA/CubeCL context + kernel workspace (~768 MiB) + ~5% allocator fragmentation margin.
    const BASE_CONTEXT_BYTES: u64 = 768 * 1024 * 1024;
    let payload = static_bytes.saturating_add(activation_bytes);
    BASE_CONTEXT_BYTES.saturating_add(payload / 20)
}

fn estimate_total_training_vram_with_fast(
    config: &SpikingRwkvConfig,
    params: &ParamBreakdown,
    batch_size: usize,
    seq_len: usize,
    fast: FastVramOptions,
) -> (TrainingStaticVram, TrainingActivationVram, u64, u64) {
    let static_vram = estimate_static_vram_with_fast(params, config.mixed_precision_bf16, fast);
    let act_vram = estimate_activation_vram_with_fast(config, batch_size, seq_len, fast);
    let overhead = estimate_runtime_overhead(
        static_vram.total_static_bytes,
        act_vram.total_activation_bytes,
    );
    let total = static_vram
        .total_static_bytes
        .saturating_add(act_vram.total_activation_bytes)
        .saturating_add(overhead);
    (static_vram, act_vram, overhead, total)
}

fn estimate_inference_footprint(
    config: &SpikingRwkvConfig,
    params: &ParamBreakdown,
) -> InferenceFootprint {
    let d = config.d_model as u64;
    let widths: Vec<u64> = (0..config.n_layers)
        .map(|i| config.d_ffn_for_layer(i) as u64)
        .collect();
    let sum_d_ffn: u64 = widths.iter().copied().sum();
    let l = config.n_layers as u64;
    let n_swa = config.hybrid.swa_layers.len() as u64;
    let n_ttt = config.hybrid.ttt_layers.len() as u64;
    let n_rwkv = l.saturating_sub(n_swa.saturating_add(n_ttt));

    let d_words = d.div_ceil(BITPLANE_CHANNEL_ALIGN as u64);

    // 2 bit-planes (pos_masks + neg_masks) * d_out * words_per_col * 4 bytes/u32
    let packed_bytes_for = |d_in_words: u64, d_out: u64| -> u64 {
        2u64.saturating_mul(d_out)
            .saturating_mul(d_in_words)
            .saturating_mul(4)
    };

    let mut tm_packed_bytes = 0u64;
    let mut total_ch_packed_bytes = 0u64;
    if !config.use_dense_baseline {
        if config.use_bitlinear_o_proj {
            tm_packed_bytes = tm_packed_bytes.saturating_add(packed_bytes_for(d_words, d));
        }
        if config.use_bitlinear_v_proj {
            for &d_ffn_l in &widths {
                let ffn_words_l = d_ffn_l.div_ceil(BITPLANE_CHANNEL_ALIGN as u64);
                total_ch_packed_bytes =
                    total_ch_packed_bytes.saturating_add(packed_bytes_for(ffn_words_l, d));
            }
        }
        if config.use_bitlinear_all {
            // 3x TimeMix [d -> d] + 1x ChannelMix r_proj [d -> d] + 1x ChannelMix k_proj [d -> d_ffn_l]
            tm_packed_bytes =
                tm_packed_bytes.saturating_add(3u64.saturating_mul(packed_bytes_for(d_words, d)));
            total_ch_packed_bytes = total_ch_packed_bytes
                .saturating_add(l.saturating_mul(packed_bytes_for(d_words, d)));
            for &d_ffn_l in &widths {
                total_ch_packed_bytes =
                    total_ch_packed_bytes.saturating_add(packed_bytes_for(d_words, d_ffn_l));
            }
        }
    }

    let packed_ternary_bytes = n_rwkv
        .saturating_mul(tm_packed_bytes)
        .saturating_add(total_ch_packed_bytes);
    let ternary_scales_bytes = params.num_ternary_projections.saturating_mul(4);

    let embed_and_head = params.embed_and_head_params();
    let embed_and_head_fp32_bytes = embed_and_head.saturating_mul(4);
    let embed_and_head_bf16_bytes = embed_and_head.saturating_mul(2);

    // In SNNP0003, hybrid SWA/TTT linear projections are serialized in BF16 (2 bytes/param),
    // while TTT `w_init`, `ttt_norm`, and all RWKV continuous params stay FP32 (4 bytes/param).
    let hybrid_bf16_linear_params = {
        let swa_lin = if n_swa > 0 {
            let hd = d / (config.hybrid.swa_q_heads as u64);
            let kv_dim = (config.hybrid.swa_kv_heads as u64).saturating_mul(hd);
            n_swa.saturating_mul(
                2u64.saturating_mul(d)
                    .saturating_mul(d)
                    .saturating_add(2u64.saturating_mul(d).saturating_mul(kv_dim)),
            )
        } else {
            0
        };
        let ttt_lin = if n_ttt > 0 {
            let h = config.hybrid.ttt_heads as u64;
            n_ttt.saturating_mul(
                4u64.saturating_mul(d)
                    .saturating_mul(d)
                    .saturating_add(d.saturating_mul(h)),
            )
        } else {
            0
        };
        swa_lin.saturating_add(ttt_lin)
    };
    let continuous_fp32_only_params = params
        .continuous_params
        .saturating_sub(hybrid_bf16_linear_params);
    let continuous_fp32_bytes = continuous_fp32_only_params
        .saturating_mul(4)
        .saturating_add(hybrid_bf16_linear_params.saturating_mul(2));

    let snnp_total_fp32_embed_bytes = packed_ternary_bytes
        .saturating_add(ternary_scales_bytes)
        .saturating_add(embed_and_head_fp32_bytes)
        .saturating_add(continuous_fp32_bytes);
    let snnp_total_bf16_embed_bytes = packed_ternary_bytes
        .saturating_add(ternary_scales_bytes)
        .saturating_add(embed_and_head_bf16_bytes)
        .saturating_add(continuous_fp32_bytes);
    let fp32_equivalent_bytes = params.total_params.saturating_mul(4);

    // Exact O(1) state for batch_size = 1:
    // - RWKV TimeMix (n_rwkv layers): time_state (d) + time_lif_v (d) + time_prev_x (d) in FP32
    // - ChannelMix (all L layers): channel_prev_x (d) + channel_lif_v (d_ffn) in FP32
    // - SWA Ring KV (n_swa layers): 2 * W * n_kv_heads * head_dim in BF16 (2 bytes)
    // - TTT Fast Weights (n_ttt layers): n_heads * head_dim^2 in FP32 (4 bytes)
    let state_time_bytes = n_rwkv.saturating_mul(d).saturating_mul(4);
    let state_token_shift_bytes = n_rwkv
        .saturating_add(l)
        .saturating_mul(d)
        .saturating_mul(4);
    let state_lif_membrane_bytes = n_rwkv
        .saturating_mul(d)
        .saturating_add(sum_d_ffn)
        .saturating_mul(4);
    let state_swa_kv_bytes = if n_swa > 0 {
        let hd = d / (config.hybrid.swa_q_heads as u64);
        n_swa
            .saturating_mul(2)
            .saturating_mul(config.hybrid.swa_window as u64)
            .saturating_mul(config.hybrid.swa_kv_heads as u64)
            .saturating_mul(hd)
            .saturating_mul(2)
    } else {
        0
    };
    let state_ttt_fast_w_bytes = if n_ttt > 0 {
        let h = config.hybrid.ttt_heads as u64;
        let hd = d / h;
        n_ttt
            .saturating_mul(h)
            .saturating_mul(hd)
            .saturating_mul(hd)
            .saturating_mul(4)
    } else {
        0
    };
    let rwkv_state_o1_bytes = state_time_bytes
        .saturating_add(state_token_shift_bytes)
        .saturating_add(state_lif_membrane_bytes)
        .saturating_add(state_swa_kv_bytes)
        .saturating_add(state_ttt_fast_w_bytes);

    InferenceFootprint {
        packed_ternary_bytes,
        ternary_scales_bytes,
        embed_and_head_fp32_bytes,
        embed_and_head_bf16_bytes,
        continuous_fp32_bytes,
        snnp_total_fp32_embed_bytes,
        snnp_total_bf16_embed_bytes,
        fp32_equivalent_bytes,
        rwkv_state_o1_bytes,
        state_time_bytes,
        state_token_shift_bytes,
        state_lif_membrane_bytes,
        state_swa_kv_bytes,
        state_ttt_fast_w_bytes,
    }
}

fn evaluate_target_gpus_with_fast(
    config: &SpikingRwkvConfig,
    params: &ParamBreakdown,
    batch_size: usize,
    seq_len: usize,
    current_vram_bytes: u64,
    fast: FastVramOptions,
) -> Vec<TargetGpuVerdict> {
    // Same config with --grad-checkpoint forced ON
    let mut cfg_gc = config.clone();
    cfg_gc.grad_checkpoint = true;
    let (_, _, _, with_gc_vram) =
        estimate_total_training_vram_with_fast(&cfg_gc, params, batch_size, seq_len, fast);

    // Same config with --bf16 + --grad-checkpoint forced ON
    let mut cfg_gc_bf16 = config.clone();
    cfg_gc_bf16.grad_checkpoint = true;
    cfg_gc_bf16.mixed_precision_bf16 = true;
    let (_, _, _, with_gc_bf16_vram) =
        estimate_total_training_vram_with_fast(&cfg_gc_bf16, params, batch_size, seq_len, fast);

    // Minimal single-GPU config: bs=1 + --grad-checkpoint + whichever precision uses less total VRAM
    // (note: for very large models with small bs=1, FP32 static 16B/param can be slightly smaller than
    // BF16 static 18B/param when activations are tiny under GC).
    let mut cfg_min_fp32 = config.clone();
    cfg_min_fp32.grad_checkpoint = true;
    cfg_min_fp32.mixed_precision_bf16 = false;
    let (_, _, _, min_fp32_vram) =
        estimate_total_training_vram_with_fast(&cfg_min_fp32, params, 1, seq_len, fast);

    let (_, _, _, min_bf16_vram) =
        estimate_total_training_vram_with_fast(&cfg_gc_bf16, params, 1, seq_len, fast);
    let min_single_gpu_vram = min_fp32_vram.min(min_bf16_vram);

    // Target GPU tiers: (label, nominal GiB, practical usable MiB budget)
    let targets: [(&str, u64, u64); 4] = [
        ("RTX 5060 Ti (16 GB)", 16, 15_872), // ~15.5 GiB usable
        ("NVIDIA L4 (24 GB)", 24, 23_040),   // ~22.5 GiB usable on Colab L4
        ("A100 40GB (40 GB)", 40, 39_936),   // ~39.0 GiB usable
        ("A100 80GB (80 GB)", 80, 80_384),   // ~78.5 GiB usable
    ];

    let mut verdicts = Vec::with_capacity(targets.len());
    for (name, cap_gib, usable_mib) in targets {
        let usable_bytes = usable_mib * 1024 * 1024;
        let (status, note) = if current_vram_bytes <= usable_bytes {
            let headroom = (usable_bytes - current_vram_bytes) as f64 / GIB;
            (
                GpuFitStatus::Ok,
                format!("fits as configured (headroom ~{headroom:.1} GiB)"),
            )
        } else if !config.grad_checkpoint && with_gc_vram <= usable_bytes {
            (
                GpuFitStatus::OkWithGradCheckpoint,
                format!(
                    "current {:.1} GiB OOM -> enable --grad-checkpoint (~{:.1} GiB)",
                    current_vram_bytes as f64 / GIB,
                    with_gc_vram as f64 / GIB
                ),
            )
        } else if with_gc_bf16_vram <= usable_bytes {
            (
                GpuFitStatus::OkWithBf16AndGradCheckpoint,
                format!(
                    "current {:.1} GiB OOM -> enable --bf16 --grad-checkpoint (~{:.1} GiB)",
                    current_vram_bytes as f64 / GIB,
                    with_gc_bf16_vram as f64 / GIB
                ),
            )
        } else if batch_size > 1 && min_single_gpu_vram <= usable_bytes {
            (
                GpuFitStatus::OkWithSmallerBatch,
                format!(
                    "current {:.1} GiB OOM -> reduce --batch-size 1 + --grad-checkpoint (~{:.1} GiB)",
                    current_vram_bytes as f64 / GIB,
                    min_single_gpu_vram as f64 / GIB
                ),
            )
        } else {
            let static_min_bytes =
                estimate_static_vram_with_fast(params, false, fast).total_static_bytes;
            let static_fp32_gib = (static_min_bytes as f64) / GIB;
            (
                GpuFitStatus::ImpossibleSingleGpu,
                format!(
                    "min single-GPU {:.1} GiB (FP32 static {:.1} GiB) > {:.1} GiB usable",
                    min_single_gpu_vram as f64 / GIB,
                    static_fp32_gib,
                    usable_bytes as f64 / GIB
                ),
            )
        };

        verdicts.push(TargetGpuVerdict {
            gpu_name: name.to_string(),
            capacity_gib: cap_gib,
            usable_bytes,
            status,
            current_vram_bytes,
            with_grad_checkpoint_vram_bytes: with_gc_vram,
            min_single_gpu_vram_bytes: min_single_gpu_vram,
            note,
        });
    }

    verdicts
}

/// Computes a complete zero-allocation analytical [`VramEstimate`] for `config`, `batch_size`,
/// and `seq_len` (instant on CPU even for 3B+ models).
pub fn estimate_memory(
    config: &SpikingRwkvConfig,
    batch_size: usize,
    seq_len: usize,
    preset: Option<ModelPreset>,
) -> VramEstimate {
    estimate_memory_with_fast(
        config,
        batch_size,
        seq_len,
        preset,
        FastVramOptions::default(),
    )
}

/// Computes a complete zero-allocation analytical [`VramEstimate`] accounting for optional
/// `--train-fast` (`StepWeightCache` + Chunked Fused CE) and `--optim-8bit` (Blockwise 8-bit
/// AdamW with 128-element blocks and FP32 master weights).
///
/// Identical to [`estimate_memory`] when `fast == FastVramOptions::default()`.
pub fn estimate_memory_with_fast(
    config: &SpikingRwkvConfig,
    batch_size: usize,
    seq_len: usize,
    preset: Option<ModelPreset>,
    fast: FastVramOptions,
) -> VramEstimate {
    config.validate();
    assert!(batch_size > 0, "batch_size must be > 0");
    assert!(seq_len > 0, "seq_len must be > 0");

    let params = count_parameters(config);
    let (training_static, training_activations, runtime_overhead_bytes, total_training_vram_bytes) =
        estimate_total_training_vram_with_fast(config, &params, batch_size, seq_len, fast);
    let inference = estimate_inference_footprint(config, &params);
    let gpu_verdicts = evaluate_target_gpus_with_fast(
        config,
        &params,
        batch_size,
        seq_len,
        total_training_vram_bytes,
        fast,
    );

    VramEstimate {
        preset,
        config: config.clone(),
        batch_size,
        seq_len,
        params,
        training_static,
        training_activations,
        runtime_overhead_bytes,
        total_training_vram_bytes,
        inference,
        gpu_verdicts,
    }
}

fn fmt_count(n: u64) -> String {
    if n >= 1_000_000_000 {
        format!("{:.3} B ({})", (n as f64) / 1e9, n)
    } else if n >= 1_000_000 {
        format!("{:.2} M ({})", (n as f64) / 1e6, n)
    } else if n >= 1_000 {
        format!("{:.2} K ({})", (n as f64) / 1e3, n)
    } else {
        format!("{n}")
    }
}

fn fmt_bytes(bytes: u64) -> String {
    if bytes >= 1024 * 1024 * 1024 {
        format!("{:.2} GiB ({:.1} MiB)", (bytes as f64) / GIB, (bytes as f64) / MIB)
    } else if bytes >= 1024 * 1024 {
        format!("{:.2} MiB ({} B)", (bytes as f64) / MIB, bytes)
    } else if bytes >= 1024 {
        format!("{:.2} KiB ({} B)", (bytes as f64) / KIB, bytes)
    } else {
        format!("{bytes} B")
    }
}

enum DdpReportMeta<'a> {
    DevicesAndGa(&'a [usize], usize),
    WorldAndWire(usize, bool),
}

/// Formats a human-readable `--dry-run-vram` report suitable for CLI stdout and documentation.
pub fn format_vram_report(est: &VramEstimate) -> String {
    format_vram_report_inner(est, None, None)
}

/// Formats a human-readable `--dry-run-vram` report with optional Multi-GPU Sync-DDP
/// cluster metadata (`world_size`, device list, per-GPU vs global batch/tokens per step).
///
/// When `devices.len() <= 1`, this output is byte-for-byte identical to [`format_vram_report`].
/// When `devices.len() > 1`, all VRAM breakdowns remain **per-GPU** (since Sync-DDP replicates
/// the model, gradients, and AdamW states on each GPU) while displaying `world_size`,
/// `global_eff_batch`, and `global_tokens_per_step`.
pub fn format_vram_report_with_ddp(
    est: &VramEstimate,
    devices: &[usize],
    grad_accum: usize,
) -> String {
    let ddp = if devices.len() <= 1 {
        None
    } else {
        Some(DdpReportMeta::DevicesAndGa(devices, grad_accum.max(1)))
    };
    format_vram_report_inner(est, ddp, None)
}

/// Formats a human-readable `--dry-run-vram` report including optional Sync-DDP cluster metadata
/// and `--train-fast` (`StepWeightCache + ChunkedCE`) / `--optim-8bit` (`8bit-block128`) details.
pub fn format_vram_report_with_ddp_and_fast(
    est: &VramEstimate,
    ddp_devices: usize,
    ddp_bf16_sync: bool,
    fast: FastVramOptions,
) -> String {
    let ddp = if ddp_devices <= 1 {
        None
    } else {
        Some(DdpReportMeta::WorldAndWire(ddp_devices, ddp_bf16_sync))
    };
    let fast_opt = if fast.train_fast || fast.optim_8bit {
        Some(fast)
    } else {
        None
    };
    format_vram_report_inner(est, ddp, fast_opt)
}

fn format_vram_report_inner(
    est: &VramEstimate,
    ddp: Option<DdpReportMeta<'_>>,
    fast: Option<FastVramOptions>,
) -> String {
    let cfg = &est.config;
    let p = &est.params;
    let st = &est.training_static;
    let act = &est.training_activations;
    let inf = &est.inference;

    let preset_label = est
        .preset
        .map(|pr| format!("{} ({})", pr.as_str(), pr.spec().display_name))
        .unwrap_or_else(|| "custom".to_string());
    let bitplane_ok = cfg.d_model.is_multiple_of(BITPLANE_CHANNEL_ALIGN);
    let precision = PrecisionMode::from_bf16_flag(cfg.mixed_precision_bf16);

    let mut out = String::new();
    out.push_str("=== TerSpike v2 --dry-run-vram Analytical Memory Report (Zero-Allocation) ===\n");
    out.push_str(&format!("Preset       : {preset_label}\n"));
    out.push_str(&format!(
        "Architecture : d_model={} (32ch_aligned={}) | n_layers={} | ffn_mult={} (d_ffn={}) | vocab_size={}\n",
        cfg.d_model,
        bitplane_ok,
        cfg.n_layers,
        cfg.ffn_mult,
        cfg.d_ffn(),
        cfg.vocab_size,
    ));
    out.push_str(&format!(
        "Model Flags  : bitlinear_all={} | bitlinear(v={}, o={}) | dynamic_decay={} (rank={}) | anchored_decay={} | tie_embeddings={} | max_spike_level={} | dense_rwkv={}\n",
        cfg.use_bitlinear_all,
        cfg.use_bitlinear_v_proj,
        cfg.use_bitlinear_o_proj,
        cfg.use_dynamic_decay,
        cfg.decay_lora_rank,
        cfg.anchored_decay,
        cfg.tie_embeddings,
        cfg.lif.max_spike_level,
        cfg.use_dense_baseline,
    ));
    if cfg.hybrid.is_enabled() {
        let n_rwkv = cfg
            .n_layers
            .saturating_sub(cfg.hybrid.ttt_layers.len() + cfg.hybrid.swa_layers.len());
        out.push_str(&format!(
            "Hybrid Layers: {} RWKV + {} TTT {:?} (H={}, C={}, lam={}) + {} SWA {:?} (W={}, {}Q/{}KV, rope={})\n",
            n_rwkv,
            cfg.hybrid.ttt_layers.len(),
            cfg.hybrid.ttt_layers,
            cfg.hybrid.ttt_heads,
            cfg.hybrid.ttt_chunk_size,
            cfg.hybrid.ttt_ridge_lambda,
            cfg.hybrid.swa_layers.len(),
            cfg.hybrid.swa_layers,
            cfg.hybrid.swa_window,
            cfg.hybrid.swa_q_heads,
            cfg.hybrid.swa_kv_heads,
            cfg.hybrid.rope_theta,
        ));
    }
    out.push_str(&format!(
        "Train Setup  : precision={} | grad_checkpoint={} | batch_size={} | seq_len={} (tokens/micro_batch={})\n",
        precision,
        cfg.grad_checkpoint,
        est.batch_size,
        est.seq_len,
        est.batch_size.saturating_mul(est.seq_len),
    ));
    if let Some(fast_cfg) = fast {
        let tf_label = if fast_cfg.train_fast {
            format!(
                "train_fast=on (StepWeightCache + ChunkedCE) | ce_chunk_tokens={}",
                fast_cfg.ce_chunk_tokens.max(1)
            )
        } else {
            "train_fast=off".to_string()
        };
        let opt_label = if fast_cfg.optim_8bit {
            "optim=8bit-block128 (2.06 B/param, FP32 master)"
        } else {
            "optim=fp32 (8.00 B/param, FP32 master)"
        };
        out.push_str(&format!("Fast Options : {tf_label} | {opt_label}\n"));
    }
    match ddp {
        Some(DdpReportMeta::DevicesAndGa(devices, per_gpu_ga)) => {
            let world_size = devices.len();
            let global_eff_batch = est
                .batch_size
                .saturating_mul(per_gpu_ga)
                .saturating_mul(world_size);
            let global_tokens_per_step = global_eff_batch.saturating_mul(est.seq_len);
            out.push_str(&format!(
                "DDP Setup    : world_size={} | devices={:?} | per_gpu_bs={} | per_gpu_ga={} | global_eff_batch={} | global_tokens_per_step={} (VRAM figures below are PER-GPU)\n",
                world_size,
                devices,
                est.batch_size,
                per_gpu_ga,
                global_eff_batch,
                global_tokens_per_step,
            ));
        }
        Some(DdpReportMeta::WorldAndWire(world_size, ddp_bf16_sync)) => {
            let global_micro_tokens = est
                .batch_size
                .saturating_mul(est.seq_len)
                .saturating_mul(world_size);
            out.push_str(&format!(
                "DDP Setup    : world_size={} | ddp_bf16_sync={} | per_gpu_bs={} | global_tokens_per_micro_step={} (VRAM figures below are PER-GPU)\n",
                world_size,
                ddp_bf16_sync,
                est.batch_size,
                global_micro_tokens,
            ));
        }
        None => {}
    }

    out.push_str("\n[1] Parameter Breakdown\n");
    out.push_str(&format!("  Total Parameters          : {}\n", fmt_count(p.total_params)));
    out.push_str(&format!(
        "  Embedding                 : {} ({:.2}%)\n",
        fmt_count(p.embedding_params),
        pct(p.embedding_params, p.total_params)
    ));
    out.push_str(&format!(
        "  LM Head                   : {} ({})\n",
        fmt_count(p.lm_head_params),
        if cfg.tie_embeddings { "tied to embed" } else { "untied" }
    ));
    out.push_str(&format!(
        "  Ternary Total             : {} ({:.2}%, {} projections)\n",
        fmt_count(p.ternary_total_params),
        p.ternary_ratio() * 100.0,
        p.num_ternary_projections
    ));
    out.push_str(&format!(
        "    - Spike BitLinear       : {}\n",
        fmt_count(p.ternary_spike_bitlinear_params)
    ));
    out.push_str(&format!(
        "    - INT8-act BitLinear    : {}\n",
        fmt_count(p.ternary_int8_bitlinear_params)
    ));
    out.push_str(&format!(
        "  Continuous (non-embed)    : {} ({:.2}%)\n",
        fmt_count(p.continuous_params),
        pct(p.continuous_params, p.total_params)
    ));
    out.push_str(&format!(
        "    - LayerNorms            : {}\n",
        fmt_count(p.layernorm_params)
    ));
    out.push_str(&format!(
        "    - Decay & Token-Mix     : {}\n",
        fmt_count(p.decay_and_mix_params)
    ));
    out.push_str(&format!(
        "    - Dynamic Decay LoRA    : {}\n",
        fmt_count(p.dynamic_decay_lora_params)
    ));
    if p.dense_block_proj_params > 0 {
        out.push_str(&format!(
            "    - Dense Block Projs     : {}\n",
            fmt_count(p.dense_block_proj_params)
        ));
    }

    if ddp.is_some() {
        out.push_str("\n[2] Training Static VRAM (Per-GPU)\n");
    } else {
        out.push_str("\n[2] Training Static VRAM\n");
    }
    out.push_str(&format!(
        "  FP32 Master Weights (4B)  : {}\n",
        fmt_bytes(st.fp32_master_weights_bytes)
    ));
    out.push_str(&format!(
        "  FP32 Gradients (4B)       : {}\n",
        fmt_bytes(st.fp32_gradients_bytes)
    ));
    if fast.is_some_and(|f| f.optim_8bit) {
        out.push_str(&format!(
            "  8-bit AdamW m & v (2.06B) : {} [optim=8bit-block128 (2.06 B/param, FP32 master)]\n",
            fmt_bytes(st.fp32_adamw_moments_bytes)
        ));
    } else {
        out.push_str(&format!(
            "  FP32 AdamW m & v (8B)     : {}\n",
            fmt_bytes(st.fp32_adamw_moments_bytes)
        ));
    }
    if fast.is_some_and(|f| f.train_fast) {
        out.push_str(&format!(
            "  StepWeightCache + Working : {} ({})\n",
            fmt_bytes(st.bf16_working_weights_bytes),
            if cfg.mixed_precision_bf16 {
                "1B i8 ternary cache + 2B BF16 non-ternary"
            } else {
                "1B i8 ternary cache, FP32 mode"
            }
        ));
    } else {
        out.push_str(&format!(
            "  BF16 Working Weights (2B) : {}\n",
            if cfg.mixed_precision_bf16 {
                fmt_bytes(st.bf16_working_weights_bytes)
            } else {
                "0 B (disabled, FP32 mode)".to_string()
            }
        ));
    }
    out.push_str(&format!(
        "  Subtotal Static VRAM      : {}\n",
        fmt_bytes(st.total_static_bytes)
    ));

    if ddp.is_some() {
        out.push_str("\n[3] Estimated Training Activation & Total VRAM (Per-GPU)\n");
    } else {
        out.push_str("\n[3] Estimated Training Activation & Total VRAM\n");
    }
    out.push_str(&format!(
        "  Single Block Activation   : {}\n",
        fmt_bytes(act.per_block_bytes)
    ));
    out.push_str(&format!(
        "  Block Activations         : {} ({})\n",
        fmt_bytes(act.block_activations_bytes),
        if cfg.grad_checkpoint {
            "O(1) recompute window (grad_checkpoint=true)"
        } else {
            "O(L) full forward graph (grad_checkpoint=false)"
        }
    ));
    out.push_str(&format!(
        "  Checkpoint Boundaries     : {}\n",
        fmt_bytes(act.checkpoint_boundaries_bytes)
    ));
    if let Some(fast_cfg) = fast.filter(|f| f.train_fast) {
        out.push_str(&format!(
            "  Logits & Loss (ChunkedCE) : {} (ce_chunk_tokens={})\n",
            fmt_bytes(act.logits_and_loss_bytes),
            fast_cfg.ce_chunk_tokens.max(1)
        ));
    } else {
        out.push_str(&format!(
            "  Logits & Loss (FP32)      : {}\n",
            fmt_bytes(act.logits_and_loss_bytes)
        ));
    }
    out.push_str(&format!(
        "  Subtotal Activation VRAM  : {}\n",
        fmt_bytes(act.total_activation_bytes)
    ));
    out.push_str(&format!(
        "  CUDA/Framework Overhead   : {}\n",
        fmt_bytes(est.runtime_overhead_bytes)
    ));
    out.push_str(&format!(
        "  TOTAL Est. Training VRAM  : {}\n",
        fmt_bytes(est.total_training_vram_bytes)
    ));

    out.push_str("\n[4] Inference .snnp Packed Size & O(1) RwkvState\n");
    out.push_str(&format!(
        "  2-bit BitPlane Ternary    : {}\n",
        fmt_bytes(inf.packed_ternary_bytes)
    ));
    out.push_str(&format!(
        "  Ternary Scales (gamma)    : {}\n",
        fmt_bytes(inf.ternary_scales_bytes)
    ));
    out.push_str(&format!(
        "  Embed + Head (FP32 / BF16): {} / {}\n",
        fmt_bytes(inf.embed_and_head_fp32_bytes),
        fmt_bytes(inf.embed_and_head_bf16_bytes)
    ));
    out.push_str(&format!(
        "  Continuous Params (FP32)  : {}\n",
        fmt_bytes(inf.continuous_fp32_bytes)
    ));
    out.push_str(&format!(
        "  Total .snnp (FP32 embed)  : {} ({:.2}x vs FP32 {})\n",
        fmt_bytes(inf.snnp_total_fp32_embed_bytes),
        inf.compression_ratio_fp32_embed(),
        fmt_bytes(inf.fp32_equivalent_bytes)
    ));
    out.push_str(&format!(
        "  Total .snnp (BF16 embed)  : {} ({:.2}x vs FP32)\n",
        fmt_bytes(inf.snnp_total_bf16_embed_bytes),
        inf.compression_ratio_bf16_embed()
    ));
    if cfg.hybrid.is_enabled() {
        out.push_str(&format!(
            "  O(1) RwkvState (bs=1)     : {} [time_state={}, token_shift={}, lif_v={}, swa_kv={}, ttt_fast_w={}]\n",
            fmt_bytes(inf.rwkv_state_o1_bytes),
            fmt_bytes(inf.state_time_bytes),
            fmt_bytes(inf.state_token_shift_bytes),
            fmt_bytes(inf.state_lif_membrane_bytes),
            fmt_bytes(inf.state_swa_kv_bytes),
            fmt_bytes(inf.state_ttt_fast_w_bytes)
        ));
    } else {
        out.push_str(&format!(
            "  O(1) RwkvState (bs=1)     : {} [time_state={}, token_shift={}, lif_v={}]\n",
            fmt_bytes(inf.rwkv_state_o1_bytes),
            fmt_bytes(inf.state_time_bytes),
            fmt_bytes(inf.state_token_shift_bytes),
            fmt_bytes(inf.state_lif_membrane_bytes)
        ));
    }

    out.push_str("\n[5] Target GPU Training Feasibility\n");
    out.push_str(&format!(
        "  {:<22} | {:>10} | {:>10} | {:<38} | {}\n",
        "Target GPU", "Est. VRAM", "With GC", "Verdict", "Details"
    ));
    out.push_str(&format!("  {}\n", "-".repeat(122)));
    for v in &est.gpu_verdicts {
        out.push_str(&format!(
            "  {:<22} | {:>7.2} GiB | {:>7.2} GiB | {:<38} | {}\n",
            v.gpu_name,
            (v.current_vram_bytes as f64) / GIB,
            (v.with_grad_checkpoint_vram_bytes as f64) / GIB,
            v.status.label(),
            v.note,
        ));
    }

    out
}

fn pct(part: u64, total: u64) -> f64 {
    if total == 0 {
        0.0
    } else {
        (part as f64) * 100.0 / (total as f64)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use burn::prelude::Device;

    #[test]
    fn preset_parser_case_insensitive_and_display_roundtrip() {
        for preset in ModelPreset::ALL {
            assert_eq!(ModelPreset::parse(preset.as_str()), Some(preset));
            assert_eq!(
                ModelPreset::parse(&preset.as_str().to_ascii_uppercase()),
                Some(preset)
            );
            assert_eq!(preset.to_string().parse::<ModelPreset>(), Ok(preset));
        }
        assert_eq!(ModelPreset::parse("  500M "), Some(ModelPreset::P500m));
        assert!(ModelPreset::parse("7b").is_none());
        assert!("invalid".parse::<ModelPreset>().is_err());
    }

    #[test]
    fn official_presets_alignment_and_parameter_bands() {
        for preset in ModelPreset::ALL {
            let spec = preset.spec();
            assert!(
                spec.is_bitplane_aligned(),
                "preset {} d_model={} must be divisible by 32",
                spec.name,
                spec.d_model
            );
            assert_eq!(spec.d_model % 32, 0);
            assert_eq!(spec.vocab_size, PRESET_VOCAB_SIZE);
            assert_eq!(spec.max_spike_level, 2);
            assert!(spec.tie_embeddings);
            assert!(spec.use_bitlinear_all);
            assert!(spec.use_dynamic_decay);
            assert!(spec.anchored_decay);
        }

        // 115m matches existing TerSpike v2 105.9M exactly
        let p115 = count_parameters(&ModelPreset::P115m.to_config());
        assert_eq!(p115.total_params, 105_878_016);
        assert_eq!(p115.ternary_total_params, 92_012_544);

        // 500m lands cleanly in 480M..=520M (both tied and untied)
        let cfg500 = ModelPreset::P500m.to_config();
        let p500 = count_parameters(&cfg500);
        assert!(
            (480_000_000..=520_000_000).contains(&p500.total_params),
            "500m tied params {} out of 480M..=520M band",
            p500.total_params
        );
        let p500_untied = count_parameters(&cfg500.clone().with_tie_embeddings(false));
        assert!(
            (480_000_000..=520_000_000).contains(&p500_untied.total_params),
            "500m untied params {} out of 480M..=520M band",
            p500_untied.total_params
        );

        // 3b lands cleanly in 2.8B..=3.1B (both tied and untied)
        let cfg3b = ModelPreset::P3b.to_config();
        let p3b = count_parameters(&cfg3b);
        assert!(
            (2_800_000_000..=3_100_000_000).contains(&p3b.total_params),
            "3b tied params {} out of 2.8B..=3.1B band",
            p3b.total_params
        );
        let p3b_untied = count_parameters(&cfg3b.clone().with_tie_embeddings(false));
        assert!(
            (2_800_000_000..=3_100_000_000).contains(&p3b_untied.total_params),
            "3b untied params {} out of 2.8B..=3.1B band",
            p3b_untied.total_params
        );
    }

    #[test]
    fn analytical_param_count_matches_instantiated_small_model_across_flags() {
        let device = Device::default();
        let cases: [(bool, bool, bool, bool, bool); 8] = [
            // (tie_emb, bitlinear_all, dynamic_decay, anchored_decay, dense_rwkv)
            (false, false, false, false, false),
            (true, false, false, false, false),
            (true, true, false, false, false),
            (true, true, true, false, false),
            (true, true, true, true, false),
            (false, true, true, true, false),
            (true, false, true, true, true),
            (false, true, false, false, true),
        ];

        for (tie_emb, bit_all, dyn_dec, anch_dec, dense) in cases {
            let cfg = SpikingRwkvConfig::new(257, 64, 2)
                .with_ffn_mult(4)
                .with_tie_embeddings(tie_emb)
                .with_bitlinear_all(bit_all)
                .with_dynamic_decay(dyn_dec)
                .with_decay_lora_rank(16)
                .with_anchored_decay(anch_dec)
                .with_dense_baseline(dense);

            let breakdown = count_parameters(&cfg);
            let model = cfg.init(&device);
            let actual = model.num_params() as u64;

            assert_eq!(
                breakdown.total_params, actual,
                "mismatch for tie={tie_emb} bit_all={bit_all} dyn={dyn_dec} anch={anch_dec} dense={dense}"
            );
            assert_eq!(
                breakdown.embedding_params
                    + breakdown.lm_head_params
                    + breakdown.ternary_total_params
                    + breakdown.continuous_params,
                breakdown.total_params
            );
            if dense {
                assert_eq!(breakdown.ternary_total_params, 0);
            }
            if tie_emb {
                assert_eq!(breakdown.lm_head_params, 0);
            } else {
                assert_eq!(breakdown.lm_head_params, 257 * 64);
            }

            // Also verify packed O(1) state bytes match live PackedSpikingRwkv::memory_report
            let est = estimate_memory(&cfg, 2, 16, None);
            let packed = model.into_packed_inference();
            let live_report = packed.memory_report();
            assert_eq!(est.params.total_params, live_report.total_params as u64);
            assert_eq!(
                est.params.ternary_total_params,
                live_report.ternary_params as u64
            );
            assert_eq!(
                est.inference.packed_ternary_bytes,
                live_report.packed_weight_bytes as u64
            );
            assert_eq!(
                est.inference.rwkv_state_o1_bytes,
                live_report.state_bytes_o1 as u64
            );
        }
    }

    #[test]
    fn vram_estimator_invariants_gc_bf16_and_gpu_verdicts() {
        let base_500m = ModelPreset::P500m.to_config();
        let est_fp32_no_gc = estimate_memory(&base_500m, 4, 1024, Some(ModelPreset::P500m));
        let est_bf16_no_gc = estimate_memory(
            &base_500m.clone().with_mixed_precision_bf16(true),
            4,
            1024,
            Some(ModelPreset::P500m),
        );
        let est_bf16_gc = estimate_memory(
            &base_500m
                .clone()
                .with_mixed_precision_bf16(true)
                .with_grad_checkpoint(true),
            4,
            1024,
            Some(ModelPreset::P500m),
        );

        // BF16 strictly reduces activation VRAM vs FP32
        assert!(
            est_bf16_no_gc.training_activations.total_activation_bytes
                < est_fp32_no_gc.training_activations.total_activation_bytes
        );
        assert!(est_bf16_no_gc.training_static.bf16_working_weights_bytes > 0);
        assert_eq!(est_fp32_no_gc.training_static.bf16_working_weights_bytes, 0);

        // Grad checkpointing strictly reduces activation VRAM vs uncheckpointed
        assert!(
            est_bf16_gc.training_activations.total_activation_bytes
                < est_bf16_no_gc.training_activations.total_activation_bytes
        );
        assert!(est_bf16_gc.training_activations.checkpoint_boundaries_bytes > 0);
        assert_eq!(est_bf16_no_gc.training_activations.checkpoint_boundaries_bytes, 0);

        // 500M BF16 + GC fits on all 4 target GPUs (16/24/40/80 GB)
        assert_eq!(est_bf16_gc.gpu_verdicts.len(), 4);
        for v in &est_bf16_gc.gpu_verdicts {
            assert_eq!(
                v.status,
                GpuFitStatus::Ok,
                "expected 500M BF16+GC to fit on {}",
                v.gpu_name
            );
        }

        // 500M FP32 without GC needs --grad-checkpoint on 16GB and 24GB
        assert_eq!(
            est_fp32_no_gc.gpu_verdicts[0].status,
            GpuFitStatus::OkWithGradCheckpoint
        );
        assert_eq!(
            est_fp32_no_gc.gpu_verdicts[1].status,
            GpuFitStatus::OkWithGradCheckpoint
        );
        assert_eq!(est_fp32_no_gc.gpu_verdicts[2].status, GpuFitStatus::Ok);
        assert_eq!(est_fp32_no_gc.gpu_verdicts[3].status, GpuFitStatus::Ok);

        // 3B BF16 + GC is impossible on single 16/24/40GB GPUs, fits on A100 80GB
        let cfg_3b = ModelPreset::P3b
            .to_config()
            .with_mixed_precision_bf16(true)
            .with_grad_checkpoint(true);
        let est_3b = estimate_memory(&cfg_3b, 1, 1024, Some(ModelPreset::P3b));
        assert_eq!(
            est_3b.gpu_verdicts[0].status,
            GpuFitStatus::ImpossibleSingleGpu
        );
        assert_eq!(
            est_3b.gpu_verdicts[1].status,
            GpuFitStatus::ImpossibleSingleGpu
        );
        assert_eq!(
            est_3b.gpu_verdicts[2].status,
            GpuFitStatus::ImpossibleSingleGpu
        );
        assert_eq!(est_3b.gpu_verdicts[3].status, GpuFitStatus::Ok);

        // Report formatting contains key sections
        let report = format_vram_report(&est_3b);
        assert!(report.contains("TerSpike v2 --dry-run-vram"));
        assert!(report.contains("RTX 5060 Ti (16 GB)"));
        assert!(report.contains("NVIDIA L4 (24 GB)"));
        assert!(report.contains("A100 40GB (40 GB)"));
        assert!(report.contains("A100 80GB (80 GB)"));
        assert!(report.contains("単一GPU不可"));
        assert!(report.contains("O(1) RwkvState"));

        // DDP report formatting preserves single-GPU output when <= 1 device, and adds DDP metadata for > 1
        let single_report = format_vram_report_with_ddp(&est_bf16_gc, &[0], 8);
        assert_eq!(single_report, format_vram_report(&est_bf16_gc));
        let ddp_report = format_vram_report_with_ddp(&est_bf16_gc, &[0, 1], 8);
        assert!(ddp_report.contains("world_size=2"));
        assert!(ddp_report.contains("devices=[0, 1]"));
        assert!(ddp_report.contains("per_gpu_bs=4"));
        assert!(ddp_report.contains("per_gpu_ga=8"));
        assert!(ddp_report.contains("global_eff_batch=64"));
        assert!(ddp_report.contains("global_tokens_per_step=65536"));
        assert!(ddp_report.contains("PER-GPU"));
    }

    #[test]
    fn hybrid_500m_and_small_model_analytical_vram_and_param_parity() {
        use crate::HybridLayerConfig;

        // 1. Official 500M Hybrid preset (18 RWKV + 2 TTT + 2 SWA)
        let cfg_500m_hybrid = ModelPreset::P500m
            .to_config()
            .with_hybrid(HybridLayerConfig::preset_500m())
            .with_mixed_precision_bf16(true)
            .with_grad_checkpoint(true);
        let est = estimate_memory(&cfg_500m_hybrid, 4, 1024, Some(ModelPreset::P500m));

        // Total params ~487.9M
        assert!(
            (485_000_000..=490_000_000).contains(&est.params.total_params),
            "500M hybrid params {} out of expected ~487.9M band",
            est.params.total_params
        );
        // Exact 1.00 MiB SWA ring KV cache (2 * 2 * 512 * 2 * 128 * 2B = 1,048,576 B)
        assert_eq!(est.inference.state_swa_kv_bytes, 1_048_576);
        // Exact 1.25 MiB TTT FP32 fast weights (2 * 10 * 128 * 128 * 4B = 1,310,720 B)
        assert_eq!(est.inference.state_ttt_fast_w_bytes, 1_310_720);
        // Total O(1) state ~3.05 MiB
        assert!(
            est.inference.rwkv_state_o1_bytes > 3_000_000
                && est.inference.rwkv_state_o1_bytes < 3_400_000,
            "500M hybrid O(1) state bytes = {}",
            est.inference.rwkv_state_o1_bytes
        );
        // Fits on 16GB GPU with BF16 + GC
        assert_eq!(est.gpu_verdicts[0].status, GpuFitStatus::Ok);

        let report = format_vram_report(&est);
        assert!(report.contains("Hybrid Layers:"));
        assert!(report.contains("swa_kv="));
        assert!(report.contains("ttt_fast_w="));

        // 2. Small instantiated hybrid model must match analytical count_parameters & state bytes EXACTLY
        let small_hybrid = HybridLayerConfig {
            ttt_layers: vec![1],
            swa_layers: vec![3],
            swa_window: 16,
            swa_q_heads: 4,
            swa_kv_heads: 2,
            rope_theta: 10_000.0,
            ttt_heads: 4,
            ttt_chunk_size: 4,
            ttt_ridge_lambda: 1.0,
        };
        let small_cfg = SpikingRwkvConfig::new(64, 32, 4)
            .with_ffn_mult(2)
            .with_bitlinear_all(true)
            .with_dynamic_decay(true)
            .with_decay_lora_rank(8)
            .with_tie_embeddings(true)
            .with_hybrid(small_hybrid);

        let small_est = estimate_memory(&small_cfg, 2, 16, None);
        let model = small_cfg.init(&Device::default());
        let packed = model.into_packed_inference();
        let live = packed.memory_report();

        assert_eq!(small_est.params.total_params, model.num_params() as u64);
        assert_eq!(small_est.params.total_params, live.total_params as u64);
        assert_eq!(small_est.params.ternary_total_params, live.ternary_params as u64);
        assert_eq!(
            small_est.inference.packed_ternary_bytes,
            live.packed_weight_bytes as u64
        );
        assert_eq!(
            small_est.inference.rwkv_state_o1_bytes,
            live.state_bytes_o1 as u64
        );
    }

    #[test]
    fn fast_vram_estimator_500m_3b_and_7b_invariants_and_report_labels() {
        // Default FastVramOptions must keep estimate_memory 100% unchanged
        let default_fast = FastVramOptions::default();
        assert!(!default_fast.train_fast);
        assert!(!default_fast.optim_8bit);
        assert_eq!(default_fast.ce_chunk_tokens, 1024);

        let cfg_500m = ModelPreset::P500m
            .to_config()
            .with_mixed_precision_bf16(true)
            .with_grad_checkpoint(true);
        let cfg_3b = ModelPreset::P3b
            .to_config()
            .with_mixed_precision_bf16(true)
            .with_grad_checkpoint(true);
        let cfg_7b = reference_7b_config();

        // Verify reference_7b_config architectural properties (~6.98B ternary / ~7.06B total)
        assert_eq!(cfg_7b.d_model, 4096);
        assert_eq!(cfg_7b.n_layers, 32);
        assert_eq!(cfg_7b.ffn_mult, 4);
        assert_eq!(cfg_7b.vocab_size, 16_384);
        assert!(cfg_7b.tie_embeddings);
        assert!(cfg_7b.use_bitlinear_all);
        assert!(cfg_7b.use_dynamic_decay);
        assert!(cfg_7b.anchored_decay);
        assert!(cfg_7b.mixed_precision_bf16);
        assert!(cfg_7b.grad_checkpoint);
        let p7b = count_parameters(&cfg_7b);
        assert!(
            (6_900_000_000..=7_150_000_000).contains(&p7b.total_params),
            "reference_7b_config params {} out of ~7B band",
            p7b.total_params
        );

        let both_fast = FastVramOptions {
            train_fast: true,
            optim_8bit: true,
            ce_chunk_tokens: 1024,
        };

        // Evaluate 500m (bs=4, seq=1024), 3b (bs=2, seq=1024), and 7b (bs=2, seq=1024)
        for (label, cfg, bs, seq, preset) in [
            ("500m", &cfg_500m, 4usize, 1024usize, Some(ModelPreset::P500m)),
            ("3b", &cfg_3b, 2usize, 1024usize, Some(ModelPreset::P3b)),
            ("7b", &cfg_7b, 2usize, 1024usize, None),
        ] {
            let base = estimate_memory(cfg, bs, seq, preset);
            let same = estimate_memory_with_fast(cfg, bs, seq, preset, default_fast);
            assert_eq!(base, same, "{label}: default FastVramOptions must be identical");

            let fast_est = estimate_memory_with_fast(cfg, bs, seq, preset, both_fast);

            // 1. FP32 master weights stay strictly 4 B/param!
            assert_eq!(
                fast_est.training_static.fp32_master_weights_bytes,
                fast_est.params.total_params * 4,
                "{label}: master weights must stay strictly 4 B/param"
            );
            assert_eq!(
                fast_est.training_static.fp32_master_weights_bytes,
                base.training_static.fp32_master_weights_bytes
            );

            // 2. 8-bit AdamW moments shrink from 8.0 B/param to ceil(N/128)*264 (~2.0625 B/param, ~74.2% reduction)
            let expected_8bit_moments = fast_est.params.total_params.div_ceil(128) * (256 + 8);
            assert_eq!(
                fast_est.training_static.fp32_adamw_moments_bytes,
                expected_8bit_moments
            );
            let moment_ratio = (fast_est.training_static.fp32_adamw_moments_bytes as f64)
                / (base.training_static.fp32_adamw_moments_bytes as f64);
            assert!(
                (moment_ratio - (2.0625 / 8.0)).abs() < 1e-4,
                "{label}: expected ~0.2578125 moment ratio (~74.2% reduction), got {moment_ratio}"
            );

            // 3. StepWeightCache replaces 2 B/param BF16 working copies on ternary layers with 1 B/param i8
            assert!(
                fast_est.training_static.bf16_working_weights_bytes
                    < base.training_static.bf16_working_weights_bytes,
                "{label}: StepWeightCache must shrink BF16 working weights"
            );

            // 4. Chunked CE shrinks logits_and_loss_bytes when B*T > ce_chunk_tokens
            assert!(
                fast_est.training_activations.logits_and_loss_bytes
                    < base.training_activations.logits_and_loss_bytes,
                "{label}: ChunkedCE must shrink logits_and_loss_bytes ({} vs {})",
                fast_est.training_activations.logits_and_loss_bytes,
                base.training_activations.logits_and_loss_bytes
            );
            assert!(fast_est.total_training_vram_bytes < base.total_training_vram_bytes);
        }

        // Report formatting with DDP + fast options includes required labels
        let est_500m_fast =
            estimate_memory_with_fast(&cfg_500m, 4, 1024, Some(ModelPreset::P500m), both_fast);
        let rep = format_vram_report_with_ddp_and_fast(&est_500m_fast, 2, true, both_fast);
        assert!(
            rep.contains("optim=8bit-block128 (2.06 B/param, FP32 master)"),
            "missing 8-bit optim label in:\n{rep}"
        );
        assert!(
            rep.contains("train_fast=on (StepWeightCache + ChunkedCE)"),
            "missing train_fast label in:\n{rep}"
        );
        assert!(rep.contains("world_size=2"));
        assert!(rep.contains("ddp_bf16_sync=true"));

        // Baseline single-device default report matches format_vram_report byte-for-byte
        let est_500m_base = estimate_memory(&cfg_500m, 4, 1024, Some(ModelPreset::P500m));
        assert_eq!(
            format_vram_report_with_ddp_and_fast(&est_500m_base, 1, true, default_fast),
            format_vram_report(&est_500m_base)
        );

        let tf_only = FastVramOptions {
            train_fast: true,
            optim_8bit: false,
            ce_chunk_tokens: 1024,
        };
        for (lbl, c, bs, seq, pr) in [
            ("500m(bs=4,T=1024)", &cfg_500m, 4usize, 1024usize, Some(ModelPreset::P500m)),
            ("3b(bs=1,T=1024)", &cfg_3b, 1usize, 1024usize, Some(ModelPreset::P3b)),
            ("7b(bs=1,T=1024)", &cfg_7b, 1usize, 1024usize, None),
        ] {
            let e_base = estimate_memory(c, bs, seq, pr);
            let e_tf = estimate_memory_with_fast(c, bs, seq, pr, tf_only);
            let e_both = estimate_memory_with_fast(c, bs, seq, pr, both_fast);
            println!(
                "[VRAM {lbl}] params={:.3}B | base={:.2} GiB (static={:.2} GiB, act={:.2} GiB) | train_fast={:.2} GiB (static={:.2} GiB, act={:.2} GiB) | train_fast+8bit={:.2} GiB (static={:.2} GiB, moments={:.2} GiB, master_fp32={:.2} GiB, act={:.2} GiB)",
                e_base.params.total_params as f64 / 1e9,
                e_base.total_training_vram_bytes as f64 / GIB,
                e_base.training_static.total_static_bytes as f64 / GIB,
                e_base.training_activations.total_activation_bytes as f64 / GIB,
                e_tf.total_training_vram_bytes as f64 / GIB,
                e_tf.training_static.total_static_bytes as f64 / GIB,
                e_tf.training_activations.total_activation_bytes as f64 / GIB,
                e_both.total_training_vram_bytes as f64 / GIB,
                e_both.training_static.total_static_bytes as f64 / GIB,
                e_both.training_static.fp32_adamw_moments_bytes as f64 / GIB,
                e_both.training_static.fp32_master_weights_bytes as f64 / GIB,
                e_both.training_activations.total_activation_bytes as f64 / GIB,
            );
        }
    }
}
