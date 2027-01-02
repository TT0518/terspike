//! Training and generation CLI for Spiking-RWKV × BitNet b1.58 (`snn-cli`).
//!
//! Supports:
//! - UTF-8 byte mode (`vocab_size = 256`, default) and optional HuggingFace
//!   `tokenizer.json` BPE/subword mode (`--tokenizer <path>`).
//! - Training with Burn 0.22 autodiff, `AdamW`, Surrogate Gradient + BitNet b1.58 STE,
//!   live `fire` / `sparsity` / `w_zero` / `eff_ops` / `tok/s` logging, and
//!   atomic `SafetensorsStore` + `config.json` checkpointing.
//! - Generation via standard `SpikingRwkv::forward_step` or multiplication-free
//!   `PackedSpikingRwkv::forward_step_packed` (`--packed`), plus `--verify-packed`
//!   numerical parity checking.

pub mod convert_rwkv7;
pub mod data;
pub mod ddp;
pub mod fast_optim;
pub mod sleep;

use std::fmt::Write as _;
use std::fs::{self, OpenOptions};
use std::io::{self, BufRead, IsTerminal, Write};
use std::path::{Path, PathBuf};
use std::sync::Arc;
use std::sync::mpsc::{self, Receiver, SyncSender};
use std::thread::{self, JoinHandle};
use std::time::Instant;

use anyhow::{Context, Result, bail};
use burn::grad_clipping::GradientClippingConfig;
use burn::nn::loss::CrossEntropyLossConfig;
use burn::optim::{AdamWConfig, GradientsAccumulator};
use burn::prelude::*;
use burn::store::{ModuleSnapshot, SafetensorsStore};
use burn::tensor::activation::{log_softmax, softmax};
use clap::Parser;
use rand::rngs::StdRng;
use rand::{Rng, SeedableRng};
use serde::{Deserialize, Serialize};
use snn_core::{LifConfig, effective_synapse_rate};
use snn_harness::memory::{L1_SOURCE_USER, MemoryEntry, MemoryStore};
use snn_harness::salience::{SalienceSpan, SalienceTracker};
use snn_harness::{
    RecallGate, RecallGateConfig, RecallGateDecision, StreamExpander, SymbolTable, TokenTrie,
    TrieBiasConfig, logits_entropy_bits, top_k_logit_indices,
};
use snn_kernels::cpu_fast::default_cpu_threads;
use snn_kernels::{
    GemvBenchResult, active_backend_name, benchmark_int8_gemv_suite, benchmark_scale_gemv_suite,
};
use snn_model::gpu_fast_engine::{
    FastGpuSpikingRwkv, GpuProfileAccumulator, GpuRwkvState, GpuStepProfile,
};
use snn_model::presets::{
    FastVramOptions, estimate_memory_with_fast, format_vram_report_with_ddp,
    format_vram_report_with_ddp_and_fast,
};
use snn_model::topology::{
    FFN_CHANNEL_ALIGN, align_up_32, grow_depth, grow_ffn_width, min_ffn_width_for_model,
    refresh_or_invalidate_step_cache,
};
use snn_model::train_fast_ctx::{
    DEFAULT_CE_CHUNK_TOKENS, DeviceMetricsAccumulator, StepWeightCache,
};
use snn_model::{
    AmpPolicy, CmixKPruneConfig, CmixKPruneMode, CpuProfileAccumulator, DecayDiagnosticsReport,
    FastPackedSpikingRwkv, GpuPackedSpikingRwkv, HALF_LIFE_BUCKET_LABELS, ModelPreset,
    PackedMemoryReport, PackedRwkvState, PackedSpikingRwkv, PrecisionMode, ScaleMemoryEstimate,
    SpikingRwkv, SpikingRwkvConfig, VramEstimate,
};

use crate::data::{
    DEFAULT_TRAIN_TOKENIZER_MAX_MB, DEFAULT_VAL_RATIO, GrpoDataset, PrefetchBatchSampler,
    PrefetchDatasetSource, PreparedDatasetStats, SftDataset, TextTokenizer, TokenDataset,
    TokenizerMetadata, TrainedTokenizerSummary, is_bin_dataset_file, prepare_binary_dataset,
    score_verifiable_response, tokenize_grpo_candidate, train_bpe_tokenizer_with_max_mb,
};
use crate::fast_optim::{FastAdamWConfig, FastAdamWOptimizer, FastOptimMode};

pub(crate) const WEIGHTS_FILENAME: &str = "latest.safetensors";
const WEIGHTS_TMP_FILENAME: &str = "latest.tmp.safetensors";
const BEST_WEIGHTS_FILENAME: &str = "best.safetensors";
const BEST_WEIGHTS_TMP_FILENAME: &str = "best.tmp.safetensors";
pub(crate) const CONFIG_FILENAME: &str = "config.json";
const CONFIG_TMP_FILENAME: &str = "config.tmp.json";
pub(crate) const TRAINER_STATE_FILENAME: &str = "trainer_state.json";
const TRAINER_STATE_TMP_FILENAME: &str = "trainer_state.tmp.json";
const METRICS_FILENAME: &str = "metrics.jsonl";

/// Default repetition penalty used for periodic `--sample-prompt` probes during training.
const SAMPLE_PROBE_REP_PENALTY: f32 = 1.15;
/// Default temperature used for periodic `--sample-prompt` probes during training.
const SAMPLE_PROBE_TEMPERATURE: f32 = 0.7;
/// Default top-k cutoff used for periodic `--sample-prompt` probes during training.
const SAMPLE_PROBE_TOP_K: usize = 40;

/// Sliding window length (in tokens) for Keskar et al. repetition penalty during `--generate`.
pub const REP_PENALTY_WINDOW: usize = 64;

/// Learning rate schedule shape for `--lr-schedule`.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default, Serialize, Deserialize, clap::ValueEnum)]
#[serde(rename_all = "lowercase")]
pub enum LrSchedule {
    /// Linear warmup followed by cosine decay down to `lr * min_lr_ratio`.
    #[default]
    Cosine,
    /// Warmup-Stable-Decay: linear warmup -> flat peak LR plateau -> cosine decay over the final
    /// `--wsd-decay-ratio` fraction of total steps down to `lr * min_lr_ratio`.
    Wsd,
}

impl LrSchedule {
    /// Short lowercase label for logging.
    pub fn as_str(&self) -> &'static str {
        match self {
            Self::Cosine => "cosine",
            Self::Wsd => "wsd",
        }
    }
}

/// CLI precision selector for `--precision <fp32|bf16>`.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize, clap::ValueEnum)]
#[serde(rename_all = "lowercase")]
pub enum CliPrecision {
    /// Full FP32 compute everywhere (default).
    Fp32,
    /// BF16 mixed-precision autocast (master weights, AdamW, LayerNorm, scales, decay, loss stay FP32).
    Bf16,
}

impl From<CliPrecision> for PrecisionMode {
    fn from(value: CliPrecision) -> Self {
        match value {
            CliPrecision::Fp32 => PrecisionMode::Fp32,
            CliPrecision::Bf16 => PrecisionMode::Bf16,
        }
    }
}

/// Resolves `--bf16` / `--precision <fp32|bf16>` into an optional explicit [`PrecisionMode`] override.
///
/// Returns `Ok(None)` when neither flag was passed (so `--resume`/`--finetune`/`--grpo` inherit
/// the checkpoint's configured precision and fresh runs default to `Fp32`).
pub fn resolve_precision_override(args: &CliArgs) -> Result<Option<PrecisionMode>> {
    if args.bf16 && args.precision == Some(CliPrecision::Fp32) {
        bail!("--bf16 and --precision fp32 are mutually exclusive; specify only one");
    }
    if args.bf16 {
        Ok(Some(PrecisionMode::Bf16))
    } else {
        Ok(args.precision.map(PrecisionMode::from))
    }
}

pub(crate) fn log_amp_policy_warning(policy: AmpPolicy, backend_name: &str) {
    if policy.fallback_to_fp32 {
        eprintln!(
            "[WARN][precision] --bf16 requested, but backend '{}' does not report general DType::BF16 support; falling back to FP32 compute",
            backend_name
        );
    }
}

/// Command-line interface for training and generating with Spiking-RWKV × BitNet b1.58.
#[derive(Parser, Debug, Clone)]
#[command(
    name = "snn-cli",
    version,
    about = "Spiking-RWKV x BitNet b1.58 training and multiplication-free generation CLI"
)]
pub struct CliArgs {
    /// Path to training corpus text file or pre-tokenized `.bin` dataset
    /// (auto-detected via `SNNT0001` magic or `.bin` extension; required when not using `--generate` or `--data-bin`).
    #[arg(long)]
    pub data: Option<PathBuf>,

    /// Explicit path to a pre-tokenized `.bin` dataset (`SNNT0001` `u32` or `SNNT0002` `u16` format)
    /// for fast `< 0.5s` loading. Also accepts `--train-bin` as an alias.
    #[arg(long, alias = "train-bin")]
    pub data_bin: Option<PathBuf>,

    /// Official TerSpike v2 model preset (`115m`, `500m`, or `3b`, case-insensitive).
    /// Sets official defaults for `d_model`, `n_layers`, `ffn_mult`, `decay_lora_rank`,
    /// `vocab_size=16384`, `max_spike_level=2`, `bitlinear_all=true`, `dynamic_decay=true`,
    /// `anchored_decay=true`, `tie_embeddings=true`, `batch_size`, and `seq_len`.
    /// Any explicit CLI flag overrides the preset value.
    #[arg(long)]
    pub preset: Option<ModelPreset>,

    /// Run zero-allocation analytical parameter, training VRAM, `.snnp` size, `O(1)` state,
    /// and target GPU feasibility estimation, print the report, and exit 0 without loading
    /// datasets or allocating model tensors.
    #[arg(long, default_value_t = false)]
    pub dry_run_vram: bool,

    /// Enable Supervised Fine-Tuning (SFT) mode with response-only masked cross-entropy loss
    /// (`loss_mask == 1.0` on `<|think|>...<|/think|>` + response + `<|eos|>`, `0.0` on prompt & pad).
    #[arg(long, default_value_t = false)]
    pub sft: bool,

    /// Path to SFT JSONL dataset (`{"user", "think"?, "assistant"}` or `{"instruction", "input"?, "output"}`).
    #[arg(long)]
    pub sft_data: Option<PathBuf>,

    /// Pre-tokenize `--data` into a compact binary `.bin` dataset written atomically to `--out`
    /// (`b"SNNT0001"` header + raw LE `u32` token IDs).
    #[arg(long, default_value_t = false)]
    pub prepare_data: bool,

    /// Number of training optimizer steps.
    #[arg(long, default_value_t = 1000)]
    pub steps: usize,

    /// Optional global cosine LR horizon across initial + `--resume` runs (`1..=total_steps`).
    /// When set, warmup and cosine decay are evaluated on global step over `1..=total_steps`.
    /// When omitted, LR uses local step over `1..=steps` (default behavior).
    #[arg(long)]
    pub total_steps: Option<usize>,

    /// Comma-separated device indices for single-GPU selection (`--devices 0`) or
    /// pure-Rust Multi-GPU Synchronous DDP (`--devices 0,1`).
    /// When `>= 2` devices are specified, `--batch-size` and `--grad-accum` are **per-GPU**
    /// (e.g., `--devices 0,1 --batch-size 4 --grad-accum 8` equals single-GPU
    /// `--batch-size 8 --grad-accum 8` = `65,536 tok/step` at `seq_len=1024`).
    #[arg(long)]
    pub devices: Option<String>,

    /// Enable GPU-side BF16 wire compression for large 2D weight gradients (`numel > 4096`)
    /// during Multi-GPU Sync-DDP all-reduce (cuts PCIe/eGPU gradient transfer bytes in half;
    /// small 1D/sensitive gradients `<= 4096` such as LayerNorm, biases, `time_decay_raw`, and
    /// scales stay in exact FP32). Enabled by default; pass `--no-ddp-bf16-sync` or
    /// `--ddp-bf16-sync=false` to force exact FP32 wire sync for every parameter.
    #[arg(
        long,
        default_value_t = true,
        num_args = 0..=1,
        default_missing_value = "true",
        action = clap::ArgAction::Set,
        overrides_with = "no_ddp_bf16_sync"
    )]
    pub ddp_bf16_sync: bool,

    /// Disable BF16 wire compression during Multi-GPU Sync-DDP all-reduce (forces exact FP32
    /// wire sync + FP64 deterministic averaging for every parameter).
    #[arg(long, default_value_t = false, overrides_with = "ddp_bf16_sync")]
    pub no_ddp_bf16_sync: bool,

    /// Enable bucketed async overlap gradient All-Reduce during Multi-GPU Sync-DDP
    /// (overlaps top-to-bottom 16 MiB parameter buckets across GPU D2H, cross-rank BF16/FP32
    /// reduction, and GPU H2D re-upload while maintaining exact rank-0 == rank-1 weight parity).
    #[arg(long, default_value_t = false)]
    pub ddp_overlap: bool,

    /// Enable GPU-side blockwise symmetric INT8 gradient wire compression (256-element blocks,
    /// `~1.015 B/param` PCIe D2H/H2D, zero extra persistent GPU VRAM, parallel CPU averaging)
    /// during Multi-GPU Sync-DDP all-reduce for large 2D weight gradients (`numel > 4096`),
    /// cutting PCIe wire bytes ~2x vs BF16 (~4x vs FP32) while keeping 1D/small parameters in
    /// exact FP32 + FP64 deterministic averaging.
    #[arg(long, default_value_t = false)]
    pub ddp_int8_sync: bool,

    /// Enable fast training engine (`StepWeightCache` 1x/step quantization, lossless INT8×ternary
    /// forward + lightweight 1-node STE backward, Chunked Fused `Linear + CrossEntropy`,
    /// `DeviceMetricsAccumulator`, `FastAdamWOptimizer`, and Double-Buffered Prefetch DataLoader).
    #[arg(long, default_value_t = false)]
    pub train_fast: bool,

    /// Enable Blockwise 8-bit AdamW optimizer (`128`-element blocks, `~2.06 B/param`, strictly
    /// FP32 master weights; combinable with `--train-fast` or usable standalone).
    #[arg(long, default_value_t = false)]
    pub optim_8bit: bool,

    /// Keep `FastAdamWOptimizer` moment states (`m`, `v`) in host RAM instead of GPU VRAM,
    /// streaming gradients one parameter at a time through CPU AdamW updates (zero persistent
    /// optimizer VRAM; unblocks 3B training on 16–24 GB GPUs).
    #[arg(long, default_value_t = false)]
    pub optim_cpu_offload: bool,

    /// Enable BF16 + Stochastic Rounding master weight updates for 2D linear parameters in
    /// `FastAdamWOptimizer` (1D/sensitive parameters stay exact FP32; unbiased `E[SR(w')] == w'`).
    #[arg(long, default_value_t = false)]
    pub master_bf16_sr: bool,

    /// Enable Muon Newton-Schulz orthogonalization (5-step quintic iteration) on 2D hidden linear
    /// weights in `FastAdamWOptimizer` (exempts 1D params, embeddings, and `lm_head`).
    #[arg(long, default_value_t = false)]
    pub optim_muon: bool,

    /// Ternary weight sign flip-rate dampening threshold (`0.0` disables; e.g. `0.02` dampens any
    /// layer whose ternary sign flip rate exceeds `2%` by `0.5x` LR for that step and logs `flip_rate`).
    #[arg(long, default_value_t = 0.0)]
    pub flip_dampen_thresh: f32,

    /// Token chunk size `C` for Chunked Fused `Linear + CrossEntropy` under `--train-fast`
    /// (default `1024`; bounds peak logit VRAM to `C * vocab_size`).
    #[arg(long, default_value_t = DEFAULT_CE_CHUNK_TOKENS)]
    pub ce_chunk_tokens: usize,

    /// Track and print mean per-step training timing breakdown (`weight_quant_ms`, `forward_ms`,
    /// `ce_loss_ms`, `backward_ms`, `ddp_sync_ms`, `optim_step_ms`, `tok/s`).
    #[arg(long, default_value_t = false)]
    pub profile_train: bool,

    /// Save checkpoints asynchronously on a single background OS thread (bounded channel capacity 1,
    /// atomic `.tmp -> rename`, joining before the next save and cleanly flushing on training end /
    /// Drop) to eliminate disk-I/O training stalls (default `false` for backward compatibility).
    #[arg(long, default_value_t = false)]
    pub async_save: bool,

    /// Eagerly touch/fault all loaded dataset token pages into physical host RAM before training
    /// starts and report resident MiB loaded (eliminates mid-run OS page-fault stalls).
    #[arg(long, default_value_t = false)]
    pub ram_resident: bool,

    /// Curriculum sequence-length schedule as comma-separated `<seq_len>:<progress_fraction>`
    /// stages, e.g. `"256:0.4,512:0.75,1024:1.0"` (`seq_len >= 16`, fractions strictly increasing
    /// in `(0.0, 1.0]`).
    #[arg(long)]
    pub curriculum_seq: Option<String>,

    /// Progressive growing pretraining schedule as comma-separated events, e.g.
    /// `"step=100:width+64,step=200:depth+1"` or `"100:width:64,200:depth:1"`.
    /// Uses identity-preserving `grow_ffn_width` / `grow_depth` + optimizer moment migration.
    #[arg(long)]
    pub progressive_grow: Option<String>,

    /// Training / evaluation batch size (per micro-batch when `--grad-accum > 1`, and
    /// **per-GPU** when `--devices` specifies `>= 2` GPUs, e.g., `--devices 0,1 --batch-size 4 --grad-accum 8`
    /// equals single-GPU `--batch-size 8 --grad-accum 8`, `65,536 tok/step` at `seq_len=1024`).
    /// Defaults to preset recommendation when `--preset` is set, else `16`.
    #[arg(long)]
    pub batch_size: Option<usize>,

    /// Number of gradient accumulation micro-batches per optimizer step (**per-GPU** when
    /// `--devices` specifies `>= 2` GPUs; global effective batch size = `batch_size * grad_accum * world_size`).
    #[arg(long, default_value_t = 1)]
    pub grad_accum: usize,

    /// Training / evaluation sequence length.
    /// Defaults to preset recommendation when `--preset` is set, else `256`.
    #[arg(long)]
    pub seq_len: Option<usize>,

    /// Model hidden dimension (`d_model`).
    /// Defaults to preset value when `--preset` is set, else `256`.
    #[arg(long)]
    pub d_model: Option<usize>,

    /// Number of Spiking-RWKV residual blocks.
    /// Defaults to preset value when `--preset` is set, else `4`.
    #[arg(long)]
    pub n_layers: Option<usize>,

    /// ChannelMix FFN expansion multiplier (`d_ffn = ffn_mult * d_model`).
    /// Defaults to preset value when `--preset` is set, else `4`.
    #[arg(long)]
    pub ffn_mult: Option<usize>,

    /// AdamW learning rate (peak LR after warmup).
    #[arg(long, default_value_t = 1e-3)]
    pub lr: f64,

    /// Optional linear warmup steps (default: auto `(steps / 20).clamp(1, 50)` when `steps >= 20`, else `0`).
    #[arg(long)]
    pub warmup_steps: Option<usize>,

    /// Minimum cosine-annealed learning rate ratio (`min_lr = lr * min_lr_ratio`).
    #[arg(long, default_value_t = 0.1)]
    pub min_lr_ratio: f64,

    /// Learning rate schedule (`cosine` default for backward compatibility, or `wsd` for
    /// Warmup-Stable-Decay).
    #[arg(long, value_enum, default_value_t = LrSchedule::Cosine)]
    pub lr_schedule: LrSchedule,

    /// Fraction of total steps spent in the final decay phase when `--lr-schedule wsd` is used
    /// (default `0.2` = final 20% of steps decay from `lr` down to `lr * min_lr_ratio`).
    #[arg(long, default_value_t = 0.2)]
    pub wsd_decay_ratio: f64,

    /// AdamW weight decay.
    #[arg(long, default_value_t = 0.01)]
    pub weight_decay: f32,

    /// Global gradient norm clipping threshold (0.0 disables clipping).
    #[arg(long, default_value_t = 1.0)]
    pub grad_clip: f32,

    /// Evaluate on validation split every N steps.
    #[arg(long, default_value_t = 100)]
    pub eval_every: usize,

    /// Number of random validation batches averaged per evaluation.
    #[arg(long, default_value_t = 10)]
    pub eval_batches: usize,

    /// Save atomic checkpoint every N steps (always saves at final step too).
    #[arg(long, default_value_t = 200)]
    pub save_every: usize,

    /// Validation split ratio in `[0.0, 1.0)`.
    #[arg(long, default_value_t = DEFAULT_VAL_RATIO)]
    pub val_ratio: f64,

    /// Directory for atomic checkpoints (`latest.safetensors` + `config.json`).
    #[arg(long, default_value = "checkpoints")]
    pub ckpt_dir: PathBuf,

    /// Optional path to HuggingFace `tokenizer.json` for BPE/subword mode.
    /// When omitted, defaults to UTF-8 byte mode (`vocab_size = 256`).
    #[arg(long)]
    pub tokenizer: Option<PathBuf>,

    /// Disable BitLinear on `SpikingChannelMix::v_proj` (use dense FP32 Linear).
    #[arg(long, default_value_t = false)]
    pub no_bitlinear_v: bool,

    /// Disable BitLinear on `SpikingTimeMix::o_proj` (use dense FP32 Linear).
    #[arg(long, default_value_t = false)]
    pub no_bitlinear_o: bool,

    /// Enable Phase 3 full-block BitNet b1.58 (`Int8BitLinear` on TimeMix r/k/v and
    /// ChannelMix k/r, keeping `embed` and `lm_head` high-precision).
    /// Auto-enabled by `--preset` unless overridden with `--no-bitlinear-all` or `--bitlinear-all=false`.
    #[arg(
        long,
        num_args = 0..=1,
        default_missing_value = "true",
        action = clap::ArgAction::Set,
        overrides_with = "no_bitlinear_all"
    )]
    pub bitlinear_all: Option<bool>,

    /// Explicitly disable `--bitlinear-all` (overrides `--preset`).
    #[arg(long, default_value_t = false, overrides_with = "bitlinear_all")]
    pub no_bitlinear_all: bool,

    /// Enable TerSpike v2 data-dependent dynamic time decay (RWKV-6 LoRA per-token decay).
    /// Auto-enabled by `--preset` unless overridden with `--no-dynamic-decay` or `--dynamic-decay=false`.
    #[arg(
        long,
        num_args = 0..=1,
        default_missing_value = "true",
        action = clap::ArgAction::Set,
        overrides_with = "no_dynamic_decay"
    )]
    pub dynamic_decay: Option<bool>,

    /// Explicitly disable `--dynamic-decay` (overrides `--preset`).
    #[arg(long, default_value_t = false, overrides_with = "dynamic_decay")]
    pub no_dynamic_decay: bool,

    /// Low-rank bottleneck dimension for `--dynamic-decay` LoRA projections
    /// (defaults to preset rank when `--preset` is set, else `64`).
    #[arg(long)]
    pub decay_lora_rank: Option<usize>,

    /// Enable Fixed-Anchor Multiscale Decay (`anchored_decay`): stores learnable deltas around
    /// the fixed multiscale anchor `w_c = -0.37 .. -5.50` so AdamW weight decay pulls deltas
    /// toward `0` instead of collapsing long-range decay channels.
    /// Auto-enabled by `--preset` unless overridden with `--no-anchored-decay` or `--anchored-decay=false`.
    #[arg(
        long,
        num_args = 0..=1,
        default_missing_value = "true",
        action = clap::ArgAction::Set,
        overrides_with = "no_anchored_decay"
    )]
    pub anchored_decay: Option<bool>,

    /// Explicitly disable `--anchored-decay` (overrides `--preset`).
    #[arg(long, default_value_t = false, overrides_with = "anchored_decay")]
    pub no_anchored_decay: bool,

    /// Tie input token embedding and output LM head weights (`ln_out(h) @ embed.weight^T`),
    /// eliminating duplicate LM head parameters and storage.
    /// Auto-enabled by `--preset` unless overridden with `--no-tie-embeddings` or `--tie-embeddings=false`.
    #[arg(
        long,
        num_args = 0..=1,
        default_missing_value = "true",
        action = clap::ArgAction::Set,
        overrides_with = "no_tie_embeddings"
    )]
    pub tie_embeddings: Option<bool>,

    /// Explicitly disable `--tie-embeddings` (overrides `--preset`).
    #[arg(long, default_value_t = false, overrides_with = "tie_embeddings")]
    pub no_tie_embeddings: bool,

    /// Enable gradient checkpointing (block-level activation recomputation + Burn balanced
    /// checkpointing) to cut peak activation VRAM from `O(n_layers)` to `O(1)` blocks.
    #[arg(long, default_value_t = false)]
    pub grad_checkpoint: bool,

    /// Explicitly disable gradient checkpointing (useful to turn off `grad_checkpoint`
    /// saved in a checkpoint's `config.json` on `--resume`, `--finetune`, `--grpo`, or
    /// `--dry-run-vram` without manually editing `config.json`).
    #[arg(long, default_value_t = false, conflicts_with = "grad_checkpoint")]
    pub no_grad_checkpoint: bool,

    /// Selective gradient checkpointing interval `N` (checkpoint layers where `layer_idx % N == 0`).
    /// `0` falls back to `--grad-checkpoint` boolean behavior; `1` checkpoints every layer;
    /// `2` checkpoints every 2nd layer (~50% less recompute); `3` checkpoints every 3rd layer.
    #[arg(long)]
    pub grad_checkpoint_every: Option<usize>,

    /// Enable sparse spike `dW = S^T @ dY` kernel for `BitLinear` backward under `--train-fast`
    /// (skips ~91% zero spikes while preserving exact `dX` and FP32 `gamma`).
    #[arg(long, default_value_t = false)]
    pub sparse_spike_dw: bool,

    /// Enable BF16 Mixed Precision (Autocast) during training/forward passes (shorthand for
    /// `--precision bf16`). Master weights, AdamW moments, LayerNorm, AbsMean/AbsMax scales,
    /// `time_decay_raw`/`exp(-exp(w))`, and CrossEntropy/GRPO/KD losses remain FP32.
    #[arg(long, default_value_t = false)]
    pub bf16: bool,

    /// Compute precision policy (`fp32` default, or `bf16` mixed-precision autocast).
    /// Overrides checkpoint precision when passed explicitly on `--resume`, `--finetune`, or `--grpo`.
    #[arg(long, value_enum)]
    pub precision: Option<CliPrecision>,

    /// Enable Task 8 dense RWKV baseline (`silu` TimeMix + `relu(x)^2` ChannelMix + dense FP32
    /// linear layers) for apples-to-apples ablation vs Spiking-RWKV × BitNet.
    #[arg(long, default_value_t = false)]
    pub dense_rwkv: bool,

    /// Enable Non-Spiking Ternary RWKV ablation (`silu` TimeMix + `relu(x)^2` ChannelMix with
    /// ternary BitNet b1.58 weights and no LIF spiking). Mutually exclusive with `--dense-rwkv`.
    #[arg(long, default_value_t = false)]
    pub no_spike_ternary: bool,

    /// Enable Task 7 Stage B GRPO (RLVR) post-training mode.
    #[arg(long, default_value_t = false)]
    pub grpo: bool,

    /// Path to GRPO JSONL dataset (`{"user", "expected_answer"?, "rust_test"?, "responses": [...]?}`).
    #[arg(long)]
    pub grpo_data: Option<PathBuf>,

    /// Number of responses per prompt group for `--grpo` (default `4`).
    #[arg(long, default_value_t = 4)]
    pub grpo_group_size: usize,

    /// KL divergence penalty coefficient against the frozen reference policy for `--grpo` (default `0.04`).
    #[arg(long, default_value_t = 0.04)]
    pub grpo_kl_beta: f32,

    /// PPO/GRPO importance-ratio clipping epsilon for `--grpo` (default `0.2`).
    #[arg(long, default_value_t = 0.2)]
    pub grpo_clip_eps: f32,

    /// Minimum firing-rate collapse guardrail threshold during `--grpo` (default `0.01`).
    #[arg(long, default_value_t = 0.01)]
    pub grpo_fire_min: f32,

    /// Maximum firing-rate saturation guardrail threshold during `--grpo` (default `0.40`).
    #[arg(long, default_value_t = 0.40)]
    pub grpo_fire_max: f32,

    /// Optional teacher checkpoint directory for Task 7 Stage C Knowledge Distillation (`--kd-teacher`).
    #[arg(long)]
    pub kd_teacher: Option<PathBuf>,

    /// Blending weight for logit KL distillation loss (`(1 - alpha) * CE + alpha * T^2 * KL`, default `0.5`).
    #[arg(long, default_value_t = 0.5)]
    pub kd_alpha: f32,

    /// Distillation softmax temperature `T` for `--kd-teacher` (default `2.0`).
    #[arg(long, default_value_t = 2.0)]
    pub kd_temp: f32,

    /// Optional hidden-state MSE distillation weight when teacher and student `d_model` match (default `0.0`).
    #[arg(long, default_value_t = 0.0)]
    pub kd_hidden_weight: f32,

    /// Export a Hugging Face release bundle (`model.snnp`, `config.json`, `tokenizer.json`,
    /// `decay_diagnostics.json`, and Model Card `README.md`) to `<OUT_DIR>`.
    #[arg(long)]
    pub export_hf: Option<PathBuf>,

    /// LIF membrane leak factor `beta` (default matches `LifConfig::default()`).
    #[arg(long, default_value_t = 0.5)]
    pub beta: f32,

    /// LIF firing threshold `v_th` (default matches `LifConfig::default()`).
    #[arg(long, default_value_t = 1.0)]
    pub v_th: f32,

    /// LIF maximum integer spike level `D` (`1` = binary 0/1 spikes, `>1` = ISN).
    /// Defaults to `2` when `--preset` is set, else `1`.
    #[arg(long)]
    pub max_spike_level: Option<u32>,

    /// Use hard membrane reset instead of soft reset in LIF neurons.
    #[arg(long, default_value_t = false)]
    pub hard_reset: bool,

    /// Enable bipolar LIF spikes (`{-1, 0, +1}` for `D=1`, `[-D, +D]` for ISN `D>1`).
    #[arg(long, default_value_t = false)]
    pub bipolar: bool,

    /// Deterministic RNG seed for data sampling, initialization, and generation.
    #[arg(long, default_value_t = 42)]
    pub seed: u64,

    /// Run text generation from `--ckpt-dir` instead of training.
    #[arg(long, default_value_t = false)]
    pub generate: bool,

    /// Run interactive & piped multi-turn chat mode with persistent O(1) `PackedRwkvState`.
    /// Supports `--load-packed <model.snnp> [--packed-gpu]` or `--ckpt-dir <dir>`,
    /// `/reset` to clear state, and `/quit` or EOF to exit cleanly.
    #[arg(long, default_value_t = false)]
    pub chat: bool,

    /// Show `<|think|>...<|/think|>` reasoning blocks in `--chat` output (default `true`;
    /// pass `--show-think=false` to hide reasoning spans from final display).
    #[arg(
        long,
        default_value_t = true,
        num_args = 0..=1,
        default_missing_value = "true",
        action = clap::ArgAction::Set
    )]
    pub show_think: bool,

    /// Stop generation early when `<|eos|>` is sampled (defaults to `true` in `--chat`,
    /// `false` in `--generate`; accepts optional `true`/`false`).
    #[arg(
        long,
        num_args = 0..=1,
        default_missing_value = "true",
        action = clap::ArgAction::Set
    )]
    pub stop_on_eos: Option<bool>,

    /// Disable ALL CLI-side assists (`auto_salience`, `symbol_virtualize`, `trie_bias`,
    /// `auto_recall`, auto-pinning, symbol substitution, and trie logit bias) so pure-model
    /// evaluation and ablation benchmarks are 100% isolated and fair.
    #[arg(long, alias = "pure-model", default_value_t = false)]
    pub no_cli_assist: bool,

    /// Enable Semantic Salience Auto-Pinning into L1 SQLite memory during Prefill
    /// (enabled by default; pass `--no-auto-salience` or `--auto-salience=false` to disable).
    #[arg(
        long,
        default_value_t = true,
        num_args = 0..=1,
        default_missing_value = "true",
        action = clap::ArgAction::Set,
        overrides_with = "no_auto_salience"
    )]
    pub auto_salience: bool,

    /// Disable Semantic Salience Auto-Pinning during Prefill.
    #[arg(long, default_value_t = false, overrides_with = "auto_salience")]
    pub no_auto_salience: bool,

    /// Print extracted Semantic Salience spans (`range`, `axis`, `score`, decoded text)
    /// after Prefill in `--chat` and `--generate`.
    #[arg(long, default_value_t = false)]
    pub show_salience: bool,

    /// Enable Layer A lossless Symbol Virtualization (`UUID`, `SHA/HEX`, `IPv4`, `MAC`, `base64`
    /// -> `ID_1`, `ID_2`, ...) before Prefill and streaming expansion during Decode
    /// (enabled by default; pass `--no-symbol-virtualize` or `--symbol-virtualize=false` to disable).
    #[arg(
        long,
        default_value_t = true,
        num_args = 0..=1,
        default_missing_value = "true",
        action = clap::ArgAction::Set,
        overrides_with = "no_symbol_virtualize"
    )]
    pub symbol_virtualize: bool,

    /// Disable Layer A Symbol Virtualization.
    #[arg(long, default_value_t = false, overrides_with = "symbol_virtualize")]
    pub no_symbol_virtualize: bool,

    /// Enable Layer B Entropy-Gated Token Trie logit biasing during Decode
    /// (enabled by default; pass `--no-trie-bias` or `--trie-bias=false` to disable).
    #[arg(
        long,
        default_value_t = true,
        num_args = 0..=1,
        default_missing_value = "true",
        action = clap::ArgAction::Set,
        overrides_with = "no_trie_bias"
    )]
    pub trie_bias: bool,

    /// Disable Layer B Entropy-Gated Token Trie logit biasing.
    #[arg(long, default_value_t = false, overrides_with = "trie_bias")]
    pub no_trie_bias: bool,

    /// Maximum additive logit bias for Layer B Token Trie suffix matches
    /// (default `1.5`, conservative per StateSMix to avoid distorting base distributions).
    #[arg(long, default_value_t = 1.5)]
    pub trie_bias_max: f32,

    /// Enable Layer C Hesitation-Triggered Auto-Recall via O(1) `PackedRwkvState::clone()` fork
    /// with strict entropy information-gain rollback gate (default `false`, explicit opt-in).
    #[arg(long, default_value_t = false)]
    pub auto_recall: bool,

    /// Absolute next-token logit entropy threshold (bits) used as fallback on step 0 or when
    /// `--auto-recall-rel-delta 0` disables relative EMA mode (default `3.5`).
    #[arg(long, default_value_t = 3.5)]
    pub auto_recall_entropy: f32,

    /// Relative entropy spike (bits) above the running EMA (`H_t - ema_H >= rel_delta`) required
    /// to trigger Layer C Auto-Recall across model sizes (BeyondUncertainty lesson; default `1.2`,
    /// set `0.0` to use pure absolute `--auto-recall-entropy` mode).
    #[arg(long, default_value_t = 1.2)]
    pub auto_recall_rel_delta: f32,

    /// Minimum entropy reduction (bits) required to accept a Layer C forked state
    /// (`H_recall < H_orig - min_gain`, default `1.0`).
    #[arg(long, default_value_t = 1.0)]
    pub auto_recall_min_gain: f32,

    /// Minimum decode steps between consecutive Layer C Auto-Recall attempts (default `16`).
    #[arg(long, default_value_t = 16)]
    pub auto_recall_cooldown: usize,

    /// Maximum Layer C state forks allowed per generation turn (State Tuning / stateswap lesson;
    /// default `4`, set `0` for unlimited).
    #[arg(long, default_value_t = 4)]
    pub auto_recall_max_forks: usize,

    /// Print Software KV-Assist (Layers A/B/C) summary after generation / chat turn:
    /// virtualized symbol count, Trie registered entries & bias fires, and Layer C
    /// fork triggers / accepts / mean `clone()` µs.
    #[arg(long, default_value_t = false)]
    pub show_kv_assist: bool,

    /// Input prompt text for `--generate`.
    #[arg(long, default_value = "")]
    pub prompt: String,

    /// Maximum number of tokens to generate.
    #[arg(long, default_value_t = 128)]
    pub max_tokens: usize,

    /// Sampling temperature (`0.0` = deterministic greedy argmax).
    #[arg(long, default_value_t = 0.8)]
    pub temperature: f32,

    /// Top-k sampling cutoff (`0` = disabled).
    #[arg(long, default_value_t = 40)]
    pub top_k: usize,

    /// Use bit-packed `PackedSpikingRwkv` (`AND + POPCNT`) inference during `--generate`.
    #[arg(long, default_value_t = false)]
    pub packed: bool,

    /// Use fast CPU inference engine (`FastPackedSpikingRwkv`: column-major event-driven
    /// `BitLinear` + SIMD `Int8BitLinear` + persistent thread pool) during `--generate`,
    /// `--chat`, and `--bench-context`.
    #[arg(long, default_value_t = false)]
    pub cpu_fast: bool,

    /// Worker thread count for `--cpu-fast` (default: auto-detected CPU thread count).
    #[arg(long)]
    pub threads: Option<usize>,

    /// Enable load-time per-row INT8 quantization for `lm_head` (works with BOTH `--cpu-fast`
    /// and `--gpu-fast`; automatically enables `--cpu-fast` when neither `--gpu-fast` nor
    /// `--packed-gpu` is set).
    #[arg(long, default_value_t = false)]
    pub lm_head_int8: bool,

    /// Print a layer-wise 1-token CPU profiling table (`us/tok` and `%` share per category)
    /// after `--generate`, `--chat`, or `--bench-context` when running on CPU (`--packed`,
    /// `--load-packed`, or `--cpu-fast`).
    #[arg(long, default_value_t = false)]
    pub profile_cpu: bool,

    /// Use GPU-accelerated bit-packed `GpuPackedSpikingRwkv` (`AND + POPCNT` + `Int8BitPlane`)
    /// inference during `--generate` and `--bench-context` (requires `cuda`, `vulkan`, or `metal`
    /// Cargo feature and a compatible GPU device).
    #[arg(long, default_value_t = false)]
    pub packed_gpu: bool,

    /// Use event-driven 2-bit GPU fast inference engine (`FastGpuSpikingRwkv`, zero intermediate
    /// host syncs, `O(1)` device-resident `GpuRwkvState`, optional `--lm-head-int8`) in
    /// `--generate`, `--chat`, and `--bench-context` (falls back to `"cpu-sim"` on `--features cpu`).
    #[arg(long, default_value_t = false)]
    pub gpu_fast: bool,

    /// Run CPU reference `PackedSpikingRwkv` and `FastGpuSpikingRwkv` side-by-side for prompt +
    /// generated tokens (default 16 tokens when invoked standalone) and report `max_logits_diff`
    /// and top-1 token match rate.
    #[arg(long, default_value_t = false)]
    pub verify_gpu_fast: bool,

    /// Accumulate and print `GpuProfileAccumulator::format_table` (`spike_bitlinear_us`,
    /// `int8_bitlinear_us`, `rwkv_decay_lif_us`, `lm_head_us`, `host_sync_us`, `MB/tok`, `tok/s`)
    /// when running `--gpu-fast`.
    #[arg(long, default_value_t = false)]
    pub profile_gpu: bool,

    /// ChannelMix `k_proj` runtime column-selection pruning mode (`none`, `int8-zero`, `teal`,
    /// `wina`) applied across packed/fast inference engines (`--generate`, `--chat`,
    /// `--bench-context`, `--eval-ppl`).
    #[arg(long, default_value = "none")]
    pub cmix_k_prune_mode: String,

    /// Target sparsity ratio in `[0.0, 1.0)` for `--cmix-k-prune-mode` (e.g. `0.125`, `0.25`,
    /// `0.375`, `0.50`). Must be `0.0` when `--cmix-k-prune-mode none`.
    #[arg(long, default_value_t = 0.0)]
    pub cmix_k_sparsity: f32,

    /// Evaluate deterministic fixed-window validation perplexity (`--eval-ppl`) over `--data-bin`
    /// or `--data` using the selected inference engine (`--packed`, `--cpu-fast`, `--packed-gpu`,
    /// `--gpu-fast`, `--lm-head-int8`, and optional `--cmix-k-prune-mode`).
    #[arg(long, default_value_t = false)]
    pub eval_ppl: bool,

    /// Maximum number of validation tokens evaluated in `--eval-ppl` (default `2048`).
    #[arg(long, default_value_t = 2048)]
    pub eval_ppl_tokens: usize,

    /// Optional JSON output path for benchmark/profile telemetry across `--generate`, `--chat`,
    /// `--bench-context`, and `--eval-ppl` (records `no_cli_assist`, effective assist flags,
    /// `cmix_k_prune_mode`, `cmix_k_sparsity`, latency p50/p95, and expanded `GpuStepProfile`).
    #[arg(long, alias = "bench-json")]
    pub profile_json: Option<PathBuf>,

    /// During `--generate`, run both standard and packed inference side-by-side and
    /// report maximum logit difference and token match rate.
    #[arg(long, default_value_t = false)]
    pub verify_packed: bool,

    /// Export a compact bit-packed `.snnp` checkpoint (after training, during `--generate`,
    /// or standalone conversion when paired with `--ckpt-dir`).
    #[arg(long)]
    pub export_packed: Option<PathBuf>,

    /// Load a compact `.snnp` packed checkpoint directly via `PackedSpikingRwkv::load_packed`
    /// without loading Burn FP32 safetensors (used by `--generate` and `--bench-context`).
    #[arg(long)]
    pub load_packed: Option<PathBuf>,

    /// Run Phase 4 long-context O(1) recurrent state benchmark using `PackedSpikingRwkv`.
    #[arg(long, default_value_t = false)]
    pub bench_context: bool,

    /// Total streaming context length for `--bench-context`.
    #[arg(long, default_value_t = 65536)]
    pub context_len: usize,

    /// Comma-separated token checkpoints for `--bench-context`.
    #[arg(long, default_value = "1024,4096,16384,32768,65536")]
    pub bench_checkpoints: String,

    /// Run Phase 4 1B/3B/7B scale memory budget table and live BitPlane `AND + POPCNT`
    /// GEMV benchmark suite (`snn_kernels::benchmark_scale_gemv_suite`).
    #[arg(long, default_value_t = false)]
    pub bench_scale: bool,

    /// Train a pure-Rust ByteLevel BPE tokenizer from `--data` and save to `--out`.
    #[arg(long, default_value_t = false)]
    pub train_tokenizer: bool,

    /// Maximum corpus size in MiB streamed into a newline-bounded temp slice for `--train-tokenizer`
    /// (`0` disables slicing and uses the full corpus).
    #[arg(long, default_value_t = DEFAULT_TRAIN_TOKENIZER_MAX_MB)]
    pub train_tokenizer_max_mb: usize,

    /// Target vocabulary size for `--train-tokenizer` (default `4096`, or `16384` with `--preset`)
    /// or explicit vocabulary override for `--dry-run-vram`.
    #[arg(long)]
    pub vocab_size: Option<usize>,

    /// Minimum pair frequency for `--train-tokenizer`.
    #[arg(long, default_value_t = 2)]
    pub min_frequency: u64,

    /// Output file path for `--train-tokenizer` (`tokenizer.json`) or `--prepare-data` (`*.bin`).
    #[arg(long)]
    pub out: Option<PathBuf>,

    /// Optional prompt for live periodic sample generation via `PackedSpikingRwkv` after each eval.
    #[arg(long)]
    pub sample_prompt: Option<String>,

    /// Number of tokens generated per live `--sample-prompt` probe after each eval.
    #[arg(long, default_value_t = 48)]
    pub sample_tokens: usize,

    /// Resume training from an existing checkpoint in `--ckpt-dir` (`latest.safetensors`,
    /// `config.json`, and optional `trainer_state.json`). Runs `--steps` additional steps
    /// starting at `completed_steps` with warmup + cosine LR across the requested run.
    #[arg(long, default_value_t = false)]
    pub resume: bool,

    /// Fine-tune from pretrained weights & config in `<SRC_CKPT_DIR>`, resetting the step
    /// counter to 0 with a fresh warmup + cosine LR schedule (`--lr`) and saving checkpoints
    /// into `--ckpt-dir`.
    #[arg(long)]
    pub finetune: Option<PathBuf>,

    /// Keskar et al. repetition penalty over the last 64 tokens during `--generate`
    /// (`1.0` = disabled, `> 1.0` discourages repetition).
    #[arg(long, default_value_t = 1.0)]
    pub rep_penalty: f32,

    /// Number of timed iterations per shape for `--bench-scale`.
    #[arg(long, default_value_t = 100)]
    pub bench_iters: usize,

    /// Diagnose per-layer `time_decay_raw` half-life distribution from `--ckpt-dir` or `--load-packed`.
    #[arg(long, default_value_t = false)]
    pub diagnose_decay: bool,

    /// Optional JSON output path for `--diagnose-decay` (`DecayDiagnosticsReport`).
    #[arg(long)]
    pub diagnose_json: Option<PathBuf>,

    /// Enable TerSpike v2 Autonomous Growth / Biphasic Sleep (NREM <-> REM) controller.
    #[arg(long, default_value_t = false)]
    pub sleep_cycle: bool,

    /// Maximum parameter budget for `--sleep-cycle` before automatic stop (default `80_000_000`).
    #[arg(long, default_value_t = 80_000_000)]
    pub sleep_max_params: usize,

    /// Maximum number of transformer/RWKV layers for `--sleep-cycle` before automatic stop (default `24`).
    #[arg(long, default_value_t = 24)]
    pub sleep_max_layers: usize,

    /// Maximum number of autonomous sleep generations to run (default `5`).
    #[arg(long, default_value_t = 5)]
    pub sleep_max_generations: usize,

    /// Minimum FFN channel width survival ratio `S_width` required to continue growing width
    /// before transitioning to depth growth (default `0.60`).
    #[arg(long, default_value_t = 0.60)]
    pub sleep_min_survival: f32,

    /// Per-layer FFN width expansion ratio during REM `GrowWidth` (rounded up to multiples of 32,
    /// min 32; default `0.20` = `+20%`).
    #[arg(long, default_value_t = 0.20)]
    pub sleep_width_grow_ratio: f32,

    /// Number of high-temperature (`T ~ 1.0`) dream rollouts generated via forked `PackedRwkvState`
    /// during REM sleep (`0` disables dream rollouts and trains directly on base corpus / aux JSONL).
    #[arg(long, default_value_t = 0)]
    pub sleep_dream_rollouts: usize,

    /// Number of REM exploration training steps per generation (default `200`).
    #[arg(long, default_value_t = 200)]
    pub sleep_rem_steps: usize,

    /// Number of NREM low-LR cooldown steps per generation before physical pruning (default `50`).
    #[arg(long, default_value_t = 50)]
    pub sleep_nrem_steps: usize,

    /// Number of post-pruning NREM readaptation FT steps (`0` = auto 8% of REM+NREM steps, min 1; default `0`).
    #[arg(long, default_value_t = 0)]
    pub sleep_readapt_steps: usize,

    /// Cold-start learning-rate boost multiplier (`1.5..=2.0`) applied exclusively to newly grown
    /// parameters during REM sleep (default `1.75`).
    #[arg(long, default_value_t = 1.75)]
    pub sleep_cold_start_boost: f32,

    /// Minimum validation loss improvement `eps_val` (`delta_val_loss < -eps_val`) counted as
    /// genuine progress by the automatic transition state machine (default `0.001`).
    #[arg(long, default_value_t = 0.001)]
    pub sleep_eps_val: f32,

    /// Minimum residual layer contribution `S_depth` threshold for retaining a newly grown depth
    /// block (default `0.05`).
    #[arg(long, default_value_t = 0.05)]
    pub sleep_theta_layer: f32,

    /// Maximum allowed `eff_ops` for passing the Atomic Wake Gate (default `0.10` = `10%`).
    #[arg(long, default_value_t = 0.10)]
    pub sleep_max_eff_ops: f32,

    /// Minimum FFN channel importance threshold `I_{l,i}` below which channels become eligible for
    /// 32-channel aligned physical pruning during NREM (default `0.001`).
    #[arg(long, default_value_t = 0.001)]
    pub sleep_prune_min_importance: f32,

    /// Optional auxiliary L2/L3 JSONL trace dataset mixed with base corpus replay (`>= 50%` base
    /// corpus preserved) during REM sleep.
    #[arg(long)]
    pub sleep_aux_jsonl: Option<PathBuf>,
}

impl CliArgs {
    /// Returns whether Semantic Salience Auto-Pinning is enabled for Prefill.
    /// Forced `false` when `--no-cli-assist` / `--pure-model` is active.
    pub fn auto_salience_enabled(&self) -> bool {
        !self.no_cli_assist && self.auto_salience && !self.no_auto_salience
    }

    /// Returns whether Layer A lossless Symbol Virtualization is enabled.
    /// Forced `false` when `--no-cli-assist` / `--pure-model` is active.
    pub fn symbol_virtualize_enabled(&self) -> bool {
        !self.no_cli_assist && self.symbol_virtualize && !self.no_symbol_virtualize
    }

    /// Returns whether Layer B Entropy-Gated Token Trie logit biasing is enabled.
    /// Forced `false` when `--no-cli-assist` / `--pure-model` is active.
    pub fn trie_bias_enabled(&self) -> bool {
        !self.no_cli_assist && self.trie_bias && !self.no_trie_bias
    }

    /// Returns whether Layer C Hesitation-Triggered Auto-Recall is enabled.
    /// Forced `false` when `--no-cli-assist` / `--pure-model` is active.
    pub fn auto_recall_enabled(&self) -> bool {
        !self.no_cli_assist && self.auto_recall
    }

    /// Parses and validates `--cmix-k-prune-mode` and `--cmix-k-sparsity` into a
    /// [`CmixKPruneConfig`].
    pub fn resolve_cmix_k_prune_config(&self) -> Result<CmixKPruneConfig> {
        let mode = CmixKPruneMode::from_str_opt(self.cmix_k_prune_mode.trim()).ok_or_else(|| {
            anyhow::anyhow!(
                "invalid --cmix-k-prune-mode '{}' (expected one of: none, int8-zero, teal, wina)",
                self.cmix_k_prune_mode
            )
        })?;
        if !self.cmix_k_sparsity.is_finite()
            || self.cmix_k_sparsity < 0.0
            || self.cmix_k_sparsity >= 1.0
        {
            bail!(
                "--cmix-k-sparsity must be finite and in [0.0, 1.0), got {}",
                self.cmix_k_sparsity
            );
        }
        if mode == CmixKPruneMode::None && self.cmix_k_sparsity > 0.0 {
            bail!(
                "--cmix-k-sparsity ({}) requires a non-'none' --cmix-k-prune-mode (int8-zero, teal, or wina)",
                self.cmix_k_sparsity
            );
        }
        let cfg = CmixKPruneConfig::new(mode, self.cmix_k_sparsity);
        cfg.validate().map_err(|msg| {
            anyhow::anyhow!(
                "invalid --cmix-k-prune-mode/--cmix-k-sparsity ({}, {}): {msg}",
                mode,
                self.cmix_k_sparsity
            )
        })?;
        Ok(cfg)
    }

    /// Returns whether the event-driven 2-bit GPU fast engine (`FastGpuSpikingRwkv`) is enabled
    /// (`--gpu-fast` explicitly, or auto-enabled via `--verify-gpu-fast`).
    pub fn gpu_fast_enabled(&self) -> bool {
        self.gpu_fast || self.verify_gpu_fast
    }

    /// Returns whether the fast CPU inference engine (`FastPackedSpikingRwkv`) is enabled
    /// (`--cpu-fast` explicitly, or auto-enabled via `--lm-head-int8` when `--gpu-fast` is off).
    pub fn cpu_fast_enabled(&self) -> bool {
        self.cpu_fast || (self.lm_head_int8 && !self.gpu_fast_enabled())
    }

    /// Returns whether GPU-side BF16 wire compression (`numel > 4096`) is enabled for Sync-DDP.
    pub fn ddp_bf16_sync_enabled(&self) -> bool {
        self.ddp_bf16_sync && !self.no_ddp_bf16_sync
    }

    /// Resolves `d_model` with precedence: explicit `--d-model` > `--preset` > legacy default `256`.
    pub fn resolved_d_model(&self) -> usize {
        self.d_model
            .or_else(|| self.preset.map(|p| p.spec().d_model))
            .unwrap_or(256)
    }

    /// Resolves `n_layers` with precedence: explicit `--n-layers` > `--preset` > legacy default `4`.
    pub fn resolved_n_layers(&self) -> usize {
        self.n_layers
            .or_else(|| self.preset.map(|p| p.spec().n_layers))
            .unwrap_or(4)
    }

    /// Resolves `ffn_mult` with precedence: explicit `--ffn-mult` > `--preset` > legacy default `4`.
    pub fn resolved_ffn_mult(&self) -> usize {
        self.ffn_mult
            .or_else(|| self.preset.map(|p| p.spec().ffn_mult))
            .unwrap_or(4)
    }

    /// Resolves `decay_lora_rank` with precedence: explicit `--decay-lora-rank` > `--preset` > `64`.
    pub fn resolved_decay_lora_rank(&self) -> usize {
        self.decay_lora_rank
            .or_else(|| self.preset.map(|p| p.spec().decay_lora_rank))
            .unwrap_or(64)
    }

    /// Resolves `max_spike_level` with precedence: explicit `--max-spike-level` > `--preset` (`2`) > `1`.
    pub fn resolved_max_spike_level(&self) -> u32 {
        self.max_spike_level
            .or_else(|| self.preset.map(|p| p.spec().max_spike_level))
            .unwrap_or(1)
    }

    /// Resolves `batch_size` with precedence: explicit `--batch-size` > `--preset` > `16`.
    pub fn resolved_batch_size(&self) -> usize {
        self.batch_size
            .or_else(|| self.preset.map(|p| p.spec().default_batch_size))
            .unwrap_or(16)
    }

    /// Resolves `seq_len` with precedence: explicit `--seq-len` > `--preset` > `256`.
    pub fn resolved_seq_len(&self) -> usize {
        self.seq_len
            .or_else(|| self.preset.map(|p| p.spec().default_seq_len))
            .unwrap_or(256)
    }

    /// Resolves target vocab size for `--train-tokenizer`: explicit `--vocab-size` > `--preset` (`16384`) > `4096`.
    pub fn resolved_tokenizer_vocab_size(&self) -> usize {
        self.vocab_size
            .or_else(|| self.preset.map(|p| p.spec().vocab_size))
            .unwrap_or(4096)
    }

    /// Resolves vocab size for `--dry-run-vram`: explicit `--vocab-size` > `--tokenizer` > `--preset` (`16384`) > `256`.
    pub fn resolved_dry_run_vocab_size(&self) -> Result<usize> {
        if let Some(v) = self.vocab_size {
            return Ok(v);
        }
        if let Some(tok_path) = self.tokenizer.as_deref() {
            let tok = TextTokenizer::from_file(tok_path)?;
            return Ok(tok.vocab_size());
        }
        Ok(self.preset.map(|p| p.spec().vocab_size).unwrap_or(256))
    }

    /// Resolves `--bitlinear-all` with precedence: `--no-bitlinear-all` / explicit > `--preset` > `false`.
    pub fn resolved_bitlinear_all(&self) -> bool {
        if self.no_bitlinear_all {
            false
        } else if let Some(v) = self.bitlinear_all {
            v
        } else {
            self.preset.is_some_and(|p| p.spec().use_bitlinear_all)
        }
    }

    /// Resolves `--dynamic-decay` with precedence: `--no-dynamic-decay` / explicit > `--preset` > `false`.
    pub fn resolved_dynamic_decay(&self) -> bool {
        if self.no_dynamic_decay {
            false
        } else if let Some(v) = self.dynamic_decay {
            v
        } else {
            self.preset.is_some_and(|p| p.spec().use_dynamic_decay)
        }
    }

    /// Resolves `--anchored-decay` with precedence: `--no-anchored-decay` / explicit > `--preset` > `false`.
    pub fn resolved_anchored_decay(&self) -> bool {
        if self.no_anchored_decay {
            false
        } else if let Some(v) = self.anchored_decay {
            v
        } else {
            self.preset.is_some_and(|p| p.spec().anchored_decay)
        }
    }

    /// Resolves `--tie-embeddings` with precedence: `--no-tie-embeddings` / explicit > `--preset` > `false`.
    pub fn resolved_tie_embeddings(&self) -> bool {
        if self.no_tie_embeddings {
            false
        } else if let Some(v) = self.tie_embeddings {
            v
        } else {
            self.preset.is_some_and(|p| p.spec().tie_embeddings)
        }
    }

    /// Resolves `--grad-checkpoint` / `--no-grad-checkpoint` for fresh model configs and `--dry-run-vram`.
    pub fn resolved_grad_checkpoint(&self) -> bool {
        let preset_default = false;
        if self.grad_checkpoint {
            true
        } else if self.no_grad_checkpoint {
            false
        } else {
            preset_default
        }
    }

    /// Resolves optional `--grad-checkpoint` / `--no-grad-checkpoint` override for
    /// `--resume`, `--finetune`, and `--grpo`.
    ///
    /// Returns `Ok(None)` when neither flag was passed (so checkpoints preserve their saved setting).
    pub fn resolve_grad_checkpoint_override(&self) -> Result<Option<bool>> {
        if self.grad_checkpoint && self.no_grad_checkpoint {
            bail!(
                "--grad-checkpoint and --no-grad-checkpoint are mutually exclusive; specify only one"
            );
        }
        if self.grad_checkpoint {
            Ok(Some(true))
        } else if self.no_grad_checkpoint {
            Ok(Some(false))
        } else {
            Ok(None)
        }
    }

    /// Resolves `--grad-checkpoint-every` for fresh model configs and `--dry-run-vram` (`0` = fallback to `grad_checkpoint`).
    pub fn resolved_grad_checkpoint_every(&self) -> usize {
        if self.no_grad_checkpoint {
            0
        } else {
            self.grad_checkpoint_every.unwrap_or(0)
        }
    }

    /// Builds a validated [`SpikingRwkvConfig`] applying `--preset` defaults and all explicit CLI overrides.
    pub fn build_model_config(
        &self,
        vocab_size: usize,
        precision: PrecisionMode,
    ) -> Result<SpikingRwkvConfig> {
        let d_model = self.resolved_d_model();
        let n_layers = self.resolved_n_layers();
        let ffn_mult = self.resolved_ffn_mult();
        let max_spike_level = self.resolved_max_spike_level();
        let dynamic_decay = self.resolved_dynamic_decay();
        let decay_lora_rank = self.resolved_decay_lora_rank();

        if self.dense_rwkv && self.no_spike_ternary {
            bail!("--dense-rwkv and --no-spike-ternary are mutually exclusive; specify only one");
        }
        if self.grad_checkpoint && self.no_grad_checkpoint {
            bail!(
                "--grad-checkpoint and --no-grad-checkpoint are mutually exclusive; specify only one"
            );
        }
        if self.no_grad_checkpoint && self.grad_checkpoint_every.is_some_and(|n| n >= 1) {
            bail!(
                "--grad-checkpoint-every {} and --no-grad-checkpoint are mutually exclusive; specify only one",
                self.grad_checkpoint_every.unwrap_or(0)
            );
        }
        if vocab_size == 0 {
            bail!("--vocab-size must be >= 1");
        }
        if d_model == 0 {
            bail!("--d-model must be >= 1");
        }
        if n_layers == 0 {
            bail!("--n-layers must be >= 1");
        }
        if ffn_mult == 0 {
            bail!("--ffn-mult must be >= 1");
        }
        if max_spike_level == 0 {
            bail!("--max-spike-level must be >= 1");
        }
        if dynamic_decay && decay_lora_rank == 0 {
            bail!("--decay-lora-rank must be >= 1 when --dynamic-decay is enabled");
        }

        let lif = LifConfig::new(self.beta, self.v_th, LifConfig::default().surrogate_alpha)
            .with_hard_reset(self.hard_reset)
            .with_max_spike_level(max_spike_level)
            .with_bipolar(self.bipolar);

        let cfg = SpikingRwkvConfig::new(vocab_size, d_model, n_layers)
            .with_ffn_mult(ffn_mult)
            .with_lif(lif)
            .with_bitlinear_v_proj(!self.no_bitlinear_v)
            .with_bitlinear_o_proj(!self.no_bitlinear_o)
            .with_bitlinear_all(self.resolved_bitlinear_all())
            .with_dynamic_decay(dynamic_decay)
            .with_decay_lora_rank(decay_lora_rank)
            .with_tie_embeddings(self.resolved_tie_embeddings())
            .with_grad_checkpoint(self.resolved_grad_checkpoint())
            .with_grad_checkpoint_every(self.resolved_grad_checkpoint_every())
            .with_dense_baseline(self.dense_rwkv)
            .with_no_spike_ternary(self.no_spike_ternary)
            .with_anchored_decay(self.resolved_anchored_decay())
            .with_precision(precision);
        cfg.validate();
        Ok(cfg)
    }
}

/// Runs zero-allocation analytical VRAM, parameter, `.snnp` size, `O(1)` state, and GPU feasibility
/// estimation (`--dry-run-vram`) and prints the formatted report to stdout.
pub fn run_dry_run_vram(args: &CliArgs) -> Result<VramEstimate> {
    let precision = resolve_precision_override(args)?.unwrap_or(PrecisionMode::Fp32);
    let vocab_size = args.resolved_dry_run_vocab_size()?;
    let batch_size = args.resolved_batch_size();
    let seq_len = args.resolved_seq_len();
    let devices = ddp::resolve_devices(args.devices.as_deref())?;
    if batch_size == 0 {
        bail!("--batch-size must be >= 1");
    }
    if seq_len == 0 {
        bail!("--seq-len must be >= 1");
    }
    if args.grad_accum == 0 {
        bail!("--grad-accum must be >= 1");
    }
    if args.ce_chunk_tokens == 0 {
        bail!("--ce-chunk-tokens must be >= 1");
    }
    let model_cfg = args.build_model_config(vocab_size, precision)?;
    let fast_opts = FastVramOptions {
        train_fast: args.train_fast,
        optim_8bit: args.optim_8bit,
        ce_chunk_tokens: args.ce_chunk_tokens,
    };
    let est = estimate_memory_with_fast(&model_cfg, batch_size, seq_len, args.preset, fast_opts);
    if fast_opts.train_fast || fast_opts.optim_8bit {
        print!(
            "{}",
            format_vram_report_with_ddp_and_fast(
                &est,
                devices.len(),
                args.ddp_bf16_sync_enabled(),
                fast_opts,
            )
        );
    } else {
        print!(
            "{}",
            format_vram_report_with_ddp(&est, &devices, args.grad_accum)
        );
    }
    if model_cfg.use_dense_baseline || model_cfg.no_spike_ternary {
        println!(
            "ablation_mode: dense_rwkv={} no_spike_ternary={}",
            model_cfg.use_dense_baseline, model_cfg.no_spike_ternary
        );
    }
    Ok(est)
}

/// Per-step stage timing breakdown (in milliseconds) recorded by `--profile-train`.
#[derive(Debug, Clone, Copy, Default, PartialEq, Serialize, Deserialize)]
pub struct TrainStepTimings {
    pub weight_quant_ms: f64,
    pub forward_ms: f64,
    pub ce_loss_ms: f64,
    pub backward_ms: f64,
    pub ddp_sync_ms: f64,
    pub optim_step_ms: f64,
}

/// Multi-step accumulator for `--profile-train` timing breakdown and throughput (`tok/s`).
#[derive(Debug, Clone, Default, PartialEq, Serialize, Deserialize)]
pub struct TrainProfileAccumulator {
    steps: usize,
    tokens_per_step: u64,
    #[serde(default)]
    total_tokens: u64,
    sum_weight_quant_ms: f64,
    sum_forward_ms: f64,
    sum_ce_loss_ms: f64,
    sum_backward_ms: f64,
    sum_ddp_sync_ms: f64,
    sum_optim_step_ms: f64,
    sum_wall_ms: f64,
}

impl TrainProfileAccumulator {
    pub fn new(tokens_per_step: u64) -> Self {
        Self {
            tokens_per_step,
            ..Self::default()
        }
    }

    #[inline]
    pub fn steps(&self) -> usize {
        self.steps
    }

    pub fn record_step(&mut self, t: TrainStepTimings, wall_ms: f64) {
        self.record_step_with_tokens(t, wall_ms, self.tokens_per_step);
    }

    pub fn record_step_with_tokens(&mut self, t: TrainStepTimings, wall_ms: f64, step_tokens: u64) {
        self.steps += 1;
        self.total_tokens = self.total_tokens.saturating_add(step_tokens);
        self.sum_weight_quant_ms += t.weight_quant_ms.max(0.0);
        self.sum_forward_ms += t.forward_ms.max(0.0);
        self.sum_ce_loss_ms += t.ce_loss_ms.max(0.0);
        self.sum_backward_ms += t.backward_ms.max(0.0);
        self.sum_ddp_sync_ms += t.ddp_sync_ms.max(0.0);
        self.sum_optim_step_ms += t.optim_step_ms.max(0.0);
        self.sum_wall_ms += wall_ms.max(0.0);
    }

    pub fn mean_timings(&self) -> TrainStepTimings {
        if self.steps == 0 {
            return TrainStepTimings::default();
        }
        let inv = 1.0 / (self.steps as f64);
        TrainStepTimings {
            weight_quant_ms: self.sum_weight_quant_ms * inv,
            forward_ms: self.sum_forward_ms * inv,
            ce_loss_ms: self.sum_ce_loss_ms * inv,
            backward_ms: self.sum_backward_ms * inv,
            ddp_sync_ms: self.sum_ddp_sync_ms * inv,
            optim_step_ms: self.sum_optim_step_ms * inv,
        }
    }

    pub fn mean_tok_per_sec(&self) -> f64 {
        if self.steps == 0 || self.sum_wall_ms <= 0.0 {
            return 0.0;
        }
        let tokens = if self.total_tokens > 0 {
            self.total_tokens as f64
        } else {
            (self.steps as f64) * (self.tokens_per_step as f64)
        };
        (tokens * 1000.0) / self.sum_wall_ms
    }

    pub fn format_report(&self, label: &str) -> String {
        let m = self.mean_timings();
        let tok_s = self.mean_tok_per_sec();
        let stage_total = m.weight_quant_ms
            + m.forward_ms
            + m.ce_loss_ms
            + m.backward_ms
            + m.ddp_sync_ms
            + m.optim_step_ms;
        let pct = |v: f64| -> f64 {
            if stage_total > 0.0 {
                (v / stage_total) * 100.0
            } else {
                0.0
            }
        };

        let mut out = String::new();
        let _ = writeln!(
            out,
            "[profile-train] mode={label} | steps={} | weight_quant_ms={:.3} | forward_ms={:.3} | ce_loss_ms={:.3} | backward_ms={:.3} | ddp_sync_ms={:.3} | optim_step_ms={:.3} | tok/s={:.1}",
            self.steps,
            m.weight_quant_ms,
            m.forward_ms,
            m.ce_loss_ms,
            m.backward_ms,
            m.ddp_sync_ms,
            m.optim_step_ms,
            tok_s,
        );
        let _ = writeln!(
            out,
            "=== Training Step Profile ({label}, {} steps, {} tok/step) ===",
            self.steps, self.tokens_per_step
        );
        for (name, val) in [
            ("weight_quant_ms", m.weight_quant_ms),
            ("forward_ms", m.forward_ms),
            ("ce_loss_ms", m.ce_loss_ms),
            ("backward_ms", m.backward_ms),
            ("ddp_sync_ms", m.ddp_sync_ms),
            ("optim_step_ms", m.optim_step_ms),
        ] {
            let _ = writeln!(out, "  {:<18} : {:>9.3} ms ({:>5.1}%)", name, val, pct(val));
        }
        let _ = writeln!(out, "  {:<18} : {:>9.1} tok/s", "tok/s", tok_s);
        out
    }
}

/// Serializable training progress stored atomically in `<ckpt-dir>/trainer_state.json`.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct TrainerState {
    /// Total number of optimizer steps completed across initial + resumed runs.
    pub completed_steps: usize,
    /// Lowest validation cross-entropy loss observed so far (if evaluated).
    pub best_val_loss: Option<f32>,
    /// Cumulative training tokens processed across initial + resumed runs.
    #[serde(default)]
    pub tokens_seen: u64,
}

/// Single JSONL record appended to `<ckpt-dir>/metrics.jsonl` on each logged/eval step.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct MetricsRecord {
    pub step: usize,
    pub tokens_seen: u64,
    pub train_loss: f32,
    pub val_loss: Option<f32>,
    pub ppl: Option<f64>,
    pub fire: f32,
    pub sparsity: f32,
    pub w_zero: f32,
    pub eff_ops: f32,
    pub lr: f64,
    pub tok_s: f64,
    pub elapsed_s: f64,
}

/// Serializable checkpoint metadata stored in `<ckpt-dir>/config.json`.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct CheckpointConfig {
    /// Model architecture and LIF/BitLinear configuration.
    pub model: SpikingRwkvConfig,
    /// Tokenizer kind, path, and vocabulary size.
    pub tokenizer: TokenizerMetadata,
}

/// Result summary from a training run (also inspected by tests).
#[derive(Debug, Clone)]
pub struct TrainSummary {
    pub steps_completed: usize,
    pub final_train_loss: f32,
    pub final_val_loss: Option<f32>,
    pub best_val_loss: Option<f32>,
    pub final_fire_rate: f32,
    pub final_w_zero: f32,
    pub final_eff_ops: f32,
    pub last_sample: Option<String>,
    pub train_profile: Option<TrainProfileAccumulator>,
}

/// Effective CLI-side assist flags after applying `--no-cli-assist` (`--pure-model`).
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq, Serialize, Deserialize)]
pub struct EffectiveCliAssistFlags {
    pub no_cli_assist: bool,
    pub auto_salience: bool,
    pub symbol_virtualize: bool,
    pub trie_bias: bool,
    pub auto_recall: bool,
}

impl EffectiveCliAssistFlags {
    pub fn from_cli(args: &CliArgs) -> Self {
        Self {
            no_cli_assist: args.no_cli_assist,
            auto_salience: args.auto_salience_enabled(),
            symbol_virtualize: args.symbol_virtualize_enabled(),
            trie_bias: args.trie_bias_enabled(),
            auto_recall: args.auto_recall_enabled(),
        }
    }
}

/// Telemetry counters for the 3-layer Software KV-Assist stack (Layers A / B / C).
#[derive(Debug, Clone, Default, PartialEq, Serialize, Deserialize)]
pub struct KvAssistStats {
    pub no_cli_assist: bool,
    pub auto_salience_enabled: bool,
    pub symbol_virtualize_enabled: bool,
    pub virtualized_symbols: usize,
    pub trie_bias_enabled: bool,
    pub trie_entries: usize,
    pub trie_bias_fires: usize,
    pub auto_recall_enabled: bool,
    pub recall_triggers: usize,
    pub recall_accepted: usize,
    pub recall_rejected: usize,
    pub recall_skipped_func_word: usize,
    pub recall_skipped_max_forks: usize,
    pub recall_clone_us_total: f64,
}

impl KvAssistStats {
    /// Mean `PackedRwkvState::clone()` latency in microseconds across Layer C fork attempts.
    pub fn mean_clone_us(&self) -> f64 {
        if self.recall_triggers == 0 {
            0.0
        } else {
            self.recall_clone_us_total / (self.recall_triggers as f64)
        }
    }
}

/// Configuration for Layer C Hesitation-Triggered Auto-Recall (`--auto-recall`).
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct AutoRecallConfig {
    pub enabled: bool,
    pub entropy_threshold: f32,
    pub rel_delta_bits: f32,
    pub min_gain_bits: f32,
    pub cooldown_steps: usize,
    pub max_forks_per_turn: usize,
    pub max_snippet_tokens: usize,
}

impl AutoRecallConfig {
    pub fn from_cli(args: &CliArgs) -> Self {
        Self {
            enabled: args.auto_recall_enabled(),
            entropy_threshold: args.auto_recall_entropy,
            rel_delta_bits: args.auto_recall_rel_delta,
            min_gain_bits: args.auto_recall_min_gain,
            cooldown_steps: args.auto_recall_cooldown,
            max_forks_per_turn: args.auto_recall_max_forks,
            max_snippet_tokens: 24,
        }
    }

    pub fn gate_config(&self) -> RecallGateConfig {
        RecallGateConfig {
            abs_entropy_threshold: self.entropy_threshold,
            relative_delta_bits: self.rel_delta_bits,
            cooldown_steps: self.cooldown_steps,
            max_forks_per_turn: self.max_forks_per_turn,
            ..RecallGateConfig::default()
        }
    }
}

/// Result of a single Layer C Auto-Recall check at a decode step.
#[derive(Debug, Clone, Copy, PartialEq)]
pub enum AutoRecallOutcome {
    Skipped,
    NoMemoryHit,
    Accepted {
        entropy_orig: f32,
        entropy_recall: f32,
        clone_us: f64,
        snippet_tokens: usize,
    },
    Rejected {
        entropy_orig: f32,
        entropy_recall: f32,
        clone_us: f64,
        snippet_tokens: usize,
    },
}

/// Result summary from a generation run (also inspected by tests).
#[derive(Debug, Clone)]
pub struct GenerationSummary {
    pub prompt_tokens: Vec<u32>,
    pub generated_tokens: Vec<u32>,
    pub generated_text: String,
    pub full_text: String,
    pub avg_fire_rate: f32,
    pub avg_w_zero: f32,
    pub eff_ops: f32,
    pub tokens_per_sec: f64,
    pub packed_bytes: Option<usize>,
    pub verify_max_logits_diff: Option<f32>,
    pub verify_matched_tokens: Option<(usize, usize)>,
    pub salience_spans: Vec<SalienceSpan>,
    pub l1_pinned_entries: Vec<MemoryEntry>,
    pub cpu_profile: Option<CpuProfileAccumulator>,
    pub gpu_profile: Option<GpuProfileAccumulator>,
    pub kv_assist: KvAssistStats,
}

/// Single checkpoint measurement from `--bench-context`.
#[derive(Debug, Clone)]
pub struct ContextBenchPoint {
    pub tokens: usize,
    pub window_tok_s: f64,
    pub ms_per_tok: f64,
    pub state_bytes: usize,
    pub transformer_kv_cache_est_mb: f64,
}

/// Result summary from `--bench-context` (also inspected by tests).
#[derive(Debug, Clone)]
pub struct ContextBenchSummary {
    pub context_len: usize,
    pub state_bytes_o1: usize,
    pub state_bytes_constant: bool,
    pub checkpoints: Vec<ContextBenchPoint>,
    pub memory_report: PackedMemoryReport,
    pub gpu_profile: Option<GpuProfileAccumulator>,
}

/// Result summary from a single turn in `--chat`.
#[derive(Debug, Clone)]
pub struct ChatTurnSummary {
    pub user_input: String,
    pub prompt_tokens_fed: usize,
    pub generated_tokens: Vec<u32>,
    pub raw_response: String,
    pub displayed_response: String,
    pub stopped_on_eos: bool,
    pub state_bytes: usize,
    pub tokens_per_sec: f64,
    pub salience_spans: Vec<SalienceSpan>,
    pub l1_pinned_count: usize,
    pub kv_assist: KvAssistStats,
}

/// Result summary from a `--chat` session (also inspected by tests).
#[derive(Debug, Clone)]
pub struct ChatSummary {
    pub turns: Vec<ChatTurnSummary>,
    pub resets: usize,
    pub state_bytes_o1: usize,
    pub state_bytes_constant: bool,
    pub l1_entries: Vec<MemoryEntry>,
    pub cpu_profile: Option<CpuProfileAccumulator>,
    pub gpu_profile: Option<GpuProfileAccumulator>,
}

/// Structured JSON telemetry written when `--profile-json <PATH>` (or `--bench-json`) is passed.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ProfileJsonReport {
    pub command: String,
    pub backend: String,
    pub mode: String,
    pub no_cli_assist: bool,
    pub cli_assist: EffectiveCliAssistFlags,
    pub cmix_k_prune_mode: String,
    pub cmix_k_sparsity: f32,
    pub lm_head_int8: bool,
    pub prefill_ms: Option<f64>,
    pub decode_ms: Option<f64>,
    pub tokens_per_sec: Option<f64>,
    pub latency_p50_ms: Option<f64>,
    pub latency_p95_ms: Option<f64>,
    pub avg_fire_rate: Option<f32>,
    pub avg_w_zero: Option<f32>,
    pub eff_ops: Option<f32>,
    pub eval_tokens: Option<usize>,
    pub eval_loss: Option<f64>,
    pub eval_ppl: Option<f64>,
    pub state_bytes_o1: Option<usize>,
    pub gpu_profile_steps: Option<usize>,
    pub gpu_step_profile: Option<GpuStepProfile>,
    pub kv_assist: Option<KvAssistStats>,
}

/// Result summary from deterministic fixed-window perplexity evaluation (`--eval-ppl`).
#[derive(Debug, Clone)]
pub struct EvalPplSummary {
    pub eval_tokens: usize,
    pub val_loss: f64,
    pub ppl: f64,
    pub avg_fire_rate: f32,
    pub avg_w_zero: f32,
    pub eff_ops: f32,
    pub tokens_per_sec: f64,
    pub latency_p50_ms: f64,
    pub latency_p95_ms: f64,
    pub cmix_k_prune: CmixKPruneConfig,
    pub cpu_profile: Option<CpuProfileAccumulator>,
    pub gpu_profile: Option<GpuProfileAccumulator>,
}

/// Computes an empirical percentile (e.g. `0.50` for p50, `0.95` for p95) over latency samples (ms).
pub fn compute_percentile_ms(samples: &[f64], q: f64) -> f64 {
    if samples.is_empty() {
        return 0.0;
    }
    let mut sorted = samples.to_vec();
    sorted.sort_by(|a, b| a.total_cmp(b));
    let rank = ((sorted.len() - 1) as f64 * q.clamp(0.0, 1.0)).round() as usize;
    sorted[rank.min(sorted.len() - 1)]
}

/// Atomically writes a [`ProfileJsonReport`] to `path` (creating parent directories if needed).
pub fn write_profile_json(path: &Path, report: &ProfileJsonReport) -> Result<()> {
    if let Some(parent) = path.parent()
        && !parent.as_os_str().is_empty()
    {
        fs::create_dir_all(parent).with_context(|| {
            format!(
                "failed to create profile JSON parent directory '{}'",
                parent.display()
            )
        })?;
    }
    let mut tmp_os = path.as_os_str().to_os_string();
    tmp_os.push(".tmp");
    let tmp_path = PathBuf::from(tmp_os);
    let json = serde_json::to_string_pretty(report)
        .context("failed to serialize ProfileJsonReport to JSON")?;
    fs::write(&tmp_path, json).with_context(|| {
        format!(
            "failed to write temporary profile JSON '{}'",
            tmp_path.display()
        )
    })?;
    fs::rename(&tmp_path, path).with_context(|| {
        format!(
            "failed to atomically rename '{}' to '{}'",
            tmp_path.display(),
            path.display()
        )
    })?;
    println!("wrote profile JSON -> {}", path.display());
    Ok(())
}

/// Result summary from `--bench-scale` (also inspected by tests).
#[derive(Debug, Clone)]
pub struct ScaleBenchSummary {
    pub context_len: usize,
    pub memory_rows: Vec<(String, ScaleMemoryEstimate)>,
    pub gemv_results: Vec<GemvBenchResult>,
    pub int8_gemv_results: Vec<GemvBenchResult>,
}

/// Result summary from Task 7 Stage B `--grpo` training (also inspected by tests).
#[derive(Debug, Clone)]
pub struct GrpoSummary {
    pub steps_completed: usize,
    pub final_loss: f32,
    pub final_mean_reward: f32,
    pub final_mean_kl: f32,
    pub final_fire_rate: f32,
    pub fire_guardrail_warnings: usize,
}

/// Result summary from Task 7 `--export-hf` Hugging Face release bundle export.
#[derive(Debug, Clone)]
pub struct HfExportSummary {
    pub out_dir: PathBuf,
    pub model_snnp_path: PathBuf,
    pub config_json_path: PathBuf,
    pub tokenizer_json_path: Option<PathBuf>,
    pub decay_diagnostics_path: PathBuf,
    pub readme_path: PathBuf,
    pub memory_report: PackedMemoryReport,
    pub decay_report: DecayDiagnosticsReport,
}

/// Prints a formatted [`PackedMemoryReport`] summary line.
pub fn print_packed_memory_report(label: &str, report: &PackedMemoryReport) {
    println!(
        "{label} | total_params={} (ternary={}) | packed_bytes={} | dense_bytes={} | total_model_bytes={} | fp32_equiv_bytes={} | compression={:.2}x | state_o1_bytes={}",
        report.total_params,
        report.ternary_params,
        report.packed_weight_bytes,
        report.dense_weight_bytes,
        report.total_model_bytes,
        report.fp32_equivalent_bytes,
        report.compression_ratio,
        report.state_bytes_o1,
    );
}

/// Exports `packed` to `path` via atomic `.snnp` serialization and prints its [`PackedMemoryReport`].
pub fn export_packed_checkpoint(
    packed: &PackedSpikingRwkv,
    path: &Path,
) -> Result<PackedMemoryReport> {
    packed
        .save_packed(path)
        .with_context(|| format!("failed to save packed checkpoint '{}'", path.display()))?;
    let report = packed.memory_report();
    println!("exported packed checkpoint -> {}", path.display());
    print_packed_memory_report("packed_memory_report", &report);
    Ok(report)
}

/// Standalone conversion: loads a Burn checkpoint from `--ckpt-dir` and exports `.snnp`.
pub fn run_export_packed(args: &CliArgs) -> Result<PackedMemoryReport> {
    let export_path = args
        .export_packed
        .as_deref()
        .context("--export-packed <path> is required for standalone export")?;
    let (device, backend_name) = select_inference_device();
    let (model, ckpt_cfg) = load_checkpoint(&args.ckpt_dir, &device)?;
    println!(
        "snn-cli export-packed | backend={} | d_model={} n_layers={} ffn_mult={} | bitlinear(v={}, o={}) bitlinear_all={} | dynamic_decay={} (rank={}) tie_embeddings={} anchored_decay={}",
        backend_name,
        ckpt_cfg.model.d_model,
        ckpt_cfg.model.n_layers,
        ckpt_cfg.model.ffn_mult,
        ckpt_cfg.model.use_bitlinear_v_proj,
        ckpt_cfg.model.use_bitlinear_o_proj,
        ckpt_cfg.model.use_bitlinear_all,
        ckpt_cfg.model.use_dynamic_decay,
        ckpt_cfg.model.decay_lora_rank,
        ckpt_cfg.model.tie_embeddings,
        ckpt_cfg.model.anchored_decay,
    );
    let packed = model.into_packed_inference();
    export_packed_checkpoint(&packed, export_path)
}

/// Parses comma-separated checkpoint positions for `--bench-context`, clamped to `(0, context_len]`.
pub fn parse_bench_checkpoints(csv: &str, context_len: usize) -> Result<Vec<usize>> {
    if context_len == 0 {
        bail!("--context-len must be > 0");
    }
    let mut pts = Vec::new();
    for raw in csv.split(',') {
        let trimmed = raw.trim();
        if trimmed.is_empty() {
            continue;
        }
        let val: usize = trimmed.parse().with_context(|| {
            format!("invalid checkpoint value '{trimmed}' in --bench-checkpoints")
        })?;
        if val > 0 && val <= context_len {
            pts.push(val);
        }
    }
    pts.push(context_len);
    pts.sort_unstable();
    pts.dedup();
    Ok(pts)
}

/// Selects the Burn inference [`Device`] matching the active Cargo backend feature
/// (device index `0`).
pub fn select_inference_device() -> (Device, &'static str) {
    select_inference_device_at(0)
}

/// Selects the Burn inference [`Device`] for a specific `device_index` matching the active
/// Cargo backend feature (`Device::cuda(device_index)` under `cuda`).
pub fn select_inference_device_at(device_index: usize) -> (Device, &'static str) {
    #[cfg(feature = "cuda")]
    {
        (Device::cuda(device_index), "cuda")
    }
    #[cfg(all(not(feature = "cuda"), feature = "vulkan"))]
    {
        let _ = device_index;
        (Device::vulkan(Default::default()), "vulkan")
    }
    #[cfg(all(not(feature = "cuda"), not(feature = "vulkan"), feature = "metal"))]
    {
        let _ = device_index;
        (Device::metal(Default::default()), "metal")
    }
    #[cfg(all(
        not(feature = "cuda"),
        not(feature = "vulkan"),
        not(feature = "metal"),
        feature = "cpu"
    ))]
    {
        let _ = device_index;
        (Device::flex(), "cpu(flex)")
    }
    #[cfg(all(
        not(feature = "cuda"),
        not(feature = "vulkan"),
        not(feature = "metal"),
        not(feature = "cpu")
    ))]
    {
        let _ = device_index;
        (Device::default(), "default")
    }
}

/// Atomically writes model weights to `<ckpt_dir>/<filename>` via `<tmp_filename>` -> rename.
fn save_weights_atomic(
    ckpt_dir: &Path,
    model: &SpikingRwkv,
    filename: &str,
    tmp_filename: &str,
) -> Result<()> {
    fs::create_dir_all(ckpt_dir).with_context(|| {
        format!(
            "failed to create checkpoint directory '{}'",
            ckpt_dir.display()
        )
    })?;

    let tmp_weights = ckpt_dir.join(tmp_filename);
    let final_weights = ckpt_dir.join(filename);
    if tmp_weights.exists() {
        fs::remove_file(&tmp_weights).with_context(|| {
            format!(
                "failed to remove stale temp checkpoint '{}'",
                tmp_weights.display()
            )
        })?;
    }

    let mut store = SafetensorsStore::from_file(&tmp_weights);
    model
        .save_into(&mut store)
        .map_err(|err| anyhow::anyhow!("SafetensorsStore save failed: {err}"))?;
    fs::rename(&tmp_weights, &final_weights).with_context(|| {
        format!(
            "failed to atomically rename '{}' to '{}'",
            tmp_weights.display(),
            final_weights.display()
        )
    })?;
    Ok(())
}

/// Atomically writes `config.json` into `ckpt_dir` via `config.tmp.json` -> rename.
fn save_config_atomic(ckpt_dir: &Path, ckpt_cfg: &CheckpointConfig) -> Result<()> {
    fs::create_dir_all(ckpt_dir).with_context(|| {
        format!(
            "failed to create checkpoint directory '{}'",
            ckpt_dir.display()
        )
    })?;

    let tmp_cfg = ckpt_dir.join(CONFIG_TMP_FILENAME);
    let final_cfg = ckpt_dir.join(CONFIG_FILENAME);
    let json = serde_json::to_string_pretty(ckpt_cfg)
        .context("failed to serialize CheckpointConfig to JSON")?;
    fs::write(&tmp_cfg, json).with_context(|| {
        format!(
            "failed to write temporary config '{}'",
            tmp_cfg.display()
        )
    })?;
    fs::rename(&tmp_cfg, &final_cfg).with_context(|| {
        format!(
            "failed to atomically rename '{}' to '{}'",
            tmp_cfg.display(),
            final_cfg.display()
        )
    })?;
    Ok(())
}

/// Atomically writes `latest.safetensors` and `config.json` into `ckpt_dir`
/// per Section 5.4 (`*.tmp.*` followed by `std::fs::rename`).
pub fn save_checkpoint_atomic(
    ckpt_dir: &Path,
    model: &SpikingRwkv,
    ckpt_cfg: &CheckpointConfig,
) -> Result<()> {
    save_weights_atomic(ckpt_dir, model, WEIGHTS_FILENAME, WEIGHTS_TMP_FILENAME)?;
    save_config_atomic(ckpt_dir, ckpt_cfg)?;
    Ok(())
}

/// Atomically writes `best.safetensors` (`best.tmp.safetensors` -> rename) alongside
/// `config.json` in `ckpt_dir`.
pub fn save_best_checkpoint_atomic(
    ckpt_dir: &Path,
    model: &SpikingRwkv,
    ckpt_cfg: &CheckpointConfig,
) -> Result<()> {
    save_weights_atomic(
        ckpt_dir,
        model,
        BEST_WEIGHTS_FILENAME,
        BEST_WEIGHTS_TMP_FILENAME,
    )?;
    if !ckpt_dir.join(CONFIG_FILENAME).exists() {
        save_config_atomic(ckpt_dir, ckpt_cfg)?;
    }
    Ok(())
}

/// Appends one JSONL [`MetricsRecord`] line to `<ckpt_dir>/metrics.jsonl`.
pub fn append_metrics_jsonl(ckpt_dir: &Path, record: &MetricsRecord) -> Result<()> {
    fs::create_dir_all(ckpt_dir).with_context(|| {
        format!(
            "failed to create checkpoint directory '{}'",
            ckpt_dir.display()
        )
    })?;
    let metrics_path = ckpt_dir.join(METRICS_FILENAME);
    let mut file = OpenOptions::new()
        .create(true)
        .append(true)
        .open(&metrics_path)
        .with_context(|| format!("failed to open metrics log '{}'", metrics_path.display()))?;
    let line = serde_json::to_string(record)
        .context("failed to serialize MetricsRecord to JSON")?;
    writeln!(file, "{line}")
        .with_context(|| format!("failed to append metrics line to '{}'", metrics_path.display()))?;
    file.flush()
        .with_context(|| format!("failed to flush metrics log '{}'", metrics_path.display()))?;
    Ok(())
}

/// Atomically writes `trainer_state.json` into `ckpt_dir` (`trainer_state.tmp.json` -> rename).
pub fn save_trainer_state_atomic(ckpt_dir: &Path, state: &TrainerState) -> Result<()> {
    fs::create_dir_all(ckpt_dir).with_context(|| {
        format!(
            "failed to create checkpoint directory '{}'",
            ckpt_dir.display()
        )
    })?;

    let tmp_state = ckpt_dir.join(TRAINER_STATE_TMP_FILENAME);
    let final_state = ckpt_dir.join(TRAINER_STATE_FILENAME);
    let json = serde_json::to_string_pretty(state)
        .context("failed to serialize TrainerState to JSON")?;
    fs::write(&tmp_state, json).with_context(|| {
        format!(
            "failed to write temporary trainer state '{}'",
            tmp_state.display()
        )
    })?;
    fs::rename(&tmp_state, &final_state).with_context(|| {
        format!(
            "failed to atomically rename '{}' to '{}'",
            tmp_state.display(),
            final_state.display()
        )
    })?;
    Ok(())
}

/// Pre-serialized host-memory checkpoint snapshot written atomically on a background OS thread
/// by [`AsyncCheckpointWriter`] (`--async-save`).
#[derive(Debug, Clone)]
pub struct AsyncCheckpointSnapshot {
    pub ckpt_dir: PathBuf,
    pub weights_bytes: Vec<u8>,
    pub weights_filename: String,
    pub weights_tmp_filename: String,
    pub ckpt_cfg: CheckpointConfig,
    pub write_config_if_missing_only: bool,
    pub trainer_state: Option<TrainerState>,
}

/// Serializes `model` into an in-memory `.safetensors` byte buffer on host RAM so disk I/O
/// can be offloaded to a background OS thread without holding references to live training tensors.
fn serialize_model_weights_bytes(model: &SpikingRwkv) -> Result<Vec<u8>> {
    let mut mem_store = SafetensorsStore::from_bytes(None);
    model
        .save_into(&mut mem_store)
        .map_err(|err| anyhow::anyhow!("SafetensorsStore host snapshot failed: {err}"))?;
    mem_store
        .get_bytes()
        .map_err(|err| anyhow::anyhow!("SafetensorsStore extract bytes failed: {err}"))
}

fn write_snapshot_atomic(snap: &AsyncCheckpointSnapshot) -> Result<()> {
    fs::create_dir_all(&snap.ckpt_dir).with_context(|| {
        format!(
            "failed to create checkpoint directory '{}'",
            snap.ckpt_dir.display()
        )
    })?;

    let tmp_weights = snap.ckpt_dir.join(&snap.weights_tmp_filename);
    let final_weights = snap.ckpt_dir.join(&snap.weights_filename);
    if tmp_weights.exists() {
        fs::remove_file(&tmp_weights).with_context(|| {
            format!(
                "failed to remove stale temp checkpoint '{}'",
                tmp_weights.display()
            )
        })?;
    }
    fs::write(&tmp_weights, &snap.weights_bytes).with_context(|| {
        format!(
            "failed to write temporary checkpoint '{}'",
            tmp_weights.display()
        )
    })?;
    fs::rename(&tmp_weights, &final_weights).with_context(|| {
        format!(
            "failed to atomically rename '{}' to '{}'",
            tmp_weights.display(),
            final_weights.display()
        )
    })?;

    if !snap.write_config_if_missing_only || !snap.ckpt_dir.join(CONFIG_FILENAME).exists() {
        save_config_atomic(&snap.ckpt_dir, &snap.ckpt_cfg)?;
    }
    if let Some(ref state) = snap.trainer_state {
        save_trainer_state_atomic(&snap.ckpt_dir, state)?;
    }
    Ok(())
}

/// Zero-stall asynchronous checkpoint writer backed by a single background OS thread and a
/// bounded channel of capacity `1` (`--async-save`).
///
/// Guarantees:
/// - Every checkpoint write uses atomic `*.tmp.* -> std::fs::rename` (zero partial files).
/// - Submitting a new snapshot waits for any in-flight save to complete first (joining/draining
///   before the next save so host snapshot memory stays bounded to 1x and zero file races occur).
/// - [`Self::finish`] and [`Drop`] cleanly close the channel, wait for all pending writes, and
///   join the background OS thread before returning.
pub struct AsyncCheckpointWriter {
    tx: Option<SyncSender<AsyncCheckpointSnapshot>>,
    done_rx: Receiver<Result<()>>,
    pending: usize,
    worker: Option<JoinHandle<()>>,
}

impl AsyncCheckpointWriter {
    /// Spawns a single background OS thread with a bounded channel of capacity `1`.
    pub fn new() -> Result<Self> {
        let (tx, rx) = mpsc::sync_channel::<AsyncCheckpointSnapshot>(1);
        let (done_tx, done_rx) = mpsc::channel::<Result<()>>();
        let worker = thread::Builder::new()
            .name("snn-async-ckpt".to_string())
            .spawn(move || {
                while let Ok(snapshot) = rx.recv() {
                    let res = write_snapshot_atomic(&snapshot);
                    if done_tx.send(res).is_err() {
                        break;
                    }
                }
            })
            .context("failed to spawn AsyncCheckpointWriter background thread")?;

        Ok(Self {
            tx: Some(tx),
            done_rx,
            pending: 0,
            worker: Some(worker),
        })
    }

    fn wait_pending(&mut self) -> Result<()> {
        let mut first_err: Option<anyhow::Error> = None;
        while self.pending > 0 {
            match self.done_rx.recv() {
                Ok(Ok(())) => {}
                Ok(Err(err)) => {
                    if first_err.is_none() {
                        first_err = Some(err);
                    }
                }
                Err(_) => {
                    if first_err.is_none() {
                        first_err = Some(anyhow::anyhow!(
                            "AsyncCheckpointWriter background thread terminated unexpectedly"
                        ));
                    }
                    self.pending = 0;
                    break;
                }
            }
            self.pending -= 1;
        }
        if let Some(err) = first_err {
            return Err(err);
        }
        Ok(())
    }

    /// Waits for any previous in-flight write, then enqueues a pre-serialized host snapshot.
    pub fn submit_snapshot(&mut self, snapshot: AsyncCheckpointSnapshot) -> Result<()> {
        self.wait_pending()?;
        let tx = self
            .tx
            .as_ref()
            .context("AsyncCheckpointWriter has already been closed")?;
        tx.send(snapshot)
            .map_err(|_| anyhow::anyhow!("AsyncCheckpointWriter background thread exited"))?;
        self.pending += 1;
        Ok(())
    }

    /// Captures an in-memory safetensors host snapshot of `model` and enqueues an atomic
    /// `latest.safetensors` + `config.json` (+ optional `trainer_state.json`) background save.
    pub fn submit_checkpoint(
        &mut self,
        ckpt_dir: PathBuf,
        model: &SpikingRwkv,
        ckpt_cfg: CheckpointConfig,
        trainer_state: Option<TrainerState>,
    ) -> Result<()> {
        self.wait_pending()?;
        let weights_bytes = serialize_model_weights_bytes(model)?;
        self.submit_snapshot(AsyncCheckpointSnapshot {
            ckpt_dir,
            weights_bytes,
            weights_filename: WEIGHTS_FILENAME.to_string(),
            weights_tmp_filename: WEIGHTS_TMP_FILENAME.to_string(),
            ckpt_cfg,
            write_config_if_missing_only: false,
            trainer_state,
        })
    }

    /// Captures an in-memory safetensors host snapshot of `model` and enqueues an atomic
    /// `best.safetensors` background save.
    pub fn submit_best_checkpoint(
        &mut self,
        ckpt_dir: PathBuf,
        model: &SpikingRwkv,
        ckpt_cfg: CheckpointConfig,
    ) -> Result<()> {
        self.wait_pending()?;
        let weights_bytes = serialize_model_weights_bytes(model)?;
        self.submit_snapshot(AsyncCheckpointSnapshot {
            ckpt_dir,
            weights_bytes,
            weights_filename: BEST_WEIGHTS_FILENAME.to_string(),
            weights_tmp_filename: BEST_WEIGHTS_TMP_FILENAME.to_string(),
            ckpt_cfg,
            write_config_if_missing_only: true,
            trainer_state: None,
        })
    }

    /// Blocks until any currently in-flight background save finishes and propagates its error.
    pub fn flush(&mut self) -> Result<()> {
        self.wait_pending()
    }

    /// Cleanly flushes pending writes, closes the channel, and joins the background OS thread.
    pub fn finish(mut self) -> Result<()> {
        drop(self.tx.take());
        let res = self.wait_pending();
        if let Some(handle) = self.worker.take() {
            let _ = handle.join();
        }
        res
    }
}

impl Drop for AsyncCheckpointWriter {
    fn drop(&mut self) {
        drop(self.tx.take());
        let _ = self.wait_pending();
        if let Some(handle) = self.worker.take() {
            let _ = handle.join();
        }
    }
}

/// Minimum allowed sequence length for [`CurriculumSeqSchedule`] stages.
pub const CURRICULUM_MIN_SEQ_LEN: usize = 16;

/// Single milestone stage in a [`CurriculumSeqSchedule`].
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct CurriculumSeqStage {
    pub seq_len: usize,
    pub up_to_fraction: f64,
}

/// Curriculum sequence-length schedule (`--curriculum-seq "256:0.4,512:0.75,1024:1.0"`).
///
/// Strictly validates that every stage has `seq_len >= 16` and strictly increasing progress
/// fractions in `(0.0, 1.0]`.
#[derive(Debug, Clone, PartialEq)]
pub struct CurriculumSeqSchedule {
    stages: Vec<CurriculumSeqStage>,
}

impl CurriculumSeqSchedule {
    /// Parses and strictly validates a comma-separated `<seq_len>:<progress_fraction>` schedule.
    pub fn parse(spec: &str) -> Result<Self> {
        let trimmed = spec.trim();
        if trimmed.is_empty() {
            bail!(
                "--curriculum-seq must be a non-empty comma-separated list of <seq_len>:<progress_fraction> stages (e.g. \"256:0.4,512:0.75,1024:1.0\")"
            );
        }

        let mut stages = Vec::new();
        let mut prev_frac = 0.0f64;
        for (idx, raw_entry) in trimmed.split(',').enumerate() {
            let entry = raw_entry.trim();
            if entry.is_empty() {
                bail!("--curriculum-seq contains empty stage at index {idx} in '{spec}'");
            }
            let (seq_raw, frac_raw) = entry.split_once(':').ok_or_else(|| {
                anyhow::anyhow!(
                    "--curriculum-seq stage '{entry}' must have format <seq_len>:<progress_fraction>"
                )
            })?;
            if frac_raw.contains(':') {
                bail!(
                    "--curriculum-seq stage '{entry}' has too many ':' separators (expected <seq_len>:<progress_fraction>)"
                );
            }
            let seq_len: usize = seq_raw.trim().parse().with_context(|| {
                format!(
                    "--curriculum-seq stage '{entry}' has invalid seq_len '{}'",
                    seq_raw.trim()
                )
            })?;
            if seq_len < CURRICULUM_MIN_SEQ_LEN {
                bail!(
                    "--curriculum-seq stage '{entry}' seq_len ({seq_len}) must be >= {CURRICULUM_MIN_SEQ_LEN}"
                );
            }
            let frac: f64 = frac_raw.trim().parse().with_context(|| {
                format!(
                    "--curriculum-seq stage '{entry}' has invalid progress fraction '{}'",
                    frac_raw.trim()
                )
            })?;
            if !frac.is_finite() || frac <= 0.0 || frac > 1.0 {
                bail!(
                    "--curriculum-seq stage '{entry}' progress fraction ({frac}) must be finite and in (0.0, 1.0]"
                );
            }
            if frac <= prev_frac {
                bail!(
                    "--curriculum-seq progress fractions must be strictly increasing (got {frac} after {prev_frac} in '{spec}')"
                );
            }
            prev_frac = frac;
            stages.push(CurriculumSeqStage {
                seq_len,
                up_to_fraction: frac,
            });
        }

        Ok(Self { stages })
    }

    /// Returns the active sequence length for `step` out of `total_steps`.
    pub fn seq_len_for_step(&self, step: usize, total_steps: usize) -> usize {
        let progress = if total_steps == 0 {
            if step == 0 { 0.0 } else { 1.0 }
        } else {
            ((step as f64) / (total_steps as f64)).clamp(0.0, 1.0)
        };
        for stage in &self.stages {
            if progress <= stage.up_to_fraction + 1e-12 {
                return stage.seq_len;
            }
        }
        self.stages
            .last()
            .expect("CurriculumSeqSchedule always has at least one stage")
            .seq_len
    }

    /// Ordered stages of this curriculum schedule.
    #[inline]
    pub fn stages(&self) -> &[CurriculumSeqStage] {
        &self.stages
    }

    /// Maximum sequence length across all stages.
    #[inline]
    pub fn max_seq_len(&self) -> usize {
        self.stages
            .iter()
            .map(|s| s.seq_len)
            .max()
            .expect("CurriculumSeqSchedule always has at least one stage")
    }
}

/// Structural growth operation scheduled by [`ProgressiveGrowSchedule`] (`--progressive-grow`).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ProgressiveGrowAction {
    /// Expand ChannelMix FFN width across every block by `delta_ch` (positive multiple of 32).
    Width { delta_ch: usize },
    /// Insert `count` identity-initialized Spiking-RWKV blocks (`count >= 1`).
    Depth { count: usize },
}

/// Single step-triggered growth event inside [`ProgressiveGrowSchedule`].
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct ProgressiveGrowEvent {
    pub step: usize,
    pub action: ProgressiveGrowAction,
}

/// Progressive growing pretraining schedule (`--progressive-grow`).
///
/// Accepts comma-separated events in either syntax:
/// - `"step=100:width+64,step=200:depth+1"`
/// - `"100:width:64,200:depth:1"`
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ProgressiveGrowSchedule {
    events: Vec<ProgressiveGrowEvent>,
}

impl ProgressiveGrowSchedule {
    /// Parses and validates a progressive-growing schedule specification.
    pub fn parse(spec: &str) -> Result<Self> {
        let trimmed = spec.trim();
        if trimmed.is_empty() {
            bail!(
                "--progressive-grow must be a non-empty comma-separated schedule (e.g. \"step=100:width+64,step=200:depth+1\" or \"100:width:64,200:depth:1\")"
            );
        }

        let mut events = Vec::new();
        let mut prev_step = 0usize;
        for (idx, raw_entry) in trimmed.split(',').enumerate() {
            let entry = raw_entry.trim();
            if entry.is_empty() {
                bail!("--progressive-grow contains empty event at index {idx} in '{spec}'");
            }
            let (step_raw, action_raw) = entry.split_once(':').ok_or_else(|| {
                anyhow::anyhow!(
                    "--progressive-grow event '{entry}' must have format step=<N>:<width|depth>+<M> or <N>:<width|depth>:<M>"
                )
            })?;
            let step_clean = step_raw.trim();
            let step_num_str = if step_clean.len() >= 5
                && step_clean[..5].eq_ignore_ascii_case("step=")
            {
                &step_clean[5..]
            } else {
                step_clean
            };
            let step: usize = step_num_str.trim().parse().with_context(|| {
                format!(
                    "--progressive-grow event '{entry}' has invalid step '{}'",
                    step_num_str.trim()
                )
            })?;
            if step == 0 {
                bail!("--progressive-grow event '{entry}' step must be >= 1");
            }
            if step < prev_step {
                bail!(
                    "--progressive-grow event steps must be non-decreasing (got step {step} after {prev_step} in '{spec}')"
                );
            }
            prev_step = step;

            let action_trim = action_raw.trim();
            let (kind_raw, amount_raw) = if let Some(pair) = action_trim.split_once('+') {
                pair
            } else if let Some(pair) = action_trim.split_once(':') {
                pair
            } else {
                bail!(
                    "--progressive-grow event '{entry}' action '{action_trim}' must be width+<N>, width:<N>, depth+<N>, or depth:<N>"
                );
            };
            let amount: usize = amount_raw.trim().parse().with_context(|| {
                format!(
                    "--progressive-grow event '{entry}' has invalid growth amount '{}'",
                    amount_raw.trim()
                )
            })?;
            let action = match kind_raw.trim().to_ascii_lowercase().as_str() {
                "width" => {
                    if amount == 0 || !amount.is_multiple_of(FFN_CHANNEL_ALIGN) {
                        bail!(
                            "--progressive-grow width delta ({amount}) in '{entry}' must be a positive multiple of {FFN_CHANNEL_ALIGN}"
                        );
                    }
                    ProgressiveGrowAction::Width { delta_ch: amount }
                }
                "depth" => {
                    if amount == 0 {
                        bail!(
                            "--progressive-grow depth count ({amount}) in '{entry}' must be >= 1"
                        );
                    }
                    ProgressiveGrowAction::Depth { count: amount }
                }
                other => {
                    bail!(
                        "--progressive-grow event '{entry}' has unsupported action '{other}' (expected 'width' or 'depth')"
                    );
                }
            };
            events.push(ProgressiveGrowEvent { step, action });
        }

        Ok(Self { events })
    }

    /// All scheduled growth events in execution order.
    #[inline]
    pub fn events(&self) -> &[ProgressiveGrowEvent] {
        &self.events
    }

    /// Returns all growth events scheduled to trigger at `step`.
    pub fn events_at_step(&self, step: usize) -> Vec<ProgressiveGrowEvent> {
        self.events
            .iter()
            .copied()
            .filter(|ev| ev.step == step)
            .collect()
    }
}

/// Loads `trainer_state.json` from `ckpt_dir` if present; returns `Ok(None)` if absent.
pub fn load_trainer_state(ckpt_dir: &Path) -> Result<Option<TrainerState>> {
    let state_path = ckpt_dir.join(TRAINER_STATE_FILENAME);
    if !state_path.exists() {
        return Ok(None);
    }
    let state_str = fs::read_to_string(&state_path).with_context(|| {
        format!(
            "failed to read trainer state '{}'",
            state_path.display()
        )
    })?;
    let state: TrainerState = serde_json::from_str(&state_str).with_context(|| {
        format!(
            "failed to parse trainer state '{}'",
            state_path.display()
        )
    })?;
    Ok(Some(state))
}

/// Reads and parses `config.json` from `ckpt_dir`.
pub fn load_checkpoint_config(ckpt_dir: &Path) -> Result<CheckpointConfig> {
    let cfg_path = ckpt_dir.join(CONFIG_FILENAME);
    let cfg_str = fs::read_to_string(&cfg_path).with_context(|| {
        format!(
            "failed to read checkpoint config '{}'",
            cfg_path.display()
        )
    })?;
    let ckpt_cfg: CheckpointConfig = serde_json::from_str(&cfg_str).with_context(|| {
        format!(
            "failed to parse checkpoint config '{}'",
            cfg_path.display()
        )
    })?;
    Ok(ckpt_cfg)
}

/// Loads `latest.safetensors` from `ckpt_dir` into an already-initialized `model`
/// (works for both inference and autodiff training devices).
pub fn load_weights_into_model(ckpt_dir: &Path, model: &mut SpikingRwkv) -> Result<()> {
    let weights_path = ckpt_dir.join(WEIGHTS_FILENAME);
    if !weights_path.exists() {
        bail!(
            "checkpoint weights file '{}' does not exist",
            weights_path.display()
        );
    }
    let mut store = SafetensorsStore::from_file(&weights_path);
    model.load_from(&mut store).map_err(|err| {
        anyhow::anyhow!(
            "SafetensorsStore load failed for '{}': {err}",
            weights_path.display()
        )
    })?;
    Ok(())
}

/// Loads `config.json` and `latest.safetensors` from `ckpt_dir` onto `device`.
pub fn load_checkpoint(
    ckpt_dir: &Path,
    device: &Device,
) -> Result<(SpikingRwkv, CheckpointConfig)> {
    let ckpt_cfg = load_checkpoint_config(ckpt_dir)?;
    let mut model = ckpt_cfg.model.init(device);
    load_weights_into_model(ckpt_dir, &mut model)?;
    Ok((model, ckpt_cfg))
}

/// Applies standard Keskar et al. (CTRL, 2019) repetition penalty in-place to `logits`
/// over the unique token IDs in the last [`REP_PENALTY_WINDOW`] tokens of `recent_tokens`.
///
/// For each penalized token:
/// - if `logit > 0.0`: `logit /= rep_penalty`
/// - else: `logit *= rep_penalty`
///
/// When `rep_penalty == 1.0`, this is a no-op.
pub fn apply_repetition_penalty(logits: &mut [f32], recent_tokens: &[u32], rep_penalty: f32) {
    if (rep_penalty - 1.0).abs() < f32::EPSILON || recent_tokens.is_empty() {
        return;
    }
    let start = recent_tokens.len().saturating_sub(REP_PENALTY_WINDOW);
    let mut seen: Vec<usize> = recent_tokens[start..]
        .iter()
        .map(|&id| id as usize)
        .filter(|&id| id < logits.len())
        .collect();
    seen.sort_unstable();
    seen.dedup();
    for tok_id in seen {
        let v = logits[tok_id];
        if v > 0.0 {
            logits[tok_id] = v / rep_penalty;
        } else {
            logits[tok_id] = v * rep_penalty;
        }
    }
}

/// Pre-tokenizes `--data` into a compact binary `.bin` dataset (`--prepare-data`).
pub fn run_prepare_data(args: &CliArgs) -> Result<PreparedDatasetStats> {
    let data_path = args
        .data
        .as_deref()
        .context("--data <corpus> is required with --prepare-data")?;
    let out_path = args
        .out
        .as_deref()
        .context("--out <path/to/dataset.bin> is required with --prepare-data")?;
    let tokenizer = TextTokenizer::from_optional_file(args.tokenizer.as_deref())?;
    let stats = prepare_binary_dataset(data_path, &tokenizer, out_path)?;
    let tok_s = (stats.num_tokens as f64) / stats.elapsed_secs.max(1e-9);
    let out_mb = (stats.output_bytes as f64) / (1024.0 * 1024.0);
    println!(
        "snn-cli prepare-data | input={} | tokenizer={} (vocab={}) | tokens={} | out={} ({:.2} MB) | {:.2}s ({:.1} tok/s)",
        data_path.display(),
        tokenizer.kind_name(),
        stats.vocab_size,
        stats.num_tokens,
        stats.output_path.display(),
        out_mb,
        stats.elapsed_secs,
        tok_s,
    );
    Ok(stats)
}

/// Trains a pure-Rust ByteLevel BPE tokenizer (`--train-tokenizer`).
pub fn run_train_tokenizer(args: &CliArgs) -> Result<TrainedTokenizerSummary> {
    let data_path = args
        .data
        .as_deref()
        .context("--data <corpus> is required with --train-tokenizer")?;
    let out_path = args
        .out
        .as_deref()
        .context("--out <path/to/tokenizer.json> is required with --train-tokenizer")?;

    let target_vocab_size = args.resolved_tokenizer_vocab_size();
    let summary = train_bpe_tokenizer_with_max_mb(
        data_path,
        target_vocab_size,
        args.min_frequency,
        out_path,
        args.train_tokenizer_max_mb,
    )?;
    let sample_bytes = summary.sample_text.len();
    let bytes_per_tok = (sample_bytes as f64) / (summary.sample_token_count.max(1) as f64);

    println!(
        "snn-cli train-tokenizer | corpus={} (corpus_bytes={}, trained_bytes={}, sliced={}, max_mb={}) | vocab_size={} (target={}) | min_frequency={} | out={}",
        data_path.display(),
        summary.corpus_bytes,
        summary.trained_bytes,
        summary.was_sliced,
        args.train_tokenizer_max_mb,
        summary.vocab_size,
        target_vocab_size,
        args.min_frequency,
        summary.out_path.display(),
    );
    println!(
        "roundtrip_verify | exact={} | sample_bytes={} | sample_tokens={} | bytes_per_tok={:.2}",
        summary.roundtrip_exact,
        sample_bytes,
        summary.sample_token_count,
        bytes_per_tok,
    );
    println!("sample: {:?}", summary.sample_text);

    Ok(summary)
}

/// Samples the next token ID from `logits` using greedy argmax (`temperature <= 0.0`)
/// or temperature + top-k categorical sampling.
pub fn sample_next_token(
    logits: &[f32],
    temperature: f32,
    top_k: usize,
    rng: &mut impl Rng,
) -> usize {
    assert!(!logits.is_empty(), "logits must be non-empty");

    if temperature <= 0.0 {
        let mut best_idx = 0usize;
        let mut best_val = f32::NEG_INFINITY;
        for (i, &v) in logits.iter().enumerate() {
            if v.is_finite() && v > best_val {
                best_val = v;
                best_idx = i;
            }
        }
        return best_idx;
    }

    let inv_temp = 1.0f32 / temperature;
    let mut indexed: Vec<(usize, f32)> = logits
        .iter()
        .enumerate()
        .map(|(i, &v)| {
            let scaled = if v.is_finite() {
                v * inv_temp
            } else {
                f32::NEG_INFINITY
            };
            (i, scaled)
        })
        .collect();

    if top_k > 0 && top_k < indexed.len() {
        indexed.select_nth_unstable_by(top_k - 1, |a, b| {
            b.1.total_cmp(&a.1).then_with(|| a.0.cmp(&b.0))
        });
        indexed.truncate(top_k);
    }

    let max_logit = indexed
        .iter()
        .map(|&(_, v)| v)
        .fold(f32::NEG_INFINITY, f32::max);
    if !max_logit.is_finite() {
        return indexed[0].0;
    }

    let mut probs: Vec<(usize, f64)> = Vec::with_capacity(indexed.len());
    let mut sum = 0.0f64;
    for &(idx, v) in &indexed {
        let p = ((v - max_logit) as f64).exp();
        if p.is_finite() && p > 0.0 {
            sum += p;
            probs.push((idx, p));
        }
    }

    if sum <= 0.0 || probs.is_empty() {
        return indexed[0].0;
    }

    let mut threshold = rng.random::<f64>() * sum;
    for &(idx, p) in &probs {
        threshold -= p;
        if threshold <= 0.0 {
            return idx;
        }
    }
    probs.last().map(|&(idx, _)| idx).unwrap_or(0)
}

/// Computes masked per-token cross-entropy loss over `[batch, seq_len, vocab]`:
/// `sum(-log_softmax(logits, -1)[targets] * loss_mask) / max(sum(loss_mask), 1.0)`.
pub fn masked_cross_entropy_loss(
    logits: Tensor<3>,
    targets: Tensor<2, Int>,
    loss_mask: Tensor<2>,
) -> Tensor<1> {
    let [batch_size, seq_len, vocab_size] = logits.dims();
    let n = batch_size * seq_len;
    let logits_2d = logits.reshape([n, vocab_size]);
    let targets_col = targets.reshape([n, 1]);
    let mask_1d = loss_mask.reshape([n]);

    let log_probs = log_softmax(logits_2d, 1);
    let target_log_probs = log_probs.gather(1, targets_col).reshape([n]);
    let masked_nll = target_log_probs.neg() * mask_1d.clone();
    let denom = mask_1d.sum().clamp_min(1.0);
    masked_nll.sum().div(denom)
}

/// Computes per-token gathered log-probabilities `[B, T]` from `logits [B, T, V]` and `targets [B, T]`.
pub fn gathered_token_log_probs(logits: Tensor<3>, targets: Tensor<2, Int>) -> Tensor<2> {
    let [b, t, v] = logits.dims();
    let n = b * t;
    let log_p = log_softmax(logits.reshape([n, v]), 1);
    log_p
        .gather(1, targets.reshape([n, 1]))
        .reshape([b, t])
}

/// Computes Task 7 Stage B GRPO clipped surrogate objective + Schulman non-negative KL penalty
/// strictly masked by `loss_mask` (`0.0` on prompt, `<|obs|>...</|obs|>`, and pad tokens):
///
/// - `ratio = exp(log_p - old_log_p)`
/// - `pg = -min(ratio * A, clamp(ratio, 1 - eps, 1 + eps) * A)`
/// - `kl = exp(ref_log_p - log_p) - (ref_log_p - log_p) - 1`
/// - `loss = sum((pg + kl_beta * kl) * mask) / max(sum(mask), 1.0)`
///
/// Returns `(scalar_loss [1], mean_masked_kl)`.
#[allow(clippy::too_many_arguments)]
pub fn grpo_clipped_surrogate_loss(
    policy_logits: Tensor<3>,
    old_log_probs: Tensor<2>,
    ref_log_probs: Tensor<2>,
    targets: Tensor<2, Int>,
    loss_mask: Tensor<2>,
    advantages: Tensor<1>,
    clip_eps: f32,
    kl_beta: f32,
) -> (Tensor<1>, f32) {
    let log_p = gathered_token_log_probs(policy_logits, targets);
    let log_ratio = (log_p.clone() - old_log_probs.detach()).clamp(-20.0, 20.0);
    let ratio = log_ratio.exp();
    let adv_2d = advantages.detach().unsqueeze_dim::<2>(1);

    let surr1 = ratio.clone() * adv_2d.clone();
    let surr2 = ratio.clamp(1.0 - clip_eps, 1.0 + clip_eps) * adv_2d;
    let pg_loss = surr1.min_pair(surr2).neg();

    let delta = (ref_log_probs.detach() - log_p).clamp(-20.0, 20.0);
    let kl_tok = (delta.clone().exp() - delta - 1.0).clamp_min(0.0);

    let denom = loss_mask.clone().sum().clamp_min(1.0);
    let mean_kl = ((kl_tok.clone() * loss_mask.clone()).sum() / denom.clone()).into_scalar::<f32>();
    let total_tok = pg_loss + kl_tok.mul_scalar(kl_beta);
    let loss = (total_tok * loss_mask).sum().div(denom);
    (loss, mean_kl)
}

/// Computes Task 7 Stage C temperature-scaled logit KL distillation loss:
/// `T^2 * KL(softmax(z_t / T) || log_softmax(z_s / T))`, optionally masked by `loss_mask`.
pub fn kd_kl_divergence_loss(
    student_logits: Tensor<3>,
    teacher_logits: Tensor<3>,
    loss_mask: Option<Tensor<2>>,
    temp: f32,
) -> Tensor<1> {
    let t = temp.max(1e-4);
    let s_scaled = student_logits.div_scalar(t);
    let t_scaled = teacher_logits.detach().div_scalar(t);

    let t_probs = softmax(t_scaled.clone(), 2).detach();
    let t_log_probs = log_softmax(t_scaled, 2).detach();
    let s_log_probs = log_softmax(s_scaled, 2);

    let kl_tok = (t_probs * (t_log_probs - s_log_probs))
        .sum_dim(2)
        .squeeze_dim::<2>(2)
        .clamp_min(0.0);

    let reduced = if let Some(mask) = loss_mask {
        let denom = mask.clone().sum().clamp_min(1.0);
        (kl_tok * mask).sum().div(denom)
    } else {
        kl_tok.mean()
    };
    reduced.mul_scalar(t * t)
}

/// Computes Task 7 Stage C hidden-state MSE distillation loss `MSE(h_s, detach(h_t))`,
/// optionally masked by `loss_mask`.
pub fn kd_hidden_mse_loss(
    student_hidden: Tensor<3>,
    teacher_hidden: Tensor<3>,
    loss_mask: Option<Tensor<2>>,
) -> Tensor<1> {
    let mse_tok = (student_hidden - teacher_hidden.detach())
        .powi_scalar(2)
        .mean_dim(2)
        .squeeze_dim::<2>(2);
    if let Some(mask) = loss_mask {
        let denom = mask.clone().sum().clamp_min(1.0);
        (mse_tok * mask).sum().div(denom)
    } else {
        mse_tok.mean()
    }
}

/// Strips `<|think|>...<|/think|>` reasoning blocks (and any unclosed trailing `<|think|>...`)
/// from decoded chat output when `--show-think=false`.
pub fn strip_think_blocks(text: &str) -> String {
    const OPEN: &str = "<|think|>";
    const CLOSE: &str = "<|/think|>";

    let mut out = String::with_capacity(text.len());
    let mut rest = text;
    while let Some(start) = rest.find(OPEN) {
        out.push_str(&rest[..start]);
        let after_open = &rest[start + OPEN.len()..];
        if let Some(end) = after_open.find(CLOSE) {
            let mut after_close = &after_open[end + CLOSE.len()..];
            // Trim newline(s) immediately separating `<|/think|>` from the final answer.
            after_close = after_close.trim_start_matches(['\r', '\n']);
            rest = after_close;
        } else {
            // Unclosed `<|think|>` (e.g. max_tokens reached mid-reasoning): hide remainder.
            rest = "";
            break;
        }
    }
    out.push_str(rest);
    out
}

/// Unified dataset wrapper used by `run_train` for both LM pretraining and masked SFT.
pub(crate) enum TrainingDataset {
    Lm(TokenDataset),
    Sft(SftDataset),
}

/// Evaluates average cross-entropy loss, firing rate, weight zero ratio, and effective ops
/// on the validation split using a non-autodiff model and device.
pub(crate) fn evaluate_validation(
    eval_model: &SpikingRwkv,
    dataset: &TrainingDataset,
    batch_size: usize,
    seq_len: usize,
    eval_batches: usize,
    seed: u64,
    eval_device: &Device,
) -> Result<(f32, f32, f32, f32)> {
    let batches = eval_batches.max(1);
    let loss_fn = CrossEntropyLossConfig::new().init(eval_device);
    let vocab_size = eval_model.config().vocab_size;
    let mut rng = StdRng::seed_from_u64(seed);

    let mut total_loss = 0.0f64;
    let mut total_fire = 0.0f64;
    let mut total_w_zero = 0.0f64;
    let mut total_eff_ops = 0.0f64;

    for _ in 0..batches {
        let (loss, out) = match dataset {
            TrainingDataset::Lm(lm_ds) => {
                let (inputs, targets) =
                    lm_ds.sample_val_batch(batch_size, seq_len, &mut rng, eval_device)?;
                let out = eval_model.forward(inputs);
                let logits_2d = out.logits.clone().reshape([batch_size * seq_len, vocab_size]);
                let targets_1d = targets.reshape([batch_size * seq_len]);
                let loss = loss_fn.forward(logits_2d, targets_1d);
                (loss, out)
            }
            TrainingDataset::Sft(sft_ds) => {
                let (inputs, targets, loss_mask) =
                    sft_ds.sample_val_batch(batch_size, seq_len, &mut rng, eval_device)?;
                let out = eval_model.forward(inputs);
                let loss = masked_cross_entropy_loss(out.logits.clone(), targets, loss_mask);
                (loss, out)
            }
        };

        total_loss += loss.into_scalar::<f32>() as f64;
        total_fire += out.avg_fire_rate as f64;
        total_w_zero += out.avg_w_zero as f64;
        total_eff_ops += out.eff_ops as f64;
    }

    let denom = batches as f64;
    Ok((
        (total_loss / denom) as f32,
        (total_fire / denom) as f32,
        (total_w_zero / denom) as f32,
        (total_eff_ops / denom) as f32,
    ))
}

/// Resolves effective warmup step count: uses explicit `--warmup-steps` if provided,
/// otherwise `(total_steps / 20).clamp(1, 50)` when `total_steps >= 20`, else `0`.
pub fn resolve_warmup_steps(total_steps: usize, explicit: Option<usize>) -> usize {
    match explicit {
        Some(w) => w.min(total_steps),
        None if total_steps >= 20 => (total_steps / 20).clamp(1, 50),
        None => 0,
    }
}

/// Computes the 1-indexed step learning rate with linear warmup (`0.1 * base_lr` -> `base_lr`)
/// followed by cosine annealing down to `base_lr * min_lr_ratio`.
pub fn scheduled_lr(
    step: usize,
    total_steps: usize,
    base_lr: f64,
    warmup_steps: usize,
    min_lr_ratio: f64,
) -> f64 {
    scheduled_lr_with_kind(
        step,
        total_steps,
        base_lr,
        warmup_steps,
        min_lr_ratio,
        LrSchedule::Cosine,
        0.2,
    )
}

/// Computes the 1-indexed step learning rate for either [`LrSchedule::Cosine`] or
/// [`LrSchedule::Wsd`] (Warmup-Stable-Decay).
///
/// - **Warmup** (`1..=warmup_steps`): linear ramp from `0.1 * base_lr` to `base_lr`.
/// - **`Cosine`**: cosine decay over `(warmup_steps..=total_steps)` down to `base_lr * min_lr_ratio`.
/// - **`Wsd`**: flat peak `base_lr` plateau after warmup, then cosine decay over the final
///   `round(total_steps * wsd_decay_ratio)` steps down to `base_lr * min_lr_ratio`.
pub fn scheduled_lr_with_kind(
    step: usize,
    total_steps: usize,
    base_lr: f64,
    warmup_steps: usize,
    min_lr_ratio: f64,
    schedule: LrSchedule,
    wsd_decay_ratio: f64,
) -> f64 {
    let min_lr = base_lr * min_lr_ratio.clamp(0.0, 1.0);
    let clamped_step = step.clamp(1, total_steps.max(1));

    if warmup_steps > 0 && clamped_step <= warmup_steps {
        if warmup_steps == 1 {
            return base_lr;
        }
        let progress = (clamped_step - 1) as f64 / (warmup_steps - 1) as f64;
        return base_lr * (0.1 + 0.9 * progress);
    }

    match schedule {
        LrSchedule::Cosine => {
            if warmup_steps == 0 {
                if total_steps <= 1 {
                    return base_lr;
                }
                let progress =
                    ((clamped_step - 1) as f64 / (total_steps - 1) as f64).clamp(0.0, 1.0);
                let cosine = 0.5 * (1.0 + (std::f64::consts::PI * progress).cos());
                return min_lr + (base_lr - min_lr) * cosine;
            }

            if total_steps <= warmup_steps {
                return base_lr;
            }
            let decay_steps = (total_steps - warmup_steps) as f64;
            let progress = ((clamped_step - warmup_steps) as f64 / decay_steps).clamp(0.0, 1.0);
            let cosine = 0.5 * (1.0 + (std::f64::consts::PI * progress).cos());
            min_lr + (base_lr - min_lr) * cosine
        }
        LrSchedule::Wsd => {
            let post_warmup = total_steps.saturating_sub(warmup_steps);
            if post_warmup == 0 {
                return base_lr;
            }
            let ratio = wsd_decay_ratio.clamp(0.0, 1.0);
            let decay_steps = ((total_steps as f64) * ratio).round() as usize;
            let decay_steps = decay_steps.min(post_warmup);
            if decay_steps == 0 {
                return base_lr;
            }
            let stable_end = total_steps - decay_steps;
            if clamped_step <= stable_end {
                return base_lr;
            }
            let progress = if stable_end == 0 {
                if total_steps <= 1 {
                    0.0
                } else {
                    ((clamped_step - 1) as f64 / (total_steps - 1) as f64).clamp(0.0, 1.0)
                }
            } else {
                ((clamped_step - stable_end) as f64 / (decay_steps as f64)).clamp(0.0, 1.0)
            };
            let cosine = 0.5 * (1.0 + (std::f64::consts::PI * progress).cos());
            min_lr + (base_lr - min_lr) * cosine
        }
    }
}

/// Formats a token count compactly for training progress logs.
pub(crate) fn format_token_count(tokens: u64) -> String {
    if tokens >= 1_000_000_000 {
        format!("{:.2}B", (tokens as f64) / 1e9)
    } else if tokens >= 1_000_000 {
        format!("{:.2}M", (tokens as f64) / 1e6)
    } else if tokens >= 1_000 {
        format!("{:.1}k", (tokens as f64) / 1e3)
    } else {
        format!("{tokens}")
    }
}

/// Formats an estimated remaining duration in seconds as `HH:MM:SS`, `MM:SS`, or `Ns`.
pub(crate) fn format_eta(secs: f64) -> String {
    if !secs.is_finite() || secs <= 0.0 {
        return "0s".to_string();
    }
    let total = secs.round() as u64;
    let h = total / 3600;
    let m = (total % 3600) / 60;
    let s = total % 60;
    if h > 0 {
        format!("{h:02}:{m:02}:{s:02}")
    } else if m > 0 {
        format!("{m:02}:{s:02}")
    } else {
        format!("{s}s")
    }
}

/// Generates a short live sample from a validation model using packed CPU inference
/// (`rep_penalty = 1.15`, `T = 0.7`, `top_k = 40`).
pub fn generate_packed_sample(
    eval_model: &SpikingRwkv,
    tokenizer: &TextTokenizer,
    prompt: &str,
    max_tokens: usize,
    seed: u64,
) -> Result<String> {
    let packed = eval_model.into_packed_inference();
    let mut state = packed.init_packed_state();
    let mut prompt_tokens = tokenizer.try_encode(prompt)?;
    if prompt_tokens.is_empty() {
        let seed_tok = if tokenizer.is_bpe() { 0u32 } else { b'\n' as u32 };
        prompt_tokens.push(seed_tok);
    }

    let mut last_logits = Vec::new();
    for &tok in &prompt_tokens {
        let (logits, _fire) = packed.forward_step_packed(tok as usize, &mut state);
        last_logits = logits;
    }

    let mut rng = StdRng::seed_from_u64(seed);
    let mut history = prompt_tokens.clone();
    let mut generated = Vec::with_capacity(max_tokens);
    for _ in 0..max_tokens {
        let mut penalized = last_logits.clone();
        apply_repetition_penalty(&mut penalized, &history, SAMPLE_PROBE_REP_PENALTY);
        let next_tok = sample_next_token(
            &penalized,
            SAMPLE_PROBE_TEMPERATURE,
            SAMPLE_PROBE_TOP_K,
            &mut rng,
        );
        generated.push(next_tok as u32);
        history.push(next_tok as u32);
        let (logits, _fire) = packed.forward_step_packed(next_tok, &mut state);
        last_logits = logits;
    }

    let mut all_tokens = prompt_tokens;
    all_tokens.extend_from_slice(&generated);
    Ok(tokenizer.decode(&all_tokens))
}

/// Resolves the learning rate for a single optimizer step, supporting both local
/// per-run schedules (`total_steps == None`) and continuous global cosine horizons
/// across `--resume` (`total_steps == Some(horizon)`).
pub fn resolve_step_lr(
    local_step: usize,
    global_step: usize,
    run_steps: usize,
    total_steps: Option<usize>,
    base_lr: f64,
    explicit_warmup: Option<usize>,
    min_lr_ratio: f64,
) -> f64 {
    resolve_step_lr_with_schedule(
        local_step,
        global_step,
        run_steps,
        total_steps,
        base_lr,
        explicit_warmup,
        min_lr_ratio,
        LrSchedule::Cosine,
        0.2,
    )
}

/// Resolves the learning rate for a single optimizer step with explicit [`LrSchedule`]
/// (`cosine` or `wsd`) and `wsd_decay_ratio`.
#[allow(clippy::too_many_arguments)]
pub fn resolve_step_lr_with_schedule(
    local_step: usize,
    global_step: usize,
    run_steps: usize,
    total_steps: Option<usize>,
    base_lr: f64,
    explicit_warmup: Option<usize>,
    min_lr_ratio: f64,
    schedule: LrSchedule,
    wsd_decay_ratio: f64,
) -> f64 {
    let schedule_total = total_steps.unwrap_or(run_steps);
    let warmup_steps = resolve_warmup_steps(schedule_total, explicit_warmup);
    let lr_step = if total_steps.is_some() {
        global_step
    } else {
        local_step
    };
    scheduled_lr_with_kind(
        lr_step,
        schedule_total,
        base_lr,
        warmup_steps,
        min_lr_ratio,
        schedule,
        wsd_decay_ratio,
    )
}

/// Executes the training loop from parsed [`CliArgs`] (fresh, `--resume`, `--finetune`,
/// and `--sft` masked cross-entropy mode).
pub fn run_train(args: &CliArgs) -> Result<TrainSummary> {
    let is_sft = args.sft || args.sft_data.is_some();
    let (data_path, use_bin_loader) = if is_sft {
        let sft_path = args
            .sft_data
            .as_deref()
            .or(args.data.as_deref())
            .context("--sft requires --sft-data <path.jsonl>")?;
        (sft_path, false)
    } else {
        if args.data.is_some() && args.data_bin.is_some() {
            bail!("--data and --data-bin are mutually exclusive; specify only one");
        }
        if let Some(bin_path) = args.data_bin.as_deref() {
            (bin_path, true)
        } else if let Some(path) = args.data.as_deref() {
            (path, is_bin_dataset_file(path))
        } else {
            bail!("--data <path> or --data-bin <path> is required for training (or pass --generate / --chat)");
        }
    };
    if args.steps == 0 {
        bail!("--steps must be > 0");
    }
    if args.total_steps == Some(0) {
        bail!("--total-steps must be > 0");
    }
    if args.grad_accum == 0 {
        bail!("--grad-accum must be >= 1");
    }
    let batch_size = args.resolved_batch_size();
    let seq_len = args.resolved_seq_len();
    if batch_size == 0 {
        bail!("--batch-size must be >= 1");
    }
    if seq_len == 0 {
        bail!("--seq-len must be >= 1");
    }
    if args.resolved_max_spike_level() == 0 {
        bail!("--max-spike-level must be >= 1");
    }
    if args.resolved_dynamic_decay() && args.resolved_decay_lora_rank() == 0 {
        bail!("--decay-lora-rank must be >= 1 when --dynamic-decay is enabled");
    }
    if !(0.0..=1.0).contains(&args.min_lr_ratio) {
        bail!(
            "--min-lr-ratio must be in [0.0, 1.0], got {}",
            args.min_lr_ratio
        );
    }
    if !args.wsd_decay_ratio.is_finite() || !(0.0..=1.0).contains(&args.wsd_decay_ratio) {
        bail!(
            "--wsd-decay-ratio must be finite and in [0.0, 1.0], got {}",
            args.wsd_decay_ratio
        );
    }
    if !args.kd_alpha.is_finite() || !(0.0..=1.0).contains(&args.kd_alpha) {
        bail!(
            "--kd-alpha must be finite and in [0.0, 1.0], got {}",
            args.kd_alpha
        );
    }
    if !args.kd_temp.is_finite() || args.kd_temp <= 0.0 {
        bail!("--kd-temp must be finite and > 0.0, got {}", args.kd_temp);
    }
    if !args.kd_hidden_weight.is_finite() || args.kd_hidden_weight < 0.0 {
        bail!(
            "--kd-hidden-weight must be finite and >= 0.0, got {}",
            args.kd_hidden_weight
        );
    }
    if args.resume && args.finetune.is_some() {
        bail!("--resume and --finetune are mutually exclusive; specify only one");
    }
    if args.ce_chunk_tokens == 0 {
        bail!("--ce-chunk-tokens must be >= 1");
    }
    if args.train_fast && args.kd_teacher.is_some() {
        bail!(
            "--train-fast cannot be combined with --kd-teacher (Chunked Fused CE avoids materializing full [B, T, V] logits required by logit KL distillation)"
        );
    }
    let curriculum_seq: Option<CurriculumSeqSchedule> = args
        .curriculum_seq
        .as_deref()
        .map(CurriculumSeqSchedule::parse)
        .transpose()?;
    let progressive_grow: Option<ProgressiveGrowSchedule> = args
        .progressive_grow
        .as_deref()
        .map(ProgressiveGrowSchedule::parse)
        .transpose()?;
    if !args.flip_dampen_thresh.is_finite() || !(0.0..=1.0).contains(&args.flip_dampen_thresh) {
        bail!(
            "--flip-dampen-thresh must be finite and in [0.0, 1.0], got {}",
            args.flip_dampen_thresh
        );
    }
    if curriculum_seq.is_some() && is_sft {
        bail!("--curriculum-seq is only supported for LM pretraining (not --sft)");
    }
    let precision_override = resolve_precision_override(args)?;
    let devices = ddp::resolve_devices(args.devices.as_deref())?;
    if devices.len() >= 2 {
        let ddp_fast_opts = ddp::DdpFastOptions {
            ddp_overlap: args.ddp_overlap,
            train_fast: args.train_fast,
            optim_8bit: args.optim_8bit,
            ce_chunk_tokens: args.ce_chunk_tokens,
            profile_train: args.profile_train,
            int8_sync: args.ddp_int8_sync,
            optim_cpu_offload: args.optim_cpu_offload,
            master_bf16_sr: args.master_bf16_sr,
            optim_muon: args.optim_muon,
            flip_dampen_thresh: args.flip_dampen_thresh,
            sparse_spike_dw: args.sparse_spike_dw,
            ..ddp::DdpFastOptions::default()
        };
        return ddp::run_train_ddp_with_options(args, &devices, ddp_fast_opts);
    }

    let (eval_device, backend_name) = select_inference_device_at(devices[0]);
    eval_device.seed(args.seed);

    let (
        tokenizer,
        mut model_cfg,
        mut model,
        train_device,
        start_step,
        saved_tokens_seen,
        mut best_val_loss,
        mode_banner,
    ) = if args.resume {
        let ckpt_dir = &args.ckpt_dir;
        let cfg_path = ckpt_dir.join(CONFIG_FILENAME);
        let weights_path = ckpt_dir.join(WEIGHTS_FILENAME);
        if !cfg_path.exists() || !weights_path.exists() {
            bail!(
                "--resume requires an existing checkpoint in '{}' (expected '{}' and '{}')",
                ckpt_dir.display(),
                CONFIG_FILENAME,
                WEIGHTS_FILENAME,
            );
        }
        let prev_cfg = load_checkpoint_config(ckpt_dir)?;
        let prev_state = load_trainer_state(ckpt_dir)?;
        let (completed_steps, prev_tokens_seen, prev_best_val) = match prev_state {
            Some(st) => (st.completed_steps, st.tokens_seen, st.best_val_loss),
            None => (0usize, 0u64, None),
        };
        let tokenizer = resolve_generation_tokenizer(args.tokenizer.as_deref(), &prev_cfg)?;
        let mut model_cfg = prev_cfg.model;
        if let Some(gc) = args.resolve_grad_checkpoint_override()? {
            model_cfg.grad_checkpoint = gc;
            if !gc {
                model_cfg.grad_checkpoint_every = 0;
            }
        }
        if let Some(every) = args.grad_checkpoint_every {
            if args.no_grad_checkpoint && every >= 1 {
                bail!(
                    "--grad-checkpoint-every {every} and --no-grad-checkpoint are mutually exclusive; specify only one"
                );
            }
            model_cfg.grad_checkpoint_every = every;
        }
        if let Some(mode) = precision_override {
            model_cfg.mixed_precision_bf16 = mode.is_bf16();
        }
        model_cfg.validate();
        let train_device = if model_cfg.uses_grad_checkpoint() {
            eval_device.clone().autodiff().gradient_checkpointing()
        } else {
            eval_device.clone().autodiff()
        };
        train_device.seed(args.seed);
        let mut model = model_cfg.init(&train_device);
        load_weights_into_model(ckpt_dir, &mut model)?;
        if args.resolved_anchored_decay() && !model_cfg.anchored_decay {
            model = model.convert_to_anchored_decay();
            model_cfg = model.config().clone();
            println!(
                "[anchored-decay] migrated legacy time_decay_raw -> base_w_c + delta (zero output discontinuity)"
            );
        }
        let target_step = completed_steps + args.steps;
        let banner = format!(
            "resume: loaded '{}' at completed_steps={} (best_val_loss={:?}) -> running {} additional steps (target step {})",
            ckpt_dir.display(),
            completed_steps,
            prev_best_val,
            args.steps,
            target_step,
        );
        (
            tokenizer,
            model_cfg,
            model,
            train_device,
            completed_steps,
            prev_tokens_seen,
            prev_best_val,
            Some(banner),
        )
    } else if let Some(src_dir) = args.finetune.as_deref() {
        let cfg_path = src_dir.join(CONFIG_FILENAME);
        let weights_path = src_dir.join(WEIGHTS_FILENAME);
        if !cfg_path.exists() || !weights_path.exists() {
            bail!(
                "--finetune requires an existing checkpoint in '{}' (expected '{}' and '{}')",
                src_dir.display(),
                CONFIG_FILENAME,
                WEIGHTS_FILENAME,
            );
        }
        let src_cfg = load_checkpoint_config(src_dir)?;
        let tokenizer = resolve_generation_tokenizer(args.tokenizer.as_deref(), &src_cfg)?;
        let mut model_cfg = src_cfg.model;
        if let Some(gc) = args.resolve_grad_checkpoint_override()? {
            model_cfg.grad_checkpoint = gc;
            if !gc {
                model_cfg.grad_checkpoint_every = 0;
            }
        }
        if let Some(every) = args.grad_checkpoint_every {
            if args.no_grad_checkpoint && every >= 1 {
                bail!(
                    "--grad-checkpoint-every {every} and --no-grad-checkpoint are mutually exclusive; specify only one"
                );
            }
            model_cfg.grad_checkpoint_every = every;
        }
        if let Some(mode) = precision_override {
            model_cfg.mixed_precision_bf16 = mode.is_bf16();
        }
        model_cfg.validate();
        let train_device = if model_cfg.uses_grad_checkpoint() {
            eval_device.clone().autodiff().gradient_checkpointing()
        } else {
            eval_device.clone().autodiff()
        };
        train_device.seed(args.seed);
        let mut model = model_cfg.init(&train_device);
        load_weights_into_model(src_dir, &mut model)?;
        if args.resolved_anchored_decay() && !model_cfg.anchored_decay {
            model = model.convert_to_anchored_decay();
            model_cfg = model.config().clone();
            println!(
                "[anchored-decay] migrated legacy time_decay_raw -> base_w_c + delta (zero output discontinuity)"
            );
        }
        let banner = format!(
            "finetune: loaded pretrained weights from '{}' -> saving new checkpoints to '{}' (step counter reset to 0, steps={})",
            src_dir.display(),
            args.ckpt_dir.display(),
            args.steps,
        );
        (
            tokenizer,
            model_cfg,
            model,
            train_device,
            0usize,
            0u64,
            None,
            Some(banner),
        )
    } else {
        let tokenizer = TextTokenizer::from_optional_file(args.tokenizer.as_deref())?;
        let precision = precision_override.unwrap_or(PrecisionMode::Fp32);
        let model_cfg = args.build_model_config(tokenizer.vocab_size(), precision)?;
        let train_device = if model_cfg.uses_grad_checkpoint() {
            eval_device.clone().autodiff().gradient_checkpointing()
        } else {
            eval_device.clone().autodiff()
        };
        train_device.seed(args.seed);
        let model = model_cfg.init(&train_device);
        (
            tokenizer,
            model_cfg,
            model,
            train_device,
            0usize,
            0u64,
            None,
            None,
        )
    };

    let data_load_start = Instant::now();
    let (dataset, data_format_label, dataset_counts_str, can_eval_val) = if is_sft {
        let sft_ds = SftDataset::from_jsonl_file(data_path, &tokenizer, args.val_ratio)?;
        let counts = format!(
            "samples={} (train={}, val={})",
            sft_ds.total_len(),
            sft_ds.train_len(),
            sft_ds.val_len()
        );
        let can_eval = sft_ds.val_len() > 0 && args.eval_batches > 0;
        (TrainingDataset::Sft(sft_ds), "sft-jsonl", counts, can_eval)
    } else if use_bin_loader {
        let (ds, bin_vocab_size, loaded_mib) = TokenDataset::from_bin_file_with_ram_resident(
            data_path,
            args.val_ratio as f32,
            args.ram_resident,
        )?;
        if bin_vocab_size != tokenizer.vocab_size() {
            bail!(
                "binary dataset '{}' has vocab_size={}, which does not match active tokenizer '{}' vocab_size={}; pass matching --tokenizer <path>",
                data_path.display(),
                bin_vocab_size,
                tokenizer.kind_name(),
                tokenizer.vocab_size()
            );
        }
        if args.ram_resident {
            println!(
                "[ram-resident] preloaded bin dataset into RAM: {:.2} MiB ({} tokens)",
                loaded_mib,
                ds.total_len()
            );
        }
        let counts = format!(
            "tokens={} (train={}, val={})",
            ds.total_len(),
            ds.train_len(),
            ds.val_len()
        );
        let can_eval = ds.val_len() > seq_len && args.eval_batches > 0;
        (TrainingDataset::Lm(ds), "bin", counts, can_eval)
    } else {
        let ds = TokenDataset::from_file(data_path, &tokenizer, args.val_ratio)?;
        if args.ram_resident {
            let loaded_mib = ds.preload_ram_resident();
            println!(
                "[ram-resident] preloaded text dataset into RAM: {:.2} MiB ({} tokens)",
                loaded_mib,
                ds.total_len()
            );
        }
        let counts = format!(
            "tokens={} (train={}, val={})",
            ds.total_len(),
            ds.train_len(),
            ds.val_len()
        );
        let can_eval = ds.val_len() > seq_len && args.eval_batches > 0;
        (TrainingDataset::Lm(ds), "text", counts, can_eval)
    };
    let data_load_secs = data_load_start.elapsed().as_secs_f64();

    if let (Some(curr), TrainingDataset::Lm(lm_ds)) = (&curriculum_seq, &dataset) {
        let max_curr_seq = curr.max_seq_len();
        if lm_ds.train_len() <= max_curr_seq {
            bail!(
                "--curriculum-seq max seq_len ({max_curr_seq}) requires train split > {max_curr_seq} tokens, got {}",
                lm_ds.train_len()
            );
        }
    }

    let mut ckpt_cfg = CheckpointConfig {
        model: model_cfg.clone(),
        tokenizer: tokenizer.metadata(),
    };

    // Optional Task 7 Stage C frozen teacher model for Knowledge Distillation (`--kd-teacher`).
    let kd_teacher_model: Option<SpikingRwkv> = if let Some(teacher_dir) = args.kd_teacher.as_deref()
    {
        let (teacher, teacher_cfg) = load_checkpoint(teacher_dir, &eval_device).with_context(|| {
            format!(
                "failed to load KD teacher checkpoint from '{}'",
                teacher_dir.display()
            )
        })?;
        if teacher_cfg.model.vocab_size != model_cfg.vocab_size {
            bail!(
                "KD teacher vocab_size ({}) != student vocab_size ({})",
                teacher_cfg.model.vocab_size,
                model_cfg.vocab_size
            );
        }
        if args.kd_hidden_weight > 0.0 && teacher_cfg.model.d_model != model_cfg.d_model {
            bail!(
                "--kd-hidden-weight={} requires teacher d_model ({}) == student d_model ({})",
                args.kd_hidden_weight,
                teacher_cfg.model.d_model,
                model_cfg.d_model
            );
        }
        println!(
            "kd: loaded frozen teacher from '{}' (d_model={} n_layers={} dense={}) | alpha={} temp={} hidden_weight={}",
            teacher_dir.display(),
            teacher_cfg.model.d_model,
            teacher_cfg.model.n_layers,
            teacher_cfg.model.use_dense_baseline,
            args.kd_alpha,
            args.kd_temp,
            args.kd_hidden_weight,
        );
        Some(teacher)
    } else {
        None
    };

    let use_fast_optim = args.train_fast
        || args.optim_8bit
        || args.optim_cpu_offload
        || args.master_bf16_sr
        || args.optim_muon
        || args.flip_dampen_thresh > 0.0
        || progressive_grow.is_some();
    let mut fast_optim: Option<FastAdamWOptimizer> = use_fast_optim.then(|| {
        let mode = if args.optim_8bit {
            FastOptimMode::Blockwise8Bit
        } else {
            FastOptimMode::FusedFp32
        };
        FastAdamWConfig::new(mode)
            .with_weight_decay(args.weight_decay)
            .with_grad_clip(args.grad_clip)
            .with_anchored_decay(model_cfg.anchored_decay)
            .with_cpu_offload(args.optim_cpu_offload)
            .with_master_bf16_sr(args.master_bf16_sr)
            .with_muon(args.optim_muon)
            .with_flip_dampen_thresh(args.flip_dampen_thresh)
            .init()
    });
    let mut optim_cfg = AdamWConfig::new().with_weight_decay(args.weight_decay);
    if args.grad_clip > 0.0 {
        optim_cfg = optim_cfg.with_grad_clipping(Some(GradientClippingConfig::Norm(args.grad_clip)));
    }
    let mut optim = optim_cfg.init();
    let loss_fn = CrossEntropyLossConfig::new().init(&train_device);
    let schedule_total_steps = args.total_steps.unwrap_or(args.steps);
    let warmup_steps = resolve_warmup_steps(schedule_total_steps, args.warmup_steps);
    let target_step = start_step + args.steps;

    let eff_batch_size = batch_size * args.grad_accum;
    let tokens_per_step_u64 = (eff_batch_size * seq_len) as u64;
    let start_tokens_seen = if saved_tokens_seen > 0 {
        saved_tokens_seen
    } else {
        (start_step as u64).saturating_mul(tokens_per_step_u64)
    };

    println!(
        "snn-cli train | backend={} | data_fmt={} ({:.3}s) | tokenizer={} (vocab={}) | {} | batch={}x{} (eff_batch={}) | train_fast={} | optim={}",
        backend_name,
        data_format_label,
        data_load_secs,
        tokenizer.kind_name(),
        tokenizer.vocab_size(),
        dataset_counts_str,
        batch_size,
        args.grad_accum,
        eff_batch_size,
        args.train_fast,
        fast_optim
            .as_ref()
            .map_or("burn-adamw(fp32)", |o| o.mode().as_str()),
    );
    if let Some(banner) = mode_banner {
        println!("{banner}");
    }
    let horizon_info = match args.total_steps {
        Some(ts) => format!(", total_steps={ts}"),
        None => String::new(),
    };
    let sched_info = match args.lr_schedule {
        LrSchedule::Cosine => "cosine".to_string(),
        LrSchedule::Wsd => format!("wsd(decay_ratio={:.2})", args.wsd_decay_ratio),
    };
    let amp_policy = model.amp_policy(&train_device);
    log_amp_policy_warning(amp_policy, backend_name);

    println!(
        "model: d_model={} n_layers={} ffn_mult={} params={} | precision={} | dense_rwkv={} no_spike_ternary={} bitlinear(v={}, o={}) bitlinear_all={} | dynamic_decay={} (rank={}) tie_embeddings={} grad_checkpoint={} anchored_decay={} | lif(beta={}, v_th={}, D={}, hard_reset={}) bipolar={} | lr={} (sched={}, warmup={}, min_ratio={}{})",
        model_cfg.d_model,
        model_cfg.n_layers,
        model_cfg.ffn_mult,
        model.num_params(),
        amp_policy.label(),
        model_cfg.use_dense_baseline,
        model_cfg.no_spike_ternary,
        model_cfg.use_bitlinear_v_proj,
        model_cfg.use_bitlinear_o_proj,
        model_cfg.use_bitlinear_all,
        model_cfg.use_dynamic_decay,
        model_cfg.decay_lora_rank,
        model_cfg.tie_embeddings,
        model_cfg.grad_checkpoint,
        model_cfg.anchored_decay,
        model_cfg.lif.beta,
        model_cfg.lif.v_th,
        model_cfg.lif.max_spike_level,
        model_cfg.lif.hard_reset,
        model_cfg.lif.bipolar,
        args.lr,
        sched_info,
        warmup_steps,
        args.min_lr_ratio,
        horizon_info
    );

    fs::create_dir_all(&args.ckpt_dir).with_context(|| {
        format!(
            "failed to create checkpoint directory '{}'",
            args.ckpt_dir.display()
        )
    })?;

    let rng_seed = args.seed.wrapping_add(start_step as u64);
    let mut train_rng = StdRng::seed_from_u64(rng_seed);
    let prefetch_src: Option<PrefetchDatasetSource> = args.train_fast.then(|| match &dataset {
        TrainingDataset::Lm(lm_ds) => PrefetchDatasetSource::Lm(Arc::new(lm_ds.clone())),
        TrainingDataset::Sft(sft_ds) => PrefetchDatasetSource::Sft(Arc::new(sft_ds.clone())),
    });
    let prefetch_cap = (args.grad_accum * 2).max(2);
    let initial_sched_step = if args.total_steps.is_some() {
        start_step + 1
    } else {
        1
    };
    let mut active_seq_len = curriculum_seq
        .as_ref()
        .map(|c| c.seq_len_for_step(initial_sched_step, schedule_total_steps))
        .unwrap_or(seq_len);
    let mut prefetcher = if let Some(ref src) = prefetch_src {
        Some(PrefetchBatchSampler::with_capacity(
            src.clone(),
            batch_size,
            active_seq_len,
            rng_seed,
            prefetch_cap,
        )?)
    } else {
        None
    };
    let mut async_ckpt_writer = if args.async_save {
        Some(AsyncCheckpointWriter::new()?)
    } else {
        None
    };
    let mut step_weight_cache = StepWeightCache::new();
    step_weight_cache.set_sparse_spike_dw(args.sparse_spike_dw);
    let mut dev_metrics_acc = DeviceMetricsAccumulator::new();
    let mut train_profiler = args
        .profile_train
        .then(|| TrainProfileAccumulator::new(tokens_per_step_u64));

    let vocab_size = model_cfg.vocab_size;
    let log_every = if args.eval_every > 0 {
        args.eval_every.clamp(1, 50)
    } else {
        50
    };

    let mut grad_accumulator = GradientsAccumulator::<SpikingRwkv>::new();
    let train_start = Instant::now();
    let mut window_start = Instant::now();
    let mut window_tokens: u64 = 0;
    let mut cumulative_tokens_seen = start_tokens_seen;

    let mut final_train_loss = 0.0f32;
    let mut final_val_loss = None;
    let mut final_fire_rate = 0.0f32;
    let mut final_w_zero = 0.0f32;
    let mut final_eff_ops = 0.0f32;
    let mut last_sample = None;

    for local_step in 1..=args.steps {
        let step_wall_t0 = Instant::now();
        let global_step = start_step + local_step;

        // Phase C-2: Progressive Growing Pretraining milestone execution.
        if let Some(ref grow_sched) = progressive_grow {
            let grow_events = grow_sched.events_at_step(global_step);
            if !grow_events.is_empty() {
                let params_before = model.num_params();
                for (ev_idx, ev) in grow_events.into_iter().enumerate() {
                    let ev_seed = args
                        .seed
                        .wrapping_add((global_step as u64).wrapping_mul(100_003))
                        .wrapping_add(ev_idx as u64);
                    match ev.action {
                        ProgressiveGrowAction::Width { delta_ch } => {
                            let n_layers = model.blocks.len();
                            for layer_idx in 0..n_layers {
                                let layer_seed = ev_seed.wrapping_add(layer_idx as u64);
                                let (grown, rep) =
                                    grow_ffn_width(model, layer_idx, delta_ch, layer_seed)
                                        .map_err(|e| {
                                            anyhow::anyhow!(
                                                "--progressive-grow step {global_step} grow_ffn_width(layer={layer_idx}, +{delta_ch}) failed: {e}"
                                            )
                                        })?;
                                model = grown;
                                if let Some(ref mut fopt) = fast_optim {
                                    fopt.resize_for_topology(&rep.optimizer_ops).map_err(|e| {
                                        anyhow::anyhow!(
                                            "--progressive-grow optimizer resize after grow_ffn_width failed: {e}"
                                        )
                                    })?;
                                }
                                refresh_or_invalidate_step_cache(&mut step_weight_cache, None);
                            }
                            model_cfg = model.config().clone();
                            ckpt_cfg.model = model_cfg.clone();
                            println!(
                                "[progressive-grow] step {global_step}: width +{delta_ch} -> d_ffn={:?} (params {} -> {})",
                                model_cfg.resolved_d_ffn_per_layer(),
                                params_before,
                                model.num_params(),
                            );
                        }
                        ProgressiveGrowAction::Depth { count } => {
                            let old_layers = model.config().n_layers;
                            for k in 0..count {
                                let cur_layers = model.config().n_layers;
                                let insert_idx = ((cur_layers * 2) / 3)
                                    .clamp(1usize.min(cur_layers), cur_layers);
                                let current_ffn = model
                                    .config()
                                    .resolved_d_ffn_per_layer()
                                    .last()
                                    .copied()
                                    .unwrap_or_else(|| model.config().d_ffn());
                                let min_floor = min_ffn_width_for_model(model.config().d_model);
                                let new_d_ffn = align_up_32(current_ffn.max(min_floor));
                                let depth_seed = ev_seed.wrapping_add(10_000 + k as u64);
                                let (grown, rep) =
                                    grow_depth(model, insert_idx, Some(new_d_ffn), depth_seed)
                                        .map_err(|e| {
                                            anyhow::anyhow!(
                                                "--progressive-grow step {global_step} grow_depth(insert_idx={insert_idx}) failed: {e}"
                                            )
                                        })?;
                                model = grown;
                                if let Some(ref mut fopt) = fast_optim {
                                    fopt.resize_for_topology(&rep.optimizer_ops).map_err(|e| {
                                        anyhow::anyhow!(
                                            "--progressive-grow optimizer resize after grow_depth failed: {e}"
                                        )
                                    })?;
                                }
                                refresh_or_invalidate_step_cache(&mut step_weight_cache, None);
                            }
                            model_cfg = model.config().clone();
                            ckpt_cfg.model = model_cfg.clone();
                            println!(
                                "[progressive-grow] step {global_step}: depth +{count} -> n_layers {old_layers} -> {} (params {} -> {})",
                                model_cfg.n_layers,
                                params_before,
                                model.num_params(),
                            );
                        }
                    }
                }
            }
        }

        // Phase C-1: Curriculum Sequence Length schedule update.
        let curr_sched_step = if args.total_steps.is_some() {
            global_step
        } else {
            local_step
        };
        let step_seq_len = curriculum_seq
            .as_ref()
            .map(|c| c.seq_len_for_step(curr_sched_step, schedule_total_steps))
            .unwrap_or(seq_len);
        if step_seq_len != active_seq_len {
            println!(
                "[curriculum-seq] step {global_step}/{target_step}: seq_len {active_seq_len} -> {step_seq_len}"
            );
            active_seq_len = step_seq_len;
            if let Some(ref src) = prefetch_src {
                // Drop previous prefetcher first so its worker thread joins cleanly before spawning the new one.
                drop(prefetcher.take());
                prefetcher = Some(PrefetchBatchSampler::with_capacity(
                    src.clone(),
                    batch_size,
                    active_seq_len,
                    rng_seed.wrapping_add(global_step as u64),
                    prefetch_cap,
                )?);
            }
        }

        let step_tokens_u64 = (eff_batch_size * active_seq_len) as u64;
        cumulative_tokens_seen = cumulative_tokens_seen.saturating_add(step_tokens_u64);
        let tokens_seen = cumulative_tokens_seen;
        let is_last = local_step == args.steps;
        let do_eval =
            can_eval_val && ((args.eval_every > 0 && global_step % args.eval_every == 0) || is_last);
        let do_log = local_step == 1 || global_step % log_every == 0 || do_eval || is_last;

        let mut step_timings = TrainStepTimings::default();

        let (grads_params, train_loss_val, step_fire_rate, step_w_zero, step_eff_ops) =
            if args.train_fast {
                // 1x/step ternary weight quantization cached across all `grad_accum` microsteps & GC recompute!
                let t_wq = Instant::now();
                step_weight_cache.refresh(&model);
                step_timings.weight_quant_ms = t_wq.elapsed().as_secs_f64() * 1000.0;

                let loss_scale = 1.0f32 / (args.grad_accum as f32);
                let pf = prefetcher
                    .as_ref()
                    .expect("prefetcher initialized when args.train_fast is true");

                let mut step_loss_t: Option<Tensor<1>> = None;
                let grads = if args.grad_accum == 1 {
                    let (inputs, targets, mask_opt) = pf.next_tensors(&train_device)?;
                    let out = model.forward_backward_train_fast(
                        inputs,
                        targets,
                        mask_opt,
                        &step_weight_cache,
                        args.ce_chunk_tokens,
                        1.0,
                    );
                    step_timings.forward_ms += out.timings.forward_ms;
                    step_timings.ce_loss_ms += out.timings.ce_loss_ms;
                    step_timings.backward_ms += out.timings.backward_ms;
                    dev_metrics_acc.record(out.fire_rate_tensor, out.w_zero_tensor);
                    step_loss_t = Some(out.loss_tensor);
                    out.grads
                } else {
                    for _micro in 0..args.grad_accum {
                        let (inputs, targets, mask_opt) = pf.next_tensors(&train_device)?;
                        let out = model.forward_backward_train_fast(
                            inputs,
                            targets,
                            mask_opt,
                            &step_weight_cache,
                            args.ce_chunk_tokens,
                            loss_scale,
                        );
                        step_timings.forward_ms += out.timings.forward_ms;
                        step_timings.ce_loss_ms += out.timings.ce_loss_ms;
                        step_timings.backward_ms += out.timings.backward_ms;
                        dev_metrics_acc.record(out.fire_rate_tensor, out.w_zero_tensor);
                        step_loss_t = Some(match step_loss_t.take() {
                            Some(acc) => acc + out.loss_tensor,
                            None => out.loss_tensor,
                        });
                        grad_accumulator.accumulate(&model, out.grads);
                    }
                    grad_accumulator.grads()
                };

                // DeviceMetricsAccumulator: sync D2H ONLY on logged / eval / final steps!
                let (l_val, f_val, wz_val, eff_val) = if do_log {
                    let loss_f = match step_loss_t {
                        Some(st_loss) => st_loss
                            .div_scalar(args.grad_accum as f32)
                            .into_scalar::<f32>(),
                        None => final_train_loss,
                    };
                    let (fire_f, wz_f) = dev_metrics_acc.flush_averages();
                    let eff_f = effective_synapse_rate(fire_f, wz_f);
                    (loss_f, fire_f, wz_f, eff_f)
                } else {
                    drop(step_loss_t);
                    (
                        final_train_loss,
                        final_fire_rate,
                        final_w_zero,
                        final_eff_ops,
                    )
                };

                (grads, l_val, f_val, wz_val, eff_val)
            } else {
                let mut step_loss_sum = 0.0f64;
                let mut step_fire_sum = 0.0f64;
                let mut step_w_zero_sum = 0.0f64;
                let mut step_eff_ops_sum = 0.0f64;

                let ad_strategy = train_device.gradient_checkpointing_strategy();
                let lift_teacher = |t: Tensor<3>| -> Tensor<3> {
                    let t = t.autodiff();
                    match ad_strategy {
                        Some(s) => t.with_gradient_checkpointing_strategy(s),
                        None => t,
                    }
                };

                let mut compute_micro_step =
                    |model_ref: &SpikingRwkv,
                     rng_ref: &mut StdRng,
                     loss_scale: f32|
                     -> Result<snn_model::CheckpointedBackwardOutput> {
                        let t_micro_start = Instant::now();
                        let mut t_ce_start = t_micro_start;
                        let mut t_ce_end = t_micro_start;
                        let out = match &dataset {
                            TrainingDataset::Lm(lm_ds) => {
                                let (inputs, targets) = lm_ds.sample_train_batch(
                                    batch_size,
                                    active_seq_len,
                                    rng_ref,
                                    &train_device,
                                )?;
                                let teacher_out = kd_teacher_model.as_ref().map(|t_model| {
                                    let (tf, th) = t_model
                                        .forward_with_hidden(inputs.clone().without_autodiff());
                                    (lift_teacher(tf.logits), lift_teacher(th))
                                });
                                let targets_1d = targets.reshape([batch_size * active_seq_len]);
                                model_ref.forward_backward_checkpointed_with_hidden(
                                    inputs,
                                    loss_scale,
                                    |logits, hidden| {
                                        t_ce_start = Instant::now();
                                        let logits_2d = logits
                                            .clone()
                                            .reshape([batch_size * active_seq_len, vocab_size]);
                                        let ce = loss_fn.forward(logits_2d, targets_1d);
                                        let res = if let Some((t_logits, t_hidden)) = teacher_out {
                                            let kl = kd_kl_divergence_loss(
                                                logits,
                                                t_logits,
                                                None,
                                                args.kd_temp,
                                            );
                                            let mut total = ce.mul_scalar(1.0 - args.kd_alpha)
                                                + kl.mul_scalar(args.kd_alpha);
                                            if args.kd_hidden_weight > 0.0 {
                                                let h_mse =
                                                    kd_hidden_mse_loss(hidden, t_hidden, None);
                                                total =
                                                    total + h_mse.mul_scalar(args.kd_hidden_weight);
                                            }
                                            total
                                        } else {
                                            ce
                                        };
                                        t_ce_end = Instant::now();
                                        res
                                    },
                                )
                            }
                            TrainingDataset::Sft(sft_ds) => {
                                let (inputs, targets, loss_mask) = sft_ds.sample_train_batch(
                                    batch_size,
                                    seq_len,
                                    rng_ref,
                                    &train_device,
                                )?;
                                let teacher_out = kd_teacher_model.as_ref().map(|t_model| {
                                    let (tf, th) = t_model
                                        .forward_with_hidden(inputs.clone().without_autodiff());
                                    (lift_teacher(tf.logits), lift_teacher(th))
                                });
                                model_ref.forward_backward_checkpointed_with_hidden(
                                    inputs,
                                    loss_scale,
                                    |logits, hidden| {
                                        t_ce_start = Instant::now();
                                        let ce = masked_cross_entropy_loss(
                                            logits.clone(),
                                            targets,
                                            loss_mask.clone(),
                                        );
                                        let res = if let Some((t_logits, t_hidden)) = teacher_out {
                                            let kl = kd_kl_divergence_loss(
                                                logits,
                                                t_logits,
                                                Some(loss_mask.clone()),
                                                args.kd_temp,
                                            );
                                            let mut total = ce.mul_scalar(1.0 - args.kd_alpha)
                                                + kl.mul_scalar(args.kd_alpha);
                                            if args.kd_hidden_weight > 0.0 {
                                                let h_mse = kd_hidden_mse_loss(
                                                    hidden,
                                                    t_hidden,
                                                    Some(loss_mask),
                                                );
                                                total =
                                                    total + h_mse.mul_scalar(args.kd_hidden_weight);
                                            }
                                            total
                                        } else {
                                            ce
                                        };
                                        t_ce_end = Instant::now();
                                        res
                                    },
                                )
                            }
                        };
                        let t_bwd_end = Instant::now();
                        step_timings.forward_ms +=
                            t_ce_start.duration_since(t_micro_start).as_secs_f64() * 1000.0;
                        step_timings.ce_loss_ms +=
                            t_ce_end.duration_since(t_ce_start).as_secs_f64() * 1000.0;
                        step_timings.backward_ms +=
                            t_bwd_end.duration_since(t_ce_end).as_secs_f64() * 1000.0;
                        Ok(out)
                    };

                let grads = if args.grad_accum == 1 {
                    let step_out = compute_micro_step(&model, &mut train_rng, 1.0)?;
                    step_loss_sum = step_out.loss as f64;
                    step_fire_sum = step_out.avg_fire_rate as f64;
                    step_w_zero_sum = step_out.avg_w_zero as f64;
                    step_eff_ops_sum = step_out.eff_ops as f64;
                    step_out.grads
                } else {
                    let loss_scale = 1.0f32 / (args.grad_accum as f32);
                    for _micro in 0..args.grad_accum {
                        let step_out = compute_micro_step(&model, &mut train_rng, loss_scale)?;
                        step_loss_sum += step_out.loss as f64;
                        step_fire_sum += step_out.avg_fire_rate as f64;
                        step_w_zero_sum += step_out.avg_w_zero as f64;
                        step_eff_ops_sum += step_out.eff_ops as f64;

                        grad_accumulator.accumulate(&model, step_out.grads);
                    }
                    grad_accumulator.grads()
                };

                let accum_denom = args.grad_accum as f64;
                (
                    grads,
                    (step_loss_sum / accum_denom) as f32,
                    (step_fire_sum / accum_denom) as f32,
                    (step_w_zero_sum / accum_denom) as f32,
                    (step_eff_ops_sum / accum_denom) as f32,
                )
            };

        let current_lr = resolve_step_lr_with_schedule(
            local_step,
            global_step,
            args.steps,
            args.total_steps,
            args.lr,
            args.warmup_steps,
            args.min_lr_ratio,
            args.lr_schedule,
            args.wsd_decay_ratio,
        );
        let t_opt = Instant::now();
        if let Some(ref mut fopt) = fast_optim {
            model = fopt.step(current_lr, model, grads_params);
        } else {
            model = optim.step(current_lr, model, grads_params);
        }
        step_timings.optim_step_ms = t_opt.elapsed().as_secs_f64() * 1000.0;

        if let Some(ref mut prof) = train_profiler {
            prof.record_step_with_tokens(
                step_timings,
                step_wall_t0.elapsed().as_secs_f64() * 1000.0,
                step_tokens_u64,
            );
        }

        window_tokens = window_tokens.saturating_add(step_tokens_u64);
        final_train_loss = train_loss_val;
        final_fire_rate = step_fire_rate;
        final_w_zero = step_w_zero;
        final_eff_ops = step_eff_ops;

        if do_log {
            let elapsed_window = window_start.elapsed().as_secs_f64().max(1e-9);
            let tok_per_sec = (window_tokens as f64) / elapsed_window;
            window_start = Instant::now();
            window_tokens = 0;

            let elapsed_s = train_start.elapsed().as_secs_f64();
            let remaining_steps = args.steps.saturating_sub(local_step);
            let eta_secs = if remaining_steps == 0 {
                0.0
            } else {
                (elapsed_s / (local_step as f64)) * (remaining_steps as f64)
            };
            let eta_str = format_eta(eta_secs);
            let tokens_str = format_token_count(tokens_seen);

            let sparsity = 1.0 - step_fire_rate;
            let flip_tag = match fast_optim.as_ref().and_then(|o| o.last_flip_rate()) {
                Some(r) => format!(" | flip_rate {:.3}%", r * 100.0),
                None => String::new(),
            };
            if do_eval {
                let eval_model = model.valid();
                let (val_loss, val_fire, val_w_zero, val_eff_ops) = evaluate_validation(
                    &eval_model,
                    &dataset,
                    batch_size,
                    seq_len,
                    args.eval_batches,
                    args.seed.wrapping_add(1_000_000 + global_step as u64),
                    &eval_device,
                )?;
                final_val_loss = Some(val_loss);
                let is_new_best = best_val_loss.is_none_or(|prev| val_loss < prev);
                if is_new_best {
                    best_val_loss = Some(val_loss);
                    if let Some(ref mut writer) = async_ckpt_writer {
                        writer.submit_best_checkpoint(
                            args.ckpt_dir.clone(),
                            &eval_model,
                            ckpt_cfg.clone(),
                        )?;
                    } else {
                        save_best_checkpoint_atomic(&args.ckpt_dir, &eval_model, &ckpt_cfg)?;
                    }
                }
                let val_sparsity = 1.0 - val_fire;
                let ppl = (val_loss as f64).exp();
                let best_tag = if is_new_best { " [new best]" } else { "" };
                println!(
                    "step {global_step:>5}/{target_step} | lr {current_lr:.2e} | train_loss {train_loss_val:.4} | val_loss {val_loss:.4} | ppl {ppl:.2} | fire {:.2}% | sparsity {:.2}% | w_zero {:.2}% | eff_ops {:.2}%{flip_tag} | tokens {tokens_str} | {tok_per_sec:.1} tok/s | ETA {eta_str}{best_tag}",
                    val_fire * 100.0,
                    val_sparsity * 100.0,
                    val_w_zero * 100.0,
                    val_eff_ops * 100.0,
                );
                append_metrics_jsonl(
                    &args.ckpt_dir,
                    &MetricsRecord {
                        step: global_step,
                        tokens_seen,
                        train_loss: train_loss_val,
                        val_loss: Some(val_loss),
                        ppl: Some(ppl),
                        fire: val_fire,
                        sparsity: val_sparsity,
                        w_zero: val_w_zero,
                        eff_ops: val_eff_ops,
                        lr: current_lr,
                        tok_s: tok_per_sec,
                        elapsed_s,
                    },
                )?;

                if let Some(sample_prompt) = args.sample_prompt.as_deref() {
                    let sample_text = generate_packed_sample(
                        &eval_model,
                        &tokenizer,
                        sample_prompt,
                        args.sample_tokens,
                        args.seed.wrapping_add(2_000_000 + global_step as u64),
                    )?;
                    let single_line = sample_text.replace('\r', "").replace('\n', "\\n");
                    println!("[sample step={global_step}] {single_line}");
                    last_sample = Some(sample_text);
                }
            } else {
                println!(
                    "step {global_step:>5}/{target_step} | lr {current_lr:.2e} | train_loss {train_loss_val:.4} | val_loss    n/a | ppl    n/a | fire {:.2}% | sparsity {:.2}% | w_zero {:.2}% | eff_ops {:.2}%{flip_tag} | tokens {tokens_str} | {tok_per_sec:.1} tok/s | ETA {eta_str}",
                    step_fire_rate * 100.0,
                    sparsity * 100.0,
                    step_w_zero * 100.0,
                    step_eff_ops * 100.0,
                );
                append_metrics_jsonl(
                    &args.ckpt_dir,
                    &MetricsRecord {
                        step: global_step,
                        tokens_seen,
                        train_loss: train_loss_val,
                        val_loss: None,
                        ppl: None,
                        fire: step_fire_rate,
                        sparsity,
                        w_zero: step_w_zero,
                        eff_ops: step_eff_ops,
                        lr: current_lr,
                        tok_s: tok_per_sec,
                        elapsed_s,
                    },
                )?;
            }
        }

        let do_save = (args.save_every > 0 && global_step % args.save_every == 0) || is_last;
        if do_save {
            let valid_model = model.valid();
            let state = TrainerState {
                completed_steps: global_step,
                best_val_loss,
                tokens_seen,
            };
            if let Some(ref mut writer) = async_ckpt_writer {
                writer.submit_checkpoint(
                    args.ckpt_dir.clone(),
                    &valid_model,
                    ckpt_cfg.clone(),
                    Some(state),
                )?;
                println!(
                    "queued async checkpoint -> {} (step {global_step})",
                    args.ckpt_dir.join(WEIGHTS_FILENAME).display()
                );
            } else {
                save_checkpoint_atomic(&args.ckpt_dir, &valid_model, &ckpt_cfg)?;
                save_trainer_state_atomic(&args.ckpt_dir, &state)?;
                println!(
                    "saved checkpoint -> {} (step {global_step})",
                    args.ckpt_dir.join(WEIGHTS_FILENAME).display()
                );
            }
        }
    }

    if let Some(writer) = async_ckpt_writer.take() {
        writer.finish()?;
    }

    if let Some(export_path) = &args.export_packed {
        let packed = model.valid().into_packed_inference();
        export_packed_checkpoint(&packed, export_path)?;
    }

    if let Some(ref prof) = train_profiler {
        let mode_tag = if args.train_fast && args.optim_8bit {
            "train-fast+optim-8bit"
        } else if args.train_fast {
            "train-fast"
        } else if args.optim_8bit {
            "optim-8bit"
        } else {
            "baseline"
        };
        print!("{}", prof.format_report(mode_tag));
    }

    Ok(TrainSummary {
        steps_completed: target_step,
        final_train_loss,
        final_val_loss,
        best_val_loss,
        final_fire_rate,
        final_w_zero,
        final_eff_ops,
        last_sample,
        train_profile: train_profiler,
    })
}

/// Resolves the tokenizer for generation from CLI override or saved checkpoint metadata.
pub(crate) fn resolve_generation_tokenizer(
    cli_tokenizer: Option<&Path>,
    ckpt_cfg: &CheckpointConfig,
) -> Result<TextTokenizer> {
    let tok = if let Some(path) = cli_tokenizer {
        TextTokenizer::from_file(path)?
    } else if ckpt_cfg.tokenizer.kind == "bpe" {
        let saved_path = ckpt_cfg.tokenizer.path.as_deref().context(
            "checkpoint config specifies bpe tokenizer without a path; pass --tokenizer <path>",
        )?;
        TextTokenizer::from_file(saved_path)?
    } else {
        TextTokenizer::byte()
    };

    if tok.vocab_size() != ckpt_cfg.model.vocab_size {
        bail!(
            "tokenizer vocab_size ({}) does not match checkpoint model vocab_size ({})",
            tok.vocab_size(),
            ckpt_cfg.model.vocab_size
        );
    }

    Ok(tok)
}

/// Resolves the tokenizer for generation/chat from a `.snnp` packed model without loading FP32 weights.
fn resolve_packed_tokenizer(
    cli_tokenizer: Option<&Path>,
    ckpt_dir: &Path,
    snnp_path: Option<&Path>,
    model_cfg: &SpikingRwkvConfig,
) -> Result<TextTokenizer> {
    let tok = if let Some(path) = cli_tokenizer {
        TextTokenizer::from_file(path)?
    } else if model_cfg.vocab_size == 256 {
        TextTokenizer::byte()
    } else {
        let mut candidate_dirs = vec![ckpt_dir.to_path_buf()];
        if let Some(parent) = snnp_path.and_then(Path::parent)
            && !parent.as_os_str().is_empty()
            && parent != ckpt_dir
        {
            candidate_dirs.push(parent.to_path_buf());
        }
        for dir in candidate_dirs {
            let cfg_path = dir.join(CONFIG_FILENAME);
            if cfg_path.exists() {
                let cfg_str = fs::read_to_string(&cfg_path).with_context(|| {
                    format!("failed to read checkpoint config '{}'", cfg_path.display())
                })?;
                let ckpt_cfg: CheckpointConfig = serde_json::from_str(&cfg_str).with_context(
                    || format!("failed to parse checkpoint config '{}'", cfg_path.display()),
                )?;
                return resolve_generation_tokenizer(None, &ckpt_cfg);
            }
        }
        bail!(
            "packed model has vocab_size={} (!= 256); pass --tokenizer <path/to/tokenizer.json>",
            model_cfg.vocab_size
        );
    };

    if tok.vocab_size() != model_cfg.vocab_size {
        bail!(
            "tokenizer vocab_size ({}) does not match packed model vocab_size ({})",
            tok.vocab_size(),
            model_cfg.vocab_size
        );
    }

    Ok(tok)
}

/// Unified `O(1)` recurrent state across CPU/GPU packed engines and `FastGpuSpikingRwkv`.
enum RunnerState {
    Packed(PackedRwkvState),
    GpuFast(Box<GpuRwkvState>),
}

impl RunnerState {
    fn memory_bytes(&self) -> usize {
        match self {
            Self::Packed(s) => s.memory_bytes(),
            Self::GpuFast(s) => s.memory_bytes(),
        }
    }

    fn clone_state(&self) -> Self {
        match self {
            Self::Packed(s) => Self::Packed(s.clone()),
            Self::GpuFast(s) => Self::GpuFast(Box::new(s.clone_state())),
        }
    }
}

/// Unified wrapper over baseline CPU [`PackedSpikingRwkv`], fast CPU [`FastPackedSpikingRwkv`],
/// BitPlane GPU [`GpuPackedSpikingRwkv`], and event-driven 2-bit GPU [`FastGpuSpikingRwkv`]
/// for `--generate`, `--chat`, and `--bench-context`.
enum PackedRunner {
    Cpu(PackedSpikingRwkv),
    CpuFast(Box<FastPackedSpikingRwkv>),
    Gpu(GpuPackedSpikingRwkv),
    GpuFast(Box<FastGpuSpikingRwkv>),
}

impl PackedRunner {
    fn from_cpu(mut packed: PackedSpikingRwkv, args: &CliArgs) -> Result<Self> {
        let use_gpu_fast = args.gpu_fast_enabled();
        let use_cpu_fast = args.cpu_fast_enabled();
        let cmix_prune = args.resolve_cmix_k_prune_config()?;
        if args.packed_gpu && use_gpu_fast {
            bail!("--packed-gpu cannot be combined with --gpu-fast or --verify-gpu-fast");
        }
        if use_gpu_fast && args.cpu_fast {
            bail!("--gpu-fast cannot be combined with --cpu-fast");
        }
        if args.packed_gpu && (use_cpu_fast || args.lm_head_int8) {
            bail!("--packed-gpu cannot be combined with --cpu-fast or --lm-head-int8");
        }
        if args.packed_gpu && cmix_prune.is_enabled() {
            bail!(
                "--cmix-k-prune-mode ({}) is supported on --packed, --cpu-fast, and --gpu-fast (not --packed-gpu)",
                cmix_prune.mode
            );
        }
        if let Some(0) = args.threads {
            bail!("--threads must be >= 1");
        }
        if use_gpu_fast {
            let mut gpu_fast = FastGpuSpikingRwkv::from_packed(&packed, args.lm_head_int8);
            gpu_fast.set_cmix_k_prune_config(cmix_prune);
            Ok(Self::GpuFast(Box::new(gpu_fast)))
        } else if args.packed_gpu {
            let gpu = packed.into_gpu_packed().ok_or_else(|| {
                anyhow::anyhow!(
                    "--packed-gpu requires a GPU backend (`--no-default-features --features cuda`, `vulkan`, or `metal`) and an available GPU device; active backend is '{}'",
                    active_backend_name()
                )
            })?;
            Ok(Self::Gpu(gpu))
        } else if use_cpu_fast {
            if !args.cpu_fast && args.lm_head_int8 {
                eprintln!("[info] --lm-head-int8 automatically enabled --cpu-fast");
            }
            let num_threads = args.threads.unwrap_or_else(default_cpu_threads);
            let mut fast = packed.into_cpu_fast(num_threads, args.lm_head_int8);
            fast.set_cmix_k_prune_config(cmix_prune);
            Ok(Self::CpuFast(Box::new(fast)))
        } else {
            packed.set_cmix_k_prune_config(cmix_prune);
            Ok(Self::Cpu(packed))
        }
    }

    fn cmix_k_prune_config(&self) -> CmixKPruneConfig {
        match self {
            Self::Cpu(p) => p.cmix_k_prune_config(),
            Self::CpuFast(f) => f.cmix_k_prune_config(),
            Self::Gpu(_) => CmixKPruneConfig::new(CmixKPruneMode::None, 0.0),
            Self::GpuFast(g) => g.cmix_k_prune_config(),
        }
    }

    fn config(&self) -> &SpikingRwkvConfig {
        match self {
            Self::Cpu(p) => p.config(),
            Self::CpuFast(f) => f.config(),
            Self::Gpu(g) => g.config(),
            Self::GpuFast(g) => g.config(),
        }
    }

    fn avg_w_zero(&self) -> f32 {
        match self {
            Self::Cpu(p) => p.avg_w_zero(),
            Self::CpuFast(f) => f.avg_w_zero(),
            Self::Gpu(g) => g.avg_w_zero(),
            Self::GpuFast(g) => g.average_weight_zero_ratio(),
        }
    }

    fn packed_weight_bytes(&self) -> usize {
        match self {
            Self::Cpu(p) => p.packed_weight_bytes(),
            Self::CpuFast(f) => f.packed_weight_bytes(),
            Self::Gpu(g) => g.packed_weight_bytes(),
            Self::GpuFast(g) => g.memory_report().packed_weight_bytes,
        }
    }

    fn memory_report(&self) -> PackedMemoryReport {
        match self {
            Self::Cpu(p) => p.memory_report(),
            Self::CpuFast(f) => f.memory_report(),
            Self::Gpu(g) => g.memory_report(),
            Self::GpuFast(g) => g.memory_report(),
        }
    }

    fn init_state(&self) -> RunnerState {
        match self {
            Self::Cpu(p) => RunnerState::Packed(p.init_packed_state()),
            Self::CpuFast(f) => RunnerState::Packed(f.init_packed_state()),
            Self::Gpu(g) => RunnerState::Packed(g.init_packed_state()),
            Self::GpuFast(g) => RunnerState::GpuFast(Box::new(g.init_state())),
        }
    }

    fn reset_state(&self, state: &mut RunnerState) {
        match state {
            RunnerState::GpuFast(g_state) => g_state.reset(),
            RunnerState::Packed(_) => {
                *state = self.init_state();
            }
        }
    }

    fn forward_step_profiled(
        &self,
        token_id: usize,
        state: &mut RunnerState,
        cpu_profile: Option<&mut CpuProfileAccumulator>,
        gpu_profile: Option<&mut GpuProfileAccumulator>,
    ) -> (Vec<f32>, f32) {
        match (self, state) {
            (Self::Cpu(p), RunnerState::Packed(st)) => {
                p.forward_step_packed_profiled(token_id, st, cpu_profile)
            }
            (Self::CpuFast(f), RunnerState::Packed(st)) => {
                f.forward_step_packed_profiled(token_id, st, cpu_profile)
            }
            (Self::Gpu(g), RunnerState::Packed(st)) => g.forward_step_packed(token_id, st),
            (Self::GpuFast(g), RunnerState::GpuFast(st)) => {
                g.forward_step_profiled(token_id, st, gpu_profile)
            }
            _ => unreachable!("RunnerState variant must match PackedRunner variant"),
        }
    }

    fn supports_cpu_profile(&self) -> bool {
        matches!(self, Self::Cpu(_) | Self::CpuFast(_))
    }

    fn supports_gpu_profile(&self) -> bool {
        matches!(self, Self::GpuFast(_))
    }

    fn init_gpu_profile(&self) -> Option<GpuProfileAccumulator> {
        match self {
            Self::GpuFast(_) => Some(GpuProfileAccumulator::new(0)),
            _ => None,
        }
    }

    fn backend_label(&self) -> String {
        match self {
            Self::Cpu(_) => "packed-cpu".to_string(),
            Self::CpuFast(f) => format!("cpu-fast({}x{})", f.simd_isa(), f.num_threads()),
            Self::Gpu(g) => g.backend_name().to_string(),
            Self::GpuFast(g) => g.backend_label().to_string(),
        }
    }

    fn mode_label(&self) -> &'static str {
        match self {
            Self::Cpu(_) => "packed(AND+POPCNT)",
            Self::CpuFast(f) => {
                if f.is_lm_head_int8() {
                    "cpu-fast(event+simd+lm_int8)"
                } else {
                    "cpu-fast(event+simd+lm_f32)"
                }
            }
            Self::Gpu(_) => "packed-gpu(AND+POPCNT)",
            Self::GpuFast(g) => g.mode_label(),
        }
    }
}

/// Validates Software KV-Assist numeric CLI flags (`--trie-bias-max`, `--auto-recall-*`).
fn validate_kv_assist_args(args: &CliArgs) -> Result<()> {
    if !args.trie_bias_max.is_finite() || args.trie_bias_max < 0.0 {
        bail!(
            "--trie-bias-max must be finite and >= 0.0, got {}",
            args.trie_bias_max
        );
    }
    if !args.auto_recall_entropy.is_finite() || args.auto_recall_entropy < 0.0 {
        bail!(
            "--auto-recall-entropy must be finite and >= 0.0, got {}",
            args.auto_recall_entropy
        );
    }
    if !args.auto_recall_rel_delta.is_finite() || args.auto_recall_rel_delta < 0.0 {
        bail!(
            "--auto-recall-rel-delta must be finite and >= 0.0, got {}",
            args.auto_recall_rel_delta
        );
    }
    if !args.auto_recall_min_gain.is_finite() || args.auto_recall_min_gain < 0.0 {
        bail!(
            "--auto-recall-min-gain must be finite and >= 0.0, got {}",
            args.auto_recall_min_gain
        );
    }
    Ok(())
}

/// Formats Software KV-Assist (Layers A / B / C) summary for `--show-kv-assist`.
pub fn format_kv_assist_summary(stats: &KvAssistStats) -> String {
    format!(
        "[kv-assist] layer_a(virtualize={}, symbols={}) | layer_b(trie_bias={}, entries={}, fires={}) | layer_c(auto_recall={}, triggers={}, accepted={}, rejected={}, skip_func={}, skip_cap={}, mean_clone_us={:.2})\n",
        stats.symbol_virtualize_enabled,
        stats.virtualized_symbols,
        stats.trie_bias_enabled,
        stats.trie_entries,
        stats.trie_bias_fires,
        stats.auto_recall_enabled,
        stats.recall_triggers,
        stats.recall_accepted,
        stats.recall_rejected,
        stats.recall_skipped_func_word,
        stats.recall_skipped_max_forks,
        stats.mean_clone_us(),
    )
}

/// Extracts concise search keywords from recent decoded text for Layer C Auto-Recall,
/// stripping punctuation and common low-signal stopwords.
pub fn extract_recall_query_keywords(recent_text: &str) -> String {
    const STOPWORDS: &[&str] = &[
        "the", "and", "for", "that", "this", "with", "from", "are", "was", "were", "is", "in",
        "on", "at", "to", "of", "a", "an", "it", "be", "as", "by", "or", "not", "but", "can",
        "will", "has", "have", "had", "what", "when", "where", "which", "who", "how", "why",
        "its", "into", "than", "then", "also", "just", "only", "very", "here", "there",
    ];
    let mut seen = std::collections::HashSet::new();
    let mut keywords = Vec::new();
    for raw_part in recent_text
        .split(|c: char| !c.is_alphanumeric() && c != '_' && c != '-')
        .filter(|s| !s.is_empty())
    {
        let trimmed = raw_part.trim_matches('-');
        if trimmed.is_empty() {
            continue;
        }
        let is_ascii = trimmed.is_ascii();
        if is_ascii && trimmed.len() < 2 {
            continue;
        }
        let lower = trimmed.to_ascii_lowercase();
        if STOPWORDS.contains(&lower.as_str()) {
            continue;
        }
        if seen.insert(lower) {
            keywords.push(trimmed.to_string());
        }
    }
    if keywords.len() > 6 {
        keywords.drain(0..keywords.len() - 6);
    }
    keywords.join(" ")
}

/// Populates Layer B [`TokenTrie`] after Prefill from:
/// 1. Extracted [`SalienceSpan`]s on prefilled prompt tokens
/// 2. Current L1 pinned entries in [`MemoryStore`]
/// 3. Code identifiers extracted from the virtualized prompt
fn populate_token_trie(
    trie: &mut TokenTrie,
    salience_spans: &[SalienceSpan],
    observed_tokens: &[u32],
    memory: &MemoryStore,
    virtualized_prompt: &str,
    tokenizer: &TextTokenizer,
    mut symbol_table: Option<&mut SymbolTable>,
) -> Result<()> {
    // 1. Salience spans on observed prefill tokens
    if !salience_spans.is_empty() && !observed_tokens.is_empty() {
        trie.register_salience_spans(observed_tokens, salience_spans);
    }

    // 2. Current L1 pinned entries from MemoryStore (virtualized when Layer A is active)
    let l1_entries = memory.l1_list()?;
    if !l1_entries.is_empty() {
        let texts: Vec<String> = l1_entries
            .into_iter()
            .map(|e| match symbol_table.as_deref_mut() {
                Some(tbl) => tbl.virtualize(&e.content),
                None => e.content,
            })
            .collect();
        let refs: Vec<&str> = texts.iter().map(String::as_str).collect();
        trie.register_text_entries(&refs, |text| tokenizer.encode(text), 0.9_f32);
    }

    // 3. Code identifiers extracted from the virtualized prompt
    let identifiers = TokenTrie::extract_code_identifiers(virtualized_prompt);
    if !identifiers.is_empty() {
        let refs: Vec<&str> = identifiers.iter().map(String::as_str).collect();
        trie.register_text_entries(&refs, |text| tokenizer.encode(text), 1.0_f32);
    }

    Ok(())
}

/// Context bundle for Layer C Hesitation-Triggered Auto-Recall.
struct AutoRecallContext<'a> {
    cfg: AutoRecallConfig,
    memory: &'a MemoryStore,
    tokenizer: &'a TextTokenizer,
    symbol_table: Option<&'a mut SymbolTable>,
}

/// Layer C Hesitation-Triggered Auto-Recall via O(1) `RunnerState::clone_state()` fork
/// (`PackedRwkvState::clone()` on CPU / `GpuRwkvState::clone_state()` on `--gpu-fast`)
/// with strict entropy information-gain rollback gate (`H_recall < H_orig - min_gain`).
///
/// Guarantees zero state pollution on rejection: `state` and `logits` are NEVER mutated
/// unless the forked recall strictly reduces next-token entropy by at least `min_gain_bits`.
fn try_auto_recall_packed<F>(
    ctx: &mut AutoRecallContext<'_>,
    state: &mut RunnerState,
    logits: &mut Vec<f32>,
    recent_tokens: &[u32],
    recall_gate: &mut RecallGate,
    stats: &mut KvAssistStats,
    mut forward_step: F,
) -> Result<AutoRecallOutcome>
where
    F: FnMut(usize, &mut RunnerState) -> (Vec<f32>, f32),
{
    if !ctx.cfg.enabled {
        return Ok(AutoRecallOutcome::Skipped);
    }

    let entropy_orig = logits_entropy_bits(logits);
    let prev_tok_text = recent_tokens
        .last()
        .map(|&t| ctx.tokenizer.decode(&[t]))
        .unwrap_or_default();
    let top_cands: Vec<String> = top_k_logit_indices(logits, 3)
        .into_iter()
        .map(|idx| ctx.tokenizer.decode(&[idx as u32]))
        .collect();

    match recall_gate.observe_and_check(entropy_orig, &prev_tok_text, &top_cands) {
        RecallGateDecision::Trigger => {}
        RecallGateDecision::SkippedFunctionWord => {
            stats.recall_skipped_func_word += 1;
            return Ok(AutoRecallOutcome::Skipped);
        }
        RecallGateDecision::SkippedMaxForks => {
            stats.recall_skipped_max_forks += 1;
            return Ok(AutoRecallOutcome::Skipped);
        }
        RecallGateDecision::SkippedCooldown | RecallGateDecision::SkippedEntropy => {
            return Ok(AutoRecallOutcome::Skipped);
        }
    }

    let window_start = recent_tokens.len().saturating_sub(12);
    let recent_text = ctx.tokenizer.decode(&recent_tokens[window_start..]);
    let search_text = match ctx.symbol_table.as_deref() {
        Some(tbl) if !tbl.is_empty() => format!("{} {}", recent_text, tbl.expand(&recent_text)),
        _ => recent_text,
    };
    let query = extract_recall_query_keywords(&search_text);
    if query.is_empty() {
        return Ok(AutoRecallOutcome::NoMemoryHit);
    }

    let hits = ctx.memory.mem_get(&query, 3)?;
    let Some(hit) = hits.first() else {
        return Ok(AutoRecallOutcome::NoMemoryHit);
    };

    let raw_snippet = if hit.key.starts_with("salience:") {
        format!("<|obs|>\n{}\n</|obs|>\n", hit.content)
    } else {
        format!("<|obs|>\n{}: {}\n</|obs|>\n", hit.key, hit.content)
    };
    let formatted_snippet = match ctx.symbol_table.as_deref_mut() {
        Some(tbl) => tbl.virtualize(&raw_snippet),
        None => raw_snippet,
    };
    let mut snippet_tokens = ctx.tokenizer.try_encode(&formatted_snippet)?;
    if snippet_tokens.is_empty() {
        return Ok(AutoRecallOutcome::NoMemoryHit);
    }
    if snippet_tokens.len() > ctx.cfg.max_snippet_tokens {
        snippet_tokens.truncate(ctx.cfg.max_snippet_tokens);
    }

    // O(1) recurrent state fork (e.g. 880 KiB memcpy / device-to-device copy on 500M)
    let t0 = Instant::now();
    let mut fork_state = state.clone_state();
    let clone_us = t0.elapsed().as_secs_f64() * 1e6;
    stats.recall_triggers += 1;
    stats.recall_clone_us_total += clone_us;
    recall_gate.record_fork();

    let mut recall_logits_opt: Option<Vec<f32>> = None;
    for &tok in &snippet_tokens {
        let (step_logits, _fire) = forward_step(tok as usize, &mut fork_state);
        recall_logits_opt = Some(step_logits);
    }

    let Some(recall_logits) = recall_logits_opt else {
        stats.recall_rejected += 1;
        return Ok(AutoRecallOutcome::Rejected {
            entropy_orig,
            entropy_recall: entropy_orig,
            clone_us,
            snippet_tokens: 0,
        });
    };

    let entropy_recall = logits_entropy_bits(&recall_logits);
    if entropy_recall < entropy_orig - ctx.cfg.min_gain_bits {
        // ACCEPT: adopt forked state & lower-entropy logits
        *state = fork_state;
        *logits = recall_logits;
        stats.recall_accepted += 1;
        Ok(AutoRecallOutcome::Accepted {
            entropy_orig,
            entropy_recall,
            clone_us,
            snippet_tokens: snippet_tokens.len(),
        })
    } else {
        // REJECT: drop fork_state cleanly, keeping original `state` and `logits` untouched!
        drop(fork_state);
        stats.recall_rejected += 1;
        Ok(AutoRecallOutcome::Rejected {
            entropy_orig,
            entropy_recall,
            clone_us,
            snippet_tokens: snippet_tokens.len(),
        })
    }
}

/// O(1) per-token incremental UTF-8 / BPE stream decoder feeding Layer A [`StreamExpander`].
#[derive(Default)]
struct IncrementalStreamDecoder {
    pending_bytes: Vec<u8>,
    last_flushed_tok_idx: usize,
}

impl IncrementalStreamDecoder {
    fn new() -> Self {
        Self::default()
    }

    fn push_token(
        &mut self,
        tokenizer: &TextTokenizer,
        generated_tokens: &[u32],
        expander: &mut StreamExpander,
        table: &SymbolTable,
        out: &mut String,
    ) {
        if generated_tokens.is_empty() {
            return;
        }
        if !tokenizer.is_bpe() {
            let tok = *generated_tokens.last().expect("non-empty generated_tokens");
            if let Ok(b) = u8::try_from(tok) {
                self.pending_bytes.push(b);
            }
            loop {
                match std::str::from_utf8(&self.pending_bytes) {
                    Ok(valid) => {
                        if !valid.is_empty() {
                            out.push_str(&expander.push(valid, table));
                        }
                        self.pending_bytes.clear();
                        break;
                    }
                    Err(err) => {
                        let valid_up_to = err.valid_up_to();
                        if valid_up_to > 0 {
                            let valid = std::str::from_utf8(&self.pending_bytes[..valid_up_to])
                                .expect("valid UTF-8 prefix");
                            out.push_str(&expander.push(valid, table));
                            self.pending_bytes.drain(..valid_up_to);
                        }
                        if let Some(invalid_len) = err.error_len() {
                            out.push_str(&expander.push("\u{FFFD}", table));
                            self.pending_bytes.drain(..invalid_len);
                        } else {
                            // Incomplete multi-byte UTF-8 sequence: wait for subsequent byte(s).
                            break;
                        }
                    }
                }
            }
        } else {
            let anchor = self.last_flushed_tok_idx.saturating_sub(1);
            let cur = tokenizer.decode(&generated_tokens[anchor..]);
            if cur.ends_with('\u{FFFD}')
                && generated_tokens.len().saturating_sub(self.last_flushed_tok_idx) < 4
            {
                return;
            }
            let delta = if self.last_flushed_tok_idx > anchor {
                let prev = tokenizer.decode(&generated_tokens[anchor..self.last_flushed_tok_idx]);
                match cur.strip_prefix(&prev) {
                    Some(d) => d.to_string(),
                    None => tokenizer.decode(&generated_tokens[self.last_flushed_tok_idx..]),
                }
            } else {
                cur
            };
            if !delta.is_empty() {
                out.push_str(&expander.push(&delta, table));
            }
            self.last_flushed_tok_idx = generated_tokens.len();
        }
    }

    fn finish(
        &mut self,
        tokenizer: &TextTokenizer,
        generated_tokens: &[u32],
        expander: &mut StreamExpander,
        table: &SymbolTable,
        out: &mut String,
    ) {
        if !tokenizer.is_bpe() {
            if !self.pending_bytes.is_empty() {
                let rem = String::from_utf8_lossy(&self.pending_bytes);
                out.push_str(&expander.push(&rem, table));
                self.pending_bytes.clear();
            }
        } else if self.last_flushed_tok_idx < generated_tokens.len() {
            let anchor = self.last_flushed_tok_idx.saturating_sub(1);
            let cur = tokenizer.decode(&generated_tokens[anchor..]);
            let delta = if self.last_flushed_tok_idx > anchor {
                let prev = tokenizer.decode(&generated_tokens[anchor..self.last_flushed_tok_idx]);
                match cur.strip_prefix(&prev) {
                    Some(d) => d.to_string(),
                    None => tokenizer.decode(&generated_tokens[self.last_flushed_tok_idx..]),
                }
            } else {
                cur
            };
            if !delta.is_empty() {
                out.push_str(&expander.push(&delta, table));
            }
            self.last_flushed_tok_idx = generated_tokens.len();
        }
        out.push_str(&expander.finish(table));
    }
}

/// Executes autoregressive generation (standard, `--packed`, `--cpu-fast`, `--lm-head-int8`,
/// `--packed-gpu`, `--gpu-fast`, `--load-packed`, `--profile-cpu`, `--profile-gpu`,
/// `--verify-packed`, and/or `--verify-gpu-fast`).
pub fn run_generate(args: &CliArgs) -> Result<GenerationSummary> {
    if !args.rep_penalty.is_finite() || args.rep_penalty <= 0.0 {
        bail!(
            "--rep-penalty must be finite and > 0.0, got {}",
            args.rep_penalty
        );
    }
    validate_kv_assist_args(args)?;
    let cmix_prune = args.resolve_cmix_k_prune_config()?;
    let verify_gpu_fast = args.verify_gpu_fast;
    let verify = args.verify_packed || verify_gpu_fast;
    let precision_override = resolve_precision_override(args)?;
    let load_packed_path = args.load_packed.as_deref();
    let use_packed_gpu = args.packed_gpu;
    let use_gpu_fast = args.gpu_fast_enabled();
    let use_cpu_fast = args.cpu_fast_enabled();
    if use_packed_gpu && use_gpu_fast {
        bail!("--packed-gpu cannot be combined with --gpu-fast or --verify-gpu-fast");
    }
    if use_gpu_fast && args.cpu_fast {
        bail!("--gpu-fast cannot be combined with --cpu-fast");
    }
    if use_packed_gpu && (use_cpu_fast || args.lm_head_int8) {
        bail!("--packed-gpu cannot be combined with --cpu-fast or --lm-head-int8");
    }
    if let Some(0) = args.threads {
        bail!("--threads must be >= 1");
    }
    let use_packed = args.packed
        || use_packed_gpu
        || use_gpu_fast
        || use_cpu_fast
        || load_packed_path.is_some();
    let effective_max_tokens = if verify_gpu_fast && !args.generate && args.max_tokens == 128 {
        16
    } else {
        args.max_tokens
    };

    let (device_opt, backend_name, dense_model, verify_baseline_packed, packed_model, tokenizer) =
        if let Some(snnp_path) = load_packed_path {
            let cpu_packed = PackedSpikingRwkv::load_packed(snnp_path).with_context(|| {
                format!("failed to load packed checkpoint '{}'", snnp_path.display())
            })?;
            if let Some(export_path) = args.export_packed.as_deref() {
                export_packed_checkpoint(&cpu_packed, export_path)?;
            }
            let tokenizer = resolve_packed_tokenizer(
                args.tokenizer.as_deref(),
                &args.ckpt_dir,
                Some(snnp_path),
                cpu_packed.config(),
            )?;

            // `--verify-gpu-fast` always compares `FastGpuSpikingRwkv` directly against CPU
            // `PackedSpikingRwkv`; `--verify-packed` with `--cpu-fast` also compares against
            // baseline `PackedSpikingRwkv` when `--packed` is passed or no Burn FP32 checkpoint exists.
            let verify_against_baseline_packed = verify_gpu_fast
                || (verify
                    && use_cpu_fast
                    && (args.packed || !args.ckpt_dir.join(WEIGHTS_FILENAME).exists()));

            let baseline_ref = verify_against_baseline_packed.then(|| {
                let mut b = cpu_packed.clone();
                b.set_cmix_k_prune_config(cmix_prune);
                b
            });
            let runner = PackedRunner::from_cpu(cpu_packed, args)?;

            if verify && !verify_against_baseline_packed {
                let (device, backend_name) = select_inference_device();
                device.seed(args.seed);
                let (mut model, _ckpt_cfg) = load_checkpoint(&args.ckpt_dir, &device).with_context(
                    || "--verify-packed with --load-packed requires a Burn FP32 checkpoint in --ckpt-dir",
                )?;
                model.set_precision(PrecisionMode::Fp32);
                (
                    Some(device),
                    backend_name.to_string(),
                    Some(model),
                    None,
                    Some(runner),
                    tokenizer,
                )
            } else {
                // Zero Burn FP32 weight allocation path!
                let label = runner.backend_label();
                (None, label, None, baseline_ref, Some(runner), tokenizer)
            }
        } else {
            let (device, backend_name) = select_inference_device();
            device.seed(args.seed);
            let (mut model, ckpt_cfg) = load_checkpoint(&args.ckpt_dir, &device)?;
            if verify {
                model.set_precision(PrecisionMode::Fp32);
            } else if let Some(mode) = precision_override {
                model.set_precision(mode);
            }
            let tokenizer = resolve_generation_tokenizer(args.tokenizer.as_deref(), &ckpt_cfg)?;
            let mut baseline_ref = None;
            let runner = if use_packed || verify || args.export_packed.is_some() {
                let cpu_packed = model.into_packed_inference();
                if let Some(export_path) = args.export_packed.as_deref() {
                    export_packed_checkpoint(&cpu_packed, export_path)?;
                }
                if verify_gpu_fast {
                    let mut b = cpu_packed.clone();
                    b.set_cmix_k_prune_config(cmix_prune);
                    baseline_ref = Some(b);
                }
                Some(PackedRunner::from_cpu(cpu_packed, args)?)
            } else {
                None
            };
            let active_label = if use_packed_gpu || use_gpu_fast || use_cpu_fast {
                runner
                    .as_ref()
                    .map_or_else(|| backend_name.to_string(), PackedRunner::backend_label)
            } else {
                backend_name.to_string()
            };
            let dense_opt = if verify_gpu_fast { None } else { Some(model) };
            (
                Some(device),
                active_label,
                dense_opt,
                baseline_ref,
                runner,
                tokenizer,
            )
        };

    let symbol_virtualize = args.symbol_virtualize_enabled();
    let mut symbol_table = SymbolTable::new();
    let effective_prompt = if symbol_virtualize {
        symbol_table.virtualize(&args.prompt)
    } else {
        args.prompt.clone()
    };

    let mut prompt_tokens = tokenizer.try_encode(&effective_prompt)?;
    if prompt_tokens.is_empty() {
        // Seed with newline byte in byte mode or token 0 in BPE mode when prompt is empty.
        let seed_tok = if tokenizer.is_bpe() { 0u32 } else { b'\n' as u32 };
        prompt_tokens.push(seed_tok);
    }

    let avg_w_zero = packed_model
        .as_ref()
        .map(|p| p.avg_w_zero())
        .unwrap_or_else(|| {
            // Compute w_zero directly from a lightweight packed view for consistent metrics.
            dense_model
                .as_ref()
                .expect("dense model must exist when packed_model is None")
                .into_packed_inference()
                .avg_w_zero()
        });
    let packed_bytes = packed_model.as_ref().map(|p| p.packed_weight_bytes());

    let mut dense_state = if let Some(model) = dense_model.as_ref()
        && (!use_packed || verify)
    {
        let device = device_opt
            .as_ref()
            .expect("Burn device must exist when running dense or verify path");
        Some(model.init_state(1, device))
    } else {
        None
    };
    let mut baseline_packed_state = verify_baseline_packed
        .as_ref()
        .map(|p| p.init_packed_state());
    let mut packed_state = packed_model.as_ref().map(PackedRunner::init_state);

    let mut cpu_profile = (args.profile_cpu
        && packed_model
            .as_ref()
            .is_some_and(PackedRunner::supports_cpu_profile))
    .then(CpuProfileAccumulator::new);
    if args.profile_cpu && cpu_profile.is_none() {
        eprintln!(
            "[WARN][profile-cpu] --profile-cpu requires CPU packed inference (--packed, --load-packed, or --cpu-fast); ignoring in current mode"
        );
    }
    let mut gpu_profile = if args.profile_gpu {
        packed_model
            .as_ref()
            .and_then(PackedRunner::init_gpu_profile)
    } else {
        None
    };
    if args.profile_gpu && gpu_profile.is_none() {
        eprintln!(
            "[WARN][profile-gpu] --profile-gpu requires --gpu-fast; ignoring in current mode"
        );
    }

    let mut rng_primary = StdRng::seed_from_u64(args.seed);
    let mut rng_verify = StdRng::seed_from_u64(args.seed);

    let mut total_fire = 0.0f64;
    let mut total_steps = 0usize;
    let mut max_logits_diff = 0.0f32;
    let mut matched_tokens = 0usize;
    let mut compared_tokens = 0usize;

    let mut last_ref_logits: Option<Vec<f32>> = None;
    let mut last_packed_logits: Option<Vec<f32>> = None;

    let track_salience = args.auto_salience_enabled() || args.show_salience;
    let mut salience_tracker = SalienceTracker::with_default();
    let mut salience_observed_tokens: Vec<u32> = Vec::with_capacity(prompt_tokens.len());

    let start_time = Instant::now();

    // 1. Prompt prefill (O(1) state update per token).
    for (idx, &tok) in prompt_tokens.iter().enumerate() {
        if track_salience && idx > 0 {
            let prev_primary = if use_packed {
                last_packed_logits.as_deref()
            } else {
                last_ref_logits.as_deref()
            };
            if let Some(prev_logits) = prev_primary {
                salience_tracker.observe_logits(prev_logits, tok as usize);
                salience_observed_tokens.push(tok);
            }
        }

        if let (Some(model), Some(device), Some(state)) =
            (dense_model.as_ref(), device_opt.as_ref(), dense_state.as_mut())
        {
            let tok_tensor =
                Tensor::<1, Int>::from_data(TensorData::new(vec![tok as i64], [1]), device);
            let step = model.forward_step(tok_tensor, state);
            let logits = step
                .logits
                .into_data()
                .try_to_vec::<f32>()
                .expect("step logits must convert to Vec<f32>");
            if !use_packed {
                total_fire += step.avg_fire_rate as f64;
                total_steps += 1;
            }
            last_ref_logits = Some(logits);
        } else if let (Some(base), Some(b_state)) =
            (&verify_baseline_packed, &mut baseline_packed_state)
        {
            let (logits, _fire) = base.forward_step_packed(tok as usize, b_state);
            last_ref_logits = Some(logits);
        }

        if let (Some(packed), Some(p_state)) = (&packed_model, &mut packed_state) {
            let (logits, fire) = packed.forward_step_profiled(
                tok as usize,
                p_state,
                cpu_profile.as_mut(),
                gpu_profile.as_mut(),
            );
            if use_packed {
                total_fire += fire as f64;
                total_steps += 1;
            }
            last_packed_logits = Some(logits);
        }

        if verify
            && let (Some(dl), Some(pl)) = (&last_ref_logits, &last_packed_logits)
        {
            let diff = max_abs_diff(dl, pl);
            if diff > max_logits_diff {
                max_logits_diff = diff;
            }
        }
    }

    let prefill_ms = start_time.elapsed().as_secs_f64() * 1000.0;

    let salience_spans = if track_salience {
        salience_tracker.extract_spans()
    } else {
        Vec::new()
    };
    let session_memory = MemoryStore::open_in_memory()?;
    let l1_pinned_entries = if args.auto_salience_enabled() && !salience_spans.is_empty() {
        session_memory.pin_salience_spans(
            &salience_spans,
            &salience_observed_tokens,
            |ids| tokenizer.decode(ids),
        )?
    } else {
        Vec::new()
    };
    if args.show_salience {
        print!(
            "{}",
            format_salience_spans_report(
                &salience_spans,
                &salience_observed_tokens,
                &tokenizer,
                &l1_pinned_entries,
            )
        );
    }

    // Layer B: Populate Entropy-Gated Token Trie from salience spans, L1 pinned entries,
    // and extracted code identifiers in the virtualized prompt.
    let trie_bias_enabled = args.trie_bias_enabled();
    let mut token_trie = TokenTrie::new(TrieBiasConfig {
        max_bias: args.trie_bias_max,
        ..TrieBiasConfig::default()
    });
    if trie_bias_enabled {
        populate_token_trie(
            &mut token_trie,
            &salience_spans,
            &salience_observed_tokens,
            &session_memory,
            &effective_prompt,
            &tokenizer,
            symbol_virtualize.then_some(&mut symbol_table),
        )?;
    }

    let recall_cfg = AutoRecallConfig::from_cli(args);
    let mut recall_gate = RecallGate::new(recall_cfg.gate_config());
    let mut kv_assist = KvAssistStats {
        no_cli_assist: args.no_cli_assist,
        auto_salience_enabled: args.auto_salience_enabled(),
        symbol_virtualize_enabled: symbol_virtualize,
        virtualized_symbols: symbol_table.len(),
        trie_bias_enabled,
        trie_entries: token_trie.entry_count(),
        trie_bias_fires: 0,
        auto_recall_enabled: recall_cfg.enabled,
        recall_triggers: 0,
        recall_accepted: 0,
        recall_rejected: 0,
        recall_skipped_func_word: 0,
        recall_skipped_max_forks: 0,
        recall_clone_us_total: 0.0,
    };

    // 2. Autoregressive token generation.
    let mut generated_tokens = Vec::with_capacity(effective_max_tokens);
    let mut decode_latencies_ms = Vec::with_capacity(effective_max_tokens);
    let mut history_tokens = prompt_tokens.clone();
    let mut stream_expander = StreamExpander::new();
    let mut stream_decoder = IncrementalStreamDecoder::new();
    let mut streamed_generated_text = String::new();
    let use_rep_penalty = (args.rep_penalty - 1.0).abs() >= f32::EPSILON;
    let stop_on_eos = args.stop_on_eos.unwrap_or(false);
    let eos_token_id = tokenizer.special_tokens().eos;
    let gen_start = Instant::now();

    for _ in 0..effective_max_tokens {
        let step_t0 = Instant::now();
        // Layer C: Hesitation-triggered auto-recall via O(1) state fork + strict entropy gate.
        if recall_cfg.enabled
            && use_packed
            && let (Some(packed), Some(p_state), Some(p_logits)) = (
                packed_model.as_ref(),
                packed_state.as_mut(),
                last_packed_logits.as_mut(),
            )
        {
            let recent_slice = if generated_tokens.len() >= 6 {
                generated_tokens.as_slice()
            } else {
                history_tokens.as_slice()
            };
            let mut recall_ctx = AutoRecallContext {
                cfg: recall_cfg,
                memory: &session_memory,
                tokenizer: &tokenizer,
                symbol_table: symbol_virtualize.then_some(&mut symbol_table),
            };
            let _ = try_auto_recall_packed(
                &mut recall_ctx,
                p_state,
                p_logits,
                recent_slice,
                &mut recall_gate,
                &mut kv_assist,
                |tok, st| {
                    packed.forward_step_profiled(
                        tok,
                        st,
                        cpu_profile.as_mut(),
                        gpu_profile.as_mut(),
                    )
                },
            )?;
            kv_assist.virtualized_symbols = symbol_table.len();
        }

        let primary_logits_raw = if use_packed {
            last_packed_logits
                .as_deref()
                .expect("packed logits must exist after prefill")
        } else {
            last_ref_logits
                .as_deref()
                .expect("dense logits must exist after prefill")
        };

        let sample_t0 = cpu_profile.is_some().then(Instant::now);
        let apply_trie = trie_bias_enabled && !token_trie.is_empty();
        let next_tok = if use_rep_penalty || apply_trie {
            let mut working = primary_logits_raw.to_vec();
            if apply_trie {
                let entropy_bits = logits_entropy_bits(&working);
                let biased =
                    token_trie.apply_logit_biases(&mut working, &history_tokens, entropy_bits);
                if biased > 0 {
                    kv_assist.trie_bias_fires += 1;
                }
            }
            if use_rep_penalty {
                apply_repetition_penalty(&mut working, &history_tokens, args.rep_penalty);
            }
            sample_next_token(&working, args.temperature, args.top_k, &mut rng_primary)
        } else {
            sample_next_token(
                primary_logits_raw,
                args.temperature,
                args.top_k,
                &mut rng_primary,
            )
        };
        if let (Some(t0), Some(prof)) = (sample_t0, cpu_profile.as_mut()) {
            prof.add_other_us(t0.elapsed().as_secs_f64() * 1e6);
        }

        if verify {
            let other_logits_raw = if use_packed {
                last_ref_logits
                    .as_deref()
                    .expect("reference logits must exist during --verify-packed")
            } else {
                last_packed_logits
                    .as_deref()
                    .expect("packed logits must exist during --verify-packed")
            };
            let other_tok = if use_rep_penalty || apply_trie {
                let mut working = other_logits_raw.to_vec();
                if apply_trie {
                    let entropy_bits = logits_entropy_bits(&working);
                    let _ =
                        token_trie.apply_logit_biases(&mut working, &history_tokens, entropy_bits);
                }
                if use_rep_penalty {
                    apply_repetition_penalty(&mut working, &history_tokens, args.rep_penalty);
                }
                sample_next_token(&working, args.temperature, args.top_k, &mut rng_verify)
            } else {
                sample_next_token(
                    other_logits_raw,
                    args.temperature,
                    args.top_k,
                    &mut rng_verify,
                )
            };
            compared_tokens += 1;
            if next_tok == other_tok {
                matched_tokens += 1;
            }
        }

        if stop_on_eos && eos_token_id == Some(next_tok as u32) {
            break;
        }

        generated_tokens.push(next_tok as u32);
        history_tokens.push(next_tok as u32);
        recall_gate.tick_step();
        if symbol_virtualize {
            stream_decoder.push_token(
                &tokenizer,
                &generated_tokens,
                &mut stream_expander,
                &symbol_table,
                &mut streamed_generated_text,
            );
        }

        if let (Some(model), Some(device), Some(state)) =
            (dense_model.as_ref(), device_opt.as_ref(), dense_state.as_mut())
        {
            let tok_tensor =
                Tensor::<1, Int>::from_data(TensorData::new(vec![next_tok as i64], [1]), device);
            let step = model.forward_step(tok_tensor, state);
            let logits = step
                .logits
                .into_data()
                .try_to_vec::<f32>()
                .expect("step logits must convert to Vec<f32>");
            if !use_packed {
                total_fire += step.avg_fire_rate as f64;
                total_steps += 1;
            }
            last_ref_logits = Some(logits);
        } else if let (Some(base), Some(b_state)) =
            (&verify_baseline_packed, &mut baseline_packed_state)
        {
            let (logits, _fire) = base.forward_step_packed(next_tok, b_state);
            last_ref_logits = Some(logits);
        }

        if let (Some(packed), Some(p_state)) = (&packed_model, &mut packed_state) {
            let (logits, fire) = packed.forward_step_profiled(
                next_tok,
                p_state,
                cpu_profile.as_mut(),
                gpu_profile.as_mut(),
            );
            if use_packed {
                total_fire += fire as f64;
                total_steps += 1;
            }
            last_packed_logits = Some(logits);
        }

        if verify
            && let (Some(dl), Some(pl)) = (&last_ref_logits, &last_packed_logits)
        {
            let diff = max_abs_diff(dl, pl);
            if diff > max_logits_diff {
                max_logits_diff = diff;
            }
        }
        decode_latencies_ms.push(step_t0.elapsed().as_secs_f64() * 1000.0);
    }

    let gen_elapsed = gen_start.elapsed().as_secs_f64().max(1e-9);
    let decode_ms = gen_elapsed * 1000.0;
    let latency_p50_ms = compute_percentile_ms(&decode_latencies_ms, 0.50);
    let latency_p95_ms = compute_percentile_ms(&decode_latencies_ms, 0.95);
    let total_elapsed = start_time.elapsed().as_secs_f64().max(1e-9);
    let tokens_per_sec = if !generated_tokens.is_empty() {
        (generated_tokens.len() as f64) / gen_elapsed
    } else {
        (prompt_tokens.len() as f64) / total_elapsed
    };

    let avg_fire_rate = if total_steps > 0 {
        (total_fire / (total_steps as f64)) as f32
    } else {
        0.0
    };
    let eff_ops = effective_synapse_rate(avg_fire_rate, avg_w_zero);
    let sparsity = 1.0 - avg_fire_rate;

    let generated_text = if symbol_virtualize {
        stream_decoder.finish(
            &tokenizer,
            &generated_tokens,
            &mut stream_expander,
            &symbol_table,
            &mut streamed_generated_text,
        );
        streamed_generated_text
    } else {
        tokenizer.decode(&generated_tokens)
    };
    let full_text = if symbol_virtualize && !symbol_table.is_empty() {
        let expanded_prompt = symbol_table.expand(&tokenizer.decode(&prompt_tokens));
        format!("{expanded_prompt}{generated_text}")
    } else {
        let mut all_tokens = prompt_tokens.clone();
        all_tokens.extend_from_slice(&generated_tokens);
        tokenizer.decode(&all_tokens)
    };

    let mode_label = if use_packed {
        packed_model
            .as_ref()
            .map_or("packed(AND+POPCNT)", PackedRunner::mode_label)
    } else {
        "standard"
    };
    let effective_cmix_prune = packed_model
        .as_ref()
        .map_or(cmix_prune, PackedRunner::cmix_k_prune_config);
    println!(
        "snn-cli generate | backend={} | mode={} | tokenizer={} (vocab={}) | fire {:.2}% | sparsity {:.2}% | w_zero {:.2}% | eff_ops {:.2}% | {:.1} tok/s | no_cli_assist={} | cmix_k_prune={}({:.3})",
        backend_name,
        mode_label,
        tokenizer.kind_name(),
        tokenizer.vocab_size(),
        avg_fire_rate * 100.0,
        sparsity * 100.0,
        avg_w_zero * 100.0,
        eff_ops * 100.0,
        tokens_per_sec,
        args.no_cli_assist,
        effective_cmix_prune.mode.as_str(),
        effective_cmix_prune.sparsity,
    );
    println!(
        "gen_timing | prefill_ms={:.3} | decode_ms={:.3} | p50_ms={:.3} | p95_ms={:.3} | decode_tok_s={:.2}",
        prefill_ms, decode_ms, latency_p50_ms, latency_p95_ms, tokens_per_sec
    );
    if let Some(bytes) = packed_bytes {
        println!("packed_bitlinear_bytes={bytes}");
    }
    if verify {
        if verify_gpu_fast {
            let match_pct = if compared_tokens > 0 {
                (matched_tokens as f64) * 100.0 / (compared_tokens as f64)
            } else {
                100.0
            };
            println!(
                "verify_gpu_fast | ref=packed_cpu | backend={backend_name} | mode={mode_label} | max_logits_diff={max_logits_diff:.6e} | matched_tokens={matched_tokens}/{compared_tokens} ({match_pct:.1}%)"
            );
        } else {
            let verify_ref = if verify_baseline_packed.is_some() {
                "baseline_packed"
            } else {
                "burn_fp32"
            };
            println!(
                "verify_packed | ref={verify_ref} | max_logits_diff={max_logits_diff:.6e} | matched_tokens={matched_tokens}/{compared_tokens}"
            );
        }
    }
    if args.show_kv_assist {
        print!("{}", format_kv_assist_summary(&kv_assist));
    }
    if let Some(ref prof) = cpu_profile {
        print!(
            "{}",
            prof.format_table(&format!("{backend_name} | {mode_label}"))
        );
    }
    if let Some(ref gprof) = gpu_profile {
        print!("{}", gprof.format_table(&backend_name, mode_label));
    }
    if let Some(json_path) = args.profile_json.as_deref() {
        let report = ProfileJsonReport {
            command: "generate".to_string(),
            backend: backend_name.clone(),
            mode: mode_label.to_string(),
            no_cli_assist: args.no_cli_assist,
            cli_assist: EffectiveCliAssistFlags::from_cli(args),
            cmix_k_prune_mode: effective_cmix_prune.mode.as_str().to_string(),
            cmix_k_sparsity: effective_cmix_prune.sparsity,
            lm_head_int8: args.lm_head_int8,
            prefill_ms: Some(prefill_ms),
            decode_ms: Some(decode_ms),
            tokens_per_sec: Some(tokens_per_sec),
            latency_p50_ms: Some(latency_p50_ms),
            latency_p95_ms: Some(latency_p95_ms),
            avg_fire_rate: Some(avg_fire_rate),
            avg_w_zero: Some(avg_w_zero),
            eff_ops: Some(eff_ops),
            eval_tokens: None,
            eval_loss: None,
            eval_ppl: None,
            state_bytes_o1: packed_state.as_ref().map(RunnerState::memory_bytes),
            gpu_profile_steps: gpu_profile.as_ref().map(GpuProfileAccumulator::steps),
            gpu_step_profile: gpu_profile.as_ref().map(GpuProfileAccumulator::mean_profile),
            kv_assist: Some(kv_assist.clone()),
        };
        write_profile_json(json_path, &report)?;
    }
    println!("--- output ---");
    println!("{full_text}");

    Ok(GenerationSummary {
        prompt_tokens,
        generated_tokens,
        generated_text,
        full_text,
        avg_fire_rate,
        avg_w_zero,
        eff_ops,
        tokens_per_sec,
        packed_bytes,
        verify_max_logits_diff: verify.then_some(max_logits_diff),
        verify_matched_tokens: verify.then_some((matched_tokens, compared_tokens)),
        salience_spans,
        l1_pinned_entries,
        cpu_profile,
        gpu_profile,
        kv_assist,
    })
}

/// Formats extracted Semantic Salience spans for `--show-salience` output.
pub fn format_salience_spans_report(
    spans: &[SalienceSpan],
    observed_tokens: &[u32],
    tokenizer: &TextTokenizer,
    pinned: &[MemoryEntry],
) -> String {
    use std::fmt::Write as _;

    if spans.is_empty() {
        return "[salience] 0 spans extracted\n".to_string();
    }
    let mut out = String::new();
    let _ = writeln!(
        out,
        "[salience] extracted {} span(s) (pinned {} to L1 auto_salience):",
        spans.len(),
        pinned.len()
    );
    let total = observed_tokens.len();
    for span in spans {
        let start = span.start.min(total);
        let end = span.end.min(total);
        let text = if start < end {
            tokenizer.decode(&observed_tokens[start..end])
        } else {
            String::new()
        };
        let _ = writeln!(
            out,
            "  - [{}..{}] {} (score={:.2}): {:?}",
            start,
            end,
            span.axis.as_str(),
            span.score,
            text.trim()
        );
    }
    out
}

/// Reads one line of raw bytes from `reader` up to `\n` (or EOF), strips trailing `\r\n`,
/// and decodes losslessly for valid UTF-8 while replacing invalid byte sequences (such as
/// Windows PowerShell CP932 / Shift-JIS piped to WSL2) via `String::from_utf8_lossy` instead
/// of failing with `stream did not contain valid UTF-8`.
///
/// Returns `Ok(None)` on clean EOF (`0` bytes read).
pub fn read_line_lossy<R: BufRead>(
    reader: &mut R,
    raw_buf: &mut Vec<u8>,
) -> io::Result<Option<String>> {
    raw_buf.clear();
    let bytes_read = reader.read_until(b'\n', raw_buf)?;
    if bytes_read == 0 {
        return Ok(None);
    }
    while matches!(raw_buf.last(), Some(b'\n' | b'\r')) {
        raw_buf.pop();
    }
    Ok(Some(String::from_utf8_lossy(raw_buf).into_owned()))
}

/// Runs interactive & piped multi-turn `--chat` mode over stdin/stdout with persistent
/// $O(1)$ `PackedRwkvState` (streaming only new user tokens per turn — zero history recomputation).
pub fn run_chat(args: &CliArgs) -> Result<ChatSummary> {
    let interactive = io::stdin().is_terminal();
    let stdin = io::stdin();
    let stdout = io::stdout();
    let mut reader = stdin.lock();
    let mut writer = stdout.lock();
    run_chat_with_io(args, &mut reader, &mut writer, interactive)
}

/// Testable core for `--chat`, reading lines from `reader` and writing responses to `writer`.
pub fn run_chat_with_io<R: BufRead, W: Write>(
    args: &CliArgs,
    reader: &mut R,
    writer: &mut W,
    interactive: bool,
) -> Result<ChatSummary> {
    let mut memory = MemoryStore::open_in_memory()?;
    run_chat_with_memory_and_io(args, &mut memory, reader, writer, interactive)
}

/// Testable core for `--chat` with an explicit session [`MemoryStore`] (L1 persists across `/reset`).
pub fn run_chat_with_memory_and_io<R: BufRead, W: Write>(
    args: &CliArgs,
    memory: &mut MemoryStore,
    reader: &mut R,
    writer: &mut W,
    interactive: bool,
) -> Result<ChatSummary> {
    if !args.rep_penalty.is_finite() || args.rep_penalty <= 0.0 {
        bail!(
            "--rep-penalty must be finite and > 0.0, got {}",
            args.rep_penalty
        );
    }
    validate_kv_assist_args(args)?;

    let (runner, tokenizer, source_label) = if let Some(snnp_path) = args.load_packed.as_deref() {
        let cpu_packed = PackedSpikingRwkv::load_packed(snnp_path).with_context(|| {
            format!("failed to load packed checkpoint '{}'", snnp_path.display())
        })?;
        let tokenizer = resolve_packed_tokenizer(
            args.tokenizer.as_deref(),
            &args.ckpt_dir,
            Some(snnp_path),
            cpu_packed.config(),
        )?;
        let runner = PackedRunner::from_cpu(cpu_packed, args)?;
        (runner, tokenizer, format!("load_packed({})", snnp_path.display()))
    } else {
        let (device, _backend_name) = select_inference_device();
        device.seed(args.seed);
        let (model, ckpt_cfg) = load_checkpoint(&args.ckpt_dir, &device)?;
        let tokenizer = resolve_generation_tokenizer(args.tokenizer.as_deref(), &ckpt_cfg)?;
        let cpu_packed = model.into_packed_inference();
        let runner = PackedRunner::from_cpu(cpu_packed, args)?;
        (runner, tokenizer, format!("ckpt_dir({})", args.ckpt_dir.display()))
    };

    let special = tokenizer.special_tokens();
    let stop_on_eos = args.stop_on_eos.unwrap_or(true);
    let use_rep_penalty = (args.rep_penalty - 1.0).abs() >= f32::EPSILON;
    let auto_salience = args.auto_salience_enabled();
    let track_salience = auto_salience || args.show_salience;
    let symbol_virtualize = args.symbol_virtualize_enabled();
    let trie_bias_enabled = args.trie_bias_enabled();
    let recall_cfg = AutoRecallConfig::from_cli(args);
    let mut cpu_profile = (args.profile_cpu && runner.supports_cpu_profile())
        .then(CpuProfileAccumulator::new);
    let mut gpu_profile = if args.profile_gpu && runner.supports_gpu_profile() {
        runner.init_gpu_profile()
    } else {
        None
    };

    let mut state = runner.init_state();
    let state_bytes_o1 = state.memory_bytes();
    let mut state_bytes_constant = true;
    let mut rng = StdRng::seed_from_u64(args.seed);
    let mut history_tokens: Vec<u32> = Vec::new();
    let mut prev_last_logits: Option<Vec<f32>> = None;
    let mut is_first_turn = true;
    let mut prev_ended_with_eos = false;
    let mut turns = Vec::new();
    let mut resets = 0usize;
    // Layer A: SymbolTable persists across `/reset` (clearable via `/clear-symbols`).
    let mut symbol_table = SymbolTable::new();
    // Layer B: Entropy-Gated TokenTrie refreshed from salience + L1 + code identifiers.
    let mut token_trie = TokenTrie::new(TrieBiasConfig {
        max_bias: args.trie_bias_max,
        ..TrieBiasConfig::default()
    });
    // Layer C: Stateful trigger gate (relative EMA entropy + function-word filter + per-turn fork cap).
    let mut recall_gate = RecallGate::new(recall_cfg.gate_config());

    let cmix_prune = runner.cmix_k_prune_config();
    writeln!(
        writer,
        "snn-cli chat | backend={} | mode={} | source={} | tokenizer={} (vocab={}) | state_o1_bytes={} | show_think={} | stop_on_eos={} | no_cli_assist={} | auto_salience={} | symbol_virtualize={} | trie_bias={} | auto_recall={} | cmix_k_prune={}({:.3}) | commands: /reset, /mem, /clear-symbols, /quit",
        runner.backend_label(),
        runner.mode_label(),
        source_label,
        tokenizer.kind_name(),
        tokenizer.vocab_size(),
        state_bytes_o1,
        args.show_think,
        stop_on_eos,
        args.no_cli_assist,
        auto_salience,
        symbol_virtualize,
        trie_bias_enabled,
        recall_cfg.enabled,
        cmix_prune.mode.as_str(),
        cmix_prune.sparsity,
    )?;
    writer.flush()?;

    let mut raw_buf = Vec::new();
    loop {
        if interactive {
            write!(writer, "User> ")?;
            writer.flush()?;
        }
        let Some(user_input) = read_line_lossy(reader, &mut raw_buf)? else {
            break;
        };
        if user_input.trim().is_empty() {
            continue;
        }

        let cmd = user_input.trim();
        if cmd == "/quit" || cmd == "/exit" {
            break;
        }
        if cmd == "/reset" {
            // Reset O(1) recurrent state (via GpuRwkvState::reset() on --gpu-fast) while preserving L1 SQLite memory & SymbolTable intact!
            runner.reset_state(&mut state);
            history_tokens.clear();
            prev_last_logits = None;
            is_first_turn = true;
            prev_ended_with_eos = false;
            token_trie.clear();
            recall_gate.reset_turn();
            resets += 1;
            writeln!(writer, "[state reset | state_o1_bytes={}]", state.memory_bytes())?;
            writer.flush()?;
            continue;
        }
        if cmd == "/clear-symbols" {
            symbol_table.clear();
            writeln!(writer, "[symbols cleared]")?;
            writer.flush()?;
            continue;
        }
        if cmd == "/symbols" {
            if symbol_table.is_empty() {
                writeln!(writer, "[symbols] EMPTY")?;
            } else {
                for (alias, raw) in symbol_table.entries() {
                    writeln!(writer, "[symbol] {alias} => {raw}")?;
                }
            }
            writer.flush()?;
            continue;
        }
        if let Some(rest) = cmd.strip_prefix("/mem_put")
            && (rest.is_empty() || rest.starts_with(char::is_whitespace))
        {
            let body = rest.trim();
            if let Some((k, v)) = body.split_once('|')
                && !k.trim().is_empty()
                && !v.trim().is_empty()
            {
                let entry = memory.l1_put_with_source(k.trim(), v.trim(), L1_SOURCE_USER)?;
                writeln!(
                    writer,
                    "[mem_put] SAVED (L1|{}) #{} {}: {}",
                    entry.source, entry.id, entry.key, entry.content
                )?;
            } else {
                writeln!(writer, "[mem_put] usage: /mem_put <key> | <content>")?;
            }
            writer.flush()?;
            continue;
        }
        if let Some(query) = parse_chat_mem_query(cmd) {
            let entries = if query.is_empty() {
                memory.l1_list()?
            } else {
                memory.mem_get(query, 5)?
            };
            if entries.is_empty() {
                writeln!(writer, "[mem] EMPTY")?;
            } else {
                for entry in entries {
                    writeln!(
                        writer,
                        "[{}|{}] {}: {}",
                        entry.tier.as_str(),
                        entry.source,
                        entry.key,
                        entry.content
                    )?;
                }
            }
            writer.flush()?;
            continue;
        }

        // Layer A: Virtualize user turn text (and any `<|obs|>` blocks) before tokenizing & prefilling.
        let effective_user_input = if symbol_virtualize {
            symbol_table.virtualize(&user_input)
        } else {
            user_input.clone()
        };

        // Stream ONLY new user turn tokens into persistent O(1) PackedRwkvState (zero history recomputation).
        let turn_prefix = if is_first_turn {
            format!("<|bos|><|user|>\n{effective_user_input}\n<|assistant|>\n")
        } else if prev_ended_with_eos {
            format!("<|user|>\n{effective_user_input}\n<|assistant|>\n")
        } else if special.eos.is_some() {
            format!("<|eos|><|user|>\n{effective_user_input}\n<|assistant|>\n")
        } else {
            format!("\n<|user|>\n{effective_user_input}\n<|assistant|>\n")
        };

        let mut prompt_tokens = tokenizer.try_encode(&turn_prefix)?;
        if prompt_tokens.is_empty() {
            let seed_tok = if tokenizer.is_bpe() { 0u32 } else { b'\n' as u32 };
            prompt_tokens.push(seed_tok);
        }

        let mut salience_tracker = SalienceTracker::with_default();
        let mut observed_tokens: Vec<u32> = Vec::with_capacity(prompt_tokens.len());
        for &tok in &prompt_tokens {
            if track_salience
                && let Some(prev) = prev_last_logits.as_deref()
            {
                salience_tracker.observe_logits(prev, tok as usize);
                observed_tokens.push(tok);
            }
            let (logits, _fire) = runner.forward_step_profiled(
                tok as usize,
                &mut state,
                cpu_profile.as_mut(),
                gpu_profile.as_mut(),
            );
            prev_last_logits = Some(logits);
            history_tokens.push(tok);
        }
        is_first_turn = false;

        let salience_spans = if track_salience {
            salience_tracker.extract_spans()
        } else {
            Vec::new()
        };
        let pinned_entries = if auto_salience && !salience_spans.is_empty() {
            memory.pin_salience_spans(&salience_spans, &observed_tokens, |ids| {
                tokenizer.decode(ids)
            })?
        } else {
            Vec::new()
        };
        if args.show_salience {
            write!(
                writer,
                "{}",
                format_salience_spans_report(
                    &salience_spans,
                    &observed_tokens,
                    &tokenizer,
                    &pinned_entries,
                )
            )?;
            writer.flush()?;
        }

        // Layer B: Populate TokenTrie from salience spans, L1 pinned entries, and code identifiers.
        if trie_bias_enabled {
            populate_token_trie(
                &mut token_trie,
                &salience_spans,
                &observed_tokens,
                memory,
                &effective_user_input,
                &tokenizer,
                symbol_virtualize.then_some(&mut symbol_table),
            )?;
        }

        recall_gate.reset_turn();
        let mut turn_kv_assist = KvAssistStats {
            no_cli_assist: args.no_cli_assist,
            auto_salience_enabled: auto_salience,
            symbol_virtualize_enabled: symbol_virtualize,
            virtualized_symbols: symbol_table.len(),
            trie_bias_enabled,
            trie_entries: token_trie.entry_count(),
            trie_bias_fires: 0,
            auto_recall_enabled: recall_cfg.enabled,
            recall_triggers: 0,
            recall_accepted: 0,
            recall_rejected: 0,
            recall_skipped_func_word: 0,
            recall_skipped_max_forks: 0,
            recall_clone_us_total: 0.0,
        };

        let gen_start = Instant::now();
        let mut generated_tokens = Vec::with_capacity(args.max_tokens);
        let mut stream_expander = StreamExpander::new();
        let mut stream_decoder = IncrementalStreamDecoder::new();
        let mut streamed_response = String::new();
        let mut stopped_on_eos = false;

        for _ in 0..args.max_tokens {
            // Layer C: Hesitation-triggered auto-recall via O(1) state fork + strict entropy gate.
            if recall_cfg.enabled
                && let Some(cur_logits_mut) = prev_last_logits.as_mut()
            {
                let recent_slice = if generated_tokens.len() >= 6 {
                    generated_tokens.as_slice()
                } else {
                    history_tokens.as_slice()
                };
                let mut recall_ctx = AutoRecallContext {
                    cfg: recall_cfg,
                    memory,
                    tokenizer: &tokenizer,
                    symbol_table: symbol_virtualize.then_some(&mut symbol_table),
                };
                let _ = try_auto_recall_packed(
                    &mut recall_ctx,
                    &mut state,
                    cur_logits_mut,
                    recent_slice,
                    &mut recall_gate,
                    &mut turn_kv_assist,
                    |tok, st| {
                        runner.forward_step_profiled(
                            tok,
                            st,
                            cpu_profile.as_mut(),
                            gpu_profile.as_mut(),
                        )
                    },
                )?;
                turn_kv_assist.virtualized_symbols = symbol_table.len();
            }

            let cur_logits = prev_last_logits
                .as_deref()
                .expect("logits must exist after prefill");
            let next_tok = {
                let sample_t0 = cpu_profile.is_some().then(Instant::now);
                let apply_trie = trie_bias_enabled && !token_trie.is_empty();
                let tok = if use_rep_penalty || apply_trie {
                    let mut working = cur_logits.to_vec();
                    if apply_trie {
                        let entropy_bits = logits_entropy_bits(&working);
                        let biased = token_trie.apply_logit_biases(
                            &mut working,
                            &history_tokens,
                            entropy_bits,
                        );
                        if biased > 0 {
                            turn_kv_assist.trie_bias_fires += 1;
                        }
                    }
                    if use_rep_penalty {
                        apply_repetition_penalty(&mut working, &history_tokens, args.rep_penalty);
                    }
                    sample_next_token(&working, args.temperature, args.top_k, &mut rng)
                } else {
                    sample_next_token(cur_logits, args.temperature, args.top_k, &mut rng)
                };
                if let (Some(t0), Some(prof)) = (sample_t0, cpu_profile.as_mut()) {
                    prof.add_other_us(t0.elapsed().as_secs_f64() * 1e6);
                }
                tok
            };

            let next_u32 = next_tok as u32;
            history_tokens.push(next_u32);
            recall_gate.tick_step();

            if stop_on_eos && special.eos == Some(next_u32) {
                // Feed `<|eos|>` into the recurrent state so the next turn starts cleanly after EOS.
                let (eos_logits, _fire) = runner.forward_step_profiled(
                    next_tok,
                    &mut state,
                    cpu_profile.as_mut(),
                    gpu_profile.as_mut(),
                );
                prev_last_logits = Some(eos_logits);
                stopped_on_eos = true;
                break;
            }

            generated_tokens.push(next_u32);
            if symbol_virtualize {
                stream_decoder.push_token(
                    &tokenizer,
                    &generated_tokens,
                    &mut stream_expander,
                    &symbol_table,
                    &mut streamed_response,
                );
            }
            let (logits, _fire) = runner.forward_step_profiled(
                next_tok,
                &mut state,
                cpu_profile.as_mut(),
                gpu_profile.as_mut(),
            );
            prev_last_logits = Some(logits);
        }
        prev_ended_with_eos = stopped_on_eos;

        // Keep repetition penalty buffer bounded to recent window.
        if history_tokens.len() > REP_PENALTY_WINDOW * 4 {
            let keep_from = history_tokens.len() - REP_PENALTY_WINDOW;
            history_tokens.drain(0..keep_from);
        }

        let gen_elapsed = gen_start.elapsed().as_secs_f64().max(1e-9);
        let tokens_per_sec = (generated_tokens.len() as f64) / gen_elapsed;
        let cur_state_bytes = state.memory_bytes();
        if cur_state_bytes != state_bytes_o1 {
            state_bytes_constant = false;
        }

        let raw_response = if symbol_virtualize {
            stream_decoder.finish(
                &tokenizer,
                &generated_tokens,
                &mut stream_expander,
                &symbol_table,
                &mut streamed_response,
            );
            streamed_response
        } else {
            tokenizer.decode(&generated_tokens)
        };
        let displayed_response = if args.show_think {
            raw_response.clone()
        } else {
            strip_think_blocks(&raw_response)
        };

        if args.show_kv_assist {
            write!(writer, "{}", format_kv_assist_summary(&turn_kv_assist))?;
        }
        writeln!(writer, "Assistant> {displayed_response}")?;
        writer.flush()?;

        turns.push(ChatTurnSummary {
            user_input: user_input.to_string(),
            prompt_tokens_fed: prompt_tokens.len(),
            generated_tokens,
            raw_response,
            displayed_response,
            stopped_on_eos,
            state_bytes: cur_state_bytes,
            tokens_per_sec,
            salience_spans,
            l1_pinned_count: pinned_entries.len(),
            kv_assist: turn_kv_assist,
        });
    }

    if let Some(ref prof) = cpu_profile
        && prof.tokens > 0
    {
        write!(
            writer,
            "{}",
            prof.format_table(&format!("{} | {}", runner.backend_label(), runner.mode_label()))
        )?;
        writer.flush()?;
    }
    if let Some(ref gprof) = gpu_profile
        && gprof.steps() > 0
    {
        write!(
            writer,
            "{}",
            gprof.format_table(&runner.backend_label(), runner.mode_label())
        )?;
        writer.flush()?;
    }
    if let Some(json_path) = args.profile_json.as_deref() {
        let last_tok_s = turns.last().map(|t| t.tokens_per_sec);
        let report = ProfileJsonReport {
            command: "chat".to_string(),
            backend: runner.backend_label(),
            mode: runner.mode_label().to_string(),
            no_cli_assist: args.no_cli_assist,
            cli_assist: EffectiveCliAssistFlags::from_cli(args),
            cmix_k_prune_mode: cmix_prune.mode.as_str().to_string(),
            cmix_k_sparsity: cmix_prune.sparsity,
            lm_head_int8: args.lm_head_int8,
            prefill_ms: None,
            decode_ms: None,
            tokens_per_sec: last_tok_s,
            latency_p50_ms: None,
            latency_p95_ms: None,
            avg_fire_rate: None,
            avg_w_zero: Some(runner.avg_w_zero()),
            eff_ops: None,
            eval_tokens: None,
            eval_loss: None,
            eval_ppl: None,
            state_bytes_o1: Some(state_bytes_o1),
            gpu_profile_steps: gpu_profile.as_ref().map(GpuProfileAccumulator::steps),
            gpu_step_profile: gpu_profile.as_ref().map(GpuProfileAccumulator::mean_profile),
            kv_assist: turns.last().map(|t| t.kv_assist.clone()),
        };
        write_profile_json(json_path, &report)?;
    }

    let l1_entries = memory.l1_list()?;

    Ok(ChatSummary {
        turns,
        resets,
        state_bytes_o1,
        state_bytes_constant,
        l1_entries,
        cpu_profile,
        gpu_profile,
    })
}

/// Parses `/mem`, `/mem <query>`, `/mem_get`, or `/mem_get <query>` commands in `--chat`.
fn parse_chat_mem_query(cmd: &str) -> Option<&str> {
    if let Some(rest) = cmd.strip_prefix("/mem_get")
        && (rest.is_empty() || rest.starts_with(char::is_whitespace))
    {
        return Some(rest.trim());
    }
    if let Some(rest) = cmd.strip_prefix("/mem")
        && (rest.is_empty() || rest.starts_with(char::is_whitespace))
    {
        return Some(rest.trim());
    }
    None
}

/// Executes Phase 4 long-context O(1) recurrent state benchmark (`--bench-context`,
/// supporting both CPU `PackedSpikingRwkv` and `--packed-gpu` `GpuPackedSpikingRwkv`).
pub fn run_bench_context(args: &CliArgs) -> Result<ContextBenchSummary> {
    let checkpoints = parse_bench_checkpoints(&args.bench_checkpoints, args.context_len)?;

    let (cpu_packed, source_label) = if let Some(snnp_path) = args.load_packed.as_deref() {
        let packed = PackedSpikingRwkv::load_packed(snnp_path).with_context(|| {
            format!("failed to load packed checkpoint '{}'", snnp_path.display())
        })?;
        (packed, format!("load_packed({})", snnp_path.display()))
    } else if args.ckpt_dir.join(WEIGHTS_FILENAME).exists()
        && args.ckpt_dir.join(CONFIG_FILENAME).exists()
    {
        let (device, _) = select_inference_device();
        device.seed(args.seed);
        let (model, _cfg) = load_checkpoint(&args.ckpt_dir, &device)?;
        (
            model.into_packed_inference(),
            format!("ckpt_dir({})", args.ckpt_dir.display()),
        )
    } else {
        let (device, _) = select_inference_device();
        device.seed(args.seed);
        let tokenizer = TextTokenizer::from_optional_file(args.tokenizer.as_deref())?;
        let model_cfg = args.build_model_config(tokenizer.vocab_size(), PrecisionMode::Fp32)?;
        let model = model_cfg.init(&device);
        (model.into_packed_inference(), "fresh_init".to_string())
    };

    let runner = PackedRunner::from_cpu(cpu_packed, args)?;
    let cfg = runner.config().clone();
    let report = runner.memory_report();
    let mut state = runner.init_state();
    let initial_state_bytes = state.memory_bytes();
    let vocab_size = cfg.vocab_size.max(1);
    let mut cpu_profile = (args.profile_cpu && runner.supports_cpu_profile())
        .then(CpuProfileAccumulator::new);
    let mut gpu_profile = if args.profile_gpu && runner.supports_gpu_profile() {
        runner.init_gpu_profile()
    } else {
        None
    };

    let cmix_prune = runner.cmix_k_prune_config();
    println!(
        "snn-cli bench-context | backend={} | mode={} | source={} | d_model={} n_layers={} ffn_mult={} vocab={} | dense_rwkv={} no_spike_ternary={} bitlinear(v={}, o={}) bitlinear_all={} | dynamic_decay={} (rank={}) tie_embeddings={} anchored_decay={} | context_len={} | no_cli_assist={} | cmix_k_prune={}({:.3})",
        runner.backend_label(),
        runner.mode_label(),
        source_label,
        cfg.d_model,
        cfg.n_layers,
        cfg.ffn_mult,
        cfg.vocab_size,
        cfg.use_dense_baseline,
        cfg.no_spike_ternary,
        cfg.use_bitlinear_v_proj,
        cfg.use_bitlinear_o_proj,
        cfg.use_bitlinear_all,
        cfg.use_dynamic_decay,
        cfg.decay_lora_rank,
        cfg.tie_embeddings,
        cfg.anchored_decay,
        args.context_len,
        args.no_cli_assist,
        cmix_prune.mode.as_str(),
        cmix_prune.sparsity,
    );
    print_packed_memory_report("packed_memory_report", &report);
    println!(
        "{:>10} | {:>14} | {:>12} | {:>14} | {:>27}",
        "tokens", "window_tok_s", "ms_per_tok", "state_bytes", "transformer_kv_cache_est_mb"
    );
    println!("{}", "-".repeat(88));

    let mut results = Vec::with_capacity(checkpoints.len());
    let mut state_bytes_constant = true;
    let mut prev_cp = 0usize;

    for &cp in &checkpoints {
        let window_tokens = cp - prev_cp;
        let window_start = Instant::now();
        for step_idx in prev_cp..cp {
            let tok = step_idx.wrapping_mul(31).wrapping_add(17) % vocab_size;
            let (_logits, _fire) = runner.forward_step_profiled(
                tok,
                &mut state,
                cpu_profile.as_mut(),
                gpu_profile.as_mut(),
            );
        }
        let elapsed_secs = window_start.elapsed().as_secs_f64().max(1e-9);
        let window_tok_s = (window_tokens as f64) / elapsed_secs;
        let ms_per_tok = (elapsed_secs * 1000.0) / (window_tokens.max(1) as f64);
        let cur_state_bytes = state.memory_bytes();
        if cur_state_bytes != initial_state_bytes {
            state_bytes_constant = false;
        }
        let kv_bytes = cfg.transformer_kv_cache_bytes(cp);
        let transformer_kv_cache_est_mb = (kv_bytes as f64) / (1024.0 * 1024.0);

        println!(
            "{:>10} | {:>14.1} | {:>12.4} | {:>14} | {:>27.3}",
            cp, window_tok_s, ms_per_tok, cur_state_bytes, transformer_kv_cache_est_mb,
        );

        results.push(ContextBenchPoint {
            tokens: cp,
            window_tok_s,
            ms_per_tok,
            state_bytes: cur_state_bytes,
            transformer_kv_cache_est_mb,
        });
        prev_cp = cp;
    }

    println!(
        "bench_context_summary | state_o1_bytes={} | constant_o1={}",
        initial_state_bytes, state_bytes_constant
    );
    if let Some(ref prof) = cpu_profile
        && prof.tokens > 0
    {
        print!(
            "{}",
            prof.format_table(&format!("{} | {}", runner.backend_label(), runner.mode_label()))
        );
    }
    if let Some(ref gprof) = gpu_profile
        && gprof.steps() > 0
    {
        print!(
            "{}",
            gprof.format_table(&runner.backend_label(), runner.mode_label())
        );
    }
    if let Some(json_path) = args.profile_json.as_deref() {
        let last_tok_s = results.last().map(|p| p.window_tok_s);
        let report = ProfileJsonReport {
            command: "bench-context".to_string(),
            backend: runner.backend_label(),
            mode: runner.mode_label().to_string(),
            no_cli_assist: args.no_cli_assist,
            cli_assist: EffectiveCliAssistFlags::from_cli(args),
            cmix_k_prune_mode: cmix_prune.mode.as_str().to_string(),
            cmix_k_sparsity: cmix_prune.sparsity,
            lm_head_int8: args.lm_head_int8,
            prefill_ms: None,
            decode_ms: None,
            tokens_per_sec: last_tok_s,
            latency_p50_ms: None,
            latency_p95_ms: None,
            avg_fire_rate: None,
            avg_w_zero: Some(runner.avg_w_zero()),
            eff_ops: None,
            eval_tokens: Some(args.context_len),
            eval_loss: None,
            eval_ppl: None,
            state_bytes_o1: Some(initial_state_bytes),
            gpu_profile_steps: gpu_profile.as_ref().map(GpuProfileAccumulator::steps),
            gpu_step_profile: gpu_profile.as_ref().map(GpuProfileAccumulator::mean_profile),
            kv_assist: None,
        };
        write_profile_json(json_path, &report)?;
    }

    Ok(ContextBenchSummary {
        context_len: args.context_len,
        state_bytes_o1: initial_state_bytes,
        state_bytes_constant,
        checkpoints: results,
        memory_report: report,
        gpu_profile,
    })
}

/// Evaluates deterministic fixed-window teacher-forced perplexity (`--eval-ppl`) over the
/// validation split of `--data-bin` or `--data` via [`PackedRunner`] (supporting `--packed`,
/// `--cpu-fast`, `--packed-gpu`, `--gpu-fast`, `--lm-head-int8`, `--cmix-k-prune-mode`,
/// `--cmix-k-sparsity`, `--profile-cpu`, `--profile-gpu`, and `--profile-json`).
pub fn run_eval_ppl(args: &CliArgs) -> Result<EvalPplSummary> {
    if args.eval_ppl_tokens < 2 {
        bail!(
            "--eval-ppl-tokens must be >= 2, got {}",
            args.eval_ppl_tokens
        );
    }
    let data_path = args
        .data_bin
        .as_deref()
        .or(args.data.as_deref())
        .context("--eval-ppl requires --data-bin <path.bin> or --data <path>")?;

    let (cpu_packed, tokenizer, source_label) = if let Some(snnp_path) = args.load_packed.as_deref()
    {
        let packed = PackedSpikingRwkv::load_packed(snnp_path).with_context(|| {
            format!("failed to load packed checkpoint '{}'", snnp_path.display())
        })?;
        let tok = resolve_packed_tokenizer(
            args.tokenizer.as_deref(),
            &args.ckpt_dir,
            Some(snnp_path),
            packed.config(),
        )?;
        (packed, tok, format!("load_packed({})", snnp_path.display()))
    } else {
        let (device, _) = select_inference_device();
        device.seed(args.seed);
        let (model, ckpt_cfg) = load_checkpoint(&args.ckpt_dir, &device)?;
        let tok = resolve_generation_tokenizer(args.tokenizer.as_deref(), &ckpt_cfg)?;
        (
            model.into_packed_inference(),
            tok,
            format!("ckpt_dir({})", args.ckpt_dir.display()),
        )
    };

    let dataset = if args.data_bin.is_some() || is_bin_dataset_file(data_path) {
        let (ds, _vocab) = TokenDataset::from_bin_file(data_path, args.val_ratio as f32)?;
        ds
    } else {
        TokenDataset::from_file(data_path, &tokenizer, args.val_ratio)?
    };

    let slice = if dataset.val_tokens().len() >= 2 {
        dataset.val_tokens()
    } else {
        dataset.train_tokens()
    };
    let n_tokens = slice.len().min(args.eval_ppl_tokens);
    if n_tokens < 2 {
        bail!("--eval-ppl dataset split has fewer than 2 tokens");
    }

    let runner = PackedRunner::from_cpu(cpu_packed, args)?;
    let cmix_prune = runner.cmix_k_prune_config();
    let vocab_size = runner.config().vocab_size;
    let avg_w_zero = runner.avg_w_zero();
    let mut state = runner.init_state();
    let state_bytes_o1 = state.memory_bytes();
    let mut cpu_profile = (args.profile_cpu && runner.supports_cpu_profile())
        .then(CpuProfileAccumulator::new);
    let mut gpu_profile = if args.profile_gpu && runner.supports_gpu_profile() {
        runner.init_gpu_profile()
    } else {
        None
    };

    let eval_steps = n_tokens - 1;
    let mut latencies_ms = Vec::with_capacity(eval_steps);
    let mut total_nll = 0.0f64;
    let mut total_fire = 0.0f64;
    let t_start = Instant::now();

    for idx in 0..eval_steps {
        let tok_in = slice.get_u32(idx) as usize;
        let tok_target = slice.get_u32(idx + 1) as usize;
        if tok_in >= vocab_size || tok_target >= vocab_size {
            bail!(
                "token id out of model vocab range ({vocab_size}) during --eval-ppl at pos {idx}: in={tok_in}, target={tok_target}"
            );
        }
        let step_t0 = Instant::now();
        let (logits, fire) = runner.forward_step_profiled(
            tok_in,
            &mut state,
            cpu_profile.as_mut(),
            gpu_profile.as_mut(),
        );
        latencies_ms.push(step_t0.elapsed().as_secs_f64() * 1000.0);

        let max_l = logits
            .iter()
            .copied()
            .fold(f32::NEG_INFINITY, f32::max) as f64;
        let sum_exp: f64 = logits.iter().map(|&x| ((x as f64) - max_l).exp()).sum();
        let log_z = max_l + sum_exp.ln();
        let nll = -((logits[tok_target] as f64) - log_z);
        total_nll += nll;
        total_fire += fire as f64;
    }

    let elapsed_secs = t_start.elapsed().as_secs_f64().max(1e-9);
    let val_loss = total_nll / (eval_steps as f64);
    let ppl = val_loss.exp();
    let avg_fire_rate = (total_fire / (eval_steps as f64)) as f32;
    let eff_ops = effective_synapse_rate(avg_fire_rate, avg_w_zero);
    let tokens_per_sec = (eval_steps as f64) / elapsed_secs;
    let latency_p50_ms = compute_percentile_ms(&latencies_ms, 0.50);
    let latency_p95_ms = compute_percentile_ms(&latencies_ms, 0.95);

    println!(
        "snn-cli eval-ppl | backend={} | mode={} | source={} | tokens={} | val_loss={:.6} | ppl={:.4} | fire {:.2}% | w_zero {:.2}% | eff_ops {:.2}% | {:.1} tok/s | p50_ms={:.3} | p95_ms={:.3} | no_cli_assist={} | cmix_k_prune={}({:.3})",
        runner.backend_label(),
        runner.mode_label(),
        source_label,
        eval_steps,
        val_loss,
        ppl,
        avg_fire_rate * 100.0,
        avg_w_zero * 100.0,
        eff_ops * 100.0,
        tokens_per_sec,
        latency_p50_ms,
        latency_p95_ms,
        args.no_cli_assist,
        cmix_prune.mode.as_str(),
        cmix_prune.sparsity,
    );
    if let Some(ref prof) = cpu_profile
        && prof.tokens > 0
    {
        print!(
            "{}",
            prof.format_table(&format!("{} | {}", runner.backend_label(), runner.mode_label()))
        );
    }
    if let Some(ref gprof) = gpu_profile
        && gprof.steps() > 0
    {
        print!(
            "{}",
            gprof.format_table(&runner.backend_label(), runner.mode_label())
        );
    }
    if let Some(json_path) = args.profile_json.as_deref() {
        let report = ProfileJsonReport {
            command: "eval-ppl".to_string(),
            backend: runner.backend_label(),
            mode: runner.mode_label().to_string(),
            no_cli_assist: args.no_cli_assist,
            cli_assist: EffectiveCliAssistFlags::from_cli(args),
            cmix_k_prune_mode: cmix_prune.mode.as_str().to_string(),
            cmix_k_sparsity: cmix_prune.sparsity,
            lm_head_int8: args.lm_head_int8,
            prefill_ms: None,
            decode_ms: Some(elapsed_secs * 1000.0),
            tokens_per_sec: Some(tokens_per_sec),
            latency_p50_ms: Some(latency_p50_ms),
            latency_p95_ms: Some(latency_p95_ms),
            avg_fire_rate: Some(avg_fire_rate),
            avg_w_zero: Some(avg_w_zero),
            eff_ops: Some(eff_ops),
            eval_tokens: Some(eval_steps),
            eval_loss: Some(val_loss),
            eval_ppl: Some(ppl),
            state_bytes_o1: Some(state_bytes_o1),
            gpu_profile_steps: gpu_profile.as_ref().map(GpuProfileAccumulator::steps),
            gpu_step_profile: gpu_profile.as_ref().map(GpuProfileAccumulator::mean_profile),
            kv_assist: None,
        };
        write_profile_json(json_path, &report)?;
    }

    Ok(EvalPplSummary {
        eval_tokens: eval_steps,
        val_loss,
        ppl,
        avg_fire_rate,
        avg_w_zero,
        eff_ops,
        tokens_per_sec,
        latency_p50_ms,
        latency_p95_ms,
        cmix_k_prune: cmix_prune,
        cpu_profile,
        gpu_profile,
    })
}

/// Executes Phase 4 3M–7B scale memory budget table and live BitPlane `AND + POPCNT`
/// GEMV benchmark suite (`--bench-scale`).
pub fn run_bench_scale(args: &CliArgs) -> Result<ScaleBenchSummary> {
    if args.bench_iters == 0 {
        bail!("--bench-iters must be >= 1");
    }
    let ctx_len = args.context_len.max(1);
    let backend = active_backend_name();

    // Representative scaling configs (full-block BitNet b1.58 with high-precision embed/lm_head).
    let presets: [(&str, usize, usize, usize); 6] = [
        ("3M", 256, 256, 4),
        ("34M", 256, 512, 10),
        ("50M", 256, 768, 7),
        ("1B", 32_000, 2048, 24),
        ("3B", 32_000, 2560, 32),
        ("7B", 32_000, 4096, 32),
    ];

    println!(
        "snn-cli bench-scale | backend={} | iters={} | kv_context_len={} | bitlinear_all=true",
        backend, args.bench_iters, ctx_len
    );
    println!();
    println!("=== Memory Budget Scaling (2-bit Packed BitNet + O(1) State vs {ctx_len}-tok FP16 KV-Cache) ===");
    println!(
        "{:<8} | {:>6} | {:>3} | {:>11} | {:>9} | {:>14} | {:>6} | {:>12} | {:>11} | {:>10}",
        "scale",
        "d_mod",
        "L",
        "params",
        "fp32_gb",
        "packed_2bit_gb",
        "ratio",
        "o1_state_mb",
        "kv_fp16_gb",
        "kv_savings"
    );
    println!("{}", "-".repeat(118));

    let mut memory_rows = Vec::with_capacity(presets.len());
    const GB: f64 = 1024.0 * 1024.0 * 1024.0;
    const MB: f64 = 1024.0 * 1024.0;

    for (label, vocab_size, d_model, n_layers) in presets {
        let cfg = SpikingRwkvConfig::new(vocab_size, d_model, n_layers)
            .with_ffn_mult(4)
            .with_bitlinear_all(true);
        let est = cfg.estimate_memory_budget(ctx_len);

        let params_m = (est.total_params as f64) / 1e6;
        let fp32_gb = (est.fp32_weight_bytes as f64) / GB;
        let packed_gb = (est.total_packed_bytes as f64) / GB;
        let state_mb = (est.state_bytes_o1 as f64) / MB;
        let kv_gb = (est.transformer_kv_cache_fp16_bytes as f64) / GB;

        println!(
            "{:<8} | {:>6} | {:>3} | {:>9.2} M | {:>9.3} | {:>14.3} | {:>5.2}x | {:>12.3} | {:>11.3} | {:>9.1}x",
            label,
            d_model,
            n_layers,
            params_m,
            fp32_gb,
            packed_gb,
            est.compression_ratio,
            state_mb,
            kv_gb,
            est.kv_cache_savings_ratio_fp16,
        );
        memory_rows.push((label.to_string(), est));
    }

    println!();
    println!(
        "=== Live BitPlane-SNN AND + POPCNT GEMV Benchmark (backend={}, iters={}) ===",
        backend, args.bench_iters
    );
    println!(
        "{:<24} | {:<7} | {:>10} | {:>10} | {:>8} | {:>8} | {:>11} | {:>14}",
        "shape", "backend", "packed_mb", "fp32_mb", "r_spike", "w_zero", "latency_us", "effective_gops"
    );
    println!("{}", "-".repeat(113));

    let gemv_results = benchmark_scale_gemv_suite(args.bench_iters);
    for r in &gemv_results {
        let packed_mb = (r.packed_bytes as f64) / MB;
        let fp32_mb = (r.fp32_bytes as f64) / MB;
        let r_spike_pct = (1.0 - r.sparsity_spike) * 100.0;
        let w_zero_pct = r.weight_zero_ratio * 100.0;
        println!(
            "{:<24} | {:<7} | {:>10.3} | {:>10.3} | {:>7.2}% | {:>7.2}% | {:>11.2} | {:>14.2}",
            r.label,
            r.backend,
            packed_mb,
            fp32_mb,
            r_spike_pct,
            w_zero_pct,
            r.avg_latency_us,
            r.effective_gops,
        );
    }

    println!();
    println!(
        "=== Live BitPlane-INT8 Ternary GEMV Benchmark (backend={}, iters={}) ===",
        backend, args.bench_iters
    );
    println!(
        "{:<24} | {:<7} | {:>10} | {:>10} | {:>8} | {:>11} | {:>14}",
        "shape", "backend", "packed_mb", "fp32_mb", "w_zero", "latency_us", "effective_gops"
    );
    println!("{}", "-".repeat(102));

    let int8_gemv_results = benchmark_int8_gemv_suite(args.bench_iters);
    for r in &int8_gemv_results {
        let packed_mb = (r.packed_bytes as f64) / MB;
        let fp32_mb = (r.fp32_bytes as f64) / MB;
        let w_zero_pct = r.weight_zero_ratio * 100.0;
        println!(
            "{:<24} | {:<7} | {:>10.3} | {:>10.3} | {:>7.2}% | {:>11.2} | {:>14.2}",
            r.label,
            r.backend,
            packed_mb,
            fp32_mb,
            w_zero_pct,
            r.avg_latency_us,
            r.effective_gops,
        );
    }

    Ok(ScaleBenchSummary {
        context_len: ctx_len,
        memory_rows,
        gemv_results,
        int8_gemv_results,
    })
}

/// Diagnoses per-layer `time_decay_raw` half-life distributions from `--load-packed`
/// or `--ckpt-dir`, prints a crisp ASCII table + overall long-decay survival rate, and
/// optionally writes a JSON report to `--diagnose-json`.
pub fn run_diagnose_decay(args: &CliArgs) -> Result<DecayDiagnosticsReport> {
    let (report, anchored_decay, source_label) = if let Some(snnp_path) = args.load_packed.as_deref()
    {
        let packed = PackedSpikingRwkv::load_packed(snnp_path).with_context(|| {
            format!("failed to load packed checkpoint '{}'", snnp_path.display())
        })?;
        (
            packed.decay_diagnostics(),
            packed.config().anchored_decay,
            format!("load_packed({})", snnp_path.display()),
        )
    } else {
        let (device, _backend_name) = select_inference_device();
        let (model, ckpt_cfg) = load_checkpoint(&args.ckpt_dir, &device)?;
        (
            model.decay_diagnostics(),
            ckpt_cfg.model.anchored_decay,
            format!("ckpt_dir({})", args.ckpt_dir.display()),
        )
    };

    println!(
        "snn-cli diagnose-decay | source={} | n_layers={} d_model={} total_channels={} | dynamic_decay={} anchored_decay={}",
        source_label,
        report.n_layers,
        report.d_model,
        report.total_channels,
        report.use_dynamic_decay,
        anchored_decay,
    );
    println!(
        "{:>5} | {:>8} | {:>8} | {:>8} | {:>8} | {:>8} | {:>8} | {:>8} | {:>5} {:>5} {:>5} {:>6} {:>5}",
        "layer",
        "min_dec",
        "max_dec",
        "mean_dec",
        "med_hl",
        "max_hl",
        ">=0.95",
        ">=0.99",
        HALF_LIFE_BUCKET_LABELS[0],
        HALF_LIFE_BUCKET_LABELS[1],
        HALF_LIFE_BUCKET_LABELS[2],
        HALF_LIFE_BUCKET_LABELS[3],
        HALF_LIFE_BUCKET_LABELS[4],
    );
    println!("{}", "-".repeat(114));

    for l in &report.layers {
        println!(
            "{:>5} | {:>8.5} | {:>8.5} | {:>8.5} | {:>8.2} | {:>8.2} | {:>7.2}% | {:>7.2}% | {:>5} {:>5} {:>5} {:>6} {:>5}",
            l.layer,
            l.min_decay,
            l.max_decay,
            l.mean_decay,
            l.median_half_life,
            l.max_half_life,
            l.long_range_ratio_95 * 100.0,
            l.long_range_ratio_99 * 100.0,
            l.half_life_histogram[0],
            l.half_life_histogram[1],
            l.half_life_histogram[2],
            l.half_life_histogram[3],
            l.half_life_histogram[4],
        );
    }

    println!("{}", "-".repeat(114));
    println!(
        "overall | mean_dec={:.5} | med_hl={:.2} | max_hl={:.2} | long_decay_survival(>=0.95)={:.2}% | ultra_long(>=0.99)={:.2}% | hist=[<2:{}, 2-8:{}, 8-32:{}, 32-128:{}, >=128:{}]",
        report.overall_mean_decay,
        report.overall_median_half_life,
        report.overall_max_half_life,
        report.overall_long_range_ratio_95 * 100.0,
        report.overall_long_range_ratio_99 * 100.0,
        report.overall_half_life_histogram[0],
        report.overall_half_life_histogram[1],
        report.overall_half_life_histogram[2],
        report.overall_half_life_histogram[3],
        report.overall_half_life_histogram[4],
    );

    if let Some(json_path) = args.diagnose_json.as_deref() {
        if let Some(parent) = json_path.parent()
            && !parent.as_os_str().is_empty()
        {
            fs::create_dir_all(parent).with_context(|| {
                format!(
                    "failed to create diagnose JSON parent directory '{}'",
                    parent.display()
                )
            })?;
        }
        let mut tmp_os = json_path.as_os_str().to_os_string();
        tmp_os.push(".tmp");
        let tmp_path = PathBuf::from(tmp_os);
        let json = serde_json::to_string_pretty(&report)
            .context("failed to serialize DecayDiagnosticsReport to JSON")?;
        fs::write(&tmp_path, json).with_context(|| {
            format!(
                "failed to write temporary diagnose JSON '{}'",
                tmp_path.display()
            )
        })?;
        fs::rename(&tmp_path, json_path).with_context(|| {
            format!(
                "failed to atomically rename '{}' to '{}'",
                tmp_path.display(),
                json_path.display()
            )
        })?;
        println!("wrote decay diagnostics JSON -> {}", json_path.display());
    }

    Ok(report)
}

/// Runs Task 7 Stage B GRPO (RLVR) post-training with Group-Relative Advantages,
/// PPO/GRPO clipped surrogate policy loss, KL regularization against a frozen reference
/// checkpoint, strict `<|obs|> ... </|obs|>` + prompt loss masking, and firing-rate
/// collapse/saturation guardrails (Section 5.5).
pub fn run_grpo(args: &CliArgs) -> Result<GrpoSummary> {
    let grpo_path = args
        .grpo_data
        .as_deref()
        .or(args.data.as_deref())
        .context("--grpo requires --grpo-data <path.jsonl>")?;
    if args.steps == 0 {
        bail!("--steps must be > 0");
    }
    if args.grpo_group_size == 0 {
        bail!("--grpo-group-size must be >= 1");
    }
    if !args.grpo_kl_beta.is_finite() || args.grpo_kl_beta < 0.0 {
        bail!(
            "--grpo-kl-beta must be finite and >= 0.0, got {}",
            args.grpo_kl_beta
        );
    }
    if !args.grpo_clip_eps.is_finite() || args.grpo_clip_eps <= 0.0 {
        bail!(
            "--grpo-clip-eps must be finite and > 0.0, got {}",
            args.grpo_clip_eps
        );
    }
    if !(0.0..=1.0).contains(&args.grpo_fire_min)
        || !(0.0..=1.0).contains(&args.grpo_fire_max)
        || args.grpo_fire_min > args.grpo_fire_max
    {
        bail!(
            "invalid firing guardrail range: --grpo-fire-min={} --grpo-fire-max={}",
            args.grpo_fire_min,
            args.grpo_fire_max
        );
    }

    let precision_override = resolve_precision_override(args)?;
    let ref_dir = args.finetune.as_deref().unwrap_or(args.ckpt_dir.as_path());
    let (eval_device, backend_name) = select_inference_device();
    eval_device.seed(args.seed);

    let ref_cfg = load_checkpoint_config(ref_dir).with_context(|| {
        format!(
            "--grpo requires a pretrained/SFT reference checkpoint in '{}' (pass --finetune <dir> or --ckpt-dir <dir>)",
            ref_dir.display()
        )
    })?;
    let tokenizer = resolve_generation_tokenizer(args.tokenizer.as_deref(), &ref_cfg)?;
    let mut model_cfg = ref_cfg.model.clone();
    if let Some(gc) = args.resolve_grad_checkpoint_override()? {
        model_cfg.grad_checkpoint = gc;
    }
    if let Some(mode) = precision_override {
        model_cfg.mixed_precision_bf16 = mode.is_bf16();
    }
    model_cfg.validate();

    let train_device = if model_cfg.grad_checkpoint {
        eval_device.clone().autodiff().gradient_checkpointing()
    } else {
        eval_device.clone().autodiff()
    };
    train_device.seed(args.seed);

    let (mut ref_model, _) = load_checkpoint(ref_dir, &eval_device)?;
    ref_model.set_precision(PrecisionMode::Fp32);
    let mut model = model_cfg.init(&train_device);
    load_weights_into_model(ref_dir, &mut model)?;
    if args.resolved_anchored_decay() && !model_cfg.anchored_decay {
        model = model.convert_to_anchored_decay();
        model_cfg = model.config().clone();
        println!(
            "[anchored-decay] migrated legacy time_decay_raw -> base_w_c + delta (zero output discontinuity)"
        );
    }

    let grpo_seq_len = args.resolved_seq_len();

    let amp_policy = model.amp_policy(&train_device);
    log_amp_policy_warning(amp_policy, backend_name);

    let dataset = GrpoDataset::from_jsonl_file(grpo_path, &tokenizer)?;
    let ckpt_cfg = CheckpointConfig {
        model: model_cfg.clone(),
        tokenizer: tokenizer.metadata(),
    };

    let mut optim_cfg = AdamWConfig::new().with_weight_decay(args.weight_decay);
    if args.grad_clip > 0.0 {
        optim_cfg = optim_cfg.with_grad_clipping(Some(GradientClippingConfig::Norm(args.grad_clip)));
    }
    let mut optim = optim_cfg.init();

    fs::create_dir_all(&args.ckpt_dir).with_context(|| {
        format!(
            "failed to create GRPO checkpoint directory '{}'",
            args.ckpt_dir.display()
        )
    })?;

    println!(
        "snn-cli grpo | backend={} | precision={} | ref={} | out_ckpt={} | groups={} | group_size={} kl_beta={} clip_eps={} | fire_guard=[{:.2}%, {:.2}%]",
        backend_name,
        amp_policy.label(),
        ref_dir.display(),
        args.ckpt_dir.display(),
        dataset.len(),
        args.grpo_group_size,
        args.grpo_kl_beta,
        args.grpo_clip_eps,
        args.grpo_fire_min * 100.0,
        args.grpo_fire_max * 100.0,
    );

    let ad_strategy = train_device.gradient_checkpointing_strategy();
    let lift_2d = |t: Tensor<2>| -> Tensor<2> {
        let t = t.autodiff();
        match ad_strategy {
            Some(s) => t.with_gradient_checkpointing_strategy(s),
            None => t,
        }
    };

    let mut rng = StdRng::seed_from_u64(args.seed);
    let mut final_loss = 0.0f32;
    let mut final_mean_reward = 0.0f32;
    let mut final_mean_kl = 0.0f32;
    let mut final_fire_rate = 0.0f32;
    let mut fire_guardrail_warnings = 0usize;
    let train_start = Instant::now();

    for step in 1..=args.steps {
        let group_idx = rng.random_range(0..dataset.len());
        let record = &dataset.records()[group_idx];

        // Build candidate rollouts: use pre-scored/pre-generated responses when provided,
        // otherwise sample `grpo_group_size` online rollouts from current policy.
        let candidates = if !record.responses.is_empty() {
            let take_n = record.responses.len().min(args.grpo_group_size);
            let mut cands = Vec::with_capacity(take_n);
            for resp in &record.responses[..take_n] {
                let reward = resp.reward.unwrap_or_else(|| {
                    score_verifiable_response(
                        &resp.text,
                        record.expected_answer.as_deref(),
                        record.rust_test.as_deref(),
                    )
                });
                cands.push(tokenize_grpo_candidate(
                    &record.user,
                    &resp.text,
                    reward,
                    &tokenizer,
                )?);
            }
            cands
        } else {
            let packed = model.valid().into_packed_inference();
            let prompt_prefix = format!("<|bos|><|user|>\n{}\n<|assistant|>\n", record.user);
            let prompt_ids = tokenizer.try_encode(&prompt_prefix)?;
            let eos_id = tokenizer.special_tokens().eos;
            let gen_limit = args
                .max_tokens
                .min(grpo_seq_len.saturating_sub(prompt_ids.len()).max(1));
            let mut cands = Vec::with_capacity(args.grpo_group_size);
            for k in 0..args.grpo_group_size {
                let mut state = packed.init_packed_state();
                let mut last_logits = Vec::new();
                for &tok in &prompt_ids {
                    let (logits, _) = packed.forward_step_packed(tok as usize, &mut state);
                    last_logits = logits;
                }
                let mut roll_rng =
                    StdRng::seed_from_u64(args.seed.wrapping_add((step * 997 + k) as u64));
                let mut gen_ids = Vec::with_capacity(gen_limit);
                let mut history = prompt_ids.clone();
                for _ in 0..gen_limit {
                    let mut logits = last_logits.clone();
                    apply_repetition_penalty(&mut logits, &history, args.rep_penalty.max(1.0));
                    let next = sample_next_token(
                        &logits,
                        args.temperature.max(0.7),
                        args.top_k.max(40),
                        &mut roll_rng,
                    ) as u32;
                    if eos_id == Some(next) {
                        break;
                    }
                    gen_ids.push(next);
                    history.push(next);
                    let (next_logits, _) = packed.forward_step_packed(next as usize, &mut state);
                    last_logits = next_logits;
                }
                let resp_text = tokenizer.decode(&gen_ids);
                let reward = score_verifiable_response(
                    &resp_text,
                    record.expected_answer.as_deref(),
                    record.rust_test.as_deref(),
                );
                cands.push(tokenize_grpo_candidate(
                    &record.user,
                    &resp_text,
                    reward,
                    &tokenizer,
                )?);
            }
            cands
        };

        let mean_reward =
            candidates.iter().map(|c| c.reward).sum::<f32>() / (candidates.len().max(1) as f32);
        let (inputs_eval, targets_eval, _mask_eval, _adv_eval) =
            dataset.collate_group(&candidates, grpo_seq_len, &eval_device)?;

        // Compute frozen reference log-probs and detached old-policy log-probs on eval_device.
        let ref_logits = ref_model.forward(inputs_eval.clone()).logits;
        let ref_log_probs = lift_2d(gathered_token_log_probs(ref_logits, targets_eval.clone()));

        let old_logits = model.valid().forward(inputs_eval.clone()).logits;
        let old_log_probs = lift_2d(gathered_token_log_probs(old_logits, targets_eval.clone()));

        let (inputs_ad, targets_ad, mask_ad, adv_ad) =
            dataset.collate_group(&candidates, grpo_seq_len, &train_device)?;

        let mut step_mean_kl = 0.0f32;
        let step_out = model.forward_backward_checkpointed(inputs_ad, 1.0, |policy_logits| {
            let (loss, m_kl) = grpo_clipped_surrogate_loss(
                policy_logits,
                old_log_probs,
                ref_log_probs,
                targets_ad,
                mask_ad,
                adv_ad,
                args.grpo_clip_eps,
                args.grpo_kl_beta,
            );
            step_mean_kl = m_kl;
            loss
        });

        let current_lr = resolve_step_lr_with_schedule(
            step,
            step,
            args.steps,
            args.total_steps,
            args.lr,
            args.warmup_steps,
            args.min_lr_ratio,
            args.lr_schedule,
            args.wsd_decay_ratio,
        );
        model = optim.step(current_lr, model, step_out.grads);

        final_loss = step_out.loss;
        final_mean_reward = mean_reward;
        final_mean_kl = step_mean_kl;
        final_fire_rate = step_out.avg_fire_rate;

        if !model_cfg.use_dense_baseline
            && (step_out.avg_fire_rate < args.grpo_fire_min
                || step_out.avg_fire_rate > args.grpo_fire_max)
        {
            fire_guardrail_warnings += 1;
            eprintln!(
                "[WARN][GRPO fire guardrail] step {step}: fire_rate={:.2}% outside [{:.2}%, {:.2}%] — consider lowering --lr or increasing --grpo-kl-beta",
                step_out.avg_fire_rate * 100.0,
                args.grpo_fire_min * 100.0,
                args.grpo_fire_max * 100.0,
            );
        }

        let is_last = step == args.steps;
        if step == 1 || (args.eval_every > 0 && step % args.eval_every == 0) || is_last {
            let elapsed_s = train_start.elapsed().as_secs_f64();
            println!(
                "grpo step {step:>5}/{} | lr {current_lr:.2e} | loss {:.4} | reward {:.3} | kl {:.5} | fire {:.2}% | w_zero {:.2}% | eff_ops {:.2}%",
                args.steps,
                step_out.loss,
                mean_reward,
                step_mean_kl,
                step_out.avg_fire_rate * 100.0,
                step_out.avg_w_zero * 100.0,
                step_out.eff_ops * 100.0,
            );
            append_metrics_jsonl(
                &args.ckpt_dir,
                &MetricsRecord {
                    step,
                    tokens_seen: 0,
                    train_loss: step_out.loss,
                    val_loss: None,
                    ppl: None,
                    fire: step_out.avg_fire_rate,
                    sparsity: 1.0 - step_out.avg_fire_rate,
                    w_zero: step_out.avg_w_zero,
                    eff_ops: step_out.eff_ops,
                    lr: current_lr,
                    tok_s: 0.0,
                    elapsed_s,
                },
            )?;
        }

        if (args.save_every > 0 && step % args.save_every == 0) || is_last {
            let valid_model = model.valid();
            save_checkpoint_atomic(&args.ckpt_dir, &valid_model, &ckpt_cfg)?;
            save_trainer_state_atomic(
                &args.ckpt_dir,
                &TrainerState {
                    completed_steps: step,
                    best_val_loss: None,
                    tokens_seen: 0,
                },
            )?;
        }
    }

    Ok(GrpoSummary {
        steps_completed: args.steps,
        final_loss,
        final_mean_reward,
        final_mean_kl,
        final_fire_rate,
        fire_guardrail_warnings,
    })
}

/// Exports a complete Hugging Face release bundle (`--export-hf <out-dir>`):
/// - `model.snnp` (compact 2-bit packed binary)
/// - `config.json` (`CheckpointConfig`)
/// - `tokenizer.json` (when using a BPE tokenizer)
/// - `decay_diagnostics.json` (`DecayDiagnosticsReport`)
/// - `README.md` (HF Model Card with YAML frontmatter, specs, memory/state stats, and quickstart)
pub fn run_export_hf(args: &CliArgs) -> Result<HfExportSummary> {
    let out_dir = args
        .export_hf
        .as_deref()
        .context("--export-hf <out-dir> requires an output directory path")?;
    fs::create_dir_all(out_dir).with_context(|| {
        format!(
            "failed to create HF export directory '{}'",
            out_dir.display()
        )
    })?;

    let (packed, tokenizer, tokenizer_src_path) = if let Some(snnp_path) = args.load_packed.as_deref() {
        let p = PackedSpikingRwkv::load_packed(snnp_path).with_context(|| {
            format!("failed to load packed checkpoint '{}'", snnp_path.display())
        })?;
        let tok = resolve_packed_tokenizer(
            args.tokenizer.as_deref(),
            &args.ckpt_dir,
            Some(snnp_path),
            p.config(),
        )?;
        let src_path = tok.source_path().map(Path::to_path_buf);
        (p, tok, src_path)
    } else {
        let (device, _) = select_inference_device();
        let (model, ckpt_cfg) = load_checkpoint(&args.ckpt_dir, &device)?;
        let tok = resolve_generation_tokenizer(args.tokenizer.as_deref(), &ckpt_cfg)?;
        let src_path = tok.source_path().map(Path::to_path_buf);
        (model.into_packed_inference(), tok, src_path)
    };

    let model_snnp_path = out_dir.join("model.snnp");
    packed.save_packed(&model_snnp_path).with_context(|| {
        format!(
            "failed to save HF bundle model '{}'",
            model_snnp_path.display()
        )
    })?;

    let tokenizer_json_path = if let Some(src_tok) = tokenizer_src_path.as_deref() {
        let dst_tok = out_dir.join("tokenizer.json");
        fs::copy(src_tok, &dst_tok).with_context(|| {
            format!(
                "failed to copy tokenizer '{}' -> '{}'",
                src_tok.display(),
                dst_tok.display()
            )
        })?;
        Some(dst_tok)
    } else {
        None
    };

    let bundle_tok_meta = TokenizerMetadata {
        kind: tokenizer.kind_name().to_string(),
        path: tokenizer_json_path.as_ref().map(|_| "tokenizer.json".to_string()),
        vocab_size: tokenizer.vocab_size(),
    };
    let ckpt_cfg = CheckpointConfig {
        model: packed.config().clone(),
        tokenizer: bundle_tok_meta,
    };
    save_config_atomic(out_dir, &ckpt_cfg)?;
    let config_json_path = out_dir.join(CONFIG_FILENAME);

    let memory_report = packed.memory_report();
    let decay_report = packed.decay_diagnostics();
    let decay_diagnostics_path = out_dir.join("decay_diagnostics.json");
    let decay_tmp = out_dir.join("decay_diagnostics.tmp.json");
    fs::write(
        &decay_tmp,
        serde_json::to_string_pretty(&decay_report)
            .context("failed to serialize decay_diagnostics.json")?,
    )?;
    fs::rename(&decay_tmp, &decay_diagnostics_path)?;

    let cfg = packed.config();
    let params_m = (memory_report.total_params as f64) / 1e6;
    let snnp_mb = (memory_report.total_model_bytes as f64) / (1024.0 * 1024.0);
    let fp32_mb = (memory_report.fp32_equivalent_bytes as f64) / (1024.0 * 1024.0);
    let state_kb = (memory_report.state_bytes_o1 as f64) / 1024.0;
    let tok_arg = if tokenizer_json_path.is_some() {
        " --tokenizer tokenizer.json"
    } else {
        ""
    };

    let readme = format!(
        "---\n\
language:\n\
- ja\n\
- en\n\
license: mit\n\
tags:\n\
- spiking-neural-network\n\
- rwkv\n\
- bitnet\n\
- ternary\n\
- multiplication-free\n\
- rust\n\
- burn\n\
library_name: snn-llm\n\
---\n\n\
# TerSpike — Spiking-RWKV × BitNet b1.58 ({params_m:.2}M)\n\n\
Multiplication-free Spiking-RWKV × BitNet b1.58 language model exported by `snn-cli --export-hf`.\n\n\
## Model Architecture & Packed Footprint\n\n\
| Property | Value |\n\
| :--- | :--- |\n\
| Total Parameters | {total_params} ({params_m:.2}M) |\n\
| Ternary Parameters | {ternary_params} |\n\
| Hidden Dim (`d_model`) | {d_model} |\n\
| Layers (`n_layers`) | {n_layers} |\n\
| FFN Expansion (`ffn_mult`) | {ffn_mult} (`d_ffn = {d_ffn}`) |\n\
| Vocab Size / Tokenizer | {vocab_size} (`{tok_kind}`) |\n\
| Full-Block BitNet (`use_bitlinear_all`) | `{bitlinear_all}` |\n\
| Dynamic Decay (`use_dynamic_decay`) | `{dynamic_decay}` (rank `{lora_rank}`) |\n\
| Anchored Multiscale Decay (`anchored_decay`) | `{anchored_decay}` |\n\
| Tied Embeddings (`tie_embeddings`) | `{tie_emb}` |\n\
| Dense RWKV Baseline (`use_dense_baseline`) | `{dense_rwkv}` |\n\
| Non-Spiking Ternary Ablation (`no_spike_ternary`) | `{no_spike_ternary}` |\n\
| LIF Config | `beta={beta}`, `v_th={v_th}`, `D={max_d}`, `hard_reset={hard_reset}`, `bipolar={bipolar}` |\n\
| Packed 2-Bit Model Size | **{snnp_mb:.2} MiB** (vs {fp32_mb:.2} MiB FP32, **{comp:.2}x** compression) |\n\
| $O(1)$ Recurrent State Size | **{state_bytes} bytes** ({state_kb:.1} KiB, constant for any context length) |\n\
| Long-Decay Channel Survival (`>= 0.95` / `>= 0.99`) | {surv95:.2}% / {surv99:.2}% (max half-life {max_hl:.1} tokens) |\n\n\
## Files Included\n\n\
- `model.snnp` — Compact 2-bit bit-plane packed checkpoint (`{snnp_magic}`)\n\
- `config.json` — Model & tokenizer configuration\n\
{tok_line}\
- `decay_diagnostics.json` — Per-layer `time_decay_raw` half-life distribution report\n\n\
## Quickstart\n\n\
```bash\n\
# Multiplication-free CPU/GPU packed chat (O(1) state)\n\
snn-cli --chat --load-packed model.snnp{tok_arg} --temperature 0.7 --top-k 40 --rep-penalty 1.15\n\n\
# Inspect time_decay_raw half-life survival\n\
snn-cli --diagnose-decay --load-packed model.snnp\n\n\
# Launch Web Cockpit + rust_check/calc/L1-L2 SQLite verification harness\n\
snn-harness --load-packed model.snnp{tok_arg} --port 8080\n\
```\n",
        total_params = memory_report.total_params,
        ternary_params = memory_report.ternary_params,
        d_model = cfg.d_model,
        n_layers = cfg.n_layers,
        ffn_mult = cfg.ffn_mult,
        d_ffn = cfg.d_ffn(),
        vocab_size = cfg.vocab_size,
        tok_kind = tokenizer.kind_name(),
        bitlinear_all = cfg.use_bitlinear_all,
        dynamic_decay = cfg.use_dynamic_decay,
        lora_rank = cfg.decay_lora_rank,
        anchored_decay = cfg.anchored_decay,
        tie_emb = cfg.tie_embeddings,
        dense_rwkv = cfg.use_dense_baseline,
        no_spike_ternary = cfg.no_spike_ternary,
        beta = cfg.lif.beta,
        v_th = cfg.lif.v_th,
        max_d = cfg.lif.max_spike_level,
        hard_reset = cfg.lif.hard_reset,
        bipolar = cfg.lif.bipolar,
        comp = memory_report.compression_ratio,
        state_bytes = memory_report.state_bytes_o1,
        surv95 = decay_report.overall_long_range_ratio_95 * 100.0,
        surv99 = decay_report.overall_long_range_ratio_99 * 100.0,
        max_hl = decay_report.overall_max_half_life,
        tok_line = if tokenizer_json_path.is_some() {
            "- `tokenizer.json` — ByteLevel BPE tokenizer\n"
        } else {
            ""
        },
        snnp_magic = "SNNP0002",
    );

    let readme_path = out_dir.join("README.md");
    let readme_tmp = out_dir.join("README.tmp.md");
    fs::write(&readme_tmp, readme)?;
    fs::rename(&readme_tmp, &readme_path)?;

    println!(
        "exported HF release bundle -> {} (model.snnp={:.2} MiB, compression={:.2}x, state_o1={} B)",
        out_dir.display(),
        snnp_mb,
        memory_report.compression_ratio,
        memory_report.state_bytes_o1,
    );

    Ok(HfExportSummary {
        out_dir: out_dir.to_path_buf(),
        model_snnp_path,
        config_json_path,
        tokenizer_json_path,
        decay_diagnostics_path,
        readme_path,
        memory_report,
        decay_report,
    })
}

fn max_abs_diff(a: &[f32], b: &[f32]) -> f32 {
    debug_assert_eq!(a.len(), b.len());
    a.iter()
        .zip(b.iter())
        .map(|(&x, &y)| (x - y).abs())
        .fold(0.0f32, f32::max)
}

fn run_main() -> Result<()> {
    if let Some(sub) = std::env::args_os().nth(1) {
        if sub == "convert-rwkv7" {
            return convert_rwkv7::run_convert_rwkv7_cli(std::env::args_os());
        } else if sub == "infer-rwkv7" {
            return convert_rwkv7::run_infer_rwkv7_cli(std::env::args_os());
        }
    }
    let args = CliArgs::parse();
    if let Some(snnp_path) = args.load_packed.as_deref()
        && snn_model::rwkv7_format::is_snnp_v3_file(snnp_path)
    {
        if args.generate || args.chat {
            return convert_rwkv7::run_infer_rwkv7_from_load_packed(&args, snnp_path);
        }
        bail!(
            "'{}' is an SNNP0003 (RWKV-7 Ternary-Spike) checkpoint; run `snn-cli infer-rwkv7 --snnp {}` (or `--generate`/`--chat --load-packed {}`)",
            snnp_path.display(),
            snnp_path.display(),
            snnp_path.display()
        );
    }
    if args.dry_run_vram {
        run_dry_run_vram(&args)?;
    } else if args.diagnose_decay {
        run_diagnose_decay(&args)?;
    } else if args.export_hf.is_some() {
        run_export_hf(&args)?;
    } else if args.sleep_cycle {
        sleep::run_sleep_cycle(&args)?;
    } else if args.grpo || args.grpo_data.is_some() {
        run_grpo(&args)?;
    } else if args.prepare_data {
        run_prepare_data(&args)?;
    } else if args.train_tokenizer {
        run_train_tokenizer(&args)?;
    } else if args.bench_scale {
        run_bench_scale(&args)?;
    } else if args.bench_context {
        run_bench_context(&args)?;
    } else if args.eval_ppl {
        run_eval_ppl(&args)?;
    } else if args.chat {
        run_chat(&args)?;
    } else if args.generate || args.verify_gpu_fast {
        run_generate(&args)?;
    } else if args.data.is_none()
        && args.data_bin.is_none()
        && args.sft_data.is_none()
        && !args.sft
        && args.export_packed.is_some()
    {
        run_export_packed(&args)?;
    } else {
        run_train(&args)?;
    }
    Ok(())
}

fn main() -> Result<()> {
    // Windows MSVC defaults to a 1 MiB main-thread stack, which can be exceeded by unoptimized
    // debug frames in `clap::Parser` / Burn model init. Match Linux's 8 MiB stack explicitly.
    const MAIN_STACK_BYTES: usize = 8 * 1024 * 1024;
    let handle = std::thread::Builder::new()
        .name("snn-cli-main".to_string())
        .stack_size(MAIN_STACK_BYTES)
        .spawn(run_main)
        .context("failed to spawn snn-cli main thread")?;
    match handle.join() {
        Ok(res) => res,
        Err(payload) => std::panic::resume_unwind(payload),
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::sync::atomic::{AtomicU64, Ordering};

    static TEST_COUNTER: AtomicU64 = AtomicU64::new(0);

    #[cfg(feature = "cuda")]
    const PACKED_PARITY_TOL: f32 = 2e-3;
    #[cfg(not(feature = "cuda"))]
    const PACKED_PARITY_TOL: f32 = 1e-4;

    fn unique_temp_dir(prefix: &str) -> PathBuf {
        let id = TEST_COUNTER.fetch_add(1, Ordering::Relaxed);
        let dir = std::env::temp_dir().join(format!(
            "snn_cli_{prefix}_{}_{id}",
            std::process::id()
        ));
        fs::create_dir_all(&dir).expect("create temp test dir");
        dir
    }

    fn base_args(ckpt_dir: PathBuf) -> CliArgs {
        CliArgs {
            data: None,
            data_bin: None,
            preset: None,
            dry_run_vram: false,
            sft: false,
            sft_data: None,
            prepare_data: false,
            steps: 3,
            total_steps: None,
            devices: None,
            ddp_bf16_sync: true,
            no_ddp_bf16_sync: false,
            ddp_overlap: false,
            ddp_int8_sync: false,
            train_fast: false,
            optim_8bit: false,
            optim_cpu_offload: false,
            master_bf16_sr: false,
            optim_muon: false,
            flip_dampen_thresh: 0.0,
            ce_chunk_tokens: DEFAULT_CE_CHUNK_TOKENS,
            profile_train: false,
            async_save: false,
            ram_resident: false,
            curriculum_seq: None,
            progressive_grow: None,
            batch_size: Some(2),
            grad_accum: 1,
            seq_len: Some(8),
            d_model: Some(16),
            n_layers: Some(1),
            ffn_mult: Some(2),
            lr: 5e-3,
            warmup_steps: None,
            min_lr_ratio: 0.1,
            lr_schedule: LrSchedule::Cosine,
            wsd_decay_ratio: 0.2,
            weight_decay: 0.01,
            grad_clip: 1.0,
            eval_every: 2,
            eval_batches: 1,
            save_every: 2,
            val_ratio: 0.2,
            ckpt_dir,
            tokenizer: None,
            no_bitlinear_v: false,
            no_bitlinear_o: false,
            bitlinear_all: None,
            no_bitlinear_all: false,
            dynamic_decay: None,
            no_dynamic_decay: false,
            decay_lora_rank: Some(64),
            anchored_decay: None,
            no_anchored_decay: false,
            tie_embeddings: None,
            no_tie_embeddings: false,
            grad_checkpoint: false,
            no_grad_checkpoint: false,
            grad_checkpoint_every: None,
            sparse_spike_dw: false,
            bf16: false,
            precision: None,
            dense_rwkv: false,
            no_spike_ternary: false,
            grpo: false,
            grpo_data: None,
            grpo_group_size: 4,
            grpo_kl_beta: 0.04,
            grpo_clip_eps: 0.2,
            grpo_fire_min: 0.01,
            grpo_fire_max: 0.40,
            kd_teacher: None,
            kd_alpha: 0.5,
            kd_temp: 2.0,
            kd_hidden_weight: 0.0,
            export_hf: None,
            beta: 0.5,
            v_th: 1.0,
            max_spike_level: Some(1),
            hard_reset: false,
            bipolar: false,
            seed: 123,
            generate: false,
            chat: false,
            show_think: true,
            stop_on_eos: None,
            no_cli_assist: false,
            auto_salience: true,
            no_auto_salience: false,
            show_salience: false,
            symbol_virtualize: true,
            no_symbol_virtualize: false,
            trie_bias: true,
            no_trie_bias: false,
            trie_bias_max: 1.5,
            auto_recall: false,
            auto_recall_entropy: 3.5,
            auto_recall_rel_delta: 1.2,
            auto_recall_min_gain: 1.0,
            auto_recall_cooldown: 16,
            auto_recall_max_forks: 4,
            show_kv_assist: false,
            prompt: "Hello ".to_string(),
            max_tokens: 12,
            temperature: 0.0,
            top_k: 0,
            packed: false,
            cpu_fast: false,
            threads: None,
            lm_head_int8: false,
            profile_cpu: false,
            packed_gpu: false,
            gpu_fast: false,
            verify_gpu_fast: false,
            profile_gpu: false,
            cmix_k_prune_mode: "none".to_string(),
            cmix_k_sparsity: 0.0,
            eval_ppl: false,
            eval_ppl_tokens: 2048,
            profile_json: None,
            verify_packed: false,
            export_packed: None,
            load_packed: None,
            bench_context: false,
            context_len: 65536,
            bench_checkpoints: "1024,4096,16384,32768,65536".to_string(),
            bench_scale: false,
            bench_iters: 100,
            diagnose_decay: false,
            diagnose_json: None,
            sleep_cycle: false,
            sleep_max_params: 80_000_000,
            sleep_max_layers: 24,
            sleep_max_generations: 5,
            sleep_min_survival: 0.60,
            sleep_width_grow_ratio: 0.20,
            sleep_dream_rollouts: 0,
            sleep_rem_steps: 200,
            sleep_nrem_steps: 50,
            sleep_readapt_steps: 0,
            sleep_cold_start_boost: 1.75,
            sleep_eps_val: 0.001,
            sleep_theta_layer: 0.05,
            sleep_max_eff_ops: 0.10,
            sleep_prune_min_importance: 0.001,
            sleep_aux_jsonl: None,
            train_tokenizer: false,
            train_tokenizer_max_mb: DEFAULT_TRAIN_TOKENIZER_MAX_MB,
            vocab_size: Some(4096),
            min_frequency: 2,
            out: None,
            sample_prompt: None,
            sample_tokens: 48,
            resume: false,
            finetune: None,
            rep_penalty: 1.0,
        }
    }

    #[test]
    fn lr_schedule_warmup_and_cosine_annealing() {
        // Auto warmup resolution
        assert_eq!(resolve_warmup_steps(10, None), 0);
        assert_eq!(resolve_warmup_steps(19, None), 0);
        assert_eq!(resolve_warmup_steps(20, None), 1);
        assert_eq!(resolve_warmup_steps(400, None), 20);
        assert_eq!(resolve_warmup_steps(1000, None), 50);
        assert_eq!(resolve_warmup_steps(5000, None), 50);
        assert_eq!(resolve_warmup_steps(100, Some(15)), 15);
        assert_eq!(resolve_warmup_steps(10, Some(25)), 10);

        // Warmup + cosine decay for 1000 steps, warmup=50, base_lr=3e-3, min_lr_ratio=0.1
        let base_lr = 3e-3;
        let min_ratio = 0.1;
        let warmup = resolve_warmup_steps(1000, None);
        assert_eq!(warmup, 50);

        let lr_step1 = scheduled_lr(1, 1000, base_lr, warmup, min_ratio);
        assert!((lr_step1 - base_lr * 0.1).abs() < 1e-12);

        let lr_peak = scheduled_lr(50, 1000, base_lr, warmup, min_ratio);
        assert!((lr_peak - base_lr).abs() < 1e-12);

        // Monotonically increasing through warmup
        let mut prev = lr_step1;
        for s in 2..=50 {
            let cur = scheduled_lr(s, 1000, base_lr, warmup, min_ratio);
            assert!(cur > prev, "warmup must increase at step {s}");
            prev = cur;
        }

        // Cosine midpoint (step = 50 + 475 = 525) should equal 0.5 * (base_lr + min_lr)
        let lr_mid = scheduled_lr(525, 1000, base_lr, warmup, min_ratio);
        let expected_mid = 0.5 * (base_lr + base_lr * min_ratio);
        assert!((lr_mid - expected_mid).abs() < 1e-12);

        // Final step reaches min_lr = base_lr * min_lr_ratio
        let lr_end = scheduled_lr(1000, 1000, base_lr, warmup, min_ratio);
        assert!((lr_end - base_lr * min_ratio).abs() < 1e-12);

        // Monotonically decreasing after warmup
        prev = lr_peak;
        for s in 51..=1000 {
            let cur = scheduled_lr(s, 1000, base_lr, warmup, min_ratio);
            assert!(cur <= prev + 1e-15, "cosine decay must not increase at step {s}");
            prev = cur;
        }

        // Edge case: warmup=0 starts at base_lr and decays to min_lr
        assert!((scheduled_lr(1, 10, base_lr, 0, min_ratio) - base_lr).abs() < 1e-12);
        assert!((scheduled_lr(10, 10, base_lr, 0, min_ratio) - base_lr * min_ratio).abs() < 1e-12);
        assert!((scheduled_lr(1, 1, base_lr, 0, min_ratio) - base_lr).abs() < 1e-12);
    }

    #[test]
    fn sampling_greedy_and_top_k_work_deterministically() {
        let logits = vec![-1.0f32, 0.5, 3.25, 1.0];
        let mut rng = StdRng::seed_from_u64(42);
        assert_eq!(sample_next_token(&logits, 0.0, 0, &mut rng), 2);
        assert_eq!(sample_next_token(&logits, -1.0, 2, &mut rng), 2);

        // Top-1 sampling must always pick argmax even with high temperature
        for _ in 0..16 {
            assert_eq!(sample_next_token(&logits, 2.0, 1, &mut rng), 2);
        }

        // Top-2 sampling must only pick from {2, 3}
        for _ in 0..32 {
            let tok = sample_next_token(&logits, 1.0, 2, &mut rng);
            assert!(tok == 2 || tok == 3, "unexpected top-2 token: {tok}");
        }
    }

    #[test]
    fn end_to_end_byte_train_atomic_checkpoint_and_packed_parity() {
        let tmp = unique_temp_dir("e2e_byte");
        let corpus_path = tmp.join("corpus.txt");
        let ckpt_dir = tmp.join("ckpt");

        let corpus = "Spiking-RWKV with BitNet b1.58 achieves multiplication-free inference! \
                      吾輩は猫である。名前はまだ無い。\n"
            .repeat(12);
        fs::write(&corpus_path, &corpus).expect("write test corpus");

        // 1. Train & atomic checkpoint save
        let mut train_args = base_args(ckpt_dir.clone());
        train_args.data = Some(corpus_path);
        let summary = run_train(&train_args).expect("training must succeed");
        assert_eq!(summary.steps_completed, 3);
        assert!(summary.final_train_loss.is_finite());
        assert!(summary.final_val_loss.is_some_and(f32::is_finite));
        assert!((0.0..=1.0).contains(&summary.final_fire_rate));
        assert!((0.0..=1.0).contains(&summary.final_w_zero));
        assert!((0.0..=1.0).contains(&summary.final_eff_ops));

        // Atomic checkpoint files must exist and temp files must be renamed away
        assert!(ckpt_dir.join(WEIGHTS_FILENAME).exists());
        assert!(ckpt_dir.join(CONFIG_FILENAME).exists());
        assert!(!ckpt_dir.join(WEIGHTS_TMP_FILENAME).exists());
        assert!(!ckpt_dir.join(CONFIG_TMP_FILENAME).exists());

        // 2. Standard greedy generation with --verify-packed
        let mut gen_std = base_args(ckpt_dir.clone());
        gen_std.generate = true;
        gen_std.prompt = "Spiking".to_string();
        gen_std.max_tokens = 12;
        gen_std.temperature = 0.0;
        gen_std.packed = false;
        gen_std.verify_packed = true;

        let res_std = run_generate(&gen_std).expect("standard generation must succeed");
        assert_eq!(res_std.generated_tokens.len(), 12);
        let diff_std = res_std
            .verify_max_logits_diff
            .expect("verify_packed diff must be reported");
        assert!(
            diff_std < PACKED_PARITY_TOL,
            "standard vs packed max logits diff = {diff_std} >= {PACKED_PARITY_TOL}"
        );
        assert_eq!(res_std.verify_matched_tokens, Some((12, 12)));

        // 3. Packed greedy generation must match standard tokens 100%
        let mut gen_packed = gen_std.clone();
        gen_packed.packed = true;
        let res_packed = run_generate(&gen_packed).expect("packed generation must succeed");
        assert_eq!(res_packed.generated_tokens, res_std.generated_tokens);
        assert_eq!(res_packed.full_text, res_std.full_text);
        let diff_packed = res_packed
            .verify_max_logits_diff
            .expect("verify_packed diff must be reported");
        assert!(
            diff_packed < PACKED_PARITY_TOL,
            "packed vs standard max logits diff = {diff_packed} >= {PACKED_PARITY_TOL}"
        );
        assert_eq!(res_packed.verify_matched_tokens, Some((12, 12)));
        assert!(res_packed.packed_bytes.is_some_and(|b| b > 0));

        let _ = fs::remove_dir_all(&tmp);
    }

    #[test]
    fn end_to_end_bpe_tokenizer_train_and_packed_generate() {
        let tmp = unique_temp_dir("e2e_bpe");
        let tok_path = tmp.join("tokenizer.json");
        let corpus_path = tmp.join("corpus_ja.txt");
        let ckpt_dir = tmp.join("ckpt_bpe");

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
      "吾": 2,
      "輩": 3,
      "は": 4,
      "猫": 5,
      "で": 6,
      "あ": 7,
      "る": 8,
      "▁吾": 9,
      "▁吾輩": 10,
      "▁猫": 11,
      "であ": 12,
      "である": 13,
      "▁である": 14,
      "▁は": 15
    },
    "merges": [
      ["▁", "吾"],
      ["▁吾", "輩"],
      ["▁", "猫"],
      ["で", "あ"],
      ["であ", "る"],
      ["▁", "である"],
      ["▁", "は"]
    ]
  }
}"#;

        fs::write(&tok_path, bpe_json).expect("write BPE tokenizer.json");
        let corpus = "吾輩 は 猫 である ".repeat(30);
        fs::write(&corpus_path, &corpus).expect("write Japanese BPE corpus");

        // 1. Train with --tokenizer
        let mut train_args = base_args(ckpt_dir.clone());
        train_args.data = Some(corpus_path);
        train_args.tokenizer = Some(tok_path);
        train_args.steps = 2;
        train_args.seq_len = Some(6);
        let summary = run_train(&train_args).expect("BPE training must succeed");
        assert!(summary.final_train_loss.is_finite());

        // Verify saved config.json records BPE metadata and vocab_size == 16
        let saved_cfg: CheckpointConfig = serde_json::from_str(
            &fs::read_to_string(ckpt_dir.join(CONFIG_FILENAME)).expect("read config.json"),
        )
        .expect("parse config.json");
        assert_eq!(saved_cfg.tokenizer.kind, "bpe");
        assert_eq!(saved_cfg.model.vocab_size, 16);

        // 2. Generate with --packed --verify-packed WITHOUT re-specifying --tokenizer
        // (must auto-restore BPE tokenizer from checkpoint config.json)
        let mut gen_args = base_args(ckpt_dir.clone());
        gen_args.generate = true;
        gen_args.tokenizer = None;
        gen_args.prompt = "吾輩 は".to_string();
        gen_args.max_tokens = 8;
        gen_args.temperature = 0.0;
        gen_args.packed = true;
        gen_args.verify_packed = true;

        let res = run_generate(&gen_args).expect("BPE packed generation must succeed");
        assert_eq!(res.generated_tokens.len(), 8);
        assert!(
            res.verify_max_logits_diff.unwrap() < PACKED_PARITY_TOL,
            "BPE packed logits diff {} >= {PACKED_PARITY_TOL}",
            res.verify_max_logits_diff.unwrap()
        );
        assert_eq!(res.verify_matched_tokens, Some((8, 8)));

        let _ = fs::remove_dir_all(&tmp);
    }

    #[test]
    fn parse_bench_checkpoints_filters_sorts_and_appends_context_len() {
        assert_eq!(
            parse_bench_checkpoints("1024,4096,16384,32768,65536", 256).unwrap(),
            vec![256]
        );
        assert_eq!(
            parse_bench_checkpoints("128, 64, 64, 0, 512, 256", 256).unwrap(),
            vec![64, 128, 256]
        );
        assert!(parse_bench_checkpoints("64", 0).is_err());
        assert!(parse_bench_checkpoints("not_a_num", 128).is_err());
    }

    #[test]
    fn grad_accum_bitlinear_all_export_and_load_packed_exact_parity() {
        let tmp = unique_temp_dir("p3_p4_e2e");
        let corpus_path = tmp.join("corpus.txt");
        let ckpt_dir = tmp.join("ckpt_all");
        let snnp_train_path = tmp.join("model_train.snnp");
        let snnp_standalone_path = tmp.join("model_standalone.snnp");

        let corpus = "Phase 3 full-block BitNet b1.58 with gradient accumulation and .snnp export! \
                      吾輩は猫である。\n"
            .repeat(16);
        fs::write(&corpus_path, &corpus).expect("write test corpus");

        // 1. Train with --grad-accum 2, --bitlinear-all, and --export-packed
        let mut train_args = base_args(ckpt_dir.clone());
        train_args.data = Some(corpus_path);
        train_args.steps = 2;
        train_args.batch_size = Some(2);
        train_args.grad_accum = 2;
        train_args.bitlinear_all = Some(true);
        train_args.export_packed = Some(snnp_train_path.clone());

        let train_summary = run_train(&train_args).expect("grad_accum + bitlinear_all train must succeed");
        assert_eq!(train_summary.steps_completed, 2);
        assert!(train_summary.final_train_loss.is_finite());
        assert!(train_summary.final_val_loss.is_some_and(f32::is_finite));
        assert!(snnp_train_path.exists());

        // Verify config.json persisted use_bitlinear_all == true
        let saved_cfg: CheckpointConfig = serde_json::from_str(
            &fs::read_to_string(ckpt_dir.join(CONFIG_FILENAME)).expect("read config.json"),
        )
        .expect("parse config.json");
        assert!(saved_cfg.model.use_bitlinear_all);

        // 2. Standalone --export-packed conversion from --ckpt-dir
        let mut export_args = base_args(ckpt_dir.clone());
        export_args.export_packed = Some(snnp_standalone_path.clone());
        let report = run_export_packed(&export_args).expect("standalone export must succeed");
        assert!(snnp_standalone_path.exists());
        assert!(report.total_params > 0);
        assert!(report.ternary_params > 0);
        assert!(report.compression_ratio > 1.0);
        assert!(report.state_bytes_o1 > 0);

        // 3. Generate via Burn checkpoint (--packed --verify-packed)
        let mut gen_ckpt = base_args(ckpt_dir.clone());
        gen_ckpt.generate = true;
        gen_ckpt.packed = true;
        gen_ckpt.verify_packed = true;
        gen_ckpt.prompt = "Phase 3".to_string();
        gen_ckpt.max_tokens = 12;
        gen_ckpt.temperature = 0.0;
        let res_ckpt = run_generate(&gen_ckpt).expect("ckpt packed generation must succeed");
        assert_eq!(res_ckpt.verify_matched_tokens, Some((12, 12)));
        assert!(
            res_ckpt.verify_max_logits_diff.unwrap() < PACKED_PARITY_TOL,
            "bitlinear_all packed parity diff {} >= {PACKED_PARITY_TOL}",
            res_ckpt.verify_max_logits_diff.unwrap()
        );

        // 4. Generate directly from .snnp via --load-packed with NON-EXISTENT --ckpt-dir
        // (proves zero dependency on Burn FP32 safetensors!)
        let mut gen_snnp = base_args(tmp.join("nonexistent_ckpt_dir"));
        gen_snnp.generate = true;
        gen_snnp.load_packed = Some(snnp_standalone_path.clone());
        gen_snnp.prompt = "Phase 3".to_string();
        gen_snnp.max_tokens = 12;
        gen_snnp.temperature = 0.0;
        let res_snnp = run_generate(&gen_snnp).expect("load_packed generation must succeed");
        assert_eq!(
            res_snnp.generated_tokens, res_ckpt.generated_tokens,
            "--load-packed greedy tokens must match --ckpt-dir --packed identically"
        );
        assert_eq!(res_snnp.full_text, res_ckpt.full_text);

        // 5. Run --bench-context --context-len 256 directly from .snnp
        let mut bench_ctx_args = base_args(tmp.join("nonexistent_ckpt_dir"));
        bench_ctx_args.bench_context = true;
        bench_ctx_args.load_packed = Some(snnp_train_path);
        bench_ctx_args.context_len = 256;
        bench_ctx_args.bench_checkpoints = "64,128,256".to_string();
        let ctx_summary = run_bench_context(&bench_ctx_args).expect("bench_context must succeed");
        assert_eq!(ctx_summary.context_len, 256);
        assert!(ctx_summary.state_bytes_o1 > 0);
        assert!(
            ctx_summary.state_bytes_constant,
            "O(1) state_bytes must remain strictly constant across context checkpoints"
        );
        assert_eq!(ctx_summary.checkpoints.len(), 3);
        assert_eq!(ctx_summary.checkpoints[0].tokens, 64);
        assert_eq!(ctx_summary.checkpoints[1].tokens, 128);
        assert_eq!(ctx_summary.checkpoints[2].tokens, 256);
        assert!(
            ctx_summary.checkpoints[2].transformer_kv_cache_est_mb
                > ctx_summary.checkpoints[0].transformer_kv_cache_est_mb
        );

        let _ = fs::remove_dir_all(&tmp);
    }

    #[test]
    fn bench_scale_reports_all_presets_and_gemv_suite() {
        let tmp = unique_temp_dir("bench_scale");
        let mut args = base_args(tmp.clone());
        args.bench_scale = true;
        args.bench_iters = 5;
        args.context_len = 65536;

        let summary = run_bench_scale(&args).expect("bench_scale must succeed");
        assert_eq!(summary.memory_rows.len(), 6);
        let labels: Vec<&str> = summary.memory_rows.iter().map(|(l, _)| l.as_str()).collect();
        assert_eq!(labels, vec!["3M", "34M", "50M", "1B", "3B", "7B"]);

        // Monotonic param count and compression ratio > 1x across all presets
        let mut prev_params = 0u64;
        for (label, est) in &summary.memory_rows {
            assert!(
                est.total_params > prev_params,
                "{label} params must increase monotonically"
            );
            assert!(
                est.compression_ratio > 1.0,
                "{label} packed model must compress vs FP32"
            );
            assert!(est.state_bytes_o1 > 0);
            assert!(est.transformer_kv_cache_fp16_bytes > est.state_bytes_o1);
            prev_params = est.total_params;
        }

        // Live BitPlane GEMV suite must cover all 7 shapes with finite positive latency & GOPS
        assert_eq!(summary.gemv_results.len(), 7);
        for r in &summary.gemv_results {
            assert!(r.packed_bytes > 0 && r.packed_bytes < r.fp32_bytes);
            assert!(r.avg_latency_us.is_finite() && r.avg_latency_us > 0.0);
            assert!(r.effective_gops.is_finite() && r.effective_gops > 0.0);
        }

        // Live BitPlane-INT8 GEMV suite must also cover all 7 shapes with finite positive latency & GOPS
        assert_eq!(summary.int8_gemv_results.len(), 7);
        for r in &summary.int8_gemv_results {
            assert!(r.packed_bytes > 0 && r.packed_bytes < r.fp32_bytes);
            assert!(r.avg_latency_us.is_finite() && r.avg_latency_us > 0.0);
            assert!(r.effective_gops.is_finite() && r.effective_gops > 0.0);
        }

        let _ = fs::remove_dir_all(&tmp);
    }

    #[test]
    fn repetition_penalty_follows_keskar_formula_and_window() {
        // Positive logit divided by penalty, negative logit multiplied by penalty, unseen untouched
        let mut logits = vec![2.0f32, -1.5, 0.0, 4.0];
        // Token 0 appears twice -> must only be penalized once!
        let recent = vec![0u32, 1, 0, 99];
        apply_repetition_penalty(&mut logits, &recent, 2.0);
        assert!((logits[0] - 1.0).abs() < 1e-6);
        assert!((logits[1] - (-3.0)).abs() < 1e-6);
        assert!((logits[2] - 0.0).abs() < 1e-6);
        assert!((logits[3] - 4.0).abs() < 1e-6);

        // rep_penalty == 1.0 is an exact no-op
        let orig = vec![2.0f32, -1.5, 3.0];
        let mut copy = orig.clone();
        apply_repetition_penalty(&mut copy, &[0, 1, 2], 1.0);
        assert_eq!(copy, orig);

        // Sliding window of 64: token 0 at index 0 followed by 64 copies of token 1 -> token 0 is outside window
        let mut window_recent = vec![0u32];
        window_recent.extend(std::iter::repeat_n(1u32, REP_PENALTY_WINDOW));
        let mut w_logits = vec![4.0f32, 4.0];
        apply_repetition_penalty(&mut w_logits, &window_recent, 2.0);
        assert!((w_logits[0] - 4.0).abs() < 1e-6, "token outside 64-token window must not be penalized");
        assert!((w_logits[1] - 2.0).abs() < 1e-6, "token inside 64-token window must be penalized once");
    }

    #[test]
    fn resume_and_finetune_persist_trainer_state_and_load_weights() {
        let tmp = unique_temp_dir("resume_ft");
        let corpus_path = tmp.join("corpus.txt");
        let ckpt_dir = tmp.join("ckpt");
        let ft_dir = tmp.join("ckpt_ft");
        let empty_dir = tmp.join("empty_ckpt");
        fs::create_dir_all(&empty_dir).expect("create empty dir");

        let corpus = "Spiking-RWKV resume and finetune verification corpus. 吾輩は猫である。\n".repeat(16);
        fs::write(&corpus_path, &corpus).expect("write corpus");

        // Error cleanly when resuming from empty checkpoint directory
        let mut bad_resume = base_args(empty_dir);
        bad_resume.data = Some(corpus_path.clone());
        bad_resume.resume = true;
        assert!(run_train(&bad_resume).is_err());

        // 1. Initial train: 2 steps, d_model=16, bitlinear_all=true
        let mut init_args = base_args(ckpt_dir.clone());
        init_args.data = Some(corpus_path.clone());
        init_args.steps = 2;
        init_args.d_model = Some(16);
        init_args.bitlinear_all = Some(true);
        init_args.eval_every = 2;
        init_args.save_every = 2;
        let s1 = run_train(&init_args).expect("initial train must succeed");
        assert_eq!(s1.steps_completed, 2);

        let st1 = load_trainer_state(&ckpt_dir)
            .expect("load trainer_state.json")
            .expect("trainer_state.json must exist");
        assert_eq!(st1.completed_steps, 2);
        assert!(st1.best_val_loss.is_some_and(f32::is_finite));
        assert!(!ckpt_dir.join(TRAINER_STATE_TMP_FILENAME).exists());

        // 2. Resume for +3 additional steps (even if CLI d_model differs, config.json takes precedence!)
        let mut resume_args = base_args(ckpt_dir.clone());
        resume_args.data = Some(corpus_path.clone());
        resume_args.resume = true;
        resume_args.steps = 3;
        resume_args.d_model = Some(999); // ignored because resume restores config.json
        resume_args.eval_every = 5;
        resume_args.save_every = 5;
        let s2 = run_train(&resume_args).expect("resume train must succeed");
        assert_eq!(s2.steps_completed, 5);

        let st2 = load_trainer_state(&ckpt_dir)
            .expect("load resumed trainer_state.json")
            .expect("resumed trainer_state.json must exist");
        assert_eq!(st2.completed_steps, 5);
        assert!(st2.best_val_loss.is_some_and(f32::is_finite));
        let cfg_after_resume = load_checkpoint_config(&ckpt_dir).expect("load resumed config");
        assert_eq!(cfg_after_resume.model.d_model, 16);
        assert!(cfg_after_resume.model.use_bitlinear_all);

        // 3. Fine-tune from ckpt_dir into fresh ft_dir (step counter resets to 0 -> 2)
        let mut ft_args = base_args(ft_dir.clone());
        ft_args.data = Some(corpus_path);
        ft_args.finetune = Some(ckpt_dir.clone());
        ft_args.steps = 2;
        ft_args.lr = 1e-3;
        ft_args.eval_every = 2;
        ft_args.save_every = 2;
        let s3 = run_train(&ft_args).expect("finetune train must succeed");
        assert_eq!(s3.steps_completed, 2);

        let st_ft = load_trainer_state(&ft_dir)
            .expect("load finetuned trainer_state.json")
            .expect("finetuned trainer_state.json must exist");
        assert_eq!(st_ft.completed_steps, 2);
        let cfg_ft = load_checkpoint_config(&ft_dir).expect("load ft config");
        assert_eq!(cfg_ft.model, cfg_after_resume.model);

        // Source checkpoint trainer_state must remain untouched at step 5
        let st_src_after = load_trainer_state(&ckpt_dir)
            .expect("reload src trainer_state")
            .expect("src trainer_state must remain");
        assert_eq!(st_src_after.completed_steps, 5);

        // 4. Generate from fine-tuned checkpoint with --rep-penalty > 1.0 and --verify-packed
        let mut gen_args = base_args(ft_dir);
        gen_args.generate = true;
        gen_args.packed = true;
        gen_args.verify_packed = true;
        gen_args.prompt = "Spiking".to_string();
        gen_args.max_tokens = 10;
        gen_args.temperature = 0.0;
        gen_args.rep_penalty = 1.25;
        let gen_res = run_generate(&gen_args).expect("rep-penalty generation must succeed");
        assert_eq!(gen_res.generated_tokens.len(), 10);
        assert_eq!(gen_res.verify_matched_tokens, Some((10, 10)));

        let _ = fs::remove_dir_all(&tmp);
    }

    #[test]
    fn total_steps_cosine_schedule_continuity_across_resume() {
        let base_lr = 3e-4;
        let min_ratio = 0.1;
        let horizon = 25_000usize;
        let warmup = Some(500usize);

        // Trial 1: steps 1..=2000 with --total-steps 25000
        let lr_trial_end = resolve_step_lr(2000, 2000, 2000, Some(horizon), base_lr, warmup, min_ratio);
        // Trial 2 (--resume --steps 23000 --total-steps 25000): local_step=1 -> global_step=2001
        let lr_resume_first =
            resolve_step_lr(1, 2001, 23_000, Some(horizon), base_lr, warmup, min_ratio);
        let lr_resume_last =
            resolve_step_lr(23_000, 25_000, 23_000, Some(horizon), base_lr, warmup, min_ratio);

        // Must match a single uninterrupted 25,000-step cosine curve bit-for-bit
        let direct_2000 = scheduled_lr(2000, horizon, base_lr, 500, min_ratio);
        let direct_2001 = scheduled_lr(2001, horizon, base_lr, 500, min_ratio);
        let direct_25000 = scheduled_lr(25_000, horizon, base_lr, 500, min_ratio);
        assert!((lr_trial_end - direct_2000).abs() < 1e-15);
        assert!((lr_resume_first - direct_2001).abs() < 1e-15);
        assert!((lr_resume_last - direct_25000).abs() < 1e-15);
        assert!(lr_resume_first < lr_trial_end, "cosine LR must continue decaying smoothly across resume");
        assert!((lr_resume_last - base_lr * min_ratio).abs() < 1e-12);

        // Default (total_steps = None) preserves exact local-step behavior
        let legacy = resolve_step_lr(1, 2001, 23_000, None, base_lr, None, min_ratio);
        let expected_legacy = scheduled_lr(1, 23_000, base_lr, resolve_warmup_steps(23_000, None), min_ratio);
        assert!((legacy - expected_legacy).abs() < 1e-15);
    }

    #[test]
    fn prepare_data_bin_load_best_ckpt_metrics_jsonl_total_steps_and_sample_prompt() {
        let tmp = unique_temp_dir("p5_infra_e2e");
        let corpus_path = tmp.join("corpus.txt");
        let tok_path = tmp.join("ja_bpe.json");
        let bin_path = tmp.join("corpus.bin");
        let ckpt_text = tmp.join("ckpt_text");
        let ckpt_bin = tmp.join("ckpt_bin");

        let corpus = "吾輩は猫である。名前はまだ無い。どこで生れたかとんと見当がつかぬ。\n\
                      Spiking-RWKV x BitNet b1.58 production training infrastructure!\n"
            .repeat(24);
        fs::write(&corpus_path, &corpus).expect("write corpus");

        // 1. Train BPE tokenizer & pre-tokenize to .bin
        let mut tok_args = base_args(tmp.clone());
        tok_args.train_tokenizer = true;
        tok_args.data = Some(corpus_path.clone());
        tok_args.vocab_size = Some(320);
        tok_args.out = Some(tok_path.clone());
        run_train_tokenizer(&tok_args).expect("train tokenizer");

        let mut prep_args = base_args(tmp.clone());
        prep_args.prepare_data = true;
        prep_args.data = Some(corpus_path.clone());
        prep_args.tokenizer = Some(tok_path.clone());
        prep_args.out = Some(bin_path.clone());
        let prep_stats = run_prepare_data(&prep_args).expect("prepare binary dataset");
        assert!(bin_path.exists());
        assert!(prep_stats.num_tokens > 100);

        // Verify exact token parity between raw text loader and .bin loader
        let loaded_tok = TextTokenizer::from_file(&tok_path).expect("reload bpe");
        let ds_txt = TokenDataset::from_file(&corpus_path, &loaded_tok, 0.2).expect("text ds");
        let (ds_bin, bin_vocab) = TokenDataset::from_bin_file(&bin_path, 0.2).expect("bin ds");
        assert_eq!(bin_vocab, loaded_tok.vocab_size());
        assert_eq!(ds_bin.train_tokens(), ds_txt.train_tokens());
        assert_eq!(ds_bin.val_tokens(), ds_txt.val_tokens());

        // 2. Train 2 steps on auto-detected --data <bin> with --total-steps 4 and --sample-prompt
        let mut bin_train = base_args(ckpt_bin.clone());
        bin_train.data = Some(bin_path.clone()); // auto-detect .bin via --data
        bin_train.tokenizer = Some(tok_path.clone());
        bin_train.steps = 2;
        bin_train.total_steps = Some(4);
        bin_train.warmup_steps = Some(1);
        bin_train.eval_every = 2;
        bin_train.save_every = 2;
        bin_train.sample_prompt = Some("吾輩は".to_string());
        bin_train.sample_tokens = 12;
        let s_bin = run_train(&bin_train).expect("bin auto-detect train must succeed");
        assert!(s_bin.final_train_loss.is_finite());
        assert!(s_bin.final_val_loss.is_some_and(f32::is_finite));

        // Verify exact training loss parity between text and .bin starting from identical weights
        let mut ft_text = base_args(ckpt_text.clone());
        ft_text.finetune = Some(ckpt_bin.clone());
        ft_text.data = Some(corpus_path);
        ft_text.steps = 2;
        ft_text.eval_every = 2;
        ft_text.save_every = 2;
        let s_ft_text = run_train(&ft_text).expect("finetune text train must succeed");

        let ckpt_bin_ft = tmp.join("ckpt_bin_ft");
        let mut ft_bin = base_args(ckpt_bin_ft);
        ft_bin.finetune = Some(ckpt_bin.clone());
        ft_bin.data = Some(bin_path.clone());
        ft_bin.steps = 2;
        ft_bin.eval_every = 2;
        ft_bin.save_every = 2;
        let s_ft_bin = run_train(&ft_bin).expect("finetune bin train must succeed");

        assert!(
            (s_ft_text.final_train_loss - s_ft_bin.final_train_loss).abs() < 1e-5,
            "bin train_loss ({}) must match text train_loss ({})",
            s_ft_bin.final_train_loss,
            s_ft_text.final_train_loss
        );
        assert!(
            (s_ft_text.final_val_loss.unwrap() - s_ft_bin.final_val_loss.unwrap()).abs() < 1e-5,
            "bin val_loss ({:?}) must match text val_loss ({:?})",
            s_ft_bin.final_val_loss,
            s_ft_text.final_val_loss
        );

        // best.safetensors created atomically, sample generated, metrics.jsonl populated
        assert!(ckpt_bin.join(BEST_WEIGHTS_FILENAME).exists());
        assert!(!ckpt_bin.join(BEST_WEIGHTS_TMP_FILENAME).exists());
        assert!(s_bin.last_sample.as_deref().is_some_and(|s| s.starts_with("吾輩は")));

        // 3. Resume for +2 steps using --data-bin and --total-steps 4 -> seamless cosine curve!
        let mut resume_bin = base_args(ckpt_bin.clone());
        resume_bin.resume = true;
        resume_bin.data_bin = Some(bin_path);
        resume_bin.steps = 2;
        resume_bin.total_steps = Some(4);
        resume_bin.warmup_steps = Some(1);
        resume_bin.eval_every = 2;
        resume_bin.save_every = 2;
        resume_bin.sample_prompt = Some("吾輩は".to_string());
        resume_bin.sample_tokens = 12;
        let s_resumed = run_train(&resume_bin).expect("resume with --data-bin must succeed");
        assert_eq!(s_resumed.steps_completed, 4);
        assert!(s_resumed.last_sample.as_deref().is_some_and(|s| s.starts_with("吾輩は")));

        // Verify metrics.jsonl contains steps 1..=4 with exact continuous cosine LRs and ppl=exp(val_loss)
        let metrics_raw = fs::read_to_string(ckpt_bin.join(METRICS_FILENAME)).expect("read metrics.jsonl");
        let records: Vec<MetricsRecord> = metrics_raw
            .lines()
            .map(|l| serde_json::from_str(l).expect("parse MetricsRecord"))
            .collect();
        assert_eq!(records.len(), 4, "expected 4 logged steps across 2 + 2 resumed steps");
        for (idx, rec) in records.iter().enumerate() {
            let expected_step = idx + 1;
            assert_eq!(rec.step, expected_step);
            assert_eq!(rec.tokens_seen, (expected_step as u64) * 16); // batch=2 * seq_len=8
            let expected_lr = scheduled_lr(expected_step, 4, 5e-3, 1, 0.1);
            assert!(
                (rec.lr - expected_lr).abs() < 1e-12,
                "step {} lr mismatch: got {}, expected {}",
                expected_step,
                rec.lr,
                expected_lr
            );
            assert!(rec.tok_s > 0.0 && rec.elapsed_s >= 0.0);
            if let Some(vl) = rec.val_loss {
                let ppl = rec.ppl.expect("ppl must be present whenever val_loss is present");
                assert!((ppl - (vl as f64).exp()).abs() < 1e-6);
            }
        }

        let _ = fs::remove_dir_all(&tmp);
    }

    #[cfg(not(any(feature = "cuda", feature = "vulkan", feature = "metal")))]
    #[test]
    fn packed_gpu_errors_clearly_on_cpu_build() {
        let tmp = unique_temp_dir("packed_gpu_cpu_err");
        let mut bench_args = base_args(tmp.clone());
        bench_args.bench_context = true;
        bench_args.packed_gpu = true;
        bench_args.context_len = 16;
        bench_args.bench_checkpoints = "16".to_string();

        let err = run_bench_context(&bench_args)
            .expect_err("--packed-gpu must return a clear error on CPU builds");
        let msg = format!("{err:#}");
        assert!(
            msg.contains("--packed-gpu") && msg.contains("cuda"),
            "unexpected error message: {msg}"
        );

        let _ = fs::remove_dir_all(&tmp);
    }

    #[cfg(any(feature = "cuda", feature = "vulkan", feature = "metal"))]
    #[test]
    fn packed_gpu_generate_and_bench_context_match_cpu_packed() {
        let tmp = unique_temp_dir("packed_gpu_parity");
        let corpus_path = tmp.join("corpus.txt");
        let ckpt_dir = tmp.join("ckpt_gpu");
        let snnp_path = tmp.join("model_gpu.snnp");

        let corpus = "Spiking-RWKV x BitNet b1.58 GPU packed inference parity check! 吾輩は猫である。\n"
            .repeat(16);
        fs::write(&corpus_path, &corpus).expect("write corpus");

        let mut train_args = base_args(ckpt_dir.clone());
        train_args.data = Some(corpus_path);
        train_args.steps = 2;
        train_args.bitlinear_all = Some(true);
        train_args.max_spike_level = Some(2);
        train_args.export_packed = Some(snnp_path.clone());
        run_train(&train_args).expect("gpu train + export must succeed");

        // CPU --load-packed greedy generation with --rep-penalty
        let mut gen_cpu = base_args(tmp.join("unused_ckpt"));
        gen_cpu.generate = true;
        gen_cpu.load_packed = Some(snnp_path.clone());
        gen_cpu.prompt = "Spiking".to_string();
        gen_cpu.max_tokens = 10;
        gen_cpu.temperature = 0.0;
        gen_cpu.rep_penalty = 1.2;
        let res_cpu = run_generate(&gen_cpu).expect("cpu load-packed generation must succeed");

        // GPU --load-packed --packed-gpu greedy generation must match CPU packed identically
        let mut gen_gpu = gen_cpu.clone();
        gen_gpu.packed_gpu = true;
        let res_gpu = run_generate(&gen_gpu).expect("gpu packed generation must succeed");
        assert_eq!(
            res_gpu.generated_tokens, res_cpu.generated_tokens,
            "--packed-gpu greedy tokens must match CPU --load-packed identically"
        );
        assert_eq!(res_gpu.full_text, res_cpu.full_text);

        // GPU --packed-gpu --verify-packed against Burn FP32 checkpoint
        let mut gen_verify = base_args(ckpt_dir);
        gen_verify.generate = true;
        gen_verify.packed_gpu = true;
        gen_verify.verify_packed = true;
        gen_verify.prompt = "Spiking".to_string();
        gen_verify.max_tokens = 8;
        gen_verify.temperature = 0.0;
        let res_verify = run_generate(&gen_verify).expect("gpu verify-packed must succeed");
        assert_eq!(res_verify.verify_matched_tokens, Some((8, 8)));
        assert!(
            res_verify.verify_max_logits_diff.unwrap() < PACKED_PARITY_TOL,
            "gpu packed parity diff {} >= {PACKED_PARITY_TOL}",
            res_verify.verify_max_logits_diff.unwrap()
        );

        // GPU --bench-context --load-packed --packed-gpu maintains constant O(1) state bytes
        let mut bench_gpu = base_args(tmp.join("unused_ckpt"));
        bench_gpu.bench_context = true;
        bench_gpu.load_packed = Some(snnp_path);
        bench_gpu.packed_gpu = true;
        bench_gpu.context_len = 64;
        bench_gpu.bench_checkpoints = "32,64".to_string();
        let ctx_summary = run_bench_context(&bench_gpu).expect("gpu bench-context must succeed");
        assert!(ctx_summary.state_bytes_o1 > 0);
        assert!(ctx_summary.state_bytes_constant);
        assert_eq!(ctx_summary.checkpoints.len(), 2);

        let _ = fs::remove_dir_all(&tmp);
    }

    #[test]
    fn masked_cross_entropy_loss_matches_burn_ce_and_ignores_masked_positions() {
        let (device, _) = select_inference_device();

        // [B=1, T=4, V=3]
        let logits_vals: Vec<f32> = vec![
            2.0, 0.5, -1.0, // t=0 (masked out)
            -3.0, 4.0, 0.2, // t=1 (masked out)
            0.3, 1.2, -0.4, // t=2 (active)
            -0.5, 0.1, 2.5, // t=3 (active)
        ];
        let targets_vals: Vec<i64> = vec![0, 1, 1, 2];

        let logits = Tensor::<3>::from_data(TensorData::new(logits_vals.clone(), [1, 4, 3]), &device);
        let targets = Tensor::<2, Int>::from_data(TensorData::new(targets_vals.clone(), [1, 4]), &device);

        // 1. All-ones mask must match Burn's CrossEntropyLoss identically
        let ones_mask = Tensor::<2>::from_data(TensorData::new(vec![1.0f32; 4], [1, 4]), &device);
        let masked_all = masked_cross_entropy_loss(logits.clone(), targets.clone(), ones_mask)
            .into_scalar::<f32>();
        let ce = CrossEntropyLossConfig::new().init(&device);
        let burn_ce = ce
            .forward(logits.clone().reshape([4, 3]), targets.clone().reshape([4]))
            .into_scalar::<f32>();
        assert!(
            (masked_all - burn_ce).abs() < 1e-5,
            "all-ones masked CE ({masked_all}) must match Burn CrossEntropyLoss ({burn_ce})"
        );

        // 2. Partial mask [0, 0, 1, 1]: exact mean of NLL at t=2 and t=3, invariant to logits at t=0,1
        let partial_mask =
            Tensor::<2>::from_data(TensorData::new(vec![0.0f32, 0.0, 1.0, 1.0], [1, 4]), &device);
        let loss_a = masked_cross_entropy_loss(logits, targets.clone(), partial_mask.clone())
            .into_scalar::<f32>();

        let mut perturbed = logits_vals.clone();
        // Wildly perturb masked-out prompt positions t=0,1
        perturbed[0..6].copy_from_slice(&[50.0, -50.0, 10.0, -40.0, 30.0, 20.0]);
        let logits_perturbed =
            Tensor::<3>::from_data(TensorData::new(perturbed, [1, 4, 3]), &device);
        let loss_b = masked_cross_entropy_loss(logits_perturbed, targets.clone(), partial_mask)
            .into_scalar::<f32>();

        // Manual reference on t=2 (target 1) and t=3 (target 2)
        let nll_row = |row: &[f32], tgt: usize| -> f32 {
            let max_v = row.iter().copied().fold(f32::NEG_INFINITY, f32::max);
            let log_sum_exp = max_v
                + row
                    .iter()
                    .map(|&v| (v - max_v).exp())
                    .sum::<f32>()
                    .ln();
            -(row[tgt] - log_sum_exp)
        };
        let expected = 0.5 * (nll_row(&logits_vals[6..9], 1) + nll_row(&logits_vals[9..12], 2));
        assert!(
            (loss_a - expected).abs() < 1e-5,
            "masked CE ({loss_a}) must equal manual active-token mean ({expected})"
        );
        assert!(
            (loss_a - loss_b).abs() < 1e-5,
            "masked CE must be completely invariant to masked-out logits ({loss_a} vs {loss_b})"
        );

        // 3. All-zeros mask must return finite 0.0 (no NaN / div-by-zero)
        let zero_mask = Tensor::<2>::from_data(TensorData::new(vec![0.0f32; 4], [1, 4]), &device);
        let logits_z = Tensor::<3>::from_data(TensorData::new(logits_vals, [1, 4, 3]), &device);
        let loss_z = masked_cross_entropy_loss(logits_z, targets, zero_mask).into_scalar::<f32>();
        assert!(loss_z.is_finite() && loss_z.abs() < 1e-6);
    }

    #[test]
    fn strip_think_blocks_and_v2_cli_flag_parsing() {
        assert_eq!(
            strip_think_blocks("<|think|>\n1 + 1 = 2\n<|/think|>\nThe answer is 2."),
            "The answer is 2."
        );
        assert_eq!(
            strip_think_blocks("Prefix <|think|>hidden<|/think|>\nSuffix"),
            "Prefix Suffix"
        );
        assert_eq!(strip_think_blocks("<|think|>\nunfinished thought"), "");
        assert_eq!(strip_think_blocks("Plain answer"), "Plain answer");

        // Verify clap flag parsing for --chat, --show-think, --stop-on-eos, --sft, --sft-data
        let default_args = CliArgs::try_parse_from(["snn-cli", "--chat"]).expect("parse --chat");
        assert!(default_args.chat);
        assert!(default_args.show_think);
        assert_eq!(default_args.stop_on_eos, None);

        let hidden_think = CliArgs::try_parse_from([
            "snn-cli",
            "--chat",
            "--show-think=false",
            "--stop-on-eos=false",
        ])
        .expect("parse --show-think=false --stop-on-eos=false");
        assert!(!hidden_think.show_think);
        assert_eq!(hidden_think.stop_on_eos, Some(false));

        let bare_flags = CliArgs::try_parse_from([
            "snn-cli",
            "--generate",
            "--stop-on-eos",
            "--show-think",
        ])
        .expect("parse bare --stop-on-eos --show-think");
        assert!(bare_flags.show_think);
        assert_eq!(bare_flags.stop_on_eos, Some(true));

        let sft_args = CliArgs::try_parse_from([
            "snn-cli",
            "--sft",
            "--sft-data",
            "data.jsonl",
        ])
        .expect("parse --sft --sft-data");
        assert!(sft_args.sft);
        assert_eq!(sft_args.sft_data, Some(PathBuf::from("data.jsonl")));
    }

    #[test]
    fn end_to_end_finetune_sft_masked_loss_and_multiturn_chat() {
        let tmp = unique_temp_dir("sft_chat_e2e");
        let corpus_path = tmp.join("pretrain.txt");
        let tok_path = tmp.join("v2_bpe.json");
        let sft_path = tmp.join("sft.jsonl");
        let pretrain_ckpt = tmp.join("ckpt_pretrain");
        let sft_ckpt = tmp.join("ckpt_sft");
        let snnp_path = tmp.join("sft_model.snnp");

        let corpus = "吾輩は猫である。1 + 2 = 3. def add(a, b): return a + b\n<|eos|>\n".repeat(40);
        fs::write(&corpus_path, &corpus).expect("write pretrain corpus");

        // 1. Train v2 BPE tokenizer with atomic special tokens
        let mut tok_args = base_args(tmp.clone());
        tok_args.train_tokenizer = true;
        tok_args.data = Some(corpus_path.clone());
        tok_args.vocab_size = Some(384);
        tok_args.out = Some(tok_path.clone());
        run_train_tokenizer(&tok_args).expect("train v2 bpe tokenizer");

        // 2. Pretrain small checkpoint
        let mut pre_args = base_args(pretrain_ckpt.clone());
        pre_args.data = Some(corpus_path);
        pre_args.tokenizer = Some(tok_path.clone());
        pre_args.steps = 2;
        pre_args.seq_len = Some(16);
        pre_args.eval_every = 2;
        pre_args.save_every = 2;
        run_train(&pre_args).expect("pretrain must succeed");

        // 3. SFT fine-tune with masked cross-entropy loss, grad_accum=2, best.safetensors,
        //    metrics.jsonl, sample-prompt, and --export-packed
        let sft_jsonl = "\
{\"user\": \"1 + 2 は？\", \"think\": \"1と2を足すと3になる。\", \"assistant\": \"3です。\"}\n\
{\"user\": \"Write add in Python\", \"think\": \"Return a + b.\", \"assistant\": \"def add(a, b): return a + b\"}\n\
{\"user\": \"こんにちは\", \"assistant\": \"こんにちは！\"}\n\
{\"instruction\": \"Sum\", \"input\": \"2 and 3\", \"output\": \"5\"}\n"
            .repeat(3);
        fs::write(&sft_path, &sft_jsonl).expect("write sft jsonl");

        let mut sft_args = base_args(sft_ckpt.clone());
        sft_args.finetune = Some(pretrain_ckpt);
        sft_args.sft = true;
        sft_args.sft_data = Some(sft_path);
        sft_args.steps = 2;
        sft_args.batch_size = Some(2);
        sft_args.grad_accum = 2;
        sft_args.seq_len = Some(32);
        sft_args.eval_every = 2;
        sft_args.save_every = 2;
        sft_args.sample_prompt = Some("<|bos|><|user|>\n1 + 2 は？\n<|assistant|>\n".to_string());
        sft_args.sample_tokens = 10;
        sft_args.export_packed = Some(snnp_path.clone());

        let sft_summary = run_train(&sft_args).expect("SFT finetune must succeed");
        assert_eq!(sft_summary.steps_completed, 2);
        assert!(sft_summary.final_train_loss.is_finite());
        assert!(sft_summary.final_val_loss.is_some_and(f32::is_finite));
        assert!(sft_ckpt.join(BEST_WEIGHTS_FILENAME).exists());
        assert!(sft_ckpt.join(METRICS_FILENAME).exists());
        assert!(snnp_path.exists());
        assert!(sft_summary.last_sample.is_some());

        // 4. Multi-turn --chat from .snnp via --load-packed with /reset and /quit
        let mut chat_args = base_args(tmp.join("nonexistent_dir"));
        chat_args.chat = true;
        chat_args.load_packed = Some(snnp_path);
        chat_args.tokenizer = Some(tok_path);
        chat_args.max_tokens = 8;
        chat_args.temperature = 0.0;
        chat_args.show_think = true;

        let script = "1 + 2 は？\nありがとう\n/reset\nこんにちは\n/quit\nignored after quit\n";
        let mut reader = std::io::Cursor::new(script.as_bytes());
        let mut output = Vec::new();
        let chat_summary =
            run_chat_with_io(&chat_args, &mut reader, &mut output, false).expect("chat must succeed");

        assert_eq!(chat_summary.turns.len(), 3);
        assert_eq!(chat_summary.resets, 1);
        assert!(chat_summary.state_bytes_o1 > 0);
        assert!(chat_summary.state_bytes_constant, "O(1) state_bytes must remain constant across chat turns");
        // Turn 2 streams only its own user prompt tokens (no Turn 1 history re-encoding)
        assert!(chat_summary.turns[1].prompt_tokens_fed < 20);
        let out_str = String::from_utf8(output).expect("chat output utf8");
        assert!(out_str.contains("snn-cli chat"));
        assert!(out_str.contains("[state reset"));
        assert_eq!(out_str.matches("Assistant> ").count(), 3);

        // 5. Chat from --ckpt-dir with --show-think=false and EOF termination
        let mut chat_ckpt = base_args(sft_ckpt);
        chat_ckpt.chat = true;
        chat_ckpt.max_tokens = 6;
        chat_ckpt.temperature = 0.0;
        chat_ckpt.show_think = false;
        let mut reader2 = std::io::Cursor::new(b"hello\nworld\n".as_slice());
        let mut output2 = Vec::new();
        let chat_summary2 = run_chat_with_io(&chat_ckpt, &mut reader2, &mut output2, false)
            .expect("ckpt chat must succeed");
        assert_eq!(chat_summary2.turns.len(), 2);
        assert!(chat_summary2.state_bytes_constant);

        let _ = fs::remove_dir_all(&tmp);
    }

    #[test]
    fn v2_dynamic_decay_tie_embeddings_train_snnp0002_export_and_parity() {
        let tmp = unique_temp_dir("v2_arch_e2e");
        let corpus_path = tmp.join("corpus.txt");
        let ckpt_dir = tmp.join("ckpt_v2");
        let snnp_path = tmp.join("model_v2.snnp");

        let corpus = "TerSpike v2 dynamic decay LoRA + weight tying + ISN D=2 + SNNP0002 parity! \
                      吾輩は猫である。def fib(n): return n\n"
            .repeat(20);
        fs::write(&corpus_path, &corpus).expect("write v2 corpus");

        let mut train_args = base_args(ckpt_dir.clone());
        train_args.data = Some(corpus_path);
        train_args.steps = 2;
        train_args.batch_size = Some(2);
        train_args.seq_len = Some(8);
        train_args.d_model = Some(16);
        train_args.n_layers = Some(1);
        train_args.ffn_mult = Some(2);
        train_args.bitlinear_all = Some(true);
        train_args.max_spike_level = Some(2);
        train_args.dynamic_decay = Some(true);
        train_args.decay_lora_rank = Some(8);
        train_args.tie_embeddings = Some(true);
        train_args.eval_every = 2;
        train_args.save_every = 2;
        train_args.export_packed = Some(snnp_path.clone());

        let summary = run_train(&train_args).expect("v2 train + SNNP0002 export must succeed");
        assert_eq!(summary.steps_completed, 2);
        assert!(summary.final_train_loss.is_finite());
        assert!(summary.final_val_loss.is_some_and(f32::is_finite));
        assert!(snnp_path.exists());

        // Verify config.json persisted v2 fields
        let saved_cfg = load_checkpoint_config(&ckpt_dir).expect("load v2 config.json");
        assert!(saved_cfg.model.use_dynamic_decay);
        assert_eq!(saved_cfg.model.decay_lora_rank, 8);
        assert!(saved_cfg.model.tie_embeddings);
        assert!(saved_cfg.model.use_bitlinear_all);
        assert_eq!(saved_cfg.model.lif.max_spike_level, 2);

        // Verify SNNP0002 magic header
        let raw_snnp = fs::read(&snnp_path).expect("read model_v2.snnp");
        assert!(raw_snnp.len() >= 8);
        assert_eq!(&raw_snnp[0..8], b"SNNP0002", "exported v2 .snnp must use SNNP0002 magic");

        // Verify standard vs packed parity on v2 model
        let mut gen_ckpt = base_args(ckpt_dir);
        gen_ckpt.generate = true;
        gen_ckpt.packed = true;
        gen_ckpt.verify_packed = true;
        gen_ckpt.prompt = "TerSpike".to_string();
        gen_ckpt.max_tokens = 10;
        gen_ckpt.temperature = 0.0;
        let res_ckpt = run_generate(&gen_ckpt).expect("v2 ckpt packed verify must succeed");
        assert_eq!(res_ckpt.verify_matched_tokens, Some((10, 10)));
        assert!(
            res_ckpt.verify_max_logits_diff.unwrap() < PACKED_PARITY_TOL,
            "v2 packed parity diff {} >= {PACKED_PARITY_TOL}",
            res_ckpt.verify_max_logits_diff.unwrap()
        );

        // Verify --load-packed SNNP0002 greedy generation matches --ckpt-dir --packed identically
        let mut gen_snnp = base_args(tmp.join("nonexistent_dir"));
        gen_snnp.generate = true;
        gen_snnp.load_packed = Some(snnp_path.clone());
        gen_snnp.prompt = "TerSpike".to_string();
        gen_snnp.max_tokens = 10;
        gen_snnp.temperature = 0.0;
        let res_snnp = run_generate(&gen_snnp).expect("v2 SNNP0002 load_packed must succeed");
        assert_eq!(res_snnp.generated_tokens, res_ckpt.generated_tokens);
        assert_eq!(res_snnp.full_text, res_ckpt.full_text);

        // On GPU builds, also verify --packed-gpu parity with CPU SNNP0002
        #[cfg(any(feature = "cuda", feature = "vulkan", feature = "metal"))]
        {
            let mut gen_gpu = gen_snnp.clone();
            gen_gpu.packed_gpu = true;
            let res_gpu = run_generate(&gen_gpu).expect("v2 SNNP0002 packed_gpu must succeed");
            assert_eq!(
                res_gpu.generated_tokens, res_snnp.generated_tokens,
                "v2 --packed-gpu tokens must match CPU --load-packed identically"
            );
        }

        let _ = fs::remove_dir_all(&tmp);
    }

    #[test]
    fn wsd_lr_schedule_warmup_stable_plateau_and_decay() {
        let base_lr = 1e-3;
        let min_ratio = 0.1;
        let total_steps = 1000;
        let warmup = 50;
        let decay_ratio = 0.2; // last 200 steps: 801..=1000

        // 1. Linear warmup (1..=50)
        let lr1 = scheduled_lr_with_kind(
            1,
            total_steps,
            base_lr,
            warmup,
            min_ratio,
            LrSchedule::Wsd,
            decay_ratio,
        );
        assert!((lr1 - base_lr * 0.1).abs() < 1e-12);
        let lr50 = scheduled_lr_with_kind(
            50,
            total_steps,
            base_lr,
            warmup,
            min_ratio,
            LrSchedule::Wsd,
            decay_ratio,
        );
        assert!((lr50 - base_lr).abs() < 1e-12);

        // 2. Flat stable plateau (50..=800): MUST stay identically equal to base_lr
        for s in [50usize, 51, 200, 500, 799, 800] {
            let lr = scheduled_lr_with_kind(
                s,
                total_steps,
                base_lr,
                warmup,
                min_ratio,
                LrSchedule::Wsd,
                decay_ratio,
            );
            assert!(
                (lr - base_lr).abs() < 1e-12,
                "WSD stable plateau at step {s} must equal base_lr={base_lr}, got {lr}"
            );
        }

        // 3. Final 20% decay (801..=1000): strictly decreasing down to base_lr * min_ratio
        let mut prev = base_lr;
        for s in 801..=1000 {
            let cur = scheduled_lr_with_kind(
                s,
                total_steps,
                base_lr,
                warmup,
                min_ratio,
                LrSchedule::Wsd,
                decay_ratio,
            );
            assert!(cur < prev, "WSD decay must decrease at step {s} ({cur} vs {prev})");
            prev = cur;
        }

        // Decay midpoint (step 900) == 0.5 * (base_lr + min_lr)
        let lr_mid = scheduled_lr_with_kind(
            900,
            total_steps,
            base_lr,
            warmup,
            min_ratio,
            LrSchedule::Wsd,
            decay_ratio,
        );
        let expected_mid = 0.5 * (base_lr + base_lr * min_ratio);
        assert!((lr_mid - expected_mid).abs() < 1e-12);

        // Final step reaches exact min_lr
        let lr_end = scheduled_lr_with_kind(
            1000,
            total_steps,
            base_lr,
            warmup,
            min_ratio,
            LrSchedule::Wsd,
            decay_ratio,
        );
        assert!((lr_end - base_lr * min_ratio).abs() < 1e-12);

        // Works with global `--total-steps` horizon across resume
        let resumed_stable = resolve_step_lr_with_schedule(
            1,
            600,
            200,
            Some(1000),
            base_lr,
            Some(50),
            min_ratio,
            LrSchedule::Wsd,
            0.2,
        );
        assert!((resumed_stable - base_lr).abs() < 1e-12);

        let resumed_decay_end = resolve_step_lr_with_schedule(
            200,
            1000,
            200,
            Some(1000),
            base_lr,
            Some(50),
            min_ratio,
            LrSchedule::Wsd,
            0.2,
        );
        assert!((resumed_decay_end - base_lr * min_ratio).abs() < 1e-12);
    }

    #[test]
    fn read_line_lossy_and_chat_handle_invalid_utf8_bytes_without_error() {
        // Mix valid UTF-8 Japanese, invalid CP932 / Shift-JIS bytes, CRLF, and EOF without newline
        let mut raw_stream: Vec<u8> = Vec::new();
        raw_stream.extend_from_slice("こんにちは世界\r\n".as_bytes());
        // Shift-JIS bytes for "テスト" (0x83 0x65 0x83 0x58 0x83 0x67) + stray 0xFF 0xFE + CRLF
        raw_stream.extend_from_slice(&[0x83, 0x65, 0x83, 0x58, 0x83, 0x67, 0xFF, 0xFE, b'\r', b'\n']);
        raw_stream.extend_from_slice(b"trailing_no_newline");

        let mut cursor = io::Cursor::new(raw_stream);
        let mut buf = Vec::new();

        let l1 = read_line_lossy(&mut cursor, &mut buf).expect("line 1 must succeed");
        assert_eq!(l1.as_deref(), Some("こんにちは世界"));

        let l2 = read_line_lossy(&mut cursor, &mut buf)
            .expect("invalid UTF-8 line 2 must NOT return InvalidData error")
            .expect("line 2 must be Some");
        assert!(
            l2.contains('\u{FFFD}'),
            "invalid UTF-8 bytes must decode via replacement char, got {l2:?}"
        );
        assert!(!l2.ends_with('\r') && !l2.ends_with('\n'));

        let l3 = read_line_lossy(&mut cursor, &mut buf).expect("line 3 must succeed");
        assert_eq!(l3.as_deref(), Some("trailing_no_newline"));

        let eof = read_line_lossy(&mut cursor, &mut buf).expect("EOF must return Ok(None)");
        assert_eq!(eof, None);

        // End-to-end `--chat` with non-UTF-8 bytes piped into stdin must NOT crash
        let tmp = unique_temp_dir("chat_lossy_utf8");
        let corpus_path = tmp.join("corpus.txt");
        let ckpt_dir = tmp.join("ckpt");
        fs::write(&corpus_path, "Hello world 吾輩は猫である。\n".repeat(16)).expect("write corpus");

        let mut train_args = base_args(ckpt_dir.clone());
        train_args.data = Some(corpus_path);
        train_args.steps = 1;
        run_train(&train_args).expect("quick train for chat test");

        let mut chat_args = base_args(ckpt_dir);
        chat_args.chat = true;
        chat_args.max_tokens = 4;
        chat_args.temperature = 0.0;

        let mut piped: Vec<u8> = Vec::new();
        piped.extend_from_slice(&[0x82, 0xB1, 0x82, 0xF1, 0xFF, b'\r', b'\n']); // CP932 + invalid byte
        piped.extend_from_slice(b"/quit\n");
        let mut reader = io::Cursor::new(piped);
        let mut output = Vec::new();

        let summary = run_chat_with_io(&chat_args, &mut reader, &mut output, false)
            .expect("chat must handle non-UTF-8 stdin cleanly without panicking or erroring");
        assert_eq!(summary.turns.len(), 1);
        assert!(summary.turns[0].user_input.contains('\u{FFFD}'));
        assert!(summary.state_bytes_constant);

        let _ = fs::remove_dir_all(&tmp);
    }

    #[test]
    fn diagnose_decay_cli_works_with_ckpt_dir_and_load_packed_and_writes_json() {
        let tmp = unique_temp_dir("diagnose_decay");
        let corpus_path = tmp.join("corpus.txt");
        let ckpt_dir = tmp.join("ckpt");
        let snnp_path = tmp.join("model.snnp");
        let json_path = tmp.join("decay_report.json");

        fs::write(&corpus_path, "Spiking-RWKV multiscale decay diagnostic test!\n".repeat(16))
            .expect("write corpus");

        let mut train_args = base_args(ckpt_dir.clone());
        train_args.data = Some(corpus_path);
        train_args.d_model = Some(32);
        train_args.n_layers = Some(2);
        train_args.steps = 2;
        train_args.export_packed = Some(snnp_path.clone());
        run_train(&train_args).expect("train for diagnose-decay test");

        // 1. Diagnose via --ckpt-dir + --diagnose-json
        let mut diag_ckpt = base_args(ckpt_dir);
        diag_ckpt.diagnose_decay = true;
        diag_ckpt.diagnose_json = Some(json_path.clone());
        let rep_ckpt = run_diagnose_decay(&diag_ckpt).expect("diagnose-decay from ckpt-dir");
        assert_eq!(rep_ckpt.n_layers, 2);
        assert_eq!(rep_ckpt.d_model, 32);
        assert_eq!(rep_ckpt.layers.len(), 2);
        assert!(json_path.exists());

        let parsed_json: DecayDiagnosticsReport =
            serde_json::from_str(&fs::read_to_string(&json_path).unwrap()).unwrap();
        assert_eq!(parsed_json, rep_ckpt);

        // 2. Diagnose via --load-packed .snnp must match --ckpt-dir identically
        let mut diag_snnp = base_args(tmp.join("nonexistent_dir"));
        diag_snnp.diagnose_decay = true;
        diag_snnp.load_packed = Some(snnp_path);
        let rep_snnp = run_diagnose_decay(&diag_snnp).expect("diagnose-decay from load-packed");
        assert_eq!(rep_snnp, rep_ckpt);

        let _ = fs::remove_dir_all(&tmp);
    }

    #[test]
    fn grad_checkpoint_end_to_end_training_matches_standard_and_persists_config() {
        let tmp = unique_temp_dir("grad_ckpt_e2e");
        let corpus_path = tmp.join("corpus.txt");
        let ckpt_init = tmp.join("ckpt_init");
        let ckpt_std = tmp.join("ckpt_std");
        let ckpt_gc = tmp.join("ckpt_gc");

        let corpus = "Gradient checkpointing verification for 500M scale Spiking-RWKV! 吾輩は猫である。\n"
            .repeat(16);
        fs::write(&corpus_path, &corpus).expect("write corpus");

        // Save a shared initial checkpoint so both runs start from bit-identical weights
        // even when other cargo tests run concurrently and mutate Burn's global RNG.
        let mut init_args = base_args(ckpt_init.clone());
        init_args.data = Some(corpus_path.clone());
        init_args.steps = 1;
        init_args.n_layers = Some(2);
        run_train(&init_args).expect("initial checkpoint save must succeed");

        let mut args_std = base_args(ckpt_std);
        args_std.data = Some(corpus_path.clone());
        args_std.finetune = Some(ckpt_init.clone());
        args_std.steps = 3;
        args_std.n_layers = Some(2);
        args_std.grad_accum = 2;
        args_std.lr_schedule = LrSchedule::Wsd;
        args_std.wsd_decay_ratio = 0.34;
        args_std.grad_checkpoint = false;

        let mut args_gc = args_std.clone();
        args_gc.ckpt_dir = ckpt_gc.clone();
        args_gc.grad_checkpoint = true;

        let sum_std = run_train(&args_std).expect("standard training must succeed");
        let sum_gc = run_train(&args_gc).expect("grad-checkpoint training must succeed");

        assert!(
            (sum_std.final_train_loss - sum_gc.final_train_loss).abs() < 1e-4,
            "train loss mismatch: std={} gc={}",
            sum_std.final_train_loss,
            sum_gc.final_train_loss
        );
        if let (Some(vs), Some(vg)) = (sum_std.final_val_loss, sum_gc.final_val_loss) {
            assert!(
                (vs - vg).abs() < 1e-4,
                "val loss mismatch: std={} gc={}",
                vs,
                vg
            );
        }

        let saved_cfg = load_checkpoint_config(&ckpt_gc).expect("load gc config.json");
        assert!(saved_cfg.model.grad_checkpoint);

        let _ = fs::remove_dir_all(&tmp);
    }

    #[test]
    fn grpo_rlvr_training_with_obs_mask_kl_and_guardrail() {
        let tmp = unique_temp_dir("grpo_rlvr");
        let corpus_path = tmp.join("corpus.txt");
        let grpo_path = tmp.join("grpo.jsonl");
        let ref_dir = tmp.join("ref_ckpt");
        let out_dir = tmp.join("grpo_ckpt");

        fs::write(&corpus_path, "Compute 6 * 7 = 42. <|think|>6*7=42<|/think|> 42\n".repeat(16))
            .expect("write corpus");

        let mut pre_args = base_args(ref_dir.clone());
        pre_args.data = Some(corpus_path);
        pre_args.steps = 1;
        run_train(&pre_args).expect("init ref checkpoint");

        let grpo_jsonl = serde_json::json!({
            "user": "What is 6 * 7?",
            "expected_answer": "42",
            "responses": [
                {"text": "<|think|>\n<|call|>\ncalc\n6*7\n</|call|><|obs|>\n42\n</|obs|>\n<|/think|>\n42", "reward": 1.0},
                {"text": "<|think|>\nGuess 41\n<|/think|>\n41", "reward": 0.0},
                {"text": "<|think|>\n6*7=42\n<|/think|>\n42"},
                {"text": "99"}
            ]
        })
        .to_string()
            + "\n";
        fs::write(&grpo_path, grpo_jsonl).expect("write grpo jsonl");

        let mut grpo_args = base_args(out_dir.clone());
        grpo_args.grpo = true;
        grpo_args.grpo_data = Some(grpo_path);
        grpo_args.finetune = Some(ref_dir);
        grpo_args.steps = 2;
        grpo_args.seq_len = Some(64);
        grpo_args.lr = 1e-4;
        grpo_args.grpo_group_size = 4;
        grpo_args.grpo_kl_beta = 0.04;
        grpo_args.grpo_clip_eps = 0.2;
        grpo_args.grad_checkpoint = true;

        let summary = run_grpo(&grpo_args).expect("GRPO run must succeed");
        assert_eq!(summary.steps_completed, 2);
        assert!(summary.final_loss.is_finite());
        assert!(summary.final_mean_kl.is_finite() && summary.final_mean_kl >= 0.0);
        assert!(summary.final_mean_reward > 0.4);
        assert!(out_dir.join(WEIGHTS_FILENAME).exists());
        assert!(out_dir.join(CONFIG_FILENAME).exists());

        let _ = fs::remove_dir_all(&tmp);
    }

    #[test]
    fn knowledge_distillation_logit_kl_and_hidden_mse_training() {
        let tmp = unique_temp_dir("kd_train");
        let corpus_path = tmp.join("corpus.txt");
        let teacher_dir = tmp.join("teacher_ckpt");
        let student_dir = tmp.join("student_ckpt");

        fs::write(&corpus_path, "Knowledge distillation from dense RWKV teacher to BitNet student!\n".repeat(16))
            .expect("write corpus");

        // 1. Train a dense RWKV teacher (`--dense-rwkv`)
        let mut t_args = base_args(teacher_dir.clone());
        t_args.data = Some(corpus_path.clone());
        t_args.dense_rwkv = true;
        t_args.steps = 2;
        t_args.d_model = Some(16);
        t_args.n_layers = Some(2);
        run_train(&t_args).expect("dense teacher train must succeed");
        assert!(load_checkpoint_config(&teacher_dir).unwrap().model.use_dense_baseline);

        // 2. Distill into a Spiking-RWKV × BitNet student with logit KL + hidden MSE + grad_checkpoint
        let mut s_args = base_args(student_dir.clone());
        s_args.data = Some(corpus_path);
        s_args.steps = 2;
        s_args.d_model = Some(16);
        s_args.n_layers = Some(1);
        s_args.kd_teacher = Some(teacher_dir);
        s_args.kd_alpha = 0.5;
        s_args.kd_temp = 2.0;
        s_args.kd_hidden_weight = 0.25;
        s_args.grad_checkpoint = true;

        let summary = run_train(&s_args).expect("KD student training must succeed");
        assert_eq!(summary.steps_completed, 2);
        assert!(summary.final_train_loss.is_finite());
        assert!(student_dir.join(WEIGHTS_FILENAME).exists());

        // Verify KD helper losses return exact 0.0 when student == teacher
        let device = select_inference_device().0;
        let z = Tensor::<3>::from_data(TensorData::new(vec![0.5f32, -0.2, 1.3, 0.1, 0.9, -0.4], [1, 2, 3]), &device);
        let kl0 = kd_kl_divergence_loss(z.clone(), z.clone(), None, 2.0).into_scalar::<f32>();
        let mse0 = kd_hidden_mse_loss(z.clone(), z, None).into_scalar::<f32>();
        assert!(kl0 < 1e-5, "identical logits must give KL ~ 0, got {kl0}");
        assert!(mse0 < 1e-6, "identical hiddens must give MSE ~ 0, got {mse0}");

        let _ = fs::remove_dir_all(&tmp);
    }

    #[test]
    fn export_hf_bundle_writes_snnp_config_tokenizer_decay_and_readme() {
        let tmp = unique_temp_dir("export_hf");
        let corpus_path = tmp.join("corpus.txt");
        let tok_path = tmp.join("v2_bpe.json");
        let ckpt_dir = tmp.join("ckpt");
        let hf_dir = tmp.join("hf_bundle");

        fs::write(&corpus_path, "TerSpike Hugging Face release exporter test! 吾輩は猫である。\n".repeat(30))
            .expect("write corpus");
        crate::data::train_bpe_tokenizer(&corpus_path, 320, 2, &tok_path).expect("train bpe");

        let mut train_args = base_args(ckpt_dir.clone());
        train_args.data = Some(corpus_path);
        train_args.tokenizer = Some(tok_path);
        train_args.steps = 2;
        train_args.d_model = Some(16);
        train_args.n_layers = Some(2);
        train_args.bitlinear_all = Some(true);
        train_args.tie_embeddings = Some(true);
        run_train(&train_args).expect("train for HF export");

        let mut hf_args = base_args(ckpt_dir);
        hf_args.export_hf = Some(hf_dir.clone());
        let summary = run_export_hf(&hf_args).expect("HF export must succeed");

        assert!(summary.model_snnp_path.exists());
        assert!(summary.config_json_path.exists());
        assert!(summary.tokenizer_json_path.as_ref().is_some_and(|p| p.exists()));
        assert!(summary.decay_diagnostics_path.exists());
        assert!(summary.readme_path.exists());

        let readme = fs::read_to_string(&summary.readme_path).expect("read README.md");
        assert!(readme.starts_with("---\n"));
        assert!(readme.contains("spiking-neural-network"));
        assert!(readme.contains("snn-cli --chat --load-packed model.snnp --tokenizer tokenizer.json"));
        assert!(readme.contains("snn-harness --load-packed model.snnp --tokenizer tokenizer.json"));

        // Verify exported model.snnp loads cleanly
        let reloaded = PackedSpikingRwkv::load_packed(&summary.model_snnp_path)
            .expect("reload exported HF model.snnp");
        assert_eq!(reloaded.config().d_model, 16);
        assert!(reloaded.config().tie_embeddings);

        let _ = fs::remove_dir_all(&tmp);
    }

    #[test]
    fn bipolar_cli_flag_trains_exports_snnp_and_matches_packed_inference() {
        let tmp = unique_temp_dir("bipolar_cli");
        let corpus_path = tmp.join("corpus.txt");
        let ckpt_dir = tmp.join("ckpt_bipolar");
        let snnp_path = tmp.join("bipolar.snnp");

        fs::write(&corpus_path, "Bipolar {-1, 0, +1} Spiking-RWKV x BitNet b1.58!\n".repeat(16))
            .expect("write corpus");

        let mut train_args = base_args(ckpt_dir.clone());
        train_args.data = Some(corpus_path);
        train_args.steps = 2;
        train_args.bipolar = true;
        train_args.bitlinear_all = Some(true);
        train_args.export_packed = Some(snnp_path.clone());
        let sum = run_train(&train_args).expect("bipolar training must succeed");
        assert!(sum.final_train_loss.is_finite());
        assert!(load_checkpoint_config(&ckpt_dir).unwrap().model.lif.bipolar);
        assert!(snnp_path.exists());

        let mut gen_args = base_args(ckpt_dir);
        gen_args.generate = true;
        gen_args.packed = true;
        gen_args.verify_packed = true;
        gen_args.prompt = "Bipolar".to_string();
        gen_args.max_tokens = 8;
        gen_args.temperature = 0.0;
        let gen_res = run_generate(&gen_args).expect("bipolar packed verify must succeed");
        assert_eq!(gen_res.verify_matched_tokens, Some((8, 8)));
        assert!(
            gen_res.verify_max_logits_diff.unwrap() < PACKED_PARITY_TOL,
            "bipolar packed diff {} >= {PACKED_PARITY_TOL}",
            gen_res.verify_max_logits_diff.unwrap()
        );

        let _ = fs::remove_dir_all(&tmp);
    }

    #[test]
    fn anchored_decay_finetune_migrates_legacy_ckpt_and_exports_snnp() {
        let tmp = unique_temp_dir("anchored_decay_cli");
        let corpus_path = tmp.join("corpus.txt");
        let legacy_dir = tmp.join("ckpt_legacy");
        let migrated_dir = tmp.join("ckpt_migrated");
        let snnp_path = tmp.join("migrated.snnp");

        fs::write(
            &corpus_path,
            "Fixed-Anchor Multiscale Decay protects 170-token RWKV channels under AdamW!\n"
                .repeat(16),
        )
        .expect("write corpus");

        // 1. Train a legacy checkpoint (anchored_decay = false) with dynamic_decay + bitlinear_all
        let mut legacy_args = base_args(legacy_dir.clone());
        legacy_args.data = Some(corpus_path.clone());
        legacy_args.d_model = Some(32);
        legacy_args.n_layers = Some(2);
        legacy_args.steps = 2;
        legacy_args.dynamic_decay = Some(true);
        legacy_args.decay_lora_rank = Some(8);
        legacy_args.bitlinear_all = Some(true);
        legacy_args.tie_embeddings = Some(true);
        legacy_args.anchored_decay = Some(false);
        run_train(&legacy_args).expect("legacy train must succeed");

        let legacy_cfg = load_checkpoint_config(&legacy_dir).expect("load legacy config.json");
        assert!(!legacy_cfg.model.anchored_decay);

        // 2. Migrate via --finetune <legacy_dir> --anchored-decay and export .snnp
        let mut ft_args = base_args(migrated_dir.clone());
        ft_args.data = Some(corpus_path.clone());
        ft_args.finetune = Some(legacy_dir.clone());
        ft_args.steps = 2;
        ft_args.anchored_decay = Some(true);
        ft_args.export_packed = Some(snnp_path.clone());
        let ft_summary = run_train(&ft_args).expect("anchored-decay finetune migration must succeed");
        assert!(ft_summary.final_train_loss.is_finite());

        let migrated_cfg =
            load_checkpoint_config(&migrated_dir).expect("load migrated config.json");
        assert!(migrated_cfg.model.anchored_decay);
        assert!(migrated_cfg.model.use_dynamic_decay);
        assert!(snnp_path.exists());

        let reloaded_snnp =
            PackedSpikingRwkv::load_packed(&snnp_path).expect("reload migrated .snnp");
        assert!(reloaded_snnp.config().anchored_decay);

        // 3. --diagnose-decay must work on both Safetensors ckpt_dir and .snnp and match identically
        let mut diag_ckpt = base_args(migrated_dir.clone());
        diag_ckpt.diagnose_decay = true;
        let rep_ckpt = run_diagnose_decay(&diag_ckpt).expect("diagnose-decay on migrated ckpt");

        let mut diag_snnp = base_args(tmp.join("nonexistent_dir"));
        diag_snnp.diagnose_decay = true;
        diag_snnp.load_packed = Some(snnp_path);
        let rep_snnp = run_diagnose_decay(&diag_snnp).expect("diagnose-decay on migrated snnp");
        assert_eq!(rep_ckpt, rep_snnp);
        assert!(
            rep_ckpt.overall_max_half_life > 100.0,
            "expected preserved long-range half-life, got {}",
            rep_ckpt.overall_max_half_life
        );

        // 4. --generate --packed --verify-packed parity on migrated checkpoint
        let mut gen_args = base_args(migrated_dir);
        gen_args.generate = true;
        gen_args.packed = true;
        gen_args.verify_packed = true;
        gen_args.prompt = "Fixed-Anchor".to_string();
        gen_args.max_tokens = 8;
        gen_args.temperature = 0.0;
        let gen_res = run_generate(&gen_args).expect("migrated packed verify must succeed");
        assert_eq!(gen_res.verify_matched_tokens, Some((8, 8)));
        assert!(
            gen_res.verify_max_logits_diff.unwrap() < PACKED_PARITY_TOL,
            "migrated packed diff {} >= {PACKED_PARITY_TOL}",
            gen_res.verify_max_logits_diff.unwrap()
        );

        // 5. --resume --anchored-decay also migrates legacy checkpoint in place
        let mut resume_args = base_args(legacy_dir.clone());
        resume_args.data = Some(corpus_path);
        resume_args.resume = true;
        resume_args.steps = 2;
        resume_args.anchored_decay = Some(true);
        let res_sum = run_train(&resume_args).expect("anchored-decay resume migration must succeed");
        assert_eq!(res_sum.steps_completed, 4);
        assert!(
            load_checkpoint_config(&legacy_dir)
                .expect("load resumed config")
                .model
                .anchored_decay
        );

        let _ = fs::remove_dir_all(&tmp);
    }

    #[test]
    fn bf16_cli_resume_and_finetune_from_fp32_checkpoint_side_by_side_parity() {
        let tmp = unique_temp_dir("bf16_resume_parity");
        let fp32_base_dir = tmp.join("ckpt_fp32_base");
        let resume_fp32_dir = tmp.join("ckpt_resume_fp32");
        let resume_bf16_dir = tmp.join("ckpt_resume_bf16");
        let finetune_bf16_dir = tmp.join("ckpt_finetune_bf16");
        let sft_bf16_dir = tmp.join("ckpt_sft_bf16");
        let grpo_bf16_dir = tmp.join("ckpt_grpo_bf16");
        let kd_bf16_dir = tmp.join("ckpt_kd_bf16");

        let corpus_path = tmp.join("corpus.txt");
        fs::write(
            &corpus_path,
            "BF16 mixed precision autocast keeps BitNet STE master weights and multiscale decay in FP32!\n"
                .repeat(24),
        )
        .expect("write corpus");

        // 0. Reject mutually exclusive --bf16 + --precision fp32
        let mut bad_args = base_args(tmp.join("bad"));
        bad_args.bf16 = true;
        bad_args.precision = Some(CliPrecision::Fp32);
        assert!(resolve_precision_override(&bad_args).is_err());

        // 1. Train initial FP32 checkpoint with --bitlinear-all --dynamic-decay --anchored-decay --tie-embeddings
        let mut init_args = base_args(fp32_base_dir.clone());
        init_args.data = Some(corpus_path.clone());
        init_args.d_model = Some(32);
        init_args.n_layers = Some(2);
        init_args.ffn_mult = Some(2);
        init_args.steps = 4;
        init_args.eval_every = 2;
        init_args.eval_batches = 2;
        init_args.save_every = 4;
        init_args.lr = 3e-3;
        init_args.bitlinear_all = Some(true);
        init_args.dynamic_decay = Some(true);
        init_args.decay_lora_rank = Some(8);
        init_args.anchored_decay = Some(true);
        init_args.tie_embeddings = Some(true);
        init_args.seed = 2026;
        let init_sum = run_train(&init_args).expect("initial FP32 train must succeed");
        assert!(init_sum.final_train_loss.is_finite());
        assert!(!load_checkpoint_config(&fp32_base_dir).unwrap().model.mixed_precision_bf16);

        // Duplicate FP32 base checkpoint to two clean directories for exact side-by-side resume
        let copy_ckpt = |src: &Path, dst: &Path| {
            fs::create_dir_all(dst).expect("create dst dir");
            for fname in [WEIGHTS_FILENAME, CONFIG_FILENAME, TRAINER_STATE_FILENAME] {
                if src.join(fname).exists() {
                    fs::copy(src.join(fname), dst.join(fname)).expect("copy ckpt file");
                }
            }
        };
        copy_ckpt(&fp32_base_dir, &resume_fp32_dir);
        copy_ckpt(&fp32_base_dir, &resume_bf16_dir);

        // 2. Resume 8 steps on identical batches/seed: FP32 vs --bf16
        let mut res_fp32_args = init_args.clone();
        res_fp32_args.ckpt_dir = resume_fp32_dir.clone();
        res_fp32_args.resume = true;
        res_fp32_args.steps = 8;
        res_fp32_args.eval_every = 2;
        res_fp32_args.save_every = 8;
        let sum_fp32 = run_train(&res_fp32_args).expect("FP32 resume must succeed");

        let mut res_bf16_args = res_fp32_args.clone();
        res_bf16_args.ckpt_dir = resume_bf16_dir.clone();
        res_bf16_args.bf16 = true;
        let sum_bf16 = run_train(&res_bf16_args).expect("BF16 resume from FP32 ckpt must succeed");

        assert!(
            load_checkpoint_config(&resume_bf16_dir)
                .unwrap()
                .model
                .mixed_precision_bf16
        );
        let val_fp32 = sum_fp32.final_val_loss.expect("fp32 val_loss");
        let val_bf16 = sum_bf16.final_val_loss.expect("bf16 val_loss");
        eprintln!(
            "[BF16_PARITY_REPORT] resume_8steps | FP32: train_loss={:.4} val_loss={:.4} fire={:.2}% w_zero={:.2}% eff_ops={:.2}% | BF16: train_loss={:.4} val_loss={:.4} fire={:.2}% w_zero={:.2}% eff_ops={:.2}%",
            sum_fp32.final_train_loss,
            val_fp32,
            sum_fp32.final_fire_rate * 100.0,
            sum_fp32.final_w_zero * 100.0,
            sum_fp32.final_eff_ops * 100.0,
            sum_bf16.final_train_loss,
            val_bf16,
            sum_bf16.final_fire_rate * 100.0,
            sum_bf16.final_w_zero * 100.0,
            sum_bf16.final_eff_ops * 100.0,
        );
        assert!(val_bf16.is_finite());
        assert!(
            (val_fp32 - val_bf16).abs() < 0.15,
            "FP32 vs BF16 val_loss diverged after 8 resume steps: fp32={val_fp32:.4} bf16={val_bf16:.4}"
        );
        assert!(
            (sum_fp32.final_fire_rate - sum_bf16.final_fire_rate).abs() < 0.05,
            "FP32 vs BF16 fire rate diverged: fp32={:.4} bf16={:.4}",
            sum_fp32.final_fire_rate,
            sum_bf16.final_fire_rate
        );
        assert!(
            (sum_fp32.final_w_zero - sum_bf16.final_w_zero).abs() < 0.05,
            "FP32 vs BF16 w_zero diverged: fp32={:.4} bf16={:.4}",
            sum_fp32.final_w_zero,
            sum_bf16.final_w_zero
        );

        // 3. --finetune from FP32 checkpoint with --precision bf16 + --grad-checkpoint
        let mut ft_args = init_args.clone();
        ft_args.ckpt_dir = finetune_bf16_dir.clone();
        ft_args.finetune = Some(fp32_base_dir.clone());
        ft_args.steps = 6;
        ft_args.eval_every = 2;
        ft_args.save_every = 6;
        ft_args.grad_checkpoint = true;
        ft_args.precision = Some(CliPrecision::Bf16);
        let ft_sum = run_train(&ft_args).expect("BF16 finetune + grad_checkpoint must succeed");
        assert!(ft_sum.final_train_loss.is_finite());
        let ft_val = ft_sum.final_val_loss.expect("finetune val_loss");
        assert!(ft_val.is_finite());
        eprintln!(
            "[BF16_PARITY_REPORT] finetune_gc_6steps | BF16+GC: train_loss={:.4} val_loss={:.4} fire={:.2}% w_zero={:.2}% eff_ops={:.2}%",
            ft_sum.final_train_loss,
            ft_val,
            ft_sum.final_fire_rate * 100.0,
            ft_sum.final_w_zero * 100.0,
            ft_sum.final_eff_ops * 100.0,
        );

        // 4. --generate --packed --verify-packed on BF16-trained checkpoint must still verify exact parity
        let mut gen_args = base_args(resume_bf16_dir.clone());
        gen_args.generate = true;
        gen_args.packed = true;
        gen_args.verify_packed = true;
        gen_args.prompt = "BF16".to_string();
        gen_args.max_tokens = 8;
        gen_args.temperature = 0.0;
        let gen_res = run_generate(&gen_args).expect("verify-packed on BF16 ckpt must succeed");
        assert_eq!(gen_res.verify_matched_tokens, Some((8, 8)));
        assert!(gen_res.verify_max_logits_diff.unwrap() < PACKED_PARITY_TOL);

        // 5. Verify --bf16 works across --sft, --grpo, and --kd-teacher!
        let sft_path = tmp.join("sft.jsonl");
        fs::write(
            &sft_path,
            "{\"user\":\"2+2?\",\"assistant\":\"4\"}\n{\"user\":\"3+3?\",\"assistant\":\"6\"}\n{\"user\":\"4+4?\",\"assistant\":\"8\"}\n{\"user\":\"5+5?\",\"assistant\":\"10\"}\n",
        )
        .expect("write sft jsonl");
        let mut sft_args = base_args(sft_bf16_dir.clone());
        sft_args.sft = true;
        sft_args.sft_data = Some(sft_path);
        sft_args.finetune = Some(fp32_base_dir.clone());
        sft_args.seq_len = Some(48);
        sft_args.steps = 2;
        sft_args.bf16 = true;
        sft_args.grad_checkpoint = true;
        let sft_sum = run_train(&sft_args).expect("SFT --bf16 --grad-checkpoint must succeed");
        assert!(sft_sum.final_train_loss.is_finite() && sft_sum.final_train_loss > 0.0);

        let grpo_path = tmp.join("grpo.jsonl");
        fs::write(
            &grpo_path,
            "{\"user\":\"2+2?\",\"expected_answer\":\"4\",\"responses\":[{\"text\":\"4\",\"reward\":1.0},{\"text\":\"5\",\"reward\":0.0}]}\n",
        )
        .expect("write grpo jsonl");
        let mut grpo_args = base_args(grpo_bf16_dir.clone());
        grpo_args.grpo = true;
        grpo_args.grpo_data = Some(grpo_path);
        grpo_args.finetune = Some(fp32_base_dir.clone());
        grpo_args.seq_len = Some(48);
        grpo_args.grpo_group_size = 2;
        grpo_args.steps = 2;
        grpo_args.bf16 = true;
        let grpo_sum = run_grpo(&grpo_args).expect("GRPO --bf16 must succeed");
        assert!(grpo_sum.final_loss.is_finite());

        let mut kd_args = init_args.clone();
        kd_args.ckpt_dir = kd_bf16_dir;
        kd_args.kd_teacher = Some(fp32_base_dir);
        kd_args.kd_hidden_weight = 0.1;
        kd_args.steps = 2;
        kd_args.bf16 = true;
        kd_args.grad_checkpoint = true;
        let kd_sum = run_train(&kd_args).expect("KD --bf16 --grad-checkpoint must succeed");
        assert!(kd_sum.final_train_loss.is_finite());

        let _ = fs::remove_dir_all(&tmp);
    }

    #[test]
    fn cli_salience_flags_parsing() {
        // Default: --auto-salience enabled, --show-salience disabled.
        let default_args = CliArgs::try_parse_from(["snn-cli", "--chat"]).unwrap();
        assert!(default_args.auto_salience_enabled());
        assert!(!default_args.show_salience);

        // Explicit --auto-salience + --show-salience.
        let explicit_on =
            CliArgs::try_parse_from(["snn-cli", "--chat", "--auto-salience", "--show-salience"])
                .unwrap();
        assert!(explicit_on.auto_salience_enabled());
        assert!(explicit_on.show_salience);

        // --no-auto-salience disables auto-pinning.
        let disabled =
            CliArgs::try_parse_from(["snn-cli", "--chat", "--no-auto-salience"]).unwrap();
        assert!(!disabled.auto_salience_enabled());

        // --auto-salience=false also disables auto-pinning.
        let disabled_eq =
            CliArgs::try_parse_from(["snn-cli", "--chat", "--auto-salience=false"]).unwrap();
        assert!(!disabled_eq.auto_salience_enabled());

        // Last-flag-wins override order.
        let re_enabled = CliArgs::try_parse_from([
            "snn-cli",
            "--chat",
            "--no-auto-salience",
            "--auto-salience",
        ])
        .unwrap();
        assert!(re_enabled.auto_salience_enabled());

        let re_disabled = CliArgs::try_parse_from([
            "snn-cli",
            "--chat",
            "--auto-salience",
            "--no-auto-salience",
        ])
        .unwrap();
        assert!(!re_disabled.auto_salience_enabled());
    }

    #[test]
    fn chat_salience_prefill_preserves_l1_across_reset_and_supports_mem_query() {
        use snn_harness::memory::L1_SOURCE_AUTO_SALIENCE;
        use snn_harness::salience::SalienceAxis;

        let tmp = unique_temp_dir("chat_salience_l1");
        let corpus_path = tmp.join("corpus.txt");
        let ckpt_dir = tmp.join("ckpt");
        let snnp_path = tmp.join("model.snnp");

        fs::write(
            &corpus_path,
            "Spiking-RWKV BitNet semantic salience prefill test corpus.\n".repeat(16),
        )
        .expect("write corpus");

        let mut train_args = base_args(ckpt_dir.clone());
        train_args.data = Some(corpus_path);
        train_args.steps = 2;
        train_args.export_packed = Some(snnp_path.clone());
        run_train(&train_args).expect("train tiny model for chat salience test");

        // Prepare session MemoryStore and pin an auto_salience UUID span (simulating high-surprisal prefill),
        // then run live `--chat --show-salience`, `/reset`, and `/mem <uuid>` / `/mem_get <uuid>`.
        let target_uuid = "7f3c9a12-8b4e-4d91-a2f0-c61e5b80d49a";
        let mut memory = MemoryStore::open_in_memory().unwrap();
        let uuid_tokens: Vec<u32> = target_uuid.as_bytes().iter().map(|&b| b as u32).collect();
        let pinned = memory
            .pin_salience_spans(
                &[SalienceSpan {
                    start: 0,
                    end: uuid_tokens.len(),
                    score: 16.5,
                    axis: SalienceAxis::Micro,
                }],
                &uuid_tokens,
                |ids| {
                    let bytes: Vec<u8> = ids.iter().filter_map(|&x| u8::try_from(x).ok()).collect();
                    String::from_utf8_lossy(&bytes).into_owned()
                },
            )
            .unwrap();
        assert_eq!(pinned.len(), 1);
        assert_eq!(pinned[0].source, L1_SOURCE_AUTO_SALIENCE);
        assert!(memory.l2_list().unwrap().is_empty());

        let mut chat_args = base_args(ckpt_dir.clone());
        chat_args.chat = true;
        chat_args.load_packed = Some(snnp_path.clone());
        chat_args.max_tokens = 6;
        chat_args.temperature = 0.0;
        chat_args.show_salience = true;

        let script = format!(
            "Telemetry log with UUID {target_uuid} in context\n\
             /reset\n\
             /mem {target_uuid}\n\
             /mem_put user_flag | keep_me_after_reset\n\
             /reset\n\
             /mem_get user_flag\n\
             /quit\n"
        );
        let mut reader = io::Cursor::new(script.as_bytes());
        let mut output = Vec::new();
        let summary = run_chat_with_memory_and_io(
            &chat_args,
            &mut memory,
            &mut reader,
            &mut output,
            false,
        )
        .expect("chat with salience + /reset + /mem must succeed");

        assert_eq!(summary.turns.len(), 1);
        assert_eq!(summary.resets, 2);
        assert!(summary.state_bytes_constant);
        assert!(
            summary
                .l1_entries
                .iter()
                .any(|e| e.source == L1_SOURCE_AUTO_SALIENCE && e.content == target_uuid)
        );
        assert!(
            summary
                .l1_entries
                .iter()
                .any(|e| e.source == L1_SOURCE_USER && e.content == "keep_me_after_reset")
        );
        // Anti-poisoning: L2 stays untouched!
        assert!(memory.l2_list().unwrap().is_empty());

        let out_str = String::from_utf8(output).expect("utf8 chat output");
        assert!(out_str.contains("auto_salience=true"));
        assert!(out_str.contains("[salience]"));
        assert!(out_str.contains("[state reset | state_o1_bytes="));
        assert!(out_str.contains("[L1|auto_salience]"));
        assert!(out_str.contains(target_uuid));
        assert!(out_str.contains("[L1|user] user_flag: keep_me_after_reset"));

        // Verify `--show-salience=false` (default) emits NO `[salience]` lines (eval_benchmark.py compatibility).
        let mut quiet_args = chat_args.clone();
        quiet_args.show_salience = false;
        let mut reader_q = io::Cursor::new(b"hello\n/quit\n".as_slice());
        let mut out_q = Vec::new();
        run_chat_with_io(&quiet_args, &mut reader_q, &mut out_q, false)
            .expect("quiet chat must succeed");
        let quiet_str = String::from_utf8(out_q).unwrap();
        assert!(!quiet_str.contains("[salience]"));

        // Verify `--generate --show-salience` and `--generate --no-auto-salience` both run cleanly.
        let mut gen_args = base_args(ckpt_dir);
        gen_args.generate = true;
        gen_args.load_packed = Some(snnp_path);
        gen_args.prompt = format!("Check UUID {target_uuid}");
        gen_args.max_tokens = 4;
        gen_args.show_salience = true;
        let _gen_on = run_generate(&gen_args).expect("generate with --show-salience must succeed");

        gen_args.no_auto_salience = true;
        gen_args.show_salience = false;
        let gen_off =
            run_generate(&gen_args).expect("generate with --no-auto-salience must succeed");
        assert!(gen_off.salience_spans.is_empty());
        assert!(gen_off.l1_pinned_entries.is_empty());

        let _ = fs::remove_dir_all(&tmp);
    }

    #[test]
    fn cli_preset_parsing_override_precedence_and_train_bin_alias() {
        // 1. Bare `--preset 500m --dry-run-vram` applies official v2 defaults
        let bare_500m =
            CliArgs::try_parse_from(["snn-cli", "--preset", "500m", "--dry-run-vram"]).unwrap();
        assert_eq!(bare_500m.preset, Some(ModelPreset::P500m));
        assert!(bare_500m.dry_run_vram);
        assert_eq!(bare_500m.resolved_d_model(), 1280);
        assert_eq!(bare_500m.resolved_n_layers(), 22);
        assert_eq!(bare_500m.resolved_ffn_mult(), 4);
        assert_eq!(bare_500m.resolved_decay_lora_rank(), 64);
        assert_eq!(bare_500m.resolved_max_spike_level(), 2);
        assert_eq!(bare_500m.resolved_dry_run_vocab_size().unwrap(), 16384);
        assert!(bare_500m.resolved_bitlinear_all());
        assert!(bare_500m.resolved_dynamic_decay());
        assert!(bare_500m.resolved_anchored_decay());
        assert!(bare_500m.resolved_tie_embeddings());

        // 2. Explicit CLI flags ALWAYS override preset values (including setting d_model=256!)
        let overridden = CliArgs::try_parse_from([
            "snn-cli",
            "--preset",
            "3B",
            "--d-model",
            "256",
            "--n-layers",
            "6",
            "--ffn-mult",
            "2",
            "--decay-lora-rank",
            "32",
            "--vocab-size",
            "8192",
            "--max-spike-level",
            "1",
            "--batch-size",
            "2",
            "--seq-len",
            "512",
            "--no-tie-embeddings",
            "--dynamic-decay=false",
            "--no-anchored-decay",
            "--no-bitlinear-all",
            "--bf16",
            "--grad-checkpoint",
            "--dry-run-vram",
        ])
        .unwrap();
        assert_eq!(overridden.preset, Some(ModelPreset::P3b));
        assert_eq!(overridden.resolved_d_model(), 256);
        assert_eq!(overridden.resolved_n_layers(), 6);
        assert_eq!(overridden.resolved_ffn_mult(), 2);
        assert_eq!(overridden.resolved_decay_lora_rank(), 32);
        assert_eq!(overridden.resolved_dry_run_vocab_size().unwrap(), 8192);
        assert_eq!(overridden.resolved_max_spike_level(), 1);
        assert_eq!(overridden.resolved_batch_size(), 2);
        assert_eq!(overridden.resolved_seq_len(), 512);
        assert!(!overridden.resolved_tie_embeddings());
        assert!(!overridden.resolved_dynamic_decay());
        assert!(!overridden.resolved_anchored_decay());
        assert!(!overridden.resolved_bitlinear_all());
        assert!(overridden.bf16);
        assert!(overridden.grad_checkpoint);

        // 3. Explicit v2 flags alongside `--preset` are accepted idempotently
        let explicit_3b = CliArgs::try_parse_from([
            "snn-cli",
            "--preset",
            "3b",
            "--bf16",
            "--grad-checkpoint",
            "--bitlinear-all",
            "--dynamic-decay",
            "--anchored-decay",
            "--tie-embeddings",
            "--dry-run-vram",
        ])
        .unwrap();
        let est_3b = run_dry_run_vram(&explicit_3b).expect("3b dry-run-vram must succeed");
        assert_eq!(est_3b.config.d_model, 2560);
        assert_eq!(est_3b.config.n_layers, 34);
        assert_eq!(est_3b.config.decay_lora_rank, 128);
        assert!(est_3b.config.mixed_precision_bf16);
        assert!(est_3b.config.grad_checkpoint);
        assert!(est_3b.config.tie_embeddings);
        assert!(est_3b.params.total_params >= 2_800_000_000);
        assert!(est_3b.params.total_params <= 3_100_000_000);

        // 4. Without `--preset`, legacy defaults are 100% preserved
        let legacy = CliArgs::try_parse_from(["snn-cli", "--dry-run-vram"]).unwrap();
        assert_eq!(legacy.preset, None);
        assert_eq!(legacy.resolved_d_model(), 256);
        assert_eq!(legacy.resolved_n_layers(), 4);
        assert_eq!(legacy.resolved_ffn_mult(), 4);
        assert_eq!(legacy.resolved_decay_lora_rank(), 64);
        assert_eq!(legacy.resolved_max_spike_level(), 1);
        assert_eq!(legacy.resolved_batch_size(), 16);
        assert_eq!(legacy.resolved_seq_len(), 256);
        assert_eq!(legacy.resolved_dry_run_vocab_size().unwrap(), 256);
        assert!(!legacy.resolved_bitlinear_all());
        assert!(!legacy.resolved_dynamic_decay());
        assert!(!legacy.resolved_anchored_decay());
        assert!(!legacy.resolved_tie_embeddings());

        // 5. `--train-bin` alias maps cleanly to `data_bin`
        let train_bin =
            CliArgs::try_parse_from(["snn-cli", "--train-bin", "corpus_v3.bin"]).unwrap();
        assert_eq!(train_bin.data_bin, Some(PathBuf::from("corpus_v3.bin")));
    }

    #[test]
    fn snnt0002_u16_bin_trains_end_to_end_via_data_bin() {
        let tmp = unique_temp_dir("snnt0002_train");
        let corpus_path = tmp.join("corpus.txt");
        let bin_u16_path = tmp.join("corpus_u16.bin");
        let ckpt_dir = tmp.join("ckpt_u16");

        let corpus = "TerSpike v2 SNNT0002 compact u16 binary dataset training test!\n".repeat(24);
        fs::write(&corpus_path, &corpus).expect("write corpus");

        let tok = TextTokenizer::byte();
        let stats = crate::data::prepare_binary_dataset_with_format(
            &corpus_path,
            &tok,
            &bin_u16_path,
            crate::data::BinDatasetFormat::Snnt0002,
        )
        .expect("prepare SNNT0002 dataset");
        assert_eq!(stats.output_bytes, 20 + stats.num_tokens * 2);

        let mut train_args = base_args(ckpt_dir.clone());
        train_args.data_bin = Some(bin_u16_path);
        train_args.steps = 2;
        let summary = run_train(&train_args).expect("training on SNNT0002 u16 bin must succeed");
        assert_eq!(summary.steps_completed, 2);
        assert!(summary.final_train_loss.is_finite());
        assert!(ckpt_dir.join(WEIGHTS_FILENAME).exists());

        let _ = fs::remove_dir_all(&tmp);
    }

    #[test]
    fn cpu_fast_cli_arg_parsing_and_validation() {
        let parsed = CliArgs::try_parse_from([
            "snn-cli",
            "--generate",
            "--load-packed",
            "model.snnp",
            "--cpu-fast",
            "--threads",
            "4",
            "--lm-head-int8",
            "--profile-cpu",
        ])
        .expect("parse cpu-fast flags");
        assert!(parsed.cpu_fast);
        assert!(parsed.cpu_fast_enabled());
        assert_eq!(parsed.threads, Some(4));
        assert!(parsed.lm_head_int8);
        assert!(parsed.profile_cpu);

        // `--lm-head-int8` alone auto-enables `cpu_fast_enabled()`
        let auto = CliArgs::try_parse_from([
            "snn-cli",
            "--generate",
            "--load-packed",
            "model.snnp",
            "--lm-head-int8",
        ])
        .expect("parse lm-head-int8 alone");
        assert!(!auto.cpu_fast);
        assert!(auto.lm_head_int8);
        assert!(auto.cpu_fast_enabled());

        // Mutual exclusion with `--packed-gpu` and `--threads 0` rejection
        let mut bad_gpu = base_args(PathBuf::from("nonexistent"));
        bad_gpu.generate = true;
        bad_gpu.cpu_fast = true;
        bad_gpu.packed_gpu = true;
        let err_gpu = run_generate(&bad_gpu).unwrap_err().to_string();
        assert!(err_gpu.contains("--packed-gpu"));

        let mut bad_threads = base_args(PathBuf::from("nonexistent"));
        bad_threads.generate = true;
        bad_threads.cpu_fast = true;
        bad_threads.threads = Some(0);
        let err_t = run_generate(&bad_threads).unwrap_err().to_string();
        assert!(err_t.contains("--threads"));
    }

    #[test]
    fn cpu_fast_generate_chat_profile_and_parity_end_to_end() {
        let tmp = unique_temp_dir("cpu_fast_e2e");
        let corpus_path = tmp.join("corpus.txt");
        let ckpt_dir = tmp.join("ckpt");
        let snnp_path = tmp.join("model.snnp");

        fs::write(
            &corpus_path,
            "TerSpike v2 fast CPU event-driven inference engine test corpus!\n".repeat(20),
        )
        .expect("write corpus");

        let mut train_args = base_args(ckpt_dir.clone());
        train_args.data = Some(corpus_path);
        train_args.steps = 2;
        train_args.d_model = Some(32);
        train_args.n_layers = Some(2);
        train_args.bitlinear_all = Some(true);
        train_args.dynamic_decay = Some(true);
        train_args.decay_lora_rank = Some(8);
        train_args.tie_embeddings = Some(true);
        train_args.max_spike_level = Some(2);
        train_args.export_packed = Some(snnp_path.clone());
        run_train(&train_args).expect("train tiny v2 model");

        // 1. Baseline `--packed --profile-cpu`
        let mut base_gen = base_args(ckpt_dir.clone());
        base_gen.generate = true;
        base_gen.load_packed = Some(snnp_path.clone());
        base_gen.packed = true;
        base_gen.profile_cpu = true;
        base_gen.prompt = "TerSpike".to_string();
        base_gen.max_tokens = 10;
        base_gen.temperature = 0.0;
        let res_base = run_generate(&base_gen).expect("baseline packed profiled generate");
        let base_prof = res_base
            .cpu_profile
            .as_ref()
            .expect("baseline cpu_profile must be Some");
        assert!(base_prof.tokens >= 10);
        assert!(base_prof.total_us() > 0.0);

        // 2. `--cpu-fast --threads 2 --profile-cpu --verify-packed` (compared vs baseline packed directly)
        let mut fast_gen = base_args(tmp.join("no_ckpt_here"));
        fast_gen.generate = true;
        fast_gen.load_packed = Some(snnp_path.clone());
        fast_gen.cpu_fast = true;
        fast_gen.threads = Some(2);
        fast_gen.profile_cpu = true;
        fast_gen.verify_packed = true;
        fast_gen.prompt = "TerSpike".to_string();
        fast_gen.max_tokens = 10;
        fast_gen.temperature = 0.0;
        let res_fast = run_generate(&fast_gen).expect("cpu-fast profiled verify generate");
        assert_eq!(res_fast.generated_tokens, res_base.generated_tokens);
        let diff = res_fast
            .verify_max_logits_diff
            .expect("verify_max_logits_diff must be Some");
        assert!(diff < 1e-5, "cpu-fast max_logits_diff={diff:.6e} >= 1e-5");
        assert_eq!(res_fast.verify_matched_tokens, Some((10, 10)));
        let fast_prof = res_fast
            .cpu_profile
            .as_ref()
            .expect("cpu-fast cpu_profile must be Some");
        assert_eq!(fast_prof.tokens, base_prof.tokens);
        assert!(fast_prof.total_us() > 0.0);

        // 3. `--lm-head-int8 --profile-cpu --verify-packed` (auto-enables `--cpu-fast`)
        let mut i8_gen = base_args(tmp.join("no_ckpt_here"));
        i8_gen.generate = true;
        i8_gen.load_packed = Some(snnp_path.clone());
        i8_gen.lm_head_int8 = true;
        i8_gen.threads = Some(2);
        i8_gen.profile_cpu = true;
        i8_gen.verify_packed = true;
        i8_gen.prompt = "TerSpike".to_string();
        i8_gen.max_tokens = 10;
        i8_gen.temperature = 0.0;
        let res_i8 = run_generate(&i8_gen).expect("lm-head-int8 profiled verify generate");
        assert!(res_i8.verify_max_logits_diff.unwrap().is_finite());
        assert!(res_i8.cpu_profile.as_ref().unwrap().tokens >= 10);

        // 4. `--chat --cpu-fast --profile-cpu --show-salience --auto-salience`
        let mut chat_args = base_args(ckpt_dir);
        chat_args.chat = true;
        chat_args.load_packed = Some(snnp_path);
        chat_args.cpu_fast = true;
        chat_args.threads = Some(2);
        chat_args.profile_cpu = true;
        chat_args.show_salience = true;
        chat_args.max_tokens = 6;
        chat_args.temperature = 0.0;
        let mut reader = io::Cursor::new(b"Hello TerSpike fast engine\n/quit\n".as_slice());
        let mut out = Vec::new();
        let chat_sum =
            run_chat_with_io(&chat_args, &mut reader, &mut out, false).expect("cpu-fast chat");
        assert_eq!(chat_sum.turns.len(), 1);
        assert!(chat_sum.state_bytes_constant);
        let chat_prof = chat_sum
            .cpu_profile
            .as_ref()
            .expect("chat cpu_profile must be Some");
        assert!(chat_prof.tokens > 0);
        let out_str = String::from_utf8(out).expect("utf8 chat output");
        assert!(out_str.contains("cpu-fast("));
        assert!(out_str.contains("CPU 1-Token Profile"));
        assert!(out_str.contains("[salience]"));

        let _ = fs::remove_dir_all(&tmp);
    }

    #[test]
    fn cli_software_kv_assist_flags_parsing() {
        // Defaults: Layer A + B enabled, Layer C opt-in disabled, telemetry hidden.
        let defaults = CliArgs::try_parse_from(["snn-cli", "--generate"]).unwrap();
        assert!(defaults.symbol_virtualize_enabled());
        assert!(defaults.trie_bias_enabled());
        assert!((defaults.trie_bias_max - 1.5).abs() < 1e-6);
        assert!(!defaults.auto_recall);
        assert!((defaults.auto_recall_entropy - 3.5).abs() < 1e-6);
        assert!((defaults.auto_recall_rel_delta - 1.2).abs() < 1e-6);
        assert!((defaults.auto_recall_min_gain - 1.0).abs() < 1e-6);
        assert_eq!(defaults.auto_recall_cooldown, 16);
        assert_eq!(defaults.auto_recall_max_forks, 4);
        assert!(!defaults.show_kv_assist);

        // Explicit disables & overrides.
        let off = CliArgs::try_parse_from([
            "snn-cli",
            "--generate",
            "--no-symbol-virtualize",
            "--no-trie-bias",
        ])
        .unwrap();
        assert!(!off.symbol_virtualize_enabled());
        assert!(!off.trie_bias_enabled());

        // Last-flag-wins precedence + Layer C opt-in + custom thresholds.
        let full = CliArgs::try_parse_from([
            "snn-cli",
            "--chat",
            "--no-symbol-virtualize",
            "--symbol-virtualize",
            "--no-trie-bias",
            "--trie-bias",
            "--trie-bias-max",
            "3.25",
            "--auto-recall",
            "--auto-recall-entropy",
            "2.8",
            "--auto-recall-min-gain",
            "0.75",
            "--auto-recall-cooldown",
            "8",
            "--show-kv-assist",
        ])
        .unwrap();
        assert!(full.symbol_virtualize_enabled());
        assert!(full.trie_bias_enabled());
        assert!((full.trie_bias_max - 3.25).abs() < 1e-6);
        assert!(full.auto_recall);
        assert!((full.auto_recall_entropy - 2.8).abs() < 1e-6);
        assert!((full.auto_recall_min_gain - 0.75).abs() < 1e-6);
        assert_eq!(full.auto_recall_cooldown, 8);
        assert!(full.show_kv_assist);
    }

    #[test]
    fn recall_query_keyword_extraction_strips_punctuation_and_stopwords() {
        let q = extract_recall_query_keywords(
            "What is the exact deployment_token for calculate_membrane_decay?!",
        );
        assert!(q.contains("deployment_token"));
        assert!(q.contains("calculate_membrane_decay"));
        assert!(!q.split_whitespace().any(|w| w == "the" || w == "is" || w == "for"));
    }

    #[test]
    fn chat_kv_assist_preserves_symbols_across_reset_and_supports_clear_symbols() {
        let tmp = unique_temp_dir("chat_kv_assist");
        let corpus_path = tmp.join("corpus.txt");
        let ckpt_dir = tmp.join("ckpt");
        let snnp_path = tmp.join("model.snnp");

        fs::write(
            &corpus_path,
            "Spiking-RWKV BitNet software KV assist test corpus calculate_membrane_decay.\n"
                .repeat(16),
        )
        .expect("write corpus");

        let mut train_args = base_args(ckpt_dir.clone());
        train_args.data = Some(corpus_path);
        train_args.steps = 2;
        train_args.export_packed = Some(snnp_path.clone());
        run_train(&train_args).expect("train tiny model");

        let uuid = "7f3c9a12-8b4e-4d91-a2f0-c61e5b80d49a";
        let mut chat_args = base_args(ckpt_dir.clone());
        chat_args.chat = true;
        chat_args.load_packed = Some(snnp_path.clone());
        chat_args.max_tokens = 6;
        chat_args.temperature = 0.0;
        chat_args.show_kv_assist = true;
        chat_args.auto_recall = true;

        let script = format!(
            "Record uuid={uuid} fn calculate_membrane_decay\n\
             /reset\n\
             /symbols\n\
             Follow up after reset with {uuid}\n\
             /clear-symbols\n\
             /symbols\n\
             /quit\n"
        );
        let mut reader = io::Cursor::new(script.as_bytes());
        let mut output = Vec::new();
        let summary = run_chat_with_io(&chat_args, &mut reader, &mut output, false)
            .expect("chat with kv assist must succeed");

        assert_eq!(summary.turns.len(), 2);
        assert_eq!(summary.resets, 1);
        assert!(summary.state_bytes_constant);
        assert_eq!(summary.turns[0].kv_assist.virtualized_symbols, 1);
        assert!(summary.turns[0].kv_assist.trie_entries >= 1);
        // After /reset, SymbolTable was preserved so same UUID keeps count=1 (reused alias).
        assert_eq!(summary.turns[1].kv_assist.virtualized_symbols, 1);

        let out_str = String::from_utf8(output).expect("utf8 output");
        assert!(out_str.contains("[kv-assist]"));
        assert!(out_str.contains(&format!("[symbol] ID_1 => {uuid}")));
        assert!(out_str.contains("[symbols cleared]"));
        assert!(out_str.contains("[symbols] EMPTY"));

        // Verify `--generate --show-kv-assist --auto-recall` also succeeds cleanly.
        let mut gen_args = base_args(ckpt_dir);
        gen_args.generate = true;
        gen_args.load_packed = Some(snnp_path);
        gen_args.prompt = format!("Check uuid={uuid} and calculate_membrane_decay ");
        gen_args.max_tokens = 6;
        gen_args.temperature = 0.0;
        gen_args.show_kv_assist = true;
        gen_args.auto_recall = true;
        let gen_sum = run_generate(&gen_args).expect("generate with kv-assist must succeed");
        assert_eq!(gen_sum.kv_assist.virtualized_symbols, 1);
        assert!(gen_sum.kv_assist.trie_entries >= 1);
        assert!(gen_sum.full_text.contains(uuid));

        let _ = fs::remove_dir_all(&tmp);
    }

    #[test]
    fn e2e_10_step_three_way_train_fast_optim_8bit_parity_and_bidirectional_resume() {
        let tmp = unique_temp_dir("three_way_10step");
        let corpus_path = tmp.join("corpus.txt");
        let bin_path = tmp.join("corpus_u16.bin");
        let ckpt_1_base = tmp.join("ckpt_1_base");
        let ckpt_2_fast = tmp.join("ckpt_2_fast");
        let ckpt_3_8bit = tmp.join("ckpt_3_8bit");
        let ckpt_resume_fast8_to_std = tmp.join("ckpt_resume_fast8_to_std");
        let ckpt_resume_std_to_fast8 = tmp.join("ckpt_resume_std_to_fast8");
        let ckpt_standalone_8bit = tmp.join("ckpt_standalone_8bit");

        let corpus = "Spiking-RWKV x BitNet b1.58 10-step 3-way training parity test! \
                      吾輩は猫である。名前はまだ無い。\n"
            .repeat(32);
        fs::write(&corpus_path, &corpus).expect("write corpus");

        crate::data::prepare_binary_dataset_with_format(
            &corpus_path,
            &TextTokenizer::byte(),
            &bin_path,
            crate::data::BinDatasetFormat::Snnt0002,
        )
        .expect("prepare SNNT0002 mini dataset");

        let make_common = |dir: PathBuf| -> CliArgs {
            let mut a = base_args(dir);
            a.data_bin = Some(bin_path.clone());
            a.steps = 10;
            a.batch_size = Some(2);
            a.grad_accum = 2;
            a.seq_len = Some(16);
            a.d_model = Some(32);
            a.n_layers = Some(2);
            a.ffn_mult = Some(2);
            a.lr = 4e-3;
            a.warmup_steps = Some(1);
            a.eval_every = 5;
            a.eval_batches = 2;
            a.save_every = 10;
            a.bf16 = true;
            a.grad_checkpoint = true;
            a.bitlinear_all = Some(true);
            a.dynamic_decay = Some(true);
            a.decay_lora_rank = Some(8);
            a.anchored_decay = Some(true);
            a.tie_embeddings = Some(true);
            a.max_spike_level = Some(2);
            a.profile_train = true;
            a.seed = 2026_1229;
            a
        };

        // Run #1: Baseline `--bf16 --grad-checkpoint`
        let args_1 = make_common(ckpt_1_base.clone());
        let sum_1 = run_train(&args_1).expect("run #1 baseline must succeed");

        // Run #2: `--bf16 --grad-checkpoint --train-fast`
        let mut args_2 = make_common(ckpt_2_fast.clone());
        args_2.train_fast = true;
        args_2.ce_chunk_tokens = 12;
        let sum_2 = run_train(&args_2).expect("run #2 --train-fast must succeed");

        // Run #3: `--bf16 --grad-checkpoint --train-fast --optim-8bit`
        let mut args_3 = args_2.clone();
        args_3.ckpt_dir = ckpt_3_8bit.clone();
        args_3.optim_8bit = true;
        let sum_3 = run_train(&args_3).expect("run #3 --train-fast --optim-8bit must succeed");

        let read_step1_loss = |dir: &Path| -> f32 {
            let raw = fs::read_to_string(dir.join(METRICS_FILENAME)).expect("read metrics.jsonl");
            let first: MetricsRecord =
                serde_json::from_str(raw.lines().next().expect("step 1 line"))
                    .expect("parse step 1 MetricsRecord");
            first.train_loss
        };
        let step1_loss_1 = read_step1_loss(&ckpt_1_base);
        let step1_loss_2 = read_step1_loss(&ckpt_2_fast);
        let step1_loss_3 = read_step1_loss(&ckpt_3_8bit);

        // Step 1 forward loss (before any optimizer update) on identical weights & identical
        // PrefetchBatchSampler RNG batches must match tightly across all 3 runs (< 0.05 BF16 GEMM rounding)!
        assert!(
            (step1_loss_1 - step1_loss_2).abs() < 5e-2,
            "step 1 loss mismatch #1 ({step1_loss_1}) vs #2 ({step1_loss_2})"
        );
        assert!(
            (step1_loss_2 - step1_loss_3).abs() < 1e-6,
            "step 1 loss must be identical for #2 ({step1_loss_2}) and #3 ({step1_loss_3})"
        );

        for (label, s1, sum) in [
            ("baseline", step1_loss_1, &sum_1),
            ("train_fast", step1_loss_2, &sum_2),
            ("train_fast_8bit", step1_loss_3, &sum_3),
        ] {
            assert_eq!(sum.steps_completed, 10);
            assert!(sum.final_train_loss.is_finite());
            assert!(
                sum.final_train_loss < s1,
                "[{label}] 10-step train_loss must decrease: step1={s1:.4} -> step10={:.4}",
                sum.final_train_loss
            );
            let val = sum.final_val_loss.expect("val_loss present");
            assert!(val.is_finite() && val > 0.0);
            assert!(
                (0.01..=0.95).contains(&sum.final_fire_rate),
                "[{label}] unhealthy fire_rate={}",
                sum.final_fire_rate
            );
            assert!(
                (0.05..=0.95).contains(&sum.final_w_zero),
                "[{label}] unhealthy w_zero={}",
                sum.final_w_zero
            );
            let prof = sum
                .train_profile
                .as_ref()
                .expect("--profile-train accumulator present");
            assert_eq!(prof.steps(), 10);
            let rep = prof.format_report(label);
            assert!(rep.contains("weight_quant_ms="));
            assert!(rep.contains("forward_ms="));
            assert!(rep.contains("ce_loss_ms="));
            assert!(rep.contains("backward_ms="));
            assert!(rep.contains("ddp_sync_ms="));
            assert!(rep.contains("optim_step_ms="));
            assert!(rep.contains("tok/s="));
        }

        // Trajectory alignment: #1 vs #2 tightly matched; #3 within 8-bit moment tolerance!
        let val_1 = sum_1.final_val_loss.unwrap();
        let val_2 = sum_2.final_val_loss.unwrap();
        let val_3 = sum_3.final_val_loss.unwrap();
        assert!(
            (sum_1.final_train_loss - sum_2.final_train_loss).abs() < 0.12,
            "#1 vs #2 10-step train_loss diverged: #1={:.4} #2={:.4}",
            sum_1.final_train_loss,
            sum_2.final_train_loss
        );
        assert!(
            (val_1 - val_2).abs() < 0.12,
            "#1 vs #2 10-step val_loss diverged: #1={val_1:.4} #2={val_2:.4}"
        );
        assert!(
            (sum_2.final_train_loss - sum_3.final_train_loss).abs() < 0.25,
            "#2 vs #3 (8-bit moment) 10-step train_loss diverged: #2={:.4} #3={:.4}",
            sum_2.final_train_loss,
            sum_3.final_train_loss
        );
        assert!(
            (val_2 - val_3).abs() < 0.25,
            "#2 vs #3 (8-bit moment) 10-step val_loss diverged: #2={val_2:.4} #3={val_3:.4}"
        );
        assert!((sum_1.final_fire_rate - sum_2.final_fire_rate).abs() < 0.08);
        assert!((sum_2.final_fire_rate - sum_3.final_fire_rate).abs() < 0.08);
        assert!((sum_1.final_w_zero - sum_2.final_w_zero).abs() < 0.08);
        assert!((sum_2.final_w_zero - sum_3.final_w_zero).abs() < 0.08);

        // Bidirectional `--resume` compatibility check (0 Safetensors key errors in BOTH directions!):
        let copy_ckpt_dir = |src: &Path, dst: &Path| {
            fs::create_dir_all(dst).expect("create dst ckpt dir");
            for f in [WEIGHTS_FILENAME, CONFIG_FILENAME, TRAINER_STATE_FILENAME] {
                fs::copy(src.join(f), dst.join(f)).expect("copy checkpoint artifact");
            }
        };

        // Direction A: checkpoint saved by `--train-fast --optim-8bit` -> resumed by standard Burn `AdamW`!
        copy_ckpt_dir(&ckpt_3_8bit, &ckpt_resume_fast8_to_std);
        let mut resume_to_std = make_common(ckpt_resume_fast8_to_std.clone());
        resume_to_std.resume = true;
        resume_to_std.steps = 3;
        resume_to_std.train_fast = false;
        resume_to_std.optim_8bit = false;
        let sum_a = run_train(&resume_to_std)
            .expect("--resume from (--train-fast --optim-8bit) into standard AdamW must succeed");
        assert_eq!(sum_a.steps_completed, 13);
        assert!(sum_a.final_train_loss.is_finite());

        // Direction B: checkpoint saved by standard Burn `AdamW` -> resumed by `--train-fast --optim-8bit`!
        copy_ckpt_dir(&ckpt_1_base, &ckpt_resume_std_to_fast8);
        let mut resume_to_fast8 = make_common(ckpt_resume_std_to_fast8.clone());
        resume_to_fast8.resume = true;
        resume_to_fast8.steps = 3;
        resume_to_fast8.train_fast = true;
        resume_to_fast8.optim_8bit = true;
        resume_to_fast8.ce_chunk_tokens = 12;
        let sum_b = run_train(&resume_to_fast8)
            .expect("--resume from standard AdamW into (--train-fast --optim-8bit) must succeed");
        assert_eq!(sum_b.steps_completed, 13);
        assert!(sum_b.final_train_loss.is_finite());

        // Standalone `--optim-8bit` (without `--train-fast`) also works cleanly!
        let mut standalone_8bit = make_common(ckpt_standalone_8bit);
        standalone_8bit.steps = 3;
        standalone_8bit.train_fast = false;
        standalone_8bit.optim_8bit = true;
        let sum_s8 =
            run_train(&standalone_8bit).expect("standalone --optim-8bit must succeed");
        assert_eq!(sum_s8.steps_completed, 3);
        assert!(sum_s8.final_train_loss.is_finite());

        let _ = fs::remove_dir_all(&tmp);
    }

    #[test]
    fn e2e_gpu_fast_verify_profile_lm_int8_chat_reset_kv_assist_and_bench_context() {
        let tmp = unique_temp_dir("gpu_fast_e2e");
        let corpus_path = tmp.join("corpus.txt");
        let ckpt_dir = tmp.join("ckpt");
        let snnp_path = tmp.join("model.snnp");

        fs::write(
            &corpus_path,
            "TerSpike v2 --gpu-fast event-driven 2-bit inference E2E verification corpus!\n"
                .repeat(24),
        )
        .expect("write corpus");

        let mut train_args = base_args(ckpt_dir.clone());
        train_args.data = Some(corpus_path);
        train_args.steps = 2;
        train_args.d_model = Some(32);
        train_args.n_layers = Some(2);
        train_args.ffn_mult = Some(2);
        train_args.bitlinear_all = Some(true);
        train_args.dynamic_decay = Some(true);
        train_args.decay_lora_rank = Some(8);
        train_args.anchored_decay = Some(true);
        train_args.tie_embeddings = Some(true);
        train_args.max_spike_level = Some(2);
        train_args.export_packed = Some(snnp_path.clone());
        run_train(&train_args).expect("train + export .snnp");

        // 1. 16-step `--gpu-fast --verify-gpu-fast --profile-gpu` (FP32 lm_head)
        let mut verify_fp32 = base_args(tmp.join("no_ckpt"));
        verify_fp32.generate = true;
        verify_fp32.load_packed = Some(snnp_path.clone());
        verify_fp32.gpu_fast = true;
        verify_fp32.verify_gpu_fast = true;
        verify_fp32.profile_gpu = true;
        verify_fp32.prompt = "TerSpike v2".to_string();
        verify_fp32.max_tokens = 16;
        verify_fp32.temperature = 0.0;
        let res_fp32 = run_generate(&verify_fp32).expect("--gpu-fast --verify-gpu-fast FP32");
        assert_eq!(res_fp32.generated_tokens.len(), 16);
        let diff_fp32 = res_fp32
            .verify_max_logits_diff
            .expect("verify_max_logits_diff reported");
        assert!(
            diff_fp32 < 1e-4,
            "--gpu-fast FP32 max_logits_diff={diff_fp32:.6e} >= 1e-4"
        );
        assert_eq!(res_fp32.verify_matched_tokens, Some((16, 16)));
        let gprof = res_fp32
            .gpu_profile
            .as_ref()
            .expect("gpu_profile present with --profile-gpu");
        assert!(gprof.steps() >= 16);
        let table = gprof.format_table("cpu-sim", "gpu-fast(event-2bit+lm_fp32)");
        for needle in [
            "spike_bitlinear_us",
            "int8_bitlinear_us",
            "rwkv_decay_lif_us",
            "lm_head_us",
            "host_sync_us",
            "MB/tok",
            "tok/s",
        ] {
            assert!(
                table.contains(needle),
                "GPU profile table missing '{needle}':\n{table}"
            );
        }

        // 2. `--gpu-fast --lm-head-int8 --verify-gpu-fast --profile-gpu` MUST succeed (not rejected!)
        let mut verify_i8 = verify_fp32.clone();
        verify_i8.lm_head_int8 = true;
        assert!(verify_i8.gpu_fast_enabled());
        assert!(
            !verify_i8.cpu_fast_enabled(),
            "--gpu-fast --lm-head-int8 must not auto-trigger --cpu-fast"
        );
        let res_i8 =
            run_generate(&verify_i8).expect("--gpu-fast --lm-head-int8 --verify-gpu-fast");
        assert_eq!(res_i8.generated_tokens.len(), 16);
        assert!(res_i8.verify_max_logits_diff.unwrap().is_finite());
        assert!(res_i8.gpu_profile.as_ref().unwrap().steps() >= 16);

        // 3. `--chat --gpu-fast --lm-head-int8 --profile-gpu` with `/reset` (`GpuRwkvState::reset()`),
        //    Layer A/B/C Software KV-Assist (`GpuRwkvState::clone_state()`), and `--auto-salience`!
        let uuid = "7f3c9a12-8b4e-4d91-a2f0-c61e5b80d49a";
        let mut memory = MemoryStore::open_in_memory().expect("open L1/L2 memory");
        memory
            .l1_put_with_source("calculate_membrane_decay", "beta * v_mem", L1_SOURCE_USER)
            .expect("seed L1 entry for Layer B trie");
        memory
            .mem_put(
                "assistant_decay_formula",
                "assistant calculate_membrane_decay = beta * v_mem",
                false,
            )
            .expect("seed L2 FTS5 entry for Layer C auto-recall");

        let mut chat_args = base_args(ckpt_dir);
        chat_args.chat = true;
        chat_args.load_packed = Some(snnp_path.clone());
        chat_args.gpu_fast = true;
        chat_args.lm_head_int8 = true;
        chat_args.profile_gpu = true;
        chat_args.show_kv_assist = true;
        chat_args.auto_salience = true;
        chat_args.auto_recall = true;
        chat_args.auto_recall_entropy = 0.0; // force Layer C state fork via GpuRwkvState::clone_state()
        chat_args.auto_recall_rel_delta = 0.0;
        chat_args.auto_recall_cooldown = 0;
        chat_args.max_tokens = 8;
        chat_args.temperature = 0.0;

        let script = format!(
            "Session {uuid} calls calculate_membrane_decay\n\
             /reset\n\
             After reset {uuid} calls calculate_membrane_decay\n\
             /quit\n"
        );
        let mut reader = io::Cursor::new(script.as_bytes());
        let mut chat_out = Vec::new();
        let chat_sum =
            run_chat_with_memory_and_io(&chat_args, &mut memory, &mut reader, &mut chat_out, false)
                .expect("--chat --gpu-fast --lm-head-int8 must succeed");
        assert_eq!(chat_sum.turns.len(), 2);
        assert_eq!(chat_sum.resets, 1);
        assert!(chat_sum.state_bytes_o1 > 0);
        assert!(chat_sum.state_bytes_constant);
        assert_eq!(chat_sum.turns[0].kv_assist.virtualized_symbols, 1);
        assert!(
            chat_sum.turns[0].kv_assist.recall_triggers >= 1,
            "Layer C must exercise GpuRwkvState::clone_state() fork on --gpu-fast"
        );
        // Since turn 1 and turn 2 feed identical text from zeroed state (via GpuRwkvState::reset()),
        // greedy generated tokens after `/reset` must match turn 1!
        let chat_out_str = String::from_utf8(chat_out).expect("utf8 chat output");
        assert!(chat_out_str.contains("gpu-fast(event-2bit+lm_int8)"));
        assert!(chat_out_str.contains("[state reset | state_o1_bytes="));
        assert!(chat_out_str.contains("GPU Fast 1-Token Profile"));

        // 4. `--bench-context --gpu-fast --profile-gpu` maintains constant O(1) `GpuRwkvState` bytes
        let mut bench_args = base_args(tmp.join("no_ckpt"));
        bench_args.bench_context = true;
        bench_args.load_packed = Some(snnp_path);
        bench_args.gpu_fast = true;
        bench_args.profile_gpu = true;
        bench_args.context_len = 64;
        bench_args.bench_checkpoints = "32,64".to_string();
        let bench_sum =
            run_bench_context(&bench_args).expect("--bench-context --gpu-fast must succeed");
        assert!(bench_sum.state_bytes_constant);
        assert_eq!(bench_sum.gpu_profile.as_ref().unwrap().steps(), 64);

        let _ = fs::remove_dir_all(&tmp);
    }

    #[test]
    fn dry_run_vram_500m_and_3b_fast_and_optim_8bit_comparisons() {
        for preset in ["500m", "3b"] {
            let a_base = CliArgs::try_parse_from([
                "snn-cli",
                "--preset",
                preset,
                "--bf16",
                "--grad-checkpoint",
                "--dry-run-vram",
            ])
            .unwrap();
            let a_fast = CliArgs::try_parse_from([
                "snn-cli",
                "--preset",
                preset,
                "--bf16",
                "--grad-checkpoint",
                "--train-fast",
                "--ce-chunk-tokens",
                "1024",
                "--dry-run-vram",
            ])
            .unwrap();
            let a_fast8 = CliArgs::try_parse_from([
                "snn-cli",
                "--preset",
                preset,
                "--bf16",
                "--grad-checkpoint",
                "--train-fast",
                "--optim-8bit",
                "--ce-chunk-tokens",
                "1024",
                "--dry-run-vram",
            ])
            .unwrap();

            let e_base = run_dry_run_vram(&a_base).expect("base dry-run-vram");
            let e_fast = run_dry_run_vram(&a_fast).expect("train-fast dry-run-vram");
            let e_fast8 = run_dry_run_vram(&a_fast8).expect("train-fast + optim-8bit dry-run-vram");

            // FP32 master weights stay strictly 4 B/param across all modes!
            let expected_master = e_base.params.total_params * 4;
            assert_eq!(
                e_base.training_static.fp32_master_weights_bytes,
                expected_master
            );
            assert_eq!(
                e_fast.training_static.fp32_master_weights_bytes,
                expected_master
            );
            assert_eq!(
                e_fast8.training_static.fp32_master_weights_bytes,
                expected_master
            );

            // Monotonic VRAM reduction: base > train_fast > train_fast + optim_8bit!
            assert!(
                e_fast.total_training_vram_bytes < e_base.total_training_vram_bytes,
                "{preset}: --train-fast must reduce total training VRAM ({} vs {})",
                e_fast.total_training_vram_bytes,
                e_base.total_training_vram_bytes
            );
            assert!(
                e_fast8.total_training_vram_bytes < e_fast.total_training_vram_bytes,
                "{preset}: --optim-8bit must further reduce total training VRAM ({} vs {})",
                e_fast8.total_training_vram_bytes,
                e_fast.total_training_vram_bytes
            );
        }
    }

    #[test]
    fn cli_no_cli_assist_and_pure_model_disable_all_assists() {
        let defaults = CliArgs::try_parse_from(["snn-cli"]).unwrap();
        assert!(!defaults.no_cli_assist);
        assert!(defaults.auto_salience_enabled());
        assert!(defaults.symbol_virtualize_enabled());
        assert!(defaults.trie_bias_enabled());
        assert!(!defaults.auto_recall_enabled());

        for flag in ["--no-cli-assist", "--pure-model"] {
            let bare = CliArgs::try_parse_from(["snn-cli", flag]).unwrap();
            assert!(bare.no_cli_assist, "{flag} must set no_cli_assist=true");
            assert!(!bare.auto_salience_enabled());
            assert!(!bare.symbol_virtualize_enabled());
            assert!(!bare.trie_bias_enabled());
            assert!(!bare.auto_recall_enabled());
            assert!(!AutoRecallConfig::from_cli(&bare).enabled);

            // Must override even when every assist is explicitly requested on the command line!
            let forced_off = CliArgs::try_parse_from([
                "snn-cli",
                flag,
                "--auto-salience=true",
                "--symbol-virtualize=true",
                "--trie-bias=true",
                "--auto-recall",
            ])
            .unwrap();
            assert!(forced_off.no_cli_assist);
            let eff = EffectiveCliAssistFlags::from_cli(&forced_off);
            assert_eq!(
                eff,
                EffectiveCliAssistFlags {
                    no_cli_assist: true,
                    auto_salience: false,
                    symbol_virtualize: false,
                    trie_bias: false,
                    auto_recall: false,
                }
            );
            assert!(!AutoRecallConfig::from_cli(&forced_off).enabled);
        }
    }

    #[test]
    fn cli_no_spike_ternary_and_cmix_k_prune_parsing_and_validation() {
        // 1. `--no-spike-ternary` wires cleanly into SpikingRwkvConfig & `--dry-run-vram`
        let nst = CliArgs::try_parse_from([
            "snn-cli",
            "--preset",
            "115m",
            "--no-spike-ternary",
            "--dry-run-vram",
        ])
        .unwrap();
        assert!(nst.no_spike_ternary);
        assert!(!nst.dense_rwkv);
        let cfg = nst
            .build_model_config(16_384, PrecisionMode::Bf16)
            .expect("build_model_config with --no-spike-ternary must succeed");
        assert!(cfg.no_spike_ternary);
        assert!(!cfg.use_dense_baseline);
        run_dry_run_vram(&nst).expect("--preset 115m --no-spike-ternary --dry-run-vram");

        // 2. Conflicting `--dense-rwkv --no-spike-ternary` rejected with clear error
        let conflict = CliArgs::try_parse_from([
            "snn-cli",
            "--preset",
            "115m",
            "--dense-rwkv",
            "--no-spike-ternary",
            "--dry-run-vram",
        ])
        .unwrap();
        let err = conflict
            .build_model_config(16_384, PrecisionMode::Fp32)
            .expect_err("--dense-rwkv --no-spike-ternary must be rejected");
        let msg = format!("{err:#}");
        assert!(
            msg.contains("--dense-rwkv") && msg.contains("--no-spike-ternary"),
            "unexpected conflict error message: {msg}"
        );
        assert!(run_dry_run_vram(&conflict).is_err());

        // 3. Valid `--cmix-k-prune-mode` + `--cmix-k-sparsity` combinations
        for (mode_str, sp_str, expected_mode, expected_enabled) in [
            ("none", "0.0", CmixKPruneMode::None, false),
            ("int8-zero", "0.125", CmixKPruneMode::Int8Zero, true),
            ("teal", "0.25", CmixKPruneMode::Teal, true),
            ("wina", "0.50", CmixKPruneMode::Wina, true),
        ] {
            let parsed = CliArgs::try_parse_from([
                "snn-cli",
                "--cmix-k-prune-mode",
                mode_str,
                "--cmix-k-sparsity",
                sp_str,
            ])
            .unwrap();
            let pcfg = parsed
                .resolve_cmix_k_prune_config()
                .expect("valid cmix-k-prune config");
            assert_eq!(pcfg.mode, expected_mode);
            assert_eq!(pcfg.is_enabled(), expected_enabled);
        }

        // 4. Invalid mode, sparsity >= 1.0, negative sparsity, NaN, and mode=none with sparsity > 0
        for bad_args in [
            vec!["snn-cli", "--cmix-k-prune-mode", "bogus", "--cmix-k-sparsity", "0.25"],
            vec!["snn-cli", "--cmix-k-prune-mode", "teal", "--cmix-k-sparsity", "1.0"],
            vec!["snn-cli", "--cmix-k-prune-mode", "wina", "--cmix-k-sparsity", "1.5"],
            vec!["snn-cli", "--cmix-k-prune-mode", "teal", "--cmix-k-sparsity=-0.1"],
            vec!["snn-cli", "--cmix-k-prune-mode", "none", "--cmix-k-sparsity", "0.25"],
        ] {
            let parsed = CliArgs::try_parse_from(&bad_args).unwrap();
            assert!(
                parsed.resolve_cmix_k_prune_config().is_err(),
                "expected invalid cmix-k-prune args to fail: {bad_args:?}"
            );
        }
        let mut nan_args = CliArgs::try_parse_from(["snn-cli", "--cmix-k-prune-mode", "teal"]).unwrap();
        nan_args.cmix_k_sparsity = f32::NAN;
        assert!(nan_args.resolve_cmix_k_prune_config().is_err());
    }

    #[test]
    fn e2e_no_cli_assist_cmix_k_prune_eval_ppl_and_profile_json() {
        let tmp = unique_temp_dir("no_cli_assist_cmix_prune");
        let corpus_path = tmp.join("corpus.txt");
        let ckpt_dir = tmp.join("ckpt");
        let snnp_path = tmp.join("model.snnp");
        let gen_json_path = tmp.join("gen_profile.json");
        let ppl_json_path = tmp.join("ppl_profile.json");

        fs::write(
            &corpus_path,
            "TerSpike pure-model --no-cli-assist and ChannelMix.k_proj pruning test corpus.\n"
                .repeat(32),
        )
        .expect("write corpus");

        let mut train_args = base_args(ckpt_dir.clone());
        train_args.data = Some(corpus_path.clone());
        train_args.steps = 2;
        train_args.d_model = Some(32);
        train_args.n_layers = Some(2);
        train_args.ffn_mult = Some(2);
        train_args.bitlinear_all = Some(true);
        train_args.dynamic_decay = Some(true);
        train_args.decay_lora_rank = Some(8);
        train_args.anchored_decay = Some(true);
        train_args.tie_embeddings = Some(true);
        train_args.max_spike_level = Some(2);
        train_args.export_packed = Some(snnp_path.clone());
        run_train(&train_args).expect("train + export .snnp");

        // 1. `--generate --no-cli-assist --auto-recall --profile-json` isolates pure model completely
        let uuid = "9a4b7c12-1e3f-48c0-b123-456789abcdef";
        let mut gen_args = base_args(tmp.join("no_ckpt"));
        gen_args.generate = true;
        gen_args.load_packed = Some(snnp_path.clone());
        gen_args.no_cli_assist = true;
        gen_args.auto_salience = true;
        gen_args.symbol_virtualize = true;
        gen_args.trie_bias = true;
        gen_args.auto_recall = true;
        gen_args.prompt = format!("Check uuid={uuid} fn calculate_decay ");
        gen_args.max_tokens = 8;
        gen_args.temperature = 0.0;
        gen_args.cmix_k_prune_mode = "wina".to_string();
        gen_args.cmix_k_sparsity = 0.25;
        gen_args.profile_json = Some(gen_json_path.clone());
        let gen_sum = run_generate(&gen_args).expect("--generate --no-cli-assist must succeed");
        assert!(gen_sum.kv_assist.no_cli_assist);
        assert!(!gen_sum.kv_assist.auto_salience_enabled);
        assert!(!gen_sum.kv_assist.symbol_virtualize_enabled);
        assert_eq!(gen_sum.kv_assist.virtualized_symbols, 0);
        assert!(!gen_sum.kv_assist.trie_bias_enabled);
        assert_eq!(gen_sum.kv_assist.trie_entries, 0);
        assert!(!gen_sum.kv_assist.auto_recall_enabled);
        assert!(gen_sum.l1_pinned_entries.is_empty());

        let gen_json_raw = fs::read_to_string(&gen_json_path).expect("read gen_profile.json");
        let gen_val: serde_json::Value =
            serde_json::from_str(&gen_json_raw).expect("parse gen_profile.json");
        assert_eq!(gen_val["no_cli_assist"], serde_json::json!(true));
        assert_eq!(gen_val["cli_assist"]["auto_salience"], serde_json::json!(false));
        assert_eq!(gen_val["cli_assist"]["symbol_virtualize"], serde_json::json!(false));
        assert_eq!(gen_val["cli_assist"]["trie_bias"], serde_json::json!(false));
        assert_eq!(gen_val["cli_assist"]["auto_recall"], serde_json::json!(false));
        assert_eq!(gen_val["cmix_k_prune_mode"], serde_json::json!("wina"));
        assert!(gen_val["prefill_ms"].as_f64().is_some());
        assert!(gen_val["latency_p50_ms"].as_f64().is_some());
        assert!(gen_val["latency_p95_ms"].as_f64().is_some());

        // 2. `--chat --pure-model` startup banner records no_cli_assist=true and all assists false
        let mut chat_args = base_args(ckpt_dir);
        chat_args.chat = true;
        chat_args.load_packed = Some(snnp_path.clone());
        chat_args.cpu_fast = true;
        chat_args.no_cli_assist = true;
        chat_args.auto_recall = true;
        chat_args.cmix_k_prune_mode = "int8-zero".to_string();
        chat_args.cmix_k_sparsity = 0.125;
        chat_args.max_tokens = 4;
        let script = format!("Ping {uuid}\n/quit\n");
        let mut reader = io::Cursor::new(script.as_bytes());
        let mut chat_out = Vec::new();
        let chat_sum =
            run_chat_with_io(&chat_args, &mut reader, &mut chat_out, false).expect("--chat pure");
        assert_eq!(chat_sum.turns.len(), 1);
        assert_eq!(chat_sum.turns[0].kv_assist.virtualized_symbols, 0);
        assert_eq!(chat_sum.turns[0].l1_pinned_count, 0);
        let banner = String::from_utf8(chat_out).expect("utf8 chat output");
        assert!(banner.contains("no_cli_assist=true"));
        assert!(banner.contains("auto_salience=false"));
        assert!(banner.contains("symbol_virtualize=false"));
        assert!(banner.contains("trie_bias=false"));
        assert!(banner.contains("auto_recall=false"));
        assert!(banner.contains("cmix_k_prune=int8-zero(0.125)"));

        // 3. `--eval-ppl --gpu-fast --lm-head-int8 --profile-gpu --cmix-k-prune-mode teal --profile-json`
        let mut ppl_args = base_args(tmp.join("no_ckpt_2"));
        ppl_args.eval_ppl = true;
        ppl_args.eval_ppl_tokens = 48;
        ppl_args.data = Some(corpus_path);
        ppl_args.load_packed = Some(snnp_path);
        ppl_args.gpu_fast = true;
        ppl_args.lm_head_int8 = true;
        ppl_args.profile_gpu = true;
        ppl_args.no_cli_assist = true;
        ppl_args.cmix_k_prune_mode = "teal".to_string();
        ppl_args.cmix_k_sparsity = 0.25;
        ppl_args.profile_json = Some(ppl_json_path.clone());
        let ppl_sum = run_eval_ppl(&ppl_args).expect("--eval-ppl --gpu-fast must succeed");
        assert!(ppl_sum.val_loss.is_finite() && ppl_sum.ppl.is_finite() && ppl_sum.ppl > 0.0);
        assert_eq!(
            ppl_sum.cmix_k_prune,
            CmixKPruneConfig::new(CmixKPruneMode::Teal, 0.25)
        );
        let ppl_json_raw = fs::read_to_string(&ppl_json_path).expect("read ppl_profile.json");
        let ppl_val: serde_json::Value =
            serde_json::from_str(&ppl_json_raw).expect("parse ppl_profile.json");
        assert_eq!(ppl_val["command"], serde_json::json!("eval-ppl"));
        assert_eq!(ppl_val["no_cli_assist"], serde_json::json!(true));
        assert_eq!(ppl_val["cmix_k_prune_mode"], serde_json::json!("teal"));
        assert_eq!(ppl_val["cmix_k_sparsity"], serde_json::json!(0.25));
        let gp = &ppl_val["gpu_step_profile"];
        assert!(gp["dispatch_us"].as_f64().is_some());
        assert!(gp["cmix_k_proj_us"].as_f64().is_some());
        assert!(gp["d2h_sync_us"].as_f64().is_some());
        assert_eq!(gp["lm_head_is_int8"], serde_json::json!(true));
        assert!(gp["layer_fire_rates"].as_array().is_some_and(|a| !a.is_empty()));
        assert!(gp["effective_vram_read_mb_per_tok"].as_f64().is_some());

        let _ = fs::remove_dir_all(&tmp);
    }

    #[test]
    fn no_grad_checkpoint_flag_conflicts_dry_run_vram_and_resume_override() {
        // 1. `--grad-checkpoint` and `--no-grad-checkpoint` are mutually exclusive in clap (both orders)
        assert!(
            CliArgs::try_parse_from(["snn-cli", "--grad-checkpoint", "--no-grad-checkpoint"])
                .is_err(),
            "clap must reject --grad-checkpoint combined with --no-grad-checkpoint"
        );
        assert!(
            CliArgs::try_parse_from(["snn-cli", "--no-grad-checkpoint", "--grad-checkpoint"])
                .is_err(),
            "clap must reject --no-grad-checkpoint combined with --grad-checkpoint"
        );

        // 2. `--preset 500m --bf16 --train-fast --optim-8bit --no-grad-checkpoint --dry-run-vram`
        let dry_args = CliArgs::try_parse_from([
            "snn-cli",
            "--preset",
            "500m",
            "--bf16",
            "--train-fast",
            "--optim-8bit",
            "--no-grad-checkpoint",
            "--dry-run-vram",
        ])
        .expect("500m dry-run-vram with --no-grad-checkpoint must parse");
        assert!(!dry_args.grad_checkpoint);
        assert!(dry_args.no_grad_checkpoint);
        assert!(!dry_args.resolved_grad_checkpoint());
        let est = run_dry_run_vram(&dry_args).expect("dry-run-vram must succeed");
        assert!(
            !est.config.grad_checkpoint,
            "dry-run-vram with --no-grad-checkpoint must set grad_checkpoint == false"
        );

        // 3. Checkpoint saved with `--grad-checkpoint` -> resumed with `--resume --no-grad-checkpoint`
        //    switches `grad_checkpoint` to `false` and persists `grad_checkpoint: false` in `config.json`.
        let tmp = unique_temp_dir("no_grad_ckpt_resume");
        let corpus_path = tmp.join("corpus.txt");
        let ckpt_dir = tmp.join("ckpt");
        let ft_dir = tmp.join("ckpt_ft");
        let corpus = "Testing --no-grad-checkpoint override on --resume and --finetune!\n"
            .repeat(24);
        fs::write(&corpus_path, &corpus).expect("write corpus");

        let mut train_gc = base_args(ckpt_dir.clone());
        train_gc.data = Some(corpus_path.clone());
        train_gc.steps = 2;
        train_gc.n_layers = Some(2);
        train_gc.grad_checkpoint = true;
        run_train(&train_gc).expect("initial --grad-checkpoint training must succeed");

        let cfg_before = load_checkpoint_config(&ckpt_dir).expect("load initial config.json");
        assert!(
            cfg_before.model.grad_checkpoint,
            "initial checkpoint config.json must record grad_checkpoint == true"
        );

        // Finetune from the grad_checkpoint=true checkpoint with `--no-grad-checkpoint`
        let mut ft_no_gc = base_args(ft_dir.clone());
        ft_no_gc.data = Some(corpus_path.clone());
        ft_no_gc.finetune = Some(ckpt_dir.clone());
        ft_no_gc.steps = 2;
        ft_no_gc.no_grad_checkpoint = true;
        let ft_sum = run_train(&ft_no_gc).expect("--finetune --no-grad-checkpoint must succeed");
        assert_eq!(ft_sum.steps_completed, 2);
        assert!(ft_sum.final_train_loss.is_finite());
        let cfg_ft = load_checkpoint_config(&ft_dir).expect("load finetuned config.json");
        assert!(
            !cfg_ft.model.grad_checkpoint,
            "--finetune --no-grad-checkpoint must persist grad_checkpoint == false"
        );

        // Resume the grad_checkpoint=true checkpoint with `--resume --no-grad-checkpoint`
        let mut resume_no_gc = base_args(ckpt_dir.clone());
        resume_no_gc.data = Some(corpus_path);
        resume_no_gc.resume = true;
        resume_no_gc.steps = 2;
        resume_no_gc.no_grad_checkpoint = true;
        let resume_sum =
            run_train(&resume_no_gc).expect("--resume --no-grad-checkpoint must succeed");
        assert_eq!(resume_sum.steps_completed, 4);
        assert!(resume_sum.final_train_loss.is_finite());

        let cfg_after = load_checkpoint_config(&ckpt_dir).expect("load resumed config.json");
        assert!(
            !cfg_after.model.grad_checkpoint,
            "--resume --no-grad-checkpoint must switch and persist grad_checkpoint == false in config.json"
        );

        let _ = fs::remove_dir_all(&tmp);
    }

    #[test]
    fn curriculum_seq_schedule_validation_mapping_and_end_to_end_train() {
        let sched = CurriculumSeqSchedule::parse("256:0.4,512:0.75,1024:1.0")
            .expect("valid curriculum schedule must parse");
        assert_eq!(sched.stages().len(), 3);
        assert_eq!(sched.max_seq_len(), 1024);

        assert_eq!(sched.seq_len_for_step(1, 100), 256);
        assert_eq!(sched.seq_len_for_step(40, 100), 256);
        assert_eq!(sched.seq_len_for_step(41, 100), 512);
        assert_eq!(sched.seq_len_for_step(75, 100), 512);
        assert_eq!(sched.seq_len_for_step(76, 100), 1024);
        assert_eq!(sched.seq_len_for_step(100, 100), 1024);

        // Strict validation failures
        assert!(CurriculumSeqSchedule::parse("").is_err());
        assert!(CurriculumSeqSchedule::parse("8:1.0").is_err(), "seq_len < 16 must fail");
        assert!(CurriculumSeqSchedule::parse("16:0.0").is_err(), "fraction == 0.0 must fail");
        assert!(CurriculumSeqSchedule::parse("16:1.2").is_err(), "fraction > 1.0 must fail");
        assert!(
            CurriculumSeqSchedule::parse("16:0.5,32:0.5").is_err(),
            "non-strictly-increasing fractions must fail"
        );
        assert!(
            CurriculumSeqSchedule::parse("16:0.6,32:0.4").is_err(),
            "decreasing fractions must fail"
        );

        // End-to-end LM training with --curriculum-seq and exact token accounting
        let tmp = unique_temp_dir("curriculum_seq_e2e");
        let corpus_path = tmp.join("corpus.txt");
        let ckpt_dir = tmp.join("ckpt");
        let corpus = "Curriculum sequence length training test for Spiking-RWKV BitNet!\n".repeat(40);
        fs::write(&corpus_path, &corpus).expect("write corpus");

        let mut args = base_args(ckpt_dir.clone());
        args.data = Some(corpus_path);
        args.steps = 4;
        args.batch_size = Some(2);
        args.grad_accum = 1;
        args.seq_len = Some(32);
        args.eval_every = 4;
        args.save_every = 4;
        args.train_fast = true;
        args.curriculum_seq = Some("16:0.5,32:1.0".to_string());

        let summary = run_train(&args).expect("curriculum-seq training must succeed");
        assert_eq!(summary.steps_completed, 4);
        assert!(summary.final_train_loss.is_finite());

        // Steps 1..2 use seq_len=16 (2*16*2 = 64 tok), steps 3..4 use seq_len=32 (2*32*2 = 128 tok) => exact 192 tokens!
        let st = load_trainer_state(&ckpt_dir)
            .expect("load trainer state")
            .expect("trainer_state.json must exist");
        assert_eq!(st.tokens_seen, 2 * 16 + 2 * 16 + 2 * 32 + 2 * 32);

        let _ = fs::remove_dir_all(&tmp);
    }

    #[test]
    fn progressive_grow_schedule_parsing_and_end_to_end_training() {
        let sched_a = ProgressiveGrowSchedule::parse("step=100:width+64,step=200:depth+1")
            .expect("step=N:kind+M syntax must parse");
        let sched_b = ProgressiveGrowSchedule::parse("100:width:64,200:depth:1")
            .expect("N:kind:M syntax must parse");
        assert_eq!(sched_a, sched_b);
        assert_eq!(sched_a.events().len(), 2);
        assert_eq!(
            sched_a.events_at_step(100),
            vec![ProgressiveGrowEvent {
                step: 100,
                action: ProgressiveGrowAction::Width { delta_ch: 64 }
            }]
        );
        assert_eq!(
            sched_a.events_at_step(200),
            vec![ProgressiveGrowEvent {
                step: 200,
                action: ProgressiveGrowAction::Depth { count: 1 }
            }]
        );
        assert!(sched_a.events_at_step(150).is_empty());

        // Validation errors
        assert!(ProgressiveGrowSchedule::parse("").is_err());
        assert!(ProgressiveGrowSchedule::parse("step=0:width+32").is_err());
        assert!(
            ProgressiveGrowSchedule::parse("step=10:width+17").is_err(),
            "non-32-aligned width delta must fail"
        );
        assert!(ProgressiveGrowSchedule::parse("step=10:depth+0").is_err());
        assert!(
            ProgressiveGrowSchedule::parse("step=20:depth+1,step=10:width+32").is_err(),
            "decreasing step order must fail"
        );

        // End-to-end progressive grow mid-run with --train-fast (width +32 at step 2, depth +1 at step 3)
        let tmp = unique_temp_dir("progressive_grow_e2e");
        let corpus_path = tmp.join("corpus.txt");
        let ckpt_dir = tmp.join("ckpt");
        let corpus = "Progressive growing pretraining identity-preserving width and depth!\n".repeat(32);
        fs::write(&corpus_path, &corpus).expect("write corpus");

        let mut args = base_args(ckpt_dir.clone());
        args.data = Some(corpus_path);
        args.steps = 4;
        args.batch_size = Some(2);
        args.seq_len = Some(16);
        args.d_model = Some(32);
        args.n_layers = Some(2);
        args.ffn_mult = Some(4); // d_ffn = 128 == min_ffn_width_for_model(32)
        args.eval_every = 4;
        args.save_every = 4;
        args.train_fast = true;
        args.progressive_grow = Some("step=2:width+32,step=3:depth+1".to_string());

        let summary = run_train(&args).expect("progressive-grow training must succeed");
        assert_eq!(summary.steps_completed, 4);
        assert!(summary.final_train_loss.is_finite());

        let (reloaded_model, reloaded_cfg) =
            load_checkpoint(&ckpt_dir, &select_inference_device().0)
                .expect("grown checkpoint must reload cleanly");
        assert_eq!(reloaded_cfg.model.n_layers, 3);
        assert_eq!(reloaded_model.blocks.len(), 3);
        assert_eq!(
            reloaded_cfg.model.resolved_d_ffn_per_layer(),
            vec![160, 160, 160]
        );

        let _ = fs::remove_dir_all(&tmp);
    }

    #[test]
    fn async_checkpoint_writer_atomic_flush_on_drop_and_end_to_end_train() {
        let tmp = unique_temp_dir("async_ckpt_writer");
        let ckpt_drop_dir = tmp.join("ckpt_drop");
        let ckpt_e2e_dir = tmp.join("ckpt_e2e");

        // 1. Direct AsyncCheckpointWriter test verifying atomic flush strictly on Drop!
        let (device, _) = select_inference_device();
        device.seed(77);
        let cfg = SpikingRwkvConfig::new(256, 16, 1).with_ffn_mult(2);
        let model = cfg.init(&device);
        let ckpt_cfg = CheckpointConfig {
            model: cfg.clone(),
            tokenizer: TextTokenizer::byte().metadata(),
        };
        let expected_state = TrainerState {
            completed_steps: 42,
            best_val_loss: Some(1.234),
            tokens_seen: 9999,
        };
        {
            let mut writer = AsyncCheckpointWriter::new().expect("spawn async writer");
            // Submit twice back-to-back to exercise in-flight join before next save.
            writer
                .submit_checkpoint(
                    ckpt_drop_dir.clone(),
                    &model,
                    ckpt_cfg.clone(),
                    Some(TrainerState {
                        completed_steps: 21,
                        best_val_loss: Some(2.0),
                        tokens_seen: 5000,
                    }),
                )
                .expect("submit #1");
            writer
                .submit_checkpoint(
                    ckpt_drop_dir.clone(),
                    &model,
                    ckpt_cfg.clone(),
                    Some(expected_state.clone()),
                )
                .expect("submit #2");
            // Drop `writer` without calling `finish()` explicitly: Drop must flush atomically!
        }

        assert!(ckpt_drop_dir.join(WEIGHTS_FILENAME).exists());
        assert!(ckpt_drop_dir.join(CONFIG_FILENAME).exists());
        assert!(ckpt_drop_dir.join(TRAINER_STATE_FILENAME).exists());
        assert!(
            !ckpt_drop_dir.join(WEIGHTS_TMP_FILENAME).exists(),
            "no leftover tmp weights file after Drop flush"
        );
        assert!(
            !ckpt_drop_dir.join(CONFIG_TMP_FILENAME).exists(),
            "no leftover tmp config file after Drop flush"
        );
        assert!(
            !ckpt_drop_dir.join(TRAINER_STATE_TMP_FILENAME).exists(),
            "no leftover tmp trainer_state file after Drop flush"
        );
        let loaded_state = load_trainer_state(&ckpt_drop_dir)
            .expect("read trainer_state")
            .expect("trainer_state must be present");
        assert_eq!(loaded_state, expected_state);
        let (_reloaded, loaded_cfg) =
            load_checkpoint(&ckpt_drop_dir, &device).expect("reloaded async checkpoint must be valid");
        assert_eq!(loaded_cfg, ckpt_cfg);

        // 2. End-to-end `run_train` with `--async-save --ram-resident`
        let corpus_path = tmp.join("corpus.txt");
        let bin_path = tmp.join("corpus.bin");
        let corpus = "Zero-stall async checkpoint writer and ram-resident dataset test!\n".repeat(40);
        fs::write(&corpus_path, &corpus).expect("write corpus");
        prepare_binary_dataset(&corpus_path, &TextTokenizer::byte(), &bin_path)
            .expect("prepare binary dataset");

        let mut args = base_args(ckpt_e2e_dir.clone());
        args.data_bin = Some(bin_path);
        args.steps = 4;
        args.eval_every = 2;
        args.save_every = 2;
        args.async_save = true;
        args.ram_resident = true;

        let summary = run_train(&args).expect("async-save + ram-resident training must succeed");
        assert_eq!(summary.steps_completed, 4);
        assert!(summary.final_train_loss.is_finite());
        assert!(ckpt_e2e_dir.join(WEIGHTS_FILENAME).exists());
        assert!(ckpt_e2e_dir.join(BEST_WEIGHTS_FILENAME).exists());
        assert!(!ckpt_e2e_dir.join(WEIGHTS_TMP_FILENAME).exists());
        assert!(!ckpt_e2e_dir.join(BEST_WEIGHTS_TMP_FILENAME).exists());
        let (_m2, _c2) = load_checkpoint(&ckpt_e2e_dir, &device)
            .expect("e2e async-save checkpoint must reload cleanly");

        let _ = fs::remove_dir_all(&tmp);
    }

    #[test]
    fn spikecore_v1_2_cli_flags_parse_and_train_cleanly() {
        let parsed = CliArgs::try_parse_from([
            "snn-cli",
            "--data",
            "dummy.txt",
            "--ddp-int8-sync",
            "--optim-cpu-offload",
            "--grad-checkpoint-every",
            "2",
            "--master-bf16-sr",
            "--sparse-spike-dw",
            "--optim-muon",
            "--flip-dampen-thresh",
            "0.05",
            "--async-save",
            "--ram-resident",
            "--curriculum-seq",
            "16:0.5,32:1.0",
            "--progressive-grow",
            "step=2:width+32,step=3:depth+1",
        ])
        .expect("all SpikeCore v1.1-v1.2 CLI flags must parse");

        assert!(parsed.ddp_int8_sync);
        assert!(parsed.optim_cpu_offload);
        assert_eq!(parsed.grad_checkpoint_every, Some(2));
        assert!(parsed.master_bf16_sr);
        assert!(parsed.sparse_spike_dw);
        assert!(parsed.optim_muon);
        assert!((parsed.flip_dampen_thresh - 0.05).abs() < 1e-6);
        assert!(parsed.async_save);
        assert!(parsed.ram_resident);
        assert_eq!(parsed.curriculum_seq.as_deref(), Some("16:0.5,32:1.0"));
        assert_eq!(
            parsed.progressive_grow.as_deref(),
            Some("step=2:width+32,step=3:depth+1")
        );

        let tmp = unique_temp_dir("spikecore_v1_2_flags_e2e");
        let corpus_path = tmp.join("corpus.txt");
        let ckpt_dir = tmp.join("ckpt");
        let corpus = "SpikeCore v1.2 full accelerator integration test corpus.\n".repeat(40);
        fs::write(&corpus_path, &corpus).expect("write corpus");

        let mut args = base_args(ckpt_dir.clone());
        args.data = Some(corpus_path);
        args.steps = 3;
        args.batch_size = Some(2);
        args.seq_len = Some(16);
        args.d_model = Some(32);
        args.n_layers = Some(2);
        args.ffn_mult = Some(2);
        args.eval_every = 3;
        args.save_every = 3;
        args.train_fast = true;
        args.grad_checkpoint_every = Some(2);
        args.sparse_spike_dw = true;
        args.optim_cpu_offload = true;
        args.master_bf16_sr = true;
        args.optim_muon = true;
        args.flip_dampen_thresh = 0.05;
        args.async_save = true;
        args.ram_resident = true;

        let summary = run_train(&args).expect("SpikeCore v1.2 combined flags run_train must succeed");
        assert_eq!(summary.steps_completed, 3);
        assert!(summary.final_train_loss.is_finite());

        let cfg = load_checkpoint_config(&ckpt_dir).expect("load config.json");
        assert_eq!(cfg.model.grad_checkpoint_every, 2);

        let _ = fs::remove_dir_all(&tmp);
    }
}
