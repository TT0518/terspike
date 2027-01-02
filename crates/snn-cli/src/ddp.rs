//! Lightweight Pure-Rust Multi-GPU Synchronous Data-Parallel (Sync-DDP) engine.
//!
//! Designed for 2+ CUDA GPUs (including mixed internal + eGPU setups) with **zero NCCL
//! dependency** and **zero new external crates**:
//! - Spawns `world_size` persistent OS worker threads pinned to their dedicated Burn
//!   [`Device`] (`Device::cuda(dev_id)` under `cuda`, `Device::flex()` under `cpu`) so
//!   CUDA contexts stay bound to the same thread for the entire run.
//! - Each rank runs `grad_accum` disjoint microbatches concurrently on its own GPU
//!   (with full `--bf16`, `--grad-checkpoint`, `--anchored-decay`, `--sft`, and
//!   `--kd-teacher` support).
//! - Once per optimizer step (after local gradient accumulation), streams gradients
//!   parameter-by-parameter via Burn's [`ModuleVisitor`] / [`GradientsParams`] API through
//!   a lockstep ping-pong CPU barrier, dropping each local GPU gradient tensor before
//!   allocating the averaged tensor so extra GPU VRAM stays minimal (~1 parameter at a time).
//! - By default (`--ddp-bf16-sync`), large 2D weight gradients (`numel > 4096`) are cast to
//!   BF16 on GPU before D2H and cast back to FP32 on GPU after H2D, cutting PCIe/eGPU transfer
//!   bytes in half while keeping all small/1D gradients (`<= 4096`: LayerNorm, biases,
//!   `time_decay_raw`, scales) in exact FP32 + FP64 deterministic averaging. Passing
//!   `--no-ddp-bf16-sync` / `--ddp-bf16-sync=false` forces exact FP32 wire sync for every
//!   parameter.
//! - Broadcasts bit-identical averaged gradients back to every rank and runs identical
//!   grad-clip + AdamW updates on every replica.
//! - Validation, checkpointing (`latest.safetensors`, `best.safetensors`, `config.json`,
//!   `trainer_state.json`, `metrics.jsonl`), `--sample-prompt`, and `--export-packed` run
//!   on Rank 0 so checkpoints remain 100% single-GPU compatible.

use std::collections::{HashMap, HashSet};
use std::fs;
use std::path::{Path, PathBuf};
use std::sync::mpsc::{self, Receiver, Sender, SyncSender, TryRecvError};
use std::sync::{Arc, Condvar, Mutex};
use std::thread::{self, JoinHandle};
use std::time::Instant;

use anyhow::{Context, Result, bail};
use burn::grad_clipping::GradientClippingConfig;
use burn::module::{Module, ModuleVisitor, Param, ParamId};
use burn::nn::loss::CrossEntropyLossConfig;
use burn::optim::{AdamWConfig, GradientsAccumulator, GradientsParams};
use burn::prelude::*;
use burn::store::{ModuleSnapshot, SafetensorsStore};
use burn::tensor::{DType, FloatDType, bf16};
use rand::rngs::StdRng;
use rand::{Rng, SeedableRng};
use snn_kernels::train_fast::{
    DDP_INT8_BLOCK_SIZE, GpuInt8GradPacket, average_int8_grad_packets_parallel,
    dequantize_grad_blockwise_int8_gpu, quantize_grad_blockwise_int8_gpu,
};
use snn_model::{AmpPolicy, PrecisionMode, SpikingRwkv, SpikingRwkvConfig};

use crate::data::{
    PrefetchBatchSampler, PrefetchedBatch, SftDataset, TextTokenizer, TokenDataset,
    is_bin_dataset_file,
};
use crate::fast_optim::{FastAdamWConfig, FastAdamWOptimizer, FastOptimMode};
use crate::{
    CONFIG_FILENAME, CheckpointConfig, CliArgs, LrSchedule, MetricsRecord, TrainProfileAccumulator,
    TrainStepTimings, TrainSummary, TrainerState, TrainingDataset, WEIGHTS_FILENAME,
    append_metrics_jsonl, evaluate_validation, export_packed_checkpoint, format_eta,
    format_token_count, generate_packed_sample, kd_hidden_mse_loss, kd_kl_divergence_loss, load_checkpoint, load_checkpoint_config, load_trainer_state,
    load_weights_into_model, log_amp_policy_warning, masked_cross_entropy_loss,
    resolve_generation_tokenizer, resolve_precision_override, resolve_step_lr_with_schedule,
    resolve_warmup_steps, save_best_checkpoint_atomic, save_checkpoint_atomic,
    save_trainer_state_atomic, select_inference_device_at,
};

/// Parses `--devices <COMMA_LIST>` (e.g. `"0"`, `"0,1"`, `"1,0"`) into validated unique GPU indices.
///
/// Rejects empty strings, empty comma items, negative or non-numeric entries, and duplicate IDs.
pub fn parse_devices(raw: &str) -> Result<Vec<usize>> {
    let trimmed = raw.trim();
    if trimmed.is_empty() {
        bail!("--devices must not be empty (expected comma-separated GPU indices, e.g. '0,1')");
    }

    let mut devices = Vec::new();
    let mut seen = HashSet::new();
    for part in trimmed.split(',') {
        let token = part.trim();
        if token.is_empty() {
            bail!("invalid empty entry in --devices '{raw}' (expected e.g. '0,1')");
        }
        let dev_id: usize = token.parse().with_context(|| {
            format!("invalid device index '{token}' in --devices '{raw}' (expected non-negative integer)")
        })?;
        if !seen.insert(dev_id) {
            bail!(
                "duplicate device index {dev_id} in --devices '{raw}'; each device index must be unique"
            );
        }
        devices.push(dev_id);
    }

    Ok(devices)
}

/// Resolves optional `--devices` CLI flag into a non-empty list of device indices (defaults to `[0]`).
pub fn resolve_devices(devices_arg: Option<&str>) -> Result<Vec<usize>> {
    match devices_arg {
        Some(raw) => parse_devices(raw),
        None => Ok(vec![0]),
    }
}

/// Host-side compact training microbatch sent from the coordinator thread to a DDP worker thread.
#[derive(Debug, Clone)]
pub enum MicroBatch {
    /// Language-modeling next-token prediction batch (`[batch_size, seq_len]`).
    Lm {
        batch_size: usize,
        seq_len: usize,
        inputs: Vec<i64>,
        targets: Vec<i64>,
    },
    /// Masked SFT batch (`[batch_size, seq_len]` with FP32 `loss_mask`).
    Sft {
        batch_size: usize,
        seq_len: usize,
        inputs: Vec<i64>,
        targets: Vec<i64>,
        loss_mask: Vec<f32>,
    },
}

impl MicroBatch {
    /// Converts a background-sampled [`PrefetchedBatch`] into a DDP [`MicroBatch`].
    pub fn from_prefetched(batch: PrefetchedBatch) -> Self {
        match batch.loss_mask {
            Some(loss_mask) => Self::Sft {
                batch_size: batch.batch_size,
                seq_len: batch.seq_len,
                inputs: batch.inputs,
                targets: batch.targets,
                loss_mask,
            },
            None => Self::Lm {
                batch_size: batch.batch_size,
                seq_len: batch.seq_len,
                inputs: batch.inputs,
                targets: batch.targets,
            },
        }
    }
}

/// Samples a single LM training microbatch into host memory using the exact same RNG sequence
/// as [`TokenDataset::sample_train_batch`].
pub fn sample_lm_microbatch(
    ds: &TokenDataset,
    batch_size: usize,
    seq_len: usize,
    rng: &mut impl Rng,
) -> Result<MicroBatch> {
    if batch_size == 0 || seq_len == 0 {
        bail!("batch_size ({batch_size}) and seq_len ({seq_len}) must be > 0");
    }
    let tokens = ds.train_tokens();
    if tokens.len() <= seq_len {
        bail!(
            "Train split has {} tokens, which is too short for seq_len={seq_len} (need at least {})",
            tokens.len(),
            seq_len + 1
        );
    }

    let max_start = tokens.len() - seq_len - 1;
    let total_elems = batch_size * seq_len;
    let mut inputs = Vec::with_capacity(total_elems);
    let mut targets = Vec::with_capacity(total_elems);
    for _ in 0..batch_size {
        let start = rng.random_range(0..=max_start);
        tokens.extend_i64_range(start, seq_len, &mut inputs);
        tokens.extend_i64_range(start + 1, seq_len, &mut targets);
    }

    Ok(MicroBatch::Lm {
        batch_size,
        seq_len,
        inputs,
        targets,
    })
}

/// Samples a single SFT training microbatch into host memory using the exact same RNG sequence
/// as [`SftDataset::sample_train_batch`].
pub fn sample_sft_microbatch(
    ds: &SftDataset,
    batch_size: usize,
    seq_len: usize,
    rng: &mut impl Rng,
) -> Result<MicroBatch> {
    if batch_size == 0 || seq_len == 0 {
        bail!("batch_size ({batch_size}) and seq_len ({seq_len}) must be > 0");
    }
    let samples = ds.train_samples();
    if samples.is_empty() {
        bail!("Train SFT split is empty");
    }

    let pad_id = ds.pad_id();
    let total_elems = batch_size * seq_len;
    let mut inputs = Vec::with_capacity(total_elems);
    let mut targets = Vec::with_capacity(total_elems);
    let mut loss_mask = Vec::with_capacity(total_elems);

    for _ in 0..batch_size {
        let idx = rng.random_range(0..samples.len());
        let sample = &samples[idx];
        let pairs = sample.tokens.len().saturating_sub(1).min(seq_len);

        for t in 0..pairs {
            inputs.push(sample.tokens[t] as i64);
            targets.push(sample.tokens[t + 1] as i64);
            loss_mask.push(sample.token_mask[t + 1]);
        }
        for _ in pairs..seq_len {
            inputs.push(pad_id as i64);
            targets.push(pad_id as i64);
            loss_mask.push(0.0f32);
        }
    }

    Ok(MicroBatch::Sft {
        batch_size,
        seq_len,
        inputs,
        targets,
        loss_mask,
    })
}

fn sample_dataset_microbatch(
    dataset: &TrainingDataset,
    batch_size: usize,
    seq_len: usize,
    rng: &mut impl Rng,
) -> Result<MicroBatch> {
    match dataset {
        TrainingDataset::Lm(lm_ds) => sample_lm_microbatch(lm_ds, batch_size, seq_len, rng),
        TrainingDataset::Sft(sft_ds) => sample_sft_microbatch(sft_ds, batch_size, seq_len, rng),
    }
}

/// Extracts all floating-point parameter tensors of `model` in deterministic `Module::visit` order.
pub fn extract_model_params(model: &SpikingRwkv) -> Result<Vec<(Vec<usize>, Vec<f32>)>> {
    struct ParamExtractor {
        params: Vec<(Vec<usize>, Vec<f32>)>,
        error: Option<anyhow::Error>,
    }

    impl ModuleVisitor for ParamExtractor {
        fn visit_float<const D: usize>(&mut self, param: &Param<Tensor<D>>) {
            if self.error.is_some() {
                return;
            }
            let val = param.val();
            let shape = val.dims().to_vec();
            match val.cast(FloatDType::F32).into_data().try_to_vec::<f32>() {
                Ok(v) => self.params.push((shape, v)),
                Err(e) => {
                    self.error = Some(anyhow::anyhow!(
                        "failed to extract parameter {:?} as f32: {e:?}",
                        param.id
                    ));
                }
            }
        }
    }

    let mut visitor = ParamExtractor {
        params: Vec::new(),
        error: None,
    };
    model.visit(&mut visitor);
    if let Some(err) = visitor.error {
        return Err(err);
    }
    Ok(visitor.params)
}

// ============================================================================
// Pure-Rust Ping-Pong Lockstep Gradient All-Reduce Bus (BF16 + Exact FP32 Wire)
// ============================================================================

/// Minimum parameter element count (`numel > 4096`) eligible for GPU-side BF16 wire compression
/// during Multi-GPU Sync-DDP all-reduce. Parameters with `numel <= 4096` (LayerNorm weights/biases,
/// `time_decay_raw`, LoRA biases, scales) always synchronize in exact FP32 + FP64 averaging.
pub const DDP_BF16_SYNC_MIN_ELEMS: usize = 4096;

/// Minimum parameter element count (`numel > 4096`) eligible for symmetric INT8 + Error-Feedback
/// wire compression during Multi-GPU Sync-DDP all-reduce (`--ddp-int8-sync`).
/// All 1D parameters and small tensors (`numel <= 4096`) stay in exact FP32 + FP64 averaging.
pub const DDP_INT8_SYNC_MIN_ELEMS: usize = DDP_BF16_SYNC_MIN_ELEMS;

/// Minimum tensor length for parallelizing CPU all-reduce across threads via `std::thread::scope`.
const PARALLEL_REDUCE_MIN_ELEMS: usize = 262_144;

/// Quantizes a gradient slice symmetrically to `i8` (`[-127, 127]`) with FP32 scale
/// `s = max(|g + e_t|) / 127.0`, updating `residual` in-place to `e_{t+1} = (g + e_t) - s * q_i8`.
///
/// Preserves the telescoping conservation identity across steps:
/// `sum_{t=0}^{T-1} (s_t * q_t) = (sum_{t=0}^{T-1} g_t) + e_0 - e_T`,
/// ensuring zero gradient signal is permanently lost due to quantization rounding.
pub fn quantize_grad_int8_with_ef(grad: &[f32], residual: &mut Vec<f32>) -> (Vec<i8>, f32) {
    let n = grad.len();
    if residual.len() != n {
        residual.clear();
        residual.resize(n, 0.0f32);
    }
    if n == 0 {
        return (Vec::new(), 0.0f32);
    }

    let mut max_abs = 0.0f32;
    for (&g, &e) in grad.iter().zip(residual.iter()) {
        let a = (g + e).abs();
        if a > max_abs {
            max_abs = a;
        }
    }

    if max_abs == 0.0f32 || !max_abs.is_finite() {
        if max_abs == 0.0f32 {
            residual.fill(0.0f32);
        }
        return (vec![0i8; n], 0.0f32);
    }

    let scale = max_abs / 127.0f32;
    let inv_scale = 127.0f32 / max_abs;
    let mut q = Vec::with_capacity(n);
    for (&g, e) in grad.iter().zip(residual.iter_mut()) {
        let g_tilde = g + *e;
        let q_i8 = (g_tilde * inv_scale)
            .round()
            .clamp(-127.0f32, 127.0f32) as i8;
        q.push(q_i8);
        *e = g_tilde - (q_i8 as f32) * scale;
    }

    (q, scale)
}

/// Dequantizes a symmetric INT8 gradient payload `(q, scale)` back into FP32.
pub fn dequantize_grad_int8(q: &[i8], scale: f32) -> Vec<f32> {
    q.iter().map(|&v| (v as f32) * scale).collect()
}

/// Per-rank host-RAM Error-Feedback residual map for `--ddp-int8-sync`.
///
/// Tracks `e_t = g_tilde - s * q_i8` per large 2D parameter (`numel > 4096`) with zero extra
/// GPU VRAM consumption.
#[derive(Debug, Default)]
pub struct DdpInt8ErrorFeedback {
    residuals: HashMap<ParamId, Vec<f32>>,
}

impl DdpInt8ErrorFeedback {
    /// Creates an empty Error-Feedback residual tracker.
    pub fn new() -> Self {
        Self::default()
    }

    /// Adds previous residual `e_t` to `grad`, symmetrically quantizes to `i8` (`[-127, 127]`)
    /// with FP32 scale `s = max(|g + e_t|) / 127.0`, and updates `e_{t+1}` in-place.
    pub fn compress_param(&mut self, param_id: ParamId, grad: &[f32]) -> (Vec<i8>, f32) {
        let residual = self.residuals.entry(param_id).or_default();
        quantize_grad_int8_with_ef(grad, residual)
    }

    /// Returns the stored residual buffer for `param_id`, if any.
    pub fn residual(&self, param_id: &ParamId) -> Option<&[f32]> {
        self.residuals.get(param_id).map(Vec::as_slice)
    }

    /// Clears all stored Error-Feedback residuals.
    pub fn clear(&mut self) {
        self.residuals.clear();
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum GradWireKind {
    Fp32,
    Bf16,
    #[cfg(test)]
    Int8,
    GpuInt8,
}

impl GradWireKind {
    const fn as_str(self) -> &'static str {
        match self {
            Self::Fp32 => "FP32",
            Self::Bf16 => "BF16",
            #[cfg(test)]
            Self::Int8 => "INT8",
            Self::GpuInt8 => "GPU-INT8-BLK256",
        }
    }
}

/// Legacy per-tensor symmetric INT8 compressed gradient payload (`1 B/elem + 4 B` FP32 scale),
/// retained for Error-Feedback conservation unit tests.
#[cfg(test)]
#[derive(Clone, Debug)]
struct Int8GradWire {
    q: Vec<i8>,
    scale: f32,
    shape: Vec<usize>,
}

#[cfg(test)]
impl Int8GradWire {
    #[inline]
    fn wire_bytes(&self) -> usize {
        self.q.len() + std::mem::size_of::<f32>()
    }
}

/// GPU-side blockwise symmetric INT8 compressed gradient payload (`256`-element blocks,
/// `~1.0156 B/elem` PCIe D2H/H2D, zero extra persistent GPU VRAM).
#[derive(Clone, Debug)]
struct GpuInt8GradWire {
    packet: Arc<GpuInt8GradPacket>,
}

impl GpuInt8GradWire {
    #[cfg(test)]
    #[inline]
    fn wire_bytes(&self) -> usize {
        self.packet.q_i8.len() + self.packet.scales_f32.len() * std::mem::size_of::<f32>()
    }
}

#[inline]
fn zero_gpu_int8_packet(numel: usize) -> GpuInt8GradPacket {
    GpuInt8GradPacket {
        q_i8: vec![0i8; numel],
        scales_f32: vec![0.0f32; numel.div_ceil(DDP_INT8_BLOCK_SIZE)],
        numel,
    }
}

/// Host-side gradient wire buffer carrying raw `TensorData` or blockwise INT8 packets.
enum GradWire {
    /// Exact FP32 wire (`4 B/elem`), averaged in deterministic FP64.
    Fp32(TensorData),
    /// Compressed BF16 wire (`2 B/elem`, cast on GPU before D2H & after H2D), averaged in FP32.
    Bf16(TensorData),
    /// Legacy per-tensor symmetric INT8 wire (`1 B/elem + 4 B scale`, with per-rank Error-Feedback),
    /// dequantized & averaged in FP32 across ranks.
    #[cfg(test)]
    Int8(Int8GradWire),
    /// GPU-side blockwise symmetric INT8 wire (`256`-elem blocks, `~1.0156 B/elem` D2H/H2D),
    /// averaged in parallel on CPU and dequantized back on GPU.
    GpuInt8(GpuInt8GradWire),
}

impl GradWire {
    #[inline]
    fn kind(&self) -> GradWireKind {
        match self {
            Self::Fp32(_) => GradWireKind::Fp32,
            Self::Bf16(_) => GradWireKind::Bf16,
            #[cfg(test)]
            Self::Int8(_) => GradWireKind::Int8,
            Self::GpuInt8(_) => GradWireKind::GpuInt8,
        }
    }

    #[inline]
    fn num_elements(&self) -> usize {
        match self {
            Self::Fp32(d) | Self::Bf16(d) => d.num_elements(),
            #[cfg(test)]
            Self::Int8(w) => w.q.len(),
            Self::GpuInt8(w) => w.packet.numel,
        }
    }

    #[cfg(test)]
    #[inline]
    fn wire_bytes(&self) -> usize {
        match self {
            Self::Fp32(d) | Self::Bf16(d) => d.bytes().len(),
            Self::Int8(w) => w.wire_bytes(),
            Self::GpuInt8(w) => w.wire_bytes(),
        }
    }
}

struct ReduceSlot {
    generation: Option<u64>,
    arrived: usize,
    done: bool,
    incoming: Vec<Option<GradWire>>,
    outputs: Vec<Option<GradWire>>,
    /// Reusable accumulation scratch for `world_size > 2` BF16 reductions.
    scratch_f32: Vec<f32>,
    /// Reusable accumulation scratch for `world_size > 2` FP32 reductions.
    scratch_f64: Vec<f64>,
}

impl ReduceSlot {
    fn new(world_size: usize) -> Self {
        Self {
            generation: None,
            arrived: 0,
            done: false,
            incoming: (0..world_size).map(|_| None).collect(),
            outputs: (0..world_size).map(|_| None).collect(),
            scratch_f32: Vec::new(),
            scratch_f64: Vec::new(),
        }
    }

    fn reset(&mut self, generation: u64) {
        self.generation = Some(generation);
        self.arrived = 0;
        self.done = false;
        for slot in &mut self.incoming {
            *slot = None;
        }
        for slot in &mut self.outputs {
            *slot = None;
        }
    }
}

struct AllReduceState {
    aborted: bool,
    abort_reason: Option<String>,
    slots: [ReduceSlot; 2],
}

/// Lockstep 2-slot ping-pong CPU all-reduce bus shared across `world_size` worker threads.
///
/// Using two alternating slots indexed by `generation % 2` guarantees that no fast rank
/// can overwrite slot `g % 2` while any slow rank is still taking its result from `g - 2`,
/// because advancing from `g - 1` to `g` requires all ranks to have completed `g - 1`
/// (and therefore to have already exited `g - 2`).
struct AllReduceBus {
    world_size: usize,
    reduce_threads: usize,
    state: Mutex<AllReduceState>,
    cvar: Condvar,
}

impl AllReduceBus {
    fn new(world_size: usize) -> Arc<Self> {
        assert!(world_size >= 2, "AllReduceBus requires world_size >= 2");
        let reduce_threads = thread::available_parallelism()
            .map(|n| n.get())
            .unwrap_or(4)
            .clamp(1, 8);
        Arc::new(Self {
            world_size,
            reduce_threads,
            state: Mutex::new(AllReduceState {
                aborted: false,
                abort_reason: None,
                slots: [ReduceSlot::new(world_size), ReduceSlot::new(world_size)],
            }),
            cvar: Condvar::new(),
        })
    }

    fn abort(&self, reason: impl Into<String>) {
        if let Ok(mut guard) = self.state.lock() {
            guard.aborted = true;
            if guard.abort_reason.is_none() {
                guard.abort_reason = Some(reason.into());
            }
            self.cvar.notify_all();
        }
    }

    fn all_reduce_param(
        &self,
        rank: usize,
        generation: u64,
        local_grad: Option<GradWire>,
    ) -> Result<Option<GradWire>> {
        let slot_idx = (generation & 1) as usize;
        let mut guard = self
            .state
            .lock()
            .map_err(|_| anyhow::anyhow!("DDP AllReduceBus mutex poisoned"))?;

        if guard.aborted {
            let reason = guard
                .abort_reason
                .as_deref()
                .unwrap_or("aborted by another rank");
            bail!("DDP all-reduce aborted: {reason}");
        }

        let slot = &mut guard.slots[slot_idx];
        if slot.generation != Some(generation) {
            slot.reset(generation);
        }
        slot.incoming[rank] = local_grad;
        slot.arrived += 1;

        if slot.arrived == self.world_size {
            let reduced = reduce_slot_in_place(slot, self.world_size, self.reduce_threads);
            match reduced {
                Ok(()) => {
                    slot.done = true;
                    let out = slot.outputs[rank].take();
                    self.cvar.notify_all();
                    return Ok(out);
                }
                Err(err) => {
                    guard.aborted = true;
                    guard.abort_reason = Some(err.to_string());
                    self.cvar.notify_all();
                    return Err(err);
                }
            }
        }

        while !(guard.aborted
            || (guard.slots[slot_idx].generation == Some(generation)
                && guard.slots[slot_idx].done))
        {
            guard = self
                .cvar
                .wait(guard)
                .map_err(|_| anyhow::anyhow!("DDP AllReduceBus mutex poisoned while waiting"))?;
        }

        if guard.aborted {
            let reason = guard
                .abort_reason
                .as_deref()
                .unwrap_or("aborted by another rank");
            bail!("DDP all-reduce aborted: {reason}");
        }

        Ok(guard.slots[slot_idx].outputs[rank].take())
    }
}

/// Element-wise in-place BF16 average for 2 ranks, writing the exact same BF16 result into both
/// ranks' existing `TensorData` slices (zero allocations, zero clones).
fn avg_two_bf16_in_place(s0: &mut [bf16], s1: &mut [bf16], reduce_threads: usize) {
    if s0.len() >= PARALLEL_REDUCE_MIN_ELEMS && reduce_threads > 1 {
        let chunk_size = s0.len().div_ceil(reduce_threads);
        thread::scope(|scope| {
            for (c0, c1) in s0.chunks_mut(chunk_size).zip(s1.chunks_mut(chunk_size)) {
                scope.spawn(move || {
                    for (a, b) in c0.iter_mut().zip(c1.iter_mut()) {
                        let avg = bf16::from_f32((a.to_f32() + b.to_f32()) * 0.5f32);
                        *a = avg;
                        *b = avg;
                    }
                });
            }
        });
    } else {
        for (a, b) in s0.iter_mut().zip(s1.iter_mut()) {
            let avg = bf16::from_f32((a.to_f32() + b.to_f32()) * 0.5f32);
            *a = avg;
            *b = avg;
        }
    }
}

/// Element-wise in-place exact FP64->FP32 average for 2 ranks, writing the bit-identical result
/// into both ranks' existing `TensorData` slices (zero allocations, zero clones).
fn avg_two_fp32_exact_in_place(s0: &mut [f32], s1: &mut [f32], reduce_threads: usize) {
    if s0.len() >= PARALLEL_REDUCE_MIN_ELEMS && reduce_threads > 1 {
        let chunk_size = s0.len().div_ceil(reduce_threads);
        thread::scope(|scope| {
            for (c0, c1) in s0.chunks_mut(chunk_size).zip(s1.chunks_mut(chunk_size)) {
                scope.spawn(move || {
                    for (a, b) in c0.iter_mut().zip(c1.iter_mut()) {
                        let avg = (((*a) as f64 + (*b) as f64) * 0.5f64) as f32;
                        *a = avg;
                        *b = avg;
                    }
                });
            }
        });
    } else {
        for (a, b) in s0.iter_mut().zip(s1.iter_mut()) {
            let avg = (((*a) as f64 + (*b) as f64) * 0.5f64) as f32;
            *a = avg;
            *b = avg;
        }
    }
}

/// Element-wise dequantized FP32 average of two symmetric INT8 gradient payloads.
#[cfg(test)]
fn avg_two_int8_to_fp32(
    q0: &[i8],
    s0: f32,
    q1: &[i8],
    s1: f32,
    reduce_threads: usize,
) -> Vec<f32> {
    let n = q0.len();
    let mut out = vec![0.0f32; n];
    if n >= PARALLEL_REDUCE_MIN_ELEMS && reduce_threads > 1 {
        let chunk_size = n.div_ceil(reduce_threads);
        thread::scope(|scope| {
            for ((dst, c0), c1) in out
                .chunks_mut(chunk_size)
                .zip(q0.chunks(chunk_size))
                .zip(q1.chunks(chunk_size))
            {
                scope.spawn(move || {
                    for ((d, &a), &b) in dst.iter_mut().zip(c0.iter()).zip(c1.iter()) {
                        *d = ((a as f32) * s0 + (b as f32) * s1) * 0.5f32;
                    }
                });
            }
        });
    } else {
        for ((d, &a), &b) in out.iter_mut().zip(q0.iter()).zip(q1.iter()) {
            *d = ((a as f32) * s0 + (b as f32) * s1) * 0.5f32;
        }
    }
    out
}

/// Deterministically averages per-rank gradient buffers in-place inside `slot`:
/// - `GradWire::Int8`: dequantizes each rank's `(q_i8, scale)` in FP32, averages by `1 / world_size`,
///   and returns bit-identical `GradWire::Fp32` outputs preserving the exact Error-Feedback telescoping sum.
/// - `GradWire::Bf16`: sums in FP32, averages by `1 / world_size`, converts back to BF16.
/// - `GradWire::Fp32`: sums in exact FP64 in fixed rank order `0..world_size`, rounds to FP32.
///
/// Writes bit-identical per-rank [`GradWire`] outputs directly into `slot.outputs`.
fn reduce_slot_in_place(
    slot: &mut ReduceSlot,
    world_size: usize,
    reduce_threads: usize,
) -> Result<()> {
    let first_meta = slot
        .incoming
        .iter()
        .flatten()
        .map(|w| (w.kind(), w.num_elements()))
        .next();
    let Some((wire_kind, expected_len)) = first_meta else {
        return Ok(());
    };

    for (r, item) in slot.incoming.iter().enumerate() {
        if let Some(w) = item {
            if w.kind() != wire_kind {
                bail!(
                    "DDP gradient wire dtype mismatch on rank {r}: expected {}, got {}",
                    wire_kind.as_str(),
                    w.kind().as_str()
                );
            }
            if w.num_elements() != expected_len {
                bail!(
                    "DDP gradient length mismatch on rank {r}: got {} elements, expected {expected_len}",
                    w.num_elements()
                );
            }
        }
    }

    if wire_kind == GradWireKind::GpuInt8 {
        let mut packets: Vec<GpuInt8GradPacket> = Vec::with_capacity(world_size);
        for item in &mut slot.incoming {
            match item.take() {
                Some(GradWire::GpuInt8(w)) => {
                    let pkt = Arc::try_unwrap(w.packet).unwrap_or_else(|arc| (*arc).clone());
                    packets.push(pkt);
                }
                None => {
                    packets.push(zero_gpu_int8_packet(expected_len));
                }
                #[cfg(test)]
                Some(GradWire::Int8(_)) => unreachable!("validated GpuInt8 dtype"),
                Some(GradWire::Bf16(_) | GradWire::Fp32(_)) => {
                    unreachable!("validated GpuInt8 dtype")
                }
            }
        }
        let avg_pkt = Arc::new(average_int8_grad_packets_parallel(&packets));
        for r in 0..world_size {
            if r + 1 == world_size {
                slot.outputs[r] = Some(GradWire::GpuInt8(GpuInt8GradWire { packet: avg_pkt }));
                break;
            }
            slot.outputs[r] = Some(GradWire::GpuInt8(GpuInt8GradWire {
                packet: Arc::clone(&avg_pkt),
            }));
        }
        return Ok(());
    }

    #[cfg(test)]
    if wire_kind == GradWireKind::Int8 {
        if world_size == 2 {
            match (slot.incoming[0].take(), slot.incoming[1].take()) {
                (Some(GradWire::Int8(w0)), Some(GradWire::Int8(w1))) => {
                    let avg = avg_two_int8_to_fp32(
                        &w0.q,
                        w0.scale,
                        &w1.q,
                        w1.scale,
                        reduce_threads,
                    );
                    let data = TensorData::new(avg, w0.shape);
                    slot.outputs[0] = Some(GradWire::Fp32(data.clone()));
                    slot.outputs[1] = Some(GradWire::Fp32(data));
                    return Ok(());
                }
                (Some(GradWire::Int8(w)), None) | (None, Some(GradWire::Int8(w))) => {
                    let half_s = w.scale * 0.5f32;
                    let avg: Vec<f32> = w.q.iter().map(|&v| (v as f32) * half_s).collect();
                    let data = TensorData::new(avg, w.shape);
                    slot.outputs[0] = Some(GradWire::Fp32(data.clone()));
                    slot.outputs[1] = Some(GradWire::Fp32(data));
                    return Ok(());
                }
                _ => unreachable!("first_meta was Some(int8)"),
            }
        }

        // General world_size > 2 deterministic INT8 -> FP32 reduction.
        slot.scratch_f32.clear();
        slot.scratch_f32.resize(expected_len, 0.0f32);
        let mut shape: Option<Vec<usize>> = None;
        for item in &mut slot.incoming {
            match item.take() {
                Some(GradWire::Int8(w)) => {
                    if shape.is_none() {
                        shape = Some(w.shape);
                    }
                    let s = w.scale;
                    for (acc, &qv) in slot.scratch_f32.iter_mut().zip(w.q.iter()) {
                        *acc += (qv as f32) * s;
                    }
                }
                None => {}
                Some(GradWire::Bf16(_) | GradWire::Fp32(_) | GradWire::GpuInt8(_)) => {
                    unreachable!("validated INT8 dtype")
                }
            }
        }
        let inv_w = 1.0f32 / (world_size as f32);
        let avg: Vec<f32> = slot.scratch_f32.iter().map(|&sum| sum * inv_w).collect();
        let data = TensorData::new(avg, shape.expect("at least one rank had INT8 grad"));
        for r in 0..world_size {
            if r + 1 == world_size {
                slot.outputs[r] = Some(GradWire::Fp32(data));
                break;
            }
            slot.outputs[r] = Some(GradWire::Fp32(data.clone()));
        }
        return Ok(());
    }

    if wire_kind == GradWireKind::Bf16 {
        // Zero-allocation, zero-clone fast path for 2-GPU Sync-DDP (e.g. 2x RTX 5060 Ti).
        if world_size == 2 {
            match (slot.incoming[0].take(), slot.incoming[1].take()) {
                (Some(GradWire::Bf16(mut d0)), Some(GradWire::Bf16(mut d1))) => {
                    let s0 = d0
                        .as_mut_slice::<bf16>()
                        .map_err(|e| anyhow::anyhow!("DDP BF16 rank 0 slice error: {e:?}"))?;
                    let s1 = d1
                        .as_mut_slice::<bf16>()
                        .map_err(|e| anyhow::anyhow!("DDP BF16 rank 1 slice error: {e:?}"))?;
                    avg_two_bf16_in_place(s0, s1, reduce_threads);
                    slot.outputs[0] = Some(GradWire::Bf16(d0));
                    slot.outputs[1] = Some(GradWire::Bf16(d1));
                    return Ok(());
                }
                (Some(GradWire::Bf16(mut d)), None) | (None, Some(GradWire::Bf16(mut d))) => {
                    let s = d
                        .as_mut_slice::<bf16>()
                        .map_err(|e| anyhow::anyhow!("DDP BF16 single-rank slice error: {e:?}"))?;
                    for x in s.iter_mut() {
                        *x = bf16::from_f32(x.to_f32() * 0.5f32);
                    }
                    slot.outputs[0] = Some(GradWire::Bf16(d.clone()));
                    slot.outputs[1] = Some(GradWire::Bf16(d));
                    return Ok(());
                }
                _ => unreachable!("first_meta was Some(bf16)"),
            }
        }

        // General world_size > 2 BF16 path reusing slot.scratch_f32 across steps.
        slot.scratch_f32.clear();
        slot.scratch_f32.resize(expected_len, 0.0f32);
        let mut rank_data: Vec<Option<TensorData>> = Vec::with_capacity(world_size);
        let mut has_missing = false;
        for item in &mut slot.incoming {
            match item.take() {
                Some(GradWire::Bf16(d)) => {
                    let s = d
                        .as_slice::<bf16>()
                        .map_err(|e| anyhow::anyhow!("DDP BF16 slice error: {e:?}"))?;
                    for (acc, &val) in slot.scratch_f32.iter_mut().zip(s.iter()) {
                        *acc += val.to_f32();
                    }
                    rank_data.push(Some(d));
                }
                None => {
                    has_missing = true;
                    rank_data.push(None);
                }
                #[cfg(test)]
                Some(GradWire::Int8(_)) => unreachable!("validated BF16 dtype"),
                Some(GradWire::Fp32(_) | GradWire::GpuInt8(_)) => {
                    unreachable!("validated BF16 dtype")
                }
            }
        }
        let inv_w = 1.0f32 / (world_size as f32);
        let mut fallback: Option<TensorData> = None;
        for d in rank_data.iter_mut().flatten() {
            let s = d
                .as_mut_slice::<bf16>()
                .map_err(|e| anyhow::anyhow!("DDP BF16 mut slice error: {e:?}"))?;
            for (dst, &sum) in s.iter_mut().zip(slot.scratch_f32.iter()) {
                *dst = bf16::from_f32(sum * inv_w);
            }
            if has_missing && fallback.is_none() {
                fallback = Some(d.clone());
            }
        }
        for (r, d_opt) in rank_data.into_iter().enumerate() {
            let d = d_opt.unwrap_or_else(|| {
                fallback
                    .as_ref()
                    .expect("at least one rank had gradient")
                    .clone()
            });
            slot.outputs[r] = Some(GradWire::Bf16(d));
        }
        return Ok(());
    }

    // Exact FP32 wire + FP64 deterministic averaging path.
    if world_size == 2 {
        match (slot.incoming[0].take(), slot.incoming[1].take()) {
            (Some(GradWire::Fp32(mut d0)), Some(GradWire::Fp32(mut d1))) => {
                let s0 = d0
                    .as_mut_slice::<f32>()
                    .map_err(|e| anyhow::anyhow!("DDP FP32 rank 0 slice error: {e:?}"))?;
                let s1 = d1
                    .as_mut_slice::<f32>()
                    .map_err(|e| anyhow::anyhow!("DDP FP32 rank 1 slice error: {e:?}"))?;
                avg_two_fp32_exact_in_place(s0, s1, reduce_threads);
                slot.outputs[0] = Some(GradWire::Fp32(d0));
                slot.outputs[1] = Some(GradWire::Fp32(d1));
                return Ok(());
            }
            (Some(GradWire::Fp32(mut d)), None) | (None, Some(GradWire::Fp32(mut d))) => {
                let s = d
                    .as_mut_slice::<f32>()
                    .map_err(|e| anyhow::anyhow!("DDP FP32 single-rank slice error: {e:?}"))?;
                for x in s.iter_mut() {
                    *x = ((*x as f64) * 0.5f64) as f32;
                }
                slot.outputs[0] = Some(GradWire::Fp32(d.clone()));
                slot.outputs[1] = Some(GradWire::Fp32(d));
                return Ok(());
            }
            _ => unreachable!("first_meta was Some(fp32)"),
        }
    }

    // General world_size > 2 exact FP32 path reusing slot.scratch_f64 across steps.
    slot.scratch_f64.clear();
    slot.scratch_f64.resize(expected_len, 0.0f64);
    let mut rank_data: Vec<Option<TensorData>> = Vec::with_capacity(world_size);
    let mut has_missing = false;
    for item in &mut slot.incoming {
        match item.take() {
            Some(GradWire::Fp32(d)) => {
                let s = d
                    .as_slice::<f32>()
                    .map_err(|e| anyhow::anyhow!("DDP FP32 slice error: {e:?}"))?;
                for (acc, &val) in slot.scratch_f64.iter_mut().zip(s.iter()) {
                    *acc += val as f64;
                }
                rank_data.push(Some(d));
            }
            None => {
                has_missing = true;
                rank_data.push(None);
            }
            #[cfg(test)]
            Some(GradWire::Int8(_)) => unreachable!("validated FP32 dtype"),
            Some(GradWire::Bf16(_) | GradWire::GpuInt8(_)) => unreachable!("validated FP32 dtype"),
        }
    }
    let inv_w = 1.0f64 / (world_size as f64);
    let mut fallback: Option<TensorData> = None;
    for d in rank_data.iter_mut().flatten() {
        let s = d
            .as_mut_slice::<f32>()
            .map_err(|e| anyhow::anyhow!("DDP FP32 mut slice error: {e:?}"))?;
        for (dst, &sum) in s.iter_mut().zip(slot.scratch_f64.iter()) {
            *dst = (sum * inv_w) as f32;
        }
        if has_missing && fallback.is_none() {
            fallback = Some(d.clone());
        }
    }
    for (r, d_opt) in rank_data.into_iter().enumerate() {
        let d = d_opt.unwrap_or_else(|| {
            fallback
                .as_ref()
                .expect("at least one rank had gradient")
                .clone()
        });
        slot.outputs[r] = Some(GradWire::Fp32(d));
    }
    Ok(())
}

/// RAII guard that aborts [`AllReduceBus`] (and optional [`BucketAllReduceBus`]) if a worker thread exits abnormally or panics.
struct BusAbortGuard {
    bus: Arc<AllReduceBus>,
    bucket_bus: Option<Arc<BucketAllReduceBus>>,
    armed: bool,
    rank: usize,
}

impl BusAbortGuard {
    fn new(
        bus: Arc<AllReduceBus>,
        bucket_bus: Option<Arc<BucketAllReduceBus>>,
        rank: usize,
    ) -> Self {
        Self {
            bus,
            bucket_bus,
            armed: true,
            rank,
        }
    }

    fn disarm(&mut self) {
        self.armed = false;
    }
}

impl Drop for BusAbortGuard {
    fn drop(&mut self) {
        if self.armed {
            let msg = format!("worker rank {} terminated unexpectedly", self.rank);
            self.bus.abort(msg.clone());
            if let Some(ref bbus) = self.bucket_bus {
                bbus.abort(msg);
            }
        }
    }
}

/// Streams gradients parameter-by-parameter from GPU -> CPU AllReduceBus -> GPU.
struct AllReduceVisitor<'a> {
    rank: usize,
    bus: &'a AllReduceBus,
    gen_counter: &'a mut u64,
    inner_device: &'a Device,
    bf16_sync: bool,
    bf16_min_elems: usize,
    int8_sync: bool,
    int8_min_elems: usize,
    local_grads: GradientsParams,
    avg_grads: GradientsParams,
    error: Option<anyhow::Error>,
}

impl ModuleVisitor for AllReduceVisitor<'_> {
    fn visit_float<const D: usize>(&mut self, param: &Param<Tensor<D>>) {
        if self.error.is_some() {
            return;
        }
        // Skip lockstep barrier for frozen parameters (all ranks share the identical freeze mask;
        // Burn autodiff records no gradient for `require_grad = false` parameters).
        if !param.is_require_grad() {
            let _ = self.local_grads.remove::<D>(param.id);
            return;
        }
        let generation = *self.gen_counter;
        *self.gen_counter += 1;

        // Remove the local GPU gradient tensor BEFORE host averaging and re-upload
        // so GPU memory holds only ~1x model gradients (plus at most 1 parameter in flight).
        let removed = self.local_grads.remove::<D>(param.id);
        let (grad_device, local_wire) = match removed {
            Some(grad_tensor) => {
                let dev = grad_tensor.device();
                let numel = grad_tensor.shape().num_elements();
                let use_int8_wire = self.int8_sync && D >= 2 && numel > self.int8_min_elems;
                let use_bf16_wire = !use_int8_wire
                    && self.bf16_sync
                    && numel > self.bf16_min_elems;
                let wire_res = if use_int8_wire {
                    // GPU-side blockwise INT8 quantization (256-elem blocks, ~1.0156 B/elem D2H,
                    // reads BF16 or F32 directly on GPU with zero extra persistent VRAM).
                    let grad_flat = grad_tensor.reshape([numel]);
                    let packet = quantize_grad_blockwise_int8_gpu(grad_flat);
                    Ok(GradWire::GpuInt8(GpuInt8GradWire {
                        packet: Arc::new(packet),
                    }))
                } else if use_bf16_wire {
                    grad_tensor
                        .cast(FloatDType::BF16)
                        .try_into_data()
                        .map(GradWire::Bf16)
                        .map_err(|e| {
                            anyhow::anyhow!(
                                "rank {} failed reading BF16 gradient for param {:?}: {e:?}",
                                self.rank,
                                param.id
                            )
                        })
                } else {
                    let f32_tensor = if grad_tensor.dtype() == DType::F32 {
                        grad_tensor
                    } else {
                        grad_tensor.cast(FloatDType::F32)
                    };
                    f32_tensor
                        .try_into_data()
                        .map(GradWire::Fp32)
                        .map_err(|e| {
                            anyhow::anyhow!(
                                "rank {} failed reading FP32 gradient for param {:?}: {e:?}",
                                self.rank,
                                param.id
                            )
                        })
                };
                match wire_res {
                    Ok(wire) => (dev, Some(wire)),
                    Err(e) => {
                        self.bus.abort(e.to_string());
                        self.error = Some(e);
                        return;
                    }
                }
            }
            None => (self.inner_device.clone(), None),
        };

        match self.bus.all_reduce_param(self.rank, generation, local_wire) {
            Ok(Some(GradWire::Bf16(avg_data))) => {
                // Upload raw BF16 bytes (2 B/elem) directly to GPU, then widen to FP32 on GPU.
                let avg_tensor = Tensor::<D>::from_data(avg_data, (&grad_device, DType::BF16))
                    .cast(FloatDType::F32);
                self.avg_grads.register::<D>(param.id, avg_tensor);
            }
            Ok(Some(GradWire::Fp32(avg_data))) => {
                let avg_tensor = Tensor::<D>::from_data(avg_data, (&grad_device, DType::F32));
                self.avg_grads.register::<D>(param.id, avg_tensor);
            }
            Ok(Some(GradWire::GpuInt8(w))) => {
                // Upload compressed blockwise INT8 packet (~1.0156 B/elem) H2D and dequantize on GPU.
                let dims = param.val().dims();
                let avg_tensor =
                    dequantize_grad_blockwise_int8_gpu(&w.packet, &grad_device).reshape(dims);
                self.avg_grads.register::<D>(param.id, avg_tensor);
            }
            #[cfg(test)]
            Ok(Some(GradWire::Int8(w))) => {
                let avg = dequantize_grad_int8(&w.q, w.scale);
                let avg_tensor = Tensor::<D>::from_data(
                    TensorData::new(avg, w.shape),
                    (&grad_device, DType::F32),
                );
                self.avg_grads.register::<D>(param.id, avg_tensor);
            }
            Ok(None) => {}
            Err(e) => {
                self.bus.abort(e.to_string());
                self.error = Some(e);
            }
        }
    }
}

#[allow(clippy::too_many_arguments)]
fn sync_gradients_streaming(
    rank: usize,
    bus: &AllReduceBus,
    gen_counter: &mut u64,
    model: &SpikingRwkv,
    local_grads: GradientsParams,
    inner_device: &Device,
    bf16_sync: bool,
    bf16_min_elems: usize,
    int8_sync: bool,
    int8_min_elems: usize,
) -> Result<(GradientsParams, f64)> {
    let sync_start = Instant::now();
    let mut visitor = AllReduceVisitor {
        rank,
        bus,
        gen_counter,
        inner_device,
        bf16_sync,
        bf16_min_elems,
        int8_sync,
        int8_min_elems,
        local_grads,
        avg_grads: GradientsParams::new(),
        error: None,
    };
    model.visit(&mut visitor);
    if let Some(err) = visitor.error {
        return Err(err);
    }
    let sync_ms = sync_start.elapsed().as_secs_f64() * 1000.0;
    Ok((visitor.avg_grads, sync_ms))
}

// ============================================================================
// Bucketed Overlap Gradient All-Reduce (`--ddp-overlap`)
// ============================================================================

/// Default wire byte threshold per overlapped Sync-DDP reduction bucket (`16 MiB`).
pub const DEFAULT_DDP_OVERLAP_BUCKET_BYTES: usize = 16 * 1024 * 1024;

/// Maximum number of extracted gradient buckets queued per rank between GPU D2H producer
/// and background async reduction worker.
const OVERLAP_IN_FLIGHT_BUCKETS: usize = 4;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum BucketWireKind {
    Fp32,
    Bf16,
    Int8,
}

#[derive(Clone, Copy, Debug)]
struct BucketParamMeta {
    id: ParamId,
    offset: usize,
    len: usize,
    wire_kind: BucketWireKind,
}

/// Contiguous bucket of GPU blockwise INT8, BF16, and exact-FP32 gradient payloads dispatched
/// asynchronously from a rank's GPU worker thread to its persistent background [`RankBucketReducer`].
#[derive(Debug, Default)]
struct GradBucket {
    entries: Vec<BucketParamMeta>,
    bf16_buf: Vec<bf16>,
    fp32_buf: Vec<f32>,
    /// Per-parameter GPU-quantized blockwise INT8 packets (incoming D2H payloads).
    int8_packets: Vec<GpuInt8GradPacket>,
    /// Averaged blockwise INT8 packets broadcast across ranks via `Arc` (zero-clone H2D payloads).
    int8_reduced_packets: Vec<Arc<GpuInt8GradPacket>>,
}

impl GradBucket {
    fn new() -> Self {
        Self::default()
    }

    #[inline]
    fn is_empty(&self) -> bool {
        self.entries.is_empty()
    }

    #[inline]
    fn wire_bytes(&self) -> usize {
        let int8_bytes: usize = self
            .int8_packets
            .iter()
            .map(|p| p.q_i8.len() + p.scales_f32.len() * std::mem::size_of::<f32>())
            .sum();
        self.bf16_buf.len() * 2 + self.fp32_buf.len() * 4 + int8_bytes
    }
}

struct BucketReduceSlot {
    generation: Option<u64>,
    arrived: usize,
    done: bool,
    incoming: Vec<Option<GradBucket>>,
    outputs: Vec<Option<GradBucket>>,
    scratch_f32: Vec<f32>,
    scratch_f64: Vec<f64>,
}

impl BucketReduceSlot {
    fn new(world_size: usize) -> Self {
        Self {
            generation: None,
            arrived: 0,
            done: false,
            incoming: (0..world_size).map(|_| None).collect(),
            outputs: (0..world_size).map(|_| None).collect(),
            scratch_f32: Vec::new(),
            scratch_f64: Vec::new(),
        }
    }

    fn reset(&mut self, generation: u64) {
        self.generation = Some(generation);
        self.arrived = 0;
        self.done = false;
        for s in &mut self.incoming {
            *s = None;
        }
        for s in &mut self.outputs {
            *s = None;
        }
    }
}

struct BucketAllReduceState {
    aborted: bool,
    abort_reason: Option<String>,
    slots: [BucketReduceSlot; 2],
}

/// Lockstep 2-slot ping-pong bucket all-reduce bus shared across `world_size` persistent
/// background [`RankBucketReducer`] threads.
///
/// Coalesces parameter gradients into contiguous top-to-bottom buckets (~16 MiB wire bytes each)
/// so GPU BF16 cast + D2H extraction of Bucket `b + 1` and GPU H2D re-upload of Bucket `b - 1`
/// overlap concurrently with cross-rank barrier synchronization and multithreaded CPU averaging
/// of Bucket `b`, while preserving **bit-identical** results vs [`sync_gradients_streaming`].
struct BucketAllReduceBus {
    world_size: usize,
    reduce_threads: usize,
    state: Mutex<BucketAllReduceState>,
    cvar: Condvar,
}

impl BucketAllReduceBus {
    fn new(world_size: usize) -> Arc<Self> {
        assert!(world_size >= 2, "BucketAllReduceBus requires world_size >= 2");
        let reduce_threads = thread::available_parallelism()
            .map(|n| n.get())
            .unwrap_or(4)
            .clamp(1, 8);
        Arc::new(Self {
            world_size,
            reduce_threads,
            state: Mutex::new(BucketAllReduceState {
                aborted: false,
                abort_reason: None,
                slots: [
                    BucketReduceSlot::new(world_size),
                    BucketReduceSlot::new(world_size),
                ],
            }),
            cvar: Condvar::new(),
        })
    }

    fn abort(&self, reason: impl Into<String>) {
        if let Ok(mut guard) = self.state.lock() {
            guard.aborted = true;
            if guard.abort_reason.is_none() {
                guard.abort_reason = Some(reason.into());
            }
            self.cvar.notify_all();
        }
    }

    fn all_reduce_bucket(
        &self,
        rank: usize,
        generation: u64,
        bucket: GradBucket,
    ) -> Result<GradBucket> {
        let slot_idx = (generation & 1) as usize;
        let mut guard = self
            .state
            .lock()
            .map_err(|_| anyhow::anyhow!("DDP BucketAllReduceBus mutex poisoned"))?;

        if guard.aborted {
            let reason = guard
                .abort_reason
                .as_deref()
                .unwrap_or("aborted by another rank");
            bail!("DDP bucket all-reduce aborted: {reason}");
        }

        let slot = &mut guard.slots[slot_idx];
        if slot.generation != Some(generation) {
            slot.reset(generation);
        }
        slot.incoming[rank] = Some(bucket);
        slot.arrived += 1;

        if slot.arrived == self.world_size {
            match reduce_bucket_slot_in_place(slot, self.world_size, self.reduce_threads) {
                Ok(()) => {
                    slot.done = true;
                    let out = slot.outputs[rank]
                        .take()
                        .context("missing reduced bucket output")?;
                    self.cvar.notify_all();
                    return Ok(out);
                }
                Err(err) => {
                    guard.aborted = true;
                    guard.abort_reason = Some(err.to_string());
                    self.cvar.notify_all();
                    return Err(err);
                }
            }
        }

        while !(guard.aborted
            || (guard.slots[slot_idx].generation == Some(generation)
                && guard.slots[slot_idx].done))
        {
            guard = self.cvar.wait(guard).map_err(|_| {
                anyhow::anyhow!("DDP BucketAllReduceBus mutex poisoned while waiting")
            })?;
        }

        if guard.aborted {
            let reason = guard
                .abort_reason
                .as_deref()
                .unwrap_or("aborted by another rank");
            bail!("DDP bucket all-reduce aborted: {reason}");
        }

        guard.slots[slot_idx].outputs[rank]
            .take()
            .context("missing reduced bucket output after wakeup")
    }
}

fn reduce_bucket_slot_in_place(
    slot: &mut BucketReduceSlot,
    world_size: usize,
    reduce_threads: usize,
) -> Result<()> {
    let first = slot
        .incoming
        .first()
        .and_then(Option::as_ref)
        .context("empty incoming bucket slot")?;
    let expected_entries = first.entries.len();
    let expected_bf16 = first.bf16_buf.len();
    let expected_fp32 = first.fp32_buf.len();
    let expected_int8_packets = first.int8_packets.len();
    let expected_int8_numels: Vec<usize> = first.int8_packets.iter().map(|p| p.numel).collect();

    for (r, b_opt) in slot.incoming.iter().enumerate() {
        let b = b_opt
            .as_ref()
            .with_context(|| format!("missing incoming bucket from rank {r}"))?;
        if b.entries.len() != expected_entries
            || b.bf16_buf.len() != expected_bf16
            || b.fp32_buf.len() != expected_fp32
            || b.int8_packets.len() != expected_int8_packets
        {
            bail!(
                "DDP bucket layout mismatch on rank {r}: got (entries={}, bf16={}, fp32={}, int8_pkts={}), expected ({expected_entries}, {expected_bf16}, {expected_fp32}, {expected_int8_packets})",
                b.entries.len(),
                b.bf16_buf.len(),
                b.fp32_buf.len(),
                b.int8_packets.len(),
            );
        }
        for (pkt_idx, (pkt, &exp_numel)) in b
            .int8_packets
            .iter()
            .zip(expected_int8_numels.iter())
            .enumerate()
        {
            if pkt.numel != exp_numel {
                bail!(
                    "DDP bucket GPU-INT8 packet[{pkt_idx}] numel mismatch on rank {r}: got {}, expected {exp_numel}",
                    pkt.numel
                );
            }
        }
    }

    if world_size == 2 {
        let mut b0 = slot.incoming[0].take().expect("rank 0 bucket present");
        let mut b1 = slot.incoming[1].take().expect("rank 1 bucket present");
        if expected_bf16 > 0 {
            avg_two_bf16_in_place(&mut b0.bf16_buf, &mut b1.bf16_buf, reduce_threads);
        }
        if expected_fp32 > 0 {
            avg_two_fp32_exact_in_place(&mut b0.fp32_buf, &mut b1.fp32_buf, reduce_threads);
        }
        if expected_int8_packets > 0 {
            let pkts0 = std::mem::take(&mut b0.int8_packets);
            let pkts1 = std::mem::take(&mut b1.int8_packets);
            let mut reduced0 = Vec::with_capacity(expected_int8_packets);
            let mut reduced1 = Vec::with_capacity(expected_int8_packets);
            for (p0, p1) in pkts0.into_iter().zip(pkts1) {
                let avg_pkt = Arc::new(average_int8_grad_packets_parallel(&[p0, p1]));
                reduced0.push(Arc::clone(&avg_pkt));
                reduced1.push(avg_pkt);
            }
            b0.int8_reduced_packets = reduced0;
            b1.int8_reduced_packets = reduced1;
        }
        slot.outputs[0] = Some(b0);
        slot.outputs[1] = Some(b1);
        return Ok(());
    }

    // General world_size > 2 deterministic reduction reusing scratch buffers.
    let mut buckets: Vec<GradBucket> = slot
        .incoming
        .iter_mut()
        .map(|opt| opt.take().expect("validated bucket present"))
        .collect();

    if expected_bf16 > 0 {
        slot.scratch_f32.clear();
        slot.scratch_f32.resize(expected_bf16, 0.0f32);
        for b in &buckets {
            for (acc, &v) in slot.scratch_f32.iter_mut().zip(b.bf16_buf.iter()) {
                *acc += v.to_f32();
            }
        }
        let inv_w = 1.0f32 / (world_size as f32);
        for b in &mut buckets {
            for (dst, &sum) in b.bf16_buf.iter_mut().zip(slot.scratch_f32.iter()) {
                *dst = bf16::from_f32(sum * inv_w);
            }
        }
    }

    if expected_fp32 > 0 {
        slot.scratch_f64.clear();
        slot.scratch_f64.resize(expected_fp32, 0.0f64);
        for b in &buckets {
            for (acc, &v) in slot.scratch_f64.iter_mut().zip(b.fp32_buf.iter()) {
                *acc += v as f64;
            }
        }
        let inv_w = 1.0f64 / (world_size as f64);
        for b in &mut buckets {
            for (dst, &sum) in b.fp32_buf.iter_mut().zip(slot.scratch_f64.iter()) {
                *dst = (sum * inv_w) as f32;
            }
        }
    }

    if expected_int8_packets > 0 {
        let mut per_rank_iters: Vec<_> = buckets
            .iter_mut()
            .map(|b| std::mem::take(&mut b.int8_packets).into_iter())
            .collect();
        for b in &mut buckets {
            b.int8_reduced_packets = Vec::with_capacity(expected_int8_packets);
        }
        for _ in 0..expected_int8_packets {
            let rank_pkts: Vec<GpuInt8GradPacket> = per_rank_iters
                .iter_mut()
                .map(|it| it.next().expect("validated int8 packet count"))
                .collect();
            let avg_pkt = Arc::new(average_int8_grad_packets_parallel(&rank_pkts));
            for (idx, b) in buckets.iter_mut().enumerate() {
                if idx + 1 == world_size {
                    b.int8_reduced_packets.push(avg_pkt);
                    break;
                }
                b.int8_reduced_packets.push(Arc::clone(&avg_pkt));
            }
        }
    }

    for (r, b) in buckets.into_iter().enumerate() {
        slot.outputs[r] = Some(b);
    }
    Ok(())
}

/// Persistent per-rank background reduction thread overlapping cross-rank bucket reduction
/// with the rank's GPU D2H extraction and H2D re-upload.
struct RankBucketReducer {
    submit_tx: Option<SyncSender<(u64, GradBucket)>>,
    reduced_rx: Receiver<Result<GradBucket>>,
    join: Option<JoinHandle<()>>,
}

impl RankBucketReducer {
    fn spawn(rank: usize, bucket_bus: Arc<BucketAllReduceBus>) -> Result<Self> {
        let (submit_tx, submit_rx) =
            mpsc::sync_channel::<(u64, GradBucket)>(OVERLAP_IN_FLIGHT_BUCKETS);
        let (reduced_tx, reduced_rx) = mpsc::channel::<Result<GradBucket>>();

        let join = thread::Builder::new()
            .name(format!("ddp-overlap-r{rank}"))
            .spawn(move || {
                while let Ok((gen_id, bucket)) = submit_rx.recv() {
                    let res = bucket_bus.all_reduce_bucket(rank, gen_id, bucket);
                    let is_err = res.is_err();
                    if reduced_tx.send(res).is_err() || is_err {
                        break;
                    }
                }
            })
            .with_context(|| format!("failed to spawn DDP bucket reducer thread for rank {rank}"))?;

        Ok(Self {
            submit_tx: Some(submit_tx),
            reduced_rx,
            join: Some(join),
        })
    }

    fn submit(&self, generation: u64, bucket: GradBucket) -> Result<()> {
        let tx = self
            .submit_tx
            .as_ref()
            .context("RankBucketReducer submit channel closed")?;
        tx.send((generation, bucket))
            .map_err(|_| anyhow::anyhow!("DDP background bucket reducer terminated"))
    }

    fn try_recv_reduced(&self) -> Result<Option<GradBucket>> {
        match self.reduced_rx.try_recv() {
            Ok(Ok(bucket)) => Ok(Some(bucket)),
            Ok(Err(err)) => Err(err),
            Err(TryRecvError::Empty) => Ok(None),
            Err(TryRecvError::Disconnected) => {
                bail!("DDP background bucket reducer disconnected unexpectedly")
            }
        }
    }

    fn recv_reduced(&self) -> Result<GradBucket> {
        self.reduced_rx
            .recv()
            .map_err(|_| anyhow::anyhow!("DDP background bucket reducer disconnected"))?
    }
}

impl Drop for RankBucketReducer {
    fn drop(&mut self) {
        drop(self.submit_tx.take());
        if let Some(join) = self.join.take() {
            let _ = join.join();
        }
    }
}

fn upload_reduced_bucket_to_device(
    bucket: GradBucket,
    inner_device: &Device,
    out_map: &mut HashMap<ParamId, Tensor<1>>,
) {
    for entry in bucket.entries {
        if entry.len == 0 {
            continue;
        }
        let tensor_1d = match entry.wire_kind {
            BucketWireKind::Bf16 => {
                let slice = bucket.bf16_buf[entry.offset..entry.offset + entry.len].to_vec();
                Tensor::<1>::from_data(
                    TensorData::new(slice, [entry.len]),
                    (inner_device, DType::BF16),
                )
                .cast(FloatDType::F32)
            }
            BucketWireKind::Fp32 => {
                let slice = bucket.fp32_buf[entry.offset..entry.offset + entry.len].to_vec();
                Tensor::<1>::from_data(
                    TensorData::new(slice, [entry.len]),
                    (inner_device, DType::F32),
                )
            }
            BucketWireKind::Int8 => {
                // Upload compressed blockwise INT8 packet (~1.0156 B/elem) H2D and dequantize on GPU.
                let pkt = &bucket.int8_reduced_packets[entry.offset];
                dequantize_grad_blockwise_int8_gpu(pkt, inner_device)
            }
        };
        out_map.insert(entry.id, tensor_1d);
    }
}

#[allow(clippy::too_many_arguments)]
fn sync_gradients_bucketed_overlap(
    rank: usize,
    bucket_bus: &BucketAllReduceBus,
    reducer: &RankBucketReducer,
    bucket_gen_counter: &mut u64,
    model: &SpikingRwkv,
    local_grads: GradientsParams,
    inner_device: &Device,
    bf16_sync: bool,
    bf16_min_elems: usize,
    int8_sync: bool,
    int8_min_elems: usize,
    bucket_cap_bytes: usize,
) -> Result<(GradientsParams, f64)> {
    struct ExtractFlatGradsVisitor {
        local_grads: GradientsParams,
        items: Vec<(ParamId, usize, usize, Option<Tensor<1>>)>,
    }

    impl ModuleVisitor for ExtractFlatGradsVisitor {
        fn visit_float<const D: usize>(&mut self, param: &Param<Tensor<D>>) {
            if !param.is_require_grad() {
                let _ = self.local_grads.remove::<D>(param.id);
                return;
            }
            let numel = param.val().shape().num_elements();
            let flat = self
                .local_grads
                .remove::<D>(param.id)
                .map(|g| g.reshape([numel]));
            self.items.push((param.id, D, numel, flat));
        }
    }

    struct RegisterFlatGradsVisitor {
        reduced: HashMap<ParamId, Tensor<1>>,
        avg_grads: GradientsParams,
    }

    impl ModuleVisitor for RegisterFlatGradsVisitor {
        fn visit_float<const D: usize>(&mut self, param: &Param<Tensor<D>>) {
            if !param.is_require_grad() {
                return;
            }
            if let Some(flat_t) = self.reduced.remove(&param.id) {
                let dims = param.val().dims();
                self.avg_grads.register::<D>(param.id, flat_t.reshape(dims));
            }
        }
    }

    let sync_start = Instant::now();
    let effective_cap = bucket_cap_bytes.max(1);

    let mut extractor = ExtractFlatGradsVisitor {
        local_grads,
        items: Vec::new(),
    };
    model.visit(&mut extractor);
    // Reverse to top-to-bottom parameter order (`lm_head` -> `ln_out` -> `blocks[L-1..0]` -> `embed`).
    extractor.items.reverse();

    let mut reduced_map: HashMap<ParamId, Tensor<1>> =
        HashMap::with_capacity(extractor.items.len());
    let mut cur_bucket = GradBucket::new();
    let mut in_flight = 0usize;

    for (id, param_rank, numel, flat_opt) in extractor.items {
        let Some(grad_1d) = flat_opt else {
            cur_bucket.entries.push(BucketParamMeta {
                id,
                offset: 0,
                len: 0,
                wire_kind: BucketWireKind::Fp32,
            });
            continue;
        };

        let use_int8_wire = int8_sync && param_rank >= 2 && numel > int8_min_elems;
        let use_bf16_wire = !use_int8_wire && bf16_sync && numel > bf16_min_elems;
        if use_int8_wire {
            // GPU-side blockwise INT8 quantization (256-elem blocks, ~1.0156 B/elem D2H,
            // reads BF16 or F32 directly on GPU with zero extra persistent VRAM).
            let packet = quantize_grad_blockwise_int8_gpu(grad_1d);
            let pkt_idx = cur_bucket.int8_packets.len();
            let q_len = packet.numel;
            cur_bucket.int8_packets.push(packet);
            cur_bucket.entries.push(BucketParamMeta {
                id,
                offset: pkt_idx,
                len: q_len,
                wire_kind: BucketWireKind::Int8,
            });
        } else if use_bf16_wire {
            let data = grad_1d.cast(FloatDType::BF16).try_into_data().map_err(|e| {
                let err = anyhow::anyhow!(
                    "rank {rank} failed reading BF16 gradient for param {id:?}: {e:?}"
                );
                bucket_bus.abort(err.to_string());
                err
            })?;
            let slice = data.as_slice::<bf16>().map_err(|e| {
                let err = anyhow::anyhow!("rank {rank} BF16 slice error for {id:?}: {e:?}");
                bucket_bus.abort(err.to_string());
                err
            })?;
            let offset = cur_bucket.bf16_buf.len();
            cur_bucket.bf16_buf.extend_from_slice(slice);
            cur_bucket.entries.push(BucketParamMeta {
                id,
                offset,
                len: slice.len(),
                wire_kind: BucketWireKind::Bf16,
            });
        } else {
            let f32_t = if grad_1d.dtype() == DType::F32 {
                grad_1d
            } else {
                grad_1d.cast(FloatDType::F32)
            };
            let data = f32_t.try_into_data().map_err(|e| {
                let err = anyhow::anyhow!(
                    "rank {rank} failed reading FP32 gradient for param {id:?}: {e:?}"
                );
                bucket_bus.abort(err.to_string());
                err
            })?;
            let slice = data.as_slice::<f32>().map_err(|e| {
                let err = anyhow::anyhow!("rank {rank} FP32 slice error for {id:?}: {e:?}");
                bucket_bus.abort(err.to_string());
                err
            })?;
            let offset = cur_bucket.fp32_buf.len();
            cur_bucket.fp32_buf.extend_from_slice(slice);
            cur_bucket.entries.push(BucketParamMeta {
                id,
                offset,
                len: slice.len(),
                wire_kind: BucketWireKind::Fp32,
            });
        }

        if cur_bucket.wire_bytes() >= effective_cap {
            let gen_id = *bucket_gen_counter;
            *bucket_gen_counter += 1;
            let to_send = std::mem::take(&mut cur_bucket);
            if let Err(e) = reducer.submit(gen_id, to_send) {
                bucket_bus.abort(e.to_string());
                return Err(e);
            }
            in_flight += 1;

            // Overlap H2D re-upload of any already-reduced earlier buckets while continuing D2H!
            while let Some(done_bucket) = reducer.try_recv_reduced().inspect_err(|e| {
                bucket_bus.abort(e.to_string());
            })? {
                in_flight -= 1;
                upload_reduced_bucket_to_device(done_bucket, inner_device, &mut reduced_map);
            }
        }
    }

    if !cur_bucket.is_empty() {
        let gen_id = *bucket_gen_counter;
        *bucket_gen_counter += 1;
        if let Err(e) = reducer.submit(gen_id, cur_bucket) {
            bucket_bus.abort(e.to_string());
            return Err(e);
        }
        in_flight += 1;
    }

    while in_flight > 0 {
        let done_bucket = reducer.recv_reduced().inspect_err(|e| {
            bucket_bus.abort(e.to_string());
        })?;
        in_flight -= 1;
        upload_reduced_bucket_to_device(done_bucket, inner_device, &mut reduced_map);
    }

    let mut registrar = RegisterFlatGradsVisitor {
        reduced: reduced_map,
        avg_grads: GradientsParams::new(),
    };
    model.visit(&mut registrar);
    let sync_ms = sync_start.elapsed().as_secs_f64() * 1000.0;
    Ok((registrar.avg_grads, sync_ms))
}

// ============================================================================
// Persistent Multi-GPU Worker Threads & Coordinator Engine
// ============================================================================

/// Fast training & overlap options forwarded to each DDP worker thread.
#[derive(Debug, Clone, Copy)]
pub struct DdpFastOptions {
    /// Enable bucketed overlap gradient All-Reduce (`--ddp-overlap`).
    pub ddp_overlap: bool,
    /// Wire byte threshold per overlapped gradient bucket (default `16 MiB`).
    pub overlap_bucket_bytes: usize,
    /// Enable `--train-fast` (`StepWeightCache`, `forward_backward_train_fast`, `DeviceMetricsAccumulator`, `FastAdamWOptimizer`).
    pub train_fast: bool,
    /// Enable `--optim-8bit` (`Blockwise8Bit` AdamW with FP32 master weights).
    pub optim_8bit: bool,
    /// Token chunk size for Chunked Fused Cross-Entropy (`--ce-chunk-tokens`, default `1024`).
    pub ce_chunk_tokens: usize,
    /// Collect per-step stage timings for `--profile-train`.
    pub profile_train: bool,
    /// Enable symmetric INT8 gradient compression with per-rank Error-Feedback (`--ddp-int8-sync`).
    pub int8_sync: bool,
    /// Enable Host-RAM optimizer state offload (`--optim-cpu-offload`).
    pub optim_cpu_offload: bool,
    /// Enable BF16 + Stochastic Rounding master weights for 2D linear parameters (`--master-bf16-sr`).
    pub master_bf16_sr: bool,
    /// Enable Muon Newton-Schulz orthogonalization on 2D hidden linear weights (`--optim-muon`).
    pub optim_muon: bool,
    /// Enable ternary sign flip-rate LR dampening threshold (`--flip-dampen-thresh`, `0.0` disables).
    pub flip_dampen_thresh: f32,
    /// Enable sparse spike `dW = S^T @ dY` kernel for `BitLinear` backward under `--train-fast` (`--sparse-spike-dw`).
    pub sparse_spike_dw: bool,
}

impl Default for DdpFastOptions {
    fn default() -> Self {
        Self {
            ddp_overlap: false,
            overlap_bucket_bytes: DEFAULT_DDP_OVERLAP_BUCKET_BYTES,
            train_fast: false,
            optim_8bit: false,
            ce_chunk_tokens: 1024,
            profile_train: false,
            int8_sync: false,
            optim_cpu_offload: false,
            master_bf16_sr: false,
            optim_muon: false,
            flip_dampen_thresh: 0.0,
            sparse_spike_dw: false,
        }
    }
}

/// Knowledge distillation hyperparameters forwarded to DDP worker steps when `--kd-teacher` is set.
#[derive(Debug, Clone, Copy)]
pub struct KdStepConfig {
    pub alpha: f32,
    pub temp: f32,
    pub hidden_weight: f32,
}

/// How each DDP replica initializes its starting weights.
#[derive(Debug, Clone)]
pub enum DdpInitWeights {
    /// Fresh random initialization on Rank 0, broadcast bit-identically to Ranks `1..world_size`.
    Fresh,
    /// Load weights from `<dir>/latest.safetensors`, with optional `--anchored-decay` migration.
    CheckpointDir {
        dir: PathBuf,
        migrate_anchored_decay: bool,
    },
    /// Load pre-serialized safetensors bytes on every rank (useful for deterministic parity tests).
    SafetensorsBytes(Arc<Vec<u8>>),
}

/// Startup metadata returned by Rank 0 once all DDP workers are initialized.
#[derive(Debug, Clone)]
pub struct DdpInitInfo {
    pub model_cfg: SpikingRwkvConfig,
    pub num_params: usize,
    pub amp_policy: AmpPolicy,
    pub backend_name: &'static str,
    pub migrated_anchored_decay: bool,
    /// Whether GPU-side BF16 wire compression (`numel > DDP_BF16_SYNC_MIN_ELEMS`) is active.
    pub ddp_bf16_sync: bool,
    /// True if `--ddp-bf16-sync` was requested but a device lacked `DType::BF16` support.
    pub ddp_bf16_sync_fallback: bool,
    /// Whether symmetric INT8 + Error-Feedback wire compression (`--ddp-int8-sync`) is active.
    pub ddp_int8_sync: bool,
    /// Whether bucketed overlap All-Reduce (`--ddp-overlap`) is active.
    pub ddp_overlap: bool,
    /// Whether sparse spike `dW` backward (`--sparse-spike-dw`) is active under `--train-fast`.
    pub sparse_spike_dw: bool,
}

/// Aggregated metrics for one Sync-DDP optimizer step across all ranks.
#[derive(Debug, Clone, Copy)]
pub struct DdpStepStats {
    pub train_loss: f32,
    pub fire_rate: f32,
    pub w_zero: f32,
    pub eff_ops: f32,
    pub sync_ms: f64,
    pub timings: TrainStepTimings,
}

/// Validation + optional live sample result executed on Rank 0.
#[derive(Debug, Clone)]
pub struct DdpEvalStats {
    pub val_loss: f32,
    pub val_fire: f32,
    pub val_w_zero: f32,
    pub val_eff_ops: f32,
    pub is_new_best: bool,
    pub sample_text: Option<String>,
}

enum WorkerCmd {
    Step {
        microbatches: Vec<MicroBatch>,
        lr: f64,
        kd: Option<KdStepConfig>,
        sync_metrics: bool,
    },
    Eval {
        batch_size: usize,
        seq_len: usize,
        eval_batches: usize,
        eval_seed: u64,
        prev_best_val_loss: Option<f32>,
        ckpt_dir: PathBuf,
        ckpt_cfg: CheckpointConfig,
        sample_prompt: Option<String>,
        sample_tokens: usize,
        sample_seed: u64,
    },
    SaveCheckpoint {
        ckpt_dir: PathBuf,
        ckpt_cfg: CheckpointConfig,
    },
    ExportPacked {
        export_path: PathBuf,
    },
    ExtractParams,
    Shutdown,
}

enum WorkerReply {
    StepDone {
        loss: f64,
        fire: f64,
        w_zero: f64,
        eff_ops: f64,
        sync_ms: f64,
        timings: TrainStepTimings,
    },
    EvalDone(DdpEvalStats),
    CheckpointSaved,
    PackedExported,
    Params(Vec<(Vec<usize>, Vec<f32>)>),
}

type InitBytesPayload = (SpikingRwkvConfig, Arc<Vec<u8>>);
type InitBytesTx = Sender<Result<InitBytesPayload>>;
type InitBytesRx = Receiver<Result<InitBytesPayload>>;

struct WorkerHandle {
    cmd_tx: Sender<WorkerCmd>,
    reply_rx: Receiver<Result<WorkerReply>>,
    join: Option<JoinHandle<()>>,
}

/// Persistent multi-threaded Synchronous DDP coordinator owning `world_size` worker threads.
pub struct DdpEngine {
    world_size: usize,
    bus: Arc<AllReduceBus>,
    bucket_bus: Option<Arc<BucketAllReduceBus>>,
    workers: Vec<WorkerHandle>,
    init_info: DdpInitInfo,
    shut_down: bool,
}

impl DdpEngine {
    /// Spawns `devices.len()` persistent worker threads (one per `(device_id, (Device, backend_name))`),
    /// synchronizes bit-identical starting weights across all ranks, and returns the ready engine.
    #[cfg(test)]
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn spawn(
        device_ids: &[usize],
        explicit_devices: Vec<(Device, &'static str)>,
        model_cfg: SpikingRwkvConfig,
        init_weights: DdpInitWeights,
        seed: u64,
        weight_decay: f32,
        grad_clip: f32,
        ddp_bf16_sync: bool,
        kd_teacher_dir: Option<PathBuf>,
        rank0_dataset: Option<Arc<TrainingDataset>>,
        rank0_tokenizer: Option<Arc<TextTokenizer>>,
    ) -> Result<Self> {
        Self::spawn_with_options(
            device_ids,
            explicit_devices,
            model_cfg,
            init_weights,
            seed,
            weight_decay,
            grad_clip,
            ddp_bf16_sync,
            DdpFastOptions::default(),
            kd_teacher_dir,
            rank0_dataset,
            rank0_tokenizer,
        )
    }

    /// Spawns `devices.len()` persistent worker threads with explicit [`DdpFastOptions`]
    /// (`--ddp-overlap`, `--train-fast`, `--optim-8bit`, `--ce-chunk-tokens`, `--profile-train`).
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn spawn_with_options(
        device_ids: &[usize],
        explicit_devices: Vec<(Device, &'static str)>,
        model_cfg: SpikingRwkvConfig,
        init_weights: DdpInitWeights,
        seed: u64,
        weight_decay: f32,
        grad_clip: f32,
        ddp_bf16_sync: bool,
        fast_opts: DdpFastOptions,
        kd_teacher_dir: Option<PathBuf>,
        rank0_dataset: Option<Arc<TrainingDataset>>,
        rank0_tokenizer: Option<Arc<TextTokenizer>>,
    ) -> Result<Self> {
        let world_size = explicit_devices.len();
        if world_size < 2 {
            bail!("DdpEngine requires at least 2 devices, got {world_size}");
        }
        if device_ids.len() != world_size {
            bail!(
                "device_ids length ({}) != explicit_devices length ({world_size})",
                device_ids.len()
            );
        }
        if fast_opts.train_fast && kd_teacher_dir.is_some() {
            bail!(
                "--train-fast cannot be combined with --kd-teacher (Chunked Fused CE avoids materializing full [B, T, V] logits required by logit KL distillation)"
            );
        }

        // All ranks must agree on wire dtype: INT8+EF takes priority over BF16 wire;
        // otherwise enable BF16 wire only when every device supports it.
        let all_devices_support_bf16 = explicit_devices
            .iter()
            .all(|(dev, _)| dev.supports_dtype(FloatDType::BF16));
        let effective_bf16_sync =
            !fast_opts.int8_sync && ddp_bf16_sync && all_devices_support_bf16;
        let bf16_sync_fallback =
            !fast_opts.int8_sync && ddp_bf16_sync && !all_devices_support_bf16;

        let bus = AllReduceBus::new(world_size);
        let bucket_bus = fast_opts
            .ddp_overlap
            .then(|| BucketAllReduceBus::new(world_size));

        // Channel for broadcasting Rank 0 fresh-initialized weights bit-identically to Ranks 1..world_size.
        let needs_rank0_broadcast = matches!(&init_weights, DdpInitWeights::Fresh);
        let mut init_bytes_txs: Vec<Option<InitBytesTx>> =
            (0..world_size).map(|_| None).collect();
        let mut init_bytes_rxs: Vec<Option<InitBytesRx>> =
            (0..world_size).map(|_| None).collect();
        if needs_rank0_broadcast {
            for r in 1..world_size {
                let (tx, rx) = mpsc::channel();
                init_bytes_txs[r] = Some(tx);
                init_bytes_rxs[r] = Some(rx);
            }
        }
        let rank0_broadcast_txs: Vec<InitBytesTx> = init_bytes_txs
            .into_iter()
            .skip(1)
            .flatten()
            .collect();

        let mut workers = Vec::with_capacity(world_size);
        let mut ready_rxs = Vec::with_capacity(world_size);

        let mut rank0_dataset = rank0_dataset;
        let mut rank0_tokenizer = rank0_tokenizer;
        let mut rank0_broadcast_txs = Some(rank0_broadcast_txs);

        for (rank, (eval_device, backend_name)) in explicit_devices.into_iter().enumerate() {
            let dev_id = device_ids[rank];
            let (cmd_tx, cmd_rx) = mpsc::channel::<WorkerCmd>();
            let (reply_tx, reply_rx) = mpsc::channel::<Result<WorkerReply>>();
            let (ready_tx, ready_rx) = mpsc::channel::<Result<Option<DdpInitInfo>>>();

            let worker_bus = Arc::clone(&bus);
            let worker_bucket_bus = bucket_bus.as_ref().map(Arc::clone);
            let worker_cfg = model_cfg.clone();
            let worker_init = init_weights.clone();
            let worker_kd_dir = kd_teacher_dir.clone();
            let worker_dataset = if rank == 0 {
                rank0_dataset.take()
            } else {
                None
            };
            let worker_tokenizer = if rank == 0 {
                rank0_tokenizer.take()
            } else {
                None
            };
            let worker_bcast_txs = if rank == 0 {
                rank0_broadcast_txs.take().unwrap_or_default()
            } else {
                Vec::new()
            };
            let worker_bcast_rx = init_bytes_rxs[rank].take();

            let thread_name = format!("ddp-worker-r{rank}-dev{dev_id}");
            let join = thread::Builder::new()
                .name(thread_name)
                .spawn(move || {
                    run_worker_thread(
                        rank,
                        eval_device,
                        backend_name,
                        worker_cfg,
                        worker_init,
                        seed,
                        weight_decay,
                        grad_clip,
                        effective_bf16_sync,
                        bf16_sync_fallback,
                        fast_opts,
                        worker_kd_dir,
                        worker_dataset,
                        worker_tokenizer,
                        worker_bus,
                        worker_bucket_bus,
                        worker_bcast_txs,
                        worker_bcast_rx,
                        ready_tx,
                        cmd_rx,
                        reply_tx,
                    );
                })
                .with_context(|| format!("failed to spawn DDP worker thread for rank {rank}"))?;

            workers.push(WorkerHandle {
                cmd_tx,
                reply_rx,
                join: Some(join),
            });
            ready_rxs.push(ready_rx);
        }

        // Wait for all workers to complete initialization and collect Rank 0 metadata.
        let mut init_info: Option<DdpInitInfo> = None;
        let mut init_err: Option<anyhow::Error> = None;
        for (rank, rx) in ready_rxs.into_iter().enumerate() {
            match rx.recv() {
                Ok(Ok(info_opt)) => {
                    if rank == 0 {
                        init_info = info_opt;
                    }
                }
                Ok(Err(e)) => {
                    let msg = format!("rank {rank} init failed: {e}");
                    bus.abort(msg.clone());
                    if let Some(ref bbus) = bucket_bus {
                        bbus.abort(msg);
                    }
                    if init_err.is_none() {
                        init_err = Some(e);
                    }
                }
                Err(_) => {
                    let e = anyhow::anyhow!(
                        "DDP worker rank {rank} disconnected unexpectedly during initialization"
                    );
                    bus.abort(e.to_string());
                    if let Some(ref bbus) = bucket_bus {
                        bbus.abort(e.to_string());
                    }
                    if init_err.is_none() {
                        init_err = Some(e);
                    }
                }
            }
        }

        if let Some(err) = init_err {
            for w in &mut workers {
                let _ = w.cmd_tx.send(WorkerCmd::Shutdown);
                if let Some(join) = w.join.take() {
                    let _ = join.join();
                }
            }
            return Err(err);
        }

        let init_info = init_info.context("DDP rank 0 did not return initialization metadata")?;
        Ok(Self {
            world_size,
            bus,
            bucket_bus,
            workers,
            init_info,
            shut_down: false,
        })
    }

    /// Returns Rank 0's startup metadata (resolved `model_cfg`, `num_params`, `amp_policy`, etc.).
    pub fn init_info(&self) -> &DdpInitInfo {
        &self.init_info
    }

    /// Returns the number of DDP worker replicas (`world_size`).
    pub fn world_size(&self) -> usize {
        self.world_size
    }

    /// Executes one synchronized optimizer step across all ranks concurrently (syncing scalar metrics).
    pub fn step(
        &mut self,
        rank_microbatches: Vec<Vec<MicroBatch>>,
        lr: f64,
        kd: Option<KdStepConfig>,
    ) -> Result<DdpStepStats> {
        self.step_with_sync(rank_microbatches, lr, kd, true)
    }

    /// Executes one synchronized optimizer step across all ranks concurrently, optionally deferring
    /// scalar metric host synchronization (`sync_metrics == false`) under `--train-fast`.
    pub fn step_with_sync(
        &mut self,
        rank_microbatches: Vec<Vec<MicroBatch>>,
        lr: f64,
        kd: Option<KdStepConfig>,
        sync_metrics: bool,
    ) -> Result<DdpStepStats> {
        if rank_microbatches.len() != self.world_size {
            bail!(
                "expected {} rank microbatch slices, got {}",
                self.world_size,
                rank_microbatches.len()
            );
        }

        for (rank, microbatches) in rank_microbatches.into_iter().enumerate() {
            if microbatches.is_empty() {
                bail!("rank {rank} received 0 microbatches");
            }
            self.workers[rank]
                .cmd_tx
                .send(WorkerCmd::Step {
                    microbatches,
                    lr,
                    kd,
                    sync_metrics,
                })
                .map_err(|_| anyhow::anyhow!("DDP worker rank {rank} channel closed"))?;
        }

        let mut total_loss = 0.0f64;
        let mut total_fire = 0.0f64;
        let mut total_w_zero = 0.0f64;
        let mut total_eff_ops = 0.0f64;
        let mut max_sync_ms = 0.0f64;
        let mut timings_sum = TrainStepTimings::default();
        let mut first_err: Option<anyhow::Error> = None;

        for (rank, worker) in self.workers.iter().enumerate() {
            match worker.reply_rx.recv() {
                Ok(Ok(WorkerReply::StepDone {
                    loss,
                    fire,
                    w_zero,
                    eff_ops,
                    sync_ms,
                    timings,
                })) => {
                    total_loss += loss;
                    total_fire += fire;
                    total_w_zero += w_zero;
                    total_eff_ops += eff_ops;
                    if sync_ms > max_sync_ms {
                        max_sync_ms = sync_ms;
                    }
                    timings_sum.weight_quant_ms += timings.weight_quant_ms;
                    timings_sum.forward_ms += timings.forward_ms;
                    timings_sum.ce_loss_ms += timings.ce_loss_ms;
                    timings_sum.backward_ms += timings.backward_ms;
                    timings_sum.optim_step_ms += timings.optim_step_ms;
                }
                Ok(Ok(_)) => {
                    let err = anyhow::anyhow!("unexpected reply from DDP worker rank {rank}");
                    self.abort_buses(err.to_string());
                    if first_err.is_none() {
                        first_err = Some(err);
                    }
                }
                Ok(Err(e)) => {
                    self.abort_buses(format!("rank {rank} step error: {e}"));
                    if first_err.is_none() {
                        first_err = Some(e);
                    }
                }
                Err(_) => {
                    let err = anyhow::anyhow!("DDP worker rank {rank} disconnected during step");
                    self.abort_buses(err.to_string());
                    if first_err.is_none() {
                        first_err = Some(err);
                    }
                }
            }
        }

        if let Some(err) = first_err {
            return Err(err);
        }

        let denom = self.world_size as f64;
        Ok(DdpStepStats {
            train_loss: (total_loss / denom) as f32,
            fire_rate: (total_fire / denom) as f32,
            w_zero: (total_w_zero / denom) as f32,
            eff_ops: (total_eff_ops / denom) as f32,
            sync_ms: max_sync_ms,
            timings: TrainStepTimings {
                weight_quant_ms: timings_sum.weight_quant_ms / denom,
                forward_ms: timings_sum.forward_ms / denom,
                ce_loss_ms: timings_sum.ce_loss_ms / denom,
                backward_ms: timings_sum.backward_ms / denom,
                ddp_sync_ms: max_sync_ms,
                optim_step_ms: timings_sum.optim_step_ms / denom,
            },
        })
    }

    fn abort_buses(&self, reason: String) {
        self.bus.abort(reason.clone());
        if let Some(ref bbus) = self.bucket_bus {
            bbus.abort(reason);
        }
    }

    /// Runs validation, optional `best.safetensors` save, and optional `--sample-prompt` probe on Rank 0.
    #[allow(clippy::too_many_arguments)]
    pub fn eval_rank0(
        &mut self,
        batch_size: usize,
        seq_len: usize,
        eval_batches: usize,
        eval_seed: u64,
        prev_best_val_loss: Option<f32>,
        ckpt_dir: &Path,
        ckpt_cfg: &CheckpointConfig,
        sample_prompt: Option<&str>,
        sample_tokens: usize,
        sample_seed: u64,
    ) -> Result<DdpEvalStats> {
        self.workers[0]
            .cmd_tx
            .send(WorkerCmd::Eval {
                batch_size,
                seq_len,
                eval_batches,
                eval_seed,
                prev_best_val_loss,
                ckpt_dir: ckpt_dir.to_path_buf(),
                ckpt_cfg: ckpt_cfg.clone(),
                sample_prompt: sample_prompt.map(ToString::to_string),
                sample_tokens,
                sample_seed,
            })
            .map_err(|_| anyhow::anyhow!("DDP rank 0 channel closed during eval"))?;

        match self.workers[0]
            .reply_rx
            .recv()
            .map_err(|_| anyhow::anyhow!("DDP rank 0 disconnected during eval"))??
        {
            WorkerReply::EvalDone(stats) => Ok(stats),
            _ => bail!("unexpected reply from DDP rank 0 during eval"),
        }
    }

    /// Atomically saves `latest.safetensors` and `config.json` from Rank 0.
    pub fn save_checkpoint_rank0(
        &mut self,
        ckpt_dir: &Path,
        ckpt_cfg: &CheckpointConfig,
    ) -> Result<()> {
        self.workers[0]
            .cmd_tx
            .send(WorkerCmd::SaveCheckpoint {
                ckpt_dir: ckpt_dir.to_path_buf(),
                ckpt_cfg: ckpt_cfg.clone(),
            })
            .map_err(|_| anyhow::anyhow!("DDP rank 0 channel closed during checkpoint save"))?;

        match self.workers[0]
            .reply_rx
            .recv()
            .map_err(|_| anyhow::anyhow!("DDP rank 0 disconnected during checkpoint save"))??
        {
            WorkerReply::CheckpointSaved => Ok(()),
            _ => bail!("unexpected reply from DDP rank 0 during checkpoint save"),
        }
    }

    /// Exports a packed `.snnp` checkpoint from Rank 0.
    pub fn export_packed_rank0(&mut self, export_path: &Path) -> Result<()> {
        self.workers[0]
            .cmd_tx
            .send(WorkerCmd::ExportPacked {
                export_path: export_path.to_path_buf(),
            })
            .map_err(|_| anyhow::anyhow!("DDP rank 0 channel closed during packed export"))?;

        match self.workers[0]
            .reply_rx
            .recv()
            .map_err(|_| anyhow::anyhow!("DDP rank 0 disconnected during packed export"))??
        {
            WorkerReply::PackedExported => Ok(()),
            _ => bail!("unexpected reply from DDP rank 0 during packed export"),
        }
    }

    /// Extracts all FP32 parameter tensors from a specific worker `rank` (for parity verification).
    pub fn extract_rank_params(&mut self, rank: usize) -> Result<Vec<(Vec<usize>, Vec<f32>)>> {
        if rank >= self.world_size {
            bail!(
                "rank {rank} out of bounds for world_size={}",
                self.world_size
            );
        }
        self.workers[rank]
            .cmd_tx
            .send(WorkerCmd::ExtractParams)
            .map_err(|_| anyhow::anyhow!("DDP rank {rank} channel closed"))?;
        match self.workers[rank]
            .reply_rx
            .recv()
            .map_err(|_| anyhow::anyhow!("DDP rank {rank} disconnected"))??
        {
            WorkerReply::Params(params) => Ok(params),
            _ => bail!("unexpected reply from DDP rank {rank} during param extraction"),
        }
    }

    /// Gracefully shuts down and joins all persistent worker threads.
    pub fn shutdown(mut self) -> Result<()> {
        self.shutdown_inner();
        Ok(())
    }

    fn shutdown_inner(&mut self) {
        if self.shut_down {
            return;
        }
        self.shut_down = true;
        for w in &self.workers {
            let _ = w.cmd_tx.send(WorkerCmd::Shutdown);
        }
        for w in &mut self.workers {
            if let Some(join) = w.join.take() {
                let _ = join.join();
            }
        }
    }
}

impl Drop for DdpEngine {
    fn drop(&mut self) {
        if !self.shut_down {
            self.abort_buses("DdpEngine dropped before shutdown".to_string());
            self.shutdown_inner();
        }
    }
}

#[allow(clippy::too_many_arguments)]
fn run_worker_thread(
    rank: usize,
    eval_device: Device,
    backend_name: &'static str,
    mut model_cfg: SpikingRwkvConfig,
    init_weights: DdpInitWeights,
    seed: u64,
    weight_decay: f32,
    grad_clip: f32,
    ddp_bf16_sync: bool,
    ddp_bf16_sync_fallback: bool,
    fast_opts: DdpFastOptions,
    kd_teacher_dir: Option<PathBuf>,
    rank0_dataset: Option<Arc<TrainingDataset>>,
    rank0_tokenizer: Option<Arc<TextTokenizer>>,
    bus: Arc<AllReduceBus>,
    bucket_bus: Option<Arc<BucketAllReduceBus>>,
    rank0_broadcast_txs: Vec<InitBytesTx>,
    rank_broadcast_rx: Option<InitBytesRx>,
    ready_tx: Sender<Result<Option<DdpInitInfo>>>,
    cmd_rx: Receiver<WorkerCmd>,
    reply_tx: Sender<Result<WorkerReply>>,
) {
    let mut abort_guard =
        BusAbortGuard::new(Arc::clone(&bus), bucket_bus.as_ref().map(Arc::clone), rank);

    let init_result = (|| -> Result<(SpikingRwkv, Device, Option<SpikingRwkv>, Option<DdpInitInfo>)> {
        eval_device.seed(seed);
        let train_device = if model_cfg.grad_checkpoint {
            eval_device.clone().autodiff().gradient_checkpointing()
        } else {
            eval_device.clone().autodiff()
        };
        train_device.seed(seed);

        let mut migrated_anchored_decay = false;
        let mut model = match init_weights {
            DdpInitWeights::Fresh => {
                if rank == 0 {
                    let model = model_cfg.init(&train_device);
                    let mut mem_store = SafetensorsStore::from_bytes(None);
                    model.valid().save_into(&mut mem_store).map_err(|err| {
                        anyhow::anyhow!("failed to serialize initial rank-0 weights: {err}")
                    })?;
                    let bytes = Arc::new(mem_store.get_bytes().map_err(|err| {
                        anyhow::anyhow!("failed to extract initial rank-0 weight bytes: {err}")
                    })?);
                    for tx in &rank0_broadcast_txs {
                        let _ = tx.send(Ok((model_cfg.clone(), Arc::clone(&bytes))));
                    }
                    model
                } else {
                    let rx = rank_broadcast_rx.context("missing rank-0 weight broadcast receiver")?;
                    let (bcast_cfg, bytes) = rx
                        .recv()
                        .map_err(|_| anyhow::anyhow!("rank 0 dropped initial weight broadcast"))??;
                    model_cfg = bcast_cfg;
                    let mut model = model_cfg.init(&train_device);
                    let raw_bytes = Arc::try_unwrap(bytes).unwrap_or_else(|arc| (*arc).clone());
                    let mut mem_store = SafetensorsStore::from_bytes(Some(raw_bytes));
                    model.load_from(&mut mem_store).map_err(|err| {
                        anyhow::anyhow!("rank {rank} failed loading broadcast initial weights: {err}")
                    })?;
                    model
                }
            }
            DdpInitWeights::CheckpointDir {
                dir,
                migrate_anchored_decay,
            } => {
                let mut model = model_cfg.init(&train_device);
                load_weights_into_model(&dir, &mut model)?;
                if migrate_anchored_decay && !model_cfg.anchored_decay {
                    model = model.convert_to_anchored_decay();
                    model_cfg = model.config().clone();
                    migrated_anchored_decay = true;
                }
                model
            }
            DdpInitWeights::SafetensorsBytes(bytes) => {
                let mut model = model_cfg.init(&train_device);
                let mut mem_store = SafetensorsStore::from_bytes(Some(bytes.as_ref().clone()));
                model.load_from(&mut mem_store).map_err(|err| {
                    anyhow::anyhow!("rank {rank} failed loading initial safetensors bytes: {err}")
                })?;
                model
            }
        };

        let kd_teacher = if let Some(teacher_dir) = kd_teacher_dir.as_deref() {
            let (teacher, _teacher_cfg) = load_checkpoint(teacher_dir, &eval_device)
                .with_context(|| {
                    format!(
                        "rank {rank} failed loading KD teacher checkpoint from '{}'",
                        teacher_dir.display()
                    )
                })?;
            Some(teacher)
        } else {
            None
        };

        // Ensure config matches model after any anchored-decay migration.
        model_cfg = model.config().clone();
        let info = if rank == 0 {
            let amp_policy = model.amp_policy(&train_device);
            Some(DdpInitInfo {
                model_cfg: model_cfg.clone(),
                num_params: model.num_params(),
                amp_policy,
                backend_name,
                migrated_anchored_decay,
                ddp_bf16_sync,
                ddp_bf16_sync_fallback,
                ddp_int8_sync: fast_opts.int8_sync,
                ddp_overlap: fast_opts.ddp_overlap,
                sparse_spike_dw: fast_opts.sparse_spike_dw,
            })
        } else {
            None
        };
        // Keep `model` mutable for optimizer steps below.
        let _ = &mut model;
        Ok((model, train_device, kd_teacher, info))
    })();

    let (mut model, train_device, kd_teacher) = match init_result {
        Ok((model, train_device, kd_teacher, info)) => {
            if ready_tx.send(Ok(info)).is_err() {
                return;
            }
            (model, train_device, kd_teacher)
        }
        Err(err) => {
            if rank == 0 {
                for tx in &rank0_broadcast_txs {
                    let _ = tx.send(Err(anyhow::anyhow!("rank 0 init failed: {err}")));
                }
            }
            let msg = format!("rank {rank} init error: {err}");
            bus.abort(msg.clone());
            if let Some(ref bbus) = bucket_bus {
                bbus.abort(msg);
            }
            let _ = ready_tx.send(Err(err));
            return;
        }
    };

    let bucket_reducer = match bucket_bus.as_ref() {
        Some(bbus) => match RankBucketReducer::spawn(rank, Arc::clone(bbus)) {
            Ok(r) => Some(r),
            Err(err) => {
                let msg = format!("rank {rank} reducer spawn error: {err}");
                bus.abort(msg.clone());
                bbus.abort(msg);
                return;
            }
        },
        None => None,
    };

    let use_fast_optim = fast_opts.train_fast
        || fast_opts.optim_8bit
        || fast_opts.optim_cpu_offload
        || fast_opts.master_bf16_sr
        || fast_opts.optim_muon
        || fast_opts.flip_dampen_thresh > 0.0;
    let mut fast_optim: Option<FastAdamWOptimizer> = use_fast_optim.then(|| {
        let mode = if fast_opts.optim_8bit {
            FastOptimMode::Blockwise8Bit
        } else {
            FastOptimMode::FusedFp32
        };
        FastAdamWConfig::new(mode)
            .with_weight_decay(weight_decay)
            .with_grad_clip(grad_clip)
            .with_anchored_decay(model.config().anchored_decay)
            .with_cpu_offload(fast_opts.optim_cpu_offload)
            .with_master_bf16_sr(fast_opts.master_bf16_sr)
            .with_muon(fast_opts.optim_muon)
            .with_flip_dampen_thresh(fast_opts.flip_dampen_thresh)
            .init()
    });

    let mut optim_cfg = AdamWConfig::new().with_weight_decay(weight_decay);
    if grad_clip > 0.0 {
        optim_cfg = optim_cfg.with_grad_clipping(Some(GradientClippingConfig::Norm(grad_clip)));
    }
    let mut optim = optim_cfg.init();
    let loss_fn = CrossEntropyLossConfig::new().init(&train_device);
    let mut grad_accumulator = GradientsAccumulator::<SpikingRwkv>::new();
    let mut gen_counter = 0u64;
    let mut bucket_gen_counter = 0u64;
    let mut fast_weight_cache = snn_model::train_fast_ctx::StepWeightCache::new();
    fast_weight_cache.set_sparse_spike_dw(fast_opts.sparse_spike_dw);
    let mut fast_metrics_acc = snn_model::train_fast_ctx::DeviceMetricsAccumulator::new();
    let mut last_synced_metrics = (0.0f64, 0.0f64, 0.0f64, 0.0f64);
    let vocab_size = model.config().vocab_size;
    let ad_strategy = train_device.gradient_checkpointing_strategy();

    while let Ok(cmd) = cmd_rx.recv() {
        match cmd {
            WorkerCmd::Step {
                microbatches,
                lr,
                kd,
                sync_metrics,
            } => {
                let step_res = (|| -> Result<(
                    GradientsParams,
                    f64,
                    f64,
                    f64,
                    f64,
                    f64,
                    TrainStepTimings,
                )> {
                    let per_gpu_ga = microbatches.len();
                    let loss_scale = 1.0f32 / (per_gpu_ga as f32);
                    let mut timings = TrainStepTimings::default();

                    if fast_opts.train_fast {
                        let t_wq = Instant::now();
                        fast_weight_cache.refresh(&model);
                        timings.weight_quant_ms = t_wq.elapsed().as_secs_f64() * 1000.0;

                        let run_fast_micro = |mb: MicroBatch| -> snn_model::train_fast_ctx::TrainFastBackwardOutput {
                            match mb {
                                MicroBatch::Lm {
                                    batch_size,
                                    seq_len,
                                    inputs,
                                    targets,
                                } => {
                                    let inputs_t = Tensor::<2, Int>::from_data(
                                        TensorData::new(inputs, [batch_size, seq_len]),
                                        &train_device,
                                    );
                                    let targets_t = Tensor::<2, Int>::from_data(
                                        TensorData::new(targets, [batch_size, seq_len]),
                                        &train_device,
                                    );
                                    model.forward_backward_train_fast(
                                        inputs_t,
                                        targets_t,
                                        None,
                                        &fast_weight_cache,
                                        fast_opts.ce_chunk_tokens,
                                        loss_scale,
                                    )
                                }
                                MicroBatch::Sft {
                                    batch_size,
                                    seq_len,
                                    inputs,
                                    targets,
                                    loss_mask,
                                } => {
                                    let inputs_t = Tensor::<2, Int>::from_data(
                                        TensorData::new(inputs, [batch_size, seq_len]),
                                        &train_device,
                                    );
                                    let targets_t = Tensor::<2, Int>::from_data(
                                        TensorData::new(targets, [batch_size, seq_len]),
                                        &train_device,
                                    );
                                    let mask_t = Tensor::<2>::from_data(
                                        TensorData::new(loss_mask, [batch_size, seq_len]),
                                        &train_device,
                                    );
                                    model.forward_backward_train_fast(
                                        inputs_t,
                                        targets_t,
                                        Some(mask_t),
                                        &fast_weight_cache,
                                        fast_opts.ce_chunk_tokens,
                                        loss_scale,
                                    )
                                }
                            }
                        };

                        let mut step_loss_t: Option<Tensor<1>> = None;
                        let local_grads = if per_gpu_ga == 1 {
                            let mb = microbatches
                                .into_iter()
                                .next()
                                .expect("per_gpu_ga == 1 must have 1 microbatch");
                            let out = run_fast_micro(mb);
                            timings.forward_ms += out.timings.forward_ms;
                            timings.ce_loss_ms += out.timings.ce_loss_ms;
                            timings.backward_ms += out.timings.backward_ms;
                            fast_metrics_acc.record(
                                out.fire_rate_tensor.clone(),
                                out.w_zero_tensor.clone(),
                            );
                            step_loss_t = Some(out.loss_tensor);
                            out.grads
                        } else {
                            for mb in microbatches {
                                let out = run_fast_micro(mb);
                                timings.forward_ms += out.timings.forward_ms;
                                timings.ce_loss_ms += out.timings.ce_loss_ms;
                                timings.backward_ms += out.timings.backward_ms;
                                fast_metrics_acc.record(
                                    out.fire_rate_tensor.clone(),
                                    out.w_zero_tensor.clone(),
                                );
                                step_loss_t = Some(match step_loss_t.take() {
                                    Some(acc) => acc + out.loss_tensor,
                                    None => out.loss_tensor,
                                });
                                grad_accumulator.accumulate(&model, out.grads);
                            }
                            grad_accumulator.grads()
                        };

                        let (avg_grads, sync_ms) = if let (Some(bbus), Some(red)) =
                            (bucket_bus.as_deref(), bucket_reducer.as_ref())
                        {
                            sync_gradients_bucketed_overlap(
                                rank,
                                bbus,
                                red,
                                &mut bucket_gen_counter,
                                &model,
                                local_grads,
                                &eval_device,
                                ddp_bf16_sync,
                                DDP_BF16_SYNC_MIN_ELEMS,
                                fast_opts.int8_sync,
                                DDP_INT8_SYNC_MIN_ELEMS,
                                fast_opts.overlap_bucket_bytes,
                            )?
                        } else {
                            sync_gradients_streaming(
                                rank,
                                &bus,
                                &mut gen_counter,
                                &model,
                                local_grads,
                                &eval_device,
                                ddp_bf16_sync,
                                DDP_BF16_SYNC_MIN_ELEMS,
                                fast_opts.int8_sync,
                                DDP_INT8_SYNC_MIN_ELEMS,
                            )?
                        };
                        timings.ddp_sync_ms = sync_ms;

                        let (loss_val, fire_val, w_zero_val, eff_ops_val) = if sync_metrics {
                            let loss_f = match step_loss_t {
                                Some(st_loss) => {
                                    st_loss
                                        .div_scalar(per_gpu_ga as f32)
                                        .into_scalar::<f32>() as f64
                                }
                                None => 0.0,
                            };
                            let (fire_f, wz_f) = fast_metrics_acc.flush_averages();
                            let eff_f = snn_core::effective_synapse_rate(fire_f, wz_f) as f64;
                            last_synced_metrics = (loss_f, fire_f as f64, wz_f as f64, eff_f);
                            last_synced_metrics
                        } else {
                            drop(step_loss_t);
                            last_synced_metrics
                        };

                        return Ok((
                            avg_grads,
                            loss_val,
                            fire_val,
                            w_zero_val,
                            eff_ops_val,
                            sync_ms,
                            timings,
                        ));
                    }

                    let mut loss_sum = 0.0f64;
                    let mut fire_sum = 0.0f64;
                    let mut w_zero_sum = 0.0f64;
                    let mut eff_ops_sum = 0.0f64;

                    let lift_teacher = |t: Tensor<3>| -> Tensor<3> {
                        let t = t.autodiff();
                        match ad_strategy {
                            Some(s) => t.with_gradient_checkpointing_strategy(s),
                            None => t,
                        }
                    };

                    let mut run_micro = |mb: MicroBatch| -> snn_model::CheckpointedBackwardOutput {
                        let t_micro_start = Instant::now();
                        let mut t_ce_start = t_micro_start;
                        let mut t_ce_end = t_micro_start;
                        let out = match mb {
                            MicroBatch::Lm {
                                batch_size,
                                seq_len,
                                inputs,
                                targets,
                            } => {
                                let inputs_t = Tensor::<2, Int>::from_data(
                                    TensorData::new(inputs, [batch_size, seq_len]),
                                    &train_device,
                                );
                                let targets_t = Tensor::<2, Int>::from_data(
                                    TensorData::new(targets, [batch_size, seq_len]),
                                    &train_device,
                                );
                                let teacher_out = kd_teacher.as_ref().map(|t_model| {
                                    let (tf, th) = t_model
                                        .forward_with_hidden(inputs_t.clone().without_autodiff());
                                    (lift_teacher(tf.logits), lift_teacher(th))
                                });
                                let targets_1d = targets_t.reshape([batch_size * seq_len]);
                                model.forward_backward_checkpointed_with_hidden(
                                    inputs_t,
                                    loss_scale,
                                    |logits, hidden| {
                                        t_ce_start = Instant::now();
                                        let logits_2d = logits
                                            .clone()
                                            .reshape([batch_size * seq_len, vocab_size]);
                                        let ce = loss_fn.forward(logits_2d, targets_1d);
                                        let res = if let (Some((t_logits, t_hidden)), Some(kd_cfg)) =
                                            (teacher_out, kd)
                                        {
                                            let kl = kd_kl_divergence_loss(
                                                logits,
                                                t_logits,
                                                None,
                                                kd_cfg.temp,
                                            );
                                            let mut total = ce.mul_scalar(1.0 - kd_cfg.alpha)
                                                + kl.mul_scalar(kd_cfg.alpha);
                                            if kd_cfg.hidden_weight > 0.0 {
                                                let h_mse =
                                                    kd_hidden_mse_loss(hidden, t_hidden, None);
                                                total =
                                                    total + h_mse.mul_scalar(kd_cfg.hidden_weight);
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
                            MicroBatch::Sft {
                                batch_size,
                                seq_len,
                                inputs,
                                targets,
                                loss_mask,
                            } => {
                                let inputs_t = Tensor::<2, Int>::from_data(
                                    TensorData::new(inputs, [batch_size, seq_len]),
                                    &train_device,
                                );
                                let targets_t = Tensor::<2, Int>::from_data(
                                    TensorData::new(targets, [batch_size, seq_len]),
                                    &train_device,
                                );
                                let mask_t = Tensor::<2>::from_data(
                                    TensorData::new(loss_mask, [batch_size, seq_len]),
                                    &train_device,
                                );
                                let teacher_out = kd_teacher.as_ref().map(|t_model| {
                                    let (tf, th) = t_model
                                        .forward_with_hidden(inputs_t.clone().without_autodiff());
                                    (lift_teacher(tf.logits), lift_teacher(th))
                                });
                                model.forward_backward_checkpointed_with_hidden(
                                    inputs_t,
                                    loss_scale,
                                    |logits, hidden| {
                                        t_ce_start = Instant::now();
                                        let ce = masked_cross_entropy_loss(
                                            logits.clone(),
                                            targets_t,
                                            mask_t.clone(),
                                        );
                                        let res = if let (Some((t_logits, t_hidden)), Some(kd_cfg)) =
                                            (teacher_out, kd)
                                        {
                                            let kl = kd_kl_divergence_loss(
                                                logits,
                                                t_logits,
                                                Some(mask_t.clone()),
                                                kd_cfg.temp,
                                            );
                                            let mut total = ce.mul_scalar(1.0 - kd_cfg.alpha)
                                                + kl.mul_scalar(kd_cfg.alpha);
                                            if kd_cfg.hidden_weight > 0.0 {
                                                let h_mse = kd_hidden_mse_loss(
                                                    hidden,
                                                    t_hidden,
                                                    Some(mask_t),
                                                );
                                                total =
                                                    total + h_mse.mul_scalar(kd_cfg.hidden_weight);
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
                        timings.forward_ms +=
                            t_ce_start.duration_since(t_micro_start).as_secs_f64() * 1000.0;
                        timings.ce_loss_ms +=
                            t_ce_end.duration_since(t_ce_start).as_secs_f64() * 1000.0;
                        timings.backward_ms +=
                            t_bwd_end.duration_since(t_ce_end).as_secs_f64() * 1000.0;
                        out
                    };

                    let local_grads = if per_gpu_ga == 1 {
                        let mb = microbatches
                            .into_iter()
                            .next()
                            .expect("per_gpu_ga == 1 must have 1 microbatch");
                        let out = run_micro(mb);
                        loss_sum = out.loss as f64;
                        fire_sum = out.avg_fire_rate as f64;
                        w_zero_sum = out.avg_w_zero as f64;
                        eff_ops_sum = out.eff_ops as f64;
                        out.grads
                    } else {
                        for mb in microbatches {
                            let out = run_micro(mb);
                            loss_sum += out.loss as f64;
                            fire_sum += out.avg_fire_rate as f64;
                            w_zero_sum += out.avg_w_zero as f64;
                            eff_ops_sum += out.eff_ops as f64;
                            grad_accumulator.accumulate(&model, out.grads);
                        }
                        grad_accumulator.grads()
                    };

                    let (avg_grads, sync_ms) = if let (Some(bbus), Some(red)) =
                        (bucket_bus.as_deref(), bucket_reducer.as_ref())
                    {
                        sync_gradients_bucketed_overlap(
                            rank,
                            bbus,
                            red,
                            &mut bucket_gen_counter,
                            &model,
                            local_grads,
                            &eval_device,
                            ddp_bf16_sync,
                            DDP_BF16_SYNC_MIN_ELEMS,
                            fast_opts.int8_sync,
                            DDP_INT8_SYNC_MIN_ELEMS,
                            fast_opts.overlap_bucket_bytes,
                        )?
                    } else {
                        sync_gradients_streaming(
                            rank,
                            &bus,
                            &mut gen_counter,
                            &model,
                            local_grads,
                            &eval_device,
                            ddp_bf16_sync,
                            DDP_BF16_SYNC_MIN_ELEMS,
                            fast_opts.int8_sync,
                            DDP_INT8_SYNC_MIN_ELEMS,
                        )?
                    };
                    timings.ddp_sync_ms = sync_ms;

                    let accum_denom = per_gpu_ga as f64;
                    Ok((
                        avg_grads,
                        loss_sum / accum_denom,
                        fire_sum / accum_denom,
                        w_zero_sum / accum_denom,
                        eff_ops_sum / accum_denom,
                        sync_ms,
                        timings,
                    ))
                })();

                let reply = match step_res {
                    Ok((avg_grads, loss, fire, w_zero, eff_ops, sync_ms, mut timings)) => {
                        let t_opt = Instant::now();
                        if let Some(ref mut fopt) = fast_optim {
                            model = fopt.step(lr, model, avg_grads);
                        } else {
                            model = optim.step(lr, model, avg_grads);
                        }
                        timings.optim_step_ms = t_opt.elapsed().as_secs_f64() * 1000.0;
                        Ok(WorkerReply::StepDone {
                            loss,
                            fire,
                            w_zero,
                            eff_ops,
                            sync_ms,
                            timings,
                        })
                    }
                    Err(e) => {
                        let msg = format!("rank {rank} step failed: {e}");
                        bus.abort(msg.clone());
                        if let Some(ref bbus) = bucket_bus {
                            bbus.abort(msg);
                        }
                        Err(e)
                    }
                };
                if reply_tx.send(reply).is_err() {
                    break;
                }
            }
            WorkerCmd::Eval {
                batch_size,
                seq_len,
                eval_batches,
                eval_seed,
                prev_best_val_loss,
                ckpt_dir,
                ckpt_cfg,
                sample_prompt,
                sample_tokens,
                sample_seed,
            } => {
                let eval_res = (|| -> Result<WorkerReply> {
                    let dataset = rank0_dataset
                        .as_deref()
                        .context("eval requested on worker without dataset")?;
                    let eval_model = model.valid();
                    let (val_loss, val_fire, val_w_zero, val_eff_ops) = evaluate_validation(
                        &eval_model,
                        dataset,
                        batch_size,
                        seq_len,
                        eval_batches,
                        eval_seed,
                        &eval_device,
                    )?;
                    let is_new_best = prev_best_val_loss.is_none_or(|prev| val_loss < prev);
                    if is_new_best {
                        save_best_checkpoint_atomic(&ckpt_dir, &eval_model, &ckpt_cfg)?;
                    }
                    let sample_text = if let Some(prompt) = sample_prompt.as_deref() {
                        let tokenizer = rank0_tokenizer
                            .as_deref()
                            .context("sample probe requested on worker without tokenizer")?;
                        Some(generate_packed_sample(
                            &eval_model,
                            tokenizer,
                            prompt,
                            sample_tokens,
                            sample_seed,
                        )?)
                    } else {
                        None
                    };
                    Ok(WorkerReply::EvalDone(DdpEvalStats {
                        val_loss,
                        val_fire,
                        val_w_zero,
                        val_eff_ops,
                        is_new_best,
                        sample_text,
                    }))
                })();
                if reply_tx.send(eval_res).is_err() {
                    break;
                }
            }
            WorkerCmd::SaveCheckpoint { ckpt_dir, ckpt_cfg } => {
                let save_res = (|| -> Result<WorkerReply> {
                    let valid_model = model.valid();
                    save_checkpoint_atomic(&ckpt_dir, &valid_model, &ckpt_cfg)?;
                    Ok(WorkerReply::CheckpointSaved)
                })();
                if reply_tx.send(save_res).is_err() {
                    break;
                }
            }
            WorkerCmd::ExportPacked { export_path } => {
                let export_res = (|| -> Result<WorkerReply> {
                    let packed = model.valid().into_packed_inference();
                    export_packed_checkpoint(&packed, &export_path)?;
                    Ok(WorkerReply::PackedExported)
                })();
                if reply_tx.send(export_res).is_err() {
                    break;
                }
            }
            WorkerCmd::ExtractParams => {
                let params_res = extract_model_params(&model).map(WorkerReply::Params);
                if reply_tx.send(params_res).is_err() {
                    break;
                }
            }
            WorkerCmd::Shutdown => {
                abort_guard.disarm();
                break;
            }
        }
    }
}

// ============================================================================
// Full CLI Training Entrypoint for Multi-GPU Sync-DDP
// ============================================================================

/// Executes Multi-GPU Synchronous DDP training from parsed [`CliArgs`] across `device_ids`
/// (called by `run_train` when `--devices` specifies `>= 2` GPUs).
pub fn run_train_ddp(args: &CliArgs, device_ids: &[usize]) -> Result<TrainSummary> {
    let fast_opts = DdpFastOptions {
        ddp_overlap: args.ddp_overlap,
        overlap_bucket_bytes: DEFAULT_DDP_OVERLAP_BUCKET_BYTES,
        train_fast: args.train_fast,
        optim_8bit: args.optim_8bit,
        ce_chunk_tokens: args.ce_chunk_tokens,
        profile_train: args.profile_train,
        int8_sync: args.ddp_int8_sync,
        sparse_spike_dw: args.sparse_spike_dw,
        ..DdpFastOptions::default()
    };
    run_train_ddp_with_options(args, device_ids, fast_opts)
}

/// Executes Multi-GPU Synchronous DDP training with explicit [`DdpFastOptions`]
/// (e.g. `--ddp-int8-sync`, `--optim-cpu-offload`, `--master-bf16-sr`, `--optim-muon`,
/// `--flip-dampen-thresh`).
pub fn run_train_ddp_with_options(
    args: &CliArgs,
    device_ids: &[usize],
    fast_opts: DdpFastOptions,
) -> Result<TrainSummary> {
    let explicit_devices: Vec<(Device, &'static str)> = device_ids
        .iter()
        .map(|&dev_id| select_inference_device_at(dev_id))
        .collect();
    run_train_ddp_on_devices_with_options(args, device_ids, explicit_devices, fast_opts)
}

/// Internal entrypoint allowing tests to pass explicit Burn [`Device`] targets (e.g., 2 replicas
/// on `Device::flex()` or 2 replicas on `Device::cuda(0)` on a single-GPU machine).
#[cfg(test)]
pub(crate) fn run_train_ddp_on_devices(
    args: &CliArgs,
    device_ids: &[usize],
    explicit_devices: Vec<(Device, &'static str)>,
) -> Result<TrainSummary> {
    let fast_opts = DdpFastOptions {
        ddp_overlap: args.ddp_overlap,
        overlap_bucket_bytes: DEFAULT_DDP_OVERLAP_BUCKET_BYTES,
        train_fast: args.train_fast,
        optim_8bit: args.optim_8bit,
        ce_chunk_tokens: args.ce_chunk_tokens,
        profile_train: args.profile_train,
        int8_sync: args.ddp_int8_sync,
        sparse_spike_dw: args.sparse_spike_dw,
        ..DdpFastOptions::default()
    };
    run_train_ddp_on_devices_with_options(args, device_ids, explicit_devices, fast_opts)
}

pub(crate) fn run_train_ddp_on_devices_with_options(
    args: &CliArgs,
    device_ids: &[usize],
    explicit_devices: Vec<(Device, &'static str)>,
    fast_opts: DdpFastOptions,
) -> Result<TrainSummary> {
    let world_size = explicit_devices.len();
    if world_size < 2 {
        bail!("DDP training requires at least 2 devices, got {world_size}");
    }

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

    let batch_size = args.resolved_batch_size();
    let seq_len = args.resolved_seq_len();
    let precision_override = resolve_precision_override(args)?;

    let (
        tokenizer,
        initial_model_cfg,
        init_weights,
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
        }
        if let Some(mode) = precision_override {
            model_cfg.mixed_precision_bf16 = mode.is_bf16();
        }
        model_cfg.validate();
        let migrate_anchored_decay = args.resolved_anchored_decay() && !model_cfg.anchored_decay;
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
            DdpInitWeights::CheckpointDir {
                dir: ckpt_dir.clone(),
                migrate_anchored_decay,
            },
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
        }
        if let Some(mode) = precision_override {
            model_cfg.mixed_precision_bf16 = mode.is_bf16();
        }
        model_cfg.validate();
        let migrate_anchored_decay = args.resolved_anchored_decay() && !model_cfg.anchored_decay;
        let banner = format!(
            "finetune: loaded pretrained weights from '{}' -> saving new checkpoints to '{}' (step counter reset to 0, steps={})",
            src_dir.display(),
            args.ckpt_dir.display(),
            args.steps,
        );
        (
            tokenizer,
            model_cfg,
            DdpInitWeights::CheckpointDir {
                dir: src_dir.to_path_buf(),
                migrate_anchored_decay,
            },
            0usize,
            0u64,
            None,
            Some(banner),
        )
    } else {
        let tokenizer = TextTokenizer::from_optional_file(args.tokenizer.as_deref())?;
        let precision = precision_override.unwrap_or(PrecisionMode::Fp32);
        let model_cfg = args.build_model_config(tokenizer.vocab_size(), precision)?;
        (
            tokenizer,
            model_cfg,
            DdpInitWeights::Fresh,
            0usize,
            0u64,
            None,
            None,
        )
    };

    // Validate optional KD teacher config before spawning workers.
    let kd_step_cfg = if let Some(teacher_dir) = args.kd_teacher.as_deref() {
        let teacher_cfg = load_checkpoint_config(teacher_dir).with_context(|| {
            format!(
                "failed to load KD teacher config from '{}'",
                teacher_dir.display()
            )
        })?;
        if teacher_cfg.model.vocab_size != initial_model_cfg.vocab_size {
            bail!(
                "KD teacher vocab_size ({}) != student vocab_size ({})",
                teacher_cfg.model.vocab_size,
                initial_model_cfg.vocab_size
            );
        }
        if args.kd_hidden_weight > 0.0 && teacher_cfg.model.d_model != initial_model_cfg.d_model {
            bail!(
                "--kd-hidden-weight={} requires teacher d_model ({}) == student d_model ({})",
                args.kd_hidden_weight,
                teacher_cfg.model.d_model,
                initial_model_cfg.d_model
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
        Some(KdStepConfig {
            alpha: args.kd_alpha,
            temp: args.kd_temp,
            hidden_weight: args.kd_hidden_weight,
        })
    } else {
        None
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
        let (ds, bin_vocab_size) = TokenDataset::from_bin_file(data_path, args.val_ratio as f32)?;
        if bin_vocab_size != tokenizer.vocab_size() {
            bail!(
                "binary dataset '{}' has vocab_size={}, which does not match active tokenizer '{}' vocab_size={}; pass matching --tokenizer <path>",
                data_path.display(),
                bin_vocab_size,
                tokenizer.kind_name(),
                tokenizer.vocab_size()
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

    let dataset_arc = Arc::new(dataset);
    let tokenizer_arc = Arc::new(tokenizer);

    if args.ce_chunk_tokens == 0 {
        bail!("--ce-chunk-tokens must be >= 1");
    }

    let mut engine = DdpEngine::spawn_with_options(
        device_ids,
        explicit_devices,
        initial_model_cfg,
        init_weights,
        args.seed,
        args.weight_decay,
        args.grad_clip,
        args.ddp_bf16_sync_enabled(),
        fast_opts,
        args.kd_teacher.clone(),
        Some(Arc::clone(&dataset_arc)),
        Some(Arc::clone(&tokenizer_arc)),
    )?;

    let init_info = engine.init_info().clone();
    let model_cfg = init_info.model_cfg.clone();
    let backend_name = init_info.backend_name;
    let amp_policy = init_info.amp_policy;

    if init_info.ddp_bf16_sync_fallback {
        eprintln!(
            "[WARN][ddp] --ddp-bf16-sync requested, but at least one device on backend '{}' does not support DType::BF16; falling back to exact FP32 wire sync",
            backend_name
        );
    }
    if init_info.migrated_anchored_decay {
        println!(
            "[anchored-decay] migrated legacy time_decay_raw -> base_w_c + delta (zero output discontinuity)"
        );
    }

    let ckpt_cfg = CheckpointConfig {
        model: model_cfg.clone(),
        tokenizer: tokenizer_arc.metadata(),
    };

    let schedule_total_steps = args.total_steps.unwrap_or(args.steps);
    let warmup_steps = resolve_warmup_steps(schedule_total_steps, args.warmup_steps);
    let target_step = start_step + args.steps;

    let global_eff_batch = batch_size * args.grad_accum * world_size;
    let tokens_per_step_u64 = (global_eff_batch * seq_len) as u64;
    let start_tokens_seen = if saved_tokens_seen > 0 {
        saved_tokens_seen
    } else {
        (start_step as u64).saturating_mul(tokens_per_step_u64)
    };

    println!(
        "snn-cli train | backend={} | data_fmt={} ({:.3}s) | tokenizer={} (vocab={}) | {} | batch={}x{}x{} (eff_batch={})",
        backend_name,
        data_format_label,
        data_load_secs,
        tokenizer_arc.kind_name(),
        tokenizer_arc.vocab_size(),
        dataset_counts_str,
        batch_size,
        args.grad_accum,
        world_size,
        global_eff_batch,
    );
    let ddp_sync_label = if init_info.ddp_int8_sync {
        format!(
            "gpu-int8-blk{DDP_INT8_BLOCK_SIZE}(>{DDP_INT8_SYNC_MIN_ELEMS})+fp32(<={DDP_INT8_SYNC_MIN_ELEMS})"
        )
    } else if init_info.ddp_bf16_sync {
        format!("bf16(>{DDP_BF16_SYNC_MIN_ELEMS})+fp32(<={DDP_BF16_SYNC_MIN_ELEMS})")
    } else {
        "fp32".to_string()
    };
    println!(
        "ddp=true | devices={device_ids:?} (world_size={world_size}) | ddp_sync={ddp_sync_label} | ddp_overlap={} | train_fast={} | sparse_spike_dw={} | optim_8bit={} | per_gpu_bs={batch_size} | per_gpu_ga={} | global_eff_batch={global_eff_batch} | tokens_per_step={tokens_per_step_u64}",
        init_info.ddp_overlap,
        fast_opts.train_fast,
        init_info.sparse_spike_dw,
        fast_opts.optim_8bit,
        args.grad_accum,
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
    log_amp_policy_warning(amp_policy, backend_name);

    println!(
        "model: d_model={} n_layers={} ffn_mult={} params={} | precision={} | dense_rwkv={} bitlinear(v={}, o={}) bitlinear_all={} | dynamic_decay={} (rank={}) tie_embeddings={} grad_checkpoint={} anchored_decay={} | lif(beta={}, v_th={}, D={}, hard_reset={}) bipolar={} | lr={} (sched={}, warmup={}, min_ratio={}{})",
        model_cfg.d_model,
        model_cfg.n_layers,
        model_cfg.ffn_mult,
        init_info.num_params,
        amp_policy.label(),
        model_cfg.use_dense_baseline,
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
    let prefetcher = if args.train_fast {
        let cap = (world_size * args.grad_accum * 2).max(2);
        let src = match dataset_arc.as_ref() {
            TrainingDataset::Lm(lm_ds) => {
                crate::data::PrefetchDatasetSource::Lm(Arc::new(lm_ds.clone()))
            }
            TrainingDataset::Sft(sft_ds) => {
                crate::data::PrefetchDatasetSource::Sft(Arc::new(sft_ds.clone()))
            }
        };
        Some(PrefetchBatchSampler::with_capacity(
            src, batch_size, seq_len, rng_seed, cap,
        )?)
    } else {
        None
    };
    let mut train_profiler = args
        .profile_train
        .then(|| TrainProfileAccumulator::new(tokens_per_step_u64));
    let tokens_per_step = tokens_per_step_u64 as f64;
    let log_every = if args.eval_every > 0 {
        args.eval_every.clamp(1, 50)
    } else {
        50
    };

    let train_start = Instant::now();
    let mut window_start = Instant::now();
    let mut window_steps = 0usize;
    let mut window_sync_ms_sum = 0.0f64;

    let mut final_train_loss = 0.0f32;
    let mut final_val_loss = None;
    let mut final_fire_rate = 0.0f32;
    let mut final_w_zero = 0.0f32;
    let mut final_eff_ops = 0.0f32;
    let mut last_sample = None;

    for local_step in 1..=args.steps {
        let step_wall_t0 = Instant::now();
        let global_step = start_step + local_step;
        let tokens_seen =
            start_tokens_seen.saturating_add((local_step as u64).saturating_mul(tokens_per_step_u64));
        let is_last = local_step == args.steps;
        let do_eval =
            can_eval_val && ((args.eval_every > 0 && global_step % args.eval_every == 0) || is_last);
        let do_log = local_step == 1 || global_step % log_every == 0 || do_eval || is_last;

        // Sample `world_size * grad_accum` disjoint microbatches in deterministic order
        // matching single-GPU `grad_accum = world_size * per_gpu_ga`.
        let mut rank_microbatches = Vec::with_capacity(world_size);
        for _rank in 0..world_size {
            let mut per_rank = Vec::with_capacity(args.grad_accum);
            for _micro in 0..args.grad_accum {
                let mb = if let Some(ref pf) = prefetcher {
                    MicroBatch::from_prefetched(pf.next_batch()?)
                } else {
                    sample_dataset_microbatch(&dataset_arc, batch_size, seq_len, &mut train_rng)?
                };
                per_rank.push(mb);
            }
            rank_microbatches.push(per_rank);
        }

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

        let step_stats = engine.step_with_sync(rank_microbatches, current_lr, kd_step_cfg, do_log)?;
        if let Some(ref mut prof) = train_profiler {
            prof.record_step(
                step_stats.timings,
                step_wall_t0.elapsed().as_secs_f64() * 1000.0,
            );
        }

        window_steps += 1;
        window_sync_ms_sum += step_stats.sync_ms;
        final_train_loss = step_stats.train_loss;
        final_fire_rate = step_stats.fire_rate;
        final_w_zero = step_stats.w_zero;
        final_eff_ops = step_stats.eff_ops;

        if do_log {
            let elapsed_window = window_start.elapsed().as_secs_f64().max(1e-9);
            let tok_per_sec = (window_steps as f64 * tokens_per_step) / elapsed_window;
            let avg_sync_ms = window_sync_ms_sum / (window_steps.max(1) as f64);
            window_start = Instant::now();
            window_steps = 0;
            window_sync_ms_sum = 0.0;

            let elapsed_s = train_start.elapsed().as_secs_f64();
            let remaining_steps = args.steps.saturating_sub(local_step);
            let eta_secs = if remaining_steps == 0 {
                0.0
            } else {
                (elapsed_s / (local_step as f64)) * (remaining_steps as f64)
            };
            let eta_str = format_eta(eta_secs);
            let tokens_str = format_token_count(tokens_seen);

            let sparsity = 1.0 - step_stats.fire_rate;
            if do_eval {
                let eval_stats = engine.eval_rank0(
                    batch_size,
                    seq_len,
                    args.eval_batches,
                    args.seed.wrapping_add(1_000_000 + global_step as u64),
                    best_val_loss,
                    &args.ckpt_dir,
                    &ckpt_cfg,
                    args.sample_prompt.as_deref(),
                    args.sample_tokens,
                    args.seed.wrapping_add(2_000_000 + global_step as u64),
                )?;
                final_val_loss = Some(eval_stats.val_loss);
                if eval_stats.is_new_best {
                    best_val_loss = Some(eval_stats.val_loss);
                }
                let val_sparsity = 1.0 - eval_stats.val_fire;
                let ppl = (eval_stats.val_loss as f64).exp();
                let best_tag = if eval_stats.is_new_best {
                    " [new best]"
                } else {
                    ""
                };
                println!(
                    "step {global_step:>5}/{target_step} | lr {current_lr:.2e} | train_loss {:.4} | val_loss {:.4} | ppl {ppl:.2} | fire {:.2}% | sparsity {:.2}% | w_zero {:.2}% | eff_ops {:.2}% | tokens {tokens_str} | {tok_per_sec:.1} tok/s | sync {avg_sync_ms:.1}ms | ETA {eta_str}{best_tag}",
                    step_stats.train_loss,
                    eval_stats.val_loss,
                    eval_stats.val_fire * 100.0,
                    val_sparsity * 100.0,
                    eval_stats.val_w_zero * 100.0,
                    eval_stats.val_eff_ops * 100.0,
                );
                append_metrics_jsonl(
                    &args.ckpt_dir,
                    &MetricsRecord {
                        step: global_step,
                        tokens_seen,
                        train_loss: step_stats.train_loss,
                        val_loss: Some(eval_stats.val_loss),
                        ppl: Some(ppl),
                        fire: eval_stats.val_fire,
                        sparsity: val_sparsity,
                        w_zero: eval_stats.val_w_zero,
                        eff_ops: eval_stats.val_eff_ops,
                        lr: current_lr,
                        tok_s: tok_per_sec,
                        elapsed_s,
                    },
                )?;

                if let Some(sample_text) = eval_stats.sample_text {
                    let single_line = sample_text.replace('\r', "").replace('\n', "\\n");
                    println!("[sample step={global_step}] {single_line}");
                    last_sample = Some(sample_text);
                }
            } else {
                println!(
                    "step {global_step:>5}/{target_step} | lr {current_lr:.2e} | train_loss {:.4} | val_loss    n/a | ppl    n/a | fire {:.2}% | sparsity {:.2}% | w_zero {:.2}% | eff_ops {:.2}% | tokens {tokens_str} | {tok_per_sec:.1} tok/s | sync {avg_sync_ms:.1}ms | ETA {eta_str}",
                    step_stats.train_loss,
                    step_stats.fire_rate * 100.0,
                    sparsity * 100.0,
                    step_stats.w_zero * 100.0,
                    step_stats.eff_ops * 100.0,
                );
                append_metrics_jsonl(
                    &args.ckpt_dir,
                    &MetricsRecord {
                        step: global_step,
                        tokens_seen,
                        train_loss: step_stats.train_loss,
                        val_loss: None,
                        ppl: None,
                        fire: step_stats.fire_rate,
                        sparsity,
                        w_zero: step_stats.w_zero,
                        eff_ops: step_stats.eff_ops,
                        lr: current_lr,
                        tok_s: tok_per_sec,
                        elapsed_s,
                    },
                )?;
            }
        }

        let do_save = (args.save_every > 0 && global_step % args.save_every == 0) || is_last;
        if do_save {
            engine.save_checkpoint_rank0(&args.ckpt_dir, &ckpt_cfg)?;
            save_trainer_state_atomic(
                &args.ckpt_dir,
                &TrainerState {
                    completed_steps: global_step,
                    best_val_loss,
                    tokens_seen,
                },
            )?;
            println!(
                "saved checkpoint -> {} (step {global_step})",
                args.ckpt_dir.join(WEIGHTS_FILENAME).display()
            );
        }
    }

    if let Some(export_path) = &args.export_packed {
        engine.export_packed_rank0(export_path)?;
    }

    engine.shutdown()?;

    if let Some(ref prof) = train_profiler {
        print!("{}", prof.format_report("ddp"));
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

#[cfg(test)]
mod tests {
    use super::*;
    use clap::Parser;
    use snn_core::LifConfig;
    use snn_model::presets::format_vram_report_with_ddp;
    use std::sync::atomic::{AtomicU64, Ordering};

    static DDP_TEST_COUNTER: AtomicU64 = AtomicU64::new(0);

    fn unique_ddp_temp_dir(prefix: &str) -> PathBuf {
        let id = DDP_TEST_COUNTER.fetch_add(1, Ordering::Relaxed);
        let dir = std::env::temp_dir().join(format!(
            "snn_cli_ddp_{prefix}_{}_{id}",
            std::process::id()
        ));
        fs::create_dir_all(&dir).expect("create temp test dir");
        dir
    }

    fn max_param_diff(
        a: &[(Vec<usize>, Vec<f32>)],
        b: &[(Vec<usize>, Vec<f32>)],
    ) -> f32 {
        assert_eq!(a.len(), b.len(), "parameter count mismatch");
        let mut max_diff = 0.0f32;
        for ((shape_a, vals_a), (shape_b, vals_b)) in a.iter().zip(b.iter()) {
            assert_eq!(shape_a, shape_b, "parameter shape mismatch");
            assert_eq!(vals_a.len(), vals_b.len(), "parameter length mismatch");
            for (&x, &y) in vals_a.iter().zip(vals_b.iter()) {
                let d = (x - y).abs();
                if d > max_diff {
                    max_diff = d;
                }
            }
        }
        max_diff
    }

    #[test]
    fn ddp_parse_devices_validation() {
        assert_eq!(parse_devices("0").unwrap(), vec![0]);
        assert_eq!(parse_devices("0,1").unwrap(), vec![0, 1]);
        assert_eq!(parse_devices("1,0").unwrap(), vec![1, 0]);
        assert_eq!(parse_devices(" 2 , 0 , 1 ").unwrap(), vec![2, 0, 1]);
        assert_eq!(resolve_devices(None).unwrap(), vec![0]);
        assert_eq!(resolve_devices(Some("0,1")).unwrap(), vec![0, 1]);

        // Reject empty, malformed, negative, non-numeric, and duplicate device IDs.
        assert!(parse_devices("").is_err());
        assert!(parse_devices("   ").is_err());
        assert!(parse_devices(",0").is_err());
        assert!(parse_devices("0,").is_err());
        assert!(parse_devices("0,,1").is_err());
        assert!(parse_devices("-1").is_err());
        assert!(parse_devices("0,abc").is_err());
        let dup_err = parse_devices("0,0").unwrap_err().to_string();
        assert!(
            dup_err.contains("duplicate"),
            "expected duplicate error message, got: {dup_err}"
        );
        assert!(parse_devices("1,2,1").is_err());
    }

    #[test]
    fn ddp_mathematical_parity_3_steps_exact_vs_single_device() {
        run_parity_case(
            SpikingRwkvConfig::new(64, 64, 2)
                .with_ffn_mult(2)
                .with_lif(LifConfig::default()),
            "standard",
        );
    }

    #[test]
    fn ddp_mathematical_parity_v2_flags_grad_checkpoint_and_anchored_decay() {
        run_parity_case(
            SpikingRwkvConfig::new(64, 64, 2)
                .with_ffn_mult(2)
                .with_lif(LifConfig::default().with_max_spike_level(2))
                .with_bitlinear_all(true)
                .with_dynamic_decay(true)
                .with_decay_lora_rank(16)
                .with_tie_embeddings(true)
                .with_anchored_decay(true)
                .with_grad_checkpoint(true),
            "v2_gc_anchored",
        );
    }

    fn run_parity_case(model_cfg: SpikingRwkvConfig, label: &str) {
        let seed = 2026u64;
        let lr = 3e-3f64;
        let weight_decay = 0.01f32;
        let grad_clip = 1.0f32;
        let batch_size = 2usize;
        let seq_len = 8usize;
        let num_steps = 3usize;

        let (base_device, backend_name) = select_inference_device_at(0);
        base_device.seed(seed);
        let ref_train_device = if model_cfg.grad_checkpoint {
            base_device.clone().autodiff().gradient_checkpointing()
        } else {
            base_device.clone().autodiff()
        };
        ref_train_device.seed(seed);

        // 1. Initialize reference model and snapshot exact starting weights for DDP replicas.
        let mut ref_model = model_cfg.init(&ref_train_device);
        let mut init_store = SafetensorsStore::from_bytes(None);
        ref_model
            .valid()
            .save_into(&mut init_store)
            .expect("serialize reference initial weights");
        let init_bytes = Arc::new(init_store.get_bytes().expect("read initial safetensors bytes"));

        // Deterministic microbatches `[b0, b1]` per step.
        let mut data_rng = StdRng::seed_from_u64(seed + 77);
        let mut step_batches: Vec<(MicroBatch, MicroBatch)> = Vec::with_capacity(num_steps);
        for _ in 0..num_steps {
            let mut mk = || {
                let mut inputs = Vec::with_capacity(batch_size * seq_len);
                let mut targets = Vec::with_capacity(batch_size * seq_len);
                for _ in 0..(batch_size * seq_len) {
                    inputs.push(data_rng.random_range(0..model_cfg.vocab_size as i64));
                    targets.push(data_rng.random_range(0..model_cfg.vocab_size as i64));
                }
                MicroBatch::Lm {
                    batch_size,
                    seq_len,
                    inputs,
                    targets,
                }
            };
            step_batches.push((mk(), mk()));
        }

        // 2. Run 3 optimizer steps on single device (`world_size=1, grad_accum=2`, microbatches `[b0, b1]`).
        let mut ref_optim = AdamWConfig::new()
            .with_weight_decay(weight_decay)
            .with_grad_clipping(Some(GradientClippingConfig::Norm(grad_clip)))
            .init();
        let ref_loss_fn = CrossEntropyLossConfig::new().init(&ref_train_device);
        let mut ref_accum = GradientsAccumulator::<SpikingRwkv>::new();
        let mut ref_losses = Vec::with_capacity(num_steps);

        for (b0, b1) in &step_batches {
            let mut loss_sum = 0.0f64;
            for mb in [b0, b1] {
                let MicroBatch::Lm {
                    batch_size: bs,
                    seq_len: sl,
                    inputs,
                    targets,
                } = mb
                else {
                    unreachable!()
                };
                let inp = Tensor::<2, Int>::from_data(
                    TensorData::new(inputs.clone(), [*bs, *sl]),
                    &ref_train_device,
                );
                let tgt = Tensor::<2, Int>::from_data(
                    TensorData::new(targets.clone(), [*bs, *sl]),
                    &ref_train_device,
                )
                .reshape([bs * sl]);
                let out = ref_model.forward_backward_checkpointed(inp, 0.5, |logits| {
                    let logits_2d = logits.reshape([bs * sl, model_cfg.vocab_size]);
                    ref_loss_fn.forward(logits_2d, tgt)
                });
                loss_sum += out.loss as f64;
                ref_accum.accumulate(&ref_model, out.grads);
            }
            ref_losses.push((loss_sum * 0.5) as f32);
            let grads = ref_accum.grads();
            ref_model = ref_optim.step(lr, ref_model, grads);
        }
        let ref_params = extract_model_params(&ref_model).expect("extract reference params");

        // 3. Run 3 optimizer steps on 2-replica Sync-DDP (`world_size=2, per_gpu_ga=1`, rank0=b0, rank1=b1).
        // Uses 2 copies of the active local device so this test runs cleanly on BOTH CPU (`Device::flex()`)
        // AND single-GPU CUDA (`Device::cuda(0)`).
        let mut engine = DdpEngine::spawn(
            &[0, 1],
            vec![
                (base_device.clone(), backend_name),
                (base_device.clone(), backend_name),
            ],
            model_cfg.clone(),
            DdpInitWeights::SafetensorsBytes(init_bytes),
            seed,
            weight_decay,
            grad_clip,
            false,
            None,
            None,
            None,
        )
        .expect("spawn 2-replica DdpEngine");

        let mut ddp_losses = Vec::with_capacity(num_steps);
        for (b0, b1) in step_batches {
            let stats = engine
                .step(vec![vec![b0], vec![b1]], lr, None)
                .expect("ddp step must succeed");
            ddp_losses.push(stats.train_loss);
        }

        let rank0_params = engine.extract_rank_params(0).expect("extract rank 0 params");
        let rank1_params = engine.extract_rank_params(1).expect("extract rank 1 params");
        engine.shutdown().expect("shutdown DdpEngine");

        let mut max_loss_diff = 0.0f32;
        for (step_idx, (&rl, &dl)) in ref_losses.iter().zip(ddp_losses.iter()).enumerate() {
            let diff = (rl - dl).abs();
            if diff > max_loss_diff {
                max_loss_diff = diff;
            }
            assert!(
                diff < 1e-4,
                "[{label}] step {} loss mismatch: ref={rl} ddp={dl} diff={diff}",
                step_idx + 1
            );
        }

        let r0_vs_ref = max_param_diff(&rank0_params, &ref_params);
        let r1_vs_ref = max_param_diff(&rank1_params, &ref_params);
        let r0_vs_r1 = max_param_diff(&rank0_params, &rank1_params);

        eprintln!(
            "[ddp parity:{label} backend={backend_name}] max_loss_diff={max_loss_diff:.3e} | max_param_diff(r0,ref)={r0_vs_ref:.3e} | max_param_diff(r1,ref)={r1_vs_ref:.3e} | max_param_diff(r0,r1)={r0_vs_r1:.3e}"
        );

        assert!(
            r0_vs_ref < 1e-4,
            "[{label}] rank 0 vs single-device max param diff = {r0_vs_ref} >= 1e-4"
        );
        assert!(
            r1_vs_ref < 1e-4,
            "[{label}] rank 1 vs single-device max param diff = {r1_vs_ref} >= 1e-4"
        );
        assert!(
            r0_vs_r1 < 1e-6,
            "[{label}] rank 0 vs rank 1 max param diff = {r0_vs_r1} >= 1e-6"
        );
    }

    #[test]
    fn ddp_checkpoint_resume_roundtrip_single_to_ddp_to_single() {
        let tmp = unique_ddp_temp_dir("ckpt_roundtrip");
        let corpus_path = tmp.join("corpus.txt");
        let ckpt_dir = tmp.join("ckpt");

        let corpus = "Spiking-RWKV BitNet b1.58 multi-GPU Sync-DDP checkpoint resume parity! \
                      吾輩は猫である。名前はまだ無い。\n"
            .repeat(16);
        fs::write(&corpus_path, &corpus).expect("write corpus");

        // Phase 1: Single-device training for 2 steps (`bs=2, ga=2, seq_len=8` -> 32 tok/step -> 64 tokens).
        let args_single_1 = CliArgs::parse_from([
            "snn-cli",
            "--data",
            corpus_path.to_str().unwrap(),
            "--ckpt-dir",
            ckpt_dir.to_str().unwrap(),
            "--d-model",
            "32",
            "--n-layers",
            "1",
            "--ffn-mult",
            "2",
            "--batch-size",
            "2",
            "--grad-accum",
            "2",
            "--seq-len",
            "8",
            "--steps",
            "2",
            "--lr",
            "3e-3",
            "--eval-every",
            "2",
            "--eval-batches",
            "1",
            "--save-every",
            "2",
            "--seed",
            "42",
        ]);
        let sum1 = crate::run_train(&args_single_1).expect("phase 1 single-device train");
        assert_eq!(sum1.steps_completed, 2);
        let st1 = load_trainer_state(&ckpt_dir)
            .expect("read trainer_state phase 1")
            .expect("trainer_state must exist");
        assert_eq!(st1.completed_steps, 2);
        assert_eq!(st1.tokens_seen, 2 * (2 * 2 * 8));

        // Phase 2: Resume with 2-replica Sync-DDP for +2 steps (`per_gpu_bs=2, per_gpu_ga=1, world=2` -> 32 tok/step -> +64 = 128 tokens).
        let args_ddp_2 = CliArgs::parse_from([
            "snn-cli",
            "--resume",
            "--data",
            corpus_path.to_str().unwrap(),
            "--ckpt-dir",
            ckpt_dir.to_str().unwrap(),
            "--devices",
            "0,1",
            "--batch-size",
            "2",
            "--grad-accum",
            "1",
            "--seq-len",
            "8",
            "--steps",
            "2",
            "--lr",
            "3e-3",
            "--eval-every",
            "2",
            "--eval-batches",
            "1",
            "--save-every",
            "2",
            "--seed",
            "42",
        ]);
        let (dev0, backend_name) = select_inference_device_at(0);
        let sum2 = run_train_ddp_on_devices(
            &args_ddp_2,
            &[0, 1],
            vec![(dev0.clone(), backend_name), (dev0, backend_name)],
        )
        .expect("phase 2 DDP resume train");
        assert_eq!(sum2.steps_completed, 4);
        assert!(sum2.final_train_loss.is_finite());
        assert!(sum2.final_val_loss.is_some_and(f32::is_finite));
        let st2 = load_trainer_state(&ckpt_dir)
            .expect("read trainer_state phase 2")
            .expect("trainer_state must exist");
        assert_eq!(st2.completed_steps, 4);
        let ddp_tokens_per_step = 2 * 2 * 8; // per_gpu_bs=2 * per_gpu_ga=1 * world=2 * seq_len=8
        assert_eq!(st2.tokens_seen, 64 + 2 * ddp_tokens_per_step);

        // Phase 3: Resume back on single-device for +1 step (`bs=2, ga=2, seq_len=8` -> +32 = 160 tokens).
        let args_single_3 = CliArgs::parse_from([
            "snn-cli",
            "--resume",
            "--data",
            corpus_path.to_str().unwrap(),
            "--ckpt-dir",
            ckpt_dir.to_str().unwrap(),
            "--devices",
            "0",
            "--batch-size",
            "2",
            "--grad-accum",
            "2",
            "--seq-len",
            "8",
            "--steps",
            "1",
            "--lr",
            "3e-3",
            "--eval-every",
            "1",
            "--eval-batches",
            "1",
            "--save-every",
            "1",
            "--seed",
            "42",
        ]);
        let sum3 = crate::run_train(&args_single_3).expect("phase 3 single-device resume train");
        assert_eq!(sum3.steps_completed, 5);
        assert!(sum3.final_train_loss.is_finite());
        assert!(sum3.final_val_loss.is_some_and(f32::is_finite));
        // Loss continuity: resumed single-device loss stays close to DDP final loss (no weight corruption/reset).
        assert!(
            (sum3.final_train_loss - sum2.final_train_loss).abs() < 1.5,
            "unexpected loss jump across DDP -> single-device resume: ddp={} single={}",
            sum2.final_train_loss,
            sum3.final_train_loss
        );

        let st3 = load_trainer_state(&ckpt_dir)
            .expect("read trainer_state phase 3")
            .expect("trainer_state must exist");
        assert_eq!(st3.completed_steps, 5);
        assert_eq!(st3.tokens_seen, 128 + (2 * 2 * 8));

        let _ = fs::remove_dir_all(&tmp);
    }

    #[test]
    fn ddp_dry_run_vram_500m_two_devices() {
        let args = CliArgs::parse_from([
            "snn-cli",
            "--dry-run-vram",
            "--devices",
            "0,1",
            "--preset",
            "500m",
            "--bf16",
            "--grad-checkpoint",
            "--batch-size",
            "4",
            "--grad-accum",
            "8",
        ]);
        let devices = resolve_devices(args.devices.as_deref()).expect("parse --devices 0,1");
        assert_eq!(devices, vec![0, 1]);

        let est = crate::run_dry_run_vram(&args).expect("--dry-run-vram with --devices 0,1 must succeed");
        let report = format_vram_report_with_ddp(&est, &devices, args.grad_accum);
        assert!(report.contains("world_size=2"));
        assert!(report.contains("devices=[0, 1]"));
        assert!(report.contains("per_gpu_bs=4"));
        assert!(report.contains("per_gpu_ga=8"));
        assert!(report.contains("global_eff_batch=64"));
        assert!(report.contains("global_tokens_per_step=65536"));
        assert!(report.contains("PER-GPU"));
        // Verify 500M BF16 + GC fits per-GPU on RTX 5060 Ti (16 GB)
        assert_eq!(est.gpu_verdicts[0].status, snn_model::GpuFitStatus::Ok);
    }

    #[test]
    fn ddp_bf16_sync_cli_flags_default_and_overrides() {
        let default_args = CliArgs::parse_from(["snn-cli"]);
        assert!(default_args.ddp_bf16_sync_enabled());

        let explicit_on = CliArgs::parse_from(["snn-cli", "--ddp-bf16-sync"]);
        assert!(explicit_on.ddp_bf16_sync_enabled());

        let explicit_true = CliArgs::parse_from(["snn-cli", "--ddp-bf16-sync=true"]);
        assert!(explicit_true.ddp_bf16_sync_enabled());

        let explicit_false = CliArgs::parse_from(["snn-cli", "--ddp-bf16-sync=false"]);
        assert!(!explicit_false.ddp_bf16_sync_enabled());

        let no_flag = CliArgs::parse_from(["snn-cli", "--no-ddp-bf16-sync"]);
        assert!(!no_flag.ddp_bf16_sync_enabled());

        let re_enabled = CliArgs::parse_from(["snn-cli", "--no-ddp-bf16-sync", "--ddp-bf16-sync"]);
        assert!(re_enabled.ddp_bf16_sync_enabled());

        let re_disabled = CliArgs::parse_from(["snn-cli", "--ddp-bf16-sync", "--no-ddp-bf16-sync"]);
        assert!(!re_disabled.ddp_bf16_sync_enabled());
    }

    #[test]
    fn ddp_bf16_wire_bus_threshold_parallel_and_world3() {
        let (device, _backend) = select_inference_device_at(0);

        // 1. Small tensor (<= 4096) via exact FP32 wire preserves sub-BF16 precision (0 ULP diff).
        {
            let bus = AllReduceBus::new(2);
            let n = DDP_BF16_SYNC_MIN_ELEMS;
            let a_vals: Vec<f32> = (0..n).map(|i| 1.0 + (i as f32) * 1e-6).collect();
            let b_vals: Vec<f32> = (0..n).map(|i| 1.0 + (i as f32) * 1.37e-6).collect();
            let expected: Vec<f32> = a_vals
                .iter()
                .zip(b_vals.iter())
                .map(|(&a, &b)| (((a as f64) + (b as f64)) * 0.5) as f32)
                .collect();

            let d0 = TensorData::new(a_vals, [n]);
            let d1 = TensorData::new(b_vals, [n]);
            assert_eq!(d0.bytes().len(), n * 4);

            let (o0, o1) = thread::scope(|s| {
                let b0 = Arc::clone(&bus);
                let b1 = Arc::clone(&bus);
                let h0 = s.spawn(move || b0.all_reduce_param(0, 0, Some(GradWire::Fp32(d0))));
                let h1 = s.spawn(move || b1.all_reduce_param(1, 0, Some(GradWire::Fp32(d1))));
                (
                    h0.join().unwrap().unwrap().unwrap(),
                    h1.join().unwrap().unwrap().unwrap(),
                )
            });

            let (GradWire::Fp32(r0), GradWire::Fp32(r1)) = (o0, o1) else {
                panic!("expected FP32 wire outputs for numel == 4096");
            };
            assert_eq!(r0.dtype(), DType::F32);
            assert_eq!(r0.as_slice::<f32>().unwrap(), expected.as_slice());
            assert_eq!(r1.as_slice::<f32>().unwrap(), expected.as_slice());
        }

        // 2. Large tensor (> 4096, and >= PARALLEL_REDUCE_MIN_ELEMS) via BF16 GPU wire:
        //    verifies 2 B/elem wire size, parallel reduction path, bit-identical r0 == r1,
        //    and GPU upload + cast back to FP32.
        {
            let bus = AllReduceBus::new(2);
            let n = PARALLEL_REDUCE_MIN_ELEMS + 137;
            let a_vals: Vec<f32> = (0..n).map(|i| ((i % 97) as f32 - 48.0) * 0.01).collect();
            let b_vals: Vec<f32> = (0..n).map(|i| ((i % 89) as f32 - 44.0) * 0.015).collect();

            let t0_bf16 = Tensor::<1>::from_data(TensorData::new(a_vals.clone(), [n]), &device)
                .cast(FloatDType::BF16);
            let t1_bf16 = Tensor::<1>::from_data(TensorData::new(b_vals.clone(), [n]), &device)
                .cast(FloatDType::BF16);
            let d0 = t0_bf16.try_into_data().unwrap();
            let d1 = t1_bf16.try_into_data().unwrap();
            assert_eq!(d0.dtype(), DType::BF16);
            assert_eq!(d0.bytes().len(), n * 2, "BF16 wire must use 2 bytes/elem");

            let (o0, o1) = thread::scope(|s| {
                let b0 = Arc::clone(&bus);
                let b1 = Arc::clone(&bus);
                let h0 = s.spawn(move || b0.all_reduce_param(0, 1, Some(GradWire::Bf16(d0))));
                let h1 = s.spawn(move || b1.all_reduce_param(1, 1, Some(GradWire::Bf16(d1))));
                (
                    h0.join().unwrap().unwrap().unwrap(),
                    h1.join().unwrap().unwrap().unwrap(),
                )
            });

            let (GradWire::Bf16(r0), GradWire::Bf16(r1)) = (o0, o1) else {
                panic!("expected BF16 wire outputs for large tensor");
            };
            assert_eq!(r0.dtype(), DType::BF16);
            assert_eq!(r0.bytes().len(), n * 2);
            assert_eq!(
                r0.as_slice::<bf16>().unwrap(),
                r1.as_slice::<bf16>().unwrap(),
                "rank 0 and rank 1 BF16 outputs must be bit-identical"
            );

            // Roundtrip upload as BF16 -> cast F32 on device and check accuracy vs FP32 ref.
            let up0 = Tensor::<1>::from_data(r0, (&device, DType::BF16)).cast(FloatDType::F32);
            assert_eq!(up0.dtype(), DType::F32);
            let got = up0.into_data().try_to_vec::<f32>().unwrap();
            let mut max_err = 0.0f32;
            for i in 0..n {
                let exact = (a_vals[i] + b_vals[i]) * 0.5;
                let err = (got[i] - exact).abs();
                if err > max_err {
                    max_err = err;
                }
            }
            assert!(
                max_err < 1e-2,
                "BF16 parallel wire reduction max_err={max_err} >= 1e-2"
            );
        }

        // 3. World size 3 BF16 + FP32 reusable scratch paths.
        {
            let bus = AllReduceBus::new(3);
            let n = DDP_BF16_SYNC_MIN_ELEMS + 16;
            let mk_bf16 = |offset: f32| {
                let v: Vec<bf16> = (0..n)
                    .map(|i| bf16::from_f32((i as f32) * 1e-4 + offset))
                    .collect();
                GradWire::Bf16(TensorData::new(v, [n]))
            };
            let w0 = mk_bf16(0.1);
            let w1 = mk_bf16(0.4);
            let w2 = mk_bf16(0.7);
            let (r0, r1, r2) = thread::scope(|s| {
                let b0 = Arc::clone(&bus);
                let b1 = Arc::clone(&bus);
                let b2 = Arc::clone(&bus);
                let h0 = s.spawn(move || b0.all_reduce_param(0, 0, Some(w0)));
                let h1 = s.spawn(move || b1.all_reduce_param(1, 0, Some(w1)));
                let h2 = s.spawn(move || b2.all_reduce_param(2, 0, Some(w2)));
                (
                    h0.join().unwrap().unwrap().unwrap(),
                    h1.join().unwrap().unwrap().unwrap(),
                    h2.join().unwrap().unwrap().unwrap(),
                )
            });
            let (GradWire::Bf16(d0), GradWire::Bf16(d1), GradWire::Bf16(d2)) = (r0, r1, r2) else {
                panic!("expected BF16 outputs for world_size=3");
            };
            assert_eq!(d0.as_slice::<bf16>().unwrap(), d1.as_slice::<bf16>().unwrap());
            assert_eq!(d0.as_slice::<bf16>().unwrap(), d2.as_slice::<bf16>().unwrap());
            let first = d0.as_slice::<bf16>().unwrap()[0].to_f32();
            assert!((first - 0.4).abs() < 5e-3, "world_size=3 mean got {first}");
        }
    }

    #[test]
    fn ddp_bf16_sync_end_to_end_mixed_large_and_small_params_parity() {
        // d_model=96, n_layers=1, ffn_mult=2, vocab=64 guarantees BOTH:
        // - Large 2D params (> 4096): embed (6144), TimeMix r/k/v/o (9216), FFN k/v/r (18432) -> BF16 wire
        // - Small 1D/LoRA params (<= 4096): LayerNorm, time_decay_raw, time_first, time_mix_* (96),
        //   decay_lora_w1/w2 (1536) -> exact FP32 wire.
        let model_cfg = SpikingRwkvConfig::new(64, 96, 1)
            .with_ffn_mult(2)
            .with_lif(LifConfig::default().with_max_spike_level(2))
            .with_bitlinear_all(true)
            .with_dynamic_decay(true)
            .with_decay_lora_rank(16)
            .with_anchored_decay(true);

        let seed = 2027u64;
        let lr = 3e-3f64;
        let weight_decay = 0.01f32;
        let grad_clip = 1.0f32;
        let batch_size = 2usize;
        let seq_len = 8usize;
        let num_steps = 3usize;

        let (base_device, backend_name) = select_inference_device_at(0);
        base_device.seed(seed);
        let ref_train_device = base_device.clone().autodiff();
        ref_train_device.seed(seed);

        let mut ref_model = model_cfg.init(&ref_train_device);
        let init_params = extract_model_params(&ref_model).expect("extract init params");
        let small_count = init_params
            .iter()
            .filter(|(_, v)| v.len() <= DDP_BF16_SYNC_MIN_ELEMS)
            .count();
        let large_count = init_params
            .iter()
            .filter(|(_, v)| v.len() > DDP_BF16_SYNC_MIN_ELEMS)
            .count();
        assert!(small_count > 0, "test model must contain <= 4096 params");
        assert!(large_count > 0, "test model must contain > 4096 params");

        let mut init_store = SafetensorsStore::from_bytes(None);
        ref_model
            .valid()
            .save_into(&mut init_store)
            .expect("serialize init weights");
        let init_bytes = Arc::new(init_store.get_bytes().expect("read init bytes"));

        let mut data_rng = StdRng::seed_from_u64(seed + 99);
        let mut step_batches: Vec<(MicroBatch, MicroBatch)> = Vec::with_capacity(num_steps);
        for _ in 0..num_steps {
            let mut mk = || {
                let mut inputs = Vec::with_capacity(batch_size * seq_len);
                let mut targets = Vec::with_capacity(batch_size * seq_len);
                for _ in 0..(batch_size * seq_len) {
                    inputs.push(data_rng.random_range(0..model_cfg.vocab_size as i64));
                    targets.push(data_rng.random_range(0..model_cfg.vocab_size as i64));
                }
                MicroBatch::Lm {
                    batch_size,
                    seq_len,
                    inputs,
                    targets,
                }
            };
            step_batches.push((mk(), mk()));
        }

        // 1. Exact FP32 single-device reference (`grad_accum=2`).
        let mut ref_optim = AdamWConfig::new()
            .with_weight_decay(weight_decay)
            .with_grad_clipping(Some(GradientClippingConfig::Norm(grad_clip)))
            .init();
        let ref_loss_fn = CrossEntropyLossConfig::new().init(&ref_train_device);
        let mut ref_accum = GradientsAccumulator::<SpikingRwkv>::new();
        let mut ref_losses = Vec::with_capacity(num_steps);
        for (b0, b1) in &step_batches {
            let mut loss_sum = 0.0f64;
            for mb in [b0, b1] {
                let MicroBatch::Lm {
                    batch_size: bs,
                    seq_len: sl,
                    inputs,
                    targets,
                } = mb
                else {
                    unreachable!()
                };
                let inp = Tensor::<2, Int>::from_data(
                    TensorData::new(inputs.clone(), [*bs, *sl]),
                    &ref_train_device,
                );
                let tgt = Tensor::<2, Int>::from_data(
                    TensorData::new(targets.clone(), [*bs, *sl]),
                    &ref_train_device,
                )
                .reshape([bs * sl]);
                let out = ref_model.forward_backward_checkpointed(inp, 0.5, |logits| {
                    let logits_2d = logits.reshape([bs * sl, model_cfg.vocab_size]);
                    ref_loss_fn.forward(logits_2d, tgt)
                });
                loss_sum += out.loss as f64;
                ref_accum.accumulate(&ref_model, out.grads);
            }
            ref_losses.push((loss_sum * 0.5) as f32);
            let grads = ref_accum.grads();
            ref_model = ref_optim.step(lr, ref_model, grads);
        }
        let ref_params = extract_model_params(&ref_model).expect("extract ref params");

        // 2. 2-replica Sync-DDP with `--ddp-bf16-sync` enabled.
        let mut engine = DdpEngine::spawn(
            &[0, 1],
            vec![
                (base_device.clone(), backend_name),
                (base_device.clone(), backend_name),
            ],
            model_cfg,
            DdpInitWeights::SafetensorsBytes(init_bytes),
            seed,
            weight_decay,
            grad_clip,
            true,
            None,
            None,
            None,
        )
        .expect("spawn BF16-sync DdpEngine");
        assert!(
            engine.init_info().ddp_bf16_sync,
            "backend '{backend_name}' must activate BF16 wire sync"
        );

        let mut ddp_losses = Vec::with_capacity(num_steps);
        for (b0, b1) in step_batches {
            let stats = engine
                .step(vec![vec![b0], vec![b1]], lr, None)
                .expect("ddp bf16-sync step must succeed");
            ddp_losses.push(stats.train_loss);
        }
        let r0_params = engine.extract_rank_params(0).expect("extract r0 params");
        let r1_params = engine.extract_rank_params(1).expect("extract r1 params");
        engine.shutdown().expect("shutdown DdpEngine");

        let max_loss_diff = ref_losses
            .iter()
            .zip(ddp_losses.iter())
            .map(|(&a, &b)| (a - b).abs())
            .fold(0.0f32, f32::max);
        let r0_vs_ref = max_param_diff(&r0_params, &ref_params);
        let r0_vs_r1 = max_param_diff(&r0_params, &r1_params);

        eprintln!(
            "[ddp bf16-sync parity backend={backend_name}] small_params={small_count} large_params={large_count} | max_loss_diff={max_loss_diff:.3e} | max_param_diff(r0,ref)={r0_vs_ref:.3e} | max_param_diff(r0,r1)={r0_vs_r1:.3e}"
        );

        #[cfg(feature = "cuda")]
        assert!(
            r0_vs_r1 <= 1e-6,
            "rank 0 and rank 1 must match within 1e-6 under CUDA BF16 wire sync, got {r0_vs_r1:.3e}"
        );
        #[cfg(not(feature = "cuda"))]
        assert_eq!(
            r0_vs_r1, 0.0,
            "rank 0 and rank 1 must remain bit-identical under BF16 wire sync"
        );
        assert!(
            max_loss_diff < 2e-2,
            "BF16 wire sync loss diff {max_loss_diff} >= 2e-2 vs FP32 reference"
        );
        assert!(
            r0_vs_ref < 2e-2,
            "BF16 wire sync param diff {r0_vs_ref} >= 2e-2 vs FP32 reference"
        );
    }

    #[test]
    fn ddp_overlap_multi_bucket_exact_parity_vs_streaming_bf16_and_fp32() {
        let model_cfg = SpikingRwkvConfig::new(64, 96, 2)
            .with_ffn_mult(2)
            .with_lif(LifConfig::default().with_max_spike_level(2))
            .with_bitlinear_all(true)
            .with_dynamic_decay(true)
            .with_decay_lora_rank(16)
            .with_tie_embeddings(true)
            .with_anchored_decay(true)
            .with_grad_checkpoint(true);

        let seed = 2031u64;
        let lr = 3e-3f64;
        let weight_decay = 0.01f32;
        let grad_clip = 1.0f32;
        let batch_size = 2usize;
        let seq_len = 8usize;
        let num_steps = 3usize;

        let (base_device, backend_name) = select_inference_device_at(0);
        base_device.seed(seed);
        let init_dev = base_device.clone().autodiff();
        init_dev.seed(seed);
        let init_model = model_cfg.init(&init_dev);
        let mut init_store = SafetensorsStore::from_bytes(None);
        init_model
            .valid()
            .save_into(&mut init_store)
            .expect("serialize init weights");
        let init_bytes = Arc::new(init_store.get_bytes().expect("read init bytes"));

        let mut data_rng = StdRng::seed_from_u64(seed + 55);
        let mut step_batches = Vec::with_capacity(num_steps);
        for _ in 0..num_steps {
            let mut mk = || {
                let mut inputs = Vec::with_capacity(batch_size * seq_len);
                let mut targets = Vec::with_capacity(batch_size * seq_len);
                for _ in 0..(batch_size * seq_len) {
                    inputs.push(data_rng.random_range(0..model_cfg.vocab_size as i64));
                    targets.push(data_rng.random_range(0..model_cfg.vocab_size as i64));
                }
                MicroBatch::Lm {
                    batch_size,
                    seq_len,
                    inputs,
                    targets,
                }
            };
            step_batches.push((mk(), mk()));
        }

        // 1. Streaming non-overlap reference (`--ddp-bf16-sync`).
        let mut stream_engine = DdpEngine::spawn_with_options(
            &[0, 1],
            vec![
                (base_device.clone(), backend_name),
                (base_device.clone(), backend_name),
            ],
            model_cfg.clone(),
            DdpInitWeights::SafetensorsBytes(Arc::clone(&init_bytes)),
            seed,
            weight_decay,
            grad_clip,
            true,
            DdpFastOptions::default(),
            None,
            None,
            None,
        )
        .expect("spawn streaming DdpEngine");

        for (b0, b1) in &step_batches {
            stream_engine
                .step(vec![vec![b0.clone()], vec![b1.clone()]], lr, None)
                .expect("streaming DDP step");
        }
        let stream_r0 = stream_engine.extract_rank_params(0).expect("stream r0");
        stream_engine.shutdown().expect("shutdown stream_engine");

        // 2. Bucketed overlap DDP (`--ddp-overlap` with small 2 KiB bucket cap forcing 15+ overlapped buckets/step!).
        let overlap_opts = DdpFastOptions {
            ddp_overlap: true,
            overlap_bucket_bytes: 2048,
            ..DdpFastOptions::default()
        };
        let mut overlap_engine = DdpEngine::spawn_with_options(
            &[0, 1],
            vec![
                (base_device.clone(), backend_name),
                (base_device.clone(), backend_name),
            ],
            model_cfg,
            DdpInitWeights::SafetensorsBytes(init_bytes),
            seed,
            weight_decay,
            grad_clip,
            true,
            overlap_opts,
            None,
            None,
            None,
        )
        .expect("spawn bucketed overlap DdpEngine");
        assert!(overlap_engine.init_info().ddp_overlap);

        for (b0, b1) in step_batches {
            let stats = overlap_engine
                .step(vec![vec![b0], vec![b1]], lr, None)
                .expect("overlap DDP step");
            assert!(stats.train_loss.is_finite());
            assert!(stats.timings.ddp_sync_ms >= 0.0);
        }
        let overlap_r0 = overlap_engine.extract_rank_params(0).expect("overlap r0");
        let overlap_r1 = overlap_engine.extract_rank_params(1).expect("overlap r1");
        overlap_engine.shutdown().expect("shutdown overlap_engine");

        assert_eq!(
            max_param_diff(&overlap_r0, &overlap_r1),
            0.0,
            "Rank 0 and Rank 1 must remain 100% bit-identical under --ddp-overlap"
        );
        assert_eq!(
            max_param_diff(&overlap_r0, &stream_r0),
            0.0,
            "Bucketed --ddp-overlap must produce bit-identical weights vs streaming Sync-DDP"
        );
    }

    #[test]
    fn ddp_overlap_and_train_fast_two_rank_exact_weight_parity_and_cli() {
        let model_cfg = SpikingRwkvConfig::new(64, 64, 2)
            .with_ffn_mult(2)
            .with_lif(LifConfig::default().with_max_spike_level(2))
            .with_bitlinear_all(true)
            .with_dynamic_decay(true)
            .with_decay_lora_rank(16)
            .with_tie_embeddings(true)
            .with_anchored_decay(true)
            .with_grad_checkpoint(true)
            .with_precision(PrecisionMode::Bf16);

        let seed = 2033u64;
        let lr = 4e-3f64;
        let batch_size = 2usize;
        let seq_len = 8usize;
        let (base_device, backend_name) = select_inference_device_at(0);
        base_device.seed(seed);

        let mut data_rng = StdRng::seed_from_u64(seed + 19);
        let mut mk_mb = || {
            let mut inputs = Vec::with_capacity(batch_size * seq_len);
            let mut targets = Vec::with_capacity(batch_size * seq_len);
            for _ in 0..(batch_size * seq_len) {
                inputs.push(data_rng.random_range(0..model_cfg.vocab_size as i64));
                targets.push(data_rng.random_range(0..model_cfg.vocab_size as i64));
            }
            MicroBatch::Lm {
                batch_size,
                seq_len,
                inputs,
                targets,
            }
        };

        for optim_8bit in [false, true] {
            let fast_opts = DdpFastOptions {
                ddp_overlap: true,
                overlap_bucket_bytes: 2048,
                train_fast: true,
                optim_8bit,
                ce_chunk_tokens: 7,
                profile_train: true,
                ..DdpFastOptions::default()
            };
            let mut engine = DdpEngine::spawn_with_options(
                &[0, 1],
                vec![
                    (base_device.clone(), backend_name),
                    (base_device.clone(), backend_name),
                ],
                model_cfg.clone(),
                DdpInitWeights::Fresh,
                seed,
                0.01,
                1.0,
                true,
                fast_opts,
                None,
                None,
                None,
            )
            .expect("spawn --ddp-overlap + --train-fast engine");

            for step_idx in 0..4 {
                let b0_a = mk_mb();
                let b0_b = mk_mb();
                let b1_a = mk_mb();
                let b1_b = mk_mb();
                let sync_now = step_idx == 0 || step_idx == 3;
                let stats = engine
                    .step_with_sync(vec![vec![b0_a, b0_b], vec![b1_a, b1_b]], lr, None, sync_now)
                    .expect("train-fast overlap DDP step");
                if sync_now {
                    assert!(stats.train_loss.is_finite() && stats.train_loss > 0.0);
                    assert!((0.0..=1.0).contains(&stats.fire_rate));
                    assert!((0.0..=1.0).contains(&stats.w_zero));
                }
                assert!(stats.timings.weight_quant_ms >= 0.0);
                assert!(stats.timings.optim_step_ms >= 0.0);
            }

            let r0 = engine.extract_rank_params(0).expect("extract r0");
            let r1 = engine.extract_rank_params(1).expect("extract r1");
            engine.shutdown().expect("shutdown engine");

            let diff = max_param_diff(&r0, &r1);
            #[cfg(feature = "cuda")]
            assert!(
                diff <= 1e-6,
                "--ddp-overlap + --train-fast (optim_8bit={optim_8bit}) rank0 vs rank1 CUDA weight diff must be <= 1e-6, got {diff:.3e}"
            );
            #[cfg(not(feature = "cuda"))]
            assert_eq!(
                diff, 0.0,
                "--ddp-overlap + --train-fast (optim_8bit={optim_8bit}) rank0 vs rank1 weight diff must be 0.0, got {diff}"
            );
        }

        // Also test end-to-end `run_train_ddp_on_devices` with PrefetchBatchSampler + `--profile-train`
        let tmp = unique_ddp_temp_dir("overlap_train_fast_cli");
        let corpus_path = tmp.join("corpus.txt");
        let ckpt_dir = tmp.join("ckpt");
        let corpus = "TerSpike v2 --ddp-overlap --train-fast --optim-8bit --profile-train E2E!\n"
            .repeat(20);
        fs::write(&corpus_path, &corpus).expect("write corpus");

        let cli_args = CliArgs::parse_from([
            "snn-cli",
            "--data",
            corpus_path.to_str().unwrap(),
            "--ckpt-dir",
            ckpt_dir.to_str().unwrap(),
            "--devices",
            "0,1",
            "--ddp-overlap",
            "--train-fast",
            "--optim-8bit",
            "--ce-chunk-tokens",
            "16",
            "--profile-train",
            "--bf16",
            "--grad-checkpoint",
            "--bitlinear-all",
            "--dynamic-decay",
            "--decay-lora-rank",
            "8",
            "--anchored-decay",
            "--tie-embeddings",
            "--d-model",
            "32",
            "--n-layers",
            "2",
            "--ffn-mult",
            "2",
            "--batch-size",
            "2",
            "--grad-accum",
            "2",
            "--seq-len",
            "8",
            "--steps",
            "3",
            "--eval-every",
            "3",
            "--eval-batches",
            "1",
            "--save-every",
            "3",
            "--seed",
            "42",
        ]);
        let sum = run_train_ddp_on_devices(
            &cli_args,
            &[0, 1],
            vec![(base_device.clone(), backend_name), (base_device, backend_name)],
        )
        .expect("run_train_ddp_on_devices with --ddp-overlap --train-fast --optim-8bit");
        assert_eq!(sum.steps_completed, 3);
        assert!(sum.final_train_loss.is_finite());
        assert!(sum.train_profile.is_some_and(|p| p.steps() == 3));

        let _ = fs::remove_dir_all(&tmp);
    }

    #[test]
    fn ddp_resume_and_finetune_no_grad_checkpoint_overrides_config() {
        let tmp = unique_ddp_temp_dir("no_grad_ckpt_override");
        let corpus_path = tmp.join("corpus.txt");
        let ckpt_dir = tmp.join("ckpt");
        let ft_dir = tmp.join("ckpt_ft");
        let corpus = "DDP --resume --no-grad-checkpoint override verification corpus.\n".repeat(24);
        fs::write(&corpus_path, &corpus).expect("write corpus");

        let (base_device, backend_name) = select_inference_device_at(0);

        // Phase 1: Train initial checkpoint with `--grad-checkpoint`
        let init_args = CliArgs::parse_from([
            "snn-cli",
            "--data",
            corpus_path.to_str().unwrap(),
            "--ckpt-dir",
            ckpt_dir.to_str().unwrap(),
            "--devices",
            "0,1",
            "--grad-checkpoint",
            "--d-model",
            "32",
            "--n-layers",
            "2",
            "--ffn-mult",
            "2",
            "--batch-size",
            "2",
            "--grad-accum",
            "1",
            "--seq-len",
            "8",
            "--steps",
            "2",
            "--eval-every",
            "2",
            "--eval-batches",
            "1",
            "--save-every",
            "2",
            "--seed",
            "42",
        ]);
        let sum1 = run_train_ddp_on_devices(
            &init_args,
            &[0, 1],
            vec![
                (base_device.clone(), backend_name),
                (base_device.clone(), backend_name),
            ],
        )
        .expect("phase 1 DDP --grad-checkpoint train");
        assert_eq!(sum1.steps_completed, 2);
        let cfg1 = load_checkpoint_config(&ckpt_dir).expect("load phase 1 config.json");
        assert!(
            cfg1.model.grad_checkpoint,
            "phase 1 checkpoint must have grad_checkpoint == true"
        );

        // Phase 2: DDP `--finetune` with `--no-grad-checkpoint` overrides to `false`
        let ft_args = CliArgs::parse_from([
            "snn-cli",
            "--finetune",
            ckpt_dir.to_str().unwrap(),
            "--data",
            corpus_path.to_str().unwrap(),
            "--ckpt-dir",
            ft_dir.to_str().unwrap(),
            "--devices",
            "0,1",
            "--no-grad-checkpoint",
            "--batch-size",
            "2",
            "--grad-accum",
            "1",
            "--seq-len",
            "8",
            "--steps",
            "2",
            "--eval-every",
            "2",
            "--eval-batches",
            "1",
            "--save-every",
            "2",
            "--seed",
            "42",
        ]);
        let sum_ft = run_train_ddp_on_devices(
            &ft_args,
            &[0, 1],
            vec![
                (base_device.clone(), backend_name),
                (base_device.clone(), backend_name),
            ],
        )
        .expect("phase 2 DDP --finetune --no-grad-checkpoint");
        assert_eq!(sum_ft.steps_completed, 2);
        assert!(sum_ft.final_train_loss.is_finite());
        let cfg_ft = load_checkpoint_config(&ft_dir).expect("load finetuned config.json");
        assert!(
            !cfg_ft.model.grad_checkpoint,
            "DDP --finetune --no-grad-checkpoint must persist grad_checkpoint == false"
        );

        // Phase 3: DDP `--resume --no-grad-checkpoint` overrides `grad_checkpoint: true` -> `false`
        let resume_args = CliArgs::parse_from([
            "snn-cli",
            "--resume",
            "--data",
            corpus_path.to_str().unwrap(),
            "--ckpt-dir",
            ckpt_dir.to_str().unwrap(),
            "--devices",
            "0,1",
            "--no-grad-checkpoint",
            "--batch-size",
            "2",
            "--grad-accum",
            "1",
            "--seq-len",
            "8",
            "--steps",
            "2",
            "--eval-every",
            "2",
            "--eval-batches",
            "1",
            "--save-every",
            "2",
            "--seed",
            "42",
        ]);
        let sum2 = run_train_ddp_on_devices(
            &resume_args,
            &[0, 1],
            vec![
                (base_device.clone(), backend_name),
                (base_device, backend_name),
            ],
        )
        .expect("phase 3 DDP --resume --no-grad-checkpoint");
        assert_eq!(sum2.steps_completed, 4);
        assert!(sum2.final_train_loss.is_finite());

        let cfg2 = load_checkpoint_config(&ckpt_dir).expect("load resumed config.json");
        assert!(
            !cfg2.model.grad_checkpoint,
            "DDP --resume --no-grad-checkpoint must override and persist grad_checkpoint == false"
        );

        let _ = fs::remove_dir_all(&tmp);
    }

    #[test]
    fn ddp_int8_sync_roundtrip_wire_halving_and_10step_error_feedback_convergence() {
        let n = DDP_INT8_SYNC_MIN_ELEMS + 256; // 4352 > 4096

        // Construct a realistic heavy-tailed gradient (one large outlier + small signal entries
        // below 0.5 * scale) where naive INT8 without Error-Feedback drops small entries to 0!
        let mut base_grad = vec![0.0f32; n];
        base_grad[0] = 1.0f32; // forces scale = 1.0 / 127 ~= 0.007874
        for (i, v) in base_grad.iter_mut().enumerate().skip(1) {
            // Magnitudes in [-0.003, +0.003]: strictly < 0.5 * scale, so naive INT8 rounds them to 0!
            let sign = if i % 2 == 0 { 1.0f32 } else { -1.0f32 };
            *v = sign * (0.0008f32 + ((i % 23) as f32) * 0.0001f32);
        }

        // (a) Single-step round-trip & wire byte halving vs BF16 (and 4x vs FP32).
        let mut ef_single = DdpInt8ErrorFeedback::new();
        let pid = ParamId::new();
        let (q, scale) = ef_single.compress_param(pid, &base_grad);
        assert_eq!(q.len(), n);
        assert!(scale > 0.0 && scale.is_finite());
        let wire_int8 = GradWire::Int8(Int8GradWire {
            q: q.clone(),
            scale,
            shape: vec![64, n / 64],
        });
        let bf16_bytes = n * 2;
        let fp32_bytes = n * 4;
        assert_eq!(wire_int8.wire_bytes(), n + 4);
        assert!(
            wire_int8.wire_bytes() < bf16_bytes / 2 + 16,
            "INT8 wire bytes ({}) must be ~half of BF16 ({bf16_bytes})",
            wire_int8.wire_bytes()
        );
        assert!(
            wire_int8.wire_bytes() * 3 < fp32_bytes,
            "INT8 wire bytes ({}) must be ~1/4 of FP32 ({fp32_bytes})",
            wire_int8.wire_bytes()
        );
        let deq = dequantize_grad_int8(&q, scale);
        let resid = ef_single.residual(&pid).expect("residual must be tracked");
        for i in 0..n {
            // Exact conservation: deq[i] + residual[i] == base_grad[i]
            assert!(
                ((deq[i] + resid[i]) - base_grad[i]).abs() < 1e-6,
                "single-step EF conservation failed at {i}: deq={} resid={} g={}",
                deq[i],
                resid[i],
                base_grad[i]
            );
        }

        // (b) 10-step cumulative gradient sum with Error-Feedback vs without Error-Feedback
        //     (tested across a 2-rank AllReduceBus!).
        let bus = AllReduceBus::new(2);
        let mut ef_r0 = DdpInt8ErrorFeedback::new();
        let mut ef_r1 = DdpInt8ErrorFeedback::new();
        let pid_r0 = ParamId::new();
        let pid_r1 = ParamId::new();

        let mut exact_cum = vec![0.0f32; n];
        let mut ef_cum = vec![0.0f32; n];
        let mut no_ef_cum = vec![0.0f32; n];

        for step in 0..10u64 {
            // Slightly different per-rank gradients every step
            let g0: Vec<f32> = base_grad
                .iter()
                .enumerate()
                .map(|(i, &v)| if i == 0 { v } else { v * (1.0 + 0.02 * (step as f32)) })
                .collect();
            let g1: Vec<f32> = base_grad
                .iter()
                .enumerate()
                .map(|(i, &v)| if i == 0 { v * 0.95 } else { v * (0.9 + 0.02 * (step as f32)) })
                .collect();

            for i in 0..n {
                exact_cum[i] += 0.5 * (g0[i] + g1[i]);
            }

            // Without Error-Feedback: fresh zero residual every step
            let mut tmp0 = Vec::new();
            let mut tmp1 = Vec::new();
            let (nq0, ns0) = quantize_grad_int8_with_ef(&g0, &mut tmp0);
            let (nq1, ns1) = quantize_grad_int8_with_ef(&g1, &mut tmp1);
            for i in 0..n {
                no_ef_cum[i] += 0.5 * ((nq0[i] as f32) * ns0 + (nq1[i] as f32) * ns1);
            }

            // With persistent per-rank Error-Feedback across 2-rank AllReduceBus
            let (q0, s0) = ef_r0.compress_param(pid_r0, &g0);
            let (q1, s1) = ef_r1.compress_param(pid_r1, &g1);
            let w0 = GradWire::Int8(Int8GradWire {
                q: q0,
                scale: s0,
                shape: vec![n],
            });
            let w1 = GradWire::Int8(Int8GradWire {
                q: q1,
                scale: s1,
                shape: vec![n],
            });
            let (out0, out1) = thread::scope(|scope| {
                let b0 = Arc::clone(&bus);
                let b1 = Arc::clone(&bus);
                let h0 = scope.spawn(move || b0.all_reduce_param(0, step, Some(w0)));
                let h1 = scope.spawn(move || b1.all_reduce_param(1, step, Some(w1)));
                (
                    h0.join().unwrap().unwrap().unwrap(),
                    h1.join().unwrap().unwrap().unwrap(),
                )
            });
            let (GradWire::Fp32(d0), GradWire::Fp32(d1)) = (out0, out1) else {
                panic!("expected reduced FP32 output from INT8 AllReduceBus");
            };
            let s0_out = d0.as_slice::<f32>().unwrap();
            let s1_out = d1.as_slice::<f32>().unwrap();
            assert_eq!(s0_out, s1_out, "rank 0 and rank 1 reduced INT8+EF outputs must be bit-identical");
            for i in 0..n {
                ef_cum[i] += s0_out[i];
            }
        }

        let max_err_ef = exact_cum
            .iter()
            .zip(ef_cum.iter())
            .map(|(&a, &b)| (a - b).abs())
            .fold(0.0f32, f32::max);
        let max_err_no_ef = exact_cum
            .iter()
            .zip(no_ef_cum.iter())
            .map(|(&a, &b)| (a - b).abs())
            .fold(0.0f32, f32::max);

        assert!(
            max_err_ef < max_err_no_ef * 0.25,
            "10-step cumulative error with EF ({max_err_ef:.6}) must be strictly smaller than without EF ({max_err_no_ef:.6})"
        );
        // Bounded by a single quantization half-step (~0.5 * 1.0/127 ~= 0.004)
        assert!(
            max_err_ef < 0.005,
            "10-step cumulative error with EF ({max_err_ef:.6}) must stay bounded by <= 0.5*scale"
        );
    }

    #[test]
    fn ddp_int8_sync_small_and_1d_stay_exact_fp32_and_e2e_overlap_parity() {
        let (base_device, backend_name) = select_inference_device_at(0);

        // (c) Verify small/1D params (numel <= 4096) and 1D params (> 4096) bypass INT8+EF
        //     and remain exact FP32 + FP64 deterministic averaging (0 ULP diff).
        {
            let cfg_small_large = SpikingRwkvConfig::new(64, 96, 1)
                .with_ffn_mult(2)
                .with_lif(LifConfig::default().with_max_spike_level(2))
                .with_bitlinear_all(true)
                .with_dynamic_decay(true)
                .with_decay_lora_rank(16)
                .with_anchored_decay(true);
            let dev = base_device.clone().autodiff();
            dev.seed(301);
            let model = cfg_small_large.init(&dev);

            // Build exact deterministic synthetic gradients for every trainable parameter on rank 0 & rank 1.
            struct SynthGrads {
                g0: GradientsParams,
                g1: GradientsParams,
                small_expected: HashMap<ParamId, Vec<f32>>,
                large_expected_gpu_int8: HashMap<ParamId, Vec<f32>>,
                large_expected_exact: HashMap<ParamId, Vec<f32>>,
            }
            impl ModuleVisitor for SynthGrads {
                fn visit_float<const D: usize>(&mut self, param: &Param<Tensor<D>>) {
                    if !param.is_require_grad() {
                        return;
                    }
                    let val = param.val().inner();
                    let dims = val.dims();
                    let n = val.shape().num_elements();
                    let dev = val.device();
                    let v0: Vec<f32> = (0..n).map(|i| 1.0 + (i as f32) * 1.13e-6).collect();
                    let v1: Vec<f32> = (0..n).map(|i| 1.0 + (i as f32) * 1.79e-6).collect();
                    let exp_exact: Vec<f32> = v0
                        .iter()
                        .zip(v1.iter())
                        .map(|(&a, &b)| (((a as f64) + (b as f64)) * 0.5f64) as f32)
                        .collect();
                    let t0 = Tensor::<D>::from_data(TensorData::new(v0, dims), &dev);
                    let t1 = Tensor::<D>::from_data(TensorData::new(v1, dims), &dev);
                    if D == 1 || n <= DDP_INT8_SYNC_MIN_ELEMS {
                        self.small_expected.insert(param.id, exp_exact);
                    } else {
                        let p0 = quantize_grad_blockwise_int8_gpu(t0.clone().reshape([n]));
                        let p1 = quantize_grad_blockwise_int8_gpu(t1.clone().reshape([n]));
                        let avg_pkt = average_int8_grad_packets_parallel(&[p0, p1]);
                        let exp_int8 = dequantize_grad_blockwise_int8_gpu(&avg_pkt, &dev)
                            .into_data()
                            .try_to_vec::<f32>()
                            .unwrap();
                        self.large_expected_gpu_int8.insert(param.id, exp_int8);
                        self.large_expected_exact.insert(param.id, exp_exact);
                    }
                    self.g0.register::<D>(param.id, t0);
                    self.g1.register::<D>(param.id, t1);
                }
            }
            let mut synth = SynthGrads {
                g0: GradientsParams::new(),
                g1: GradientsParams::new(),
                small_expected: HashMap::new(),
                large_expected_gpu_int8: HashMap::new(),
                large_expected_exact: HashMap::new(),
            };
            model.visit(&mut synth);
            assert!(!synth.small_expected.is_empty());
            assert!(!synth.large_expected_gpu_int8.is_empty());

            let bus = AllReduceBus::new(2);
            let model0 = model.clone();
            let model1 = model.clone();
            let dev0 = base_device.clone();
            let dev1 = base_device.clone();
            let g0 = synth.g0;
            let g1 = synth.g1;

            let (avg0, _avg1) = thread::scope(|scope| {
                let b0 = Arc::clone(&bus);
                let b1 = Arc::clone(&bus);
                let h0 = scope.spawn(move || {
                    let mut gc = 0u64;
                    let (avg, _) = sync_gradients_streaming(
                        0,
                        &b0,
                        &mut gc,
                        &model0,
                        g0,
                        &dev0,
                        false,
                        DDP_BF16_SYNC_MIN_ELEMS,
                        true,
                        DDP_INT8_SYNC_MIN_ELEMS,
                    )
                    .unwrap();
                    avg
                });
                let h1 = scope.spawn(move || {
                    let mut gc = 0u64;
                    let (avg, _) = sync_gradients_streaming(
                        1,
                        &b1,
                        &mut gc,
                        &model1,
                        g1,
                        &dev1,
                        false,
                        DDP_BF16_SYNC_MIN_ELEMS,
                        true,
                        DDP_INT8_SYNC_MIN_ELEMS,
                    )
                    .unwrap();
                    avg
                });
                (h0.join().unwrap(), h1.join().unwrap())
            });

            // Every large 2D param (> 4096) used GPU blockwise INT8 (256-elem blocks);
            // every small/1D param stayed exact FP32 + FP64 deterministic average bit-for-bit!
            struct VerifyMixedInt8AndExactSmall {
                avg: GradientsParams,
                small_expected: HashMap<ParamId, Vec<f32>>,
                large_expected_gpu_int8: HashMap<ParamId, Vec<f32>>,
                large_expected_exact: HashMap<ParamId, Vec<f32>>,
            }
            impl ModuleVisitor for VerifyMixedInt8AndExactSmall {
                fn visit_float<const D: usize>(&mut self, param: &Param<Tensor<D>>) {
                    if let Some(exp) = self.small_expected.get(&param.id) {
                        let got = self
                            .avg
                            .remove::<D>(param.id)
                            .expect("small/1D param avg grad present")
                            .into_data()
                            .try_to_vec::<f32>()
                            .unwrap();
                        assert_eq!(
                            got.as_slice(),
                            exp.as_slice(),
                            "small/1D param {:?} must stay exact FP32 + FP64 deterministic average",
                            param.id
                        );
                    } else if let Some(exp_int8) = self.large_expected_gpu_int8.get(&param.id) {
                        let got = self
                            .avg
                            .remove::<D>(param.id)
                            .expect("large 2D param avg grad present")
                            .into_data()
                            .try_to_vec::<f32>()
                            .unwrap();
                        assert_eq!(
                            got.as_slice(),
                            exp_int8.as_slice(),
                            "large 2D param {:?} must match GPU blockwise INT8 reference bit-for-bit",
                            param.id
                        );
                        let exp_exact = &self.large_expected_exact[&param.id];
                        let max_err = got
                            .iter()
                            .zip(exp_exact.iter())
                            .map(|(&a, &b)| (a - b).abs())
                            .fold(0.0f32, f32::max);
                        assert!(
                            max_err < 1.5e-2,
                            "large 2D param {:?} GPU blockwise INT8 error {max_err} >= 1.5e-2",
                            param.id
                        );
                    }
                }
            }
            let mut verifier = VerifyMixedInt8AndExactSmall {
                avg: avg0,
                small_expected: synth.small_expected,
                large_expected_gpu_int8: synth.large_expected_gpu_int8,
                large_expected_exact: synth.large_expected_exact,
            };
            model.visit(&mut verifier);
        }

        // (c2) Verify GPU-side blockwise INT8 wire size (~1.0156 B/elem, half of BF16) and world_size=3 bus path.
        {
            let n = 65_536usize;
            let mk_pkt = |offset: f32| {
                let vals: Vec<f32> = (0..n)
                    .map(|i| (((i % 131) as f32 - 65.0) * 0.01) + offset)
                    .collect();
                let t = Tensor::<1>::from_data(TensorData::new(vals, [n]), &base_device);
                let pkt = quantize_grad_blockwise_int8_gpu(t);
                GradWire::GpuInt8(GpuInt8GradWire {
                    packet: Arc::new(pkt),
                })
            };
            let w0 = mk_pkt(0.1);
            let w1 = mk_pkt(0.4);
            let w2 = mk_pkt(0.7);
            let expected_bytes = n + n.div_ceil(DDP_INT8_BLOCK_SIZE) * std::mem::size_of::<f32>();
            assert_eq!(w0.wire_bytes(), expected_bytes);
            assert!(
                w0.wire_bytes() < (n * 2) * 52 / 100,
                "GPU blockwise INT8 wire bytes ({}) must be ~half of BF16 ({})",
                w0.wire_bytes(),
                n * 2
            );

            let bus3 = AllReduceBus::new(3);
            let (r0, r1, r2) = thread::scope(|s| {
                let b0 = Arc::clone(&bus3);
                let b1 = Arc::clone(&bus3);
                let b2 = Arc::clone(&bus3);
                let h0 = s.spawn(move || b0.all_reduce_param(0, 0, Some(w0)));
                let h1 = s.spawn(move || b1.all_reduce_param(1, 0, Some(w1)));
                let h2 = s.spawn(move || b2.all_reduce_param(2, 0, Some(w2)));
                (
                    h0.join().unwrap().unwrap().unwrap(),
                    h1.join().unwrap().unwrap().unwrap(),
                    h2.join().unwrap().unwrap().unwrap(),
                )
            });
            let (GradWire::GpuInt8(g0), GradWire::GpuInt8(g1), GradWire::GpuInt8(g2)) =
                (r0, r1, r2)
            else {
                panic!("expected GpuInt8 wire outputs for world_size=3");
            };
            assert_eq!(*g0.packet, *g1.packet);
            assert_eq!(*g0.packet, *g2.packet);
            let deq = dequantize_grad_blockwise_int8_gpu(&g0.packet, &base_device)
                .into_data()
                .try_to_vec::<f32>()
                .unwrap();
            let expected_0 = (-65.0 * 0.01) + 0.4;
            assert!(
                (deq[0] - expected_0).abs() < 1.5e-2,
                "world_size=3 GPU blockwise INT8 mean[0] got {}, expected ~{expected_0}",
                deq[0]
            );
        }

        // (d) End-to-end 2-rank DdpEngine with `int8_sync: true`:
        //     streaming vs `--ddp-overlap` must produce bit-identical weights and finite decreasing loss.
        {
            let model_cfg = SpikingRwkvConfig::new(64, 96, 1)
                .with_ffn_mult(2)
                .with_lif(LifConfig::default().with_max_spike_level(2))
                .with_bitlinear_all(true)
                .with_dynamic_decay(true)
                .with_decay_lora_rank(16)
                .with_anchored_decay(true);

            let seed = 2041u64;
            let lr = 3e-3f64;
            base_device.seed(seed);
            let init_dev = base_device.clone().autodiff();
            init_dev.seed(seed);
            let init_model = model_cfg.init(&init_dev);
            let mut init_store = SafetensorsStore::from_bytes(None);
            init_model
                .valid()
                .save_into(&mut init_store)
                .expect("serialize init weights");
            let init_bytes = Arc::new(init_store.get_bytes().expect("read init bytes"));

            let mut data_rng = StdRng::seed_from_u64(seed + 11);
            let mut step_batches = Vec::with_capacity(3);
            for _ in 0..3 {
                let mut mk = || {
                    let mut inputs = Vec::with_capacity(16);
                    let mut targets = Vec::with_capacity(16);
                    for _ in 0..16 {
                        inputs.push(data_rng.random_range(0..model_cfg.vocab_size as i64));
                        targets.push(data_rng.random_range(0..model_cfg.vocab_size as i64));
                    }
                    MicroBatch::Lm {
                        batch_size: 2,
                        seq_len: 8,
                        inputs,
                        targets,
                    }
                };
                step_batches.push((mk(), mk()));
            }

            let stream_opts = DdpFastOptions {
                int8_sync: true,
                ..DdpFastOptions::default()
            };
            let mut stream_eng = DdpEngine::spawn_with_options(
                &[0, 1],
                vec![
                    (base_device.clone(), backend_name),
                    (base_device.clone(), backend_name),
                ],
                model_cfg.clone(),
                DdpInitWeights::SafetensorsBytes(Arc::clone(&init_bytes)),
                seed,
                0.01,
                1.0,
                true,
                stream_opts,
                None,
                None,
                None,
            )
            .expect("spawn streaming INT8+EF DdpEngine");
            assert!(stream_eng.init_info().ddp_int8_sync);
            assert!(!stream_eng.init_info().ddp_bf16_sync);

            for (b0, b1) in &step_batches {
                let stats = stream_eng
                    .step(vec![vec![b0.clone()], vec![b1.clone()]], lr, None)
                    .expect("streaming INT8+EF DDP step");
                assert!(stats.train_loss.is_finite());
            }
            let sr0 = stream_eng.extract_rank_params(0).unwrap();
            let sr1 = stream_eng.extract_rank_params(1).unwrap();
            stream_eng.shutdown().unwrap();
            assert_eq!(max_param_diff(&sr0, &sr1), 0.0);

            let overlap_opts = DdpFastOptions {
                ddp_overlap: true,
                overlap_bucket_bytes: 2048,
                int8_sync: true,
                ..DdpFastOptions::default()
            };
            let mut overlap_eng = DdpEngine::spawn_with_options(
                &[0, 1],
                vec![
                    (base_device.clone(), backend_name),
                    (base_device, backend_name),
                ],
                model_cfg,
                DdpInitWeights::SafetensorsBytes(init_bytes),
                seed,
                0.01,
                1.0,
                true,
                overlap_opts,
                None,
                None,
                None,
            )
            .expect("spawn overlap INT8+EF DdpEngine");
            assert!(overlap_eng.init_info().ddp_int8_sync);
            assert!(overlap_eng.init_info().ddp_overlap);

            for (b0, b1) in step_batches {
                let stats = overlap_eng
                    .step(vec![vec![b0], vec![b1]], lr, None)
                    .expect("overlap INT8+EF DDP step");
                assert!(stats.train_loss.is_finite());
            }
            let or0 = overlap_eng.extract_rank_params(0).unwrap();
            let or1 = overlap_eng.extract_rank_params(1).unwrap();
            overlap_eng.shutdown().unwrap();

            assert_eq!(max_param_diff(&or0, &or1), 0.0);
            assert_eq!(
                max_param_diff(&or0, &sr0),
                0.0,
                "Bucketed --ddp-overlap + --ddp-int8-sync must be bit-identical to streaming --ddp-int8-sync"
            );
        }
    }

    #[test]
    fn ddp_sparse_spike_dw_option_propagates_and_matches_dense_dw() {
        assert!(
            !DdpFastOptions::default().sparse_spike_dw,
            "DdpFastOptions::default().sparse_spike_dw must default to false"
        );

        let model_cfg = SpikingRwkvConfig::new(64, 64, 2)
            .with_ffn_mult(2)
            .with_lif(LifConfig::default().with_max_spike_level(2))
            .with_bitlinear_all(true)
            .with_dynamic_decay(true)
            .with_decay_lora_rank(16)
            .with_tie_embeddings(true)
            .with_anchored_decay(true);

        let seed = 2051u64;
        let lr = 3e-3f64;
        let (base_device, backend_name) = select_inference_device_at(0);
        base_device.seed(seed);
        let init_dev = base_device.clone().autodiff();
        init_dev.seed(seed);
        let init_model = model_cfg.init(&init_dev);
        let mut init_store = SafetensorsStore::from_bytes(None);
        init_model
            .valid()
            .save_into(&mut init_store)
            .expect("serialize init weights");
        let init_bytes = Arc::new(init_store.get_bytes().expect("read init bytes"));

        let mut data_rng = StdRng::seed_from_u64(seed + 13);
        let mut step_batches = Vec::with_capacity(2);
        for _ in 0..2 {
            let mut mk = || {
                let mut inputs = Vec::with_capacity(16);
                let mut targets = Vec::with_capacity(16);
                for _ in 0..16 {
                    inputs.push(data_rng.random_range(0..model_cfg.vocab_size as i64));
                    targets.push(data_rng.random_range(0..model_cfg.vocab_size as i64));
                }
                MicroBatch::Lm {
                    batch_size: 2,
                    seq_len: 8,
                    inputs,
                    targets,
                }
            };
            step_batches.push((mk(), mk()));
        }

        let dense_opts = DdpFastOptions {
            train_fast: true,
            sparse_spike_dw: false,
            ce_chunk_tokens: 8,
            ..DdpFastOptions::default()
        };
        let mut dense_eng = DdpEngine::spawn_with_options(
            &[0, 1],
            vec![
                (base_device.clone(), backend_name),
                (base_device.clone(), backend_name),
            ],
            model_cfg.clone(),
            DdpInitWeights::SafetensorsBytes(Arc::clone(&init_bytes)),
            seed,
            0.01,
            1.0,
            false,
            dense_opts,
            None,
            None,
            None,
        )
        .expect("spawn dense-dW train_fast DdpEngine");
        assert!(!dense_eng.init_info().sparse_spike_dw);

        let sparse_opts = DdpFastOptions {
            train_fast: true,
            sparse_spike_dw: true,
            ce_chunk_tokens: 8,
            ..DdpFastOptions::default()
        };
        let mut sparse_eng = DdpEngine::spawn_with_options(
            &[0, 1],
            vec![
                (base_device.clone(), backend_name),
                (base_device.clone(), backend_name),
            ],
            model_cfg,
            DdpInitWeights::SafetensorsBytes(init_bytes),
            seed,
            0.01,
            1.0,
            false,
            sparse_opts,
            None,
            None,
            None,
        )
        .expect("spawn sparse-spike-dW train_fast DdpEngine");
        assert!(sparse_eng.init_info().sparse_spike_dw);

        for (b0, b1) in step_batches {
            let ds = dense_eng
                .step(vec![vec![b0.clone()], vec![b1.clone()]], lr, None)
                .expect("dense dW DDP step");
            let ss = sparse_eng
                .step(vec![vec![b0], vec![b1]], lr, None)
                .expect("sparse spike dW DDP step");
            assert!(ds.train_loss.is_finite() && ss.train_loss.is_finite());
            assert!(
                (ds.train_loss - ss.train_loss).abs() < 1e-4,
                "sparse_spike_dw loss mismatch: dense={} sparse={}",
                ds.train_loss,
                ss.train_loss
            );
        }

        let dr0 = dense_eng.extract_rank_params(0).unwrap();
        let sr0 = sparse_eng.extract_rank_params(0).unwrap();
        let sr1 = sparse_eng.extract_rank_params(1).unwrap();
        dense_eng.shutdown().unwrap();
        sparse_eng.shutdown().unwrap();

        assert_eq!(
            max_param_diff(&sr0, &sr1),
            0.0,
            "Rank 0 and Rank 1 must stay bit-identical under --sparse-spike-dw"
        );
        let diff_vs_dense = max_param_diff(&sr0, &dr0);
        assert!(
            diff_vs_dense < 1e-4,
            "sparse_spike_dw DDP params must match dense dW within 1e-4, got {diff_vs_dense:.3e}"
        );

        // Also verify CLI propagation through `run_train_ddp_on_devices` with `--train-fast --sparse-spike-dw`.
        let tmp = unique_ddp_temp_dir("sparse_spike_dw_cli");
        let corpus_path = tmp.join("corpus.txt");
        let ckpt_dir = tmp.join("ckpt");
        let corpus = "TerSpike v2 DDP --train-fast --sparse-spike-dw propagation test!\n".repeat(16);
        fs::write(&corpus_path, &corpus).expect("write corpus");

        let cli_args = CliArgs::parse_from([
            "snn-cli",
            "--data",
            corpus_path.to_str().unwrap(),
            "--ckpt-dir",
            ckpt_dir.to_str().unwrap(),
            "--devices",
            "0,1",
            "--train-fast",
            "--sparse-spike-dw",
            "--d-model",
            "32",
            "--n-layers",
            "1",
            "--ffn-mult",
            "2",
            "--batch-size",
            "2",
            "--grad-accum",
            "1",
            "--seq-len",
            "8",
            "--steps",
            "2",
            "--eval-every",
            "2",
            "--eval-batches",
            "1",
            "--save-every",
            "2",
            "--seed",
            "42",
        ]);
        assert!(cli_args.sparse_spike_dw);
        let sum = run_train_ddp_on_devices(
            &cli_args,
            &[0, 1],
            vec![(base_device.clone(), backend_name), (base_device, backend_name)],
        )
        .expect("run_train_ddp_on_devices with --train-fast --sparse-spike-dw");
        assert_eq!(sum.steps_completed, 2);
        assert!(sum.final_train_loss.is_finite());

        let _ = fs::remove_dir_all(&tmp);
    }
}
