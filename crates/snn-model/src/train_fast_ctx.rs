//! Fast training context (`StepWeightCache`, lightweight custom 1-node STE bridge,
//! device-resident metrics, and Chunked Fused `Linear + CrossEntropy` with Tied Embedding
//! gradient accumulation) for `--train-fast`.
//!
//! Owned exclusively by Worker 3 (`@train-fast-model`).

use std::borrow::Cow;
use std::collections::HashMap;
use std::sync::atomic::{AtomicBool, AtomicUsize, Ordering};

use burn::module::ParamId;
use burn::optim::GradientsParams;
use burn::prelude::*;
use burn::tensor::{FloatDType, IndexingUpdateOp};
pub use snn_kernels::train_fast::TernaryQuantOutput;
use snn_kernels::train_fast::{fused_ternary_weight_quant, int8_ternary_gemm_3d};

use crate::SpikingRwkv;
use crate::bit_linear::{BITLINEAR_GAMMA_EPS, INT8_ACT_EPS, INT8_ACT_QMAX};

/// Default token chunk size `C` for [`chunked_fused_ce_forward_backward`] (`1024` tokens).
pub const DEFAULT_CE_CHUNK_TOKENS: usize = 1024;

// ============================================================================
// Ternary Quantization & INT8×Ternary GEMM Adapter (snn_kernels::train_fast)
// ============================================================================

/// Type alias for a single cached ternary weight entry produced by
/// [`snn_kernels::train_fast::fused_ternary_weight_quant`].
pub type CachedTernaryEntry = TernaryQuantOutput;

#[inline]
fn quantize_ternary_weight_entry(weight_f32: Tensor<2>, eps: f32) -> TernaryQuantOutput {
    let w_inner = weight_f32.without_autodiff().cast(FloatDType::F32);
    fused_ternary_weight_quant(w_inner, eps)
}

#[inline]
fn execute_int8_ternary_gemm_3d(
    x_int_or_q: Tensor<3>,
    act_scale_f32: Option<Tensor<3>>,
    cached: &TernaryQuantOutput,
    out_bf16: bool,
) -> Tensor<3> {
    let x_inner = x_int_or_q.without_autodiff();
    let scale_inner = act_scale_f32.map(|s| s.without_autodiff());
    if out_bf16 {
        // Under BF16 mixed precision, both `x_int_or_q` (spikes in {0..D} or INT8 in [-127, 127])
        // and `w_q_bf16` (in {-1, 0, +1}) are losslessly representable in BF16 and execute at full
        // cuBLAS Tensor Core throughput while reusing StepWeightCache's 1x/step quantized weights.
        let x_bf16 = x_inner.cast(FloatDType::BF16);
        let w_bf16 = cached
            .w_q_bf16
            .clone()
            .without_autodiff()
            .unsqueeze_dim::<3>(0);
        let y_raw = x_bf16.matmul(w_bf16);
        let gamma_3d = cached
            .gamma_f32
            .clone()
            .without_autodiff()
            .cast(FloatDType::F32)
            .unsqueeze_dim::<2>(0)
            .unsqueeze_dim::<3>(0);
        let scale_bf16 = match scale_inner {
            Some(act_scale) => (act_scale.cast(FloatDType::F32) * gamma_3d).cast(FloatDType::BF16),
            None => gamma_3d.cast(FloatDType::BF16),
        };
        return y_raw * scale_bf16;
    }
    int8_ternary_gemm_3d(x_inner, scale_inner, cached, false)
}

// ============================================================================
// Pillar 1: StepWeightCache (1x/Step Ternary Weight Quantization)
// ============================================================================

/// Per-optimizer-step cache of detached quantized ternary weights (`W_q`, `W_q_bf16`, `gamma`,
/// `zero_ratio`) keyed by [`ParamId`] for every [`crate::BitLinear`] and [`crate::Int8BitLinear`]
/// layer in [`SpikingRwkv`].
///
/// Calling [`StepWeightCache::refresh`] once at the start of an optimizer step eliminates
/// redundant weight quantizations across all `grad_accum` microsteps AND across all
/// `--grad-checkpoint` block recomputations (reducing `2 * ga` quantizations/step down to `1`).
#[derive(Debug)]
pub struct StepWeightCache {
    entries: HashMap<ParamId, CachedTernaryEntry>,
    cached_w_zero: Option<Tensor<1>>,
    refresh_steps: usize,
    quantize_calls: AtomicUsize,
    sparse_spike_dw: AtomicBool,
}

/// Public context alias for `--train-fast` per-step weight cache & kernel toggles
/// (including `--sparse-spike-dw`).
pub type TrainFastContext = StepWeightCache;

impl Default for StepWeightCache {
    fn default() -> Self {
        Self::new()
    }
}

impl StepWeightCache {
    /// Creates an empty [`StepWeightCache`] / [`TrainFastContext`] with `sparse_spike_dw = false`.
    pub fn new() -> Self {
        Self {
            entries: HashMap::new(),
            cached_w_zero: None,
            refresh_steps: 0,
            quantize_calls: AtomicUsize::new(0),
            sparse_spike_dw: AtomicBool::new(false),
        }
    }

    /// Enables or disables routing spike-input [`crate::BitLinear`] weight gradients
    /// (`dW = S^T @ dY`) through `snn_kernels::train_fast::sparse_spike_dw` during `--train-fast`
    /// backward passes (default `false`). Preserved across [`Self::refresh`] and [`Self::invalidate`].
    #[inline]
    pub fn set_sparse_spike_dw(&self, enabled: bool) {
        self.sparse_spike_dw.store(enabled, Ordering::Relaxed);
    }

    /// Returns `true` when sparse spike `dW = S^T @ dY` routing is enabled for spike-input
    /// [`crate::BitLinear`] layers.
    #[inline]
    pub fn sparse_spike_dw_enabled(&self) -> bool {
        self.sparse_spike_dw.load(Ordering::Relaxed)
    }

    /// Builder-style helper to configure [`Self::set_sparse_spike_dw`].
    #[inline]
    pub fn with_sparse_spike_dw(self, enabled: bool) -> Self {
        self.set_sparse_spike_dw(enabled);
        self
    }

    /// Quantizes every `BitLinear` and `Int8BitLinear` parameter in `model` **once** (detaching
    /// FP32 master weights onto the non-autodiff inner backend), precomputes the element-weighted
    /// model-wide on-device `w_zero_tensor` (`[1]` FP32), and updates telemetry counters.
    pub fn refresh(&mut self, model: &SpikingRwkv) {
        self.entries.clear();
        self.cached_w_zero = None;

        let mut w_zero_weighted_sum: Option<Tensor<1>> = None;
        let mut total_ternary_weights: usize = 0;
        let mut layers_quantized: usize = 0;

        let bf16_only = model.config().mixed_precision_bf16
            && model
                .embed
                .weight
                .val()
                .without_autodiff()
                .device()
                .supports_dtype(FloatDType::BF16);

        let mut insert_param = |id: ParamId, w: Tensor<2>| {
            let mut entry = quantize_ternary_weight_entry(w, BITLINEAR_GAMMA_EPS);
            if bf16_only {
                // Under BF16 mixed precision, only `w_q_bf16` is consumed in forward & backward;
                // release the FP32 copy immediately to save ~1.87 GiB VRAM on 500M!
                let dev = entry.w_q_bf16.device();
                entry.w_q_f32 = Tensor::<2>::zeros([1, 1], &dev);
            }
            let num_w = entry.d_in * entry.d_out;
            if num_w > 0 {
                let weighted = entry.zero_ratio_f32.clone().mul_scalar(num_w as f32);
                w_zero_weighted_sum = Some(match w_zero_weighted_sum.take() {
                    Some(acc) => acc + weighted,
                    None => weighted,
                });
                total_ternary_weights += num_w;
            }
            self.entries.insert(id, entry);
            layers_quantized += 1;
        };

        for block in &model.blocks {
            let tm = &block.time_mix;
            if let Some(r_bit) = &tm.r_proj_bit {
                insert_param(r_bit.weight.id, r_bit.weight.val());
            }
            if let Some(k_bit) = &tm.k_proj_bit {
                insert_param(k_bit.weight.id, k_bit.weight.val());
            }
            if let Some(v_bit) = &tm.v_proj_bit {
                insert_param(v_bit.weight.id, v_bit.weight.val());
            }
            if let Some(o_bit) = &tm.o_proj.bit {
                insert_param(o_bit.weight.id, o_bit.weight.val());
            }
            if let Some(o_int8) = &tm.o_proj.int8_bit {
                insert_param(o_int8.weight.id, o_int8.weight.val());
            }
            let cm = &block.channel_mix;
            if let Some(k_bit) = &cm.k_proj_bit {
                insert_param(k_bit.weight.id, k_bit.weight.val());
            }
            if let Some(r_bit) = &cm.r_proj_bit {
                insert_param(r_bit.weight.id, r_bit.weight.val());
            }
            if let Some(v_bit) = &cm.v_proj.bit {
                insert_param(v_bit.weight.id, v_bit.weight.val());
            }
            if let Some(v_int8) = &cm.v_proj.int8_bit {
                insert_param(v_int8.weight.id, v_int8.weight.val());
            }
        }

        if total_ternary_weights > 0 {
            self.cached_w_zero =
                w_zero_weighted_sum.map(|sum| sum.div_scalar(total_ternary_weights as f32));
        }

        self.refresh_steps += 1;
        self.quantize_calls
            .fetch_add(layers_quantized, Ordering::Relaxed);
    }

    /// Clears all cached ternary weights and `w_zero` tensor (call after an optimizer step if
    /// not immediately calling [`Self::refresh`]).
    pub fn invalidate(&mut self) {
        self.entries.clear();
        self.cached_w_zero = None;
    }

    /// Number of times [`Self::refresh`] has been executed on this cache.
    #[inline]
    pub fn refresh_steps(&self) -> usize {
        self.refresh_steps
    }

    /// Total number of individual layer weight quantizations executed across all [`Self::refresh`]
    /// calls (plus any uncached fallback quantizations).
    #[inline]
    pub fn quantize_call_count(&self) -> usize {
        self.quantize_calls.load(Ordering::Relaxed)
    }

    /// Returns the precomputed model-wide element-weighted `w_zero` `[1]` FP32 tensor on-device
    /// (zero host synchronization), or `None` if the cache is empty or the model has no ternary layers.
    #[inline]
    pub fn cached_w_zero_tensor(&self) -> Option<Tensor<1>> {
        self.cached_w_zero.clone()
    }

    /// Number of cached ternary projection entries currently stored.
    #[inline]
    pub fn len(&self) -> usize {
        self.entries.len()
    }

    /// Returns `true` if no quantized entries are currently cached.
    #[inline]
    pub fn is_empty(&self) -> bool {
        self.entries.is_empty()
    }

    /// Looks up a cached ternary weight entry by [`ParamId`] without quantizing.
    #[inline]
    pub fn get(&self, id: ParamId) -> Option<&CachedTernaryEntry> {
        self.entries.get(&id)
    }

    /// Looks up `id` in `self`, returning the cached entry with **zero** quantizations on hit,
    /// or quantizing on-the-fly (and incrementing `quantize_call_count` atomically) on miss.
    pub(crate) fn resolve_or_quantize(
        &self,
        id: ParamId,
        weight_val: &Tensor<2>,
    ) -> Cow<'_, CachedTernaryEntry> {
        if let Some(entry) = self.entries.get(&id) {
            Cow::Borrowed(entry)
        } else {
            self.quantize_calls.fetch_add(1, Ordering::Relaxed);
            Cow::Owned(quantize_ternary_weight_entry(
                weight_val.clone(),
                BITLINEAR_GAMMA_EPS,
            ))
        }
    }
}

// ============================================================================
// Device-Resident Metrics Accumulator (Zero Per-Microstep Host Sync)
// ============================================================================

/// On-device accumulator for `[1]` FP32 `fire_rate` and `w_zero` (plus optional `loss`) tensors
/// across `grad_accum` microsteps and non-logged training steps.
///
/// Avoids calling `.into_data()` / `.into_scalar()` on every microstep; performs a single compact
/// D2H transfer only when [`Self::flush_averages`] (or [`Self::flush_averages_with_loss`]) is
/// invoked on a logging/evaluation step.
#[derive(Debug, Default)]
pub struct DeviceMetricsAccumulator {
    loss_sum: Option<Tensor<1>>,
    fire_sum: Option<Tensor<1>>,
    w_zero_sum: Option<Tensor<1>>,
    count: usize,
    loss_count: usize,
}

impl DeviceMetricsAccumulator {
    /// Creates an empty [`DeviceMetricsAccumulator`].
    pub fn new() -> Self {
        Self::default()
    }

    /// Accumulates on-device `[1]` FP32 `fire_rate` and `w_zero` tensors with **zero** host sync.
    pub fn record(&mut self, fire_rate: Tensor<1>, w_zero: Tensor<1>) {
        let fr = fire_rate
            .without_autodiff()
            .cast(FloatDType::F32)
            .reshape([1]);
        let wz = w_zero
            .without_autodiff()
            .cast(FloatDType::F32)
            .reshape([1]);
        self.fire_sum = Some(match self.fire_sum.take() {
            Some(acc) => acc + fr,
            None => fr,
        });
        self.w_zero_sum = Some(match self.w_zero_sum.take() {
            Some(acc) => acc + wz,
            None => wz,
        });
        self.count += 1;
    }

    /// Accumulates on-device `[1]` FP32 `loss`, `fire_rate`, and `w_zero` tensors with **zero** host sync.
    pub fn record_with_loss(&mut self, loss: Tensor<1>, fire_rate: Tensor<1>, w_zero: Tensor<1>) {
        let l = loss.without_autodiff().cast(FloatDType::F32).reshape([1]);
        self.loss_sum = Some(match self.loss_sum.take() {
            Some(acc) => acc + l,
            None => l,
        });
        self.loss_count += 1;
        self.record(fire_rate, w_zero);
    }

    /// Returns the number of microsteps/steps accumulated since creation or the last flush.
    #[inline]
    pub fn count(&self) -> usize {
        self.count
    }

    /// Returns `true` when no samples are currently accumulated.
    #[inline]
    pub fn is_empty(&self) -> bool {
        self.count == 0
    }

    /// Clears all accumulated tensors without syncing to host.
    pub fn reset(&mut self) {
        self.loss_sum = None;
        self.fire_sum = None;
        self.w_zero_sum = None;
        self.count = 0;
        self.loss_count = 0;
    }

    /// Synchronizes once to the host and returns `(avg_fire_rate, avg_w_zero)`, resetting the
    /// accumulator for the next logging window. Returns `(0.0, 0.0)` if empty.
    pub fn flush_averages(&mut self) -> (f32, f32) {
        if self.count == 0 {
            self.reset();
            return (0.0, 0.0);
        }
        let denom = self.count as f32;
        let fire = self.fire_sum.take().expect("fire_sum present when count > 0");
        let w_zero = self
            .w_zero_sum
            .take()
            .expect("w_zero_sum present when count > 0");
        self.loss_sum = None;
        self.count = 0;
        self.loss_count = 0;

        let packed = Tensor::cat(vec![fire, w_zero], 0);
        let vals = packed
            .into_data()
            .try_to_vec::<f32>()
            .expect("DeviceMetricsAccumulator [2] F32 tensor must convert to Vec<f32>");
        (vals[0] / denom, vals[1] / denom)
    }

    /// Synchronizes `(avg_loss, avg_fire_rate, avg_w_zero)` in a **single** 3-float D2H transfer
    /// and resets the accumulator.
    pub fn flush_averages_with_loss(&mut self) -> (f32, f32, f32) {
        if self.count == 0 {
            self.reset();
            return (0.0, 0.0, 0.0);
        }
        let denom = self.count as f32;
        let loss_denom = (self.loss_count.max(1)) as f32;
        let fire = self.fire_sum.take().expect("fire_sum present when count > 0");
        let w_zero = self
            .w_zero_sum
            .take()
            .expect("w_zero_sum present when count > 0");
        let loss_opt = self.loss_sum.take();
        self.count = 0;
        self.loss_count = 0;

        if let Some(loss) = loss_opt {
            let packed = Tensor::cat(vec![loss, fire, w_zero], 0);
            let vals = packed
                .into_data()
                .try_to_vec::<f32>()
                .expect("DeviceMetricsAccumulator [3] F32 tensor must convert to Vec<f32>");
            (vals[0] / loss_denom, vals[1] / denom, vals[2] / denom)
        } else {
            let packed = Tensor::cat(vec![fire, w_zero], 0);
            let vals = packed
                .into_data()
                .try_to_vec::<f32>()
                .expect("DeviceMetricsAccumulator [2] F32 tensor must convert to Vec<f32>");
            (0.0, vals[0] / denom, vals[1] / denom)
        }
    }
}

// ============================================================================
// Pillar 2: Lightweight Custom 1-Node STE Autodiff Bridge
// ============================================================================

mod ste_bridge {
    use super::*;
    use burn::backend::autodiff::{
        Autodiff,
        checkpoint::{base::Checkpointer, strategy::CheckpointStrategy},
        grads::Gradients,
        ops::{Backward, Ops, OpsKind},
    };
    use burn::backend::{
        AutodiffBackend, Backend, BackendTensor, Dispatch, DispatchAutodiffContext, DispatchTensor,
        DispatchTensorKind, ExtensionType, FloatDType, TensorMetadata, backend_extension,
        tensor::FloatTensor,
    };
    use burn::tensor::{DType, Shape};

    #[cfg(any(feature = "cuda", feature = "vulkan", feature = "metal"))]
    use burn::backend::Cube;
    #[cfg(feature = "cpu")]
    use burn::backend::Flex;

    #[derive(ExtensionType)]
    pub(crate) enum OptionalDxScale<B: Backend> {
        Some(FloatTensor<B>),
        None,
    }

    #[backend_extension(
        Flex: cfg(feature = "cpu"),
        Cube: cfg(any(feature = "cuda", feature = "vulkan", feature = "metal")),
        Autodiff
    )]
    pub(crate) trait CachedTernarySteBackend: Backend {
        /// Attaches a single lightweight STE `Backward` node connecting `[x, weight]` to the
        /// pre-computed forward output `y_fwd` without building any weight- or activation-quantization
        /// autodiff subgraph.
        #[allow(clippy::too_many_arguments)]
        fn attach_ternary_ste(
            x: FloatTensor<Self>,
            weight: FloatTensor<Self>,
            y_fwd: FloatTensor<Self>,
            x_for_dw: FloatTensor<Self>,
            w_q: FloatTensor<Self>,
            gamma_f32: FloatTensor<Self>,
            #[extension_type] dx_row_scale_f32: OptionalDxScale<Self>,
            use_bf16: bool,
            use_sparse_spike_dw: bool,
        ) -> FloatTensor<Self>;

        /// Computes sparse spike weight gradient `dW = S^T @ dY` (`[d_in, d_out]` FP32) via
        /// [`snn_kernels::train_fast::sparse_spike_dw`] directly on the concrete inner backend.
        fn sparse_spike_dw_backend(
            spikes_2d: FloatTensor<Self>,
            grad_y_2d: FloatTensor<Self>,
        ) -> FloatTensor<Self>;
    }

    #[cfg(feature = "cpu")]
    impl CachedTernarySteBackend for Flex {
        fn attach_ternary_ste(
            _x: FloatTensor<Self>,
            _weight: FloatTensor<Self>,
            y_fwd: FloatTensor<Self>,
            _x_for_dw: FloatTensor<Self>,
            _w_q: FloatTensor<Self>,
            _gamma_f32: FloatTensor<Self>,
            _dx_row_scale_f32: OptionalDxScale<Self>,
            _use_bf16: bool,
            _use_sparse_spike_dw: bool,
        ) -> FloatTensor<Self> {
            y_fwd
        }

        fn sparse_spike_dw_backend(
            spikes_2d: FloatTensor<Self>,
            grad_y_2d: FloatTensor<Self>,
        ) -> FloatTensor<Self> {
            let spikes_t = Tensor::<2>::from_dispatch(DispatchTensor {
                kind: DispatchTensorKind::Flex(BackendTensor::Float(spikes_2d)),
                autodiff: DispatchAutodiffContext::Disabled,
            });
            let grad_y_t = Tensor::<2>::from_dispatch(DispatchTensor {
                kind: DispatchTensorKind::Flex(BackendTensor::Float(grad_y_2d)),
                autodiff: DispatchAutodiffContext::Disabled,
            });
            let dw_t = snn_kernels::train_fast::sparse_spike_dw(spikes_t, grad_y_t);
            match dw_t.without_autodiff().into_dispatch().kind {
                DispatchTensorKind::Flex(bt) => bt.float(),
                other => unreachable!("expected Flex tensor from sparse_spike_dw, got {:?}", other),
            }
        }
    }

    #[cfg(any(feature = "cuda", feature = "vulkan", feature = "metal"))]
    impl CachedTernarySteBackend for Cube {
        fn attach_ternary_ste(
            _x: FloatTensor<Self>,
            _weight: FloatTensor<Self>,
            y_fwd: FloatTensor<Self>,
            _x_for_dw: FloatTensor<Self>,
            _w_q: FloatTensor<Self>,
            _gamma_f32: FloatTensor<Self>,
            _dx_row_scale_f32: OptionalDxScale<Self>,
            _use_bf16: bool,
            _use_sparse_spike_dw: bool,
        ) -> FloatTensor<Self> {
            y_fwd
        }

        fn sparse_spike_dw_backend(
            spikes_2d: FloatTensor<Self>,
            grad_y_2d: FloatTensor<Self>,
        ) -> FloatTensor<Self> {
            let spikes_t = Tensor::<2>::from_dispatch(DispatchTensor {
                kind: DispatchTensorKind::Cube(BackendTensor::Float(spikes_2d)),
                autodiff: DispatchAutodiffContext::Disabled,
            });
            let grad_y_t = Tensor::<2>::from_dispatch(DispatchTensor {
                kind: DispatchTensorKind::Cube(BackendTensor::Float(grad_y_2d)),
                autodiff: DispatchAutodiffContext::Disabled,
            });
            let dw_t = snn_kernels::train_fast::sparse_spike_dw(spikes_t, grad_y_t);
            match dw_t.without_autodiff().into_dispatch().kind {
                DispatchTensorKind::Cube(bt) => bt.float(),
                other => unreachable!("expected Cube tensor from sparse_spike_dw, got {:?}", other),
            }
        }
    }

    #[inline]
    fn match_dtype<B: Backend>(tensor: FloatTensor<B>, target: FloatDType) -> FloatTensor<B> {
        if tensor.dtype() == DType::from(target) {
            tensor
        } else {
            B::float_cast(tensor, target)
        }
    }

    struct CachedTernarySteState<B: Backend> {
        x_for_dw: FloatTensor<B>,
        w_q: FloatTensor<B>,
        gamma_f32: FloatTensor<B>,
        dx_row_scale_f32: Option<FloatTensor<B>>,
        x_dtype: FloatDType,
        w_dtype: FloatDType,
        use_bf16: bool,
        use_sparse_spike_dw: bool,
    }

    impl<B: Backend> Clone for CachedTernarySteState<B> {
        fn clone(&self) -> Self {
            Self {
                x_for_dw: self.x_for_dw.clone(),
                w_q: self.w_q.clone(),
                gamma_f32: self.gamma_f32.clone(),
                dx_row_scale_f32: self.dx_row_scale_f32.clone(),
                x_dtype: self.x_dtype,
                w_dtype: self.w_dtype,
                use_bf16: self.use_bf16,
                use_sparse_spike_dw: self.use_sparse_spike_dw,
            }
        }
    }

    impl<B: Backend> std::fmt::Debug for CachedTernarySteState<B> {
        fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
            f.debug_struct("CachedTernarySteState")
                .field("has_dx_row_scale", &self.dx_row_scale_f32.is_some())
                .field("x_dtype", &self.x_dtype)
                .field("w_dtype", &self.w_dtype)
                .field("use_bf16", &self.use_bf16)
                .field("use_sparse_spike_dw", &self.use_sparse_spike_dw)
                .finish()
        }
    }

    #[derive(Debug)]
    struct CachedTernarySteBackward;

    impl<B: Backend + CachedTernarySteBackend> Backward<B, 2> for CachedTernarySteBackward {
        type State = CachedTernarySteState<B>;

        fn backward(
            self,
            ops: Ops<Self::State, 2>,
            grads: &mut Gradients,
            _checkpointer: &mut Checkpointer,
        ) {
            let [node_x, node_w] = ops.parents;
            if node_x.is_none() && node_w.is_none() {
                return;
            }
            let grad_y = grads.consume::<B>(&ops.node);
            let state = ops.state;

            let [batch, seq_len, d_out] = grad_y.shape().dims();
            let [d_in, d_out_w] = state.w_q.shape().dims();
            debug_assert_eq!(d_out, d_out_w);
            let m = batch * seq_len;

            let compute_dt = if state.use_bf16 {
                FloatDType::BF16
            } else {
                FloatDType::F32
            };

            let grad_y_2d = B::float_reshape(grad_y, Shape::new([m, d_out]));

            // 1. Input STE gradient:
            //    - Standard input `x`        : dL/dx = (dL/dy @ W_q^T) * gamma
            //    - Pre-quantized `x_q_ste`   : dL/d(x_q_ste) = (dL/dy @ W_q^T) * (act_scale * gamma)
            if let Some(nx) = node_x {
                let grad_y_dx = match_dtype::<B>(grad_y_2d.clone(), compute_dt);
                let w_q_comp = match_dtype::<B>(state.w_q, compute_dt);
                let w_q_t = B::float_swap_dims(w_q_comp, 0, 1); // [d_out, d_in]
                let dx_unscaled = B::float_matmul(grad_y_dx, w_q_t); // [m, d_in]
                let dx_f32 = match_dtype::<B>(dx_unscaled, FloatDType::F32);
                let gamma_2d = B::float_reshape(
                    match_dtype::<B>(state.gamma_f32, FloatDType::F32),
                    Shape::new([1, 1]),
                );
                let scale_2d = match state.dx_row_scale_f32 {
                    Some(row_scale) => {
                        let rs_2d = B::float_reshape(
                            match_dtype::<B>(row_scale, FloatDType::F32),
                            Shape::new([m, 1]),
                        );
                        let gamma_col = B::float_expand(gamma_2d, Shape::new([m, 1]));
                        B::float_mul(rs_2d, gamma_col)
                    }
                    None => gamma_2d,
                };
                let scale_full = B::float_expand(scale_2d, Shape::new([m, d_in]));
                let dx_scaled_2d = B::float_mul(dx_f32, scale_full);
                let dx_3d = B::float_reshape(dx_scaled_2d, Shape::new([batch, seq_len, d_in]));
                grads.register::<B>(nx.id, match_dtype::<B>(dx_3d, state.x_dtype));
            }

            // 2. Latent master weight STE gradient:
            //    - Spike BitLinear (sparse_spike_dw): dL/dW = sparse_spike_dw(S, dL/dy)
            //    - Spike BitLinear (dense)          : dL/dW = x^T @ dL/dy
            //    - Int8BitLinear                    : dL/dW = (x_q * act_scale)^T @ dL/dy
            if let Some(nw) = node_w {
                let dw_out = if state.use_sparse_spike_dw {
                    let spikes_f32_3d = match_dtype::<B>(state.x_for_dw, FloatDType::F32);
                    let spikes_2d = B::float_reshape(spikes_f32_3d, Shape::new([m, d_in]));
                    let grad_y_f32_2d = match_dtype::<B>(grad_y_2d, FloatDType::F32);
                    let dw_f32 = B::sparse_spike_dw_backend(spikes_2d, grad_y_f32_2d);
                    match_dtype::<B>(dw_f32, state.w_dtype) // strictly FP32 master weight grad
                } else {
                    let grad_y_comp = match_dtype::<B>(grad_y_2d, compute_dt);
                    let x_comp_3d = match_dtype::<B>(state.x_for_dw, compute_dt);
                    let x_comp_2d = B::float_reshape(x_comp_3d, Shape::new([m, d_in]));
                    let x_t = B::float_swap_dims(x_comp_2d, 0, 1); // [d_in, m]
                    let dw_comp = B::float_matmul(x_t, grad_y_comp); // [d_in, d_out]
                    match_dtype::<B>(dw_comp, state.w_dtype) // strictly FP32 master weight grad
                };
                grads.register::<B>(nw.id, dw_out);
            }
        }
    }

    impl<B: Backend + CachedTernarySteBackend, C: CheckpointStrategy> CachedTernarySteBackend
        for Autodiff<B, C>
    {
        fn attach_ternary_ste(
            x: FloatTensor<Self>,
            weight: FloatTensor<Self>,
            y_fwd: FloatTensor<Self>,
            x_for_dw: FloatTensor<Self>,
            w_q: FloatTensor<Self>,
            gamma_f32: FloatTensor<Self>,
            dx_row_scale_f32: OptionalDxScale<Self>,
            use_bf16: bool,
            use_sparse_spike_dw: bool,
        ) -> FloatTensor<Self> {
            let x_dtype: FloatDType = x.dtype().into();
            let w_dtype: FloatDType = weight.dtype().into();
            let y_prim = y_fwd.into_primitive();
            let x_dw_prim = x_for_dw.into_primitive();
            let w_q_prim = w_q.into_primitive();
            let gamma_prim = gamma_f32.into_primitive();
            let dx_scale_prim = match dx_row_scale_f32 {
                OptionalDxScale::Some(s) => Some(s.into_primitive()),
                OptionalDxScale::None => None,
            };

            match CachedTernarySteBackward
                .prepare::<C>([x.node(), weight.node()])
                .compute_bound()
                .stateful()
            {
                OpsKind::Tracked(prep) => prep.finish(
                    CachedTernarySteState {
                        x_for_dw: x_dw_prim,
                        w_q: w_q_prim,
                        gamma_f32: gamma_prim,
                        dx_row_scale_f32: dx_scale_prim,
                        x_dtype,
                        w_dtype,
                        use_bf16,
                        use_sparse_spike_dw,
                    },
                    y_prim,
                ),
                OpsKind::UnTracked(prep) => prep.finish(y_prim),
            }
        }

        fn sparse_spike_dw_backend(
            spikes_2d: FloatTensor<Self>,
            grad_y_2d: FloatTensor<Self>,
        ) -> FloatTensor<Self> {
            Self::from_inner(B::sparse_spike_dw_backend(
                spikes_2d.into_primitive(),
                grad_y_2d.into_primitive(),
            ))
        }
    }

    fn lift_inner_to_ad<const D: usize>(
        inner: Tensor<D>,
        strategy: Option<burn::tensor::GradientCheckpointingStrategy>,
    ) -> Tensor<D> {
        let t = inner.without_autodiff().autodiff();
        match strategy {
            Some(s) => t.with_gradient_checkpointing_strategy(s),
            None => t,
        }
    }

    #[allow(clippy::too_many_arguments)]
    pub(crate) fn attach_ste_if_autodiff(
        x: Tensor<3>,
        weight: Tensor<2>,
        y_inner: Tensor<3>,
        x_for_dw_inner: Tensor<3>,
        dx_row_scale_inner: Option<Tensor<3>>,
        cached: &CachedTernaryEntry,
        use_bf16: bool,
        use_sparse_spike_dw: bool,
    ) -> Tensor<3> {
        if !x.is_autodiff() && !weight.is_autodiff() {
            return y_inner;
        }
        let strategy = if x.is_autodiff() {
            x.gradient_checkpointing_strategy()
        } else {
            weight.gradient_checkpointing_strategy()
        };
        let bf16_active = use_bf16 && y_inner.device().supports_dtype(FloatDType::BF16);

        let x_ad = if x.is_autodiff() {
            x
        } else {
            lift_inner_to_ad(x, strategy)
        };
        let w_ad = if weight.is_autodiff() {
            weight
        } else {
            lift_inner_to_ad(weight, strategy)
        };
        let y_ad = lift_inner_to_ad(y_inner, strategy);
        let x_dw_ad = lift_inner_to_ad(x_for_dw_inner, strategy);
        let w_q_inner = if bf16_active {
            cached.w_q_bf16.clone().without_autodiff()
        } else {
            cached.w_q_f32.clone().without_autodiff()
        };
        let w_q_ad = lift_inner_to_ad(w_q_inner, strategy);
        let gamma_ad = lift_inner_to_ad(cached.gamma_f32.clone().without_autodiff(), strategy);
        let dx_scale_ext = match dx_row_scale_inner {
            Some(s) => OptionalDxScale::Some(lift_inner_to_ad(s, strategy).into_dispatch()),
            None => OptionalDxScale::None,
        };

        let out = <Dispatch as CachedTernarySteBackend>::attach_ternary_ste(
            x_ad.into_dispatch(),
            w_ad.into_dispatch(),
            y_ad.into_dispatch(),
            x_dw_ad.into_dispatch(),
            w_q_ad.into_dispatch(),
            gamma_ad.into_dispatch(),
            dx_scale_ext,
            bf16_active,
            use_sparse_spike_dw,
        );
        Tensor::<3>::from_dispatch(out)
    }
}

/// Executes [`crate::BitLinear`] sequence forward (`[B, T, d_in] -> ([B, T, d_out], w_zero_tensor)`)
/// using a cached [`CachedTernaryEntry`] from [`StepWeightCache`] with 0 weight re-quantizations
/// and a single 1-node custom STE backward pass.
///
/// When `use_sparse_spike_dw == true`, routes `dW = S^T @ dY` through
/// [`snn_kernels::train_fast::sparse_spike_dw`] while keeping `dX` and FP32 `gamma` exact.
pub(crate) fn cached_spike_bitlinear_forward_3d(
    x: Tensor<3>,
    weight: Tensor<2>,
    cached: &CachedTernaryEntry,
    use_bf16: bool,
    use_sparse_spike_dw: bool,
) -> (Tensor<3>, Tensor<1>) {
    let x_inner = x.clone().without_autodiff();
    let bf16_active = use_bf16 && x_inner.device().supports_dtype(FloatDType::BF16);
    let y_inner = execute_int8_ternary_gemm_3d(x_inner.clone(), None, cached, bf16_active);
    let zero_tensor = cached.zero_ratio_f32.clone();

    if !x.is_autodiff() && !weight.is_autodiff() {
        return (y_inner, zero_tensor);
    }

    let x_for_dw = if use_sparse_spike_dw || !bf16_active {
        x_inner.cast(FloatDType::F32)
    } else {
        x_inner.cast(FloatDType::BF16)
    };
    let out = ste_bridge::attach_ste_if_autodiff(
        x,
        weight,
        y_inner,
        x_for_dw,
        None,
        cached,
        bf16_active,
        use_sparse_spike_dw,
    );
    (out, zero_tensor)
}

/// Executes [`crate::Int8BitLinear`] sequence forward (`[B, T, d_in] -> ([B, T, d_out], w_zero_tensor)`)
/// using detached per-token INT8 AbsMax quantization + `int8_ternary_gemm_3d` + cached
/// [`CachedTernaryEntry`] with 0 weight re-quantizations and a single 1-node custom STE backward pass.
pub(crate) fn cached_int8_bitlinear_forward_3d(
    x: Tensor<3>,
    weight: Tensor<2>,
    cached: &CachedTernaryEntry,
    use_bf16: bool,
) -> (Tensor<3>, Tensor<1>) {
    let x_inner_f32 = x.clone().without_autodiff().cast(FloatDType::F32);
    let bf16_active = use_bf16 && x_inner_f32.device().supports_dtype(FloatDType::BF16);

    // Detached FP32 per-token AbsMax INT8 quantization (zero autodiff nodes!)
    let alpha = x_inner_f32.clone().abs().max_dim(2).clamp_min(INT8_ACT_EPS);
    let act_scale = alpha.clone().div_scalar(INT8_ACT_QMAX);
    let x_q = (x_inner_f32.mul_scalar(INT8_ACT_QMAX) / alpha)
        .round()
        .clamp(-127.0, 127.0);

    let y_inner =
        execute_int8_ternary_gemm_3d(x_q.clone(), Some(act_scale.clone()), cached, bf16_active);
    let zero_tensor = cached.zero_ratio_f32.clone();

    if !x.is_autodiff() && !weight.is_autodiff() {
        return (y_inner, zero_tensor);
    }

    let x_deq = x_q * act_scale;
    let x_for_dw = if bf16_active {
        x_deq.cast(FloatDType::BF16)
    } else {
        x_deq
    };
    let out = ste_bridge::attach_ste_if_autodiff(
        x,
        weight,
        y_inner,
        x_for_dw,
        None,
        cached,
        bf16_active,
        false,
    );
    (out, zero_tensor)
}

/// Executes [`crate::Int8BitLinear`] sequence forward from `(x_q_ste, act_scale_f32)` produced
/// directly by [`snn_kernels::train_fast::fused_ln_tokenshift_ste`] (zero re-quantization!).
pub(crate) fn cached_int8_bitlinear_forward_3d_prequantized(
    x_q_ste: Tensor<3>,
    act_scale_f32: Tensor<3>,
    weight: Tensor<2>,
    cached: &CachedTernaryEntry,
    use_bf16: bool,
) -> (Tensor<3>, Tensor<1>) {
    let x_q_inner = x_q_ste.clone().without_autodiff().cast(FloatDType::F32);
    let act_scale_inner = act_scale_f32.without_autodiff().cast(FloatDType::F32);
    let bf16_active = use_bf16 && x_q_inner.device().supports_dtype(FloatDType::BF16);

    let y_inner = execute_int8_ternary_gemm_3d(
        x_q_inner.clone(),
        Some(act_scale_inner.clone()),
        cached,
        bf16_active,
    );
    let zero_tensor = cached.zero_ratio_f32.clone();

    if !x_q_ste.is_autodiff() && !weight.is_autodiff() {
        return (y_inner, zero_tensor);
    }

    let x_deq = x_q_inner * act_scale_inner.clone();
    let x_for_dw = if bf16_active {
        x_deq.cast(FloatDType::BF16)
    } else {
        x_deq
    };
    let out = ste_bridge::attach_ste_if_autodiff(
        x_q_ste,
        weight,
        y_inner,
        x_for_dw,
        Some(act_scale_inner),
        cached,
        bf16_active,
        false,
    );
    (out, zero_tensor)
}

// ============================================================================
// Pillar 4: Chunked Fused Linear + CrossEntropy (Bounded Peak Logit VRAM)
// ============================================================================

/// Output of [`chunked_fused_ce_forward_backward`].
#[derive(Clone, Debug)]
pub struct ChunkedCeOutput {
    /// Unscaled scalar mean cross-entropy loss `[1]` in **FP32** (non-autodiff).
    pub loss_f32: Tensor<1>,
    /// Analytical gradient wrt `h_norm_f32` of shape `[B, T, d_model]` in **FP32**
    /// (scaled by `loss_scale`, non-autodiff).
    pub grad_h_norm_f32: Tensor<3>,
    /// Analytical gradient wrt `lm_weight_f32` of shape matching `lm_weight_f32` in **FP32**
    /// (scaled by `loss_scale`, non-autodiff).
    pub grad_lm_weight_f32: Tensor<2>,
    /// Count of valid (unmasked) tokens contributing to the loss.
    pub valid_tokens: usize,
}

/// Computes `Linear + CrossEntropy` forward loss and analytical gradients `(dL/dH_norm, dL/dW_lm)`
/// in token chunks of `C = chunk_tokens.max(1)` **without ever materializing full `[B, T, vocab_size]`
/// logits or softmax probabilities**.
///
/// - When `weight_is_vocab_by_d == true`, `lm_weight_f32` has shape `[vocab_size, d_model]`
///   (matching `SpikingRwkv::embed.weight` when `tie_embeddings == true`), projecting `Z_c = H_c @ W^T`
///   and accumulating `grad_lm_weight_f32 += G_c^T @ H_c` (`[vocab_size, d_model]`).
/// - When `weight_is_vocab_by_d == false`, `lm_weight_f32` has shape `[d_model, vocab_size]`
///   (matching Burn's `LinearLayout::Row` `lm_head.weight` when `tie_embeddings == false`),
///   projecting `Z_c = H_c @ W` and accumulating `grad_lm_weight_f32 += H_c^T @ G_c` (`[d_model, vocab_size]`).
/// - Zero-division guard: if `N_valid == 0` (e.g. an all-zero `<|obs|>` / pad `loss_mask`),
///   returns `loss = 0.0`, `grad_h_norm = zeros`, `grad_lm_weight = zeros` cleanly with 0 NaNs.
#[allow(clippy::too_many_arguments)]
pub fn chunked_fused_ce_forward_backward(
    h_norm_f32: Tensor<3>,
    lm_weight_f32: Tensor<2>,
    weight_is_vocab_by_d: bool,
    targets: Tensor<2, Int>,
    loss_mask: Option<Tensor<2>>,
    chunk_tokens: usize,
    use_bf16_proj: bool,
    loss_scale: f32,
) -> ChunkedCeOutput {
    let h_inner = h_norm_f32.without_autodiff().cast(FloatDType::F32);
    let w_inner = lm_weight_f32.without_autodiff().cast(FloatDType::F32);
    let targets_inner = targets.without_autodiff();
    let mask_inner = loss_mask.map(|m| m.without_autodiff().cast(FloatDType::F32));

    let [b, t, d_model] = h_inner.dims();
    let [tb, tt] = targets_inner.dims();
    assert_eq!(
        (b, t),
        (tb, tt),
        "targets dims [{tb}, {tt}] must match h_norm [B={b}, T={t}]"
    );

    let [w0, w1] = w_inner.dims();
    let vocab_size = if weight_is_vocab_by_d {
        assert_eq!(
            w1, d_model,
            "tied lm_weight [V, d_model] dim 1 ({w1}) != d_model ({d_model})"
        );
        w0
    } else {
        assert_eq!(
            w0, d_model,
            "untied lm_weight [d_model, V] dim 0 ({w0}) != d_model ({d_model})"
        );
        w1
    };
    if let Some(ref m) = mask_inner {
        assert_eq!(
            m.dims(),
            [b, t],
            "loss_mask dims {:?} must match [B={b}, T={t}]",
            m.dims()
        );
    }

    let device = h_inner.device();
    let n = b * t;
    if n == 0 {
        return ChunkedCeOutput {
            loss_f32: Tensor::<1>::zeros([1], &device),
            grad_h_norm_f32: Tensor::<3>::zeros([b, t, d_model], &device),
            grad_lm_weight_f32: Tensor::<2>::zeros([w0, w1], &device),
            valid_tokens: 0,
        };
    }

    let mask_1d_opt = mask_inner.map(|m| m.reshape([n]));
    let (n_valid_f32, valid_tokens) = match &mask_1d_opt {
        None => (n as f32, n),
        Some(m1d) => {
            let sum_val = m1d.clone().sum().into_scalar::<f32>();
            if !sum_val.is_finite() || sum_val <= 0.0 {
                return ChunkedCeOutput {
                    loss_f32: Tensor::<1>::zeros([1], &device),
                    grad_h_norm_f32: Tensor::<3>::zeros([b, t, d_model], &device),
                    grad_lm_weight_f32: Tensor::<2>::zeros([w0, w1], &device),
                    valid_tokens: 0,
                };
            }
            let cnt = m1d
                .clone()
                .greater_elem(0.0)
                .int()
                .sum()
                .into_scalar::<i64>()
                .max(0) as usize;
            if cnt == 0 {
                return ChunkedCeOutput {
                    loss_f32: Tensor::<1>::zeros([1], &device),
                    grad_h_norm_f32: Tensor::<3>::zeros([b, t, d_model], &device),
                    grad_lm_weight_f32: Tensor::<2>::zeros([w0, w1], &device),
                    valid_tokens: 0,
                };
            }
            (sum_val, cnt)
        }
    };

    let bf16_active = use_bf16_proj && device.supports_dtype(FloatDType::BF16);

    // Pre-orient projection [d_model, V] and backward [V, d_model] once before the chunk loop.
    let (w_proj_f32, w_bwd_f32) = if weight_is_vocab_by_d {
        (w_inner.clone().transpose(), w_inner)
    } else {
        (w_inner.clone(), w_inner.transpose())
    };
    let w_proj_bf16 = if bf16_active {
        Some(w_proj_f32.clone().cast(FloatDType::BF16))
    } else {
        None
    };
    let w_bwd_bf16 = if bf16_active {
        Some(w_bwd_f32.clone().cast(FloatDType::BF16))
    } else {
        None
    };

    let h_2d = h_inner.reshape([n, d_model]);
    let targets_1d = targets_inner.reshape([n]);
    let c_step = chunk_tokens.max(1);
    let num_chunks = n.div_ceil(c_step);

    let mut total_loss_sum = Tensor::<1>::zeros([1], &device);
    let mut grad_lm_weight_f32 = Tensor::<2>::zeros([w0, w1], &device);
    let mut grad_h_chunks: Vec<Tensor<2>> = Vec::with_capacity(num_chunks);
    let grad_scale_base = loss_scale / n_valid_f32;

    for start in (0..n).step_by(c_step) {
        let end = (start + c_step).min(n);
        let c_len = end - start;

        let h_c_raw = h_2d.clone().slice([start..end, 0..d_model]);
        // Force fresh offset-0 contiguous storage for non-zero chunk slices to avoid
        // CubeCL/CUDA non-zero slice offset corruption in `gather`/`scatter`/`matmul`.
        let h_c_f32 = if start > 0 {
            h_c_raw.add_scalar(0.0)
        } else {
            h_c_raw
        };
        let target_c_raw = targets_1d.clone().slice(start..end);
        let target_c = if start > 0 {
            target_c_raw.add_scalar(0).reshape([c_len, 1])
        } else {
            target_c_raw.reshape([c_len, 1])
        };
        let mask_c_opt = mask_1d_opt.as_ref().map(|m| {
            let s = m.clone().slice(start..end);
            if start > 0 { s.add_scalar(0.0) } else { s }
        });

        // 1. Project Z_c = H_c @ W_proj ([c_len, V]) -> cast to strictly FP32.
        let h_c_bf16_opt = if bf16_active {
            Some(h_c_f32.clone().cast(FloatDType::BF16))
        } else {
            None
        };
        let z_c_f32 = match (&h_c_bf16_opt, &w_proj_bf16) {
            (Some(hc_bf16), Some(wp_bf16)) => hc_bf16
                .clone()
                .matmul(wp_bf16.clone())
                .cast(FloatDType::F32),
            _ => h_c_f32.clone().matmul(w_proj_f32.clone()),
        };

        // 2. Strictly FP32 numerically stable Max-shift LogSumExp & masked NLL sum.
        let max_z = z_c_f32.clone().max_dim(1); // [c_len, 1]
        let shifted = z_c_f32 - max_z; // [c_len, V]
        let exp_shifted = shifted.clone().exp(); // [c_len, V]
        let sum_exp = exp_shifted.clone().sum_dim(1); // [c_len, 1]
        let log_sum_exp = sum_exp.clone().log().reshape([c_len]); // [c_len]
        let target_shifted = shifted.gather(1, target_c.clone()).reshape([c_len]); // [c_len]
        let nll_c = log_sum_exp - target_shifted; // [c_len]
        let chunk_loss = match &mask_c_opt {
            Some(mc) => (nll_c * mc.clone()).sum(),
            None => nll_c.sum(),
        };
        total_loss_sum = total_loss_sum + chunk_loss;

        // 3. Analytical FP32 logit gradient G_c = (probs - one_hot(target_c)) * (mask_c * loss_scale / N_valid)
        let probs = exp_shifted / sum_exp; // [c_len, V]
        let _ = vocab_size;
        let diff = probs.scatter(
            1,
            target_c,
            Tensor::<2>::full([c_len, 1], -1.0, &device),
            IndexingUpdateOp::Add,
        );
        let g_c_f32 = match &mask_c_opt {
            Some(mc) => diff * mc.clone().mul_scalar(grad_scale_base).reshape([c_len, 1]),
            None => diff.mul_scalar(grad_scale_base),
        };

        // 4. Compute grad_H_c ([c_len, d_model], FP32) and accumulate grad_lm_weight_f32 (FP32).
        let grad_h_c_f32 = if let (Some(hc_bf16), Some(wb_bf16)) = (h_c_bf16_opt, &w_bwd_bf16) {
            let gc_bf16 = g_c_f32.cast(FloatDType::BF16);
            let gh = gc_bf16
                .clone()
                .matmul(wb_bf16.clone())
                .cast(FloatDType::F32);
            let gw_chunk = if weight_is_vocab_by_d {
                gc_bf16.transpose().matmul(hc_bf16).cast(FloatDType::F32)
            } else {
                hc_bf16.transpose().matmul(gc_bf16).cast(FloatDType::F32)
            };
            grad_lm_weight_f32 = grad_lm_weight_f32 + gw_chunk;
            gh
        } else {
            let gh = g_c_f32.clone().matmul(w_bwd_f32.clone());
            let gw_chunk = if weight_is_vocab_by_d {
                g_c_f32.transpose().matmul(h_c_f32)
            } else {
                h_c_f32.transpose().matmul(g_c_f32)
            };
            grad_lm_weight_f32 = grad_lm_weight_f32 + gw_chunk;
            gh
        };
        if num_chunks > 1 {
            // Drain CubeCL async queue at multi-chunk boundaries so transient [c_len, V]
            // scatter/slice buffers are reclaimed cleanly on CUDA/WSL2.
            let _ = total_loss_sum.clone().into_scalar::<f32>();
        }
        grad_h_chunks.push(grad_h_c_f32);
        // Z_c, probs, one_hot, diff, g_c are dropped here before the next chunk!
    }

    let loss_f32 = total_loss_sum.div_scalar(n_valid_f32);
    let grad_h_2d = if grad_h_chunks.len() == 1 {
        grad_h_chunks
            .pop()
            .expect("single chunk grad_h must exist")
    } else {
        Tensor::cat(grad_h_chunks, 0)
    };
    let grad_h_norm_f32 = grad_h_2d.reshape([b, t, d_model]);

    ChunkedCeOutput {
        loss_f32,
        grad_h_norm_f32,
        grad_lm_weight_f32,
        valid_tokens,
    }
}

// ============================================================================
// End-to-End Fast Training Output & Timing Types
// ============================================================================

/// Wall-clock phase breakdown (in milliseconds) for a single [`SpikingRwkv::forward_backward_train_fast`]
/// microstep (used by `--profile-train`).
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct TrainFastStepTimings {
    /// Hidden forward pass duration (`embed -> blocks -> ln_out`) in milliseconds.
    pub forward_ms: f64,
    /// Chunked Fused `Linear + CrossEntropy` forward+backward duration in milliseconds.
    pub ce_loss_ms: f64,
    /// Backbone backward (including optional block-level checkpoint recomputation + tied embedding
    /// gradient accumulation) duration in milliseconds.
    pub backward_ms: f64,
}

/// Output of [`SpikingRwkv::forward_backward_train_fast`].
#[derive(Debug)]
pub struct TrainFastBackwardOutput {
    /// Unscaled `[1]` FP32 scalar cross-entropy loss tensor on-device (no forced host sync).
    pub loss_tensor: Tensor<1>,
    /// Element-weighted `[1]` FP32 average firing rate `r_spike` on-device (no forced host sync).
    pub fire_rate_tensor: Tensor<1>,
    /// Element-weighted `[1]` FP32 average ternary weight zero ratio `w_zero` on-device (no forced host sync).
    pub w_zero_tensor: Tensor<1>,
    /// Parameter gradients scaled by `loss_scale` (including summed input + output gradients on
    /// `embed.weight` when `tie_embeddings == true`).
    pub grads: GradientsParams,
    /// Phase timing breakdown (`forward_ms`, `ce_loss_ms`, `backward_ms`).
    pub timings: TrainFastStepTimings,
}

#[cfg(test)]
mod tests {
    use super::*;
    use burn::module::{Module, ModuleVisitor, Param};
    use burn::nn::loss::CrossEntropyLossConfig;
    use burn::optim::GradientsAccumulator;
    use burn::tensor::activation::log_softmax;
    use burn::tensor::{Int, TensorData};
    use snn_core::LifConfig;

    use crate::{SpikingRwkvConfig, count_parameters};

    fn base_device() -> Device {
        Device::default()
    }

    fn tensor_to_vec<const D: usize>(t: &Tensor<D>) -> Vec<f32> {
        t.clone()
            .without_autodiff()
            .cast(FloatDType::F32)
            .into_data()
            .try_to_vec::<f32>()
            .expect("tensor must convert to Vec<f32>")
    }

    fn max_abs_diff(a: &[f32], b: &[f32]) -> f32 {
        assert_eq!(a.len(), b.len(), "slice length mismatch");
        a.iter()
            .zip(b.iter())
            .map(|(x, y)| (x - y).abs())
            .fold(0.0_f32, f32::max)
    }

    fn reference_masked_ce_loss(
        logits: Tensor<3>,
        targets: Tensor<2, Int>,
        loss_mask: Tensor<2>,
    ) -> Tensor<1> {
        let [b, t, v] = logits.dims();
        let n = b * t;
        let log_p = log_softmax(logits.reshape([n, v]), 1);
        let gathered = log_p.gather(1, targets.reshape([n, 1])).reshape([n]);
        let mask_1d = loss_mask.reshape([n]);
        let denom = mask_1d.clone().sum().clamp_min(1.0);
        (gathered.neg() * mask_1d).sum().div(denom)
    }

    struct ParamGradChecker<'a> {
        grads: &'a GradientsParams,
        param_count: usize,
        missing: Vec<ParamId>,
        zero_norm: Vec<ParamId>,
        non_finite: Vec<ParamId>,
    }

    impl ModuleVisitor for ParamGradChecker<'_> {
        fn visit_float<const D: usize>(&mut self, param: &Param<Tensor<D>>) {
            if !param.is_require_grad() {
                return;
            }
            self.param_count += 1;
            match self.grads.get::<D>(param.id) {
                None => self.missing.push(param.id),
                Some(g) => {
                    let vals = tensor_to_vec(&g);
                    if vals.iter().any(|v| !v.is_finite()) {
                        self.non_finite.push(param.id);
                    }
                    let norm_sq: f64 = vals.iter().map(|&v| (v as f64) * (v as f64)).sum();
                    if norm_sq <= 0.0 {
                        self.zero_norm.push(param.id);
                    }
                }
            }
        }
    }

    struct ParamGradComparator<'a> {
        grads_ref: &'a GradientsParams,
        grads_fast: &'a GradientsParams,
        checked: usize,
        max_diff: f32,
        worst_param: Option<(ParamId, Vec<usize>, f32)>,
    }

    impl ModuleVisitor for ParamGradComparator<'_> {
        fn visit_float<const D: usize>(&mut self, param: &Param<Tensor<D>>) {
            if !param.is_require_grad() {
                assert!(
                    self.grads_fast.get::<D>(param.id).is_none(),
                    "frozen param {:?} must not have gradient in train_fast",
                    param.id
                );
                return;
            }
            let g_ref = self
                .grads_ref
                .get::<D>(param.id)
                .unwrap_or_else(|| panic!("reference missing grad for {:?}", param.id));
            let g_fast = self
                .grads_fast
                .get::<D>(param.id)
                .unwrap_or_else(|| panic!("train_fast missing grad for {:?}", param.id));
            let v_ref = tensor_to_vec(&g_ref);
            let v_fast = tensor_to_vec(&g_fast);
            assert!(
                v_fast.iter().all(|v| v.is_finite()),
                "non-finite grad in train_fast for {:?}",
                param.id
            );
            let diff = max_abs_diff(&v_ref, &v_fast);
            if diff >= self.max_diff {
                self.max_diff = diff;
                self.worst_param = Some((param.id, param.val().dims().to_vec(), diff));
            }
            self.checked += 1;
        }
    }

    #[test]
    fn step_weight_cache_1x_per_step_quantization_across_ga4_and_grad_checkpoint() {
        for grad_checkpoint in [false, true] {
            let eval_dev = base_device();
            let train_dev = if grad_checkpoint {
                eval_dev.autodiff().gradient_checkpointing()
            } else {
                eval_dev.autodiff()
            };
            train_dev.seed(4242);

            let lif =
                LifConfig::new(0.95, 0.35, LifConfig::default().surrogate_alpha).with_max_spike_level(2);
            let cfg = SpikingRwkvConfig::new(48, 32, 2)
                .with_ffn_mult(2)
                .with_lif(lif)
                .with_bitlinear_all(true)
                .with_dynamic_decay(true)
                .with_decay_lora_rank(8)
                .with_anchored_decay(true)
                .with_tie_embeddings(true)
                .with_grad_checkpoint(grad_checkpoint);

            let breakdown = count_parameters(&cfg);
            let num_ternary_layers = breakdown.num_ternary_projections as usize;
            assert_eq!(num_ternary_layers, 14); // 2 layers * (4 TimeMix + 3 ChannelMix)

            let model = cfg.init(&train_dev);

            let mut cache = StepWeightCache::new();
            assert_eq!(cache.refresh_steps(), 0);
            assert_eq!(cache.quantize_call_count(), 0);

            // Refresh ONCE for the entire optimizer step (ga = 4 microsteps)
            cache.refresh(&model);
            assert_eq!(cache.refresh_steps(), 1);
            assert_eq!(cache.quantize_call_count(), num_ternary_layers);
            assert_eq!(cache.len(), num_ternary_layers);
            assert!(cache.cached_w_zero_tensor().is_some());

            let ga = 4usize;
            let loss_scale = 1.0f32 / (ga as f32);
            let mut grad_accum = GradientsAccumulator::<SpikingRwkv>::new();
            let mut metrics = DeviceMetricsAccumulator::new();
            let mut manual_loss_sum = 0.0f32;
            let mut manual_fire_sum = 0.0f32;
            let mut manual_wz_sum = 0.0f32;

            for micro in 0..ga {
                let b = 2usize;
                let t = 6usize;
                let tok_vals: Vec<i64> = (0..(b * t))
                    .map(|i| ((i * 7 + micro * 11 + 3) % cfg.vocab_size) as i64)
                    .collect();
                let tgt_vals: Vec<i64> = (0..(b * t))
                    .map(|i| ((i * 5 + micro * 13 + 1) % cfg.vocab_size) as i64)
                    .collect();
                let tokens =
                    Tensor::<2, Int>::from_data(TensorData::new(tok_vals, [b, t]), &train_dev);
                let targets =
                    Tensor::<2, Int>::from_data(TensorData::new(tgt_vals, [b, t]), &train_dev);

                let out = model.forward_backward_train_fast(
                    tokens,
                    targets,
                    None,
                    &cache,
                    5,
                    loss_scale,
                );
                manual_loss_sum += out.loss_tensor.clone().into_scalar::<f32>();
                manual_fire_sum += out.fire_rate_tensor.clone().into_scalar::<f32>();
                manual_wz_sum += out.w_zero_tensor.clone().into_scalar::<f32>();

                metrics.record_with_loss(out.loss_tensor, out.fire_rate_tensor, out.w_zero_tensor);
                grad_accum.accumulate(&model, out.grads);
            }

            // Strictly 1 refresh and 1 * num_ternary_layers quantizations across 4 microsteps + GC recompute!
            assert_eq!(
                cache.refresh_steps(),
                1,
                "gc={grad_checkpoint}: expected 1 refresh step"
            );
            assert_eq!(
                cache.quantize_call_count(),
                num_ternary_layers,
                "gc={grad_checkpoint}: expected strictly {num_ternary_layers} quantize calls (NOT {}!)",
                8 * num_ternary_layers
            );

            // Verify DeviceMetricsAccumulator flush matches exact microstep averages
            assert_eq!(metrics.count(), ga);
            let (avg_loss, avg_fire, avg_wz) = metrics.flush_averages_with_loss();
            assert_eq!(metrics.count(), 0);
            assert!((avg_loss - manual_loss_sum / (ga as f32)).abs() < 1e-6);
            assert!((avg_fire - manual_fire_sum / (ga as f32)).abs() < 1e-6);
            assert!((avg_wz - manual_wz_sum / (ga as f32)).abs() < 1e-6);
            assert!(avg_loss.is_finite() && avg_loss > 0.0);
            assert!(avg_fire > 0.0 && avg_fire <= 1.0);
            assert!((0.0..1.0).contains(&avg_wz));

            // Verify EVERY trainable parameter in `model` received finite non-zero STE gradient!
            let total_grads = grad_accum.grads();
            let mut checker = ParamGradChecker {
                grads: &total_grads,
                param_count: 0,
                missing: Vec::new(),
                zero_norm: Vec::new(),
                non_finite: Vec::new(),
            };
            model.visit(&mut checker);
            assert!(
                checker.param_count > 0,
                "gc={grad_checkpoint}: model must have trainable parameters"
            );
            assert!(
                checker.missing.is_empty(),
                "gc={grad_checkpoint}: parameters missing gradients: {:?}",
                checker.missing
            );
            assert!(
                checker.non_finite.is_empty(),
                "gc={grad_checkpoint}: parameters with non-finite gradients: {:?}",
                checker.non_finite
            );
            assert!(
                checker.zero_norm.is_empty(),
                "gc={grad_checkpoint}: parameters with all-zero gradients: {:?}",
                checker.zero_norm
            );

            cache.invalidate();
            assert!(cache.is_empty());
            assert!(cache.cached_w_zero_tensor().is_none());
        }
    }

    #[test]
    fn chunked_fused_ce_exact_loss_and_tied_untied_gradient_parity() {
        let b = 2usize;
        let t = 7usize; // B*T = 14 tokens; chunk_tokens = 5 -> uneven chunks [5, 5, 4]
        let chunk_tokens = 5usize;
        let vocab_size = 41usize;

        // Partial <|obs|> SFT-style mask (0.0 on masked prompt/obs tokens, 1.0 on assistant tokens)
        let partial_mask_vals: Vec<f32> = vec![
            0.0, 0.0, 1.0, 1.0, 0.0, 1.0, 1.0, // row 0: 4 valid
            0.0, 1.0, 0.0, 0.0, 1.0, 1.0, 0.0, // row 1: 3 valid (total 7 valid)
        ];

        for tie_embeddings in [true, false] {
            for grad_checkpoint in [false, true] {
                for use_mask in [false, true] {
                    let eval_dev = base_device();
                    let train_dev = if grad_checkpoint {
                        eval_dev.autodiff().gradient_checkpointing()
                    } else {
                        eval_dev.autodiff()
                    };
                    train_dev.seed(20261229);

                    let lif =
                LifConfig::new(0.95, 0.35, LifConfig::default().surrogate_alpha).with_max_spike_level(2);
                    let cfg = SpikingRwkvConfig::new(vocab_size, 32, 2)
                        .with_ffn_mult(2)
                        .with_lif(lif)
                        .with_bitlinear_all(true)
                        .with_dynamic_decay(true)
                        .with_decay_lora_rank(8)
                        .with_anchored_decay(true)
                        .with_tie_embeddings(tie_embeddings)
                        .with_grad_checkpoint(grad_checkpoint);

                    let model = cfg.init(&train_dev);

                    let tok_vals: Vec<i64> = (0..(b * t))
                        .map(|i| ((i * 9 + 5) % vocab_size) as i64)
                        .collect();
                    let tgt_vals: Vec<i64> = (0..(b * t))
                        .map(|i| ((i * 13 + 2) % vocab_size) as i64)
                        .collect();

                    let tokens_ref = Tensor::<2, Int>::from_data(
                        TensorData::new(tok_vals.clone(), [b, t]),
                        &train_dev,
                    );
                    let targets_ref = Tensor::<2, Int>::from_data(
                        TensorData::new(tgt_vals.clone(), [b, t]),
                        &train_dev,
                    );
                    let tokens_fast =
                        Tensor::<2, Int>::from_data(TensorData::new(tok_vals, [b, t]), &train_dev);
                    let targets_fast =
                        Tensor::<2, Int>::from_data(TensorData::new(tgt_vals, [b, t]), &train_dev);

                    let loss_scale = 0.25f32;

                    // 1. Standard full-logits CrossEntropy backward reference
                    let ref_out = if use_mask {
                        let mask_ref = Tensor::<2>::from_data(
                            TensorData::new(partial_mask_vals.clone(), [b, t]),
                            &train_dev,
                        );
                        model.forward_backward_checkpointed(tokens_ref, loss_scale, |logits| {
                            reference_masked_ce_loss(logits, targets_ref, mask_ref)
                        })
                    } else {
                        let ce_fn = CrossEntropyLossConfig::new().init(&train_dev);
                        let targets_1d = targets_ref.reshape([b * t]);
                        model.forward_backward_checkpointed(tokens_ref, loss_scale, |logits| {
                            ce_fn.forward(logits.reshape([b * t, vocab_size]), targets_1d)
                        })
                    };

                    // 2. Fast StepWeightCache + 1-node STE + Chunked Fused CE (chunk_tokens = 5)
                    let mut cache = StepWeightCache::new();
                    cache.refresh(&model);
                    let mask_fast = if use_mask {
                        Some(Tensor::<2>::from_data(
                            TensorData::new(partial_mask_vals.clone(), [b, t]),
                            &train_dev,
                        ))
                    } else {
                        None
                    };
                    let fast_out = model.forward_backward_train_fast(
                        tokens_fast,
                        targets_fast,
                        mask_fast,
                        &cache,
                        chunk_tokens,
                        loss_scale,
                    );

                    let fast_loss = fast_out.loss_tensor.into_scalar::<f32>();
                    let fast_fire = fast_out.fire_rate_tensor.into_scalar::<f32>();
                    let fast_wz = fast_out.w_zero_tensor.into_scalar::<f32>();

                    let loss_diff = (ref_out.loss - fast_loss).abs();
                    assert!(
                        loss_diff < 1e-5,
                        "tie={tie_embeddings} gc={grad_checkpoint} mask={use_mask}: loss diff {loss_diff:.3e} >= 1e-5 (ref={}, fast={fast_loss})",
                        ref_out.loss
                    );
                    assert!((ref_out.avg_fire_rate - fast_fire).abs() < 1e-6);
                    assert!((ref_out.avg_w_zero - fast_wz).abs() < 1e-6);

                    // Compare EVERY parameter gradient (including tied embed.weight = g_in + g_out!)
                    let mut cmp = ParamGradComparator {
                        grads_ref: &ref_out.grads,
                        grads_fast: &fast_out.grads,
                        checked: 0,
                        max_diff: 0.0,
                        worst_param: None,
                    };
                    model.visit(&mut cmp);
                    assert!(cmp.checked > 0);
                    #[cfg(feature = "cuda")]
                    const PARAM_GRAD_TOL: f32 = 1e-4;
                    #[cfg(not(feature = "cuda"))]
                    const PARAM_GRAD_TOL: f32 = 1e-5;
                    assert!(
                        cmp.max_diff < PARAM_GRAD_TOL,
                        "tie={tie_embeddings} gc={grad_checkpoint} mask={use_mask}: max param grad diff {:.3e} >= {PARAM_GRAD_TOL:.0e} on {:?}",
                        cmp.max_diff,
                        cmp.worst_param
                    );
                }
            }
        }
    }

    #[test]
    fn chunked_fused_ce_all_zero_mask_zero_division_guard() {
        let train_dev = base_device().autodiff();
        train_dev.seed(777);

        let cfg = SpikingRwkvConfig::new(29, 32, 2)
            .with_ffn_mult(2)
            .with_bitlinear_all(true)
            .with_tie_embeddings(true);
        let model = cfg.init(&train_dev);
        let mut cache = StepWeightCache::new();
        cache.refresh(&model);

        let b = 2usize;
        let t = 7usize;
        let tokens = Tensor::<2, Int>::from_data(TensorData::new(vec![1i64; b * t], [b, t]), &train_dev);
        let targets = Tensor::<2, Int>::from_data(TensorData::new(vec![2i64; b * t], [b, t]), &train_dev);
        let zero_mask = Tensor::<2>::zeros([b, t], &train_dev);

        // Direct chunked_fused_ce_forward_backward check
        let h_dummy = Tensor::<3>::ones([b, t, 32], &train_dev);
        let ce_out = chunked_fused_ce_forward_backward(
            h_dummy,
            model.embed.weight.val(),
            true,
            targets.clone(),
            Some(zero_mask.clone()),
            5,
            false,
            1.0,
        );
        assert_eq!(ce_out.valid_tokens, 0);
        let loss_val = ce_out.loss_f32.into_scalar::<f32>();
        assert_eq!(loss_val, 0.0);
        assert!(tensor_to_vec(&ce_out.grad_h_norm_f32).iter().all(|&v| v == 0.0));
        assert!(
            tensor_to_vec(&ce_out.grad_lm_weight_f32)
                .iter()
                .all(|&v| v == 0.0)
        );

        // End-to-end forward_backward_train_fast check with all-zero mask -> 0 NaNs
        let e2e = model.forward_backward_train_fast(tokens, targets, Some(zero_mask), &cache, 5, 1.0);
        let e2e_loss = e2e.loss_tensor.into_scalar::<f32>();
        assert_eq!(e2e_loss, 0.0);

        struct FiniteZeroChecker<'a> {
            grads: &'a GradientsParams,
        }
        impl ModuleVisitor for FiniteZeroChecker<'_> {
            fn visit_float<const D: usize>(&mut self, param: &Param<Tensor<D>>) {
                if let Some(g) = self.grads.get::<D>(param.id) {
                    let vals = tensor_to_vec(&g);
                    assert!(
                        vals.iter().all(|&v| v.is_finite() && v == 0.0),
                        "expected exact finite zero gradient on {:?} under all-zero mask",
                        param.id
                    );
                }
            }
        }
        let mut fz = FiniteZeroChecker { grads: &e2e.grads };
        model.visit(&mut fz);
    }

    #[test]
    fn standalone_bitlinear_and_int8_bitlinear_fast_ste_exact_parity() {
        use crate::{BitLinear, Int8BitLinear};

        let train_dev = base_device().autodiff();
        train_dev.seed(31415);

        // 1. Spike BitLinear ([B=2, T=5, d_in=32 -> d_out=24]) with ISN spikes in {0, 1, 2}
        let bit_layer = BitLinear::new(32, 24, &train_dev);
        let spike_vals: Vec<f32> = (0..(2 * 5 * 32))
            .map(|i| match i % 5 {
                0 => 1.0,
                2 => 2.0,
                _ => 0.0,
            })
            .collect();
        let x_ref = Tensor::<3>::from_data(TensorData::new(spike_vals.clone(), [2, 5, 32]), &train_dev)
            .require_grad();
        let x_fast =
            Tensor::<3>::from_data(TensorData::new(spike_vals, [2, 5, 32]), &train_dev).require_grad();
        let up_vals: Vec<f32> = (0..(2 * 5 * 24))
            .map(|i| ((i as f32) * 0.37).sin())
            .collect();
        let upstream_ref =
            Tensor::<3>::from_data(TensorData::new(up_vals.clone(), [2, 5, 24]), &train_dev);
        let upstream_fast = Tensor::<3>::from_data(TensorData::new(up_vals, [2, 5, 24]), &train_dev);

        let (y_ref, wz_ref) = bit_layer.forward_3d_with_zero_tensor_precision(x_ref.clone(), false);
        let mut g_ref = (y_ref.clone() * upstream_ref).sum().backward();
        let dx_ref = x_ref.grad_remove(&mut g_ref).unwrap();
        let dw_ref = bit_layer.weight.val().grad_remove(&mut g_ref).unwrap();

        let cache = StepWeightCache::new();
        let (y_fast, wz_fast) = bit_layer.forward_3d_fast(x_fast.clone(), &cache, false);
        assert_eq!(cache.quantize_call_count(), 1);
        let mut g_fast = (y_fast.clone() * upstream_fast).sum().backward();
        let dx_fast = x_fast.grad_remove(&mut g_fast).unwrap();
        let dw_fast = bit_layer.weight.val().grad_remove(&mut g_fast).unwrap();

        #[cfg(feature = "cuda")]
        const STE_GRAD_TOL: f32 = 5e-3;
        #[cfg(not(feature = "cuda"))]
        const STE_GRAD_TOL: f32 = 1e-5;

        let y_diff = max_abs_diff(&tensor_to_vec(&y_ref), &tensor_to_vec(&y_fast));
        let wz_diff = max_abs_diff(&tensor_to_vec(&wz_ref), &tensor_to_vec(&wz_fast));
        let dx_diff = max_abs_diff(&tensor_to_vec(&dx_ref), &tensor_to_vec(&dx_fast));
        let dw_diff = max_abs_diff(&tensor_to_vec(&dw_ref), &tensor_to_vec(&dw_fast));
        assert!(y_diff < 1e-5, "BitLinear y_diff={y_diff:.3e}");
        assert!(wz_diff < 1e-6, "BitLinear wz_diff={wz_diff:.3e}");
        assert!(dx_diff < STE_GRAD_TOL, "BitLinear dx_diff={dx_diff:.3e}");
        assert!(dw_diff < STE_GRAD_TOL, "BitLinear dw_diff={dw_diff:.3e}");

        // 2. Int8BitLinear ([B=2, T=5, d_in=32 -> d_out=24]) with continuous inputs
        let int8_layer = Int8BitLinear::new(32, 24, &train_dev);
        let cont_vals: Vec<f32> = (0..(2 * 5 * 32))
            .map(|i| ((i as f32) * 0.43 + 0.1).cos() * 1.8)
            .collect();
        let cx_ref = Tensor::<3>::from_data(TensorData::new(cont_vals.clone(), [2, 5, 32]), &train_dev)
            .require_grad();
        let cx_fast =
            Tensor::<3>::from_data(TensorData::new(cont_vals, [2, 5, 32]), &train_dev).require_grad();
        let cup_vals: Vec<f32> = (0..(2 * 5 * 24))
            .map(|i| ((i as f32) * 0.29).cos())
            .collect();
        let cup_ref =
            Tensor::<3>::from_data(TensorData::new(cup_vals.clone(), [2, 5, 24]), &train_dev);
        let cup_fast = Tensor::<3>::from_data(TensorData::new(cup_vals, [2, 5, 24]), &train_dev);

        let (cy_ref, cwz_ref) =
            int8_layer.forward_3d_with_zero_tensor_precision(cx_ref.clone(), false);
        let mut cg_ref = (cy_ref.clone() * cup_ref).sum().backward();
        let cdx_ref = cx_ref.grad_remove(&mut cg_ref).unwrap();
        let cdw_ref = int8_layer.weight.val().grad_remove(&mut cg_ref).unwrap();

        let cache2 = StepWeightCache::new();
        let (cy_fast, cwz_fast) = int8_layer.forward_3d_fast(cx_fast.clone(), &cache2, false);
        assert_eq!(cache2.quantize_call_count(), 1);
        let mut cg_fast = (cy_fast.clone() * cup_fast).sum().backward();
        let cdx_fast = cx_fast.grad_remove(&mut cg_fast).unwrap();
        let cdw_fast = int8_layer.weight.val().grad_remove(&mut cg_fast).unwrap();

        let cy_diff = max_abs_diff(&tensor_to_vec(&cy_ref), &tensor_to_vec(&cy_fast));
        let cwz_diff = max_abs_diff(&tensor_to_vec(&cwz_ref), &tensor_to_vec(&cwz_fast));
        let cdx_diff = max_abs_diff(&tensor_to_vec(&cdx_ref), &tensor_to_vec(&cdx_fast));
        let cdw_diff = max_abs_diff(&tensor_to_vec(&cdw_ref), &tensor_to_vec(&cdw_fast));
        assert!(cy_diff < 1e-5, "Int8BitLinear cy_diff={cy_diff:.3e}");
        assert!(cwz_diff < 1e-6, "Int8BitLinear cwz_diff={cwz_diff:.3e}");
        assert!(cdx_diff < STE_GRAD_TOL, "Int8BitLinear cdx_diff={cdx_diff:.3e}");
        assert!(cdw_diff < STE_GRAD_TOL, "Int8BitLinear cdw_diff={cdw_diff:.3e}");
    }

    #[test]
    fn bitlinear_sparse_spike_dw_matches_dense_forward_dx_and_dw() {
        use crate::BitLinear;

        let train_dev = base_device().autodiff();

        // Verify default=false, toggle via TrainFastContext, and preservation across refresh/invalidate
        let ctx_dense = TrainFastContext::new();
        assert!(!ctx_dense.sparse_spike_dw_enabled());

        let ctx_sparse = TrainFastContext::new();
        ctx_sparse.set_sparse_spike_dw(true);
        assert!(ctx_sparse.sparse_spike_dw_enabled());

        let w_vals: Vec<f32> = (0..(48 * 32))
            .map(|i| (((i * 17 + 5) as f32) * 0.13).sin() * 0.45)
            .collect();
        let bit_layer = BitLinear::from_weight(Tensor::<2>::from_data(
            TensorData::new(w_vals, [48, 32]),
            &train_dev,
        ));

        // Test both ~9% sparse binary spikes and ISN {0, 1, 2} spikes
        let patterns: [(&str, Vec<f32>); 2] = [
            (
                "sparse_9pct_binary",
                (0..(2 * 8 * 48))
                    .map(|i| if (i * 7 + 3) % 11 == 0 { 1.0 } else { 0.0 })
                    .collect(),
            ),
            (
                "isn_0_1_2_spikes",
                (0..(2 * 8 * 48))
                    .map(|i| match (i * 5 + 1) % 13 {
                        0 => 1.0,
                        1 => 2.0,
                        _ => 0.0,
                    })
                    .collect(),
            ),
        ];

        let up_vals: Vec<f32> = (0..(2 * 8 * 32))
            .map(|i| ((i as f32) * 0.23 - 0.5).sin())
            .collect();

        for (label, spike_vals) in patterns {
            let x_dense = Tensor::<3>::from_data(
                TensorData::new(spike_vals.clone(), [2, 8, 48]),
                &train_dev,
            )
            .require_grad();
            let x_sparse = Tensor::<3>::from_data(
                TensorData::new(spike_vals, [2, 8, 48]),
                &train_dev,
            )
            .require_grad();
            let up_dense = Tensor::<3>::from_data(
                TensorData::new(up_vals.clone(), [2, 8, 32]),
                &train_dev,
            );
            let up_sparse = Tensor::<3>::from_data(
                TensorData::new(up_vals.clone(), [2, 8, 32]),
                &train_dev,
            );

            let (y_dense, wz_dense) = bit_layer.forward_3d_fast(x_dense.clone(), &ctx_dense, false);
            let mut g_dense = (y_dense.clone() * up_dense).sum().backward();
            let dx_dense = x_dense.grad_remove(&mut g_dense).unwrap();
            let dw_dense = bit_layer.weight.val().grad_remove(&mut g_dense).unwrap();

            let (y_sparse, wz_sparse) =
                bit_layer.forward_3d_fast(x_sparse.clone(), &ctx_sparse, false);
            let mut g_sparse = (y_sparse.clone() * up_sparse).sum().backward();
            let dx_sparse = x_sparse.grad_remove(&mut g_sparse).unwrap();
            let dw_sparse = bit_layer.weight.val().grad_remove(&mut g_sparse).unwrap();

            let y_diff = max_abs_diff(&tensor_to_vec(&y_dense), &tensor_to_vec(&y_sparse));
            let wz_diff = max_abs_diff(&tensor_to_vec(&wz_dense), &tensor_to_vec(&wz_sparse));
            let dx_diff = max_abs_diff(&tensor_to_vec(&dx_dense), &tensor_to_vec(&dx_sparse));
            let dw_sparse_vec = tensor_to_vec(&dw_sparse);
            let dw_diff = max_abs_diff(&tensor_to_vec(&dw_dense), &dw_sparse_vec);

            assert!(
                dw_sparse_vec.iter().any(|&v| v.abs() > 1e-6),
                "[{label}] expected non-zero dW from sparse_spike_dw"
            );
            assert!(
                y_diff < 1e-4,
                "[{label}] BitLinear sparse_spike_dw forward mismatch: {y_diff:.3e}"
            );
            assert!(
                wz_diff < 1e-6,
                "[{label}] BitLinear sparse_spike_dw w_zero mismatch: {wz_diff:.3e}"
            );
            assert!(
                dx_diff < 1e-4,
                "[{label}] BitLinear sparse_spike_dw dX mismatch: {dx_diff:.3e}"
            );
            assert!(
                dw_diff < 1e-4,
                "[{label}] BitLinear sparse_spike_dw dW mismatch: {dw_diff:.3e}"
            );
        }

        // End-to-end SpikingRwkv train_fast parity (both full graph and selective GC every=2)
        for gc_every in [0usize, 2] {
            let cfg = SpikingRwkvConfig::new(32, 24, 4)
                .with_ffn_mult(2)
                .with_bitlinear_all(true)
                .with_tie_embeddings(true)
                .with_grad_checkpoint_every(gc_every);
            let model = cfg.init(&train_dev);

            let mut cache_dense = TrainFastContext::new();
            cache_dense.refresh(&model);
            let mut cache_sparse = TrainFastContext::new().with_sparse_spike_dw(true);
            cache_sparse.refresh(&model);
            assert!(
                cache_sparse.sparse_spike_dw_enabled(),
                "refresh() must preserve sparse_spike_dw setting"
            );

            let tok_vals: Vec<i64> = (0..12).map(|i| ((i * 7 + 1) % 32) as i64).collect();
            let tgt_vals: Vec<i64> = (0..12).map(|i| ((i * 5 + 3) % 32) as i64).collect();
            let tokens = Tensor::<2, Int>::from_data(TensorData::new(tok_vals, [2, 6]), &train_dev);
            let targets =
                Tensor::<2, Int>::from_data(TensorData::new(tgt_vals, [2, 6]), &train_dev);

            let out_dense = model.forward_backward_train_fast(
                tokens.clone(),
                targets.clone(),
                None,
                &cache_dense,
                6,
                0.5,
            );
            let out_sparse = model.forward_backward_train_fast(
                tokens,
                targets,
                None,
                &cache_sparse,
                6,
                0.5,
            );

            let loss_diff = (out_dense.loss_tensor.into_scalar::<f32>()
                - out_sparse.loss_tensor.into_scalar::<f32>())
            .abs();
            assert!(
                loss_diff < 1e-5,
                "[gc_every={gc_every}] e2e sparse_spike_dw loss diff {loss_diff:.3e}"
            );

            let mut cmp = ParamGradComparator {
                grads_ref: &out_dense.grads,
                grads_fast: &out_sparse.grads,
                checked: 0,
                max_diff: 0.0,
                worst_param: None,
            };
            model.visit(&mut cmp);
            assert!(cmp.checked > 0);
            assert!(
                cmp.max_diff < 1e-4,
                "[gc_every={gc_every}] e2e sparse_spike_dw max param grad diff {:.3e} >= 1e-4 on {:?}",
                cmp.max_diff,
                cmp.worst_param
            );

            cache_sparse.invalidate();
            assert!(
                cache_sparse.sparse_spike_dw_enabled(),
                "invalidate() must preserve sparse_spike_dw setting"
            );
        }
    }
}
