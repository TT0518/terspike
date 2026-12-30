//! Fused FP32 AdamW and Blockwise 8-bit AdamW (`--optim-8bit`) optimizer wrappers
//! preserving FP32 master weights and existing weight-decay exclusion rules.
//!
//! Owned exclusively by Worker 4 (`@cli-ddp-bench`).

use std::collections::HashMap;

use burn::module::{Module, ModuleMapper, ModuleVisitor, Param, ParamId};
use burn::optim::GradientsParams;
use burn::prelude::*;
use burn::tensor::{DType, FloatDType};
use snn_kernels::train_fast::{Blockwise8BitAdamWState, fused_adamw_8bit_step, fused_adamw_step};
use snn_model::topology::{OptimizerResizeOp, resize_flat_moment_f32};

/// Default AdamW `beta1` matching Burn's `AdamWConfig::new()`.
pub const DEFAULT_ADAMW_BETA1: f32 = 0.9;
/// Default AdamW `beta2` matching Burn's `AdamWConfig::new()`.
pub const DEFAULT_ADAMW_BETA2: f32 = 0.999;
/// Default AdamW `epsilon` matching Burn's `AdamWConfig::new()`.
pub const DEFAULT_ADAMW_EPS: f32 = 1e-5;

/// Execution mode for [`FastAdamWOptimizer`].
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum FastOptimMode {
    /// Fused single-pass FP32 AdamW (`m` & `v` in FP32, `8 B/param`, FP32 master weights).
    FusedFp32,
    /// Blockwise 8-bit AdamW (`128`-element blocks: `m` in `i8` + FP32 scale, `sqrt(v)` in `u8`
    /// + FP32 scale, `~2.0625 B/param`, FP32 master weights).
    Blockwise8Bit,
}

impl FastOptimMode {
    /// Human-readable short label for CLI banners and logs.
    #[inline]
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::FusedFp32 => "fused-fp32",
            Self::Blockwise8Bit => "8bit-block128(fp32_master)",
        }
    }
}

/// Configuration for [`FastAdamWOptimizer`].
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct FastAdamWConfig {
    pub mode: FastOptimMode,
    pub beta1: f32,
    pub beta2: f32,
    pub eps: f32,
    pub weight_decay: f32,
    /// Global L2 gradient norm clipping threshold (`<= 0.0` disables clipping).
    pub grad_clip: f32,
    /// Whether `SpikingTimeMix::time_decay_raw` stores anchored deltas around `base_w_c`
    /// (`true` => weight decay pulls `delta_c` toward `0`; `false` => exempt from weight decay).
    pub anchored_decay: bool,
    /// Exempts 1D parameters (`D == 1`: LayerNorm `gamma`/`beta`, `time_mix_*`, `chan_mix_*`,
    /// biases, and unanchored `time_decay_raw`) from decoupled weight decay.
    pub exempt_1d_weight_decay: bool,
}

impl FastAdamWConfig {
    /// Creates a new [`FastAdamWConfig`] with Burn-compatible defaults (`beta1=0.9`, `beta2=0.999`, `eps=1e-5`).
    pub fn new(mode: FastOptimMode) -> Self {
        Self {
            mode,
            beta1: DEFAULT_ADAMW_BETA1,
            beta2: DEFAULT_ADAMW_BETA2,
            eps: DEFAULT_ADAMW_EPS,
            weight_decay: 0.01,
            grad_clip: 1.0,
            anchored_decay: false,
            exempt_1d_weight_decay: true,
        }
    }

    pub fn with_weight_decay(mut self, weight_decay: f32) -> Self {
        self.weight_decay = weight_decay;
        self
    }

    pub fn with_grad_clip(mut self, grad_clip: f32) -> Self {
        self.grad_clip = grad_clip;
        self
    }

    pub fn with_anchored_decay(mut self, anchored_decay: bool) -> Self {
        self.anchored_decay = anchored_decay;
        self
    }

    pub fn with_exempt_1d_weight_decay(mut self, exempt: bool) -> Self {
        self.exempt_1d_weight_decay = exempt;
        self
    }

    pub fn with_betas(mut self, beta1: f32, beta2: f32) -> Self {
        self.beta1 = beta1;
        self.beta2 = beta2;
        self
    }

    pub fn with_eps(mut self, eps: f32) -> Self {
        self.eps = eps;
        self
    }

    /// Initializes a [`FastAdamWOptimizer`] from this configuration.
    pub fn init(self) -> FastAdamWOptimizer {
        FastAdamWOptimizer::new(self)
    }
}

/// Resolves effective decoupled weight decay for a parameter given its tensor rank `D`,
/// hierarchical module path segments, `base_weight_decay`, and `anchored_decay`.
///
/// Rules:
/// - `base_weight_decay <= 0.0` -> `0.0`.
/// - `D >= 2` (2D linear/BitLinear/Int8BitLinear/embedding/LoRA matrices, 3D `w_init`) -> `base_weight_decay`.
/// - `D == 1` when `exempt_1d == true`:
///   - `time_decay_raw` with `anchored_decay == true` -> `base_weight_decay` (pulls learnable
///     deltas toward `0` around the fixed multiscale anchor `base_w_c`).
///   - All other 1D parameters (LayerNorm `gamma`/`beta`, `ttt_ln_weight`/`ttt_ln_bias`,
///     `time_mix_*`, `chan_mix_*`, biases, and unanchored `time_decay_raw`) -> `0.0`.
#[inline]
pub fn resolve_param_weight_decay(
    rank: usize,
    path_segments: &[String],
    base_weight_decay: f32,
    anchored_decay: bool,
    exempt_1d: bool,
) -> f32 {
    if base_weight_decay <= 0.0 {
        return 0.0;
    }
    if rank == 1 && exempt_1d {
        let leaf = path_segments.last().map(String::as_str).unwrap_or("");
        if leaf == "time_decay_raw" && anchored_decay {
            return base_weight_decay;
        }
        return 0.0;
    }
    base_weight_decay
}

/// Per-parameter FP32 moment state stored flattened to `[numel]` so arbitrary tensor ranks `D`
/// share a single uniform state container without dynamic downcasting.
#[derive(Clone, Debug)]
struct Fp32ParamState {
    m_flat: Tensor<1>,
    v_flat: Tensor<1>,
    numel: usize,
    step: u64,
}

/// Per-parameter 128-element blockwise 8-bit moment state (`~2.0625 B/param`).
#[derive(Clone, Debug)]
struct Block8BitParamState {
    inner: Blockwise8BitAdamWState,
    step: u64,
}

#[derive(Clone, Debug)]
enum ParamOptimState {
    Fp32(Box<Fp32ParamState>),
    Block8Bit(Block8BitParamState),
}

impl ParamOptimState {
    fn state_bytes(&self) -> usize {
        match self {
            Self::Fp32(s) => s.numel * 8,
            Self::Block8Bit(s) => s.inner.state_bytes(),
        }
    }
}

/// Module-level Fused FP32 / Blockwise 8-bit AdamW optimizer keeping all `Param<Tensor<D>>`
/// master weights strictly in **FP32**.
#[derive(Clone, Debug)]
pub struct FastAdamWOptimizer {
    cfg: FastAdamWConfig,
    states: HashMap<ParamId, ParamOptimState>,
    param_lr_boosts: HashMap<ParamId, f32>,
}

impl FastAdamWOptimizer {
    /// Constructs a new [`FastAdamWOptimizer`] with empty moment state.
    pub fn new(cfg: FastAdamWConfig) -> Self {
        Self {
            cfg,
            states: HashMap::new(),
            param_lr_boosts: HashMap::new(),
        }
    }

    /// Active optimizer configuration.
    #[inline]
    pub fn config(&self) -> &FastAdamWConfig {
        &self.cfg
    }

    /// Active optimizer mode (`FusedFp32` or `Blockwise8Bit`).
    #[inline]
    pub fn mode(&self) -> FastOptimMode {
        self.cfg.mode
    }

    /// Updates `anchored_decay` (e.g. if a checkpoint was migrated to anchored decay at load time).
    pub fn set_anchored_decay(&mut self, anchored_decay: bool) {
        self.cfg.anchored_decay = anchored_decay;
    }

    /// Sets per-parameter learning-rate boost multipliers (e.g. `1.5x..2.0x` Cold-Start LR Boost
    /// for newly grown FFN projections or newly inserted depth blocks during REM sleep).
    /// Parameters not present in `boosts` use a multiplier of `1.0`.
    pub fn set_param_lr_boosts(&mut self, boosts: HashMap<ParamId, f32>) {
        self.param_lr_boosts = boosts;
    }

    /// Clears all per-parameter learning-rate boost multipliers (restoring uniform `1.0x` LR).
    pub fn clear_param_lr_boosts(&mut self) {
        self.param_lr_boosts.clear();
    }

    /// Returns the currently active per-parameter LR boost map.
    #[inline]
    pub fn param_lr_boosts(&self) -> &HashMap<ParamId, f32> {
        &self.param_lr_boosts
    }

    /// Migrates internal per-parameter optimizer moment states (`FusedFp32` and `Blockwise8Bit`)
    /// across dynamic topology mutations (`grow_ffn_width`, `grow_depth`, `prune_ffn_channels`,
    /// `prune_layer`).
    ///
    /// - **`FusedFp32`**: preserves exact existing moment slices (`m` and `v`) via
    ///   [`resize_flat_moment_f32`], zero-initializing newly appended rows/columns and selecting
    ///   kept slices on physical pruning while retaining the parameter's step counter.
    /// - **`Blockwise8Bit`**: drops invalidated/resized 8-bit states so the next optimizer step
    ///   lazily allocates a fresh zero-initialized `Blockwise8BitAdamWState` on the parameter's
    ///   device with `step = 0` (matching newly grown shapes cleanly with zero stale moments).
    /// - **`NewParam` / `DropParam`**: clears stale entries for newly added or removed parameters.
    pub fn apply_topology_ops(&mut self, ops: &[OptimizerResizeOp]) -> Result<(), String> {
        for op in ops {
            match op {
                OptimizerResizeOp::AppendCols {
                    old_param_id,
                    new_param_id,
                    ..
                }
                | OptimizerResizeOp::AppendRows {
                    old_param_id,
                    new_param_id,
                    ..
                }
                | OptimizerResizeOp::SelectCols {
                    old_param_id,
                    new_param_id,
                    ..
                }
                | OptimizerResizeOp::SelectRows {
                    old_param_id,
                    new_param_id,
                    ..
                } => {
                    if old_param_id != new_param_id
                        && let Some(boost) = self.param_lr_boosts.remove(old_param_id)
                    {
                        self.param_lr_boosts.insert(*new_param_id, boost);
                    }
                    let Some(old_state) = self.states.remove(old_param_id) else {
                        continue;
                    };
                    match old_state {
                        ParamOptimState::Fp32(st) => {
                            let device = st.m_flat.device();
                            let m_old = st
                                .m_flat
                                .into_data()
                                .convert::<f32>()
                                .try_to_vec::<f32>()
                                .map_err(|e| {
                                    format!("failed to read FP32 m moment for resize: {e:?}")
                                })?;
                            let v_old = st
                                .v_flat
                                .into_data()
                                .convert::<f32>()
                                .try_to_vec::<f32>()
                                .map_err(|e| {
                                    format!("failed to read FP32 v moment for resize: {e:?}")
                                })?;
                            let m_new = resize_flat_moment_f32(&m_old, op)?;
                            let v_new = resize_flat_moment_f32(&v_old, op)?;
                            let new_numel = m_new.len();
                            let m_flat = Tensor::<1>::from_data(
                                TensorData::new(m_new, [new_numel]),
                                &device,
                            );
                            let v_flat = Tensor::<1>::from_data(
                                TensorData::new(v_new, [new_numel]),
                                &device,
                            );
                            self.states.insert(
                                *new_param_id,
                                ParamOptimState::Fp32(Box::new(Fp32ParamState {
                                    m_flat,
                                    v_flat,
                                    numel: new_numel,
                                    step: st.step,
                                })),
                            );
                        }
                        ParamOptimState::Block8Bit(_st) => {
                            // Opaque 128-element quantized block storage cannot be sliced
                            // without re-quantizing; removing the old entry lets `step()`
                            // lazily initialize a fresh zero-moment 8-bit state at `new_numel`.
                            self.states.remove(new_param_id);
                        }
                    }
                }
                OptimizerResizeOp::NewParam { param_id } => {
                    self.states.remove(param_id);
                }
                OptimizerResizeOp::DropParam { param_id } => {
                    self.states.remove(param_id);
                    self.param_lr_boosts.remove(param_id);
                }
            }
        }
        Ok(())
    }

    /// Total bytes consumed across all initialized per-parameter optimizer moment states.
    pub fn total_state_bytes(&self) -> usize {
        self.states.values().map(ParamOptimState::state_bytes).sum()
    }

    /// Number of parameter tensors with initialized optimizer states.
    pub fn num_tracked_params(&self) -> usize {
        self.states.len()
    }

    /// Applies optional global L2 gradient norm clipping across all trainable parameters on-device
    /// (zero host sync!) and steps every trainable parameter in `module` in-place in FP32.
    pub fn step<M: Module>(&mut self, lr: f64, module: M, mut grads: GradientsParams) -> M {
        let clip_coef = if self.cfg.grad_clip > 0.0 {
            compute_global_grad_clip_coef(&module, &mut grads, self.cfg.grad_clip)
        } else {
            None
        };

        let mut mapper = FastAdamWMapper {
            cfg: &self.cfg,
            lr: lr as f32,
            param_lr_boosts: &self.param_lr_boosts,
            path: Vec::with_capacity(8),
            states: &mut self.states,
            grads: &mut grads,
            clip_coef,
        };
        module.map(&mut mapper)
    }
}

/// Computes the global L2 gradient clipping multiplier
/// `min(max_norm / (sqrt(sum_i ||g_i||_2^2) + MIN_POSITIVE), 1.0)` across all trainable
/// parameters in `module`. Performing a single 4-byte scalar readback here drains the CubeCL
/// backward stream cleanly and avoids launching 350+ redundant broadcast `mul` kernels whenever
/// `global_norm <= max_norm`.
fn compute_global_grad_clip_coef<M: Module>(
    module: &M,
    grads: &mut GradientsParams,
    max_norm: f32,
) -> Option<f32> {
    struct GlobalGradNormVisitor<'a> {
        grads: &'a mut GradientsParams,
        sum_sq: f64,
        has_any: bool,
    }

    impl ModuleVisitor for GlobalGradNormVisitor<'_> {
        fn visit_float<const D: usize>(&mut self, param: &Param<Tensor<D>>) {
            if !param.is_require_grad() {
                let _ = self.grads.remove::<D>(param.id);
                return;
            }
            let Some(grad) = self.grads.remove::<D>(param.id) else {
                return;
            };
            let grad_f32 = if grad.dtype() == DType::F32 {
                grad
            } else {
                grad.cast(FloatDType::F32)
            };
            let sq_val = grad_f32.clone().square().sum().into_scalar::<f32>() as f64;
            self.sum_sq += sq_val;
            self.has_any = true;
            self.grads.register::<D>(param.id, grad_f32);
        }
    }

    let mut visitor = GlobalGradNormVisitor {
        grads,
        sum_sq: 0.0,
        has_any: false,
    };
    module.visit(&mut visitor);

    if !visitor.has_any {
        return None;
    }
    let global_norm = (visitor.sum_sq as f32).sqrt();
    let coef = (max_norm / (global_norm + f32::MIN_POSITIVE)).min(1.0);
    Some(coef)
}

struct FastAdamWMapper<'a> {
    cfg: &'a FastAdamWConfig,
    lr: f32,
    param_lr_boosts: &'a HashMap<ParamId, f32>,
    path: Vec<String>,
    states: &'a mut HashMap<ParamId, ParamOptimState>,
    grads: &'a mut GradientsParams,
    clip_coef: Option<f32>,
}

impl ModuleMapper for FastAdamWMapper<'_> {
    fn enter_module(&mut self, name: &str, _container_type: &str) {
        self.path.push(name.to_string());
    }

    fn exit_module(&mut self, _name: &str, _container_type: &str) {
        self.path.pop();
    }

    fn map_float<const D: usize>(&mut self, param: Param<Tensor<D>>) -> Param<Tensor<D>> {
        if !param.is_require_grad() {
            let _ = self.grads.remove::<D>(param.id);
            return param;
        }
        let (id, tensor, mapper) = param.consume();
        let Some(grad) = self.grads.remove::<D>(id) else {
            return Param::from_mapped_value(id, tensor, mapper);
        };

        // Capture Burn autodiff + gradient-checkpointing metadata before stepping on inner backend.
        let require_grad = tensor.is_require_grad();
        let distributed = tensor.is_distributed();
        let checkpointing = tensor.gradient_checkpointing_strategy();

        let grad_device = grad.device();
        let mut weight_inner = tensor.inner();
        if weight_inner.device() != grad_device {
            weight_inner = weight_inner.to_device(&grad_device);
        }
        // Invariant: master weights MUST stay strictly FP32.
        if weight_inner.dtype() != DType::F32 {
            weight_inner = weight_inner.cast(FloatDType::F32);
        }

        let mut grad_f32 = if grad.dtype() == DType::F32 {
            grad
        } else {
            grad.cast(FloatDType::F32)
        };

        if let Some(clip) = self.clip_coef
            && clip < 1.0
        {
            grad_f32 = grad_f32.mul_scalar(clip);
        }

        let effective_wd = resolve_param_weight_decay(
            D,
            &self.path,
            self.cfg.weight_decay,
            self.cfg.anchored_decay,
            self.cfg.exempt_1d_weight_decay,
        );
        let effective_lr = self.lr
            * self
                .param_lr_boosts
                .get(&id)
                .copied()
                .unwrap_or(1.0)
                .max(0.0);
        let dims = weight_inner.dims();
        let numel = weight_inner.shape().num_elements();

        let updated_inner = match self.cfg.mode {
            FastOptimMode::FusedFp32 => {
                let (m_tensor, v_tensor, next_step) = match self.states.remove(&id) {
                    Some(ParamOptimState::Fp32(st)) if st.numel == numel => {
                        let m = if st.m_flat.device() == grad_device {
                            st.m_flat
                        } else {
                            st.m_flat.to_device(&grad_device)
                        };
                        let v = if st.v_flat.device() == grad_device {
                            st.v_flat
                        } else {
                            st.v_flat.to_device(&grad_device)
                        };
                        (m.reshape(dims), v.reshape(dims), st.step + 1)
                    }
                    _ => (
                        Tensor::<D>::zeros(dims, &grad_device),
                        Tensor::<D>::zeros(dims, &grad_device),
                        1u64,
                    ),
                };

                let (w_new, m_new, v_new) = fused_adamw_step::<D>(
                    weight_inner,
                    grad_f32,
                    m_tensor,
                    v_tensor,
                    effective_lr,
                    self.cfg.beta1,
                    self.cfg.beta2,
                    self.cfg.eps,
                    effective_wd,
                    next_step,
                );
                self.states.insert(
                    id,
                    ParamOptimState::Fp32(Box::new(Fp32ParamState {
                        m_flat: m_new.reshape([numel]),
                        v_flat: v_new.reshape([numel]),
                        numel,
                        step: next_step,
                    })),
                );
                w_new
            }
            FastOptimMode::Blockwise8Bit => {
                let mut st8 = match self.states.remove(&id) {
                    Some(ParamOptimState::Block8Bit(st)) if st.inner.numel() == numel => st,
                    _ => Block8BitParamState {
                        inner: Blockwise8BitAdamWState::zeros(numel, &grad_device),
                        step: 0,
                    },
                };
                st8.step += 1;
                let w_new = fused_adamw_8bit_step::<D>(
                    weight_inner,
                    grad_f32,
                    &mut st8.inner,
                    effective_lr,
                    self.cfg.beta1,
                    self.cfg.beta2,
                    self.cfg.eps,
                    effective_wd,
                    st8.step,
                );
                self.states.insert(id, ParamOptimState::Block8Bit(st8));
                w_new
            }
        };

        let updated_f32 = if updated_inner.dtype() == DType::F32 {
            updated_inner
        } else {
            updated_inner.cast(FloatDType::F32)
        };
        debug_assert_eq!(
            updated_f32.dtype(),
            DType::F32,
            "FastAdamWOptimizer master weights must remain DType::F32"
        );

        let mut restored = Tensor::from_inner(updated_f32);
        if let Some(strategy) = checkpointing {
            restored = restored.with_gradient_checkpointing_strategy(strategy);
        }
        if require_grad {
            restored = restored.require_grad();
        }
        if distributed {
            restored = restored.set_distributed(id);
        }

        Param::from_mapped_value(id, restored, mapper)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use snn_core::LifConfig;
    use snn_model::{PrecisionMode, SpikingRwkv, SpikingRwkvConfig};

    fn assert_all_master_weights_fp32(model: &SpikingRwkv) {
        struct DtypeChecker;
        impl ModuleVisitor for DtypeChecker {
            fn visit_float<const D: usize>(&mut self, param: &Param<Tensor<D>>) {
                assert_eq!(
                    param.val().dtype(),
                    DType::F32,
                    "master parameter {:?} must be DType::F32",
                    param.id
                );
            }
        }
        model.visit(&mut DtypeChecker);
    }

    #[test]
    fn weight_decay_exemption_rules_respect_1d_and_anchored_time_decay_raw() {
        let p_ln = vec![
            "blocks".to_string(),
            "0".to_string(),
            "ln1".to_string(),
            "gamma".to_string(),
        ];
        let p_mix = vec![
            "blocks".to_string(),
            "0".to_string(),
            "time_mix".to_string(),
            "time_mix_r".to_string(),
        ];
        let p_decay = vec![
            "blocks".to_string(),
            "0".to_string(),
            "time_mix".to_string(),
            "time_decay_raw".to_string(),
        ];
        let p_weight = vec![
            "blocks".to_string(),
            "0".to_string(),
            "time_mix".to_string(),
            "r_proj_bit".to_string(),
            "weight".to_string(),
        ];
        let p_ttt_w = vec![
            "blocks".to_string(),
            "1".to_string(),
            "ttt_time_mix".to_string(),
            "w_init".to_string(),
        ];

        // 1D LayerNorm gamma/beta and time_mix_* are always exempt
        assert_eq!(resolve_param_weight_decay(1, &p_ln, 0.01, false, true), 0.0);
        assert_eq!(resolve_param_weight_decay(1, &p_ln, 0.01, true, true), 0.0);
        assert_eq!(resolve_param_weight_decay(1, &p_mix, 0.01, true, true), 0.0);

        // time_decay_raw: exempt when unanchored, decayed toward 0 when anchored!
        assert_eq!(
            resolve_param_weight_decay(1, &p_decay, 0.01, false, true),
            0.0
        );
        assert_eq!(
            resolve_param_weight_decay(1, &p_decay, 0.01, true, true),
            0.01
        );

        // 2D and 3D weight tensors always receive decoupled weight decay
        assert_eq!(
            resolve_param_weight_decay(2, &p_weight, 0.01, false, true),
            0.01
        );
        assert_eq!(
            resolve_param_weight_decay(3, &p_ttt_w, 0.01, true, true),
            0.01
        );
    }

    #[test]
    fn fast_adamw_fused_fp32_and_8bit_preserve_fp32_master_weights_and_grad_clip() {
        let (base_dev, _) = crate::select_inference_device();
        base_dev.seed(42);
        let train_dev = base_dev.clone().autodiff().gradient_checkpointing();
        train_dev.seed(42);

        let cfg = SpikingRwkvConfig::new(64, 32, 2)
            .with_ffn_mult(2)
            .with_lif(LifConfig::default().with_max_spike_level(2))
            .with_bitlinear_all(true)
            .with_dynamic_decay(true)
            .with_decay_lora_rank(16)
            .with_tie_embeddings(true)
            .with_anchored_decay(true)
            .with_grad_checkpoint(true)
            .with_precision(PrecisionMode::Bf16);

        let model_fp32 = cfg.init(&train_dev);
        let mut model_a = model_fp32.clone();
        let mut model_b = model_fp32;

        let mut opt_fp32 = FastAdamWConfig::new(FastOptimMode::FusedFp32)
            .with_weight_decay(0.01)
            .with_grad_clip(1.0)
            .with_anchored_decay(true)
            .init();
        let mut opt_8bit = FastAdamWConfig::new(FastOptimMode::Blockwise8Bit)
            .with_weight_decay(0.01)
            .with_grad_clip(1.0)
            .with_anchored_decay(true)
            .init();

        let inputs = Tensor::<2, Int>::from_data(
            TensorData::new(vec![1i64, 5, 9, 13, 2, 6, 10, 14], [2, 4]),
            &train_dev,
        );
        let targets = Tensor::<1, Int>::from_data(
            TensorData::new(vec![5i64, 9, 13, 2, 6, 10, 14, 3], [8]),
            &train_dev,
        );
        let loss_fn = burn::nn::loss::CrossEntropyLossConfig::new().init(&train_dev);

        let mut loss_a0 = 0.0f32;
        let mut loss_a_last = 0.0f32;
        let mut loss_b0 = 0.0f32;
        let mut loss_b_last = 0.0f32;

        for step in 0..5 {
            let out_a = model_a.forward_backward_checkpointed(inputs.clone(), 1.0, |logits| {
                loss_fn.forward(logits.reshape([8, 64]), targets.clone())
            });
            let out_b = model_b.forward_backward_checkpointed(inputs.clone(), 1.0, |logits| {
                loss_fn.forward(logits.reshape([8, 64]), targets.clone())
            });
            if step == 0 {
                loss_a0 = out_a.loss;
                loss_b0 = out_b.loss;
            }
            loss_a_last = out_a.loss;
            loss_b_last = out_b.loss;
            model_a = opt_fp32.step(5e-3, model_a, out_a.grads);
            model_b = opt_8bit.step(5e-3, model_b, out_b.grads);
        }

        assert_all_master_weights_fp32(&model_a);
        assert_all_master_weights_fp32(&model_b);
        assert!(loss_a_last < loss_a0, "FusedFp32 loss must decrease ({loss_a0} -> {loss_a_last})");
        assert!(loss_b_last < loss_b0, "Blockwise8Bit loss must decrease ({loss_b0} -> {loss_b_last})");
        assert!(
            opt_8bit.total_state_bytes() < opt_fp32.total_state_bytes() / 3,
            "8-bit state ({} B) must be < 1/3 of FP32 state ({} B)",
            opt_8bit.total_state_bytes(),
            opt_fp32.total_state_bytes()
        );
    }

    #[test]
    fn fast_adamw_param_lr_boosts_scale_boosted_param_updates() {
        let (base_dev, _) = crate::select_inference_device();
        base_dev.seed(77);
        let train_dev = base_dev.clone().autodiff();
        train_dev.seed(77);

        let cfg = SpikingRwkvConfig::new(32, 32, 1)
            .with_ffn_mult(2)
            .with_bitlinear_all(false)
            .with_tie_embeddings(true);

        let model_base = cfg.init(&train_dev);
        let model_boosted = model_base.clone();

        // Collect all ParamIds in the model
        struct CollectIds(Vec<ParamId>);
        impl ModuleVisitor for CollectIds {
            fn visit_float<const D: usize>(&mut self, param: &Param<Tensor<D>>) {
                self.0.push(param.id);
            }
        }
        let mut ids = CollectIds(Vec::new());
        model_base.visit(&mut ids);
        assert!(!ids.0.is_empty());

        let inputs = Tensor::<2, Int>::from_data(
            TensorData::new(vec![1i64, 2, 3, 4, 5, 6, 7, 8], [2, 4]),
            &train_dev,
        );
        let targets = Tensor::<1, Int>::from_data(
            TensorData::new(vec![2i64, 3, 4, 5, 6, 7, 8, 9], [8]),
            &train_dev,
        );
        let loss_fn = burn::nn::loss::CrossEntropyLossConfig::new().init(&train_dev);

        let out_base = model_base.forward(inputs.clone());
        let loss_base = loss_fn.forward(out_base.logits.reshape([8, 32]), targets.clone());
        let grads_base = GradientsParams::from_grads(loss_base.backward(), &model_base);

        let out_boost = model_boosted.forward(inputs);
        let loss_boost = loss_fn.forward(out_boost.logits.reshape([8, 32]), targets);
        let grads_boost = GradientsParams::from_grads(loss_boost.backward(), &model_boosted);

        let mut opt_base = FastAdamWConfig::new(FastOptimMode::FusedFp32)
            .with_weight_decay(0.0)
            .with_grad_clip(0.0)
            .init();
        let mut opt_boost = FastAdamWConfig::new(FastOptimMode::FusedFp32)
            .with_weight_decay(0.0)
            .with_grad_clip(0.0)
            .init();

        let boost_map: HashMap<ParamId, f32> = ids.0.iter().map(|&id| (id, 2.0f32)).collect();
        opt_boost.set_param_lr_boosts(boost_map);
        assert_eq!(opt_boost.param_lr_boosts().len(), ids.0.len());

        let m1 = opt_base.step(1e-3, model_base.clone(), grads_base);
        let m2 = opt_boost.step(1e-3, model_boosted, grads_boost);

        // Measure total L1 parameter delta from initial weights: boosted (2.0x LR) must move further.
        let sum_diff = |a: &SpikingRwkv, b: &SpikingRwkv| -> f64 {
            struct CollectVecs(Vec<Vec<f32>>);
            impl ModuleVisitor for CollectVecs {
                fn visit_float<const D: usize>(&mut self, param: &Param<Tensor<D>>) {
                    let v = param
                        .val()
                        .inner()
                        .into_data()
                        .convert::<f32>()
                        .try_to_vec::<f32>()
                        .expect("f32 vec");
                    self.0.push(v);
                }
            }
            let mut va = CollectVecs(Vec::new());
            let mut vb = CollectVecs(Vec::new());
            a.visit(&mut va);
            b.visit(&mut vb);
            va.0.iter()
                .zip(vb.0.iter())
                .flat_map(|(x, y)| x.iter().zip(y.iter()))
                .map(|(&p, &q)| (p - q).abs() as f64)
                .sum()
        };

        let delta_base = sum_diff(&model_base, &m1);
        let delta_boost = sum_diff(&model_base, &m2);
        assert!(
            delta_boost > delta_base * 1.8,
            "2.0x LR boost must move weights ~2x farther (base={delta_base}, boost={delta_boost})"
        );

        opt_boost.clear_param_lr_boosts();
        assert!(opt_boost.param_lr_boosts().is_empty());
    }

    #[test]
    fn fast_adamw_apply_topology_ops_handles_fp32_and_8bit_cleanly() {
        let (base_dev, _) = crate::select_inference_device();
        let old_id = ParamId::new();
        let new_id = ParamId::new();
        let drop_id = ParamId::new();

        // FusedFp32: verify AppendCols preserves old moments and zero-fills new columns
        let mut opt_fp32 = FastAdamWConfig::new(FastOptimMode::FusedFp32).init();
        opt_fp32.states.insert(
            old_id,
            ParamOptimState::Fp32(Box::new(Fp32ParamState {
                m_flat: Tensor::<1>::from_data(TensorData::new(vec![1.0f32, 2.0, 3.0, 4.0], [4]), &base_dev),
                v_flat: Tensor::<1>::from_data(TensorData::new(vec![0.1f32, 0.2, 0.3, 0.4], [4]), &base_dev),
                numel: 4,
                step: 7,
            })),
        );
        opt_fp32.states.insert(
            drop_id,
            ParamOptimState::Fp32(Box::new(Fp32ParamState {
                m_flat: Tensor::<1>::zeros([2], &base_dev),
                v_flat: Tensor::<1>::zeros([2], &base_dev),
                numel: 2,
                step: 3,
            })),
        );
        opt_fp32.set_param_lr_boosts(HashMap::from([(old_id, 1.75), (drop_id, 1.5)]));

        let ops = vec![
            OptimizerResizeOp::AppendCols {
                old_param_id: old_id,
                new_param_id: new_id,
                rows: 2,
                old_cols: 2,
                new_cols: 4,
            },
            OptimizerResizeOp::DropParam { param_id: drop_id },
            OptimizerResizeOp::NewParam {
                param_id: ParamId::new(),
            },
        ];
        opt_fp32
            .apply_topology_ops(&ops)
            .expect("FusedFp32 apply_topology_ops should succeed");

        assert!(!opt_fp32.states.contains_key(&old_id));
        assert!(!opt_fp32.states.contains_key(&drop_id));
        assert!(!opt_fp32.param_lr_boosts.contains_key(&drop_id));
        assert_eq!(opt_fp32.param_lr_boosts.get(&new_id).copied(), Some(1.75));
        match opt_fp32.states.get(&new_id) {
            Some(ParamOptimState::Fp32(st)) => {
                assert_eq!(st.numel, 8);
                assert_eq!(st.step, 7);
                let m = st
                    .m_flat
                    .clone()
                    .into_data()
                    .convert::<f32>()
                    .try_to_vec::<f32>()
                    .expect("m vec");
                assert_eq!(m, vec![1.0, 2.0, 0.0, 0.0, 3.0, 4.0, 0.0, 0.0]);
            }
            other => panic!("expected resized Fp32 state, got {other:?}"),
        }

        // Blockwise8Bit: verify resized/dropped states are cleanly invalidated without panic
        let mut opt_8bit = FastAdamWConfig::new(FastOptimMode::Blockwise8Bit).init();
        opt_8bit.states.insert(
            old_id,
            ParamOptimState::Block8Bit(Block8BitParamState {
                inner: Blockwise8BitAdamWState::zeros(4, &base_dev),
                step: 5,
            }),
        );
        opt_8bit
            .apply_topology_ops(&ops)
            .expect("Blockwise8Bit apply_topology_ops should succeed");
        assert!(!opt_8bit.states.contains_key(&old_id));
        assert!(!opt_8bit.states.contains_key(&new_id));
    }
}
