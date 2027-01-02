//! Fused FP32 AdamW and Blockwise 8-bit AdamW (`--optim-8bit`) optimizer wrappers
//! preserving FP32 master weights and existing weight-decay exclusion rules.
//!
//! Owned exclusively by Worker 4 (`@cli-ddp-bench`).

use std::collections::HashMap;

use burn::module::{Module, ModuleMapper, ModuleVisitor, Param, ParamId};
use burn::optim::GradientsParams;
use burn::prelude::*;
use burn::tensor::{DType, FloatDType, bf16};
use snn_kernels::train_fast::{
    BITLINEAR_GAMMA_EPS, Blockwise8BitAdamWState, OPTIM_8BIT_BLOCK_SIZE,
    compute_ternary_flip_rate_cpu, fused_adamw_8bit_step, fused_adamw_bf16_sr_step_cpu,
    fused_adamw_step, fused_adamw_step_cpu, newton_schulz_orthogonalize_2d_cpu,
    stochastic_round_f32_to_bf16_cpu,
};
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
    /// A-1: Keeps optimizer moment buffers (`m`, `v`) in host RAM (`Vec<f32>` or host 8-bit
    /// blocks) rather than device `Tensor`s (`--optim-cpu-offload`), yielding zero persistent
    /// optimizer VRAM.
    pub cpu_offload: bool,
    /// A-2: Applies BF16 + Stochastic Rounding to 2D linear master weights (`--master-bf16-sr`),
    /// preserving unbiased expectation `E[SR(w')] == w'` while keeping 1D params in exact FP32.
    pub master_bf16_sr: bool,
    /// C-3: Applies Muon quintic Newton-Schulz orthogonalization to 2D hidden linear weight
    /// updates (`--optim-muon`), keeping 1D params, embeddings, and LM head on AdamW.
    pub use_muon: bool,
    /// C-3: Ternary sign flip-rate dampening threshold (`--flip-dampen-thresh`, `<= 0.0` disables).
    /// When active, tracks per-parameter ternary sign `flip_rate` and dampens a 2D linear layer's
    /// effective LR by `0.5x` if its `flip_rate > flip_dampen_thresh`.
    pub flip_dampen_thresh: f32,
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
            cpu_offload: false,
            master_bf16_sr: false,
            use_muon: false,
            flip_dampen_thresh: 0.0,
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

    pub fn with_cpu_offload(mut self, cpu_offload: bool) -> Self {
        self.cpu_offload = cpu_offload;
        self
    }

    pub fn with_master_bf16_sr(mut self, master_bf16_sr: bool) -> Self {
        self.master_bf16_sr = master_bf16_sr;
        self
    }

    pub fn with_muon(mut self, use_muon: bool) -> Self {
        self.use_muon = use_muon;
        self
    }

    pub fn with_flip_dampen_thresh(mut self, flip_dampen_thresh: f32) -> Self {
        self.flip_dampen_thresh = flip_dampen_thresh;
        self
    }

    /// Initializes a [`FastAdamWOptimizer`] from this configuration.
    pub fn init(self) -> FastAdamWOptimizer {
        FastAdamWOptimizer::new(self)
    }
}

/// Returns `true` when a parameter is eligible for Muon 2D Newton-Schulz orthogonalization:
/// 2D hidden linear matrices (`rank == 2`, `rows >= 2 && cols >= 2`), exempting 1D parameters,
/// embeddings (`embed`), and LM head (`lm_head`) which remain on AdamW.
#[inline]
pub fn is_muon_eligible_param(rank: usize, dims: &[usize], path_segments: &[String]) -> bool {
    if rank != 2 || dims.len() != 2 || dims[0] < 2 || dims[1] < 2 {
        return false;
    }
    !path_segments
        .iter()
        .any(|seg| matches!(seg.as_str(), "embed" | "embedding" | "lm_head"))
}

/// Resolves effective decoupled weight decay for a parameter given its tensor rank `D`,
/// hierarchical module path segments, `base_weight_decay`, and `anchored_decay`.
///
/// Rules:
/// - `base_weight_decay <= 0.0` -> `0.0`.
/// - `D >= 2` (2D linear/BitLinear/Int8BitLinear/embedding/LoRA matrices) -> `base_weight_decay`.
/// - `D == 1` when `exempt_1d == true`:
///   - `time_decay_raw` with `anchored_decay == true` -> `base_weight_decay` (pulls learnable
///     deltas toward `0` around the fixed multiscale anchor `base_w_c`).
///   - All other 1D parameters (LayerNorm `gamma`/`beta`, `time_mix_*`, `chan_mix_*`,
///     biases, and unanchored `time_decay_raw`) -> `0.0`.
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

/// Per-parameter Host-RAM FP32 moment state (`--optim-cpu-offload`): zero device VRAM.
#[derive(Clone, Debug)]
struct HostFp32ParamState {
    m: Vec<f32>,
    v: Vec<f32>,
    step: u64,
}

/// Per-parameter Host-RAM 128-element blockwise 8-bit moment state
/// (`--optim-cpu-offload --optim-8bit`): zero device VRAM and `~2.0625 B/param` in host RAM.
#[derive(Clone, Debug)]
struct HostBlock8BitParamState {
    m_i8: Vec<i8>,
    scale_m: Vec<f32>,
    v_sqrt_u8: Vec<u8>,
    scale_v: Vec<f32>,
    numel: usize,
    step: u64,
}

impl HostBlock8BitParamState {
    fn zeros(numel: usize) -> Self {
        let num_blocks = numel.div_ceil(OPTIM_8BIT_BLOCK_SIZE);
        let padded = num_blocks * OPTIM_8BIT_BLOCK_SIZE;
        Self {
            m_i8: vec![0i8; padded],
            scale_m: vec![0.0f32; num_blocks],
            v_sqrt_u8: vec![0u8; padded],
            scale_v: vec![0.0f32; num_blocks],
            numel,
            step: 0,
        }
    }

    fn state_bytes(&self) -> usize {
        self.m_i8.len()
            + self.v_sqrt_u8.len()
            + (self.scale_m.len() + self.scale_v.len()) * std::mem::size_of::<f32>()
    }
}

#[allow(clippy::too_many_arguments)]
fn step_host_adamw_8bit_cpu(
    weight: &mut [f32],
    grad: &[f32],
    st: &mut HostBlock8BitParamState,
    lr: f32,
    beta1: f32,
    beta2: f32,
    eps: f32,
    weight_decay: f32,
    step: u64,
) {
    let numel = weight.len();
    assert_eq!(grad.len(), numel);
    assert_eq!(st.numel, numel);
    if numel == 0 {
        return;
    }

    let t = step.max(1) as f64;
    let bc1 = (1.0_f64 - (beta1 as f64).powf(t)).max(1e-30) as f32;
    let bc2 = (1.0_f64 - (beta2 as f64).powf(t)).max(1e-30) as f32;
    let inv_bc1 = 1.0_f32 / bc1;
    let inv_bc2 = 1.0_f32 / bc2;
    let decay_factor = 1.0_f32 - lr * weight_decay;
    let one_minus_b1 = 1.0_f32 - beta1;
    let one_minus_b2 = 1.0_f32 - beta2;

    let num_blocks = st.scale_m.len();
    let mut block_m = [0.0_f32; OPTIM_8BIT_BLOCK_SIZE];
    let mut block_sqrt_v = [0.0_f32; OPTIM_8BIT_BLOCK_SIZE];

    for b in 0..num_blocks {
        let base = b * OPTIM_8BIT_BLOCK_SIZE;
        let end = (base + OPTIM_8BIT_BLOCK_SIZE).min(numel);
        let count = end - base;

        let sm_old = st.scale_m[b];
        let sv_old = st.scale_v[b];
        let mut max_abs_m = 0.0_f32;
        let mut max_sqrt_v = 0.0_f32;

        for lane in 0..count {
            let idx = base + lane;
            let m_old = (st.m_i8[idx] as f32) * sm_old;
            let sqrt_v_old = (st.v_sqrt_u8[idx] as f32) * sv_old;
            let v_old = sqrt_v_old * sqrt_v_old;

            let g = grad[idx];
            let m_new = beta1 * m_old + one_minus_b1 * g;
            let v_new = (beta2 * v_old + one_minus_b2 * (g * g)).max(0.0_f32);
            let sqrt_v_new = v_new.sqrt();

            let m_hat = m_new * inv_bc1;
            let v_hat = v_new * inv_bc2;
            weight[idx] = weight[idx] * decay_factor - lr * (m_hat / (v_hat.sqrt() + eps));

            block_m[lane] = m_new;
            block_sqrt_v[lane] = sqrt_v_new;
            max_abs_m = max_abs_m.max(m_new.abs());
            max_sqrt_v = max_sqrt_v.max(sqrt_v_new);
        }

        st.scale_m[b] = max_abs_m / 127.0_f32;
        st.scale_v[b] = max_sqrt_v / 255.0_f32;

        for lane in 0..count {
            let idx = base + lane;
            st.m_i8[idx] = if max_abs_m > 0.0_f32 {
                ((block_m[lane] / max_abs_m) * 127.0_f32)
                    .round()
                    .clamp(-127.0_f32, 127.0_f32) as i8
            } else {
                0
            };
            st.v_sqrt_u8[idx] = if max_sqrt_v > 0.0_f32 {
                ((block_sqrt_v[lane] / max_sqrt_v) * 255.0_f32)
                    .round()
                    .clamp(0.0_f32, 255.0_f32) as u8
            } else {
                0
            };
        }
    }
}

/// Default Newton-Schulz quintic iteration count for Muon 2D orthogonalization.
pub const DEFAULT_MUON_NS_STEPS: usize = 5;

/// Deterministic stateless PRNG seed derived from `(global_step, param_ordinal)` so all DDP ranks
/// generate identical stochastic rounding noise without depending on per-thread random `ParamId`s.
#[inline]
fn sr_step_seed(global_step: u64, param_ordinal: u64) -> u64 {
    let mut x = global_step
        .wrapping_mul(0x9E37_79B9_7F4A_7C15)
        .wrapping_add(param_ordinal.wrapping_mul(0xBF58_476D_1CE4_E5B9))
        ^ 0x94D0_49BB_1331_11EB;
    x = (x ^ (x >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
    x = (x ^ (x >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
    x ^ (x >> 31)
}

/// Per-parameter device-resident Muon momentum state (`4 B/param`, first moment only).
#[derive(Clone, Debug)]
struct MuonParamState {
    m_flat: Tensor<1>,
    numel: usize,
    step: u64,
}

/// Per-parameter Host-RAM Muon momentum state (`--optim-muon --optim-cpu-offload`: zero device VRAM).
#[derive(Clone, Debug)]
struct HostMuonParamState {
    m: Vec<f32>,
    step: u64,
}

#[derive(Clone, Debug)]
enum ParamOptimState {
    Fp32(Box<Fp32ParamState>),
    Block8Bit(Block8BitParamState),
    HostFp32(Box<HostFp32ParamState>),
    HostBlock8Bit(Box<HostBlock8BitParamState>),
    Muon(Box<MuonParamState>),
    HostMuon(Box<HostMuonParamState>),
}

impl ParamOptimState {
    fn state_bytes(&self) -> usize {
        match self {
            Self::Fp32(s) => s.numel * 8,
            Self::Block8Bit(s) => s.inner.state_bytes(),
            Self::HostFp32(s) => (s.m.len() + s.v.len()) * std::mem::size_of::<f32>(),
            Self::HostBlock8Bit(s) => s.state_bytes(),
            Self::Muon(s) => s.numel * std::mem::size_of::<f32>(),
            Self::HostMuon(s) => s.m.len() * std::mem::size_of::<f32>(),
        }
    }

    fn is_host_offloaded(&self) -> bool {
        matches!(
            self,
            Self::HostFp32(_) | Self::HostBlock8Bit(_) | Self::HostMuon(_)
        )
    }
}

/// Module-level Fused FP32 / Blockwise 8-bit AdamW optimizer with optional Host-RAM CPU offload
/// (`--optim-cpu-offload`), BF16+SR master weight updates (`--master-bf16-sr`), Muon 2D
/// Newton-Schulz orthogonalization (`--optim-muon`), and ternary flip-rate dampening
/// (`--flip-dampen-thresh`).
#[derive(Clone, Debug)]
pub struct FastAdamWOptimizer {
    cfg: FastAdamWConfig,
    states: HashMap<ParamId, ParamOptimState>,
    param_lr_boosts: HashMap<ParamId, f32>,
    prev_ternary_signs: HashMap<ParamId, Vec<i8>>,
    last_param_flip_rates: HashMap<ParamId, f32>,
    last_flip_rate: Option<f32>,
    last_dampened_params: usize,
    global_step: u64,
}

impl FastAdamWOptimizer {
    /// Constructs a new [`FastAdamWOptimizer`] with empty moment state.
    pub fn new(cfg: FastAdamWConfig) -> Self {
        Self {
            cfg,
            states: HashMap::new(),
            param_lr_boosts: HashMap::new(),
            prev_ternary_signs: HashMap::new(),
            last_param_flip_rates: HashMap::new(),
            last_flip_rate: None,
            last_dampened_params: 0,
            global_step: 0,
        }
    }

    /// Returns the mean ternary sign flip rate across monitored 2D linear parameters from the
    /// most recent `step()` (or `None` when flip monitoring is disabled or no 2D params stepped).
    #[inline]
    pub fn last_flip_rate(&self) -> Option<f32> {
        self.last_flip_rate
    }

    /// Returns the number of 2D linear parameters whose effective LR was dampened by `0.5x`
    /// during the most recent `step()` due to `flip_rate > flip_dampen_thresh`.
    #[inline]
    pub fn last_dampened_params(&self) -> usize {
        self.last_dampened_params
    }

    /// Convenience alias for [`Self::apply_topology_ops`] (used by progressive growing pretraining).
    pub fn resize_for_topology(&mut self, ops: &[OptimizerResizeOp]) -> Result<(), String> {
        self.apply_topology_ops(ops)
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
                    self.prev_ternary_signs.remove(old_param_id);
                    self.prev_ternary_signs.remove(new_param_id);
                    self.last_param_flip_rates.remove(old_param_id);
                    self.last_param_flip_rates.remove(new_param_id);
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
                        ParamOptimState::HostFp32(st) => {
                            let m_new = resize_flat_moment_f32(&st.m, op)?;
                            let v_new = resize_flat_moment_f32(&st.v, op)?;
                            self.states.insert(
                                *new_param_id,
                                ParamOptimState::HostFp32(Box::new(HostFp32ParamState {
                                    m: m_new,
                                    v: v_new,
                                    step: st.step,
                                })),
                            );
                        }
                        ParamOptimState::Muon(st) => {
                            let device = st.m_flat.device();
                            let m_old = st
                                .m_flat
                                .into_data()
                                .convert::<f32>()
                                .try_to_vec::<f32>()
                                .map_err(|e| {
                                    format!("failed to read Muon m moment for resize: {e:?}")
                                })?;
                            let m_new = resize_flat_moment_f32(&m_old, op)?;
                            let new_numel = m_new.len();
                            let m_flat = Tensor::<1>::from_data(
                                TensorData::new(m_new, [new_numel]),
                                &device,
                            );
                            self.states.insert(
                                *new_param_id,
                                ParamOptimState::Muon(Box::new(MuonParamState {
                                    m_flat,
                                    numel: new_numel,
                                    step: st.step,
                                })),
                            );
                        }
                        ParamOptimState::HostMuon(st) => {
                            let m_new = resize_flat_moment_f32(&st.m, op)?;
                            self.states.insert(
                                *new_param_id,
                                ParamOptimState::HostMuon(Box::new(HostMuonParamState {
                                    m: m_new,
                                    step: st.step,
                                })),
                            );
                        }
                        ParamOptimState::Block8Bit(_) | ParamOptimState::HostBlock8Bit(_) => {
                            // Opaque 128-element quantized block storage cannot be sliced
                            // without re-quantizing; removing the old entry lets `step()`
                            // lazily initialize a fresh zero-moment 8-bit state at `new_numel`.
                            self.states.remove(new_param_id);
                        }
                    }
                }
                OptimizerResizeOp::NewParam { param_id } => {
                    self.states.remove(param_id);
                    self.prev_ternary_signs.remove(param_id);
                    self.last_param_flip_rates.remove(param_id);
                }
                OptimizerResizeOp::DropParam { param_id } => {
                    self.states.remove(param_id);
                    self.param_lr_boosts.remove(param_id);
                    self.prev_ternary_signs.remove(param_id);
                    self.last_param_flip_rates.remove(param_id);
                }
            }
        }
        Ok(())
    }

    /// Total bytes consumed across all initialized per-parameter optimizer moment states
    /// (both device-resident and host-offloaded).
    pub fn total_state_bytes(&self) -> usize {
        self.states.values().map(ParamOptimState::state_bytes).sum()
    }

    /// Bytes consumed by device-resident (GPU/accelerator) optimizer moment states.
    /// Returns `0` when `--optim-cpu-offload` is enabled.
    pub fn device_state_bytes(&self) -> usize {
        self.states
            .values()
            .filter(|s| !s.is_host_offloaded())
            .map(ParamOptimState::state_bytes)
            .sum()
    }

    /// Bytes consumed by host-RAM offloaded optimizer moment states (`--optim-cpu-offload`).
    pub fn host_state_bytes(&self) -> usize {
        self.states
            .values()
            .filter(|s| s.is_host_offloaded())
            .map(ParamOptimState::state_bytes)
            .sum()
    }

    /// Number of parameter tensors with initialized optimizer states.
    pub fn num_tracked_params(&self) -> usize {
        self.states.len()
    }

    /// Applies optional global L2 gradient norm clipping across all trainable parameters on-device
    /// and steps every trainable parameter in `module`.
    pub fn step<M: Module>(&mut self, lr: f64, module: M, mut grads: GradientsParams) -> M {
        self.global_step += 1;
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
            prev_ternary_signs: &mut self.prev_ternary_signs,
            last_param_flip_rates: &mut self.last_param_flip_rates,
            grads: &mut grads,
            clip_coef,
            global_step: self.global_step,
            param_ordinal: 0,
            flip_rate_sum: 0.0,
            flip_rate_count: 0,
            dampened_params: 0,
        };
        let updated = module.map(&mut mapper);
        self.last_flip_rate = if mapper.flip_rate_count > 0 {
            Some((mapper.flip_rate_sum / (mapper.flip_rate_count as f64)) as f32)
        } else {
            None
        };
        self.last_dampened_params = mapper.dampened_params;
        updated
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
    prev_ternary_signs: &'a mut HashMap<ParamId, Vec<i8>>,
    last_param_flip_rates: &'a mut HashMap<ParamId, f32>,
    grads: &'a mut GradientsParams,
    clip_coef: Option<f32>,
    global_step: u64,
    param_ordinal: u64,
    flip_rate_sum: f64,
    flip_rate_count: usize,
    dampened_params: usize,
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
        let ordinal = self.param_ordinal;
        self.param_ordinal = self.param_ordinal.wrapping_add(1);

        let is_2d_hidden_linear = is_muon_eligible_param(D, &dims, &self.path);
        let use_muon_for_param = self.cfg.use_muon && is_2d_hidden_linear;
        // A-2: 1D parameters always stay exact FP32; 2D linear weights use BF16 + Stochastic Rounding.
        let use_bf16_sr = self.cfg.master_bf16_sr && D >= 2;
        let track_flips = self.cfg.flip_dampen_thresh > 0.0 && is_2d_hidden_linear;

        // C-3 Ternary flip-rate dampening: if this layer's flip_rate exceeded the threshold on
        // the previous step, dampen its effective LR by 0.5x for this step to stabilize ternary signs.
        let mut effective_lr = effective_lr;
        if track_flips {
            let prev_flip = self
                .last_param_flip_rates
                .get(&id)
                .copied()
                .unwrap_or(0.0);
            if prev_flip > self.cfg.flip_dampen_thresh {
                effective_lr *= 0.5;
                self.dampened_params += 1;
            }
        }

        // Seed pre-step ternary signs on the first tracked step for this parameter so even Step 1
        // reports the exact flip_rate of `w_before -> w_after`.
        let mut predownloaded_w_host: Option<Vec<f32>> = None;
        if track_flips {
            let needs_seed = self
                .prev_ternary_signs
                .get(&id)
                .is_none_or(|s| s.len() != numel);
            if needs_seed {
                let w_before = weight_inner
                    .clone()
                    .into_data()
                    .convert::<f32>()
                    .try_to_vec::<f32>()
                    .expect("flip-rate weight read must convert to Vec<f32>");
                let mut signs = vec![i8::MIN; numel];
                let _ = compute_ternary_flip_rate_cpu(&mut signs, &w_before, BITLINEAR_GAMMA_EPS);
                self.prev_ternary_signs.insert(id, signs);
                predownloaded_w_host = Some(w_before);
            }
        }

        let seed = sr_step_seed(self.global_step, ordinal);

        // Execute update path:
        // 1) Muon 2D Newton-Schulz orthogonalization (for eligible 2D hidden linear weights),
        // 2) Host-RAM CPU Offload (`--optim-cpu-offload`, zero persistent device VRAM),
        // 3) BF16 + Stochastic Rounding (`--master-bf16-sr`, 2D weights),
        // 4) Standard on-device Fused FP32 / Blockwise 8-bit AdamW.
        let mut post_w_host: Option<Vec<f32>> = None;
        let updated_inner = if use_muon_for_param {
            let rows = dims[0];
            let cols = dims[1];
            let mut w_host = predownloaded_w_host.take().unwrap_or_else(|| {
                weight_inner
                    .into_data()
                    .convert::<f32>()
                    .try_to_vec::<f32>()
                    .expect("Muon weight download must convert to Vec<f32>")
            });
            let g_host = grad_f32
                .into_data()
                .convert::<f32>()
                .try_to_vec::<f32>()
                .expect("Muon gradient download must convert to Vec<f32>");

            let (mut m_host, next_step) = if self.cfg.cpu_offload {
                match self.states.remove(&id) {
                    Some(ParamOptimState::HostMuon(st)) if st.m.len() == numel => {
                        (st.m, st.step + 1)
                    }
                    _ => (vec![0.0_f32; numel], 1u64),
                }
            } else {
                match self.states.remove(&id) {
                    Some(ParamOptimState::Muon(st)) if st.numel == numel => {
                        let mv = st
                            .m_flat
                            .into_data()
                            .convert::<f32>()
                            .try_to_vec::<f32>()
                            .expect("Muon momentum download must convert to Vec<f32>");
                        (mv, st.step + 1)
                    }
                    _ => (vec![0.0_f32; numel], 1u64),
                }
            };

            let beta = self.cfg.beta1;
            let mut nesterov = vec![0.0_f32; numel];
            for i in 0..numel {
                let m_new = beta * m_host[i] + g_host[i];
                m_host[i] = m_new;
                nesterov[i] = g_host[i] + beta * m_new;
            }
            let orth =
                newton_schulz_orthogonalize_2d_cpu(&nesterov, rows, cols, DEFAULT_MUON_NS_STEPS);
            let decay = 1.0_f32 - effective_lr * effective_wd;
            for i in 0..numel {
                w_host[i] = w_host[i] * decay - effective_lr * orth[i];
            }
            if use_bf16_sr {
                let w_bf16 = stochastic_round_f32_to_bf16_cpu(&w_host, seed);
                for (dst, q) in w_host.iter_mut().zip(w_bf16) {
                    *dst = q.to_f32();
                }
            }

            if self.cfg.cpu_offload {
                self.states.insert(
                    id,
                    ParamOptimState::HostMuon(Box::new(HostMuonParamState {
                        m: m_host,
                        step: next_step,
                    })),
                );
            } else {
                let m_flat = Tensor::<1>::from_data(
                    TensorData::new(m_host, [numel]),
                    (&grad_device, DType::F32),
                );
                self.states.insert(
                    id,
                    ParamOptimState::Muon(Box::new(MuonParamState {
                        m_flat,
                        numel,
                        step: next_step,
                    })),
                );
            }

            if track_flips {
                post_w_host = Some(w_host.clone());
            }
            Tensor::<D>::from_data(TensorData::new(w_host, dims), (&grad_device, DType::F32))
        } else if self.cfg.cpu_offload {
            // A-1 Host-RAM Optimizer CPU Offload: download this parameter's weight & grad one at
            // a time, update host-resident moment buffers in pure Rust, and upload ONLY the
            // updated parameter back to device (zero persistent optimizer VRAM).
            let mut w_host = predownloaded_w_host.take().unwrap_or_else(|| {
                weight_inner
                    .into_data()
                    .convert::<f32>()
                    .try_to_vec::<f32>()
                    .expect("CPU offload weight download must convert to Vec<f32>")
            });
            let g_host = grad_f32
                .into_data()
                .convert::<f32>()
                .try_to_vec::<f32>()
                .expect("CPU offload gradient download must convert to Vec<f32>");

            match self.cfg.mode {
                FastOptimMode::FusedFp32 => {
                    let mut st = match self.states.remove(&id) {
                        Some(ParamOptimState::HostFp32(s)) if s.m.len() == numel => s,
                        _ => Box::new(HostFp32ParamState {
                            m: vec![0.0_f32; numel],
                            v: vec![0.0_f32; numel],
                            step: 0,
                        }),
                    };
                    st.step += 1;
                    if use_bf16_sr {
                        let mut w_bf16 = if st.step == 1 {
                            stochastic_round_f32_to_bf16_cpu(&w_host, seed ^ 0xA5A5_5A5A_1357_2468)
                        } else {
                            w_host.iter().map(|&x| bf16::from_f32(x)).collect()
                        };
                        fused_adamw_bf16_sr_step_cpu(
                            &mut w_bf16,
                            &g_host,
                            &mut st.m,
                            &mut st.v,
                            effective_lr,
                            self.cfg.beta1,
                            self.cfg.beta2,
                            self.cfg.eps,
                            effective_wd,
                            st.step,
                            seed,
                        );
                        for (dst, q) in w_host.iter_mut().zip(w_bf16) {
                            *dst = q.to_f32();
                        }
                    } else {
                        fused_adamw_step_cpu(
                            &mut w_host,
                            &g_host,
                            &mut st.m,
                            &mut st.v,
                            effective_lr,
                            self.cfg.beta1,
                            self.cfg.beta2,
                            self.cfg.eps,
                            effective_wd,
                            st.step,
                        );
                    }
                    self.states.insert(id, ParamOptimState::HostFp32(st));
                }
                FastOptimMode::Blockwise8Bit => {
                    let mut st = match self.states.remove(&id) {
                        Some(ParamOptimState::HostBlock8Bit(s)) if s.numel == numel => s,
                        _ => Box::new(HostBlock8BitParamState::zeros(numel)),
                    };
                    st.step += 1;
                    let step_num = st.step;
                    step_host_adamw_8bit_cpu(
                        &mut w_host,
                        &g_host,
                        &mut st,
                        effective_lr,
                        self.cfg.beta1,
                        self.cfg.beta2,
                        self.cfg.eps,
                        effective_wd,
                        step_num,
                    );
                    if use_bf16_sr {
                        let w_bf16 = stochastic_round_f32_to_bf16_cpu(&w_host, seed);
                        for (dst, q) in w_host.iter_mut().zip(w_bf16) {
                            *dst = q.to_f32();
                        }
                    }
                    self.states.insert(id, ParamOptimState::HostBlock8Bit(st));
                }
            }

            if track_flips {
                post_w_host = Some(w_host.clone());
            }
            Tensor::<D>::from_data(TensorData::new(w_host, dims), (&grad_device, DType::F32))
        } else if use_bf16_sr && self.cfg.mode == FastOptimMode::FusedFp32 {
            // A-2 BF16 + Stochastic Rounding with FP32 moments (`fused_adamw_bf16_sr_step_cpu`).
            let mut w_host = predownloaded_w_host.take().unwrap_or_else(|| {
                weight_inner
                    .into_data()
                    .convert::<f32>()
                    .try_to_vec::<f32>()
                    .expect("BF16+SR weight read must convert to Vec<f32>")
            });
            let g_host = grad_f32
                .into_data()
                .convert::<f32>()
                .try_to_vec::<f32>()
                .expect("BF16+SR grad read must convert to Vec<f32>");
            let (mut m_host, mut v_host, next_step) = match self.states.remove(&id) {
                Some(ParamOptimState::Fp32(st)) if st.numel == numel => {
                    let mv = st
                        .m_flat
                        .into_data()
                        .convert::<f32>()
                        .try_to_vec::<f32>()
                        .expect("BF16+SR m read must convert to Vec<f32>");
                    let vv = st
                        .v_flat
                        .into_data()
                        .convert::<f32>()
                        .try_to_vec::<f32>()
                        .expect("BF16+SR v read must convert to Vec<f32>");
                    (mv, vv, st.step + 1)
                }
                _ => (vec![0.0_f32; numel], vec![0.0_f32; numel], 1u64),
            };
            let mut w_bf16 = if next_step == 1 {
                stochastic_round_f32_to_bf16_cpu(&w_host, seed ^ 0xA5A5_5A5A_1357_2468)
            } else {
                w_host.iter().map(|&x| bf16::from_f32(x)).collect()
            };
            fused_adamw_bf16_sr_step_cpu(
                &mut w_bf16,
                &g_host,
                &mut m_host,
                &mut v_host,
                effective_lr,
                self.cfg.beta1,
                self.cfg.beta2,
                self.cfg.eps,
                effective_wd,
                next_step,
                seed,
            );
            for (dst, q) in w_host.iter_mut().zip(w_bf16) {
                *dst = q.to_f32();
            }
            self.states.insert(
                id,
                ParamOptimState::Fp32(Box::new(Fp32ParamState {
                    m_flat: Tensor::<1>::from_data(
                        TensorData::new(m_host, [numel]),
                        (&grad_device, DType::F32),
                    ),
                    v_flat: Tensor::<1>::from_data(
                        TensorData::new(v_host, [numel]),
                        (&grad_device, DType::F32),
                    ),
                    numel,
                    step: next_step,
                })),
            );
            if track_flips {
                post_w_host = Some(w_host.clone());
            }
            Tensor::<D>::from_data(TensorData::new(w_host, dims), (&grad_device, DType::F32))
        } else {
            match self.cfg.mode {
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
                    let mut w_new = fused_adamw_8bit_step::<D>(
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
                    if use_bf16_sr {
                        let w_f32 = w_new
                            .into_data()
                            .convert::<f32>()
                            .try_to_vec::<f32>()
                            .expect("8-bit BF16+SR weight read must convert to Vec<f32>");
                        let w_bf16 = stochastic_round_f32_to_bf16_cpu(&w_f32, seed);
                        let w_sr: Vec<f32> = w_bf16.into_iter().map(bf16::to_f32).collect();
                        if track_flips {
                            post_w_host = Some(w_sr.clone());
                        }
                        w_new = Tensor::<D>::from_data(
                            TensorData::new(w_sr, dims),
                            (&grad_device, DType::F32),
                        );
                    }
                    self.states.insert(id, ParamOptimState::Block8Bit(st8));
                    w_new
                }
            }
        };

        if track_flips {
            let w_after = post_w_host.unwrap_or_else(|| {
                updated_inner
                    .clone()
                    .into_data()
                    .convert::<f32>()
                    .try_to_vec::<f32>()
                    .expect("flip-rate post-step weight read must convert to Vec<f32>")
            });
            let signs = self
                .prev_ternary_signs
                .entry(id)
                .or_insert_with(|| vec![i8::MIN; numel]);
            let flip_rate = compute_ternary_flip_rate_cpu(signs, &w_after, BITLINEAR_GAMMA_EPS);
            self.last_param_flip_rates.insert(id, flip_rate);
            self.flip_rate_sum += flip_rate as f64;
            self.flip_rate_count += 1;
        }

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
        let p_3d_w = vec![
            "blocks".to_string(),
            "1".to_string(),
            "custom_3d_weight".to_string(),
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
            resolve_param_weight_decay(3, &p_3d_w, 0.01, true, true),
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

    #[test]
    fn fast_adamw_cpu_offload_zero_device_vram_and_exact_fp32_parity() {
        let (base_dev, _) = crate::select_inference_device();
        base_dev.seed(123);
        let train_dev = base_dev.clone().autodiff();
        train_dev.seed(123);

        let cfg = SpikingRwkvConfig::new(48, 32, 2)
            .with_ffn_mult(2)
            .with_lif(LifConfig::default().with_max_spike_level(2))
            .with_bitlinear_all(true)
            .with_dynamic_decay(true)
            .with_decay_lora_rank(8)
            .with_tie_embeddings(true)
            .with_anchored_decay(true);

        let model_init = cfg.init(&train_dev);
        let mut model_dev = model_init.clone();
        let mut model_offload = model_init.clone();
        let mut model_offload_8bit = model_init;

        let mut opt_dev = FastAdamWConfig::new(FastOptimMode::FusedFp32)
            .with_weight_decay(0.01)
            .with_grad_clip(1.0)
            .with_anchored_decay(true)
            .init();
        let mut opt_offload = FastAdamWConfig::new(FastOptimMode::FusedFp32)
            .with_weight_decay(0.01)
            .with_grad_clip(1.0)
            .with_anchored_decay(true)
            .with_cpu_offload(true)
            .init();
        let mut opt_offload_8bit = FastAdamWConfig::new(FastOptimMode::Blockwise8Bit)
            .with_weight_decay(0.01)
            .with_grad_clip(1.0)
            .with_anchored_decay(true)
            .with_cpu_offload(true)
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

        let mut loss_off8_0 = 0.0f32;
        let mut loss_off8_last = 0.0f32;
        for step in 0..4 {
            let out_d = model_dev.forward(inputs.clone());
            let loss_d = loss_fn.forward(out_d.logits.reshape([8, 48]), targets.clone());
            let grads_d = GradientsParams::from_grads(loss_d.backward(), &model_dev);
            model_dev = opt_dev.step(4e-3, model_dev, grads_d);

            let out_o = model_offload.forward(inputs.clone());
            let loss_o = loss_fn.forward(out_o.logits.reshape([8, 48]), targets.clone());
            let grads_o = GradientsParams::from_grads(loss_o.backward(), &model_offload);
            model_offload = opt_offload.step(4e-3, model_offload, grads_o);

            let out_8 = model_offload_8bit.forward(inputs.clone());
            let loss_8 = loss_fn.forward(out_8.logits.reshape([8, 48]), targets.clone());
            let loss_8_val = loss_8.clone().into_scalar::<f32>();
            if step == 0 {
                loss_off8_0 = loss_8_val;
            }
            loss_off8_last = loss_8_val;
            let grads_8 = GradientsParams::from_grads(loss_8.backward(), &model_offload_8bit);
            model_offload_8bit = opt_offload_8bit.step(4e-3, model_offload_8bit, grads_8);
        }

        // Zero persistent device VRAM for both host-offload optimizers!
        assert_eq!(opt_offload.device_state_bytes(), 0);
        assert_eq!(opt_offload.host_state_bytes(), opt_dev.device_state_bytes());
        assert_eq!(opt_offload_8bit.device_state_bytes(), 0);
        assert!(opt_offload_8bit.host_state_bytes() > 0);
        assert!(
            opt_offload_8bit.host_state_bytes() < opt_offload.host_state_bytes() / 3,
            "Host 8-bit state ({} B) must be < 1/3 of Host FP32 state ({} B)",
            opt_offload_8bit.host_state_bytes(),
            opt_offload.host_state_bytes()
        );
        assert!(
            loss_off8_last < loss_off8_0,
            "Host 8-bit CPU offload loss must decrease ({loss_off8_0} -> {loss_off8_last})"
        );

        // Exact weight parity between on-device FusedFp32 and CPU-offloaded FusedFp32.
        let p_dev = crate::ddp::extract_model_params(&model_dev).unwrap();
        let p_off = crate::ddp::extract_model_params(&model_offload).unwrap();
        assert_eq!(p_dev.len(), p_off.len());
        let mut max_diff = 0.0f32;
        for ((_, a), (_, b)) in p_dev.iter().zip(p_off.iter()) {
            for (&x, &y) in a.iter().zip(b.iter()) {
                max_diff = max_diff.max((x - y).abs());
            }
        }
        assert!(
            max_diff < 1e-6,
            "CPU offload FusedFp32 must match on-device FusedFp32 (max_diff={max_diff:.3e})"
        );

        // Verify `resize_for_topology` preserves HostFp32 moments cleanly without device roundtrip.
        let old_id = ParamId::new();
        let new_id = ParamId::new();
        opt_offload.states.insert(
            old_id,
            ParamOptimState::HostFp32(Box::new(HostFp32ParamState {
                m: vec![1.0, 2.0, 3.0, 4.0],
                v: vec![0.1, 0.2, 0.3, 0.4],
                step: 9,
            })),
        );
        opt_offload
            .resize_for_topology(&[OptimizerResizeOp::AppendCols {
                old_param_id: old_id,
                new_param_id: new_id,
                rows: 2,
                old_cols: 2,
                new_cols: 4,
            }])
            .expect("HostFp32 resize_for_topology should succeed");
        match opt_offload.states.get(&new_id) {
            Some(ParamOptimState::HostFp32(st)) => {
                assert_eq!(st.step, 9);
                assert_eq!(st.m, vec![1.0, 2.0, 0.0, 0.0, 3.0, 4.0, 0.0, 0.0]);
                assert_eq!(st.v, vec![0.1, 0.2, 0.0, 0.0, 0.3, 0.4, 0.0, 0.0]);
            }
            other => panic!("expected resized HostFp32 state, got {other:?}"),
        }
    }

    #[test]
    fn fast_adamw_master_bf16_sr_keeps_1d_exact_fp32_and_rounds_2d_deterministically() {
        let (base_dev, _) = crate::select_inference_device();
        base_dev.seed(211);
        let train_dev = base_dev.clone().autodiff();
        train_dev.seed(211);

        let cfg = SpikingRwkvConfig::new(48, 32, 2)
            .with_ffn_mult(2)
            .with_lif(LifConfig::default().with_max_spike_level(2))
            .with_bitlinear_all(true)
            .with_dynamic_decay(true)
            .with_decay_lora_rank(8)
            .with_tie_embeddings(true)
            .with_anchored_decay(true);

        let model_init = cfg.init(&train_dev);
        let mut model_a = model_init.clone();
        let mut model_b = model_init.clone();
        let mut model_offload = model_init;

        let mut opt_a = FastAdamWConfig::new(FastOptimMode::FusedFp32)
            .with_weight_decay(0.01)
            .with_grad_clip(1.0)
            .with_anchored_decay(true)
            .with_master_bf16_sr(true)
            .init();
        let mut opt_b = FastAdamWConfig::new(FastOptimMode::FusedFp32)
            .with_weight_decay(0.01)
            .with_grad_clip(1.0)
            .with_anchored_decay(true)
            .with_master_bf16_sr(true)
            .init();
        let mut opt_offload = FastAdamWConfig::new(FastOptimMode::FusedFp32)
            .with_weight_decay(0.01)
            .with_grad_clip(1.0)
            .with_anchored_decay(true)
            .with_cpu_offload(true)
            .with_master_bf16_sr(true)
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

        let mut loss0 = 0.0f32;
        let mut loss_last = 0.0f32;
        for step in 0..5 {
            let out_a = model_a.forward(inputs.clone());
            let la = loss_fn.forward(out_a.logits.reshape([8, 48]), targets.clone());
            let la_val = la.clone().into_scalar::<f32>();
            if step == 0 {
                loss0 = la_val;
            }
            loss_last = la_val;
            let ga = GradientsParams::from_grads(la.backward(), &model_a);
            model_a = opt_a.step(5e-3, model_a, ga);

            let out_b = model_b.forward(inputs.clone());
            let lb = loss_fn.forward(out_b.logits.reshape([8, 48]), targets.clone());
            let gb = GradientsParams::from_grads(lb.backward(), &model_b);
            model_b = opt_b.step(5e-3, model_b, gb);

            let out_o = model_offload.forward(inputs.clone());
            let lo = loss_fn.forward(out_o.logits.reshape([8, 48]), targets.clone());
            let go = GradientsParams::from_grads(lo.backward(), &model_offload);
            model_offload = opt_offload.step(5e-3, model_offload, go);
        }

        assert!(
            loss_last < loss0,
            "BF16+SR loss must decrease ({loss0} -> {loss_last})"
        );
        assert_eq!(opt_offload.device_state_bytes(), 0);

        // Verify all 2D params are exact BF16 values (lower 16 mantissa bits == 0)
        // while 1D params retain full FP32 precision (non-zero lower 16 bits!).
        let params_a = crate::ddp::extract_model_params(&model_a).unwrap();
        let params_b = crate::ddp::extract_model_params(&model_b).unwrap();
        let params_off = crate::ddp::extract_model_params(&model_offload).unwrap();
        assert_eq!(params_a, params_b, "BF16+SR must be deterministic across replicas");
        assert_eq!(params_a, params_off, "BF16+SR + CPU offload must match non-offload BF16+SR");

        let mut checked_2d = 0usize;
        let mut saw_1d_sub_bf16 = false;
        for (shape, vals) in &params_a {
            if shape.len() >= 2 {
                checked_2d += 1;
                for &v in vals {
                    assert!(v.is_finite());
                    assert_eq!(
                        bf16::from_f32(v).to_f32().to_bits(),
                        v.to_bits(),
                        "2D weight under --master-bf16-sr must be exact BF16 value, got {v}"
                    );
                }
            } else if shape.len() == 1
                && vals.iter().any(|&v| (v.to_bits() & 0xFFFF) != 0)
            {
                saw_1d_sub_bf16 = true;
            }
        }
        assert!(checked_2d > 0);
        assert!(
            saw_1d_sub_bf16,
            "1D params under --master-bf16-sr must remain exact FP32 (sub-BF16 bits preserved)"
        );
    }

    #[test]
    fn fast_adamw_muon_orthogonalizes_2d_hidden_and_exempts_1d_embed_lm_head() {
        // 1. Direct eligibility rule verification
        assert!(!is_muon_eligible_param(
            1,
            &[64],
            &["blocks".into(), "0".into(), "ln1".into(), "gamma".into()]
        ));
        assert!(!is_muon_eligible_param(
            2,
            &[100, 64],
            &["embed".into(), "weight".into()]
        ));
        assert!(!is_muon_eligible_param(
            2,
            &[64, 100],
            &["lm_head".into(), "weight".into()]
        ));
        assert!(!is_muon_eligible_param(
            2,
            &[1, 64],
            &["blocks".into(), "0".into(), "proj".into(), "weight".into()]
        ));
        assert!(is_muon_eligible_param(
            2,
            &[64, 64],
            &[
                "blocks".into(),
                "0".into(),
                "time_mix".into(),
                "r_proj_bit".into(),
                "weight".into()
            ]
        ));

        // 2. End-to-end training with Muon (untied embeddings so both embed and lm_head exist).
        let (base_dev, _) = crate::select_inference_device();
        base_dev.seed(313);
        let train_dev = base_dev.clone().autodiff();
        train_dev.seed(313);

        let cfg = SpikingRwkvConfig::new(48, 32, 2)
            .with_ffn_mult(2)
            .with_lif(LifConfig::default().with_max_spike_level(2))
            .with_bitlinear_all(true)
            .with_tie_embeddings(false)
            .with_anchored_decay(true);

        let model_init = cfg.init(&train_dev);
        let mut model_muon = model_init.clone();
        let mut model_muon_offload = model_init;

        let mut opt_muon = FastAdamWConfig::new(FastOptimMode::FusedFp32)
            .with_weight_decay(0.01)
            .with_grad_clip(1.0)
            .with_anchored_decay(true)
            .with_muon(true)
            .init();
        let mut opt_muon_off = FastAdamWConfig::new(FastOptimMode::FusedFp32)
            .with_weight_decay(0.01)
            .with_grad_clip(1.0)
            .with_anchored_decay(true)
            .with_muon(true)
            .with_cpu_offload(true)
            .init();

        let inputs = Tensor::<2, Int>::from_data(
            TensorData::new(vec![1i64, 4, 7, 10, 2, 5, 8, 11], [2, 4]),
            &train_dev,
        );
        let targets = Tensor::<1, Int>::from_data(
            TensorData::new(vec![4i64, 7, 10, 2, 5, 8, 11, 3], [8]),
            &train_dev,
        );
        let loss_fn = burn::nn::loss::CrossEntropyLossConfig::new().init(&train_dev);

        let mut loss0 = 0.0f32;
        let mut loss_last = 0.0f32;
        for step in 0..4 {
            let out = model_muon.forward(inputs.clone());
            let loss = loss_fn.forward(out.logits.reshape([8, 48]), targets.clone());
            let lv = loss.clone().into_scalar::<f32>();
            if step == 0 {
                loss0 = lv;
            }
            loss_last = lv;
            let grads = GradientsParams::from_grads(loss.backward(), &model_muon);
            model_muon = opt_muon.step(5e-3, model_muon, grads);

            let out2 = model_muon_offload.forward(inputs.clone());
            let loss2 = loss_fn.forward(out2.logits.reshape([8, 48]), targets.clone());
            let grads2 = GradientsParams::from_grads(loss2.backward(), &model_muon_offload);
            model_muon_offload = opt_muon_off.step(5e-3, model_muon_offload, grads2);
        }

        assert!(
            loss_last < loss0,
            "Muon optimizer loss must decrease ({loss0} -> {loss_last})"
        );
        let muon_count = opt_muon
            .states
            .values()
            .filter(|s| matches!(s, ParamOptimState::Muon(_)))
            .count();
        let adamw_count = opt_muon
            .states
            .values()
            .filter(|s| matches!(s, ParamOptimState::Fp32(_)))
            .count();
        assert!(muon_count > 0, "2D hidden weights must use Muon state");
        assert!(
            adamw_count > 0,
            "1D params, embed, and lm_head must stay on AdamW state"
        );
        assert_eq!(opt_muon_off.device_state_bytes(), 0);
        assert_eq!(
            crate::ddp::extract_model_params(&model_muon).unwrap(),
            crate::ddp::extract_model_params(&model_muon_offload).unwrap(),
            "Muon + CPU offload must match device-resident Muon exactly"
        );
    }

    #[test]
    fn fast_adamw_flip_rate_monitor_and_dampening_halves_effective_lr() {
        let (base_dev, _) = crate::select_inference_device();
        base_dev.seed(404);
        let train_dev = base_dev.clone().autodiff();
        train_dev.seed(404);

        let cfg = SpikingRwkvConfig::new(32, 32, 1)
            .with_ffn_mult(2)
            .with_bitlinear_all(true)
            .with_tie_embeddings(true);

        let model_init = cfg.init(&train_dev);
        let mut model_plain = model_init.clone();
        let mut model_dampen = model_init;

        let mut opt_plain = FastAdamWConfig::new(FastOptimMode::FusedFp32)
            .with_weight_decay(0.0)
            .with_grad_clip(0.0)
            .init();
        let mut opt_dampen = FastAdamWConfig::new(FastOptimMode::FusedFp32)
            .with_weight_decay(0.0)
            .with_grad_clip(0.0)
            .with_flip_dampen_thresh(1e-6) // very low threshold so any ternary sign flip triggers 0.5x dampening on next step
            .init();

        assert_eq!(opt_plain.last_flip_rate(), None);
        assert_eq!(opt_dampen.last_flip_rate(), None);

        let inputs = Tensor::<2, Int>::from_data(
            TensorData::new(vec![1i64, 2, 3, 4, 5, 6, 7, 8], [2, 4]),
            &train_dev,
        );
        let targets = Tensor::<1, Int>::from_data(
            TensorData::new(vec![2i64, 3, 4, 5, 6, 7, 8, 9], [8]),
            &train_dev,
        );
        let loss_fn = burn::nn::loss::CrossEntropyLossConfig::new().init(&train_dev);

        // Step 1 with a large LR (`0.2`) so ternary weights flip signs cleanly.
        let out_p1 = model_plain.forward(inputs.clone());
        let lp1 = loss_fn.forward(out_p1.logits.reshape([8, 32]), targets.clone());
        let gp1 = GradientsParams::from_grads(lp1.backward(), &model_plain);
        model_plain = opt_plain.step(0.2, model_plain, gp1);

        let out_d1 = model_dampen.forward(inputs.clone());
        let ld1 = loss_fn.forward(out_d1.logits.reshape([8, 32]), targets.clone());
        let gd1 = GradientsParams::from_grads(ld1.backward(), &model_dampen);
        model_dampen = opt_dampen.step(0.2, model_dampen, gd1);

        assert_eq!(opt_plain.last_flip_rate(), None);
        let fr1 = opt_dampen
            .last_flip_rate()
            .expect("flip_dampen_thresh > 0 must report Some(flip_rate)");
        assert!(
            fr1 > 1e-6 && fr1 <= 1.0,
            "large Step-1 update must induce measurable ternary flips, got flip_rate={fr1}"
        );

        // Snapshot exact Step-1 weights (identical between plain and dampen!)
        let before_step2 = crate::ddp::extract_model_params(&model_plain).unwrap();
        let before_step2_d = crate::ddp::extract_model_params(&model_dampen).unwrap();
        assert_eq!(before_step2, before_step2_d);

        // Step 2: identical gradients, but `opt_dampen` must dampen 2D hidden linear LR by 0.5x!
        let out_p2 = model_plain.forward(inputs.clone());
        let lp2 = loss_fn.forward(out_p2.logits.reshape([8, 32]), targets.clone());
        let gp2 = GradientsParams::from_grads(lp2.backward(), &model_plain);
        model_plain = opt_plain.step(0.05, model_plain, gp2);

        let out_d2 = model_dampen.forward(inputs);
        let ld2 = loss_fn.forward(out_d2.logits.reshape([8, 32]), targets);
        let gd2 = GradientsParams::from_grads(ld2.backward(), &model_dampen);
        model_dampen = opt_dampen.step(0.05, model_dampen, gd2);

        assert!(
            opt_dampen.last_dampened_params() > 0,
            "Step 2 must dampen at least one high-flip-rate 2D layer"
        );

        let after_p2 = crate::ddp::extract_model_params(&model_plain).unwrap();
        let after_d2 = crate::ddp::extract_model_params(&model_dampen).unwrap();

        // Compare Step-2 L1 deltas on 2D hidden weights (excluding embed [32, 32]? Note embed has shape [32, 32] too,
        // so check that dampened total 2D delta is strictly smaller than plain 2D delta, ~0.5x on hidden layers).
        let mut hidden_2d_delta_plain = 0.0f64;
        let mut hidden_2d_delta_dampen = 0.0f64;
        let mut checked_non_embed = 0usize;
        // Parameter 0 is `embed.weight` (vocab=32, d_model=32); subsequent 2D params are hidden linear layers!
        for (idx, (((shape, w0), (_, wp)), (_, wd))) in before_step2
            .iter()
            .zip(after_p2.iter())
            .zip(after_d2.iter())
            .enumerate()
        {
            if idx > 0 && shape.len() == 2 {
                checked_non_embed += 1;
                for ((&a, &b), &c) in w0.iter().zip(wp.iter()).zip(wd.iter()) {
                    hidden_2d_delta_plain += (b - a).abs() as f64;
                    hidden_2d_delta_dampen += (c - a).abs() as f64;
                }
            }
        }
        assert!(checked_non_embed > 0);
        let ratio = hidden_2d_delta_dampen / hidden_2d_delta_plain.max(1e-12);
        assert!(
            (ratio - 0.5).abs() < 0.05,
            "flip-rate dampening must halve effective LR on high-flip 2D layers: expected ~0.50 ratio, got {ratio:.4}"
        );
    }
}
