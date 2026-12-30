//! Dynamic topology operators & neuron/layer importance profiling for TerSpike v2
//! Autonomous Growth / Biphasic Sleep (NREM <-> REM).
//!
//! Provides:
//! - Identity-preserving structural growth (`grow_ffn_width`, `grow_depth`)
//! - Validation-time FFN channel importance profiling (`I_{l,i} = r_{l,i} * ||W_{q,out,l,i}||_1`)
//! - 32-channel aligned physical FFN pruning (`prune_ffn_channels`)
//! - Residual layer contribution measurement & pass-through layer rollback (`measure_layer_contribution`, `prune_layer`)
//! - Optimizer moment resize helpers & `StepWeightCache` invalidation hooks.

use burn::module::{Module, ModuleMapper, ModuleVisitor, Param, ParamId};
use burn::prelude::*;
use burn::tensor::{FloatDType, GradientCheckpointingStrategy};
use serde::{Deserialize, Serialize};

use crate::bit_linear::BITLINEAR_GAMMA_EPS;
use crate::train_fast_ctx::StepWeightCache;
use crate::{SpikingRwkv, SpikingRwkvBlock};

/// Hardware/BitPlane alignment granularity for ChannelMix FFN hidden width (`32` channels).
pub const FFN_CHANNEL_ALIGN: usize = 32;

/// Minimum allowed FFN width for a given `d_model`: `max(128, d_model)` rounded up to a multiple of 32.
#[inline]
pub fn min_ffn_width_for_model(d_model: usize) -> usize {
    let raw = 128usize.max(d_model);
    align_up_32(raw)
}

/// Rounds `n` up to the nearest positive multiple of `32` (returns `32` for `n == 0`).
#[inline]
pub const fn align_up_32(n: usize) -> usize {
    if n == 0 {
        FFN_CHANNEL_ALIGN
    } else {
        n.div_ceil(FFN_CHANNEL_ALIGN) * FFN_CHANNEL_ALIGN
    }
}

/// Rounds `n` down to the nearest multiple of `32`.
#[inline]
pub const fn align_down_32(n: usize) -> usize {
    (n / FFN_CHANNEL_ALIGN) * FFN_CHANNEL_ALIGN
}

/// Describes how a parameter tensor's shape changed during a topology mutation so optimizers
/// (standard AdamW, `FastAdamWOptimizer`, or `--optim-8bit`) can preserve existing moment slices
/// and zero-initialize newly added slices (or drop pruned slices).
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum OptimizerResizeOp {
    /// Columns `[old_dim .. old_dim + delta]` appended along dim 1 (`[d_in, old_dim -> new_dim]`).
    AppendCols {
        old_param_id: ParamId,
        new_param_id: ParamId,
        rows: usize,
        old_cols: usize,
        new_cols: usize,
    },
    /// Rows `[old_dim .. old_dim + delta]` appended along dim 0 (`[old_dim -> new_dim, d_out]`).
    AppendRows {
        old_param_id: ParamId,
        new_param_id: ParamId,
        old_rows: usize,
        new_rows: usize,
        cols: usize,
    },
    /// Columns selected by `kept_indices` along dim 1 (`[d_in, kept_indices.len()]`).
    SelectCols {
        old_param_id: ParamId,
        new_param_id: ParamId,
        rows: usize,
        old_cols: usize,
        kept_indices: Vec<usize>,
    },
    /// Rows selected by `kept_indices` along dim 0 (`[kept_indices.len(), d_out]`).
    SelectRows {
        old_param_id: ParamId,
        new_param_id: ParamId,
        old_rows: usize,
        cols: usize,
        kept_indices: Vec<usize>,
    },
    /// Brand-new parameter created by `grow_depth` (optimizer starts with zero moments).
    NewParam { param_id: ParamId },
    /// Parameter removed by `prune_layer` (optimizer drops its moment state).
    DropParam { param_id: ParamId },
}

/// Result of [`grow_ffn_width`].
#[derive(Clone, Debug)]
pub struct GrowWidthReport {
    pub layer_idx: usize,
    pub old_d_ffn: usize,
    pub new_d_ffn: usize,
    pub delta_ch: usize,
    /// Parameter IDs newly created / expanded in this layer (eligible for Cold-Start LR Boost).
    pub boosted_param_ids: Vec<ParamId>,
    /// Optimizer state migration ops preserving existing slices and zero-initializing new slices.
    pub optimizer_ops: Vec<OptimizerResizeOp>,
}

/// Result of [`grow_depth`].
#[derive(Clone, Debug)]
pub struct GrowDepthReport {
    pub insert_idx: usize,
    pub old_n_layers: usize,
    pub new_n_layers: usize,
    pub new_layer_d_ffn: usize,
    /// All trainable parameter IDs belonging to the newly inserted block (eligible for Cold-Start LR Boost).
    pub boosted_param_ids: Vec<ParamId>,
    /// Optimizer state migration ops.
    pub optimizer_ops: Vec<OptimizerResizeOp>,
}

/// Per-layer FFN channel importance profile computed over a validation forward pass.
#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct FfnLayerImportance {
    pub layer_idx: usize,
    pub d_ffn: usize,
    /// Mean LIF firing rate `r_{l,i}` for each channel `i in 0..d_ffn`.
    pub mean_fire_rate: Vec<f32>,
    /// Ternary output weight L1 norm `||W_{q,out,l,i}||_1` for each channel `i in 0..d_ffn`.
    pub out_weight_l1: Vec<f32>,
    /// Combined importance score `I_{l,i} = r_{l,i} * ||W_{q,out,l,i}||_1`.
    pub importance: Vec<f32>,
}

/// Model-wide FFN importance profile across all layers.
#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct FfnImportanceProfile {
    pub tokens_profiled: usize,
    pub layers: Vec<FfnLayerImportance>,
}

/// Result of [`prune_ffn_channels`].
#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct PruneFfnReport {
    pub layer_idx: usize,
    pub old_d_ffn: usize,
    pub new_d_ffn: usize,
    pub dropped_ch: usize,
    /// Fraction of channels retained (`new_d_ffn / old_d_ffn`).
    pub retained_ratio: f32,
    /// Kept channel indices (sorted ascending, length == `new_d_ffn`).
    pub kept_indices: Vec<usize>,
    /// Optimizer state migration ops (excluded from serde).
    #[serde(skip)]
    pub optimizer_ops: Vec<OptimizerResizeOp>,
}

/// Result of [`measure_layer_contribution`].
#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct LayerContributionReport {
    pub layer_idx: usize,
    /// Mean residual contribution ratio `S_depth = E[||block(x)||_2 / (||x||_2 + eps)]`.
    pub residual_contribution: f32,
    /// Mean LIF firing rate across the layer's TimeMix and ChannelMix neurons.
    pub mean_fire_rate: f32,
    /// Tokens evaluated.
    pub tokens_measured: usize,
}

/// Result of [`prune_layer`].
#[derive(Clone, Debug)]
pub struct PruneLayerReport {
    pub removed_layer_idx: usize,
    pub old_n_layers: usize,
    pub new_n_layers: usize,
    pub removed_d_ffn: usize,
    pub optimizer_ops: Vec<OptimizerResizeOp>,
}

/// Safely invalidates or rebuilds a `--train-fast` [`StepWeightCache`] after any topology
/// mutation (`grow_ffn_width`, `grow_depth`, `prune_ffn_channels`, `prune_layer`).
pub fn refresh_or_invalidate_step_cache(
    cache: &mut StepWeightCache,
    model: Option<&SpikingRwkv>,
) {
    cache.invalidate();
    if let Some(m) = model {
        cache.refresh(m);
    }
}

// ============================================================================
// Internal Helpers (Deterministic Gaussian PRNG, Autodiff/Param Preservation)
// ============================================================================

struct TopologyRng {
    state: u64,
    spare: Option<f64>,
}

impl TopologyRng {
    fn new(seed: u64) -> Self {
        Self {
            state: seed ^ 0x9e37_79b9_7f4a_7c15,
            spare: None,
        }
    }

    #[inline]
    fn next_u64(&mut self) -> u64 {
        self.state = self.state.wrapping_add(0x9e37_79b9_7f4a_7c15);
        let mut z = self.state;
        z = (z ^ (z >> 30)).wrapping_mul(0xbf58_476d_1ce4_e5b9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94d0_49bb_1331_11eb);
        z ^ (z >> 31)
    }

    /// Uniform in `(0.0, 1.0]`.
    #[inline]
    fn next_f64_unit_open(&mut self) -> f64 {
        let bits = self.next_u64() >> 11; // 53 bits
        ((bits as f64) + 0.5) / ((1u64 << 53) as f64)
    }

    /// Standard Gaussian `N(0, 1)` via Box-Muller transform.
    fn next_normal(&mut self, std: f64) -> f32 {
        if let Some(s) = self.spare.take() {
            return (s * std) as f32;
        }
        let u1 = self.next_f64_unit_open().max(1e-300);
        let u2 = self.next_f64_unit_open();
        let r = (-2.0 * u1.ln()).sqrt();
        let theta = 2.0 * std::f64::consts::PI * u2;
        let z0 = r * theta.cos();
        let z1 = r * theta.sin();
        self.spare = Some(z1);
        (z0 * std) as f32
    }

    fn fill_normal(&mut self, len: usize, std: f64) -> Vec<f32> {
        (0..len).map(|_| self.next_normal(std)).collect()
    }
}

/// Captures device, autodiff, checkpointing strategy, and `require_grad` metadata from an
/// existing template `Param<Tensor<2>>` and builds a brand-new FP32 `Param<Tensor<2>>` with a
/// fresh [`ParamId`].
fn make_param_2d_like(
    template: &Param<Tensor<2>>,
    data: Vec<f32>,
    dims: [usize; 2],
) -> Param<Tensor<2>> {
    let old_val = template.val();
    let is_ad = old_val.is_autodiff();
    let ad_strategy = old_val.gradient_checkpointing_strategy();
    let req_grad = template.is_require_grad();
    let target_device = old_val.device();

    let mut t = Tensor::<2>::from_data(TensorData::new(data, dims), &target_device);
    if is_ad && !t.is_autodiff() {
        t = t.autodiff();
    }
    if let Some(s) = ad_strategy {
        t = t.with_gradient_checkpointing_strategy(s);
    }
    if is_ad && req_grad {
        t = t.set_require_grad(true);
    }
    Param::initialized(ParamId::new(), t).set_require_grad(req_grad)
}

fn read_param_2d_f32(param: &Param<Tensor<2>>) -> Result<Vec<f32>, String> {
    param
        .val()
        .without_autodiff()
        .cast(FloatDType::F32)
        .into_data()
        .try_to_vec::<f32>()
        .map_err(|e| format!("failed to read 2D param as Vec<f32>: {e:?}"))
}

struct AutodiffMatchMapper {
    is_autodiff: bool,
    strategy: Option<GradientCheckpointingStrategy>,
    require_grad: bool,
}

impl ModuleMapper for AutodiffMatchMapper {
    fn map_float<const D: usize>(&mut self, param: Param<Tensor<D>>) -> Param<Tensor<D>> {
        let id = param.id;
        let val = param.val();
        if self.is_autodiff {
            let mut t = if val.is_autodiff() {
                val
            } else {
                val.autodiff()
            };
            if let Some(s) = self.strategy {
                t = t.with_gradient_checkpointing_strategy(s);
            }
            if self.require_grad {
                t = t.set_require_grad(true);
            }
            Param::initialized(id, t).set_require_grad(self.require_grad)
        } else {
            let t = val.without_autodiff();
            Param::initialized(id, t).set_require_grad(self.require_grad)
        }
    }
}

struct ParamIdCollector {
    ids: Vec<ParamId>,
}

impl ModuleVisitor for ParamIdCollector {
    fn visit_float<const D: usize>(&mut self, param: &Param<Tensor<D>>) {
        self.ids.push(param.id);
    }
}

fn collect_param_ids<M: Module>(module: &M) -> Vec<ParamId> {
    let mut visitor = ParamIdCollector { ids: Vec::new() };
    module.visit(&mut visitor);
    visitor.ids
}

/// Preserves exact BitNet AbsMean `gamma` and existing ternary codes `W_q_old` when expanding a
/// ternary weight matrix from `N` elements to `N + M` elements by appending `added` (`M` elements):
///
/// - Zero-quantized existing entries (`W_q_old == 0`) remain untouched so they stay `0`.
/// - Non-zero-quantized existing entries (`W_q_old in {-1, +1}`) are rescaled by `c >= 1.0` so
///   `(sum(|W_old_adjusted|) + sum(|added|)) / (N + M) == mean(|W_old|)` while every `±1` entry
///   remains strictly above `0.5 * gamma_old` and clamps back to the exact same `±1`!
/// - If `sum(|added|)` already exceeds `M * mean(|W_old|)`, `added` is scaled down to match
///   `M * mean(|W_old|)` so `W_old` stays 100% untouched and `gamma_new == gamma_old`!
fn preserve_ternary_gamma_on_expand(
    old_weights: &mut [f32],
    old_w_q: &[f32],
    gamma_old: f32,
    added: &mut [f32],
) {
    let n = old_weights.len();
    let m = added.len();
    if n == 0 || m == 0 {
        return;
    }
    debug_assert_eq!(old_weights.len(), old_w_q.len());

    let mut s_old = 0.0f64;
    let mut s_nz = 0.0f64;
    let mut max_nz_idx: Option<usize> = None;
    let mut max_nz_abs = -1.0f32;
    for (idx, (&w, &wq)) in old_weights.iter().zip(old_w_q.iter()).enumerate() {
        let aw = (w as f64).abs();
        s_old += aw;
        if wq.abs() > 0.5 {
            s_nz += aw;
            if w.abs() > max_nz_abs {
                max_nz_abs = w.abs();
                max_nz_idx = Some(idx);
            }
        }
    }
    let gamma_target = gamma_old as f64;
    let s_target = gamma_target * ((n + m) as f64);
    let s_add: f64 = added.iter().map(|&v| (v as f64).abs()).sum();

    if gamma_target > (BITLINEAR_GAMMA_EPS as f64) && s_nz > 0.0 {
        let target_add_budget = (s_target - s_old).max(0.0);
        if s_add <= target_add_budget {
            let scale_nz = 1.0 + (target_add_budget - s_add) / s_nz;
            for (w, &wq) in old_weights.iter_mut().zip(old_w_q.iter()) {
                if wq.abs() > 0.5 {
                    *w = ((*w as f64) * scale_nz) as f32;
                }
            }
        } else if s_add > 0.0 {
            let scale_add = target_add_budget / s_add;
            for v in added.iter_mut() {
                *v = ((*v as f64) * scale_add) as f32;
            }
        }

        // Exact FP32 sum correction on the largest-magnitude `|W_q| == 1` weight so
        // `mean_f32(|W_new|) == gamma_old` to ~0 ULP without altering any ternary code.
        if let Some(idx) = max_nz_idx {
            let s_actual: f64 = old_weights.iter().map(|&w| (w as f64).abs()).sum::<f64>()
                + added.iter().map(|&v| (v as f64).abs()).sum::<f64>();
            let residual = s_target - s_actual;
            let cur_w = old_weights[idx];
            let new_abs = (cur_w.abs() as f64) + residual;
            if new_abs > 0.6 * gamma_target {
                old_weights[idx] = (new_abs as f32).copysign(cur_w);
            }
        }
    } else if s_add > 0.0 {
        // `mean_old <= BITLINEAR_GAMMA_EPS`: keep `mean(|W_new|) <= BITLINEAR_GAMMA_EPS`
        // so `gamma_new == BITLINEAR_GAMMA_EPS == gamma_old` and `W_old` stays untouched.
        let max_total = ((n + m) as f64) * (BITLINEAR_GAMMA_EPS as f64) * 0.9;
        let max_add = (max_total - s_old).max(0.0);
        if s_add > max_add {
            let scale_add = max_add / s_add;
            for v in added.iter_mut() {
                *v = ((*v as f64) * scale_add) as f32;
            }
        }
    }
}

// ============================================================================
// 1. Identity-Preserving Growth Operators
// ============================================================================

/// Expands `SpikingChannelMix` hidden width of `layer_idx` by `delta_ch` (`delta_ch % 32 == 0`)
/// with strict identity-preserving initialization:
/// - Input projection (`k_proj` / `k_proj_bit`) new columns initialized from `Normal(0, 0.02)`
/// - Output residual projection (`v_proj`) new rows initialized to **strict `0.0`**
///
/// Guarantees `max_abs_diff < 1e-5` between pre-growth and post-growth forward outputs.
pub fn grow_ffn_width(
    mut model: SpikingRwkv,
    layer_idx: usize,
    delta_ch: usize,
    seed: u64,
) -> Result<(SpikingRwkv, GrowWidthReport), String> {
    if layer_idx >= model.blocks.len() {
        return Err(format!(
            "grow_ffn_width: layer_idx {layer_idx} out of bounds for n_layers={}",
            model.blocks.len()
        ));
    }
    if delta_ch == 0 || !delta_ch.is_multiple_of(FFN_CHANNEL_ALIGN) {
        return Err(format!(
            "grow_ffn_width: delta_ch ({delta_ch}) must be a positive multiple of {FFN_CHANNEL_ALIGN}"
        ));
    }

    let d_model = model.config.d_model;
    let old_d_ffn = model.blocks[layer_idx].channel_mix.d_ffn;
    let new_d_ffn = old_d_ffn
        .checked_add(delta_ch)
        .ok_or_else(|| "grow_ffn_width: new_d_ffn overflow".to_string())?;

    let mut next_widths = model.config.resolved_d_ffn_per_layer();
    next_widths[layer_idx] = new_d_ffn;
    let mut trial_cfg = model.config.clone();
    trial_cfg.d_ffn_per_layer = Some(next_widths.clone());
    trial_cfg.try_validate_d_ffn_per_layer(true)?;

    let mut rng =
        TopologyRng::new(seed ^ ((layer_idx as u64).wrapping_mul(0x9e37_79b9_7f4a_7c15)));
    let mut boosted_param_ids = Vec::with_capacity(2);
    let mut optimizer_ops = Vec::with_capacity(2);

    let cm = &mut model.blocks[layer_idx].channel_mix;

    // 1. Expand k_proj / k_proj_bit: [d_model, old_d_ffn] -> [d_model, new_d_ffn]
    let mut added_k = rng.fill_normal(d_model * delta_ch, 0.02);
    if let Some(k_bit) = &mut cm.k_proj_bit {
        let old_param_id = k_bit.weight.id;
        let mut old_w = read_param_2d_f32(&k_bit.weight)?;
        let (w_q_old_t, gamma_old_t) = k_bit.ternary_weights_and_gamma();
        let gamma_old = gamma_old_t
            .without_autodiff()
            .cast(FloatDType::F32)
            .into_scalar::<f32>();
        let w_q_old = w_q_old_t
            .without_autodiff()
            .cast(FloatDType::F32)
            .into_data()
            .try_to_vec::<f32>()
            .map_err(|e| format!("failed to read k_proj_bit w_q: {e:?}"))?;

        preserve_ternary_gamma_on_expand(&mut old_w, &w_q_old, gamma_old, &mut added_k);

        let mut new_w = vec![0.0f32; d_model * new_d_ffn];
        for r in 0..d_model {
            let dst_base = r * new_d_ffn;
            let src_base = r * old_d_ffn;
            let add_base = r * delta_ch;
            new_w[dst_base..dst_base + old_d_ffn]
                .copy_from_slice(&old_w[src_base..src_base + old_d_ffn]);
            new_w[dst_base + old_d_ffn..dst_base + new_d_ffn]
                .copy_from_slice(&added_k[add_base..add_base + delta_ch]);
        }

        let new_param = make_param_2d_like(&k_bit.weight, new_w, [d_model, new_d_ffn]);
        let new_param_id = new_param.id;
        k_bit.weight = new_param;
        k_bit.d_out = new_d_ffn;

        boosted_param_ids.push(new_param_id);
        optimizer_ops.push(OptimizerResizeOp::AppendCols {
            old_param_id,
            new_param_id,
            rows: d_model,
            old_cols: old_d_ffn,
            new_cols: new_d_ffn,
        });
    } else if let Some(k_dense) = &mut cm.k_proj {
        let old_param_id = k_dense.weight.id;
        let old_w = read_param_2d_f32(&k_dense.weight)?;

        let mut new_w = vec![0.0f32; d_model * new_d_ffn];
        for r in 0..d_model {
            let dst_base = r * new_d_ffn;
            let src_base = r * old_d_ffn;
            let add_base = r * delta_ch;
            new_w[dst_base..dst_base + old_d_ffn]
                .copy_from_slice(&old_w[src_base..src_base + old_d_ffn]);
            new_w[dst_base + old_d_ffn..dst_base + new_d_ffn]
                .copy_from_slice(&added_k[add_base..add_base + delta_ch]);
        }

        let new_param = make_param_2d_like(&k_dense.weight, new_w, [d_model, new_d_ffn]);
        let new_param_id = new_param.id;
        k_dense.weight = new_param;

        boosted_param_ids.push(new_param_id);
        optimizer_ops.push(OptimizerResizeOp::AppendCols {
            old_param_id,
            new_param_id,
            rows: d_model,
            old_cols: old_d_ffn,
            new_cols: new_d_ffn,
        });
    } else {
        return Err("grow_ffn_width: ChannelMix has neither k_proj nor k_proj_bit".to_string());
    }

    // 2. Expand v_proj (BitLinear or dense Linear): [old_d_ffn, d_model] -> [new_d_ffn, d_model]
    //    New rows are strictly 0.0 so new channels contribute exact 0.0 to the residual stream.
    let mut added_v = vec![0.0f32; delta_ch * d_model];
    if let Some(v_bit) = &mut cm.v_proj.bit {
        let old_param_id = v_bit.weight.id;
        let mut old_w = read_param_2d_f32(&v_bit.weight)?;
        let (w_q_old_t, gamma_old_t) = v_bit.ternary_weights_and_gamma();
        let gamma_old = gamma_old_t
            .without_autodiff()
            .cast(FloatDType::F32)
            .into_scalar::<f32>();
        let w_q_old = w_q_old_t
            .without_autodiff()
            .cast(FloatDType::F32)
            .into_data()
            .try_to_vec::<f32>()
            .map_err(|e| format!("failed to read v_proj.bit w_q: {e:?}"))?;

        preserve_ternary_gamma_on_expand(&mut old_w, &w_q_old, gamma_old, &mut added_v);
        debug_assert!(added_v.iter().all(|&x| x == 0.0));

        let mut new_w = Vec::with_capacity(new_d_ffn * d_model);
        new_w.extend_from_slice(&old_w);
        new_w.extend_from_slice(&added_v);

        let new_param = make_param_2d_like(&v_bit.weight, new_w, [new_d_ffn, d_model]);
        let new_param_id = new_param.id;
        v_bit.weight = new_param;
        v_bit.d_in = new_d_ffn;
        cm.v_proj.d_in = new_d_ffn;

        boosted_param_ids.push(new_param_id);
        optimizer_ops.push(OptimizerResizeOp::AppendRows {
            old_param_id,
            new_param_id,
            old_rows: old_d_ffn,
            new_rows: new_d_ffn,
            cols: d_model,
        });
    } else if let Some(v_dense) = &mut cm.v_proj.dense {
        let old_param_id = v_dense.weight.id;
        let old_w = read_param_2d_f32(&v_dense.weight)?;

        let mut new_w = Vec::with_capacity(new_d_ffn * d_model);
        new_w.extend_from_slice(&old_w);
        new_w.extend_from_slice(&added_v);

        let new_param = make_param_2d_like(&v_dense.weight, new_w, [new_d_ffn, d_model]);
        let new_param_id = new_param.id;
        v_dense.weight = new_param;
        cm.v_proj.d_in = new_d_ffn;

        boosted_param_ids.push(new_param_id);
        optimizer_ops.push(OptimizerResizeOp::AppendRows {
            old_param_id,
            new_param_id,
            old_rows: old_d_ffn,
            new_rows: new_d_ffn,
            cols: d_model,
        });
    } else {
        return Err("grow_ffn_width: ChannelMix v_proj has neither bit nor dense".to_string());
    }

    cm.d_ffn = new_d_ffn;
    model.config.d_ffn_per_layer = Some(next_widths);

    Ok((
        model,
        GrowWidthReport {
            layer_idx,
            old_d_ffn,
            new_d_ffn,
            delta_ch,
            boosted_param_ids,
            optimizer_ops,
        },
    ))
}

/// Inserts a new `SpikingRwkvBlock` at `insert_idx` (`0..=n_layers`) with strict
/// identity-preserving initialization:
/// - `SpikingTimeMix::o_proj` and `SpikingChannelMix::v_proj` initialized to **strict `0.0`**
/// - `time_decay_raw` initialized using multiscale log-spacing (`--anchored-decay` compliant)
/// - `d_ffn` defaults to `new_d_ffn.unwrap_or_else(|| model.config().d_ffn())` (validated `% 32 == 0`)
///
/// Guarantees `max_abs_diff < 1e-5` between pre-growth and post-growth forward outputs.
pub fn grow_depth(
    mut model: SpikingRwkv,
    insert_idx: usize,
    new_d_ffn: Option<usize>,
    seed: u64,
) -> Result<(SpikingRwkv, GrowDepthReport), String> {
    let old_n_layers = model.blocks.len();
    if insert_idx > old_n_layers {
        return Err(format!(
            "grow_depth: insert_idx ({insert_idx}) > n_layers ({old_n_layers})"
        ));
    }

    let d_model = model.config.d_model;
    let d_ffn = new_d_ffn.unwrap_or_else(|| model.config.d_ffn());
    let min_floor = min_ffn_width_for_model(d_model);
    if d_ffn == 0 || !d_ffn.is_multiple_of(FFN_CHANNEL_ALIGN) {
        return Err(format!(
            "grow_depth: new_d_ffn ({d_ffn}) must be a positive multiple of {FFN_CHANNEL_ALIGN}"
        ));
    }
    if d_ffn < min_floor {
        return Err(format!(
            "grow_depth: new_d_ffn ({d_ffn}) must be >= {min_floor} for d_model={d_model}"
        ));
    }

    let mut next_widths = model.config.resolved_d_ffn_per_layer();
    next_widths.insert(insert_idx, d_ffn);
    let mut trial_cfg = model.config.clone();
    trial_cfg.n_layers = old_n_layers + 1;
    trial_cfg.d_ffn_per_layer = Some(next_widths.clone());
    trial_cfg.try_validate_d_ffn_per_layer(true)?;

    let embed_val = model.embed.weight.val();
    let is_ad = embed_val.is_autodiff();
    let ad_strategy = embed_val.gradient_checkpointing_strategy();
    let target_device = embed_val.device();

    // Create pure-RWKV block with multiscale log-spaced decay (`anchored_decay` compliant).
    let mut new_block = SpikingRwkvBlock::new_rwkv_with_d_ffn(&model.config, d_ffn, &target_device);

    // Deterministically seed-initialize non-zero projections and strictly zero-initialize
    // both residual output projections (`time_mix.o_proj` and `channel_mix.v_proj`).
    let mut rng =
        TopologyRng::new(seed ^ ((insert_idx as u64).wrapping_mul(0x517c_c1b7_2722_0a95)));
    let base_std = 1.0 / (d_model as f64).sqrt();
    let v_std = 1.5 / (d_model as f64).sqrt();

    let init_2d = |rows: usize, cols: usize, data: Vec<f32>| -> Param<Tensor<2>> {
        Param::initialized(
            ParamId::new(),
            Tensor::<2>::from_data(TensorData::new(data, [rows, cols]), &target_device),
        )
        .set_require_grad(true)
    };

    if let Some(tm) = &mut new_block.time_mix {
        if let Some(r) = &mut tm.r_proj {
            r.weight = init_2d(d_model, d_model, rng.fill_normal(d_model * d_model, base_std));
        }
        if let Some(k) = &mut tm.k_proj {
            k.weight = init_2d(d_model, d_model, rng.fill_normal(d_model * d_model, base_std));
        }
        if let Some(v) = &mut tm.v_proj {
            v.weight = init_2d(d_model, d_model, rng.fill_normal(d_model * d_model, v_std));
        }
        if let Some(r) = &mut tm.r_proj_bit {
            r.weight = init_2d(d_model, d_model, rng.fill_normal(d_model * d_model, base_std));
        }
        if let Some(k) = &mut tm.k_proj_bit {
            k.weight = init_2d(d_model, d_model, rng.fill_normal(d_model * d_model, base_std));
        }
        if let Some(v) = &mut tm.v_proj_bit {
            v.weight = init_2d(d_model, d_model, rng.fill_normal(d_model * d_model, v_std));
        }
        if let Some(w1) = &mut tm.decay_w1 {
            let rank = model.config.decay_lora_rank;
            w1.weight = init_2d(d_model, rank, rng.fill_normal(d_model * rank, base_std));
        }
        if let Some(w2) = &mut tm.decay_w2 {
            let rank = model.config.decay_lora_rank;
            w2.weight = init_2d(rank, d_model, rng.fill_normal(rank * d_model, 1e-3));
        }

        // Strict zero-init on TimeMix output residual projection (`o_proj`).
        if let Some(o_bit) = &mut tm.o_proj.bit {
            o_bit.weight = init_2d(d_model, d_model, vec![0.0f32; d_model * d_model]);
        }
        if let Some(o_dense) = &mut tm.o_proj.dense {
            o_dense.weight = init_2d(d_model, d_model, vec![0.0f32; d_model * d_model]);
        }
    }

    {
        let cm = &mut new_block.channel_mix;
        if let Some(k) = &mut cm.k_proj {
            k.weight = init_2d(d_model, d_ffn, rng.fill_normal(d_model * d_ffn, base_std));
        }
        if let Some(r) = &mut cm.r_proj {
            r.weight = init_2d(d_model, d_model, rng.fill_normal(d_model * d_model, base_std));
        }
        if let Some(k) = &mut cm.k_proj_bit {
            k.weight = init_2d(d_model, d_ffn, rng.fill_normal(d_model * d_ffn, base_std));
        }
        if let Some(r) = &mut cm.r_proj_bit {
            r.weight = init_2d(d_model, d_model, rng.fill_normal(d_model * d_model, base_std));
        }

        // Strict zero-init on ChannelMix output residual projection (`v_proj`).
        if let Some(v_bit) = &mut cm.v_proj.bit {
            v_bit.weight = init_2d(d_ffn, d_model, vec![0.0f32; d_ffn * d_model]);
        }
        if let Some(v_dense) = &mut cm.v_proj.dense {
            v_dense.weight = init_2d(d_ffn, d_model, vec![0.0f32; d_ffn * d_model]);
        }
    }

    let mut ad_mapper = AutodiffMatchMapper {
        is_autodiff: is_ad,
        strategy: ad_strategy,
        require_grad: true,
    };
    let new_block = new_block.map(&mut ad_mapper);

    let boosted_param_ids = collect_param_ids(&new_block);
    let optimizer_ops: Vec<OptimizerResizeOp> = boosted_param_ids
        .iter()
        .copied()
        .map(|param_id| OptimizerResizeOp::NewParam { param_id })
        .collect();

    model.blocks.insert(insert_idx, new_block);
    let new_n_layers = model.blocks.len();
    model.config.n_layers = new_n_layers;
    model.config.d_ffn_per_layer = Some(next_widths);

    // Shift any hybrid layer indices at or after `insert_idx`.
    for idx in &mut model.config.hybrid.ttt_layers {
        if *idx >= insert_idx {
            *idx += 1;
        }
    }
    for idx in &mut model.config.hybrid.swa_layers {
        if *idx >= insert_idx {
            *idx += 1;
        }
    }

    Ok((
        model,
        GrowDepthReport {
            insert_idx,
            old_n_layers,
            new_n_layers,
            new_layer_d_ffn: d_ffn,
            boosted_param_ids,
            optimizer_ops,
        },
    ))
}

// ============================================================================
// 2. Importance Profiler & Physical Pruning
// ============================================================================

/// Profiles per-layer FFN channel importance `I_{l,i} = r_{l,i} * ||W_{q,out,l,i}||_1`
/// over one or more validation token batches (`[B, T]`).
pub fn profile_ffn_importance(
    model: &SpikingRwkv,
    token_batches: &[Tensor<2, Int>],
) -> Result<FfnImportanceProfile, String> {
    if token_batches.is_empty() {
        return Err("profile_ffn_importance: token_batches must not be empty".to_string());
    }

    let valid_model = model.valid();
    let n_layers = valid_model.blocks.len();

    // Precompute per-layer output weight L1 norms `||W_{q,out,l,i}||_1` for each channel i.
    let mut out_weight_l1_per_layer: Vec<Vec<f32>> = Vec::with_capacity(n_layers);
    let mut fire_sums: Vec<Vec<f64>> = Vec::with_capacity(n_layers);

    for (l, block) in valid_model.blocks.iter().enumerate() {
        let d_ffn = block.channel_mix.d_ffn;
        let l1_vec = if let Some(bit) = &block.channel_mix.v_proj.bit {
            let (w_q, _) = bit.ternary_weights_and_gamma();
            w_q.without_autodiff()
                .cast(FloatDType::F32)
                .abs()
                .sum_dim(1)
                .reshape([d_ffn])
                .into_data()
                .try_to_vec::<f32>()
                .map_err(|e| format!("layer {l} v_proj.bit L1 norm failed: {e:?}"))?
        } else if let Some(dense) = &block.channel_mix.v_proj.dense {
            dense
                .weight
                .val()
                .without_autodiff()
                .cast(FloatDType::F32)
                .abs()
                .sum_dim(1)
                .reshape([d_ffn])
                .into_data()
                .try_to_vec::<f32>()
                .map_err(|e| format!("layer {l} v_proj.dense L1 norm failed: {e:?}"))?
        } else {
            return Err(format!(
                "profile_ffn_importance: layer {l} v_proj has neither bit nor dense"
            ));
        };
        out_weight_l1_per_layer.push(l1_vec);
        fire_sums.push(vec![0.0f64; d_ffn]);
    }

    let mut tokens_profiled = 0usize;
    for batch in token_batches {
        let tokens = batch.clone().without_autodiff();
        let [b_sz, t_len] = tokens.dims();
        let n_tok = b_sz * t_len;
        if n_tok == 0 {
            continue;
        }
        let mut x = valid_model.embed.forward(tokens);
        for (l, block) in valid_model.blocks.iter().enumerate() {
            let h1 = block.ln1.forward(x.clone());
            let tm_delta = if let Some(tm) = &block.time_mix {
                tm.forward(h1).out.cast(FloatDType::F32)
            } else if let Some(swa) = &block.swa_time_mix {
                swa.forward(h1).cast(FloatDType::F32)
            } else if let Some(ttt) = &block.ttt_time_mix {
                ttt.forward(h1).cast(FloatDType::F32)
            } else {
                return Err(format!(
                    "profile_ffn_importance: layer {l} has no active TimeMix"
                ));
            };
            x = x + tm_delta;

            let h2 = block.ln2.forward(x.clone());
            let (cm_out, ch_fire_sum) = block.channel_mix.forward_with_channel_fire_sum(h2);
            for (acc, &cnt) in fire_sums[l].iter_mut().zip(ch_fire_sum.iter()) {
                *acc += cnt as f64;
            }
            x = x + cm_out.cast(FloatDType::F32);
        }
        tokens_profiled += n_tok;
    }

    if tokens_profiled == 0 {
        return Err("profile_ffn_importance: total tokens profiled is 0".to_string());
    }

    let denom = tokens_profiled as f64;
    let mut layers = Vec::with_capacity(n_layers);
    for (l, (fsum, out_l1)) in fire_sums
        .into_iter()
        .zip(out_weight_l1_per_layer)
        .enumerate()
    {
        let d_ffn = fsum.len();
        let mean_fire_rate: Vec<f32> = fsum.iter().map(|&s| (s / denom) as f32).collect();
        let importance: Vec<f32> = mean_fire_rate
            .iter()
            .zip(out_l1.iter())
            .map(|(&r, &l1)| r * l1)
            .collect();
        layers.push(FfnLayerImportance {
            layer_idx: l,
            d_ffn,
            mean_fire_rate,
            out_weight_l1: out_l1,
            importance,
        });
    }

    Ok(FfnImportanceProfile {
        tokens_profiled,
        layers,
    })
}

/// Physically prunes the lowest-importance FFN channels from `layer_idx` in multiples of `32`,
/// enforcing `new_d_ffn >= min_ffn_width_for_model(d_model)` and `new_d_ffn % 32 == 0`.
///
/// - `min_importance`: channels with `I_{l,i} < min_importance` are eligible for pruning.
/// - `target_drop_multiple_of_32`: optional explicit cap/target on channels to drop (must be `% 32 == 0`).
pub fn prune_ffn_channels(
    mut model: SpikingRwkv,
    layer_idx: usize,
    layer_profile: &FfnLayerImportance,
    min_importance: f32,
    target_drop_multiple_of_32: Option<usize>,
) -> Result<(SpikingRwkv, PruneFfnReport), String> {
    if layer_idx >= model.blocks.len() {
        return Err(format!(
            "prune_ffn_channels: layer_idx {layer_idx} out of bounds for n_layers={}",
            model.blocks.len()
        ));
    }
    if layer_profile.layer_idx != layer_idx {
        return Err(format!(
            "prune_ffn_channels: profile layer_idx ({}) != target layer_idx ({layer_idx})",
            layer_profile.layer_idx
        ));
    }
    if min_importance.is_nan() || min_importance < 0.0 {
        return Err(format!(
            "prune_ffn_channels: min_importance ({min_importance}) must be non-negative and not NaN"
        ));
    }
    if let Some(target) = target_drop_multiple_of_32
        && !target.is_multiple_of(FFN_CHANNEL_ALIGN)
    {
        return Err(format!(
            "prune_ffn_channels: target_drop_multiple_of_32 ({target}) must be a multiple of {FFN_CHANNEL_ALIGN}"
        ));
    }

    let d_model = model.config.d_model;
    let old_d_ffn = model.blocks[layer_idx].channel_mix.d_ffn;
    if layer_profile.d_ffn != old_d_ffn || layer_profile.importance.len() != old_d_ffn {
        return Err(format!(
            "prune_ffn_channels: profile d_ffn ({}, len={}) != model layer {layer_idx} d_ffn ({old_d_ffn})",
            layer_profile.d_ffn,
            layer_profile.importance.len()
        ));
    }

    let min_floor = min_ffn_width_for_model(d_model);
    let max_droppable = align_down_32(old_d_ffn.saturating_sub(min_floor));
    let eligible_count = layer_profile
        .importance
        .iter()
        .filter(|&&imp| imp < min_importance)
        .count();
    let aligned_eligible = align_down_32(eligible_count);
    let drop_ch = match target_drop_multiple_of_32 {
        Some(cap) => aligned_eligible.min(cap).min(max_droppable),
        None => aligned_eligible.min(max_droppable),
    };

    if drop_ch == 0 {
        return Ok((
            model,
            PruneFfnReport {
                layer_idx,
                old_d_ffn,
                new_d_ffn: old_d_ffn,
                dropped_ch: 0,
                retained_ratio: 1.0,
                kept_indices: (0..old_d_ffn).collect(),
                optimizer_ops: Vec::new(),
            },
        ));
    }

    let new_d_ffn = old_d_ffn - drop_ch;
    let mut next_widths = model.config.resolved_d_ffn_per_layer();
    next_widths[layer_idx] = new_d_ffn;
    let mut trial_cfg = model.config.clone();
    trial_cfg.d_ffn_per_layer = Some(next_widths.clone());
    trial_cfg.try_validate_d_ffn_per_layer(true)?;

    // Rank channels ascending by (importance, channel_idx) and drop the lowest `drop_ch`.
    let mut ranked: Vec<(usize, f32)> = layer_profile
        .importance
        .iter()
        .copied()
        .enumerate()
        .collect();
    ranked.sort_by(|(i_a, imp_a), (i_b, imp_b)| imp_a.total_cmp(imp_b).then_with(|| i_a.cmp(i_b)));

    let mut kept_indices: Vec<usize> = ranked[drop_ch..].iter().map(|&(idx, _)| idx).collect();
    kept_indices.sort_unstable();
    debug_assert_eq!(kept_indices.len(), new_d_ffn);

    let mut optimizer_ops = Vec::with_capacity(2);
    let cm = &mut model.blocks[layer_idx].channel_mix;

    // 1. Physically slice k_proj / k_proj_bit columns: [d_model, old_d_ffn] -> [d_model, new_d_ffn]
    if let Some(k_bit) = &mut cm.k_proj_bit {
        let old_param_id = k_bit.weight.id;
        let old_w = read_param_2d_f32(&k_bit.weight)?;
        let mut new_w = Vec::with_capacity(d_model * new_d_ffn);
        for r in 0..d_model {
            let row_base = r * old_d_ffn;
            for &c in &kept_indices {
                new_w.push(old_w[row_base + c]);
            }
        }
        let new_param = make_param_2d_like(&k_bit.weight, new_w, [d_model, new_d_ffn]);
        let new_param_id = new_param.id;
        k_bit.weight = new_param;
        k_bit.d_out = new_d_ffn;
        optimizer_ops.push(OptimizerResizeOp::SelectCols {
            old_param_id,
            new_param_id,
            rows: d_model,
            old_cols: old_d_ffn,
            kept_indices: kept_indices.clone(),
        });
    } else if let Some(k_dense) = &mut cm.k_proj {
        let old_param_id = k_dense.weight.id;
        let old_w = read_param_2d_f32(&k_dense.weight)?;
        let mut new_w = Vec::with_capacity(d_model * new_d_ffn);
        for r in 0..d_model {
            let row_base = r * old_d_ffn;
            for &c in &kept_indices {
                new_w.push(old_w[row_base + c]);
            }
        }
        let new_param = make_param_2d_like(&k_dense.weight, new_w, [d_model, new_d_ffn]);
        let new_param_id = new_param.id;
        k_dense.weight = new_param;
        optimizer_ops.push(OptimizerResizeOp::SelectCols {
            old_param_id,
            new_param_id,
            rows: d_model,
            old_cols: old_d_ffn,
            kept_indices: kept_indices.clone(),
        });
    } else {
        return Err("prune_ffn_channels: ChannelMix has neither k_proj nor k_proj_bit".to_string());
    }

    // 2. Physically slice v_proj rows: [old_d_ffn, d_model] -> [new_d_ffn, d_model]
    if let Some(v_bit) = &mut cm.v_proj.bit {
        let old_param_id = v_bit.weight.id;
        let old_w = read_param_2d_f32(&v_bit.weight)?;
        let mut new_w = Vec::with_capacity(new_d_ffn * d_model);
        for &r in &kept_indices {
            let row_base = r * d_model;
            new_w.extend_from_slice(&old_w[row_base..row_base + d_model]);
        }
        let new_param = make_param_2d_like(&v_bit.weight, new_w, [new_d_ffn, d_model]);
        let new_param_id = new_param.id;
        v_bit.weight = new_param;
        v_bit.d_in = new_d_ffn;
        cm.v_proj.d_in = new_d_ffn;
        optimizer_ops.push(OptimizerResizeOp::SelectRows {
            old_param_id,
            new_param_id,
            old_rows: old_d_ffn,
            cols: d_model,
            kept_indices: kept_indices.clone(),
        });
    } else if let Some(v_dense) = &mut cm.v_proj.dense {
        let old_param_id = v_dense.weight.id;
        let old_w = read_param_2d_f32(&v_dense.weight)?;
        let mut new_w = Vec::with_capacity(new_d_ffn * d_model);
        for &r in &kept_indices {
            let row_base = r * d_model;
            new_w.extend_from_slice(&old_w[row_base..row_base + d_model]);
        }
        let new_param = make_param_2d_like(&v_dense.weight, new_w, [new_d_ffn, d_model]);
        let new_param_id = new_param.id;
        v_dense.weight = new_param;
        cm.v_proj.d_in = new_d_ffn;
        optimizer_ops.push(OptimizerResizeOp::SelectRows {
            old_param_id,
            new_param_id,
            old_rows: old_d_ffn,
            cols: d_model,
            kept_indices: kept_indices.clone(),
        });
    } else {
        return Err("prune_ffn_channels: ChannelMix v_proj has neither bit nor dense".to_string());
    }

    cm.d_ffn = new_d_ffn;
    model.config.d_ffn_per_layer = Some(next_widths);

    let retained_ratio = (new_d_ffn as f32) / (old_d_ffn as f32);

    Ok((
        model,
        PruneFfnReport {
            layer_idx,
            old_d_ffn,
            new_d_ffn,
            dropped_ch: drop_ch,
            retained_ratio,
            kept_indices,
            optimizer_ops,
        },
    ))
}

/// Measures a layer's residual output contribution `S_depth = E[||block(x)||_2 / (||x||_2 + eps)]`
/// and average LIF firing rate over validation token batches.
pub fn measure_layer_contribution(
    model: &SpikingRwkv,
    layer_idx: usize,
    token_batches: &[Tensor<2, Int>],
) -> Result<LayerContributionReport, String> {
    if layer_idx >= model.blocks.len() {
        return Err(format!(
            "measure_layer_contribution: layer_idx {layer_idx} out of bounds for n_layers={}",
            model.blocks.len()
        ));
    }
    if token_batches.is_empty() {
        return Err("measure_layer_contribution: token_batches must not be empty".to_string());
    }

    let valid_model = model.valid();
    let d_model_f = valid_model.config.d_model as f64;
    let d_ffn_f = valid_model.blocks[layer_idx].channel_mix.d_ffn as f64;

    let mut contrib_sum = 0.0f64;
    let mut fire_rate_weighted_sum = 0.0f64;
    let mut tokens_measured = 0usize;

    for batch in token_batches {
        let tokens = batch.clone().without_autodiff();
        let [b_sz, t_len] = tokens.dims();
        let n_tok = b_sz * t_len;
        if n_tok == 0 {
            continue;
        }
        let mut x = valid_model.embed.forward(tokens);
        for blk in &valid_model.blocks[..layer_idx] {
            x = blk.forward(x).out;
        }

        let x_in = x;
        let blk_out = valid_model.blocks[layer_idx].forward(x_in.clone());
        let delta = (blk_out.out - x_in.clone()).cast(FloatDType::F32);
        let x_in_f32 = x_in.cast(FloatDType::F32);

        let norm_delta = delta.powi_scalar(2).sum_dim(2).sqrt();
        let norm_x = x_in_f32.powi_scalar(2).sum_dim(2).sqrt();
        let ratio = norm_delta / (norm_x + 1e-6);
        let batch_contrib_sum = ratio.sum().into_scalar::<f32>() as f64;
        contrib_sum += batch_contrib_sum;

        let cm_fr = blk_out.chan_fire_rate.into_scalar::<f32>() as f64;
        let batch_fr = if let Some(tm_fr_t) = blk_out.time_fire_rate {
            let tm_fr = tm_fr_t.into_scalar::<f32>() as f64;
            (tm_fr * d_model_f + cm_fr * d_ffn_f) / (d_model_f + d_ffn_f)
        } else {
            cm_fr
        };
        fire_rate_weighted_sum += batch_fr * (n_tok as f64);
        tokens_measured += n_tok;
    }

    if tokens_measured == 0 {
        return Err("measure_layer_contribution: total tokens measured is 0".to_string());
    }

    let denom = tokens_measured as f64;
    Ok(LayerContributionReport {
        layer_idx,
        residual_contribution: (contrib_sum / denom) as f32,
        mean_fire_rate: (fire_rate_weighted_sum / denom) as f32,
        tokens_measured,
    })
}

/// Physically removes block `layer_idx` from `model` (e.g., rolling back a pass-through layer
/// whose `S_depth` fell below threshold), keeping `n_layers >= 1` and updating `d_ffn_per_layer`.
pub fn prune_layer(
    mut model: SpikingRwkv,
    layer_idx: usize,
) -> Result<(SpikingRwkv, PruneLayerReport), String> {
    let old_n_layers = model.blocks.len();
    if old_n_layers <= 1 {
        return Err("prune_layer: cannot prune the last remaining layer (n_layers == 1)".to_string());
    }
    if layer_idx >= old_n_layers {
        return Err(format!(
            "prune_layer: layer_idx ({layer_idx}) out of bounds for n_layers={old_n_layers}"
        ));
    }

    let removed = model.blocks.remove(layer_idx);
    let removed_d_ffn = removed.channel_mix.d_ffn;
    let dropped_ids = collect_param_ids(&removed);
    let optimizer_ops: Vec<OptimizerResizeOp> = dropped_ids
        .into_iter()
        .map(|param_id| OptimizerResizeOp::DropParam { param_id })
        .collect();

    let new_n_layers = model.blocks.len();
    model.config.n_layers = new_n_layers;
    if let Some(widths) = &mut model.config.d_ffn_per_layer {
        widths.remove(layer_idx);
    }

    // Update hybrid layer indices: drop `layer_idx` if present and decrement indices > `layer_idx`.
    let shift_remove = |vec: &mut Vec<usize>| {
        vec.retain(|&idx| idx != layer_idx);
        for idx in vec.iter_mut() {
            if *idx > layer_idx {
                *idx -= 1;
            }
        }
    };
    shift_remove(&mut model.config.hybrid.ttt_layers);
    shift_remove(&mut model.config.hybrid.swa_layers);

    Ok((
        model,
        PruneLayerReport {
            removed_layer_idx: layer_idx,
            old_n_layers,
            new_n_layers,
            removed_d_ffn,
            optimizer_ops,
        },
    ))
}

/// Applies an [`OptimizerResizeOp`] to a flat FP32 moment buffer (e.g. AdamW `m` or `v`),
/// preserving existing entries and zero-filling newly added slices (or selecting kept slices).
pub fn resize_flat_moment_f32(
    old_vals: &[f32],
    op: &OptimizerResizeOp,
) -> Result<Vec<f32>, String> {
    match op {
        OptimizerResizeOp::AppendCols {
            rows,
            old_cols,
            new_cols,
            ..
        } => {
            if *new_cols < *old_cols {
                return Err(format!(
                    "AppendCols: new_cols ({new_cols}) < old_cols ({old_cols})"
                ));
            }
            let expected = rows
                .checked_mul(*old_cols)
                .ok_or_else(|| "AppendCols: rows * old_cols overflow".to_string())?;
            if old_vals.len() != expected {
                return Err(format!(
                    "AppendCols: old_vals len ({}) != rows * old_cols ({expected})",
                    old_vals.len()
                ));
            }
            let mut out = vec![0.0f32; rows * new_cols];
            for r in 0..*rows {
                let dst = r * new_cols;
                let src = r * old_cols;
                out[dst..dst + old_cols].copy_from_slice(&old_vals[src..src + old_cols]);
            }
            Ok(out)
        }
        OptimizerResizeOp::AppendRows {
            old_rows,
            new_rows,
            cols,
            ..
        } => {
            if *new_rows < *old_rows {
                return Err(format!(
                    "AppendRows: new_rows ({new_rows}) < old_rows ({old_rows})"
                ));
            }
            let expected = old_rows
                .checked_mul(*cols)
                .ok_or_else(|| "AppendRows: old_rows * cols overflow".to_string())?;
            if old_vals.len() != expected {
                return Err(format!(
                    "AppendRows: old_vals len ({}) != old_rows * cols ({expected})",
                    old_vals.len()
                ));
            }
            let mut out = vec![0.0f32; new_rows * cols];
            out[..expected].copy_from_slice(old_vals);
            Ok(out)
        }
        OptimizerResizeOp::SelectCols {
            rows,
            old_cols,
            kept_indices,
            ..
        } => {
            let expected = rows
                .checked_mul(*old_cols)
                .ok_or_else(|| "SelectCols: rows * old_cols overflow".to_string())?;
            if old_vals.len() != expected {
                return Err(format!(
                    "SelectCols: old_vals len ({}) != rows * old_cols ({expected})",
                    old_vals.len()
                ));
            }
            for &c in kept_indices {
                if c >= *old_cols {
                    return Err(format!(
                        "SelectCols: kept index {c} out of bounds for old_cols={old_cols}"
                    ));
                }
            }
            let new_cols = kept_indices.len();
            let mut out = Vec::with_capacity(rows * new_cols);
            for r in 0..*rows {
                let row_base = r * old_cols;
                for &c in kept_indices {
                    out.push(old_vals[row_base + c]);
                }
            }
            Ok(out)
        }
        OptimizerResizeOp::SelectRows {
            old_rows,
            cols,
            kept_indices,
            ..
        } => {
            let expected = old_rows
                .checked_mul(*cols)
                .ok_or_else(|| "SelectRows: old_rows * cols overflow".to_string())?;
            if old_vals.len() != expected {
                return Err(format!(
                    "SelectRows: old_vals len ({}) != old_rows * cols ({expected})",
                    old_vals.len()
                ));
            }
            for &r in kept_indices {
                if r >= *old_rows {
                    return Err(format!(
                        "SelectRows: kept index {r} out of bounds for old_rows={old_rows}"
                    ));
                }
            }
            let new_rows = kept_indices.len();
            let mut out = Vec::with_capacity(new_rows * cols);
            for &r in kept_indices {
                let row_base = r * cols;
                out.extend_from_slice(&old_vals[row_base..row_base + cols]);
            }
            Ok(out)
        }
        OptimizerResizeOp::NewParam { .. } | OptimizerResizeOp::DropParam { .. } => Ok(Vec::new()),
    }
}

// ============================================================================
// Unit Tests
// ============================================================================

#[cfg(test)]
mod tests {
    use super::*;
    use crate::gpu_fast_engine::FastGpuSpikingRwkv;
    use crate::{PackedSpikingRwkv, SpikingRwkvConfig, count_parameters, estimate_memory};
    use snn_core::LifConfig;

    fn test_device() -> Device {
        Device::flex()
    }

    fn make_tokens(device: &Device, data: &[i64], b: usize, t: usize) -> Tensor<2, Int> {
        Tensor::<2, Int>::from_data(TensorData::new(data.to_vec(), [b, t]), device)
    }

    fn deterministic_model(cfg: &SpikingRwkvConfig, seed: u64, device: &Device) -> SpikingRwkv {
        let mut model = cfg.init(device);
        let mut rng = TopologyRng::new(seed);
        let base_std = 1.0 / (cfg.d_model as f64).sqrt();
        let make_p = |rows: usize, cols: usize, std: f64, rng: &mut TopologyRng| -> Param<Tensor<2>> {
            Param::initialized(
                ParamId::new(),
                Tensor::<2>::from_data(
                    TensorData::new(rng.fill_normal(rows * cols, std), [rows, cols]),
                    device,
                ),
            )
            .set_require_grad(true)
        };

        model.embed.weight = make_p(cfg.vocab_size, cfg.d_model, 0.5, &mut rng);
        for block in &mut model.blocks {
            if let Some(tm) = &mut block.time_mix {
                if let Some(w1) = &mut tm.decay_w1 {
                    let [r, c] = w1.weight.val().dims();
                    w1.weight = make_p(r, c, base_std, &mut rng);
                }
                if let Some(w2) = &mut tm.decay_w2 {
                    let [r, c] = w2.weight.val().dims();
                    w2.weight = make_p(r, c, 0.2, &mut rng);
                }
                for l in [&mut tm.r_proj, &mut tm.k_proj, &mut tm.v_proj]
                    .into_iter()
                    .flatten()
                {
                    let [r, c] = l.weight.val().dims();
                    l.weight = make_p(r, c, base_std, &mut rng);
                }
                for b in [&mut tm.r_proj_bit, &mut tm.k_proj_bit, &mut tm.v_proj_bit]
                    .into_iter()
                    .flatten()
                {
                    b.weight = make_p(b.d_in, b.d_out, base_std, &mut rng);
                }
                if let Some(b) = &mut tm.o_proj.bit {
                    b.weight = make_p(b.d_in, b.d_out, base_std, &mut rng);
                }
                if let Some(l) = &mut tm.o_proj.dense {
                    let [r, c] = l.weight.val().dims();
                    l.weight = make_p(r, c, base_std, &mut rng);
                }
            }
            for l in [&mut block.channel_mix.k_proj, &mut block.channel_mix.r_proj]
                .into_iter()
                .flatten()
            {
                let [r, c] = l.weight.val().dims();
                l.weight = make_p(r, c, base_std, &mut rng);
            }
            for b in [
                &mut block.channel_mix.k_proj_bit,
                &mut block.channel_mix.r_proj_bit,
            ]
            .into_iter()
            .flatten()
            {
                b.weight = make_p(b.d_in, b.d_out, base_std, &mut rng);
            }
            if let Some(b) = &mut block.channel_mix.v_proj.bit {
                let s = 1.0 / (b.d_in as f64).sqrt();
                b.weight = make_p(b.d_in, b.d_out, s, &mut rng);
            }
            if let Some(l) = &mut block.channel_mix.v_proj.dense {
                let [r, c] = l.weight.val().dims();
                let s = 1.0 / (r as f64).sqrt();
                l.weight = make_p(r, c, s, &mut rng);
            }
        }
        if let Some(lm) = &mut model.lm_head {
            let [r, c] = lm.weight.val().dims();
            lm.weight = make_p(r, c, base_std, &mut rng);
        }
        model
    }

    fn max_abs_diff_logits(a: &Tensor<3>, b: &Tensor<3>) -> f32 {
        let va = a
            .clone()
            .without_autodiff()
            .into_data()
            .try_to_vec::<f32>()
            .unwrap();
        let vb = b
            .clone()
            .without_autodiff()
            .into_data()
            .try_to_vec::<f32>()
            .unwrap();
        assert_eq!(va.len(), vb.len());
        va.iter()
            .zip(vb.iter())
            .map(|(x, y)| (x - y).abs())
            .fold(0.0f32, f32::max)
    }

    #[test]
    fn grow_ffn_width_identity_preservation_bitlinear_all_and_partial() {
        let device = test_device().autodiff();
        let tokens = make_tokens(&device, &[1, 5, 12, 3, 9, 22, 4, 17, 2, 8, 15, 6], 2, 6);

        for bitlinear_all in [true, false] {
            let lif = LifConfig::default().with_max_spike_level(2);
            let cfg = SpikingRwkvConfig::new(64, 64, 2)
                .with_ffn_mult(2) // d_ffn = 128 == min_ffn_width_for_model(64)
                .with_lif(lif)
                .with_bitlinear_all(bitlinear_all)
                .with_dynamic_decay(true)
                .with_decay_lora_rank(16)
                .with_anchored_decay(true)
                .with_tie_embeddings(true);

            let model = deterministic_model(&cfg, 1001 + (bitlinear_all as u64), &device);
            let before = model.forward(tokens.clone()).logits;

            let (grown, report) =
                grow_ffn_width(model, 1, 64, 4242).expect("grow_ffn_width must succeed");
            assert_eq!(report.layer_idx, 1);
            assert_eq!(report.old_d_ffn, 128);
            assert_eq!(report.new_d_ffn, 192);
            assert_eq!(report.delta_ch, 64);
            assert_eq!(report.boosted_param_ids.len(), 2);
            assert_eq!(report.optimizer_ops.len(), 2);
            assert_eq!(grown.config.d_ffn_per_layer, Some(vec![128, 192]));
            assert!(grown.blocks[1].channel_mix.v_proj.bit.as_ref().unwrap().weight.val().is_autodiff());

            // Verify analytical parameter count matches live Burn module num_params
            assert_eq!(count_parameters(&grown.config).total_params as usize, grown.num_params());
            assert_eq!(
                grown.config.estimate_memory_budget(1024).total_params as usize,
                grown.num_params()
            );

            let after = grown.forward(tokens.clone()).logits;
            let diff = max_abs_diff_logits(&before, &after);
            eprintln!(
                "[topology] grow_ffn_width(bitlinear_all={bitlinear_all}, 128->192): max_abs_diff = {diff:.6e}"
            );
            assert!(
                diff < 1e-5,
                "grow_ffn_width identity violated (bitlinear_all={bitlinear_all}): max_abs_diff={diff:.6e}"
            );

            // Verify StepWeightCache + train_fast forward/backward work cleanly on asymmetric widths
            let mut cache = StepWeightCache::new();
            refresh_or_invalidate_step_cache(&mut cache, Some(&grown));
            let targets = make_tokens(&device, &[5, 12, 3, 9, 22, 4, 17, 2, 8, 15, 6, 1], 2, 6);
            let out_fast = grown.forward_backward_train_fast(tokens.clone(), targets, None, &cache, 12, 1.0);
            let loss_val = out_fast.loss_tensor.into_scalar::<f32>();
            assert!(loss_val.is_finite() && loss_val > 0.0);
        }
    }

    #[test]
    fn grow_depth_identity_preservation_and_zero_contribution_then_prune() {
        let device = test_device().autodiff();
        let tokens = make_tokens(&device, &[2, 9, 14, 7, 1, 18, 11, 5, 3, 19, 8, 12], 2, 6);

        for bitlinear_all in [true, false] {
            let lif = LifConfig::default().with_max_spike_level(2);
            let cfg = SpikingRwkvConfig::new(64, 64, 2)
                .with_ffn_mult(2)
                .with_lif(lif)
                .with_bitlinear_all(bitlinear_all)
                .with_dynamic_decay(true)
                .with_decay_lora_rank(16)
                .with_anchored_decay(true)
                .with_tie_embeddings(true);

            let model = deterministic_model(&cfg, 2001 + (bitlinear_all as u64), &device);
            let before = model.forward(tokens.clone()).logits;

            let (grown, report) =
                grow_depth(model, 1, Some(160), 7777).expect("grow_depth must succeed");
            assert_eq!(report.insert_idx, 1);
            assert_eq!(report.old_n_layers, 2);
            assert_eq!(report.new_n_layers, 3);
            assert_eq!(report.new_layer_d_ffn, 160);
            assert!(!report.boosted_param_ids.is_empty());
            assert_eq!(report.boosted_param_ids.len(), report.optimizer_ops.len());
            assert_eq!(grown.config.d_ffn_per_layer, Some(vec![128, 160, 128]));
            assert_eq!(count_parameters(&grown.config).total_params as usize, grown.num_params());

            let after = grown.forward(tokens.clone()).logits;
            let diff = max_abs_diff_logits(&before, &after);
            eprintln!(
                "[topology] grow_depth(bitlinear_all={bitlinear_all}, 2->3 layers, new_d_ffn=160): max_abs_diff = {diff:.6e}"
            );
            assert!(
                diff < 1e-5,
                "grow_depth identity violated (bitlinear_all={bitlinear_all}): max_abs_diff={diff:.6e}"
            );

            // Fresh zero-init block must have residual contribution S_depth == 0.0
            let contrib = measure_layer_contribution(&grown, 1, std::slice::from_ref(&tokens))
                .expect("measure_layer_contribution must succeed");
            assert_eq!(contrib.layer_idx, 1);
            assert_eq!(contrib.tokens_measured, 12);
            assert!(
                contrib.residual_contribution < 1e-6,
                "zero-init inserted block must have S_depth ~ 0, got {}",
                contrib.residual_contribution
            );

            // Pruning the zero-init pass-through layer must restore the exact pre-growth logits
            let (pruned, prune_rep) = prune_layer(grown, 1).expect("prune_layer must succeed");
            assert_eq!(prune_rep.removed_layer_idx, 1);
            assert_eq!(prune_rep.old_n_layers, 3);
            assert_eq!(prune_rep.new_n_layers, 2);
            assert_eq!(prune_rep.removed_d_ffn, 160);
            assert_eq!(pruned.config.d_ffn_per_layer, Some(vec![128, 128]));
            let after_prune = pruned.forward(tokens.clone()).logits;
            let diff_prune = max_abs_diff_logits(&before, &after_prune);
            assert!(
                diff_prune < 1e-5,
                "prune_layer rollback diff too large: {diff_prune:.6e}"
            );
        }
    }

    #[test]
    fn asymmetric_prune_snnp_roundtrip_and_four_engine_parity() {
        let device = test_device();
        let lif = LifConfig::default().with_max_spike_level(2);
        let cfg = SpikingRwkvConfig::new(64, 64, 2)
            .with_ffn_mult(3) // d_ffn = 192 on both layers
            .with_lif(lif)
            .with_bitlinear_all(true)
            .with_dynamic_decay(true)
            .with_decay_lora_rank(16)
            .with_anchored_decay(true)
            .with_tie_embeddings(true);

        let model = deterministic_model(&cfg, 3030, &device);
        let val_batch = make_tokens(&device, &[1, 4, 9, 16, 25, 36, 49, 12, 7, 21, 33, 55], 2, 6);

        // Profile FFN importance across all layers
        let profile = profile_ffn_importance(&model, &[val_batch]).expect("profile must succeed");
        assert_eq!(profile.tokens_profiled, 12);
        assert_eq!(profile.layers.len(), 2);
        assert_eq!(profile.layers[0].d_ffn, 192);
        assert_eq!(profile.layers[1].d_ffn, 192);

        // Prune layer 0 by 64 (192 -> 128) and layer 1 by 32 (192 -> 160) -> asymmetric [128, 160]!
        let (model, rep0) = prune_ffn_channels(
            model,
            0,
            &profile.layers[0],
            f32::INFINITY,
            Some(64),
        )
        .expect("prune layer 0 must succeed");
        assert_eq!(rep0.old_d_ffn, 192);
        assert_eq!(rep0.new_d_ffn, 128);
        assert_eq!(rep0.dropped_ch, 64);
        assert!((rep0.retained_ratio - (128.0 / 192.0)).abs() < 1e-6);

        let (model, rep1) = prune_ffn_channels(
            model,
            1,
            &profile.layers[1],
            f32::INFINITY,
            Some(32),
        )
        .expect("prune layer 1 must succeed");
        assert_eq!(rep1.old_d_ffn, 192);
        assert_eq!(rep1.new_d_ffn, 160);
        assert_eq!(rep1.dropped_ch, 32);
        assert_eq!(model.config.d_ffn_per_layer, Some(vec![128, 160]));
        assert_eq!(count_parameters(&model.config).total_params as usize, model.num_params());
        let vram_est = estimate_memory(&model.config, 2, 16, None);
        assert_eq!(vram_est.params.total_params as usize, model.num_params());

        // Save to SNNP0002 and reload
        let tmp_dir = std::env::temp_dir();
        let snnp_path = tmp_dir.join(format!(
            "terspike_topology_asymmetric_{}.snnp",
            std::process::id()
        ));
        let packed_orig = model.into_packed_inference();
        packed_orig.save_packed(&snnp_path).expect("save_packed must succeed");
        let packed = PackedSpikingRwkv::load_packed(&snnp_path).expect("load_packed must succeed");
        let _ = std::fs::remove_file(&snnp_path);

        assert_eq!(packed.config().d_ffn_per_layer, Some(vec![128, 160]));
        assert_eq!(
            packed.memory_report().state_bytes_o1,
            vram_est.inference.rwkv_state_o1_bytes as usize
        );

        let cpu_fast = packed.into_cpu_fast(2, false);
        let gpu_fast = FastGpuSpikingRwkv::from_packed_cpu_sim(&packed, false);

        let mut st_burn = model.init_state(1, &device);
        let mut st_packed = packed.init_packed_state();
        let mut st_cpu_fast = cpu_fast.init_packed_state();
        let mut st_gpu_fast = gpu_fast.init_state();
        assert_eq!(st_gpu_fast.memory_bytes(), st_packed.memory_bytes());

        let seq = [3usize, 11, 27, 8, 42, 19, 5, 31];
        let mut max_diff_burn_packed = 0.0f32;
        let mut max_diff_packed_cpu = 0.0f32;
        let mut max_diff_packed_gpu = 0.0f32;
        let mut top1_matches = 0usize;

        for &tok in &seq {
            let tok_t = Tensor::<1, Int>::from_data(TensorData::new(vec![tok as i64], [1]), &device);
            let burn_out = model.forward_step(tok_t, &mut st_burn);
            let l_burn = burn_out.logits.into_data().try_to_vec::<f32>().unwrap();
            let (l_packed, _) = packed.forward_step_packed(tok, &mut st_packed);
            let (l_cpu, _) = cpu_fast.forward_step_packed(tok, &mut st_cpu_fast);
            let (l_gpu, _) = gpu_fast.forward_step(tok, &mut st_gpu_fast);

            for i in 0..cfg.vocab_size {
                max_diff_burn_packed = max_diff_burn_packed.max((l_burn[i] - l_packed[i]).abs());
                max_diff_packed_cpu = max_diff_packed_cpu.max((l_packed[i] - l_cpu[i]).abs());
                max_diff_packed_gpu = max_diff_packed_gpu.max((l_packed[i] - l_gpu[i]).abs());
            }

            let argmax = |v: &[f32]| {
                v.iter()
                    .enumerate()
                    .max_by(|a, b| a.1.total_cmp(b.1))
                    .unwrap()
                    .0
            };
            if argmax(&l_burn) == argmax(&l_packed)
                && argmax(&l_packed) == argmax(&l_cpu)
                && argmax(&l_packed) == argmax(&l_gpu)
            {
                top1_matches += 1;
            }
        }

        eprintln!(
            "[topology] asymmetric [128, 160] SNNP0002 4-engine parity: burn<->packed={max_diff_burn_packed:.6e}, packed<->cpu_fast={max_diff_packed_cpu:.6e}, packed<->gpu_fast={max_diff_packed_gpu:.6e}, top1={top1_matches}/{}",
            seq.len()
        );
        assert!(max_diff_burn_packed < 1e-4, "burn<->packed diff={max_diff_burn_packed:.6e}");
        assert!(max_diff_packed_cpu < 1e-4, "packed<->cpu_fast diff={max_diff_packed_cpu:.6e}");
        assert!(max_diff_packed_gpu < 1e-4, "packed<->gpu_fast diff={max_diff_packed_gpu:.6e}");
        assert_eq!(top1_matches, seq.len(), "expected 100% Top-1 match across all 4 engines");
    }

    #[test]
    fn legacy_config_json_without_d_ffn_per_layer_deserializes_cleanly() {
        let legacy_json = r#"{
            "vocab_size": 16384,
            "d_model": 1280,
            "n_layers": 22,
            "ffn_mult": 4,
            "use_bitlinear_v_proj": true,
            "use_bitlinear_o_proj": true,
            "use_bitlinear_all": true,
            "use_dynamic_decay": true,
            "decay_lora_rank": 64,
            "tie_embeddings": true,
            "anchored_decay": true
        }"#;
        let cfg: SpikingRwkvConfig =
            serde_json::from_str(legacy_json).expect("legacy JSON must deserialize cleanly");
        cfg.validate();
        assert_eq!(cfg.d_ffn_per_layer, None);
        assert_eq!(cfg.d_ffn(), 5120);
        assert_eq!(cfg.d_ffn_for_layer(0), 5120);
        assert_eq!(cfg.d_ffn_for_layer(21), 5120);
        assert_eq!(cfg.max_d_ffn(), 5120);

        // Serializing a config with `d_ffn_per_layer: None` omits the field for backward compatibility.
        let serialized = serde_json::to_string(&cfg).unwrap();
        assert!(!serialized.contains("d_ffn_per_layer"));
    }

    #[test]
    fn resize_flat_moment_f32_all_ops() {
        let p_old = ParamId::new();
        let p_new = ParamId::new();

        // AppendCols: [2, 2] -> [2, 4]
        let m_ac = resize_flat_moment_f32(
            &[1.0, 2.0, 3.0, 4.0],
            &OptimizerResizeOp::AppendCols {
                old_param_id: p_old,
                new_param_id: p_new,
                rows: 2,
                old_cols: 2,
                new_cols: 4,
            },
        )
        .unwrap();
        assert_eq!(m_ac, vec![1.0, 2.0, 0.0, 0.0, 3.0, 4.0, 0.0, 0.0]);

        // AppendRows: [2, 2] -> [3, 2]
        let m_ar = resize_flat_moment_f32(
            &[1.0, 2.0, 3.0, 4.0],
            &OptimizerResizeOp::AppendRows {
                old_param_id: p_old,
                new_param_id: p_new,
                old_rows: 2,
                new_rows: 3,
                cols: 2,
            },
        )
        .unwrap();
        assert_eq!(m_ar, vec![1.0, 2.0, 3.0, 4.0, 0.0, 0.0]);

        // SelectCols: [2, 4] selecting [0, 3] -> [2, 2]
        let m_sc = resize_flat_moment_f32(
            &[1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0, 8.0],
            &OptimizerResizeOp::SelectCols {
                old_param_id: p_old,
                new_param_id: p_new,
                rows: 2,
                old_cols: 4,
                kept_indices: vec![0, 3],
            },
        )
        .unwrap();
        assert_eq!(m_sc, vec![1.0, 4.0, 5.0, 8.0]);

        // SelectRows: [3, 2] selecting [0, 2] -> [2, 2]
        let m_sr = resize_flat_moment_f32(
            &[1.0, 2.0, 3.0, 4.0, 5.0, 6.0],
            &OptimizerResizeOp::SelectRows {
                old_param_id: p_old,
                new_param_id: p_new,
                old_rows: 3,
                cols: 2,
                kept_indices: vec![0, 2],
            },
        )
        .unwrap();
        assert_eq!(m_sr, vec![1.0, 2.0, 5.0, 6.0]);

        // NewParam & DropParam -> empty
        assert!(resize_flat_moment_f32(&[], &OptimizerResizeOp::NewParam { param_id: p_new }).unwrap().is_empty());
        assert!(resize_flat_moment_f32(&[1.0], &OptimizerResizeOp::DropParam { param_id: p_old }).unwrap().is_empty());
    }

    #[test]
    fn topology_grad_checkpoint_training_and_validation_guards() {
        let device = test_device().autodiff().gradient_checkpointing();
        let lif = LifConfig::default().with_max_spike_level(2);
        let cfg = SpikingRwkvConfig::new(64, 64, 2)
            .with_ffn_mult(2)
            .with_lif(lif)
            .with_bitlinear_all(true)
            .with_dynamic_decay(true)
            .with_decay_lora_rank(16)
            .with_anchored_decay(true)
            .with_tie_embeddings(true)
            .with_grad_checkpoint(true);

        let model = deterministic_model(&cfg, 9090, &device);

        // Guard: non-multiple-of-32 delta_ch rejected
        assert!(grow_ffn_width(model.clone(), 0, 16, 1).is_err());

        // Grow width on layer 0 (128 -> 160) and grow depth at layer 1 (d_ffn = 192)
        let (model, _) = grow_ffn_width(model, 0, 32, 11).unwrap();
        let (model, depth_rep) = grow_depth(model, 1, Some(192), 22).unwrap();
        assert_eq!(model.config.d_ffn_per_layer, Some(vec![160, 192, 128]));

        // Guard: pruning below min_ffn_width_for_model(64) == 128 drops 0 channels on layer 2
        let tokens = make_tokens(&device, &[1, 2, 3, 4, 5, 6, 7, 8], 2, 4);
        let targets = make_tokens(&device, &[2, 3, 4, 5, 6, 7, 8, 9], 2, 4);
        let prof = profile_ffn_importance(&model, std::slice::from_ref(&tokens)).unwrap();
        let (model, no_prune) =
            prune_ffn_channels(model, 2, &prof.layers[2], f32::INFINITY, Some(32)).unwrap();
        assert_eq!(no_prune.dropped_ch, 0);
        assert_eq!(no_prune.new_d_ffn, 128);

        // Verify forward_backward_train_fast with grad_checkpoint=true works on [160, 192, 128]
        // and delivers non-zero gradients to the zero-init inserted block's o_proj & v_proj!
        let mut cache = StepWeightCache::new();
        refresh_or_invalidate_step_cache(&mut cache, Some(&model));
        let out = model.forward_backward_train_fast(tokens, targets, None, &cache, 8, 1.0);
        assert!(out.loss_tensor.into_scalar::<f32>().is_finite());

        let o_id = model.blocks[depth_rep.insert_idx]
            .time_mix
            .as_ref()
            .unwrap()
            .o_proj
            .bit
            .as_ref()
            .unwrap()
            .weight
            .id;
        let v_id = model.blocks[depth_rep.insert_idx]
            .channel_mix
            .v_proj
            .bit
            .as_ref()
            .unwrap()
            .weight
            .id;
        let g_o = out.grads.get::<2>(o_id).expect("inserted block o_proj must receive grad");
        let g_v = out.grads.get::<2>(v_id).expect("inserted block v_proj must receive grad");
        let norm_o: f32 = g_o.abs().sum().into_scalar::<f32>();
        let norm_v: f32 = g_v.abs().sum().into_scalar::<f32>();
        assert!(norm_o > 0.0, "inserted block o_proj grad must be non-zero");
        assert!(norm_v > 0.0, "inserted block v_proj grad must be non-zero");

        // Guard: pruning down to 1 layer works, then pruning the last layer returns Err
        let (model, _) = prune_layer(model, 1).unwrap();
        let (model, _) = prune_layer(model, 0).unwrap();
        assert_eq!(model.blocks.len(), 1);
        assert!(prune_layer(model, 0).is_err());
    }
}
