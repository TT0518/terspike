//! Hybrid Multi-Head TTT-Linear (Test-Time Training) TimeMix layer using Woodbury chunk-parallel
//! implicit ridge updates during training and exact Rank-1 Sherman-Morrison `O(1)` updates at inference.
//!
//! Designed for TerSpike v2 hybrid grafting (e.g., Layers 6 & 13 on 500M with `H = 10`, `d_h = 128`,
//! `chunk_size = 16`, `ridge_lambda = 1.0`):
//! - Keys are L2-normalized per head and scaled by `sqrt(sigmoid(gate_proj(x)))` so `||k_tilde||_2 <= 1`
//!   and the chunk Gram matrix `G_b = lambda * I_C + K_b K_b^T` is strictly SPD with condition number
//!   `<= 1 + C / lambda` (unconditionally stable, zero divergence).
//! - **Training (`forward`)**: Differentiable batched right-looking Cholesky inversion of `G_b` computed
//!   once across all full chunks simultaneously, followed by chunk-parallel Woodbury dual readout
//!   `O_b = Q_b W_{b-1} + tril(Q_b K_b^T) U_b` and fast-weight update `W_b = W_{b-1} + K_b^T U_b`.
//!   When `chunk_size == 1`, reduces algebraically to exact 1-step Sherman-Morrison.
//! - **Inference (`forward_step`)**: Exact `O(H * d_h^2)` Rank-1 Sherman-Morrison update with zero
//!   matrix inversions and fixed `O(1)` fast-weight state (`1.25 MiB` FP32 for 2 layers on 500M).

use burn::module::Param;
use burn::nn::{Initializer, LayerNorm, LayerNormConfig, Linear, LinearConfig};
use burn::prelude::*;
use burn::tensor::FloatDType;
use burn::tensor::activation::sigmoid;
use snn_kernels::cpu_fast::{CpuThreadPool, FastLmHeadF32};

use crate::{CpuLayerNorm, CpuLinear, linear_forward_precision, sigmoid_f32};

const K_NORM_EPS_SQ: f32 = 1e-12;
const K_NORM_EPS: f32 = 1e-6;
const GATE_MIN_EPS: f32 = 1e-12;

/// Computes exact differentiable inverse `A^{-1}` of a batch of SPD matrices `A: [N, C, C]` in FP32
/// via right-looking Cholesky factorization `A = L L^T`, forward substitution `L L^{-1} = I`,
/// and `A^{-1} = L^{-T} L^{-1}`.
///
/// Uses only `slice`, `matmul`, `cat`, `sqrt`, `div`, `sub` (no `slice_assign`) so Burn autodiff
/// gradients are exact and finite on both CPU and GPU backends.
fn spd_inverse_cholesky(a: Tensor<3>) -> Tensor<3> {
    let [n, c, c2] = a.dims();
    debug_assert_eq!(c, c2);
    if c == 1 {
        return a.clamp_min(1e-12).recip();
    }
    let device = a.device();

    // 1. Right-looking Cholesky: A = L L^T (column-by-column, shrinking trailing submatrix)
    let mut rem = a;
    let mut l_cols: Vec<Tensor<3>> = Vec::with_capacity(c);
    for k in 0..c {
        let m = c - k;
        let diag = rem
            .clone()
            .slice([0..n, 0..1, 0..1])
            .clamp_min(1e-12)
            .sqrt();
        let sub_col = if m == 1 {
            diag
        } else {
            let below = rem.clone().slice([0..n, 1..m, 0..1]) / diag.clone();
            let trailing = rem.slice([0..n, 1..m, 1..m]);
            rem = trailing - below.clone().matmul(below.clone().swap_dims(1, 2));
            Tensor::cat(vec![diag, below], 1)
        };
        let col = if k == 0 {
            sub_col
        } else {
            let zeros = Tensor::<3>::zeros([n, k, 1], &device);
            Tensor::cat(vec![zeros, sub_col], 1)
        };
        l_cols.push(col);
    }
    let l_mat = Tensor::cat(l_cols, 2); // [N, C, C] lower triangular

    // 2. Forward substitution: L @ L_inv = I_C (row-by-row)
    let inv_l00 = l_mat
        .clone()
        .slice([0..n, 0..1, 0..1])
        .clamp_min(1e-12)
        .recip();
    let mut y_prefix = Tensor::cat(vec![inv_l00, Tensor::<3>::zeros([n, 1, c - 1], &device)], 2);

    for i in 1..c {
        let l_ii = l_mat
            .clone()
            .slice([0..n, i..i + 1, i..i + 1])
            .clamp_min(1e-12);
        let l_row = l_mat.clone().slice([0..n, i..i + 1, 0..i]);
        let y_sub = y_prefix.clone().slice([0..n, 0..i, 0..i]);
        let left = l_row.matmul(y_sub).neg() / l_ii.clone();
        let diag_i = l_ii.recip();

        let y_row = if i + 1 < c {
            Tensor::cat(
                vec![left, diag_i, Tensor::<3>::zeros([n, 1, c - i - 1], &device)],
                2,
            )
        } else {
            Tensor::cat(vec![left, diag_i], 2)
        };
        y_prefix = Tensor::cat(vec![y_prefix, y_row], 1);
    }

    // 3. A^{-1} = L^{-T} @ L^{-1} (guaranteed symmetric positive definite)
    y_prefix.clone().swap_dims(1, 2).matmul(y_prefix)
}

/// Builds a `[1, c, c]` identity matrix multiplied by `lambda`.
fn scaled_identity_3d(c: usize, lambda: f32, device: &Device) -> Tensor<3> {
    let mut data = vec![0.0f32; c * c];
    for i in 0..c {
        data[i * c + i] = lambda;
    }
    Tensor::<3>::from_data(TensorData::new(data, [1, c, c]), device)
}

/// Builds a `[1, c, c]` lower-triangular mask (`1.0` for `j <= i`, `0.0` for `j > i`).
fn lower_triangular_mask_3d(c: usize, device: &Device) -> Tensor<3> {
    let mut data = vec![0.0f32; c * c];
    for i in 0..c {
        for j in 0..=i {
            data[i * c + j] = 1.0;
        }
    }
    Tensor::<3>::from_data(TensorData::new(data, [1, c, c]), device)
}

/// Per-layer `O(1)` fast-weight state for [`TttLinearTimeMix::forward_step`].
#[derive(Clone, Debug)]
pub struct TttLayerState {
    /// Per-head fast weights `[B, n_heads, head_dim, head_dim]` in FP32.
    pub fast_w: Tensor<4>,
}

/// Multi-Head TTT-Linear TimeMix layer using Woodbury chunk-parallel implicit ridge updates
/// (training) and exact Rank-1 Sherman-Morrison `O(1)` updates (inference).
#[derive(Module, Debug)]
pub struct TttLinearTimeMix {
    /// Query projection `d_model -> d_model`, bias-free.
    pub q_proj: Linear,
    /// Key projection `d_model -> d_model`, bias-free.
    pub k_proj: Linear,
    /// Value projection `d_model -> d_model`, bias-free.
    pub v_proj: Linear,
    /// Output projection `d_model -> d_model`, bias-free (Zero-Init target when grafting).
    pub o_proj: Linear,
    /// Per-head update gate projection `d_model -> n_heads`, bias-free.
    pub gate_proj: Linear,
    /// Learnable meta-initialized fast weights `W_0` of shape `[n_heads, head_dim, head_dim]`.
    pub w_init: Param<Tensor<3>>,
    /// Post-TTT output LayerNorm (`d_model`, FP32).
    pub ttt_norm: LayerNorm,
    /// Model hidden dimension `d_model`.
    #[module(skip)]
    pub d_model: usize,
    /// Number of TTT heads (`d_model % n_heads == 0`).
    #[module(skip)]
    pub n_heads: usize,
    /// Per-head dimension `d_model / n_heads`.
    #[module(skip)]
    pub head_dim: usize,
    /// Chunk length `C` for Woodbury chunk-parallel training.
    #[module(skip)]
    pub chunk_size: usize,
    /// Implicit ridge regularization parameter `lambda > 0`.
    #[module(skip)]
    pub ridge_lambda: f32,
    /// Enables BF16 autocast on linear projections while keeping Woodbury/TTT math & norms in FP32.
    #[module(skip)]
    pub mixed_precision_bf16: bool,
}

impl TttLinearTimeMix {
    /// Initializes a [`TttLinearTimeMix`] layer.
    ///
    /// When `zero_init_o_proj == true`, `o_proj.weight` is exact zeros (`require_grad = true`).
    #[allow(clippy::too_many_arguments)]
    pub fn new(
        d_model: usize,
        n_heads: usize,
        chunk_size: usize,
        ridge_lambda: f32,
        zero_init_o_proj: bool,
        mixed_precision_bf16: bool,
        device: &Device,
    ) -> Self {
        assert!(d_model > 0, "TttLinearTimeMix d_model must be > 0");
        assert!(n_heads > 0, "TttLinearTimeMix n_heads must be > 0");
        assert!(
            d_model.is_multiple_of(n_heads),
            "TttLinearTimeMix d_model ({d_model}) must be divisible by n_heads ({n_heads})"
        );
        assert!(chunk_size > 0, "TttLinearTimeMix chunk_size must be > 0");
        assert!(
            ridge_lambda.is_finite() && ridge_lambda > 0.0,
            "TttLinearTimeMix ridge_lambda must be finite and > 0"
        );

        let head_dim = d_model / n_heads;
        let q_proj = LinearConfig::new(d_model, d_model)
            .with_bias(false)
            .init(device);
        let k_proj = LinearConfig::new(d_model, d_model)
            .with_bias(false)
            .init(device);
        let v_proj = LinearConfig::new(d_model, d_model)
            .with_bias(false)
            .init(device);
        let mut o_proj = LinearConfig::new(d_model, d_model)
            .with_bias(false)
            .init(device);
        if zero_init_o_proj {
            let id = o_proj.weight.id;
            o_proj.weight =
                Param::initialized(id, Tensor::<2>::zeros([d_model, d_model], device))
                    .set_require_grad(true);
        }
        let gate_proj = LinearConfig::new(d_model, n_heads)
            .with_bias(false)
            .init(device);

        let w_init_std = 0.02 / (head_dim as f64).sqrt();
        let w_init = Initializer::Normal {
            mean: 0.0,
            std: w_init_std,
        }
        .init([n_heads, head_dim, head_dim], device);

        let ttt_norm = LayerNormConfig::new(d_model).init(device);

        Self {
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
            chunk_size,
            ridge_lambda,
            mixed_precision_bf16,
        }
    }

    #[inline]
    fn bf16_active(&self, device: &Device) -> bool {
        self.mixed_precision_bf16 && device.supports_dtype(FloatDType::BF16)
    }

    /// Initializes `O(1)` [`TttLayerState`] from the learned meta-parameter `w_init`.
    pub fn init_state(&self, batch_size: usize) -> TttLayerState {
        let fast_w = self
            .w_init
            .val()
            .cast(FloatDType::F32)
            .unsqueeze_dim::<4>(0)
            .repeat_dim(0, batch_size);
        TttLayerState { fast_w }
    }

    /// Woodbury chunk-parallel sequence forward pass `[B, T, d_model]` -> `[B, T, d_model]`.
    pub fn forward(&self, x: Tensor<3>) -> Tensor<3> {
        let [b, t, d_model] = x.dims();
        debug_assert_eq!(d_model, self.d_model);
        let device = x.device();
        if t == 0 {
            return Tensor::<3>::zeros([b, 0, d_model], &device);
        }
        let use_bf16 = self.bf16_active(&device);
        let h = self.n_heads;
        let dh = self.head_dim;
        let bh = b * h;

        // 1. Project Q, K, V, Gate (linear projections optionally BF16, Woodbury math strictly FP32)
        let q = linear_forward_precision(&self.q_proj, x.clone(), use_bf16)
            .cast(FloatDType::F32)
            .reshape([b, t, h, dh])
            .swap_dims(1, 2)
            .reshape([bh, t, dh]);
        let k_raw = linear_forward_precision(&self.k_proj, x.clone(), use_bf16)
            .cast(FloatDType::F32)
            .reshape([b, t, h, dh])
            .swap_dims(1, 2)
            .reshape([bh, t, dh]);
        let v = linear_forward_precision(&self.v_proj, x.clone(), use_bf16)
            .cast(FloatDType::F32)
            .reshape([b, t, h, dh])
            .swap_dims(1, 2)
            .reshape([bh, t, dh]);
        let gate = sigmoid(
            linear_forward_precision(&self.gate_proj, x, use_bf16).cast(FloatDType::F32),
        ) // [B, T, H]
        .swap_dims(1, 2)
        .reshape([bh, t, 1]);

        // L2-normalize k per head and scale by sqrt(gate) so ||k_tilde||_2 <= 1
        let k_norm = (k_raw.clone().powi_scalar(2).sum_dim(2) + K_NORM_EPS_SQ).sqrt() + K_NORM_EPS;
        let k_tilde = (k_raw / k_norm) * gate.clamp_min(GATE_MIN_EPS).sqrt(); // [BH, T, dh]

        // Initialize fast weight W_0: [BH, dh, dh]
        let mut w = self
            .w_init
            .val()
            .cast(FloatDType::F32)
            .unsqueeze_dim::<4>(0)
            .repeat_dim(0, b)
            .reshape([bh, dh, dh]);

        let c = self.chunk_size;
        let n_full = t / c;
        let rem_t = t % c;
        let mut out_chunks: Vec<Tensor<3>> = Vec::with_capacity(n_full + usize::from(rem_t > 0));

        // 2. Full chunks: precompute all Gram inverses G_b^{-1} in ONE parallel batched Cholesky pass
        if n_full > 0 {
            let full_t = n_full * c;
            let k_full = k_tilde.clone().slice([0..bh, 0..full_t, 0..dh]);
            let k_chunked = k_full.reshape([bh * n_full, c, dh]);
            let lam_eye = scaled_identity_3d(c, self.ridge_lambda, &device);
            let g_all = k_chunked.clone().matmul(k_chunked.swap_dims(1, 2)) + lam_eye;
            let g_inv_all = spd_inverse_cholesky(g_all).reshape([bh, n_full, c, c]);
            let tril_mask = lower_triangular_mask_3d(c, &device);

            for chunk_idx in 0..n_full {
                let start = chunk_idx * c;
                let end = start + c;
                let q_b = q.clone().slice([0..bh, start..end, 0..dh]);
                let k_b = k_tilde.clone().slice([0..bh, start..end, 0..dh]);
                let v_b = v.clone().slice([0..bh, start..end, 0..dh]);
                let g_inv_b = g_inv_all
                    .clone()
                    .slice([0..bh, chunk_idx..chunk_idx + 1, 0..c, 0..c])
                    .reshape([bh, c, c]);

                let e_b = v_b - k_b.clone().matmul(w.clone()); // [BH, C, dh]
                let u_b = g_inv_b.matmul(e_b); // [BH, C, dh]

                let qk = q_b.clone().matmul(k_b.clone().swap_dims(1, 2)) * tril_mask.clone();
                let o_b = q_b.matmul(w.clone()) + qk.matmul(u_b.clone());
                w = w + k_b.swap_dims(1, 2).matmul(u_b);

                out_chunks.push(o_b);
            }
        }

        // 3. Final partial chunk (if T % C != 0)
        if rem_t > 0 {
            let start = n_full * c;
            let q_b = q.slice([0..bh, start..t, 0..dh]);
            let k_b = k_tilde.slice([0..bh, start..t, 0..dh]);
            let v_b = v.slice([0..bh, start..t, 0..dh]);

            let lam_eye = scaled_identity_3d(rem_t, self.ridge_lambda, &device);
            let g_b = k_b.clone().matmul(k_b.clone().swap_dims(1, 2)) + lam_eye;
            let g_inv_b = spd_inverse_cholesky(g_b);
            let tril_mask = lower_triangular_mask_3d(rem_t, &device);

            let e_b = v_b - k_b.clone().matmul(w.clone());
            let u_b = g_inv_b.matmul(e_b);
            let qk = q_b.clone().matmul(k_b.swap_dims(1, 2)) * tril_mask;
            let o_b = q_b.matmul(w) + qk.matmul(u_b);
            out_chunks.push(o_b);
        }

        let o_all = Tensor::cat(out_chunks, 1) // [BH, T, dh]
            .reshape([b, h, t, dh])
            .swap_dims(1, 2)
            .reshape([b, t, self.d_model]);

        let o_norm = self.ttt_norm.forward(o_all);
        linear_forward_precision(&self.o_proj, o_norm, use_bf16).cast(FloatDType::F32)
    }

    /// Exact `O(1)` Rank-1 Sherman-Morrison inference step over `[B, d_model]` -> `[B, d_model]`.
    pub fn forward_step(&self, x: Tensor<2>, state: &mut TttLayerState) -> Tensor<2> {
        let [b, d_model] = x.dims();
        debug_assert_eq!(d_model, self.d_model);
        let device = x.device();
        let use_bf16 = self.bf16_active(&device);
        let h = self.n_heads;
        let dh = self.head_dim;
        let bh = b * h;

        let q = linear_forward_precision(&self.q_proj, x.clone(), use_bf16)
            .cast(FloatDType::F32)
            .reshape([bh, 1, dh]);
        let k_raw = linear_forward_precision(&self.k_proj, x.clone(), use_bf16)
            .cast(FloatDType::F32)
            .reshape([bh, 1, dh]);
        let v = linear_forward_precision(&self.v_proj, x.clone(), use_bf16)
            .cast(FloatDType::F32)
            .reshape([bh, 1, dh]);
        let gate = sigmoid(
            linear_forward_precision(&self.gate_proj, x, use_bf16).cast(FloatDType::F32),
        )
        .reshape([bh, 1, 1]);

        let k_norm = (k_raw.clone().powi_scalar(2).sum_dim(2) + K_NORM_EPS_SQ).sqrt() + K_NORM_EPS;
        let k_tilde = (k_raw / k_norm) * gate.clamp_min(GATE_MIN_EPS).sqrt(); // [BH, 1, dh]

        let w = state.fast_w.clone().reshape([bh, dh, dh]);
        let pred = k_tilde.clone().matmul(w.clone()); // [BH, 1, dh]
        let k_norm_sq = k_tilde.clone().powi_scalar(2).sum_dim(2); // [BH, 1, 1]
        let u = (v - pred) / (k_norm_sq + self.ridge_lambda); // [BH, 1, dh]

        let w_next = w + k_tilde.swap_dims(1, 2).matmul(u); // [BH, dh, dh]
        let o = q.matmul(w_next.clone()).reshape([b, self.d_model]);
        state.fast_w = w_next.reshape([b, h, dh, dh]);

        let o_norm = self.ttt_norm.forward(o);
        linear_forward_precision(&self.o_proj, o_norm, use_bf16).cast(FloatDType::F32)
    }

    /// Converts this [`TttLinearTimeMix`] layer into a pure-CPU [`PackedTttTimeMix`].
    pub(crate) fn to_packed(&self) -> PackedTttTimeMix {
        let w_init = self
            .w_init
            .val()
            .cast(FloatDType::F32)
            .into_data()
            .try_to_vec::<f32>()
            .expect("TttLinearTimeMix w_init must convert to Vec<f32>");
        PackedTttTimeMix {
            q_proj: CpuLinear::from_burn_linear(&self.q_proj),
            k_proj: CpuLinear::from_burn_linear(&self.k_proj),
            v_proj: CpuLinear::from_burn_linear(&self.v_proj),
            o_proj: CpuLinear::from_burn_linear(&self.o_proj),
            gate_proj: CpuLinear::from_burn_linear(&self.gate_proj),
            w_init,
            ttt_norm: CpuLayerNorm::from_burn_layer_norm(&self.ttt_norm),
            d_model: self.d_model,
            n_heads: self.n_heads,
            head_dim: self.head_dim,
            ridge_lambda: self.ridge_lambda,
        }
    }
}

// ============================================================================
// Pure-CPU Packed & Fast SIMD TTT-Linear Inference
// ============================================================================

/// Pure-CPU packed representation of [`TttLinearTimeMix`] used by [`crate::PackedSpikingRwkv`].
#[derive(Clone, Debug)]
pub(crate) struct PackedTttTimeMix {
    pub(crate) q_proj: CpuLinear,
    pub(crate) k_proj: CpuLinear,
    pub(crate) v_proj: CpuLinear,
    pub(crate) o_proj: CpuLinear,
    pub(crate) gate_proj: CpuLinear,
    pub(crate) w_init: Vec<f32>,
    pub(crate) ttt_norm: CpuLayerNorm,
    pub(crate) d_model: usize,
    pub(crate) n_heads: usize,
    pub(crate) head_dim: usize,
    pub(crate) ridge_lambda: f32,
}

impl PackedTttTimeMix {
    #[inline]
    pub(crate) fn num_params(&self) -> usize {
        self.q_proj.num_params()
            + self.k_proj.num_params()
            + self.v_proj.num_params()
            + self.o_proj.num_params()
            + self.gate_proj.num_params()
            + self.w_init.len()
            + self.ttt_norm.num_params()
    }

    /// Executes 1-token Rank-1 Sherman-Morrison TTT-Linear update in pure FP32 CPU.
    pub(crate) fn forward_step_vec(&self, x: &[f32], fast_w: &mut [f32]) -> Vec<f32> {
        let mut q = vec![0.0f32; self.d_model];
        let mut k = vec![0.0f32; self.d_model];
        let mut v = vec![0.0f32; self.d_model];
        let mut gate = vec![0.0f32; self.n_heads];
        let mut pred = vec![0.0f32; self.head_dim];
        let mut u = vec![0.0f32; self.head_dim];
        let mut o_raw = vec![0.0f32; self.d_model];
        let mut o_norm = vec![0.0f32; self.d_model];
        let mut out = vec![0.0f32; self.d_model];

        self.q_proj.forward_into(x, &mut q);
        self.k_proj.forward_into(x, &mut k);
        self.v_proj.forward_into(x, &mut v);
        self.gate_proj.forward_into(x, &mut gate);

        ttt_sherman_morrison_step_into(
            &q,
            &mut k,
            &v,
            &gate,
            self.n_heads,
            self.head_dim,
            self.ridge_lambda,
            fast_w,
            &mut pred,
            &mut u,
            &mut o_raw,
        );

        self.ttt_norm.forward_into(&o_raw, &mut o_norm);
        self.o_proj.forward_into(&o_norm, &mut out);
        out
    }
}

/// SIMD-accelerated CPU representation of [`TttLinearTimeMix`] used by [`crate::FastPackedSpikingRwkv`].
#[derive(Debug)]
pub(crate) struct FastTttTimeMix {
    q_proj: FastLmHeadF32,
    k_proj: FastLmHeadF32,
    v_proj: FastLmHeadF32,
    o_proj: FastLmHeadF32,
    gate_proj: FastLmHeadF32,
    w_init: Vec<f32>,
    ttt_norm: CpuLayerNorm,
    d_model: usize,
    n_heads: usize,
    head_dim: usize,
    ridge_lambda: f32,
}

impl FastTttTimeMix {
    pub(crate) fn from_packed(ttt: &PackedTttTimeMix) -> Self {
        Self {
            q_proj: FastLmHeadF32::from_col_major_linear(
                &ttt.q_proj.weight,
                ttt.q_proj.d_in,
                ttt.q_proj.d_out,
            ),
            k_proj: FastLmHeadF32::from_col_major_linear(
                &ttt.k_proj.weight,
                ttt.k_proj.d_in,
                ttt.k_proj.d_out,
            ),
            v_proj: FastLmHeadF32::from_col_major_linear(
                &ttt.v_proj.weight,
                ttt.v_proj.d_in,
                ttt.v_proj.d_out,
            ),
            o_proj: FastLmHeadF32::from_col_major_linear(
                &ttt.o_proj.weight,
                ttt.o_proj.d_in,
                ttt.o_proj.d_out,
            ),
            gate_proj: FastLmHeadF32::from_col_major_linear(
                &ttt.gate_proj.weight,
                ttt.gate_proj.d_in,
                ttt.gate_proj.d_out,
            ),
            w_init: ttt.w_init.clone(),
            ttt_norm: ttt.ttt_norm.clone(),
            d_model: ttt.d_model,
            n_heads: ttt.n_heads,
            head_dim: ttt.head_dim,
            ridge_lambda: ttt.ridge_lambda,
        }
    }

    #[inline]
    pub(crate) fn w_init(&self) -> &[f32] {
        &self.w_init
    }

    #[inline]
    pub(crate) fn weight_bytes(&self) -> usize {
        self.q_proj.weight_bytes()
            + self.k_proj.weight_bytes()
            + self.v_proj.weight_bytes()
            + self.o_proj.weight_bytes()
            + self.gate_proj.weight_bytes()
            + self.w_init.len() * std::mem::size_of::<f32>()
    }

    #[allow(clippy::too_many_arguments)]
    pub(crate) fn forward_step_into(
        &self,
        x: &[f32],
        fast_w: &mut [f32],
        q_buf: &mut [f32],
        k_buf: &mut [f32],
        v_buf: &mut [f32],
        gate_buf: &mut [f32],
        pred_buf: &mut [f32],
        u_buf: &mut [f32],
        o_raw_buf: &mut [f32],
        o_norm_buf: &mut [f32],
        out: &mut [f32],
        pool: &CpuThreadPool,
    ) {
        let q = &mut q_buf[..self.d_model];
        let k = &mut k_buf[..self.d_model];
        let v = &mut v_buf[..self.d_model];
        let gate = &mut gate_buf[..self.n_heads];
        let o_raw = &mut o_raw_buf[..self.d_model];
        let o_norm = &mut o_norm_buf[..self.d_model];

        self.q_proj.forward_into(x, q, Some(pool));
        self.k_proj.forward_into(x, k, Some(pool));
        self.v_proj.forward_into(x, v, Some(pool));
        self.gate_proj.forward_into(x, gate, None);

        ttt_sherman_morrison_step_into(
            q,
            k,
            v,
            gate,
            self.n_heads,
            self.head_dim,
            self.ridge_lambda,
            fast_w,
            &mut pred_buf[..self.head_dim],
            &mut u_buf[..self.head_dim],
            o_raw,
        );

        self.ttt_norm.forward_into(o_raw, o_norm);
        self.o_proj.forward_into(o_norm, out, Some(pool));
    }
}

/// Core pure-CPU Rank-1 Sherman-Morrison update shared by `PackedTttTimeMix` and `FastTttTimeMix`.
#[allow(clippy::too_many_arguments)]
fn ttt_sherman_morrison_step_into(
    q: &[f32],
    k: &mut [f32],
    v: &[f32],
    gate_raw: &[f32],
    n_heads: usize,
    head_dim: usize,
    ridge_lambda: f32,
    fast_w: &mut [f32],
    pred: &mut [f32],
    u: &mut [f32],
    o_raw: &mut [f32],
) {
    let mat_stride = head_dim * head_dim;
    for h in 0..n_heads {
        let h_off = h * head_dim;
        let q_h = &q[h_off..h_off + head_dim];
        let k_h = &mut k[h_off..h_off + head_dim];
        let v_h = &v[h_off..h_off + head_dim];
        let o_h = &mut o_raw[h_off..h_off + head_dim];
        let w_h = &mut fast_w[h * mat_stride..(h + 1) * mat_stride];

        // 1. L2-normalize k and scale by sqrt(sigmoid(gate))
        let mut k_sq_raw = 0.0f32;
        for &kv in k_h.iter() {
            k_sq_raw += kv * kv;
        }
        let inv_norm = 1.0f32 / ((k_sq_raw + K_NORM_EPS_SQ).sqrt() + K_NORM_EPS);
        let g_scale = sigmoid_f32(gate_raw[h]).max(GATE_MIN_EPS).sqrt();
        let k_scale = inv_norm * g_scale;
        let mut k_tilde_sq = 0.0f32;
        for kv in k_h.iter_mut() {
            let kt = *kv * k_scale;
            *kv = kt;
            k_tilde_sq += kt * kt;
        }

        // 2. pred = W_{t-1}^T @ k_tilde (row-major contiguous over c)
        pred.fill(0.0);
        for r in 0..head_dim {
            let kr = k_h[r];
            let w_row = &w_h[r * head_dim..(r + 1) * head_dim];
            for c in 0..head_dim {
                pred[c] += kr * w_row[c];
            }
        }

        // 3. u = (v - pred) / (lambda + ||k_tilde||^2)
        let inv_denom = 1.0f32 / (ridge_lambda + k_tilde_sq);
        for c in 0..head_dim {
            u[c] = (v_h[c] - pred[c]) * inv_denom;
        }

        // 4. W_t = W_{t-1} + outer(k_tilde, u), fused with o = W_t^T @ q
        o_h.fill(0.0);
        for r in 0..head_dim {
            let kr = k_h[r];
            let qr = q_h[r];
            let w_row = &mut w_h[r * head_dim..(r + 1) * head_dim];
            for c in 0..head_dim {
                let w_new = w_row[c] + kr * u[c];
                w_row[c] = w_new;
                o_h[c] += qr * w_new;
            }
        }
    }
}
