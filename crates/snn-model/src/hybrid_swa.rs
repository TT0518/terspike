//! Hybrid GQA Sliding Window Attention (SWA) TimeMix layer with RoPE and O(1) Ring-Buffer KV cache.
//!
//! Designed for TerSpike v2 hybrid grafting (e.g., Layers 19 & 21 on 500M with `W = 512`,
//! `10 Q heads / 2 KV heads`, `head_dim = 128`):
//! - **Training (`forward`)**: BF16/FP32 GQA attention with FP32 RoPE, causal banded window mask
//!   (`0 <= i - j < window_size`), and FP32 softmax.
//! - **Inference (`forward_step`)**: Strictly `O(1)` memory ring buffer `[B, window_size, n_kv_heads, head_dim]`
//!   overwriting `slot = pos % window_size` while applying RoPE at absolute position `pos`.
//! - **Pure-CPU Packed & Fast (`PackedSwaTimeMix`, `FastSwaTimeMix`)**: Stores ring-buffer K/V cache
//!   as pure-Rust BF16 raw `u16` bits (`512 KiB/layer` -> exact `1.00 MiB` for 2 layers on 500M) and
//!   accelerates `q/k/v/o` projections with `FastLmHeadF32` AVX2/NEON GEMV + `CpuThreadPool`.

use burn::module::Param;
use burn::nn::{Linear, LinearConfig};
use burn::prelude::*;
use burn::tensor::FloatDType;
use burn::tensor::activation::softmax;
use snn_kernels::cpu_fast::{CpuThreadPool, FastLmHeadF32};

use crate::{CpuLinear, linear_forward_precision};

/// Pure-Rust IEEE-754 round-to-nearest-even `f32 -> bf16` raw `u16` bits (zero external crates).
#[inline]
pub fn f32_to_bf16_bits(val: f32) -> u16 {
    let bits = val.to_bits();
    // Preserve NaN as quiet NaN
    if (bits & 0x7fff_ffff) > 0x7f80_0000 {
        return ((bits >> 16) | 0x0040) as u16;
    }
    let rounding_bias = 0x7fff_u32 + ((bits >> 16) & 1);
    (bits.wrapping_add(rounding_bias) >> 16) as u16
}

/// Pure-Rust `bf16` raw `u16` bits -> `f32` conversion (zero external crates).
#[inline]
pub fn bf16_bits_to_f32(bits: u16) -> f32 {
    f32::from_bits((bits as u32) << 16)
}

/// Computes RoPE inverse frequencies `theta^(-2i / head_dim)` for `i in 0..head_dim/2`.
pub(crate) fn compute_rope_inv_freq(head_dim: usize, rope_theta: f32) -> Vec<f32> {
    assert!(
        head_dim > 0 && head_dim.is_multiple_of(2),
        "RoPE requires even head_dim > 0, got {head_dim}"
    );
    let half = head_dim / 2;
    let hd_f = head_dim as f32;
    (0..half)
        .map(|i| rope_theta.powf(-2.0 * (i as f32) / hd_f))
        .collect()
}

/// Applies half-split RoPE in FP32 to a `[B, H, T, head_dim]` tensor for positions `0..T`.
fn apply_rope_seq(x: Tensor<4>, rope_theta: f32) -> Tensor<4> {
    let [b, h, t, d] = x.dims();
    if t == 0 {
        return x;
    }
    let half = d / 2;
    let device = x.device();
    let inv_freq = compute_rope_inv_freq(d, rope_theta);

    let mut cos_vals = Vec::with_capacity(t * half);
    let mut sin_vals = Vec::with_capacity(t * half);
    for pos in 0..t {
        let p = pos as f32;
        for &freq in &inv_freq {
            let angle = p * freq;
            cos_vals.push(angle.cos());
            sin_vals.push(angle.sin());
        }
    }

    let cos = Tensor::<4>::from_data(TensorData::new(cos_vals, [1, 1, t, half]), &device);
    let sin = Tensor::<4>::from_data(TensorData::new(sin_vals, [1, 1, t, half]), &device);

    let x1 = x.clone().slice([0..b, 0..h, 0..t, 0..half]);
    let x2 = x.slice([0..b, 0..h, 0..t, half..d]);

    let out1 = x1.clone() * cos.clone() - x2.clone() * sin.clone();
    let out2 = x2 * cos + x1 * sin;
    Tensor::cat(vec![out1, out2], 3)
}

/// Applies half-split RoPE in FP32 to a `[B, H, head_dim]` tensor at absolute token `pos`.
fn apply_rope_step(x: Tensor<3>, pos: usize, rope_theta: f32) -> Tensor<3> {
    let [b, h, d] = x.dims();
    let half = d / 2;
    let device = x.device();
    let inv_freq = compute_rope_inv_freq(d, rope_theta);
    let p = pos as f32;

    let mut cos_vals = Vec::with_capacity(half);
    let mut sin_vals = Vec::with_capacity(half);
    for &freq in &inv_freq {
        let angle = p * freq;
        cos_vals.push(angle.cos());
        sin_vals.push(angle.sin());
    }

    let cos = Tensor::<3>::from_data(TensorData::new(cos_vals, [1, 1, half]), &device);
    let sin = Tensor::<3>::from_data(TensorData::new(sin_vals, [1, 1, half]), &device);

    let x1 = x.clone().slice([0..b, 0..h, 0..half]);
    let x2 = x.slice([0..b, 0..h, half..d]);

    let out1 = x1.clone() * cos.clone() - x2.clone() * sin.clone();
    let out2 = x2 * cos + x1 * sin;
    Tensor::cat(vec![out1, out2], 2)
}

/// Applies half-split RoPE in-place on a flat `[n_heads * head_dim]` slice at absolute `pos`.
#[inline]
fn apply_rope_cpu_inplace(vec: &mut [f32], n_heads: usize, head_dim: usize, pos: usize, inv_freq: &[f32]) {
    let half = head_dim / 2;
    let p = pos as f32;
    for h in 0..n_heads {
        let base = h * head_dim;
        for i in 0..half {
            let angle = p * inv_freq[i];
            let (s, c) = angle.sin_cos();
            let x1 = vec[base + i];
            let x2 = vec[base + half + i];
            vec[base + i] = x1 * c - x2 * s;
            vec[base + half + i] = x2 * c + x1 * s;
        }
    }
}

/// Repeats KV heads `[B, n_kv_heads, T, head_dim]` -> `[B, n_q_heads, T, head_dim]` using <= 4D ops.
fn repeat_kv_heads(x: Tensor<4>, n_q_heads: usize, n_kv_heads: usize) -> Tensor<4> {
    if n_q_heads == n_kv_heads {
        return x;
    }
    let [b, kv_h, t, d] = x.dims();
    debug_assert_eq!(kv_h, n_kv_heads);
    let group_size = n_q_heads / n_kv_heads;
    x.reshape([b * n_kv_heads, 1, t, d])
        .repeat_dim(1, group_size)
        .reshape([b, n_q_heads, t, d])
}

/// Builds the causal sliding-window additive mask `[1, 1, T, T]` in FP32 (`0.0` for
/// `0 <= i - j < window_size`, `-1e9` otherwise).
fn build_swa_mask(seq_len: usize, window_size: usize, device: &Device) -> Tensor<4> {
    let mut mask = vec![-1e9f32; seq_len * seq_len];
    for i in 0..seq_len {
        let start = i.saturating_sub(window_size.saturating_sub(1));
        let row_base = i * seq_len;
        for j in start..=i {
            mask[row_base + j] = 0.0;
        }
    }
    Tensor::<4>::from_data(TensorData::new(mask, [1, 1, seq_len, seq_len]), device)
}

/// Per-layer `O(1)` ring-buffer KV state for [`HybridSwaTimeMix::forward_step`].
#[derive(Clone, Debug)]
pub struct SwaLayerState {
    /// Fixed-size ring buffer K cache `[B, window_size, n_kv_heads, head_dim]`.
    pub k_cache: Tensor<4>,
    /// Fixed-size ring buffer V cache `[B, window_size, n_kv_heads, head_dim]`.
    pub v_cache: Tensor<4>,
    /// Cumulative absolute token position (used for RoPE).
    pub pos: usize,
    /// Number of valid populated slots (`0..=window_size`).
    pub len: usize,
}

impl SwaLayerState {
    /// Allocates a zero-initialized `O(1)` ring-buffer KV cache on `device`.
    pub fn zeros(
        batch_size: usize,
        window_size: usize,
        n_kv_heads: usize,
        head_dim: usize,
        device: &Device,
    ) -> Self {
        Self {
            k_cache: Tensor::<4>::zeros([batch_size, window_size, n_kv_heads, head_dim], device),
            v_cache: Tensor::<4>::zeros([batch_size, window_size, n_kv_heads, head_dim], device),
            pos: 0,
            len: 0,
        }
    }
}

/// Grouped-Query Sliding Window Attention (GQA-SWA) TimeMix layer with RoPE.
///
/// Supports optional Zero-Init on `o_proj` (`zero_init_o_proj == true`) for smooth grafting
/// onto pretrained Spiking-RWKV backbones.
#[derive(Module, Debug)]
pub struct HybridSwaTimeMix {
    /// Query projection `d_model -> d_model` (`n_q_heads * head_dim`), bias-free.
    pub q_proj: Linear,
    /// Key projection `d_model -> n_kv_heads * head_dim`, bias-free.
    pub k_proj: Linear,
    /// Value projection `d_model -> n_kv_heads * head_dim`, bias-free.
    pub v_proj: Linear,
    /// Output projection `d_model -> d_model`, bias-free (Zero-Init target when grafting).
    pub o_proj: Linear,
    /// Hidden channel dimension `d_model`.
    #[module(skip)]
    pub d_model: usize,
    /// Number of query heads.
    #[module(skip)]
    pub n_q_heads: usize,
    /// Number of key/value heads (GQA: `n_q_heads % n_kv_heads == 0`).
    #[module(skip)]
    pub n_kv_heads: usize,
    /// Per-head dimension `d_model / n_q_heads` (even for RoPE).
    #[module(skip)]
    pub head_dim: usize,
    /// Sliding attention window size `W`.
    #[module(skip)]
    pub window_size: usize,
    /// RoPE base frequency `theta`.
    #[module(skip)]
    pub rope_theta: f32,
    /// Enables BF16 autocast on linear projections while keeping RoPE and softmax in FP32.
    #[module(skip)]
    pub mixed_precision_bf16: bool,
}

impl HybridSwaTimeMix {
    /// Initializes a [`HybridSwaTimeMix`] layer.
    ///
    /// When `zero_init_o_proj == true`, `o_proj.weight` is initialized to exact zeros with
    /// `require_grad = true` so step-0 grafted output is identically `0.0`.
    #[allow(clippy::too_many_arguments)]
    pub fn new(
        d_model: usize,
        n_q_heads: usize,
        n_kv_heads: usize,
        window_size: usize,
        rope_theta: f32,
        zero_init_o_proj: bool,
        mixed_precision_bf16: bool,
        device: &Device,
    ) -> Self {
        assert!(d_model > 0, "HybridSwaTimeMix d_model must be > 0");
        assert!(n_q_heads > 0, "HybridSwaTimeMix n_q_heads must be > 0");
        assert!(n_kv_heads > 0, "HybridSwaTimeMix n_kv_heads must be > 0");
        assert!(
            d_model.is_multiple_of(n_q_heads),
            "HybridSwaTimeMix d_model ({d_model}) must be divisible by n_q_heads ({n_q_heads})"
        );
        let head_dim = d_model / n_q_heads;
        assert!(
            head_dim.is_multiple_of(2),
            "HybridSwaTimeMix head_dim ({head_dim}) must be even for RoPE"
        );
        assert!(
            n_q_heads.is_multiple_of(n_kv_heads),
            "HybridSwaTimeMix n_q_heads ({n_q_heads}) must be divisible by n_kv_heads ({n_kv_heads})"
        );
        assert!(window_size > 0, "HybridSwaTimeMix window_size must be > 0");
        assert!(
            rope_theta.is_finite() && rope_theta > 0.0,
            "HybridSwaTimeMix rope_theta must be finite and > 0"
        );

        let kv_dim = n_kv_heads * head_dim;
        let q_proj = LinearConfig::new(d_model, d_model)
            .with_bias(false)
            .init(device);
        let k_proj = LinearConfig::new(d_model, kv_dim)
            .with_bias(false)
            .init(device);
        let v_proj = LinearConfig::new(d_model, kv_dim)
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

        Self {
            q_proj,
            k_proj,
            v_proj,
            o_proj,
            d_model,
            n_q_heads,
            n_kv_heads,
            head_dim,
            window_size,
            rope_theta,
            mixed_precision_bf16,
        }
    }

    #[inline]
    fn bf16_active(&self, device: &Device) -> bool {
        self.mixed_precision_bf16 && device.supports_dtype(FloatDType::BF16)
    }

    /// Initializes a zero-filled `O(1)` [`SwaLayerState`] for `batch_size` sequences.
    pub fn init_state(&self, batch_size: usize, device: &Device) -> SwaLayerState {
        SwaLayerState::zeros(
            batch_size,
            self.window_size,
            self.n_kv_heads,
            self.head_dim,
            device,
        )
    }

    /// Sequence forward pass over `[B, T, d_model]` -> `[B, T, d_model]`.
    pub fn forward(&self, x: Tensor<3>) -> Tensor<3> {
        let [b, t, d_model] = x.dims();
        debug_assert_eq!(d_model, self.d_model);
        let device = x.device();
        if t == 0 {
            return Tensor::<3>::zeros([b, 0, d_model], &device);
        }
        let use_bf16 = self.bf16_active(&device);

        let q = linear_forward_precision(&self.q_proj, x.clone(), use_bf16)
            .cast(FloatDType::F32)
            .reshape([b, t, self.n_q_heads, self.head_dim])
            .swap_dims(1, 2);
        let k = linear_forward_precision(&self.k_proj, x.clone(), use_bf16)
            .cast(FloatDType::F32)
            .reshape([b, t, self.n_kv_heads, self.head_dim])
            .swap_dims(1, 2);
        let v = linear_forward_precision(&self.v_proj, x, use_bf16)
            .cast(FloatDType::F32)
            .reshape([b, t, self.n_kv_heads, self.head_dim])
            .swap_dims(1, 2);

        let q = apply_rope_seq(q, self.rope_theta);
        let k = apply_rope_seq(k, self.rope_theta);

        let k_rep = repeat_kv_heads(k, self.n_q_heads, self.n_kv_heads);
        let v_rep = repeat_kv_heads(v, self.n_q_heads, self.n_kv_heads);

        let scale = 1.0f32 / (self.head_dim as f32).sqrt();
        let scores = q.matmul(k_rep.swap_dims(2, 3)) * scale;
        let mask = build_swa_mask(t, self.window_size, &device);
        let attn = softmax(scores + mask, 3);
        let ctx = attn
            .matmul(v_rep)
            .swap_dims(1, 2)
            .reshape([b, t, self.d_model]);

        linear_forward_precision(&self.o_proj, ctx, use_bf16).cast(FloatDType::F32)
    }

    /// Single-token `O(1)` ring-buffer forward step over `[B, d_model]` -> `[B, d_model]`.
    pub fn forward_step(&self, x: Tensor<2>, state: &mut SwaLayerState) -> Tensor<2> {
        let [b, d_model] = x.dims();
        debug_assert_eq!(d_model, self.d_model);
        let device = x.device();
        let use_bf16 = self.bf16_active(&device);

        let q = linear_forward_precision(&self.q_proj, x.clone(), use_bf16)
            .cast(FloatDType::F32)
            .reshape([b, self.n_q_heads, self.head_dim]);
        let k = linear_forward_precision(&self.k_proj, x.clone(), use_bf16)
            .cast(FloatDType::F32)
            .reshape([b, self.n_kv_heads, self.head_dim]);
        let v = linear_forward_precision(&self.v_proj, x, use_bf16)
            .cast(FloatDType::F32)
            .reshape([b, self.n_kv_heads, self.head_dim]);

        let pos = state.pos;
        let q = apply_rope_step(q, pos, self.rope_theta);
        let k = apply_rope_step(k, pos, self.rope_theta);

        let slot = pos % self.window_size;
        state.k_cache = state.k_cache.clone().slice_assign(
            [0..b, slot..slot + 1, 0..self.n_kv_heads, 0..self.head_dim],
            k.unsqueeze_dim::<4>(1),
        );
        state.v_cache = state.v_cache.clone().slice_assign(
            [0..b, slot..slot + 1, 0..self.n_kv_heads, 0..self.head_dim],
            v.unsqueeze_dim::<4>(1),
        );
        state.len = (state.len + 1).min(self.window_size);
        state.pos = pos + 1;

        let valid_len = state.len;
        let k_valid = state
            .k_cache
            .clone()
            .slice([0..b, 0..valid_len, 0..self.n_kv_heads, 0..self.head_dim])
            .swap_dims(1, 2);
        let v_valid = state
            .v_cache
            .clone()
            .slice([0..b, 0..valid_len, 0..self.n_kv_heads, 0..self.head_dim])
            .swap_dims(1, 2);

        let k_rep = repeat_kv_heads(k_valid, self.n_q_heads, self.n_kv_heads);
        let v_rep = repeat_kv_heads(v_valid, self.n_q_heads, self.n_kv_heads);

        let scale = 1.0f32 / (self.head_dim as f32).sqrt();
        let q_4d = q.unsqueeze_dim::<4>(2); // [B, n_q_heads, 1, head_dim]
        let scores = q_4d.matmul(k_rep.swap_dims(2, 3)) * scale; // [B, n_q_heads, 1, valid_len]
        let attn = softmax(scores, 3);
        let ctx = attn.matmul(v_rep).reshape([b, self.d_model]);

        linear_forward_precision(&self.o_proj, ctx, use_bf16).cast(FloatDType::F32)
    }

    /// Converts this [`HybridSwaTimeMix`] layer into a pure-CPU [`PackedSwaTimeMix`].
    pub(crate) fn to_packed(&self) -> PackedSwaTimeMix {
        PackedSwaTimeMix {
            q_proj: CpuLinear::from_burn_linear(&self.q_proj),
            k_proj: CpuLinear::from_burn_linear(&self.k_proj),
            v_proj: CpuLinear::from_burn_linear(&self.v_proj),
            o_proj: CpuLinear::from_burn_linear(&self.o_proj),
            d_model: self.d_model,
            n_q_heads: self.n_q_heads,
            n_kv_heads: self.n_kv_heads,
            head_dim: self.head_dim,
            window_size: self.window_size,
            rope_inv_freq: compute_rope_inv_freq(self.head_dim, self.rope_theta),
        }
    }
}

// ============================================================================
// Pure-CPU Packed & Fast SIMD SWA Inference
// ============================================================================

/// Pure-CPU packed representation of [`HybridSwaTimeMix`] used by [`crate::PackedSpikingRwkv`].
#[derive(Clone, Debug)]
pub(crate) struct PackedSwaTimeMix {
    pub(crate) q_proj: CpuLinear,
    pub(crate) k_proj: CpuLinear,
    pub(crate) v_proj: CpuLinear,
    pub(crate) o_proj: CpuLinear,
    pub(crate) d_model: usize,
    pub(crate) n_q_heads: usize,
    pub(crate) n_kv_heads: usize,
    pub(crate) head_dim: usize,
    pub(crate) window_size: usize,
    pub(crate) rope_inv_freq: Vec<f32>,
}

impl PackedSwaTimeMix {
    #[inline]
    pub(crate) fn num_params(&self) -> usize {
        self.q_proj.num_params()
            + self.k_proj.num_params()
            + self.v_proj.num_params()
            + self.o_proj.num_params()
    }

    #[inline]
    pub(crate) fn kv_cache_elems(&self) -> usize {
        self.window_size * self.n_kv_heads * self.head_dim
    }

    /// Executes 1-token GQA-SWA with BF16 ring-buffer KV cache (`k_cache`, `v_cache`).
    pub(crate) fn forward_step_vec(
        &self,
        x: &[f32],
        k_cache: &mut [u16],
        v_cache: &mut [u16],
        pos: &mut usize,
        len: &mut usize,
    ) -> Vec<f32> {
        let mut q = vec![0.0f32; self.d_model];
        let kv_dim = self.n_kv_heads * self.head_dim;
        let mut k = vec![0.0f32; kv_dim];
        let mut v = vec![0.0f32; kv_dim];
        let mut ctx = vec![0.0f32; self.d_model];
        let mut scores = vec![0.0f32; self.window_size];
        let mut out = vec![0.0f32; self.d_model];

        self.q_proj.forward_into(x, &mut q);
        self.k_proj.forward_into(x, &mut k);
        self.v_proj.forward_into(x, &mut v);

        swa_ring_attend_into(
            &mut q,
            &mut k,
            &v,
            self.n_q_heads,
            self.n_kv_heads,
            self.head_dim,
            self.window_size,
            &self.rope_inv_freq,
            k_cache,
            v_cache,
            pos,
            len,
            &mut scores,
            &mut ctx,
        );

        self.o_proj.forward_into(&ctx, &mut out);
        out
    }
}

/// SIMD-accelerated CPU representation of [`HybridSwaTimeMix`] used by [`crate::FastPackedSpikingRwkv`].
#[derive(Debug)]
pub(crate) struct FastSwaTimeMix {
    q_proj: FastLmHeadF32,
    k_proj: FastLmHeadF32,
    v_proj: FastLmHeadF32,
    o_proj: FastLmHeadF32,
    d_model: usize,
    n_q_heads: usize,
    n_kv_heads: usize,
    head_dim: usize,
    window_size: usize,
    rope_inv_freq: Vec<f32>,
}

impl FastSwaTimeMix {
    pub(crate) fn from_packed(swa: &PackedSwaTimeMix) -> Self {
        Self {
            q_proj: FastLmHeadF32::from_col_major_linear(
                &swa.q_proj.weight,
                swa.q_proj.d_in,
                swa.q_proj.d_out,
            ),
            k_proj: FastLmHeadF32::from_col_major_linear(
                &swa.k_proj.weight,
                swa.k_proj.d_in,
                swa.k_proj.d_out,
            ),
            v_proj: FastLmHeadF32::from_col_major_linear(
                &swa.v_proj.weight,
                swa.v_proj.d_in,
                swa.v_proj.d_out,
            ),
            o_proj: FastLmHeadF32::from_col_major_linear(
                &swa.o_proj.weight,
                swa.o_proj.d_in,
                swa.o_proj.d_out,
            ),
            d_model: swa.d_model,
            n_q_heads: swa.n_q_heads,
            n_kv_heads: swa.n_kv_heads,
            head_dim: swa.head_dim,
            window_size: swa.window_size,
            rope_inv_freq: swa.rope_inv_freq.clone(),
        }
    }

    #[inline]
    pub(crate) fn weight_bytes(&self) -> usize {
        self.q_proj.weight_bytes()
            + self.k_proj.weight_bytes()
            + self.v_proj.weight_bytes()
            + self.o_proj.weight_bytes()
    }

    #[inline]
    pub(crate) fn kv_cache_elems(&self) -> usize {
        self.window_size * self.n_kv_heads * self.head_dim
    }

    #[allow(clippy::too_many_arguments)]
    pub(crate) fn forward_step_into(
        &self,
        x: &[f32],
        k_cache: &mut [u16],
        v_cache: &mut [u16],
        pos: &mut usize,
        len: &mut usize,
        q_buf: &mut [f32],
        k_buf: &mut [f32],
        v_buf: &mut [f32],
        scores_buf: &mut [f32],
        ctx_buf: &mut [f32],
        out: &mut [f32],
        pool: &CpuThreadPool,
    ) {
        let kv_dim = self.n_kv_heads * self.head_dim;
        let q = &mut q_buf[..self.d_model];
        let k = &mut k_buf[..kv_dim];
        let v = &mut v_buf[..kv_dim];
        let ctx = &mut ctx_buf[..self.d_model];

        self.q_proj.forward_into(x, q, Some(pool));
        self.k_proj.forward_into(x, k, Some(pool));
        self.v_proj.forward_into(x, v, Some(pool));

        swa_ring_attend_into(
            q,
            k,
            v,
            self.n_q_heads,
            self.n_kv_heads,
            self.head_dim,
            self.window_size,
            &self.rope_inv_freq,
            k_cache,
            v_cache,
            pos,
            len,
            &mut scores_buf[..self.window_size],
            ctx,
        );

        self.o_proj.forward_into(ctx, out, Some(pool));
    }
}

/// Core pure-CPU ring-buffer RoPE + GQA sliding-window attention shared by `PackedSwaTimeMix`
/// and `FastSwaTimeMix` (guarantees numerical parity).
#[allow(clippy::too_many_arguments)]
fn swa_ring_attend_into(
    q: &mut [f32],
    k: &mut [f32],
    v: &[f32],
    n_q_heads: usize,
    n_kv_heads: usize,
    head_dim: usize,
    window_size: usize,
    rope_inv_freq: &[f32],
    k_cache: &mut [u16],
    v_cache: &mut [u16],
    pos: &mut usize,
    len: &mut usize,
    scores: &mut [f32],
    ctx: &mut [f32],
) {
    let cur_pos = *pos;
    apply_rope_cpu_inplace(q, n_q_heads, head_dim, cur_pos, rope_inv_freq);
    apply_rope_cpu_inplace(k, n_kv_heads, head_dim, cur_pos, rope_inv_freq);

    let kv_dim = n_kv_heads * head_dim;
    let slot = cur_pos % window_size;
    let slot_off = slot * kv_dim;
    for i in 0..kv_dim {
        k_cache[slot_off + i] = f32_to_bf16_bits(k[i]);
        v_cache[slot_off + i] = f32_to_bf16_bits(v[i]);
    }
    let valid_len = (*len + 1).min(window_size);
    *len = valid_len;
    *pos = cur_pos + 1;

    let group_size = n_q_heads / n_kv_heads;
    let scale = 1.0f32 / (head_dim as f32).sqrt();

    for qh in 0..n_q_heads {
        let kvh = qh / group_size;
        let q_slice = &q[qh * head_dim..(qh + 1) * head_dim];

        // 1. Dot products against valid slots in ring buffer
        let mut max_score = f32::NEG_INFINITY;
        for (s, score_dst) in scores.iter_mut().enumerate().take(valid_len) {
            let k_off = s * kv_dim + kvh * head_dim;
            let k_slot = &k_cache[k_off..k_off + head_dim];
            let mut dot = 0.0f32;
            for d in 0..head_dim {
                dot += q_slice[d] * bf16_bits_to_f32(k_slot[d]);
            }
            let sc = dot * scale;
            *score_dst = sc;
            if sc > max_score {
                max_score = sc;
            }
        }

        // 2. Stable FP32 softmax
        let mut sum_exp = 0.0f32;
        for sc in &mut scores[..valid_len] {
            let w = (*sc - max_score).exp();
            *sc = w;
            sum_exp += w;
        }
        let inv_sum = if sum_exp > 0.0 { 1.0 / sum_exp } else { 0.0 };

        // 3. Weighted sum over V slots
        let ctx_slice = &mut ctx[qh * head_dim..(qh + 1) * head_dim];
        ctx_slice.fill(0.0);
        for (s, &w_raw) in scores[..valid_len].iter().enumerate() {
            let w = w_raw * inv_sum;
            let v_off = s * kv_dim + kvh * head_dim;
            let v_slot = &v_cache[v_off..v_off + head_dim];
            for d in 0..head_dim {
                ctx_slice[d] += w * bf16_bits_to_f32(v_slot[d]);
            }
        }
    }
}
