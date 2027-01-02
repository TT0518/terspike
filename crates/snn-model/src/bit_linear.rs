//! BitNet b1.58 AbsMean ternary linear layer (QAT + STE) and bit-packed
//! multiplication-free (`AND + POPCNT`) inference layer.
//!
//! Implements Sections 2.3, 2.4, and 3.1 of `design_snn_bitnet.md`:
//! - Training (QAT + STE):
//!   - `gamma = max(mean(|W|), 1e-5)`
//!   - `W_q = clamp(round(W / gamma), -1, +1)` in `{-1, 0, +1}`
//!   - `W_ste = W + detach(W_q * gamma - W)`
//! - Inference (`PackedBitLinear`):
//!   - 32 input channels packed into one `u32` word across two bit-planes
//!     (`pos_masks` for `+1`, `neg_masks` for `-1`, 2 bits/weight).
//!   - Column-major by output channel `j` (`base = j * words_per_col`).
//!   - Pure `AND + POPCNT` inner loop with zero-word skipping and a single final
//!     multiply by `gamma`.

use burn::module::{Param, ParamId};
use burn::nn::Initializer;
use burn::prelude::*;
use burn::tensor::FloatDType;
use serde::{Deserialize, Serialize};
use snn_core::{weight_zero_ratio, weight_zero_ratio_tensor};

use crate::train_fast_ctx::{
    StepWeightCache, cached_int8_bitlinear_forward_3d,
    cached_int8_bitlinear_forward_3d_prequantized, cached_spike_bitlinear_forward_3d,
};

/// Floor constant for AbsMean scale `gamma` to avoid division by zero.
pub const BITLINEAR_GAMMA_EPS: f32 = 1e-5;

/// Floor constant for per-token AbsMax INT8 activation scale `alpha`.
pub const INT8_ACT_EPS: f32 = 1e-5;

/// Symmetric INT8 activation quantization range maximum (`127.0`).
pub const INT8_ACT_QMAX: f32 = 127.0;

/// Configuration for [`BitLinear`].
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct BitLinearConfig {
    /// Input feature dimension `d_in`.
    pub d_in: usize,
    /// Output feature dimension `d_out`.
    pub d_out: usize,
}

impl BitLinearConfig {
    /// Creates a new [`BitLinearConfig`].
    pub fn new(d_in: usize, d_out: usize) -> Self {
        Self { d_in, d_out }
    }

    /// Initializes a [`BitLinear`] layer on `device` with `Normal(0, 1 / sqrt(d_in))`
    /// latent weights of shape `[d_in, d_out]`.
    pub fn init(&self, device: &Device) -> BitLinear {
        BitLinear::new(self.d_in, self.d_out, device)
    }
}

/// BitNet b1.58 ternary linear layer using AbsMean QAT with Straight-Through Estimator (STE).
///
/// Stores FP32 latent weights `weight` of shape `[d_in, d_out]`, updated by the optimizer
/// while forward passes use quantized ternary weights `W_q * gamma`.
#[derive(Module, Debug)]
pub struct BitLinear {
    /// Latent weight matrix of shape `[d_in, d_out]`.
    pub weight: Param<Tensor<2>>,
    /// Input feature dimension.
    #[module(skip)]
    pub d_in: usize,
    /// Output feature dimension.
    #[module(skip)]
    pub d_out: usize,
}

impl BitLinear {
    /// Initializes a [`BitLinear`] layer with latent weights sampled from
    /// `Normal(0, 1 / sqrt(d_in))`.
    pub fn new(d_in: usize, d_out: usize, device: &Device) -> Self {
        assert!(d_in > 0, "BitLinear d_in must be > 0");
        assert!(d_out > 0, "BitLinear d_out must be > 0");
        let std = 1.0 / (d_in as f64).sqrt();
        let weight = Initializer::Normal { mean: 0.0, std }.init([d_in, d_out], device);
        Self {
            weight,
            d_in,
            d_out,
        }
    }

    /// Constructs a [`BitLinear`] layer from an explicit latent weight tensor `[d_in, d_out]`.
    pub fn from_weight(weight: Tensor<2>) -> Self {
        let [d_in, d_out] = weight.dims();
        assert!(d_in > 0 && d_out > 0, "BitLinear weight dims must be > 0");
        Self {
            weight: Param::initialized(ParamId::new(), weight).set_require_grad(true),
            d_in,
            d_out,
        }
    }

    /// Returns the input dimension `d_in`.
    #[inline]
    pub fn d_in(&self) -> usize {
        self.d_in
    }

    /// Returns the output dimension `d_out`.
    #[inline]
    pub fn d_out(&self) -> usize {
        self.d_out
    }

    /// Computes detached ternary weights `W_q in {-1, 0, +1}` of shape `[d_in, d_out]`
    /// and AbsMean scale `gamma = max(mean(|W|), 1e-5)` of shape `[1]`.
    pub fn ternary_weights_and_gamma(&self) -> (Tensor<2>, Tensor<1>) {
        let w_det = self.weight.val().detach();
        let gamma = w_det.clone().abs().mean().clamp_min(BITLINEAR_GAMMA_EPS);
        let gamma_2d = gamma.clone().unsqueeze_dim::<2>(0);
        let w_q = (w_det / gamma_2d).round().clamp(-1.0, 1.0);
        (w_q, gamma)
    }

    /// Computes `(W_ste, w_zero_tensor)` with no host synchronization.
    ///
    /// - `W_ste = detach(W_q * gamma) + (W - detach(W))` (mathematically identical to
    ///   `W + detach(W_q * gamma - W)`, avoiding floating-point cancellation from `W`
    ///   while preserving exact STE backward identity `dW_ste / dW = 1`).
    /// - `w_zero_tensor` is an on-device `[1]` tensor containing `mean(W_q == 0)`.
    pub fn quantized_weight_ste_tensor(&self) -> (Tensor<2>, Tensor<1>) {
        let w = self.weight.val();
        let (w_q, gamma) = self.ternary_weights_and_gamma();
        let zero_ratio = weight_zero_ratio_tensor(&w_q);
        let w_quant = (w_q * gamma.unsqueeze_dim::<2>(0)).detach();
        let w_ste = w_quant + (w.clone() - w.detach());
        (w_ste, zero_ratio)
    }

    /// Computes `(W_ste, zero_ratio)` using AbsMean ternary quantization and STE.
    pub fn quantized_weight_ste(&self) -> (Tensor<2>, f32) {
        let w = self.weight.val();
        let (w_q, gamma) = self.ternary_weights_and_gamma();
        let zero_ratio = weight_zero_ratio(&w_q);
        let w_quant = (w_q * gamma.unsqueeze_dim::<2>(0)).detach();
        let w_ste = w_quant + (w.clone() - w.detach());
        (w_ste, zero_ratio)
    }

    /// Computes `W_ste` only (without computing or syncing `zero_ratio`).
    pub fn quantized_weight_ste_only(&self) -> Tensor<2> {
        let w = self.weight.val();
        let (w_q, gamma) = self.ternary_weights_and_gamma();
        let w_quant = (w_q * gamma.unsqueeze_dim::<2>(0)).detach();
        w_quant + (w.clone() - w.detach())
    }

    /// Computes unit-scale ternary STE weight `W_{q,ste} = W_q + (W - detach(W)) / gamma`
    /// and detached scale `gamma`.
    ///
    /// Multiplying `(x @ W_{q,ste}) * gamma` preserves the exact STE gradient
    /// `dL/dW = x^T @ dL/dy` while keeping ternary matmul accumulation exact in `f32`
    /// (matching `PackedBitLinear`'s final single multiply by `gamma`).
    fn unit_ternary_ste_and_gamma(&self) -> (Tensor<2>, Tensor<1>, Tensor<2>) {
        let w = self.weight.val();
        let (w_q, gamma) = self.ternary_weights_and_gamma();
        let gamma_det = gamma.detach();
        let w_q_ste =
            w_q.clone().detach() + (w.clone() - w.detach()) / gamma_det.clone().unsqueeze_dim::<2>(0);
        (w_q_ste, gamma_det, w_q)
    }

    /// Rank-3 sequence forward pass (`[B, T, d_in] -> ([B, T, d_out], w_zero_tensor)`),
    /// keeping the weight zero ratio on-device to avoid per-layer host synchronization.
    pub fn forward_3d_with_zero_tensor(&self, x: Tensor<3>) -> (Tensor<3>, Tensor<1>) {
        self.forward_3d_with_zero_tensor_precision(x, false)
    }

    /// Precision-aware rank-3 sequence forward pass (`[B, T, d_in] -> ([B, T, d_out], w_zero_tensor)`).
    ///
    /// When `use_bf16 == true`:
    /// - Master `weight` (`Param<Tensor<2>>`), AbsMean `gamma` reduction, and ternary rounding `W_q`
    ///   stay in **FP32** so STE latent weight updates never vanish.
    /// - Matmul operands (`x` and `W_{q,ste}`) are cast to `DType::BF16` via Burn's differentiable
    ///   `cast`, activating BF16 TensorCores and halving activation memory while automatically
    ///   casting backward gradients back to FP32 for master weights.
    pub fn forward_3d_with_zero_tensor_precision(
        &self,
        x: Tensor<3>,
        use_bf16: bool,
    ) -> (Tensor<3>, Tensor<1>) {
        let (w_q_ste, gamma, w_q) = self.unit_ternary_ste_and_gamma();
        let zero_tensor = weight_zero_ratio_tensor(&w_q).cast(FloatDType::F32);
        let out = if use_bf16 {
            let x_bf16 = x.cast(FloatDType::BF16);
            let w_bf16 = w_q_ste.cast(FloatDType::BF16).unsqueeze_dim::<3>(0);
            let gamma_bf16 = gamma
                .cast(FloatDType::BF16)
                .unsqueeze_dim::<2>(0)
                .unsqueeze_dim::<3>(0);
            x_bf16.matmul(w_bf16) * gamma_bf16
        } else {
            x.matmul(w_q_ste.unsqueeze_dim::<3>(0))
                * gamma.unsqueeze_dim::<2>(0).unsqueeze_dim::<3>(0)
        };
        (out, zero_tensor)
    }

    /// Fast training rank-3 sequence forward (`[B, T, d_in] -> ([B, T, d_out], w_zero_tensor)`)
    /// using [`StepWeightCache`] (0 per-microstep weight quantizations) and a single 1-node
    /// custom STE backward pass (routing `dW = S^T @ dY` through `sparse_spike_dw` when
    /// `cache.sparse_spike_dw_enabled()` is active).
    pub fn forward_3d_fast(
        &self,
        x: Tensor<3>,
        cache: &StepWeightCache,
        use_bf16: bool,
    ) -> (Tensor<3>, Tensor<1>) {
        let entry = cache.resolve_or_quantize(self.weight.id, &self.weight.val());
        cached_spike_bitlinear_forward_3d(
            x,
            self.weight.val(),
            entry.as_ref(),
            use_bf16,
            cache.sparse_spike_dw_enabled(),
        )
    }

    /// Rank-3 sequence forward pass for training (`[B, T, d_in] -> ([B, T, d_out], zero_ratio)`).
    ///
    /// Uses rank-3 batched matmul `x.matmul(w_ste.unsqueeze_dim::<3>(0))` per Burn 0.22.1.
    pub fn forward_3d(&self, x: Tensor<3>) -> (Tensor<3>, f32) {
        let (w_q_ste, gamma, w_q) = self.unit_ternary_ste_and_gamma();
        let zero_ratio = weight_zero_ratio(&w_q);
        let out = x.matmul(w_q_ste.unsqueeze_dim::<3>(0))
            * gamma.unsqueeze_dim::<2>(0).unsqueeze_dim::<3>(0);
        (out, zero_ratio)
    }

    /// Rank-2 forward pass for single-step inference and dense parity verification
    /// (`[B, d_in] -> [B, d_out]`).
    pub fn forward_2d(&self, x: Tensor<2>) -> Tensor<2> {
        self.forward_2d_precision(x, false)
    }

    /// Precision-aware rank-2 forward pass (`[B, d_in] -> [B, d_out]`), keeping AbsMean `gamma`
    /// and master `weight` in FP32 while executing the matmul in BF16 when `use_bf16 == true`.
    pub fn forward_2d_precision(&self, x: Tensor<2>, use_bf16: bool) -> Tensor<2> {
        let (w_q_ste, gamma, _w_q) = self.unit_ternary_ste_and_gamma();
        if use_bf16 {
            let x_bf16 = x.cast(FloatDType::BF16);
            let w_bf16 = w_q_ste.cast(FloatDType::BF16);
            let gamma_bf16 = gamma.cast(FloatDType::BF16).unsqueeze_dim::<2>(0);
            x_bf16.matmul(w_bf16) * gamma_bf16
        } else {
            x.matmul(w_q_ste) * gamma.unsqueeze_dim::<2>(0)
        }
    }
}

/// Bit-packed ternary linear layer for multiplication-free `AND + POPCNT` inference.
///
/// Packs 32 input channels per `u32` word across two bit-planes (`pos_masks` for `+1`,
/// `neg_masks` for `-1`, 2 bits per weight = 1/16 of FP32 size), stored column-major
/// by output channel `j` so channel `j` occupies `j * words_per_col .. (j + 1) * words_per_col`.
#[derive(Clone, Debug, PartialEq)]
pub struct PackedBitLinear {
    d_in: usize,
    d_out: usize,
    words_per_col: usize,
    gamma: f32,
    pos_masks: Vec<u32>,
    neg_masks: Vec<u32>,
}

impl PackedBitLinear {
    /// Converts a trained [`BitLinear`] layer into its 2-bit-plane packed representation.
    ///
    /// Uses the exact same backend ternary quantization (`ternary_weights_and_gamma`)
    /// so tie-breaking matches [`BitLinear::forward_2d`] identically.
    pub fn from_bit_linear(layer: &BitLinear) -> Self {
        let (w_q, gamma_t) = layer.ternary_weights_and_gamma();
        let [d_in, d_out] = w_q.dims();
        let gamma = gamma_t.into_scalar::<f32>();
        let w_q_vec = w_q
            .into_data()
            .try_to_vec::<f32>()
            .expect("BitLinear ternary weights must convert to Vec<f32>");
        Self::from_ternary_slice(d_in, d_out, &w_q_vec, gamma)
    }

    /// Packs a row-major `[d_in, d_out]` ternary weight slice (`{-1, 0, +1}`) and scale `gamma`.
    pub fn from_ternary_slice(
        d_in: usize,
        d_out: usize,
        w_q_row_major: &[f32],
        gamma: f32,
    ) -> Self {
        assert_eq!(
            w_q_row_major.len(),
            d_in * d_out,
            "ternary weight slice len {} != d_in * d_out ({})",
            w_q_row_major.len(),
            d_in * d_out
        );
        let words_per_col = d_in.div_ceil(32);
        let total_words = d_out * words_per_col;
        let mut pos_masks = vec![0u32; total_words];
        let mut neg_masks = vec![0u32; total_words];

        for i in 0..d_in {
            let word_idx = i / 32;
            let bit = 1u32 << (i % 32);
            let row_offset = i * d_out;
            for j in 0..d_out {
                let val = w_q_row_major[row_offset + j];
                let col_idx = j * words_per_col + word_idx;
                if val > 0.5 {
                    pos_masks[col_idx] |= bit;
                } else if val < -0.5 {
                    neg_masks[col_idx] |= bit;
                }
            }
        }

        Self {
            d_in,
            d_out,
            words_per_col,
            gamma,
            pos_masks,
            neg_masks,
        }
    }

    /// Reconstructs a [`PackedBitLinear`] directly from validated raw 2-bit bit-planes.
    pub fn from_raw_parts(
        d_in: usize,
        d_out: usize,
        gamma: f32,
        pos_masks: Vec<u32>,
        neg_masks: Vec<u32>,
    ) -> Self {
        let words_per_col = d_in.div_ceil(32);
        let expected_words = d_out * words_per_col;
        assert_eq!(
            pos_masks.len(),
            expected_words,
            "pos_masks len {} != d_out * words_per_col ({expected_words})",
            pos_masks.len()
        );
        assert_eq!(
            neg_masks.len(),
            expected_words,
            "neg_masks len {} != d_out * words_per_col ({expected_words})",
            neg_masks.len()
        );
        Self {
            d_in,
            d_out,
            words_per_col,
            gamma,
            pos_masks,
            neg_masks,
        }
    }

    /// Returns input dimension `d_in`.
    #[inline]
    pub fn d_in(&self) -> usize {
        self.d_in
    }

    /// Returns output dimension `d_out`.
    #[inline]
    pub fn d_out(&self) -> usize {
        self.d_out
    }

    /// Returns number of `u32` words per output column (`d_in.div_ceil(32)`).
    #[inline]
    pub fn words_per_col(&self) -> usize {
        self.words_per_col
    }

    /// Returns the AbsMean scale factor `gamma`.
    #[inline]
    pub fn gamma(&self) -> f32 {
        self.gamma
    }

    /// Returns the `+1` bit-plane (`d_out * words_per_col`, column-major by output channel).
    #[inline]
    pub fn pos_masks(&self) -> &[u32] {
        &self.pos_masks
    }

    /// Returns the `-1` bit-plane (`d_out * words_per_col`, column-major by output channel).
    #[inline]
    pub fn neg_masks(&self) -> &[u32] {
        &self.neg_masks
    }

    /// Returns the packed bit-plane storage size in bytes (`(pos_masks + neg_masks) * 4`).
    #[inline]
    pub fn packed_bytes(&self) -> usize {
        (self.pos_masks.len() + self.neg_masks.len()) * std::mem::size_of::<u32>()
    }

    /// Computes the exact weight zero ratio `mean(W_q == 0)` from the packed bit-planes.
    pub fn weight_zero_ratio(&self) -> f32 {
        let total = self.d_in * self.d_out;
        if total == 0 {
            return 0.0;
        }
        let non_zero: u64 = self
            .pos_masks
            .iter()
            .zip(self.neg_masks.iter())
            .map(|(&p, &n)| (p | n).count_ones() as u64)
            .sum();
        1.0 - (non_zero as f32) / (total as f32)
    }

    /// Packs a slice of binary `0/1` spikes into `spikes.len().div_ceil(32)` `u32` words.
    ///
    /// Any element `> 0.5` sets its corresponding bit to `1`. Tail bits beyond `spikes.len()`
    /// remain `0`.
    pub fn pack_spikes(spikes: &[f32]) -> Vec<u32> {
        let n_words = spikes.len().div_ceil(32);
        let mut words = vec![0u32; n_words];
        for (i, &s) in spikes.iter().enumerate() {
            if s > 0.5 {
                words[i / 32] |= 1u32 << (i % 32);
            }
        }
        words
    }

    /// Packs integer spikes (`S in {0, ..., max_spike_level}`) into bit-planes for
    /// multiplication-free bit-sliced `AND + POPCNT` inference in ISN mode (`D > 1`).
    ///
    /// For `max_spike_level <= 1`, returns a single bit-plane equivalent to [`Self::pack_spikes`].
    pub fn pack_isn_spikes(spikes: &[f32], max_spike_level: u32) -> Vec<Vec<u32>> {
        if max_spike_level <= 1 {
            return vec![Self::pack_spikes(spikes)];
        }
        let n_bits = (u32::BITS - max_spike_level.leading_zeros()) as usize;
        let n_words = spikes.len().div_ceil(32);
        let mut planes = vec![vec![0u32; n_words]; n_bits];
        for (i, &s) in spikes.iter().enumerate() {
            let level = (s.round().max(0.0) as u32).min(max_spike_level);
            if level == 0 {
                continue;
            }
            let word_idx = i / 32;
            let bit = 1u32 << (i % 32);
            for (p, plane) in planes.iter_mut().enumerate() {
                if ((level >> p) & 1) != 0 {
                    plane[word_idx] |= bit;
                }
            }
        }
        planes
    }

    /// Executes multiplication-free `AND + POPCNT` inference for packed binary spikes.
    ///
    /// Skips zero spike words (`if spike_word == 0 { continue; }`) without touching weight
    /// bit-planes, accumulates integer `popcnt(s & pos) - popcnt(s & neg)`, and applies a
    /// single final multiply by `gamma`.
    pub fn forward_packed(&self, spike_words: &[u32]) -> Vec<f32> {
        assert_eq!(
            spike_words.len(),
            self.words_per_col,
            "spike_words length {} != words_per_col {}",
            spike_words.len(),
            self.words_per_col
        );

        let wpc = self.words_per_col;
        let mut out = vec![0.0f32; self.d_out];

        for (j, out_j) in out.iter_mut().enumerate() {
            let base = j * wpc;
            let pos_col = &self.pos_masks[base..base + wpc];
            let neg_col = &self.neg_masks[base..base + wpc];
            let mut acc: i32 = 0;

            for w in 0..wpc {
                let spike_word = spike_words[w];
                if spike_word == 0 {
                    continue;
                }
                acc += (spike_word & pos_col[w]).count_ones() as i32;
                acc -= (spike_word & neg_col[w]).count_ones() as i32;
            }

            *out_j = (acc as f32) * self.gamma;
        }

        out
    }

    /// Executes multiplication-free bit-sliced `AND + POPCNT` inference for integer spike
    /// bit-planes (`D >= 1`).
    ///
    /// Delegates directly to [`Self::forward_packed`] when `bit_planes.len() == 1`.
    pub fn forward_packed_isn(&self, bit_planes: &[Vec<u32>]) -> Vec<f32> {
        assert!(
            !bit_planes.is_empty(),
            "bit_planes must contain at least one plane"
        );
        if bit_planes.len() == 1 {
            return self.forward_packed(&bit_planes[0]);
        }

        let wpc = self.words_per_col;
        for (p, plane) in bit_planes.iter().enumerate() {
            assert_eq!(
                plane.len(),
                wpc,
                "bit_plane[{p}] length {} != words_per_col {wpc}",
                plane.len()
            );
        }

        let mut out = vec![0.0f32; self.d_out];
        for (j, out_j) in out.iter_mut().enumerate() {
            let base = j * wpc;
            let pos_col = &self.pos_masks[base..base + wpc];
            let neg_col = &self.neg_masks[base..base + wpc];
            let mut acc: i64 = 0;

            for (p, plane) in bit_planes.iter().enumerate() {
                let mut plane_acc: i32 = 0;
                for w in 0..wpc {
                    let spike_word = plane[w];
                    if spike_word == 0 {
                        continue;
                    }
                    plane_acc += (spike_word & pos_col[w]).count_ones() as i32;
                    plane_acc -= (spike_word & neg_col[w]).count_ones() as i32;
                }
                acc += (plane_acc as i64) << p;
            }

            *out_j = (acc as f32) * self.gamma;
        }

        out
    }

    /// Packs bipolar binary spikes (`S in {-1, 0, +1}`) into `(pos_words, neg_words)` where
    /// `pos_words` marks `s > 0.5` and `neg_words` marks `s < -0.5`.
    pub fn pack_bipolar_spikes(spikes: &[f32]) -> (Vec<u32>, Vec<u32>) {
        let n_words = spikes.len().div_ceil(32);
        let mut pos_words = vec![0u32; n_words];
        let mut neg_words = vec![0u32; n_words];
        for (i, &s) in spikes.iter().enumerate() {
            let word_idx = i / 32;
            let bit = 1u32 << (i % 32);
            if s > 0.5 {
                pos_words[word_idx] |= bit;
            } else if s < -0.5 {
                neg_words[word_idx] |= bit;
            }
        }
        (pos_words, neg_words)
    }

    /// Packs bipolar integer spikes (`S in {-D, ..., 0, ..., +D}`) into `(pos_planes, neg_planes)`
    /// for multiplication-free bit-sliced `AND + POPCNT` inference.
    pub fn pack_bipolar_isn_spikes(
        spikes: &[f32],
        max_spike_level: u32,
    ) -> (Vec<Vec<u32>>, Vec<Vec<u32>>) {
        if max_spike_level <= 1 {
            let (pw, nw) = Self::pack_bipolar_spikes(spikes);
            return (vec![pw], vec![nw]);
        }
        let n_bits = (u32::BITS - max_spike_level.leading_zeros()) as usize;
        let n_words = spikes.len().div_ceil(32);
        let mut pos_planes = vec![vec![0u32; n_words]; n_bits];
        let mut neg_planes = vec![vec![0u32; n_words]; n_bits];
        for (i, &s) in spikes.iter().enumerate() {
            let word_idx = i / 32;
            let bit = 1u32 << (i % 32);
            if s > 0.0 {
                let level = (s.round() as u32).min(max_spike_level);
                for (p, plane) in pos_planes.iter_mut().enumerate() {
                    if ((level >> p) & 1) != 0 {
                        plane[word_idx] |= bit;
                    }
                }
            } else if s < 0.0 {
                let level = ((-s).round() as u32).min(max_spike_level);
                for (p, plane) in neg_planes.iter_mut().enumerate() {
                    if ((level >> p) & 1) != 0 {
                        plane[word_idx] |= bit;
                    }
                }
            }
        }
        (pos_planes, neg_planes)
    }

    /// Executes multiplication-free `AND + POPCNT` inference for bipolar binary spikes
    /// `S = s_pos - s_neg in {-1, 0, +1}` with zero floating-point multiplications in the
    /// inner loop and a single final multiply by `gamma`.
    pub fn forward_packed_bipolar(&self, pos_words: &[u32], neg_words: &[u32]) -> Vec<f32> {
        let wpc = self.words_per_col;
        assert_eq!(pos_words.len(), wpc);
        assert_eq!(neg_words.len(), wpc);

        let mut out = vec![0.0f32; self.d_out];
        for (j, out_j) in out.iter_mut().enumerate() {
            let base = j * wpc;
            let pos_col = &self.pos_masks[base..base + wpc];
            let neg_col = &self.neg_masks[base..base + wpc];
            let mut acc: i32 = 0;

            for w in 0..wpc {
                let pw = pos_words[w];
                let nw = neg_words[w];
                if pw != 0 {
                    acc += (pw & pos_col[w]).count_ones() as i32;
                    acc -= (pw & neg_col[w]).count_ones() as i32;
                }
                if nw != 0 {
                    acc -= (nw & pos_col[w]).count_ones() as i32;
                    acc += (nw & neg_col[w]).count_ones() as i32;
                }
            }

            *out_j = (acc as f32) * self.gamma;
        }
        out
    }

    /// Executes multiplication-free bit-sliced `AND + POPCNT` inference for bipolar integer
    /// spikes `S in [-D, +D]`.
    pub fn forward_packed_bipolar_isn(
        &self,
        pos_planes: &[Vec<u32>],
        neg_planes: &[Vec<u32>],
    ) -> Vec<f32> {
        assert_eq!(pos_planes.len(), neg_planes.len());
        assert!(!pos_planes.is_empty());
        if pos_planes.len() == 1 {
            return self.forward_packed_bipolar(&pos_planes[0], &neg_planes[0]);
        }

        let wpc = self.words_per_col;
        let mut out = vec![0.0f32; self.d_out];
        for (j, out_j) in out.iter_mut().enumerate() {
            let base = j * wpc;
            let pos_col = &self.pos_masks[base..base + wpc];
            let neg_col = &self.neg_masks[base..base + wpc];
            let mut acc: i64 = 0;

            for (p, (pp, np)) in pos_planes.iter().zip(neg_planes.iter()).enumerate() {
                let mut plane_acc: i32 = 0;
                for w in 0..wpc {
                    let pw = pp[w];
                    let nw = np[w];
                    if pw != 0 {
                        plane_acc += (pw & pos_col[w]).count_ones() as i32;
                        plane_acc -= (pw & neg_col[w]).count_ones() as i32;
                    }
                    if nw != 0 {
                        plane_acc -= (nw & pos_col[w]).count_ones() as i32;
                        plane_acc += (nw & neg_col[w]).count_ones() as i32;
                    }
                }
                acc += (plane_acc as i64) << p;
            }

            *out_j = (acc as f32) * self.gamma;
        }
        out
    }

    /// Convenience helper for bipolar spikes (`{-1, 0, +1}` or `[-D, +D]`): packs into
    /// positive/negative bit-planes and runs pure multiplication-free `AND + POPCNT`.
    pub fn forward_spikes_bipolar(&self, spikes: &[f32], max_spike_level: u32) -> Vec<f32> {
        assert_eq!(
            spikes.len(),
            self.d_in,
            "spikes length {} != d_in {}",
            spikes.len(),
            self.d_in
        );
        if max_spike_level <= 1 {
            let (pw, nw) = Self::pack_bipolar_spikes(spikes);
            self.forward_packed_bipolar(&pw, &nw)
        } else {
            let (pp, np) = Self::pack_bipolar_isn_spikes(spikes, max_spike_level);
            self.forward_packed_bipolar_isn(&pp, &np)
        }
    }

    /// Convenience helper: packs `spikes` according to `max_spike_level` and runs
    /// multiplication-free packed inference (pure binary fast path when `max_spike_level <= 1`,
    /// automatically handling bipolar negative spikes via dual bit-planes when present).
    pub fn forward_spikes(&self, spikes: &[f32], max_spike_level: u32) -> Vec<f32> {
        assert_eq!(
            spikes.len(),
            self.d_in,
            "spikes length {} != d_in {}",
            spikes.len(),
            self.d_in
        );
        if spikes.iter().any(|&s| s < 0.0) {
            return self.forward_spikes_bipolar(spikes, max_spike_level);
        }
        if max_spike_level <= 1 {
            let words = Self::pack_spikes(spikes);
            self.forward_packed(&words)
        } else {
            let planes = Self::pack_isn_spikes(spikes, max_spike_level);
            self.forward_packed_isn(&planes)
        }
    }
}

// ============================================================================
// Phase 3: Int8BitLinear (Per-Token AbsMax INT8 Activation + AbsMean Ternary)
// ============================================================================

/// Configuration for [`Int8BitLinear`].
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct Int8BitLinearConfig {
    /// Input feature dimension `d_in`.
    pub d_in: usize,
    /// Output feature dimension `d_out`.
    pub d_out: usize,
}

impl Int8BitLinearConfig {
    /// Creates a new [`Int8BitLinearConfig`].
    pub fn new(d_in: usize, d_out: usize) -> Self {
        Self { d_in, d_out }
    }

    /// Initializes an [`Int8BitLinear`] layer on `device` with `Normal(0, 1 / sqrt(d_in))`
    /// latent weights of shape `[d_in, d_out]`.
    pub fn init(&self, device: &Device) -> Int8BitLinear {
        Int8BitLinear::new(self.d_in, self.d_out, device)
    }
}

/// Phase 3 BitNet b1.58 linear layer for continuous-activation projections
/// (`r_proj`, `k_proj`, `v_proj` in TimeMix; `k_proj`, `r_proj` in ChannelMix).
///
/// Combines:
/// - **Per-token AbsMax INT8 activation quantization (QAT + STE)**:
///   - `alpha = max(max(|x|), 1e-5)` along the last dimension
///   - `x_q = clamp(round(x * 127.0 / alpha), -128.0, 127.0)`
///   - `x_deq = x_q * (alpha / 127.0)`
///   - `x_ste = x + detach(x_deq - x)`
/// - **AbsMean ternary weight quantization (QAT + STE)**:
///   - `gamma = max(mean(|W|), 1e-5)`
///   - `W_q = clamp(round(W / gamma), -1.0, 1.0)`
///   - `W_ste = W + detach(W_q * gamma - W)`
#[derive(Module, Debug)]
pub struct Int8BitLinear {
    /// FP32 latent weight matrix of shape `[d_in, d_out]`.
    pub weight: Param<Tensor<2>>,
    /// Input feature dimension.
    #[module(skip)]
    pub d_in: usize,
    /// Output feature dimension.
    #[module(skip)]
    pub d_out: usize,
}

impl Int8BitLinear {
    /// Initializes an [`Int8BitLinear`] layer with latent weights sampled from
    /// `Normal(0, 1 / sqrt(d_in))`.
    pub fn new(d_in: usize, d_out: usize, device: &Device) -> Self {
        let std = 1.0 / (d_in as f64).sqrt();
        Self::new_with_std(d_in, d_out, std, device)
    }

    /// Initializes an [`Int8BitLinear`] layer with explicit normal standard deviation `std`.
    pub fn new_with_std(d_in: usize, d_out: usize, std: f64, device: &Device) -> Self {
        assert!(d_in > 0, "Int8BitLinear d_in must be > 0");
        assert!(d_out > 0, "Int8BitLinear d_out must be > 0");
        let weight = Initializer::Normal { mean: 0.0, std }.init([d_in, d_out], device);
        Self {
            weight,
            d_in,
            d_out,
        }
    }

    /// Constructs an [`Int8BitLinear`] layer from an explicit latent weight tensor `[d_in, d_out]`.
    pub fn from_weight(weight: Tensor<2>) -> Self {
        let [d_in, d_out] = weight.dims();
        assert!(
            d_in > 0 && d_out > 0,
            "Int8BitLinear weight dims must be > 0"
        );
        Self {
            weight: Param::initialized(ParamId::new(), weight).set_require_grad(true),
            d_in,
            d_out,
        }
    }

    /// Returns the input dimension `d_in`.
    #[inline]
    pub fn d_in(&self) -> usize {
        self.d_in
    }

    /// Returns the output dimension `d_out`.
    #[inline]
    pub fn d_out(&self) -> usize {
        self.d_out
    }

    /// Computes detached ternary weights `W_q in {-1, 0, +1}` of shape `[d_in, d_out]`
    /// and AbsMean scale `gamma = max(mean(|W|), 1e-5)` of shape `[1]`.
    pub fn ternary_weights_and_gamma(&self) -> (Tensor<2>, Tensor<1>) {
        let w_det = self.weight.val().detach();
        let gamma = w_det.clone().abs().mean().clamp_min(BITLINEAR_GAMMA_EPS);
        let gamma_2d = gamma.clone().unsqueeze_dim::<2>(0);
        let w_q = (w_det / gamma_2d).round().clamp(-1.0, 1.0);
        (w_q, gamma)
    }

    /// Computes `(W_ste, zero_ratio)` using AbsMean ternary quantization and STE.
    pub fn quantized_weight_ste(&self) -> (Tensor<2>, f32) {
        let w = self.weight.val();
        let (w_q, gamma) = self.ternary_weights_and_gamma();
        let zero_ratio = weight_zero_ratio(&w_q);
        let w_quant = (w_q * gamma.unsqueeze_dim::<2>(0)).detach();
        let w_ste = w_quant + (w.clone() - w.detach());
        (w_ste, zero_ratio)
    }

    /// Computes unit-scale ternary STE weight `W_{q,ste} = W_q + (W - detach(W)) / gamma`,
    /// detached scale `gamma`, and detached `W_q`.
    fn unit_ternary_ste_and_gamma(&self) -> (Tensor<2>, Tensor<1>, Tensor<2>) {
        let w = self.weight.val();
        let (w_q, gamma) = self.ternary_weights_and_gamma();
        let gamma_det = gamma.detach();
        let w_q_ste =
            w_q.clone().detach() + (w.clone() - w.detach()) / gamma_det.clone().unsqueeze_dim::<2>(0);
        (w_q_ste, gamma_det, w_q)
    }

    /// Per-token AbsMax INT8 activation quantization with unit-scale STE on rank-3 `[B, T, d_in]`.
    ///
    /// Returns `(x_q_ste, act_scale)` where `act_scale = alpha / 127.0` (`[B, T, 1]`, detached).
    /// Computing `(x_q_ste @ w_q_ste) * (act_scale * gamma)` preserves exact STE gradients:
    /// - `dL / dx = dL/dy @ (W_q * gamma)^T`
    /// - `dL / dW = (x_q * act_scale)^T @ dL/dy`
    ///
    /// Performs the forward matmul on exact integers matching [`PackedInt8BitLinear`].
    fn quantize_act_3d_unit_ste(x: Tensor<3>) -> (Tensor<3>, Tensor<3>) {
        let x_det = x.clone().detach();
        let alpha = x_det.clone().abs().max_dim(2).clamp_min(INT8_ACT_EPS);
        let act_scale = alpha.clone() / INT8_ACT_QMAX;
        let x_q = ((x_det * INT8_ACT_QMAX) / alpha)
            .round()
            .clamp(-128.0, 127.0)
            .detach();
        let x_q_ste = x_q + (x.clone() - x.detach()) / act_scale.clone();
        (x_q_ste, act_scale)
    }

    /// Per-token AbsMax INT8 activation quantization with unit-scale STE on rank-2 `[B, d_in]`.
    fn quantize_act_2d_unit_ste(x: Tensor<2>) -> (Tensor<2>, Tensor<2>) {
        let x_det = x.clone().detach();
        let alpha = x_det.clone().abs().max_dim(1).clamp_min(INT8_ACT_EPS);
        let act_scale = alpha.clone() / INT8_ACT_QMAX;
        let x_q = ((x_det * INT8_ACT_QMAX) / alpha)
            .round()
            .clamp(-128.0, 127.0)
            .detach();
        let x_q_ste = x_q + (x.clone() - x.detach()) / act_scale.clone();
        (x_q_ste, act_scale)
    }

    /// Rank-3 sequence forward pass (`[B, T, d_in] -> ([B, T, d_out], w_zero_tensor)`),
    /// keeping the weight zero ratio on-device to avoid per-layer host synchronization.
    pub fn forward_3d_with_zero_tensor(&self, x: Tensor<3>) -> (Tensor<3>, Tensor<1>) {
        self.forward_3d_with_zero_tensor_precision(x, false)
    }

    /// Precision-aware rank-3 sequence forward pass (`[B, T, d_in] -> ([B, T, d_out], w_zero_tensor)`).
    ///
    /// When `use_bf16 == true`:
    /// - Per-token AbsMax activation scale `alpha`, INT8 rounding `x_q`, AbsMean `gamma`, and
    ///   ternary rounding `W_q` ALL execute in **FP32** (preventing scale boundary collapse).
    /// - Exact integer operands (`x_q_ste in [-128, 127]` and `W_{q,ste} in {-1, 0, +1}`, both
    ///   losslessly representable in BF16) are cast to `DType::BF16` for TensorCore matmul, and
    ///   scaled by `combined_scale = (act_scale * gamma)` computed in FP32.
    pub fn forward_3d_with_zero_tensor_precision(
        &self,
        x: Tensor<3>,
        use_bf16: bool,
    ) -> (Tensor<3>, Tensor<1>) {
        let x_f32 = x.cast(FloatDType::F32);
        let (x_q_ste, act_scale) = Self::quantize_act_3d_unit_ste(x_f32);
        let (w_q_ste, gamma, w_q) = self.unit_ternary_ste_and_gamma();
        let zero_tensor = weight_zero_ratio_tensor(&w_q).cast(FloatDType::F32);
        let combined_scale = act_scale * gamma.unsqueeze_dim::<2>(0).unsqueeze_dim::<3>(0);
        let out = if use_bf16 {
            let x_bf16 = x_q_ste.cast(FloatDType::BF16);
            let w_bf16 = w_q_ste.cast(FloatDType::BF16).unsqueeze_dim::<3>(0);
            x_bf16.matmul(w_bf16) * combined_scale.cast(FloatDType::BF16)
        } else {
            x_q_ste.matmul(w_q_ste.unsqueeze_dim::<3>(0)) * combined_scale
        };
        (out, zero_tensor)
    }

    /// Fast training rank-3 sequence forward (`[B, T, d_in] -> ([B, T, d_out], w_zero_tensor)`)
    /// using [`StepWeightCache`] (0 per-microstep weight quantizations), detached per-token INT8
    /// quantization + `int8_ternary_gemm_3d`, and a single 1-node custom STE backward pass.
    pub fn forward_3d_fast(
        &self,
        x: Tensor<3>,
        cache: &StepWeightCache,
        use_bf16: bool,
    ) -> (Tensor<3>, Tensor<1>) {
        let entry = cache.resolve_or_quantize(self.weight.id, &self.weight.val());
        cached_int8_bitlinear_forward_3d(x, self.weight.val(), entry.as_ref(), use_bf16)
    }

    /// Fast training rank-3 sequence forward (`[B, T, d_in] -> ([B, T, d_out], w_zero_tensor)`)
    /// consuming `(x_q_ste, act_scale_f32)` directly from
    /// [`snn_kernels::train_fast::fused_ln_tokenshift_ste`] with zero re-quantization.
    pub fn forward_3d_fast_prequantized(
        &self,
        x_q_ste: Tensor<3>,
        act_scale_f32: Tensor<3>,
        cache: &StepWeightCache,
        use_bf16: bool,
    ) -> (Tensor<3>, Tensor<1>) {
        let entry = cache.resolve_or_quantize(self.weight.id, &self.weight.val());
        cached_int8_bitlinear_forward_3d_prequantized(
            x_q_ste,
            act_scale_f32,
            self.weight.val(),
            entry.as_ref(),
            use_bf16,
        )
    }

    /// Rank-3 sequence forward pass for training (`[B, T, d_in] -> ([B, T, d_out], w_zero)`).
    pub fn forward_3d(&self, x: Tensor<3>) -> (Tensor<3>, f32) {
        let (x_q_ste, act_scale) = Self::quantize_act_3d_unit_ste(x);
        let (w_q_ste, gamma, w_q) = self.unit_ternary_ste_and_gamma();
        let zero_ratio = weight_zero_ratio(&w_q);
        let combined_scale = act_scale * gamma.unsqueeze_dim::<2>(0).unsqueeze_dim::<3>(0);
        let out = x_q_ste.matmul(w_q_ste.unsqueeze_dim::<3>(0)) * combined_scale;
        (out, zero_ratio)
    }

    /// Rank-2 forward pass for single-step inference and parity verification
    /// (`[B, d_in] -> [B, d_out]`).
    pub fn forward_2d(&self, x: Tensor<2>) -> Tensor<2> {
        self.forward_2d_precision(x, false)
    }

    /// Precision-aware rank-2 forward pass (`[B, d_in] -> [B, d_out]`), keeping AbsMax `alpha`,
    /// AbsMean `gamma`, and master `weight` in FP32 while executing the matmul in BF16 when
    /// `use_bf16 == true`.
    pub fn forward_2d_precision(&self, x: Tensor<2>, use_bf16: bool) -> Tensor<2> {
        let x_f32 = x.cast(FloatDType::F32);
        let (x_q_ste, act_scale) = Self::quantize_act_2d_unit_ste(x_f32);
        let (w_q_ste, gamma, _w_q) = self.unit_ternary_ste_and_gamma();
        let combined_scale = act_scale * gamma.unsqueeze_dim::<2>(0);
        if use_bf16 {
            let x_bf16 = x_q_ste.cast(FloatDType::BF16);
            let w_bf16 = w_q_ste.cast(FloatDType::BF16);
            x_bf16.matmul(w_bf16) * combined_scale.cast(FloatDType::BF16)
        } else {
            x_q_ste.matmul(w_q_ste) * combined_scale
        }
    }
}

/// Bit-packed 2-bit ternary linear layer for INT8-quantized continuous activations.
///
/// Stores weights in the exact same 2-bit bit-planes (`pos_masks`, `neg_masks`, `gamma`,
/// `d_in`, `d_out`, `words_per_col` = 2 bit/weight = 1/16 FP32) as [`PackedBitLinear`],
/// and computes dot products using ONLY integer additions/subtractions driven by bit-iteration
/// (`trailing_zeros()`), with ZERO floating-point multiplications inside the inner loop.
#[derive(Clone, Debug, PartialEq)]
pub struct PackedInt8BitLinear {
    d_in: usize,
    d_out: usize,
    words_per_col: usize,
    gamma: f32,
    pos_masks: Vec<u32>,
    neg_masks: Vec<u32>,
}

impl PackedInt8BitLinear {
    /// Converts a trained [`Int8BitLinear`] layer into its 2-bit-plane packed representation.
    pub fn from_int8_bit_linear(layer: &Int8BitLinear) -> Self {
        let (w_q, gamma_t) = layer.ternary_weights_and_gamma();
        let [d_in, d_out] = w_q.dims();
        let gamma = gamma_t.into_scalar::<f32>();
        let w_q_vec = w_q
            .into_data()
            .try_to_vec::<f32>()
            .expect("Int8BitLinear ternary weights must convert to Vec<f32>");
        Self::from_ternary_slice(d_in, d_out, &w_q_vec, gamma)
    }

    /// Packs a row-major `[d_in, d_out]` ternary weight slice (`{-1, 0, +1}`) and scale `gamma`.
    pub fn from_ternary_slice(
        d_in: usize,
        d_out: usize,
        w_q_row_major: &[f32],
        gamma: f32,
    ) -> Self {
        let packed = PackedBitLinear::from_ternary_slice(d_in, d_out, w_q_row_major, gamma);
        Self {
            d_in: packed.d_in,
            d_out: packed.d_out,
            words_per_col: packed.words_per_col,
            gamma: packed.gamma,
            pos_masks: packed.pos_masks,
            neg_masks: packed.neg_masks,
        }
    }

    /// Reconstructs a [`PackedInt8BitLinear`] directly from validated raw 2-bit bit-planes.
    pub fn from_raw_parts(
        d_in: usize,
        d_out: usize,
        gamma: f32,
        pos_masks: Vec<u32>,
        neg_masks: Vec<u32>,
    ) -> Self {
        let words_per_col = d_in.div_ceil(32);
        let expected_words = d_out * words_per_col;
        assert_eq!(
            pos_masks.len(),
            expected_words,
            "pos_masks len {} != d_out * words_per_col ({expected_words})",
            pos_masks.len()
        );
        assert_eq!(
            neg_masks.len(),
            expected_words,
            "neg_masks len {} != d_out * words_per_col ({expected_words})",
            neg_masks.len()
        );
        Self {
            d_in,
            d_out,
            words_per_col,
            gamma,
            pos_masks,
            neg_masks,
        }
    }

    /// Returns input dimension `d_in`.
    #[inline]
    pub fn d_in(&self) -> usize {
        self.d_in
    }

    /// Returns output dimension `d_out`.
    #[inline]
    pub fn d_out(&self) -> usize {
        self.d_out
    }

    /// Returns number of `u32` words per output column (`d_in.div_ceil(32)`).
    #[inline]
    pub fn words_per_col(&self) -> usize {
        self.words_per_col
    }

    /// Returns the AbsMean scale factor `gamma`.
    #[inline]
    pub fn gamma(&self) -> f32 {
        self.gamma
    }

    /// Returns the `+1` bit-plane (`d_out * words_per_col`, column-major by output channel).
    #[inline]
    pub fn pos_masks(&self) -> &[u32] {
        &self.pos_masks
    }

    /// Returns the `-1` bit-plane (`d_out * words_per_col`, column-major by output channel).
    #[inline]
    pub fn neg_masks(&self) -> &[u32] {
        &self.neg_masks
    }

    /// Returns the packed bit-plane storage size in bytes (`(pos_masks + neg_masks) * 4`).
    #[inline]
    pub fn packed_bytes(&self) -> usize {
        (self.pos_masks.len() + self.neg_masks.len()) * std::mem::size_of::<u32>()
    }

    /// Computes the exact weight zero ratio `mean(W_q == 0)` from the packed bit-planes.
    pub fn weight_zero_ratio(&self) -> f32 {
        let total = self.d_in * self.d_out;
        if total == 0 {
            return 0.0;
        }
        let non_zero: u64 = self
            .pos_masks
            .iter()
            .zip(self.neg_masks.iter())
            .map(|(&p, &n)| (p | n).count_ones() as u64)
            .sum();
        1.0 - (non_zero as f32) / (total as f32)
    }

    /// Quantizes continuous token activations `x` (`len == d_in`) via per-token AbsMax INT8
    /// (`x_q in [-128, 127]`, scale `alpha / 127.0`) and computes the output projection using
    /// ONLY integer additions/subtractions driven by bitmask iteration (`trailing_zeros()`),
    /// multiplying once per output channel by `gamma * (alpha / 127.0)`.
    pub fn forward_packed_int8(&self, x: &[f32]) -> Vec<f32> {
        assert_eq!(
            x.len(),
            self.d_in,
            "input length {} != d_in {}",
            x.len(),
            self.d_in
        );

        let alpha = x
            .iter()
            .fold(0.0f32, |m, &v| m.max(v.abs()))
            .max(INT8_ACT_EPS);
        let x_q: Vec<i8> = x
            .iter()
            .map(|&v| {
                ((v * INT8_ACT_QMAX) / alpha)
                    .round_ties_even()
                    .clamp(-128.0, 127.0) as i8
            })
            .collect();

        let scale = (alpha / INT8_ACT_QMAX) * self.gamma;
        let wpc = self.words_per_col;
        let mut out = vec![0.0f32; self.d_out];

        for (j, out_j) in out.iter_mut().enumerate() {
            let base = j * wpc;
            let pos_col = &self.pos_masks[base..base + wpc];
            let neg_col = &self.neg_masks[base..base + wpc];
            let mut acc: i32 = 0;

            for w in 0..wpc {
                let row_base = w * 32;
                let mut pos = pos_col[w];
                while pos != 0 {
                    let bit = pos.trailing_zeros() as usize;
                    acc += x_q[row_base + bit] as i32;
                    pos &= pos - 1;
                }
                let mut neg = neg_col[w];
                while neg != 0 {
                    let bit = neg.trailing_zeros() as usize;
                    acc -= x_q[row_base + bit] as i32;
                    neg &= neg - 1;
                }
            }

            *out_j = (acc as f32) * scale;
        }

        out
    }
}
