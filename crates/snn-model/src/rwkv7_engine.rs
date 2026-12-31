//! Pure-Rust FP32 reference RWKV-7 (Generalized Delta Rule + ReLU^2 FFN) and
//! `SNNP0003` CPU inference engine.
//!
//! Shared by both the PTQ calibration pipeline (`rwkv7_ptq`) and the `infer-rwkv7`
//! CLI runtime so FP32 reference math and packed ternary+spiking inference stay
//! 100% consistent.
//!
//! ### Block-wise Hadamard Convention (`meta.hadamard_block_size > 0`)
//! When `hadamard_block_size > 0` (power of two dividing `d_model`):
//! - If `meta.att_quant == LayerQuantKind::Ternary2Bit`, `fwht_in_place` is applied to
//!   `xr`, `xk`, `xv` before `att_{r,k,v}` and to `att_o_in` before `att_o` (matching
//!   row-wise FWHT on the corresponding weight matrices prior to ternary quantization).
//! - If `meta.ffn_quant == LayerQuantKind::Ternary2Bit`, `fwht_in_place` is applied to
//!   `ffn_xk` before `ffn_key` (never to `ffn_value`'s sparse spikes, preserving 100%
//!   of event-driven spike sparsity!).
//! - `LayerQuantKind::Int8` projections do NOT apply runtime FWHT.
//!
//! ### FFN Output Rescale Convention (`meta.out_scale`)
//! `rwkv7_ffn_packed_step` multiplies `ffn_value.matvec(&spikes)` by `layer.meta.out_scale`
//! (`c*` calibrated by PTQ). Therefore `out_scale` should NOT be double-folded into
//! `ffn_value.gamma`.

use std::path::Path;

use serde::{Deserialize, Serialize};
use snn_core::effective_synapse_rate;

use crate::rwkv7_format::{
    LayerQuantKind, LayerQuantMeta, Rwkv7Config, Rwkv7EmbHead, Rwkv7LayerFp32, Rwkv7LayerNorm,
    Rwkv7Linear, Rwkv7Lora, Rwkv7PackedLayer, Rwkv7PackedModel, Rwkv7QuantScope, Rwkv7SpikeMode,
    SnnpV3Header, SymInt8Matrix, Ternary2BitColMatrix, Ternary2BitRowMatrix,
};

/// RWKV-7 `ln_x` GroupNorm epsilon (`64e-5`).
pub const RWKV7_LN_X_EPS: f32 = 64e-5_f32;

/// RWKV-7 dynamic decay multiplier (`-exp(-0.5) = -0.60653066`).
pub const RWKV7_DECAY_MULT: f32 = -0.60653066_f32;

#[inline]
fn sigmoid_f32(x: f32) -> f32 {
    1.0_f32 / (1.0_f32 + (-x).exp())
}

/// Dense row-major FP32 matrix-vector product `out = W @ x` (`W: [rows, cols]`).
#[inline]
fn dense_matvec_f32(w: &[f32], rows: usize, cols: usize, x: &[f32], out: &mut [f32]) {
    debug_assert_eq!(w.len(), rows * cols);
    debug_assert_eq!(x.len(), cols);
    debug_assert_eq!(out.len(), rows);
    for (r, out_r) in out.iter_mut().enumerate() {
        let row = &w[r * cols..(r + 1) * cols];
        *out_r = crate::rwkv7_format::dot_f32_simd(row, x);
    }
}

// ============================================================================
// Fast Walsh-Hadamard Transform & Spike Activation
// ============================================================================

/// Orthonormal (`1 / sqrt(block_size)`) in-place Fast Walsh-Hadamard Transform
/// applied independently to every contiguous block of length `block_size`.
///
/// No-op when `block_size == 0`. Panics if `block_size` is not a power of two
/// or does not divide `x.len()`.
pub fn fwht_in_place(x: &mut [f32], block_size: usize) {
    if block_size == 0 {
        return;
    }
    assert!(
        block_size.is_power_of_two(),
        "fwht_in_place: block_size ({block_size}) must be 0 or a power of two"
    );
    assert!(
        x.len().is_multiple_of(block_size),
        "fwht_in_place: slice len ({}) must be a multiple of block_size ({block_size})",
        x.len()
    );
    let inv_sqrt = 1.0_f32 / (block_size as f32).sqrt();
    for chunk in x.chunks_exact_mut(block_size) {
        let mut h = 1usize;
        while h < block_size {
            let step = h * 2;
            let mut i = 0usize;
            while i < block_size {
                for j in i..(i + h) {
                    let u = chunk[j];
                    let v = chunk[j + h];
                    chunk[j] = u + v;
                    chunk[j + h] = u - v;
                }
                i += step;
            }
            h = step;
        }
        for v in chunk.iter_mut() {
            *v *= inv_sqrt;
        }
    }
}

/// Discretizes FFN hidden activations `h` (`ReLU(k)^2`) according to `mode` and threshold `v_th`,
/// writing the result into `out` and returning the number of strictly non-zero elements.
pub fn rwkv7_apply_spike_activation(
    h: &[f32],
    mode: Rwkv7SpikeMode,
    v_th: f32,
    out: &mut [f32],
) -> usize {
    assert_eq!(
        h.len(),
        out.len(),
        "rwkv7_apply_spike_activation: h.len ({}) != out.len ({})",
        h.len(),
        out.len()
    );
    let mut nnz = 0usize;
    match mode {
        Rwkv7SpikeMode::Isn2 => {
            let th = v_th.max(1e-8_f32);
            let inv_th = 1.0_f32 / th;
            for (&hi, oi) in h.iter().zip(out.iter_mut()) {
                let s = if hi <= 0.0_f32 {
                    0.0_f32
                } else {
                    (hi * inv_th).floor().clamp(0.0_f32, 2.0_f32)
                };
                *oi = s;
                if s != 0.0_f32 {
                    nnz += 1;
                }
            }
        }
        Rwkv7SpikeMode::Bipolar => {
            let th = v_th.max(1e-8_f32);
            for (&hi, oi) in h.iter().zip(out.iter_mut()) {
                let s = if hi >= th {
                    1.0_f32
                } else if hi <= -th {
                    -1.0_f32
                } else {
                    0.0_f32
                };
                *oi = s;
                if s != 0.0_f32 {
                    nnz += 1;
                }
            }
        }
        Rwkv7SpikeMode::Relu2 => {
            for (&hi, oi) in h.iter().zip(out.iter_mut()) {
                *oi = hi;
                if hi != 0.0_f32 {
                    nnz += 1;
                }
            }
        }
    }
    nnz
}

// ============================================================================
// O(1) Recurrent State
// ============================================================================

/// Per-layer `O(1)` recurrent state for RWKV-7 inference.
#[derive(Clone, Debug, PartialEq)]
pub struct Rwkv7LayerState {
    /// Previous TimeMix normalized input (`[d_model]`).
    pub prev_x_att: Vec<f32>,
    /// Previous ChannelMix normalized input (`[d_model]`).
    pub prev_x_ffn: Vec<f32>,
    /// Generalized Delta Rule state matrices `[n_heads, head_size, head_size]`.
    pub wkv_state: Vec<f32>,
}

impl Rwkv7LayerState {
    /// Allocates a zero-initialized layer state.
    pub fn new(d_model: usize, n_heads: usize, head_size: usize) -> Self {
        Self {
            prev_x_att: vec![0.0_f32; d_model],
            prev_x_ffn: vec![0.0_f32; d_model],
            wkv_state: vec![0.0_f32; n_heads * head_size * head_size],
        }
    }

    /// Resets all recurrent buffers to zero in place.
    pub fn reset(&mut self) {
        self.prev_x_att.fill(0.0_f32);
        self.prev_x_ffn.fill(0.0_f32);
        self.wkv_state.fill(0.0_f32);
    }

    /// Exact number of `f32` elements held by this layer state.
    #[inline]
    pub fn num_elems(&self) -> usize {
        self.prev_x_att.len() + self.prev_x_ffn.len() + self.wkv_state.len()
    }
}

/// Full-model `O(1)` recurrent state across all RWKV-7 layers.
#[derive(Clone, Debug, PartialEq)]
pub struct Rwkv7State {
    pub layers: Vec<Rwkv7LayerState>,
    pub n_heads: usize,
    pub head_size: usize,
    pub d_model: usize,
}

impl Rwkv7State {
    /// Allocates a zero-initialized [`Rwkv7State`].
    pub fn new(n_layers: usize, d_model: usize, n_heads: usize, head_size: usize) -> Self {
        let layers = (0..n_layers)
            .map(|_| Rwkv7LayerState::new(d_model, n_heads, head_size))
            .collect();
        Self {
            layers,
            n_heads,
            head_size,
            d_model,
        }
    }

    /// Allocates a zero-initialized state from an [`Rwkv7Config`].
    pub fn from_config(cfg: &Rwkv7Config) -> Self {
        Self::new(cfg.n_layers, cfg.d_model, cfg.n_heads, cfg.head_size)
    }

    /// Resets every layer state to zero in place.
    pub fn reset(&mut self) {
        for layer in &mut self.layers {
            layer.reset();
        }
    }

    /// Returns a deep, independent clone of this state (e.g., for branching / prefix caching).
    pub fn clone_state(&self) -> Self {
        self.clone()
    }

    /// Exact `O(1)` FP32 memory footprint of all recurrent state tensors in bytes.
    pub fn state_bytes(&self) -> usize {
        self.layers.iter().map(|l| l.num_elems() * 4).sum()
    }

    /// Equivalent `O(1)` FP16/BF16 memory footprint of all recurrent state tensors in bytes.
    pub fn state_bytes_fp16(&self) -> usize {
        self.layers.iter().map(|l| l.num_elems() * 2).sum()
    }
}

// ============================================================================
// Core RWKV-7 Generalized Delta Rule State Kernel (Shared by FP32 & Packed)
// ============================================================================

/// Executes the per-head RWKV-7 Generalized Delta Rule update, `ln_x` GroupNorm,
/// bonus term, and output gate `g`, returning the `[d_model]` input to `att_o`.
#[allow(clippy::too_many_arguments)]
fn rwkv7_delta_rule_core(
    cfg: &Rwkv7Config,
    r: &[f32],
    k: &[f32],
    v: &[f32],
    w: &[f32],
    a: &[f32],
    g: &[f32],
    k_k: &[f32],
    k_a: &[f32],
    r_k: &[f32],
    ln_x: &Rwkv7LayerNorm,
    wkv_state: &mut [f32],
    out_gated: &mut [f32],
) {
    let d = cfg.d_model;
    let n_heads = cfg.n_heads;
    let dh = cfg.head_size;
    debug_assert_eq!(d, n_heads * dh);
    debug_assert_eq!(wkv_state.len(), n_heads * dh * dh);
    debug_assert_eq!(out_gated.len(), d);

    let mut y = vec![0.0_f32; d];
    let mut k_eff = vec![0.0_f32; d];
    let mut kk_h = vec![0.0_f32; dh];
    let mut ab_h = vec![0.0_f32; dh];

    for h in 0..n_heads {
        let base = h * dh;
        let state_base = h * dh * dh;
        let s_h = &mut wkv_state[state_base..state_base + dh * dh];

        // 1. kk = l2_norm_per_head(k * k_k) and k_eff = k * (1 + (a - 1) * k_a)
        let mut norm_sq = 0.0_f32;
        for (j, kk_j) in kk_h.iter_mut().enumerate() {
            let idx = base + j;
            let raw_kk = k[idx] * k_k[idx];
            *kk_j = raw_kk;
            norm_sq += raw_kk * raw_kk;
            k_eff[idx] = k[idx] * (1.0_f32 + (a[idx] - 1.0_f32) * k_a[idx]);
        }
        let inv_norm = 1.0_f32 / norm_sq.sqrt().max(1e-12_f32);
        for j in 0..dh {
            kk_h[j] *= inv_norm;
            ab_h[j] = a[base + j] * kk_h[j];
        }

        // 2. Generalized Delta Rule state update + readout:
        //    S_h <- S_h * diag(w_h) - (S_h @ kk_h) * (a_h * kk_h)^T + v_h * k_eff_h^T
        //    y_h = S_h @ r_h
        let r_h = &r[base..base + dh];
        let v_h = &v[base..base + dh];
        let w_h = &w[base..base + dh];
        let keff_h = &k_eff[base..base + dh];
        let y_h = &mut y[base..base + dh];

        for row in 0..dh {
            let s_row = &mut s_h[row * dh..(row + 1) * dh];
            let mut skk = 0.0_f32;
            for col in 0..dh {
                skk += s_row[col] * kk_h[col];
            }
            let vr = v_h[row];
            let mut y_acc = 0.0_f32;
            for col in 0..dh {
                let updated = s_row[col] * w_h[col] - skk * ab_h[col] + vr * keff_h[col];
                s_row[col] = updated;
                y_acc += updated * r_h[col];
            }
            y_h[row] = y_acc;
        }
    }

    // 3. GroupNorm ln_x(y) with n_groups = n_heads, eps = 64e-5
    ln_x.group_norm_into(&y, n_heads, RWKV7_LN_X_EPS, out_gated);

    // 4. Bonus term: ((r * k_eff * r_k).sum_per_head()) * v, then multiply by gate g
    for h in 0..n_heads {
        let base = h * dh;
        let mut bonus = 0.0_f32;
        for j in 0..dh {
            let idx = base + j;
            bonus += r[idx] * k_eff[idx] * r_k[idx];
        }
        for j in 0..dh {
            let idx = base + j;
            out_gated[idx] = (out_gated[idx] + bonus * v[idx]) * g[idx];
        }
    }
}

/// Computes TimeMix token-shift inputs `(xr, xw, xk, xv, xa, xg)` and updates `prev_x_att`.
#[allow(clippy::too_many_arguments, clippy::type_complexity)]
fn token_shift_att(
    x_ln1: &[f32],
    prev_x_att: &mut [f32],
    x_r: &[f32],
    x_w: &[f32],
    x_k: &[f32],
    x_v: &[f32],
    x_a: &[f32],
    x_g: &[f32],
) -> (Vec<f32>, Vec<f32>, Vec<f32>, Vec<f32>, Vec<f32>, Vec<f32>) {
    let d = x_ln1.len();
    let mut xr = vec![0.0_f32; d];
    let mut xw = vec![0.0_f32; d];
    let mut xk = vec![0.0_f32; d];
    let mut xv = vec![0.0_f32; d];
    let mut xa = vec![0.0_f32; d];
    let mut xg = vec![0.0_f32; d];
    for i in 0..d {
        let xi = x_ln1[i];
        let xx = prev_x_att[i] - xi;
        xr[i] = xi + xx * x_r[i];
        xw[i] = xi + xx * x_w[i];
        xk[i] = xi + xx * x_k[i];
        xv[i] = xi + xx * x_v[i];
        xa[i] = xi + xx * x_a[i];
        xg[i] = xi + xx * x_g[i];
        prev_x_att[i] = xi;
    }
    (xr, xw, xk, xv, xa, xg)
}

/// Computes LoRA dynamic decay `w`, in-context learning rate `a`, value residual `v` update,
/// and output gate `g`.
#[allow(clippy::too_many_arguments)]
fn compute_rwkv7_loras(
    d: usize,
    xw: &[f32],
    xa: &[f32],
    xv: &[f32],
    xg: &[f32],
    w_lora: &Rwkv7Lora,
    a_lora: &Rwkv7Lora,
    v_lora: Option<&Rwkv7Lora>,
    g_lora: &Rwkv7Lora,
    v: &mut [f32],
    v_first: &mut Option<Vec<f32>>,
) -> (Vec<f32>, Vec<f32>, Vec<f32>) {
    let mut w = vec![0.0_f32; d];
    w_lora.forward_tanh_add_base(xw, &mut w);
    for wi in &mut w {
        *wi = (RWKV7_DECAY_MULT * sigmoid_f32(*wi)).exp();
    }

    let mut a = vec![0.0_f32; d];
    a_lora.forward_linear_add_base(xa, &mut a);
    for ai in &mut a {
        *ai = sigmoid_f32(*ai);
    }

    if let Some(vf) = v_first.as_ref() {
        if let Some(vl) = v_lora {
            let mut nu_raw = vec![0.0_f32; d];
            vl.forward_linear_add_base(xv, &mut nu_raw);
            for i in 0..d {
                let nu = sigmoid_f32(nu_raw[i]);
                v[i] += (vf[i] - v[i]) * nu;
            }
        }
    } else {
        *v_first = Some(v.to_vec());
    }

    let mut g = vec![0.0_f32; d];
    g_lora.forward_sigmoid_gate(xg, &mut g);

    (w, a, g)
}

// ============================================================================
// Pure-Rust FP32 Reference Layer & Sequence Helpers
// ============================================================================

/// Single-step FP32 reference TimeMix (`x_ln1 -> att_out`, without residual add).
pub fn rwkv7_att_layer_fp32_step(
    layer: &Rwkv7LayerFp32,
    cfg: &Rwkv7Config,
    x_ln1: &[f32],
    state: &mut Rwkv7LayerState,
    v_first: &mut Option<Vec<f32>>,
) -> Vec<f32> {
    let d = cfg.d_model;
    let (xr, xw, xk, xv, xa, xg) = token_shift_att(
        x_ln1,
        &mut state.prev_x_att,
        &layer.x_r,
        &layer.x_w,
        &layer.x_k,
        &layer.x_v,
        &layer.x_a,
        &layer.x_g,
    );

    let mut r = vec![0.0_f32; d];
    let mut k = vec![0.0_f32; d];
    let mut v = vec![0.0_f32; d];
    dense_matvec_f32(&layer.att_r, d, d, &xr, &mut r);
    dense_matvec_f32(&layer.att_k, d, d, &xk, &mut k);
    dense_matvec_f32(&layer.att_v, d, d, &xv, &mut v);

    let (w, a, g) = compute_rwkv7_loras(
        d,
        &xw,
        &xa,
        &xv,
        &xg,
        &layer.w_lora,
        &layer.a_lora,
        layer.v_lora.as_ref(),
        &layer.g_lora,
        &mut v,
        v_first,
    );

    let mut att_o_in = vec![0.0_f32; d];
    rwkv7_delta_rule_core(
        cfg,
        &r,
        &k,
        &v,
        &w,
        &a,
        &g,
        &layer.k_k,
        &layer.k_a,
        &layer.r_k,
        &layer.ln_x,
        &mut state.wkv_state,
        &mut att_o_in,
    );

    let mut att_out = vec![0.0_f32; d];
    dense_matvec_f32(&layer.att_o, d, d, &att_o_in, &mut att_out);
    att_out
}

/// Single-step FP32 reference ChannelMix FFN (`x_ln2 -> ffn_out`, without residual add).
pub fn rwkv7_ffn_layer_fp32_step(
    layer: &Rwkv7LayerFp32,
    cfg: &Rwkv7Config,
    x_ln2: &[f32],
    state: &mut Rwkv7LayerState,
) -> Vec<f32> {
    let d = cfg.d_model;
    let d_ffn = cfg.d_ffn;
    let mut ffn_xk = vec![0.0_f32; d];
    for i in 0..d {
        let xi = x_ln2[i];
        ffn_xk[i] = xi + (state.prev_x_ffn[i] - xi) * layer.ffn_x_k[i];
        state.prev_x_ffn[i] = xi;
    }

    let mut k = vec![0.0_f32; d_ffn];
    dense_matvec_f32(&layer.ffn_key, d_ffn, d, &ffn_xk, &mut k);
    for kj in &mut k {
        let r = kj.max(0.0_f32);
        *kj = r * r;
    }

    let mut ffn_out = vec![0.0_f32; d];
    dense_matvec_f32(&layer.ffn_value, d, d_ffn, &k, &mut ffn_out);
    ffn_out
}

/// Sequence FP32 reference TimeMix over `[T, d_model]` normalized inputs `xs_ln1`.
///
/// `v_first_seq` must have length `T`; layer 0 fills `None` entries with `Some(v_0[t])`,
/// while deeper layers read them.
pub fn rwkv7_att_layer_fp32_seq(
    layer: &Rwkv7LayerFp32,
    cfg: &Rwkv7Config,
    xs_ln1: &[f32],
    v_first_seq: &mut [Option<Vec<f32>>],
) -> Vec<f32> {
    let d = cfg.d_model;
    assert!(xs_ln1.len().is_multiple_of(d));
    let t_len = xs_ln1.len() / d;
    assert_eq!(v_first_seq.len(), t_len);

    let mut state = Rwkv7LayerState::new(d, cfg.n_heads, cfg.head_size);
    let mut out = vec![0.0_f32; xs_ln1.len()];
    for t in 0..t_len {
        let x_t = &xs_ln1[t * d..(t + 1) * d];
        let y_t = rwkv7_att_layer_fp32_step(layer, cfg, x_t, &mut state, &mut v_first_seq[t]);
        out[t * d..(t + 1) * d].copy_from_slice(&y_t);
    }
    out
}

/// Sequence FP32 reference ChannelMix FFN over `[T, d_model]` normalized inputs `xs_ln2`.
pub fn rwkv7_ffn_layer_fp32_seq(
    layer: &Rwkv7LayerFp32,
    cfg: &Rwkv7Config,
    xs_ln2: &[f32],
) -> Vec<f32> {
    let d = cfg.d_model;
    assert!(xs_ln2.len().is_multiple_of(d));
    let t_len = xs_ln2.len() / d;

    let mut state = Rwkv7LayerState::new(d, cfg.n_heads, cfg.head_size);
    let mut out = vec![0.0_f32; xs_ln2.len()];
    for t in 0..t_len {
        let x_t = &xs_ln2[t * d..(t + 1) * d];
        let y_t = rwkv7_ffn_layer_fp32_step(layer, cfg, x_t, &mut state);
        out[t * d..(t + 1) * d].copy_from_slice(&y_t);
    }
    out
}

/// Full FP32 reference block sequence pass over `[T, d_model]` hidden states `xs`.
///
/// Applies optional `ln0` (layer 0), then `x = x + att(ln1(x))` and `x = x + ffn(ln2(x))`.
pub fn rwkv7_block_fp32_seq(
    layer: &Rwkv7LayerFp32,
    cfg: &Rwkv7Config,
    xs: &[f32],
    v_first_seq: &mut [Option<Vec<f32>>],
) -> Vec<f32> {
    let d = cfg.d_model;
    assert!(xs.len().is_multiple_of(d));
    let t_len = xs.len() / d;
    assert_eq!(v_first_seq.len(), t_len);

    let mut state = Rwkv7LayerState::new(d, cfg.n_heads, cfg.head_size);
    let mut out = vec![0.0_f32; xs.len()];
    let mut x_cur = vec![0.0_f32; d];
    let mut x_norm = vec![0.0_f32; d];

    for t in 0..t_len {
        let src = &xs[t * d..(t + 1) * d];
        if let Some(ln0) = &layer.ln0 {
            ln0.forward_into(src, &mut x_cur);
        } else {
            x_cur.copy_from_slice(src);
        }

        layer.ln1.forward_into(&x_cur, &mut x_norm);
        let att_out =
            rwkv7_att_layer_fp32_step(layer, cfg, &x_norm, &mut state, &mut v_first_seq[t]);
        for i in 0..d {
            x_cur[i] += att_out[i];
        }

        layer.ln2.forward_into(&x_cur, &mut x_norm);
        let ffn_out = rwkv7_ffn_layer_fp32_step(layer, cfg, &x_norm, &mut state);
        for i in 0..d {
            x_cur[i] += ffn_out[i];
        }

        out[t * d..(t + 1) * d].copy_from_slice(&x_cur);
    }

    out
}

// ============================================================================
// Packed Layer Step & Sequence Helpers
// ============================================================================

/// Single-step packed TimeMix (`x_ln1 -> att_out`, without residual add).
pub fn rwkv7_att_packed_step(
    layer: &Rwkv7PackedLayer,
    cfg: &Rwkv7Config,
    x_ln1: &[f32],
    state: &mut Rwkv7LayerState,
    v_first: &mut Option<Vec<f32>>,
) -> Vec<f32> {
    rwkv7_att_packed_step_threads(layer, cfg, x_ln1, state, v_first, 1)
}

fn rwkv7_att_packed_pre_o_step_threads(
    layer: &Rwkv7PackedLayer,
    cfg: &Rwkv7Config,
    x_ln1: &[f32],
    state: &mut Rwkv7LayerState,
    v_first: &mut Option<Vec<f32>>,
    threads: usize,
) -> Vec<f32> {
    let d = cfg.d_model;
    let (mut xr, xw, mut xk, mut xv, xa, xg) = token_shift_att(
        x_ln1,
        &mut state.prev_x_att,
        &layer.x_r,
        &layer.x_w,
        &layer.x_k,
        &layer.x_v,
        &layer.x_a,
        &layer.x_g,
    );

    let use_att_fwht = layer.meta.att_quant == LayerQuantKind::Ternary2Bit
        && layer.meta.hadamard_block_size > 0
        && d.is_multiple_of(layer.meta.hadamard_block_size);
    if use_att_fwht {
        let bs = layer.meta.hadamard_block_size;
        fwht_in_place(&mut xr, bs);
        fwht_in_place(&mut xk, bs);
        fwht_in_place(&mut xv, bs);
    }

    let mut r = vec![0.0_f32; d];
    let mut k = vec![0.0_f32; d];
    let mut v = vec![0.0_f32; d];
    layer.att_r.matvec_parallel(&xr, &mut r, threads);
    layer.att_k.matvec_parallel(&xk, &mut k, threads);
    layer.att_v.matvec_parallel(&xv, &mut v, threads);

    let (w, a, g) = compute_rwkv7_loras(
        d,
        &xw,
        &xa,
        &xv,
        &xg,
        &layer.w_lora,
        &layer.a_lora,
        layer.v_lora.as_ref(),
        &layer.g_lora,
        &mut v,
        v_first,
    );

    let mut att_o_in = vec![0.0_f32; d];
    rwkv7_delta_rule_core(
        cfg,
        &r,
        &k,
        &v,
        &w,
        &a,
        &g,
        &layer.k_k,
        &layer.k_a,
        &layer.r_k,
        &layer.ln_x,
        &mut state.wkv_state,
        &mut att_o_in,
    );

    if use_att_fwht {
        fwht_in_place(&mut att_o_in, layer.meta.hadamard_block_size);
    }
    att_o_in
}

fn rwkv7_att_packed_step_threads(
    layer: &Rwkv7PackedLayer,
    cfg: &Rwkv7Config,
    x_ln1: &[f32],
    state: &mut Rwkv7LayerState,
    v_first: &mut Option<Vec<f32>>,
    threads: usize,
) -> Vec<f32> {
    let d = cfg.d_model;
    let att_o_in = rwkv7_att_packed_pre_o_step_threads(layer, cfg, x_ln1, state, v_first, threads);
    let mut att_out = vec![0.0_f32; d];
    layer.att_o.matvec_parallel(&att_o_in, &mut att_out, threads);
    att_out
}

/// Sequence helper returning pre-`att_o` TimeMix activations (already FWHT-rotated when
/// `att_quant == Ternary2Bit && hadamard_block_size > 0`) without a redundant `att_o` projection.
pub fn rwkv7_att_packed_pre_o_seq(
    layer: &Rwkv7PackedLayer,
    cfg: &Rwkv7Config,
    xs_ln1: &[f32],
    v_first_seq: &mut [Option<Vec<f32>>],
) -> Vec<f32> {
    let d = cfg.d_model;
    assert!(xs_ln1.len().is_multiple_of(d));
    let t_len = xs_ln1.len() / d;
    assert_eq!(v_first_seq.len(), t_len);

    let mut state = Rwkv7LayerState::new(d, cfg.n_heads, cfg.head_size);
    let mut out = vec![0.0_f32; xs_ln1.len()];
    for t in 0..t_len {
        let x_t = &xs_ln1[t * d..(t + 1) * d];
        let pre_o_t =
            rwkv7_att_packed_pre_o_step_threads(layer, cfg, x_t, &mut state, &mut v_first_seq[t], 1);
        out[t * d..(t + 1) * d].copy_from_slice(&pre_o_t);
    }
    out
}

/// Single-step packed ChannelMix FFN (`x_ln2 -> (ffn_out, fire_rate)`), applying
/// optional FWHT before `ffn_key`, `ReLU^2` + `rwkv7_apply_spike_activation`, event-driven
/// `ffn_value`, and calibrated `meta.out_scale`.
pub fn rwkv7_ffn_packed_step(
    layer: &Rwkv7PackedLayer,
    cfg: &Rwkv7Config,
    spike_mode: Rwkv7SpikeMode,
    x_ln2: &[f32],
    state: &mut Rwkv7LayerState,
) -> (Vec<f32>, f32) {
    rwkv7_ffn_packed_step_threads(layer, cfg, spike_mode, x_ln2, state, 1)
}

fn rwkv7_ffn_packed_step_threads(
    layer: &Rwkv7PackedLayer,
    cfg: &Rwkv7Config,
    spike_mode: Rwkv7SpikeMode,
    x_ln2: &[f32],
    state: &mut Rwkv7LayerState,
    threads: usize,
) -> (Vec<f32>, f32) {
    let d = cfg.d_model;
    let d_ffn = cfg.d_ffn;
    let mut ffn_xk = vec![0.0_f32; d];
    for i in 0..d {
        let xi = x_ln2[i];
        ffn_xk[i] = xi + (state.prev_x_ffn[i] - xi) * layer.ffn_x_k[i];
        state.prev_x_ffn[i] = xi;
    }

    if layer.meta.ffn_quant == LayerQuantKind::Ternary2Bit
        && layer.meta.hadamard_block_size > 0
        && d.is_multiple_of(layer.meta.hadamard_block_size)
    {
        fwht_in_place(&mut ffn_xk, layer.meta.hadamard_block_size);
    }

    let mut k = vec![0.0_f32; d_ffn];
    layer.ffn_key.matvec_parallel(&ffn_xk, &mut k, threads);
    for kj in &mut k {
        let r = kj.max(0.0_f32);
        *kj = r * r;
    }

    let mut spikes = vec![0.0_f32; d_ffn];
    let nnz = rwkv7_apply_spike_activation(&k, spike_mode, layer.meta.v_th, &mut spikes);
    let fire_rate = (nnz as f32) / (d_ffn.max(1) as f32);

    let mut ffn_out = vec![0.0_f32; d];
    layer.ffn_value.matvec(&spikes, &mut ffn_out);

    let out_scale = layer.meta.out_scale;
    if out_scale != 1.0_f32 {
        for v in &mut ffn_out {
            *v *= out_scale;
        }
    }

    (ffn_out, fire_rate)
}

/// Sequence packed TimeMix over `[T, d_model]` normalized inputs `xs_ln1`.
pub fn rwkv7_att_packed_seq(
    layer: &Rwkv7PackedLayer,
    cfg: &Rwkv7Config,
    xs_ln1: &[f32],
    v_first_seq: &mut [Option<Vec<f32>>],
) -> Vec<f32> {
    let d = cfg.d_model;
    assert!(xs_ln1.len().is_multiple_of(d));
    let t_len = xs_ln1.len() / d;
    assert_eq!(v_first_seq.len(), t_len);

    let mut state = Rwkv7LayerState::new(d, cfg.n_heads, cfg.head_size);
    let mut out = vec![0.0_f32; xs_ln1.len()];
    for t in 0..t_len {
        let x_t = &xs_ln1[t * d..(t + 1) * d];
        let y_t = rwkv7_att_packed_step(layer, cfg, x_t, &mut state, &mut v_first_seq[t]);
        out[t * d..(t + 1) * d].copy_from_slice(&y_t);
    }
    out
}

/// Full packed block sequence pass over `[T, d_model]` hidden states `xs`.
///
/// Returns `(xs_out, mean_fire_rate)`.
pub fn rwkv7_block_packed_seq(
    layer: &Rwkv7PackedLayer,
    cfg: &Rwkv7Config,
    spike_mode: Rwkv7SpikeMode,
    xs: &[f32],
    v_first_seq: &mut [Option<Vec<f32>>],
) -> (Vec<f32>, f32) {
    let d = cfg.d_model;
    assert!(xs.len().is_multiple_of(d));
    let t_len = xs.len() / d;
    assert_eq!(v_first_seq.len(), t_len);

    let mut state = Rwkv7LayerState::new(d, cfg.n_heads, cfg.head_size);
    let mut out = vec![0.0_f32; xs.len()];
    let mut x_cur = vec![0.0_f32; d];
    let mut x_norm = vec![0.0_f32; d];
    let mut fire_sum = 0.0_f64;

    for t in 0..t_len {
        let src = &xs[t * d..(t + 1) * d];
        if let Some(ln0) = &layer.ln0 {
            ln0.forward_into(src, &mut x_cur);
        } else {
            x_cur.copy_from_slice(src);
        }

        layer.ln1.forward_into(&x_cur, &mut x_norm);
        let att_out = rwkv7_att_packed_step(layer, cfg, &x_norm, &mut state, &mut v_first_seq[t]);
        for i in 0..d {
            x_cur[i] += att_out[i];
        }

        layer.ln2.forward_into(&x_cur, &mut x_norm);
        let (ffn_out, fr) = rwkv7_ffn_packed_step(layer, cfg, spike_mode, &x_norm, &mut state);
        fire_sum += fr as f64;
        for i in 0..d {
            x_cur[i] += ffn_out[i];
        }

        out[t * d..(t + 1) * d].copy_from_slice(&x_cur);
    }

    let mean_fire = if t_len > 0 {
        (fire_sum / (t_len as f64)) as f32
    } else {
        0.0
    };
    (out, mean_fire)
}

// ============================================================================
// SNNP0003 CPU Inference Engine
// ============================================================================

/// Per-step (or sequence-averaged) sparsity and effective synapse metrics.
#[derive(Clone, Copy, Debug, Default, PartialEq, Serialize, Deserialize)]
pub struct Rwkv7StepMetrics {
    /// Mean FFN spike firing rate across layers (`mean(|S| > 0)` in `[0, 1]`).
    pub fire_rate: f32,
    /// Mean ternary weight zero ratio across ternary projections (`mean(W_q == 0)` in `[0, 1]`).
    pub w_zero: f32,
    /// Effective active synapse rate `fire_rate * (1 - w_zero)`.
    pub eff_ops: f32,
}

/// CPU inference engine for `SNNP0003` packed RWKV-7 models.
#[derive(Clone, Debug)]
pub struct Rwkv7InferenceEngine {
    model: Rwkv7PackedModel,
    cfg: Rwkv7Config,
    threads: usize,
    mean_w_zero: f32,
}

impl Rwkv7InferenceEngine {
    /// Loads an `SNNP0003` file from disk and constructs an inference engine using `threads` CPU threads.
    pub fn load(path: impl AsRef<Path>, threads: usize) -> Result<Self, String> {
        let model = Rwkv7PackedModel::load_snnp_v3(path)?;
        Ok(Self::from_model(model, threads))
    }

    /// Wraps an already-loaded [`Rwkv7PackedModel`] in a CPU inference engine.
    pub fn from_model(model: Rwkv7PackedModel, threads: usize) -> Self {
        let cfg = model.header.config();
        let threads = threads.max(1);

        let mut w_zero_sum = 0.0_f64;
        let mut ternary_count = 0usize;
        for layer in &model.layers {
            for lin in [
                &layer.att_r,
                &layer.att_k,
                &layer.att_v,
                &layer.att_o,
                &layer.ffn_key,
                &layer.ffn_value,
            ] {
                if lin.quant_kind() == LayerQuantKind::Ternary2Bit {
                    w_zero_sum += lin.w_zero() as f64;
                    ternary_count += 1;
                }
            }
        }
        let mean_w_zero = if ternary_count > 0 {
            (w_zero_sum / (ternary_count as f64)) as f32
        } else {
            0.0_f32
        };

        Self {
            model,
            cfg,
            threads,
            mean_w_zero,
        }
    }

    /// Returns the parsed [`SnnpV3Header`].
    #[inline]
    pub fn header(&self) -> &SnnpV3Header {
        &self.model.header
    }

    /// Returns the underlying [`Rwkv7PackedModel`].
    #[inline]
    pub fn model(&self) -> &Rwkv7PackedModel {
        &self.model
    }

    /// Returns the core [`Rwkv7Config`].
    #[inline]
    pub fn config(&self) -> &Rwkv7Config {
        &self.cfg
    }

    /// Returns the configured CPU worker thread count.
    #[inline]
    pub fn threads(&self) -> usize {
        self.threads
    }

    /// Allocates a fresh zero-initialized `O(1)` recurrent [`Rwkv7State`].
    pub fn init_state(&self) -> Rwkv7State {
        Rwkv7State::from_config(&self.cfg)
    }

    /// Runs a single autoregressive token step (`token_id -> (logits, metrics)`), updating `state` in place.
    pub fn forward_step(
        &self,
        token_id: usize,
        state: &mut Rwkv7State,
    ) -> (Vec<f32>, Rwkv7StepMetrics) {
        let d = self.cfg.d_model;
        let vocab = self.cfg.vocab_size;
        let n_layers = self.cfg.n_layers;
        assert!(
            token_id < vocab,
            "Rwkv7InferenceEngine::forward_step: token_id {token_id} >= vocab_size {vocab}"
        );
        assert_eq!(
            state.layers.len(),
            n_layers,
            "Rwkv7State layer count mismatch"
        );

        let mut x = vec![0.0_f32; d];
        self.model.emb.embed_row_into(token_id, &mut x);

        let mut x_norm = vec![0.0_f32; d];
        let mut v_first: Option<Vec<f32>> = None;
        let mut fire_rate_sum = 0.0_f64;
        let spike_mode = self.model.header.spike_mode;

        for (l, layer) in self.model.layers.iter().enumerate() {
            if let Some(ln0) = &layer.ln0 {
                ln0.forward_into(&x, &mut x_norm);
                x.copy_from_slice(&x_norm);
            }

            layer.ln1.forward_into(&x, &mut x_norm);
            let att_out = rwkv7_att_packed_step_threads(
                layer,
                &self.cfg,
                &x_norm,
                &mut state.layers[l],
                &mut v_first,
                self.threads,
            );
            for i in 0..d {
                x[i] += att_out[i];
            }

            layer.ln2.forward_into(&x, &mut x_norm);
            let (ffn_out, fr) = rwkv7_ffn_packed_step_threads(
                layer,
                &self.cfg,
                spike_mode,
                &x_norm,
                &mut state.layers[l],
                self.threads,
            );
            fire_rate_sum += fr as f64;
            for i in 0..d {
                x[i] += ffn_out[i];
            }
        }

        self.model.ln_out.forward_into(&x, &mut x_norm);
        let logits = self.project_head(&x_norm);

        let fire_rate = if n_layers > 0 {
            (fire_rate_sum / (n_layers as f64)) as f32
        } else {
            0.0_f32
        };
        let w_zero = self.mean_w_zero;
        let eff_ops = effective_synapse_rate(fire_rate, w_zero);

        (
            logits,
            Rwkv7StepMetrics {
                fire_rate,
                w_zero,
                eff_ops,
            },
        )
    }

    fn project_head(&self, x_norm: &[f32]) -> Vec<f32> {
        let vocab = self.cfg.vocab_size;
        let mut logits = vec![0.0_f32; vocab];
        let threads = self.threads;
        if threads <= 1 || vocab < 1024 {
            self.model.head.matvec(x_norm, &mut logits);
            return logits;
        }
        let chunk_rows = vocab.div_ceil(threads);
        let head = &self.model.head;
        std::thread::scope(|scope| {
            for (t_idx, out_chunk) in logits.chunks_mut(chunk_rows).enumerate() {
                let start = t_idx * chunk_rows;
                let end = start + out_chunk.len();
                scope.spawn(move || {
                    head.matvec_row_range(x_norm, start..end, out_chunk);
                });
            }
        });
        logits
    }

    /// Evaluates teacher-forced next-token cross-entropy loss and perplexity over `tokens`.
    ///
    /// Returns `(val_loss, ppl, mean_metrics)`.
    pub fn eval_sequence_loss(&self, tokens: &[usize]) -> (f32, f32, Rwkv7StepMetrics) {
        if tokens.len() < 2 {
            return (0.0_f32, 1.0_f32, Rwkv7StepMetrics::default());
        }
        let mut state = self.init_state();
        let n_steps = tokens.len() - 1;
        let mut loss_sum = 0.0_f64;
        let mut fire_sum = 0.0_f64;
        let mut w_zero_sum = 0.0_f64;
        let mut eff_ops_sum = 0.0_f64;

        for t in 0..n_steps {
            let (logits, m) = self.forward_step(tokens[t], &mut state);
            let target = tokens[t + 1];
            assert!(
                target < logits.len(),
                "eval_sequence_loss: target token {target} >= vocab_size {}",
                logits.len()
            );

            let max_logit = logits
                .iter()
                .copied()
                .fold(f32::NEG_INFINITY, f32::max);
            let sum_exp: f64 = logits
                .iter()
                .map(|&v| ((v - max_logit) as f64).exp())
                .sum();
            let log_prob = ((logits[target] - max_logit) as f64) - sum_exp.ln();
            loss_sum += -log_prob;

            fire_sum += m.fire_rate as f64;
            w_zero_sum += m.w_zero as f64;
            eff_ops_sum += m.eff_ops as f64;
        }

        let inv = 1.0_f64 / (n_steps as f64);
        let val_loss = (loss_sum * inv) as f32;
        let ppl = val_loss.min(80.0_f32).exp();
        let mean_metrics = Rwkv7StepMetrics {
            fire_rate: (fire_sum * inv) as f32,
            w_zero: (w_zero_sum * inv) as f32,
            eff_ops: (eff_ops_sum * inv) as f32,
        };
        (val_loss, ppl, mean_metrics)
    }
}

// ============================================================================
// Deterministic Synthetic Mini RWKV-7 Test Builder
// ============================================================================

/// Lightweight deterministic SplitMix64 PRNG (zero external crate dependencies).
struct DetRng {
    state: u64,
}

impl DetRng {
    fn new(seed: u64) -> Self {
        Self {
            state: seed ^ 0x9E37_79B9_7F4A_7C15,
        }
    }

    #[inline]
    fn next_u64(&mut self) -> u64 {
        self.state = self.state.wrapping_add(0x9E37_79B9_7F4A_7C15);
        let mut z = self.state;
        z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
        z ^ (z >> 31)
    }

    /// Uniform `f32` in `[-1.0, 1.0]`.
    #[inline]
    fn uniform_sym(&mut self) -> f32 {
        let u = ((self.next_u64() >> 40) as f32) * (1.0_f32 / ((1u64 << 24) as f32));
        u * 2.0_f32 - 1.0_f32
    }

    /// Approximate zero-mean unit-variance Gaussian via sum of 3 uniforms (`Irwin-Hall`).
    #[inline]
    fn approx_normal(&mut self) -> f32 {
        self.uniform_sym() + self.uniform_sym() + self.uniform_sym()
    }

    fn vec_normal(&mut self, len: usize, std: f32) -> Vec<f32> {
        (0..len).map(|_| self.approx_normal() * std).collect()
    }

    fn vec_range(&mut self, len: usize, lo: f32, hi: f32) -> Vec<f32> {
        let mid = 0.5_f32 * (lo + hi);
        let half = 0.5_f32 * (hi - lo);
        (0..len).map(|_| mid + self.uniform_sym() * half).collect()
    }
}

/// Builds a deterministic synthetic mini RWKV-7 FP32 model (`L=2, D=64, D_ffn=128, n_heads=2,
/// head_size=32, V=256`) shared by all unit tests, PTQ tests, and CLI E2E tests.
///
/// Returns `(cfg, emb_weight, ln_out, head_weight, layers)`.
pub fn build_synthetic_mini_rwkv7_fp32(
    seed: u64,
) -> (
    Rwkv7Config,
    Vec<f32>,
    Rwkv7LayerNorm,
    Vec<f32>,
    Vec<Rwkv7LayerFp32>,
) {
    let cfg = Rwkv7Config {
        n_layers: 2,
        d_model: 64,
        d_ffn: 128,
        head_size: 32,
        n_heads: 2,
        vocab_size: 256,
    };
    let d = cfg.d_model;
    let d_ffn = cfg.d_ffn;
    let vocab = cfg.vocab_size;
    let lora_rank = 16usize;

    let mut rng = DetRng::new(seed);
    let emb_weight = rng.vec_normal(vocab * d, 0.15);
    let ln_out = Rwkv7LayerNorm {
        weight: vec![1.0_f32; d],
        bias: vec![0.0_f32; d],
    };
    let head_weight = rng.vec_normal(vocab * d, 1.0 / (d as f32).sqrt());

    let inv_sqrt_d = 1.0_f32 / (d as f32).sqrt();
    let inv_sqrt_ffn = 1.0_f32 / (d_ffn as f32).sqrt();
    let inv_sqrt_rank = 1.0_f32 / (lora_rank as f32).sqrt();

    let mut layers = Vec::with_capacity(cfg.n_layers);
    for l in 0..cfg.n_layers {
        let ln0 = if l == 0 {
            Some(Rwkv7LayerNorm {
                weight: vec![1.0_f32; d],
                bias: vec![0.0_f32; d],
            })
        } else {
            None
        };
        let ln1 = Rwkv7LayerNorm {
            weight: rng.vec_range(d, 0.85, 1.15),
            bias: rng.vec_normal(d, 0.02),
        };
        let ln2 = Rwkv7LayerNorm {
            weight: rng.vec_range(d, 0.85, 1.15),
            bias: rng.vec_normal(d, 0.02),
        };
        let ln_x = Rwkv7LayerNorm {
            weight: rng.vec_range(d, 0.9, 1.1),
            bias: vec![0.0_f32; d],
        };

        let w_lora = Rwkv7Lora {
            w1: rng.vec_normal(d * lora_rank, 0.25 * inv_sqrt_d),
            w2: rng.vec_normal(lora_rank * d, 0.25 * inv_sqrt_rank),
            base: Some(rng.vec_range(d, -2.5, -0.5)),
            rank: lora_rank,
            d_model: d,
        };
        let a_lora = Rwkv7Lora {
            w1: rng.vec_normal(d * lora_rank, 0.25 * inv_sqrt_d),
            w2: rng.vec_normal(lora_rank * d, 0.25 * inv_sqrt_rank),
            base: Some(rng.vec_range(d, -0.5, 0.5)),
            rank: lora_rank,
            d_model: d,
        };
        let v_lora = if l > 0 {
            Some(Rwkv7Lora {
                w1: rng.vec_normal(d * lora_rank, 0.25 * inv_sqrt_d),
                w2: rng.vec_normal(lora_rank * d, 0.25 * inv_sqrt_rank),
                base: Some(rng.vec_range(d, -0.5, 0.5)),
                rank: lora_rank,
                d_model: d,
            })
        } else {
            None
        };
        let g_lora = Rwkv7Lora {
            w1: rng.vec_normal(d * lora_rank, 0.5 * inv_sqrt_d),
            w2: rng.vec_normal(lora_rank * d, 0.5 * inv_sqrt_rank),
            base: None,
            rank: lora_rank,
            d_model: d,
        };

        layers.push(Rwkv7LayerFp32 {
            ln0,
            ln1,
            ln2,
            ln_x,
            x_r: rng.vec_range(d, 0.1, 0.9),
            x_w: rng.vec_range(d, 0.1, 0.9),
            x_k: rng.vec_range(d, 0.1, 0.9),
            x_v: rng.vec_range(d, 0.1, 0.9),
            x_a: rng.vec_range(d, 0.1, 0.9),
            x_g: rng.vec_range(d, 0.1, 0.9),
            w_lora,
            a_lora,
            v_lora,
            g_lora,
            k_k: rng.vec_range(d, 0.7, 1.0),
            k_a: rng.vec_range(d, 0.8, 1.2),
            r_k: rng.vec_range(d, -0.15, 0.15),
            att_r: rng.vec_normal(d * d, inv_sqrt_d),
            att_k: rng.vec_normal(d * d, inv_sqrt_d),
            att_v: rng.vec_normal(d * d, inv_sqrt_d),
            att_o: rng.vec_normal(d * d, inv_sqrt_d),
            ffn_x_k: rng.vec_range(d, 0.1, 0.9),
            ffn_key: rng.vec_normal(d_ffn * d, inv_sqrt_d),
            ffn_value: rng.vec_normal(d * d_ffn, inv_sqrt_ffn),
        });
    }

    (cfg, emb_weight, ln_out, head_weight, layers)
}

/// Helper to pack a synthetic FP32 RWKV-7 model directly into an [`Rwkv7PackedModel`]
/// (AbsMean ternary without calibration, useful for format/runtime testing).
#[allow(clippy::too_many_arguments)]
pub fn pack_fp32_rwkv7_naive(
    cfg: &Rwkv7Config,
    emb_weight: &[f32],
    ln_out: &Rwkv7LayerNorm,
    head_weight: &[f32],
    layers_fp32: &[Rwkv7LayerFp32],
    quant_scope: Rwkv7QuantScope,
    spike_mode: Rwkv7SpikeMode,
    hadamard_block_size: usize,
    lm_head_int8: bool,
) -> Rwkv7PackedModel {
    fn absmean_ternary_i8(w: &[f32]) -> (Vec<i8>, f32) {
        let mean_abs = (w.iter().map(|v| v.abs()).sum::<f32>() / (w.len().max(1) as f32))
            .max(1e-6_f32);
        let q: Vec<i8> = w
            .iter()
            .map(|&v| (v / mean_abs).round().clamp(-1.0_f32, 1.0_f32) as i8)
            .collect();
        (q, mean_abs)
    }

    fn maybe_rotate_rows(w: &[f32], rows: usize, cols: usize, bs: usize) -> Vec<f32> {
        let mut out = w.to_vec();
        if bs > 0 && cols.is_multiple_of(bs) {
            for r in 0..rows {
                fwht_in_place(&mut out[r * cols..(r + 1) * cols], bs);
            }
        }
        out
    }

    let d = cfg.d_model;
    let d_ffn = cfg.d_ffn;
    let vocab = cfg.vocab_size;

    let emb = Rwkv7EmbHead::pack_int8(emb_weight, vocab, d);
    let head = if lm_head_int8 {
        Rwkv7EmbHead::pack_int8(head_weight, vocab, d)
    } else {
        Rwkv7EmbHead::from_f32(head_weight.to_vec(), vocab, d)
    };

    let mut packed_layers = Vec::with_capacity(layers_fp32.len());
    let mut layer_metas = Vec::with_capacity(layers_fp32.len());

    for (idx, layer) in layers_fp32.iter().enumerate() {
        let att_is_ternary = matches!(quant_scope, Rwkv7QuantScope::FullTernary);
        let att_quant = if att_is_ternary {
            LayerQuantKind::Ternary2Bit
        } else {
            LayerQuantKind::Int8
        };

        let pack_att = |w: &[f32]| -> Rwkv7Linear {
            if att_is_ternary {
                let w_rot = maybe_rotate_rows(w, d, d, hadamard_block_size);
                let (q, gamma) = absmean_ternary_i8(&w_rot);
                Rwkv7Linear::TernaryRow(Ternary2BitRowMatrix::pack_from_ternary_i8(&q, d, d, gamma))
            } else {
                Rwkv7Linear::Int8(SymInt8Matrix::pack_from_f32(w, d, d))
            }
        };

        let ffn_key_rot = maybe_rotate_rows(&layer.ffn_key, d_ffn, d, hadamard_block_size);
        let (fk_q, fk_gamma) = absmean_ternary_i8(&ffn_key_rot);
        let ffn_key =
            Rwkv7Linear::TernaryRow(Ternary2BitRowMatrix::pack_from_ternary_i8(&fk_q, d_ffn, d, fk_gamma));

        let (fv_q, fv_gamma) = absmean_ternary_i8(&layer.ffn_value);
        let ffn_value = Rwkv7Linear::TernaryCol(Ternary2BitColMatrix::pack_from_ternary_i8(
            &fv_q, d, d_ffn, fv_gamma,
        ));

        let meta = LayerQuantMeta {
            layer: idx,
            att_quant,
            ffn_quant: LayerQuantKind::Ternary2Bit,
            v_th: if spike_mode == Rwkv7SpikeMode::Relu2 {
                0.0
            } else {
                0.25
            },
            out_scale: 1.0,
            hadamard_block_size,
        };
        layer_metas.push(meta.clone());

        packed_layers.push(Rwkv7PackedLayer {
            ln0: layer.ln0.clone(),
            ln1: layer.ln1.clone(),
            ln2: layer.ln2.clone(),
            ln_x: layer.ln_x.clone(),
            x_r: layer.x_r.clone(),
            x_w: layer.x_w.clone(),
            x_k: layer.x_k.clone(),
            x_v: layer.x_v.clone(),
            x_a: layer.x_a.clone(),
            x_g: layer.x_g.clone(),
            w_lora: layer.w_lora.clone(),
            a_lora: layer.a_lora.clone(),
            v_lora: layer.v_lora.clone(),
            g_lora: layer.g_lora.clone(),
            k_k: layer.k_k.clone(),
            k_a: layer.k_a.clone(),
            r_k: layer.r_k.clone(),
            att_r: pack_att(&layer.att_r),
            att_k: pack_att(&layer.att_k),
            att_v: pack_att(&layer.att_v),
            att_o: pack_att(&layer.att_o),
            ffn_x_k: layer.ffn_x_k.clone(),
            ffn_key,
            ffn_value,
            meta,
        });
    }

    let header = SnnpV3Header {
        arch_kind: crate::rwkv7_format::SNNP_V3_ARCH_KIND.to_string(),
        n_layers: cfg.n_layers,
        d_model: cfg.d_model,
        d_ffn: cfg.d_ffn,
        head_size: cfg.head_size,
        n_heads: cfg.n_heads,
        vocab_size: cfg.vocab_size,
        quant_scope,
        spike_mode,
        hadamard_block_size,
        lm_head_int8,
        tokenizer_id: "byte_fallback_256".to_string(),
        layer_quant_mask: layer_metas,
        tensors: Vec::new(),
    };

    Rwkv7PackedModel {
        header,
        emb,
        ln_out: ln_out.clone(),
        head,
        layers: packed_layers,
    }
}

// ============================================================================
// Unit Tests
// ============================================================================

#[cfg(test)]
mod tests {
    use super::*;
    use crate::rwkv7_format::{SNNP_MAGIC_V3, is_snnp_v3_file};

    fn temp_test_path(tag: &str) -> std::path::PathBuf {
        let mut p = std::env::temp_dir();
        p.push(format!(
            "terspike_rwkv7_test_{tag}_{}_{}.snnp",
            std::process::id(),
            std::time::SystemTime::now()
                .duration_since(std::time::UNIX_EPOCH)
                .unwrap_or_default()
                .as_nanos()
        ));
        p
    }

    #[test]
    fn test_fwht_involution_and_inner_product_preservation() {
        let mut rng = DetRng::new(12345);
        for block_size in [16usize, 64, 128] {
            let x_orig = rng.vec_normal(256, 1.5);
            let y_orig = rng.vec_normal(256, 1.5);
            let dot_orig: f32 = x_orig.iter().zip(y_orig.iter()).map(|(a, b)| a * b).sum();

            let mut x = x_orig.clone();
            let mut y = y_orig.clone();
            fwht_in_place(&mut x, block_size);
            fwht_in_place(&mut y, block_size);
            let dot_rot: f32 = x.iter().zip(y.iter()).map(|(a, b)| a * b).sum();
            assert!(
                (dot_orig - dot_rot).abs() < 1e-4,
                "FWHT inner product mismatch for block_size={block_size}: {dot_orig} vs {dot_rot}"
            );

            fwht_in_place(&mut x, block_size);
            let max_err = x
                .iter()
                .zip(x_orig.iter())
                .map(|(a, b)| (a - b).abs())
                .fold(0.0_f32, f32::max);
            assert!(
                max_err < 1e-5,
                "FWHT involution error {max_err} >= 1e-5 for block_size={block_size}"
            );
        }

        // block_size == 0 is an exact no-op
        let mut v = vec![1.0_f32, -2.5, 3.25];
        let v_before = v.clone();
        fwht_in_place(&mut v, 0);
        assert_eq!(v, v_before);
    }

    #[test]
    fn test_packed_matrices_bit_exact_and_event_driven_parity() {
        let rows = 45;
        let cols = 73;
        let mut rng = DetRng::new(99);
        let w_q: Vec<i8> = (0..rows * cols)
            .map(|_| {
                let u = rng.uniform_sym();
                if u > 0.33 {
                    1
                } else if u < -0.33 {
                    -1
                } else {
                    0
                }
            })
            .collect();
        let gamma = 0.175_f32;
        let spikes: Vec<f32> = (0..cols)
            .map(|i| match i % 5 {
                0 => 0.0,
                1 => 1.0,
                2 => 2.0,
                3 => -1.0,
                _ => 0.0,
            })
            .collect();

        let row_mat = Ternary2BitRowMatrix::pack_from_ternary_i8(&w_q, rows, cols, gamma);
        let col_mat = Ternary2BitColMatrix::pack_from_ternary_i8(&w_q, rows, cols, gamma);

        let mut out_row = vec![0.0_f32; rows];
        let mut out_col = vec![0.0_f32; rows];
        row_mat.matvec_f32(&spikes, &mut out_row);
        col_mat.matvec_spikes_event_driven(&spikes, &mut out_col);

        for r in 0..rows {
            let mut ref_acc = 0.0_f32;
            for c in 0..cols {
                ref_acc += (w_q[r * cols + c] as f32) * spikes[c];
            }
            let ref_val = ref_acc * gamma;
            assert!((out_row[r] - ref_val).abs() < 1e-6);
            assert!((out_col[r] - ref_val).abs() < 1e-6);
        }

        // Byte roundtrip check
        let row_rt = Ternary2BitRowMatrix::from_bytes(&row_mat.to_bytes(), rows, cols).unwrap();
        let col_rt = Ternary2BitColMatrix::from_bytes(&col_mat.to_bytes(), rows, cols).unwrap();
        assert_eq!(row_mat, row_rt);
        assert_eq!(col_mat, col_rt);
        assert_eq!(row_mat.byte_size(), row_mat.to_bytes().len());
        assert_eq!(col_mat.byte_size(), col_mat.to_bytes().len());
    }

    #[test]
    fn test_snnp_v3_roundtrip_bit_exact_stage1_and_stage2() {
        let (cfg, emb, ln_out, head, layers) = build_synthetic_mini_rwkv7_fp32(42);
        let tokens: Vec<usize> = vec![10, 42, 7, 128, 255, 19, 64, 3];

        for (tag, scope, spike_mode, bs) in [
            ("stage1", Rwkv7QuantScope::FfnTernary, Rwkv7SpikeMode::Isn2, 0usize),
            ("stage2", Rwkv7QuantScope::FullTernary, Rwkv7SpikeMode::Bipolar, 64usize),
        ] {
            let packed = pack_fp32_rwkv7_naive(
                &cfg, &emb, &ln_out, &head, &layers, scope, spike_mode, bs, true,
            );
            let path = temp_test_path(tag);
            packed.save_snnp_v3(&path).expect("save_snnp_v3 must succeed");
            assert!(is_snnp_v3_file(&path));

            let raw = std::fs::read(&path).expect("read saved file");
            assert_eq!(&raw[..8], SNNP_MAGIC_V3);

            let loaded = Rwkv7PackedModel::load_snnp_v3(&path).expect("load_snnp_v3 must succeed");
            let _ = std::fs::remove_file(&path);

            assert_eq!(loaded.emb, packed.emb);
            assert_eq!(loaded.ln_out, packed.ln_out);
            assert_eq!(loaded.head, packed.head);
            assert_eq!(loaded.layers, packed.layers);
            assert_eq!(loaded.header.quant_scope, scope);
            assert_eq!(loaded.header.spike_mode, spike_mode);
            assert_eq!(loaded.header.hadamard_block_size, bs);

            // Bit-exact inference logits before & after roundtrip, zero NaNs
            let eng_orig = Rwkv7InferenceEngine::from_model(packed, 2);
            let eng_load = Rwkv7InferenceEngine::from_model(loaded, 2);

            let mut st_a = eng_orig.init_state();
            let mut st_b = eng_load.init_state();
            for &tok in &tokens {
                let (logits_a, m_a) = eng_orig.forward_step(tok, &mut st_a);
                let (logits_b, m_b) = eng_load.forward_step(tok, &mut st_b);
                assert_eq!(logits_a.len(), cfg.vocab_size);
                assert!(logits_a.iter().all(|v| v.is_finite()), "NaN/Inf in {tag} logits");
                assert_eq!(logits_a, logits_b, "roundtrip logit mismatch in {tag}");
                assert_eq!(m_a, m_b);
                assert!(m_a.fire_rate >= 0.0 && m_a.fire_rate <= 1.0);
                assert!(m_a.w_zero >= 0.0 && m_a.w_zero <= 1.0);
                assert!(m_a.eff_ops >= 0.0 && m_a.eff_ops <= 1.0);
            }

            let (loss, ppl, metrics) = eng_load.eval_sequence_loss(&tokens);
            assert!(loss.is_finite() && loss > 0.0, "invalid loss {loss}");
            assert!(ppl.is_finite() && ppl >= 1.0, "invalid ppl {ppl}");
            assert!(metrics.eff_ops.is_finite());
        }
    }

    #[test]
    fn test_rwkv7_state_o1_bytes_and_clone_reset_isolation() {
        let (cfg, emb, ln_out, head, layers) = build_synthetic_mini_rwkv7_fp32(7);
        let packed = pack_fp32_rwkv7_naive(
            &cfg,
            &emb,
            &ln_out,
            &head,
            &layers,
            Rwkv7QuantScope::FfnTernary,
            Rwkv7SpikeMode::Isn2,
            0,
            true,
        );
        let eng = Rwkv7InferenceEngine::from_model(packed, 1);

        let mut st = eng.init_state();
        let expected_elems = cfg.n_layers * (2 * cfg.d_model + cfg.n_heads * cfg.head_size * cfg.head_size);
        assert_eq!(st.state_bytes(), expected_elems * 4);
        assert_eq!(st.state_bytes_fp16(), expected_elems * 2);

        // Step prefix tokens and verify state bytes remain strictly O(1)
        for tok in [1usize, 5, 9, 13, 21] {
            let _ = eng.forward_step(tok, &mut st);
        }
        assert_eq!(st.state_bytes(), expected_elems * 4);

        // Clone isolation: advancing cloned state must not affect original state
        let mut st_branch = st.clone_state();
        let (logits_branch_1, _) = eng.forward_step(33, &mut st_branch);
        let (logits_orig_1, _) = eng.forward_step(33, &mut st);
        assert_eq!(logits_branch_1, logits_orig_1);

        let _ = eng.forward_step(99, &mut st_branch);
        assert_ne!(st_branch, st);

        // Reset restores exact initial zero state and reproduces identical first-token logits
        let (logits_fresh, _) = eng.forward_step(17, &mut eng.init_state());
        st.reset();
        assert_eq!(st, eng.init_state());
        let (logits_after_reset, _) = eng.forward_step(17, &mut st);
        assert_eq!(logits_fresh, logits_after_reset);
    }

    #[test]
    fn test_fp32_reference_sequence_finite_and_v_first_flow() {
        let (cfg, emb, _ln_out, _head, layers) = build_synthetic_mini_rwkv7_fp32(101);
        let seq_tokens = [4usize, 12, 88, 200, 15];
        let mut xs = Vec::with_capacity(seq_tokens.len() * cfg.d_model);
        for &tok in &seq_tokens {
            xs.extend_from_slice(&emb[tok * cfg.d_model..(tok + 1) * cfg.d_model]);
        }

        let mut v_first_seq = vec![None; seq_tokens.len()];
        let h0 = rwkv7_block_fp32_seq(&layers[0], &cfg, &xs, &mut v_first_seq);
        assert!(v_first_seq.iter().all(|v| v.is_some()), "layer 0 must populate v_first_seq");
        assert!(h0.iter().all(|v| v.is_finite()));

        let h1 = rwkv7_block_fp32_seq(&layers[1], &cfg, &h0, &mut v_first_seq);
        assert!(h1.iter().all(|v| v.is_finite()));
    }
}
