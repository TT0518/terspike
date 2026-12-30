//! Fused Token-as-Time LIF Forward + Surrogate Backward kernels (CubeCL 0.11.4 + CPU reference
//! + Burn 0.22.1 zero-copy `#[backend_extension]` with custom `Autodiff` backward).
//!
//! Instead of launching `seq_len` separate GPU kernels in a Rust loop (one per token step),
//! each GPU thread owns a `(batch, channel_vec)` lane and runs the entire temporal recurrence
//! `t = 0..seq_len` (forward) or `t = seq_len-1..=0` (reverse-time surrogate BPTT) in registers,
//! reducing VRAM traffic and kernel launches from `O(seq_len)` to `1`.
//!
//! ## Exact Mathematical Parity with `snn-core`
//! - Forward:
//!   - `V_t = beta * V_{t-1} + I_t` (pre-reset membrane potential saved to `v_pre[b, t, c]`)
//!   - Unipolar (`!bipolar`):
//!     - Binary (`max_spike_level == 1`): `S_t = H(V_t - V_th) in {0, 1}`
//!     - ISN (`max_spike_level > 1`): `S_t = clamp(floor(V_t / V_th), 0, D)`
//!   - Bipolar (`bipolar`):
//!     - Binary (`max_spike_level == 1`): `S_t = H(V_t - V_th) - H(-V_t - V_th) in {-1, 0, +1}`
//!     - ISN (`max_spike_level > 1`):
//!       `S_t = clamp(floor(V_t / V_th), 0, D) - clamp(floor(-V_t / V_th), 0, D) in [-D, +D]`
//!   - Soft reset (`!hard_reset`): `V_t_post = V_t - S_t * V_th`
//!   - Hard reset (`hard_reset`):
//!     - Unipolar: `V_t_post = V_t * (1 - clamp(S_t, 0, 1))`
//!     - Bipolar: `V_t_post = V_t * (1 - clamp(|S_t|, 0, 1))`
//! - Backward (exact derivative of Section 2.1's FastSigmoid STE):
//!   - Unipolar (`!bipolar`):
//!     - Binary (`D == 1`): `ds/dv = 0.5 / (1 + alpha * |V_t - V_th|)^2`
//!     - ISN (`D > 1`): `ds/dv = sum_{k=1..=D} 0.5 / (1 + alpha * |V_t - k * V_th|)^2`
//!   - Bipolar (`bipolar`):
//!     - Binary (`D == 1`): `ds/dv = 0.5 / (1 + alpha * |V_t - V_th|)^2 + 0.5 / (1 + alpha * |V_t + V_th|)^2`
//!     - ISN (`D > 1`): `ds/dv = sum_{k=1..=D} [0.5 / (1 + alpha * |V_t - k * V_th|)^2 + 0.5 / (1 + alpha * |V_t + k * V_th|)^2]`
//!   - Membrane reset gradient propagation (matches `snn_core::lif_step` autodiff):
//!     - Soft reset: `g_v = g_s * ds_dv + g_v_post * (1 - ds_dv * v_th)`
//!     - Hard reset (unipolar `D == 1`): `g_v = g_s * ds_dv + g_v_post * ((1 - S_t) - V_t * ds_dv)`
//!     - Hard reset (unipolar `D > 1`): `g_v = g_s * ds_dv + g_v_post * ((1 - fired) - V_t * dfired_ds * ds_dv)`
//!     - Hard reset (bipolar): `fired = clamp(|S_t|, 0, 1)`, `dfired_ds = sign(S_t)` when `|S_t| <= 1` else `0`
//!   - `grad_input[b, t, c] = g_v`, `g_v_post <- beta * g_v`.

use burn::Tensor as BurnTensor;
use cubecl::prelude::*;
use cubecl::server::Handle;
use snn_core::{LifConfig, LifSeqOutput};

/// CPU output of fused LIF sequence forward pass.
#[derive(Clone, Debug)]
pub struct LifForwardCpuOutput {
    /// Output spikes in row-major `[batch, seq_len, channels]` order.
    pub spikes: Vec<f32>,
    /// Pre-reset membrane potentials `V_t` in row-major `[batch, seq_len, channels]` order.
    /// Saved for the fused surrogate backward pass.
    pub v_pre: Vec<f32>,
    /// Final post-reset membrane potentials in row-major `[batch, channels]` order.
    pub v_final: Vec<f32>,
}

/// CPU output of fused LIF sequence surrogate backward pass.
#[derive(Clone, Debug)]
pub struct LifBackwardCpuOutput {
    /// Gradient with respect to input currents `[batch, seq_len, channels]`.
    pub grad_input: Vec<f32>,
    /// Gradient with respect to initial membrane potential `v_init` `[batch, channels]`.
    pub grad_v_init: Vec<f32>,
}

/// GPU buffer handles produced by [`launch_lif_forward`].
#[derive(Clone, Debug)]
pub struct LifForwardGpuHandles {
    /// Spike buffer `[batch, seq_len, channels]` (`f32`).
    pub spikes: Handle,
    /// Pre-reset membrane potential buffer `[batch, seq_len, channels]` (`f32`).
    pub v_pre: Handle,
    /// Final post-reset membrane potential buffer `[batch, channels]` (`f32`).
    pub v_final: Handle,
}

/// GPU buffer handles produced by [`launch_lif_backward`].
#[derive(Clone, Debug)]
pub struct LifBackwardGpuHandles {
    /// Gradient buffer with respect to input currents `[batch, seq_len, channels]` (`f32`).
    pub grad_input: Handle,
    /// Gradient buffer with respect to initial membrane potential `[batch, channels]` (`f32`).
    pub grad_v_init: Handle,
}

/// Pure-Rust CPU reference implementation of fused LIF forward over `[batch, seq_len, channels]`.
///
/// Always available (including under default `--features cpu` with zero GPU dependencies).
pub fn lif_forward_cpu(
    input: &[f32],
    v_init: Option<&[f32]>,
    batch: usize,
    seq_len: usize,
    channels: usize,
    config: &LifConfig,
) -> LifForwardCpuOutput {
    config.validate();
    let total = batch * seq_len * channels;
    assert_eq!(
        input.len(),
        total,
        "input length {} does not match [B={batch}, T={seq_len}, C={channels}]",
        input.len()
    );
    if let Some(vi) = v_init {
        assert_eq!(
            vi.len(),
            batch * channels,
            "v_init length {} does not match [B={batch}, C={channels}]",
            vi.len()
        );
    }

    let mut spikes = vec![0.0_f32; total];
    let mut v_pre = vec![0.0_f32; total];
    let mut v_final = vec![0.0_f32; batch * channels];

    let max_level = config.max_spike_level as f32;

    for b in 0..batch {
        for c in 0..channels {
            let bc = b * channels + c;
            let mut v = v_init.map_or(0.0_f32, |vi| vi[bc]);

            for t in 0..seq_len {
                let idx = (b * seq_len + t) * channels + c;
                v = v * config.beta + input[idx];
                v_pre[idx] = v;

                let s = if config.bipolar {
                    if config.max_spike_level == 1 {
                        if v >= config.v_th {
                            1.0_f32
                        } else if -v >= config.v_th {
                            -1.0_f32
                        } else {
                            0.0_f32
                        }
                    } else {
                        let s_pos = (v / config.v_th).floor().clamp(0.0_f32, max_level);
                        let s_neg = ((-v) / config.v_th).floor().clamp(0.0_f32, max_level);
                        s_pos - s_neg
                    }
                } else if config.max_spike_level == 1 {
                    if v >= config.v_th { 1.0_f32 } else { 0.0_f32 }
                } else {
                    (v / config.v_th).floor().clamp(0.0_f32, max_level)
                };
                spikes[idx] = s;

                if config.hard_reset {
                    let fired = if config.bipolar {
                        s.abs().clamp(0.0_f32, 1.0_f32)
                    } else if config.max_spike_level == 1 {
                        s
                    } else {
                        s.clamp(0.0_f32, 1.0_f32)
                    };
                    v *= 1.0_f32 - fired;
                } else {
                    v -= s * config.v_th;
                }
            }

            v_final[bc] = v;
        }
    }

    LifForwardCpuOutput {
        spikes,
        v_pre,
        v_final,
    }
}

/// Pure-Rust CPU reference implementation of fused LIF reverse-time surrogate BPTT backward.
///
/// Given `grad_spikes [B, T, C]` and saved pre-reset membrane potentials `v_pre [B, T, C]`
/// (plus optional `grad_v_final [B, C]`), computes exact analytical FastSigmoid STE gradients
/// matching `snn_core::lif_forward_seq_with_state` under Burn autodiff.
pub fn lif_backward_cpu(
    grad_spikes: &[f32],
    v_pre: &[f32],
    grad_v_final: Option<&[f32]>,
    batch: usize,
    seq_len: usize,
    channels: usize,
    config: &LifConfig,
) -> LifBackwardCpuOutput {
    config.validate();
    let total = batch * seq_len * channels;
    assert_eq!(grad_spikes.len(), total);
    assert_eq!(v_pre.len(), total);
    if let Some(gvf) = grad_v_final {
        assert_eq!(gvf.len(), batch * channels);
    }

    let mut grad_input = vec![0.0_f32; total];
    let mut grad_v_init = vec![0.0_f32; batch * channels];

    let max_level = config.max_spike_level as f32;

    for b in 0..batch {
        for c in 0..channels {
            let bc = b * channels + c;
            let mut g_v_post = grad_v_final.map_or(0.0_f32, |gvf| gvf[bc]);

            for rev_t in 0..seq_len {
                let t = seq_len - 1 - rev_t;
                let idx = (b * seq_len + t) * channels + c;
                let v = v_pre[idx];
                let g_s = grad_spikes[idx];

                let ds_dv = if config.bipolar {
                    if config.max_spike_level == 1 {
                        let x_pos = v - config.v_th;
                        let d_pos = 1.0_f32 + config.surrogate_alpha * x_pos.abs();
                        let x_neg = v + config.v_th;
                        let d_neg = 1.0_f32 + config.surrogate_alpha * x_neg.abs();
                        0.5_f32 / (d_pos * d_pos) + 0.5_f32 / (d_neg * d_neg)
                    } else {
                        let mut sum = 0.0_f32;
                        for k in 1..=config.max_spike_level {
                            let th = (k as f32) * config.v_th;
                            let x_pos = v - th;
                            let d_pos = 1.0_f32 + config.surrogate_alpha * x_pos.abs();
                            let x_neg = v + th;
                            let d_neg = 1.0_f32 + config.surrogate_alpha * x_neg.abs();
                            sum += 0.5_f32 / (d_pos * d_pos) + 0.5_f32 / (d_neg * d_neg);
                        }
                        sum
                    }
                } else if config.max_spike_level == 1 {
                    let x = v - config.v_th;
                    let denom = 1.0_f32 + config.surrogate_alpha * x.abs();
                    0.5_f32 / (denom * denom)
                } else {
                    let mut sum = 0.0_f32;
                    for k in 1..=config.max_spike_level {
                        let x = v - (k as f32) * config.v_th;
                        let denom = 1.0_f32 + config.surrogate_alpha * x.abs();
                        sum += 0.5_f32 / (denom * denom);
                    }
                    sum
                };

                let g_v = if config.hard_reset {
                    if config.bipolar {
                        let s_hard = if config.max_spike_level == 1 {
                            if v >= config.v_th {
                                1.0_f32
                            } else if -v >= config.v_th {
                                -1.0_f32
                            } else {
                                0.0_f32
                            }
                        } else {
                            let s_pos = (v / config.v_th).floor().clamp(0.0_f32, max_level);
                            let s_neg = ((-v) / config.v_th).floor().clamp(0.0_f32, max_level);
                            s_pos - s_neg
                        };
                        let abs_s = s_hard.abs();
                        let fired = abs_s.clamp(0.0_f32, 1.0_f32);
                        // Matches Burn autodiff of `spikes.abs().clamp(0.0, 1.0)`:
                        // d(|s|)/ds = sign(s) (0 at 0), d(clamp)/d(|s|) = 1 when |s| <= 1 else 0.
                        let dfired_ds = if abs_s <= 1.0_f32 {
                            if s_hard > 0.0_f32 {
                                1.0_f32
                            } else if s_hard < 0.0_f32 {
                                -1.0_f32
                            } else {
                                0.0_f32
                            }
                        } else {
                            0.0_f32
                        };
                        g_s * ds_dv + g_v_post * ((1.0_f32 - fired) - v * dfired_ds * ds_dv)
                    } else if config.max_spike_level == 1 {
                        let s_hard = if v >= config.v_th { 1.0_f32 } else { 0.0_f32 };
                        g_s * ds_dv + g_v_post * ((1.0_f32 - s_hard) - v * ds_dv)
                    } else {
                        let s_hard = (v / config.v_th).floor().clamp(0.0_f32, max_level);
                        let fired = s_hard.clamp(0.0_f32, 1.0_f32);
                        // Derivative of clamp(s, 0, 1): 1 when 0 <= s <= 1, 0 when s > 1
                        let dfired_ds = if s_hard <= 1.0_f32 { 1.0_f32 } else { 0.0_f32 };
                        g_v_post * ((1.0_f32 - fired) - v * dfired_ds * ds_dv) + g_s * ds_dv
                    }
                } else {
                    g_s * ds_dv + g_v_post * (1.0_f32 - ds_dv * config.v_th)
                };

                grad_input[idx] = g_v;
                g_v_post = config.beta * g_v;
            }

            grad_v_init[bc] = g_v_post;
        }
    }

    LifBackwardCpuOutput {
        grad_input,
        grad_v_init,
    }
}

/// Vectorized CubeCL 0.11.4 Fused LIF Forward Kernel with FP32 register accumulation.
///
/// Each GPU thread handles one `(batch, c_vec)` vector lane (width `N in {1, 2, 4}`) across all
/// `seq_len` time steps inside FP32 registers, eliminating `seq_len - 1` kernel launches and
/// intermediate membrane VRAM roundtrips while reading/writing `IO` (`f32`, `bf16`, `f16`) in VRAM.
#[cube(launch)]
#[allow(clippy::too_many_arguments)]
pub fn fused_lif_forward_kernel<IO: Float, N: Size>(
    input: &[Vector<IO, N>],
    v_init: &[Vector<IO, N>],
    spikes: &mut [Vector<IO, N>],
    v_pre: &mut [Vector<IO, N>],
    v_final: &mut [Vector<IO, N>],
    seq_len: u32,
    vec_channels: u32,
    total_lanes: u32,
    beta: f32,
    v_th: f32,
    #[comptime] has_v_init: bool,
    #[comptime] hard_reset: bool,
    #[comptime] max_spike_level: u32,
    #[comptime] bipolar: u32,
) {
    let lane_idx = ABSOLUTE_POS;
    if lane_idx >= total_lanes as usize {
        terminate!();
    }

    let vc = vec_channels as usize;
    let b = lane_idx / vc;
    let c_vec = lane_idx % vc;
    let seq = seq_len as usize;

    let zero_scalar = f32::new(0.0_f32);
    let one_scalar = f32::new(1.0_f32);
    let beta_scalar = beta;
    let v_th_scalar = v_th;
    let zero_vec = Vector::<f32, N>::new(zero_scalar);
    let one_vec = Vector::<f32, N>::new(one_scalar);
    let beta_vec = Vector::<f32, N>::new(beta_scalar);
    let v_th_vec = Vector::<f32, N>::new(v_th_scalar);

    let mut v = if comptime!(has_v_init) {
        Vector::<f32, N>::cast_from(v_init[lane_idx])
    } else {
        zero_vec
    };

    for t in 0..seq {
        let idx = (b * seq + t) * vc + c_vec;
        let x_t = Vector::<f32, N>::cast_from(input[idx]);
        v = v * beta_vec + x_t;
        v_pre[idx] = Vector::<IO, N>::cast_from(v);

        let s = if comptime!(bipolar != 0) {
            if comptime!(max_spike_level == 1) {
                let mut s_vec = zero_vec;
                #[unroll]
                for lane in 0..N::value() {
                    let vl = v.extract(lane);
                    let pos = select(vl >= v_th_scalar, one_scalar, zero_scalar);
                    let neg = select((zero_scalar - vl) >= v_th_scalar, one_scalar, zero_scalar);
                    s_vec.insert(lane, pos - neg);
                }
                s_vec
            } else {
                let max_lvl = f32::cast_from(max_spike_level);
                let mut s_vec = zero_vec;
                #[unroll]
                for lane in 0..N::value() {
                    let vl = v.extract(lane);
                    let pos = (vl / v_th_scalar).floor().clamp(zero_scalar, max_lvl);
                    let neg = ((zero_scalar - vl) / v_th_scalar)
                        .floor()
                        .clamp(zero_scalar, max_lvl);
                    s_vec.insert(lane, pos - neg);
                }
                s_vec
            }
        } else if comptime!(max_spike_level == 1) {
            let mut s_vec = zero_vec;
            #[unroll]
            for lane in 0..N::value() {
                let fired = select(v.extract(lane) >= v_th_scalar, one_scalar, zero_scalar);
                s_vec.insert(lane, fired);
            }
            s_vec
        } else {
            let max_lvl = f32::cast_from(max_spike_level);
            let mut s_vec = zero_vec;
            #[unroll]
            for lane in 0..N::value() {
                let level = (v.extract(lane) / v_th_scalar).floor();
                let clamped = level.clamp(zero_scalar, max_lvl);
                s_vec.insert(lane, clamped);
            }
            s_vec
        };

        spikes[idx] = Vector::<IO, N>::cast_from(s);

        if comptime!(hard_reset) {
            if comptime!(bipolar != 0) {
                let mut fired_vec = zero_vec;
                #[unroll]
                for lane in 0..N::value() {
                    fired_vec.insert(lane, s.extract(lane).abs().clamp(zero_scalar, one_scalar));
                }
                v *= one_vec - fired_vec;
            } else if comptime!(max_spike_level == 1) {
                v *= one_vec - s;
            } else {
                let mut fired_vec = zero_vec;
                #[unroll]
                for lane in 0..N::value() {
                    fired_vec.insert(lane, s.extract(lane).clamp(zero_scalar, one_scalar));
                }
                v *= one_vec - fired_vec;
            }
        } else {
            v -= s * v_th_vec;
        }
    }

    v_final[lane_idx] = Vector::<IO, N>::cast_from(v);
}

/// Vectorized CubeCL 0.11.4 Fused LIF Surrogate BPTT Backward Kernel with FP32 register accumulation.
///
/// Runs reverse-time BPTT `t = seq_len - 1 ..= 0` inside each GPU thread per `(batch, c_vec)`
/// vector lane using saved pre-reset membrane potentials `v_pre` and FastSigmoid surrogate
/// derivative (unipolar or symmetric bipolar, binary `D == 1` or ISN `D > 1`), reading/writing
/// `IO` (`f32`, `bf16`, `f16`) in VRAM while keeping all recurrence & STE math in FP32 registers.
#[cube(launch)]
#[allow(clippy::too_many_arguments)]
pub fn fused_lif_backward_kernel<IO: Float, N: Size>(
    grad_spikes: &[Vector<IO, N>],
    v_pre: &[Vector<IO, N>],
    grad_v_final: &[Vector<IO, N>],
    grad_input: &mut [Vector<IO, N>],
    grad_v_init: &mut [Vector<IO, N>],
    seq_len: u32,
    vec_channels: u32,
    total_lanes: u32,
    beta: f32,
    v_th: f32,
    alpha: f32,
    #[comptime] has_grad_v_final: bool,
    #[comptime] hard_reset: bool,
    #[comptime] max_spike_level: u32,
    #[comptime] bipolar: u32,
) {
    let lane_idx = ABSOLUTE_POS;
    if lane_idx >= total_lanes as usize {
        terminate!();
    }

    let vc = vec_channels as usize;
    let b = lane_idx / vc;
    let c_vec = lane_idx % vc;
    let seq = seq_len as usize;

    let zero_scalar = f32::new(0.0_f32);
    let half_scalar = f32::new(0.5_f32);
    let one_scalar = f32::new(1.0_f32);
    let beta_scalar = beta;
    let v_th_scalar = v_th;
    let alpha_scalar = alpha;
    let zero_vec = Vector::<f32, N>::new(zero_scalar);
    let one_vec = Vector::<f32, N>::new(one_scalar);
    let beta_vec = Vector::<f32, N>::new(beta_scalar);
    let v_th_vec = Vector::<f32, N>::new(v_th_scalar);

    let mut g_v_post = if comptime!(has_grad_v_final) {
        Vector::<f32, N>::cast_from(grad_v_final[lane_idx])
    } else {
        zero_vec
    };

    for rev_t in 0..seq {
        let t = seq - 1 - rev_t;
        let idx = (b * seq + t) * vc + c_vec;
        let v = Vector::<f32, N>::cast_from(v_pre[idx]);
        let g_s = Vector::<f32, N>::cast_from(grad_spikes[idx]);

        let mut ds_dv = zero_vec;
        if comptime!(bipolar != 0) {
            if comptime!(max_spike_level == 1) {
                #[unroll]
                for lane in 0..N::value() {
                    let vl = v.extract(lane);
                    let x_pos = vl - v_th_scalar;
                    let d_pos = one_scalar + alpha_scalar * x_pos.abs();
                    let x_neg = vl + v_th_scalar;
                    let d_neg = one_scalar + alpha_scalar * x_neg.abs();
                    ds_dv.insert(
                        lane,
                        half_scalar / (d_pos * d_pos) + half_scalar / (d_neg * d_neg),
                    );
                }
            } else {
                #[unroll]
                for lane in 0..N::value() {
                    let vl = v.extract(lane);
                    let mut sum = zero_scalar;
                    for k in 1..(max_spike_level + 1) {
                        let th = f32::cast_from(k) * v_th_scalar;
                        let x_pos = vl - th;
                        let d_pos = one_scalar + alpha_scalar * x_pos.abs();
                        let x_neg = vl + th;
                        let d_neg = one_scalar + alpha_scalar * x_neg.abs();
                        sum += half_scalar / (d_pos * d_pos) + half_scalar / (d_neg * d_neg);
                    }
                    ds_dv.insert(lane, sum);
                }
            }
        } else if comptime!(max_spike_level == 1) {
            #[unroll]
            for lane in 0..N::value() {
                let x = v.extract(lane) - v_th_scalar;
                let denom = one_scalar + alpha_scalar * x.abs();
                ds_dv.insert(lane, half_scalar / (denom * denom));
            }
        } else {
            #[unroll]
            for lane in 0..N::value() {
                let vl = v.extract(lane);
                let mut sum = zero_scalar;
                for k in 1..(max_spike_level + 1) {
                    let x = vl - f32::cast_from(k) * v_th_scalar;
                    let denom = one_scalar + alpha_scalar * x.abs();
                    sum += half_scalar / (denom * denom);
                }
                ds_dv.insert(lane, sum);
            }
        }

        let g_v = if comptime!(hard_reset) {
            if comptime!(bipolar != 0) {
                let max_lvl = f32::cast_from(max_spike_level);
                let mut fired_vec = zero_vec;
                let mut dfired_ds_vec = zero_vec;
                #[unroll]
                for lane in 0..N::value() {
                    let vl = v.extract(lane);
                    let s_hard = if comptime!(max_spike_level == 1) {
                        let pos = select(vl >= v_th_scalar, one_scalar, zero_scalar);
                        let neg = select(
                            (zero_scalar - vl) >= v_th_scalar,
                            one_scalar,
                            zero_scalar,
                        );
                        pos - neg
                    } else {
                        let pos = (vl / v_th_scalar).floor().clamp(zero_scalar, max_lvl);
                        let neg = ((zero_scalar - vl) / v_th_scalar)
                            .floor()
                            .clamp(zero_scalar, max_lvl);
                        pos - neg
                    };
                    let abs_s = s_hard.abs();
                    fired_vec.insert(lane, abs_s.clamp(zero_scalar, one_scalar));
                    let sgn_pos = select(s_hard > zero_scalar, one_scalar, zero_scalar);
                    let sgn_neg = select(s_hard < zero_scalar, one_scalar, zero_scalar);
                    let sgn = sgn_pos - sgn_neg;
                    dfired_ds_vec.insert(lane, select(abs_s <= one_scalar, sgn, zero_scalar));
                }
                g_s * ds_dv + g_v_post * ((one_vec - fired_vec) - v * dfired_ds_vec * ds_dv)
            } else if comptime!(max_spike_level == 1) {
                let mut s_hard = zero_vec;
                #[unroll]
                for lane in 0..N::value() {
                    let fired = select(v.extract(lane) >= v_th_scalar, one_scalar, zero_scalar);
                    s_hard.insert(lane, fired);
                }
                g_s * ds_dv + g_v_post * ((one_vec - s_hard) - v * ds_dv)
            } else {
                let max_lvl = f32::cast_from(max_spike_level);
                let mut fired_vec = zero_vec;
                let mut dfired_ds_vec = zero_vec;
                #[unroll]
                for lane in 0..N::value() {
                    let level = (v.extract(lane) / v_th_scalar)
                        .floor()
                        .clamp(zero_scalar, max_lvl);
                    fired_vec.insert(lane, level.clamp(zero_scalar, one_scalar));
                    dfired_ds_vec.insert(lane, select(level <= one_scalar, one_scalar, zero_scalar));
                }
                g_s * ds_dv + g_v_post * ((one_vec - fired_vec) - v * dfired_ds_vec * ds_dv)
            }
        } else {
            g_s * ds_dv + g_v_post * (one_vec - ds_dv * v_th_vec)
        };

        grad_input[idx] = Vector::<IO, N>::cast_from(g_v);
        g_v_post = beta_vec * g_v;
    }

    grad_v_init[lane_idx] = Vector::<IO, N>::cast_from(g_v_post);
}

/// Chooses the largest safe SIMD vector width `N in {4, 2, 1}` dividing `channels`.
#[inline]
pub(crate) fn choose_lif_vector_size(channels: usize) -> usize {
    if channels.is_multiple_of(4) {
        4
    } else if channels.is_multiple_of(2) {
        2
    } else {
        1
    }
}

/// Launches the fused CubeCL LIF forward kernel for any supported VRAM float element `IO`
/// (`f32`, `bf16`, `f16`) while accumulating all membrane potential & firing math in FP32 registers.
///
/// Buffer layouts (contiguous row-major `IO`):
/// - `input`: `[batch, seq_len, channels]`
/// - `v_init`: optional `[batch, channels]`
///
/// Returns GPU handles `{ spikes [B, T, C], v_pre [B, T, C], v_final [B, C] }` of element type `IO`.
pub fn launch_lif_forward_typed<IO: Float + CubeElement>(
    client: &Client,
    input: Handle,
    v_init: Option<Handle>,
    batch: usize,
    seq_len: usize,
    channels: usize,
    config: &LifConfig,
) -> LifForwardGpuHandles {
    config.validate();

    let total_elems = batch * seq_len * channels;
    let state_elems = batch * channels;
    let spikes = client.empty((total_elems.max(1)) * size_of::<IO>());
    let v_pre = client.empty((total_elems.max(1)) * size_of::<IO>());
    let v_final = client.empty((state_elems.max(1)) * size_of::<IO>());

    if batch == 0 || channels == 0 {
        return LifForwardGpuHandles {
            spikes,
            v_pre,
            v_final,
        };
    }

    let vector_size = choose_lif_vector_size(channels);
    let vec_channels = channels / vector_size;
    let total_lanes = batch * vec_channels;
    let total_vec_elems = (total_elems / vector_size).max(1);

    let (v_init_handle, has_v_init) = match v_init {
        Some(h) => (h, true),
        None => (client.empty(vector_size * size_of::<IO>()), false),
    };
    let v_init_len = if has_v_init { total_lanes } else { 1 };

    let cube_dim = CubeDim::new_1d(256.min(total_lanes.max(1) as u32));
    let cube_count = crate::bitplane_gemv::cube_count_for_threads(total_lanes, cube_dim.x);

    fused_lif_forward_kernel::launch::<IO>(
        client,
        cube_count,
        cube_dim,
        vector_size,
        unsafe { BufferArg::from_raw_parts(input, total_vec_elems) },
        unsafe { BufferArg::from_raw_parts(v_init_handle, v_init_len) },
        unsafe { BufferArg::from_raw_parts(spikes.clone(), total_vec_elems) },
        unsafe { BufferArg::from_raw_parts(v_pre.clone(), total_vec_elems) },
        unsafe { BufferArg::from_raw_parts(v_final.clone(), total_lanes) },
        seq_len as u32,
        vec_channels as u32,
        total_lanes as u32,
        config.beta,
        config.v_th,
        has_v_init,
        config.hard_reset,
        config.max_spike_level,
        u32::from(config.bipolar),
    );

    LifForwardGpuHandles {
        spikes,
        v_pre,
        v_final,
    }
}

/// Launches the fused CubeCL LIF forward kernel directly on GPU buffer handles (`f32`).
///
/// Buffer layouts (contiguous row-major `f32`):
/// - `input`: `[batch, seq_len, channels]`
/// - `v_init`: optional `[batch, channels]`
///
/// Returns GPU handles `{ spikes [B, T, C], v_pre [B, T, C], v_final [B, C] }`.
pub fn launch_lif_forward(
    client: &Client,
    input: Handle,
    v_init: Option<Handle>,
    batch: usize,
    seq_len: usize,
    channels: usize,
    config: &LifConfig,
) -> LifForwardGpuHandles {
    launch_lif_forward_typed::<f32>(client, input, v_init, batch, seq_len, channels, config)
}

/// Launches the fused CubeCL LIF surrogate BPTT backward kernel for any supported VRAM float
/// element `IO` (`f32`, `bf16`, `f16`) while accumulating all reverse-time gradients in FP32 registers.
///
/// Buffer layouts (contiguous row-major `IO`):
/// - `grad_spikes`: `[batch, seq_len, channels]`
/// - `v_pre`: `[batch, seq_len, channels]` (from [`launch_lif_forward_typed`])
/// - `grad_v_final`: optional `[batch, channels]`
///
/// Returns GPU handles `{ grad_input [B, T, C], grad_v_init [B, C] }` of element type `IO`.
#[allow(clippy::too_many_arguments)]
pub fn launch_lif_backward_typed<IO: Float + CubeElement>(
    client: &Client,
    grad_spikes: Handle,
    v_pre: Handle,
    grad_v_final: Option<Handle>,
    batch: usize,
    seq_len: usize,
    channels: usize,
    config: &LifConfig,
) -> LifBackwardGpuHandles {
    config.validate();

    let total_elems = batch * seq_len * channels;
    let state_elems = batch * channels;
    let grad_input = client.empty((total_elems.max(1)) * size_of::<IO>());
    let grad_v_init = client.empty((state_elems.max(1)) * size_of::<IO>());

    if batch == 0 || channels == 0 {
        return LifBackwardGpuHandles {
            grad_input,
            grad_v_init,
        };
    }

    let vector_size = choose_lif_vector_size(channels);
    let vec_channels = channels / vector_size;
    let total_lanes = batch * vec_channels;
    let total_vec_elems = (total_elems / vector_size).max(1);

    let (grad_v_final_handle, has_grad_v_final) = match grad_v_final {
        Some(h) => (h, true),
        None => (client.empty(vector_size * size_of::<IO>()), false),
    };
    let grad_v_final_len = if has_grad_v_final { total_lanes } else { 1 };

    let cube_dim = CubeDim::new_1d(256.min(total_lanes.max(1) as u32));
    let cube_count = crate::bitplane_gemv::cube_count_for_threads(total_lanes, cube_dim.x);

    fused_lif_backward_kernel::launch::<IO>(
        client,
        cube_count,
        cube_dim,
        vector_size,
        unsafe { BufferArg::from_raw_parts(grad_spikes, total_vec_elems) },
        unsafe { BufferArg::from_raw_parts(v_pre, total_vec_elems) },
        unsafe { BufferArg::from_raw_parts(grad_v_final_handle, grad_v_final_len) },
        unsafe { BufferArg::from_raw_parts(grad_input.clone(), total_vec_elems) },
        unsafe { BufferArg::from_raw_parts(grad_v_init.clone(), total_lanes) },
        seq_len as u32,
        vec_channels as u32,
        total_lanes as u32,
        config.beta,
        config.v_th,
        config.surrogate_alpha,
        has_grad_v_final,
        config.hard_reset,
        config.max_spike_level,
        u32::from(config.bipolar),
    );

    LifBackwardGpuHandles {
        grad_input,
        grad_v_init,
    }
}

/// Launches the fused CubeCL LIF surrogate BPTT backward kernel directly on GPU buffer handles (`f32`).
///
/// Buffer layouts (contiguous row-major `f32`):
/// - `grad_spikes`: `[batch, seq_len, channels]`
/// - `v_pre`: `[batch, seq_len, channels]` (from [`launch_lif_forward`])
/// - `grad_v_final`: optional `[batch, channels]`
///
/// Returns GPU handles `{ grad_input [B, T, C], grad_v_init [B, C] }`.
#[allow(clippy::too_many_arguments)]
pub fn launch_lif_backward(
    client: &Client,
    grad_spikes: Handle,
    v_pre: Handle,
    grad_v_final: Option<Handle>,
    batch: usize,
    seq_len: usize,
    channels: usize,
    config: &LifConfig,
) -> LifBackwardGpuHandles {
    launch_lif_backward_typed::<f32>(
        client,
        grad_spikes,
        v_pre,
        grad_v_final,
        batch,
        seq_len,
        channels,
        config,
    )
}

/// Host convenience wrapper that uploads slices, runs [`launch_lif_forward`] on `client`,
/// and reads back `spikes`, `v_pre`, and `v_final`.
pub fn lif_forward_gpu(
    client: &Client,
    input: &[f32],
    v_init: Option<&[f32]>,
    batch: usize,
    seq_len: usize,
    channels: usize,
    config: &LifConfig,
) -> LifForwardCpuOutput {
    let total = batch * seq_len * channels;
    assert_eq!(input.len(), total);
    if let Some(vi) = v_init {
        assert_eq!(vi.len(), batch * channels);
    }

    if total == 0 {
        return lif_forward_cpu(input, v_init, batch, seq_len, channels, config);
    }

    let input_handle = client.create_from_slice(f32::as_bytes(input));
    let v_init_handle = v_init.map(|vi| client.create_from_slice(f32::as_bytes(vi)));
    let handles = launch_lif_forward(
        client,
        input_handle,
        v_init_handle,
        batch,
        seq_len,
        channels,
        config,
    );

    let spikes_bytes = client
        .read_one(handles.spikes)
        .expect("failed to read LIF spikes from GPU");
    let v_pre_bytes = client
        .read_one(handles.v_pre)
        .expect("failed to read LIF v_pre from GPU");
    let v_final_bytes = client
        .read_one(handles.v_final)
        .expect("failed to read LIF v_final from GPU");

    LifForwardCpuOutput {
        spikes: f32::from_bytes(&spikes_bytes)[..total].to_vec(),
        v_pre: f32::from_bytes(&v_pre_bytes)[..total].to_vec(),
        v_final: f32::from_bytes(&v_final_bytes)[..(batch * channels)].to_vec(),
    }
}

/// Host convenience wrapper that uploads slices, runs [`launch_lif_backward`] on `client`,
/// and reads back `grad_input` and `grad_v_init`.
#[allow(clippy::too_many_arguments)]
pub fn lif_backward_gpu(
    client: &Client,
    grad_spikes: &[f32],
    v_pre: &[f32],
    grad_v_final: Option<&[f32]>,
    batch: usize,
    seq_len: usize,
    channels: usize,
    config: &LifConfig,
) -> LifBackwardCpuOutput {
    let total = batch * seq_len * channels;
    assert_eq!(grad_spikes.len(), total);
    assert_eq!(v_pre.len(), total);
    if let Some(gvf) = grad_v_final {
        assert_eq!(gvf.len(), batch * channels);
    }

    if total == 0 {
        return lif_backward_cpu(grad_spikes, v_pre, grad_v_final, batch, seq_len, channels, config);
    }

    let grad_spikes_handle = client.create_from_slice(f32::as_bytes(grad_spikes));
    let v_pre_handle = client.create_from_slice(f32::as_bytes(v_pre));
    let grad_v_final_handle = grad_v_final.map(|g| client.create_from_slice(f32::as_bytes(g)));

    let handles = launch_lif_backward(
        client,
        grad_spikes_handle,
        v_pre_handle,
        grad_v_final_handle,
        batch,
        seq_len,
        channels,
        config,
    );

    let grad_input_bytes = client
        .read_one(handles.grad_input)
        .expect("failed to read LIF grad_input from GPU");
    let grad_v_init_bytes = client
        .read_one(handles.grad_v_init)
        .expect("failed to read LIF grad_v_init from GPU");

    LifBackwardCpuOutput {
        grad_input: f32::from_bytes(&grad_input_bytes)[..total].to_vec(),
        grad_v_init: f32::from_bytes(&grad_v_init_bytes)[..(batch * channels)].to_vec(),
    }
}

// ============================================================================
// Burn 0.22.1 Zero-Copy Backend Extension + Autodiff Integration
// ============================================================================

mod burn_bridge {
    use super::*;
    use burn::backend::autodiff::{
        Autodiff,
        checkpoint::{base::Checkpointer, strategy::CheckpointStrategy},
        grads::Gradients,
        ops::{Backward, Ops, OpsKind},
    };
    use burn::backend::{
        AutodiffBackend, Backend, Dispatch, ExtensionType, FloatDType, TensorMetadata,
        backend_extension, ops::FloatTensorOps, tensor::FloatTensor,
    };
    use burn::tensor::{DType, Shape, bf16, f16};
    #[cfg(feature = "cpu")]
    use burn::tensor::TensorData;

    #[cfg(any(feature = "cuda", feature = "vulkan", feature = "metal"))]
    use burn::backend::Cube;
    #[cfg(feature = "cpu")]
    use burn::backend::Flex;

    /// Optional initial membrane potential for `#[backend_extension]` routing.
    #[derive(ExtensionType)]
    pub(crate) enum OptionalVInit<B: Backend> {
        Some(FloatTensor<B>),
        None,
    }

    /// Forward outputs `[spikes, v_pre, v_final]` carried across the backend extension boundary.
    #[derive(ExtensionType)]
    pub(crate) struct FusedLifForwardTensors<B: Backend> {
        pub(crate) spikes: FloatTensor<B>,
        pub(crate) v_pre: FloatTensor<B>,
        pub(crate) v_final: FloatTensor<B>,
    }

    #[backend_extension(
        Flex: cfg(feature = "cpu"),
        Cube: cfg(any(feature = "cuda", feature = "vulkan", feature = "metal")),
        Autodiff
    )]
    pub(crate) trait FusedLifBackend: Backend {
        /// Concrete (non-autodiff) fused LIF forward returning `(spikes, v_pre, v_final)`.
        fn lif_forward_raw(
            input: FloatTensor<Self>,
            #[extension_type] v_init: OptionalVInit<Self>,
            config: LifConfig,
        ) -> FusedLifForwardTensors<Self>;

        /// Concrete (non-autodiff) fused LIF backward returning `(grad_input, grad_v_init)`.
        fn lif_backward_raw(
            grad_spikes: FloatTensor<Self>,
            v_pre: FloatTensor<Self>,
            config: LifConfig,
        ) -> (FloatTensor<Self>, FloatTensor<Self>);

        /// Differentiable sequence-level fused LIF returning spikes `[B, T, C]`.
        /// On `Autodiff<B, C>`, launches fused forward once and registers fused reverse-time BPTT.
        fn lif_forward_seq_autodiff(
            input: FloatTensor<Self>,
            #[extension_type] v_init: OptionalVInit<Self>,
            config: LifConfig,
        ) -> FloatTensor<Self>;
    }

    #[cfg(feature = "cpu")]
    fn flex_to_f32_vec(tensor: FloatTensor<Flex>) -> Vec<f32> {
        let data = tensor.into_data();
        if data.dtype() == DType::F32 {
            data.try_to_vec::<f32>()
                .expect("Flex F32 tensor must convert to Vec<f32>")
        } else {
            data.convert::<f32>()
                .try_to_vec::<f32>()
                .expect("Flex float tensor must convert to Vec<f32>")
        }
    }

    #[cfg(feature = "cpu")]
    fn flex_from_f32_with_dtype(
        values: Vec<f32>,
        shape: impl Into<Shape>,
        device: &<FloatTensor<Flex> as TensorMetadata>::Device,
        dtype: FloatDType,
    ) -> FloatTensor<Flex> {
        let data = TensorData::new(values, shape);
        let data = match dtype {
            FloatDType::F32 | FloatDType::Flex32 => data,
            FloatDType::BF16 => data.convert::<bf16>(),
            FloatDType::F16 => data.convert::<f16>(),
            FloatDType::F64 => data.convert::<f64>(),
        };
        Flex::float_from_data(data, device)
    }

    #[cfg(feature = "cpu")]
    impl FusedLifBackend for Flex {
        fn lif_forward_raw(
            input: FloatTensor<Self>,
            v_init: OptionalVInit<Self>,
            config: LifConfig,
        ) -> FusedLifForwardTensors<Self> {
            let [batch, seq_len, channels] = input.shape().dims();
            let device = input.device();
            let out_dtype: FloatDType = input.dtype().into();

            let input_vec = flex_to_f32_vec(input);
            let v_init_vec = match v_init {
                OptionalVInit::Some(v) => Some(flex_to_f32_vec(v)),
                OptionalVInit::None => None,
            };

            let out = lif_forward_cpu(
                &input_vec,
                v_init_vec.as_deref(),
                batch,
                seq_len,
                channels,
                &config,
            );

            FusedLifForwardTensors {
                spikes: flex_from_f32_with_dtype(
                    out.spikes,
                    [batch, seq_len, channels],
                    &device,
                    out_dtype,
                ),
                v_pre: flex_from_f32_with_dtype(
                    out.v_pre,
                    [batch, seq_len, channels],
                    &device,
                    out_dtype,
                ),
                v_final: flex_from_f32_with_dtype(
                    out.v_final,
                    [batch, channels],
                    &device,
                    out_dtype,
                ),
            }
        }

        fn lif_backward_raw(
            grad_spikes: FloatTensor<Self>,
            v_pre: FloatTensor<Self>,
            config: LifConfig,
        ) -> (FloatTensor<Self>, FloatTensor<Self>) {
            let [batch, seq_len, channels] = v_pre.shape().dims();
            let device = v_pre.device();
            let out_dtype: FloatDType = v_pre.dtype().into();

            let gs_vec = flex_to_f32_vec(grad_spikes);
            let vp_vec = flex_to_f32_vec(v_pre);

            let out = lif_backward_cpu(&gs_vec, &vp_vec, None, batch, seq_len, channels, &config);

            (
                flex_from_f32_with_dtype(
                    out.grad_input,
                    [batch, seq_len, channels],
                    &device,
                    out_dtype,
                ),
                flex_from_f32_with_dtype(out.grad_v_init, [batch, channels], &device, out_dtype),
            )
        }

        fn lif_forward_seq_autodiff(
            input: FloatTensor<Self>,
            v_init: OptionalVInit<Self>,
            config: LifConfig,
        ) -> FloatTensor<Self> {
            Self::lif_forward_raw(input, v_init, config).spikes
        }
    }

    #[cfg(any(feature = "cuda", feature = "vulkan", feature = "metal"))]
    #[inline]
    fn resolve_cube_io_dtype(dtype: DType) -> FloatDType {
        match dtype {
            DType::BF16 => FloatDType::BF16,
            DType::F16 => FloatDType::F16,
            _ => FloatDType::F32,
        }
    }

    #[cfg(any(feature = "cuda", feature = "vulkan", feature = "metal"))]
    fn ensure_contiguous_cube(
        tensor: FloatTensor<Cube>,
        target_dtype: FloatDType,
    ) -> FloatTensor<Cube> {
        let target_dt = DType::from(target_dtype);
        let tensor = if tensor.dtype == target_dt {
            tensor
        } else {
            Cube::float_cast(tensor, target_dtype)
        };
        if tensor.is_contiguous() {
            tensor
        } else {
            // Reshaping a non-contiguous tensor to 1D forces Burn's GPU `into_contiguous` kernel;
            // reshaping back to `orig_shape` is a metadata-only contiguous view with zero host sync.
            let orig_shape = tensor.shape();
            let total = orig_shape.num_elements();
            let flat = Cube::float_reshape(tensor, Shape::new([total]));
            Cube::float_reshape(flat, orig_shape)
        }
    }

    #[cfg(any(feature = "cuda", feature = "vulkan", feature = "metal"))]
    fn cube_tensor_from_handle(
        client: Client,
        device: burn::backend::CubeDevice,
        shape: Shape,
        handle: Handle,
        dtype: FloatDType,
    ) -> FloatTensor<Cube> {
        <FloatTensor<Cube>>::new_contiguous(client, device, shape, handle, DType::from(dtype))
    }

    #[cfg(any(feature = "cuda", feature = "vulkan", feature = "metal"))]
    impl FusedLifBackend for Cube {
        fn lif_forward_raw(
            input: FloatTensor<Self>,
            v_init: OptionalVInit<Self>,
            config: LifConfig,
        ) -> FusedLifForwardTensors<Self> {
            let io_dtype = resolve_cube_io_dtype(input.dtype);
            let input = ensure_contiguous_cube(input, io_dtype);
            let [batch, seq_len, channels] = input.shape().dims();

            let client = input.client.clone();
            let device = input.device.clone();

            if seq_len == 0 || batch == 0 || channels == 0 {
                let spikes =
                    Cube::float_empty(Shape::new([batch, seq_len, channels]), &device, io_dtype);
                let v_pre =
                    Cube::float_empty(Shape::new([batch, seq_len, channels]), &device, io_dtype);
                let v_final = match v_init {
                    OptionalVInit::Some(vi) => ensure_contiguous_cube(vi, io_dtype),
                    OptionalVInit::None => {
                        Cube::float_zeros(Shape::new([batch, channels]), &device, io_dtype)
                    }
                };
                return FusedLifForwardTensors {
                    spikes,
                    v_pre,
                    v_final,
                };
            }

            let v_init_handle = match v_init {
                OptionalVInit::Some(vi) => Some(ensure_contiguous_cube(vi, io_dtype).handle),
                OptionalVInit::None => None,
            };

            let handles = match io_dtype {
                FloatDType::BF16 => launch_lif_forward_typed::<bf16>(
                    &client,
                    input.handle,
                    v_init_handle,
                    batch,
                    seq_len,
                    channels,
                    &config,
                ),
                FloatDType::F16 => launch_lif_forward_typed::<f16>(
                    &client,
                    input.handle,
                    v_init_handle,
                    batch,
                    seq_len,
                    channels,
                    &config,
                ),
                _ => launch_lif_forward_typed::<f32>(
                    &client,
                    input.handle,
                    v_init_handle,
                    batch,
                    seq_len,
                    channels,
                    &config,
                ),
            };

            FusedLifForwardTensors {
                spikes: cube_tensor_from_handle(
                    client.clone(),
                    device.clone(),
                    Shape::new([batch, seq_len, channels]),
                    handles.spikes,
                    io_dtype,
                ),
                v_pre: cube_tensor_from_handle(
                    client.clone(),
                    device.clone(),
                    Shape::new([batch, seq_len, channels]),
                    handles.v_pre,
                    io_dtype,
                ),
                v_final: cube_tensor_from_handle(
                    client,
                    device,
                    Shape::new([batch, channels]),
                    handles.v_final,
                    io_dtype,
                ),
            }
        }

        fn lif_backward_raw(
            grad_spikes: FloatTensor<Self>,
            v_pre: FloatTensor<Self>,
            config: LifConfig,
        ) -> (FloatTensor<Self>, FloatTensor<Self>) {
            let io_dtype = resolve_cube_io_dtype(v_pre.dtype);
            let grad_spikes = ensure_contiguous_cube(grad_spikes, io_dtype);
            let v_pre = ensure_contiguous_cube(v_pre, io_dtype);
            let [batch, seq_len, channels] = v_pre.shape().dims();

            let client = v_pre.client.clone();
            let device = v_pre.device.clone();

            if seq_len == 0 || batch == 0 || channels == 0 {
                return (
                    Cube::float_empty(Shape::new([batch, seq_len, channels]), &device, io_dtype),
                    Cube::float_empty(Shape::new([batch, channels]), &device, io_dtype),
                );
            }

            let handles = match io_dtype {
                FloatDType::BF16 => launch_lif_backward_typed::<bf16>(
                    &client,
                    grad_spikes.handle,
                    v_pre.handle,
                    None,
                    batch,
                    seq_len,
                    channels,
                    &config,
                ),
                FloatDType::F16 => launch_lif_backward_typed::<f16>(
                    &client,
                    grad_spikes.handle,
                    v_pre.handle,
                    None,
                    batch,
                    seq_len,
                    channels,
                    &config,
                ),
                _ => launch_lif_backward_typed::<f32>(
                    &client,
                    grad_spikes.handle,
                    v_pre.handle,
                    None,
                    batch,
                    seq_len,
                    channels,
                    &config,
                ),
            };

            (
                cube_tensor_from_handle(
                    client.clone(),
                    device.clone(),
                    Shape::new([batch, seq_len, channels]),
                    handles.grad_input,
                    io_dtype,
                ),
                cube_tensor_from_handle(
                    client,
                    device,
                    Shape::new([batch, channels]),
                    handles.grad_v_init,
                    io_dtype,
                ),
            )
        }

        fn lif_forward_seq_autodiff(
            input: FloatTensor<Self>,
            v_init: OptionalVInit<Self>,
            config: LifConfig,
        ) -> FloatTensor<Self> {
            Self::lif_forward_raw(input, v_init, config).spikes
        }
    }

    #[inline]
    fn match_grad_dtype<B: Backend>(grad: FloatTensor<B>, target: FloatDType) -> FloatTensor<B> {
        if grad.dtype() == DType::from(target) {
            grad
        } else {
            B::float_cast(grad, target)
        }
    }

    #[derive(Debug)]
    struct FusedLifBackward1;

    impl<B: Backend + FusedLifBackend> Backward<B, 1> for FusedLifBackward1 {
        type State = (FloatTensor<B>, LifConfig, FloatDType);

        fn backward(
            self,
            ops: Ops<Self::State, 1>,
            grads: &mut Gradients,
            _checkpointer: &mut Checkpointer,
        ) {
            let [node_input] = ops.parents;
            let grad_spikes = grads.consume::<B>(&ops.node);
            let (v_pre, config, input_dtype) = ops.state;

            if let Some(node) = node_input {
                let (grad_input, _grad_v_init) = B::lif_backward_raw(grad_spikes, v_pre, config);
                grads.register::<B>(node.id, match_grad_dtype::<B>(grad_input, input_dtype));
            }
        }
    }

    #[derive(Debug)]
    struct FusedLifBackward2;

    impl<B: Backend + FusedLifBackend> Backward<B, 2> for FusedLifBackward2 {
        type State = (FloatTensor<B>, LifConfig, FloatDType, FloatDType);

        fn backward(
            self,
            ops: Ops<Self::State, 2>,
            grads: &mut Gradients,
            _checkpointer: &mut Checkpointer,
        ) {
            let [node_input, node_v_init] = ops.parents;
            let grad_spikes = grads.consume::<B>(&ops.node);
            let (v_pre, config, input_dtype, v_init_dtype) = ops.state;

            let (grad_input, grad_v_init) = B::lif_backward_raw(grad_spikes, v_pre, config);
            if let Some(node) = node_input {
                grads.register::<B>(node.id, match_grad_dtype::<B>(grad_input, input_dtype));
            }
            if let Some(node) = node_v_init {
                grads.register::<B>(node.id, match_grad_dtype::<B>(grad_v_init, v_init_dtype));
            }
        }
    }

    impl<B: Backend + FusedLifBackend, C: CheckpointStrategy> FusedLifBackend for Autodiff<B, C> {
        fn lif_forward_raw(
            input: FloatTensor<Self>,
            v_init: OptionalVInit<Self>,
            config: LifConfig,
        ) -> FusedLifForwardTensors<Self> {
            let v_init_inner = match v_init {
                OptionalVInit::Some(v) => OptionalVInit::Some(v.into_primitive()),
                OptionalVInit::None => OptionalVInit::None,
            };
            let out = B::lif_forward_raw(input.into_primitive(), v_init_inner, config);
            FusedLifForwardTensors {
                spikes: Self::from_inner(out.spikes),
                v_pre: Self::from_inner(out.v_pre),
                v_final: Self::from_inner(out.v_final),
            }
        }

        fn lif_backward_raw(
            grad_spikes: FloatTensor<Self>,
            v_pre: FloatTensor<Self>,
            config: LifConfig,
        ) -> (FloatTensor<Self>, FloatTensor<Self>) {
            let (gi, gvi) = B::lif_backward_raw(
                grad_spikes.into_primitive(),
                v_pre.into_primitive(),
                config,
            );
            (Self::from_inner(gi), Self::from_inner(gvi))
        }

        fn lif_forward_seq_autodiff(
            input: FloatTensor<Self>,
            v_init: OptionalVInit<Self>,
            config: LifConfig,
        ) -> FloatTensor<Self> {
            let input_dtype: FloatDType = input.dtype().into();
            match v_init {
                OptionalVInit::None => {
                    match FusedLifBackward1
                        .prepare::<C>([input.node()])
                        .compute_bound()
                        .stateful()
                    {
                        OpsKind::Tracked(prep) => {
                            let out = B::lif_forward_raw(
                                input.into_primitive(),
                                OptionalVInit::None,
                                config.clone(),
                            );
                            prep.finish((out.v_pre, config, input_dtype), out.spikes)
                        }
                        OpsKind::UnTracked(prep) => {
                            let out = B::lif_forward_raw(
                                input.into_primitive(),
                                OptionalVInit::None,
                                config,
                            );
                            prep.finish(out.spikes)
                        }
                    }
                }
                OptionalVInit::Some(vi) => {
                    let v_init_dtype: FloatDType = vi.dtype().into();
                    match FusedLifBackward2
                        .prepare::<C>([input.node(), vi.node()])
                        .compute_bound()
                        .stateful()
                    {
                        OpsKind::Tracked(prep) => {
                            let out = B::lif_forward_raw(
                                input.into_primitive(),
                                OptionalVInit::Some(vi.into_primitive()),
                                config.clone(),
                            );
                            prep.finish(
                                (out.v_pre, config, input_dtype, v_init_dtype),
                                out.spikes,
                            )
                        }
                        OpsKind::UnTracked(prep) => {
                            let out = B::lif_forward_raw(
                                input.into_primitive(),
                                OptionalVInit::Some(vi.into_primitive()),
                                config,
                            );
                            prep.finish(out.spikes)
                        }
                    }
                }
            }
        }
    }

    pub(crate) fn fused_lif_forward_seq_impl(
        input: BurnTensor<3>,
        v_init: Option<BurnTensor<2>>,
        config: &LifConfig,
    ) -> BurnTensor<3> {
        config.validate();
        let v_init_ext = match v_init {
            Some(v) => OptionalVInit::Some(v.into_dispatch()),
            None => OptionalVInit::None,
        };
        let out = <Dispatch as FusedLifBackend>::lif_forward_seq_autodiff(
            input.into_dispatch(),
            v_init_ext,
            config.clone(),
        );
        BurnTensor::<3>::from_dispatch(out)
    }

    pub(crate) fn fused_lif_forward_with_state_impl(
        input: BurnTensor<3>,
        v_init: Option<BurnTensor<2>>,
        config: &LifConfig,
    ) -> (BurnTensor<3>, BurnTensor<3>, BurnTensor<2>) {
        config.validate();
        let v_init_ext = match v_init {
            Some(v) => OptionalVInit::Some(v.into_dispatch()),
            None => OptionalVInit::None,
        };
        let out = <Dispatch as FusedLifBackend>::lif_forward_raw(
            input.into_dispatch(),
            v_init_ext,
            config.clone(),
        );
        (
            BurnTensor::<3>::from_dispatch(out.spikes),
            BurnTensor::<3>::from_dispatch(out.v_pre),
            BurnTensor::<2>::from_dispatch(out.v_final),
        )
    }
}

/// Zero-copy Burn `Tensor<3>` drop-in replacement for `snn_core::lif_forward_seq`.
///
/// - On GPU (`cuda`, `vulkan`, `metal`): runs the single-launch CubeCL fused LIF forward kernel
///   directly on GPU tensor memory, and when called on an `.autodiff()` device, registers the
///   single-launch CubeCL fused reverse-time surrogate BPTT kernel as the custom `Backward` pass.
/// - On CPU (`flex`): runs the fused CPU forward/backward implementation transparently.
pub fn fused_lif_forward_seq(input: BurnTensor<3>, config: &LifConfig) -> BurnTensor<3> {
    burn_bridge::fused_lif_forward_seq_impl(input, None, config)
}

/// Zero-copy Burn `Tensor<3>` fused LIF forward with explicit initial membrane state `v_init`.
///
/// Returns `spikes [B, T, C]` with full autodiff gradients wrt both `input` and `v_init`.
pub fn fused_lif_forward_seq_with_init(
    input: BurnTensor<3>,
    v_init: Option<BurnTensor<2>>,
    config: &LifConfig,
) -> BurnTensor<3> {
    burn_bridge::fused_lif_forward_seq_impl(input, v_init, config)
}

/// Inference / diagnostics helper returning `(spikes [B, T, C], v_pre [B, T, C], v_final [B, C])`
/// from a single fused kernel launch (non-differentiable raw forward).
pub fn fused_lif_forward_with_vpre(
    input: BurnTensor<3>,
    v_init: Option<BurnTensor<2>>,
    config: &LifConfig,
) -> (BurnTensor<3>, BurnTensor<3>, BurnTensor<2>) {
    burn_bridge::fused_lif_forward_with_state_impl(input, v_init, config)
}

/// Inference helper matching `snn_core::lif_forward_seq_with_state` signature, returning
/// `LifSeqOutput { spikes, v_final }` from a single fused kernel launch.
pub fn fused_lif_forward_seq_with_state(
    input: BurnTensor<3>,
    v_init: Option<BurnTensor<2>>,
    config: &LifConfig,
) -> LifSeqOutput {
    let (spikes, _v_pre, v_final) =
        burn_bridge::fused_lif_forward_with_state_impl(input, v_init, config);
    LifSeqOutput { spikes, v_final }
}
