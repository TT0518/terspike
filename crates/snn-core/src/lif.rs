//! Token-as-Time Leaky Integrate-and-Fire (LIF) neuron dynamics and FastSigmoid STE.
//!
//! Implements Section 2.1 of `design_snn_bitnet_v2.md`:
//! - Membrane update: `V_t = beta * V_{t-1} + I_t`
//! - Firing (forward):
//!   - Unipolar (`bipolar == false`, default):
//!     - Binary (`max_spike_level == 1`): `S_t = H(V_t - V_th) in {0, 1}`
//!     - ISN (`max_spike_level > 1`): `S_t = clamp(floor(V_t / V_th), 0, D)`
//!   - Bipolar (`bipolar == true`):
//!     - Binary (`max_spike_level == 1`): `S_t = H(V_t - V_th) - H(-V_t - V_th) in {-1, 0, +1}`
//!     - ISN (`max_spike_level > 1`):
//!       `S_t = clamp(floor(V_t / V_th), 0, D) - clamp(floor(-V_t / V_th), 0, D) in [-D, +D]`
//! - Reset:
//!   - Soft reset (`hard_reset == false`, default): `V_t <- V_t - S_t * V_th`
//!   - Hard reset (`hard_reset == true`):
//!     - Unipolar: `V_t <- V_t * (1 - clamp(S_t, 0, 1))`
//!     - Bipolar: `V_t <- V_t * (1 - clamp(|S_t|, 0, 1))`
//! - Surrogate gradient (FastSigmoid STE):
//!   - Unipolar: `x = V_t - V_th`, `S_soft = 0.5 * (x / (1 + alpha * |x|) + 1)`
//!   - Bipolar: `S_soft = fast_sigmoid(V_t - V_th) - fast_sigmoid(-V_t - V_th)` (summed over `k = 1..=D` for ISN)
//!   - `S_ste = detach(S_hard) + (S_soft - detach(S_soft))`

use burn::prelude::*;
use serde::{Deserialize, Serialize};

/// Configuration for a Token-as-Time Leaky Integrate-and-Fire (LIF) neuron.
///
/// When stored inside a `#[derive(Module)]` struct in Burn 0.22.1, annotate the
/// field with `#[module(skip)]`.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct LifConfig {
    /// Membrane leak / decay factor `beta` (typically in `(0, 1]`).
    pub beta: f32,
    /// Firing threshold `V_th` (must be strictly positive).
    pub v_th: f32,
    /// FastSigmoid surrogate gradient sharpness `alpha` (must be non-negative).
    pub surrogate_alpha: f32,
    /// Reset mode:
    /// - `false` (default): soft reset `V <- V - S * V_th`
    /// - `true`: hard reset `V <- V * (1 - S)` (for ISN, `V * (1 - clamp(S, 0, 1))`)
    pub hard_reset: bool,
    /// Maximum integer spike level `D`:
    /// - `1` (default): binary spiking mode `S in {0, 1}` (or `{-1, 0, +1}` when `bipolar == true`)
    /// - `> 1`: Integer Spiking Neuron (ISN) mode `S in {0, ..., D}` (or `{-D, ..., +D}` when `bipolar == true`)
    pub max_spike_level: u32,
    /// Bipolar spike mode:
    /// - `false` (default): unipolar spikes `{0, 1}` (or `[0, D]` for ISN)
    /// - `true`: symmetric bipolar spikes `{-1, 0, +1}` (or `[-D, +D]` for ISN)
    #[serde(default)]
    pub bipolar: bool,
}

impl Default for LifConfig {
    fn default() -> Self {
        Self {
            beta: 0.5,
            v_th: 1.0,
            surrogate_alpha: 10.0,
            hard_reset: false,
            max_spike_level: 1,
            bipolar: false,
        }
    }
}

impl LifConfig {
    /// Creates a binary unipolar soft-reset LIF configuration with the given parameters.
    pub fn new(beta: f32, v_th: f32, surrogate_alpha: f32) -> Self {
        Self {
            beta,
            v_th,
            surrogate_alpha,
            hard_reset: false,
            max_spike_level: 1,
            bipolar: false,
        }
    }

    /// Sets soft (`false`) vs. hard (`true`) reset mode.
    pub fn with_hard_reset(mut self, hard_reset: bool) -> Self {
        self.hard_reset = hard_reset;
        self
    }

    /// Sets the maximum integer spike level `D` (`1` = binary, `> 1` = ISN).
    pub fn with_max_spike_level(mut self, max_spike_level: u32) -> Self {
        self.max_spike_level = max_spike_level;
        self
    }

    /// Sets unipolar (`false`, default) vs. bipolar (`true`) spike mode.
    pub fn with_bipolar(mut self, bipolar: bool) -> Self {
        self.bipolar = bipolar;
        self
    }

    /// Validates configuration invariants.
    ///
    /// # Panics
    ///
    /// Panics if `v_th <= 0.0`, `surrogate_alpha < 0.0`, or `max_spike_level == 0`.
    pub fn validate(&self) {
        assert!(
            self.v_th > 0.0 && self.v_th.is_finite(),
            "LifConfig::v_th must be finite and > 0, got {}",
            self.v_th
        );
        assert!(
            self.surrogate_alpha >= 0.0 && self.surrogate_alpha.is_finite(),
            "LifConfig::surrogate_alpha must be finite and >= 0, got {}",
            self.surrogate_alpha
        );
        assert!(
            self.max_spike_level >= 1,
            "LifConfig::max_spike_level must be >= 1, got {}",
            self.max_spike_level
        );
    }
}

/// Output of sequence-level Token-as-Time LIF evaluation.
#[derive(Clone, Debug)]
pub struct LifSeqOutput {
    /// Spike tensor of shape `[B, T, C]`.
    pub spikes: Tensor<3>,
    /// Final post-reset membrane potential of shape `[B, C]`.
    pub v_final: Tensor<2>,
}

/// FastSigmoid surrogate activation: `0.5 * (x / (1 + alpha * |x|) + 1)`.
#[inline]
fn fast_sigmoid<const D: usize>(x: Tensor<D>, alpha: f32) -> Tensor<D> {
    let denom = x.clone().abs() * alpha + 1.0;
    (x / denom + 1.0) * 0.5
}

/// Applies the spiking threshold with a FastSigmoid Straight-Through Estimator (STE).
///
/// - When `config.bipolar == false` (unipolar, default):
///   - Binary (`max_spike_level == 1`):
///     - Forward: `S_hard = H(V - V_th) in {0, 1}` (fires when `V >= V_th`).
///     - Backward: `dS / dV = 1 / (2 * (1 + alpha * |V - V_th|)^2)`.
///   - ISN (`max_spike_level > 1`):
///     - Forward: `S_hard = clamp(floor(V / V_th), 0, D)`.
///     - Backward: sum of FastSigmoid derivatives centered at thresholds `k * V_th` for `k = 1..=D`.
/// - When `config.bipolar == true` (symmetric bipolar):
///   - Binary (`max_spike_level == 1`):
///     - Forward: `S_hard = H(V - V_th) - H(-V - V_th) in {-1, 0, +1}`.
///     - Backward: `dS / dV = 0.5 / (1 + alpha * |V - V_th|)^2 + 0.5 / (1 + alpha * |V + V_th|)^2`.
///   - ISN (`max_spike_level > 1`):
///     - Forward: `S_hard = clamp(floor(V / V_th), 0, D) - clamp(floor(-V / V_th), 0, D) in [-D, +D]`.
///     - Backward: sum over `k = 1..=D` of symmetric FastSigmoid derivatives at `+k * V_th` and `-k * V_th`.
pub fn surrogate_spike_ste<const D: usize>(v: Tensor<D>, config: &LifConfig) -> Tensor<D> {
    config.validate();

    if config.bipolar {
        if config.max_spike_level == 1 {
            let x_pos = v.clone() - config.v_th;
            let x_neg = v.neg() - config.v_th;
            let s_pos = x_pos.clone().greater_equal_elem(0.0).float();
            let s_neg = x_neg.clone().greater_equal_elem(0.0).float();
            let s_hard = (s_pos - s_neg).detach();
            let s_soft = fast_sigmoid(x_pos, config.surrogate_alpha)
                - fast_sigmoid(x_neg, config.surrogate_alpha);
            s_hard + (s_soft.clone() - s_soft.detach())
        } else {
            let max_level = config.max_spike_level as f32;
            let neg_v = v.clone().neg();
            let s_pos = (v.clone() / config.v_th).floor().clamp(0.0, max_level);
            let s_neg = (neg_v.clone() / config.v_th).floor().clamp(0.0, max_level);
            let s_hard = (s_pos - s_neg).detach();

            let mut s_soft = fast_sigmoid(v.clone() - config.v_th, config.surrogate_alpha)
                - fast_sigmoid(neg_v.clone() - config.v_th, config.surrogate_alpha);
            for k in 2..=config.max_spike_level {
                let threshold = (k as f32) * config.v_th;
                s_soft = s_soft
                    + fast_sigmoid(v.clone() - threshold, config.surrogate_alpha)
                    - fast_sigmoid(neg_v.clone() - threshold, config.surrogate_alpha);
            }
            s_hard + (s_soft.clone() - s_soft.detach())
        }
    } else if config.max_spike_level == 1 {
        let x = v - config.v_th;
        let s_hard = x.clone().greater_equal_elem(0.0).float().detach();
        let s_soft = fast_sigmoid(x, config.surrogate_alpha);
        s_hard + (s_soft.clone() - s_soft.detach())
    } else {
        let max_level = config.max_spike_level as f32;
        let s_hard = (v.clone() / config.v_th)
            .floor()
            .clamp(0.0, max_level)
            .detach();

        let mut s_soft = fast_sigmoid(v.clone() - config.v_th, config.surrogate_alpha);
        for k in 2..=config.max_spike_level {
            let threshold = (k as f32) * config.v_th;
            s_soft = s_soft + fast_sigmoid(v.clone() - threshold, config.surrogate_alpha);
        }
        s_hard + (s_soft.clone() - s_soft.detach())
    }
}

/// Single-step Token-as-Time LIF update over `[B, C]` for `O(1)`-memory inference.
///
/// Computes:
/// 1. `V_t = beta * V_{t-1} + I_t`
/// 2. `S_t = surrogate_spike_ste(V_t, config)`
/// 3. Reset:
///    - Soft (`!hard_reset`): `V_next = V_t - S_t * V_th`
///    - Hard (`hard_reset`):
///      - Unipolar: `V_next = V_t * (1 - clamp(S_t, 0, 1))`
///      - Bipolar: `V_next = V_t * (1 - clamp(|S_t|, 0, 1))`
///
/// Returns `(spikes, v_next)`, each of shape `[B, C]`.
pub fn lif_step(
    input: Tensor<2>,
    v_prev: Tensor<2>,
    config: &LifConfig,
) -> (Tensor<2>, Tensor<2>) {
    config.validate();

    let v = v_prev * config.beta + input;
    let spikes = surrogate_spike_ste(v.clone(), config);
    let v_next = if config.hard_reset {
        if config.bipolar {
            let fired = spikes.clone().abs().clamp(0.0, 1.0);
            v * (fired.neg() + 1.0)
        } else if config.max_spike_level == 1 {
            v * (spikes.clone().neg() + 1.0)
        } else {
            let fired = spikes.clone().clamp(0.0, 1.0);
            v * (fired.neg() + 1.0)
        }
    } else {
        v - spikes.clone() * config.v_th
    };

    (spikes, v_next)
}

/// Sequence-level Token-as-Time LIF forward pass over `[B, T, C]`, returning both
/// spike sequence `[B, T, C]` and final membrane potential `[B, C]`.
///
/// If `v_init` is `None`, the membrane potential starts at zeros on `input.device()`.
/// No host synchronization occurs during this call.
pub fn lif_forward_seq_with_state(
    input: Tensor<3>,
    v_init: Option<Tensor<2>>,
    config: &LifConfig,
) -> LifSeqOutput {
    config.validate();

    let [batch, seq_len, channels] = input.dims();
    let device = input.device();
    let mut v = v_init.unwrap_or_else(|| Tensor::zeros([batch, channels], &device));

    if seq_len == 0 {
        return LifSeqOutput {
            spikes: Tensor::zeros([batch, 0, channels], &device),
            v_final: v,
        };
    }

    let mut step_spikes = Vec::with_capacity(seq_len);
    for t in 0..seq_len {
        let x_t: Tensor<2> = input
            .clone()
            .slice([0..batch, t..t + 1, 0..channels])
            .squeeze_dim::<2>(1);
        let (s_t, v_next) = lif_step(x_t, v, config);
        v = v_next;
        step_spikes.push(s_t);
    }

    let spikes = Tensor::stack::<3>(step_spikes, 1);
    LifSeqOutput { spikes, v_final: v }
}

/// Sequence-level Token-as-Time LIF forward pass over `[B, T, C]` starting from zero
/// membrane potential, returning spike tensor `[B, T, C]`.
pub fn lif_forward_seq(input: Tensor<3>, config: &LifConfig) -> Tensor<3> {
    lif_forward_seq_with_state(input, None, config).spikes
}
