//! Combined sparsity and Synaptic Operations (SOPs) evaluation metrics.
//!
//! Implements Section 2.5 of `design_snn_bitnet_v2.md`:
//! - Spike firing rate: `r_spike = mean(|S| > 0)` (counts both `+` and `-` spikes in bipolar mode)
//! - Weight zero ratio: `w_zero = mean(W_q == 0)`
//! - Effective active synapse rate: `eff_ops = r_spike * (1 - w_zero)`

use burn::prelude::*;
use serde::{Deserialize, Serialize};

/// Computes the spike firing rate `r_spike = mean(|S| > 0)` as an on-device scalar tensor `[1]`.
///
/// Works for binary (`S in {0, 1}`), ISN (`S in {0, ..., D}`), bipolar (`S in {-1, 0, +1}`),
/// and bipolar ISN (`S in {-D, ..., +D}`) spikes, preserving exact behavior for non-negative spikes.
pub fn firing_rate_tensor<const D: usize>(spikes: &Tensor<D>) -> Tensor<1> {
    spikes
        .clone()
        .detach()
        .abs()
        .greater_elem(0.0)
        .float()
        .mean()
}

/// Computes the spike firing rate `r_spike = mean(|S| > 0)` as an `f32` scalar on host.
pub fn firing_rate<const D: usize>(spikes: &Tensor<D>) -> f32 {
    firing_rate_tensor(spikes).into_scalar::<f32>()
}

/// Computes the mean spike magnitude `mean(S)` as an `f32` scalar on host.
///
/// Identical to [`firing_rate`] in binary mode (`D == 1`); reflects average integer
/// spike count in ISN mode (`D > 1`).
pub fn mean_spike_level<const D: usize>(spikes: &Tensor<D>) -> f32 {
    spikes.clone().detach().mean().into_scalar::<f32>()
}

/// Computes the quantized weight zero ratio `w_zero = mean(W_q == 0)` as an on-device tensor `[1]`.
pub fn weight_zero_ratio_tensor<const D: usize>(w_q: &Tensor<D>) -> Tensor<1> {
    w_q.clone().detach().equal_elem(0.0).float().mean()
}

/// Computes the quantized weight zero ratio `w_zero = mean(W_q == 0)` as an `f32` scalar on host.
pub fn weight_zero_ratio<const D: usize>(w_q: &Tensor<D>) -> f32 {
    weight_zero_ratio_tensor(w_q).into_scalar::<f32>()
}

/// Computes the effective active synapse rate `eff_ops = r_spike * (1 - w_zero)`.
#[inline]
pub fn effective_synapse_rate(r_spike: f32, w_zero: f32) -> f32 {
    (r_spike * (1.0 - w_zero)).clamp(0.0, 1.0)
}

/// Estimates active Synaptic Operations (SOPs) given dense synapse count, firing rate,
/// and ternary weight zero ratio: `dense_synapses * r_spike * (1 - w_zero)`.
#[inline]
pub fn estimate_sops(dense_synapses: u64, r_spike: f32, w_zero: f32) -> f64 {
    (dense_synapses as f64) * (effective_synapse_rate(r_spike, w_zero) as f64)
}

/// Summary of combined activation (spike) and weight (ternary) sparsity.
#[derive(Clone, Copy, Debug, PartialEq, Serialize, Deserialize)]
pub struct SparsityMetrics {
    /// Spike firing rate `r_spike = mean(|S| > 0)` in `[0, 1]`.
    pub r_spike: f32,
    /// Weight zero ratio `w_zero = mean(W_q == 0)` in `[0, 1]`.
    pub w_zero: f32,
    /// Effective active synapse rate `eff_ops = r_spike * (1 - w_zero)` in `[0, 1]`.
    pub eff_ops: f32,
}

impl SparsityMetrics {
    /// Constructs metrics from scalar `r_spike` and `w_zero`.
    pub fn new(r_spike: f32, w_zero: f32) -> Self {
        let r_spike = r_spike.clamp(0.0, 1.0);
        let w_zero = w_zero.clamp(0.0, 1.0);
        Self {
            r_spike,
            w_zero,
            eff_ops: effective_synapse_rate(r_spike, w_zero),
        }
    }

    /// Computes metrics directly from spike and quantized-weight tensors.
    pub fn from_tensors<const DS: usize, const DW: usize>(
        spikes: &Tensor<DS>,
        w_q: &Tensor<DW>,
    ) -> Self {
        Self::new(firing_rate(spikes), weight_zero_ratio(w_q))
    }

    /// Returns the fraction of silent neurons `1 - r_spike`.
    #[inline]
    pub fn spike_sparsity(&self) -> f32 {
        (1.0 - self.r_spike).clamp(0.0, 1.0)
    }

    /// Returns the theoretical operation reduction factor `1 / eff_ops`.
    #[inline]
    pub fn op_reduction_factor(&self) -> f32 {
        if self.eff_ops > 0.0 {
            1.0 / self.eff_ops
        } else {
            f32::INFINITY
        }
    }

    /// Returns expected active SOPs for a layer or model with `dense_synapses` MACs.
    #[inline]
    pub fn effective_sops(&self, dense_synapses: u64) -> f64 {
        (dense_synapses as f64) * (self.eff_ops as f64)
    }
}

/// Synaptic Operations (SOPs) report comparing dense MACs against multiplication-free active SOPs.
#[derive(Clone, Copy, Debug, PartialEq, Serialize, Deserialize)]
pub struct SopsReport {
    /// Equivalent dense multiply-accumulate operations.
    pub dense_ops: u64,
    /// Active multiplication-free add/sub synaptic operations (`dense_ops * eff_ops`).
    pub active_sops: f64,
    /// Underlying combined sparsity metrics.
    pub metrics: SparsityMetrics,
}

impl SopsReport {
    /// Computes an [`SopsReport`] from dense synapse count and measured sparsity rates.
    pub fn compute(dense_ops: u64, r_spike: f32, w_zero: f32) -> Self {
        let metrics = SparsityMetrics::new(r_spike, w_zero);
        let active_sops = metrics.effective_sops(dense_ops);
        Self {
            dense_ops,
            active_sops,
            metrics,
        }
    }

    /// Returns the theoretical operation reduction factor (`dense_ops / active_sops`).
    #[inline]
    pub fn reduction_factor(&self) -> f32 {
        self.metrics.op_reduction_factor()
    }
}
