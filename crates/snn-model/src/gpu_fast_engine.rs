//! GPU-resident event-driven, multiplication-free 2-bit inference engine
//! ([`FastGpuSpikingRwkv`], [`GpuRwkvState`], [`GpuStepProfile`], and [`GpuProfileAccumulator`])
//! for `--gpu-fast`.
//!
//! Owned exclusively by Worker 1 (`@gpu-fast-infer`).
//!
//! ## Architecture Highlights
//! - **Zero KV Cache, Exact `O(1)` Recurrent State**: [`GpuRwkvState`] packs all `n_layers`
//!   recurrent RWKV states, token-shift caches, and LIF membrane potentials into a single flat
//!   device buffer (`901,120 B = 880.0 KiB` on TerSpike v2 500M), enabling single-kernel
//!   in-place `reset()` and single-kernel VRAM-to-VRAM `clone_state()` (`O(1)` independent of
//!   context length).
//! - **Zero Intermediate Host Syncs**: On hardware CubeCL GPUs (`cuda`, `vulkan`, `metal`),
//!   [`FastGpuSpikingRwkv::forward_step`] executes embedding lookup, all `n_layers` of fused
//!   LayerNorm + TokenShift, optional Dynamic Decay LoRA, 2-bit `Int8BitLinear`, fused FP32
//!   RWKV+LIF+Compaction, event-driven 2-bit `SpikeBitLinear`, and FP32/INT8 `lm_head` on-device
//!   with **zero per-token device allocations** and **one single end-of-step host read** retrieving
//!   `[vocab_size]` FP32 logits plus total active spike count.
//! - **Exact Repacked 2-Bit CPU Simulation Fallback (`"cpu-sim"`)**: When built or executed without
//!   an active hardware GPU (e.g. `--features cpu`), [`FastGpuSpikingRwkv::from_packed`] executes
//!   the exact CPU counterparts from `snn_kernels::gpu_fast` over the identical repacked 2-bit and
//!   INT8 buffers so all unit and CLI E2E tests exercise the full pipeline deterministically.

use std::fmt::{self, Write as _};
use std::sync::Mutex;
use std::time::Instant;

use serde::{Deserialize, Serialize};
use snn_kernels::default_gpu_client_with_name;
use snn_kernels::gpu_fast::{
    CMIX_ACT_LIF, CMIX_ACT_RELU_SQ, CMIX_ACT_SILU, GpuFastClient, GpuFastHandle,
    MAX_SHARED_FAST_DIM, can_fuse_ln_tmix_shift_lora, can_fuse_vproj_tmix_shift_lora,
    channel_mix_lif_step_fused_cpu_with_act, gpu_alloc_f32, gpu_alloc_i32, gpu_read_f32,
    gpu_stream_sync, gpu_upload_f32, gpu_upload_u32, int8_bitlinear_2bit_gemv_into_cpu,
    launch_channel_mix_lif_step_fused_act_into, launch_cmix_k_prune_int8_zero_buf_into,
    launch_cmix_k_prune_topk_buf_into, launch_copy_f32_buffer,
    launch_dynamic_decay_lora_fused_into, launch_embed_ln_time_mix_shift_rkv_and_lora_into,
    launch_embed_lookup_and_reset_layer_spikes, launch_int8_bitlinear_gemv_into,
    launch_int8_bitlinear_kr_fused_into, launch_int8_bitlinear_rkv_fused_buf_into,
    launch_layer_norm_1d_into, launch_lm_head_fp32_gemv_into,
    launch_lm_head_fp32_gemv_with_meta_into, launch_lm_head_int8_gemv_with_meta_into,
    launch_ln_and_chan_mix_shift_into, launch_ln_and_chan_mix_shift_kr_into,
    launch_ln_and_time_mix_shift_into, launch_ln_and_time_mix_shift_rkv_into,
    launch_ln_time_mix_shift_rkv_and_lora_into, launch_rwkv_lif_step_fused_into,
    launch_rwkv_lif_step_fused_packed_with_dw_offset_into,
    launch_sigmoid_gate_residual_add_into,
    launch_spike_bitlinear_gated_residual_and_ln_cmix_shift_into,
    launch_spike_bitlinear_gated_residual_and_ln_out_into,
    launch_spike_bitlinear_gated_residual_and_ln_tmix_shift_lora_into,
    launch_spike_bitlinear_gated_residual_into, launch_zero_f32_buffer, lm_head_fp32_gemv_into_cpu,
    lm_head_int8_gemv_into_cpu, pack_int8_rows_warp_coalesced_u32,
    quantize_col_major_linear_rows_int8, quantize_lm_head_rows_int8,
    repack_col_major_2bit_from_bitplanes, repack_row_major_2bit_from_bitplanes,
    rwkv_lif_step_fused_cpu, spike_bitlinear_event_driven_into_cpu,
};

use crate::{
    CmixKPruneConfig, CmixKPruneMode, CpuLayerNorm, CpuLinear, DecayDiagnosticsReport,
    PackedContProj, PackedDynamicDecay, PackedMemoryReport, PackedRwkvLayerState, PackedRwkvState,
    PackedSpikeProj, PackedSpikingRwkv, SpikingRwkvConfig, apply_cmix_k_prune_mask,
    build_decay_diagnostics_report, mix_vec_into, sigmoid_f32,
};

const BYTES_PER_DECIMAL_MB: f64 = 1_000_000.0;
const BYTES_PER_BINARY_MIB: f64 = 1_048_576.0;

// ============================================================================
// 1. GPU 1-Token Step Profiler & Theoretical VRAM Bandwidth Estimator
// ============================================================================

/// Per-token (or mean per-token) breakdown of 1-token `--gpu-fast` inference latency, effective
/// VRAM traffic (`MB/tok`), per-layer firing rates, and token throughput (`tok/s`).
#[derive(Clone, Debug, Default, PartialEq, Serialize, Deserialize)]
pub struct GpuStepProfile {
    /// Kernel launch / command-queue dispatch overhead (host enqueue latency in µs).
    #[serde(default)]
    pub dispatch_us: f64,
    /// Event-driven 2-bit `BitLinear` spike projections (`time_mix.o_proj`, `channel_mix.v_proj`).
    pub spike_bitlinear_us: f64,
    /// On-the-fly INT8 × 2-bit ternary `Int8BitLinear` projections (`r, k, v` and `ch_k, ch_r`,
    /// plus `o_proj`/`v_proj` when `no_spike_ternary == true`).
    pub int8_bitlinear_us: f64,
    /// Sub-breakdown within `int8_bitlinear_us` attributable specifically to `ChannelMix.k_proj`.
    #[serde(default)]
    pub cmix_k_proj_us: f64,
    /// Fused LayerNorm, Token-Shift, optional Dynamic Decay LoRA, FP32 RWKV state & LIF step,
    /// spike compaction, and receptance sigmoid gating.
    pub rwkv_decay_lif_us: f64,
    /// Final `ln_out` and FP32 or INT8 `lm_head` vocabulary projection.
    pub lm_head_us: f64,
    /// `true` when `lm_head` executed in per-row symmetric INT8 mode, `false` for FP32 `lm_head`.
    #[serde(default)]
    pub lm_head_is_int8: bool,
    /// Single end-of-step GPU-to-host logits (+ active spike count) synchronization latency.
    pub host_sync_us: f64,
    /// Final D2H host synchronization / logits readback latency (`== host_sync_us`).
    #[serde(default)]
    pub d2h_sync_us: f64,
    /// Mean measured firing rate per layer (`0..n_layers`, each in `[0.0, 1.0]`).
    #[serde(default)]
    pub layer_fire_rates: Vec<f32>,
    /// Effective theoretical VRAM traffic (Read + Write) in decimal megabytes per token (`bytes / 1e6`).
    pub effective_vram_mb_per_tok: f64,
    /// Live effective VRAM read traffic in decimal megabytes per token (`bytes / 1e6`),
    /// incorporating measured per-layer firing rates and FP32 vs INT8 `lm_head`.
    #[serde(default)]
    pub effective_vram_read_mb_per_tok: f64,
    /// Effective inference throughput in tokens per second (`1e6 / total_us`).
    pub tok_per_sec: f64,
    /// Exact number of GPU kernel launches dispatched per token step.
    #[serde(default)]
    pub kernel_launches: usize,
}

impl GpuStepProfile {
    /// Total per-token latency in microseconds across all 6 disjoint categories
    /// (`dispatch_us + spike_bitlinear_us + int8_bitlinear_us + rwkv_decay_lif_us + lm_head_us + host_sync_us`).
    #[inline]
    pub fn total_us(&self) -> f64 {
        self.dispatch_us
            + self.spike_bitlinear_us
            + self.int8_bitlinear_us
            + self.rwkv_decay_lif_us
            + self.lm_head_us
            + self.host_sync_us
    }

    /// Effective achieved VRAM memory bandwidth in `GB/s` (`MB/tok * tok/s / 1000`).
    #[inline]
    pub fn effective_bandwidth_gb_per_sec(&self) -> f64 {
        (self.effective_vram_mb_per_tok * self.tok_per_sec) / 1_000.0
    }
}

/// Multi-step accumulator for `--profile-gpu` 1-token latency and effective VRAM bandwidth.
#[derive(Clone, Debug, Default, PartialEq, Serialize, Deserialize)]
pub struct GpuProfileAccumulator {
    steps: usize,
    theoretical_vram_bytes_per_tok: u64,
    sum_dynamic_vram_bytes: u128,
    #[serde(default)]
    sum_dynamic_vram_read_bytes: u128,
    #[serde(default)]
    sum_dispatch_us: f64,
    sum_spike_bitlinear_us: f64,
    sum_int8_bitlinear_us: f64,
    #[serde(default)]
    sum_cmix_k_proj_us: f64,
    sum_rwkv_decay_lif_us: f64,
    sum_lm_head_us: f64,
    #[serde(default)]
    lm_head_is_int8: bool,
    sum_host_sync_us: f64,
    #[serde(default)]
    sum_layer_fire_rates: Vec<f64>,
    #[serde(default)]
    sum_kernel_launches: u128,
}

impl GpuProfileAccumulator {
    /// Creates a new [`GpuProfileAccumulator`] configured with `theoretical_vram_bytes_per_tok`
    /// (pass `0` to use the live per-step firing-rate-adjusted byte estimate automatically).
    pub fn new(theoretical_vram_bytes_per_tok: u64) -> Self {
        Self {
            steps: 0,
            theoretical_vram_bytes_per_tok,
            sum_dynamic_vram_bytes: 0,
            sum_dynamic_vram_read_bytes: 0,
            sum_dispatch_us: 0.0,
            sum_spike_bitlinear_us: 0.0,
            sum_int8_bitlinear_us: 0.0,
            sum_cmix_k_proj_us: 0.0,
            sum_rwkv_decay_lif_us: 0.0,
            sum_lm_head_us: 0.0,
            lm_head_is_int8: false,
            sum_host_sync_us: 0.0,
            sum_layer_fire_rates: Vec::new(),
            sum_kernel_launches: 0,
        }
    }

    /// Number of profiled token steps accumulated so far.
    #[inline]
    pub fn steps(&self) -> usize {
        self.steps
    }

    /// Configured baseline theoretical VRAM bytes per token.
    #[inline]
    pub fn theoretical_vram_bytes_per_tok(&self) -> u64 {
        self.theoretical_vram_bytes_per_tok
    }

    /// Updates the baseline theoretical VRAM bytes per token.
    #[inline]
    pub fn set_theoretical_vram_bytes_per_tok(&mut self, bytes: u64) {
        self.theoretical_vram_bytes_per_tok = bytes;
    }

    /// Records one token step's category timings (in microseconds) and step VRAM byte estimate
    /// (backward-compatible 6-argument API).
    #[inline]
    pub fn record_step(
        &mut self,
        spike_bitlinear_us: f64,
        int8_bitlinear_us: f64,
        rwkv_decay_lif_us: f64,
        lm_head_us: f64,
        host_sync_us: f64,
        step_vram_bytes: u64,
    ) {
        self.record_step_detailed(
            0.0,
            spike_bitlinear_us,
            int8_bitlinear_us,
            0.0,
            rwkv_decay_lif_us,
            lm_head_us,
            self.lm_head_is_int8,
            host_sync_us,
            step_vram_bytes,
            step_vram_bytes,
            &[],
        );
    }

    /// Records one token step's full 6-bucket timings, `ChannelMix.k_proj` sub-timing,
    /// `lm_head_is_int8` flag, VRAM Read/Total byte estimates, and per-layer firing rates.
    #[allow(clippy::too_many_arguments)]
    #[inline]
    pub fn record_step_detailed(
        &mut self,
        dispatch_us: f64,
        spike_bitlinear_us: f64,
        int8_bitlinear_us: f64,
        cmix_k_proj_us: f64,
        rwkv_decay_lif_us: f64,
        lm_head_us: f64,
        lm_head_is_int8: bool,
        d2h_sync_us: f64,
        step_vram_bytes: u64,
        step_vram_read_bytes: u64,
        layer_fire_rates: &[f32],
    ) {
        self.record_step_with_launches(
            dispatch_us,
            spike_bitlinear_us,
            int8_bitlinear_us,
            cmix_k_proj_us,
            rwkv_decay_lif_us,
            lm_head_us,
            lm_head_is_int8,
            d2h_sync_us,
            step_vram_bytes,
            step_vram_read_bytes,
            layer_fire_rates,
            0,
        );
    }

    /// Records one token step's full 6-bucket timings, `ChannelMix.k_proj` sub-timing,
    /// `lm_head_is_int8` flag, VRAM Read/Total byte estimates, per-layer firing rates, and exact
    /// GPU `kernel_launches` count.
    #[allow(clippy::too_many_arguments)]
    #[inline]
    pub fn record_step_with_launches(
        &mut self,
        dispatch_us: f64,
        spike_bitlinear_us: f64,
        int8_bitlinear_us: f64,
        cmix_k_proj_us: f64,
        rwkv_decay_lif_us: f64,
        lm_head_us: f64,
        lm_head_is_int8: bool,
        d2h_sync_us: f64,
        step_vram_bytes: u64,
        step_vram_read_bytes: u64,
        layer_fire_rates: &[f32],
        kernel_launches: usize,
    ) {
        self.steps += 1;
        self.sum_dispatch_us += dispatch_us.max(0.0);
        self.sum_spike_bitlinear_us += spike_bitlinear_us.max(0.0);
        self.sum_int8_bitlinear_us += int8_bitlinear_us.max(0.0);
        self.sum_cmix_k_proj_us += cmix_k_proj_us.max(0.0);
        self.sum_rwkv_decay_lif_us += rwkv_decay_lif_us.max(0.0);
        self.sum_lm_head_us += lm_head_us.max(0.0);
        self.lm_head_is_int8 = lm_head_is_int8;
        self.sum_host_sync_us += d2h_sync_us.max(0.0);
        self.sum_dynamic_vram_bytes += step_vram_bytes as u128;
        self.sum_dynamic_vram_read_bytes += step_vram_read_bytes as u128;
        self.sum_kernel_launches += kernel_launches as u128;
        if !layer_fire_rates.is_empty() {
            if self.sum_layer_fire_rates.len() != layer_fire_rates.len() {
                self.sum_layer_fire_rates.resize(layer_fire_rates.len(), 0.0);
            }
            for (acc, &r) in self
                .sum_layer_fire_rates
                .iter_mut()
                .zip(layer_fire_rates.iter())
            {
                if r.is_finite() {
                    *acc += r.clamp(0.0, 1.0) as f64;
                }
            }
        }
    }

    #[inline]
    fn mean_vram_bytes_per_tok(&self) -> f64 {
        if self.theoretical_vram_bytes_per_tok > 0 {
            self.theoretical_vram_bytes_per_tok as f64
        } else if self.steps > 0 {
            (self.sum_dynamic_vram_bytes as f64) / (self.steps as f64)
        } else {
            0.0
        }
    }

    #[inline]
    fn mean_vram_read_bytes_per_tok(&self) -> f64 {
        if self.steps > 0 && self.sum_dynamic_vram_read_bytes > 0 {
            (self.sum_dynamic_vram_read_bytes as f64) / (self.steps as f64)
        } else {
            self.mean_vram_bytes_per_tok()
        }
    }

    /// Computes the mean [`GpuStepProfile`] across all recorded steps.
    pub fn mean_profile(&self) -> GpuStepProfile {
        let mean_bytes = self.mean_vram_bytes_per_tok();
        let mean_read_bytes = self.mean_vram_read_bytes_per_tok();
        let effective_vram_mb_per_tok = mean_bytes / BYTES_PER_DECIMAL_MB;
        let effective_vram_read_mb_per_tok = mean_read_bytes / BYTES_PER_DECIMAL_MB;
        if self.steps == 0 {
            return GpuStepProfile {
                lm_head_is_int8: self.lm_head_is_int8,
                effective_vram_mb_per_tok,
                effective_vram_read_mb_per_tok,
                ..GpuStepProfile::default()
            };
        }
        let inv = 1.0 / (self.steps as f64);
        let dispatch_us = self.sum_dispatch_us * inv;
        let spike_bitlinear_us = self.sum_spike_bitlinear_us * inv;
        let int8_bitlinear_us = self.sum_int8_bitlinear_us * inv;
        let cmix_k_proj_us = self.sum_cmix_k_proj_us * inv;
        let rwkv_decay_lif_us = self.sum_rwkv_decay_lif_us * inv;
        let lm_head_us = self.sum_lm_head_us * inv;
        let host_sync_us = self.sum_host_sync_us * inv;
        let total_us = dispatch_us
            + spike_bitlinear_us
            + int8_bitlinear_us
            + rwkv_decay_lif_us
            + lm_head_us
            + host_sync_us;
        let tok_per_sec = if total_us > 0.0 {
            1e6 / total_us
        } else {
            0.0
        };
        let layer_fire_rates = self
            .sum_layer_fire_rates
            .iter()
            .map(|&s| (s * inv) as f32)
            .collect();
        let kernel_launches = ((self.sum_kernel_launches as f64) * inv).round() as usize;

        GpuStepProfile {
            dispatch_us,
            spike_bitlinear_us,
            int8_bitlinear_us,
            cmix_k_proj_us,
            rwkv_decay_lif_us,
            lm_head_us,
            lm_head_is_int8: self.lm_head_is_int8,
            host_sync_us,
            d2h_sync_us: host_sync_us,
            layer_fire_rates,
            effective_vram_mb_per_tok,
            effective_vram_read_mb_per_tok,
            tok_per_sec,
            kernel_launches,
        }
    }

    /// Formats a clean Markdown/ASCII GPU 1-token profiling table reporting all 6 `µs` category
    /// shares (plus `cmix_k_proj_us` sub-row and `FP32 lm_head` vs `INT8 lm_head` label), `tok/s`,
    /// `MB/tok` (`MiB/tok`), effective achieved VRAM bandwidth `GB/s`, and per-layer firing rates.
    pub fn format_table(&self, backend_label: &str, mode_label: &str) -> String {
        let mean = self.mean_profile();
        let total = mean.total_us();
        let mean_bytes = self.mean_vram_bytes_per_tok();
        let mib_per_tok = mean_bytes / BYTES_PER_BINARY_MIB;
        let bw_gb_s = mean.effective_bandwidth_gb_per_sec();
        let pct = |v: f64| -> f64 {
            if total > 0.0 {
                (v / total) * 100.0
            } else {
                0.0
            }
        };
        let lm_label = if mean.lm_head_is_int8 {
            "lm_head_us (INT8 lm_head)"
        } else {
            "lm_head_us (FP32 lm_head)"
        };

        let mut out = String::new();
        let _ = writeln!(
            out,
            "=== GPU Fast 1-Token Profile (backend={backend_label}, mode={mode_label}, {} steps) ===",
            self.steps
        );
        let _ = writeln!(out, "| Category                      |  Mean (us/tok) |  Share |");
        let _ = writeln!(out, "|-------------------------------|---------------:|-------:|");
        for (name, us) in [
            ("dispatch_us", mean.dispatch_us),
            ("spike_bitlinear_us", mean.spike_bitlinear_us),
            ("int8_bitlinear_us", mean.int8_bitlinear_us),
        ] {
            let _ = writeln!(out, "| {:<29} | {:>14.2} | {:>5.1}% |", name, us, pct(us));
        }
        let _ = writeln!(
            out,
            "| {:<29} | {:>14.2} | {:>5.1}% |",
            "  - cmix_k_proj_us (sub)",
            mean.cmix_k_proj_us,
            pct(mean.cmix_k_proj_us)
        );
        for (name, us) in [
            ("rwkv_decay_lif_us", mean.rwkv_decay_lif_us),
            (lm_label, mean.lm_head_us),
            ("host_sync_us (d2h_sync_us)", mean.d2h_sync_us),
        ] {
            let _ = writeln!(out, "| {:<29} | {:>14.2} | {:>5.1}% |", name, us, pct(us));
        }
        let _ = writeln!(out, "|-------------------------------|---------------:|-------:|");
        let _ = writeln!(out, "| {:<29} | {:>14.2} | {:>5.1}% |", "Total", total, 100.0);
        let _ = writeln!(
            out,
            "Throughput         : {:.2} tok/s ({:.3} ms/tok)",
            mean.tok_per_sec,
            total / 1_000.0
        );
        let _ = writeln!(
            out,
            "Effective VRAM I/O : {:.2} MB/tok ({:.2} MiB/tok) | Read: {:.2} MB/tok",
            mean.effective_vram_mb_per_tok, mib_per_tok, mean.effective_vram_read_mb_per_tok
        );
        let _ = writeln!(out, "Effective Bandwidth: {:.2} GB/s", bw_gb_s);
        if mean.kernel_launches > 0 {
            if !mean.layer_fire_rates.is_empty() {
                let per_layer =
                    (mean.kernel_launches as f64) / (mean.layer_fire_rates.len() as f64);
                let _ = writeln!(
                    out,
                    "Kernel Launches    : {} launches/tok ({:.2} launches/layer)",
                    mean.kernel_launches, per_layer
                );
            } else {
                let _ = writeln!(
                    out,
                    "Kernel Launches    : {} launches/tok",
                    mean.kernel_launches
                );
            }
        }
        if !mean.layer_fire_rates.is_empty() {
            let avg_fr: f64 = mean.layer_fire_rates.iter().map(|&r| r as f64).sum::<f64>()
                / (mean.layer_fire_rates.len() as f64);
            let min_fr = mean
                .layer_fire_rates
                .iter()
                .copied()
                .fold(f32::INFINITY, f32::min);
            let max_fr = mean
                .layer_fire_rates
                .iter()
                .copied()
                .fold(0.0_f32, f32::max);
            let _ = writeln!(
                out,
                "Layer Fire Rates   : mean={:.2}% min={:.2}% max={:.2}% ({} layers)",
                avg_fr * 100.0,
                min_fr * 100.0,
                max_fr * 100.0,
                mean.layer_fire_rates.len()
            );
        }
        out
    }
}

/// Computes the exact analytical per-token VRAM byte traffic of [`FastGpuSpikingRwkv`] for
/// `config` at firing rate `avg_fire_rate` (`0.0..=1.0`) and `lm_head_int8` **with zero tensor
/// allocations** (instant even for 3B / 7B configs).
///
/// Accounts for:
/// 1. 1-row FP32 embedding fetch (`d_model * 4 B`).
/// 2. Per-layer continuous `Int8BitLinear` repacked 2-bit weights (`d_in.div_ceil(16) * d_out * 4 B`,
///    or FP32 dense fallback when `!use_bitlinear_all` / `use_dense_baseline`).
/// 3. Per-layer event-driven `SpikeBitLinear` repacked 2-bit weights scaled by `avg_fire_rate`
///    (`round(avg_fire_rate * d_in * d_out.div_ceil(16) * 4 B)`, or FP32 dense fallback).
/// 4. Per-layer FP32 LayerNorms, token-shift mixes, and static decay/scale or dynamic decay LoRA
///    (`decay_w1` + `decay_w2`).
/// 5. Exact `O(1)` recurrent state Read + Write (`2 * state_o1_bytes`).
/// 6. Final `ln_out`, `lm_head` (`1 B/weight + 4 B/row` when `lm_head_int8`, else `4 B/weight`
///    FP32), and `[vocab_size]` FP32 output logits write.
pub fn estimate_gpu_fast_vram_bytes_per_token(
    config: &SpikingRwkvConfig,
    avg_fire_rate: f32,
    lm_head_int8: bool,
) -> u64 {
    config.validate();

    let fire = if avg_fire_rate.is_finite() {
        avg_fire_rate.clamp(0.0_f32, 1.0_f32) as f64
    } else {
        0.0_f64
    };

    let d = config.d_model as u64;
    let widths: Vec<u64> = (0..config.n_layers)
        .map(|i| config.d_ffn_for_layer(i) as u64)
        .collect();
    let sum_d_ffn: u64 = widths.iter().copied().sum();
    let v = config.vocab_size as u64;
    let l = config.n_layers as u64;

    // 1. Embedding lookup (1 token row in FP32)
    let embed_read_bytes = d.saturating_mul(4);

    // Helper: repacked 2-bit Int8BitLinear bytes = ceil(d_in / 16) * d_out * 4
    let int8_2bit_bytes = |d_in: u64, d_out: u64| -> u64 {
        d_in.div_ceil(16).saturating_mul(d_out).saturating_mul(4)
    };
    // Helper: repacked 2-bit SpikeBitLinear active bytes = round(fire * d_in * ceil(d_out / 16) * 4)
    let spike_2bit_active_bytes = |d_in: u64, d_out: u64| -> u64 {
        let full = d_in.saturating_mul(d_out.div_ceil(16)).saturating_mul(4);
        ((full as f64) * fire).round() as u64
    };

    // 2. RWKV TimeMix per-layer bytes
    let mut rwkv_tm_per_layer: u64 = 0;
    // ln1 (2d) + time_mix_{r,k,v} (3d)
    rwkv_tm_per_layer = rwkv_tm_per_layer.saturating_add(5u64.saturating_mul(d).saturating_mul(4));
    if config.use_dynamic_decay {
        let r = config.decay_lora_rank as u64;
        // time_mix_w (d) + time_decay_raw (d) + decay_w1 (d * r) + decay_w2 (r * d) in FP32
        let lora_elems = 2u64
            .saturating_mul(d)
            .saturating_add(2u64.saturating_mul(d).saturating_mul(r));
        rwkv_tm_per_layer = rwkv_tm_per_layer.saturating_add(lora_elems.saturating_mul(4));
    } else {
        // static time_decay (d) + state_norm_scale (d) in FP32
        rwkv_tm_per_layer =
            rwkv_tm_per_layer.saturating_add(2u64.saturating_mul(d).saturating_mul(4));
    }

    // r_proj, k_proj, v_proj (3x [d -> d])
    if !config.use_dense_baseline && config.use_bitlinear_all {
        rwkv_tm_per_layer =
            rwkv_tm_per_layer.saturating_add(3u64.saturating_mul(int8_2bit_bytes(d, d)));
    } else {
        rwkv_tm_per_layer =
            rwkv_tm_per_layer.saturating_add(3u64.saturating_mul(d).saturating_mul(d).saturating_mul(4));
    }

    // o_proj ([d -> d])
    if !config.use_dense_baseline && config.use_bitlinear_o_proj {
        if config.no_spike_ternary {
            rwkv_tm_per_layer = rwkv_tm_per_layer.saturating_add(int8_2bit_bytes(d, d));
        } else {
            rwkv_tm_per_layer = rwkv_tm_per_layer.saturating_add(spike_2bit_active_bytes(d, d));
        }
    } else {
        rwkv_tm_per_layer = rwkv_tm_per_layer.saturating_add(d.saturating_mul(d).saturating_mul(4));
    }

    // 3. ChannelMix bytes across all L layers: ln2 (2d) + ch_mix_{k,r} (2d) + k/r/v projections
    let mut ch_total_bytes: u64 = 0;
    for &d_ffn_l in &widths {
        let mut ch_layer: u64 = 4u64.saturating_mul(d).saturating_mul(4);
        // k_proj [d -> d_ffn_l] + r_proj [d -> d]
        if !config.use_dense_baseline && config.use_bitlinear_all {
            ch_layer = ch_layer
                .saturating_add(int8_2bit_bytes(d, d_ffn_l))
                .saturating_add(int8_2bit_bytes(d, d));
        } else {
            ch_layer = ch_layer
                .saturating_add(d.saturating_mul(d_ffn_l).saturating_mul(4))
                .saturating_add(d.saturating_mul(d).saturating_mul(4));
        }
        // v_proj [d_ffn_l -> d]
        if !config.use_dense_baseline && config.use_bitlinear_v_proj {
            if config.no_spike_ternary {
                ch_layer = ch_layer.saturating_add(int8_2bit_bytes(d_ffn_l, d));
            } else {
                ch_layer = ch_layer.saturating_add(spike_2bit_active_bytes(d_ffn_l, d));
            }
        } else {
            ch_layer = ch_layer.saturating_add(d_ffn_l.saturating_mul(d).saturating_mul(4));
        }
        ch_total_bytes = ch_total_bytes.saturating_add(ch_layer);
    }

    // 4. O(1) State Read + Write (2x state size)
    let rwkv_state_bytes = l
        .saturating_mul(4u64.saturating_mul(d))
        .saturating_add(sum_d_ffn)
        .saturating_mul(4);
    let state_rw_bytes = 2u64.saturating_mul(rwkv_state_bytes);

    // 5. Final ln_out (2d * 4B) + lm_head + output logits write (v * 4B)
    let ln_out_bytes = 2u64.saturating_mul(d).saturating_mul(4);
    let lm_head_bytes = if lm_head_int8 {
        let d_words4 = d.div_ceil(4);
        d_words4
            .saturating_mul(v)
            .saturating_mul(4)
            .saturating_add(v.saturating_mul(4))
    } else {
        v.saturating_mul(d).saturating_mul(4)
    };
    let logits_write_bytes = v.saturating_mul(4);

    embed_read_bytes
        .saturating_add(l.saturating_mul(rwkv_tm_per_layer))
        .saturating_add(ch_total_bytes)
        .saturating_add(state_rw_bytes)
        .saturating_add(ln_out_bytes)
        .saturating_add(lm_head_bytes)
        .saturating_add(logits_write_bytes)
}

/// Computes live per-token VRAM **read** bytes using measured per-layer firing rates
/// (`layer_fire_rates[l]`) and the active `lm_head_int8` mode.
pub fn estimate_gpu_fast_vram_read_bytes_per_token(
    config: &SpikingRwkvConfig,
    layer_fire_rates: &[f32],
    fallback_avg_fire_rate: f32,
    lm_head_int8: bool,
) -> u64 {
    config.validate();

    let d = config.d_model as u64;
    let v = config.vocab_size as u64;
    let l = config.n_layers as u64;

    let int8_2bit_bytes = |d_in: u64, d_out: u64| -> u64 {
        d_in.div_ceil(16).saturating_mul(d_out).saturating_mul(4)
    };
    let spike_2bit_active_bytes = |d_in: u64, d_out: u64, fire: f64| -> u64 {
        let full = d_in.saturating_mul(d_out.div_ceil(16)).saturating_mul(4);
        ((full as f64) * fire).round() as u64
    };

    let embed_read_bytes = d.saturating_mul(4);
    let mut layers_read_bytes: u64 = 0;
    let mut sum_d_ffn: u64 = 0;

    for idx in 0..config.n_layers {
        let d_ffn_l = config.d_ffn_for_layer(idx) as u64;
        sum_d_ffn = sum_d_ffn.saturating_add(d_ffn_l);
        let raw_fire = layer_fire_rates
            .get(idx)
            .copied()
            .unwrap_or(fallback_avg_fire_rate);
        let fire = if raw_fire.is_finite() {
            raw_fire.clamp(0.0_f32, 1.0_f32) as f64
        } else {
            0.0_f64
        };

        // TimeMix params + dynamic/static decay
        let mut tm_bytes = 5u64.saturating_mul(d).saturating_mul(4);
        if config.use_dynamic_decay {
            let r = config.decay_lora_rank as u64;
            let lora_elems = 2u64
                .saturating_mul(d)
                .saturating_add(2u64.saturating_mul(d).saturating_mul(r));
            tm_bytes = tm_bytes.saturating_add(lora_elems.saturating_mul(4));
        } else {
            tm_bytes = tm_bytes.saturating_add(2u64.saturating_mul(d).saturating_mul(4));
        }
        if !config.use_dense_baseline && config.use_bitlinear_all {
            tm_bytes = tm_bytes.saturating_add(3u64.saturating_mul(int8_2bit_bytes(d, d)));
        } else {
            tm_bytes =
                tm_bytes.saturating_add(3u64.saturating_mul(d).saturating_mul(d).saturating_mul(4));
        }
        if !config.use_dense_baseline && config.use_bitlinear_o_proj {
            if config.no_spike_ternary {
                tm_bytes = tm_bytes.saturating_add(int8_2bit_bytes(d, d));
            } else {
                tm_bytes = tm_bytes.saturating_add(spike_2bit_active_bytes(d, d, fire));
            }
        } else {
            tm_bytes = tm_bytes.saturating_add(d.saturating_mul(d).saturating_mul(4));
        }

        // ChannelMix params + k/r/v
        let mut cm_bytes = 4u64.saturating_mul(d).saturating_mul(4);
        if !config.use_dense_baseline && config.use_bitlinear_all {
            cm_bytes = cm_bytes
                .saturating_add(int8_2bit_bytes(d, d_ffn_l))
                .saturating_add(int8_2bit_bytes(d, d));
        } else {
            cm_bytes = cm_bytes
                .saturating_add(d.saturating_mul(d_ffn_l).saturating_mul(4))
                .saturating_add(d.saturating_mul(d).saturating_mul(4));
        }
        if !config.use_dense_baseline && config.use_bitlinear_v_proj {
            if config.no_spike_ternary {
                cm_bytes = cm_bytes.saturating_add(int8_2bit_bytes(d_ffn_l, d));
            } else {
                cm_bytes = cm_bytes.saturating_add(spike_2bit_active_bytes(d_ffn_l, d, fire));
            }
        } else {
            cm_bytes = cm_bytes.saturating_add(d_ffn_l.saturating_mul(d).saturating_mul(4));
        }

        layers_read_bytes = layers_read_bytes
            .saturating_add(tm_bytes)
            .saturating_add(cm_bytes);
    }

    // 1x O(1) recurrent state READ (no write counted in read-only traffic)
    let state_read_bytes = l
        .saturating_mul(4u64.saturating_mul(d))
        .saturating_add(sum_d_ffn)
        .saturating_mul(4);
    let ln_out_bytes = 2u64.saturating_mul(d).saturating_mul(4);
    let lm_head_bytes = if lm_head_int8 {
        let d_words4 = d.div_ceil(4);
        d_words4
            .saturating_mul(v)
            .saturating_mul(4)
            .saturating_add(v.saturating_mul(4))
    } else {
        v.saturating_mul(d).saturating_mul(4)
    };

    embed_read_bytes
        .saturating_add(layers_read_bytes)
        .saturating_add(state_read_bytes)
        .saturating_add(ln_out_bytes)
        .saturating_add(lm_head_bytes)
}

#[inline]
fn int8_bitlinear_launch_count(d_in: usize) -> usize {
    if d_in.div_ceil(16) * 16 <= MAX_SHARED_FAST_DIM {
        1
    } else {
        2
    }
}

/// Computes the exact number of CubeCL GPU kernel launches dispatched per token step by
/// [`FastGpuSpikingRwkv`] for `config`, `lm_head_int8`, and `cmix_k_prune` with zero allocations.
pub fn estimate_gpu_fast_kernel_launches_per_token(
    config: &SpikingRwkvConfig,
    lm_head_int8: bool,
    cmix_k_prune: CmixKPruneConfig,
) -> usize {
    config.validate();

    let d = config.d_model;
    let n_layers = config.n_layers;
    let has_dyn = config.use_dynamic_decay;
    let rank = if has_dyn { config.decay_lora_rank } else { 0 };
    let is_cont_bit = !config.use_dense_baseline && config.use_bitlinear_all;
    let rkv_fused = is_cont_bit && d.div_ceil(16) * 16 <= MAX_SHARED_FAST_DIM;
    let kr_fused = is_cont_bit && d.div_ceil(16) * 16 <= MAX_SHARED_FAST_DIM;
    let tm_lora_packed = can_fuse_ln_tmix_shift_lora(d, has_dyn, rank);
    let can_fuse_after_vproj =
        rkv_fused && tm_lora_packed && can_fuse_vproj_tmix_shift_lora(d, has_dyn, rank);
    let o_is_bit2 =
        !config.use_dense_baseline && config.use_bitlinear_o_proj && !config.no_spike_ternary;
    let o_is_int8 =
        !config.use_dense_baseline && config.use_bitlinear_o_proj && config.no_spike_ternary;
    let v_is_bit2 =
        !config.use_dense_baseline && config.use_bitlinear_v_proj && !config.no_spike_ternary;
    let v_is_int8 =
        !config.use_dense_baseline && config.use_bitlinear_v_proj && config.no_spike_ternary;

    let mut launches = 0usize;
    let mut tm_shift_prepared = false;
    let mut ln_out_prepared = false;

    // 0. Embedding + layer-spike reset (+ optional Layer 0 ln1/shift/LoRA fusion)
    if n_layers > 0 && rkv_fused && tm_lora_packed {
        launches += 1;
        tm_shift_prepared = true;
    } else {
        launches += 1;
    }

    // 1. All residual blocks
    for layer_idx in 0..n_layers {
        let d_ffn = config.d_ffn_for_layer(layer_idx);
        if !tm_shift_prepared {
            if rkv_fused && tm_lora_packed {
                launches += 1;
            } else {
                launches += 1;
                if has_dyn {
                    launches += if d <= MAX_SHARED_FAST_DIM && rank <= 256 {
                        1
                    } else {
                        2
                    };
                }
            }
        }
        tm_shift_prepared = false;

        // TimeMix r, k, v
        if rkv_fused {
            launches += 1;
        } else if is_cont_bit {
            launches += 3 * int8_bitlinear_launch_count(d);
        } else {
            launches += 3;
        }

        // TimeMix RWKV + LIF + spike compaction
        launches += 1;

        // TimeMix o_proj (+ optional fused ln2 + cmix_shift_kr)
        let mut cm_shift_prepared = false;
        if o_is_bit2 && d <= MAX_SHARED_FAST_DIM && kr_fused {
            launches += 1;
            cm_shift_prepared = true;
        } else if o_is_bit2 {
            launches += 1;
        } else if o_is_int8 {
            launches += int8_bitlinear_launch_count(d) + 1;
        } else {
            launches += 2;
        }

        // ChannelMix ln2 + shift (if not fused into o_proj)
        if !cm_shift_prepared {
            launches += 1;
        }

        // Optional ChannelMix k_proj input pruning mask
        if cmix_k_prune.is_enabled() {
            match cmix_k_prune.mode {
                CmixKPruneMode::None => {}
                CmixKPruneMode::Int8Zero => {
                    launches += 1;
                }
                CmixKPruneMode::Teal | CmixKPruneMode::Wina => {
                    let n_zero = ((cmix_k_prune.sparsity as f64) * (d as f64)).floor() as usize;
                    if n_zero > 0 {
                        launches += 1;
                    }
                }
            }
        }

        // ChannelMix k_proj + r_proj
        if kr_fused {
            launches += 1;
        } else if is_cont_bit {
            launches += 2 * int8_bitlinear_launch_count(d);
        } else {
            launches += 2;
        }

        // ChannelMix LIF/SiLU/ReLU^2 + spike compaction
        launches += 1;

        // ChannelMix v_proj (+ optional fused next_ln1_shift_lora or ln_out)
        if v_is_bit2 {
            if layer_idx + 1 < n_layers && can_fuse_after_vproj {
                launches += 1;
                tm_shift_prepared = true;
            } else if layer_idx + 1 == n_layers && d <= MAX_SHARED_FAST_DIM {
                launches += 1;
                ln_out_prepared = true;
            } else {
                launches += 1;
            }
        } else if v_is_int8 {
            launches += int8_bitlinear_launch_count(d_ffn) + 1;
        } else {
            launches += 2;
        }
    }

    // 2. Final ln_out (if not fused into last layer's v_proj) + lm_head (with inline spike_meta copy)
    if !ln_out_prepared {
        launches += 1;
    }
    launches += if lm_head_int8 && d.div_ceil(4) * 4 > MAX_SHARED_FAST_DIM {
        2
    } else {
        1
    };

    launches
}

// ============================================================================
// 2. GpuRwkvState: Exact O(1) Device-Resident Recurrent State
// ============================================================================

#[derive(Clone, Copy, Debug)]
struct LayerStateOffsets {
    time_state_off: usize,
    time_lif_v_off: usize,
    time_prev_x_off: usize,
    chan_lif_v_off: usize,
    chan_d_ffn: usize,
    chan_prev_x_off: usize,
}

type StateAndDecaysAnalysis = (Vec<LayerStateOffsets>, usize, Vec<(usize, Vec<f32>)>);

enum GpuStateStorage {
    Gpu {
        client: GpuFastClient,
        handle: GpuFastHandle,
        flat_len: usize,
    },
    CpuSim {
        flat_f32: Vec<f32>,
    },
}

impl fmt::Debug for GpuStateStorage {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Gpu { flat_len, .. } => f
                .debug_struct("Gpu")
                .field("flat_len", flat_len)
                .finish(),
            Self::CpuSim { flat_f32 } => f
                .debug_struct("CpuSim")
                .field("flat_len", &flat_f32.len())
                .finish(),
        }
    }
}

/// `O(1)` device-resident recurrent state for [`FastGpuSpikingRwkv`] (`880.0 KiB = 901,120 B` on
/// TerSpike v2 500M, strictly independent of context length with zero KV cache growth).
///
/// Both [`Self::clone_state`] and [`Clone::clone`] perform an isolated deep copy (VRAM-to-VRAM
/// kernel copy on hardware GPU, `Vec::clone` on `"cpu-sim"`), never aliasing mutable buffers.
#[derive(Debug)]
pub struct GpuRwkvState {
    d_model: usize,
    layouts: Vec<LayerStateOffsets>,
    storage: GpuStateStorage,
}

impl Clone for GpuRwkvState {
    #[inline]
    fn clone(&self) -> Self {
        self.clone_state()
    }
}

impl GpuRwkvState {
    /// Exact `O(1)` recurrent state payload size in bytes across all layers
    /// (`n_layers * (4 * d_model + d_ffn) * 4`, e.g., `901,120 B = 880.0 KiB`
    /// on 500M; matches [`PackedRwkvState::memory_bytes`] identically).
    pub fn memory_bytes(&self) -> usize {
        match &self.storage {
            GpuStateStorage::Gpu { flat_len, .. } => flat_len * size_of::<f32>(),
            GpuStateStorage::CpuSim { flat_f32 } => flat_f32.len() * size_of::<f32>(),
        }
    }

    /// Zeros all recurrent state buffers in-place on GPU (1 kernel launch) or CPU-sim, restoring
    /// the exact initial step-0 state.
    pub fn reset(&mut self) {
        match &mut self.storage {
            GpuStateStorage::Gpu {
                client,
                handle,
                flat_len,
            } => {
                launch_zero_f32_buffer(client, handle.clone(), *flat_len);
            }
            GpuStateStorage::CpuSim { flat_f32 } => {
                flat_f32.fill(0.0_f32);
            }
        }
    }

    /// Performs a deep device-resident state clone (single VRAM-to-VRAM copy kernel on hardware
    /// GPU; `Vec` clone on `"cpu-sim"`), suitable for `O(1)` Layer C speculative state forking.
    pub fn clone_state(&self) -> Self {
        let storage = match &self.storage {
            GpuStateStorage::Gpu {
                client,
                handle,
                flat_len,
            } => {
                let dst = gpu_alloc_f32(client, *flat_len);
                launch_copy_f32_buffer(client, handle.clone(), dst.clone(), *flat_len);
                GpuStateStorage::Gpu {
                    client: client.clone(),
                    handle: dst,
                    flat_len: *flat_len,
                }
            }
            GpuStateStorage::CpuSim { flat_f32 } => GpuStateStorage::CpuSim {
                flat_f32: flat_f32.clone(),
            },
        };
        Self {
            d_model: self.d_model,
            layouts: self.layouts.clone(),
            storage,
        }
    }

    /// Downloads/converts this state into a host [`PackedRwkvState`].
    pub fn to_packed_state(&self) -> PackedRwkvState {
        let flat_cow: Vec<f32>;
        let flat: &[f32] = match &self.storage {
            GpuStateStorage::Gpu {
                client,
                handle,
                flat_len,
            } => {
                flat_cow = gpu_read_f32(client, handle.clone(), *flat_len);
                &flat_cow
            }
            GpuStateStorage::CpuSim { flat_f32 } => flat_f32.as_slice(),
        };

        let d = self.d_model;
        let layers = self
            .layouts
            .iter()
            .map(|lay| {
                let d_ffn = lay.chan_d_ffn;
                PackedRwkvLayerState {
                    time_state: flat[lay.time_state_off..lay.time_state_off + d].to_vec(),
                    time_lif_v: flat[lay.time_lif_v_off..lay.time_lif_v_off + d].to_vec(),
                    time_prev_x: flat[lay.time_prev_x_off..lay.time_prev_x_off + d].to_vec(),
                    channel_lif_v: flat[lay.chan_lif_v_off..lay.chan_lif_v_off + d_ffn].to_vec(),
                    channel_prev_x: flat[lay.chan_prev_x_off..lay.chan_prev_x_off + d].to_vec(),
                }
            })
            .collect();

        PackedRwkvState { layers }
    }

    /// Loads state values from a host [`PackedRwkvState`] into this [`GpuRwkvState`].
    pub fn load_from_packed_state(&mut self, src: &PackedRwkvState) {
        assert_eq!(
            src.layers.len(),
            self.layouts.len(),
            "PackedRwkvState layer count {} != GpuRwkvState layer count {}",
            src.layers.len(),
            self.layouts.len()
        );
        let flat_len = match &self.storage {
            GpuStateStorage::Gpu { flat_len, .. } => *flat_len,
            GpuStateStorage::CpuSim { flat_f32 } => flat_f32.len(),
        };
        let d = self.d_model;
        let mut temp = vec![0.0_f32; flat_len];

        for (src_l, lay) in src.layers.iter().zip(self.layouts.iter()) {
            let d_ffn = lay.chan_d_ffn;
            assert_eq!(src_l.time_state.len(), d);
            assert_eq!(src_l.time_lif_v.len(), d);
            assert_eq!(src_l.time_prev_x.len(), d);
            assert_eq!(src_l.channel_lif_v.len(), d_ffn);
            assert_eq!(src_l.channel_prev_x.len(), d);
            temp[lay.time_state_off..lay.time_state_off + d].copy_from_slice(&src_l.time_state);
            temp[lay.time_lif_v_off..lay.time_lif_v_off + d].copy_from_slice(&src_l.time_lif_v);
            temp[lay.time_prev_x_off..lay.time_prev_x_off + d].copy_from_slice(&src_l.time_prev_x);
            temp[lay.chan_lif_v_off..lay.chan_lif_v_off + d_ffn]
                .copy_from_slice(&src_l.channel_lif_v);
            temp[lay.chan_prev_x_off..lay.chan_prev_x_off + d]
                .copy_from_slice(&src_l.channel_prev_x);
        }

        match &mut self.storage {
            GpuStateStorage::Gpu {
                client,
                handle,
                flat_len,
            } => {
                let uploaded = gpu_upload_f32(client, &temp);
                launch_copy_f32_buffer(client, uploaded, handle.clone(), *flat_len);
            }
            GpuStateStorage::CpuSim { flat_f32 } => {
                flat_f32.copy_from_slice(&temp);
            }
        }
    }
}

// ============================================================================
// 3. Repacked Model Weights (CPU Sim & Hardware GPU Representations)
// ============================================================================

#[inline]
fn pack_ln_params(ln: &CpuLayerNorm, d_model: usize) -> Vec<f32> {
    assert_eq!(ln.gamma.len(), d_model);
    let mut out = Vec::with_capacity(2 * d_model);
    out.extend_from_slice(&ln.gamma);
    match &ln.beta {
        Some(beta) => {
            assert_eq!(beta.len(), d_model);
            out.extend_from_slice(beta);
        }
        None => out.resize(2 * d_model, 0.0_f32),
    }
    out
}

// ---- CPU-Sim Repacked Structures (Exact 2-Bit Repacked Buffers) ----

#[derive(Debug)]
enum SimSpikeProj {
    Bit2 {
        d_in: usize,
        d_out: usize,
        out_words_per_in: usize,
        gamma: f32,
        packed_col_major_2bit: Vec<u32>,
    },
    Int8Bit2 {
        d_in: usize,
        d_out: usize,
        in_words_per_out: usize,
        gamma: f32,
        packed_row_major_2bit: Vec<u32>,
    },
    Dense(CpuLinear),
}

impl SimSpikeProj {
    fn from_packed(proj: &PackedSpikeProj) -> Self {
        match proj {
            PackedSpikeProj::Bit(b) => {
                let (packed_col_major_2bit, out_words_per_in) =
                    repack_col_major_2bit_from_bitplanes(
                        b.pos_masks(),
                        b.neg_masks(),
                        b.d_in(),
                        b.d_out(),
                        b.words_per_col(),
                    );
                Self::Bit2 {
                    d_in: b.d_in(),
                    d_out: b.d_out(),
                    out_words_per_in,
                    gamma: b.gamma(),
                    packed_col_major_2bit,
                }
            }
            PackedSpikeProj::Int8Bit(b) => {
                let (packed_row_major_2bit, in_words_per_out) =
                    repack_row_major_2bit_from_bitplanes(
                        b.pos_masks(),
                        b.neg_masks(),
                        b.d_in(),
                        b.d_out(),
                        b.words_per_col(),
                    );
                Self::Int8Bit2 {
                    d_in: b.d_in(),
                    d_out: b.d_out(),
                    in_words_per_out,
                    gamma: b.gamma(),
                    packed_row_major_2bit,
                }
            }
            PackedSpikeProj::Dense(lin) => Self::Dense(lin.clone()),
        }
    }
}

#[derive(Debug)]
enum SimContProj {
    Int8Bit2 {
        d_in: usize,
        d_out: usize,
        in_words_per_out: usize,
        gamma: f32,
        packed_row_major_2bit: Vec<u32>,
    },
    Dense(CpuLinear),
}

impl SimContProj {
    fn from_packed(proj: &PackedContProj) -> Self {
        match proj {
            PackedContProj::Int8Bit(b) => {
                let (packed_row_major_2bit, in_words_per_out) =
                    repack_row_major_2bit_from_bitplanes(
                        b.pos_masks(),
                        b.neg_masks(),
                        b.d_in(),
                        b.d_out(),
                        b.words_per_col(),
                    );
                Self::Int8Bit2 {
                    d_in: b.d_in(),
                    d_out: b.d_out(),
                    in_words_per_out,
                    gamma: b.gamma(),
                    packed_row_major_2bit,
                }
            }
            PackedContProj::Dense(lin) => Self::Dense(lin.clone()),
        }
    }

    fn forward_into(&self, x: &[f32], out: &mut [f32], x_q_scratch: &mut [i32]) {
        match self {
            Self::Int8Bit2 {
                d_in,
                d_out,
                in_words_per_out,
                gamma,
                packed_row_major_2bit,
            } => {
                int8_bitlinear_2bit_gemv_into_cpu(
                    x,
                    packed_row_major_2bit,
                    *d_in,
                    *d_out,
                    *in_words_per_out,
                    *gamma,
                    out,
                    x_q_scratch,
                );
            }
            Self::Dense(lin) => {
                lm_head_fp32_gemv_into_cpu(
                    x,
                    &lin.weight,
                    lin.bias.as_deref(),
                    lin.d_in,
                    lin.d_out,
                    true,
                    false,
                    out,
                );
            }
        }
    }
}

#[derive(Debug)]
struct SimDynamicDecay {
    time_decay_raw: Vec<f32>,
    time_mix_w: Vec<f32>,
    decay_w1: CpuLinear,
    decay_w2: CpuLinear,
}

#[derive(Debug)]
struct SimTimeMix {
    time_decay: Vec<f32>,
    state_norm_scale: Vec<f32>,
    time_mix_r: Vec<f32>,
    time_mix_k: Vec<f32>,
    time_mix_v: Vec<f32>,
    dynamic_decay: Option<SimDynamicDecay>,
    r_proj: SimContProj,
    k_proj: SimContProj,
    v_proj: SimContProj,
    o_proj: SimSpikeProj,
}

#[derive(Debug)]
struct SimChannelMix {
    time_mix_k: Vec<f32>,
    time_mix_r: Vec<f32>,
    k_proj: SimContProj,
    r_proj: SimContProj,
    v_proj: SimSpikeProj,
}

#[derive(Debug)]
struct SimRwkvBlock {
    ln1: CpuLayerNorm,
    time_mix: SimTimeMix,
    ln2: CpuLayerNorm,
    channel_mix: SimChannelMix,
}

#[derive(Debug)]
enum SimLmHead {
    Fp32 {
        weights: Vec<f32>,
        bias: Option<Vec<f32>>,
        col_major_by_in: bool,
    },
    Int8 {
        weights_packed_col_u32: Vec<u32>,
        row_scales: Vec<f32>,
        bias: Option<Vec<f32>>,
        d_words4: usize,
    },
}

#[derive(Debug)]
struct SimScratch {
    x: Vec<f32>,
    h: Vec<f32>,
    xr: Vec<f32>,
    xk: Vec<f32>,
    xv: Vec<f32>,
    xw: Vec<f32>,
    h_lora: Vec<f32>,
    delta_w: Vec<f32>,
    r_raw: Vec<f32>,
    k_raw: Vec<f32>,
    v_buf: Vec<f32>,
    spikes_f32: Vec<f32>,
    active_idx: Vec<u32>,
    active_val: Vec<i32>,
    acc_i32: Vec<i32>,
    x_q_i32: Vec<i32>,
    o_out: Vec<f32>,
    k_ffn: Vec<f32>,
    r_ch: Vec<f32>,
    kv_out: Vec<f32>,
}

impl SimScratch {
    fn new(cfg: &SpikingRwkvConfig) -> Self {
        let d = cfg.d_model;
        let max_d_ffn = cfg.max_d_ffn();
        let max_dim = d.max(max_d_ffn);
        let max_padded_in = max_dim.div_ceil(16) * 16;
        let rank = if cfg.use_dynamic_decay {
            cfg.decay_lora_rank
        } else {
            0
        };

        Self {
            x: vec![0.0; d],
            h: vec![0.0; d],
            xr: vec![0.0; d],
            xk: vec![0.0; d],
            xv: vec![0.0; d],
            xw: vec![0.0; if cfg.use_dynamic_decay { d } else { 0 }],
            h_lora: vec![0.0; rank],
            delta_w: vec![0.0; if cfg.use_dynamic_decay { d } else { 0 }],
            r_raw: vec![0.0; d],
            k_raw: vec![0.0; d],
            v_buf: vec![0.0; d],
            spikes_f32: vec![0.0; max_dim],
            active_idx: vec![0u32; max_dim],
            active_val: vec![0i32; max_dim],
            acc_i32: vec![0i32; max_dim.max(cfg.vocab_size)],
            x_q_i32: vec![0i32; max_padded_in.max(d.div_ceil(4) * 4)],
            o_out: vec![0.0; d],
            k_ffn: vec![0.0; max_d_ffn],
            r_ch: vec![0.0; d],
            kv_out: vec![0.0; d],
        }
    }
}

#[derive(Debug)]
struct CpuSimFastEngine {
    embed_weight: Vec<f32>,
    blocks: Vec<SimRwkvBlock>,
    ln_out: CpuLayerNorm,
    lm_head: SimLmHead,
    scratch: Mutex<SimScratch>,
}

// ---- Hardware CubeCL GPU Repacked Structures ----

struct GpuDenseLinear {
    d_in: usize,
    d_out: usize,
    weights: GpuFastHandle,
    bias: GpuFastHandle,
    bias_len: usize,
    has_bias: bool,
}

impl GpuDenseLinear {
    fn upload(client: &GpuFastClient, lin: &CpuLinear, dummy_ro: &GpuFastHandle) -> Self {
        let weights = gpu_upload_f32(client, &lin.weight);
        let (bias, bias_len, has_bias) = match &lin.bias {
            Some(b) => (gpu_upload_f32(client, b), b.len(), true),
            None => (dummy_ro.clone(), 1, false),
        };
        Self {
            d_in: lin.d_in,
            d_out: lin.d_out,
            weights,
            bias,
            bias_len,
            has_bias,
        }
    }
}

enum HwSpikeProj {
    Bit2 {
        d_in: usize,
        d_out: usize,
        out_words_per_in: usize,
        gamma: f32,
        packed_col_major: GpuFastHandle,
    },
    Int8Bit2 {
        d_in: usize,
        d_out: usize,
        in_words_per_out: usize,
        gamma: f32,
        packed_row_major: GpuFastHandle,
    },
    Dense(GpuDenseLinear),
}

impl HwSpikeProj {
    fn upload(client: &GpuFastClient, proj: &PackedSpikeProj, dummy_ro: &GpuFastHandle) -> Self {
        match proj {
            PackedSpikeProj::Bit(b) => {
                let (repacked, out_words_per_in) = repack_col_major_2bit_from_bitplanes(
                    b.pos_masks(),
                    b.neg_masks(),
                    b.d_in(),
                    b.d_out(),
                    b.words_per_col(),
                );
                Self::Bit2 {
                    d_in: b.d_in(),
                    d_out: b.d_out(),
                    out_words_per_in,
                    gamma: b.gamma(),
                    packed_col_major: gpu_upload_u32(client, &repacked),
                }
            }
            PackedSpikeProj::Int8Bit(b) => {
                let (repacked, in_words_per_out) = repack_row_major_2bit_from_bitplanes(
                    b.pos_masks(),
                    b.neg_masks(),
                    b.d_in(),
                    b.d_out(),
                    b.words_per_col(),
                );
                Self::Int8Bit2 {
                    d_in: b.d_in(),
                    d_out: b.d_out(),
                    in_words_per_out,
                    gamma: b.gamma(),
                    packed_row_major: gpu_upload_u32(client, &repacked),
                }
            }
            PackedSpikeProj::Dense(lin) => {
                Self::Dense(GpuDenseLinear::upload(client, lin, dummy_ro))
            }
        }
    }
}

enum HwContProj {
    Int8Bit2 {
        d_in: usize,
        d_out: usize,
        in_words_per_out: usize,
        gamma: f32,
        packed_row_major: GpuFastHandle,
    },
    Dense(GpuDenseLinear),
}

impl HwContProj {
    fn upload(client: &GpuFastClient, proj: &PackedContProj, dummy_ro: &GpuFastHandle) -> Self {
        match proj {
            PackedContProj::Int8Bit(b) => {
                let (repacked, in_words_per_out) = repack_row_major_2bit_from_bitplanes(
                    b.pos_masks(),
                    b.neg_masks(),
                    b.d_in(),
                    b.d_out(),
                    b.words_per_col(),
                );
                Self::Int8Bit2 {
                    d_in: b.d_in(),
                    d_out: b.d_out(),
                    in_words_per_out,
                    gamma: b.gamma(),
                    packed_row_major: gpu_upload_u32(client, &repacked),
                }
            }
            PackedContProj::Dense(lin) => {
                Self::Dense(GpuDenseLinear::upload(client, lin, dummy_ro))
            }
        }
    }
}

struct HwDynamicDecay {
    decay_w1: GpuDenseLinear,
    decay_w2: GpuDenseLinear,
}

/// Fused `[r_proj, k_proj, v_proj]` packed 2-bit weight buffer enabling 1 single GPU launch
/// (`int8_bitlinear_rkv_fused_kernel`) instead of 3 separate launches per TimeMix layer.
struct HwFusedRkv {
    in_words_per_out: usize,
    gamma_r: f32,
    gamma_k: f32,
    gamma_v: f32,
    packed_weights_rkv: GpuFastHandle,
}

/// Fused `[ln1, mix_{r,k,v,(w)}, decay_w1, b1, decay_w2, b2]` parameter buffer enabling single-launch
/// `ln_time_mix_shift_rkv_and_lora_kernel`, `embed_ln_time_mix_shift_rkv_and_lora_kernel`, and
/// `spike_bitlinear_gated_residual_and_ln_tmix_shift_lora_kernel`.
struct HwFusedTmLora {
    tm_and_lora_params: GpuFastHandle,
    tm_and_lora_params_len: usize,
    rank: usize,
    has_b1: bool,
    has_b2: bool,
    can_fuse_after_vproj: bool,
}

/// Fused ChannelMix `[k_proj, r_proj]` packed 2-bit weight buffer enabling 1 single GPU launch
/// (`int8_bitlinear_kr_fused_kernel`) for arbitrary per-layer `d_ffn`.
struct HwFusedCmKr {
    d_ffn: usize,
    in_words_per_out: usize,
    gamma_k: f32,
    gamma_r: f32,
    packed_weights_kr: GpuFastHandle,
}

struct HwTimeMix {
    /// `[ln1_gamma (d), ln1_beta (d), mix_r (d), mix_k (d), mix_v (d) (, mix_w (d))]`
    tm_params_1d: GpuFastHandle,
    tm_params_len: usize,
    ln1_eps: f32,
    /// `[time_decay_raw (d)]` when dynamic, else `[time_decay (d), state_norm_scale (d)]`.
    decay_params: GpuFastHandle,
    decay_params_len: usize,
    dynamic_decay: Option<HwDynamicDecay>,
    tm_lora_packed: Option<HwFusedTmLora>,
    rkv_fused: Option<HwFusedRkv>,
    r_proj: HwContProj,
    k_proj: HwContProj,
    v_proj: HwContProj,
    o_proj: HwSpikeProj,
}

struct HwChannelMix {
    /// `[ln2_gamma (d), ln2_beta (d), ch_mix_k (d), ch_mix_r (d)]`
    cm_params_1d: GpuFastHandle,
    ln2_eps: f32,
    /// Precomputed per-input-channel L2 norms `[d_model]` of `k_proj` for WINA masking on GPU.
    k_col_norms: GpuFastHandle,
    kr_fused: Option<HwFusedCmKr>,
    k_proj: HwContProj,
    r_proj: HwContProj,
    v_proj: HwSpikeProj,
}

struct HwRwkvBlock {
    time_mix: HwTimeMix,
    channel_mix: HwChannelMix,
}

enum HwLmHead {
    Fp32 {
        weights: GpuFastHandle,
        bias: GpuFastHandle,
        bias_len: usize,
        has_bias: bool,
        col_major_by_in: bool,
    },
    Int8 {
        weights_packed_col: GpuFastHandle,
        row_scales: GpuFastHandle,
        bias: GpuFastHandle,
        bias_len: usize,
        has_bias: bool,
        d_words4: usize,
    },
}

/// Pre-allocated GPU scratch workspace so [`FastGpuSpikingRwkv::forward_step`] performs **zero**
/// device buffer allocations (`client.empty`) per token!
struct HwScratch {
    x: GpuFastHandle,
    h_norm: GpuFastHandle,
    xr: GpuFastHandle,
    xk: GpuFastHandle,
    xv: GpuFastHandle,
    /// Packed `[xr (d), xk (d), xv (d), delta_w (d)]` for fused RKV + LoRA pipeline.
    x_rkv_and_dw: GpuFastHandle,
    x_rkv_and_dw_len: usize,
    /// Packed `[r_raw (d), k_raw (d), v_buf (d)]` output of fused 3-way `Int8BitLinear` RKV launch.
    y_rkv: GpuFastHandle,
    /// Packed `[xk (d), xr (d)]` for fused ChannelMix `k_proj + r_proj` launch.
    x_kr: GpuFastHandle,
    xw: GpuFastHandle,
    xw_len: usize,
    h_lora: GpuFastHandle,
    delta_w: GpuFastHandle,
    delta_w_len: usize,
    r_raw: GpuFastHandle,
    k_raw: GpuFastHandle,
    v_buf: GpuFastHandle,
    spikes_f32: GpuFastHandle,
    /// `[0] = layer_active_count`, `[1..1+n_layers] = per-layer active spikes`,
    /// `[1+n_layers .. 1+n_layers+max_dim] = active_idx`.
    active_idx_and_counts: GpuFastHandle,
    idx_buf_len: usize,
    idx_offset: usize,
    active_val: GpuFastHandle,
    val_buf_len: usize,
    o_out: GpuFastHandle,
    k_ffn: GpuFastHandle,
    max_d_ffn: usize,
    r_ch: GpuFastHandle,
    kv_out: GpuFastHandle,
    /// `[0..vocab_size] = FP32 logits`, `[vocab_size..vocab_size+n_layers] = per-layer active spikes as f32`!
    logits_and_meta: GpuFastHandle,
    logits_and_meta_len: usize,
    global_xq_i32: GpuFastHandle,
    global_xscale_f32: GpuFastHandle,
    dummy_ro_f32: GpuFastHandle,
    dummy_ro_u32: GpuFastHandle,
}

struct HwGpuFastEngine {
    client: GpuFastClient,
    backend_name: &'static str,
    embed_weight: GpuFastHandle,
    blocks: Vec<HwRwkvBlock>,
    ln_out_params_1d: GpuFastHandle,
    ln_out_eps: f32,
    lm_head: HwLmHead,
    scratch: Mutex<HwScratch>,
}

impl fmt::Debug for HwGpuFastEngine {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("HwGpuFastEngine")
            .field("backend_name", &self.backend_name)
            .field("n_blocks", &self.blocks.len())
            .finish()
    }
}

#[derive(Debug)]
enum FastGpuBackend {
    Hardware(Box<HwGpuFastEngine>),
    CpuSim(Box<CpuSimFastEngine>),
}

// ============================================================================
// 4. FastGpuSpikingRwkv Public Engine
// ============================================================================

/// GPU Event-Driven, Multiplication-Free 2-Bit Fast Inference Engine (`--gpu-fast`).
#[derive(Debug)]
pub struct FastGpuSpikingRwkv {
    config: SpikingRwkvConfig,
    lm_head_int8: bool,
    memory_report: PackedMemoryReport,
    avg_w_zero: f32,
    per_layer_decays: Vec<(usize, Vec<f32>)>,
    state_layouts: Vec<LayerStateOffsets>,
    state_flat_len: usize,
    cmix_k_prune: CmixKPruneConfig,
    cmix_k_col_norms: Vec<Vec<f32>>,
    backend: FastGpuBackend,
}

impl FastGpuSpikingRwkv {
    /// Converts a loaded [`PackedSpikingRwkv`] (`SNNP0001`/`SNNP0002`) into a
    /// [`FastGpuSpikingRwkv`] engine.
    ///
    /// Automatically uploads repacked 2-bit weights to the active CubeCL hardware GPU (`"cuda"`,
    /// `"vulkan"`, or `"metal"`) when available, and otherwise falls back to the exact repacked
    /// 2-bit `"cpu-sim"` backend so `--features cpu` tests exercise the full `--gpu-fast` path.
    pub fn from_packed(packed: &PackedSpikingRwkv, lm_head_int8: bool) -> Self {
        if let Some(hw) = Self::try_from_packed_hardware_gpu(packed, lm_head_int8) {
            hw
        } else {
            Self::from_packed_cpu_sim(packed, lm_head_int8)
        }
    }

    /// Attempts to build [`FastGpuSpikingRwkv`] strictly on an active hardware CubeCL GPU
    /// (`"cuda"`, `"vulkan"`, or `"metal"`), returning `None` when built with `--features cpu`
    /// or when no compatible GPU device is detected.
    pub fn try_from_packed_hardware_gpu(
        packed: &PackedSpikingRwkv,
        lm_head_int8: bool,
    ) -> Option<Self> {
        let (client, backend_name) = default_gpu_client_with_name()?;
        Some(Self::build_hardware_gpu(
            packed,
            lm_head_int8,
            client,
            backend_name,
        ))
    }

    /// Builds [`FastGpuSpikingRwkv`] explicitly on the deterministic repacked 2-bit `"cpu-sim"`
    /// simulation backend.
    pub fn from_packed_cpu_sim(packed: &PackedSpikingRwkv, lm_head_int8: bool) -> Self {
        let (state_layouts, state_flat_len, per_layer_decays) =
            Self::analyze_state_and_decays(packed);

        let blocks = packed
            .blocks
            .iter()
            .map(|b| {
                let tm = &b.time_mix;
                SimRwkvBlock {
                    ln1: b.ln1.clone(),
                    time_mix: SimTimeMix {
                        time_decay: tm.time_decay.clone(),
                        state_norm_scale: tm.state_norm_scale.clone(),
                        time_mix_r: tm.time_mix_r.clone(),
                        time_mix_k: tm.time_mix_k.clone(),
                        time_mix_v: tm.time_mix_v.clone(),
                        dynamic_decay: tm.dynamic_decay.as_ref().map(|dd| SimDynamicDecay {
                            time_decay_raw: dd.time_decay_raw.clone(),
                            time_mix_w: dd.time_mix_w.clone(),
                            decay_w1: dd.decay_w1.clone(),
                            decay_w2: dd.decay_w2.clone(),
                        }),
                        r_proj: SimContProj::from_packed(&tm.r_proj),
                        k_proj: SimContProj::from_packed(&tm.k_proj),
                        v_proj: SimContProj::from_packed(&tm.v_proj),
                        o_proj: SimSpikeProj::from_packed(&tm.o_proj),
                    },
                    ln2: b.ln2.clone(),
                    channel_mix: SimChannelMix {
                        time_mix_k: b.channel_mix.time_mix_k.clone(),
                        time_mix_r: b.channel_mix.time_mix_r.clone(),
                        k_proj: SimContProj::from_packed(&b.channel_mix.k_proj),
                        r_proj: SimContProj::from_packed(&b.channel_mix.r_proj),
                        v_proj: SimSpikeProj::from_packed(&b.channel_mix.v_proj),
                    },
                }
            })
            .collect();

        let d_model = packed.config.d_model;
        let vocab_size = packed.config.vocab_size;
        let lm_head = match (&packed.lm_head, lm_head_int8) {
            (Some(lin), false) => SimLmHead::Fp32 {
                weights: lin.weight.clone(),
                bias: lin.bias.clone(),
                col_major_by_in: true,
            },
            (None, false) => SimLmHead::Fp32 {
                weights: packed.embed_weight.clone(),
                bias: None,
                col_major_by_in: false,
            },
            (Some(lin), true) => {
                let (q_rows, row_scales) =
                    quantize_col_major_linear_rows_int8(&lin.weight, d_model, vocab_size);
                let (weights_packed_col_u32, d_words4) =
                    pack_int8_rows_warp_coalesced_u32(&q_rows, vocab_size, d_model);
                SimLmHead::Int8 {
                    weights_packed_col_u32,
                    row_scales,
                    bias: lin.bias.clone(),
                    d_words4,
                }
            }
            (None, true) => {
                let (q_rows, row_scales) =
                    quantize_lm_head_rows_int8(&packed.embed_weight, vocab_size, d_model);
                let (weights_packed_col_u32, d_words4) =
                    pack_int8_rows_warp_coalesced_u32(&q_rows, vocab_size, d_model);
                SimLmHead::Int8 {
                    weights_packed_col_u32,
                    row_scales,
                    bias: None,
                    d_words4,
                }
            }
        };

        let sim = CpuSimFastEngine {
            embed_weight: packed.embed_weight.clone(),
            blocks,
            ln_out: packed.ln_out.clone(),
            lm_head,
            scratch: Mutex::new(SimScratch::new(&packed.config)),
        };

        Self {
            config: packed.config.clone(),
            lm_head_int8,
            memory_report: packed.memory_report(),
            avg_w_zero: packed.avg_w_zero(),
            per_layer_decays,
            state_layouts,
            state_flat_len,
            cmix_k_prune: packed.cmix_k_prune_config(),
            cmix_k_col_norms: packed.cmix_k_col_norms.clone(),
            backend: FastGpuBackend::CpuSim(Box::new(sim)),
        }
    }

    fn analyze_state_and_decays(packed: &PackedSpikingRwkv) -> StateAndDecaysAnalysis {
        let d = packed.config.d_model;
        let mut cursor = 0usize;
        let mut layouts = Vec::with_capacity(packed.blocks.len());
        let mut per_layer_decays = Vec::with_capacity(packed.blocks.len());

        for (idx, b) in packed.blocks.iter().enumerate() {
            let d_ffn_l = packed.config.d_ffn_for_layer(idx);
            per_layer_decays.push((idx, b.time_mix.time_decay.clone()));
            let time_state_off = cursor;
            let time_lif_v_off = cursor + d;
            let time_prev_x_off = cursor + 2 * d;
            cursor += 3 * d;
            let chan_lif_v_off = cursor;
            cursor += d_ffn_l;
            let chan_prev_x_off = cursor;
            cursor += d;
            layouts.push(LayerStateOffsets {
                time_state_off,
                time_lif_v_off,
                time_prev_x_off,
                chan_lif_v_off,
                chan_d_ffn: d_ffn_l,
                chan_prev_x_off,
            });
        }

        (layouts, cursor, per_layer_decays)
    }

    fn build_hardware_gpu(
        packed: &PackedSpikingRwkv,
        lm_head_int8: bool,
        client: GpuFastClient,
        backend_name: &'static str,
    ) -> Self {
        let (state_layouts, state_flat_len, per_layer_decays) =
            Self::analyze_state_and_decays(packed);

        let d = packed.config.d_model;
        let max_d_ffn = packed.config.max_d_ffn();
        let vocab_size = packed.config.vocab_size;

        let dummy_ro_f32 = gpu_upload_f32(&client, &[0.0_f32]);
        let dummy_ro_u32 = gpu_upload_u32(&client, &[0u32]);
        let embed_weight = gpu_upload_f32(&client, &packed.embed_weight);

        let blocks: Vec<HwRwkvBlock> = packed
            .blocks
            .iter()
            .enumerate()
            .map(|(layer_idx, b)| {
                let tm = &b.time_mix;
                let mut tm_1d = pack_ln_params(&b.ln1, d);
                tm_1d.extend_from_slice(&tm.time_mix_r);
                tm_1d.extend_from_slice(&tm.time_mix_k);
                tm_1d.extend_from_slice(&tm.time_mix_v);

                let (decay_vec, dyn_decay, tm_lora_packed) = match &tm.dynamic_decay {
                    Some(PackedDynamicDecay {
                        time_decay_raw,
                        time_mix_w,
                        decay_w1,
                        decay_w2,
                    }) => {
                        tm_1d.extend_from_slice(time_mix_w);
                        let rank = decay_w1.d_out;
                        let packed_lora = if can_fuse_ln_tmix_shift_lora(d, true, rank) {
                            let mut combined = Vec::with_capacity(
                                tm_1d.len() + d * rank + rank + rank * d + d,
                            );
                            combined.extend_from_slice(&tm_1d);
                            combined.extend_from_slice(&decay_w1.weight);
                            match &decay_w1.bias {
                                Some(b1) => combined.extend_from_slice(b1),
                                None => combined.resize(combined.len() + rank, 0.0_f32),
                            }
                            combined.extend_from_slice(&decay_w2.weight);
                            match &decay_w2.bias {
                                Some(b2) => combined.extend_from_slice(b2),
                                None => combined.resize(combined.len() + d, 0.0_f32),
                            }
                            let len = combined.len();
                            Some(HwFusedTmLora {
                                tm_and_lora_params: gpu_upload_f32(&client, &combined),
                                tm_and_lora_params_len: len,
                                rank,
                                has_b1: decay_w1.bias.is_some(),
                                has_b2: decay_w2.bias.is_some(),
                                can_fuse_after_vproj: can_fuse_vproj_tmix_shift_lora(d, true, rank),
                            })
                        } else {
                            None
                        };
                        (
                            time_decay_raw.clone(),
                            Some(HwDynamicDecay {
                                decay_w1: GpuDenseLinear::upload(&client, decay_w1, &dummy_ro_f32),
                                decay_w2: GpuDenseLinear::upload(&client, decay_w2, &dummy_ro_f32),
                            }),
                            packed_lora,
                        )
                    }
                    None => {
                        let mut ds = Vec::with_capacity(2 * d);
                        ds.extend_from_slice(&tm.time_decay);
                        ds.extend_from_slice(&tm.state_norm_scale);
                        let packed_static = if can_fuse_ln_tmix_shift_lora(d, false, 0) {
                            let len = tm_1d.len();
                            Some(HwFusedTmLora {
                                tm_and_lora_params: gpu_upload_f32(&client, &tm_1d),
                                tm_and_lora_params_len: len,
                                rank: 0,
                                has_b1: false,
                                has_b2: false,
                                can_fuse_after_vproj: can_fuse_vproj_tmix_shift_lora(d, false, 0),
                            })
                        } else {
                            None
                        };
                        (ds, None, packed_static)
                    }
                };

                let rkv_fused = match (&tm.r_proj, &tm.k_proj, &tm.v_proj) {
                    (
                        PackedContProj::Int8Bit(rb),
                        PackedContProj::Int8Bit(kb),
                        PackedContProj::Int8Bit(vb),
                    ) if d.div_ceil(16) * 16 <= MAX_SHARED_FAST_DIM => {
                        let (r_pack, in_w) = repack_row_major_2bit_from_bitplanes(
                            rb.pos_masks(),
                            rb.neg_masks(),
                            rb.d_in(),
                            rb.d_out(),
                            rb.words_per_col(),
                        );
                        let (k_pack, _) = repack_row_major_2bit_from_bitplanes(
                            kb.pos_masks(),
                            kb.neg_masks(),
                            kb.d_in(),
                            kb.d_out(),
                            kb.words_per_col(),
                        );
                        let (v_pack, _) = repack_row_major_2bit_from_bitplanes(
                            vb.pos_masks(),
                            vb.neg_masks(),
                            vb.d_in(),
                            vb.d_out(),
                            vb.words_per_col(),
                        );
                        let mut concat = Vec::with_capacity(r_pack.len() * 3);
                        concat.extend_from_slice(&r_pack);
                        concat.extend_from_slice(&k_pack);
                        concat.extend_from_slice(&v_pack);
                        Some(HwFusedRkv {
                            in_words_per_out: in_w,
                            gamma_r: rb.gamma(),
                            gamma_k: kb.gamma(),
                            gamma_v: vb.gamma(),
                            packed_weights_rkv: gpu_upload_u32(&client, &concat),
                        })
                    }
                    _ => None,
                };

                let tm_params_len = tm_1d.len();
                let decay_params_len = decay_vec.len();
                let time_mix = HwTimeMix {
                    tm_params_1d: gpu_upload_f32(&client, &tm_1d),
                    tm_params_len,
                    ln1_eps: b.ln1.eps,
                    decay_params: gpu_upload_f32(&client, &decay_vec),
                    decay_params_len,
                    dynamic_decay: dyn_decay,
                    tm_lora_packed,
                    rkv_fused,
                    r_proj: HwContProj::upload(&client, &tm.r_proj, &dummy_ro_f32),
                    k_proj: HwContProj::upload(&client, &tm.k_proj, &dummy_ro_f32),
                    v_proj: HwContProj::upload(&client, &tm.v_proj, &dummy_ro_f32),
                    o_proj: HwSpikeProj::upload(&client, &tm.o_proj, &dummy_ro_f32),
                };

                let mut cm_1d = pack_ln_params(&b.ln2, d);
                cm_1d.extend_from_slice(&b.channel_mix.time_mix_k);
                cm_1d.extend_from_slice(&b.channel_mix.time_mix_r);
                let k_col_norms = gpu_upload_f32(&client, &packed.cmix_k_col_norms[layer_idx]);

                let kr_fused = match (&b.channel_mix.k_proj, &b.channel_mix.r_proj) {
                    (PackedContProj::Int8Bit(kb), PackedContProj::Int8Bit(rb))
                        if d.div_ceil(16) * 16 <= MAX_SHARED_FAST_DIM && kb.d_out() > 0 =>
                    {
                        let (k_pack, in_w) = repack_row_major_2bit_from_bitplanes(
                            kb.pos_masks(),
                            kb.neg_masks(),
                            kb.d_in(),
                            kb.d_out(),
                            kb.words_per_col(),
                        );
                        let (r_pack, _) = repack_row_major_2bit_from_bitplanes(
                            rb.pos_masks(),
                            rb.neg_masks(),
                            rb.d_in(),
                            rb.d_out(),
                            rb.words_per_col(),
                        );
                        let mut concat = Vec::with_capacity(k_pack.len() + r_pack.len());
                        concat.extend_from_slice(&k_pack);
                        concat.extend_from_slice(&r_pack);
                        Some(HwFusedCmKr {
                            d_ffn: kb.d_out(),
                            in_words_per_out: in_w,
                            gamma_k: kb.gamma(),
                            gamma_r: rb.gamma(),
                            packed_weights_kr: gpu_upload_u32(&client, &concat),
                        })
                    }
                    _ => None,
                };

                HwRwkvBlock {
                    time_mix,
                    channel_mix: HwChannelMix {
                        cm_params_1d: gpu_upload_f32(&client, &cm_1d),
                        ln2_eps: b.ln2.eps,
                        k_col_norms,
                        kr_fused,
                        k_proj: HwContProj::upload(&client, &b.channel_mix.k_proj, &dummy_ro_f32),
                        r_proj: HwContProj::upload(&client, &b.channel_mix.r_proj, &dummy_ro_f32),
                        v_proj: HwSpikeProj::upload(&client, &b.channel_mix.v_proj, &dummy_ro_f32),
                    },
                }
            })
            .collect();

        let ln_out_params_1d = gpu_upload_f32(&client, &pack_ln_params(&packed.ln_out, d));
        let ln_out_eps = packed.ln_out.eps;

        let lm_head = match (&packed.lm_head, lm_head_int8) {
            (Some(lin), false) => {
                let dense = GpuDenseLinear::upload(&client, lin, &dummy_ro_f32);
                HwLmHead::Fp32 {
                    weights: dense.weights,
                    bias: dense.bias,
                    bias_len: dense.bias_len,
                    has_bias: dense.has_bias,
                    col_major_by_in: true,
                }
            }
            (None, false) => HwLmHead::Fp32 {
                weights: embed_weight.clone(),
                bias: dummy_ro_f32.clone(),
                bias_len: 1,
                has_bias: false,
                col_major_by_in: false,
            },
            (Some(lin), true) => {
                let (q_rows, scales) =
                    quantize_col_major_linear_rows_int8(&lin.weight, d, vocab_size);
                let (packed_u32, d_words4) =
                    pack_int8_rows_warp_coalesced_u32(&q_rows, vocab_size, d);
                let (bias, bias_len, has_bias) = match &lin.bias {
                    Some(b) => (gpu_upload_f32(&client, b), b.len(), true),
                    None => (dummy_ro_f32.clone(), 1, false),
                };
                HwLmHead::Int8 {
                    weights_packed_col: gpu_upload_u32(&client, &packed_u32),
                    row_scales: gpu_upload_f32(&client, &scales),
                    bias,
                    bias_len,
                    has_bias,
                    d_words4,
                }
            }
            (None, true) => {
                let (q_rows, scales) =
                    quantize_lm_head_rows_int8(&packed.embed_weight, vocab_size, d);
                let (packed_u32, d_words4) =
                    pack_int8_rows_warp_coalesced_u32(&q_rows, vocab_size, d);
                HwLmHead::Int8 {
                    weights_packed_col: gpu_upload_u32(&client, &packed_u32),
                    row_scales: gpu_upload_f32(&client, &scales),
                    bias: dummy_ro_f32.clone(),
                    bias_len: 1,
                    has_bias: false,
                    d_words4,
                }
            }
        };

        let max_dim = d.max(max_d_ffn);
        let max_padded_in = max_dim.div_ceil(16) * 16;
        let has_dyn = packed.config.use_dynamic_decay;
        let xw_len = if has_dyn { d } else { 1 };
        let rank_len = if has_dyn {
            packed.config.decay_lora_rank.max(1)
        } else {
            1
        };
        let n_layers = packed.blocks.len().max(1);
        let idx_offset = 1 + n_layers;
        let idx_buf_len = idx_offset + max_dim;
        let logits_and_meta_len = vocab_size + n_layers;

        let zero_idx = vec![0u32; idx_buf_len];
        let x_rkv_and_dw_len = (4 * d).max(1);
        let scratch = HwScratch {
            x: gpu_alloc_f32(&client, d),
            h_norm: gpu_alloc_f32(&client, d),
            xr: gpu_alloc_f32(&client, d),
            xk: gpu_alloc_f32(&client, d),
            xv: gpu_alloc_f32(&client, d),
            x_rkv_and_dw: gpu_alloc_f32(&client, x_rkv_and_dw_len),
            x_rkv_and_dw_len,
            y_rkv: gpu_alloc_f32(&client, 3 * d),
            x_kr: gpu_alloc_f32(&client, 2 * d),
            xw: gpu_alloc_f32(&client, xw_len),
            xw_len,
            h_lora: gpu_alloc_f32(&client, rank_len),
            delta_w: gpu_alloc_f32(&client, xw_len),
            delta_w_len: xw_len,
            r_raw: gpu_alloc_f32(&client, d),
            k_raw: gpu_alloc_f32(&client, d),
            v_buf: gpu_alloc_f32(&client, d),
            spikes_f32: gpu_alloc_f32(&client, max_dim),
            active_idx_and_counts: gpu_upload_u32(&client, &zero_idx),
            idx_buf_len,
            idx_offset,
            active_val: gpu_alloc_i32(&client, max_dim),
            val_buf_len: max_dim,
            o_out: gpu_alloc_f32(&client, d),
            k_ffn: gpu_alloc_f32(&client, max_d_ffn),
            max_d_ffn,
            r_ch: gpu_alloc_f32(&client, d),
            kv_out: gpu_alloc_f32(&client, d),
            logits_and_meta: gpu_alloc_f32(&client, logits_and_meta_len),
            logits_and_meta_len,
            global_xq_i32: gpu_alloc_i32(&client, max_padded_in),
            global_xscale_f32: gpu_alloc_f32(&client, 1),
            dummy_ro_f32,
            dummy_ro_u32,
        };

        let hw = HwGpuFastEngine {
            client,
            backend_name,
            embed_weight,
            blocks,
            ln_out_params_1d,
            ln_out_eps,
            lm_head,
            scratch: Mutex::new(scratch),
        };

        Self {
            config: packed.config.clone(),
            lm_head_int8,
            memory_report: packed.memory_report(),
            avg_w_zero: packed.avg_w_zero(),
            per_layer_decays,
            state_layouts,
            state_flat_len,
            cmix_k_prune: packed.cmix_k_prune_config(),
            cmix_k_col_norms: packed.cmix_k_col_norms.clone(),
            backend: FastGpuBackend::Hardware(Box::new(hw)),
        }
    }

    /// Configures the runtime `ChannelMix.k_proj` input-sparsity mask verification hook.
    pub fn set_cmix_k_prune_config(&mut self, cfg: CmixKPruneConfig) {
        if let Err(msg) = cfg.validate() {
            panic!("{msg}");
        }
        self.cmix_k_prune = cfg;
    }

    /// Returns the active `ChannelMix.k_proj` input-sparsity mask configuration.
    #[inline]
    pub fn cmix_k_prune_config(&self) -> CmixKPruneConfig {
        self.cmix_k_prune
    }

    /// Returns `true` when executing on a real CubeCL hardware GPU (`"cuda"`, `"vulkan"`, or
    /// `"metal"`), and `false` when running on the `"cpu-sim"` simulation path.
    #[inline]
    pub fn is_hardware_gpu(&self) -> bool {
        matches!(self.backend, FastGpuBackend::Hardware(_))
    }

    /// Active execution backend label (`"cuda"`, `"vulkan"`, `"metal"`, or `"cpu-sim"`).
    #[inline]
    pub fn backend_label(&self) -> &'static str {
        match &self.backend {
            FastGpuBackend::Hardware(hw) => hw.backend_name,
            FastGpuBackend::CpuSim(_) => "cpu-sim",
        }
    }

    /// Human-readable fast-mode label (`"gpu-fast(event-2bit+lm_int8)"` or
    /// `"gpu-fast(event-2bit+lm_fp32)"`).
    #[inline]
    pub fn mode_label(&self) -> &'static str {
        if self.lm_head_int8 {
            "gpu-fast(event-2bit+lm_int8)"
        } else {
            "gpu-fast(event-2bit+lm_fp32)"
        }
    }

    /// Model configuration reference.
    #[inline]
    pub fn config(&self) -> &SpikingRwkvConfig {
        &self.config
    }

    /// Returns `true` when per-row symmetric INT8 `lm_head` quantization is enabled.
    #[inline]
    pub fn lm_head_int8(&self) -> bool {
        self.lm_head_int8
    }

    /// Initializes a zeroed `O(1)` device-resident [`GpuRwkvState`].
    pub fn init_state(&self) -> GpuRwkvState {
        let storage = match &self.backend {
            FastGpuBackend::Hardware(hw) => {
                let handle = gpu_alloc_f32(&hw.client, self.state_flat_len);
                launch_zero_f32_buffer(&hw.client, handle.clone(), self.state_flat_len);
                GpuStateStorage::Gpu {
                    client: hw.client.clone(),
                    handle,
                    flat_len: self.state_flat_len,
                }
            }
            FastGpuBackend::CpuSim(_) => GpuStateStorage::CpuSim {
                flat_f32: vec![0.0_f32; self.state_flat_len],
            },
        };

        GpuRwkvState {
            d_model: self.config.d_model,
            layouts: self.state_layouts.clone(),
            storage,
        }
    }

    /// Live memory accounting report matching [`PackedSpikingRwkv::memory_report`].
    #[inline]
    pub fn memory_report(&self) -> PackedMemoryReport {
        self.memory_report.clone()
    }

    /// Element-weighted ternary weight zero ratio across all packed ternary projections.
    #[inline]
    pub fn average_weight_zero_ratio(&self) -> f32 {
        self.avg_w_zero
    }

    /// Alias for [`Self::average_weight_zero_ratio`] matching [`crate::FastPackedSpikingRwkv::avg_w_zero`].
    #[inline]
    pub fn avg_w_zero(&self) -> f32 {
        self.avg_w_zero
    }

    /// Per-layer and aggregate `time_decay` half-life diagnostics report.
    pub fn decay_diagnostics(&self) -> DecayDiagnosticsReport {
        build_decay_diagnostics_report(&self.config, &self.per_layer_decays)
    }

    /// Computes theoretical per-token VRAM traffic in bytes at `avg_fire_rate`.
    #[inline]
    pub fn theoretical_vram_bytes_per_token(&self, avg_fire_rate: f32) -> u64 {
        estimate_gpu_fast_vram_bytes_per_token(&self.config, avg_fire_rate, self.lm_head_int8)
    }

    /// Exact number of CubeCL GPU kernel launches dispatched per token step for this model's
    /// active configuration (`lm_head_int8`, `cmix_k_prune`, dynamic decay, variable `d_ffn`, etc.).
    #[inline]
    pub fn estimated_kernel_launches_per_token(&self) -> usize {
        estimate_gpu_fast_kernel_launches_per_token(
            &self.config,
            self.lm_head_int8,
            self.cmix_k_prune,
        )
    }

    /// Executes a single-token `O(1)` forward step with **zero intermediate host synchronizations**
    /// on pure Spiking-RWKV × BitNet models, syncing once at the end to return
    /// `(logits [vocab_size], avg_fire_rate)`.
    pub fn forward_step(&self, token_id: usize, state: &mut GpuRwkvState) -> (Vec<f32>, f32) {
        self.forward_step_profiled(token_id, state, None)
    }

    /// Executes a single-token `O(1)` forward step with optional category-level GPU profiling.
    pub fn forward_step_profiled(
        &self,
        token_id: usize,
        state: &mut GpuRwkvState,
        profile: Option<&mut GpuProfileAccumulator>,
    ) -> (Vec<f32>, f32) {
        assert!(
            token_id < self.config.vocab_size,
            "token_id {token_id} out of range for vocab_size {}",
            self.config.vocab_size
        );
        assert_eq!(
            state.layouts.len(),
            self.state_layouts.len(),
            "GpuRwkvState layer count {} != model n_layers {}",
            state.layouts.len(),
            self.state_layouts.len()
        );

        match (&self.backend, profile) {
            (FastGpuBackend::Hardware(hw), None) => {
                self.forward_hardware_inner::<false>(hw, token_id, state, None)
            }
            (FastGpuBackend::Hardware(hw), Some(acc)) => {
                self.forward_hardware_inner::<true>(hw, token_id, state, Some(acc))
            }
            (FastGpuBackend::CpuSim(sim), None) => {
                self.forward_cpu_sim_inner::<false>(sim, token_id, state, None)
            }
            (FastGpuBackend::CpuSim(sim), Some(acc)) => {
                self.forward_cpu_sim_inner::<true>(sim, token_id, state, Some(acc))
            }
        }
    }

    fn total_spiking_neurons(&self) -> usize {
        let d = self.config.d_model;
        let sum_d_ffn: usize = self.state_layouts.iter().map(|l| l.chan_d_ffn).sum();
        let n_rwkv = self.per_layer_decays.len();
        n_rwkv * d + sum_d_ffn
    }

    fn forward_hardware_inner<const PROFILED: bool>(
        &self,
        hw: &HwGpuFastEngine,
        token_id: usize,
        state: &mut GpuRwkvState,
        profile: Option<&mut GpuProfileAccumulator>,
    ) -> (Vec<f32>, f32) {
        let state_handle = match &state.storage {
            GpuStateStorage::Gpu {
                handle, flat_len, ..
            } => {
                assert_eq!(*flat_len, self.state_flat_len);
                handle.clone()
            }
            GpuStateStorage::CpuSim { .. } => {
                panic!("cannot pass a CpuSim GpuRwkvState to a hardware FastGpuSpikingRwkv")
            }
        };

        let d = self.config.d_model;
        let vocab_size = self.config.vocab_size;
        let n_layers = hw.blocks.len();
        let lif = &self.config.lif;
        let use_tm_silu = self.config.use_dense_baseline || self.config.no_spike_ternary;
        let cm_act_mode = if self.config.use_dense_baseline {
            CMIX_ACT_RELU_SQ
        } else if self.config.no_spike_ternary {
            CMIX_ACT_SILU
        } else {
            CMIX_ACT_LIF
        };
        let client = &hw.client;

        let mut sc = hw
            .scratch
            .lock()
            .expect("FastGpuSpikingRwkv hardware scratch mutex poisoned");
        let sc = &mut *sc;

        let mut dispatch_us = 0.0_f64;
        let mut spike_bitlinear_us = 0.0_f64;
        let mut int8_bitlinear_us = 0.0_f64;
        let mut cmix_k_proj_us = 0.0_f64;
        let mut rwkv_decay_lif_us = 0.0_f64;
        let mut kernel_launches: usize = 0;

        let sync_and_split =
            |t_launch: Option<Instant>, dispatch_acc: &mut f64, exec_acc: &mut f64| {
                if let Some(t) = t_launch {
                    *dispatch_acc += t.elapsed().as_secs_f64() * 1e6;
                    let t_exec = Instant::now();
                    gpu_stream_sync(client, sc.dummy_ro_u32.clone());
                    *exec_acc += t_exec.elapsed().as_secs_f64() * 1e6;
                }
            };

        let launch_cont = |proj: &HwContProj,
                           x_in: GpuFastHandle,
                           out_h: GpuFastHandle,
                           xq_i32: &GpuFastHandle,
                           xsc_f32: &GpuFastHandle,
                           dummy_u32: &GpuFastHandle,
                           launches: &mut usize| {
            match proj {
                HwContProj::Int8Bit2 {
                    d_in,
                    d_out,
                    in_words_per_out,
                    gamma,
                    packed_row_major,
                } => {
                    launch_int8_bitlinear_gemv_into(
                        client,
                        x_in,
                        packed_row_major.clone(),
                        out_h,
                        Some((xq_i32.clone(), xsc_f32.clone())),
                        *d_in,
                        *d_out,
                        *in_words_per_out,
                        *gamma,
                    );
                    *launches += int8_bitlinear_launch_count(*d_in);
                }
                HwContProj::Dense(lin) => {
                    launch_lm_head_fp32_gemv_into(
                        client,
                        x_in,
                        lin.weights.clone(),
                        lin.bias.clone(),
                        lin.bias_len,
                        lin.has_bias,
                        dummy_u32.clone(),
                        1,
                        0,
                        false,
                        out_h,
                        lin.d_out,
                        lin.d_in,
                        lin.d_out,
                        true,
                        false,
                    );
                    *launches += 1;
                }
            }
        };

        let idx_offset = sc.idx_offset;
        let mut tm_shift_prepared = false;
        let mut tm_dw_in_packed = false;
        let mut ln_out_prepared = false;

        // 0. Embedding lookup + reset per-layer spike counters (+ fused Layer 0 ln1/shift/LoRA!)
        let t0 = PROFILED.then(Instant::now);
        if let Some((block0, lay0)) = hw.blocks.first().zip(self.state_layouts.first())
            && block0.time_mix.rkv_fused.is_some()
            && let Some(tm_lora) = &block0.time_mix.tm_lora_packed
        {
            launch_embed_ln_time_mix_shift_rkv_and_lora_into(
                client,
                hw.embed_weight.clone(),
                vocab_size,
                sc.x.clone(),
                sc.active_idx_and_counts.clone(),
                sc.idx_buf_len,
                tm_lora.tm_and_lora_params.clone(),
                tm_lora.tm_and_lora_params_len,
                state_handle.clone(),
                self.state_flat_len,
                sc.x_rkv_and_dw.clone(),
                sc.x_rkv_and_dw_len,
                token_id,
                d,
                tm_lora.rank,
                1,
                n_layers,
                lay0.time_prev_x_off,
                block0.time_mix.ln1_eps,
                block0.time_mix.dynamic_decay.is_some(),
                tm_lora.has_b1,
                tm_lora.has_b2,
            );
            kernel_launches += 1;
            tm_shift_prepared = true;
            tm_dw_in_packed = true;
        } else {
            launch_embed_lookup_and_reset_layer_spikes(
                client,
                hw.embed_weight.clone(),
                vocab_size,
                sc.x.clone(),
                sc.active_idx_and_counts.clone(),
                sc.idx_buf_len,
                token_id,
                d,
                1,
                n_layers,
            );
            kernel_launches += 1;
        }
        sync_and_split(t0, &mut dispatch_us, &mut rwkv_decay_lif_us);

        // 1. All residual blocks on GPU (ZERO intermediate host syncs; Phase 2 <= 6 launches/layer!)
        for (layer_idx, (block, lay)) in hw.blocks.iter().zip(self.state_layouts.iter()).enumerate()
        {
            let layer_spike_off = 1 + layer_idx;
            let tm = &block.time_mix;
            let has_dyn = tm.dynamic_decay.is_some();
            let use_fused_rkv = tm.rkv_fused.is_some();

            if !tm_shift_prepared {
                let t_shift = PROFILED.then(Instant::now);
                if use_fused_rkv && let Some(tm_lora) = &tm.tm_lora_packed {
                    launch_ln_time_mix_shift_rkv_and_lora_into(
                        client,
                        sc.x.clone(),
                        tm_lora.tm_and_lora_params.clone(),
                        tm_lora.tm_and_lora_params_len,
                        state_handle.clone(),
                        self.state_flat_len,
                        sc.x_rkv_and_dw.clone(),
                        sc.x_rkv_and_dw_len,
                        d,
                        tm_lora.rank,
                        lay.time_prev_x_off,
                        tm.ln1_eps,
                        has_dyn,
                        tm_lora.has_b1,
                        tm_lora.has_b2,
                    );
                    kernel_launches += 1;
                    tm_dw_in_packed = true;
                } else {
                    if use_fused_rkv {
                        launch_ln_and_time_mix_shift_rkv_into(
                            client,
                            sc.x.clone(),
                            tm.tm_params_1d.clone(),
                            tm.tm_params_len,
                            state_handle.clone(),
                            self.state_flat_len,
                            sc.x_rkv_and_dw.clone(),
                            sc.xw.clone(),
                            sc.xw_len,
                            d,
                            lay.time_prev_x_off,
                            tm.ln1_eps,
                            has_dyn,
                        );
                    } else {
                        launch_ln_and_time_mix_shift_into(
                            client,
                            sc.x.clone(),
                            tm.tm_params_1d.clone(),
                            tm.tm_params_len,
                            state_handle.clone(),
                            self.state_flat_len,
                            sc.xr.clone(),
                            sc.xk.clone(),
                            sc.xv.clone(),
                            sc.xw.clone(),
                            sc.xw_len,
                            d,
                            lay.time_prev_x_off,
                            tm.ln1_eps,
                            has_dyn,
                        );
                    }
                    kernel_launches += 1;
                    if let Some(dd) = &tm.dynamic_decay {
                        let rank = dd.decay_w1.d_out;
                        launch_dynamic_decay_lora_fused_into(
                            client,
                            sc.xw.clone(),
                            dd.decay_w1.weights.clone(),
                            dd.decay_w1.bias.clone(),
                            dd.decay_w1.bias_len,
                            dd.decay_w1.has_bias,
                            dd.decay_w2.weights.clone(),
                            dd.decay_w2.bias.clone(),
                            dd.decay_w2.bias_len,
                            dd.decay_w2.has_bias,
                            sc.h_lora.clone(),
                            sc.delta_w.clone(),
                            sc.dummy_ro_u32.clone(),
                            d,
                            rank,
                        );
                        kernel_launches += if d <= MAX_SHARED_FAST_DIM && rank <= 256 {
                            1
                        } else {
                            2
                        };
                    }
                    tm_dw_in_packed = false;
                }
                sync_and_split(t_shift, &mut dispatch_us, &mut rwkv_decay_lif_us);
            }
            tm_shift_prepared = false;

            let t_int8 = PROFILED.then(Instant::now);
            if let Some(rkv) = &tm.rkv_fused {
                launch_int8_bitlinear_rkv_fused_buf_into(
                    client,
                    sc.x_rkv_and_dw.clone(),
                    sc.x_rkv_and_dw_len,
                    rkv.packed_weights_rkv.clone(),
                    sc.y_rkv.clone(),
                    d,
                    rkv.in_words_per_out,
                    rkv.gamma_r,
                    rkv.gamma_k,
                    rkv.gamma_v,
                );
                kernel_launches += 1;
            } else {
                launch_cont(
                    &tm.r_proj,
                    sc.xr.clone(),
                    sc.r_raw.clone(),
                    &sc.global_xq_i32,
                    &sc.global_xscale_f32,
                    &sc.dummy_ro_u32,
                    &mut kernel_launches,
                );
                launch_cont(
                    &tm.k_proj,
                    sc.xk.clone(),
                    sc.k_raw.clone(),
                    &sc.global_xq_i32,
                    &sc.global_xscale_f32,
                    &sc.dummy_ro_u32,
                    &mut kernel_launches,
                );
                launch_cont(
                    &tm.v_proj,
                    sc.xv.clone(),
                    sc.v_buf.clone(),
                    &sc.global_xq_i32,
                    &sc.global_xscale_f32,
                    &sc.dummy_ro_u32,
                    &mut kernel_launches,
                );
            }
            sync_and_split(t_int8, &mut dispatch_us, &mut int8_bitlinear_us);

            let t_lif = PROFILED.then(Instant::now);
            let (dw_h, dw_len, dw_off) = if has_dyn {
                if tm_dw_in_packed {
                    (sc.x_rkv_and_dw.clone(), sc.x_rkv_and_dw_len, 3 * d)
                } else {
                    (sc.delta_w.clone(), sc.delta_w_len, 0)
                }
            } else {
                (sc.dummy_ro_f32.clone(), 1, 0)
            };
            if use_fused_rkv {
                launch_rwkv_lif_step_fused_packed_with_dw_offset_into(
                    client,
                    sc.y_rkv.clone(),
                    tm.decay_params.clone(),
                    tm.decay_params_len,
                    dw_h,
                    dw_len,
                    dw_off,
                    state_handle.clone(),
                    self.state_flat_len,
                    sc.spikes_f32.clone(),
                    sc.active_idx_and_counts.clone(),
                    sc.idx_buf_len,
                    sc.active_val.clone(),
                    sc.val_buf_len,
                    d,
                    lay.time_state_off,
                    lay.time_lif_v_off,
                    0,
                    layer_spike_off,
                    idx_offset,
                    lif,
                    has_dyn,
                    use_tm_silu,
                    true,
                );
            } else {
                launch_rwkv_lif_step_fused_into(
                    client,
                    sc.k_raw.clone(),
                    sc.v_buf.clone(),
                    tm.decay_params.clone(),
                    tm.decay_params_len,
                    dw_h,
                    dw_len,
                    state_handle.clone(),
                    self.state_flat_len,
                    sc.spikes_f32.clone(),
                    sc.active_idx_and_counts.clone(),
                    sc.idx_buf_len,
                    sc.active_val.clone(),
                    sc.val_buf_len,
                    d,
                    lay.time_state_off,
                    lay.time_lif_v_off,
                    0,
                    layer_spike_off,
                    idx_offset,
                    lif,
                    has_dyn,
                    use_tm_silu,
                    true,
                );
            }
            kernel_launches += 1;
            sync_and_split(t_lif, &mut dispatch_us, &mut rwkv_decay_lif_us);

            let (r_gate_handle, r_gate_len) = if use_fused_rkv {
                (sc.y_rkv.clone(), 3 * d)
            } else {
                (sc.r_raw.clone(), d)
            };
            let use_fused_kr = block.channel_mix.kr_fused.is_some();
            let mut cm_shift_prepared = false;

            match &tm.o_proj {
                HwSpikeProj::Bit2 {
                    d_in,
                    d_out,
                    out_words_per_in,
                    gamma,
                    packed_col_major,
                } => {
                    let t_spk = PROFILED.then(Instant::now);
                    if d <= MAX_SHARED_FAST_DIM && use_fused_kr {
                        // Phase 2 Fusion: SpikeBitLinear o_proj + Gate + Residual + ln2 + ChannelMix Shift!
                        launch_spike_bitlinear_gated_residual_and_ln_cmix_shift_into(
                            client,
                            sc.active_idx_and_counts.clone(),
                            sc.idx_buf_len,
                            sc.active_val.clone(),
                            sc.val_buf_len,
                            packed_col_major.clone(),
                            r_gate_handle,
                            r_gate_len,
                            sc.x.clone(),
                            block.channel_mix.cm_params_1d.clone(),
                            state_handle.clone(),
                            self.state_flat_len,
                            sc.x_kr.clone(),
                            *d_in,
                            *d_out,
                            *out_words_per_in,
                            0,
                            idx_offset,
                            0,
                            lay.chan_prev_x_off,
                            *gamma,
                            block.channel_mix.ln2_eps,
                        );
                        cm_shift_prepared = true;
                    } else {
                        launch_spike_bitlinear_gated_residual_into(
                            client,
                            sc.active_idx_and_counts.clone(),
                            sc.idx_buf_len,
                            sc.active_val.clone(),
                            sc.val_buf_len,
                            packed_col_major.clone(),
                            r_gate_handle,
                            r_gate_len,
                            sc.x.clone(),
                            *d_in,
                            *d_out,
                            *out_words_per_in,
                            0,
                            idx_offset,
                            0,
                            *gamma,
                        );
                    }
                    kernel_launches += 1;
                    sync_and_split(t_spk, &mut dispatch_us, &mut spike_bitlinear_us);
                }
                HwSpikeProj::Int8Bit2 {
                    d_in,
                    d_out,
                    in_words_per_out,
                    gamma,
                    packed_row_major,
                } => {
                    let t_o = PROFILED.then(Instant::now);
                    launch_int8_bitlinear_gemv_into(
                        client,
                        sc.spikes_f32.clone(),
                        packed_row_major.clone(),
                        sc.o_out.clone(),
                        Some((sc.global_xq_i32.clone(), sc.global_xscale_f32.clone())),
                        *d_in,
                        *d_out,
                        *in_words_per_out,
                        *gamma,
                    );
                    kernel_launches += int8_bitlinear_launch_count(*d_in);
                    sync_and_split(t_o, &mut dispatch_us, &mut int8_bitlinear_us);

                    let t_gate = PROFILED.then(Instant::now);
                    launch_sigmoid_gate_residual_add_into(
                        client,
                        r_gate_handle,
                        sc.o_out.clone(),
                        sc.x.clone(),
                        d,
                    );
                    kernel_launches += 1;
                    sync_and_split(t_gate, &mut dispatch_us, &mut rwkv_decay_lif_us);
                }
                HwSpikeProj::Dense(lin) => {
                    let t_spk = PROFILED.then(Instant::now);
                    launch_lm_head_fp32_gemv_into(
                        client,
                        sc.spikes_f32.clone(),
                        lin.weights.clone(),
                        lin.bias.clone(),
                        lin.bias_len,
                        lin.has_bias,
                        sc.dummy_ro_u32.clone(),
                        1,
                        0,
                        false,
                        sc.o_out.clone(),
                        lin.d_out,
                        lin.d_in,
                        lin.d_out,
                        true,
                        false,
                    );
                    kernel_launches += 1;
                    sync_and_split(t_spk, &mut dispatch_us, &mut spike_bitlinear_us);

                    let t_gate = PROFILED.then(Instant::now);
                    launch_sigmoid_gate_residual_add_into(
                        client,
                        r_gate_handle,
                        sc.o_out.clone(),
                        sc.x.clone(),
                        d,
                    );
                    kernel_launches += 1;
                    sync_and_split(t_gate, &mut dispatch_us, &mut rwkv_decay_lif_us);
                }
            }

            // ChannelMix (100% on GPU!)
            if !cm_shift_prepared || self.cmix_k_prune.is_enabled() {
                let t_cm_shift = PROFILED.then(Instant::now);
                if !cm_shift_prepared {
                    if use_fused_kr {
                        launch_ln_and_chan_mix_shift_kr_into(
                            client,
                            sc.x.clone(),
                            block.channel_mix.cm_params_1d.clone(),
                            state_handle.clone(),
                            self.state_flat_len,
                            sc.x_kr.clone(),
                            d,
                            lay.chan_prev_x_off,
                            block.channel_mix.ln2_eps,
                        );
                    } else {
                        launch_ln_and_chan_mix_shift_into(
                            client,
                            sc.x.clone(),
                            block.channel_mix.cm_params_1d.clone(),
                            state_handle.clone(),
                            self.state_flat_len,
                            sc.xk.clone(),
                            sc.xr.clone(),
                            d,
                            lay.chan_prev_x_off,
                            block.channel_mix.ln2_eps,
                        );
                    }
                    kernel_launches += 1;
                }
                if self.cmix_k_prune.is_enabled() {
                    let (xk_target, xk_buf_len) = if use_fused_kr {
                        (sc.x_kr.clone(), 2 * d)
                    } else {
                        (sc.xk.clone(), d)
                    };
                    match self.cmix_k_prune.mode {
                        CmixKPruneMode::None => {}
                        CmixKPruneMode::Int8Zero => {
                            launch_cmix_k_prune_int8_zero_buf_into(
                                client, xk_target, xk_buf_len, d,
                            );
                            kernel_launches += 1;
                        }
                        CmixKPruneMode::Teal => {
                            let n_zero =
                                ((self.cmix_k_prune.sparsity as f64) * (d as f64)).floor() as usize;
                            if n_zero > 0 {
                                launch_cmix_k_prune_topk_buf_into(
                                    client,
                                    xk_target,
                                    xk_buf_len,
                                    sc.dummy_ro_f32.clone(),
                                    1,
                                    d,
                                    n_zero,
                                    false,
                                );
                                kernel_launches += 1;
                            }
                        }
                        CmixKPruneMode::Wina => {
                            let n_zero =
                                ((self.cmix_k_prune.sparsity as f64) * (d as f64)).floor() as usize;
                            if n_zero > 0 {
                                launch_cmix_k_prune_topk_buf_into(
                                    client,
                                    xk_target,
                                    xk_buf_len,
                                    block.channel_mix.k_col_norms.clone(),
                                    d,
                                    d,
                                    n_zero,
                                    true,
                                );
                                kernel_launches += 1;
                            }
                        }
                    }
                }
                sync_and_split(t_cm_shift, &mut dispatch_us, &mut rwkv_decay_lif_us);
            }

            if let Some(kr) = &block.channel_mix.kr_fused {
                // Phase 2 Fusion B: Fused ChannelMix k_proj + r_proj in 1 launch (0 idle cubes!)
                let t_cm_kr = PROFILED.then(Instant::now);
                launch_int8_bitlinear_kr_fused_into(
                    client,
                    sc.x_kr.clone(),
                    kr.packed_weights_kr.clone(),
                    sc.k_ffn.clone(),
                    sc.max_d_ffn,
                    sc.r_ch.clone(),
                    d,
                    kr.d_ffn,
                    kr.in_words_per_out,
                    kr.gamma_k,
                    kr.gamma_r,
                );
                kernel_launches += 1;
                if let Some(t) = t_cm_kr {
                    dispatch_us += t.elapsed().as_secs_f64() * 1e6;
                    let t_exec = Instant::now();
                    gpu_stream_sync(client, sc.dummy_ro_u32.clone());
                    let kr_exec = t_exec.elapsed().as_secs_f64() * 1e6;
                    int8_bitlinear_us += kr_exec;
                    let k_share = (kr.d_ffn as f64) / ((kr.d_ffn + d) as f64);
                    cmix_k_proj_us += kr_exec * k_share;
                }
            } else {
                let t_cm_k = PROFILED.then(Instant::now);
                launch_cont(
                    &block.channel_mix.k_proj,
                    sc.xk.clone(),
                    sc.k_ffn.clone(),
                    &sc.global_xq_i32,
                    &sc.global_xscale_f32,
                    &sc.dummy_ro_u32,
                    &mut kernel_launches,
                );
                if let Some(t) = t_cm_k {
                    dispatch_us += t.elapsed().as_secs_f64() * 1e6;
                    let t_exec = Instant::now();
                    gpu_stream_sync(client, sc.dummy_ro_u32.clone());
                    let k_exec = t_exec.elapsed().as_secs_f64() * 1e6;
                    cmix_k_proj_us += k_exec;
                    int8_bitlinear_us += k_exec;
                }

                let t_cm_r = PROFILED.then(Instant::now);
                launch_cont(
                    &block.channel_mix.r_proj,
                    sc.xr.clone(),
                    sc.r_ch.clone(),
                    &sc.global_xq_i32,
                    &sc.global_xscale_f32,
                    &sc.dummy_ro_u32,
                    &mut kernel_launches,
                );
                sync_and_split(t_cm_r, &mut dispatch_us, &mut int8_bitlinear_us);
            }

            let t_cm_lif = PROFILED.then(Instant::now);
            let d_ffn = lay.chan_d_ffn;
            launch_channel_mix_lif_step_fused_act_into(
                client,
                sc.k_ffn.clone(),
                state_handle.clone(),
                self.state_flat_len,
                sc.spikes_f32.clone(),
                sc.active_idx_and_counts.clone(),
                sc.idx_buf_len,
                sc.active_val.clone(),
                sc.val_buf_len,
                d_ffn,
                lay.chan_lif_v_off,
                0,
                layer_spike_off,
                idx_offset,
                lif,
                cm_act_mode,
                true,
            );
            kernel_launches += 1;
            sync_and_split(t_cm_lif, &mut dispatch_us, &mut rwkv_decay_lif_us);

            match &block.channel_mix.v_proj {
                HwSpikeProj::Bit2 {
                    d_in,
                    d_out,
                    out_words_per_in,
                    gamma,
                    packed_col_major,
                } => {
                    let t_cm_spk = PROFILED.then(Instant::now);
                    if layer_idx + 1 < n_layers
                        && let Some(next_block) = hw.blocks.get(layer_idx + 1)
                        && let Some(next_lay) = self.state_layouts.get(layer_idx + 1)
                        && next_block.time_mix.rkv_fused.is_some()
                        && let Some(next_tm_lora) = &next_block.time_mix.tm_lora_packed
                        && next_tm_lora.can_fuse_after_vproj
                    {
                        // Phase 2 Fusion: ChannelMix v_proj + Gate + Residual + NEXT ln1/shift/LoRA!
                        launch_spike_bitlinear_gated_residual_and_ln_tmix_shift_lora_into(
                            client,
                            sc.active_idx_and_counts.clone(),
                            sc.idx_buf_len,
                            sc.active_val.clone(),
                            sc.val_buf_len,
                            packed_col_major.clone(),
                            sc.r_ch.clone(),
                            sc.x.clone(),
                            next_tm_lora.tm_and_lora_params.clone(),
                            next_tm_lora.tm_and_lora_params_len,
                            state_handle.clone(),
                            self.state_flat_len,
                            sc.x_rkv_and_dw.clone(),
                            sc.x_rkv_and_dw_len,
                            *d_in,
                            *d_out,
                            next_tm_lora.rank,
                            *out_words_per_in,
                            0,
                            idx_offset,
                            next_lay.time_prev_x_off,
                            *gamma,
                            next_block.time_mix.ln1_eps,
                            next_block.time_mix.dynamic_decay.is_some(),
                            next_tm_lora.has_b1,
                            next_tm_lora.has_b2,
                        );
                        tm_shift_prepared = true;
                        tm_dw_in_packed = true;
                    } else if layer_idx + 1 == n_layers && d <= MAX_SHARED_FAST_DIM {
                        // Phase 2 Fusion: Last-layer ChannelMix v_proj + Gate + Residual + final ln_out!
                        launch_spike_bitlinear_gated_residual_and_ln_out_into(
                            client,
                            sc.active_idx_and_counts.clone(),
                            sc.idx_buf_len,
                            sc.active_val.clone(),
                            sc.val_buf_len,
                            packed_col_major.clone(),
                            sc.r_ch.clone(),
                            sc.x.clone(),
                            hw.ln_out_params_1d.clone(),
                            sc.h_norm.clone(),
                            *d_in,
                            *d_out,
                            *out_words_per_in,
                            0,
                            idx_offset,
                            *gamma,
                            hw.ln_out_eps,
                        );
                        ln_out_prepared = true;
                    } else {
                        launch_spike_bitlinear_gated_residual_into(
                            client,
                            sc.active_idx_and_counts.clone(),
                            sc.idx_buf_len,
                            sc.active_val.clone(),
                            sc.val_buf_len,
                            packed_col_major.clone(),
                            sc.r_ch.clone(),
                            d,
                            sc.x.clone(),
                            *d_in,
                            *d_out,
                            *out_words_per_in,
                            0,
                            idx_offset,
                            0,
                            *gamma,
                        );
                    }
                    kernel_launches += 1;
                    sync_and_split(t_cm_spk, &mut dispatch_us, &mut spike_bitlinear_us);
                }
                HwSpikeProj::Int8Bit2 {
                    d_in,
                    d_out,
                    in_words_per_out,
                    gamma,
                    packed_row_major,
                } => {
                    let t_cm_v = PROFILED.then(Instant::now);
                    launch_int8_bitlinear_gemv_into(
                        client,
                        sc.spikes_f32.clone(),
                        packed_row_major.clone(),
                        sc.kv_out.clone(),
                        Some((sc.global_xq_i32.clone(), sc.global_xscale_f32.clone())),
                        *d_in,
                        *d_out,
                        *in_words_per_out,
                        *gamma,
                    );
                    kernel_launches += int8_bitlinear_launch_count(*d_in);
                    sync_and_split(t_cm_v, &mut dispatch_us, &mut int8_bitlinear_us);

                    let t_cm_gate = PROFILED.then(Instant::now);
                    launch_sigmoid_gate_residual_add_into(
                        client,
                        sc.r_ch.clone(),
                        sc.kv_out.clone(),
                        sc.x.clone(),
                        d,
                    );
                    kernel_launches += 1;
                    sync_and_split(t_cm_gate, &mut dispatch_us, &mut rwkv_decay_lif_us);
                }
                HwSpikeProj::Dense(lin) => {
                    let t_cm_spk = PROFILED.then(Instant::now);
                    launch_lm_head_fp32_gemv_into(
                        client,
                        sc.spikes_f32.clone(),
                        lin.weights.clone(),
                        lin.bias.clone(),
                        lin.bias_len,
                        lin.has_bias,
                        sc.dummy_ro_u32.clone(),
                        1,
                        0,
                        false,
                        sc.kv_out.clone(),
                        lin.d_out,
                        lin.d_in,
                        lin.d_out,
                        true,
                        false,
                    );
                    kernel_launches += 1;
                    sync_and_split(t_cm_spk, &mut dispatch_us, &mut spike_bitlinear_us);

                    let t_cm_gate = PROFILED.then(Instant::now);
                    launch_sigmoid_gate_residual_add_into(
                        client,
                        sc.r_ch.clone(),
                        sc.kv_out.clone(),
                        sc.x.clone(),
                        d,
                    );
                    kernel_launches += 1;
                    sync_and_split(t_cm_gate, &mut dispatch_us, &mut rwkv_decay_lif_us);
                }
            }
        }

        // 2. Final LayerNorm (if not fused into final v_proj) + LM Head (with inline per-layer spike meta!)
        let t_lm = PROFILED.then(Instant::now);
        if !ln_out_prepared {
            launch_layer_norm_1d_into(
                client,
                sc.x.clone(),
                hw.ln_out_params_1d.clone(),
                sc.h_norm.clone(),
                d,
                hw.ln_out_eps,
            );
            kernel_launches += 1;
        }
        match &hw.lm_head {
            HwLmHead::Fp32 {
                weights,
                bias,
                bias_len,
                has_bias,
                col_major_by_in,
            } => {
                launch_lm_head_fp32_gemv_with_meta_into(
                    client,
                    sc.h_norm.clone(),
                    weights.clone(),
                    bias.clone(),
                    *bias_len,
                    *has_bias,
                    sc.active_idx_and_counts.clone(),
                    sc.idx_buf_len,
                    1,
                    n_layers,
                    true,
                    sc.logits_and_meta.clone(),
                    sc.logits_and_meta_len,
                    d,
                    vocab_size,
                    *col_major_by_in,
                    false,
                );
                kernel_launches += 1;
            }
            HwLmHead::Int8 {
                weights_packed_col,
                row_scales,
                bias,
                bias_len,
                has_bias,
                d_words4,
            } => {
                launch_lm_head_int8_gemv_with_meta_into(
                    client,
                    sc.h_norm.clone(),
                    weights_packed_col.clone(),
                    row_scales.clone(),
                    bias.clone(),
                    *bias_len,
                    *has_bias,
                    sc.active_idx_and_counts.clone(),
                    sc.idx_buf_len,
                    1,
                    n_layers,
                    true,
                    sc.logits_and_meta.clone(),
                    sc.logits_and_meta_len,
                    Some((sc.global_xq_i32.clone(), sc.global_xscale_f32.clone())),
                    vocab_size,
                    d,
                    *d_words4,
                );
                kernel_launches += if d_words4 * 4 <= MAX_SHARED_FAST_DIM {
                    1
                } else {
                    2
                };
            }
        }
        let mut lm_head_us = 0.0_f64;
        sync_and_split(t_lm, &mut dispatch_us, &mut lm_head_us);
        debug_assert_eq!(kernel_launches, self.estimated_kernel_launches_per_token());

        // 3. ONE single host readback of `[vocab_size + n_layers]` floats (logits + per-layer active spikes)
        let t_sync = PROFILED.then(Instant::now);
        let mut raw = gpu_read_f32(client, sc.logits_and_meta.clone(), sc.logits_and_meta_len);
        let d2h_sync_us = t_sync.map_or(0.0, |t| t.elapsed().as_secs_f64() * 1e6);

        let layer_meta = raw.split_off(vocab_size);
        let mut active_spikes = 0usize;
        let mut layer_fire_rates = Vec::with_capacity(n_layers);
        for (idx, lay) in self.state_layouts.iter().enumerate() {
            let l_active = layer_meta
                .get(idx)
                .copied()
                .unwrap_or(0.0_f32)
                .round()
                .max(0.0_f32) as usize;
            active_spikes += l_active;
            let l_neurons = d + lay.chan_d_ffn;
            let fr = if l_neurons > 0 {
                (l_active as f32) / (l_neurons as f32)
            } else {
                0.0_f32
            };
            layer_fire_rates.push(fr);
        }

        let total_neurons = self.total_spiking_neurons();
        let avg_fire_rate = if total_neurons > 0 {
            (active_spikes as f32) / (total_neurons as f32)
        } else {
            0.0_f32
        };

        if let Some(acc) = profile {
            let step_bytes = self.theoretical_vram_bytes_per_token(avg_fire_rate);
            let step_read_bytes = estimate_gpu_fast_vram_read_bytes_per_token(
                &self.config,
                &layer_fire_rates,
                avg_fire_rate,
                self.lm_head_int8,
            );
            acc.record_step_with_launches(
                dispatch_us,
                spike_bitlinear_us,
                int8_bitlinear_us,
                cmix_k_proj_us,
                rwkv_decay_lif_us,
                lm_head_us,
                self.lm_head_int8,
                d2h_sync_us,
                step_bytes,
                step_read_bytes,
                &layer_fire_rates,
                kernel_launches,
            );
        }

        (raw, avg_fire_rate)
    }

    fn forward_cpu_sim_inner<const PROFILED: bool>(
        &self,
        sim: &CpuSimFastEngine,
        token_id: usize,
        state: &mut GpuRwkvState,
        profile: Option<&mut GpuProfileAccumulator>,
    ) -> (Vec<f32>, f32) {
        let flat = match &mut state.storage {
            GpuStateStorage::CpuSim { flat_f32 } => {
                assert_eq!(flat_f32.len(), self.state_flat_len);
                flat_f32.as_mut_slice()
            }
            GpuStateStorage::Gpu { .. } => {
                panic!("cannot pass a hardware GPU GpuRwkvState to a cpu-sim FastGpuSpikingRwkv")
            }
        };

        let d = self.config.d_model;
        let vocab_size = self.config.vocab_size;
        let lif = &self.config.lif;
        let use_tm_silu = self.config.use_dense_baseline || self.config.no_spike_ternary;
        let cm_act_mode = if self.config.use_dense_baseline {
            CMIX_ACT_RELU_SQ
        } else if self.config.no_spike_ternary {
            CMIX_ACT_SILU
        } else {
            CMIX_ACT_LIF
        };

        let mut sc = sim
            .scratch
            .lock()
            .expect("FastGpuSpikingRwkv cpu-sim scratch mutex poisoned");
        let sc = &mut *sc;

        let mut spike_bitlinear_us = 0.0_f64;
        let mut int8_bitlinear_us = 0.0_f64;
        let mut cmix_k_proj_us = 0.0_f64;
        let mut rwkv_decay_lif_us = 0.0_f64;

        let t0 = PROFILED.then(Instant::now);
        sc.x.copy_from_slice(&sim.embed_weight[token_id * d..(token_id + 1) * d]);
        if let Some(t) = t0 {
            rwkv_decay_lif_us += t.elapsed().as_secs_f64() * 1e6;
        }

        let mut active_spikes = 0usize;
        let mut layer_fire_rates = Vec::with_capacity(sim.blocks.len());

        for (layer_idx, (block, lay)) in sim.blocks.iter().zip(self.state_layouts.iter()).enumerate() {
            let t_ln1 = PROFILED.then(Instant::now);
            block.ln1.forward_into(&sc.x, &mut sc.h);
            if let Some(t) = t_ln1 {
                rwkv_decay_lif_us += t.elapsed().as_secs_f64() * 1e6;
            }

            let tm = &block.time_mix;
            let t_shift = PROFILED.then(Instant::now);
            {
                let prev_x = &mut flat[lay.time_prev_x_off..lay.time_prev_x_off + d];
                mix_vec_into(&sc.h, prev_x, &tm.time_mix_r, &mut sc.xr);
                mix_vec_into(&sc.h, prev_x, &tm.time_mix_k, &mut sc.xk);
                mix_vec_into(&sc.h, prev_x, &tm.time_mix_v, &mut sc.xv);
                if let Some(dd) = &tm.dynamic_decay {
                    mix_vec_into(&sc.h, prev_x, &dd.time_mix_w, &mut sc.xw);
                    lm_head_fp32_gemv_into_cpu(
                        &sc.xw,
                        &dd.decay_w1.weight,
                        dd.decay_w1.bias.as_deref(),
                        dd.decay_w1.d_in,
                        dd.decay_w1.d_out,
                        true,
                        true,
                        &mut sc.h_lora,
                    );
                    lm_head_fp32_gemv_into_cpu(
                        &sc.h_lora,
                        &dd.decay_w2.weight,
                        dd.decay_w2.bias.as_deref(),
                        dd.decay_w2.d_in,
                        dd.decay_w2.d_out,
                        true,
                        false,
                        &mut sc.delta_w,
                    );
                }
                prev_x.copy_from_slice(&sc.h);
            }
            if let Some(t) = t_shift {
                rwkv_decay_lif_us += t.elapsed().as_secs_f64() * 1e6;
            }

            let t_int8 = PROFILED.then(Instant::now);
            tm.r_proj.forward_into(&sc.xr, &mut sc.r_raw, &mut sc.x_q_i32);
            tm.k_proj.forward_into(&sc.xk, &mut sc.k_raw, &mut sc.x_q_i32);
            tm.v_proj.forward_into(&sc.xv, &mut sc.v_buf, &mut sc.x_q_i32);
            if let Some(t) = t_int8 {
                int8_bitlinear_us += t.elapsed().as_secs_f64() * 1e6;
            }

            let t_lif = PROFILED.then(Instant::now);
            let k_active = {
                assert_eq!(lay.time_lif_v_off, lay.time_state_off + d);
                let (ts_slice, tlv_slice) =
                    flat[lay.time_state_off..lay.time_state_off + 2 * d].split_at_mut(d);
                if let Some(dd) = &tm.dynamic_decay {
                    rwkv_lif_step_fused_cpu(
                        &sc.k_raw,
                        &sc.v_buf,
                        &dd.time_decay_raw,
                        None,
                        Some(&sc.delta_w),
                        ts_slice,
                        tlv_slice,
                        &mut sc.spikes_f32[..d],
                        &mut sc.active_idx[..d],
                        &mut sc.active_val[..d],
                        lif,
                        use_tm_silu,
                    )
                } else {
                    rwkv_lif_step_fused_cpu(
                        &sc.k_raw,
                        &sc.v_buf,
                        &tm.time_decay,
                        Some(&tm.state_norm_scale),
                        None,
                        ts_slice,
                        tlv_slice,
                        &mut sc.spikes_f32[..d],
                        &mut sc.active_idx[..d],
                        &mut sc.active_val[..d],
                        lif,
                        use_tm_silu,
                    )
                }
            };
            active_spikes += k_active;
            if let Some(t) = t_lif {
                rwkv_decay_lif_us += t.elapsed().as_secs_f64() * 1e6;
            }

            let t_spk = PROFILED.then(Instant::now);
            let o_is_int8 = matches!(tm.o_proj, SimSpikeProj::Int8Bit2 { .. });
            match &tm.o_proj {
                SimSpikeProj::Bit2 {
                    d_in,
                    d_out,
                    out_words_per_in,
                    gamma,
                    packed_col_major_2bit,
                } => {
                    spike_bitlinear_event_driven_into_cpu(
                        &sc.active_idx,
                        &sc.active_val,
                        k_active,
                        packed_col_major_2bit,
                        *d_in,
                        *d_out,
                        *out_words_per_in,
                        *gamma,
                        &mut sc.o_out,
                        &mut sc.acc_i32,
                    );
                }
                SimSpikeProj::Int8Bit2 {
                    d_in,
                    d_out,
                    in_words_per_out,
                    gamma,
                    packed_row_major_2bit,
                } => {
                    int8_bitlinear_2bit_gemv_into_cpu(
                        &sc.spikes_f32[..d],
                        packed_row_major_2bit,
                        *d_in,
                        *d_out,
                        *in_words_per_out,
                        *gamma,
                        &mut sc.o_out,
                        &mut sc.x_q_i32,
                    );
                }
                SimSpikeProj::Dense(lin) => {
                    lm_head_fp32_gemv_into_cpu(
                        &sc.spikes_f32[..d],
                        &lin.weight,
                        lin.bias.as_deref(),
                        lin.d_in,
                        lin.d_out,
                        true,
                        false,
                        &mut sc.o_out,
                    );
                }
            }
            if let Some(t) = t_spk {
                let us = t.elapsed().as_secs_f64() * 1e6;
                if o_is_int8 {
                    int8_bitlinear_us += us;
                } else {
                    spike_bitlinear_us += us;
                }
            }

            let t_gate = PROFILED.then(Instant::now);
            for c in 0..d {
                sc.x[c] += sigmoid_f32(sc.r_raw[c]) * sc.o_out[c];
            }
            if let Some(t) = t_gate {
                rwkv_decay_lif_us += t.elapsed().as_secs_f64() * 1e6;
            }

            // ChannelMix
            let t_cm_shift = PROFILED.then(Instant::now);
            block.ln2.forward_into(&sc.x, &mut sc.h);
            {
                let c_prev_x = &mut flat[lay.chan_prev_x_off..lay.chan_prev_x_off + d];
                mix_vec_into(&sc.h, c_prev_x, &block.channel_mix.time_mix_k, &mut sc.xk);
                mix_vec_into(&sc.h, c_prev_x, &block.channel_mix.time_mix_r, &mut sc.xr);
                c_prev_x.copy_from_slice(&sc.h);
            }
            if self.cmix_k_prune.is_enabled() {
                let _ = apply_cmix_k_prune_mask(
                    &mut sc.xk,
                    self.cmix_k_prune,
                    Some(&self.cmix_k_col_norms[layer_idx]),
                );
            }
            if let Some(t) = t_cm_shift {
                rwkv_decay_lif_us += t.elapsed().as_secs_f64() * 1e6;
            }

            let d_ffn = lay.chan_d_ffn;
            let t_cm_k = PROFILED.then(Instant::now);
            block
                .channel_mix
                .k_proj
                .forward_into(&sc.xk, &mut sc.k_ffn[..d_ffn], &mut sc.x_q_i32);
            if let Some(t) = t_cm_k {
                let us = t.elapsed().as_secs_f64() * 1e6;
                cmix_k_proj_us += us;
                int8_bitlinear_us += us;
            }

            let t_cm_r = PROFILED.then(Instant::now);
            block
                .channel_mix
                .r_proj
                .forward_into(&sc.xr, &mut sc.r_ch, &mut sc.x_q_i32);
            if let Some(t) = t_cm_r {
                int8_bitlinear_us += t.elapsed().as_secs_f64() * 1e6;
            }

            let t_cm_lif = PROFILED.then(Instant::now);
            let cm_k_active = {
                let c_lif_v = &mut flat[lay.chan_lif_v_off..lay.chan_lif_v_off + d_ffn];
                channel_mix_lif_step_fused_cpu_with_act(
                    &sc.k_ffn[..d_ffn],
                    c_lif_v,
                    &mut sc.spikes_f32[..d_ffn],
                    &mut sc.active_idx[..d_ffn],
                    &mut sc.active_val[..d_ffn],
                    lif,
                    cm_act_mode,
                )
            };
            active_spikes += cm_k_active;
            let layer_neurons = d + d_ffn;
            layer_fire_rates.push(if layer_neurons > 0 {
                ((k_active + cm_k_active) as f32) / (layer_neurons as f32)
            } else {
                0.0_f32
            });
            if let Some(t) = t_cm_lif {
                rwkv_decay_lif_us += t.elapsed().as_secs_f64() * 1e6;
            }

            let t_cm_spk = PROFILED.then(Instant::now);
            let v_is_int8 = matches!(block.channel_mix.v_proj, SimSpikeProj::Int8Bit2 { .. });
            match &block.channel_mix.v_proj {
                SimSpikeProj::Bit2 {
                    d_in,
                    d_out,
                    out_words_per_in,
                    gamma,
                    packed_col_major_2bit,
                } => {
                    spike_bitlinear_event_driven_into_cpu(
                        &sc.active_idx,
                        &sc.active_val,
                        cm_k_active,
                        packed_col_major_2bit,
                        *d_in,
                        *d_out,
                        *out_words_per_in,
                        *gamma,
                        &mut sc.kv_out,
                        &mut sc.acc_i32,
                    );
                }
                SimSpikeProj::Int8Bit2 {
                    d_in,
                    d_out,
                    in_words_per_out,
                    gamma,
                    packed_row_major_2bit,
                } => {
                    int8_bitlinear_2bit_gemv_into_cpu(
                        &sc.spikes_f32[..d_ffn],
                        packed_row_major_2bit,
                        *d_in,
                        *d_out,
                        *in_words_per_out,
                        *gamma,
                        &mut sc.kv_out,
                        &mut sc.x_q_i32,
                    );
                }
                SimSpikeProj::Dense(lin) => {
                    lm_head_fp32_gemv_into_cpu(
                        &sc.spikes_f32[..d_ffn],
                        &lin.weight,
                        lin.bias.as_deref(),
                        lin.d_in,
                        lin.d_out,
                        true,
                        false,
                        &mut sc.kv_out,
                    );
                }
            }
            if let Some(t) = t_cm_spk {
                let us = t.elapsed().as_secs_f64() * 1e6;
                if v_is_int8 {
                    int8_bitlinear_us += us;
                } else {
                    spike_bitlinear_us += us;
                }
            }

            let t_cm_gate = PROFILED.then(Instant::now);
            for c in 0..d {
                sc.x[c] += sigmoid_f32(sc.r_ch[c]) * sc.kv_out[c];
            }
            if let Some(t) = t_cm_gate {
                rwkv_decay_lif_us += t.elapsed().as_secs_f64() * 1e6;
            }
        }

        let t_lm = PROFILED.then(Instant::now);
        sim.ln_out.forward_into(&sc.x, &mut sc.h);
        let mut logits = vec![0.0_f32; vocab_size];
        match &sim.lm_head {
            SimLmHead::Fp32 {
                weights,
                bias,
                col_major_by_in,
            } => {
                lm_head_fp32_gemv_into_cpu(
                    &sc.h,
                    weights,
                    bias.as_deref(),
                    d,
                    vocab_size,
                    *col_major_by_in,
                    false,
                    &mut logits,
                );
            }
            SimLmHead::Int8 {
                weights_packed_col_u32,
                row_scales,
                bias,
                d_words4,
            } => {
                lm_head_int8_gemv_into_cpu(
                    &sc.h,
                    weights_packed_col_u32,
                    row_scales,
                    bias.as_deref(),
                    vocab_size,
                    d,
                    *d_words4,
                    &mut logits,
                    &mut sc.x_q_i32,
                );
            }
        }
        let lm_head_us = t_lm.map_or(0.0, |t| t.elapsed().as_secs_f64() * 1e6);

        let total_neurons = self.total_spiking_neurons();
        let avg_fire_rate = if total_neurons > 0 {
            (active_spikes as f32) / (total_neurons as f32)
        } else {
            0.0_f32
        };

        if let Some(acc) = profile {
            let step_bytes = self.theoretical_vram_bytes_per_token(avg_fire_rate);
            let step_read_bytes = estimate_gpu_fast_vram_read_bytes_per_token(
                &self.config,
                &layer_fire_rates,
                avg_fire_rate,
                self.lm_head_int8,
            );
            acc.record_step_with_launches(
                0.0,
                spike_bitlinear_us,
                int8_bitlinear_us,
                cmix_k_proj_us,
                rwkv_decay_lif_us,
                lm_head_us,
                self.lm_head_int8,
                0.0,
                step_bytes,
                step_read_bytes,
                &layer_fire_rates,
                self.estimated_kernel_launches_per_token(),
            );
        }

        (logits, avg_fire_rate)
    }
}

// ============================================================================
// Unit Tests
// ============================================================================

#[cfg(test)]
mod tests {
    use super::*;
    use crate::{ModelPreset, SpikingRwkv, SpikingRwkvConfig};
    use burn::module::{Param, ParamId};
    use burn::prelude::*;
    use snn_core::LifConfig;

    struct SplitMix64(u64);

    impl SplitMix64 {
        fn new(seed: u64) -> Self {
            Self(seed)
        }

        fn next_u64(&mut self) -> u64 {
            self.0 = self.0.wrapping_add(0x9e37_79b9_7f4a_7c15);
            let mut z = self.0;
            z = (z ^ (z >> 30)).wrapping_mul(0xbf58_476d_1ce4_e5b9);
            z = (z ^ (z >> 27)).wrapping_mul(0x94d0_49bb_1331_11eb);
            z ^ (z >> 31)
        }

        fn next_f32_signed(&mut self) -> f32 {
            let u = ((self.next_u64() >> 40) as f32) / ((1u32 << 24) as f32);
            u * 2.0 - 1.0
        }
    }

    fn det_param_2d(
        rng: &mut SplitMix64,
        rows: usize,
        cols: usize,
        scale: f32,
        device: &Device,
    ) -> Param<Tensor<2>> {
        let data: Vec<f32> = (0..rows * cols)
            .map(|_| rng.next_f32_signed() * scale)
            .collect();
        Param::initialized(
            ParamId::new(),
            Tensor::<2>::from_data(TensorData::new(data, [rows, cols]), device),
        )
        .set_require_grad(true)
    }

    fn deterministic_model(cfg: &SpikingRwkvConfig, seed: u64) -> SpikingRwkv {
        let device = Device::default();
        let mut model = cfg.init(&device);
        let mut rng = SplitMix64::new(seed);
        model.embed.weight = det_param_2d(&mut rng, cfg.vocab_size, cfg.d_model, 0.6, &device);
        let base_scale = 1.0f32 / (cfg.d_model as f32).sqrt();
        for block in &mut model.blocks {
            let tm = &mut block.time_mix;
            if let Some(w1) = &mut tm.decay_w1 {
                let [r, c] = w1.weight.val().dims();
                w1.weight = det_param_2d(&mut rng, r, c, base_scale, &device);
            }
            if let Some(w2) = &mut tm.decay_w2 {
                let [r, c] = w2.weight.val().dims();
                w2.weight = det_param_2d(&mut rng, r, c, 0.3, &device);
            }
            for l in [&mut tm.r_proj, &mut tm.k_proj, &mut tm.v_proj]
                .into_iter()
                .flatten()
            {
                let [r, c] = l.weight.val().dims();
                l.weight = det_param_2d(&mut rng, r, c, base_scale, &device);
            }
            for b in [&mut tm.r_proj_bit, &mut tm.k_proj_bit, &mut tm.v_proj_bit]
                .into_iter()
                .flatten()
            {
                b.weight = det_param_2d(&mut rng, b.d_in, b.d_out, base_scale, &device);
            }
            if let Some(b) = &mut tm.o_proj.bit {
                let s = 1.0f32 / (b.d_in as f32).sqrt();
                b.weight = det_param_2d(&mut rng, b.d_in, b.d_out, s, &device);
            }
            if let Some(l) = &mut tm.o_proj.dense {
                let [r, c] = l.weight.val().dims();
                let s = 1.0f32 / (r as f32).sqrt();
                l.weight = det_param_2d(&mut rng, r, c, s, &device);
            }
            for l in [&mut block.channel_mix.k_proj, &mut block.channel_mix.r_proj]
                .into_iter()
                .flatten()
            {
                let [r, c] = l.weight.val().dims();
                l.weight = det_param_2d(&mut rng, r, c, base_scale, &device);
            }
            for b in [
                &mut block.channel_mix.k_proj_bit,
                &mut block.channel_mix.r_proj_bit,
            ]
            .into_iter()
            .flatten()
            {
                b.weight = det_param_2d(&mut rng, b.d_in, b.d_out, base_scale, &device);
            }
            if let Some(b) = &mut block.channel_mix.v_proj.bit {
                let s = 1.0f32 / (b.d_in as f32).sqrt();
                b.weight = det_param_2d(&mut rng, b.d_in, b.d_out, s, &device);
            }
            if let Some(l) = &mut block.channel_mix.v_proj.dense {
                let [r, c] = l.weight.val().dims();
                let s = 1.0f32 / (r as f32).sqrt();
                l.weight = det_param_2d(&mut rng, r, c, s, &device);
            }
        }
        if let Some(lm) = &mut model.lm_head {
            let [r, c] = lm.weight.val().dims();
            lm.weight = det_param_2d(&mut rng, r, c, base_scale, &device);
        }
        model
    }

    fn argmax(v: &[f32]) -> usize {
        v.iter()
            .enumerate()
            .max_by(|a, b| a.1.total_cmp(b.1))
            .unwrap()
            .0
    }

    fn max_abs_diff(a: &[f32], b: &[f32]) -> f32 {
        assert_eq!(a.len(), b.len());
        a.iter()
            .zip(b.iter())
            .map(|(x, y)| (x - y).abs())
            .fold(0.0_f32, f32::max)
    }

    #[test]
    fn fast_gpu_16_step_parity_vs_packed_across_isn_bipolar_tied_untied_and_dense() {
        let cases = [
            // TerSpike v2 default: ISN D=2, bitlinear_all, dynamic_decay, anchored_decay, tied
            SpikingRwkvConfig::new(256, 64, 3)
                .with_ffn_mult(4)
                .with_lif(LifConfig::default().with_max_spike_level(2))
                .with_bitlinear_all(true)
                .with_dynamic_decay(true)
                .with_decay_lora_rank(16)
                .with_anchored_decay(true)
                .with_tie_embeddings(true),
            // Non-aligned dimensions + untied + static decay + ISN D=2
            SpikingRwkvConfig::new(131, 50, 2)
                .with_ffn_mult(3)
                .with_lif(LifConfig::default().with_max_spike_level(2))
                .with_bitlinear_all(true)
                .with_dynamic_decay(false)
                .with_tie_embeddings(false),
            // Bipolar ISN D=2 + hard reset + dynamic decay
            SpikingRwkvConfig::new(128, 64, 2)
                .with_ffn_mult(2)
                .with_lif(
                    LifConfig::default()
                        .with_max_spike_level(2)
                        .with_bipolar(true)
                        .with_hard_reset(true),
                )
                .with_bitlinear_all(true)
                .with_dynamic_decay(true)
                .with_decay_lora_rank(16)
                .with_tie_embeddings(true),
            // Dense baseline fallback
            SpikingRwkvConfig::new(96, 32, 2)
                .with_ffn_mult(2)
                .with_dense_baseline(true)
                .with_tie_embeddings(false),
        ];

        for (case_idx, cfg) in cases.iter().enumerate() {
            let model = deterministic_model(cfg, 0x1000 + case_idx as u64);
            let packed = model.into_packed_inference();
            let fast_gpu = FastGpuSpikingRwkv::from_packed(&packed, false);

            assert!(!fast_gpu.lm_head_int8());
            assert_eq!(fast_gpu.mode_label(), "gpu-fast(event-2bit+lm_fp32)");
            assert_eq!(fast_gpu.config(), cfg);
            assert!(
                (fast_gpu.average_weight_zero_ratio() - packed.avg_w_zero()).abs() <= 1e-6
            );

            let mut st_ref = packed.init_packed_state();
            let mut st_gpu = fast_gpu.init_state();
            assert_eq!(st_gpu.memory_bytes(), st_ref.memory_bytes());

            let mut max_diff = 0.0_f32;
            let mut top1_matches = 0usize;

            for step in 0..16 {
                let tok = (step * 17 + 5) % cfg.vocab_size;
                let (l_ref, fire_ref) = packed.forward_step_packed(tok, &mut st_ref);
                let (l_gpu, fire_gpu) = fast_gpu.forward_step(tok, &mut st_gpu);
                assert_eq!(l_ref.len(), l_gpu.len());
                assert!(
                    (fire_ref - fire_gpu).abs() <= 1e-6,
                    "case {case_idx} step {step}: fire_ref={fire_ref} != fire_gpu={fire_gpu}"
                );
                max_diff = max_diff.max(max_abs_diff(&l_ref, &l_gpu));
                if argmax(&l_ref) == argmax(&l_gpu) {
                    top1_matches += 1;
                }
            }

            assert!(
                max_diff < 1e-4,
                "case {case_idx}: max_logits_diff={max_diff:.6e} >= 1e-4"
            );
            assert_eq!(
                top1_matches, 16,
                "case {case_idx}: expected 16/16 top-1 matches, got {top1_matches}/16"
            );
        }
    }

    #[test]
    fn fast_gpu_lm_head_int8_top1_agreement_and_profiler_table() {
        for tie in [true, false] {
            let cfg = SpikingRwkvConfig::new(256, 64, 3)
                .with_ffn_mult(4)
                .with_lif(LifConfig::default().with_max_spike_level(2))
                .with_bitlinear_all(true)
                .with_dynamic_decay(true)
                .with_decay_lora_rank(16)
                .with_tie_embeddings(tie);
            let model = deterministic_model(&cfg, if tie { 0x2021 } else { 0x2022 });
            let packed = model.into_packed_inference();
            let gpu_fp32 = FastGpuSpikingRwkv::from_packed(&packed, false);
            let gpu_int8 = FastGpuSpikingRwkv::from_packed(&packed, true);
            assert!(gpu_int8.lm_head_int8());
            assert_eq!(gpu_int8.mode_label(), "gpu-fast(event-2bit+lm_int8)");

            let mut st_fp32 = gpu_fp32.init_state();
            let mut st_int8 = gpu_int8.init_state();
            let mut prof =
                GpuProfileAccumulator::new(gpu_int8.theoretical_vram_bytes_per_token(0.08));

            let mut top1_matches = 0usize;
            let steps = 16usize;
            for step in 0..steps {
                let tok = (step * 19 + 7) % cfg.vocab_size;
                let (l_fp32, f_fp32) = gpu_fp32.forward_step(tok, &mut st_fp32);
                let (l_int8, f_int8) =
                    gpu_int8.forward_step_profiled(tok, &mut st_int8, Some(&mut prof));
                assert!((f_fp32 - f_int8).abs() <= 1e-6);
                assert!(max_abs_diff(&l_fp32, &l_int8) < 0.25);
                if argmax(&l_fp32) == argmax(&l_int8) {
                    top1_matches += 1;
                }
            }
            assert!(
                top1_matches >= 14,
                "lm_head_int8 top-1 agreement too low (tie={tie}): {top1_matches}/{steps}"
            );

            assert_eq!(prof.steps(), steps);
            let mean = prof.mean_profile();
            assert!(mean.total_us() > 0.0);
            assert!(mean.tok_per_sec > 0.0);
            assert!(mean.effective_vram_mb_per_tok > 0.0);
            let table = prof.format_table(gpu_int8.backend_label(), gpu_int8.mode_label());
            assert!(table.contains("spike_bitlinear_us"));
            assert!(table.contains("int8_bitlinear_us"));
            assert!(table.contains("rwkv_decay_lif_us"));
            assert!(table.contains("lm_head_us"));
            assert!(table.contains("host_sync_us"));
            assert!(table.contains("MB/tok"));
            assert!(table.contains("GB/s"));
        }
    }

    #[test]
    fn gpu_rwkv_state_reset_clone_isolation_and_packed_roundtrip() {
        let cfg = SpikingRwkvConfig::new(128, 64, 3)
            .with_ffn_mult(4)
            .with_lif(LifConfig::default().with_max_spike_level(2))
            .with_bitlinear_all(true)
            .with_dynamic_decay(true)
            .with_decay_lora_rank(16)
            .with_tie_embeddings(true);
        let model = deterministic_model(&cfg, 0x3033);
        let packed = model.into_packed_inference();
        let engine = FastGpuSpikingRwkv::from_packed(&packed, false);

        let mut state = engine.init_state();
        assert_eq!(
            state.memory_bytes(),
            cfg.n_layers * (4 * cfg.d_model + cfg.d_ffn()) * 4
        );

        // Step 0 output from clean state
        let (step0_logits, step0_fire) = engine.forward_step(11, &mut state);
        // Advance several tokens to mutate recurrent state & LIF membranes
        let _ = engine.forward_step(27, &mut state);
        let _ = engine.forward_step(53, &mut state);

        // 1. Fork via clone_state() (and Clone::clone) and verify strict isolation under divergence
        let mut forked = state.clone_state();
        let mut std_cloned = state.clone();

        // Mutate `state` along trajectory A
        let (traj_a1, _) = engine.forward_step(99, &mut state);
        let _ = engine.forward_step(100, &mut state);

        // `forked` and `std_cloned` stepped with token 99 MUST still produce `traj_a1` identically,
        // proving mutating `state` did NOT alias or corrupt `forked` / `std_cloned`!
        let (fork_a1, _) = engine.forward_step(99, &mut forked);
        let (clone_a1, _) = engine.forward_step(99, &mut std_cloned);
        assert_eq!(max_abs_diff(&traj_a1, &fork_a1), 0.0);
        assert_eq!(max_abs_diff(&traj_a1, &clone_a1), 0.0);

        // Divergent token on `forked` vs `std_cloned` produces distinct states/logits
        let (fork_b, _) = engine.forward_step(3, &mut forked);
        let (clone_c, _) = engine.forward_step(77, &mut std_cloned);
        assert!(max_abs_diff(&fork_b, &clone_c) > 1e-3);

        // 2. to_packed_state / load_from_packed_state exact roundtrip
        let snap = forked.to_packed_state();
        let mut restored = engine.init_state();
        restored.load_from_packed_state(&snap);
        let (from_forked, _) = engine.forward_step(42, &mut forked);
        let (from_restored, _) = engine.forward_step(42, &mut restored);
        assert_eq!(max_abs_diff(&from_forked, &from_restored), 0.0);

        // 3. state.reset() restores exact step-0 output bit-for-bit!
        state.reset();
        let (after_reset_logits, after_reset_fire) = engine.forward_step(11, &mut state);
        assert_eq!(max_abs_diff(&step0_logits, &after_reset_logits), 0.0);
        assert_eq!(step0_fire, after_reset_fire);
    }

    #[test]
    fn estimate_500m_and_3b_vram_bytes_per_token_and_880kib_state() {
        let cfg_500m = ModelPreset::P500m.to_config();
        let cfg_3b = ModelPreset::P3b.to_config();

        // Exact 500M O(1) state size = 22 * (4 * 1280 + 5120) * 4 = 901,120 B = 880.0 KiB!
        let state_500m_bytes = cfg_500m.n_layers * (4 * cfg_500m.d_model + cfg_500m.d_ffn()) * 4;
        assert_eq!(state_500m_bytes, 901_120);
        assert_eq!(state_500m_bytes / 1024, 880);

        // 500M theoretical VRAM traffic @ 8% fire rate
        let b500_int8_8pct = estimate_gpu_fast_vram_bytes_per_token(&cfg_500m, 0.08, true);
        let b500_fp32_8pct = estimate_gpu_fast_vram_bytes_per_token(&cfg_500m, 0.08, false);
        let b500_int8_100pct = estimate_gpu_fast_vram_bytes_per_token(&cfg_500m, 1.00, true);

        let mb500_int8 = (b500_int8_8pct as f64) / BYTES_PER_DECIMAL_MB;
        let mb500_fp32 = (b500_fp32_8pct as f64) / BYTES_PER_DECIMAL_MB;
        let mb500_dense_fire = (b500_int8_100pct as f64) / BYTES_PER_DECIMAL_MB;

        println!(
            "500M gpu-fast @ 8% fire: lm_int8={:.2} MB/tok ({:.2} MiB/tok), lm_fp32={:.2} MB/tok, 100%_fire={:.2} MB/tok",
            mb500_int8,
            (b500_int8_8pct as f64) / BYTES_PER_BINARY_MIB,
            mb500_fp32,
            mb500_dense_fire
        );

        // 500M @ 8% fire with lm_head_int8 lands right around ~114.2 MB/tok!
        assert!(
            (112.0..=117.0).contains(&mb500_int8),
            "expected 500M lm_int8 @ 8% ~114.2 MB/tok, got {mb500_int8:.2} MB/tok"
        );
        assert!(b500_int8_8pct < b500_fp32_8pct);
        assert!(b500_int8_8pct < b500_int8_100pct);

        // 3B theoretical VRAM traffic @ 8% fire rate (zero-allocation!)
        let b3b_int8_8pct = estimate_gpu_fast_vram_bytes_per_token(&cfg_3b, 0.08, true);
        let b3b_fp32_8pct = estimate_gpu_fast_vram_bytes_per_token(&cfg_3b, 0.08, false);
        let b3b_int8_100pct = estimate_gpu_fast_vram_bytes_per_token(&cfg_3b, 1.00, true);
        let cfg_3b_static = cfg_3b.clone().with_dynamic_decay(false);
        let b3b_static_int8 = estimate_gpu_fast_vram_bytes_per_token(&cfg_3b_static, 0.08, true);

        let mb3b_int8 = (b3b_int8_8pct as f64) / BYTES_PER_DECIMAL_MB;
        let mib3b_int8 = (b3b_int8_8pct as f64) / BYTES_PER_BINARY_MIB;
        let mb3b_fp32 = (b3b_fp32_8pct as f64) / BYTES_PER_DECIMAL_MB;
        let mib3b_static = (b3b_static_int8 as f64) / BYTES_PER_BINARY_MIB;

        println!(
            "3B gpu-fast @ 8% fire: lm_int8={:.2} MB/tok ({:.2} MiB/tok; static_decay={:.2} MiB/tok), lm_fp32={:.2} MB/tok",
            mb3b_int8, mib3b_int8, mib3b_static, mb3b_fp32
        );

        // 3B is ~19.5x smaller per-token traffic than 3B FP32 (~11,840 MB/tok)
        assert!((450.0..=620.0).contains(&mb3b_int8));
        assert!(b3b_int8_8pct < b3b_fp32_8pct);
        assert!(b3b_int8_8pct < b3b_int8_100pct);
    }

    #[test]
    fn gpu_step_profile_records_6_buckets_cmix_k_subrow_layer_fire_rates_and_vram_read() {
        for lm_int8 in [false, true] {
            let cfg = SpikingRwkvConfig::new(128, 64, 3)
                .with_ffn_mult(4)
                .with_lif(LifConfig::default().with_max_spike_level(2))
                .with_bitlinear_all(true)
                .with_dynamic_decay(true)
                .with_decay_lora_rank(16)
                .with_tie_embeddings(true);
            let model = deterministic_model(&cfg, if lm_int8 { 0x6001 } else { 0x6002 });
            let packed = model.into_packed_inference();
            let engine = FastGpuSpikingRwkv::from_packed_cpu_sim(&packed, lm_int8);

            let mut state = engine.init_state();
            let mut acc = GpuProfileAccumulator::new(0);
            for step in 0..8 {
                let tok = (step * 11 + 3) % cfg.vocab_size;
                let _ = engine.forward_step_profiled(tok, &mut state, Some(&mut acc));
            }

            let mean = acc.mean_profile();
            assert_eq!(acc.steps(), 8);
            assert_eq!(mean.lm_head_is_int8, lm_int8);
            assert_eq!(mean.d2h_sync_us, mean.host_sync_us);
            assert!(mean.dispatch_us >= 0.0 && mean.dispatch_us.is_finite());
            assert!(mean.cmix_k_proj_us >= 0.0 && mean.cmix_k_proj_us <= mean.int8_bitlinear_us + 1e-6);
            assert_eq!(mean.layer_fire_rates.len(), cfg.n_layers);
            assert!(mean
                .layer_fire_rates
                .iter()
                .all(|&r| r.is_finite() && (0.0..=1.0).contains(&r)));
            assert!(mean.effective_vram_read_mb_per_tok > 0.0);
            assert!(mean.effective_vram_read_mb_per_tok <= mean.effective_vram_mb_per_tok);

            let table = acc.format_table(engine.backend_label(), engine.mode_label());
            assert!(table.contains("dispatch_us"));
            assert!(table.contains("cmix_k_proj_us"));
            assert!(table.contains("d2h_sync_us"));
            assert!(table.contains("Layer Fire Rates"));
            if lm_int8 {
                assert!(table.contains("INT8 lm_head"));
            } else {
                assert!(table.contains("FP32 lm_head"));
            }

            // Serde roundtrip & backward compat with legacy JSON missing new fields
            let json = serde_json::to_string(&mean).expect("serialize GpuStepProfile");
            let back: GpuStepProfile = serde_json::from_str(&json).expect("deserialize GpuStepProfile");
            assert!((back.dispatch_us - mean.dispatch_us).abs() < 1e-12);
            assert!((back.spike_bitlinear_us - mean.spike_bitlinear_us).abs() < 1e-12);
            assert!((back.int8_bitlinear_us - mean.int8_bitlinear_us).abs() < 1e-12);
            assert!((back.cmix_k_proj_us - mean.cmix_k_proj_us).abs() < 1e-12);
            assert!((back.rwkv_decay_lif_us - mean.rwkv_decay_lif_us).abs() < 1e-12);
            assert!((back.lm_head_us - mean.lm_head_us).abs() < 1e-12);
            assert_eq!(back.lm_head_is_int8, mean.lm_head_is_int8);
            assert!((back.host_sync_us - mean.host_sync_us).abs() < 1e-12);
            assert!((back.d2h_sync_us - mean.d2h_sync_us).abs() < 1e-12);
            assert_eq!(back.layer_fire_rates, mean.layer_fire_rates);
            assert!((back.effective_vram_mb_per_tok - mean.effective_vram_mb_per_tok).abs() < 1e-12);
            assert!(
                (back.effective_vram_read_mb_per_tok - mean.effective_vram_read_mb_per_tok).abs()
                    < 1e-12
            );
            assert!((back.tok_per_sec - mean.tok_per_sec).abs() < 1e-9);

            let legacy = r#"{"spike_bitlinear_us":1.0,"int8_bitlinear_us":2.0,"rwkv_decay_lif_us":3.0,"lm_head_us":4.0,"host_sync_us":0.5,"effective_vram_mb_per_tok":100.0,"tok_per_sec":50.0}"#;
            let parsed: GpuStepProfile = serde_json::from_str(legacy).expect("legacy GpuStepProfile");
            assert_eq!(parsed.dispatch_us, 0.0);
            assert_eq!(parsed.cmix_k_proj_us, 0.0);
            assert_eq!(parsed.d2h_sync_us, 0.0);
            assert!(!parsed.lm_head_is_int8);
            assert!(parsed.layer_fire_rates.is_empty());
            assert_eq!(parsed.kernel_launches, 0);
        }
    }

    #[test]
    fn phase2_kernel_launch_reduction_500m_3b_and_all_modes() {
        let no_prune = CmixKPruneConfig::default();

        // 1. 500M TerSpike v2 (22 layers, d=1280, d_ffn=5120, dynamic decay rank 64)
        //    Original: 334/tok (15/layer) -> Phase 1: 224/tok (10/layer) -> Phase 2: 134/tok (6/layer)!
        let cfg_500m = ModelPreset::P500m.to_config();
        let launches_500m_fp32 =
            estimate_gpu_fast_kernel_launches_per_token(&cfg_500m, false, no_prune);
        let launches_500m_int8 =
            estimate_gpu_fast_kernel_launches_per_token(&cfg_500m, true, no_prune);
        assert_eq!(launches_500m_fp32, 1 + 22 * 6 + 1);
        assert_eq!(launches_500m_int8, 1 + 22 * 6 + 1);
        assert_eq!(launches_500m_int8, 134);
        assert!(launches_500m_int8 < 160, "500M launches {launches_500m_int8} must drop well below 223 baseline");
        let per_layer_500m = (launches_500m_int8 as f64) / (cfg_500m.n_layers as f64);
        assert!(
            per_layer_500m <= 7.0,
            "500M amortized launches/layer {per_layer_500m:.2} > 7.0"
        );

        // Static decay 500M also achieves exact 6 launches/layer (134/tok)
        let cfg_500m_static = cfg_500m.clone().with_dynamic_decay(false);
        assert_eq!(
            estimate_gpu_fast_kernel_launches_per_token(&cfg_500m_static, true, no_prune),
            134
        );

        // With CmixKPruneConfig enabled (+1 mask launch/layer -> 7/layer = 156/tok)
        let prune_teal = CmixKPruneConfig {
            mode: CmixKPruneMode::Teal,
            sparsity: 0.5,
        };
        assert_eq!(
            estimate_gpu_fast_kernel_launches_per_token(&cfg_500m, true, prune_teal),
            134 + cfg_500m.n_layers
        );

        // 2. 3B TerSpike v2 (n_layers=34, d=2560, dynamic decay rank 64) -> 1 + 34*6 + 1 = 206/tok!
        let cfg_3b = ModelPreset::P3b.to_config();
        let launches_3b = estimate_gpu_fast_kernel_launches_per_token(&cfg_3b, true, no_prune);
        assert_eq!(launches_3b, 1 + cfg_3b.n_layers * 6 + 1);
        assert!((launches_3b as f64) / (cfg_3b.n_layers as f64) <= 7.0);

        // 3. Small dynamic-decay model profiled end-to-end verifies GpuStepProfile.kernel_launches
        //    + format_table() output + serde roundtrip!
        let small_cfg = SpikingRwkvConfig::new(128, 64, 4)
            .with_ffn_mult(4)
            .with_lif(LifConfig::default().with_max_spike_level(2))
            .with_bitlinear_all(true)
            .with_dynamic_decay(true)
            .with_decay_lora_rank(16)
            .with_tie_embeddings(true);
        let model = deterministic_model(&small_cfg, 0x7701);
        let packed = model.into_packed_inference();
        let engine = FastGpuSpikingRwkv::from_packed_cpu_sim(&packed, true);
        let expected_small = 1 + 4 * 6 + 1;
        assert_eq!(engine.estimated_kernel_launches_per_token(), expected_small);

        let mut st = engine.init_state();
        let mut acc = GpuProfileAccumulator::new(0);
        for step in 0..4 {
            let _ = engine.forward_step_profiled((step * 7 + 1) % 128, &mut st, Some(&mut acc));
        }
        let mean = acc.mean_profile();
        assert_eq!(mean.kernel_launches, expected_small);
        assert!((mean.kernel_launches as f64) / (small_cfg.n_layers as f64) <= 7.0);
        let table = acc.format_table(engine.backend_label(), engine.mode_label());
        assert!(table.contains("Kernel Launches"));
        assert!(table.contains(&format!("{expected_small} launches/tok")));
        let json = serde_json::to_string(&mean).expect("serialize profile with kernel_launches");
        let parsed: GpuStepProfile =
            serde_json::from_str(&json).expect("deserialize profile with kernel_launches");
        assert_eq!(parsed.kernel_launches, expected_small);
    }

    #[test]
    fn phase2_parity_no_spike_ternary_variable_dffn_and_cmix_k_prune() {
        // 1. --no-spike-ternary with variable d_ffn_per_layer
        let cfg_nst = SpikingRwkvConfig::new(128, 64, 3)
            .with_ffn_mult(4)
            .with_d_ffn_per_layer(vec![192, 128, 256])
            .with_bitlinear_all(true)
            .with_no_spike_ternary(true)
            .with_dynamic_decay(true)
            .with_decay_lora_rank(16)
            .with_tie_embeddings(true);
        let model_nst = deterministic_model(&cfg_nst, 0x8801);
        let packed_nst = model_nst.into_packed_inference();
        let gpu_nst = FastGpuSpikingRwkv::from_packed(&packed_nst, false);
        let mut st_ref = packed_nst.init_packed_state();
        let mut st_gpu = gpu_nst.init_state();
        let mut max_diff = 0.0_f32;
        for step in 0..16 {
            let tok = (step * 13 + 3) % cfg_nst.vocab_size;
            let (l_ref, _) = packed_nst.forward_step_packed(tok, &mut st_ref);
            let (l_gpu, _) = gpu_nst.forward_step(tok, &mut st_gpu);
            max_diff = max_diff.max(max_abs_diff(&l_ref, &l_gpu));
            assert_eq!(argmax(&l_ref), argmax(&l_gpu));
        }
        assert!(max_diff < 1e-4, "no_spike_ternary max_diff={max_diff:.6e}");

        // 2. Variable d_ffn_per_layer + ISN D=2 + CmixKPruneConfig (Int8Zero, Teal, Wina)
        let cfg_var = SpikingRwkvConfig::new(128, 64, 3)
            .with_ffn_mult(4)
            .with_d_ffn_per_layer(vec![160, 224, 128])
            .with_lif(LifConfig::default().with_max_spike_level(2))
            .with_bitlinear_all(true)
            .with_dynamic_decay(true)
            .with_decay_lora_rank(16)
            .with_tie_embeddings(true);
        let model_var = deterministic_model(&cfg_var, 0x8802);
        let mut packed_var = model_var.into_packed_inference();

        for prune_cfg in [
            CmixKPruneConfig {
                mode: CmixKPruneMode::Int8Zero,
                sparsity: 0.0,
            },
            CmixKPruneConfig {
                mode: CmixKPruneMode::Teal,
                sparsity: 0.5,
            },
            CmixKPruneConfig {
                mode: CmixKPruneMode::Wina,
                sparsity: 0.5,
            },
        ] {
            packed_var.set_cmix_k_prune_config(prune_cfg);
            let gpu_var = FastGpuSpikingRwkv::from_packed(&packed_var, false);
            assert_eq!(gpu_var.cmix_k_prune_config(), prune_cfg);
            assert_eq!(
                gpu_var.estimated_kernel_launches_per_token(),
                1 + 3 * 7 + 1
            );

            let mut st_r = packed_var.init_packed_state();
            let mut st_g = gpu_var.init_state();
            let mut md = 0.0_f32;
            for step in 0..16 {
                let tok = (step * 11 + 5) % cfg_var.vocab_size;
                let (lr, fr) = packed_var.forward_step_packed(tok, &mut st_r);
                let (lg, fg) = gpu_var.forward_step(tok, &mut st_g);
                assert!((fr - fg).abs() <= 1e-6);
                md = md.max(max_abs_diff(&lr, &lg));
                assert_eq!(argmax(&lr), argmax(&lg));
            }
            assert!(md < 1e-4, "prune {:?} max_diff={md:.6e}", prune_cfg.mode);
        }
    }
}
