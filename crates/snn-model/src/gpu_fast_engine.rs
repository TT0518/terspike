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
    GpuFastClient, GpuFastHandle, channel_mix_lif_step_fused_cpu, gpu_alloc_f32, gpu_alloc_i32,
    gpu_read_f32, gpu_stream_sync, gpu_upload_f32, gpu_upload_u32,
    int8_bitlinear_2bit_gemv_into_cpu, launch_channel_mix_lif_step_fused_into,
    launch_copy_f32_buffer, launch_embed_lookup_and_reset_spikes, launch_int8_bitlinear_gemv_into,
    launch_layer_norm_1d_into, launch_lm_head_fp32_gemv_into, launch_lm_head_int8_gemv_into,
    launch_ln_and_chan_mix_shift_into, launch_ln_and_time_mix_shift_into,
    launch_residual_add_inplace, launch_rwkv_lif_step_fused_into,
    launch_sigmoid_gate_residual_add_into, launch_spike_bitlinear_event_driven_into,
    launch_zero_f32_buffer, lm_head_fp32_gemv_into_cpu, lm_head_int8_gemv_into_cpu,
    pack_int8_rows_warp_coalesced_u32, quantize_col_major_linear_rows_int8,
    quantize_lm_head_rows_int8, repack_col_major_2bit_from_bitplanes,
    repack_row_major_2bit_from_bitplanes, rwkv_lif_step_fused_cpu,
    spike_bitlinear_event_driven_into_cpu,
};

use crate::hybrid_swa::FastSwaTimeMix;
use crate::hybrid_ttt::FastTttTimeMix;
use crate::{
    CpuLayerNorm, CpuLinear, DecayDiagnosticsReport, PackedBlockTimeMix, PackedContProj,
    PackedDynamicDecay, PackedMemoryReport, PackedRwkvLayerState, PackedRwkvState,
    PackedSpikeProj, PackedSpikingRwkv, PackedTimeMixState, SpikingRwkvConfig,
    build_decay_diagnostics_report, mix_vec_into, sigmoid_f32,
};

const BYTES_PER_DECIMAL_MB: f64 = 1_000_000.0;
const BYTES_PER_BINARY_MIB: f64 = 1_048_576.0;

// ============================================================================
// 1. GPU 1-Token Step Profiler & Theoretical VRAM Bandwidth Estimator
// ============================================================================

/// Per-token (or mean per-token) breakdown of 1-token `--gpu-fast` inference latency, effective
/// VRAM traffic (`MB/tok`), and token throughput (`tok/s`).
#[derive(Clone, Copy, Debug, Default, PartialEq, Serialize, Deserialize)]
pub struct GpuStepProfile {
    /// Event-driven 2-bit `BitLinear` spike projections (`time_mix.o_proj`, `channel_mix.v_proj`).
    pub spike_bitlinear_us: f64,
    /// On-the-fly INT8 × 2-bit ternary `Int8BitLinear` projections (`r, k, v` and `ch_k, ch_r`).
    pub int8_bitlinear_us: f64,
    /// Fused LayerNorm, Token-Shift, optional Dynamic Decay LoRA, FP32 RWKV state & LIF step,
    /// spike compaction, and receptance sigmoid gating.
    pub rwkv_decay_lif_us: f64,
    /// Final `ln_out` and FP32 or INT8 `lm_head` vocabulary projection.
    pub lm_head_us: f64,
    /// Single end-of-step GPU-to-host logits (+ active spike count) synchronization latency.
    pub host_sync_us: f64,
    /// Effective theoretical VRAM traffic in decimal megabytes per token (`bytes / 1e6`).
    pub effective_vram_mb_per_tok: f64,
    /// Effective inference throughput in tokens per second (`1e6 / total_us`).
    pub tok_per_sec: f64,
}

impl GpuStepProfile {
    /// Total per-token latency in microseconds across all categories.
    #[inline]
    pub fn total_us(&self) -> f64 {
        self.spike_bitlinear_us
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
    sum_spike_bitlinear_us: f64,
    sum_int8_bitlinear_us: f64,
    sum_rwkv_decay_lif_us: f64,
    sum_lm_head_us: f64,
    sum_host_sync_us: f64,
}

impl GpuProfileAccumulator {
    /// Creates a new [`GpuProfileAccumulator`] configured with `theoretical_vram_bytes_per_tok`
    /// (pass `0` to use the live per-step firing-rate-adjusted byte estimate automatically).
    pub fn new(theoretical_vram_bytes_per_tok: u64) -> Self {
        Self {
            steps: 0,
            theoretical_vram_bytes_per_tok,
            sum_dynamic_vram_bytes: 0,
            sum_spike_bitlinear_us: 0.0,
            sum_int8_bitlinear_us: 0.0,
            sum_rwkv_decay_lif_us: 0.0,
            sum_lm_head_us: 0.0,
            sum_host_sync_us: 0.0,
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

    /// Records one token step's category timings (in microseconds) and step VRAM byte estimate.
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
        self.steps += 1;
        self.sum_spike_bitlinear_us += spike_bitlinear_us.max(0.0);
        self.sum_int8_bitlinear_us += int8_bitlinear_us.max(0.0);
        self.sum_rwkv_decay_lif_us += rwkv_decay_lif_us.max(0.0);
        self.sum_lm_head_us += lm_head_us.max(0.0);
        self.sum_host_sync_us += host_sync_us.max(0.0);
        self.sum_dynamic_vram_bytes += step_vram_bytes as u128;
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

    /// Computes the mean [`GpuStepProfile`] across all recorded steps.
    pub fn mean_profile(&self) -> GpuStepProfile {
        let mean_bytes = self.mean_vram_bytes_per_tok();
        let effective_vram_mb_per_tok = mean_bytes / BYTES_PER_DECIMAL_MB;
        if self.steps == 0 {
            return GpuStepProfile {
                effective_vram_mb_per_tok,
                ..GpuStepProfile::default()
            };
        }
        let inv = 1.0 / (self.steps as f64);
        let spike_bitlinear_us = self.sum_spike_bitlinear_us * inv;
        let int8_bitlinear_us = self.sum_int8_bitlinear_us * inv;
        let rwkv_decay_lif_us = self.sum_rwkv_decay_lif_us * inv;
        let lm_head_us = self.sum_lm_head_us * inv;
        let host_sync_us = self.sum_host_sync_us * inv;
        let total_us = spike_bitlinear_us
            + int8_bitlinear_us
            + rwkv_decay_lif_us
            + lm_head_us
            + host_sync_us;
        let tok_per_sec = if total_us > 0.0 {
            1e6 / total_us
        } else {
            0.0
        };

        GpuStepProfile {
            spike_bitlinear_us,
            int8_bitlinear_us,
            rwkv_decay_lif_us,
            lm_head_us,
            host_sync_us,
            effective_vram_mb_per_tok,
            tok_per_sec,
        }
    }

    /// Formats a clean Markdown/ASCII GPU 1-token profiling table reporting all `µs` category
    /// shares, `tok/s`, `MB/tok` (`MiB/tok`), and effective achieved VRAM bandwidth `GB/s`.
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

        let mut out = String::new();
        let _ = writeln!(
            out,
            "=== GPU Fast 1-Token Profile (backend={backend_label}, mode={mode_label}, {} steps) ===",
            self.steps
        );
        let _ = writeln!(out, "| Category               |  Mean (us/tok) |  Share |");
        let _ = writeln!(out, "|------------------------|---------------:|-------:|");
        for (name, us) in [
            ("spike_bitlinear_us", mean.spike_bitlinear_us),
            ("int8_bitlinear_us", mean.int8_bitlinear_us),
            ("rwkv_decay_lif_us", mean.rwkv_decay_lif_us),
            ("lm_head_us", mean.lm_head_us),
            ("host_sync_us", mean.host_sync_us),
        ] {
            let _ = writeln!(out, "| {:<22} | {:>14.2} | {:>5.1}% |", name, us, pct(us));
        }
        let _ = writeln!(out, "|------------------------|---------------:|-------:|");
        let _ = writeln!(out, "| {:<22} | {:>14.2} | {:>5.1}% |", "Total", total, 100.0);
        let _ = writeln!(
            out,
            "Throughput         : {:.2} tok/s ({:.3} ms/tok)",
            mean.tok_per_sec,
            total / 1_000.0
        );
        let _ = writeln!(
            out,
            "Effective VRAM I/O : {:.2} MB/tok ({:.2} MiB/tok)",
            mean.effective_vram_mb_per_tok, mib_per_tok
        );
        let _ = writeln!(out, "Effective Bandwidth: {:.2} GB/s", bw_gb_s);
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
/// 4. Per-layer FP32 LayerNorms, token-shift mixes, static decay/scale or dynamic decay LoRA
///    (`decay_w1` + `decay_w2`), and hybrid SWA/TTT projections if enabled.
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

    let n_swa = config.hybrid.swa_layers.len() as u64;
    let n_ttt = config.hybrid.ttt_layers.len() as u64;
    let n_rwkv = l.saturating_sub(n_swa.saturating_add(n_ttt));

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
        rwkv_tm_per_layer = rwkv_tm_per_layer.saturating_add(spike_2bit_active_bytes(d, d));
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
            ch_layer = ch_layer.saturating_add(spike_2bit_active_bytes(d_ffn_l, d));
        } else {
            ch_layer = ch_layer.saturating_add(d_ffn_l.saturating_mul(d).saturating_mul(4));
        }
        ch_total_bytes = ch_total_bytes.saturating_add(ch_layer);
    }

    // 4. Optional Hybrid SWA / TTT layers
    let swa_total_bytes = if n_swa > 0 {
        let hd = d / (config.hybrid.swa_q_heads as u64);
        let kv_dim = (config.hybrid.swa_kv_heads as u64).saturating_mul(hd);
        let proj_bf16 = (2u64.saturating_mul(d).saturating_mul(d)
            + 2u64.saturating_mul(d).saturating_mul(kv_dim))
            .saturating_mul(2);
        let ln1_fp32 = 2u64.saturating_mul(d).saturating_mul(4);
        n_swa.saturating_mul(proj_bf16.saturating_add(ln1_fp32))
    } else {
        0
    };
    let ttt_total_bytes = if n_ttt > 0 {
        let h = config.hybrid.ttt_heads as u64;
        let proj_bf16 =
            (4u64.saturating_mul(d).saturating_mul(d) + d.saturating_mul(h)).saturating_mul(2);
        let norms_fp32 = 4u64.saturating_mul(d).saturating_mul(4);
        n_ttt.saturating_mul(proj_bf16.saturating_add(norms_fp32))
    } else {
        0
    };

    // 5. O(1) State Read + Write (2x state size)
    let rwkv_state_bytes = n_rwkv
        .saturating_mul(3u64.saturating_mul(d).saturating_mul(4))
        .saturating_add(
            l.saturating_mul(d)
                .saturating_add(sum_d_ffn)
                .saturating_mul(4),
        );
    let swa_state_rw_bytes = if n_swa > 0 {
        let hd = d / (config.hybrid.swa_q_heads as u64);
        let kv_dim = (config.hybrid.swa_kv_heads as u64).saturating_mul(hd);
        // Read window + write 1 slot of K & V in BF16
        n_swa
            .saturating_mul(2)
            .saturating_mul((config.hybrid.swa_window as u64).saturating_add(1))
            .saturating_mul(kv_dim)
            .saturating_mul(2)
    } else {
        0
    };
    let ttt_state_rw_bytes = if n_ttt > 0 {
        let h = config.hybrid.ttt_heads as u64;
        let hd = d / h;
        2u64.saturating_mul(n_ttt)
            .saturating_mul(h)
            .saturating_mul(hd)
            .saturating_mul(hd)
            .saturating_mul(4)
    } else {
        0
    };
    let state_rw_bytes = 2u64
        .saturating_mul(rwkv_state_bytes)
        .saturating_add(swa_state_rw_bytes)
        .saturating_add(ttt_state_rw_bytes);

    // 6. Final ln_out (2d * 4B) + lm_head + output logits write (v * 4B)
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
        .saturating_add(n_rwkv.saturating_mul(rwkv_tm_per_layer))
        .saturating_add(ch_total_bytes)
        .saturating_add(swa_total_bytes)
        .saturating_add(ttt_total_bytes)
        .saturating_add(state_rw_bytes)
        .saturating_add(ln_out_bytes)
        .saturating_add(lm_head_bytes)
        .saturating_add(logits_write_bytes)
}

// ============================================================================
// 2. GpuRwkvState: Exact O(1) Device-Resident Recurrent State
// ============================================================================

#[derive(Clone, Copy, Debug)]
enum LayerTimeStateLayout {
    Rwkv {
        time_state_off: usize,
        time_lif_v_off: usize,
        time_prev_x_off: usize,
    },
    Swa {
        swa_idx: usize,
    },
    Ttt {
        ttt_idx: usize,
    },
}

#[derive(Clone, Copy, Debug)]
struct LayerStateOffsets {
    time: LayerTimeStateLayout,
    chan_lif_v_off: usize,
    chan_d_ffn: usize,
    chan_prev_x_off: usize,
}

#[derive(Clone, Debug)]
struct HybridSwaHostState {
    k_cache: Vec<u16>,
    v_cache: Vec<u16>,
    pos: usize,
    len: usize,
}

#[derive(Clone, Debug)]
struct HybridTttHostState {
    fast_w: Vec<f32>,
    w_init: Vec<f32>,
}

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
    swa_states: Vec<HybridSwaHostState>,
    ttt_states: Vec<HybridTttHostState>,
}

impl Clone for GpuRwkvState {
    #[inline]
    fn clone(&self) -> Self {
        self.clone_state()
    }
}

impl GpuRwkvState {
    /// Exact `O(1)` recurrent state payload size in bytes across all layers
    /// (`n_layers * (4 * d_model + d_ffn) * 4` for pure Spiking-RWKV, e.g., `901,120 B = 880.0 KiB`
    /// on 500M; matches [`PackedRwkvState::memory_bytes`] identically).
    pub fn memory_bytes(&self) -> usize {
        let flat_bytes = match &self.storage {
            GpuStateStorage::Gpu { flat_len, .. } => flat_len * size_of::<f32>(),
            GpuStateStorage::CpuSim { flat_f32 } => flat_f32.len() * size_of::<f32>(),
        };
        let swa_bytes: usize = self
            .swa_states
            .iter()
            .map(|s| (s.k_cache.len() + s.v_cache.len()) * size_of::<u16>())
            .sum();
        let ttt_bytes: usize = self
            .ttt_states
            .iter()
            .map(|t| t.fast_w.len() * size_of::<f32>())
            .sum();
        flat_bytes + swa_bytes + ttt_bytes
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
        for swa in &mut self.swa_states {
            swa.k_cache.fill(0u16);
            swa.v_cache.fill(0u16);
            swa.pos = 0;
            swa.len = 0;
        }
        for ttt in &mut self.ttt_states {
            ttt.fast_w.copy_from_slice(&ttt.w_init);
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
            swa_states: self.swa_states.clone(),
            ttt_states: self.ttt_states.clone(),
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
                let time = match lay.time {
                    LayerTimeStateLayout::Rwkv {
                        time_state_off,
                        time_lif_v_off,
                        time_prev_x_off,
                    } => PackedTimeMixState::Rwkv {
                        time_state: flat[time_state_off..time_state_off + d].to_vec(),
                        time_lif_v: flat[time_lif_v_off..time_lif_v_off + d].to_vec(),
                        time_prev_x: flat[time_prev_x_off..time_prev_x_off + d].to_vec(),
                    },
                    LayerTimeStateLayout::Swa { swa_idx } => {
                        let s = &self.swa_states[swa_idx];
                        PackedTimeMixState::Swa {
                            k_cache: s.k_cache.clone(),
                            v_cache: s.v_cache.clone(),
                            pos: s.pos,
                            len: s.len,
                        }
                    }
                    LayerTimeStateLayout::Ttt { ttt_idx } => PackedTimeMixState::Ttt {
                        fast_w: self.ttt_states[ttt_idx].fast_w.clone(),
                    },
                };
                PackedRwkvLayerState {
                    time,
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
            assert_eq!(src_l.channel_lif_v.len(), d_ffn);
            assert_eq!(src_l.channel_prev_x.len(), d);
            temp[lay.chan_lif_v_off..lay.chan_lif_v_off + d_ffn]
                .copy_from_slice(&src_l.channel_lif_v);
            temp[lay.chan_prev_x_off..lay.chan_prev_x_off + d]
                .copy_from_slice(&src_l.channel_prev_x);

            match (&src_l.time, lay.time) {
                (
                    PackedTimeMixState::Rwkv {
                        time_state,
                        time_lif_v,
                        time_prev_x,
                    },
                    LayerTimeStateLayout::Rwkv {
                        time_state_off,
                        time_lif_v_off,
                        time_prev_x_off,
                    },
                ) => {
                    assert_eq!(time_state.len(), d);
                    assert_eq!(time_lif_v.len(), d);
                    assert_eq!(time_prev_x.len(), d);
                    temp[time_state_off..time_state_off + d].copy_from_slice(time_state);
                    temp[time_lif_v_off..time_lif_v_off + d].copy_from_slice(time_lif_v);
                    temp[time_prev_x_off..time_prev_x_off + d].copy_from_slice(time_prev_x);
                }
                (
                    PackedTimeMixState::Swa {
                        k_cache,
                        v_cache,
                        pos,
                        len,
                    },
                    LayerTimeStateLayout::Swa { swa_idx },
                ) => {
                    let dst_s = &mut self.swa_states[swa_idx];
                    assert_eq!(k_cache.len(), dst_s.k_cache.len());
                    assert_eq!(v_cache.len(), dst_s.v_cache.len());
                    dst_s.k_cache.copy_from_slice(k_cache);
                    dst_s.v_cache.copy_from_slice(v_cache);
                    dst_s.pos = *pos;
                    dst_s.len = *len;
                }
                (PackedTimeMixState::Ttt { fast_w }, LayerTimeStateLayout::Ttt { ttt_idx }) => {
                    let dst_t = &mut self.ttt_states[ttt_idx];
                    assert_eq!(fast_w.len(), dst_t.fast_w.len());
                    dst_t.fast_w.copy_from_slice(fast_w);
                }
                _ => panic!("PackedTimeMixState variant mismatch in load_from_packed_state"),
            }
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
enum SimBlockTimeMix {
    Rwkv(Box<SimTimeMix>),
    Swa(FastSwaTimeMix),
    Ttt(FastTttTimeMix),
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
    time_mix: SimBlockTimeMix,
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
    swa_q: Vec<f32>,
    swa_k: Vec<f32>,
    swa_v: Vec<f32>,
    swa_scores: Vec<f32>,
    swa_ctx: Vec<f32>,
    ttt_q: Vec<f32>,
    ttt_k: Vec<f32>,
    ttt_v: Vec<f32>,
    ttt_gate: Vec<f32>,
    ttt_pred: Vec<f32>,
    ttt_u: Vec<f32>,
    ttt_o_raw: Vec<f32>,
    ttt_o_norm: Vec<f32>,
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
        let has_swa = !cfg.hybrid.swa_layers.is_empty();
        let swa_kv_dim = if has_swa {
            cfg.hybrid.swa_kv_heads * (d / cfg.hybrid.swa_q_heads)
        } else {
            0
        };
        let swa_win = if has_swa { cfg.hybrid.swa_window } else { 0 };
        let has_ttt = !cfg.hybrid.ttt_layers.is_empty();
        let ttt_heads = if has_ttt { cfg.hybrid.ttt_heads } else { 0 };
        let ttt_hd = if has_ttt { d / cfg.hybrid.ttt_heads } else { 0 };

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
            swa_q: vec![0.0; if has_swa { d } else { 0 }],
            swa_k: vec![0.0; swa_kv_dim],
            swa_v: vec![0.0; swa_kv_dim],
            swa_scores: vec![0.0; swa_win],
            swa_ctx: vec![0.0; if has_swa { d } else { 0 }],
            ttt_q: vec![0.0; if has_ttt { d } else { 0 }],
            ttt_k: vec![0.0; if has_ttt { d } else { 0 }],
            ttt_v: vec![0.0; if has_ttt { d } else { 0 }],
            ttt_gate: vec![0.0; ttt_heads],
            ttt_pred: vec![0.0; ttt_hd],
            ttt_u: vec![0.0; ttt_hd],
            ttt_o_raw: vec![0.0; if has_ttt { d } else { 0 }],
            ttt_o_norm: vec![0.0; if has_ttt { d } else { 0 }],
        }
    }
}

#[derive(Debug)]
struct CpuSimFastEngine {
    embed_weight: Vec<f32>,
    blocks: Vec<SimRwkvBlock>,
    ln_out: CpuLayerNorm,
    lm_head: SimLmHead,
    pool: snn_kernels::cpu_fast::CpuThreadPool,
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

struct HwTimeMix {
    /// `[ln1_gamma (d), ln1_beta (d), mix_r (d), mix_k (d), mix_v (d) (, mix_w (d))]`
    tm_params_1d: GpuFastHandle,
    tm_params_len: usize,
    ln1_eps: f32,
    /// `[time_decay_raw (d)]` when dynamic, else `[time_decay (d), state_norm_scale (d)]`.
    decay_params: GpuFastHandle,
    decay_params_len: usize,
    dynamic_decay: Option<HwDynamicDecay>,
    r_proj: HwContProj,
    k_proj: HwContProj,
    v_proj: HwContProj,
    o_proj: HwSpikeProj,
}

enum HwBlockTimeMix {
    Rwkv(Box<HwTimeMix>),
    Swa {
        ln1_params_1d: GpuFastHandle,
        ln1_eps: f32,
        swa: FastSwaTimeMix,
    },
    Ttt {
        ln1_params_1d: GpuFastHandle,
        ln1_eps: f32,
        ttt: FastTttTimeMix,
    },
}

struct HwChannelMix {
    /// `[ln2_gamma (d), ln2_beta (d), ch_mix_k (d), ch_mix_r (d)]`
    cm_params_1d: GpuFastHandle,
    ln2_eps: f32,
    k_proj: HwContProj,
    r_proj: HwContProj,
    v_proj: HwSpikeProj,
}

struct HwRwkvBlock {
    time_mix: HwBlockTimeMix,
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
    xw: GpuFastHandle,
    xw_len: usize,
    h_lora: GpuFastHandle,
    delta_w: GpuFastHandle,
    delta_w_len: usize,
    r_raw: GpuFastHandle,
    k_raw: GpuFastHandle,
    v_buf: GpuFastHandle,
    spikes_f32: GpuFastHandle,
    /// `[0] = layer_active_count`, `[1] = step_total_active_spikes`, `[2..2+max_dim] = active_idx`.
    active_idx_and_counts: GpuFastHandle,
    idx_buf_len: usize,
    active_val: GpuFastHandle,
    val_buf_len: usize,
    o_out: GpuFastHandle,
    k_ffn: GpuFastHandle,
    r_ch: GpuFastHandle,
    kv_out: GpuFastHandle,
    /// `[0..vocab_size] = FP32 logits`, `[vocab_size] = total_active_spikes as f32`!
    logits_and_meta: GpuFastHandle,
    logits_and_meta_len: usize,
    global_xq_i32: GpuFastHandle,
    global_xscale_f32: GpuFastHandle,
    dummy_ro_f32: GpuFastHandle,
    dummy_ro_u32: GpuFastHandle,
    hybrid_host_scratch: Option<SimScratch>,
}

struct HwGpuFastEngine {
    client: GpuFastClient,
    backend_name: &'static str,
    embed_weight: GpuFastHandle,
    blocks: Vec<HwRwkvBlock>,
    ln_out_params_1d: GpuFastHandle,
    ln_out_eps: f32,
    lm_head: HwLmHead,
    hybrid_pool: snn_kernels::cpu_fast::CpuThreadPool,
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
    swa_kv_elems: Vec<usize>,
    ttt_w_inits: Vec<Vec<f32>>,
    backend: FastGpuBackend,
}

impl FastGpuSpikingRwkv {
    /// Converts a loaded [`PackedSpikingRwkv`] (`SNNP0001`/`SNNP0002`/`SNNP0003`) into a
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
        let (state_layouts, state_flat_len, swa_kv_elems, ttt_w_inits, per_layer_decays) =
            Self::analyze_state_and_decays(packed);

        let blocks = packed
            .blocks
            .iter()
            .map(|b| {
                let time_mix = match &b.time_mix {
                    PackedBlockTimeMix::Rwkv(tm) => {
                        SimBlockTimeMix::Rwkv(Box::new(SimTimeMix {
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
                        }))
                    }
                    PackedBlockTimeMix::Swa(swa) => {
                        SimBlockTimeMix::Swa(FastSwaTimeMix::from_packed(swa))
                    }
                    PackedBlockTimeMix::Ttt(ttt) => {
                        SimBlockTimeMix::Ttt(FastTttTimeMix::from_packed(ttt))
                    }
                };
                SimRwkvBlock {
                    ln1: b.ln1.clone(),
                    time_mix,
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
            pool: snn_kernels::cpu_fast::CpuThreadPool::new(1),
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
            swa_kv_elems,
            ttt_w_inits,
            backend: FastGpuBackend::CpuSim(Box::new(sim)),
        }
    }

    #[allow(clippy::type_complexity)]
    fn analyze_state_and_decays(
        packed: &PackedSpikingRwkv,
    ) -> (
        Vec<LayerStateOffsets>,
        usize,
        Vec<usize>,
        Vec<Vec<f32>>,
        Vec<(usize, Vec<f32>)>,
    ) {
        let d = packed.config.d_model;
        let mut cursor = 0usize;
        let mut layouts = Vec::with_capacity(packed.blocks.len());
        let mut swa_kv_elems = Vec::new();
        let mut ttt_w_inits = Vec::new();
        let mut per_layer_decays = Vec::new();

        for (idx, b) in packed.blocks.iter().enumerate() {
            let d_ffn_l = packed.config.d_ffn_for_layer(idx);
            let time = match &b.time_mix {
                PackedBlockTimeMix::Rwkv(tm) => {
                    per_layer_decays.push((idx, tm.time_decay.clone()));
                    let time_state_off = cursor;
                    let time_lif_v_off = cursor + d;
                    let time_prev_x_off = cursor + 2 * d;
                    cursor += 3 * d;
                    LayerTimeStateLayout::Rwkv {
                        time_state_off,
                        time_lif_v_off,
                        time_prev_x_off,
                    }
                }
                PackedBlockTimeMix::Swa(swa) => {
                    let swa_idx = swa_kv_elems.len();
                    swa_kv_elems.push(swa.kv_cache_elems());
                    LayerTimeStateLayout::Swa { swa_idx }
                }
                PackedBlockTimeMix::Ttt(ttt) => {
                    let ttt_idx = ttt_w_inits.len();
                    ttt_w_inits.push(ttt.w_init.clone());
                    LayerTimeStateLayout::Ttt { ttt_idx }
                }
            };
            let chan_lif_v_off = cursor;
            cursor += d_ffn_l;
            let chan_prev_x_off = cursor;
            cursor += d;
            layouts.push(LayerStateOffsets {
                time,
                chan_lif_v_off,
                chan_d_ffn: d_ffn_l,
                chan_prev_x_off,
            });
        }

        (layouts, cursor, swa_kv_elems, ttt_w_inits, per_layer_decays)
    }

    fn build_hardware_gpu(
        packed: &PackedSpikingRwkv,
        lm_head_int8: bool,
        client: GpuFastClient,
        backend_name: &'static str,
    ) -> Self {
        let (state_layouts, state_flat_len, swa_kv_elems, ttt_w_inits, per_layer_decays) =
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
            .map(|b| {
                let time_mix = match &b.time_mix {
                    PackedBlockTimeMix::Rwkv(tm) => {
                        let mut tm_1d = pack_ln_params(&b.ln1, d);
                        tm_1d.extend_from_slice(&tm.time_mix_r);
                        tm_1d.extend_from_slice(&tm.time_mix_k);
                        tm_1d.extend_from_slice(&tm.time_mix_v);

                        let (decay_vec, dyn_decay) = match &tm.dynamic_decay {
                            Some(PackedDynamicDecay {
                                time_decay_raw,
                                time_mix_w,
                                decay_w1,
                                decay_w2,
                            }) => {
                                tm_1d.extend_from_slice(time_mix_w);
                                (
                                    time_decay_raw.clone(),
                                    Some(HwDynamicDecay {
                                        decay_w1: GpuDenseLinear::upload(
                                            &client,
                                            decay_w1,
                                            &dummy_ro_f32,
                                        ),
                                        decay_w2: GpuDenseLinear::upload(
                                            &client,
                                            decay_w2,
                                            &dummy_ro_f32,
                                        ),
                                    }),
                                )
                            }
                            None => {
                                let mut ds = Vec::with_capacity(2 * d);
                                ds.extend_from_slice(&tm.time_decay);
                                ds.extend_from_slice(&tm.state_norm_scale);
                                (ds, None)
                            }
                        };

                        let tm_params_len = tm_1d.len();
                        let decay_params_len = decay_vec.len();
                        HwBlockTimeMix::Rwkv(Box::new(HwTimeMix {
                            tm_params_1d: gpu_upload_f32(&client, &tm_1d),
                            tm_params_len,
                            ln1_eps: b.ln1.eps,
                            decay_params: gpu_upload_f32(&client, &decay_vec),
                            decay_params_len,
                            dynamic_decay: dyn_decay,
                            r_proj: HwContProj::upload(&client, &tm.r_proj, &dummy_ro_f32),
                            k_proj: HwContProj::upload(&client, &tm.k_proj, &dummy_ro_f32),
                            v_proj: HwContProj::upload(&client, &tm.v_proj, &dummy_ro_f32),
                            o_proj: HwSpikeProj::upload(&client, &tm.o_proj, &dummy_ro_f32),
                        }))
                    }
                    PackedBlockTimeMix::Swa(swa) => HwBlockTimeMix::Swa {
                        ln1_params_1d: gpu_upload_f32(&client, &pack_ln_params(&b.ln1, d)),
                        ln1_eps: b.ln1.eps,
                        swa: FastSwaTimeMix::from_packed(swa),
                    },
                    PackedBlockTimeMix::Ttt(ttt) => HwBlockTimeMix::Ttt {
                        ln1_params_1d: gpu_upload_f32(&client, &pack_ln_params(&b.ln1, d)),
                        ln1_eps: b.ln1.eps,
                        ttt: FastTttTimeMix::from_packed(ttt),
                    },
                };

                let mut cm_1d = pack_ln_params(&b.ln2, d);
                cm_1d.extend_from_slice(&b.channel_mix.time_mix_k);
                cm_1d.extend_from_slice(&b.channel_mix.time_mix_r);

                HwRwkvBlock {
                    time_mix,
                    channel_mix: HwChannelMix {
                        cm_params_1d: gpu_upload_f32(&client, &cm_1d),
                        ln2_eps: b.ln2.eps,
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
        let idx_buf_len = 2 + max_dim;
        let logits_and_meta_len = vocab_size + 1;
        let hybrid_host_scratch = packed
            .config
            .hybrid
            .is_enabled()
            .then(|| SimScratch::new(&packed.config));

        let zero_idx = vec![0u32; idx_buf_len];
        let scratch = HwScratch {
            x: gpu_alloc_f32(&client, d),
            h_norm: gpu_alloc_f32(&client, d),
            xr: gpu_alloc_f32(&client, d),
            xk: gpu_alloc_f32(&client, d),
            xv: gpu_alloc_f32(&client, d),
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
            active_val: gpu_alloc_i32(&client, max_dim),
            val_buf_len: max_dim,
            o_out: gpu_alloc_f32(&client, d),
            k_ffn: gpu_alloc_f32(&client, max_d_ffn),
            r_ch: gpu_alloc_f32(&client, d),
            kv_out: gpu_alloc_f32(&client, d),
            logits_and_meta: gpu_alloc_f32(&client, logits_and_meta_len),
            logits_and_meta_len,
            global_xq_i32: gpu_alloc_i32(&client, max_padded_in),
            global_xscale_f32: gpu_alloc_f32(&client, 1),
            dummy_ro_f32,
            dummy_ro_u32,
            hybrid_host_scratch,
        };

        let hw = HwGpuFastEngine {
            client,
            backend_name,
            embed_weight,
            blocks,
            ln_out_params_1d,
            ln_out_eps,
            lm_head,
            hybrid_pool: snn_kernels::cpu_fast::CpuThreadPool::new(1),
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
            swa_kv_elems,
            ttt_w_inits,
            backend: FastGpuBackend::Hardware(Box::new(hw)),
        }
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

        let swa_states = self
            .swa_kv_elems
            .iter()
            .map(|&elems| HybridSwaHostState {
                k_cache: vec![0u16; elems],
                v_cache: vec![0u16; elems],
                pos: 0,
                len: 0,
            })
            .collect();
        let ttt_states = self
            .ttt_w_inits
            .iter()
            .map(|w_init| HybridTttHostState {
                fast_w: w_init.clone(),
                w_init: w_init.clone(),
            })
            .collect();

        GpuRwkvState {
            d_model: self.config.d_model,
            layouts: self.state_layouts.clone(),
            storage,
            swa_states,
            ttt_states,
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
        let lif = &self.config.lif;
        let dense_baseline = self.config.use_dense_baseline;
        let client = &hw.client;

        let mut sc = hw
            .scratch
            .lock()
            .expect("FastGpuSpikingRwkv hardware scratch mutex poisoned");
        let sc = &mut *sc;

        let mut spike_bitlinear_us = 0.0_f64;
        let mut int8_bitlinear_us = 0.0_f64;
        let mut rwkv_decay_lif_us = 0.0_f64;

        let sync_if_profiled = |client: &GpuFastClient, fence: &GpuFastHandle| {
            if PROFILED {
                gpu_stream_sync(client, fence.clone());
            }
        };

        let launch_cont = |proj: &HwContProj,
                           x_in: GpuFastHandle,
                           out_h: GpuFastHandle,
                           xq_i32: &GpuFastHandle,
                           xsc_f32: &GpuFastHandle,
                           dummy_u32: &GpuFastHandle| {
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
                }
            }
        };

        let launch_spike = |proj: &HwSpikeProj,
                            idx_counts: &GpuFastHandle,
                            idx_len: usize,
                            act_val: &GpuFastHandle,
                            val_len: usize,
                            spikes_f32: &GpuFastHandle,
                            out_h: GpuFastHandle,
                            dummy_u32: &GpuFastHandle| {
            match proj {
                HwSpikeProj::Bit2 {
                    d_in,
                    d_out,
                    out_words_per_in,
                    gamma,
                    packed_col_major,
                } => {
                    launch_spike_bitlinear_event_driven_into(
                        client,
                        idx_counts.clone(),
                        idx_len,
                        act_val.clone(),
                        val_len,
                        packed_col_major.clone(),
                        out_h,
                        *d_in,
                        *d_out,
                        *out_words_per_in,
                        0,
                        2,
                        *gamma,
                    );
                }
                HwSpikeProj::Dense(lin) => {
                    launch_lm_head_fp32_gemv_into(
                        client,
                        spikes_f32.clone(),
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
                }
            }
        };

        // 0. Embedding lookup + reset step total_spikes counter (`active_idx_and_counts[1] = 0`)
        let t0 = PROFILED.then(Instant::now);
        launch_embed_lookup_and_reset_spikes(
            client,
            hw.embed_weight.clone(),
            vocab_size,
            sc.x.clone(),
            sc.active_idx_and_counts.clone(),
            sc.idx_buf_len,
            token_id,
            d,
            1,
        );
        if let Some(t) = t0 {
            sync_if_profiled(client, &sc.dummy_ro_u32);
            rwkv_decay_lif_us += t.elapsed().as_secs_f64() * 1e6;
        }

        // 1. All residual blocks on GPU (ZERO intermediate host syncs on pure Spiking-RWKV!)
        for (block, lay) in hw.blocks.iter().zip(self.state_layouts.iter()) {
            match (&block.time_mix, lay.time) {
                (
                    HwBlockTimeMix::Rwkv(tm),
                    LayerTimeStateLayout::Rwkv {
                        time_state_off,
                        time_lif_v_off,
                        time_prev_x_off,
                    },
                ) => {
                    let t_shift = PROFILED.then(Instant::now);
                    let has_dyn = tm.dynamic_decay.is_some();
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
                        time_prev_x_off,
                        tm.ln1_eps,
                        has_dyn,
                    );
                    if let Some(dd) = &tm.dynamic_decay {
                        launch_lm_head_fp32_gemv_into(
                            client,
                            sc.xw.clone(),
                            dd.decay_w1.weights.clone(),
                            dd.decay_w1.bias.clone(),
                            dd.decay_w1.bias_len,
                            dd.decay_w1.has_bias,
                            sc.dummy_ro_u32.clone(),
                            1,
                            0,
                            false,
                            sc.h_lora.clone(),
                            dd.decay_w1.d_out,
                            dd.decay_w1.d_in,
                            dd.decay_w1.d_out,
                            true,
                            true, // fused tanh!
                        );
                        launch_lm_head_fp32_gemv_into(
                            client,
                            sc.h_lora.clone(),
                            dd.decay_w2.weights.clone(),
                            dd.decay_w2.bias.clone(),
                            dd.decay_w2.bias_len,
                            dd.decay_w2.has_bias,
                            sc.dummy_ro_u32.clone(),
                            1,
                            0,
                            false,
                            sc.delta_w.clone(),
                            dd.decay_w2.d_out,
                            dd.decay_w2.d_in,
                            dd.decay_w2.d_out,
                            true,
                            false,
                        );
                    }
                    if let Some(t) = t_shift {
                        sync_if_profiled(client, &sc.dummy_ro_u32);
                        rwkv_decay_lif_us += t.elapsed().as_secs_f64() * 1e6;
                    }

                    let t_int8 = PROFILED.then(Instant::now);
                    launch_cont(
                        &tm.r_proj,
                        sc.xr.clone(),
                        sc.r_raw.clone(),
                        &sc.global_xq_i32,
                        &sc.global_xscale_f32,
                        &sc.dummy_ro_u32,
                    );
                    launch_cont(
                        &tm.k_proj,
                        sc.xk.clone(),
                        sc.k_raw.clone(),
                        &sc.global_xq_i32,
                        &sc.global_xscale_f32,
                        &sc.dummy_ro_u32,
                    );
                    launch_cont(
                        &tm.v_proj,
                        sc.xv.clone(),
                        sc.v_buf.clone(),
                        &sc.global_xq_i32,
                        &sc.global_xscale_f32,
                        &sc.dummy_ro_u32,
                    );
                    if let Some(t) = t_int8 {
                        sync_if_profiled(client, &sc.dummy_ro_u32);
                        int8_bitlinear_us += t.elapsed().as_secs_f64() * 1e6;
                    }

                    let t_lif = PROFILED.then(Instant::now);
                    let (dw_h, dw_len) = if has_dyn {
                        (sc.delta_w.clone(), sc.delta_w_len)
                    } else {
                        (sc.dummy_ro_f32.clone(), 1)
                    };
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
                        time_state_off,
                        time_lif_v_off,
                        0,
                        1,
                        2,
                        lif,
                        has_dyn,
                        dense_baseline,
                        true,
                    );
                    if let Some(t) = t_lif {
                        sync_if_profiled(client, &sc.dummy_ro_u32);
                        rwkv_decay_lif_us += t.elapsed().as_secs_f64() * 1e6;
                    }

                    let t_spk = PROFILED.then(Instant::now);
                    launch_spike(
                        &tm.o_proj,
                        &sc.active_idx_and_counts,
                        sc.idx_buf_len,
                        &sc.active_val,
                        sc.val_buf_len,
                        &sc.spikes_f32,
                        sc.o_out.clone(),
                        &sc.dummy_ro_u32,
                    );
                    if let Some(t) = t_spk {
                        sync_if_profiled(client, &sc.dummy_ro_u32);
                        spike_bitlinear_us += t.elapsed().as_secs_f64() * 1e6;
                    }

                    let t_gate = PROFILED.then(Instant::now);
                    launch_sigmoid_gate_residual_add_into(
                        client,
                        sc.r_raw.clone(),
                        sc.o_out.clone(),
                        sc.x.clone(),
                        d,
                    );
                    if let Some(t) = t_gate {
                        sync_if_profiled(client, &sc.dummy_ro_u32);
                        rwkv_decay_lif_us += t.elapsed().as_secs_f64() * 1e6;
                    }
                }
                (
                    HwBlockTimeMix::Swa {
                        ln1_params_1d,
                        ln1_eps,
                        swa,
                    },
                    LayerTimeStateLayout::Swa { swa_idx },
                ) => {
                    let t_hyb = PROFILED.then(Instant::now);
                    launch_layer_norm_1d_into(
                        client,
                        sc.x.clone(),
                        ln1_params_1d.clone(),
                        sc.h_norm.clone(),
                        d,
                        *ln1_eps,
                    );
                    let h1_host = gpu_read_f32(client, sc.h_norm.clone(), d);
                    let hsc = sc
                        .hybrid_host_scratch
                        .as_mut()
                        .expect("hybrid host scratch allocated");
                    let swa_st = &mut state.swa_states[swa_idx];
                    swa.forward_step_into(
                        &h1_host,
                        &mut swa_st.k_cache,
                        &mut swa_st.v_cache,
                        &mut swa_st.pos,
                        &mut swa_st.len,
                        &mut hsc.swa_q,
                        &mut hsc.swa_k,
                        &mut hsc.swa_v,
                        &mut hsc.swa_scores,
                        &mut hsc.swa_ctx,
                        &mut hsc.o_out,
                        &hw.hybrid_pool,
                    );
                    let o_up = gpu_upload_f32(client, &hsc.o_out);
                    launch_residual_add_inplace(client, o_up, sc.x.clone(), d);
                    if let Some(t) = t_hyb {
                        sync_if_profiled(client, &sc.dummy_ro_u32);
                        rwkv_decay_lif_us += t.elapsed().as_secs_f64() * 1e6;
                    }
                }
                (
                    HwBlockTimeMix::Ttt {
                        ln1_params_1d,
                        ln1_eps,
                        ttt,
                    },
                    LayerTimeStateLayout::Ttt { ttt_idx },
                ) => {
                    let t_hyb = PROFILED.then(Instant::now);
                    launch_layer_norm_1d_into(
                        client,
                        sc.x.clone(),
                        ln1_params_1d.clone(),
                        sc.h_norm.clone(),
                        d,
                        *ln1_eps,
                    );
                    let h1_host = gpu_read_f32(client, sc.h_norm.clone(), d);
                    let hsc = sc
                        .hybrid_host_scratch
                        .as_mut()
                        .expect("hybrid host scratch allocated");
                    let ttt_st = &mut state.ttt_states[ttt_idx];
                    ttt.forward_step_into(
                        &h1_host,
                        &mut ttt_st.fast_w,
                        &mut hsc.ttt_q,
                        &mut hsc.ttt_k,
                        &mut hsc.ttt_v,
                        &mut hsc.ttt_gate,
                        &mut hsc.ttt_pred,
                        &mut hsc.ttt_u,
                        &mut hsc.ttt_o_raw,
                        &mut hsc.ttt_o_norm,
                        &mut hsc.o_out,
                        &hw.hybrid_pool,
                    );
                    let o_up = gpu_upload_f32(client, &hsc.o_out);
                    launch_residual_add_inplace(client, o_up, sc.x.clone(), d);
                    if let Some(t) = t_hyb {
                        sync_if_profiled(client, &sc.dummy_ro_u32);
                        rwkv_decay_lif_us += t.elapsed().as_secs_f64() * 1e6;
                    }
                }
                _ => panic!("GpuRwkvState layout mismatch against HwBlockTimeMix"),
            }

            // ChannelMix (100% on GPU!)
            let t_cm_shift = PROFILED.then(Instant::now);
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
            if let Some(t) = t_cm_shift {
                sync_if_profiled(client, &sc.dummy_ro_u32);
                rwkv_decay_lif_us += t.elapsed().as_secs_f64() * 1e6;
            }

            let t_cm_int8 = PROFILED.then(Instant::now);
            launch_cont(
                &block.channel_mix.k_proj,
                sc.xk.clone(),
                sc.k_ffn.clone(),
                &sc.global_xq_i32,
                &sc.global_xscale_f32,
                &sc.dummy_ro_u32,
            );
            launch_cont(
                &block.channel_mix.r_proj,
                sc.xr.clone(),
                sc.r_ch.clone(),
                &sc.global_xq_i32,
                &sc.global_xscale_f32,
                &sc.dummy_ro_u32,
            );
            if let Some(t) = t_cm_int8 {
                sync_if_profiled(client, &sc.dummy_ro_u32);
                int8_bitlinear_us += t.elapsed().as_secs_f64() * 1e6;
            }

            let t_cm_lif = PROFILED.then(Instant::now);
            let d_ffn = lay.chan_d_ffn;
            launch_channel_mix_lif_step_fused_into(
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
                1,
                2,
                lif,
                dense_baseline,
                true,
            );
            if let Some(t) = t_cm_lif {
                sync_if_profiled(client, &sc.dummy_ro_u32);
                rwkv_decay_lif_us += t.elapsed().as_secs_f64() * 1e6;
            }

            let t_cm_spk = PROFILED.then(Instant::now);
            launch_spike(
                &block.channel_mix.v_proj,
                &sc.active_idx_and_counts,
                sc.idx_buf_len,
                &sc.active_val,
                sc.val_buf_len,
                &sc.spikes_f32,
                sc.kv_out.clone(),
                &sc.dummy_ro_u32,
            );
            if let Some(t) = t_cm_spk {
                sync_if_profiled(client, &sc.dummy_ro_u32);
                spike_bitlinear_us += t.elapsed().as_secs_f64() * 1e6;
            }

            let t_cm_gate = PROFILED.then(Instant::now);
            launch_sigmoid_gate_residual_add_into(
                client,
                sc.r_ch.clone(),
                sc.kv_out.clone(),
                sc.x.clone(),
                d,
            );
            if let Some(t) = t_cm_gate {
                sync_if_profiled(client, &sc.dummy_ro_u32);
                rwkv_decay_lif_us += t.elapsed().as_secs_f64() * 1e6;
            }
        }

        // 2. Final LayerNorm + LM Head (writing total_spikes into `logits_and_meta[vocab_size]`)
        let t_lm = PROFILED.then(Instant::now);
        launch_layer_norm_1d_into(
            client,
            sc.x.clone(),
            hw.ln_out_params_1d.clone(),
            sc.h_norm.clone(),
            d,
            hw.ln_out_eps,
        );
        match &hw.lm_head {
            HwLmHead::Fp32 {
                weights,
                bias,
                bias_len,
                has_bias,
                col_major_by_in,
            } => {
                launch_lm_head_fp32_gemv_into(
                    client,
                    sc.h_norm.clone(),
                    weights.clone(),
                    bias.clone(),
                    *bias_len,
                    *has_bias,
                    sc.active_idx_and_counts.clone(),
                    sc.idx_buf_len,
                    1,
                    true,
                    sc.logits_and_meta.clone(),
                    sc.logits_and_meta_len,
                    d,
                    vocab_size,
                    *col_major_by_in,
                    false,
                );
            }
            HwLmHead::Int8 {
                weights_packed_col,
                row_scales,
                bias,
                bias_len,
                has_bias,
                d_words4,
            } => {
                launch_lm_head_int8_gemv_into(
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
                    true,
                    sc.logits_and_meta.clone(),
                    sc.logits_and_meta_len,
                    Some((sc.global_xq_i32.clone(), sc.global_xscale_f32.clone())),
                    vocab_size,
                    d,
                    *d_words4,
                );
            }
        }
        let lm_head_us = if let Some(t) = t_lm {
            sync_if_profiled(client, &sc.dummy_ro_u32);
            t.elapsed().as_secs_f64() * 1e6
        } else {
            0.0
        };

        // 3. ONE single host readback of `[vocab_size + 1]` floats (logits + active_spikes)
        let t_sync = PROFILED.then(Instant::now);
        let mut logits = gpu_read_f32(client, sc.logits_and_meta.clone(), sc.logits_and_meta_len);
        let host_sync_us = t_sync.map_or(0.0, |t| t.elapsed().as_secs_f64() * 1e6);

        let active_spikes = logits.pop().unwrap_or(0.0_f32).round().max(0.0_f32) as usize;
        let total_neurons = self.total_spiking_neurons();
        let avg_fire_rate = if total_neurons > 0 {
            (active_spikes as f32) / (total_neurons as f32)
        } else {
            0.0_f32
        };

        if let Some(acc) = profile {
            let step_bytes = self.theoretical_vram_bytes_per_token(avg_fire_rate);
            acc.record_step(
                spike_bitlinear_us,
                int8_bitlinear_us,
                rwkv_decay_lif_us,
                lm_head_us,
                host_sync_us,
                step_bytes,
            );
        }

        (logits, avg_fire_rate)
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
        let dense_baseline = self.config.use_dense_baseline;

        let mut sc = sim
            .scratch
            .lock()
            .expect("FastGpuSpikingRwkv cpu-sim scratch mutex poisoned");
        let sc = &mut *sc;

        let mut spike_bitlinear_us = 0.0_f64;
        let mut int8_bitlinear_us = 0.0_f64;
        let mut rwkv_decay_lif_us = 0.0_f64;

        let t0 = PROFILED.then(Instant::now);
        sc.x.copy_from_slice(&sim.embed_weight[token_id * d..(token_id + 1) * d]);
        if let Some(t) = t0 {
            rwkv_decay_lif_us += t.elapsed().as_secs_f64() * 1e6;
        }

        let mut active_spikes = 0usize;

        for (block, lay) in sim.blocks.iter().zip(self.state_layouts.iter()) {
            let t_ln1 = PROFILED.then(Instant::now);
            block.ln1.forward_into(&sc.x, &mut sc.h);
            if let Some(t) = t_ln1 {
                rwkv_decay_lif_us += t.elapsed().as_secs_f64() * 1e6;
            }

            match (&block.time_mix, lay.time) {
                (
                    SimBlockTimeMix::Rwkv(tm),
                    LayerTimeStateLayout::Rwkv {
                        time_state_off,
                        time_lif_v_off,
                        time_prev_x_off,
                    },
                ) => {
                    let t_shift = PROFILED.then(Instant::now);
                    {
                        let prev_x = &mut flat[time_prev_x_off..time_prev_x_off + d];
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
                        assert_eq!(time_lif_v_off, time_state_off + d);
                        let (ts_slice, tlv_slice) =
                            flat[time_state_off..time_state_off + 2 * d].split_at_mut(d);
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
                                dense_baseline,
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
                                dense_baseline,
                            )
                        }
                    };
                    active_spikes += k_active;
                    if let Some(t) = t_lif {
                        rwkv_decay_lif_us += t.elapsed().as_secs_f64() * 1e6;
                    }

                    let t_spk = PROFILED.then(Instant::now);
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
                        spike_bitlinear_us += t.elapsed().as_secs_f64() * 1e6;
                    }

                    let t_gate = PROFILED.then(Instant::now);
                    for c in 0..d {
                        sc.x[c] += sigmoid_f32(sc.r_raw[c]) * sc.o_out[c];
                    }
                    if let Some(t) = t_gate {
                        rwkv_decay_lif_us += t.elapsed().as_secs_f64() * 1e6;
                    }
                }
                (SimBlockTimeMix::Swa(swa), LayerTimeStateLayout::Swa { swa_idx }) => {
                    let t_hyb = PROFILED.then(Instant::now);
                    let swa_st = &mut state.swa_states[swa_idx];
                    swa.forward_step_into(
                        &sc.h,
                        &mut swa_st.k_cache,
                        &mut swa_st.v_cache,
                        &mut swa_st.pos,
                        &mut swa_st.len,
                        &mut sc.swa_q,
                        &mut sc.swa_k,
                        &mut sc.swa_v,
                        &mut sc.swa_scores,
                        &mut sc.swa_ctx,
                        &mut sc.o_out,
                        &sim.pool,
                    );
                    for c in 0..d {
                        sc.x[c] += sc.o_out[c];
                    }
                    if let Some(t) = t_hyb {
                        rwkv_decay_lif_us += t.elapsed().as_secs_f64() * 1e6;
                    }
                }
                (SimBlockTimeMix::Ttt(ttt), LayerTimeStateLayout::Ttt { ttt_idx }) => {
                    let t_hyb = PROFILED.then(Instant::now);
                    let ttt_st = &mut state.ttt_states[ttt_idx];
                    ttt.forward_step_into(
                        &sc.h,
                        &mut ttt_st.fast_w,
                        &mut sc.ttt_q,
                        &mut sc.ttt_k,
                        &mut sc.ttt_v,
                        &mut sc.ttt_gate,
                        &mut sc.ttt_pred,
                        &mut sc.ttt_u,
                        &mut sc.ttt_o_raw,
                        &mut sc.ttt_o_norm,
                        &mut sc.o_out,
                        &sim.pool,
                    );
                    for c in 0..d {
                        sc.x[c] += sc.o_out[c];
                    }
                    if let Some(t) = t_hyb {
                        rwkv_decay_lif_us += t.elapsed().as_secs_f64() * 1e6;
                    }
                }
                _ => panic!("GpuRwkvState layout mismatch against SimBlockTimeMix"),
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
            if let Some(t) = t_cm_shift {
                rwkv_decay_lif_us += t.elapsed().as_secs_f64() * 1e6;
            }

            let d_ffn = lay.chan_d_ffn;
            let t_cm_int8 = PROFILED.then(Instant::now);
            block
                .channel_mix
                .k_proj
                .forward_into(&sc.xk, &mut sc.k_ffn[..d_ffn], &mut sc.x_q_i32);
            block
                .channel_mix
                .r_proj
                .forward_into(&sc.xr, &mut sc.r_ch, &mut sc.x_q_i32);
            if let Some(t) = t_cm_int8 {
                int8_bitlinear_us += t.elapsed().as_secs_f64() * 1e6;
            }

            let t_cm_lif = PROFILED.then(Instant::now);
            let cm_k_active = {
                let c_lif_v = &mut flat[lay.chan_lif_v_off..lay.chan_lif_v_off + d_ffn];
                channel_mix_lif_step_fused_cpu(
                    &sc.k_ffn[..d_ffn],
                    c_lif_v,
                    &mut sc.spikes_f32[..d_ffn],
                    &mut sc.active_idx[..d_ffn],
                    &mut sc.active_val[..d_ffn],
                    lif,
                    dense_baseline,
                )
            };
            active_spikes += cm_k_active;
            if let Some(t) = t_cm_lif {
                rwkv_decay_lif_us += t.elapsed().as_secs_f64() * 1e6;
            }

            let t_cm_spk = PROFILED.then(Instant::now);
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
                spike_bitlinear_us += t.elapsed().as_secs_f64() * 1e6;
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
            acc.record_step(
                spike_bitlinear_us,
                int8_bitlinear_us,
                rwkv_decay_lif_us,
                lm_head_us,
                0.0,
                step_bytes,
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
    use crate::{HybridLayerConfig, ModelPreset, SpikingRwkv, SpikingRwkvConfig};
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
            if let Some(tm) = &mut block.time_mix {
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
            }
            if let Some(swa) = &mut block.swa_time_mix {
                for l in [
                    &mut swa.q_proj,
                    &mut swa.k_proj,
                    &mut swa.v_proj,
                    &mut swa.o_proj,
                ] {
                    let [r, c] = l.weight.val().dims();
                    l.weight = det_param_2d(&mut rng, r, c, base_scale, &device);
                }
            }
            if let Some(ttt) = &mut block.ttt_time_mix {
                for l in [
                    &mut ttt.q_proj,
                    &mut ttt.k_proj,
                    &mut ttt.v_proj,
                    &mut ttt.o_proj,
                    &mut ttt.gate_proj,
                ] {
                    let [r, c] = l.weight.val().dims();
                    l.weight = det_param_2d(&mut rng, r, c, base_scale, &device);
                }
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
            // Hybrid SWA + TTT compatibility
            SpikingRwkvConfig::new(128, 64, 3)
                .with_ffn_mult(2)
                .with_lif(LifConfig::default().with_max_spike_level(2))
                .with_bitlinear_all(true)
                .with_tie_embeddings(true)
                .with_hybrid(HybridLayerConfig {
                    ttt_layers: vec![1],
                    swa_layers: vec![2],
                    swa_window: 16,
                    swa_q_heads: 4,
                    swa_kv_heads: 2,
                    rope_theta: 10_000.0,
                    ttt_heads: 4,
                    ttt_chunk_size: 8,
                    ttt_ridge_lambda: 1.0,
                }),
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
}
