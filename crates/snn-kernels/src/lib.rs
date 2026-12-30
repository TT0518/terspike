//! Phase 2 CubeCL 0.11.4 GPU kernels for Spiking-RWKV × BitNet b1.58:
//!
//! 1. **Fused LIF Forward + Surrogate Backward (`lif_kernel`)**:
//!    - Fuses the `for t in 0..seq_len` recurrence into a single GPU kernel launch (both forward
//!      and reverse-time FastSigmoid surrogate BPTT backward), supporting binary (`D=1`) and ISN
//!      (`D>1`) modes plus soft/hard reset.
//!    - Provides:
//!      - Pure-Rust CPU reference functions (`lif_forward_cpu`, `lif_backward_cpu`)
//!      - Direct CubeCL GPU launchers (`launch_lif_forward`, `launch_lif_backward`, `lif_forward_gpu`, `lif_backward_gpu`)
//!      - Zero-copy Burn 0.22.1 `Tensor<3>` bridge with custom `Autodiff` (`fused_lif_forward_seq`,
//!        `fused_lif_forward_seq_with_init`, `fused_lif_forward_seq_with_state`, `fused_lif_forward_with_vpre`)
//!
//! 2. **BitPlane-SNN Ternary `AND + POPCNT` GEMV (`bitplane_gemv`)**:
//!    - Executes multiplication-free 2-bit ternary matrix-vector products on 32-channel bit-packed
//!      spikes using zero-word skipping + `AND` + hardware `count_ones()` (`__popc` / `popcount` /
//!      `countBits`), caching `spike_words` in GPU shared memory up to [`MAX_SHARED_WORDS`] with an
//!      automatic global-memory fallback.

pub mod bitplane_gemv;
pub mod cpu_fast;
pub mod gpu_fast;
pub mod lif_kernel;
pub mod time_decay_kernel;
pub mod train_fast;

pub use cpu_fast::*;

pub use bitplane_gemv::{
    GpuPackedBitLinear, GpuPackedInt8BitLinear, INT8_ACT_EPS, INT8_ACT_QMAX, MAX_ISN_PLANES,
    MAX_SHARED_WORDS, bitplane_gemv_cpu, bitplane_gemv_global_kernel, bitplane_gemv_gpu,
    bitplane_gemv_isn_cpu, bitplane_gemv_isn_global_kernel, bitplane_gemv_isn_gpu,
    bitplane_gemv_isn_kernel, bitplane_gemv_shared_kernel, bitplane_int8_gemv_cpu,
    bitplane_int8_gemv_global_kernel, bitplane_int8_gemv_gpu, bitplane_int8_gemv_shared_kernel,
    launch_bitplane_gemv, launch_bitplane_gemv_global, launch_bitplane_gemv_isn,
    launch_bitplane_gemv_isn_global, launch_bitplane_gemv_isn_shared, launch_bitplane_gemv_shared,
    launch_bitplane_int8_gemv, launch_bitplane_int8_gemv_global, launch_bitplane_int8_gemv_shared,
    pack_isn_spikes_cpu, pack_spikes_cpu, pack_ternary_weights_cpu, quantize_int8_absmax_cpu,
};
pub use lif_kernel::{
    LifBackwardCpuOutput, LifBackwardGpuHandles, LifForwardCpuOutput, LifForwardGpuHandles,
    fused_lif_backward_kernel, fused_lif_forward_kernel, fused_lif_forward_seq,
    fused_lif_forward_seq_with_init, fused_lif_forward_seq_with_state,
    fused_lif_forward_with_vpre, launch_lif_backward, launch_lif_backward_typed,
    launch_lif_forward, launch_lif_forward_typed, lif_backward_cpu, lif_backward_gpu,
    lif_forward_cpu, lif_forward_gpu,
};
pub use time_decay_kernel::{
    TimeDecayBackwardCpuOutput, TimeDecayBackwardGpuHandles, TimeDecayDynamicBackwardCpuOutput,
    TimeDecayDynamicBackwardGpuHandles, fused_time_decay_backward_kernel,
    fused_time_decay_dynamic_backward_kernel, fused_time_decay_dynamic_forward_kernel,
    fused_time_decay_forward_kernel, fused_time_decay_scan, fused_time_decay_scan_dynamic,
    launch_time_decay_backward, launch_time_decay_backward_typed,
    launch_time_decay_dynamic_backward, launch_time_decay_dynamic_backward_typed,
    launch_time_decay_dynamic_forward, launch_time_decay_dynamic_forward_typed,
    launch_time_decay_forward, launch_time_decay_forward_typed, time_decay_scan_backward_cpu,
    time_decay_scan_backward_gpu, time_decay_scan_dynamic_backward_cpu,
    time_decay_scan_dynamic_backward_gpu, time_decay_scan_dynamic_forward_cpu,
    time_decay_scan_dynamic_forward_gpu, time_decay_scan_forward_cpu, time_decay_scan_forward_gpu,
};

use std::time::{Duration, Instant};

use cubecl::CubeElement;
use cubecl::client::Client;
use snn_core::LifConfig;

/// Returns a CubeCL GPU [`Client`] and its backend label (`"cuda"`, `"vulkan"`, or `"metal"`)
/// for the highest-priority enabled GPU runtime feature, or `None` when built without GPU
/// runtime features (e.g. default `--features cpu`) or when no compatible GPU device is detected.
pub fn default_gpu_client_with_name() -> Option<(Client, &'static str)> {
    #[cfg(feature = "cuda")]
    if let Ok(dev) = cubecl::Device::cuda(0) {
        return Some((dev.client(), "cuda"));
    }

    #[cfg(feature = "vulkan")]
    if let Ok(dev) = cubecl::Device::vulkan(cubecl::device::WgpuDeviceKind::default()) {
        return Some((dev.client(), "vulkan"));
    }

    #[cfg(feature = "metal")]
    if let Ok(dev) = cubecl::Device::metal_msl(cubecl::device::WgpuDeviceKind::default()) {
        return Some((dev.client(), "metal"));
    }

    None
}

/// Returns a CubeCL GPU [`Client`] for the highest-priority enabled GPU runtime feature
/// (`cuda` > `vulkan` > `metal`), or `None` when built without GPU runtime features (e.g. default
/// `--features cpu`) or when no compatible GPU device is detected.
pub fn default_gpu_client() -> Option<Client> {
    default_gpu_client_with_name().map(|(client, _)| client)
}

/// Returns the active execution backend name (`"cuda"`, `"vulkan"`, `"metal"`, or `"cpu"`).
pub fn active_backend_name() -> &'static str {
    default_gpu_client_with_name().map_or("cpu", |(_, name)| name)
}

/// Summary of a standalone micro-benchmark run.
#[derive(Clone, Debug)]
pub struct KernelBenchReport {
    /// Total elapsed wall time across all timed iterations.
    pub elapsed: Duration,
    /// Number of timed iterations.
    pub iters: usize,
    /// Mean latency per iteration in microseconds.
    pub avg_us: f64,
    /// Effective throughput (tokens/sec for LIF, or G-synapses/sec for BitPlane GEMV).
    pub throughput: f64,
}

/// Micro-benchmarks fused LIF forward + backward on `client` for `[batch, seq_len, channels]`.
///
/// Throughput is reported in tokens/second (`batch * seq_len * iters / elapsed_secs`).
pub fn benchmark_lif_seq_gpu(
    client: &Client,
    batch: usize,
    seq_len: usize,
    channels: usize,
    config: &LifConfig,
    warmup: usize,
    iters: usize,
) -> KernelBenchReport {
    let total = batch * seq_len * channels;
    let input: Vec<f32> = (0..total).map(|i| ((i as f32) * 0.13).sin() * 1.4).collect();
    let grad_spikes = vec![1.0_f32; total];
    let in_handle = client.create_from_slice(f32::as_bytes(&input));
    let gs_handle = client.create_from_slice(f32::as_bytes(&grad_spikes));

    for _ in 0..warmup {
        let fwd = launch_lif_forward(client, in_handle.clone(), None, batch, seq_len, channels, config);
        let bwd = launch_lif_backward(
            client,
            gs_handle.clone(),
            fwd.v_pre,
            None,
            batch,
            seq_len,
            channels,
            config,
        );
        let _ = client.read_one(bwd.grad_v_init);
    }

    let start = Instant::now();
    let mut last_handle = None;
    for _ in 0..iters {
        let fwd = launch_lif_forward(client, in_handle.clone(), None, batch, seq_len, channels, config);
        let bwd = launch_lif_backward(
            client,
            gs_handle.clone(),
            fwd.v_pre,
            None,
            batch,
            seq_len,
            channels,
            config,
        );
        last_handle = Some(bwd.grad_v_init);
    }
    if let Some(h) = last_handle {
        let _ = client.read_one(h);
    }
    let elapsed = start.elapsed();
    let secs = elapsed.as_secs_f64().max(1e-9);
    let avg_us = (secs * 1e6) / (iters.max(1) as f64);
    let throughput = ((batch * seq_len * iters) as f64) / secs;

    KernelBenchReport {
        elapsed,
        iters,
        avg_us,
        throughput,
    }
}

/// Micro-benchmarks GPU BitPlane-SNN `AND + POPCNT` GEMV on pre-uploaded weight bit-planes.
///
/// Throughput is reported in billion synapses/second (`d_in * d_out * iters / elapsed_secs / 1e9`).
pub fn benchmark_bitplane_gemv_gpu(
    client: &Client,
    d_in: usize,
    d_out: usize,
    spike_density: f32,
    warmup: usize,
    iters: usize,
) -> KernelBenchReport {
    let mut spikes = vec![0.0_f32; d_in];
    let stride = (1.0 / spike_density.clamp(0.01, 1.0)).round() as usize;
    for (i, s) in spikes.iter_mut().enumerate() {
        if i % stride.max(1) == 0 {
            *s = 1.0;
        }
    }
    let spike_words = pack_spikes_cpu(&spikes);
    let weights_q: Vec<i8> = (0..(d_in * d_out))
        .map(|k| match k % 3 {
            0 => 1,
            1 => 0,
            _ => -1,
        })
        .collect();
    let (pos_masks, neg_masks, words_per_col) = pack_ternary_weights_cpu(&weights_q, d_in, d_out);
    let layer = GpuPackedBitLinear::from_packed_parts(
        client.clone(),
        d_in,
        d_out,
        words_per_col,
        0.25,
        &pos_masks,
        &neg_masks,
    );
    let spike_handle = client.create_from_slice(u32::as_bytes(&spike_words));

    for _ in 0..warmup {
        let out = layer.forward_packed_handle(spike_handle.clone());
        let _ = client.read_one(out);
    }

    let start = Instant::now();
    let mut last = None;
    for _ in 0..iters {
        last = Some(layer.forward_packed_handle(spike_handle.clone()));
    }
    if let Some(h) = last {
        let _ = client.read_one(h);
    }
    let elapsed = start.elapsed();
    let secs = elapsed.as_secs_f64().max(1e-9);
    let avg_us = (secs * 1e6) / (iters.max(1) as f64);
    let throughput = ((d_in as f64) * (d_out as f64) * (iters as f64)) / secs / 1e9;

    KernelBenchReport {
        elapsed,
        iters,
        avg_us,
        throughput,
    }
}

/// Micro-benchmarks fused single-launch GPU ISN (`D > 1`) BitPlane-SNN `AND + POPCNT` GEMV
/// on pre-uploaded weight bit-planes and bit-sliced spike planes.
///
/// Throughput is reported in billion synapses/second (`d_in * d_out * iters / elapsed_secs / 1e9`).
pub fn benchmark_bitplane_gemv_isn_gpu(
    client: &Client,
    d_in: usize,
    d_out: usize,
    max_spike_level: u32,
    spike_density: f32,
    warmup: usize,
    iters: usize,
) -> KernelBenchReport {
    let mut spikes = vec![0.0_f32; d_in];
    let stride = (1.0_f32 / spike_density.clamp(0.01_f32, 1.0_f32)).round() as usize;
    let max_lvl = max_spike_level.max(1);
    for (i, s) in spikes.iter_mut().enumerate() {
        if i % stride.max(1) == 0 {
            let lvl = ((i / stride.max(1)) as u32 % max_lvl) + 1;
            *s = lvl as f32;
        }
    }
    let bit_planes = pack_isn_spikes_cpu(&spikes, max_lvl);
    let num_planes = bit_planes.len();
    let flat_planes: Vec<u32> = bit_planes.iter().flat_map(|p| p.iter().copied()).collect();

    let (pos_masks, neg_masks, words_per_col, _w_zero) =
        generate_packed_ternary_weights_fast(d_in, d_out, 0xA1B2_C3D4_E5F6_0718);
    let layer = GpuPackedBitLinear::from_packed_parts(
        client.clone(),
        d_in,
        d_out,
        words_per_col,
        0.25_f32,
        &pos_masks,
        &neg_masks,
    );
    let planes_handle = client.create_from_slice(u32::as_bytes(&flat_planes));

    for _ in 0..warmup {
        let out = layer.forward_isn_handle(planes_handle.clone(), num_planes);
        let _ = client.read_one(out);
    }

    let start = Instant::now();
    let mut last = None;
    for _ in 0..iters {
        last = Some(layer.forward_isn_handle(planes_handle.clone(), num_planes));
    }
    if let Some(h) = last {
        let _ = client.read_one(h);
    }
    let elapsed = start.elapsed();
    let secs = elapsed.as_secs_f64().max(1e-9);
    let avg_us = (secs * 1e6) / (iters.max(1) as f64);
    let throughput = ((d_in as f64) * (d_out as f64) * (iters as f64)) / secs / 1e9;

    KernelBenchReport {
        elapsed,
        iters,
        avg_us,
        throughput,
    }
}

/// Result of a single BitPlane-SNN `AND + POPCNT` GEMV scale-up benchmark point.
#[derive(Clone, Debug)]
pub struct GemvBenchResult {
    /// Human-readable model scale and projection label (e.g. `"7B FFN (16384->4096)"`).
    pub label: String,
    /// Input feature dimension `d_in`.
    pub d_in: usize,
    /// Output feature dimension `d_out`.
    pub d_out: usize,
    /// Measured spike sparsity ratio `1.0 - r_spike` (fraction of zero spikes, ~0.89 at `r_spike ~ 0.11`).
    pub sparsity_spike: f32,
    /// Measured ternary weight zero ratio `mean(W_q == 0)` (~0.33).
    pub weight_zero_ratio: f32,
    /// Packed 2-bit bit-plane weight size in bytes (`2 * d_out * ceil(d_in / 32) * 4`).
    pub packed_bytes: usize,
    /// Equivalent dense FP32 weight size in bytes (`d_in * d_out * 4`).
    pub fp32_bytes: usize,
    /// Mean GEMV latency per iteration in microseconds.
    pub avg_latency_us: f64,
    /// Dense-equivalent throughput in GOPS (`2 * d_in * d_out / latency_s / 1e9`).
    pub effective_gops: f64,
    /// Active execution backend (`"cuda"`, `"vulkan"`, `"metal"`, or `"cpu"`).
    pub backend: String,
}

#[inline]
fn splitmix64(state: &mut u64) -> u64 {
    *state = state.wrapping_add(0x9E37_79B9_7F4A_7C15);
    let mut z = *state;
    z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
    z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
    z ^ (z >> 31)
}

/// Generates deterministic packed sparse binary spikes targeting `r_spike ~ 0.11` (`sparsity ~ 0.89`).
/// Returns `(spike_words, measured_sparsity_spike)`.
fn generate_sparse_spike_words_fast(d_in: usize, seed: u64) -> (Vec<u32>, f32) {
    let words_per_col = d_in.div_ceil(32);
    let mut words = vec![0u32; words_per_col];
    let mut rng = seed;
    let mut active = 0usize;
    for i in 0..d_in {
        // Target ~11% firing rate (89% spike sparsity) matching observed Spiking-RWKV BitNet stats.
        if (splitmix64(&mut rng) % 1000) < 110 {
            words[i / 32] |= 1u32 << (i % 32);
            active += 1;
        }
    }
    let sparsity_spike = if d_in == 0 {
        1.0_f32
    } else {
        1.0_f32 - (active as f32) / (d_in as f32)
    };
    (words, sparsity_spike)
}

/// Generates deterministic packed ternary bit-planes (`pos_masks`, `neg_masks`) directly at
/// word granularity (`pos & neg == 0`) with `P(w == 0) = 21/64 = 0.328125` (~33%) and equal
/// `+1`/`-1` balance. Returns `(pos_masks, neg_masks, words_per_col, measured_weight_zero_ratio)`.
fn generate_packed_ternary_weights_fast(
    d_in: usize,
    d_out: usize,
    seed: u64,
) -> (Vec<u32>, Vec<u32>, usize, f32) {
    let words_per_col = d_in.div_ceil(32);
    let total_words = d_out * words_per_col;
    let mut pos_masks = vec![0u32; total_words];
    let mut neg_masks = vec![0u32; total_words];
    let tail_bits = d_in % 32;
    let tail_mask = if tail_bits == 0 {
        u32::MAX
    } else {
        (1u32 << tail_bits) - 1
    };

    let mut rng = seed;
    let mut non_zero_bits = 0u64;

    for j in 0..d_out {
        let base = j * words_per_col;
        for w in 0..words_per_col {
            let valid_mask = if w + 1 == words_per_col {
                tail_mask
            } else {
                u32::MAX
            };
            let a = splitmix64(&mut rng);
            let b = splitmix64(&mut rng);
            let c = splitmix64(&mut rng);
            let d = splitmix64(&mut rng);

            let r0 = a as u32;
            let r1 = (a >> 32) as u32;
            let r2 = b as u32;
            let r3 = (b >> 32) as u32;
            let r4 = c as u32;
            let r5 = (c >> 32) as u32;
            let r_sign = d as u32;

            // Exact probability: 1/4 + (1/4)*(1/4) + (1/4)*(1/16) = 21/64 = 0.328125 (~0.33)
            let is_zero = (r0 & r1) | ((!r0 & r1) & r2 & r3) | ((r0 & !r1) & r2 & r3 & r4 & r5);
            let non_zero = (!is_zero) & valid_mask;
            let pos = non_zero & r_sign;
            let neg = non_zero & (!r_sign);

            pos_masks[base + w] = pos;
            neg_masks[base + w] = neg;
            non_zero_bits += non_zero.count_ones() as u64;
        }
    }

    let total_weights = (d_in as u64) * (d_out as u64);
    let weight_zero_ratio = if total_weights == 0 {
        0.0_f32
    } else {
        1.0_f32 - (non_zero_bits as f32) / (total_weights as f32)
    };

    (pos_masks, neg_masks, words_per_col, weight_zero_ratio)
}

/// Benchmarks real multiplication-free `AND + POPCNT` BitPlane GEMV across representative
/// Phase 1–4 scale-up FFN and attention output shapes (`3M`, `34M`, `50M`, `1B`, `3B`, `7B`)
/// at realistic sparse firing rate (`r_spike ~ 0.11`, `sparsity_spike ~ 0.89`) and ternary
/// weight zero ratio (`w_zero ~ 0.33`).
///
/// Automatically executes on GPU (`cuda`, `vulkan`, or `metal`) when a GPU feature is enabled
/// and a compatible device is available, and falls back to `bitplane_gemv_cpu` under `cpu`.
pub fn benchmark_scale_gemv_suite(iters: usize) -> Vec<GemvBenchResult> {
    const SCALE_SHAPES: [(&str, usize, usize); 7] = [
        ("3M FFN (1024->256)", 1024, 256),
        ("34M FFN (2048->512)", 2048, 512),
        ("50M FFN (3072->768)", 3072, 768),
        ("1B FFN (8192->2048)", 8192, 2048),
        ("3B FFN (10240->2560)", 10240, 2560),
        ("7B FFN (16384->4096)", 16384, 4096),
        ("7B Attn (4096->4096)", 4096, 4096),
    ];

    let iters = iters.max(1);
    let gpu_env = default_gpu_client_with_name();
    let mut results = Vec::with_capacity(SCALE_SHAPES.len());

    for (idx, &(label, d_in, d_out)) in SCALE_SHAPES.iter().enumerate() {
        let seed_base = 0x5150_1337_0000_0001u64.wrapping_add((idx as u64) * 0x1_0001);
        let (spike_words, sparsity_spike) = generate_sparse_spike_words_fast(d_in, seed_base);
        let (pos_masks, neg_masks, words_per_col, weight_zero_ratio) =
            generate_packed_ternary_weights_fast(d_in, d_out, seed_base ^ 0xDEAD_BEEF_CAFE_BABE);

        let packed_bytes = (pos_masks.len() + neg_masks.len()) * std::mem::size_of::<u32>();
        let fp32_bytes = d_in * d_out * std::mem::size_of::<f32>();
        let gamma = 0.25_f32;

        let (avg_latency_us, backend) = if let Some((ref client, backend_name)) = gpu_env {
            let layer = GpuPackedBitLinear::from_packed_parts(
                client.clone(),
                d_in,
                d_out,
                words_per_col,
                gamma,
                &pos_masks,
                &neg_masks,
            );
            let spike_handle = client.create_from_slice(u32::as_bytes(&spike_words));

            let warmup = iters.clamp(1, 5);
            for _ in 0..warmup {
                let out = layer.forward_packed_handle(spike_handle.clone());
                let _ = client.read_one(out);
            }

            let start = Instant::now();
            let mut last = None;
            for _ in 0..iters {
                last = Some(layer.forward_packed_handle(spike_handle.clone()));
            }
            if let Some(h) = last {
                let _ = client.read_one(h);
            }
            let secs = start.elapsed().as_secs_f64().max(1e-9);
            ((secs * 1e6) / (iters as f64), backend_name.to_string())
        } else {
            // Warmup on CPU
            let _ = std::hint::black_box(bitplane_gemv_cpu(
                &spike_words,
                &pos_masks,
                &neg_masks,
                d_out,
                words_per_col,
                gamma,
            ));

            let start = Instant::now();
            for _ in 0..iters {
                let out = bitplane_gemv_cpu(
                    &spike_words,
                    &pos_masks,
                    &neg_masks,
                    d_out,
                    words_per_col,
                    gamma,
                );
                let _ = std::hint::black_box(out);
            }
            let secs = start.elapsed().as_secs_f64().max(1e-9);
            ((secs * 1e6) / (iters as f64), "cpu".to_string())
        };

        // Dense-equivalent GEMV OPs = 2 * d_in * d_out (MAC = mul + add)
        let dense_ops = 2.0 * (d_in as f64) * (d_out as f64);
        let effective_gops = dense_ops / (avg_latency_us * 1e3);

        results.push(GemvBenchResult {
            label: label.to_string(),
            d_in,
            d_out,
            sparsity_spike,
            weight_zero_ratio,
            packed_bytes,
            fp32_bytes,
            avg_latency_us,
            effective_gops,
            backend,
        });
    }

    results
}

/// Generates deterministic continuous activations `x` and quantizes them via per-token AbsMax
/// INT8 (`quantize_int8_absmax_cpu`). Returns `(x_q, act_scale, zero_ratio)`.
fn generate_int8_activations_fast(d_in: usize, seed: u64) -> (Vec<i32>, f32, f32) {
    let mut rng = seed;
    let x: Vec<f32> = (0..d_in)
        .map(|_| {
            // Map uniform u32 to [-1.0, 1.0]
            let u = (splitmix64(&mut rng) >> 40) as f32 / ((1u32 << 24) as f32);
            u * 2.0_f32 - 1.0_f32
        })
        .collect();
    let (x_q, act_scale) = quantize_int8_absmax_cpu(&x);
    let zeros = x_q.iter().filter(|&&v| v == 0).count();
    let zero_ratio = if d_in == 0 {
        1.0_f32
    } else {
        (zeros as f32) / (d_in as f32)
    };
    (x_q, act_scale, zero_ratio)
}

/// Micro-benchmarks GPU 2-bit BitPlane INT8 GEMV on pre-uploaded weight bit-planes and
/// pre-quantized INT8 activations.
///
/// Throughput is reported in billion synapses/second (`d_in * d_out * iters / elapsed_secs / 1e9`).
pub fn benchmark_bitplane_int8_gemv_gpu(
    client: &Client,
    d_in: usize,
    d_out: usize,
    warmup: usize,
    iters: usize,
) -> KernelBenchReport {
    let (x_q, act_scale, _zero_ratio) = generate_int8_activations_fast(d_in, 0x1818_2929_3A3A_4B4B);
    let (pos_masks, neg_masks, words_per_col, _w_zero) =
        generate_packed_ternary_weights_fast(d_in, d_out, 0x5C5C_6D6D_7E7E_8F8F);
    let layer = GpuPackedInt8BitLinear::from_packed_parts(
        client.clone(),
        d_in,
        d_out,
        words_per_col,
        0.25_f32,
        &pos_masks,
        &neg_masks,
    );
    let x_handle = client.create_from_slice(i32::as_bytes(&x_q));

    for _ in 0..warmup {
        let out = layer.forward_quantized_handle(x_handle.clone(), act_scale);
        let _ = client.read_one(out);
    }

    let start = Instant::now();
    let mut last = None;
    for _ in 0..iters {
        last = Some(layer.forward_quantized_handle(x_handle.clone(), act_scale));
    }
    if let Some(h) = last {
        let _ = client.read_one(h);
    }
    let elapsed = start.elapsed();
    let secs = elapsed.as_secs_f64().max(1e-9);
    let avg_us = (secs * 1e6) / (iters.max(1) as f64);
    let throughput = ((d_in as f64) * (d_out as f64) * (iters as f64)) / secs / 1e9;

    KernelBenchReport {
        elapsed,
        iters,
        avg_us,
        throughput,
    }
}

/// Benchmarks real multiplication-free 2-bit BitPlane INT8 GEMV (`--bitlinear-all` continuous
/// projections) across representative Phase 1–4 scale-up FFN and attention shapes (`3M`, `34M`,
/// `50M`, `1B`, `3B`, `7B`, including `16384 -> 4096`) at dense INT8 activations and ternary
/// weight zero ratio (`w_zero ~ 0.33`).
///
/// Automatically executes on GPU (`cuda`, `vulkan`, or `metal`) when a GPU feature is enabled
/// and a compatible device is available, and falls back to [`bitplane_int8_gemv_cpu`] under `cpu`.
pub fn benchmark_int8_gemv_suite(iters: usize) -> Vec<GemvBenchResult> {
    const SCALE_SHAPES: [(&str, usize, usize); 7] = [
        ("3M FFN (1024->256)", 1024, 256),
        ("34M FFN (2048->512)", 2048, 512),
        ("50M FFN (3072->768)", 3072, 768),
        ("1B FFN (8192->2048)", 8192, 2048),
        ("3B FFN (10240->2560)", 10240, 2560),
        ("7B FFN (16384->4096)", 16384, 4096),
        ("7B Attn (4096->4096)", 4096, 4096),
    ];

    let iters = iters.max(1);
    let gpu_env = default_gpu_client_with_name();
    let mut results = Vec::with_capacity(SCALE_SHAPES.len());

    for (idx, &(label, d_in, d_out)) in SCALE_SHAPES.iter().enumerate() {
        let seed_base = 0x18B1_7742_0000_0001u64.wrapping_add((idx as u64) * 0x1_0001);
        let (x_q, act_scale, sparsity_act) = generate_int8_activations_fast(d_in, seed_base);
        let (pos_masks, neg_masks, words_per_col, weight_zero_ratio) =
            generate_packed_ternary_weights_fast(d_in, d_out, seed_base ^ 0xDEAD_BEEF_CAFE_BABE);

        let packed_bytes = (pos_masks.len() + neg_masks.len()) * std::mem::size_of::<u32>();
        let fp32_bytes = d_in * d_out * std::mem::size_of::<f32>();
        let gamma = 0.25_f32;

        let (avg_latency_us, backend) = if let Some((ref client, backend_name)) = gpu_env {
            let layer = GpuPackedInt8BitLinear::from_packed_parts(
                client.clone(),
                d_in,
                d_out,
                words_per_col,
                gamma,
                &pos_masks,
                &neg_masks,
            );
            let x_handle = client.create_from_slice(i32::as_bytes(&x_q));

            let warmup = iters.clamp(1, 5);
            for _ in 0..warmup {
                let out = layer.forward_quantized_handle(x_handle.clone(), act_scale);
                let _ = client.read_one(out);
            }

            let start = Instant::now();
            let mut last = None;
            for _ in 0..iters {
                last = Some(layer.forward_quantized_handle(x_handle.clone(), act_scale));
            }
            if let Some(h) = last {
                let _ = client.read_one(h);
            }
            let secs = start.elapsed().as_secs_f64().max(1e-9);
            ((secs * 1e6) / (iters as f64), backend_name.to_string())
        } else {
            let _ = std::hint::black_box(bitplane_int8_gemv_cpu(
                &x_q,
                act_scale,
                &pos_masks,
                &neg_masks,
                d_in,
                d_out,
                words_per_col,
                gamma,
            ));

            let start = Instant::now();
            for _ in 0..iters {
                let out = bitplane_int8_gemv_cpu(
                    &x_q,
                    act_scale,
                    &pos_masks,
                    &neg_masks,
                    d_in,
                    d_out,
                    words_per_col,
                    gamma,
                );
                let _ = std::hint::black_box(out);
            }
            let secs = start.elapsed().as_secs_f64().max(1e-9);
            ((secs * 1e6) / (iters as f64), "cpu".to_string())
        };

        // Dense-equivalent GEMV OPs = 2 * d_in * d_out (MAC = mul + add)
        let dense_ops = 2.0 * (d_in as f64) * (d_out as f64);
        let effective_gops = dense_ops / (avg_latency_us * 1e3);

        results.push(GemvBenchResult {
            label: label.to_string(),
            d_in,
            d_out,
            sparsity_spike: sparsity_act,
            weight_zero_ratio,
            packed_bytes,
            fp32_bytes,
            avg_latency_us,
            effective_gops,
            backend,
        });
    }

    results
}

#[cfg(test)]
mod tests {
    use super::*;
    use burn::prelude::*;

    fn test_burn_device() -> Device {
        #[cfg(feature = "cuda")]
        {
            Device::cuda(0)
        }
        #[cfg(all(not(feature = "cuda"), feature = "vulkan"))]
        {
            Device::vulkan(Default::default())
        }
        #[cfg(all(not(feature = "cuda"), not(feature = "vulkan"), feature = "metal"))]
        {
            Device::metal(Default::default())
        }
        #[cfg(all(
            not(feature = "cuda"),
            not(feature = "vulkan"),
            not(feature = "metal"),
            feature = "cpu"
        ))]
        {
            Device::flex()
        }
    }

    fn tensor_to_vec<const D: usize>(t: &Tensor<D>) -> Vec<f32> {
        t.clone()
            .into_data()
            .try_to_vec::<f32>()
            .expect("tensor data must convert to Vec<f32>")
    }

    fn deterministic_inputs(batch: usize, seq_len: usize, channels: usize) -> Vec<f32> {
        let n = batch * seq_len * channels;
        (0..n)
            .map(|i| {
                let x = i as f32;
                (x * 0.73 + 0.17).sin() * 1.45 + 0.31 * (x * 0.29).cos()
            })
            .collect()
    }

    fn deterministic_v_init(batch: usize, channels: usize) -> Vec<f32> {
        (0..(batch * channels))
            .map(|i| ((i as f32) * 0.41).cos() * 0.45)
            .collect()
    }

    fn deterministic_grad_weights(batch: usize, seq_len: usize, channels: usize) -> Vec<f32> {
        (0..(batch * seq_len * channels))
            .map(|i| ((i as f32) * 0.53 + 0.2).cos() * 0.9 - 0.15)
            .collect()
    }

    fn max_abs_diff(a: &[f32], b: &[f32]) -> f32 {
        assert_eq!(a.len(), b.len());
        a.iter()
            .zip(b.iter())
            .map(|(x, y)| (x - y).abs())
            .fold(0.0_f32, f32::max)
    }

    /// Naive dense ternary GEMV reference: `out[j] = gamma * sum_i (spikes[i] * weights_q[i, j])`.
    fn dense_ternary_gemv_ref(
        spikes: &[f32],
        weights_q: &[i8],
        d_in: usize,
        d_out: usize,
        gamma: f32,
    ) -> Vec<f32> {
        let mut out = vec![0.0_f32; d_out];
        for j in 0..d_out {
            let mut sum = 0.0_f32;
            for i in 0..d_in {
                sum += spikes[i] * (weights_q[i * d_out + j] as f32);
            }
            out[j] = sum * gamma;
        }
        out
    }

    #[test]
    fn lif_cpu_forward_and_backward_match_snn_core_exact_autodiff() {
        let device = test_burn_device().autodiff();
        let batch = 2usize;
        let seq_len = 8usize;
        let channels = 7usize; // odd channel count to exercise non-multiple-of-4 paths

        let input_data = deterministic_inputs(batch, seq_len, channels);
        let v_init_data = deterministic_v_init(batch, channels);
        let loss_w_data = deterministic_grad_weights(batch, seq_len, channels);

        let configs = [
            LifConfig::new(0.65, 0.9, 6.0).with_hard_reset(false),
            LifConfig::new(0.65, 0.9, 6.0).with_hard_reset(true),
            LifConfig::new(0.75, 0.55, 5.0)
                .with_hard_reset(false)
                .with_max_spike_level(4),
            LifConfig::new(0.75, 0.55, 5.0)
                .with_hard_reset(true)
                .with_max_spike_level(4),
            LifConfig::new(0.65, 0.9, 6.0)
                .with_hard_reset(false)
                .with_bipolar(true),
            LifConfig::new(0.65, 0.9, 6.0)
                .with_hard_reset(true)
                .with_bipolar(true),
            LifConfig::new(0.75, 0.55, 5.0)
                .with_hard_reset(false)
                .with_max_spike_level(3)
                .with_bipolar(true),
            LifConfig::new(0.75, 0.55, 5.0)
                .with_hard_reset(true)
                .with_max_spike_level(3)
                .with_bipolar(true),
        ];

        for cfg in &configs {
            let cpu_fwd = lif_forward_cpu(
                &input_data,
                Some(&v_init_data),
                batch,
                seq_len,
                channels,
                cfg,
            );
            let cpu_bwd = lif_backward_cpu(
                &loss_w_data,
                &cpu_fwd.v_pre,
                None,
                batch,
                seq_len,
                channels,
                cfg,
            );

            // Reference: snn-core Burn autodiff BPTT
            let input_t = Tensor::<3>::from_data(
                TensorData::new(input_data.clone(), [batch, seq_len, channels]),
                &device,
            )
            .require_grad();
            let v_init_t = Tensor::<2>::from_data(
                TensorData::new(v_init_data.clone(), [batch, channels]),
                &device,
            )
            .require_grad();
            let loss_w_t = Tensor::<3>::from_data(
                TensorData::new(loss_w_data.clone(), [batch, seq_len, channels]),
                &device,
            );

            let ref_out = snn_core::lif_forward_seq_with_state(
                input_t.clone(),
                Some(v_init_t.clone()),
                cfg,
            );
            let ref_spikes = tensor_to_vec(&ref_out.spikes);
            let ref_v_final = tensor_to_vec(&ref_out.v_final);

            let spike_err = max_abs_diff(&cpu_fwd.spikes, &ref_spikes);
            let vf_err = max_abs_diff(&cpu_fwd.v_final, &ref_v_final);
            assert!(
                spike_err < 1e-5,
                "CPU forward spike mismatch ({cfg:?}): max_err={spike_err}"
            );
            assert!(
                vf_err < 1e-5,
                "CPU forward v_final mismatch ({cfg:?}): max_err={vf_err}"
            );

            let loss = (ref_out.spikes * loss_w_t).sum();
            let grads = loss.backward();
            let ref_grad_in = tensor_to_vec(&input_t.grad(&grads).expect("input grad"));
            let ref_grad_vi = tensor_to_vec(&v_init_t.grad(&grads).expect("v_init grad"));

            let gin_err = max_abs_diff(&cpu_bwd.grad_input, &ref_grad_in);
            let gvi_err = max_abs_diff(&cpu_bwd.grad_v_init, &ref_grad_vi);
            assert!(
                gin_err < 1e-5,
                "CPU backward grad_input mismatch ({cfg:?}): max_err={gin_err}"
            );
            assert!(
                gvi_err < 1e-5,
                "CPU backward grad_v_init mismatch ({cfg:?}): max_err={gvi_err}"
            );

            // Verify bipolar configs actually exercise both negative and positive spikes
            if cfg.bipolar {
                assert!(
                    cpu_fwd.spikes.iter().any(|&s| s <= -1.0_f32),
                    "bipolar test should produce negative spikes ({cfg:?})"
                );
                assert!(
                    cpu_fwd.spikes.iter().any(|&s| s >= 1.0_f32),
                    "bipolar test should produce positive spikes ({cfg:?})"
                );
                let max_l = cfg.max_spike_level as f32;
                assert!(
                    cpu_fwd.spikes.iter().all(|&s| s >= -max_l && s <= max_l),
                    "bipolar spikes out of [-D, +D] ({cfg:?})"
                );
            }
        }
    }

    #[test]
    fn lif_surrogate_derivative_matches_central_finite_differences() {
        let eps = 1e-3_f32;
        let configs = [
            LifConfig::new(0.5, 1.0, 5.0).with_max_spike_level(1),
            LifConfig::new(0.5, 0.75, 4.0).with_max_spike_level(3),
            LifConfig::new(0.5, 1.0, 5.0)
                .with_max_spike_level(1)
                .with_bipolar(true),
            LifConfig::new(0.5, 0.75, 4.0)
                .with_max_spike_level(3)
                .with_bipolar(true),
        ];
        let test_vs = [-2.6_f32, -1.2, -0.4, 0.0, 0.4, 0.9, 1.35, 2.1, 3.0];

        let soft_spike = |v: f32, cfg: &LifConfig| -> f32 {
            (1..=cfg.max_spike_level)
                .map(|k| {
                    let th = (k as f32) * cfg.v_th;
                    let xp = v - th;
                    let pos = 0.5_f32 * (xp / (1.0_f32 + cfg.surrogate_alpha * xp.abs()) + 1.0_f32);
                    if cfg.bipolar {
                        let xn = -v - th;
                        let neg =
                            0.5_f32 * (xn / (1.0_f32 + cfg.surrogate_alpha * xn.abs()) + 1.0_f32);
                        pos - neg
                    } else {
                        pos
                    }
                })
                .sum()
        };

        for cfg in &configs {
            // Single-step T=1 sequence: grad_input[0] == ds/dv when grad_spikes == [1.0]
            let bwd = lif_backward_cpu(
                &vec![1.0_f32; test_vs.len()],
                &test_vs,
                None,
                1,
                1,
                test_vs.len(),
                cfg,
            );

            for (&v, &analytic_ds_dv) in test_vs.iter().zip(bwd.grad_input.iter()) {
                let fd = (soft_spike(v + eps, cfg) - soft_spike(v - eps, cfg)) / (2.0 * eps);
                assert!(
                    (analytic_ds_dv - fd).abs() < 1e-4,
                    "Finite-diff ds/dv mismatch at v={v} ({cfg:?}): analytic={analytic_ds_dv}, fd={fd}"
                );
            }
        }
    }

    #[test]
    fn lif_burn_bridge_fused_forward_and_autodiff_match_snn_core() {
        let device = test_burn_device().autodiff();
        let shapes = [(2usize, 12usize, 16usize), (2usize, 10usize, 13usize)];

        let configs = [
            LifConfig::new(0.7, 0.85, 8.0).with_hard_reset(false),
            LifConfig::new(0.7, 0.85, 8.0).with_hard_reset(true),
            LifConfig::new(0.6, 0.5, 4.0)
                .with_hard_reset(false)
                .with_max_spike_level(3),
            LifConfig::new(0.6, 0.5, 4.0)
                .with_hard_reset(true)
                .with_max_spike_level(3),
            LifConfig::new(0.7, 0.85, 8.0)
                .with_hard_reset(false)
                .with_bipolar(true),
            LifConfig::new(0.7, 0.85, 8.0)
                .with_hard_reset(true)
                .with_bipolar(true),
            LifConfig::new(0.6, 0.5, 4.0)
                .with_hard_reset(false)
                .with_max_spike_level(3)
                .with_bipolar(true),
            LifConfig::new(0.6, 0.5, 4.0)
                .with_hard_reset(true)
                .with_max_spike_level(3)
                .with_bipolar(true),
        ];

        for &(batch, seq_len, channels) in &shapes {
            let input_data = deterministic_inputs(batch, seq_len, channels);
            let v_init_data = deterministic_v_init(batch, channels);
            let loss_w_data = deterministic_grad_weights(batch, seq_len, channels);

            for cfg in &configs {
                // 1. Zero-init path (`fused_lif_forward_seq` vs `snn_core::lif_forward_seq`)
                let x_ref = Tensor::<3>::from_data(
                    TensorData::new(input_data.clone(), [batch, seq_len, channels]),
                    &device,
                )
                .require_grad();
                let x_fused = Tensor::<3>::from_data(
                    TensorData::new(input_data.clone(), [batch, seq_len, channels]),
                    &device,
                )
                .require_grad();
                let w = Tensor::<3>::from_data(
                    TensorData::new(loss_w_data.clone(), [batch, seq_len, channels]),
                    &device,
                );

                let s_ref = snn_core::lif_forward_seq(x_ref.clone(), cfg);
                let s_fused = fused_lif_forward_seq(x_fused.clone(), cfg);

                let fwd_err = max_abs_diff(&tensor_to_vec(&s_ref), &tensor_to_vec(&s_fused));
                assert!(
                    fwd_err < 1e-5,
                    "Burn bridge forward mismatch (C={channels}, {cfg:?}): err={fwd_err}"
                );

                let g_ref = (s_ref * w.clone()).sum().backward();
                let g_fused = (s_fused * w.clone()).sum().backward();
                let dx_ref = tensor_to_vec(&x_ref.grad(&g_ref).expect("ref grad"));
                let dx_fused = tensor_to_vec(&x_fused.grad(&g_fused).expect("fused grad"));
                let bwd_err = max_abs_diff(&dx_ref, &dx_fused);
                assert!(
                    bwd_err < 1e-5,
                    "Burn bridge backward mismatch (C={channels}, {cfg:?}): err={bwd_err}"
                );

                // 2. Explicit v_init path (`fused_lif_forward_seq_with_init`)
                let x_ref2 = Tensor::<3>::from_data(
                    TensorData::new(input_data.clone(), [batch, seq_len, channels]),
                    &device,
                )
                .require_grad();
                let vi_ref2 = Tensor::<2>::from_data(
                    TensorData::new(v_init_data.clone(), [batch, channels]),
                    &device,
                )
                .require_grad();
                let x_fused2 = Tensor::<3>::from_data(
                    TensorData::new(input_data.clone(), [batch, seq_len, channels]),
                    &device,
                )
                .require_grad();
                let vi_fused2 = Tensor::<2>::from_data(
                    TensorData::new(v_init_data.clone(), [batch, channels]),
                    &device,
                )
                .require_grad();

                let out_ref2 = snn_core::lif_forward_seq_with_state(
                    x_ref2.clone(),
                    Some(vi_ref2.clone()),
                    cfg,
                );
                let s_fused2 = fused_lif_forward_seq_with_init(
                    x_fused2.clone(),
                    Some(vi_fused2.clone()),
                    cfg,
                );

                let g_ref2 = (out_ref2.spikes * w.clone()).sum().backward();
                let g_fused2 = (s_fused2 * w).sum().backward();
                let dvi_err = max_abs_diff(
                    &tensor_to_vec(&vi_ref2.grad(&g_ref2).expect("ref vi grad")),
                    &tensor_to_vec(&vi_fused2.grad(&g_fused2).expect("fused vi grad")),
                );
                assert!(
                    dvi_err < 1e-5,
                    "Burn bridge v_init grad mismatch (C={channels}, {cfg:?}): err={dvi_err}"
                );
            }
        }
    }

    #[test]
    fn lif_burn_bridge_handles_non_contiguous_and_empty_seq() {
        let device = test_burn_device().autodiff();
        let cfg = LifConfig::new(0.6, 0.85, 8.0);

        // Non-contiguous [B, T, C] created via swap_dims from [B, C, T]
        let batch = 2usize;
        let seq_len = 8usize;
        let channels = 12usize;
        let raw = deterministic_inputs(batch, channels, seq_len);
        let base = Tensor::<3>::from_data(TensorData::new(raw, [batch, channels, seq_len]), &device)
            .require_grad();
        let x_nc = base.clone().swap_dims(1, 2);

        let s_ref = snn_core::lif_forward_seq(x_nc.clone(), &cfg);
        let s_fused = fused_lif_forward_seq(x_nc.clone(), &cfg);
        assert!(
            max_abs_diff(&tensor_to_vec(&s_ref), &tensor_to_vec(&s_fused)) < 1e-5,
            "non-contiguous forward mismatch"
        );

        let state_out = fused_lif_forward_seq_with_state(x_nc.clone(), None, &cfg);
        let ref_state = snn_core::lif_forward_seq_with_state(x_nc, None, &cfg);
        assert!(
            max_abs_diff(&tensor_to_vec(&state_out.v_final), &tensor_to_vec(&ref_state.v_final))
                < 1e-5,
            "non-contiguous v_final mismatch"
        );

        // Empty sequence T=0
        let empty = Tensor::<3>::zeros([batch, 0, channels], &device);
        let empty_out = fused_lif_forward_seq_with_state(empty, None, &cfg);
        assert_eq!(empty_out.spikes.dims(), [batch, 0, channels]);
        assert_eq!(empty_out.v_final.dims(), [batch, channels]);
    }

    #[test]
    fn bitplane_gemv_cpu_matches_naive_dense_ternary_matmul() {
        let dims = [(1usize, 5usize), (31, 17), (32, 32), (37, 64), (256, 128), (1024, 256)];

        for &(d_in, d_out) in &dims {
            // Deterministic sparse binary spikes (~15% active, plus all-zero 32-bit words)
            let mut spikes = vec![0.0_f32; d_in];
            for (i, s) in spikes.iter_mut().enumerate() {
                // Deliberately keep words 1 and 3 completely zero to exercise zero-word skip
                let word = i / 32;
                if word == 1 || word == 3 {
                    *s = 0.0;
                } else if (i * 17 + 5) % 7 == 0 {
                    *s = 1.0;
                }
            }

            let weights_q: Vec<i8> = (0..(d_in * d_out))
                .map(|k| match (k * 31 + 13) % 5 {
                    0 | 1 => 0,
                    2 | 3 => 1,
                    _ => -1,
                })
                .collect();
            let gamma = 0.1375_f32;

            let spike_words = pack_spikes_cpu(&spikes);
            let (pos_masks, neg_masks, words_per_col) =
                pack_ternary_weights_cpu(&weights_q, d_in, d_out);

            let packed_out =
                bitplane_gemv_cpu(&spike_words, &pos_masks, &neg_masks, d_out, words_per_col, gamma);
            let dense_out = dense_ternary_gemv_ref(&spikes, &weights_q, d_in, d_out, gamma);

            let err = max_abs_diff(&packed_out, &dense_out);
            assert!(
                err < 1e-5,
                "BitPlane GEMV CPU mismatch for ({d_in}x{d_out}): max_err={err}"
            );
        }
    }

    #[cfg(any(feature = "cuda", feature = "vulkan", feature = "metal"))]
    #[test]
    fn gpu_fused_lif_matches_cpu_reference_and_snn_core() {
        let client =
            default_gpu_client().expect("GPU client must be available when GPU feature enabled");

        // Cover N=4 (channels=64), N=2 (channels=18), N=1 (channels=13)
        let shapes = [(2usize, 32usize, 64usize), (2, 16, 18), (3, 12, 13)];
        let configs = [
            LifConfig::new(0.65, 0.9, 10.0).with_hard_reset(false),
            LifConfig::new(0.65, 0.9, 10.0).with_hard_reset(true),
            LifConfig::new(0.75, 0.6, 5.0)
                .with_hard_reset(false)
                .with_max_spike_level(4),
            LifConfig::new(0.75, 0.6, 5.0)
                .with_hard_reset(true)
                .with_max_spike_level(4),
            LifConfig::new(0.65, 0.9, 10.0)
                .with_hard_reset(false)
                .with_bipolar(true),
            LifConfig::new(0.65, 0.9, 10.0)
                .with_hard_reset(true)
                .with_bipolar(true),
            LifConfig::new(0.75, 0.6, 5.0)
                .with_hard_reset(false)
                .with_max_spike_level(3)
                .with_bipolar(true),
            LifConfig::new(0.75, 0.6, 5.0)
                .with_hard_reset(true)
                .with_max_spike_level(3)
                .with_bipolar(true),
        ];

        for &(batch, seq_len, channels) in &shapes {
            let input = deterministic_inputs(batch, seq_len, channels);
            let v_init = deterministic_v_init(batch, channels);
            let grad_spikes = deterministic_grad_weights(batch, seq_len, channels);
            let grad_v_final = deterministic_v_init(batch, channels);

            for cfg in &configs {
                let cpu_fwd = lif_forward_cpu(&input, Some(&v_init), batch, seq_len, channels, cfg);
                let gpu_fwd =
                    lif_forward_gpu(&client, &input, Some(&v_init), batch, seq_len, channels, cfg);

                assert!(
                    max_abs_diff(&cpu_fwd.spikes, &gpu_fwd.spikes) < 1e-5,
                    "GPU LIF spikes mismatch ({batch}x{seq_len}x{channels}, {cfg:?})"
                );
                assert!(
                    max_abs_diff(&cpu_fwd.v_pre, &gpu_fwd.v_pre) < 1e-5,
                    "GPU LIF v_pre mismatch ({batch}x{seq_len}x{channels}, {cfg:?})"
                );
                assert!(
                    max_abs_diff(&cpu_fwd.v_final, &gpu_fwd.v_final) < 1e-5,
                    "GPU LIF v_final mismatch ({batch}x{seq_len}x{channels}, {cfg:?})"
                );

                let cpu_bwd = lif_backward_cpu(
                    &grad_spikes,
                    &cpu_fwd.v_pre,
                    Some(&grad_v_final),
                    batch,
                    seq_len,
                    channels,
                    cfg,
                );
                let gpu_bwd = lif_backward_gpu(
                    &client,
                    &grad_spikes,
                    &gpu_fwd.v_pre,
                    Some(&grad_v_final),
                    batch,
                    seq_len,
                    channels,
                    cfg,
                );

                let gi_err = max_abs_diff(&cpu_bwd.grad_input, &gpu_bwd.grad_input);
                let gvi_err = max_abs_diff(&cpu_bwd.grad_v_init, &gpu_bwd.grad_v_init);
                assert!(
                    gi_err < 1e-5,
                    "GPU LIF grad_input mismatch ({batch}x{seq_len}x{channels}, {cfg:?}): err={gi_err}"
                );
                assert!(
                    gvi_err < 1e-5,
                    "GPU LIF grad_v_init mismatch ({batch}x{seq_len}x{channels}, {cfg:?}): err={gvi_err}"
                );
            }
        }
    }

    #[cfg(any(feature = "cuda", feature = "vulkan", feature = "metal"))]
    #[test]
    fn gpu_bitplane_gemv_shared_and_global_match_cpu_and_dense() {
        let client =
            default_gpu_client().expect("GPU client must be available when GPU feature enabled");

        let dims = [(37usize, 64usize), (256, 128), (1024, 256), (4096, 512)];
        for &(d_in, d_out) in &dims {
            let mut spikes = vec![0.0_f32; d_in];
            for (i, s) in spikes.iter_mut().enumerate() {
                if (i / 32) % 3 != 1 && (i * 19 + 3) % 8 == 0 {
                    *s = 1.0;
                }
            }
            let weights_q: Vec<i8> = (0..(d_in * d_out))
                .map(|k| match (k * 29 + 7) % 5 {
                    0 | 1 => 0,
                    2 => 1,
                    _ => -1,
                })
                .collect();
            let gamma = 0.215_f32;

            let spike_words = pack_spikes_cpu(&spikes);
            let (pos_masks, neg_masks, words_per_col) =
                pack_ternary_weights_cpu(&weights_q, d_in, d_out);

            let dense_ref = dense_ternary_gemv_ref(&spikes, &weights_q, d_in, d_out, gamma);
            let cpu_out =
                bitplane_gemv_cpu(&spike_words, &pos_masks, &neg_masks, d_out, words_per_col, gamma);
            let gpu_shared_out = bitplane_gemv_gpu(
                &client,
                &spike_words,
                &pos_masks,
                &neg_masks,
                d_out,
                words_per_col,
                gamma,
            );

            // Also verify GpuPackedBitLinear wrapper
            let gpu_layer = GpuPackedBitLinear::from_packed_parts(
                client.clone(),
                d_in,
                d_out,
                words_per_col,
                gamma,
                &pos_masks,
                &neg_masks,
            );
            let gpu_layer_out = gpu_layer.forward_packed(&spike_words);

            // Also verify explicit global-memory fallback kernel directly
            let s_h = client.create_from_slice(u32::as_bytes(&spike_words));
            let p_h = client.create_from_slice(u32::as_bytes(&pos_masks));
            let n_h = client.create_from_slice(u32::as_bytes(&neg_masks));
            let g_out_h =
                launch_bitplane_gemv_global(&client, s_h, p_h, n_h, d_out, words_per_col, gamma);
            let g_out_bytes = client.read_one(g_out_h).expect("read global gemv");
            let gpu_global_out = f32::from_bytes(&g_out_bytes)[..d_out].to_vec();

            assert!(
                max_abs_diff(&gpu_shared_out, &dense_ref) < 1e-5,
                "GPU shared BitPlane GEMV mismatch vs dense ({d_in}x{d_out})"
            );
            assert!(
                max_abs_diff(&gpu_shared_out, &cpu_out) < 1e-5,
                "GPU shared BitPlane GEMV mismatch vs CPU ({d_in}x{d_out})"
            );
            assert!(
                max_abs_diff(&gpu_layer_out, &dense_ref) < 1e-5,
                "GpuPackedBitLinear mismatch vs dense ({d_in}x{d_out})"
            );
            assert!(
                max_abs_diff(&gpu_global_out, &dense_ref) < 1e-5,
                "GPU global fallback BitPlane GEMV mismatch vs dense ({d_in}x{d_out})"
            );
        }
    }

    #[cfg(any(feature = "cuda", feature = "vulkan", feature = "metal"))]
    #[test]
    fn gpu_bitplane_gemv_auto_fallback_exceeding_max_shared_words() {
        let client =
            default_gpu_client().expect("GPU client must be available when GPU feature enabled");
        // d_in = 65,600 => words_per_col = 2050 > MAX_SHARED_WORDS (2048)
        let d_in = (MAX_SHARED_WORDS + 2) * 32;
        let d_out = 16usize;

        let mut spikes = vec![0.0_f32; d_in];
        for i in (0..d_in).step_by(97) {
            spikes[i] = 1.0;
        }
        let weights_q: Vec<i8> = (0..(d_in * d_out))
            .map(|k| match (k * 13 + 7) % 5 {
                0 | 1 => 0,
                2 => 1,
                _ => -1,
            })
            .collect();
        let gamma = 0.05_f32;

        let spike_words = pack_spikes_cpu(&spikes);
        let (pos_masks, neg_masks, words_per_col) =
            pack_ternary_weights_cpu(&weights_q, d_in, d_out);
        assert!(words_per_col > MAX_SHARED_WORDS);

        let cpu_out =
            bitplane_gemv_cpu(&spike_words, &pos_masks, &neg_masks, d_out, words_per_col, gamma);
        let gpu_out = bitplane_gemv_gpu(
            &client,
            &spike_words,
            &pos_masks,
            &neg_masks,
            d_out,
            words_per_col,
            gamma,
        );
        let err = max_abs_diff(&cpu_out, &gpu_out);
        assert!(
            err < 1e-4,
            "GPU auto-fallback BitPlane GEMV (> MAX_SHARED_WORDS) mismatch: err={err}"
        );
    }

    /// Reference Burn autodiff implementation of the per-channel exponential decay scan loop.
    fn time_decay_scan_ref_burn(u: Tensor<3>, decay: Tensor<1>) -> Tensor<3> {
        let [batch, seq_len, channels] = u.dims();
        let device = u.device();
        if seq_len == 0 {
            return Tensor::zeros([batch, 0, channels], &device);
        }
        let decay_2d = decay.unsqueeze_dim::<2>(0);
        let mut h = Tensor::<2>::zeros([batch, channels], &device);
        let mut steps = Vec::with_capacity(seq_len);
        for t in 0..seq_len {
            let u_t = u
                .clone()
                .slice([0..batch, t..t + 1, 0..channels])
                .squeeze_dim::<2>(1);
            h = h * decay_2d.clone() + u_t;
            steps.push(h.clone());
        }
        Tensor::stack::<3>(steps, 1)
    }

    #[test]
    fn time_decay_scan_burn_bridge_forward_and_autodiff_match_reference_loop() {
        let device = test_burn_device().autodiff();
        // Cover N=4 (C=16), N=2 (C=10), N=1 (C=7), plus T=1 and B=1
        let shapes = [
            (2usize, 12usize, 16usize),
            (3, 9, 10),
            (2, 11, 7),
            (1, 1, 8),
        ];

        for &(batch, seq_len, channels) in &shapes {
            let u_data = deterministic_inputs(batch, seq_len, channels);
            let decay_data: Vec<f32> = (0..channels)
                .map(|c| {
                    let frac = if channels > 1 {
                        (c as f32) / ((channels - 1) as f32)
                    } else {
                        0.0
                    };
                    let w = -0.37 - 5.13 * frac;
                    (-w.exp()).exp()
                })
                .collect();
            let loss_w_data = deterministic_grad_weights(batch, seq_len, channels);

            let u_ref = Tensor::<3>::from_data(
                TensorData::new(u_data.clone(), [batch, seq_len, channels]),
                &device,
            )
            .require_grad();
            let d_ref = Tensor::<1>::from_data(
                TensorData::new(decay_data.clone(), [channels]),
                &device,
            )
            .require_grad();
            let u_fused = Tensor::<3>::from_data(
                TensorData::new(u_data.clone(), [batch, seq_len, channels]),
                &device,
            )
            .require_grad();
            let d_fused = Tensor::<1>::from_data(
                TensorData::new(decay_data.clone(), [channels]),
                &device,
            )
            .require_grad();
            let w = Tensor::<3>::from_data(
                TensorData::new(loss_w_data.clone(), [batch, seq_len, channels]),
                &device,
            );

            let h_ref = time_decay_scan_ref_burn(u_ref.clone(), d_ref.clone());
            let h_fused = fused_time_decay_scan(u_fused.clone(), d_fused.clone());

            let h_fused_vec = tensor_to_vec(&h_fused);
            let fwd_err = max_abs_diff(&tensor_to_vec(&h_ref), &h_fused_vec);
            assert!(
                fwd_err < 1e-5,
                "time_decay_scan forward mismatch ({batch}x{seq_len}x{channels}): err={fwd_err}"
            );

            let g_ref = (h_ref * w.clone()).sum().backward();
            let g_fused = (h_fused * w).sum().backward();

            let du_err = max_abs_diff(
                &tensor_to_vec(&u_ref.grad(&g_ref).expect("ref grad_u")),
                &tensor_to_vec(&u_fused.grad(&g_fused).expect("fused grad_u")),
            );
            let dd_err = max_abs_diff(
                &tensor_to_vec(&d_ref.grad(&g_ref).expect("ref grad_decay")),
                &tensor_to_vec(&d_fused.grad(&g_fused).expect("fused grad_decay")),
            );
            assert!(
                du_err < 1e-5,
                "time_decay_scan grad_u mismatch ({batch}x{seq_len}x{channels}): err={du_err}"
            );
            assert!(
                dd_err < 1e-5,
                "time_decay_scan grad_decay mismatch ({batch}x{seq_len}x{channels}): err={dd_err}"
            );

            // Also verify CPU reference functions directly
            let cpu_h =
                time_decay_scan_forward_cpu(&u_data, &decay_data, batch, seq_len, channels);
            let cpu_bwd = time_decay_scan_backward_cpu(
                &loss_w_data,
                &cpu_h,
                &decay_data,
                batch,
                seq_len,
                channels,
            );
            assert!(
                max_abs_diff(&cpu_h, &h_fused_vec) < 1e-5,
                "CPU time_decay forward mismatch"
            );
            assert!(
                max_abs_diff(
                    &cpu_bwd.grad_u,
                    &tensor_to_vec(&u_fused.grad(&g_fused).expect("fused grad_u"))
                ) < 1e-5,
                "CPU time_decay grad_u mismatch"
            );
            assert!(
                max_abs_diff(
                    &cpu_bwd.grad_decay,
                    &tensor_to_vec(&d_fused.grad(&g_fused).expect("fused grad_decay"))
                ) < 1e-5,
                "CPU time_decay grad_decay mismatch"
            );
        }
    }

    #[test]
    fn time_decay_scan_handles_non_contiguous_and_empty_seq() {
        let device = test_burn_device().autodiff();
        let batch = 2usize;
        let seq_len = 8usize;
        let channels = 12usize;

        let raw = deterministic_inputs(batch, channels, seq_len);
        let decay_data: Vec<f32> = (0..channels)
            .map(|c| 0.55 + 0.035 * (c as f32))
            .collect();
        let w_data = deterministic_grad_weights(batch, seq_len, channels);

        let base_ref =
            Tensor::<3>::from_data(TensorData::new(raw.clone(), [batch, channels, seq_len]), &device)
                .require_grad();
        let d_ref =
            Tensor::<1>::from_data(TensorData::new(decay_data.clone(), [channels]), &device)
                .require_grad();
        let base_fused =
            Tensor::<3>::from_data(TensorData::new(raw, [batch, channels, seq_len]), &device)
                .require_grad();
        let d_fused =
            Tensor::<1>::from_data(TensorData::new(decay_data.clone(), [channels]), &device)
                .require_grad();
        let w = Tensor::<3>::from_data(
            TensorData::new(w_data, [batch, seq_len, channels]),
            &device,
        );

        let h_ref = time_decay_scan_ref_burn(base_ref.clone().swap_dims(1, 2), d_ref.clone());
        let h_fused = fused_time_decay_scan(base_fused.clone().swap_dims(1, 2), d_fused.clone());
        assert!(
            max_abs_diff(&tensor_to_vec(&h_ref), &tensor_to_vec(&h_fused)) < 1e-5,
            "non-contiguous time_decay forward mismatch"
        );

        let g_ref = (h_ref * w.clone()).sum().backward();
        let g_fused = (h_fused * w).sum().backward();
        assert!(
            max_abs_diff(
                &tensor_to_vec(&base_ref.grad(&g_ref).expect("ref base grad")),
                &tensor_to_vec(&base_fused.grad(&g_fused).expect("fused base grad")),
            ) < 1e-5,
            "non-contiguous time_decay grad_u mismatch"
        );
        assert!(
            max_abs_diff(
                &tensor_to_vec(&d_ref.grad(&g_ref).expect("ref decay grad")),
                &tensor_to_vec(&d_fused.grad(&g_fused).expect("fused decay grad")),
            ) < 1e-5,
            "non-contiguous time_decay grad_decay mismatch"
        );

        // Empty sequence T=0
        let empty = Tensor::<3>::zeros([batch, 0, channels], &device).require_grad();
        let d_empty =
            Tensor::<1>::from_data(TensorData::new(decay_data, [channels]), &device).require_grad();
        let h_empty = fused_time_decay_scan(empty, d_empty);
        assert_eq!(h_empty.dims(), [batch, 0, channels]);
    }

    #[cfg(any(feature = "cuda", feature = "vulkan", feature = "metal"))]
    #[test]
    fn gpu_fused_time_decay_scan_matches_cpu_reference() {
        let client =
            default_gpu_client().expect("GPU client must be available when GPU feature enabled");
        let shapes = [(4usize, 32usize, 64usize), (2, 16, 18), (3, 12, 13)];

        for &(batch, seq_len, channels) in &shapes {
            let u = deterministic_inputs(batch, seq_len, channels);
            let decay: Vec<f32> = (0..channels)
                .map(|c| {
                    let frac = (c as f32) / ((channels - 1).max(1) as f32);
                    (-(-0.37 - 5.13 * frac).exp()).exp()
                })
                .collect();
            let grad_out = deterministic_grad_weights(batch, seq_len, channels);

            let cpu_h = time_decay_scan_forward_cpu(&u, &decay, batch, seq_len, channels);
            let gpu_h = time_decay_scan_forward_gpu(&client, &u, &decay, batch, seq_len, channels);
            assert!(
                max_abs_diff(&cpu_h, &gpu_h) < 1e-5,
                "GPU time_decay forward mismatch ({batch}x{seq_len}x{channels})"
            );

            let cpu_bwd =
                time_decay_scan_backward_cpu(&grad_out, &cpu_h, &decay, batch, seq_len, channels);
            let gpu_bwd =
                time_decay_scan_backward_gpu(&client, &grad_out, &gpu_h, &decay, batch, seq_len, channels);
            assert!(
                max_abs_diff(&cpu_bwd.grad_u, &gpu_bwd.grad_u) < 1e-5,
                "GPU time_decay grad_u mismatch ({batch}x{seq_len}x{channels})"
            );
            let gd_abs = max_abs_diff(&cpu_bwd.grad_decay, &gpu_bwd.grad_decay);
            let gd_rel = cpu_bwd
                .grad_decay
                .iter()
                .zip(gpu_bwd.grad_decay.iter())
                .map(|(a, b)| (a - b).abs() / a.abs().max(1.0))
                .fold(0.0_f32, f32::max);
        assert!(
            gd_rel < 1e-5,
            "GPU time_decay grad_decay mismatch ({batch}x{seq_len}x{channels}): abs={gd_abs}, rel={gd_rel}"
        );
        }
    }

    /// Reference Burn autodiff implementation of the dynamic data-dependent decay scan loop.
    fn time_decay_scan_dynamic_ref_burn(u: Tensor<3>, decay: Tensor<3>) -> Tensor<3> {
        let [batch, seq_len, channels] = u.dims();
        let device = u.device();
        if seq_len == 0 {
            return Tensor::zeros([batch, 0, channels], &device);
        }
        let mut h = Tensor::<2>::zeros([batch, channels], &device);
        let mut steps = Vec::with_capacity(seq_len);
        for t in 0..seq_len {
            let u_t = u
                .clone()
                .slice([0..batch, t..t + 1, 0..channels])
                .squeeze_dim::<2>(1);
            let d_t = decay
                .clone()
                .slice([0..batch, t..t + 1, 0..channels])
                .squeeze_dim::<2>(1);
            h = h * d_t + u_t;
            steps.push(h.clone());
        }
        Tensor::stack::<3>(steps, 1)
    }

    fn deterministic_dynamic_decay(batch: usize, seq_len: usize, channels: usize) -> Vec<f32> {
        let mut out = Vec::with_capacity(batch * seq_len * channels);
        for b in 0..batch {
            for t in 0..seq_len {
                for c in 0..channels {
                    let frac = if channels > 1 {
                        (c as f32) / ((channels - 1) as f32)
                    } else {
                        0.0_f32
                    };
                    let idx = ((b * seq_len + t) * channels + c) as f32;
                    let w = -0.37_f32 - 4.2_f32 * frac + 0.65_f32 * (idx * 0.31_f32 + 0.19_f32).sin();
                    out.push((-w.exp()).exp());
                }
            }
        }
        out
    }

    #[test]
    fn time_decay_scan_dynamic_burn_bridge_forward_and_autodiff_match_reference_loop() {
        let device = test_burn_device().autodiff();
        // Cover N=4 (C=16), N=2 (C=10), N=1 (C=7), plus T=1 and T=16
        let shapes = [
            (2usize, 16usize, 16usize),
            (3, 16, 10),
            (2, 16, 7),
            (2, 1, 16),
            (2, 1, 10),
            (1, 1, 7),
        ];

        for &(batch, seq_len, channels) in &shapes {
            let u_data = deterministic_inputs(batch, seq_len, channels);
            let decay_data = deterministic_dynamic_decay(batch, seq_len, channels);
            let loss_w_data = deterministic_grad_weights(batch, seq_len, channels);

            let u_ref = Tensor::<3>::from_data(
                TensorData::new(u_data.clone(), [batch, seq_len, channels]),
                &device,
            )
            .require_grad();
            let d_ref = Tensor::<3>::from_data(
                TensorData::new(decay_data.clone(), [batch, seq_len, channels]),
                &device,
            )
            .require_grad();
            let u_fused = Tensor::<3>::from_data(
                TensorData::new(u_data.clone(), [batch, seq_len, channels]),
                &device,
            )
            .require_grad();
            let d_fused = Tensor::<3>::from_data(
                TensorData::new(decay_data.clone(), [batch, seq_len, channels]),
                &device,
            )
            .require_grad();
            let w = Tensor::<3>::from_data(
                TensorData::new(loss_w_data.clone(), [batch, seq_len, channels]),
                &device,
            );

            let h_ref = time_decay_scan_dynamic_ref_burn(u_ref.clone(), d_ref.clone());
            let h_fused = fused_time_decay_scan_dynamic(u_fused.clone(), d_fused.clone());

            let h_fused_vec = tensor_to_vec(&h_fused);
            let fwd_err = max_abs_diff(&tensor_to_vec(&h_ref), &h_fused_vec);
            assert!(
                fwd_err < 1e-5_f32,
                "time_decay_scan_dynamic forward mismatch ({batch}x{seq_len}x{channels}): err={fwd_err}"
            );

            let g_ref = (h_ref * w.clone()).sum().backward();
            let g_fused = (h_fused * w).sum().backward();

            let fused_gu = tensor_to_vec(&u_fused.grad(&g_fused).expect("fused dynamic grad_u"));
            let fused_gd =
                tensor_to_vec(&d_fused.grad(&g_fused).expect("fused dynamic grad_decay"));

            let du_err = max_abs_diff(
                &tensor_to_vec(&u_ref.grad(&g_ref).expect("ref dynamic grad_u")),
                &fused_gu,
            );
            let dd_err = max_abs_diff(
                &tensor_to_vec(&d_ref.grad(&g_ref).expect("ref dynamic grad_decay")),
                &fused_gd,
            );
            assert!(
                du_err < 1e-5_f32,
                "time_decay_scan_dynamic grad_u mismatch ({batch}x{seq_len}x{channels}): err={du_err}"
            );
            assert!(
                dd_err < 1e-5_f32,
                "time_decay_scan_dynamic grad_decay mismatch ({batch}x{seq_len}x{channels}): err={dd_err}"
            );

            // Verify t=0 grad_decay is strictly 0.0
            for b in 0..batch {
                for c in 0..channels {
                    let idx0 = (b * seq_len) * channels + c;
                    assert_eq!(
                        fused_gd[idx0], 0.0_f32,
                        "grad_decay at t=0 must be 0.0 ({batch}x{seq_len}x{channels})"
                    );
                }
            }

            // Also verify CPU reference functions directly
            let cpu_h =
                time_decay_scan_dynamic_forward_cpu(&u_data, &decay_data, batch, seq_len, channels);
            let cpu_bwd = time_decay_scan_dynamic_backward_cpu(
                &loss_w_data,
                &cpu_h,
                &decay_data,
                batch,
                seq_len,
                channels,
            );
            assert!(
                max_abs_diff(&cpu_h, &h_fused_vec) < 1e-5_f32,
                "CPU time_decay_dynamic forward mismatch ({batch}x{seq_len}x{channels})"
            );
            assert!(
                max_abs_diff(&cpu_bwd.grad_u, &fused_gu) < 1e-5_f32,
                "CPU time_decay_dynamic grad_u mismatch ({batch}x{seq_len}x{channels})"
            );
            assert!(
                max_abs_diff(&cpu_bwd.grad_decay, &fused_gd) < 1e-5_f32,
                "CPU time_decay_dynamic grad_decay mismatch ({batch}x{seq_len}x{channels})"
            );
        }
    }

    #[test]
    fn time_decay_scan_dynamic_handles_non_contiguous_and_empty_seq() {
        let device = test_burn_device().autodiff();
        let batch = 2usize;
        let seq_len = 16usize;

        // Test non-contiguous swap_dims on BOTH u and decay across N=4 (12), N=2 (10), N=1 (7)
        for channels in [12usize, 10, 7] {
            let raw_u = deterministic_inputs(batch, channels, seq_len);
            let raw_d = deterministic_dynamic_decay(batch, channels, seq_len);
            let w_data = deterministic_grad_weights(batch, seq_len, channels);

            let base_u_ref = Tensor::<3>::from_data(
                TensorData::new(raw_u.clone(), [batch, channels, seq_len]),
                &device,
            )
            .require_grad();
            let base_d_ref = Tensor::<3>::from_data(
                TensorData::new(raw_d.clone(), [batch, channels, seq_len]),
                &device,
            )
            .require_grad();
            let base_u_fused =
                Tensor::<3>::from_data(TensorData::new(raw_u, [batch, channels, seq_len]), &device)
                    .require_grad();
            let base_d_fused =
                Tensor::<3>::from_data(TensorData::new(raw_d, [batch, channels, seq_len]), &device)
                    .require_grad();
            let w = Tensor::<3>::from_data(
                TensorData::new(w_data, [batch, seq_len, channels]),
                &device,
            );

            let h_ref = time_decay_scan_dynamic_ref_burn(
                base_u_ref.clone().swap_dims(1, 2),
                base_d_ref.clone().swap_dims(1, 2),
            );
            let h_fused = fused_time_decay_scan_dynamic(
                base_u_fused.clone().swap_dims(1, 2),
                base_d_fused.clone().swap_dims(1, 2),
            );
            assert!(
                max_abs_diff(&tensor_to_vec(&h_ref), &tensor_to_vec(&h_fused)) < 1e-5_f32,
                "non-contiguous dynamic time_decay forward mismatch (C={channels})"
            );

            let g_ref = (h_ref * w.clone()).sum().backward();
            let g_fused = (h_fused * w).sum().backward();
            assert!(
                max_abs_diff(
                    &tensor_to_vec(&base_u_ref.grad(&g_ref).expect("ref base u grad")),
                    &tensor_to_vec(&base_u_fused.grad(&g_fused).expect("fused base u grad")),
                ) < 1e-5_f32,
                "non-contiguous dynamic time_decay grad_u mismatch (C={channels})"
            );
            assert!(
                max_abs_diff(
                    &tensor_to_vec(&base_d_ref.grad(&g_ref).expect("ref base d grad")),
                    &tensor_to_vec(&base_d_fused.grad(&g_fused).expect("fused base d grad")),
                ) < 1e-5_f32,
                "non-contiguous dynamic time_decay grad_decay mismatch (C={channels})"
            );
        }

        // Empty sequence T=0 across Burn bridge and CPU helpers
        let channels = 12usize;
        let u_empty = Tensor::<3>::zeros([batch, 0, channels], &device).require_grad();
        let d_empty = Tensor::<3>::zeros([batch, 0, channels], &device).require_grad();
        let h_empty = fused_time_decay_scan_dynamic(u_empty, d_empty);
        assert_eq!(h_empty.dims(), [batch, 0, channels]);

        let cpu_empty_h = time_decay_scan_dynamic_forward_cpu(&[], &[], batch, 0, channels);
        assert!(cpu_empty_h.is_empty());
        let cpu_empty_bwd =
            time_decay_scan_dynamic_backward_cpu(&[], &[], &[], batch, 0, channels);
        assert!(cpu_empty_bwd.grad_u.is_empty());
        assert!(cpu_empty_bwd.grad_decay.is_empty());
    }

    #[cfg(any(feature = "cuda", feature = "vulkan", feature = "metal"))]
    #[test]
    fn gpu_fused_time_decay_scan_dynamic_matches_cpu_reference() {
        let client =
            default_gpu_client().expect("GPU client must be available when GPU feature enabled");
        let shapes = [
            (4usize, 32usize, 64usize), // N=4
            (2, 16, 18),                // N=2
            (3, 16, 13),                // N=1
            (2, 1, 16),                 // T=1, N=4
            (2, 1, 7),                  // T=1, N=1
            (2, 0, 16),                 // T=0
        ];

        for &(batch, seq_len, channels) in &shapes {
            let u = deterministic_inputs(batch, seq_len, channels);
            let decay = deterministic_dynamic_decay(batch, seq_len, channels);
            let grad_out = deterministic_grad_weights(batch, seq_len, channels);

            let cpu_h =
                time_decay_scan_dynamic_forward_cpu(&u, &decay, batch, seq_len, channels);
            let gpu_h =
                time_decay_scan_dynamic_forward_gpu(&client, &u, &decay, batch, seq_len, channels);
            assert!(
                max_abs_diff(&cpu_h, &gpu_h) < 1e-5_f32,
                "GPU dynamic time_decay forward mismatch ({batch}x{seq_len}x{channels})"
            );

            let cpu_bwd = time_decay_scan_dynamic_backward_cpu(
                &grad_out, &cpu_h, &decay, batch, seq_len, channels,
            );
            let gpu_bwd = time_decay_scan_dynamic_backward_gpu(
                &client, &grad_out, &gpu_h, &decay, batch, seq_len, channels,
            );
            assert!(
                max_abs_diff(&cpu_bwd.grad_u, &gpu_bwd.grad_u) < 1e-5_f32,
                "GPU dynamic time_decay grad_u mismatch ({batch}x{seq_len}x{channels})"
            );
            assert!(
                max_abs_diff(&cpu_bwd.grad_decay, &gpu_bwd.grad_decay) < 1e-5_f32,
                "GPU dynamic time_decay grad_decay mismatch ({batch}x{seq_len}x{channels})"
            );
        }
    }

    #[cfg(any(feature = "cuda", feature = "vulkan", feature = "metal"))]
    #[test]
    fn gpu_micro_benchmarks_smoke_test() {
        let client =
            default_gpu_client().expect("GPU client must be available when GPU feature enabled");
        let cfg = LifConfig::default();
        let lif_rep = benchmark_lif_seq_gpu(&client, 4, 256, 256, &cfg, 2, 10);
        let gemv_rep = benchmark_bitplane_gemv_gpu(&client, 1024, 256, 0.12, 2, 20);
        assert!(lif_rep.throughput > 0.0 && lif_rep.avg_us.is_finite());
        assert!(gemv_rep.throughput > 0.0 && gemv_rep.avg_us.is_finite());
        println!(
            "[snn-kernels bench] Fused LIF (B=4,T=256,C=256 fwd+bwd): {:.1} us/iter ({:.0} tok/s)",
            lif_rep.avg_us, lif_rep.throughput
        );
        println!(
            "[snn-kernels bench] BitPlane GEMV (1024x256, 12% fire): {:.1} us/iter ({:.2} G-syn/s)",
            gemv_rep.avg_us, gemv_rep.throughput
        );
    }

    #[test]
    fn bitplane_gemv_isn_cpu_matches_naive_dense_for_d_1_2_4_8() {
        let dims = [(1usize, 5usize), (31, 17), (37, 64), (256, 128), (1024, 256)];
        let levels = [1u32, 2, 4, 8];

        for &(d_in, d_out) in &dims {
            let weights_q: Vec<i8> = (0..(d_in * d_out))
                .map(|k| match (k * 31 + 13) % 5 {
                    0 | 1 => 0,
                    2 | 3 => 1,
                    _ => -1,
                })
                .collect();
            let gamma = 0.0625_f32;
            let (pos_masks, neg_masks, words_per_col) =
                pack_ternary_weights_cpu(&weights_q, d_in, d_out);

            for &d_max in &levels {
                let mut spikes = vec![0.0_f32; d_in];
                for (i, s) in spikes.iter_mut().enumerate() {
                    // Keep word 1 and word 3 completely silent to exercise zero-word skipping
                    let word = i / 32;
                    if word == 1 || word == 3 {
                        *s = 0.0_f32;
                    } else if (i * 17 + 5) % 6 == 0 {
                        let lvl = ((i * 7 + 1) as u32 % d_max) + 1;
                        *s = lvl as f32;
                    }
                }

                let bit_planes = pack_isn_spikes_cpu(&spikes, d_max);
                let packed_out = bitplane_gemv_isn_cpu(
                    &bit_planes,
                    &pos_masks,
                    &neg_masks,
                    d_out,
                    words_per_col,
                    gamma,
                );
                let dense_out = dense_ternary_gemv_ref(&spikes, &weights_q, d_in, d_out, gamma);

                let err = max_abs_diff(&packed_out, &dense_out);
                assert!(
                    err < 1e-5_f32,
                    "ISN CPU BitPlane GEMV mismatch (D={d_max}, {d_in}x{d_out}): max_err={err}"
                );
            }
        }
    }

    #[cfg(any(feature = "cuda", feature = "vulkan", feature = "metal"))]
    #[test]
    fn gpu_bitplane_gemv_isn_shared_and_global_match_cpu_and_dense() {
        let client =
            default_gpu_client().expect("GPU client must be available when GPU feature enabled");
        let dims = [(37usize, 64usize), (256, 128), (1024, 256), (4096, 512)];
        let levels = [2u32, 4, 8];

        for &(d_in, d_out) in &dims {
            let weights_q: Vec<i8> = (0..(d_in * d_out))
                .map(|k| match (k * 29 + 7) % 5 {
                    0 | 1 => 0,
                    2 => 1,
                    _ => -1,
                })
                .collect();
            let gamma = 0.0875_f32;
            let (pos_masks, neg_masks, words_per_col) =
                pack_ternary_weights_cpu(&weights_q, d_in, d_out);

            let gpu_layer = GpuPackedBitLinear::from_packed_parts(
                client.clone(),
                d_in,
                d_out,
                words_per_col,
                gamma,
                &pos_masks,
                &neg_masks,
            );
            let p_h = client.create_from_slice(u32::as_bytes(&pos_masks));
            let n_h = client.create_from_slice(u32::as_bytes(&neg_masks));

            for &d_max in &levels {
                let mut spikes = vec![0.0_f32; d_in];
                for (i, s) in spikes.iter_mut().enumerate() {
                    if (i / 32) % 3 != 1 && (i * 19 + 3) % 7 == 0 {
                        let lvl = ((i * 5 + 1) as u32 % d_max) + 1;
                        *s = lvl as f32;
                    }
                }

                let bit_planes = pack_isn_spikes_cpu(&spikes, d_max);
                let dense_ref = dense_ternary_gemv_ref(&spikes, &weights_q, d_in, d_out, gamma);
                let cpu_out = bitplane_gemv_isn_cpu(
                    &bit_planes,
                    &pos_masks,
                    &neg_masks,
                    d_out,
                    words_per_col,
                    gamma,
                );
                let gpu_out = bitplane_gemv_isn_gpu(
                    &client,
                    &bit_planes,
                    &pos_masks,
                    &neg_masks,
                    d_out,
                    words_per_col,
                    gamma,
                );
                let layer_isn_out = gpu_layer.forward_isn(&bit_planes);
                let layer_gpu_isn_out = gpu_layer.forward_gpu_isn(&bit_planes);
                let layer_spikes_out = gpu_layer.forward_spikes(&spikes, d_max);

                // Also verify explicit global-memory ISN fallback kernel directly
                let flat: Vec<u32> = bit_planes.iter().flat_map(|p| p.iter().copied()).collect();
                let bp_h = client.create_from_slice(u32::as_bytes(&flat));
                let g_out_h = launch_bitplane_gemv_isn_global(
                    &client,
                    bp_h,
                    p_h.clone(),
                    n_h.clone(),
                    d_out,
                    words_per_col,
                    bit_planes.len(),
                    gamma,
                );
                let g_out_bytes = client.read_one(g_out_h).expect("read global ISN gemv");
                let gpu_global_out = f32::from_bytes(&g_out_bytes)[..d_out].to_vec();

                assert!(
                    max_abs_diff(&gpu_out, &dense_ref) < 1e-5_f32,
                    "GPU ISN BitPlane GEMV mismatch vs dense (D={d_max}, {d_in}x{d_out})"
                );
                assert!(
                    max_abs_diff(&gpu_out, &cpu_out) < 1e-5_f32,
                    "GPU ISN BitPlane GEMV mismatch vs CPU (D={d_max}, {d_in}x{d_out})"
                );
                assert!(
                    max_abs_diff(&layer_isn_out, &cpu_out) < 1e-5_f32,
                    "GpuPackedBitLinear::forward_isn mismatch (D={d_max}, {d_in}x{d_out})"
                );
                assert!(
                    max_abs_diff(&layer_gpu_isn_out, &cpu_out) < 1e-5_f32,
                    "GpuPackedBitLinear::forward_gpu_isn mismatch (D={d_max}, {d_in}x{d_out})"
                );
                assert!(
                    max_abs_diff(&layer_spikes_out, &cpu_out) < 1e-5_f32,
                    "GpuPackedBitLinear::forward_spikes mismatch (D={d_max}, {d_in}x{d_out})"
                );
                assert!(
                    max_abs_diff(&gpu_global_out, &cpu_out) < 1e-5_f32,
                    "GPU global ISN fallback mismatch (D={d_max}, {d_in}x{d_out})"
                );
            }
        }
    }

    #[cfg(any(feature = "cuda", feature = "vulkan", feature = "metal"))]
    #[test]
    fn gpu_bitplane_gemv_isn_auto_fallback_exceeding_max_shared_words() {
        let client =
            default_gpu_client().expect("GPU client must be available when GPU feature enabled");
        // D=4 => 3 bit-planes. words_per_col=700 => 3 * 700 = 2100 > MAX_SHARED_WORDS (2048).
        let d_in = 700 * 32;
        let d_out = 32usize;
        let d_max = 4u32;

        let mut spikes = vec![0.0_f32; d_in];
        for i in (0..d_in).step_by(37) {
            spikes[i] = ((i % (d_max as usize)) + 1) as f32;
        }
        let bit_planes = pack_isn_spikes_cpu(&spikes, d_max);
        assert!(bit_planes.len() * d_in.div_ceil(32) > MAX_SHARED_WORDS);

        let (pos_masks, neg_masks, words_per_col, _w_zero) =
            generate_packed_ternary_weights_fast(d_in, d_out, 0xCAFE_1234_5678_9ABC);
        let gamma = 0.025_f32;

        let cpu_out = bitplane_gemv_isn_cpu(
            &bit_planes,
            &pos_masks,
            &neg_masks,
            d_out,
            words_per_col,
            gamma,
        );
        let gpu_out = bitplane_gemv_isn_gpu(
            &client,
            &bit_planes,
            &pos_masks,
            &neg_masks,
            d_out,
            words_per_col,
            gamma,
        );
        let err = max_abs_diff(&cpu_out, &gpu_out);
        assert!(
            err < 1e-5_f32,
            "GPU auto-fallback ISN BitPlane GEMV (> MAX_SHARED_WORDS) mismatch: err={err}"
        );
    }

    #[test]
    fn benchmark_scale_gemv_suite_runs_and_reports_valid_metrics() {
        let results = benchmark_scale_gemv_suite(5);
        assert_eq!(results.len(), 7, "scale suite must cover 7 representative shapes");
        let expected_backend = active_backend_name();

        for r in &results {
            assert_eq!(r.backend, expected_backend);
            assert!(
                (0.80_f32..=0.96_f32).contains(&r.sparsity_spike),
                "unexpected spike sparsity for {}: {}",
                r.label,
                r.sparsity_spike
            );
            assert!(
                (0.28_f32..=0.38_f32).contains(&r.weight_zero_ratio),
                "unexpected weight zero ratio for {}: {}",
                r.label,
                r.weight_zero_ratio
            );
            assert_eq!(
                r.packed_bytes * 16,
                r.fp32_bytes,
                "multiple-of-32 shapes must achieve exact 16x (2-bit vs FP32) compression"
            );
            assert!(r.avg_latency_us > 0.0 && r.avg_latency_us.is_finite());
            assert!(r.effective_gops > 0.0 && r.effective_gops.is_finite());

            println!(
                "[scale-gemv {}] {:22} | packed={:6.2} MB (fp32={:6.2} MB) | r_spike={:.1}% w_zero={:.1}% | {:8.1} us | {:7.1} GOPS",
                r.backend,
                r.label,
                (r.packed_bytes as f64) / (1024.0 * 1024.0),
                (r.fp32_bytes as f64) / (1024.0 * 1024.0),
                (1.0_f32 - r.sparsity_spike) * 100.0_f32,
                r.weight_zero_ratio * 100.0_f32,
                r.avg_latency_us,
                r.effective_gops,
            );
        }
    }

    #[test]
    fn large_shape_lif_and_time_decay_c2048_t256_parity_and_stability() {
        let batch = 2usize;
        let seq_len = 256usize;
        let channels = 2048usize;

        let input = deterministic_inputs(batch, seq_len, channels);
        let grad_out = deterministic_grad_weights(batch, seq_len, channels);
        let decay: Vec<f32> = (0..channels)
            .map(|c| {
                let frac = (c as f32) / ((channels - 1) as f32);
                (-(-0.37_f32 - 5.13_f32 * frac).exp()).exp()
            })
            .collect();

        // 1. Verify CPU fused LIF (binary + ISN D=4) and TimeDecay at C=2048, T=256 are finite
        let cfg_bin = LifConfig::new(0.65_f32, 0.9_f32, 8.0_f32);
        let cfg_isn = LifConfig::new(0.65_f32, 0.6_f32, 6.0_f32).with_max_spike_level(4);

        let lif_cpu_bin = lif_forward_cpu(&input, None, batch, seq_len, channels, &cfg_bin);
        let lif_bwd_bin = lif_backward_cpu(
            &grad_out,
            &lif_cpu_bin.v_pre,
            None,
            batch,
            seq_len,
            channels,
            &cfg_bin,
        );
        assert!(lif_cpu_bin.spikes.iter().all(|v| v.is_finite()));
        assert!(lif_bwd_bin.grad_input.iter().all(|v| v.is_finite()));

        let lif_cpu_isn = lif_forward_cpu(&input, None, batch, seq_len, channels, &cfg_isn);
        let lif_bwd_isn = lif_backward_cpu(
            &grad_out,
            &lif_cpu_isn.v_pre,
            None,
            batch,
            seq_len,
            channels,
            &cfg_isn,
        );
        assert!(lif_cpu_isn.spikes.iter().all(|v| v.is_finite()));
        assert!(lif_bwd_isn.grad_input.iter().all(|v| v.is_finite()));

        let td_cpu_h = time_decay_scan_forward_cpu(&input, &decay, batch, seq_len, channels);
        let td_cpu_bwd =
            time_decay_scan_backward_cpu(&grad_out, &td_cpu_h, &decay, batch, seq_len, channels);
        assert!(td_cpu_h.iter().all(|v| v.is_finite()));
        assert!(td_cpu_bwd.grad_u.iter().all(|v| v.is_finite()));
        assert!(td_cpu_bwd.grad_decay.iter().all(|v| v.is_finite()));

        // 2. On GPU backends, verify large-shape C=2048, T=256 (B=2 parity + B=8 launch stress)
        #[cfg(any(feature = "cuda", feature = "vulkan", feature = "metal"))]
        {
            let client = default_gpu_client()
                .expect("GPU client must be available when GPU feature enabled");

            for (cfg, cpu_fwd, cpu_bwd, label) in [
                (&cfg_bin, &lif_cpu_bin, &lif_bwd_bin, "LIF-bin"),
                (&cfg_isn, &lif_cpu_isn, &lif_bwd_isn, "LIF-ISN4"),
            ] {
                let gpu_fwd = lif_forward_gpu(&client, &input, None, batch, seq_len, channels, cfg);
                let gpu_bwd = lif_backward_gpu(
                    &client,
                    &grad_out,
                    &gpu_fwd.v_pre,
                    None,
                    batch,
                    seq_len,
                    channels,
                    cfg,
                );
                assert!(
                    max_abs_diff(&cpu_fwd.spikes, &gpu_fwd.spikes) < 1e-5_f32,
                    "Large-shape {label} spikes mismatch (B={batch}, T={seq_len}, C={channels})"
                );
                assert!(
                    max_abs_diff(&cpu_bwd.grad_input, &gpu_bwd.grad_input) < 1e-5_f32,
                    "Large-shape {label} grad_input mismatch (B={batch}, T={seq_len}, C={channels})"
                );
            }

            let td_gpu_h =
                time_decay_scan_forward_gpu(&client, &input, &decay, batch, seq_len, channels);
            let td_gpu_bwd = time_decay_scan_backward_gpu(
                &client,
                &grad_out,
                &td_gpu_h,
                &decay,
                batch,
                seq_len,
                channels,
            );
            let td_h_rel = td_cpu_h
                .iter()
                .zip(td_gpu_h.iter())
                .map(|(a, b)| (a - b).abs() / a.abs().max(1.0_f32))
                .fold(0.0_f32, f32::max);
            let td_gu_rel = td_cpu_bwd
                .grad_u
                .iter()
                .zip(td_gpu_bwd.grad_u.iter())
                .map(|(a, b)| (a - b).abs() / a.abs().max(1.0_f32))
                .fold(0.0_f32, f32::max);
            let td_gd_rel = td_cpu_bwd
                .grad_decay
                .iter()
                .zip(td_gpu_bwd.grad_decay.iter())
                .map(|(a, b)| (a - b).abs() / a.abs().max(1.0_f32))
                .fold(0.0_f32, f32::max);
            // At T=256 with decay up to 0.996, grad_decay sums 255 signed products (g_h * h_{t-1})
            // with cancellation, so GPU FMA vs CPU non-FMA can differ by ~3e-4 relative to the
            // cancelled sum while remaining < 1e-5 relative to the L1 sum of magnitudes.
            let mut td_gd_l1_rel = 0.0_f32;
            for c in 0..channels {
                let mut l1 = 1.0_f32;
                for b in 0..batch {
                    for t in 1..seq_len {
                        let idx = (b * seq_len + t) * channels + c;
                        let prev = idx - channels;
                        l1 += (td_cpu_bwd.grad_u[idx] * td_cpu_h[prev]).abs();
                    }
                }
                let err = (td_cpu_bwd.grad_decay[c] - td_gpu_bwd.grad_decay[c]).abs() / l1;
                if err > td_gd_l1_rel {
                    td_gd_l1_rel = err;
                }
            }
            assert!(
                td_h_rel < 1e-5_f32,
                "Large-shape TimeDecay forward rel err={td_h_rel}"
            );
            assert!(
                td_gu_rel < 1e-5_f32,
                "Large-shape TimeDecay grad_u rel err={td_gu_rel}"
            );
            assert!(
                td_gd_rel < 1e-3_f32 && td_gd_l1_rel < 1e-5_f32,
                "Large-shape TimeDecay grad_decay mismatch: rel={td_gd_rel}, l1_rel={td_gd_l1_rel}"
            );

            // Also smoke-test B=8, T=256, C=2048 via Burn fused autodiff bridge on GPU
            let device = test_burn_device().autodiff();
            let x_large = Tensor::<3>::zeros([8, seq_len, channels], &device).require_grad();
            let d_large =
                Tensor::<1>::from_data(TensorData::new(decay, [channels]), &device).require_grad();
            let h_large = fused_time_decay_scan(x_large.clone(), d_large);
            let s_large = fused_lif_forward_seq(h_large, &cfg_isn);
            assert_eq!(s_large.dims(), [8, seq_len, channels]);
            let grads = s_large.sum().backward();
            let gx = x_large.grad(&grads).expect("large-shape grad must exist");
            assert_eq!(gx.dims(), [8, seq_len, channels]);
        }
    }

    /// Naive dequantized dense matmul reference matching `Int8BitLinear`:
    /// `out[j] = sum_i (x_q[i] * act_scale) * (weights_q[i, j] * gamma)`.
    fn dense_int8_ternary_gemv_ref(
        x: &[f32],
        weights_q: &[i8],
        d_in: usize,
        d_out: usize,
        gamma: f32,
    ) -> Vec<f32> {
        let (x_q, act_scale) = quantize_int8_absmax_cpu(x);
        let mut out = vec![0.0_f32; d_out];
        for j in 0..d_out {
            let mut sum = 0.0_f64;
            for i in 0..d_in {
                let x_deq = (x_q[i] as f64) * (act_scale as f64);
                let w_deq = (weights_q[i * d_out + j] as f64) * (gamma as f64);
                sum += x_deq * w_deq;
            }
            out[j] = sum as f32;
        }
        out
    }

    #[test]
    fn quantize_int8_absmax_cpu_matches_spec_and_edge_cases() {
        // Zero input clamps alpha to INT8_ACT_EPS = 1e-5
        let (zq, zscale) = quantize_int8_absmax_cpu(&[0.0_f32; 8]);
        assert_eq!(zq, vec![0i32; 8]);
        assert!((zscale - (INT8_ACT_EPS / INT8_ACT_QMAX)).abs() < 1e-12_f32);

        // Symmetric peak maps to +-127 and half-steps round ties to even
        let x = [0.0_f32, 2.54_f32, -2.54_f32, 1.27_f32, -0.02_f32];
        let (xq, scale) = quantize_int8_absmax_cpu(&x);
        assert!((scale - 0.02_f32).abs() < 1e-6_f32);
        assert_eq!(xq[0], 0);
        assert_eq!(xq[1], 127);
        assert_eq!(xq[2], -127);
        // 1.27 * 127 / 2.54 = 63.5 -> round_ties_even = 64
        assert_eq!(xq[3], 64);
        assert_eq!(xq[4], -1);
    }

    #[test]
    fn cpu_bitplane_int8_gemv_matches_dense_across_shapes() {
        let shapes = [
            (1usize, 1usize),
            (17, 19),
            (37, 64),
            (256, 128),
            (2048, 64),
            (4096, 32),
            (16384, 16),
        ];

        for &(d_in, d_out) in &shapes {
            let x: Vec<f32> = (0..d_in)
                .map(|i| ((i as f32) * 0.37 + 0.13).sin() * 2.1 - 0.25 * ((i as f32) * 0.11).cos())
                .collect();
            let weights_q: Vec<i8> = (0..(d_in * d_out))
                .map(|k| {
                    // Leave word 1 zeroed when d_in >= 64 to exercise zero-word skipping
                    let row = k / d_out;
                    if d_in >= 64 && (row / 32) == 1 {
                        0
                    } else {
                        match (k * 23 + 7) % 5 {
                            0 | 1 => 0,
                            2 => 1,
                            _ => -1,
                        }
                    }
                })
                .collect();
            let gamma = 0.0625_f32;
            let (pos_masks, neg_masks, words_per_col) =
                pack_ternary_weights_cpu(&weights_q, d_in, d_out);
            let (x_q, act_scale) = quantize_int8_absmax_cpu(&x);

            let cpu_out = bitplane_int8_gemv_cpu(
                &x_q,
                act_scale,
                &pos_masks,
                &neg_masks,
                d_in,
                d_out,
                words_per_col,
                gamma,
            );
            let dense_out = dense_int8_ternary_gemv_ref(&x, &weights_q, d_in, d_out, gamma);

            let err = max_abs_diff(&cpu_out, &dense_out);
            assert!(
                err < 1e-5_f32,
                "CPU BitPlane INT8 GEMV mismatch ({d_in}x{d_out}): max_err={err}"
            );
        }
    }

    #[cfg(any(feature = "cuda", feature = "vulkan", feature = "metal"))]
    #[test]
    fn gpu_bitplane_int8_gemv_shared_and_global_match_cpu_and_dense() {
        let client =
            default_gpu_client().expect("GPU client must be available when GPU feature enabled");
        // Includes non-multiples of 32, shared-memory paths (<= 2048),
        // and global-memory fallback paths (> 2048, including non-multiple 2051 and 16384).
        let shapes = [
            (1usize, 1usize),
            (17, 23),
            (37, 64),
            (256, 128),
            (2048, 64),
            (2051, 48),
            (4096, 64),
            (16384, 32),
        ];

        for &(d_in, d_out) in &shapes {
            let x: Vec<f32> = (0..d_in)
                .map(|i| ((i as f32) * 0.41 + 0.07).sin() * 1.85 + 0.35 * ((i as f32) * 0.19).cos())
                .collect();
            let weights_q: Vec<i8> = (0..(d_in * d_out))
                .map(|k| {
                    let row = k / d_out;
                    if d_in >= 64 && (row / 32) == 1 {
                        0
                    } else {
                        match (k * 31 + 11) % 5 {
                            0 | 1 => 0,
                            2 => 1,
                            _ => -1,
                        }
                    }
                })
                .collect();
            let gamma = 0.075_f32;
            let (pos_masks, neg_masks, words_per_col) =
                pack_ternary_weights_cpu(&weights_q, d_in, d_out);
            let (x_q, act_scale) = quantize_int8_absmax_cpu(&x);

            let dense_out = dense_int8_ternary_gemv_ref(&x, &weights_q, d_in, d_out, gamma);
            let cpu_out = bitplane_int8_gemv_cpu(
                &x_q,
                act_scale,
                &pos_masks,
                &neg_masks,
                d_in,
                d_out,
                words_per_col,
                gamma,
            );
            let gpu_out = bitplane_int8_gemv_gpu(
                &client,
                &x,
                &pos_masks,
                &neg_masks,
                d_in,
                d_out,
                words_per_col,
                gamma,
            );

            let gpu_layer = GpuPackedInt8BitLinear::from_packed_parts(
                client.clone(),
                d_in,
                d_out,
                words_per_col,
                gamma,
                &pos_masks,
                &neg_masks,
            );
            assert_eq!(gpu_layer.d_in(), d_in);
            assert_eq!(gpu_layer.d_out(), d_out);
            assert_eq!(gpu_layer.words_per_col(), words_per_col);
            assert_eq!(
                gpu_layer.packed_bytes(),
                (pos_masks.len() + neg_masks.len()) * std::mem::size_of::<u32>()
            );

            let layer_fwd_out = gpu_layer.forward(&x);
            let layer_quant_out = gpu_layer.forward_quantized(&x_q, act_scale);

            // Also explicitly test the global fallback kernel on every shape (including small non-multiples)
            let x_h = client.create_from_slice(i32::as_bytes(&x_q));
            let p_h = client.create_from_slice(u32::as_bytes(&pos_masks));
            let n_h = client.create_from_slice(u32::as_bytes(&neg_masks));
            let g_out_h = launch_bitplane_int8_gemv_global(
                &client,
                x_h,
                act_scale,
                p_h,
                n_h,
                d_in,
                d_out,
                words_per_col,
                gamma,
            );
            let g_bytes = client.read_one(g_out_h).expect("read global int8 gemv");
            let gpu_global_out = f32::from_bytes(&g_bytes)[..d_out].to_vec();

            assert!(
                max_abs_diff(&gpu_out, &dense_out) < 1e-5_f32,
                "GPU BitPlane INT8 GEMV vs dense mismatch ({d_in}x{d_out}): err={}",
                max_abs_diff(&gpu_out, &dense_out)
            );
            assert!(
                max_abs_diff(&gpu_out, &cpu_out) < 1e-5_f32,
                "GPU BitPlane INT8 GEMV vs CPU mismatch ({d_in}x{d_out}): err={}",
                max_abs_diff(&gpu_out, &cpu_out)
            );
            assert!(
                max_abs_diff(&layer_fwd_out, &cpu_out) < 1e-5_f32,
                "GpuPackedInt8BitLinear::forward mismatch ({d_in}x{d_out}): err={}",
                max_abs_diff(&layer_fwd_out, &cpu_out)
            );
            assert!(
                max_abs_diff(&layer_quant_out, &cpu_out) < 1e-5_f32,
                "GpuPackedInt8BitLinear::forward_quantized mismatch ({d_in}x{d_out}): err={}",
                max_abs_diff(&layer_quant_out, &cpu_out)
            );
            assert!(
                max_abs_diff(&gpu_global_out, &cpu_out) < 1e-5_f32,
                "GPU global BitPlane INT8 fallback mismatch ({d_in}x{d_out}): err={}",
                max_abs_diff(&gpu_global_out, &cpu_out)
            );
        }
    }

    #[test]
    fn benchmark_int8_gemv_suite_runs_and_reports_valid_metrics() {
        let results = benchmark_int8_gemv_suite(5);
        assert_eq!(
            results.len(),
            7,
            "int8 GEMV scale suite must cover 7 representative shapes"
        );
        let expected_backend = active_backend_name();

        for r in &results {
            assert_eq!(r.backend, expected_backend);
            assert!(
                (0.0_f32..=0.10_f32).contains(&r.sparsity_spike),
                "unexpected INT8 activation zero ratio for {}: {}",
                r.label,
                r.sparsity_spike
            );
            assert!(
                (0.28_f32..=0.38_f32).contains(&r.weight_zero_ratio),
                "unexpected weight zero ratio for {}: {}",
                r.label,
                r.weight_zero_ratio
            );
            assert_eq!(
                r.packed_bytes * 16,
                r.fp32_bytes,
                "multiple-of-32 shapes must achieve exact 16x (2-bit vs FP32) compression"
            );
            assert!(r.avg_latency_us > 0.0 && r.avg_latency_us.is_finite());
            assert!(r.effective_gops > 0.0 && r.effective_gops.is_finite());

            println!(
                "[int8-gemv {}] {:22} | packed={:6.2} MB (fp32={:6.2} MB) | active={:.1}% w_zero={:.1}% | {:8.1} us | {:7.1} GOPS",
                r.backend,
                r.label,
                (r.packed_bytes as f64) / (1024.0 * 1024.0),
                (r.fp32_bytes as f64) / (1024.0 * 1024.0),
                (1.0_f32 - r.sparsity_spike) * 100.0_f32,
                r.weight_zero_ratio * 100.0_f32,
                r.avg_latency_us,
                r.effective_gops,
            );
        }
    }

    fn tensor_to_f32_vec<const D: usize>(t: &Tensor<D>) -> Vec<f32> {
        let data = t.clone().into_data();
        if data.dtype() == burn::tensor::DType::F32 {
            data.try_to_vec::<f32>()
                .expect("F32 tensor data must convert to Vec<f32>")
        } else {
            data.convert::<f32>()
                .try_to_vec::<f32>()
                .expect("float tensor data must convert to Vec<f32>")
        }
    }

    #[test]
    fn fused_lif_bf16_and_f16_forward_and_autodiff_backward_match_fp32_reference() {
        use burn::tensor::{DType, FloatDType};

        let device = test_burn_device().autodiff();
        let batch = 2usize;
        let seq_len = 16usize;
        let channels = 12usize;

        let x_vec = deterministic_inputs(batch, seq_len, channels);
        let v_init_vec = deterministic_v_init(batch, channels);
        let gw_vec = deterministic_grad_weights(batch, seq_len, channels);

        let configs = [
            LifConfig {
                beta: 0.9_f32,
                v_th: 1.0_f32,
                surrogate_alpha: 2.0_f32,
                hard_reset: false,
                max_spike_level: 1,
                bipolar: false,
            },
            LifConfig {
                beta: 0.85_f32,
                v_th: 0.9_f32,
                surrogate_alpha: 2.0_f32,
                hard_reset: true,
                max_spike_level: 1,
                bipolar: false,
            },
            LifConfig {
                beta: 0.92_f32,
                v_th: 0.8_f32,
                surrogate_alpha: 1.5_f32,
                hard_reset: false,
                max_spike_level: 4,
                bipolar: false,
            },
            LifConfig {
                beta: 0.88_f32,
                v_th: 0.95_f32,
                surrogate_alpha: 2.0_f32,
                hard_reset: false,
                max_spike_level: 1,
                bipolar: true,
            },
            LifConfig {
                beta: 0.9_f32,
                v_th: 0.75_f32,
                surrogate_alpha: 1.5_f32,
                hard_reset: true,
                max_spike_level: 4,
                bipolar: true,
            },
        ];

        for (target_fdt, expected_dt, grad_tol) in [
            (FloatDType::BF16, DType::BF16, 0.08_f32),
            (FloatDType::F16, DType::F16, 0.02_f32),
        ] {
            for cfg in &configs {
                // FP32 reference forward + autodiff backward
                let x_ref = Tensor::<3>::from_data(
                    TensorData::new(x_vec.clone(), [batch, seq_len, channels]),
                    &device,
                )
                .require_grad();
                let vi_ref = Tensor::<2>::from_data(
                    TensorData::new(v_init_vec.clone(), [batch, channels]),
                    &device,
                )
                .require_grad();
                let gw_ref = Tensor::<3>::from_data(
                    TensorData::new(gw_vec.clone(), [batch, seq_len, channels]),
                    &device,
                );
                let s_ref =
                    fused_lif_forward_seq_with_init(x_ref.clone(), Some(vi_ref.clone()), cfg);
                let loss_ref = ((s_ref.clone() + x_ref.clone() * 0.25_f32) * gw_ref).sum();
                let grads_ref = loss_ref.backward();
                let gx_ref = tensor_to_f32_vec(&x_ref.grad(&grads_ref).unwrap());
                let gvi_ref = tensor_to_f32_vec(&vi_ref.grad(&grads_ref).unwrap());

                // Mixed-precision BF16/F16 forward + autodiff backward (with residual skip branch
                // `s + x * 0.25` AND mixed `v_init` kept in FP32 to test zero dtype-mismatch panic!)
                let x_mp = Tensor::<3>::from_data(
                    TensorData::new(x_vec.clone(), [batch, seq_len, channels]),
                    &device,
                )
                .cast(target_fdt)
                .detach()
                .require_grad();
                let vi_fp32 = Tensor::<2>::from_data(
                    TensorData::new(v_init_vec.clone(), [batch, channels]),
                    &device,
                )
                .require_grad();
                let gw_mp = Tensor::<3>::from_data(
                    TensorData::new(gw_vec.clone(), [batch, seq_len, channels]),
                    &device,
                )
                .cast(target_fdt);

                assert_eq!(x_mp.dtype(), expected_dt);
                assert_eq!(vi_fp32.dtype(), DType::F32);

                let s_mp =
                    fused_lif_forward_seq_with_init(x_mp.clone(), Some(vi_fp32.clone()), cfg);
                assert_eq!(s_mp.dtype(), expected_dt);

                // Also check raw state / v_pre helpers preserve dtype cleanly
                let (s_raw, v_pre_raw, v_fin_raw) =
                    fused_lif_forward_with_vpre(x_mp.clone().detach(), None, cfg);
                assert_eq!(s_raw.dtype(), expected_dt);
                assert_eq!(v_pre_raw.dtype(), expected_dt);
                assert_eq!(v_fin_raw.dtype(), expected_dt);

                // Exercise residual skip addition + backward gradient accumulation in `target_fdt`
                let loss_mp = ((s_mp.clone() + x_mp.clone() * 0.25_f32) * gw_mp)
                    .cast(FloatDType::F32)
                    .sum();
                let grads_mp = loss_mp.backward();

                let gx_mp_tensor = x_mp.grad(&grads_mp).expect("grad wrt BF16/F16 input");
                let gvi_fp32_tensor = vi_fp32.grad(&grads_mp).expect("grad wrt FP32 v_init");
                assert_eq!(gx_mp_tensor.dtype(), expected_dt);
                assert_eq!(gvi_fp32_tensor.dtype(), DType::F32);

                let gx_mp = tensor_to_f32_vec(&gx_mp_tensor);
                let gvi_mp = tensor_to_f32_vec(&gvi_fp32_tensor);
                let s_mp_f32 = tensor_to_f32_vec(&s_mp);
                assert!(s_mp_f32.iter().all(|v| v.is_finite()));
                assert!(gx_mp.iter().all(|v| v.is_finite()));
                assert!(gvi_mp.iter().all(|v| v.is_finite()));

                // Compute mean absolute error against FP32 reference (single threshold crossings
                // under BF16 input rounding can flip isolated spikes, so check mean error + finiteness)
                let gx_mae = gx_mp
                    .iter()
                    .zip(gx_ref.iter())
                    .map(|(a, b)| (a - b).abs())
                    .sum::<f32>()
                    / (gx_mp.len() as f32);
                let gvi_mae = gvi_mp
                    .iter()
                    .zip(gvi_ref.iter())
                    .map(|(a, b)| (a - b).abs())
                    .sum::<f32>()
                    / (gvi_mp.len() as f32);
                assert!(
                    gx_mae < grad_tol,
                    "LIF {expected_dt:?} grad_input MAE too large ({gx_mae} >= {grad_tol}) for cfg={cfg:?}"
                );
                assert!(
                    gvi_mae < grad_tol,
                    "LIF {expected_dt:?} grad_v_init MAE too large ({gvi_mae} >= {grad_tol}) for cfg={cfg:?}"
                );
            }
        }
    }

    #[test]
    fn fused_time_decay_scan_mixed_bf16_u_fp32_decay_preserves_long_range_0996_and_09985() {
        use burn::tensor::{DType, FloatDType, bf16};

        // Sanity check: prove why `decay` MUST stay FP32 rather than being rounded to BF16!
        assert_eq!(
            bf16::from_f32(0.9985_f32).to_f32(),
            1.0_f32,
            "BF16 rounds 0.9985 to 1.0 (which would explode long-range recurrence)"
        );
        assert_eq!(
            bf16::from_f32(0.994_f32).to_f32(),
            0.9921875_f32,
            "BF16 collapses 0.994 down to 0.9921875 (~50% half-life error)"
        );

        let device = test_burn_device().autodiff();
        let batch = 2usize;
        let seq_len = 256usize;
        let channels = 8usize;

        // Include exact long-range decays highlighted in the specification
        let decays = vec![
            0.50_f32,
            0.90_f32,
            0.95_f32,
            0.99_f32,
            0.994_f32,
            0.996_f32,
            0.9985_f32,
            0.999_f32,
        ];
        // Positive-biased bounded inputs so long-range exponential accumulation tests decay accuracy directly
        let u_vec: Vec<f32> = (0..(batch * seq_len * channels))
            .map(|i| {
                let x = i as f32;
                0.25_f32 + 0.15_f32 * (x * 0.17_f32).sin()
            })
            .collect();
        let gw_vec: Vec<f32> = (0..(batch * seq_len * channels))
            .map(|i| ((i as f32) * 0.23_f32).cos() * 0.05_f32 + 0.02_f32)
            .collect();

        // Exact FP32 reference
        let u_ref = Tensor::<3>::from_data(
            TensorData::new(u_vec.clone(), [batch, seq_len, channels]),
            &device,
        )
        .require_grad();
        let d_ref = Tensor::<1>::from_data(TensorData::new(decays.clone(), [channels]), &device)
            .require_grad();
        let gw_ref = Tensor::<3>::from_data(
            TensorData::new(gw_vec.clone(), [batch, seq_len, channels]),
            &device,
        );
        let h_ref = fused_time_decay_scan(u_ref.clone(), d_ref.clone());
        let loss_ref = ((h_ref.clone() + u_ref.clone() * 0.5_f32) * gw_ref).sum();
        let grads_ref = loss_ref.backward();
        let h_ref_vec = tensor_to_f32_vec(&h_ref);
        let gu_ref_vec = tensor_to_f32_vec(&u_ref.grad(&grads_ref).unwrap());
        let gd_ref_vec = tensor_to_f32_vec(&d_ref.grad(&grads_ref).unwrap());

        // 1. Golden mixed-precision path: u in BF16 (and F16), decay in FP32!
        for (target_fdt, expected_dt, max_rel_err) in [
            (FloatDType::BF16, DType::BF16, 0.015_f32),
            (FloatDType::F16, DType::F16, 0.005_f32),
        ] {
            let u_mp = Tensor::<3>::from_data(
                TensorData::new(u_vec.clone(), [batch, seq_len, channels]),
                &device,
            )
            .cast(target_fdt)
            .detach()
            .require_grad();
            let d_fp32 =
                Tensor::<1>::from_data(TensorData::new(decays.clone(), [channels]), &device)
                    .require_grad();
            let gw_mp = Tensor::<3>::from_data(
                TensorData::new(gw_vec.clone(), [batch, seq_len, channels]),
                &device,
            )
            .cast(target_fdt);

            let h_mp = fused_time_decay_scan(u_mp.clone(), d_fp32.clone());
            assert_eq!(h_mp.dtype(), expected_dt);

            // Include skip branch `h_mp + u_mp * 0.5` to verify zero dtype mismatch in Gradients::register
            let loss_mp = ((h_mp.clone() + u_mp.clone() * 0.5_f32) * gw_mp)
                .cast(FloatDType::F32)
                .sum();
            let grads_mp = loss_mp.backward();

            let gu_mp_t = u_mp.grad(&grads_mp).expect("grad_u must exist");
            let gd_fp32_t = d_fp32.grad(&grads_mp).expect("grad_decay must exist");
            assert_eq!(gu_mp_t.dtype(), expected_dt);
            assert_eq!(gd_fp32_t.dtype(), DType::F32);

            let h_mp_vec = tensor_to_f32_vec(&h_mp);
            let gu_mp_vec = tensor_to_f32_vec(&gu_mp_t);
            let gd_mp_vec = tensor_to_f32_vec(&gd_fp32_t);

            assert!(h_mp_vec.iter().all(|v| v.is_finite()));
            assert!(gu_mp_vec.iter().all(|v| v.is_finite()));
            assert!(gd_mp_vec.iter().all(|v| v.is_finite()));

            // Verify final step t=255 for 0.994, 0.996, 0.9985, 0.999 matches FP32 tightly
            for b in 0..batch {
                for (c, &decay_val) in decays.iter().enumerate() {
                    let last_idx = (b * seq_len + (seq_len - 1)) * channels + c;
                    let rel_h = (h_mp_vec[last_idx] - h_ref_vec[last_idx]).abs()
                        / h_ref_vec[last_idx].abs().max(1e-3_f32);
                    assert!(
                        rel_h < max_rel_err,
                        "mixed ({expected_dt:?}, F32) long-range h[b={b}, t=255, c={c}] (decay={decay_val}) rel err {rel_h} >= {max_rel_err} (got {}, ref {})",
                        h_mp_vec[last_idx],
                        h_ref_vec[last_idx]
                    );
                }
            }

            // Verify backward grad_u and grad_decay match FP32 closely
            let gu_rel = max_abs_diff(&gu_mp_vec, &gu_ref_vec)
                / gu_ref_vec.iter().map(|v| v.abs()).fold(1e-3_f32, f32::max);
            let gd_rel = max_abs_diff(&gd_mp_vec, &gd_ref_vec)
                / gd_ref_vec.iter().map(|v| v.abs()).fold(1e-3_f32, f32::max);
            assert!(
                gu_rel < max_rel_err * 2.0_f32,
                "mixed ({expected_dt:?}, F32) grad_u rel err too large: {gu_rel}"
            );
            assert!(
                gd_rel < max_rel_err * 2.0_f32,
                "mixed ({expected_dt:?}, F32) grad_decay rel err too large: {gd_rel}"
            );
        }

        // 2. Also verify uniform (u: BF16, decay: BF16) works cleanly without dtype panics
        let u_bf16 = Tensor::<3>::from_data(
            TensorData::new(u_vec, [batch, seq_len, channels]),
            &device,
        )
        .cast(FloatDType::BF16)
        .detach()
        .require_grad();
        let d_bf16 = Tensor::<1>::from_data(TensorData::new(decays, [channels]), &device)
            .cast(FloatDType::BF16)
            .detach()
            .require_grad();
        let h_bf16 = fused_time_decay_scan(u_bf16.clone(), d_bf16.clone());
        assert_eq!(h_bf16.dtype(), DType::BF16);
        let grads_bf16 = h_bf16.cast(FloatDType::F32).sum().backward();
        let gu_bf16 = u_bf16.grad(&grads_bf16).unwrap();
        let gd_bf16 = d_bf16.grad(&grads_bf16).unwrap();
        assert_eq!(gu_bf16.dtype(), DType::BF16);
        assert_eq!(gd_bf16.dtype(), DType::BF16);
        assert!(tensor_to_f32_vec(&gu_bf16).iter().all(|v| v.is_finite()));
        assert!(tensor_to_f32_vec(&gd_bf16).iter().all(|v| v.is_finite()));
    }

    #[test]
    fn fused_time_decay_scan_dynamic_mixed_bf16_u_fp32_decay_preserves_long_range() {
        use burn::tensor::{DType, FloatDType};

        let device = test_burn_device().autodiff();
        let batch = 2usize;
        let seq_len = 256usize;
        let channels = 8usize;
        let total = batch * seq_len * channels;

        let u_vec: Vec<f32> = (0..total)
            .map(|i| {
                let x = i as f32;
                0.2_f32 + 0.12_f32 * (x * 0.19_f32).cos()
            })
            .collect();
        // Dynamic decays centered around 0.996 and 0.9985 where BF16 decay would collapse
        let d_vec: Vec<f32> = (0..total)
            .map(|i| {
                let c = i % channels;
                let base = match c {
                    0 => 0.70_f32,
                    1 => 0.92_f32,
                    2 => 0.990_f32,
                    3 => 0.994_f32,
                    4 => 0.996_f32,
                    5 => 0.9975_f32,
                    6 => 0.9985_f32,
                    _ => 0.999_f32,
                };
                (base + 0.0004_f32 * ((i as f32) * 0.11_f32).sin()).clamp(0.05_f32, 0.9995_f32)
            })
            .collect();
        let gw_vec: Vec<f32> = (0..total)
            .map(|i| ((i as f32) * 0.31_f32).sin() * 0.04_f32 + 0.02_f32)
            .collect();

        // Exact FP32 reference
        let u_ref = Tensor::<3>::from_data(
            TensorData::new(u_vec.clone(), [batch, seq_len, channels]),
            &device,
        )
        .require_grad();
        let d_ref = Tensor::<3>::from_data(
            TensorData::new(d_vec.clone(), [batch, seq_len, channels]),
            &device,
        )
        .require_grad();
        let gw_ref = Tensor::<3>::from_data(
            TensorData::new(gw_vec.clone(), [batch, seq_len, channels]),
            &device,
        );
        let h_ref = fused_time_decay_scan_dynamic(u_ref.clone(), d_ref.clone());
        let loss_ref = ((h_ref.clone() + u_ref.clone() * 0.25_f32) * gw_ref).sum();
        let grads_ref = loss_ref.backward();
        let h_ref_vec = tensor_to_f32_vec(&h_ref);
        let gu_ref_vec = tensor_to_f32_vec(&u_ref.grad(&grads_ref).unwrap());
        let gd_ref_vec = tensor_to_f32_vec(&d_ref.grad(&grads_ref).unwrap());

        // Mixed (u: BF16 / F16, decay: F32)
        for (target_fdt, expected_dt, max_rel_err) in [
            (FloatDType::BF16, DType::BF16, 0.015_f32),
            (FloatDType::F16, DType::F16, 0.005_f32),
        ] {
            let u_mp = Tensor::<3>::from_data(
                TensorData::new(u_vec.clone(), [batch, seq_len, channels]),
                &device,
            )
            .cast(target_fdt)
            .detach()
            .require_grad();
            let d_fp32 = Tensor::<3>::from_data(
                TensorData::new(d_vec.clone(), [batch, seq_len, channels]),
                &device,
            )
            .require_grad();
            let gw_mp = Tensor::<3>::from_data(
                TensorData::new(gw_vec.clone(), [batch, seq_len, channels]),
                &device,
            )
            .cast(target_fdt);

            let h_mp = fused_time_decay_scan_dynamic(u_mp.clone(), d_fp32.clone());
            assert_eq!(h_mp.dtype(), expected_dt);

            let loss_mp = ((h_mp.clone() + u_mp.clone() * 0.25_f32) * gw_mp)
                .cast(FloatDType::F32)
                .sum();
            let grads_mp = loss_mp.backward();

            let gu_mp_t = u_mp.grad(&grads_mp).expect("dynamic grad_u must exist");
            let gd_fp32_t = d_fp32
                .grad(&grads_mp)
                .expect("dynamic grad_decay must exist");
            assert_eq!(gu_mp_t.dtype(), expected_dt);
            assert_eq!(gd_fp32_t.dtype(), DType::F32);

            let h_mp_vec = tensor_to_f32_vec(&h_mp);
            let gu_mp_vec = tensor_to_f32_vec(&gu_mp_t);
            let gd_mp_vec = tensor_to_f32_vec(&gd_fp32_t);

            assert!(h_mp_vec.iter().all(|v| v.is_finite()));
            assert!(gu_mp_vec.iter().all(|v| v.is_finite()));
            assert!(gd_mp_vec.iter().all(|v| v.is_finite()));

            for b in 0..batch {
                for c in 0..channels {
                    let last_idx = (b * seq_len + (seq_len - 1)) * channels + c;
                    let rel_h = (h_mp_vec[last_idx] - h_ref_vec[last_idx]).abs()
                        / h_ref_vec[last_idx].abs().max(1e-3_f32);
                    assert!(
                        rel_h < max_rel_err,
                        "dynamic mixed ({expected_dt:?}, F32) long-range h[b={b}, t=255, c={c}] rel err {rel_h} >= {max_rel_err}"
                    );
                }
            }

            let gu_rel = max_abs_diff(&gu_mp_vec, &gu_ref_vec)
                / gu_ref_vec.iter().map(|v| v.abs()).fold(1e-3_f32, f32::max);
            let gd_rel = max_abs_diff(&gd_mp_vec, &gd_ref_vec)
                / gd_ref_vec.iter().map(|v| v.abs()).fold(1e-3_f32, f32::max);
            assert!(
                gu_rel < max_rel_err * 2.0_f32,
                "dynamic mixed ({expected_dt:?}, F32) grad_u rel err too large: {gu_rel}"
            );
            assert!(
                gd_rel < max_rel_err * 2.0_f32,
                "dynamic mixed ({expected_dt:?}, F32) grad_decay rel err too large: {gd_rel}"
            );
        }

        // Uniform (u: BF16, decay: BF16) smoke check
        let u_bf16 = Tensor::<3>::from_data(
            TensorData::new(u_vec, [batch, seq_len, channels]),
            &device,
        )
        .cast(FloatDType::BF16)
        .detach()
        .require_grad();
        let d_bf16 = Tensor::<3>::from_data(
            TensorData::new(d_vec, [batch, seq_len, channels]),
            &device,
        )
        .cast(FloatDType::BF16)
        .detach()
        .require_grad();
        let h_bf16 = fused_time_decay_scan_dynamic(u_bf16.clone(), d_bf16.clone());
        assert_eq!(h_bf16.dtype(), DType::BF16);
        let grads_bf16 = h_bf16.cast(FloatDType::F32).sum().backward();
        let gu_bf16 = u_bf16.grad(&grads_bf16).unwrap();
        let gd_bf16 = d_bf16.grad(&grads_bf16).unwrap();
        assert_eq!(gu_bf16.dtype(), DType::BF16);
        assert_eq!(gd_bf16.dtype(), DType::BF16);
        assert!(tensor_to_f32_vec(&gu_bf16).iter().all(|v| v.is_finite()));
        assert!(tensor_to_f32_vec(&gd_bf16).iter().all(|v| v.is_finite()));
    }
}
