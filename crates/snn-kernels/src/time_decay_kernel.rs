//! Fused Exponential Decay Scan Kernels (CubeCL 0.11.4 + CPU reference
//! + Burn 0.22.1 zero-copy `#[backend_extension]` with custom `Autodiff` backward).
//!
//! Supports two modes:
//! 1. **Static per-channel decay** ([`fused_time_decay_scan`]):
//!    - **Forward** (`u: [B, T, C]`, `decay: [C]`):
//!      - `h[b, 0, c] = u[b, 0, c]`
//!      - `h[b, t, c] = decay[c] * h[b, t - 1, c] + u[b, t, c]` for `t = 1..T`
//!    - **Backward** (`grad_out: [B, T, C]`, saved `h: [B, T, C]`, `decay: [C]`):
//!      - Reverse scan per `(b, c)` in registers (`t = T - 1..=0`), writing `grad_u [B, T, C]`
//!        and per-batch `grad_decay_bc [B, C]` summed across dim 0 on-device to `[C]`.
//! 2. **Dynamic data-dependent decay** ([`fused_time_decay_scan_dynamic`], RWKV-6 / TerSpike v2):
//!    - **Forward** (`u: [B, T, C]`, `decay: [B, T, C]`):
//!      - `h[b, 0, c] = u[b, 0, c]`
//!      - `h[b, t, c] = decay[b, t, c] * h[b, t - 1, c] + u[b, t, c]` for `t = 1..T`
//!    - **Backward** (`grad_out: [B, T, C]`, saved `h: [B, T, C]`, `decay: [B, T, C]`):
//!      - Exact reverse scan per `(b, c)` in registers (`t = T - 1..=0`):
//!        - `g_h = grad_out[b, t, c] + (if t + 1 < T { decay[b, t + 1, c] * g_next } else { 0.0_f32 })`
//!        - `grad_u[b, t, c] = g_h`
//!        - `grad_decay[b, t, c] = if t > 0 { g_h * h[b, t - 1, c] } else { 0.0_f32 }`
//!      - Writes BOTH `grad_u [B, T, C]` and `grad_decay [B, T, C]` in a single fused kernel launch
//!        with no cross-batch reduction.

use burn::Tensor as BurnTensor;
use cubecl::prelude::*;
use cubecl::server::Handle;

use crate::lif_kernel::choose_lif_vector_size;

/// CPU output of fused time-decay scan backward pass.
#[derive(Clone, Debug)]
pub struct TimeDecayBackwardCpuOutput {
    /// Gradient with respect to input sequence `u [batch, seq_len, channels]`.
    pub grad_u: Vec<f32>,
    /// Gradient with respect to per-channel decay `decay [channels]`.
    pub grad_decay: Vec<f32>,
}

/// GPU buffer handles produced by [`launch_time_decay_backward`].
#[derive(Clone, Debug)]
pub struct TimeDecayBackwardGpuHandles {
    /// Gradient buffer with respect to `u [batch, seq_len, channels]` (`f32`).
    pub grad_u: Handle,
    /// Per-batch decay gradient buffer `[batch, channels]` (`f32`), to be summed across dim 0.
    pub grad_decay_bc: Handle,
}

/// CPU output of fused dynamic time-decay scan backward pass.
#[derive(Clone, Debug)]
pub struct TimeDecayDynamicBackwardCpuOutput {
    /// Gradient with respect to input sequence `u [batch, seq_len, channels]`.
    pub grad_u: Vec<f32>,
    /// Gradient with respect to dynamic per-step decay `decay [batch, seq_len, channels]`.
    pub grad_decay: Vec<f32>,
}

/// GPU buffer handles produced by [`launch_time_decay_dynamic_backward`].
#[derive(Clone, Debug)]
pub struct TimeDecayDynamicBackwardGpuHandles {
    /// Gradient buffer with respect to `u [batch, seq_len, channels]` (`f32`).
    pub grad_u: Handle,
    /// Gradient buffer with respect to `decay [batch, seq_len, channels]` (`f32`).
    pub grad_decay: Handle,
}

/// Pure-Rust CPU reference implementation of the per-channel exponential decay scan forward pass.
pub fn time_decay_scan_forward_cpu(
    u: &[f32],
    decay: &[f32],
    batch: usize,
    seq_len: usize,
    channels: usize,
) -> Vec<f32> {
    let total = batch * seq_len * channels;
    assert_eq!(
        u.len(),
        total,
        "u length {} does not match [B={batch}, T={seq_len}, C={channels}]",
        u.len()
    );
    assert_eq!(
        decay.len(),
        channels,
        "decay length {} does not match C={channels}",
        decay.len()
    );

    let mut out = vec![0.0_f32; total];
    if batch == 0 || seq_len == 0 || channels == 0 {
        return out;
    }

    for b in 0..batch {
        for (c, &d) in decay.iter().enumerate() {
            let base0 = (b * seq_len) * channels + c;
            let mut h = u[base0];
            out[base0] = h;
            for t in 1..seq_len {
                let idx = (b * seq_len + t) * channels + c;
                h = d * h + u[idx];
                out[idx] = h;
            }
        }
    }

    out
}

/// Pure-Rust CPU reference implementation of the reverse-time exponential decay scan backward pass.
pub fn time_decay_scan_backward_cpu(
    grad_out: &[f32],
    h: &[f32],
    decay: &[f32],
    batch: usize,
    seq_len: usize,
    channels: usize,
) -> TimeDecayBackwardCpuOutput {
    let total = batch * seq_len * channels;
    assert_eq!(grad_out.len(), total);
    assert_eq!(h.len(), total);
    assert_eq!(decay.len(), channels);

    let mut grad_u = vec![0.0_f32; total];
    let mut grad_decay = vec![0.0_f32; channels];
    if batch == 0 || seq_len == 0 || channels == 0 {
        return TimeDecayBackwardCpuOutput { grad_u, grad_decay };
    }

    for b in 0..batch {
        for (c, &d) in decay.iter().enumerate() {
            let mut g_next = 0.0_f32;
            let mut g_decay_acc = 0.0_f32;

            for rev_t in 0..seq_len {
                let t = seq_len - 1 - rev_t;
                let idx = (b * seq_len + t) * channels + c;
                let g_h = grad_out[idx] + d * g_next;
                grad_u[idx] = g_h;
                if t > 0 {
                    let prev_idx = idx - channels;
                    g_decay_acc += g_h * h[prev_idx];
                }
                g_next = g_h;
            }

            grad_decay[c] += g_decay_acc;
        }
    }

    TimeDecayBackwardCpuOutput { grad_u, grad_decay }
}

/// Vectorized CubeCL 0.11.4 Fused Per-Channel Exponential Decay Scan Forward Kernel
/// with FP32 register accumulation.
///
/// Each GPU thread handles one `(batch, c_vec)` vector lane (`N in {4, 2, 1}`) across the entire
/// sequence `t = 0..seq_len` in FP32 registers (1 kernel launch total), reading/writing activations
/// `u`/`out` in `IO` (`f32`, `bf16`, `f16`) and reading `decay` in `D` (`f32`, `bf16`, `f16`) so
/// mixed `(u: bf16, decay: f32)` runs with zero decay quantization collapse (`0.996`/`0.9985`).
#[cube(launch)]
pub fn fused_time_decay_forward_kernel<IO: Float, D: Float, N: Size>(
    u: &[Vector<IO, N>],
    decay: &[Vector<D, N>],
    out: &mut [Vector<IO, N>],
    seq_len: u32,
    vec_channels: u32,
    total_lanes: u32,
) {
    let lane_idx = ABSOLUTE_POS;
    if lane_idx >= total_lanes as usize {
        terminate!();
    }

    let seq = seq_len as usize;
    if seq == 0 {
        terminate!();
    }

    let vc = vec_channels as usize;
    let b = lane_idx / vc;
    let c_vec = lane_idx % vc;

    let d = Vector::<f32, N>::cast_from(decay[c_vec]);
    let base0 = (b * seq) * vc + c_vec;
    let mut h = Vector::<f32, N>::cast_from(u[base0]);
    out[base0] = Vector::<IO, N>::cast_from(h);

    for t in 1..seq {
        let idx = (b * seq + t) * vc + c_vec;
        h = d * h + Vector::<f32, N>::cast_from(u[idx]);
        out[idx] = Vector::<IO, N>::cast_from(h);
    }
}

/// Vectorized CubeCL 0.11.4 Fused Per-Channel Exponential Decay Scan Backward Kernel
/// with FP32 register accumulation.
///
/// Runs the reverse-time scan `t = seq_len - 1..=0` in FP32 registers per `(batch, c_vec)` lane,
/// writing `grad_u [B, T, C]` in `IO` and per-batch `grad_decay_bc [B, C]` in `f32` (summed across
/// batch dim 0 in FP32 on-device afterwards before matching `decay`'s dtype).
#[cube(launch)]
pub fn fused_time_decay_backward_kernel<IO: Float, D: Float, N: Size>(
    grad_out: &[Vector<IO, N>],
    h: &[Vector<IO, N>],
    decay: &[Vector<D, N>],
    grad_u: &mut [Vector<IO, N>],
    grad_decay_bc: &mut [Vector<f32, N>],
    seq_len: u32,
    vec_channels: u32,
    total_lanes: u32,
) {
    let lane_idx = ABSOLUTE_POS;
    if lane_idx >= total_lanes as usize {
        terminate!();
    }

    let vc = vec_channels as usize;
    let b = lane_idx / vc;
    let c_vec = lane_idx % vc;
    let seq = seq_len as usize;

    let zero_vec = Vector::<f32, N>::new(f32::new(0.0_f32));
    if seq == 0 {
        grad_decay_bc[lane_idx] = zero_vec;
        terminate!();
    }

    let d = Vector::<f32, N>::cast_from(decay[c_vec]);
    let mut g_next = zero_vec;
    let mut g_decay_acc = zero_vec;

    for rev_t in 0..seq {
        let t = seq - 1 - rev_t;
        let idx = (b * seq + t) * vc + c_vec;
        let g_h = Vector::<f32, N>::cast_from(grad_out[idx]) + d * g_next;
        grad_u[idx] = Vector::<IO, N>::cast_from(g_h);
        if t > 0 {
            let prev_idx = idx - vc;
            g_decay_acc += g_h * Vector::<f32, N>::cast_from(h[prev_idx]);
        }
        g_next = g_h;
    }

    grad_decay_bc[lane_idx] = g_decay_acc;
}

/// Launches the fused CubeCL time-decay scan forward kernel for arbitrary activation element `IO`
/// (`f32`, `bf16`, `f16`) and decay element `D` (`f32`, `bf16`, `f16`) with FP32 recurrence registers.
pub fn launch_time_decay_forward_typed<IO: Float + CubeElement, D: Float + CubeElement>(
    client: &Client,
    u: Handle,
    decay: Handle,
    batch: usize,
    seq_len: usize,
    channels: usize,
) -> Handle {
    let total_elems = batch * seq_len * channels;
    let out = client.empty(total_elems.max(1) * size_of::<IO>());

    if batch == 0 || seq_len == 0 || channels == 0 {
        return out;
    }

    let vector_size = choose_lif_vector_size(channels);
    let vec_channels = channels / vector_size;
    let total_lanes = batch * vec_channels;
    let total_vec_elems = total_elems / vector_size;

    let cube_dim = CubeDim::new_1d(256.min(total_lanes.max(1) as u32));
    let cube_count = crate::bitplane_gemv::cube_count_for_threads(total_lanes, cube_dim.x);

    fused_time_decay_forward_kernel::launch::<IO, D>(
        client,
        cube_count,
        cube_dim,
        vector_size,
        unsafe { BufferArg::from_raw_parts(u, total_vec_elems) },
        unsafe { BufferArg::from_raw_parts(decay, vec_channels) },
        unsafe { BufferArg::from_raw_parts(out.clone(), total_vec_elems) },
        seq_len as u32,
        vec_channels as u32,
        total_lanes as u32,
    );

    out
}

/// Launches the fused CubeCL time-decay scan forward kernel directly on GPU buffer handles (`f32`).
pub fn launch_time_decay_forward(
    client: &Client,
    u: Handle,
    decay: Handle,
    batch: usize,
    seq_len: usize,
    channels: usize,
) -> Handle {
    launch_time_decay_forward_typed::<f32, f32>(client, u, decay, batch, seq_len, channels)
}

/// Launches the fused CubeCL time-decay scan backward kernel for arbitrary activation element `IO`
/// (`f32`, `bf16`, `f16`) and decay element `D` (`f32`, `bf16`, `f16`) with FP32 recurrence registers.
///
/// Returns `{ grad_u [B, T, C] (IO), grad_decay_bc [B, C] (f32) }`.
pub fn launch_time_decay_backward_typed<IO: Float + CubeElement, D: Float + CubeElement>(
    client: &Client,
    grad_out: Handle,
    h: Handle,
    decay: Handle,
    batch: usize,
    seq_len: usize,
    channels: usize,
) -> TimeDecayBackwardGpuHandles {
    let total_elems = batch * seq_len * channels;
    let bc_elems = batch * channels;
    let grad_u = client.empty(total_elems.max(1) * size_of::<IO>());
    let grad_decay_bc = client.empty(bc_elems.max(1) * size_of::<f32>());

    if batch == 0 || channels == 0 {
        return TimeDecayBackwardGpuHandles {
            grad_u,
            grad_decay_bc,
        };
    }

    let vector_size = choose_lif_vector_size(channels);
    let vec_channels = channels / vector_size;
    let total_lanes = batch * vec_channels;
    let total_vec_elems = (total_elems / vector_size).max(1);

    let cube_dim = CubeDim::new_1d(256.min(total_lanes.max(1) as u32));
    let cube_count = crate::bitplane_gemv::cube_count_for_threads(total_lanes, cube_dim.x);

    fused_time_decay_backward_kernel::launch::<IO, D>(
        client,
        cube_count,
        cube_dim,
        vector_size,
        unsafe { BufferArg::from_raw_parts(grad_out, total_vec_elems) },
        unsafe { BufferArg::from_raw_parts(h, total_vec_elems) },
        unsafe { BufferArg::from_raw_parts(decay, vec_channels) },
        unsafe { BufferArg::from_raw_parts(grad_u.clone(), total_vec_elems) },
        unsafe { BufferArg::from_raw_parts(grad_decay_bc.clone(), total_lanes) },
        seq_len as u32,
        vec_channels as u32,
        total_lanes as u32,
    );

    TimeDecayBackwardGpuHandles {
        grad_u,
        grad_decay_bc,
    }
}

/// Launches the fused CubeCL time-decay scan backward kernel directly on GPU buffer handles (`f32`).
///
/// Returns `{ grad_u [B, T, C], grad_decay_bc [B, C] }`.
pub fn launch_time_decay_backward(
    client: &Client,
    grad_out: Handle,
    h: Handle,
    decay: Handle,
    batch: usize,
    seq_len: usize,
    channels: usize,
) -> TimeDecayBackwardGpuHandles {
    launch_time_decay_backward_typed::<f32, f32>(
        client, grad_out, h, decay, batch, seq_len, channels,
    )
}

/// Host convenience wrapper that uploads slices, runs [`launch_time_decay_forward`], and reads
/// back `h [B, T, C]`.
pub fn time_decay_scan_forward_gpu(
    client: &Client,
    u: &[f32],
    decay: &[f32],
    batch: usize,
    seq_len: usize,
    channels: usize,
) -> Vec<f32> {
    let total = batch * seq_len * channels;
    assert_eq!(u.len(), total);
    assert_eq!(decay.len(), channels);
    if total == 0 {
        return Vec::new();
    }

    let u_h = client.create_from_slice(f32::as_bytes(u));
    let d_h = client.create_from_slice(f32::as_bytes(decay));
    let out_h = launch_time_decay_forward(client, u_h, d_h, batch, seq_len, channels);
    let bytes = client
        .read_one(out_h)
        .expect("failed to read time_decay_scan forward output from GPU");
    f32::from_bytes(&bytes)[..total].to_vec()
}

/// Host convenience wrapper that uploads slices, runs [`launch_time_decay_backward`], reduces
/// `grad_decay_bc` across `batch`, and returns `{ grad_u, grad_decay }`.
pub fn time_decay_scan_backward_gpu(
    client: &Client,
    grad_out: &[f32],
    h: &[f32],
    decay: &[f32],
    batch: usize,
    seq_len: usize,
    channels: usize,
) -> TimeDecayBackwardCpuOutput {
    let total = batch * seq_len * channels;
    assert_eq!(grad_out.len(), total);
    assert_eq!(h.len(), total);
    assert_eq!(decay.len(), channels);
    if total == 0 {
        return TimeDecayBackwardCpuOutput {
            grad_u: Vec::new(),
            grad_decay: vec![0.0_f32; channels],
        };
    }

    let go_h = client.create_from_slice(f32::as_bytes(grad_out));
    let h_h = client.create_from_slice(f32::as_bytes(h));
    let d_h = client.create_from_slice(f32::as_bytes(decay));
    let handles = launch_time_decay_backward(client, go_h, h_h, d_h, batch, seq_len, channels);

    let gu_bytes = client
        .read_one(handles.grad_u)
        .expect("failed to read time_decay_scan grad_u from GPU");
    let gd_bc_bytes = client
        .read_one(handles.grad_decay_bc)
        .expect("failed to read time_decay_scan grad_decay_bc from GPU");

    let grad_u = f32::from_bytes(&gu_bytes)[..total].to_vec();
    let grad_decay_bc = &f32::from_bytes(&gd_bc_bytes)[..(batch * channels)];
    let mut grad_decay = vec![0.0_f32; channels];
    for b in 0..batch {
        for c in 0..channels {
            grad_decay[c] += grad_decay_bc[b * channels + c];
        }
    }

    TimeDecayBackwardCpuOutput { grad_u, grad_decay }
}

// ============================================================================
// Dynamic Data-Dependent Decay Scan (RWKV-6 / TerSpike v2): decay [B, T, C]
// ============================================================================

/// Pure-Rust CPU reference implementation of the data-dependent dynamic time-decay scan forward pass.
///
/// Computes:
/// - `h[b, 0, c] = u[b, 0, c]`
/// - `h[b, t, c] = decay[b, t, c] * h[b, t - 1, c] + u[b, t, c]` for `t = 1..T`
pub fn time_decay_scan_dynamic_forward_cpu(
    u: &[f32],
    decay: &[f32],
    batch: usize,
    seq_len: usize,
    channels: usize,
) -> Vec<f32> {
    let total = batch * seq_len * channels;
    assert_eq!(
        u.len(),
        total,
        "u length {} does not match [B={batch}, T={seq_len}, C={channels}]",
        u.len()
    );
    assert_eq!(
        decay.len(),
        total,
        "dynamic decay length {} does not match [B={batch}, T={seq_len}, C={channels}]",
        decay.len()
    );

    let mut out = vec![0.0_f32; total];
    if batch == 0 || seq_len == 0 || channels == 0 {
        return out;
    }

    for b in 0..batch {
        for c in 0..channels {
            let base0 = (b * seq_len) * channels + c;
            let mut h = u[base0];
            out[base0] = h;
            for t in 1..seq_len {
                let idx = (b * seq_len + t) * channels + c;
                h = decay[idx] * h + u[idx];
                out[idx] = h;
            }
        }
    }

    out
}

/// Pure-Rust CPU reference implementation of the reverse-time dynamic time-decay scan backward pass.
///
/// Produces both `grad_u [B, T, C]` and `grad_decay [B, T, C]`:
/// - `g_h = grad_out[b, t, c] + (if t + 1 < T { decay[b, t + 1, c] * g_next } else { 0.0_f32 })`
/// - `grad_u[b, t, c] = g_h`
/// - `grad_decay[b, t, c] = if t > 0 { g_h * h[b, t - 1, c] } else { 0.0_f32 }`
pub fn time_decay_scan_dynamic_backward_cpu(
    grad_out: &[f32],
    h: &[f32],
    decay: &[f32],
    batch: usize,
    seq_len: usize,
    channels: usize,
) -> TimeDecayDynamicBackwardCpuOutput {
    let total = batch * seq_len * channels;
    assert_eq!(grad_out.len(), total);
    assert_eq!(h.len(), total);
    assert_eq!(decay.len(), total);

    let mut grad_u = vec![0.0_f32; total];
    let mut grad_decay = vec![0.0_f32; total];
    if batch == 0 || seq_len == 0 || channels == 0 {
        return TimeDecayDynamicBackwardCpuOutput { grad_u, grad_decay };
    }

    for b in 0..batch {
        for c in 0..channels {
            let mut g_next_weighted = 0.0_f32;
            for rev_t in 0..seq_len {
                let t = seq_len - 1 - rev_t;
                let idx = (b * seq_len + t) * channels + c;
                let g_h = grad_out[idx] + g_next_weighted;
                grad_u[idx] = g_h;
                if t > 0 {
                    let prev_idx = idx - channels;
                    grad_decay[idx] = g_h * h[prev_idx];
                    g_next_weighted = decay[idx] * g_h;
                } else {
                    grad_decay[idx] = 0.0_f32;
                }
            }
        }
    }

    TimeDecayDynamicBackwardCpuOutput { grad_u, grad_decay }
}

/// Vectorized CubeCL 0.11.4 Fused Data-Dependent Dynamic Time-Decay Scan Forward Kernel
/// with FP32 register accumulation.
///
/// Each GPU thread handles one `(batch, c_vec)` vector lane (`N in {4, 2, 1}`) across the entire
/// sequence `t = 0..seq_len` in FP32 registers (1 kernel launch total), reading/writing `u`/`out`
/// in `IO` (`f32`, `bf16`, `f16`) and reading `decay` in `D` (`f32`, `bf16`, `f16`).
#[cube(launch)]
pub fn fused_time_decay_dynamic_forward_kernel<IO: Float, D: Float, N: Size>(
    u: &[Vector<IO, N>],
    decay: &[Vector<D, N>],
    out: &mut [Vector<IO, N>],
    seq_len: u32,
    vec_channels: u32,
    total_lanes: u32,
) {
    let lane_idx = ABSOLUTE_POS;
    if lane_idx >= total_lanes as usize {
        terminate!();
    }

    let seq = seq_len as usize;
    if seq == 0 {
        terminate!();
    }

    let vc = vec_channels as usize;
    let b = lane_idx / vc;
    let c_vec = lane_idx % vc;

    let base0 = (b * seq) * vc + c_vec;
    let mut h = Vector::<f32, N>::cast_from(u[base0]);
    out[base0] = Vector::<IO, N>::cast_from(h);

    for t in 1..seq {
        let idx = (b * seq + t) * vc + c_vec;
        let d_t = Vector::<f32, N>::cast_from(decay[idx]);
        h = d_t * h + Vector::<f32, N>::cast_from(u[idx]);
        out[idx] = Vector::<IO, N>::cast_from(h);
    }
}

/// Vectorized CubeCL 0.11.4 Fused Data-Dependent Dynamic Time-Decay Scan Backward Kernel
/// with FP32 register accumulation.
///
/// Runs the exact reverse-time scan `t = seq_len - 1..=0` in FP32 registers per `(batch, c_vec)`
/// lane, producing both `grad_u [B, T, C]` (`IO`) and `grad_decay [B, T, C]` (`D`) in a single
/// fused kernel launch with no cross-batch reduction required.
#[cube(launch)]
pub fn fused_time_decay_dynamic_backward_kernel<IO: Float, D: Float, N: Size>(
    grad_out: &[Vector<IO, N>],
    h: &[Vector<IO, N>],
    decay: &[Vector<D, N>],
    grad_u: &mut [Vector<IO, N>],
    grad_decay: &mut [Vector<D, N>],
    seq_len: u32,
    vec_channels: u32,
    total_lanes: u32,
) {
    let lane_idx = ABSOLUTE_POS;
    if lane_idx >= total_lanes as usize {
        terminate!();
    }

    let seq = seq_len as usize;
    if seq == 0 {
        terminate!();
    }

    let vc = vec_channels as usize;
    let b = lane_idx / vc;
    let c_vec = lane_idx % vc;

    let zero_vec = Vector::<f32, N>::new(f32::new(0.0_f32));
    let mut g_next_weighted = zero_vec;

    for rev_t in 0..seq {
        let t = seq - 1 - rev_t;
        let idx = (b * seq + t) * vc + c_vec;
        let g_h = Vector::<f32, N>::cast_from(grad_out[idx]) + g_next_weighted;
        grad_u[idx] = Vector::<IO, N>::cast_from(g_h);
        if t > 0 {
            let prev_idx = idx - vc;
            let h_prev = Vector::<f32, N>::cast_from(h[prev_idx]);
            let d_t = Vector::<f32, N>::cast_from(decay[idx]);
            grad_decay[idx] = Vector::<D, N>::cast_from(g_h * h_prev);
            g_next_weighted = d_t * g_h;
        } else {
            grad_decay[idx] = Vector::<D, N>::cast_from(zero_vec);
        }
    }
}

/// Launches the fused CubeCL dynamic time-decay scan forward kernel for arbitrary activation
/// element `IO` (`f32`, `bf16`, `f16`) and decay element `D` (`f32`, `bf16`, `f16`) with FP32
/// recurrence registers.
pub fn launch_time_decay_dynamic_forward_typed<IO: Float + CubeElement, D: Float + CubeElement>(
    client: &Client,
    u: Handle,
    decay: Handle,
    batch: usize,
    seq_len: usize,
    channels: usize,
) -> Handle {
    let total_elems = batch * seq_len * channels;
    let out = client.empty(total_elems.max(1) * size_of::<IO>());

    if batch == 0 || seq_len == 0 || channels == 0 {
        return out;
    }

    let vector_size = choose_lif_vector_size(channels);
    let vec_channels = channels / vector_size;
    let total_lanes = batch * vec_channels;
    let total_vec_elems = total_elems / vector_size;

    let cube_dim = CubeDim::new_1d(256.min(total_lanes.max(1) as u32));
    let cube_count = crate::bitplane_gemv::cube_count_for_threads(total_lanes, cube_dim.x);

    fused_time_decay_dynamic_forward_kernel::launch::<IO, D>(
        client,
        cube_count,
        cube_dim,
        vector_size,
        unsafe { BufferArg::from_raw_parts(u, total_vec_elems) },
        unsafe { BufferArg::from_raw_parts(decay, total_vec_elems) },
        unsafe { BufferArg::from_raw_parts(out.clone(), total_vec_elems) },
        seq_len as u32,
        vec_channels as u32,
        total_lanes as u32,
    );

    out
}

/// Launches the fused CubeCL dynamic time-decay scan forward kernel directly on GPU buffer
/// handles (`f32`).
pub fn launch_time_decay_dynamic_forward(
    client: &Client,
    u: Handle,
    decay: Handle,
    batch: usize,
    seq_len: usize,
    channels: usize,
) -> Handle {
    launch_time_decay_dynamic_forward_typed::<f32, f32>(client, u, decay, batch, seq_len, channels)
}

/// Launches the fused CubeCL dynamic time-decay scan backward kernel for arbitrary activation
/// element `IO` (`f32`, `bf16`, `f16`) and decay element `D` (`f32`, `bf16`, `f16`) with FP32
/// recurrence registers.
///
/// Returns `{ grad_u [B, T, C] (IO), grad_decay [B, T, C] (D) }` in a single kernel launch.
pub fn launch_time_decay_dynamic_backward_typed<IO: Float + CubeElement, D: Float + CubeElement>(
    client: &Client,
    grad_out: Handle,
    h: Handle,
    decay: Handle,
    batch: usize,
    seq_len: usize,
    channels: usize,
) -> TimeDecayDynamicBackwardGpuHandles {
    let total_elems = batch * seq_len * channels;
    let grad_u = client.empty(total_elems.max(1) * size_of::<IO>());
    let grad_decay = client.empty(total_elems.max(1) * size_of::<D>());

    if batch == 0 || seq_len == 0 || channels == 0 {
        return TimeDecayDynamicBackwardGpuHandles { grad_u, grad_decay };
    }

    let vector_size = choose_lif_vector_size(channels);
    let vec_channels = channels / vector_size;
    let total_lanes = batch * vec_channels;
    let total_vec_elems = total_elems / vector_size;

    let cube_dim = CubeDim::new_1d(256.min(total_lanes.max(1) as u32));
    let cube_count = crate::bitplane_gemv::cube_count_for_threads(total_lanes, cube_dim.x);

    fused_time_decay_dynamic_backward_kernel::launch::<IO, D>(
        client,
        cube_count,
        cube_dim,
        vector_size,
        unsafe { BufferArg::from_raw_parts(grad_out, total_vec_elems) },
        unsafe { BufferArg::from_raw_parts(h, total_vec_elems) },
        unsafe { BufferArg::from_raw_parts(decay, total_vec_elems) },
        unsafe { BufferArg::from_raw_parts(grad_u.clone(), total_vec_elems) },
        unsafe { BufferArg::from_raw_parts(grad_decay.clone(), total_vec_elems) },
        seq_len as u32,
        vec_channels as u32,
        total_lanes as u32,
    );

    TimeDecayDynamicBackwardGpuHandles { grad_u, grad_decay }
}

/// Launches the fused CubeCL dynamic time-decay scan backward kernel directly on GPU buffer
/// handles (`f32`).
///
/// Returns `{ grad_u [B, T, C], grad_decay [B, T, C] }` in a single kernel launch.
pub fn launch_time_decay_dynamic_backward(
    client: &Client,
    grad_out: Handle,
    h: Handle,
    decay: Handle,
    batch: usize,
    seq_len: usize,
    channels: usize,
) -> TimeDecayDynamicBackwardGpuHandles {
    launch_time_decay_dynamic_backward_typed::<f32, f32>(
        client, grad_out, h, decay, batch, seq_len, channels,
    )
}

/// Host convenience wrapper that uploads slices, runs [`launch_time_decay_dynamic_forward`],
/// and reads back `h [B, T, C]`.
pub fn time_decay_scan_dynamic_forward_gpu(
    client: &Client,
    u: &[f32],
    decay: &[f32],
    batch: usize,
    seq_len: usize,
    channels: usize,
) -> Vec<f32> {
    let total = batch * seq_len * channels;
    assert_eq!(u.len(), total);
    assert_eq!(decay.len(), total);
    if total == 0 {
        return Vec::new();
    }

    let u_h = client.create_from_slice(f32::as_bytes(u));
    let d_h = client.create_from_slice(f32::as_bytes(decay));
    let out_h = launch_time_decay_dynamic_forward(client, u_h, d_h, batch, seq_len, channels);
    let bytes = client
        .read_one(out_h)
        .expect("failed to read time_decay_scan_dynamic forward output from GPU");
    f32::from_bytes(&bytes)[..total].to_vec()
}

/// Host convenience wrapper that uploads slices, runs [`launch_time_decay_dynamic_backward`],
/// and reads back `{ grad_u [B, T, C], grad_decay [B, T, C] }`.
pub fn time_decay_scan_dynamic_backward_gpu(
    client: &Client,
    grad_out: &[f32],
    h: &[f32],
    decay: &[f32],
    batch: usize,
    seq_len: usize,
    channels: usize,
) -> TimeDecayDynamicBackwardCpuOutput {
    let total = batch * seq_len * channels;
    assert_eq!(grad_out.len(), total);
    assert_eq!(h.len(), total);
    assert_eq!(decay.len(), total);
    if total == 0 {
        return TimeDecayDynamicBackwardCpuOutput {
            grad_u: Vec::new(),
            grad_decay: Vec::new(),
        };
    }

    let go_h = client.create_from_slice(f32::as_bytes(grad_out));
    let h_h = client.create_from_slice(f32::as_bytes(h));
    let d_h = client.create_from_slice(f32::as_bytes(decay));
    let handles =
        launch_time_decay_dynamic_backward(client, go_h, h_h, d_h, batch, seq_len, channels);

    let gu_bytes = client
        .read_one(handles.grad_u)
        .expect("failed to read time_decay_scan_dynamic grad_u from GPU");
    let gd_bytes = client
        .read_one(handles.grad_decay)
        .expect("failed to read time_decay_scan_dynamic grad_decay from GPU");

    TimeDecayDynamicBackwardCpuOutput {
        grad_u: f32::from_bytes(&gu_bytes)[..total].to_vec(),
        grad_decay: f32::from_bytes(&gd_bytes)[..total].to_vec(),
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
        AutodiffBackend, Backend, Dispatch, FloatDType, TensorMetadata, backend_extension,
        ops::FloatTensorOps, tensor::FloatTensor,
    };
    use burn::tensor::{DType, Shape, bf16, f16};
    #[cfg(feature = "cpu")]
    use burn::tensor::TensorData;

    #[cfg(any(feature = "cuda", feature = "vulkan", feature = "metal"))]
    use burn::backend::Cube;
    #[cfg(feature = "cpu")]
    use burn::backend::Flex;

    #[backend_extension(
        Flex: cfg(feature = "cpu"),
        Cube: cfg(any(feature = "cuda", feature = "vulkan", feature = "metal")),
        Autodiff
    )]
    pub(crate) trait FusedTimeDecayBackend: Backend {
        fn time_decay_scan_forward_raw(
            u: FloatTensor<Self>,
            decay: FloatTensor<Self>,
        ) -> FloatTensor<Self>;

        fn time_decay_scan_backward_raw(
            grad_out: FloatTensor<Self>,
            h: FloatTensor<Self>,
            decay: FloatTensor<Self>,
        ) -> (FloatTensor<Self>, FloatTensor<Self>);

        fn time_decay_scan_autodiff(
            u: FloatTensor<Self>,
            decay: FloatTensor<Self>,
        ) -> FloatTensor<Self>;

        fn time_decay_scan_dynamic_forward_raw(
            u: FloatTensor<Self>,
            decay: FloatTensor<Self>,
        ) -> FloatTensor<Self>;

        fn time_decay_scan_dynamic_backward_raw(
            grad_out: FloatTensor<Self>,
            h: FloatTensor<Self>,
            decay: FloatTensor<Self>,
        ) -> (FloatTensor<Self>, FloatTensor<Self>);

        fn time_decay_scan_dynamic_autodiff(
            u: FloatTensor<Self>,
            decay: FloatTensor<Self>,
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
    impl FusedTimeDecayBackend for Flex {
        fn time_decay_scan_forward_raw(
            u: FloatTensor<Self>,
            decay: FloatTensor<Self>,
        ) -> FloatTensor<Self> {
            let [batch, seq_len, channels] = u.shape().dims();
            let [decay_c] = decay.shape().dims();
            assert_eq!(
                decay_c, channels,
                "decay channels ({decay_c}) must match u channels ({channels})"
            );
            let device = u.device();
            let u_dtype: FloatDType = u.dtype().into();

            let u_vec = flex_to_f32_vec(u);
            let d_vec = flex_to_f32_vec(decay);

            let out = time_decay_scan_forward_cpu(&u_vec, &d_vec, batch, seq_len, channels);
            flex_from_f32_with_dtype(out, [batch, seq_len, channels], &device, u_dtype)
        }

        fn time_decay_scan_backward_raw(
            grad_out: FloatTensor<Self>,
            h: FloatTensor<Self>,
            decay: FloatTensor<Self>,
        ) -> (FloatTensor<Self>, FloatTensor<Self>) {
            let [batch, seq_len, channels] = h.shape().dims();
            let device = h.device();
            let u_dtype: FloatDType = h.dtype().into();
            let decay_dtype: FloatDType = decay.dtype().into();

            let go_vec = flex_to_f32_vec(grad_out);
            let h_vec = flex_to_f32_vec(h);
            let d_vec = flex_to_f32_vec(decay);

            let out =
                time_decay_scan_backward_cpu(&go_vec, &h_vec, &d_vec, batch, seq_len, channels);
            (
                flex_from_f32_with_dtype(out.grad_u, [batch, seq_len, channels], &device, u_dtype),
                flex_from_f32_with_dtype(out.grad_decay, [channels], &device, decay_dtype),
            )
        }

        fn time_decay_scan_autodiff(
            u: FloatTensor<Self>,
            decay: FloatTensor<Self>,
        ) -> FloatTensor<Self> {
            Self::time_decay_scan_forward_raw(u, decay)
        }

        fn time_decay_scan_dynamic_forward_raw(
            u: FloatTensor<Self>,
            decay: FloatTensor<Self>,
        ) -> FloatTensor<Self> {
            let [batch, seq_len, channels] = u.shape().dims();
            let [d_batch, d_seq, d_channels] = decay.shape().dims();
            assert_eq!(
                [d_batch, d_seq, d_channels],
                [batch, seq_len, channels],
                "dynamic decay shape [{d_batch}, {d_seq}, {d_channels}] must match u shape [{batch}, {seq_len}, {channels}]"
            );
            let device = u.device();
            let u_dtype: FloatDType = u.dtype().into();

            let u_vec = flex_to_f32_vec(u);
            let d_vec = flex_to_f32_vec(decay);

            let out =
                time_decay_scan_dynamic_forward_cpu(&u_vec, &d_vec, batch, seq_len, channels);
            flex_from_f32_with_dtype(out, [batch, seq_len, channels], &device, u_dtype)
        }

        fn time_decay_scan_dynamic_backward_raw(
            grad_out: FloatTensor<Self>,
            h: FloatTensor<Self>,
            decay: FloatTensor<Self>,
        ) -> (FloatTensor<Self>, FloatTensor<Self>) {
            let [batch, seq_len, channels] = h.shape().dims();
            let device = h.device();
            let u_dtype: FloatDType = h.dtype().into();
            let decay_dtype: FloatDType = decay.dtype().into();

            let go_vec = flex_to_f32_vec(grad_out);
            let h_vec = flex_to_f32_vec(h);
            let d_vec = flex_to_f32_vec(decay);

            let out = time_decay_scan_dynamic_backward_cpu(
                &go_vec, &h_vec, &d_vec, batch, seq_len, channels,
            );
            (
                flex_from_f32_with_dtype(out.grad_u, [batch, seq_len, channels], &device, u_dtype),
                flex_from_f32_with_dtype(
                    out.grad_decay,
                    [batch, seq_len, channels],
                    &device,
                    decay_dtype,
                ),
            )
        }

        fn time_decay_scan_dynamic_autodiff(
            u: FloatTensor<Self>,
            decay: FloatTensor<Self>,
        ) -> FloatTensor<Self> {
            Self::time_decay_scan_dynamic_forward_raw(u, decay)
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

    /// Resolves the `(io_dtype, decay_dtype)` kernel pair for CubeCL dispatch.
    /// Supports native `(F32, F32)`, `(BF16, F32)`, `(BF16, BF16)`, `(F16, F32)`, `(F16, F16)`;
    /// rare cross-half pairs (e.g. `(F32, BF16)` or `(BF16, F16)`) promote `decay` losslessly to
    /// `F32` inside the kernel and cast `grad_decay` back on backward.
    #[cfg(any(feature = "cuda", feature = "vulkan", feature = "metal"))]
    #[inline]
    fn resolve_decay_kernel_dtype(io_dtype: FloatDType, decay_dtype: FloatDType) -> FloatDType {
        match (io_dtype, decay_dtype) {
            (FloatDType::BF16, FloatDType::BF16) => FloatDType::BF16,
            (FloatDType::F16, FloatDType::F16) => FloatDType::F16,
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
    impl FusedTimeDecayBackend for Cube {
        fn time_decay_scan_forward_raw(
            u: FloatTensor<Self>,
            decay: FloatTensor<Self>,
        ) -> FloatTensor<Self> {
            let io_dtype = resolve_cube_io_dtype(u.dtype);
            let decay_dtype = resolve_cube_io_dtype(decay.dtype);
            let eff_decay_dtype = resolve_decay_kernel_dtype(io_dtype, decay_dtype);

            let u = ensure_contiguous_cube(u, io_dtype);
            let decay = ensure_contiguous_cube(decay, eff_decay_dtype);
            let [batch, seq_len, channels] = u.shape().dims();
            let [decay_c] = decay.shape().dims();
            assert_eq!(
                decay_c, channels,
                "decay channels ({decay_c}) must match u channels ({channels})"
            );

            let client = u.client.clone();
            let device = u.device.clone();

            if batch == 0 || seq_len == 0 || channels == 0 {
                return Cube::float_empty(
                    Shape::new([batch, seq_len, channels]),
                    &device,
                    io_dtype,
                );
            }

            let out_h = match (io_dtype, eff_decay_dtype) {
                (FloatDType::BF16, FloatDType::BF16) => {
                    launch_time_decay_forward_typed::<bf16, bf16>(
                        &client, u.handle, decay.handle, batch, seq_len, channels,
                    )
                }
                (FloatDType::BF16, _) => launch_time_decay_forward_typed::<bf16, f32>(
                    &client, u.handle, decay.handle, batch, seq_len, channels,
                ),
                (FloatDType::F16, FloatDType::F16) => launch_time_decay_forward_typed::<f16, f16>(
                    &client, u.handle, decay.handle, batch, seq_len, channels,
                ),
                (FloatDType::F16, _) => launch_time_decay_forward_typed::<f16, f32>(
                    &client, u.handle, decay.handle, batch, seq_len, channels,
                ),
                _ => launch_time_decay_forward_typed::<f32, f32>(
                    &client, u.handle, decay.handle, batch, seq_len, channels,
                ),
            };
            cube_tensor_from_handle(
                client,
                device,
                Shape::new([batch, seq_len, channels]),
                out_h,
                io_dtype,
            )
        }

        fn time_decay_scan_backward_raw(
            grad_out: FloatTensor<Self>,
            h: FloatTensor<Self>,
            decay: FloatTensor<Self>,
        ) -> (FloatTensor<Self>, FloatTensor<Self>) {
            let io_dtype = resolve_cube_io_dtype(h.dtype);
            let decay_dtype = resolve_cube_io_dtype(decay.dtype);
            let eff_decay_dtype = resolve_decay_kernel_dtype(io_dtype, decay_dtype);

            let grad_out = ensure_contiguous_cube(grad_out, io_dtype);
            let h = ensure_contiguous_cube(h, io_dtype);
            let decay = ensure_contiguous_cube(decay, eff_decay_dtype);
            let [batch, seq_len, channels] = h.shape().dims();

            let client = h.client.clone();
            let device = h.device.clone();

            if batch == 0 || seq_len == 0 || channels == 0 {
                return (
                    Cube::float_empty(Shape::new([batch, seq_len, channels]), &device, io_dtype),
                    Cube::float_zeros(Shape::new([channels]), &device, decay_dtype),
                );
            }

            let handles = match (io_dtype, eff_decay_dtype) {
                (FloatDType::BF16, FloatDType::BF16) => {
                    launch_time_decay_backward_typed::<bf16, bf16>(
                        &client,
                        grad_out.handle,
                        h.handle,
                        decay.handle,
                        batch,
                        seq_len,
                        channels,
                    )
                }
                (FloatDType::BF16, _) => launch_time_decay_backward_typed::<bf16, f32>(
                    &client,
                    grad_out.handle,
                    h.handle,
                    decay.handle,
                    batch,
                    seq_len,
                    channels,
                ),
                (FloatDType::F16, FloatDType::F16) => launch_time_decay_backward_typed::<f16, f16>(
                    &client,
                    grad_out.handle,
                    h.handle,
                    decay.handle,
                    batch,
                    seq_len,
                    channels,
                ),
                (FloatDType::F16, _) => launch_time_decay_backward_typed::<f16, f32>(
                    &client,
                    grad_out.handle,
                    h.handle,
                    decay.handle,
                    batch,
                    seq_len,
                    channels,
                ),
                _ => launch_time_decay_backward_typed::<f32, f32>(
                    &client,
                    grad_out.handle,
                    h.handle,
                    decay.handle,
                    batch,
                    seq_len,
                    channels,
                ),
            };
            let grad_u = cube_tensor_from_handle(
                client.clone(),
                device.clone(),
                Shape::new([batch, seq_len, channels]),
                handles.grad_u,
                io_dtype,
            );
            // `grad_decay_bc` is always FP32 so cross-batch reduction stays full-precision.
            let grad_decay_bc = cube_tensor_from_handle(
                client,
                device,
                Shape::new([batch, channels]),
                handles.grad_decay_bc,
                FloatDType::F32,
            );
            // Reduce across batch dim 0 entirely on-device (zero host sync).
            let grad_decay_1c = Cube::float_sum_dim(grad_decay_bc, 0);
            let grad_decay_f32 = Cube::float_reshape(grad_decay_1c, Shape::new([channels]));
            let grad_decay = if decay_dtype == FloatDType::F32 {
                grad_decay_f32
            } else {
                Cube::float_cast(grad_decay_f32, decay_dtype)
            };

            (grad_u, grad_decay)
        }

        fn time_decay_scan_autodiff(
            u: FloatTensor<Self>,
            decay: FloatTensor<Self>,
        ) -> FloatTensor<Self> {
            Self::time_decay_scan_forward_raw(u, decay)
        }

        fn time_decay_scan_dynamic_forward_raw(
            u: FloatTensor<Self>,
            decay: FloatTensor<Self>,
        ) -> FloatTensor<Self> {
            let io_dtype = resolve_cube_io_dtype(u.dtype);
            let decay_dtype = resolve_cube_io_dtype(decay.dtype);
            let eff_decay_dtype = resolve_decay_kernel_dtype(io_dtype, decay_dtype);

            let u = ensure_contiguous_cube(u, io_dtype);
            let decay = ensure_contiguous_cube(decay, eff_decay_dtype);
            let [batch, seq_len, channels] = u.shape().dims();
            let [d_batch, d_seq, d_channels] = decay.shape().dims();
            assert_eq!(
                [d_batch, d_seq, d_channels],
                [batch, seq_len, channels],
                "dynamic decay shape [{d_batch}, {d_seq}, {d_channels}] must match u shape [{batch}, {seq_len}, {channels}]"
            );

            let client = u.client.clone();
            let device = u.device.clone();

            if batch == 0 || seq_len == 0 || channels == 0 {
                return Cube::float_empty(
                    Shape::new([batch, seq_len, channels]),
                    &device,
                    io_dtype,
                );
            }

            let out_h = match (io_dtype, eff_decay_dtype) {
                (FloatDType::BF16, FloatDType::BF16) => {
                    launch_time_decay_dynamic_forward_typed::<bf16, bf16>(
                        &client, u.handle, decay.handle, batch, seq_len, channels,
                    )
                }
                (FloatDType::BF16, _) => launch_time_decay_dynamic_forward_typed::<bf16, f32>(
                    &client, u.handle, decay.handle, batch, seq_len, channels,
                ),
                (FloatDType::F16, FloatDType::F16) => {
                    launch_time_decay_dynamic_forward_typed::<f16, f16>(
                        &client, u.handle, decay.handle, batch, seq_len, channels,
                    )
                }
                (FloatDType::F16, _) => launch_time_decay_dynamic_forward_typed::<f16, f32>(
                    &client, u.handle, decay.handle, batch, seq_len, channels,
                ),
                _ => launch_time_decay_dynamic_forward_typed::<f32, f32>(
                    &client, u.handle, decay.handle, batch, seq_len, channels,
                ),
            };
            cube_tensor_from_handle(
                client,
                device,
                Shape::new([batch, seq_len, channels]),
                out_h,
                io_dtype,
            )
        }

        fn time_decay_scan_dynamic_backward_raw(
            grad_out: FloatTensor<Self>,
            h: FloatTensor<Self>,
            decay: FloatTensor<Self>,
        ) -> (FloatTensor<Self>, FloatTensor<Self>) {
            let io_dtype = resolve_cube_io_dtype(h.dtype);
            let decay_dtype = resolve_cube_io_dtype(decay.dtype);
            let eff_decay_dtype = resolve_decay_kernel_dtype(io_dtype, decay_dtype);

            let grad_out = ensure_contiguous_cube(grad_out, io_dtype);
            let h = ensure_contiguous_cube(h, io_dtype);
            let decay = ensure_contiguous_cube(decay, eff_decay_dtype);
            let [batch, seq_len, channels] = h.shape().dims();

            let client = h.client.clone();
            let device = h.device.clone();

            if batch == 0 || seq_len == 0 || channels == 0 {
                return (
                    Cube::float_empty(Shape::new([batch, seq_len, channels]), &device, io_dtype),
                    Cube::float_empty(
                        Shape::new([batch, seq_len, channels]),
                        &device,
                        decay_dtype,
                    ),
                );
            }

            let handles = match (io_dtype, eff_decay_dtype) {
                (FloatDType::BF16, FloatDType::BF16) => {
                    launch_time_decay_dynamic_backward_typed::<bf16, bf16>(
                        &client,
                        grad_out.handle,
                        h.handle,
                        decay.handle,
                        batch,
                        seq_len,
                        channels,
                    )
                }
                (FloatDType::BF16, _) => launch_time_decay_dynamic_backward_typed::<bf16, f32>(
                    &client,
                    grad_out.handle,
                    h.handle,
                    decay.handle,
                    batch,
                    seq_len,
                    channels,
                ),
                (FloatDType::F16, FloatDType::F16) => {
                    launch_time_decay_dynamic_backward_typed::<f16, f16>(
                        &client,
                        grad_out.handle,
                        h.handle,
                        decay.handle,
                        batch,
                        seq_len,
                        channels,
                    )
                }
                (FloatDType::F16, _) => launch_time_decay_dynamic_backward_typed::<f16, f32>(
                    &client,
                    grad_out.handle,
                    h.handle,
                    decay.handle,
                    batch,
                    seq_len,
                    channels,
                ),
                _ => launch_time_decay_dynamic_backward_typed::<f32, f32>(
                    &client,
                    grad_out.handle,
                    h.handle,
                    decay.handle,
                    batch,
                    seq_len,
                    channels,
                ),
            };
            let shape = Shape::new([batch, seq_len, channels]);
            let grad_u = cube_tensor_from_handle(
                client.clone(),
                device.clone(),
                shape.clone(),
                handles.grad_u,
                io_dtype,
            );
            let grad_decay_raw =
                cube_tensor_from_handle(client, device, shape, handles.grad_decay, eff_decay_dtype);
            let grad_decay = if eff_decay_dtype == decay_dtype {
                grad_decay_raw
            } else {
                Cube::float_cast(grad_decay_raw, decay_dtype)
            };
            (grad_u, grad_decay)
        }

        fn time_decay_scan_dynamic_autodiff(
            u: FloatTensor<Self>,
            decay: FloatTensor<Self>,
        ) -> FloatTensor<Self> {
            Self::time_decay_scan_dynamic_forward_raw(u, decay)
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
    struct FusedTimeDecayDynamicBackward;

    impl<B: Backend + FusedTimeDecayBackend> Backward<B, 2> for FusedTimeDecayDynamicBackward {
        type State = (FloatTensor<B>, FloatTensor<B>, FloatDType, FloatDType);

        fn backward(
            self,
            ops: Ops<Self::State, 2>,
            grads: &mut Gradients,
            _checkpointer: &mut Checkpointer,
        ) {
            let [node_u, node_decay] = ops.parents;
            let grad_out = grads.consume::<B>(&ops.node);
            let (h, decay, u_dtype, decay_dtype) = ops.state;

            let (grad_u, grad_decay) =
                B::time_decay_scan_dynamic_backward_raw(grad_out, h, decay);
            if let Some(node) = node_u {
                grads.register::<B>(node.id, match_grad_dtype::<B>(grad_u, u_dtype));
            }
            if let Some(node) = node_decay {
                grads.register::<B>(node.id, match_grad_dtype::<B>(grad_decay, decay_dtype));
            }
        }
    }

    #[derive(Debug)]
    struct FusedTimeDecayBackward;

    impl<B: Backend + FusedTimeDecayBackend> Backward<B, 2> for FusedTimeDecayBackward {
        type State = (FloatTensor<B>, FloatTensor<B>, FloatDType, FloatDType);

        fn backward(
            self,
            ops: Ops<Self::State, 2>,
            grads: &mut Gradients,
            _checkpointer: &mut Checkpointer,
        ) {
            let [node_u, node_decay] = ops.parents;
            let grad_out = grads.consume::<B>(&ops.node);
            let (h, decay, u_dtype, decay_dtype) = ops.state;

            let (grad_u, grad_decay) = B::time_decay_scan_backward_raw(grad_out, h, decay);
            if let Some(node) = node_u {
                grads.register::<B>(node.id, match_grad_dtype::<B>(grad_u, u_dtype));
            }
            if let Some(node) = node_decay {
                grads.register::<B>(node.id, match_grad_dtype::<B>(grad_decay, decay_dtype));
            }
        }
    }

    impl<B: Backend + FusedTimeDecayBackend, C: CheckpointStrategy> FusedTimeDecayBackend
        for Autodiff<B, C>
    {
        fn time_decay_scan_forward_raw(
            u: FloatTensor<Self>,
            decay: FloatTensor<Self>,
        ) -> FloatTensor<Self> {
            Self::from_inner(B::time_decay_scan_forward_raw(
                u.into_primitive(),
                decay.into_primitive(),
            ))
        }

        fn time_decay_scan_backward_raw(
            grad_out: FloatTensor<Self>,
            h: FloatTensor<Self>,
            decay: FloatTensor<Self>,
        ) -> (FloatTensor<Self>, FloatTensor<Self>) {
            let (gu, gd) = B::time_decay_scan_backward_raw(
                grad_out.into_primitive(),
                h.into_primitive(),
                decay.into_primitive(),
            );
            (Self::from_inner(gu), Self::from_inner(gd))
        }

        fn time_decay_scan_autodiff(
            u: FloatTensor<Self>,
            decay: FloatTensor<Self>,
        ) -> FloatTensor<Self> {
            let u_dtype: FloatDType = u.dtype().into();
            let decay_dtype: FloatDType = decay.dtype().into();
            match FusedTimeDecayBackward
                .prepare::<C>([u.node(), decay.node()])
                .compute_bound()
                .stateful()
            {
                OpsKind::Tracked(prep) => {
                    let decay_inner = decay.into_primitive();
                    let h = B::time_decay_scan_forward_raw(
                        u.into_primitive(),
                        decay_inner.clone(),
                    );
                    prep.finish((h.clone(), decay_inner, u_dtype, decay_dtype), h)
                }
                OpsKind::UnTracked(prep) => {
                    let h = B::time_decay_scan_forward_raw(
                        u.into_primitive(),
                        decay.into_primitive(),
                    );
                    prep.finish(h)
                }
            }
        }

        fn time_decay_scan_dynamic_forward_raw(
            u: FloatTensor<Self>,
            decay: FloatTensor<Self>,
        ) -> FloatTensor<Self> {
            Self::from_inner(B::time_decay_scan_dynamic_forward_raw(
                u.into_primitive(),
                decay.into_primitive(),
            ))
        }

        fn time_decay_scan_dynamic_backward_raw(
            grad_out: FloatTensor<Self>,
            h: FloatTensor<Self>,
            decay: FloatTensor<Self>,
        ) -> (FloatTensor<Self>, FloatTensor<Self>) {
            let (gu, gd) = B::time_decay_scan_dynamic_backward_raw(
                grad_out.into_primitive(),
                h.into_primitive(),
                decay.into_primitive(),
            );
            (Self::from_inner(gu), Self::from_inner(gd))
        }

        fn time_decay_scan_dynamic_autodiff(
            u: FloatTensor<Self>,
            decay: FloatTensor<Self>,
        ) -> FloatTensor<Self> {
            let u_dtype: FloatDType = u.dtype().into();
            let decay_dtype: FloatDType = decay.dtype().into();
            match FusedTimeDecayDynamicBackward
                .prepare::<C>([u.node(), decay.node()])
                .compute_bound()
                .stateful()
            {
                OpsKind::Tracked(prep) => {
                    let decay_inner = decay.into_primitive();
                    let h = B::time_decay_scan_dynamic_forward_raw(
                        u.into_primitive(),
                        decay_inner.clone(),
                    );
                    prep.finish((h.clone(), decay_inner, u_dtype, decay_dtype), h)
                }
                OpsKind::UnTracked(prep) => {
                    let h = B::time_decay_scan_dynamic_forward_raw(
                        u.into_primitive(),
                        decay.into_primitive(),
                    );
                    prep.finish(h)
                }
            }
        }
    }

    pub(crate) fn fused_time_decay_scan_impl(
        u: BurnTensor<3>,
        decay: BurnTensor<1>,
    ) -> BurnTensor<3> {
        let out = <Dispatch as FusedTimeDecayBackend>::time_decay_scan_autodiff(
            u.into_dispatch(),
            decay.into_dispatch(),
        );
        BurnTensor::<3>::from_dispatch(out)
    }

    pub(crate) fn fused_time_decay_scan_dynamic_impl(
        u: BurnTensor<3>,
        decay: BurnTensor<3>,
    ) -> BurnTensor<3> {
        let out = <Dispatch as FusedTimeDecayBackend>::time_decay_scan_dynamic_autodiff(
            u.into_dispatch(),
            decay.into_dispatch(),
        );
        BurnTensor::<3>::from_dispatch(out)
    }
}

/// Zero-copy Burn `Tensor<3>` fused per-channel exponential decay scan for `SpikingTimeMix`.
///
/// Computes:
/// - `h[b, 0, c] = u[b, 0, c]`
/// - `h[b, t, c] = decay[c] * h[b, t - 1, c] + u[b, t, c]` for `t = 1..T`
///
/// On GPU (`cuda`, `vulkan`, `metal`), executes a single CubeCL forward kernel launch and
/// registers a single CubeCL reverse-scan backward launch (with on-device batch reduction for
/// `grad_decay`) under Burn's `.autodiff()` without any host synchronization.
/// On CPU (`flex`), transparently runs the fused CPU reference forward & backward passes.
pub fn fused_time_decay_scan(u: BurnTensor<3>, decay: BurnTensor<1>) -> BurnTensor<3> {
    burn_bridge::fused_time_decay_scan_impl(u, decay)
}

/// Zero-copy Burn `Tensor<3>` fused data-dependent dynamic time-decay scan (RWKV-6 / TerSpike v2).
///
/// Computes:
/// - `h[b, 0, c] = u[b, 0, c]`
/// - `h[b, t, c] = decay[b, t, c] * h[b, t - 1, c] + u[b, t, c]` for `t = 1..T`
///
/// On GPU (`cuda`, `vulkan`, `metal`), executes a single CubeCL forward kernel launch and
/// registers a single fused CubeCL reverse-scan backward launch producing both `grad_u [B, T, C]`
/// and `grad_decay [B, T, C]` under Burn's `.autodiff()` with zero host synchronization.
/// On CPU (`flex`), transparently runs the fused CPU reference forward & backward passes.
pub fn fused_time_decay_scan_dynamic(u: BurnTensor<3>, decay: BurnTensor<3>) -> BurnTensor<3> {
    burn_bridge::fused_time_decay_scan_dynamic_impl(u, decay)
}
