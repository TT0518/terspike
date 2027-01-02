//! Fused GPU training kernels for `--train-fast` and `--optim-8bit`:
//! ternary weight quantization, lossless INT8×ternary GEMM, fused LN+TokenShift+Int8Quant,
//! and Fused / Blockwise 8-bit AdamW.
//!
//! Owned exclusively by Worker 2 (`@train-fast-kernels`).

use std::mem::size_of;
use std::sync::{Arc, Mutex};

use burn::Tensor as BurnTensor;
use burn::prelude::Device;
use burn::tensor::{FloatDType, bf16};
use cubecl::prelude::*;
use cubecl::server::Handle;

use crate::bitplane_gemv::cube_count_for_threads;

/// Floor constant for AbsMean scale `gamma` to avoid division by zero.
pub const BITLINEAR_GAMMA_EPS: f32 = 1e-5;

/// Floor constant for per-token AbsMax INT8 activation scale `alpha`.
pub const INT8_ACT_EPS: f32 = 1e-5;

/// Symmetric INT8 activation quantization range maximum (`127.0`).
pub const INT8_ACT_QMAX: f32 = 127.0;

/// Block size for Blockwise 8-bit AdamW (`--optim-8bit`): 128 elements per block scale.
pub const OPTIM_8BIT_BLOCK_SIZE: usize = 128;

/// Block size for zero-extra-VRAM GPU blockwise symmetric INT8 gradient sync (`--ddp-int8-sync`):
/// 256 elements per FP32 scale (`1 B/elem` payload + `4/256 = 0.015625 B/elem` FP32 scales).
pub const DDP_INT8_BLOCK_SIZE: usize = 256;

/// Maximum 1D workgroup count per dispatch dimension on Vulkan/WGPU (`65535`).
const MAX_GRID_DIM: u32 = 65_535;

/// Maximum number of grid-stride reduction blocks for multi-workgroup weight quantization.
const MAX_QUANT_BLOCKS: usize = 256;

// ============================================================================
// Pillar 1 — Fused 1-Pass Ternary Weight Quantization
// ============================================================================

/// Cached output of [`fused_ternary_weight_quant`] for a `[d_in, d_out]` BitLinear / Int8BitLinear
/// weight matrix.
///
/// All tensor fields remain device-resident with zero host synchronization.
#[derive(Clone, Debug)]
pub struct TernaryQuantOutput {
    /// Detached FP32 ternary weight matrix `{-1.0, 0.0, 1.0}` of shape `[d_in, d_out]`.
    pub w_q_f32: BurnTensor<2>,
    /// Detached `FloatDType::BF16` ternary weight matrix `{-1.0, 0.0, 1.0}` of shape `[d_in, d_out]`
    /// for zero-cast backward `dX` / `dW` BF16 GEMM and half-bandwidth tiled forward loads.
    pub w_q_bf16: BurnTensor<2>,
    /// Detached `[1]` strictly **FP32** AbsMean scale `max(mean(|W|), eps)`.
    pub gamma_f32: BurnTensor<1>,
    /// Detached `[1]` strictly **FP32** zero ratio `mean(W_q == 0)`, device-resident, zero host sync.
    pub zero_ratio_f32: BurnTensor<1>,
    /// Input feature dimension `d_in`.
    pub d_in: usize,
    /// Output feature dimension `d_out`.
    pub d_out: usize,
}

/// GPU buffer handles produced by [`launch_fused_ternary_weight_quant`].
#[derive(Clone, Debug)]
pub struct TernaryQuantGpuHandles {
    /// FP32 ternary weights `[d_in, d_out]`.
    pub w_q_f32: Handle,
    /// BF16 ternary weights `[d_in, d_out]`.
    pub w_q_bf16: Handle,
    /// FP32 `[1]` AbsMean scale `gamma`.
    pub gamma_f32: Handle,
    /// FP32 `[1]` ternary zero ratio `mean(W_q == 0)`.
    pub zero_ratio_f32: Handle,
}

/// Pure-Rust CPU implementation of fused ternary weight quantization (`[d_in, d_out]`).
///
/// Computes FP32 AbsMean `gamma = max(mean(|W|), eps)`, quantized ternary weights
/// `W_q = clamp(round(W / gamma), -1, +1)` in `{-1, 0, +1}`, and exact `zero_count`.
///
/// Returns `(w_q_i8, gamma, zero_count)`.
pub fn fused_ternary_weight_quant_cpu(
    weights: &[f32],
    d_in: usize,
    d_out: usize,
    eps: f32,
) -> (Vec<i8>, f32, usize) {
    let total = d_in * d_out;
    assert_eq!(
        weights.len(),
        total,
        "weights length {} != d_in ({d_in}) * d_out ({d_out})",
        weights.len()
    );
    if total == 0 {
        return (Vec::new(), eps, 0);
    }

    let mut abs_sum = 0.0_f32;
    for &w in weights {
        abs_sum += w.abs();
    }
    let mean_abs = abs_sum / (total as f32);
    let gamma = mean_abs.max(eps);

    let mut w_q = Vec::with_capacity(total);
    let mut zero_count = 0usize;
    for &w in weights {
        let q = (w / gamma).round().clamp(-1.0_f32, 1.0_f32) as i8;
        if q == 0 {
            zero_count += 1;
        }
        w_q.push(q);
    }

    (w_q, gamma, zero_count)
}

/// Single-workgroup (`CUBE_DIM = 256`) CubeCL fused ternary weight quantization kernel
/// for small/medium matrices (`total_elems <= 65_536`), performing `abs_sum` -> `gamma` ->
/// `(w_q_f32, w_q_bf16)` -> `zero_ratio` in a single GPU launch with zero atomics and zero host sync.
#[cube(launch)]
#[allow(clippy::assign_op_pattern)]
pub fn fused_ternary_weight_quant_single_kernel(
    weight: &[f32],
    w_q_f32: &mut [f32],
    w_q_bf16: &mut [bf16],
    gamma_out: &mut [f32],
    zero_ratio_out: &mut [f32],
    total_elems: u32,
    eps: f32,
) {
    let mut shared_f32 = Shared::<[f32]>::new_slice(256usize);
    let mut shared_u32 = Shared::<[u32]>::new_slice(256usize);

    let tid = UNIT_POS as usize;
    let stride = CUBE_DIM as usize;
    let n = total_elems as usize;

    let mut local_abs_sum = f32::new(0.0_f32);
    for idx in range_stepped(tid, n, stride) {
        local_abs_sum += weight[idx].abs();
    }
    shared_f32[tid] = local_abs_sum;
    sync_cube();

    if tid < 128usize {
        shared_f32[tid] = shared_f32[tid] + shared_f32[tid + 128usize];
    }
    sync_cube();
    if tid < 64usize {
        shared_f32[tid] = shared_f32[tid] + shared_f32[tid + 64usize];
    }
    sync_cube();
    if tid < 32usize {
        shared_f32[tid] = shared_f32[tid] + shared_f32[tid + 32usize];
    }
    sync_cube();
    if tid < 16usize {
        shared_f32[tid] = shared_f32[tid] + shared_f32[tid + 16usize];
    }
    sync_cube();
    if tid < 8usize {
        shared_f32[tid] = shared_f32[tid] + shared_f32[tid + 8usize];
    }
    sync_cube();
    if tid < 4usize {
        shared_f32[tid] = shared_f32[tid] + shared_f32[tid + 4usize];
    }
    sync_cube();
    if tid < 2usize {
        shared_f32[tid] = shared_f32[tid] + shared_f32[tid + 2usize];
    }
    sync_cube();
    if tid < 1usize {
        shared_f32[tid] = shared_f32[tid] + shared_f32[tid + 1usize];
    }
    sync_cube();

    let mean_abs = shared_f32[0usize] / f32::cast_from(total_elems);
    let gamma = select(mean_abs > eps, mean_abs, eps);
    if tid == 0usize {
        gamma_out[0usize] = gamma;
    }

    let neg_one = f32::new(-1.0_f32);
    let pos_one = f32::new(1.0_f32);
    let zero_f = f32::new(0.0_f32);
    let mut local_zeros = u32::new(0);

    for idx in range_stepped(tid, n, stride) {
        let q = (weight[idx] / gamma).round().clamp(neg_one, pos_one);
        w_q_f32[idx] = q;
        w_q_bf16[idx] = bf16::cast_from(q);
        local_zeros += select(q == zero_f, 1u32, 0u32);
    }
    shared_u32[tid] = local_zeros;
    sync_cube();

    if tid < 128usize {
        shared_u32[tid] = shared_u32[tid] + shared_u32[tid + 128usize];
    }
    sync_cube();
    if tid < 64usize {
        shared_u32[tid] = shared_u32[tid] + shared_u32[tid + 64usize];
    }
    sync_cube();
    if tid < 32usize {
        shared_u32[tid] = shared_u32[tid] + shared_u32[tid + 32usize];
    }
    sync_cube();
    if tid < 16usize {
        shared_u32[tid] = shared_u32[tid] + shared_u32[tid + 16usize];
    }
    sync_cube();
    if tid < 8usize {
        shared_u32[tid] = shared_u32[tid] + shared_u32[tid + 8usize];
    }
    sync_cube();
    if tid < 4usize {
        shared_u32[tid] = shared_u32[tid] + shared_u32[tid + 4usize];
    }
    sync_cube();
    if tid < 2usize {
        shared_u32[tid] = shared_u32[tid] + shared_u32[tid + 2usize];
    }
    sync_cube();
    if tid < 1usize {
        shared_u32[tid] = shared_u32[tid] + shared_u32[tid + 1usize];
        zero_ratio_out[0usize] = f32::cast_from(shared_u32[0usize]) / f32::cast_from(total_elems);
    }
}

/// Multi-workgroup Pass 1 (`<= 256` grid-stride workgroups of `256` threads): computes partial
/// FP32 `abs_sum` per workgroup with pairwise shared-memory reduction (zero atomics).
#[cube(launch)]
#[allow(clippy::assign_op_pattern)]
pub fn ternary_abs_sum_blocks_kernel(
    weight: &[f32],
    partial_abs_sums: &mut [f32],
    total_elems: u32,
    num_blocks: u32,
) {
    let mut shared_f32 = Shared::<[f32]>::new_slice(256usize);
    let cube_id = CUBE_POS;
    if cube_id >= num_blocks as usize {
        terminate!();
    }

    let tid = UNIT_POS as usize;
    let global_tid = cube_id * 256usize + tid;
    let grid_stride = (num_blocks as usize) * 256usize;
    let n = total_elems as usize;

    let mut local_abs_sum = f32::new(0.0_f32);
    for idx in range_stepped(global_tid, n, grid_stride) {
        local_abs_sum += weight[idx].abs();
    }
    shared_f32[tid] = local_abs_sum;
    sync_cube();

    if tid < 128usize {
        shared_f32[tid] = shared_f32[tid] + shared_f32[tid + 128usize];
    }
    sync_cube();
    if tid < 64usize {
        shared_f32[tid] = shared_f32[tid] + shared_f32[tid + 64usize];
    }
    sync_cube();
    if tid < 32usize {
        shared_f32[tid] = shared_f32[tid] + shared_f32[tid + 32usize];
    }
    sync_cube();
    if tid < 16usize {
        shared_f32[tid] = shared_f32[tid] + shared_f32[tid + 16usize];
    }
    sync_cube();
    if tid < 8usize {
        shared_f32[tid] = shared_f32[tid] + shared_f32[tid + 8usize];
    }
    sync_cube();
    if tid < 4usize {
        shared_f32[tid] = shared_f32[tid] + shared_f32[tid + 4usize];
    }
    sync_cube();
    if tid < 2usize {
        shared_f32[tid] = shared_f32[tid] + shared_f32[tid + 2usize];
    }
    sync_cube();
    if tid < 1usize {
        partial_abs_sums[cube_id] = shared_f32[0usize] + shared_f32[1usize];
    }
}

/// Multi-workgroup fused ternary weight quantization kernel (`<= 256` workgroups of `256` threads):
/// reduces `partial_abs_sums` -> `gamma` in shared memory, quantizes `weight` into both `w_q_f32`
/// and `w_q_bf16`, and outputs per-workgroup `partial_zero_counts`.
#[cube(launch)]
#[allow(clippy::too_many_arguments, clippy::assign_op_pattern)]
pub fn fused_ternary_weight_quant_kernel(
    weight: &[f32],
    partial_abs_sums: &[f32],
    w_q_f32: &mut [f32],
    w_q_bf16: &mut [bf16],
    gamma_out: &mut [f32],
    partial_zero_counts: &mut [u32],
    total_elems: u32,
    num_blocks: u32,
    eps: f32,
) {
    let mut shared_f32 = Shared::<[f32]>::new_slice(256usize);
    let mut shared_u32 = Shared::<[u32]>::new_slice(256usize);

    let cube_id = CUBE_POS;
    let blocks = num_blocks as usize;
    if cube_id >= blocks {
        terminate!();
    }

    let tid = UNIT_POS as usize;
    shared_f32[tid] = if tid < blocks {
        partial_abs_sums[tid]
    } else {
        f32::new(0.0_f32)
    };
    sync_cube();

    if tid < 128usize {
        shared_f32[tid] = shared_f32[tid] + shared_f32[tid + 128usize];
    }
    sync_cube();
    if tid < 64usize {
        shared_f32[tid] = shared_f32[tid] + shared_f32[tid + 64usize];
    }
    sync_cube();
    if tid < 32usize {
        shared_f32[tid] = shared_f32[tid] + shared_f32[tid + 32usize];
    }
    sync_cube();
    if tid < 16usize {
        shared_f32[tid] = shared_f32[tid] + shared_f32[tid + 16usize];
    }
    sync_cube();
    if tid < 8usize {
        shared_f32[tid] = shared_f32[tid] + shared_f32[tid + 8usize];
    }
    sync_cube();
    if tid < 4usize {
        shared_f32[tid] = shared_f32[tid] + shared_f32[tid + 4usize];
    }
    sync_cube();
    if tid < 2usize {
        shared_f32[tid] = shared_f32[tid] + shared_f32[tid + 2usize];
    }
    sync_cube();
    if tid < 1usize {
        shared_f32[tid] = shared_f32[tid] + shared_f32[tid + 1usize];
    }
    sync_cube();

    let mean_abs = shared_f32[0usize] / f32::cast_from(total_elems);
    let gamma = select(mean_abs > eps, mean_abs, eps);
    if cube_id == 0usize && tid == 0usize {
        gamma_out[0usize] = gamma;
    }

    let global_tid = cube_id * 256usize + tid;
    let grid_stride = blocks * 256usize;
    let n = total_elems as usize;

    let neg_one = f32::new(-1.0_f32);
    let pos_one = f32::new(1.0_f32);
    let zero_f = f32::new(0.0_f32);
    let mut local_zeros = u32::new(0);

    for idx in range_stepped(global_tid, n, grid_stride) {
        let q = (weight[idx] / gamma).round().clamp(neg_one, pos_one);
        w_q_f32[idx] = q;
        w_q_bf16[idx] = bf16::cast_from(q);
        local_zeros += select(q == zero_f, 1u32, 0u32);
    }
    shared_u32[tid] = local_zeros;
    sync_cube();

    if tid < 128usize {
        shared_u32[tid] = shared_u32[tid] + shared_u32[tid + 128usize];
    }
    sync_cube();
    if tid < 64usize {
        shared_u32[tid] = shared_u32[tid] + shared_u32[tid + 64usize];
    }
    sync_cube();
    if tid < 32usize {
        shared_u32[tid] = shared_u32[tid] + shared_u32[tid + 32usize];
    }
    sync_cube();
    if tid < 16usize {
        shared_u32[tid] = shared_u32[tid] + shared_u32[tid + 16usize];
    }
    sync_cube();
    if tid < 8usize {
        shared_u32[tid] = shared_u32[tid] + shared_u32[tid + 8usize];
    }
    sync_cube();
    if tid < 4usize {
        shared_u32[tid] = shared_u32[tid] + shared_u32[tid + 4usize];
    }
    sync_cube();
    if tid < 2usize {
        shared_u32[tid] = shared_u32[tid] + shared_u32[tid + 2usize];
    }
    sync_cube();
    if tid < 1usize {
        partial_zero_counts[cube_id] = shared_u32[0usize] + shared_u32[1usize];
    }
}

/// Finalizes `partial_zero_counts[0..num_blocks]` into device-resident FP32 `zero_ratio_out[0]`.
#[cube(launch)]
#[allow(clippy::assign_op_pattern)]
pub fn ternary_finalize_zero_ratio_kernel(
    partial_zero_counts: &[u32],
    zero_ratio_out: &mut [f32],
    total_elems: u32,
    num_blocks: u32,
) {
    let mut shared_u32 = Shared::<[u32]>::new_slice(256usize);
    let tid = UNIT_POS as usize;
    let blocks = num_blocks as usize;

    shared_u32[tid] = if tid < blocks {
        partial_zero_counts[tid]
    } else {
        u32::new(0)
    };
    sync_cube();

    if tid < 128usize {
        shared_u32[tid] = shared_u32[tid] + shared_u32[tid + 128usize];
    }
    sync_cube();
    if tid < 64usize {
        shared_u32[tid] = shared_u32[tid] + shared_u32[tid + 64usize];
    }
    sync_cube();
    if tid < 32usize {
        shared_u32[tid] = shared_u32[tid] + shared_u32[tid + 32usize];
    }
    sync_cube();
    if tid < 16usize {
        shared_u32[tid] = shared_u32[tid] + shared_u32[tid + 16usize];
    }
    sync_cube();
    if tid < 8usize {
        shared_u32[tid] = shared_u32[tid] + shared_u32[tid + 8usize];
    }
    sync_cube();
    if tid < 4usize {
        shared_u32[tid] = shared_u32[tid] + shared_u32[tid + 4usize];
    }
    sync_cube();
    if tid < 2usize {
        shared_u32[tid] = shared_u32[tid] + shared_u32[tid + 2usize];
    }
    sync_cube();
    if tid < 1usize {
        let total_zeros = shared_u32[0usize] + shared_u32[1usize];
        zero_ratio_out[0usize] = f32::cast_from(total_zeros) / f32::cast_from(total_elems);
    }
}

/// Launches fused ternary weight quantization directly on CubeCL GPU handles with zero host sync.
pub fn launch_fused_ternary_weight_quant(
    client: &Client,
    weight_f32: Handle,
    d_in: usize,
    d_out: usize,
    eps: f32,
) -> TernaryQuantGpuHandles {
    let total_elems = d_in * d_out;
    let alloc_elems = total_elems.max(1);
    let w_q_f32 = client.empty(alloc_elems * size_of::<f32>());
    let w_q_bf16 = client.empty(alloc_elems * size_of::<bf16>());

    if total_elems == 0 {
        let gamma_f32 = client.create_from_slice(f32::as_bytes(&[eps]));
        let zero_ratio_f32 = client.create_from_slice(f32::as_bytes(&[0.0_f32]));
        return TernaryQuantGpuHandles {
            w_q_f32,
            w_q_bf16,
            gamma_f32,
            zero_ratio_f32,
        };
    }

    let gamma_f32 = client.empty(size_of::<f32>());
    let zero_ratio_f32 = client.empty(size_of::<f32>());
    let cube_dim = CubeDim::new_1d(256);

    if total_elems <= 65_536 {
        fused_ternary_weight_quant_single_kernel::launch(
            client,
            CubeCount::Static(1, 1, 1),
            cube_dim,
            unsafe { BufferArg::from_raw_parts(weight_f32, total_elems) },
            unsafe { BufferArg::from_raw_parts(w_q_f32.clone(), total_elems) },
            unsafe { BufferArg::from_raw_parts(w_q_bf16.clone(), total_elems) },
            unsafe { BufferArg::from_raw_parts(gamma_f32.clone(), 1) },
            unsafe { BufferArg::from_raw_parts(zero_ratio_f32.clone(), 1) },
            total_elems as u32,
            eps,
        );
    } else {
        let num_blocks = total_elems.div_ceil(256 * 8).clamp(2, MAX_QUANT_BLOCKS);
        let partial_abs = client.empty(num_blocks * size_of::<f32>());
        let partial_zeros = client.empty(num_blocks * size_of::<u32>());
        let multi_count = CubeCount::Static(num_blocks as u32, 1, 1);

        ternary_abs_sum_blocks_kernel::launch(
            client,
            multi_count.clone(),
            cube_dim,
            unsafe { BufferArg::from_raw_parts(weight_f32.clone(), total_elems) },
            unsafe { BufferArg::from_raw_parts(partial_abs.clone(), num_blocks) },
            total_elems as u32,
            num_blocks as u32,
        );

        fused_ternary_weight_quant_kernel::launch(
            client,
            multi_count,
            cube_dim,
            unsafe { BufferArg::from_raw_parts(weight_f32, total_elems) },
            unsafe { BufferArg::from_raw_parts(partial_abs, num_blocks) },
            unsafe { BufferArg::from_raw_parts(w_q_f32.clone(), total_elems) },
            unsafe { BufferArg::from_raw_parts(w_q_bf16.clone(), total_elems) },
            unsafe { BufferArg::from_raw_parts(gamma_f32.clone(), 1) },
            unsafe { BufferArg::from_raw_parts(partial_zeros.clone(), num_blocks) },
            total_elems as u32,
            num_blocks as u32,
            eps,
        );

        ternary_finalize_zero_ratio_kernel::launch(
            client,
            CubeCount::Static(1, 1, 1),
            cube_dim,
            unsafe { BufferArg::from_raw_parts(partial_zeros, num_blocks) },
            unsafe { BufferArg::from_raw_parts(zero_ratio_f32.clone(), 1) },
            total_elems as u32,
            num_blocks as u32,
        );
    }

    TernaryQuantGpuHandles {
        w_q_f32,
        w_q_bf16,
        gamma_f32,
        zero_ratio_f32,
    }
}

// ============================================================================
// Pillar 2 — Lossless INT8 × Ternary GEMM (i8 × {-1, 0, +1} -> i32 -> FP32)
// ============================================================================

/// Pure-Rust CPU reference implementation of lossless `i8 × ternary -> i32` GEMM with FP32 scale
/// epilogue.
///
/// Computes `out[row, col] = ((sum_k x_q[row, k] as i32 * w_q[k, col] as i32) as f32) * row_scale * gamma`.
pub fn int8_ternary_gemm_cpu(
    x_q: &[i8],
    w_q: &[i8],
    m: usize,
    k: usize,
    n: usize,
    row_scales: Option<&[f32]>,
    gamma: f32,
) -> Vec<f32> {
    assert_eq!(
        x_q.len(),
        m * k,
        "x_q length {} != m ({m}) * k ({k})",
        x_q.len()
    );
    assert_eq!(
        w_q.len(),
        k * n,
        "w_q length {} != k ({k}) * n ({n})",
        w_q.len()
    );
    if let Some(scales) = row_scales {
        assert_eq!(
            scales.len(),
            m,
            "row_scales length {} != m ({m})",
            scales.len()
        );
    }

    let mut out = vec![0.0_f32; m * n];
    if m == 0 || n == 0 || k == 0 {
        return out;
    }

    // Cache-friendly `row -> kk -> col` traversal with exact i32 row accumulator buffer.
    let mut acc_row = vec![0i32; n];
    for row in 0..m {
        acc_row.fill(0);
        let x_row = &x_q[row * k..(row + 1) * k];
        for (kk, &xv) in x_row.iter().enumerate() {
            if xv == 0 {
                continue;
            }
            let xi = xv as i32;
            let w_row = &w_q[kk * n..(kk + 1) * n];
            for (acc, &wv) in acc_row.iter_mut().zip(w_row.iter()) {
                *acc += xi * (wv as i32);
            }
        }
        let row_scale = row_scales.map_or(1.0_f32, |s| s[row]);
        let dst = &mut out[row * n..(row + 1) * n];
        for (o, &acc) in dst.iter_mut().zip(acc_row.iter()) {
            *o = ((acc as f32) * row_scale) * gamma;
        }
    }

    out
}

/// CubeCL 0.11.4 Bank-Conflict-Free 2D-Tiled Shared-Memory + `4×4` Register-Blocked
/// Lossless `i8 × {-1, 0, +1} -> i32` GEMM Kernel with FP32 Scale Epilogue.
///
/// - Workgroup: `16 × 16 = 256` threads computing a `64 × 64` output tile (`BK = 16`).
/// - Shared memory: `shared_x` (`64 × 17` `i32`, padded stride `17` for zero bank conflicts)
///   + `shared_w` (`16 × 64` `i32` loaded from compact `bf16` cached ternary weights) = ~8.25 KiB.
/// - Accumulates exact integer inner products in 16 VGPR `i32` registers (`acc00..acc33`) with
///   zero overflow, scales in **FP32** (`(acc as f32 * row_scale) * gamma`), and writes `OUT`
///   (`f32` or `bf16`) with zero host synchronization.
#[cube(launch)]
#[allow(clippy::too_many_arguments)]
pub fn int8_ternary_gemm_tiled_kernel<XIO: Float, OUT: Float>(
    x_in: &[XIO],
    w_q_bf16: &[bf16],
    act_scale_buf: &[f32],
    gamma_buf: &[f32],
    out: &mut [OUT],
    m_rows: u32,
    k_cols: u32,
    n_cols: u32,
    num_k_tiles: u32,
    tiles_m_y_stride: u32,
    #[comptime] has_act_scale: bool,
) {
    let mut shared_x = Shared::<[i32]>::new_slice(1088usize); // 64 * 17
    let mut shared_w = Shared::<[i32]>::new_slice(1024usize); // 16 * 64

    let m = m_rows as usize;
    let k = k_cols as usize;
    let n = n_cols as usize;

    let tile_n = CUBE_POS_X as usize;
    let tile_m = (CUBE_POS_Y as usize) + (CUBE_POS_Z as usize) * (tiles_m_y_stride as usize);
    let row_base = tile_m * 64usize;
    let col_base = tile_n * 64usize;

    if row_base >= m || col_base >= n {
        terminate!();
    }

    let tx = UNIT_POS_X as usize;
    let ty = UNIT_POS_Y as usize;
    let tid = ty * 16usize + tx;

    let mut acc00 = i32::new(0);
    let mut acc01 = i32::new(0);
    let mut acc02 = i32::new(0);
    let mut acc03 = i32::new(0);
    let mut acc10 = i32::new(0);
    let mut acc11 = i32::new(0);
    let mut acc12 = i32::new(0);
    let mut acc13 = i32::new(0);
    let mut acc20 = i32::new(0);
    let mut acc21 = i32::new(0);
    let mut acc22 = i32::new(0);
    let mut acc23 = i32::new(0);
    let mut acc30 = i32::new(0);
    let mut acc31 = i32::new(0);
    let mut acc32 = i32::new(0);
    let mut acc33 = i32::new(0);

    let min_x = f32::new(-128.0_f32);
    let max_x = f32::new(127.0_f32);
    let min_w = f32::new(-1.0_f32);
    let max_w = f32::new(1.0_f32);

    let k_tiles = num_k_tiles as usize;
    for kt in 0..k_tiles {
        let k_base = kt * 16usize;

        #[unroll]
        for step in 0..4usize {
            let elem = tid + step * 256usize;
            let r_local = elem / 16usize;
            let k_local = elem % 16usize;
            let g_row = row_base + r_local;
            let g_k = k_base + k_local;
            let val = if g_row < m && g_k < k {
                let xf = f32::cast_from(x_in[g_row * k + g_k]);
                i32::cast_from(xf.round().clamp(min_x, max_x))
            } else {
                i32::new(0)
            };
            shared_x[r_local * 17usize + k_local] = val;
        }

        #[unroll]
        for step in 0..4usize {
            let elem = tid + step * 256usize;
            let k_local = elem / 64usize;
            let c_local = elem % 64usize;
            let g_k = k_base + k_local;
            let g_col = col_base + c_local;
            let val = if g_k < k && g_col < n {
                let wf = f32::cast_from(w_q_bf16[g_k * n + g_col]);
                i32::cast_from(wf.round().clamp(min_w, max_w))
            } else {
                i32::new(0)
            };
            shared_w[k_local * 64usize + c_local] = val;
        }

        sync_cube();

        let r0 = ty * 4usize;
        let c0 = tx * 4usize;
        for kk in 0..16usize {
            let a0 = shared_x[r0 * 17usize + kk];
            let a1 = shared_x[(r0 + 1usize) * 17usize + kk];
            let a2 = shared_x[(r0 + 2usize) * 17usize + kk];
            let a3 = shared_x[(r0 + 3usize) * 17usize + kk];

            let w_base = kk * 64usize + c0;
            let b0 = shared_w[w_base];
            let b1 = shared_w[w_base + 1usize];
            let b2 = shared_w[w_base + 2usize];
            let b3 = shared_w[w_base + 3usize];

            acc00 += a0 * b0;
            acc01 += a0 * b1;
            acc02 += a0 * b2;
            acc03 += a0 * b3;

            acc10 += a1 * b0;
            acc11 += a1 * b1;
            acc12 += a1 * b2;
            acc13 += a1 * b3;

            acc20 += a2 * b0;
            acc21 += a2 * b1;
            acc22 += a2 * b2;
            acc23 += a2 * b3;

            acc30 += a3 * b0;
            acc31 += a3 * b1;
            acc32 += a3 * b2;
            acc33 += a3 * b3;
        }

        sync_cube();
    }

    let gamma = gamma_buf[0usize];
    let one_f = f32::new(1.0_f32);
    let r0 = row_base + ty * 4usize;
    let c0 = col_base + tx * 4usize;

    if r0 < m {
        let rs = if comptime!(has_act_scale) {
            act_scale_buf[r0]
        } else {
            one_f
        };
        if c0 < n {
            out[r0 * n + c0] = OUT::cast_from((f32::cast_from(acc00) * rs) * gamma);
        }
        if c0 + 1usize < n {
            out[r0 * n + c0 + 1usize] = OUT::cast_from((f32::cast_from(acc01) * rs) * gamma);
        }
        if c0 + 2usize < n {
            out[r0 * n + c0 + 2usize] = OUT::cast_from((f32::cast_from(acc02) * rs) * gamma);
        }
        if c0 + 3usize < n {
            out[r0 * n + c0 + 3usize] = OUT::cast_from((f32::cast_from(acc03) * rs) * gamma);
        }
    }

    let r1 = r0 + 1usize;
    if r1 < m {
        let rs = if comptime!(has_act_scale) {
            act_scale_buf[r1]
        } else {
            one_f
        };
        if c0 < n {
            out[r1 * n + c0] = OUT::cast_from((f32::cast_from(acc10) * rs) * gamma);
        }
        if c0 + 1usize < n {
            out[r1 * n + c0 + 1usize] = OUT::cast_from((f32::cast_from(acc11) * rs) * gamma);
        }
        if c0 + 2usize < n {
            out[r1 * n + c0 + 2usize] = OUT::cast_from((f32::cast_from(acc12) * rs) * gamma);
        }
        if c0 + 3usize < n {
            out[r1 * n + c0 + 3usize] = OUT::cast_from((f32::cast_from(acc13) * rs) * gamma);
        }
    }

    let r2 = r0 + 2usize;
    if r2 < m {
        let rs = if comptime!(has_act_scale) {
            act_scale_buf[r2]
        } else {
            one_f
        };
        if c0 < n {
            out[r2 * n + c0] = OUT::cast_from((f32::cast_from(acc20) * rs) * gamma);
        }
        if c0 + 1usize < n {
            out[r2 * n + c0 + 1usize] = OUT::cast_from((f32::cast_from(acc21) * rs) * gamma);
        }
        if c0 + 2usize < n {
            out[r2 * n + c0 + 2usize] = OUT::cast_from((f32::cast_from(acc22) * rs) * gamma);
        }
        if c0 + 3usize < n {
            out[r2 * n + c0 + 3usize] = OUT::cast_from((f32::cast_from(acc23) * rs) * gamma);
        }
    }

    let r3 = r0 + 3usize;
    if r3 < m {
        let rs = if comptime!(has_act_scale) {
            act_scale_buf[r3]
        } else {
            one_f
        };
        if c0 < n {
            out[r3 * n + c0] = OUT::cast_from((f32::cast_from(acc30) * rs) * gamma);
        }
        if c0 + 1usize < n {
            out[r3 * n + c0 + 1usize] = OUT::cast_from((f32::cast_from(acc31) * rs) * gamma);
        }
        if c0 + 2usize < n {
            out[r3 * n + c0 + 2usize] = OUT::cast_from((f32::cast_from(acc32) * rs) * gamma);
        }
        if c0 + 3usize < n {
            out[r3 * n + c0 + 3usize] = OUT::cast_from((f32::cast_from(acc33) * rs) * gamma);
        }
    }
}

/// Launches the CubeCL 2D-tiled lossless `i8 × ternary -> i32` GEMM kernel on GPU buffer handles.
#[allow(clippy::too_many_arguments)]
pub fn launch_int8_ternary_gemm_typed<
    XIO: Float + CubeElement,
    OUT: Float + CubeElement,
>(
    client: &Client,
    x_in: Handle,
    w_q_bf16: Handle,
    act_scale_f32: Option<Handle>,
    gamma_f32: Handle,
    m: usize,
    k: usize,
    n: usize,
) -> Handle {
    let out_elems = m * n;
    let out = client.empty(out_elems.max(1) * size_of::<OUT>());
    if m == 0 || k == 0 || n == 0 {
        return out;
    }

    let tiles_n = (n as u32).div_ceil(64).max(1);
    let tiles_m_total = (m as u32).div_ceil(64).max(1);
    let (tiles_m_y, tiles_m_z) = if tiles_m_total <= MAX_GRID_DIM {
        (tiles_m_total, 1u32)
    } else {
        (MAX_GRID_DIM, tiles_m_total.div_ceil(MAX_GRID_DIM))
    };

    let cube_dim = CubeDim::new_2d(16, 16);
    let cube_count = CubeCount::Static(tiles_n, tiles_m_y, tiles_m_z);
    let num_k_tiles = (k as u32).div_ceil(16);

    let has_act_scale = act_scale_f32.is_some();
    let (scale_handle, scale_len) = match act_scale_f32 {
        Some(h) => (h, m.max(1)),
        None => (gamma_f32.clone(), 1usize),
    };

    int8_ternary_gemm_tiled_kernel::launch::<XIO, OUT>(
        client,
        cube_count,
        cube_dim,
        unsafe { BufferArg::from_raw_parts(x_in, (m * k).max(1)) },
        unsafe { BufferArg::from_raw_parts(w_q_bf16, (k * n).max(1)) },
        unsafe { BufferArg::from_raw_parts(scale_handle, scale_len) },
        unsafe { BufferArg::from_raw_parts(gamma_f32, 1) },
        unsafe { BufferArg::from_raw_parts(out.clone(), out_elems) },
        m as u32,
        k as u32,
        n as u32,
        num_k_tiles,
        tiles_m_y,
        has_act_scale,
    );

    out
}

// ============================================================================
// Pillar 3 — Fused LayerNorm + Token-Shift + Rowwise Int8 AbsMax Quant
// ============================================================================

/// Burn tensor outputs of [`fused_ln_tokenshift_quant_forward`].
#[derive(Clone, Debug)]
pub struct FusedLnShiftQuantOutput {
    /// `[B, T, C]` FP32 LayerNorm output `h_ln` (reusable for `prev_x`, other mix branches, backward).
    pub h_ln_f32: BurnTensor<3>,
    /// `[B, T, C]` FP32 token-shifted hidden `mu * h_t + (1 - mu) * h_{t-1}` (`h_{-1} = 0`).
    pub x_shifted_f32: BurnTensor<3>,
    /// `[B, T, C]` detached symmetric quantized integer activations in `[-127.0, 127.0]`.
    pub x_q: BurnTensor<3>,
    /// `[B, T, 1]` detached FP32 per-token activation scale `max(max(|x_shifted|), INT8_ACT_EPS) / 127.0`.
    pub act_scale_f32: BurnTensor<3>,
}

/// CPU vector outputs of [`fused_ln_tokenshift_quant_forward_cpu`].
#[derive(Clone, Debug)]
pub struct FusedLnShiftQuantCpuOutput {
    /// `[B * T * C]` FP32 LayerNorm output.
    pub h_ln: Vec<f32>,
    /// `[B * T * C]` FP32 token-shifted output.
    pub x_shifted: Vec<f32>,
    /// `[B * T * C]` symmetric quantized values in `[-127.0, 127.0]`.
    pub x_q: Vec<f32>,
    /// `[B * T]` FP32 per-token activation scales `alpha / 127.0`.
    pub act_scale: Vec<f32>,
}

/// CPU gradient outputs of [`fused_ln_tokenshift_backward_cpu`].
#[derive(Clone, Debug)]
pub struct FusedLnShiftBackwardCpuOutput {
    /// Gradient wrt `x` (`[B * T * C]`).
    pub grad_x: Vec<f32>,
    /// Gradient wrt `ln_gamma` (`[C]`).
    pub grad_ln_gamma: Vec<f32>,
    /// Optional gradient wrt `ln_beta` (`[C]`).
    pub grad_ln_beta: Option<Vec<f32>>,
    /// Gradient wrt `time_mix` (`[C]`).
    pub grad_time_mix: Vec<f32>,
}

/// Burn tensor gradient outputs of [`fused_ln_tokenshift_backward`].
#[derive(Clone, Debug)]
pub struct FusedLnShiftBackwardOutput {
    /// Gradient wrt input `x_f32` (`[B, T, C]` FP32).
    pub grad_x: BurnTensor<3>,
    /// Gradient wrt `ln_gamma` (`[C]` FP32).
    pub grad_ln_gamma: BurnTensor<1>,
    /// Optional gradient wrt `ln_beta` (`[C]` FP32).
    pub grad_ln_beta: Option<BurnTensor<1>>,
    /// Gradient wrt `time_mix` (`[C]` FP32).
    pub grad_time_mix: BurnTensor<1>,
}

/// GPU buffer handles produced by [`launch_fused_ln_tokenshift_quant_forward`].
#[derive(Clone, Debug)]
pub struct FusedLnShiftQuantGpuHandles {
    /// `[B, T, C]` FP32 `h_ln`.
    pub h_ln_f32: Handle,
    /// `[B, T, C]` FP32 `x_shifted`.
    pub x_shifted_f32: Handle,
    /// `[B, T, C]` FP32 `x_q` in `[-127.0, 127.0]`.
    pub x_q_f32: Handle,
    /// `[B, T, 1]` FP32 `act_scale`.
    pub act_scale_f32: Handle,
}

/// GPU buffer handles produced by [`launch_fused_ln_tokenshift_backward`].
#[derive(Clone, Debug)]
pub struct FusedLnShiftBackwardGpuHandles {
    /// `[B, T, C]` FP32 `grad_x`.
    pub grad_x_f32: Handle,
    /// `[B * T, C]` FP32 per-row `grad_ln_gamma` (summed across dim 0 on-device).
    pub grad_gamma_rows_f32: Handle,
    /// Optional `[B * T, C]` FP32 per-row `grad_ln_beta` (summed across dim 0 on-device).
    pub grad_beta_rows_f32: Option<Handle>,
    /// `[B * T, C]` FP32 per-row `grad_time_mix` (summed across dim 0 on-device).
    pub grad_time_mix_rows_f32: Handle,
}

/// Pure-Rust CPU implementation of fused `LayerNorm + TokenShift + Rowwise Int8 AbsMax Quant`.
#[allow(clippy::too_many_arguments)]
pub fn fused_ln_tokenshift_quant_forward_cpu(
    x: &[f32],
    ln_gamma: &[f32],
    ln_beta: Option<&[f32]>,
    time_mix: &[f32],
    batch: usize,
    seq_len: usize,
    channels: usize,
    ln_eps: f32,
) -> FusedLnShiftQuantCpuOutput {
    let total = batch * seq_len * channels;
    let rows = batch * seq_len;
    assert_eq!(x.len(), total, "x length {} != B*T*C ({total})", x.len());
    assert_eq!(ln_gamma.len(), channels);
    if let Some(beta) = ln_beta {
        assert_eq!(beta.len(), channels);
    }
    assert_eq!(time_mix.len(), channels);

    let mut h_ln = vec![0.0_f32; total];
    let mut x_shifted = vec![0.0_f32; total];
    let mut x_q = vec![0.0_f32; total];
    let mut act_scale = vec![INT8_ACT_EPS / INT8_ACT_QMAX; rows];

    if batch == 0 || seq_len == 0 || channels == 0 {
        return FusedLnShiftQuantCpuOutput {
            h_ln,
            x_shifted,
            x_q,
            act_scale,
        };
    }

    let inv_c = 1.0_f32 / (channels as f32);

    for b in 0..batch {
        for t in 0..seq_len {
            let row = b * seq_len + t;
            let base = row * channels;
            let x_row = &x[base..base + channels];

            let mean = x_row.iter().copied().sum::<f32>() * inv_c;
            let var = x_row
                .iter()
                .map(|&v| {
                    let d = v - mean;
                    d * d
                })
                .sum::<f32>()
                * inv_c;
            let inv_std = 1.0_f32 / (var + ln_eps).sqrt();

            let mut max_abs = 0.0_f32;
            for c in 0..channels {
                let beta_c = ln_beta.map_or(0.0_f32, |bt| bt[c]);
                let h_t = (x_row[c] - mean) * inv_std * ln_gamma[c] + beta_c;
                h_ln[base + c] = h_t;

                let h_prev = if t > 0 { h_ln[base - channels + c] } else { 0.0_f32 };
                let mu = time_mix[c];
                let xs = mu * h_t + (1.0_f32 - mu) * h_prev;
                x_shifted[base + c] = xs;
                max_abs = max_abs.max(xs.abs());
            }

            let alpha = max_abs.max(INT8_ACT_EPS);
            act_scale[row] = alpha / INT8_ACT_QMAX;
            for c in 0..channels {
                let q = ((x_shifted[base + c] * INT8_ACT_QMAX) / alpha)
                    .round()
                    .clamp(-127.0_f32, 127.0_f32);
                x_q[base + c] = q;
            }
        }
    }

    FusedLnShiftQuantCpuOutput {
        h_ln,
        x_shifted,
        x_q,
        act_scale,
    }
}

/// Pure-Rust CPU analytical backward pass for fused `LayerNorm + TokenShift`.
///
/// Accepts `grad_x_shifted [B, T, C]` (e.g. STE gradient wrt `x_shifted`) plus an optional
/// `grad_h_ln_extra [B, T, C]` (for any additional residual or sibling-mix branches consuming `h_ln`).
#[allow(clippy::too_many_arguments)]
pub fn fused_ln_tokenshift_backward_cpu(
    grad_x_shifted: &[f32],
    grad_h_ln_extra: Option<&[f32]>,
    x: &[f32],
    ln_gamma: &[f32],
    ln_beta: Option<&[f32]>,
    time_mix: &[f32],
    batch: usize,
    seq_len: usize,
    channels: usize,
    ln_eps: f32,
) -> FusedLnShiftBackwardCpuOutput {
    let total = batch * seq_len * channels;
    assert_eq!(grad_x_shifted.len(), total);
    if let Some(ge) = grad_h_ln_extra {
        assert_eq!(ge.len(), total);
    }
    assert_eq!(x.len(), total);
    assert_eq!(ln_gamma.len(), channels);
    if let Some(beta) = ln_beta {
        assert_eq!(beta.len(), channels);
    }
    assert_eq!(time_mix.len(), channels);

    let mut grad_x = vec![0.0_f32; total];
    let mut grad_ln_gamma = vec![0.0_f32; channels];
    let mut grad_ln_beta = ln_beta.map(|_| vec![0.0_f32; channels]);
    let mut grad_time_mix = vec![0.0_f32; channels];

    if batch == 0 || seq_len == 0 || channels == 0 {
        return FusedLnShiftBackwardCpuOutput {
            grad_x,
            grad_ln_gamma,
            grad_ln_beta,
            grad_time_mix,
        };
    }

    let inv_c = 1.0_f32 / (channels as f32);
    let mut x_hat_prev = vec![0.0_f32; channels];
    let mut x_hat_curr = vec![0.0_f32; channels];
    let mut dy_hat_buf = vec![0.0_f32; channels];

    for b in 0..batch {
        x_hat_prev.fill(0.0_f32);
        for t in 0..seq_len {
            let row = b * seq_len + t;
            let base = row * channels;
            let x_row = &x[base..base + channels];

            let mean = x_row.iter().copied().sum::<f32>() * inv_c;
            let var = x_row
                .iter()
                .map(|&v| {
                    let d = v - mean;
                    d * d
                })
                .sum::<f32>()
                * inv_c;
            let inv_std = 1.0_f32 / (var + ln_eps).sqrt();

            let mut sum_dy = 0.0_f32;
            let mut sum_dy_xhat = 0.0_f32;

            for c in 0..channels {
                let x_hat = (x_row[c] - mean) * inv_std;
                x_hat_curr[c] = x_hat;

                let g_c = ln_gamma[c];
                let beta_c = ln_beta.map_or(0.0_f32, |bt| bt[c]);
                let h_t = x_hat * g_c + beta_c;
                let h_prev = if t > 0 {
                    x_hat_prev[c] * g_c + beta_c
                } else {
                    0.0_f32
                };

                let g_sh_t = grad_x_shifted[base + c];
                grad_time_mix[c] += g_sh_t * (h_t - h_prev);

                let g_sh_next = if t + 1 < seq_len {
                    grad_x_shifted[base + channels + c]
                } else {
                    0.0_f32
                };
                let g_extra = grad_h_ln_extra.map_or(0.0_f32, |ge| ge[base + c]);
                let mu = time_mix[c];
                let g_h = g_extra + mu * g_sh_t + (1.0_f32 - mu) * g_sh_next;

                grad_ln_gamma[c] += g_h * x_hat;
                if let Some(gb) = &mut grad_ln_beta {
                    gb[c] += g_h;
                }

                let dy_hat = g_h * g_c;
                dy_hat_buf[c] = dy_hat;
                sum_dy += dy_hat;
                sum_dy_xhat += dy_hat * x_hat;
            }

            let mean_dy = sum_dy * inv_c;
            let mean_dy_xhat = sum_dy_xhat * inv_c;
            for c in 0..channels {
                grad_x[base + c] =
                    inv_std * (dy_hat_buf[c] - mean_dy - x_hat_curr[c] * mean_dy_xhat);
            }

            std::mem::swap(&mut x_hat_prev, &mut x_hat_curr);
        }
    }

    FusedLnShiftBackwardCpuOutput {
        grad_x,
        grad_ln_gamma,
        grad_ln_beta,
        grad_time_mix,
    }
}

/// CubeCL 0.11.4 Fused `LayerNorm + TokenShift + Rowwise Int8 AbsMax Quant` Forward Kernel.
///
/// One workgroup (`CUBE_DIM = 256` threads) owns one token row `(b, t)` (`row = b * seq_len + t`):
/// - Computes exact centered FP32 `mean` and `var` for row `(b, t)` (and row `(b, t - 1)` directly
///   from immutable input `x` when `t > 0`, eliminating all inter-workgroup race conditions!).
/// - Writes `h_ln_out [B, T, C]` and `x_shifted_out [B, T, C]` in FP32.
/// - Reduces rowwise `alpha = max(max_c |x_shifted|, INT8_ACT_EPS)` in shared memory, writes
///   `act_scale_out[row] = alpha / 127.0`, and writes symmetric `x_q_out` in `[-127.0, 127.0]`.
#[cube(launch)]
#[allow(clippy::too_many_arguments, clippy::assign_op_pattern)]
pub fn fused_ln_tokenshift_quant_kernel(
    x: &[f32],
    ln_gamma: &[f32],
    ln_beta: &[f32],
    time_mix: &[f32],
    h_ln_out: &mut [f32],
    x_shifted_out: &mut [f32],
    x_q_out: &mut [f32],
    act_scale_out: &mut [f32],
    seq_len: u32,
    channels: u32,
    total_rows: u32,
    ln_eps: f32,
    #[comptime] has_beta: bool,
) {
    let mut shared = Shared::<[f32]>::new_slice(256usize);

    let row = CUBE_POS;
    if row >= total_rows as usize {
        terminate!();
    }

    let tid = UNIT_POS as usize;
    let stride = CUBE_DIM as usize;
    let c_len = channels as usize;
    let seq = seq_len as usize;
    let t = row % seq;
    let base_t = row * c_len;
    let inv_c = f32::new(1.0_f32) / f32::cast_from(channels);

    // 1. Row (b, t) FP32 mean & centered variance
    let mut sum_x = f32::new(0.0_f32);
    for c in range_stepped(tid, c_len, stride) {
        sum_x += x[base_t + c];
    }
    shared[tid] = sum_x;
    sync_cube();
    if tid < 128usize {
        shared[tid] = shared[tid] + shared[tid + 128usize];
    }
    sync_cube();
    if tid < 64usize {
        shared[tid] = shared[tid] + shared[tid + 64usize];
    }
    sync_cube();
    if tid < 32usize {
        shared[tid] = shared[tid] + shared[tid + 32usize];
    }
    sync_cube();
    if tid < 16usize {
        shared[tid] = shared[tid] + shared[tid + 16usize];
    }
    sync_cube();
    if tid < 8usize {
        shared[tid] = shared[tid] + shared[tid + 8usize];
    }
    sync_cube();
    if tid < 4usize {
        shared[tid] = shared[tid] + shared[tid + 4usize];
    }
    sync_cube();
    if tid < 2usize {
        shared[tid] = shared[tid] + shared[tid + 2usize];
    }
    sync_cube();
    if tid < 1usize {
        shared[tid] = shared[tid] + shared[tid + 1usize];
    }
    sync_cube();
    let mean_t = shared[0usize] * inv_c;

    let mut sum_sq = f32::new(0.0_f32);
    for c in range_stepped(tid, c_len, stride) {
        let d = x[base_t + c] - mean_t;
        sum_sq += d * d;
    }
    shared[tid] = sum_sq;
    sync_cube();
    if tid < 128usize {
        shared[tid] = shared[tid] + shared[tid + 128usize];
    }
    sync_cube();
    if tid < 64usize {
        shared[tid] = shared[tid] + shared[tid + 64usize];
    }
    sync_cube();
    if tid < 32usize {
        shared[tid] = shared[tid] + shared[tid + 32usize];
    }
    sync_cube();
    if tid < 16usize {
        shared[tid] = shared[tid] + shared[tid + 16usize];
    }
    sync_cube();
    if tid < 8usize {
        shared[tid] = shared[tid] + shared[tid + 8usize];
    }
    sync_cube();
    if tid < 4usize {
        shared[tid] = shared[tid] + shared[tid + 4usize];
    }
    sync_cube();
    if tid < 2usize {
        shared[tid] = shared[tid] + shared[tid + 2usize];
    }
    sync_cube();
    if tid < 1usize {
        shared[tid] = shared[tid] + shared[tid + 1usize];
    }
    sync_cube();
    let inv_std_t = f32::new(1.0_f32) / (shared[0usize] * inv_c + ln_eps).sqrt();

    // 2. Row (b, t - 1) FP32 mean & centered variance (from read-only `x`, uniform sync_cube)
    let mut sum_prev = f32::new(0.0_f32);
    if t > 0usize {
        let base_prev = base_t - c_len;
        for c in range_stepped(tid, c_len, stride) {
            sum_prev += x[base_prev + c];
        }
    }
    shared[tid] = sum_prev;
    sync_cube();
    if tid < 128usize {
        shared[tid] = shared[tid] + shared[tid + 128usize];
    }
    sync_cube();
    if tid < 64usize {
        shared[tid] = shared[tid] + shared[tid + 64usize];
    }
    sync_cube();
    if tid < 32usize {
        shared[tid] = shared[tid] + shared[tid + 32usize];
    }
    sync_cube();
    if tid < 16usize {
        shared[tid] = shared[tid] + shared[tid + 16usize];
    }
    sync_cube();
    if tid < 8usize {
        shared[tid] = shared[tid] + shared[tid + 8usize];
    }
    sync_cube();
    if tid < 4usize {
        shared[tid] = shared[tid] + shared[tid + 4usize];
    }
    sync_cube();
    if tid < 2usize {
        shared[tid] = shared[tid] + shared[tid + 2usize];
    }
    sync_cube();
    if tid < 1usize {
        shared[tid] = shared[tid] + shared[tid + 1usize];
    }
    sync_cube();
    let mean_prev = shared[0usize] * inv_c;

    let mut sum_sq_prev = f32::new(0.0_f32);
    if t > 0usize {
        let base_prev = base_t - c_len;
        for c in range_stepped(tid, c_len, stride) {
            let d = x[base_prev + c] - mean_prev;
            sum_sq_prev += d * d;
        }
    }
    shared[tid] = sum_sq_prev;
    sync_cube();
    if tid < 128usize {
        shared[tid] = shared[tid] + shared[tid + 128usize];
    }
    sync_cube();
    if tid < 64usize {
        shared[tid] = shared[tid] + shared[tid + 64usize];
    }
    sync_cube();
    if tid < 32usize {
        shared[tid] = shared[tid] + shared[tid + 32usize];
    }
    sync_cube();
    if tid < 16usize {
        shared[tid] = shared[tid] + shared[tid + 16usize];
    }
    sync_cube();
    if tid < 8usize {
        shared[tid] = shared[tid] + shared[tid + 8usize];
    }
    sync_cube();
    if tid < 4usize {
        shared[tid] = shared[tid] + shared[tid + 4usize];
    }
    sync_cube();
    if tid < 2usize {
        shared[tid] = shared[tid] + shared[tid + 2usize];
    }
    sync_cube();
    if tid < 1usize {
        shared[tid] = shared[tid] + shared[tid + 1usize];
    }
    sync_cube();
    let inv_std_prev = f32::new(1.0_f32) / (shared[0usize] * inv_c + ln_eps).sqrt();

    // 3. LayerNorm + TokenShift + local AbsMax
    let one_f = f32::new(1.0_f32);
    let zero_f = f32::new(0.0_f32);
    let mut local_max_abs = zero_f;

    for c in range_stepped(tid, c_len, stride) {
        let g = ln_gamma[c];
        let b_val = if comptime!(has_beta) {
            ln_beta[c]
        } else {
            zero_f
        };
        let h_t = (x[base_t + c] - mean_t) * inv_std_t * g + b_val;
        h_ln_out[base_t + c] = h_t;

        let h_prev = if t > 0usize {
            (x[base_t - c_len + c] - mean_prev) * inv_std_prev * g + b_val
        } else {
            zero_f
        };
        let mu = time_mix[c];
        let xs = mu * h_t + (one_f - mu) * h_prev;
        x_shifted_out[base_t + c] = xs;

        let ax = xs.abs();
        local_max_abs = select(ax > local_max_abs, ax, local_max_abs);
    }

    shared[tid] = local_max_abs;
    sync_cube();
    if tid < 128usize {
        let other = shared[tid + 128usize];
        let curr = shared[tid];
        shared[tid] = select(other > curr, other, curr);
    }
    sync_cube();
    if tid < 64usize {
        let other = shared[tid + 64usize];
        let curr = shared[tid];
        shared[tid] = select(other > curr, other, curr);
    }
    sync_cube();
    if tid < 32usize {
        let other = shared[tid + 32usize];
        let curr = shared[tid];
        shared[tid] = select(other > curr, other, curr);
    }
    sync_cube();
    if tid < 16usize {
        let other = shared[tid + 16usize];
        let curr = shared[tid];
        shared[tid] = select(other > curr, other, curr);
    }
    sync_cube();
    if tid < 8usize {
        let other = shared[tid + 8usize];
        let curr = shared[tid];
        shared[tid] = select(other > curr, other, curr);
    }
    sync_cube();
    if tid < 4usize {
        let other = shared[tid + 4usize];
        let curr = shared[tid];
        shared[tid] = select(other > curr, other, curr);
    }
    sync_cube();
    if tid < 2usize {
        let other = shared[tid + 2usize];
        let curr = shared[tid];
        shared[tid] = select(other > curr, other, curr);
    }
    sync_cube();
    if tid < 1usize {
        let other = shared[1usize];
        let curr = shared[0usize];
        shared[0usize] = select(other > curr, other, curr);
    }
    sync_cube();

    let act_eps = f32::new(1e-5_f32);
    let qmax = f32::new(127.0_f32);
    let neg_qmax = f32::new(-127.0_f32);
    let raw_max = shared[0usize];
    let alpha = select(raw_max > act_eps, raw_max, act_eps);
    if tid == 0usize {
        act_scale_out[row] = alpha / qmax;
    }

    for c in range_stepped(tid, c_len, stride) {
        let xs = x_shifted_out[base_t + c];
        let q = ((xs * qmax) / alpha).round().clamp(neg_qmax, qmax);
        x_q_out[base_t + c] = q;
    }
}

/// CubeCL 0.11.4 Fused `LayerNorm + TokenShift` Analytical Backward Kernel.
///
/// One workgroup (`CUBE_DIM = 256` threads) per row `(b, t)` computes exact `grad_x[b, t, c]`
/// and per-row parameter gradient contributions `grad_gamma_rows`, `grad_beta_rows`, and
/// `grad_time_mix_rows` (`[B * T, C]`, summed across dim 0 on-device).
#[cube(launch)]
#[allow(clippy::too_many_arguments, clippy::assign_op_pattern)]
pub fn fused_ln_tokenshift_backward_kernel(
    grad_x_shifted: &[f32],
    grad_h_ln_extra: &[f32],
    x: &[f32],
    ln_gamma: &[f32],
    ln_beta: &[f32],
    time_mix: &[f32],
    grad_x_out: &mut [f32],
    grad_gamma_rows: &mut [f32],
    grad_beta_rows: &mut [f32],
    grad_time_mix_rows: &mut [f32],
    seq_len: u32,
    channels: u32,
    total_rows: u32,
    ln_eps: f32,
    #[comptime] has_beta: bool,
    #[comptime] has_extra_grad: bool,
) {
    let mut shared_a = Shared::<[f32]>::new_slice(256usize);
    let mut shared_b = Shared::<[f32]>::new_slice(256usize);

    let row = CUBE_POS;
    if row >= total_rows as usize {
        terminate!();
    }

    let tid = UNIT_POS as usize;
    let stride = CUBE_DIM as usize;
    let c_len = channels as usize;
    let seq = seq_len as usize;
    let t = row % seq;
    let base_t = row * c_len;
    let inv_c = f32::new(1.0_f32) / f32::cast_from(channels);

    // 1. Means of row t and row t - 1 simultaneously in shared_a and shared_b
    let mut sum_t = f32::new(0.0_f32);
    let mut sum_prev = f32::new(0.0_f32);
    for c in range_stepped(tid, c_len, stride) {
        sum_t += x[base_t + c];
        if t > 0usize {
            sum_prev += x[base_t - c_len + c];
        }
    }
    shared_a[tid] = sum_t;
    shared_b[tid] = sum_prev;
    sync_cube();
    if tid < 128usize {
        shared_a[tid] = shared_a[tid] + shared_a[tid + 128usize];
        shared_b[tid] = shared_b[tid] + shared_b[tid + 128usize];
    }
    sync_cube();
    if tid < 64usize {
        shared_a[tid] = shared_a[tid] + shared_a[tid + 64usize];
        shared_b[tid] = shared_b[tid] + shared_b[tid + 64usize];
    }
    sync_cube();
    if tid < 32usize {
        shared_a[tid] = shared_a[tid] + shared_a[tid + 32usize];
        shared_b[tid] = shared_b[tid] + shared_b[tid + 32usize];
    }
    sync_cube();
    if tid < 16usize {
        shared_a[tid] = shared_a[tid] + shared_a[tid + 16usize];
        shared_b[tid] = shared_b[tid] + shared_b[tid + 16usize];
    }
    sync_cube();
    if tid < 8usize {
        shared_a[tid] = shared_a[tid] + shared_a[tid + 8usize];
        shared_b[tid] = shared_b[tid] + shared_b[tid + 8usize];
    }
    sync_cube();
    if tid < 4usize {
        shared_a[tid] = shared_a[tid] + shared_a[tid + 4usize];
        shared_b[tid] = shared_b[tid] + shared_b[tid + 4usize];
    }
    sync_cube();
    if tid < 2usize {
        shared_a[tid] = shared_a[tid] + shared_a[tid + 2usize];
        shared_b[tid] = shared_b[tid] + shared_b[tid + 2usize];
    }
    sync_cube();
    if tid < 1usize {
        shared_a[0usize] = shared_a[0usize] + shared_a[1usize];
        shared_b[0usize] = shared_b[0usize] + shared_b[1usize];
    }
    sync_cube();
    let mean_t = shared_a[0usize] * inv_c;
    let mean_prev = shared_b[0usize] * inv_c;

    // 2. Variances of row t and row t - 1 simultaneously
    let mut sq_t = f32::new(0.0_f32);
    let mut sq_prev = f32::new(0.0_f32);
    for c in range_stepped(tid, c_len, stride) {
        let dt = x[base_t + c] - mean_t;
        sq_t += dt * dt;
        if t > 0usize {
            let dp = x[base_t - c_len + c] - mean_prev;
            sq_prev += dp * dp;
        }
    }
    shared_a[tid] = sq_t;
    shared_b[tid] = sq_prev;
    sync_cube();
    if tid < 128usize {
        shared_a[tid] = shared_a[tid] + shared_a[tid + 128usize];
        shared_b[tid] = shared_b[tid] + shared_b[tid + 128usize];
    }
    sync_cube();
    if tid < 64usize {
        shared_a[tid] = shared_a[tid] + shared_a[tid + 64usize];
        shared_b[tid] = shared_b[tid] + shared_b[tid + 64usize];
    }
    sync_cube();
    if tid < 32usize {
        shared_a[tid] = shared_a[tid] + shared_a[tid + 32usize];
        shared_b[tid] = shared_b[tid] + shared_b[tid + 32usize];
    }
    sync_cube();
    if tid < 16usize {
        shared_a[tid] = shared_a[tid] + shared_a[tid + 16usize];
        shared_b[tid] = shared_b[tid] + shared_b[tid + 16usize];
    }
    sync_cube();
    if tid < 8usize {
        shared_a[tid] = shared_a[tid] + shared_a[tid + 8usize];
        shared_b[tid] = shared_b[tid] + shared_b[tid + 8usize];
    }
    sync_cube();
    if tid < 4usize {
        shared_a[tid] = shared_a[tid] + shared_a[tid + 4usize];
        shared_b[tid] = shared_b[tid] + shared_b[tid + 4usize];
    }
    sync_cube();
    if tid < 2usize {
        shared_a[tid] = shared_a[tid] + shared_a[tid + 2usize];
        shared_b[tid] = shared_b[tid] + shared_b[tid + 2usize];
    }
    sync_cube();
    if tid < 1usize {
        shared_a[0usize] = shared_a[0usize] + shared_a[1usize];
        shared_b[0usize] = shared_b[0usize] + shared_b[1usize];
    }
    sync_cube();
    let one_f = f32::new(1.0_f32);
    let zero_f = f32::new(0.0_f32);
    let inv_std_t = one_f / (shared_a[0usize] * inv_c + ln_eps).sqrt();
    let inv_std_prev = one_f / (shared_b[0usize] * inv_c + ln_eps).sqrt();

    // 3. Per-row parameter grads + dy_hat reductions
    let mut sum_dy = zero_f;
    let mut sum_dy_xhat = zero_f;

    for c in range_stepped(tid, c_len, stride) {
        let g_c = ln_gamma[c];
        let beta_c = if comptime!(has_beta) {
            ln_beta[c]
        } else {
            zero_f
        };
        let x_hat = (x[base_t + c] - mean_t) * inv_std_t;
        let h_t = x_hat * g_c + beta_c;
        let h_prev = if t > 0usize {
            (x[base_t - c_len + c] - mean_prev) * inv_std_prev * g_c + beta_c
        } else {
            zero_f
        };

        let g_sh_t = grad_x_shifted[base_t + c];
        grad_time_mix_rows[base_t + c] = g_sh_t * (h_t - h_prev);

        let g_sh_next = if t + 1usize < seq {
            grad_x_shifted[base_t + c_len + c]
        } else {
            zero_f
        };
        let g_extra = if comptime!(has_extra_grad) {
            grad_h_ln_extra[base_t + c]
        } else {
            zero_f
        };
        let mu = time_mix[c];
        let g_h = g_extra + mu * g_sh_t + (one_f - mu) * g_sh_next;

        grad_gamma_rows[base_t + c] = g_h * x_hat;
        if comptime!(has_beta) {
            grad_beta_rows[base_t + c] = g_h;
        }

        let dy_hat = g_h * g_c;
        sum_dy += dy_hat;
        sum_dy_xhat += dy_hat * x_hat;
    }

    shared_a[tid] = sum_dy;
    shared_b[tid] = sum_dy_xhat;
    sync_cube();
    if tid < 128usize {
        shared_a[tid] = shared_a[tid] + shared_a[tid + 128usize];
        shared_b[tid] = shared_b[tid] + shared_b[tid + 128usize];
    }
    sync_cube();
    if tid < 64usize {
        shared_a[tid] = shared_a[tid] + shared_a[tid + 64usize];
        shared_b[tid] = shared_b[tid] + shared_b[tid + 64usize];
    }
    sync_cube();
    if tid < 32usize {
        shared_a[tid] = shared_a[tid] + shared_a[tid + 32usize];
        shared_b[tid] = shared_b[tid] + shared_b[tid + 32usize];
    }
    sync_cube();
    if tid < 16usize {
        shared_a[tid] = shared_a[tid] + shared_a[tid + 16usize];
        shared_b[tid] = shared_b[tid] + shared_b[tid + 16usize];
    }
    sync_cube();
    if tid < 8usize {
        shared_a[tid] = shared_a[tid] + shared_a[tid + 8usize];
        shared_b[tid] = shared_b[tid] + shared_b[tid + 8usize];
    }
    sync_cube();
    if tid < 4usize {
        shared_a[tid] = shared_a[tid] + shared_a[tid + 4usize];
        shared_b[tid] = shared_b[tid] + shared_b[tid + 4usize];
    }
    sync_cube();
    if tid < 2usize {
        shared_a[tid] = shared_a[tid] + shared_a[tid + 2usize];
        shared_b[tid] = shared_b[tid] + shared_b[tid + 2usize];
    }
    sync_cube();
    if tid < 1usize {
        shared_a[0usize] = shared_a[0usize] + shared_a[1usize];
        shared_b[0usize] = shared_b[0usize] + shared_b[1usize];
    }
    sync_cube();

    let mean_dy = shared_a[0usize] * inv_c;
    let mean_dy_xhat = shared_b[0usize] * inv_c;

    // 4. Write exact LayerNorm grad_x
    for c in range_stepped(tid, c_len, stride) {
        let g_c = ln_gamma[c];
        let x_hat = (x[base_t + c] - mean_t) * inv_std_t;
        let g_sh_t = grad_x_shifted[base_t + c];
        let g_sh_next = if t + 1usize < seq {
            grad_x_shifted[base_t + c_len + c]
        } else {
            zero_f
        };
        let g_extra = if comptime!(has_extra_grad) {
            grad_h_ln_extra[base_t + c]
        } else {
            zero_f
        };
        let mu = time_mix[c];
        let g_h = g_extra + mu * g_sh_t + (one_f - mu) * g_sh_next;
        let dy_hat = g_h * g_c;
        grad_x_out[base_t + c] = inv_std_t * (dy_hat - mean_dy - x_hat * mean_dy_xhat);
    }
}

/// Launches the fused CubeCL `LayerNorm + TokenShift + Rowwise Int8 Quant` forward kernel.
#[allow(clippy::too_many_arguments)]
pub fn launch_fused_ln_tokenshift_quant_forward(
    client: &Client,
    x_f32: Handle,
    ln_gamma_f32: Handle,
    ln_beta_f32: Option<Handle>,
    time_mix_f32: Handle,
    batch: usize,
    seq_len: usize,
    channels: usize,
    ln_eps: f32,
) -> FusedLnShiftQuantGpuHandles {
    let total_elems = batch * seq_len * channels;
    let total_rows = batch * seq_len;
    let h_ln_f32 = client.empty(total_elems.max(1) * size_of::<f32>());
    let x_shifted_f32 = client.empty(total_elems.max(1) * size_of::<f32>());
    let x_q_f32 = client.empty(total_elems.max(1) * size_of::<f32>());
    let act_scale_f32 = client.empty(total_rows.max(1) * size_of::<f32>());

    if batch == 0 || seq_len == 0 || channels == 0 {
        return FusedLnShiftQuantGpuHandles {
            h_ln_f32,
            x_shifted_f32,
            x_q_f32,
            act_scale_f32,
        };
    }

    let has_beta = ln_beta_f32.is_some();
    let beta_handle = ln_beta_f32.unwrap_or_else(|| ln_gamma_f32.clone());
    let cube_dim = CubeDim::new_1d(256);
    let cube_count = cube_count_for_threads(total_rows * 256, 256);

    fused_ln_tokenshift_quant_kernel::launch(
        client,
        cube_count,
        cube_dim,
        unsafe { BufferArg::from_raw_parts(x_f32, total_elems) },
        unsafe { BufferArg::from_raw_parts(ln_gamma_f32, channels) },
        unsafe { BufferArg::from_raw_parts(beta_handle, channels) },
        unsafe { BufferArg::from_raw_parts(time_mix_f32, channels) },
        unsafe { BufferArg::from_raw_parts(h_ln_f32.clone(), total_elems) },
        unsafe { BufferArg::from_raw_parts(x_shifted_f32.clone(), total_elems) },
        unsafe { BufferArg::from_raw_parts(x_q_f32.clone(), total_elems) },
        unsafe { BufferArg::from_raw_parts(act_scale_f32.clone(), total_rows) },
        seq_len as u32,
        channels as u32,
        total_rows as u32,
        ln_eps,
        has_beta,
    );

    FusedLnShiftQuantGpuHandles {
        h_ln_f32,
        x_shifted_f32,
        x_q_f32,
        act_scale_f32,
    }
}

/// Launches the fused CubeCL `LayerNorm + TokenShift` backward kernel.
#[allow(clippy::too_many_arguments)]
pub fn launch_fused_ln_tokenshift_backward(
    client: &Client,
    grad_x_shifted_f32: Handle,
    grad_h_ln_extra_f32: Option<Handle>,
    x_f32: Handle,
    ln_gamma_f32: Handle,
    ln_beta_f32: Option<Handle>,
    time_mix_f32: Handle,
    batch: usize,
    seq_len: usize,
    channels: usize,
    ln_eps: f32,
) -> FusedLnShiftBackwardGpuHandles {
    let total_elems = batch * seq_len * channels;
    let total_rows = batch * seq_len;
    let grad_x_f32 = client.empty(total_elems.max(1) * size_of::<f32>());
    let grad_gamma_rows_f32 = client.empty(total_elems.max(1) * size_of::<f32>());
    let has_beta = ln_beta_f32.is_some();
    let grad_beta_rows_f32 = if has_beta {
        Some(client.empty(total_elems.max(1) * size_of::<f32>()))
    } else {
        None
    };
    let grad_time_mix_rows_f32 = client.empty(total_elems.max(1) * size_of::<f32>());

    if batch == 0 || seq_len == 0 || channels == 0 {
        return FusedLnShiftBackwardGpuHandles {
            grad_x_f32,
            grad_gamma_rows_f32,
            grad_beta_rows_f32,
            grad_time_mix_rows_f32,
        };
    }

    let has_extra_grad = grad_h_ln_extra_f32.is_some();
    let extra_handle = grad_h_ln_extra_f32.unwrap_or_else(|| grad_x_shifted_f32.clone());
    let beta_in_handle = ln_beta_f32.unwrap_or_else(|| ln_gamma_f32.clone());
    let (beta_out_handle, beta_out_len) = match &grad_beta_rows_f32 {
        Some(h) => (h.clone(), total_elems),
        None => (grad_gamma_rows_f32.clone(), 1usize),
    };

    let cube_dim = CubeDim::new_1d(256);
    let cube_count = cube_count_for_threads(total_rows * 256, 256);

    fused_ln_tokenshift_backward_kernel::launch(
        client,
        cube_count,
        cube_dim,
        unsafe { BufferArg::from_raw_parts(grad_x_shifted_f32, total_elems) },
        unsafe { BufferArg::from_raw_parts(extra_handle, total_elems) },
        unsafe { BufferArg::from_raw_parts(x_f32, total_elems) },
        unsafe { BufferArg::from_raw_parts(ln_gamma_f32, channels) },
        unsafe { BufferArg::from_raw_parts(beta_in_handle, channels) },
        unsafe { BufferArg::from_raw_parts(time_mix_f32, channels) },
        unsafe { BufferArg::from_raw_parts(grad_x_f32.clone(), total_elems) },
        unsafe { BufferArg::from_raw_parts(grad_gamma_rows_f32.clone(), total_elems) },
        unsafe { BufferArg::from_raw_parts(beta_out_handle, beta_out_len) },
        unsafe { BufferArg::from_raw_parts(grad_time_mix_rows_f32.clone(), total_elems) },
        seq_len as u32,
        channels as u32,
        total_rows as u32,
        ln_eps,
        has_beta,
        has_extra_grad,
    );

    FusedLnShiftBackwardGpuHandles {
        grad_x_f32,
        grad_gamma_rows_f32,
        grad_beta_rows_f32,
        grad_time_mix_rows_f32,
    }
}

// ============================================================================
// Pillar 5 — Fused FP32 AdamW & Blockwise 8-bit AdamW (`OPTIM_8BIT_BLOCK_SIZE = 128`)
// ============================================================================

#[inline]
fn adamw_bias_corrections(beta1: f32, beta2: f32, step: u64) -> (f32, f32) {
    assert!(step >= 1, "AdamW step must be >= 1, got 0");
    let t = step as f64;
    let bc1 = (1.0_f64 - (beta1 as f64).powf(t)).max(1e-30) as f32;
    let bc2 = (1.0_f64 - (beta2 as f64).powf(t)).max(1e-30) as f32;
    (bc1, bc2)
}

/// Pure-Rust single-pass FP32 decoupled AdamW step in-place on slices.
#[allow(clippy::too_many_arguments)]
pub fn fused_adamw_step_cpu(
    weight: &mut [f32],
    grad: &[f32],
    m: &mut [f32],
    v: &mut [f32],
    lr: f32,
    beta1: f32,
    beta2: f32,
    eps: f32,
    weight_decay: f32,
    step: u64,
) {
    let n = weight.len();
    assert_eq!(grad.len(), n);
    assert_eq!(m.len(), n);
    assert_eq!(v.len(), n);
    if n == 0 {
        let _ = adamw_bias_corrections(beta1, beta2, step);
        return;
    }

    let (bc1, bc2) = adamw_bias_corrections(beta1, beta2, step);
    let decay_factor = 1.0_f32 - lr * weight_decay;
    let one_minus_b1 = 1.0_f32 - beta1;
    let one_minus_b2 = 1.0_f32 - beta2;
    let inv_bc1 = 1.0_f32 / bc1;
    let inv_bc2 = 1.0_f32 / bc2;

    for i in 0..n {
        let g = grad[i];
        let m_new = beta1 * m[i] + one_minus_b1 * g;
        let v_new = beta2 * v[i] + one_minus_b2 * (g * g);
        m[i] = m_new;
        v[i] = v_new;

        let m_hat = m_new * inv_bc1;
        let v_hat = v_new * inv_bc2;
        let w_decayed = weight[i] * decay_factor;
        weight[i] = w_decayed - lr * m_hat / (v_hat.sqrt() + eps);
    }
}

/// Vectorized CubeCL 0.11.4 single-pass Fused FP32 Decoupled AdamW Kernel.
#[cube(launch)]
#[allow(clippy::too_many_arguments, clippy::assign_op_pattern)]
pub fn fused_adamw_fp32_kernel<N: Size>(
    weight: &[Vector<f32, N>],
    grad: &[Vector<f32, N>],
    m_in: &[Vector<f32, N>],
    v_in: &[Vector<f32, N>],
    weight_out: &mut [Vector<f32, N>],
    m_out: &mut [Vector<f32, N>],
    v_out: &mut [Vector<f32, N>],
    total_vec_elems: u32,
    lr: f32,
    beta1: f32,
    beta2: f32,
    eps: f32,
    decay_factor: f32,
    inv_bc1: f32,
    inv_bc2: f32,
) {
    let idx = ABSOLUTE_POS;
    if idx >= total_vec_elems as usize {
        terminate!();
    }

    let one = f32::new(1.0_f32);
    let b1_v = Vector::<f32, N>::new(beta1);
    let om_b1_v = Vector::<f32, N>::new(one - beta1);
    let b2_v = Vector::<f32, N>::new(beta2);
    let om_b2_v = Vector::<f32, N>::new(one - beta2);
    let lr_v = Vector::<f32, N>::new(lr);
    let eps_v = Vector::<f32, N>::new(eps);
    let decay_v = Vector::<f32, N>::new(decay_factor);
    let inv_bc1_v = Vector::<f32, N>::new(inv_bc1);
    let inv_bc2_v = Vector::<f32, N>::new(inv_bc2);

    let w = weight[idx];
    let g = grad[idx];
    let m_new = b1_v * m_in[idx] + om_b1_v * g;
    let v_new = b2_v * v_in[idx] + om_b2_v * (g * g);

    let m_hat = m_new * inv_bc1_v;
    let v_hat = v_new * inv_bc2_v;

    let mut denom = Vector::<f32, N>::new(f32::new(0.0_f32));
    #[unroll]
    for lane in 0..N::value() {
        denom.insert(lane, v_hat.extract(lane).sqrt());
    }
    denom = denom + eps_v;

    let w_new = w * decay_v - lr_v * (m_hat / denom);
    weight_out[idx] = w_new;
    m_out[idx] = m_new;
    v_out[idx] = v_new;
}

/// Launches the fused FP32 AdamW CubeCL kernel on GPU buffer handles, returning
/// `(weight_new, m_new, v_new)`.
#[allow(clippy::too_many_arguments)]
pub fn launch_fused_adamw_fp32(
    client: &Client,
    weight_f32: Handle,
    grad_f32: Handle,
    m_f32: Handle,
    v_f32: Handle,
    numel: usize,
    lr: f32,
    beta1: f32,
    beta2: f32,
    eps: f32,
    weight_decay: f32,
    step: u64,
) -> (Handle, Handle, Handle) {
    let (bc1, bc2) = adamw_bias_corrections(beta1, beta2, step);
    let alloc = numel.max(1) * size_of::<f32>();
    let weight_out = client.empty(alloc);
    let m_out = client.empty(alloc);
    let v_out = client.empty(alloc);
    if numel == 0 {
        return (weight_out, m_out, v_out);
    }

    let vec_size = if numel.is_multiple_of(4) {
        4
    } else if numel.is_multiple_of(2) {
        2
    } else {
        1
    };
    let total_vec = numel / vec_size;
    let cube_dim = CubeDim::new_1d(256);
    let cube_count = cube_count_for_threads(total_vec, 256);

    let decay_factor = 1.0_f32 - lr * weight_decay;
    let inv_bc1 = 1.0_f32 / bc1;
    let inv_bc2 = 1.0_f32 / bc2;

    fused_adamw_fp32_kernel::launch(
        client,
        cube_count,
        cube_dim,
        vec_size,
        unsafe { BufferArg::from_raw_parts(weight_f32, total_vec) },
        unsafe { BufferArg::from_raw_parts(grad_f32, total_vec) },
        unsafe { BufferArg::from_raw_parts(m_f32, total_vec) },
        unsafe { BufferArg::from_raw_parts(v_f32, total_vec) },
        unsafe { BufferArg::from_raw_parts(weight_out.clone(), total_vec) },
        unsafe { BufferArg::from_raw_parts(m_out.clone(), total_vec) },
        unsafe { BufferArg::from_raw_parts(v_out.clone(), total_vec) },
        total_vec as u32,
        lr,
        beta1,
        beta2,
        eps,
        decay_factor,
        inv_bc1,
        inv_bc2,
    );

    (weight_out, m_out, v_out)
}

/// Zero-fills a `u32` GPU buffer in-place without allocating host slices.
#[cube(launch)]
pub fn zero_fill_u32_kernel(buf: &mut [u32], len: u32) {
    let idx = ABSOLUTE_POS;
    if idx >= len as usize {
        terminate!();
    }
    buf[idx] = 0u32;
}

/// Copies a `u32` GPU buffer on-device (used when `Blockwise8BitAdamWState` is deep-cloned on GPU).
#[cube(launch)]
pub fn copy_u32_kernel(src: &[u32], dst: &mut [u32], len: u32) {
    let idx = ABSOLUTE_POS;
    if idx >= len as usize {
        terminate!();
    }
    dst[idx] = src[idx];
}

/// CubeCL 0.11.4 Fused Blockwise 8-bit AdamW Kernel (`1 workgroup = 128 threads = 1 block`).
///
/// - Unpacks 4× `i8` (`m_packed`) and 4× `u8` (`v_packed`, storing `sqrt(v)`) in registers.
/// - Updates `(m_new, v_new)` and **100% FP32 master `weight`** in FP32 registers.
/// - Reduces blockwise `max(|m_new|)` and `max(sqrt(v_new))` across all 128 threads in shared memory.
/// - Writes back updated FP32 `scale_m[b]`, `scale_v[b]` and coalesced 32-word `m_packed` / `v_packed`
///   with zero host synchronization and zero subnormal scale overflow.
#[cube(launch)]
#[allow(clippy::too_many_arguments)]
pub fn fused_adamw_8bit_kernel(
    weight_in: &[f32],
    grad_in: &[f32],
    weight_out: &mut [f32],
    m_packed: &mut [u32],
    v_packed: &mut [u32],
    scale_m: &mut [f32],
    scale_v: &mut [f32],
    numel: u32,
    num_blocks: u32,
    lr: f32,
    beta1: f32,
    beta2: f32,
    eps: f32,
    decay_factor: f32,
    inv_bc1: f32,
    inv_bc2: f32,
) {
    let mut shared_abs_m = Shared::<[f32]>::new_slice(128usize);
    let mut shared_sqrt_v = Shared::<[f32]>::new_slice(128usize);
    let mut shared_m_bytes = Shared::<[u32]>::new_slice(128usize);
    let mut shared_v_bytes = Shared::<[u32]>::new_slice(128usize);

    let block_idx = CUBE_POS;
    if block_idx >= num_blocks as usize {
        terminate!();
    }

    let tid = UNIT_POS as usize; // 0..128
    let elem_idx = block_idx * 128usize + tid;
    let total = numel as usize;

    let word_idx = block_idx * 32usize + (tid / 4usize);
    let shift = u32::cast_from((tid % 4usize) * 8usize);

    let m_word = m_packed[word_idx];
    let m_byte = (m_word >> shift) & 0xFFu32;
    let m_signed = select(
        m_byte >= 128u32,
        i32::cast_from(m_byte) - i32::new(256),
        i32::cast_from(m_byte),
    );
    let m_old = f32::cast_from(m_signed) * scale_m[block_idx];

    let v_word = v_packed[word_idx];
    let v_u8 = (v_word >> shift) & 0xFFu32;
    let sqrt_v_old = f32::cast_from(v_u8) * scale_v[block_idx];
    let v_old = sqrt_v_old * sqrt_v_old;

    let zero_f = f32::new(0.0_f32);
    let one_f = f32::new(1.0_f32);

    let mut m_new = zero_f;
    let mut sqrt_v_new = zero_f;

    if elem_idx < total {
        let w = weight_in[elem_idx];
        let g = grad_in[elem_idx];
        m_new = beta1 * m_old + (one_f - beta1) * g;
        let v_raw = beta2 * v_old + (one_f - beta2) * (g * g);
        let v_new = select(v_raw > zero_f, v_raw, zero_f);
        sqrt_v_new = v_new.sqrt();

        let m_hat = m_new * inv_bc1;
        let v_hat = v_new * inv_bc2;
        let w_new = w * decay_factor - lr * (m_hat / (v_hat.sqrt() + eps));
        weight_out[elem_idx] = w_new;
    }

    shared_abs_m[tid] = m_new.abs();
    shared_sqrt_v[tid] = sqrt_v_new;
    sync_cube();

    if tid < 64usize {
        let om = shared_abs_m[tid + 64usize];
        let cm = shared_abs_m[tid];
        shared_abs_m[tid] = select(om > cm, om, cm);
        let ov = shared_sqrt_v[tid + 64usize];
        let cv = shared_sqrt_v[tid];
        shared_sqrt_v[tid] = select(ov > cv, ov, cv);
    }
    sync_cube();
    if tid < 32usize {
        let om = shared_abs_m[tid + 32usize];
        let cm = shared_abs_m[tid];
        shared_abs_m[tid] = select(om > cm, om, cm);
        let ov = shared_sqrt_v[tid + 32usize];
        let cv = shared_sqrt_v[tid];
        shared_sqrt_v[tid] = select(ov > cv, ov, cv);
    }
    sync_cube();
    if tid < 16usize {
        let om = shared_abs_m[tid + 16usize];
        let cm = shared_abs_m[tid];
        shared_abs_m[tid] = select(om > cm, om, cm);
        let ov = shared_sqrt_v[tid + 16usize];
        let cv = shared_sqrt_v[tid];
        shared_sqrt_v[tid] = select(ov > cv, ov, cv);
    }
    sync_cube();
    if tid < 8usize {
        let om = shared_abs_m[tid + 8usize];
        let cm = shared_abs_m[tid];
        shared_abs_m[tid] = select(om > cm, om, cm);
        let ov = shared_sqrt_v[tid + 8usize];
        let cv = shared_sqrt_v[tid];
        shared_sqrt_v[tid] = select(ov > cv, ov, cv);
    }
    sync_cube();
    if tid < 4usize {
        let om = shared_abs_m[tid + 4usize];
        let cm = shared_abs_m[tid];
        shared_abs_m[tid] = select(om > cm, om, cm);
        let ov = shared_sqrt_v[tid + 4usize];
        let cv = shared_sqrt_v[tid];
        shared_sqrt_v[tid] = select(ov > cv, ov, cv);
    }
    sync_cube();
    if tid < 2usize {
        let om = shared_abs_m[tid + 2usize];
        let cm = shared_abs_m[tid];
        shared_abs_m[tid] = select(om > cm, om, cm);
        let ov = shared_sqrt_v[tid + 2usize];
        let cv = shared_sqrt_v[tid];
        shared_sqrt_v[tid] = select(ov > cv, ov, cv);
    }
    sync_cube();
    if tid < 1usize {
        let om = shared_abs_m[1usize];
        let cm = shared_abs_m[0usize];
        shared_abs_m[0usize] = select(om > cm, om, cm);
        let ov = shared_sqrt_v[1usize];
        let cv = shared_sqrt_v[0usize];
        shared_sqrt_v[0usize] = select(ov > cv, ov, cv);
    }
    sync_cube();

    let max_abs_m = shared_abs_m[0usize];
    let max_sqrt_v = shared_sqrt_v[0usize];
    let q127 = f32::new(127.0_f32);
    let neg_q127 = f32::new(-127.0_f32);
    let q255 = f32::new(255.0_f32);

    if tid == 0usize {
        scale_m[block_idx] = max_abs_m / q127;
        scale_v[block_idx] = max_sqrt_v / q255;
    }

    let q_m_i32 = if max_abs_m > zero_f {
        i32::cast_from(((m_new / max_abs_m) * q127).round().clamp(neg_q127, q127))
    } else {
        i32::new(0)
    };
    let q_v_u32 = if max_sqrt_v > zero_f {
        u32::cast_from(((sqrt_v_new / max_sqrt_v) * q255).round().clamp(zero_f, q255))
    } else {
        0u32
    };

    let m_byte_new = select(
        q_m_i32 < i32::new(0),
        u32::cast_from(q_m_i32 + i32::new(256)),
        u32::cast_from(q_m_i32),
    ) & 0xFFu32;

    shared_m_bytes[tid] = m_byte_new;
    shared_v_bytes[tid] = q_v_u32 & 0xFFu32;
    sync_cube();

    if tid < 32usize {
        let base4 = tid * 4usize;
        let pm = shared_m_bytes[base4]
            | (shared_m_bytes[base4 + 1usize] << 8u32)
            | (shared_m_bytes[base4 + 2usize] << 16u32)
            | (shared_m_bytes[base4 + 3usize] << 24u32);
        let pv = shared_v_bytes[base4]
            | (shared_v_bytes[base4 + 1usize] << 8u32)
            | (shared_v_bytes[base4 + 2usize] << 16u32)
            | (shared_v_bytes[base4 + 3usize] << 24u32);
        let dst_word = block_idx * 32usize + tid;
        m_packed[dst_word] = pm;
        v_packed[dst_word] = pv;
    }
}

#[cfg(feature = "cpu")]
#[derive(Clone, Debug)]
struct Cpu8BitStorage {
    m_i8: Vec<i8>,
    scale_m: Vec<f32>,
    v_sqrt_u8: Vec<u8>,
    scale_v: Vec<f32>,
}

#[cfg(any(feature = "cuda", feature = "vulkan", feature = "metal"))]
struct Gpu8BitStorage {
    client: Client,
    m_packed: Handle,
    v_packed: Handle,
    scale_m: Handle,
    scale_v: Handle,
    num_blocks: usize,
}

#[cfg(any(feature = "cuda", feature = "vulkan", feature = "metal"))]
impl std::fmt::Debug for Gpu8BitStorage {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("Gpu8BitStorage")
            .field("num_blocks", &self.num_blocks)
            .finish()
    }
}

#[cfg(any(feature = "cuda", feature = "vulkan", feature = "metal"))]
impl Clone for Gpu8BitStorage {
    fn clone(&self) -> Self {
        if self.num_blocks == 0 {
            let dummy = self.client.empty(size_of::<u32>());
            return Self {
                client: self.client.clone(),
                m_packed: dummy.clone(),
                v_packed: dummy.clone(),
                scale_m: dummy.clone(),
                scale_v: dummy,
                num_blocks: 0,
            };
        }
        let packed_words = self.num_blocks * 32;
        let scale_words = self.num_blocks;
        let m_dst = self.client.empty(packed_words * size_of::<u32>());
        let v_dst = self.client.empty(packed_words * size_of::<u32>());
        let sm_dst = self.client.empty(scale_words * size_of::<u32>());
        let sv_dst = self.client.empty(scale_words * size_of::<u32>());

        let copy_words = |src: Handle, dst: Handle, words: usize| {
            let dim = CubeDim::new_1d(256);
            let cnt = cube_count_for_threads(words, 256);
            copy_u32_kernel::launch(
                &self.client,
                cnt,
                dim,
                unsafe { BufferArg::from_raw_parts(src, words) },
                unsafe { BufferArg::from_raw_parts(dst, words) },
                words as u32,
            );
        };
        copy_words(self.m_packed.clone(), m_dst.clone(), packed_words);
        copy_words(self.v_packed.clone(), v_dst.clone(), packed_words);
        copy_words(self.scale_m.clone(), sm_dst.clone(), scale_words);
        copy_words(self.scale_v.clone(), sv_dst.clone(), scale_words);

        Self {
            client: self.client.clone(),
            m_packed: m_dst,
            v_packed: v_dst,
            scale_m: sm_dst,
            scale_v: sv_dst,
            num_blocks: self.num_blocks,
        }
    }
}

#[derive(Clone, Debug)]
enum AdamW8BitStorage {
    Empty,
    #[cfg(feature = "cpu")]
    Cpu(Cpu8BitStorage),
    #[cfg(any(feature = "cuda", feature = "vulkan", feature = "metal"))]
    Gpu(Box<Gpu8BitStorage>),
}

/// Device-resident 128-element Blockwise 8-bit AdamW optimizer moment state (`--optim-8bit`).
///
/// Stores:
/// - First moment `m`: symmetric `i8` in `[-127, 127]` + 1 FP32 `scale_m` per 128 elements.
/// - Second moment `sqrt(v)`: unsigned `u8` in `[0, 255]` + 1 FP32 `scale_v` per 128 elements
///   (`sqrt_v = u8_val as f32 * scale_v`, `v = sqrt_v * sqrt_v`, maximizing low-variance resolution).
/// - Memory footprint: `ceil(numel / 128) * 264` bytes (`2.0625 B/param` vs `8.0 B/param` for FP32 AdamW).
#[derive(Clone, Debug)]
pub struct Blockwise8BitAdamWState {
    numel: usize,
    num_blocks: usize,
    storage: AdamW8BitStorage,
}

impl Blockwise8BitAdamWState {
    /// Allocates a zero-initialized [`Blockwise8BitAdamWState`] for `numel` parameters on `device`
    /// without host-to-device bulk transfers.
    pub fn zeros(numel: usize, device: &burn::prelude::Device) -> Self {
        let num_blocks = numel.div_ceil(OPTIM_8BIT_BLOCK_SIZE);
        if numel == 0 {
            return Self {
                numel: 0,
                num_blocks: 0,
                storage: AdamW8BitStorage::Empty,
            };
        }
        let storage = burn_bridge::init_8bit_adamw_storage(numel, num_blocks, device);
        Self {
            numel,
            num_blocks,
            storage,
        }
    }

    /// Returns the total byte footprint of the quantized optimizer state
    /// (`ceil(numel / 128) * (128 + 128 + 4 + 4)` = `2.0625 * numel` bytes for 128-aligned tensors).
    #[inline]
    pub fn state_bytes(&self) -> usize {
        if self.numel == 0 {
            0
        } else {
            self.num_blocks * (2 * OPTIM_8BIT_BLOCK_SIZE + 2 * size_of::<f32>())
        }
    }

    /// Returns the number of scalar parameter elements tracked by this state.
    #[inline]
    pub fn numel(&self) -> usize {
        self.numel
    }

    /// Returns the number of 128-element quantization blocks (`numel.div_ceil(128)`).
    #[inline]
    pub fn num_blocks(&self) -> usize {
        self.num_blocks
    }
}

#[cfg(feature = "cpu")]
#[allow(clippy::too_many_arguments)]
fn step_adamw_8bit_cpu(
    weight: &[f32],
    grad: &[f32],
    st: &mut Cpu8BitStorage,
    numel: usize,
    num_blocks: usize,
    lr: f32,
    beta1: f32,
    beta2: f32,
    eps: f32,
    weight_decay: f32,
    step: u64,
) -> Vec<f32> {
    assert_eq!(weight.len(), numel);
    assert_eq!(grad.len(), numel);
    let (bc1, bc2) = adamw_bias_corrections(beta1, beta2, step);
    let decay_factor = 1.0_f32 - lr * weight_decay;
    let one_minus_b1 = 1.0_f32 - beta1;
    let one_minus_b2 = 1.0_f32 - beta2;
    let inv_bc1 = 1.0_f32 / bc1;
    let inv_bc2 = 1.0_f32 / bc2;

    let mut weight_out = vec![0.0_f32; numel];
    let mut block_m = [0.0_f32; OPTIM_8BIT_BLOCK_SIZE];
    let mut block_sqrt_v = [0.0_f32; OPTIM_8BIT_BLOCK_SIZE];

    for b in 0..num_blocks {
        let base = b * OPTIM_8BIT_BLOCK_SIZE;
        let end = (base + OPTIM_8BIT_BLOCK_SIZE).min(numel);
        let count = end - base;

        let sm_old = st.scale_m[b];
        let sv_old = st.scale_v[b];
        let mut max_abs_m = 0.0_f32;
        let mut max_sqrt_v = 0.0_f32;

        for lane in 0..count {
            let idx = base + lane;
            let m_old = (st.m_i8[idx] as f32) * sm_old;
            let sqrt_v_old = (st.v_sqrt_u8[idx] as f32) * sv_old;
            let v_old = sqrt_v_old * sqrt_v_old;

            let g = grad[idx];
            let m_new = beta1 * m_old + one_minus_b1 * g;
            let v_new = (beta2 * v_old + one_minus_b2 * (g * g)).max(0.0_f32);
            let sqrt_v_new = v_new.sqrt();

            let m_hat = m_new * inv_bc1;
            let v_hat = v_new * inv_bc2;
            weight_out[idx] = weight[idx] * decay_factor - lr * (m_hat / (v_hat.sqrt() + eps));

            block_m[lane] = m_new;
            block_sqrt_v[lane] = sqrt_v_new;
            max_abs_m = max_abs_m.max(m_new.abs());
            max_sqrt_v = max_sqrt_v.max(sqrt_v_new);
        }

        st.scale_m[b] = max_abs_m / 127.0_f32;
        st.scale_v[b] = max_sqrt_v / 255.0_f32;

        for lane in 0..count {
            let idx = base + lane;
            st.m_i8[idx] = if max_abs_m > 0.0_f32 {
                ((block_m[lane] / max_abs_m) * 127.0_f32)
                    .round()
                    .clamp(-127.0_f32, 127.0_f32) as i8
            } else {
                0
            };
            st.v_sqrt_u8[idx] = if max_sqrt_v > 0.0_f32 {
                ((block_sqrt_v[lane] / max_sqrt_v) * 255.0_f32)
                    .round()
                    .clamp(0.0_f32, 255.0_f32) as u8
            } else {
                0
            };
        }
    }

    weight_out
}

#[cfg(any(feature = "cuda", feature = "vulkan", feature = "metal"))]
fn init_gpu_8bit_storage(client: Client, num_blocks: usize) -> Gpu8BitStorage {
    if num_blocks == 0 {
        let dummy = client.empty(size_of::<u32>());
        return Gpu8BitStorage {
            client,
            m_packed: dummy.clone(),
            v_packed: dummy.clone(),
            scale_m: dummy.clone(),
            scale_v: dummy,
            num_blocks: 0,
        };
    }

    let packed_words = num_blocks * 32;
    let scale_words = num_blocks;
    let m_packed = client.empty(packed_words * size_of::<u32>());
    let v_packed = client.empty(packed_words * size_of::<u32>());
    let scale_m = client.empty(scale_words * size_of::<f32>());
    let scale_v = client.empty(scale_words * size_of::<f32>());

    let zero_words = |buf: Handle, words: usize| {
        let dim = CubeDim::new_1d(256);
        let cnt = cube_count_for_threads(words, 256);
        zero_fill_u32_kernel::launch(
            &client,
            cnt,
            dim,
            unsafe { BufferArg::from_raw_parts(buf, words) },
            words as u32,
        );
    };
    zero_words(m_packed.clone(), packed_words);
    zero_words(v_packed.clone(), packed_words);
    zero_words(scale_m.clone(), scale_words);
    zero_words(scale_v.clone(), scale_words);

    Gpu8BitStorage {
        client,
        m_packed,
        v_packed,
        scale_m,
        scale_v,
        num_blocks,
    }
}

#[cfg(any(feature = "cuda", feature = "vulkan", feature = "metal"))]
#[allow(clippy::too_many_arguments)]
fn launch_adamw_8bit_gpu(
    weight_f32: Handle,
    grad_f32: Handle,
    st: &mut Gpu8BitStorage,
    numel: usize,
    lr: f32,
    beta1: f32,
    beta2: f32,
    eps: f32,
    weight_decay: f32,
    step: u64,
) -> Handle {
    let (bc1, bc2) = adamw_bias_corrections(beta1, beta2, step);
    let weight_out = st.client.empty(numel.max(1) * size_of::<f32>());
    if numel == 0 || st.num_blocks == 0 {
        return weight_out;
    }

    let decay_factor = 1.0_f32 - lr * weight_decay;
    let inv_bc1 = 1.0_f32 / bc1;
    let inv_bc2 = 1.0_f32 / bc2;

    let packed_words = st.num_blocks * 32;
    let cube_dim = CubeDim::new_1d(128);
    let cube_count = cube_count_for_threads(st.num_blocks * 128, 128);

    fused_adamw_8bit_kernel::launch(
        &st.client,
        cube_count,
        cube_dim,
        unsafe { BufferArg::from_raw_parts(weight_f32, numel) },
        unsafe { BufferArg::from_raw_parts(grad_f32, numel) },
        unsafe { BufferArg::from_raw_parts(weight_out.clone(), numel) },
        unsafe { BufferArg::from_raw_parts(st.m_packed.clone(), packed_words) },
        unsafe { BufferArg::from_raw_parts(st.v_packed.clone(), packed_words) },
        unsafe { BufferArg::from_raw_parts(st.scale_m.clone(), st.num_blocks) },
        unsafe { BufferArg::from_raw_parts(st.scale_v.clone(), st.num_blocks) },
        numel as u32,
        st.num_blocks as u32,
        lr,
        beta1,
        beta2,
        eps,
        decay_factor,
        inv_bc1,
        inv_bc2,
    );

    weight_out
}

// ============================================================================
// Pillar 6 — B-2 Sparse Spike dW (`dW = S^T @ dY` skipping zero spikes)
// ============================================================================

/// Pure-Rust CPU sparse spike weight-gradient accumulation:
/// `out[i * d_out + j] = sum_{t: spikes[t * d_in + i] != 0.0} spikes[t * d_in + i] * grad_y[t * d_out + j]`.
///
/// Skips zero entries cleanly (handling binary `{0, 1}`, ISN `{0, 1, 2}`, bipolar `{-1, 0, +1}`,
/// and continuous non-zero values) using cache-friendly row-major traversal over `(t, i) -> j`.
pub fn sparse_spike_dw_cpu(
    spikes: &[f32],
    grad_y: &[f32],
    n_tok: usize,
    d_in: usize,
    d_out: usize,
) -> Vec<f32> {
    assert_eq!(
        spikes.len(),
        n_tok * d_in,
        "spikes length {} != n_tok ({n_tok}) * d_in ({d_in})",
        spikes.len()
    );
    assert_eq!(
        grad_y.len(),
        n_tok * d_out,
        "grad_y length {} != n_tok ({n_tok}) * d_out ({d_out})",
        grad_y.len()
    );

    let mut out = vec![0.0_f32; d_in * d_out];
    if n_tok == 0 || d_in == 0 || d_out == 0 {
        return out;
    }

    for t in 0..n_tok {
        let s_row = &spikes[t * d_in..(t + 1) * d_in];
        let gy_row = &grad_y[t * d_out..(t + 1) * d_out];
        for (i, &s) in s_row.iter().enumerate() {
            if s == 0.0_f32 {
                continue;
            }
            let out_row = &mut out[i * d_out..(i + 1) * d_out];
            if s == 1.0_f32 {
                for (o, &g) in out_row.iter_mut().zip(gy_row.iter()) {
                    *o += g;
                }
            } else {
                for (o, &g) in out_row.iter_mut().zip(gy_row.iter()) {
                    *o += s * g;
                }
            }
        }
    }

    out
}

/// CubeCL 0.11.4 Coalesced Shared-Memory-Staged Sparse Spike `dW = S^T @ dY` GPU Kernel
/// (`CubeDim = 32 × 8`, output tile `8 rows × 128 cols`, `T_TILE = 32`).
///
/// - Maps all 32 threads along `UNIT_POS_X` to 4 coalesced 32-wide column strips (`j0..j3`,
///   `128` consecutive `d_out` columns per workgroup) sharing the same `i` row (`UNIT_POS_Y`).
/// - Cooperatively stages `32 × 8` tiles of `spikes` into 1 KiB shared memory using
///   sector-coalesced loads (`8` contiguous `d_in` channels per token), cutting global `spikes`
///   reads by `4×` across `d_out` and per-thread `spikes` load instructions by `32×`.
/// - Broadcasts `s = shared_s[dt * 8 + ty]` across all 32 warp lanes with zero bank conflicts;
///   `s != 0.0` is 100% warp-uniform so entire warps skip all 4 coalesced `grad_y` loads for
///   ~91% zero spikes with zero warp divergence.
#[cube(launch)]
#[allow(clippy::too_many_arguments)]
pub fn sparse_spike_dw_kernel(
    spikes: &[f32],
    grad_y: &[f32],
    out: &mut [f32],
    n_tok: u32,
    d_in: u32,
    d_out: u32,
    tiles_i_y_stride: u32,
) {
    let mut shared_s = Shared::<[f32]>::new_slice(256usize); // 32 timesteps x 8 d_in rows

    let din = d_in as usize;
    let dout = d_out as usize;
    let n = n_tok as usize;

    let col_base = (CUBE_POS_X as usize) * 128usize;
    let tile_i = (CUBE_POS_Y as usize) + (CUBE_POS_Z as usize) * (tiles_i_y_stride as usize);
    let row_base = tile_i * 8usize;

    // Workgroup-uniform guard before any sync_cube().
    if row_base >= din || col_base >= dout {
        terminate!();
    }

    let tx = UNIT_POS_X as usize; // 0..32 (warp lane along d_out)
    let ty = UNIT_POS_Y as usize; // 0..8  (warp id along d_in)
    let tid = ty * 32usize + tx; // 0..256

    let load_t = tid / 8usize; // 0..32
    let load_i = tid % 8usize; // 0..8
    let g_i = row_base + load_i;

    let i = row_base + ty;
    let j0 = col_base + tx;
    let j1 = j0 + 32usize;
    let j2 = j0 + 64usize;
    let j3 = j0 + 96usize;

    let zero_f = f32::new(0.0_f32);
    let mut acc0 = zero_f;
    let mut acc1 = zero_f;
    let mut acc2 = zero_f;
    let mut acc3 = zero_f;

    for t_base in range_stepped(0usize, n, 32usize) {
        let g_t = t_base + load_t;
        shared_s[tid] = if g_t < n && g_i < din {
            spikes[g_t * din + g_i]
        } else {
            zero_f
        };
        sync_cube();

        for dt in 0..32usize {
            let s = shared_s[dt * 8usize + ty];
            if s != zero_f {
                let g_row = (t_base + dt) * dout;
                if j0 < dout {
                    acc0 += s * grad_y[g_row + j0];
                }
                if j1 < dout {
                    acc1 += s * grad_y[g_row + j1];
                }
                if j2 < dout {
                    acc2 += s * grad_y[g_row + j2];
                }
                if j3 < dout {
                    acc3 += s * grad_y[g_row + j3];
                }
            }
        }
        sync_cube();
    }

    if i < din {
        let out_row = i * dout;
        if j0 < dout {
            out[out_row + j0] = acc0;
        }
        if j1 < dout {
            out[out_row + j1] = acc1;
        }
        if j2 < dout {
            out[out_row + j2] = acc2;
        }
        if j3 < dout {
            out[out_row + j3] = acc3;
        }
    }
}

/// Launches [`sparse_spike_dw_kernel`] on CubeCL GPU buffer handles, returning FP32 `[d_in, d_out]`.
pub fn launch_sparse_spike_dw(
    client: &Client,
    spikes_f32: Handle,
    grad_y_f32: Handle,
    n_tok: usize,
    d_in: usize,
    d_out: usize,
) -> Handle {
    let out_elems = d_in * d_out;
    let out = client.empty(out_elems.max(1) * size_of::<f32>());
    if d_in == 0 || d_out == 0 {
        return out;
    }
    if n_tok == 0 {
        let dim = CubeDim::new_1d(256);
        let cnt = cube_count_for_threads(out_elems, 256);
        zero_fill_u32_kernel::launch(
            client,
            cnt,
            dim,
            unsafe { BufferArg::from_raw_parts(out.clone(), out_elems) },
            out_elems as u32,
        );
        return out;
    }

    let tiles_j = (d_out as u32).div_ceil(128).max(1);
    let tiles_i_total = (d_in as u32).div_ceil(8).max(1);
    let (tiles_i_y, tiles_i_z) = if tiles_i_total <= MAX_GRID_DIM {
        (tiles_i_total, 1u32)
    } else {
        (MAX_GRID_DIM, tiles_i_total.div_ceil(MAX_GRID_DIM))
    };

    let cube_dim = CubeDim::new_2d(32, 8);
    let cube_count = CubeCount::Static(tiles_j, tiles_i_y, tiles_i_z);

    sparse_spike_dw_kernel::launch(
        client,
        cube_count,
        cube_dim,
        unsafe { BufferArg::from_raw_parts(spikes_f32, n_tok * d_in) },
        unsafe { BufferArg::from_raw_parts(grad_y_f32, n_tok * d_out) },
        unsafe { BufferArg::from_raw_parts(out.clone(), out_elems) },
        n_tok as u32,
        d_in as u32,
        d_out as u32,
        tiles_i_y,
    );

    out
}

// ============================================================================
// Pillar 7 — A-2 Stochastic Rounding BF16 Master Weight Update
// ============================================================================

#[inline]
fn splitmix64_mix(mut z: u64) -> u64 {
    z = z.wrapping_add(0x9E37_79B9_7F4A_7C15);
    z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
    z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
    z ^ (z >> 31)
}

#[inline]
fn sr_rand_u16_cpu(seed: u64, idx: usize) -> u16 {
    let key = seed.wrapping_add((idx as u64).wrapping_mul(0x9E37_79B9_7F4A_7C15));
    (splitmix64_mix(key) >> 48) as u16
}

#[inline]
fn stochastic_round_f32_to_bf16_scalar(x: f32, rand_u16: u16) -> bf16 {
    let bits = x.to_bits();
    let exp = bits & 0x7F80_0000u32;
    if exp == 0x7F80_0000u32 {
        // Preserve NaN (forcing quiet bit so low-payload NaNs never collapse to Inf) and ±Inf.
        if (bits & 0x007F_FFFFu32) != 0 {
            return bf16::from_bits(((bits >> 16) as u16) | 0x0040u16);
        }
        return bf16::from_bits((bits >> 16) as u16);
    }
    if (bits & 0x7FFF_FFFFu32) == 0 {
        return bf16::from_bits((bits >> 16) as u16);
    }
    let rounded = bits.wrapping_add(rand_u16 as u32);
    bf16::from_bits((rounded >> 16) as u16)
}

/// Pure-Rust SplitMix64 deterministic stochastic rounding from FP32 to BF16.
///
/// Adds uniform 16-bit fractional noise `rand_u16` to the lower 16 bits of each FP32 mantissa
/// before truncating to BF16, preserving exact `NaN`, `±Inf`, `±0.0`, and exact BF16 values
/// while guaranteeing unbiased expectation `E[SR(x)] == x`.
pub fn stochastic_round_f32_to_bf16_cpu(src: &[f32], seed: u64) -> Vec<bf16> {
    let mut out = Vec::with_capacity(src.len());
    for (i, &x) in src.iter().enumerate() {
        let r = sr_rand_u16_cpu(seed, i);
        out.push(stochastic_round_f32_to_bf16_scalar(x, r));
    }
    out
}

/// Pure-Rust single-pass decoupled AdamW update on BF16 master weights with FP32 moments
/// and stochastic rounding writeback (`E[SR(w')] == w'`).
#[allow(clippy::too_many_arguments)]
pub fn fused_adamw_bf16_sr_step_cpu(
    param_bf16: &mut [bf16],
    grad: &[f32],
    m: &mut [f32],
    v: &mut [f32],
    lr: f32,
    beta1: f32,
    beta2: f32,
    eps: f32,
    weight_decay: f32,
    step: u64,
    seed: u64,
) {
    let n = param_bf16.len();
    assert_eq!(grad.len(), n);
    assert_eq!(m.len(), n);
    assert_eq!(v.len(), n);
    if n == 0 {
        let _ = adamw_bias_corrections(beta1, beta2, step);
        return;
    }

    let (bc1, bc2) = adamw_bias_corrections(beta1, beta2, step);
    let decay_factor = 1.0_f32 - lr * weight_decay;
    let one_minus_b1 = 1.0_f32 - beta1;
    let one_minus_b2 = 1.0_f32 - beta2;
    let inv_bc1 = 1.0_f32 / bc1;
    let inv_bc2 = 1.0_f32 / bc2;
    let step_seed = seed ^ step.wrapping_mul(0x9E37_79B9_7F4A_7C15);

    for i in 0..n {
        let w = param_bf16[i].to_f32();
        let g = grad[i];
        let m_new = beta1 * m[i] + one_minus_b1 * g;
        let v_new = beta2 * v[i] + one_minus_b2 * (g * g);
        m[i] = m_new;
        v[i] = v_new;

        let m_hat = m_new * inv_bc1;
        let v_hat = v_new * inv_bc2;
        let w_new = w * decay_factor - lr * m_hat / (v_hat.sqrt() + eps);
        let rand_u16 = sr_rand_u16_cpu(step_seed, i);
        param_bf16[i] = stochastic_round_f32_to_bf16_scalar(w_new, rand_u16);
    }
}

/// CubeCL 0.11.4 Fused BF16 Master Weight AdamW Kernel with Stateless Hash Stochastic Rounding.
///
/// Loads BF16 master weights into FP32 registers, computes decoupled AdamW updates against FP32
/// `(m, v)` moments, and stochastically rounds the updated FP32 weight back to BF16 using a
/// deterministic stateless Murmur3-fmix32 hash per `(idx, seed_lo, seed_hi)`.
#[cube(launch)]
#[allow(clippy::too_many_arguments, clippy::assign_op_pattern)]
pub fn fused_adamw_bf16_sr_kernel(
    param_in: &[bf16],
    grad: &[f32],
    m_in: &[f32],
    v_in: &[f32],
    param_out: &mut [bf16],
    m_out: &mut [f32],
    v_out: &mut [f32],
    numel: u32,
    lr: f32,
    beta1: f32,
    beta2: f32,
    eps: f32,
    decay_factor: f32,
    inv_bc1: f32,
    inv_bc2: f32,
    seed_lo: u32,
    seed_hi: u32,
) {
    let idx = ABSOLUTE_POS;
    if idx >= numel as usize {
        terminate!();
    }

    let one = f32::new(1.0_f32);
    let w = f32::cast_from(param_in[idx]);
    let g = grad[idx];

    let m_new = beta1 * m_in[idx] + (one - beta1) * g;
    let v_new = beta2 * v_in[idx] + (one - beta2) * (g * g);
    m_out[idx] = m_new;
    v_out[idx] = v_new;

    let m_hat = m_new * inv_bc1;
    let v_hat = v_new * inv_bc2;
    let w_new = w * decay_factor - lr * (m_hat / (v_hat.sqrt() + eps));

    // Stateless deterministic 32-bit hash PRNG (Murmur3 fmix32) per `(idx, seed_lo, seed_hi)`.
    let mut h = u32::cast_from(idx) ^ seed_lo;
    h = (h + 0x9E37_79B9u32) ^ seed_hi;
    h = (h ^ (h >> 16u32)) * 0x85EB_CA6Bu32;
    h = (h ^ (h >> 13u32)) * 0xC2B2_AE35u32;
    h = h ^ (h >> 16u32);
    let rand_u16 = (h >> 16u32) & 0xFFFFu32;

    let bits = u32::reinterpret(w_new);
    let is_special = (bits & 0x7F80_0000u32) == 0x7F80_0000u32;
    let is_zero = (bits & 0x7FFF_FFFFu32) == 0u32;
    let rounded_f32 = f32::reinterpret((bits + rand_u16) & 0xFFFF_0000u32);
    let w_sr_f32 = select(is_special || is_zero, w_new, rounded_f32);

    param_out[idx] = bf16::cast_from(w_sr_f32);
}

/// Launches [`fused_adamw_bf16_sr_kernel`] on GPU buffer handles, returning `(param_bf16_out, m_out, v_out)`.
#[allow(clippy::too_many_arguments)]
pub fn launch_fused_adamw_bf16_sr(
    client: &Client,
    param_bf16: Handle,
    grad_f32: Handle,
    m_f32: Handle,
    v_f32: Handle,
    numel: usize,
    lr: f32,
    beta1: f32,
    beta2: f32,
    eps: f32,
    weight_decay: f32,
    step: u64,
    seed: u64,
) -> (Handle, Handle, Handle) {
    let (bc1, bc2) = adamw_bias_corrections(beta1, beta2, step);
    let param_out = client.empty(numel.max(1) * size_of::<bf16>());
    let m_out = client.empty(numel.max(1) * size_of::<f32>());
    let v_out = client.empty(numel.max(1) * size_of::<f32>());
    if numel == 0 {
        return (param_out, m_out, v_out);
    }

    let cube_dim = CubeDim::new_1d(256);
    let cube_count = cube_count_for_threads(numel, 256);
    let decay_factor = 1.0_f32 - lr * weight_decay;
    let inv_bc1 = 1.0_f32 / bc1;
    let inv_bc2 = 1.0_f32 / bc2;
    let step_seed = seed ^ step.wrapping_mul(0x9E37_79B9_7F4A_7C15);
    let seed_lo = step_seed as u32;
    let seed_hi = (step_seed >> 32) as u32;

    fused_adamw_bf16_sr_kernel::launch(
        client,
        cube_count,
        cube_dim,
        unsafe { BufferArg::from_raw_parts(param_bf16, numel) },
        unsafe { BufferArg::from_raw_parts(grad_f32, numel) },
        unsafe { BufferArg::from_raw_parts(m_f32, numel) },
        unsafe { BufferArg::from_raw_parts(v_f32, numel) },
        unsafe { BufferArg::from_raw_parts(param_out.clone(), numel) },
        unsafe { BufferArg::from_raw_parts(m_out.clone(), numel) },
        unsafe { BufferArg::from_raw_parts(v_out.clone(), numel) },
        numel as u32,
        lr,
        beta1,
        beta2,
        eps,
        decay_factor,
        inv_bc1,
        inv_bc2,
        seed_lo,
        seed_hi,
    );

    (param_out, m_out, v_out)
}

// ============================================================================
// Pillar 8 — B-3 Vertical Fusion: Residual Add + LayerNorm
// ============================================================================

/// Pure-Rust CPU fused `Residual Add + LayerNorm` over flattened `[rows, d]` slices
/// where `weight.len() == bias.len() == d`.
///
/// Returns `(updated_residual, normalized)` in FP32 where:
/// - `updated_residual = residual + delta`
/// - `normalized = ((updated_residual - mean) / sqrt(var + eps)) * weight + bias`
pub fn fused_residual_layernorm_cpu(
    residual: &[f32],
    delta: &[f32],
    weight: &[f32],
    bias: &[f32],
    eps: f32,
) -> (Vec<f32>, Vec<f32>) {
    assert_eq!(
        residual.len(),
        delta.len(),
        "residual length {} != delta length {}",
        residual.len(),
        delta.len()
    );
    let d = weight.len();
    assert_eq!(
        bias.len(),
        d,
        "bias length {} != weight length {d}",
        bias.len()
    );
    if d == 0 {
        assert_eq!(residual.len(), 0, "non-empty residual with weight.len() == 0");
        return (Vec::new(), Vec::new());
    }
    assert_eq!(
        residual.len() % d,
        0,
        "residual length {} is not divisible by d ({d})",
        residual.len()
    );

    let total = residual.len();
    let rows = total / d;
    let mut updated_residual = vec![0.0_f32; total];
    let mut normalized = vec![0.0_f32; total];
    if rows == 0 {
        return (updated_residual, normalized);
    }

    let inv_d = 1.0_f32 / (d as f32);
    for r in 0..rows {
        let base = r * d;
        let mut sum = 0.0_f32;
        for c in 0..d {
            let u = residual[base + c] + delta[base + c];
            updated_residual[base + c] = u;
            sum += u;
        }
        let mean = sum * inv_d;

        let mut sum_sq = 0.0_f32;
        for c in 0..d {
            let diff = updated_residual[base + c] - mean;
            sum_sq += diff * diff;
        }
        let inv_std = 1.0_f32 / (sum_sq * inv_d + eps).sqrt();

        for c in 0..d {
            normalized[base + c] =
                (updated_residual[base + c] - mean) * inv_std * weight[c] + bias[c];
        }
    }

    (updated_residual, normalized)
}

/// CubeCL 0.11.4 Fused `Residual Add + LayerNorm` GPU Kernel (`CUBE_DIM = 256`, 1 workgroup/row).
///
/// Computes `updated_residual = residual + delta` and `normalized = LayerNorm(updated_residual)`
/// in a single launch using exact FP32 pairwise shared-memory mean and variance reductions.
#[cube(launch)]
#[allow(clippy::too_many_arguments, clippy::assign_op_pattern)]
pub fn fused_residual_layernorm_kernel(
    residual: &[f32],
    delta: &[f32],
    weight: &[f32],
    bias: &[f32],
    updated_residual_out: &mut [f32],
    normalized_out: &mut [f32],
    channels: u32,
    total_rows: u32,
    eps: f32,
) {
    let mut shared = Shared::<[f32]>::new_slice(256usize);

    let row = CUBE_POS;
    if row >= total_rows as usize {
        terminate!();
    }

    let tid = UNIT_POS as usize;
    let stride = CUBE_DIM as usize;
    let d = channels as usize;
    let base = row * d;
    let inv_d = f32::new(1.0_f32) / f32::cast_from(channels);

    let mut local_sum = f32::new(0.0_f32);
    for c in range_stepped(tid, d, stride) {
        let u = residual[base + c] + delta[base + c];
        updated_residual_out[base + c] = u;
        local_sum += u;
    }
    shared[tid] = local_sum;
    sync_cube();

    if tid < 128usize {
        shared[tid] = shared[tid] + shared[tid + 128usize];
    }
    sync_cube();
    if tid < 64usize {
        shared[tid] = shared[tid] + shared[tid + 64usize];
    }
    sync_cube();
    if tid < 32usize {
        shared[tid] = shared[tid] + shared[tid + 32usize];
    }
    sync_cube();
    if tid < 16usize {
        shared[tid] = shared[tid] + shared[tid + 16usize];
    }
    sync_cube();
    if tid < 8usize {
        shared[tid] = shared[tid] + shared[tid + 8usize];
    }
    sync_cube();
    if tid < 4usize {
        shared[tid] = shared[tid] + shared[tid + 4usize];
    }
    sync_cube();
    if tid < 2usize {
        shared[tid] = shared[tid] + shared[tid + 2usize];
    }
    sync_cube();
    if tid < 1usize {
        shared[0usize] = shared[0usize] + shared[1usize];
    }
    sync_cube();

    let mean = shared[0usize] * inv_d;

    let mut local_sq = f32::new(0.0_f32);
    for c in range_stepped(tid, d, stride) {
        let diff = updated_residual_out[base + c] - mean;
        local_sq += diff * diff;
    }
    shared[tid] = local_sq;
    sync_cube();

    if tid < 128usize {
        shared[tid] = shared[tid] + shared[tid + 128usize];
    }
    sync_cube();
    if tid < 64usize {
        shared[tid] = shared[tid] + shared[tid + 64usize];
    }
    sync_cube();
    if tid < 32usize {
        shared[tid] = shared[tid] + shared[tid + 32usize];
    }
    sync_cube();
    if tid < 16usize {
        shared[tid] = shared[tid] + shared[tid + 16usize];
    }
    sync_cube();
    if tid < 8usize {
        shared[tid] = shared[tid] + shared[tid + 8usize];
    }
    sync_cube();
    if tid < 4usize {
        shared[tid] = shared[tid] + shared[tid + 4usize];
    }
    sync_cube();
    if tid < 2usize {
        shared[tid] = shared[tid] + shared[tid + 2usize];
    }
    sync_cube();
    if tid < 1usize {
        shared[0usize] = shared[0usize] + shared[1usize];
    }
    sync_cube();

    let inv_std = f32::new(1.0_f32) / (shared[0usize] * inv_d + eps).sqrt();

    for c in range_stepped(tid, d, stride) {
        normalized_out[base + c] =
            (updated_residual_out[base + c] - mean) * inv_std * weight[c] + bias[c];
    }
}

/// Launches [`fused_residual_layernorm_kernel`] on CubeCL GPU buffer handles, returning
/// `(updated_residual_f32, normalized_f32)`.
#[allow(clippy::too_many_arguments)]
pub fn launch_fused_residual_layernorm(
    client: &Client,
    residual_f32: Handle,
    delta_f32: Handle,
    weight_f32: Handle,
    bias_f32: Handle,
    total_rows: usize,
    channels: usize,
    eps: f32,
) -> (Handle, Handle) {
    let total_elems = total_rows * channels;
    let updated_residual = client.empty(total_elems.max(1) * size_of::<f32>());
    let normalized = client.empty(total_elems.max(1) * size_of::<f32>());
    if total_rows == 0 || channels == 0 {
        return (updated_residual, normalized);
    }

    let cube_dim = CubeDim::new_1d(256);
    let cube_count = cube_count_for_threads(total_rows * 256, 256);

    fused_residual_layernorm_kernel::launch(
        client,
        cube_count,
        cube_dim,
        unsafe { BufferArg::from_raw_parts(residual_f32, total_elems) },
        unsafe { BufferArg::from_raw_parts(delta_f32, total_elems) },
        unsafe { BufferArg::from_raw_parts(weight_f32, channels) },
        unsafe { BufferArg::from_raw_parts(bias_f32, channels) },
        unsafe { BufferArg::from_raw_parts(updated_residual.clone(), total_elems) },
        unsafe { BufferArg::from_raw_parts(normalized.clone(), total_elems) },
        channels as u32,
        total_rows as u32,
        eps,
    );

    (updated_residual, normalized)
}

// ============================================================================
// Pillar 9 — C-3 Muon Newton-Schulz Orthogonalization & Ternary Flip-Rate
// ============================================================================

/// Standard Muon quintic Newton-Schulz orthogonalization of a 2D gradient/update matrix
/// `[rows, cols]` in row-major FP32.
///
/// Uses coefficients `a = 3.4445`, `b = -4.7750`, `c = 2.0315` on Frobenius-normalized
/// `X = G / (||G||_F + 1e-7)`, transposing when `rows > cols` so the Gram matrix `X X^T` has
/// minimal dimension `min(rows, cols) × min(rows, cols)`. Passing `steps == 0` defaults to `5`.
/// Returns the orthogonalized `[rows, cols]` matrix scaled by `sqrt(max(rows, cols) / min(rows, cols))`.
pub fn newton_schulz_orthogonalize_2d_cpu(
    grad: &[f32],
    rows: usize,
    cols: usize,
    steps: usize,
) -> Vec<f32> {
    assert_eq!(
        grad.len(),
        rows * cols,
        "grad length {} != rows ({rows}) * cols ({cols})",
        grad.len()
    );
    if rows == 0 || cols == 0 {
        return Vec::new();
    }

    let num_steps = if steps == 0 { 5 } else { steps };

    let mut norm_sq = 0.0_f64;
    for &v in grad {
        let d = v as f64;
        norm_sq += d * d;
    }
    let norm = norm_sq.sqrt() as f32;
    if norm == 0.0_f32 || !norm.is_finite() {
        return vec![0.0_f32; rows * cols];
    }

    let inv_norm = 1.0_f32 / (norm + 1e-7_f32);
    let transposed = rows > cols;
    let (m, n) = if transposed { (cols, rows) } else { (rows, cols) };

    let mut x = vec![0.0_f32; m * n];
    if transposed {
        for r in 0..rows {
            for c in 0..cols {
                x[c * rows + r] = grad[r * cols + c] * inv_norm;
            }
        }
    } else {
        for (dst, &g) in x.iter_mut().zip(grad.iter()) {
            *dst = g * inv_norm;
        }
    }

    const A: f32 = 3.4445_f32;
    const B: f32 = -4.7750_f32;
    const C: f32 = 2.0315_f32;

    let mut gram = vec![0.0_f32; m * m];
    let mut b_mat = vec![0.0_f32; m * m];
    let mut x_next = vec![0.0_f32; m * n];

    for _ in 0..num_steps {
        // 1. Symmetric Gram matrix A = X @ X^T ([m, m])
        for i in 0..m {
            let xi = &x[i * n..(i + 1) * n];
            for j in i..m {
                let xj = &x[j * n..(j + 1) * n];
                let mut dot = 0.0_f32;
                for (&a_v, &b_v) in xi.iter().zip(xj.iter()) {
                    dot += a_v * b_v;
                }
                gram[i * m + j] = dot;
                gram[j * m + i] = dot;
            }
        }

        // 2. B = b * A + c * (A @ A) ([m, m]), using A == A^T
        for i in 0..m {
            let ai = &gram[i * m..(i + 1) * m];
            for j in i..m {
                let aj = &gram[j * m..(j + 1) * m];
                let mut dot = 0.0_f32;
                for (&a_v, &b_v) in ai.iter().zip(aj.iter()) {
                    dot += a_v * b_v;
                }
                let val = B * gram[i * m + j] + C * dot;
                b_mat[i * m + j] = val;
                b_mat[j * m + i] = val;
            }
        }

        // 3. X_next = a * X + B @ X ([m, n])
        for i in 0..m {
            let dst = &mut x_next[i * n..(i + 1) * n];
            let src_i = &x[i * n..(i + 1) * n];
            for (d, &s) in dst.iter_mut().zip(src_i.iter()) {
                *d = A * s;
            }
            let b_row = &b_mat[i * m..(i + 1) * m];
            for (k, &bik) in b_row.iter().enumerate() {
                let x_row = &x[k * n..(k + 1) * n];
                for (d, &xk) in dst.iter_mut().zip(x_row.iter()) {
                    *d += bik * xk;
                }
            }
        }

        std::mem::swap(&mut x, &mut x_next);
    }

    let scale = ((rows.max(cols) as f32) / (rows.min(cols) as f32)).sqrt();
    let mut out = vec![0.0_f32; rows * cols];
    if transposed {
        for c in 0..cols {
            for r in 0..rows {
                out[r * cols + c] = x[c * rows + r] * scale;
            }
        }
    } else {
        for (o, &xv) in out.iter_mut().zip(x.iter()) {
            *o = xv * scale;
        }
    }

    out
}

/// Computes current ternary signs `clamp(round(w / max(mean(|w|), eps)), -1, 1) as i8`,
/// counts sign flips relative to `prev_signs`, updates `prev_signs` in place, and returns
/// `flips / weights.len()`.
///
/// Edge cases:
/// - If `weights` or `prev_signs` is empty, returns `0.0`.
/// - If `prev_signs` is filled with the uninitialized sentinel `i8::MIN`, initializes
///   `prev_signs` with the current ternary signs and returns `0.0`.
pub fn compute_ternary_flip_rate_cpu(prev_signs: &mut [i8], weights: &[f32], eps: f32) -> f32 {
    if weights.is_empty() || prev_signs.is_empty() {
        return 0.0_f32;
    }
    assert_eq!(
        prev_signs.len(),
        weights.len(),
        "prev_signs length {} != weights length {}",
        prev_signs.len(),
        weights.len()
    );

    let abs_sum: f64 = weights.iter().map(|&w| (w.abs()) as f64).sum();
    let mean_abs = (abs_sum / (weights.len() as f64)) as f32;
    let gamma = mean_abs.max(eps);

    let uninitialized = prev_signs.iter().all(|&s| s == i8::MIN);
    if uninitialized {
        for (prev, &w) in prev_signs.iter_mut().zip(weights.iter()) {
            *prev = (w / gamma).round().clamp(-1.0_f32, 1.0_f32) as i8;
        }
        return 0.0_f32;
    }

    let mut flips = 0usize;
    for (prev, &w) in prev_signs.iter_mut().zip(weights.iter()) {
        let q = (w / gamma).round().clamp(-1.0_f32, 1.0_f32) as i8;
        if q != *prev {
            flips += 1;
            *prev = q;
        }
    }

    (flips as f32) / (weights.len() as f32)
}

/// Convenience `Vec<i8>` wrapper around [`compute_ternary_flip_rate_cpu`] that auto-initializes
/// `prev_signs` (returning `0.0`) when `prev_signs` is empty or has a mismatched length.
pub fn compute_ternary_flip_rate_vec_cpu(
    prev_signs: &mut Vec<i8>,
    weights: &[f32],
    eps: f32,
) -> f32 {
    if weights.is_empty() {
        prev_signs.clear();
        return 0.0_f32;
    }
    if prev_signs.len() != weights.len() {
        prev_signs.clear();
        prev_signs.resize(weights.len(), i8::MIN);
    }
    compute_ternary_flip_rate_cpu(prev_signs.as_mut_slice(), weights, eps)
}

// ============================================================================
// Pillar 10 — Zero-Extra-VRAM GPU Blockwise INT8 Gradient Sync (--ddp-int8-sync)
// ============================================================================

/// Host-side compressed blockwise symmetric INT8 gradient packet (`DDP_INT8_BLOCK_SIZE = 256`).
///
/// Payload size is `numel` bytes (`q_i8`) plus `ceil(numel / 256) * 4` bytes (`scales_f32`)
/// (`~1.015625 B/elem`), halving PCIe traffic relative to BF16 while achieving higher SNR than
/// per-tensor INT8 without any persistent per-parameter GPU Error-Feedback VRAM buffer.
#[derive(Clone, Debug, PartialEq)]
pub struct GpuInt8GradPacket {
    /// Blockwise symmetric quantized INT8 gradient payload in `[-127, 127]` (`len == numel`).
    pub q_i8: Vec<i8>,
    /// Per-256-element FP32 scales `max(|block|) / 127.0` (`len == numel.div_ceil(DDP_INT8_BLOCK_SIZE)`).
    pub scales_f32: Vec<f32>,
    /// Exact number of gradient elements represented by this packet.
    pub numel: usize,
}

#[inline]
fn cube_count_for_blocks(num_blocks: usize) -> CubeCount {
    let cubes = (num_blocks as u32).max(1);
    if cubes <= MAX_GRID_DIM {
        CubeCount::Static(cubes, 1, 1)
    } else {
        CubeCount::Static(MAX_GRID_DIM, cubes.div_ceil(MAX_GRID_DIM), 1)
    }
}

/// Pure-Rust CPU blockwise symmetric INT8 gradient quantization (`DDP_INT8_BLOCK_SIZE = 256`).
pub fn quantize_grad_blockwise_int8_cpu(grad: &[f32]) -> GpuInt8GradPacket {
    let numel = grad.len();
    let num_blocks = numel.div_ceil(DDP_INT8_BLOCK_SIZE);
    let mut q_i8 = vec![0i8; numel];
    let mut scales_f32 = vec![0.0_f32; num_blocks];

    for (b, scale_slot) in scales_f32.iter_mut().enumerate() {
        let base = b * DDP_INT8_BLOCK_SIZE;
        let end = (base + DDP_INT8_BLOCK_SIZE).min(numel);
        let src = &grad[base..end];
        let dst = &mut q_i8[base..end];

        let mut max_abs = 0.0_f32;
        for &v in src {
            let a = v.abs();
            if a > max_abs {
                max_abs = a;
            }
        }

        let scale = max_abs / 127.0_f32;
        *scale_slot = scale;

        if max_abs > 1e-35_f32 {
            let inv_scale = 127.0_f32 / max_abs;
            for (d, &v) in dst.iter_mut().zip(src.iter()) {
                *d = (v * inv_scale).round().clamp(-127.0_f32, 127.0_f32) as i8;
            }
        } else if scale > 0.0_f32 {
            for (d, &v) in dst.iter_mut().zip(src.iter()) {
                *d = ((v / max_abs) * 127.0_f32)
                    .round()
                    .clamp(-127.0_f32, 127.0_f32) as i8;
            }
        }
    }

    GpuInt8GradPacket {
        q_i8,
        scales_f32,
        numel,
    }
}

/// Pure-Rust CPU blockwise symmetric INT8 gradient dequantization back to FP32.
pub fn dequantize_grad_blockwise_int8_cpu(packet: &GpuInt8GradPacket) -> Vec<f32> {
    let numel = packet.numel;
    let num_blocks = numel.div_ceil(DDP_INT8_BLOCK_SIZE);
    assert_eq!(
        packet.q_i8.len(),
        numel,
        "GpuInt8GradPacket q_i8 len ({}) != numel ({numel})",
        packet.q_i8.len()
    );
    assert_eq!(
        packet.scales_f32.len(),
        num_blocks,
        "GpuInt8GradPacket scales_f32 len ({}) != num_blocks ({num_blocks})",
        packet.scales_f32.len()
    );

    let mut out = vec![0.0_f32; numel];
    for (b, &scale) in packet.scales_f32.iter().enumerate() {
        if scale == 0.0_f32 {
            continue;
        }
        let base = b * DDP_INT8_BLOCK_SIZE;
        let end = (base + DDP_INT8_BLOCK_SIZE).min(numel);
        let src = &packet.q_i8[base..end];
        let dst = &mut out[base..end];
        for (d, &q) in dst.iter_mut().zip(src.iter()) {
            *d = (q as f32) * scale;
        }
    }
    out
}

/// Averages all ranks' [`GpuInt8GradPacket`]s in FP32 per 256-element block and re-quantizes each
/// block back to symmetric INT8, parallelized across up to 8 CPU threads with `std::thread::scope`
/// (zero external crates).
pub fn average_int8_grad_packets_parallel(packets: &[GpuInt8GradPacket]) -> GpuInt8GradPacket {
    assert!(
        !packets.is_empty(),
        "average_int8_grad_packets_parallel requires at least one packet"
    );

    let numel = packets[0].numel;
    let num_blocks = numel.div_ceil(DDP_INT8_BLOCK_SIZE);
    for (rank, p) in packets.iter().enumerate() {
        assert_eq!(
            p.numel, numel,
            "packet[{rank}] numel ({}) != packet[0] numel ({numel})",
            p.numel
        );
        assert_eq!(
            p.q_i8.len(),
            numel,
            "packet[{rank}] q_i8 len ({}) != numel ({numel})",
            p.q_i8.len()
        );
        assert_eq!(
            p.scales_f32.len(),
            num_blocks,
            "packet[{rank}] scales_f32 len ({}) != num_blocks ({num_blocks})",
            p.scales_f32.len()
        );
    }

    if numel == 0 {
        return GpuInt8GradPacket {
            q_i8: Vec::new(),
            scales_f32: Vec::new(),
            numel: 0,
        };
    }
    if packets.len() == 1 {
        return packets[0].clone();
    }

    let mut out_q = vec![0i8; numel];
    let mut out_scales = vec![0.0_f32; num_blocks];
    let inv_world = 1.0_f32 / (packets.len() as f32);

    let process_chunk = |block_start: usize, scales_chunk: &mut [f32], q_chunk: &mut [i8]| {
        let mut buf = [0.0_f32; DDP_INT8_BLOCK_SIZE];
        if packets.len() == 2 {
            let p0 = &packets[0];
            let p1 = &packets[1];
            for (local_b, scale_slot) in scales_chunk.iter_mut().enumerate() {
                let b = block_start + local_b;
                let global_base = b * DDP_INT8_BLOCK_SIZE;
                let global_end = (global_base + DDP_INT8_BLOCK_SIZE).min(numel);
                let count = global_end - global_base;
                let local_base = local_b * DDP_INT8_BLOCK_SIZE;

                let s0 = p0.scales_f32[b] * 0.5_f32;
                let s1 = p1.scales_f32[b] * 0.5_f32;
                if s0 == 0.0_f32 && s1 == 0.0_f32 {
                    *scale_slot = 0.0_f32;
                    continue;
                }

                let q0 = &p0.q_i8[global_base..global_end];
                let q1 = &p1.q_i8[global_base..global_end];
                let dst = &mut q_chunk[local_base..(local_base + count)];

                let mut max_abs = 0.0_f32;
                for i in 0..count {
                    let v = (q0[i] as f32) * s0 + (q1[i] as f32) * s1;
                    buf[i] = v;
                    let a = v.abs();
                    if a > max_abs {
                        max_abs = a;
                    }
                }

                let scale = max_abs / 127.0_f32;
                *scale_slot = scale;
                if max_abs > 1e-35_f32 {
                    let inv_scale = 127.0_f32 / max_abs;
                    for i in 0..count {
                        dst[i] = (buf[i] * inv_scale)
                            .round()
                            .clamp(-127.0_f32, 127.0_f32) as i8;
                    }
                } else if scale > 0.0_f32 {
                    for i in 0..count {
                        dst[i] = ((buf[i] / max_abs) * 127.0_f32)
                            .round()
                            .clamp(-127.0_f32, 127.0_f32) as i8;
                    }
                }
            }
        } else {
            for (local_b, scale_slot) in scales_chunk.iter_mut().enumerate() {
                let b = block_start + local_b;
                let global_base = b * DDP_INT8_BLOCK_SIZE;
                let global_end = (global_base + DDP_INT8_BLOCK_SIZE).min(numel);
                let count = global_end - global_base;
                let local_base = local_b * DDP_INT8_BLOCK_SIZE;

                buf[..count].fill(0.0_f32);
                let mut any_nonzero = false;
                for p in packets {
                    let s = p.scales_f32[b] * inv_world;
                    if s == 0.0_f32 {
                        continue;
                    }
                    any_nonzero = true;
                    let qp = &p.q_i8[global_base..global_end];
                    for i in 0..count {
                        buf[i] += (qp[i] as f32) * s;
                    }
                }
                if !any_nonzero {
                    *scale_slot = 0.0_f32;
                    continue;
                }

                let mut max_abs = 0.0_f32;
                for &v in &buf[..count] {
                    let a = v.abs();
                    if a > max_abs {
                        max_abs = a;
                    }
                }

                let scale = max_abs / 127.0_f32;
                *scale_slot = scale;
                let dst = &mut q_chunk[local_base..(local_base + count)];
                if max_abs > 1e-35_f32 {
                    let inv_scale = 127.0_f32 / max_abs;
                    for i in 0..count {
                        dst[i] = (buf[i] * inv_scale)
                            .round()
                            .clamp(-127.0_f32, 127.0_f32) as i8;
                    }
                } else if scale > 0.0_f32 {
                    for i in 0..count {
                        dst[i] = ((buf[i] / max_abs) * 127.0_f32)
                            .round()
                            .clamp(-127.0_f32, 127.0_f32) as i8;
                    }
                }
            }
        }
    };

    const MIN_BLOCKS_PER_THREAD: usize = 64;
    let max_threads = std::thread::available_parallelism()
        .map(|n| n.get())
        .unwrap_or(1)
        .min(8);
    let n_threads = if num_blocks < MIN_BLOCKS_PER_THREAD * 2 {
        1
    } else {
        max_threads.min(num_blocks.div_ceil(MIN_BLOCKS_PER_THREAD)).max(1)
    };

    if n_threads == 1 {
        process_chunk(0, &mut out_scales, &mut out_q);
    } else {
        let blocks_per_thread = num_blocks.div_ceil(n_threads);
        let elems_per_thread = blocks_per_thread * DDP_INT8_BLOCK_SIZE;
        std::thread::scope(|s| {
            for (chunk_idx, (scales_chunk, q_chunk)) in out_scales
                .chunks_mut(blocks_per_thread)
                .zip(out_q.chunks_mut(elems_per_thread))
                .enumerate()
            {
                let block_start = chunk_idx * blocks_per_thread;
                s.spawn(move || {
                    process_chunk(block_start, scales_chunk, q_chunk);
                });
            }
        });
    }

    GpuInt8GradPacket {
        q_i8: out_q,
        scales_f32: out_scales,
        numel,
    }
}

/// CubeCL 0.11.4 GPU Blockwise Symmetric INT8 Gradient Quantization Kernel
/// (`1 workgroup = 256 threads = 1 block of DDP_INT8_BLOCK_SIZE`).
///
/// Reads `F` (`f32` or `bf16`) directly on GPU (zero temporary FP32 cast allocation for BF16
/// gradients), reduces `max(|block|)` in shared memory, writes `scale = max_abs / 127.0` in FP32,
/// and packs 4 signed `i8` bytes per `u32` word (exact `~1 B/elem` D2H payload).
#[cube(launch)]
#[allow(clippy::too_many_arguments)]
pub fn quantize_grad_blockwise_int8_kernel<F: Float>(
    grad_in: &[F],
    q_packed_out: &mut [u32],
    scales_out: &mut [f32],
    numel: u32,
    num_blocks: u32,
    packed_words: u32,
) {
    let mut shared_abs = Shared::<[f32]>::new_slice(256usize);
    let mut shared_bytes = Shared::<[u32]>::new_slice(256usize);

    let block_idx = CUBE_POS;
    if block_idx >= num_blocks as usize {
        terminate!();
    }

    let tid = UNIT_POS as usize; // 0..256
    let total = numel as usize;
    let elem_idx = block_idx * 256usize + tid;

    let zero_f = f32::new(0.0_f32);
    let val = if elem_idx < total {
        f32::cast_from(grad_in[elem_idx])
    } else {
        zero_f
    };

    shared_abs[tid] = val.abs();
    sync_cube();

    if tid < 128usize {
        let o = shared_abs[tid + 128usize];
        let c = shared_abs[tid];
        shared_abs[tid] = select(o > c, o, c);
    }
    sync_cube();
    if tid < 64usize {
        let o = shared_abs[tid + 64usize];
        let c = shared_abs[tid];
        shared_abs[tid] = select(o > c, o, c);
    }
    sync_cube();
    if tid < 32usize {
        let o = shared_abs[tid + 32usize];
        let c = shared_abs[tid];
        shared_abs[tid] = select(o > c, o, c);
    }
    sync_cube();
    if tid < 16usize {
        let o = shared_abs[tid + 16usize];
        let c = shared_abs[tid];
        shared_abs[tid] = select(o > c, o, c);
    }
    sync_cube();
    if tid < 8usize {
        let o = shared_abs[tid + 8usize];
        let c = shared_abs[tid];
        shared_abs[tid] = select(o > c, o, c);
    }
    sync_cube();
    if tid < 4usize {
        let o = shared_abs[tid + 4usize];
        let c = shared_abs[tid];
        shared_abs[tid] = select(o > c, o, c);
    }
    sync_cube();
    if tid < 2usize {
        let o = shared_abs[tid + 2usize];
        let c = shared_abs[tid];
        shared_abs[tid] = select(o > c, o, c);
    }
    sync_cube();
    if tid < 1usize {
        let o = shared_abs[1usize];
        let c = shared_abs[0usize];
        shared_abs[0usize] = select(o > c, o, c);
    }
    sync_cube();

    let max_abs = shared_abs[0usize];
    let q127 = f32::new(127.0_f32);
    let neg_q127 = f32::new(-127.0_f32);
    let scale = max_abs / q127;

    if tid == 0usize {
        scales_out[block_idx] = scale;
    }

    let q_i32 = if scale > zero_f && elem_idx < total {
        i32::cast_from(((val / max_abs) * q127).round().clamp(neg_q127, q127))
    } else {
        i32::new(0)
    };

    let q_byte = select(
        q_i32 < i32::new(0),
        u32::cast_from(q_i32 + i32::new(256)),
        u32::cast_from(q_i32),
    ) & 0xFFu32;

    shared_bytes[tid] = q_byte;
    sync_cube();

    if tid < 64usize {
        let dst_word = block_idx * 64usize + tid;
        if dst_word < (packed_words as usize) {
            let base4 = tid * 4usize;
            let packed = shared_bytes[base4]
                | (shared_bytes[base4 + 1usize] << 8u32)
                | (shared_bytes[base4 + 2usize] << 16u32)
                | (shared_bytes[base4 + 3usize] << 24u32);
            q_packed_out[dst_word] = packed;
        }
    }
}

/// CubeCL 0.11.4 GPU Blockwise Symmetric INT8 Gradient Dequantization Kernel
/// (`1 workgroup = 256 threads = 1 block of DDP_INT8_BLOCK_SIZE`).
///
/// Unpacks 4× `i8` bytes per `u32` word and scales in FP32 (`(q as f32) * scales[block_idx]`),
/// writing coalesced FP32 `grad_out[0..numel]` with zero persistent state.
#[cube(launch)]
pub fn dequantize_grad_blockwise_int8_kernel(
    q_packed_in: &[u32],
    scales_in: &[f32],
    grad_out: &mut [f32],
    numel: u32,
    num_blocks: u32,
) {
    let block_idx = CUBE_POS;
    if block_idx >= num_blocks as usize {
        terminate!();
    }

    let tid = UNIT_POS as usize; // 0..256
    let elem_idx = block_idx * 256usize + tid;
    if elem_idx >= numel as usize {
        terminate!();
    }

    let word_idx = block_idx * 64usize + (tid / 4usize);
    let shift = u32::cast_from((tid % 4usize) * 8usize);
    let word = q_packed_in[word_idx];
    let byte = (word >> shift) & 0xFFu32;
    let signed = select(
        byte >= 128u32,
        i32::cast_from(byte) - i32::new(256),
        i32::cast_from(byte),
    );
    let scale = scales_in[block_idx];
    grad_out[elem_idx] = f32::cast_from(signed) * scale;
}

/// Launches [`quantize_grad_blockwise_int8_kernel`] on CubeCL GPU handles, returning
/// `(q_packed_u32_handle, scales_f32_handle, packed_words, num_blocks)`.
pub fn launch_quantize_grad_blockwise_int8_typed<F: Float + CubeElement>(
    client: &Client,
    grad_handle: Handle,
    numel: usize,
) -> (Handle, Handle, usize, usize) {
    assert!(
        numel <= u32::MAX as usize,
        "quantize_grad_blockwise_int8 numel ({numel}) exceeds u32::MAX"
    );
    let num_blocks = numel.div_ceil(DDP_INT8_BLOCK_SIZE);
    let packed_words = numel.div_ceil(4);
    let q_packed = client.empty(packed_words.max(1) * size_of::<u32>());
    let scales = client.empty(num_blocks.max(1) * size_of::<f32>());
    if numel == 0 {
        return (q_packed, scales, 0, 0);
    }

    let cube_dim = CubeDim::new_1d(DDP_INT8_BLOCK_SIZE as u32);
    let cube_count = cube_count_for_blocks(num_blocks);

    quantize_grad_blockwise_int8_kernel::launch::<F>(
        client,
        cube_count,
        cube_dim,
        unsafe { BufferArg::from_raw_parts(grad_handle, numel) },
        unsafe { BufferArg::from_raw_parts(q_packed.clone(), packed_words) },
        unsafe { BufferArg::from_raw_parts(scales.clone(), num_blocks) },
        numel as u32,
        num_blocks as u32,
        packed_words as u32,
    );

    (q_packed, scales, packed_words, num_blocks)
}

/// Launches [`dequantize_grad_blockwise_int8_kernel`] on CubeCL GPU handles, returning FP32
/// `grad_out` handle of length `numel`.
pub fn launch_dequantize_grad_blockwise_int8(
    client: &Client,
    q_packed_handle: Handle,
    scales_handle: Handle,
    numel: usize,
) -> Handle {
    assert!(
        numel <= u32::MAX as usize,
        "dequantize_grad_blockwise_int8 numel ({numel}) exceeds u32::MAX"
    );
    let grad_out = client.empty(numel.max(1) * size_of::<f32>());
    if numel == 0 {
        return grad_out;
    }

    let num_blocks = numel.div_ceil(DDP_INT8_BLOCK_SIZE);
    let packed_words = numel.div_ceil(4);
    let cube_dim = CubeDim::new_1d(DDP_INT8_BLOCK_SIZE as u32);
    let cube_count = cube_count_for_blocks(num_blocks);

    dequantize_grad_blockwise_int8_kernel::launch(
        client,
        cube_count,
        cube_dim,
        unsafe { BufferArg::from_raw_parts(q_packed_handle, packed_words) },
        unsafe { BufferArg::from_raw_parts(scales_handle, num_blocks) },
        unsafe { BufferArg::from_raw_parts(grad_out.clone(), numel) },
        numel as u32,
        num_blocks as u32,
    );

    grad_out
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
    use burn::tensor::{DType, Shape, bf16};
    #[cfg(feature = "cpu")]
    use burn::tensor::f16;

    #[cfg(any(feature = "cuda", feature = "vulkan", feature = "metal"))]
    use burn::backend::Cube;
    #[cfg(feature = "cpu")]
    use burn::backend::Flex;
    #[cfg(feature = "cpu")]
    use burn::tensor::TensorData;

    #[derive(ExtensionType)]
    pub(crate) enum OptionalFloatTensor<B: Backend> {
        Some(FloatTensor<B>),
        None,
    }

    #[derive(ExtensionType)]
    pub(crate) struct TernaryQuantTensors<B: Backend> {
        pub(crate) w_q_f32: FloatTensor<B>,
        pub(crate) w_q_bf16: FloatTensor<B>,
        pub(crate) gamma_f32: FloatTensor<B>,
        pub(crate) zero_ratio_f32: FloatTensor<B>,
    }

    #[derive(ExtensionType)]
    pub(crate) struct FusedLnShiftQuantTensors<B: Backend> {
        pub(crate) h_ln_f32: FloatTensor<B>,
        pub(crate) x_shifted_f32: FloatTensor<B>,
        pub(crate) x_q_f32: FloatTensor<B>,
        pub(crate) act_scale_f32: FloatTensor<B>,
    }

    #[derive(ExtensionType)]
    pub(crate) enum FusedLnShiftBackwardTensors<B: Backend> {
        WithBeta {
            grad_x: FloatTensor<B>,
            grad_ln_gamma: FloatTensor<B>,
            grad_ln_beta: FloatTensor<B>,
            grad_time_mix: FloatTensor<B>,
        },
        NoBeta {
            grad_x: FloatTensor<B>,
            grad_ln_gamma: FloatTensor<B>,
            grad_time_mix: FloatTensor<B>,
        },
    }

    #[derive(ExtensionType)]
    pub(crate) struct FusedLnShiftSteTensors<B: Backend> {
        pub(crate) h_ln_f32: FloatTensor<B>,
        pub(crate) x_q_ste: FloatTensor<B>,
        pub(crate) act_scale_f32: FloatTensor<B>,
    }

    #[derive(Clone, Copy, Debug)]
    pub(crate) struct AdamWParams {
        pub(crate) lr: f32,
        pub(crate) beta1: f32,
        pub(crate) beta2: f32,
        pub(crate) eps: f32,
        pub(crate) weight_decay: f32,
        pub(crate) step: u64,
    }

    #[derive(Clone)]
    pub(crate) struct StorageSlot(pub(crate) Arc<Mutex<Option<AdamW8BitStorage>>>);

    #[derive(Clone)]
    pub(crate) struct Int8PacketOutSlot(pub(crate) Arc<Mutex<Option<GpuInt8GradPacket>>>);

    /// Synchronous zero-copy borrow wrapper for passing `&GpuInt8GradPacket` into Burn's
    /// `#[backend_extension]` dispatch without cloning large host gradient buffers.
    #[derive(Clone, Copy)]
    pub(crate) struct PacketRef(*const GpuInt8GradPacket);

    // SAFETY: `PacketRef` is only created inside `dequantize_grad_blockwise_int8_gpu` from a valid
    // shared reference `&GpuInt8GradPacket` (`Sync`), used synchronously within that call on the
    // calling thread, and never outlives the borrow.
    unsafe impl Send for PacketRef {}
    unsafe impl Sync for PacketRef {}

    impl PacketRef {
        #[inline]
        pub(crate) fn new(packet: &GpuInt8GradPacket) -> Self {
            Self(packet as *const GpuInt8GradPacket)
        }

        #[inline]
        pub(crate) unsafe fn as_ref(&self) -> &GpuInt8GradPacket {
            unsafe { &*self.0 }
        }
    }

    #[backend_extension(
        Flex: cfg(feature = "cpu"),
        Cube: cfg(any(feature = "cuda", feature = "vulkan", feature = "metal")),
        Autodiff
    )]
    pub(crate) trait TrainFastBackend: Backend {
        fn ternary_weight_quant_raw(
            weight_f32: FloatTensor<Self>,
            eps: f32,
        ) -> TernaryQuantTensors<Self>;

        fn int8_ternary_gemm_3d_raw(
            x_int_or_q: FloatTensor<Self>,
            w_q_f32: FloatTensor<Self>,
            w_q_bf16: FloatTensor<Self>,
            #[extension_type] act_scale_f32: OptionalFloatTensor<Self>,
            gamma_f32: FloatTensor<Self>,
            out_bf16: bool,
        ) -> FloatTensor<Self>;

        fn ln_tokenshift_quant_forward_raw(
            x_f32: FloatTensor<Self>,
            ln_gamma: FloatTensor<Self>,
            #[extension_type] ln_beta: OptionalFloatTensor<Self>,
            time_mix: FloatTensor<Self>,
            ln_eps: f32,
        ) -> FusedLnShiftQuantTensors<Self>;

        fn ln_tokenshift_backward_raw(
            grad_x_shifted: FloatTensor<Self>,
            #[extension_type] grad_h_ln_extra: OptionalFloatTensor<Self>,
            x_f32: FloatTensor<Self>,
            ln_gamma: FloatTensor<Self>,
            #[extension_type] ln_beta: OptionalFloatTensor<Self>,
            time_mix: FloatTensor<Self>,
            ln_eps: f32,
        ) -> FusedLnShiftBackwardTensors<Self>;

        fn ln_tokenshift_ste_autodiff(
            x_f32: FloatTensor<Self>,
            ln_gamma: FloatTensor<Self>,
            #[extension_type] ln_beta: OptionalFloatTensor<Self>,
            time_mix: FloatTensor<Self>,
            ln_eps: f32,
        ) -> FusedLnShiftSteTensors<Self>;

        fn adamw_fp32_step_1d_raw(
            weight_1d: FloatTensor<Self>,
            grad_1d: FloatTensor<Self>,
            m_1d: FloatTensor<Self>,
            v_1d: FloatTensor<Self>,
            params: AdamWParams,
        ) -> (FloatTensor<Self>, FloatTensor<Self>, FloatTensor<Self>);

        fn init_8bit_storage_raw(
            probe: FloatTensor<Self>,
            numel: usize,
            num_blocks: usize,
            slot: StorageSlot,
        ) -> FloatTensor<Self>;

        fn adamw_8bit_step_1d_raw(
            weight_1d: FloatTensor<Self>,
            grad_1d: FloatTensor<Self>,
            params: AdamWParams,
            slot: StorageSlot,
        ) -> FloatTensor<Self>;

        fn sparse_spike_dw_raw(
            spikes: FloatTensor<Self>,
            grad_y: FloatTensor<Self>,
        ) -> FloatTensor<Self>;

        fn residual_layernorm_raw(
            residual: FloatTensor<Self>,
            delta: FloatTensor<Self>,
            weight: FloatTensor<Self>,
            bias: FloatTensor<Self>,
            eps: f32,
        ) -> (FloatTensor<Self>, FloatTensor<Self>);

        fn quantize_grad_blockwise_int8_raw(
            grad_1d: FloatTensor<Self>,
            slot: Int8PacketOutSlot,
        ) -> FloatTensor<Self>;

        fn dequantize_grad_blockwise_int8_raw(
            probe: FloatTensor<Self>,
            packet: PacketRef,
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
    impl TrainFastBackend for Flex {
        fn ternary_weight_quant_raw(
            weight_f32: FloatTensor<Self>,
            eps: f32,
        ) -> TernaryQuantTensors<Self> {
            let [d_in, d_out] = weight_f32.shape().dims();
            let device = weight_f32.device();
            let w_vec = flex_to_f32_vec(weight_f32);
            let (w_q_i8, gamma, zero_count) =
                fused_ternary_weight_quant_cpu(&w_vec, d_in, d_out, eps);

            let total = d_in * d_out;
            let zero_ratio = if total == 0 {
                0.0_f32
            } else {
                (zero_count as f32) / (total as f32)
            };
            let w_q_f32_vec: Vec<f32> = w_q_i8.into_iter().map(|v| v as f32).collect();

            TernaryQuantTensors {
                w_q_f32: flex_from_f32_with_dtype(
                    w_q_f32_vec.clone(),
                    [d_in, d_out],
                    &device,
                    FloatDType::F32,
                ),
                w_q_bf16: flex_from_f32_with_dtype(
                    w_q_f32_vec,
                    [d_in, d_out],
                    &device,
                    FloatDType::BF16,
                ),
                gamma_f32: flex_from_f32_with_dtype(vec![gamma], [1], &device, FloatDType::F32),
                zero_ratio_f32: flex_from_f32_with_dtype(
                    vec![zero_ratio],
                    [1],
                    &device,
                    FloatDType::F32,
                ),
            }
        }

        fn int8_ternary_gemm_3d_raw(
            x_int_or_q: FloatTensor<Self>,
            w_q_f32: FloatTensor<Self>,
            _w_q_bf16: FloatTensor<Self>,
            act_scale_f32: OptionalFloatTensor<Self>,
            gamma_f32: FloatTensor<Self>,
            out_bf16: bool,
        ) -> FloatTensor<Self> {
            let [batch, seq_len, d_in] = x_int_or_q.shape().dims();
            let [w_in, d_out] = w_q_f32.shape().dims();
            assert_eq!(
                d_in, w_in,
                "int8_ternary_gemm_3d d_in mismatch: x has {d_in}, cached weight has {w_in}"
            );
            let device = x_int_or_q.device();
            let m = batch * seq_len;

            let x_i8: Vec<i8> = flex_to_f32_vec(x_int_or_q)
                .into_iter()
                .map(|v| v.round().clamp(-128.0_f32, 127.0_f32) as i8)
                .collect();
            let w_i8: Vec<i8> = flex_to_f32_vec(w_q_f32)
                .into_iter()
                .map(|v| v.round().clamp(-1.0_f32, 1.0_f32) as i8)
                .collect();
            let scales_opt = match act_scale_f32 {
                OptionalFloatTensor::Some(s) => {
                    let [sb, st, s1] = s.shape().dims();
                    assert_eq!(
                        [sb, st, s1],
                        [batch, seq_len, 1],
                        "act_scale_f32 shape [{sb}, {st}, {s1}] must match [{batch}, {seq_len}, 1]"
                    );
                    Some(flex_to_f32_vec(s))
                }
                OptionalFloatTensor::None => None,
            };
            let gamma = flex_to_f32_vec(gamma_f32)
                .first()
                .copied()
                .unwrap_or(BITLINEAR_GAMMA_EPS);

            let out_vec = int8_ternary_gemm_cpu(
                &x_i8,
                &w_i8,
                m,
                d_in,
                d_out,
                scales_opt.as_deref(),
                gamma,
            );
            let out_dt = if out_bf16 {
                FloatDType::BF16
            } else {
                FloatDType::F32
            };
            flex_from_f32_with_dtype(out_vec, [batch, seq_len, d_out], &device, out_dt)
        }

        fn ln_tokenshift_quant_forward_raw(
            x_f32: FloatTensor<Self>,
            ln_gamma: FloatTensor<Self>,
            ln_beta: OptionalFloatTensor<Self>,
            time_mix: FloatTensor<Self>,
            ln_eps: f32,
        ) -> FusedLnShiftQuantTensors<Self> {
            let [batch, seq_len, channels] = x_f32.shape().dims();
            let device = x_f32.device();
            let x_vec = flex_to_f32_vec(x_f32);
            let g_vec = flex_to_f32_vec(ln_gamma);
            let b_vec = match ln_beta {
                OptionalFloatTensor::Some(b) => Some(flex_to_f32_vec(b)),
                OptionalFloatTensor::None => None,
            };
            let tm_vec = flex_to_f32_vec(time_mix);

            let out = fused_ln_tokenshift_quant_forward_cpu(
                &x_vec,
                &g_vec,
                b_vec.as_deref(),
                &tm_vec,
                batch,
                seq_len,
                channels,
                ln_eps,
            );

            FusedLnShiftQuantTensors {
                h_ln_f32: flex_from_f32_with_dtype(
                    out.h_ln,
                    [batch, seq_len, channels],
                    &device,
                    FloatDType::F32,
                ),
                x_shifted_f32: flex_from_f32_with_dtype(
                    out.x_shifted,
                    [batch, seq_len, channels],
                    &device,
                    FloatDType::F32,
                ),
                x_q_f32: flex_from_f32_with_dtype(
                    out.x_q,
                    [batch, seq_len, channels],
                    &device,
                    FloatDType::F32,
                ),
                act_scale_f32: flex_from_f32_with_dtype(
                    out.act_scale,
                    [batch, seq_len, 1],
                    &device,
                    FloatDType::F32,
                ),
            }
        }

        fn ln_tokenshift_backward_raw(
            grad_x_shifted: FloatTensor<Self>,
            grad_h_ln_extra: OptionalFloatTensor<Self>,
            x_f32: FloatTensor<Self>,
            ln_gamma: FloatTensor<Self>,
            ln_beta: OptionalFloatTensor<Self>,
            time_mix: FloatTensor<Self>,
            ln_eps: f32,
        ) -> FusedLnShiftBackwardTensors<Self> {
            let [batch, seq_len, channels] = x_f32.shape().dims();
            let device = x_f32.device();
            let g_sh_vec = flex_to_f32_vec(grad_x_shifted);
            let g_ex_vec = match grad_h_ln_extra {
                OptionalFloatTensor::Some(g) => Some(flex_to_f32_vec(g)),
                OptionalFloatTensor::None => None,
            };
            let x_vec = flex_to_f32_vec(x_f32);
            let gamma_vec = flex_to_f32_vec(ln_gamma);
            let beta_vec = match ln_beta {
                OptionalFloatTensor::Some(b) => Some(flex_to_f32_vec(b)),
                OptionalFloatTensor::None => None,
            };
            let tm_vec = flex_to_f32_vec(time_mix);

            let out = fused_ln_tokenshift_backward_cpu(
                &g_sh_vec,
                g_ex_vec.as_deref(),
                &x_vec,
                &gamma_vec,
                beta_vec.as_deref(),
                &tm_vec,
                batch,
                seq_len,
                channels,
                ln_eps,
            );

            let grad_x = flex_from_f32_with_dtype(
                out.grad_x,
                [batch, seq_len, channels],
                &device,
                FloatDType::F32,
            );
            let grad_ln_gamma = flex_from_f32_with_dtype(
                out.grad_ln_gamma,
                [channels],
                &device,
                FloatDType::F32,
            );
            let grad_time_mix = flex_from_f32_with_dtype(
                out.grad_time_mix,
                [channels],
                &device,
                FloatDType::F32,
            );

            match out.grad_ln_beta {
                Some(gb) => FusedLnShiftBackwardTensors::WithBeta {
                    grad_x,
                    grad_ln_gamma,
                    grad_ln_beta: flex_from_f32_with_dtype(
                        gb,
                        [channels],
                        &device,
                        FloatDType::F32,
                    ),
                    grad_time_mix,
                },
                None => FusedLnShiftBackwardTensors::NoBeta {
                    grad_x,
                    grad_ln_gamma,
                    grad_time_mix,
                },
            }
        }

        fn ln_tokenshift_ste_autodiff(
            x_f32: FloatTensor<Self>,
            ln_gamma: FloatTensor<Self>,
            ln_beta: OptionalFloatTensor<Self>,
            time_mix: FloatTensor<Self>,
            ln_eps: f32,
        ) -> FusedLnShiftSteTensors<Self> {
            let fwd = Self::ln_tokenshift_quant_forward_raw(
                x_f32, ln_gamma, ln_beta, time_mix, ln_eps,
            );
            FusedLnShiftSteTensors {
                h_ln_f32: fwd.h_ln_f32,
                x_q_ste: fwd.x_q_f32,
                act_scale_f32: fwd.act_scale_f32,
            }
        }

        fn adamw_fp32_step_1d_raw(
            weight_1d: FloatTensor<Self>,
            grad_1d: FloatTensor<Self>,
            m_1d: FloatTensor<Self>,
            v_1d: FloatTensor<Self>,
            params: AdamWParams,
        ) -> (FloatTensor<Self>, FloatTensor<Self>, FloatTensor<Self>) {
            let [numel] = weight_1d.shape().dims();
            let device = weight_1d.device();
            let mut w_vec = flex_to_f32_vec(weight_1d);
            let g_vec = flex_to_f32_vec(grad_1d);
            let mut m_vec = flex_to_f32_vec(m_1d);
            let mut v_vec = flex_to_f32_vec(v_1d);

            fused_adamw_step_cpu(
                &mut w_vec,
                &g_vec,
                &mut m_vec,
                &mut v_vec,
                params.lr,
                params.beta1,
                params.beta2,
                params.eps,
                params.weight_decay,
                params.step,
            );

            (
                flex_from_f32_with_dtype(w_vec, [numel], &device, FloatDType::F32),
                flex_from_f32_with_dtype(m_vec, [numel], &device, FloatDType::F32),
                flex_from_f32_with_dtype(v_vec, [numel], &device, FloatDType::F32),
            )
        }

        fn init_8bit_storage_raw(
            probe: FloatTensor<Self>,
            numel: usize,
            num_blocks: usize,
            slot: StorageSlot,
        ) -> FloatTensor<Self> {
            let padded = num_blocks * OPTIM_8BIT_BLOCK_SIZE;
            let cpu_st = Cpu8BitStorage {
                m_i8: vec![0i8; padded],
                scale_m: vec![0.0_f32; num_blocks],
                v_sqrt_u8: vec![0u8; padded],
                scale_v: vec![0.0_f32; num_blocks],
            };
            let _ = numel;
            *slot.0.lock().expect("StorageSlot mutex poisoned") =
                Some(AdamW8BitStorage::Cpu(cpu_st));
            probe
        }

        fn adamw_8bit_step_1d_raw(
            weight_1d: FloatTensor<Self>,
            grad_1d: FloatTensor<Self>,
            params: AdamWParams,
            slot: StorageSlot,
        ) -> FloatTensor<Self> {
            let [numel] = weight_1d.shape().dims();
            let device = weight_1d.device();
            let w_vec = flex_to_f32_vec(weight_1d);
            let g_vec = flex_to_f32_vec(grad_1d);

            let mut guard = slot.0.lock().expect("StorageSlot mutex poisoned");
            let w_new = match guard.as_mut() {
                Some(AdamW8BitStorage::Cpu(cpu_st)) => {
                    let num_blocks = numel.div_ceil(OPTIM_8BIT_BLOCK_SIZE);
                    step_adamw_8bit_cpu(
                        &w_vec,
                        &g_vec,
                        cpu_st,
                        numel,
                        num_blocks,
                        params.lr,
                        params.beta1,
                        params.beta2,
                        params.eps,
                        params.weight_decay,
                        params.step,
                    )
                }
                Some(AdamW8BitStorage::Empty) => {
                    let _ = adamw_bias_corrections(params.beta1, params.beta2, params.step);
                    Vec::new()
                }
                _ => panic!("Blockwise8BitAdamWState backend mismatch (expected CPU Flex storage)"),
            };

            flex_from_f32_with_dtype(w_new, [numel], &device, FloatDType::F32)
        }

        fn sparse_spike_dw_raw(
            spikes: FloatTensor<Self>,
            grad_y: FloatTensor<Self>,
        ) -> FloatTensor<Self> {
            let [n_tok_s, d_in] = spikes.shape().dims();
            let [n_tok_g, d_out] = grad_y.shape().dims();
            assert_eq!(
                n_tok_s, n_tok_g,
                "sparse_spike_dw n_tok mismatch: spikes has {n_tok_s}, grad_y has {n_tok_g}"
            );
            let device = spikes.device();
            let s_vec = flex_to_f32_vec(spikes);
            let gy_vec = flex_to_f32_vec(grad_y);
            let out_vec = sparse_spike_dw_cpu(&s_vec, &gy_vec, n_tok_s, d_in, d_out);
            flex_from_f32_with_dtype(out_vec, [d_in, d_out], &device, FloatDType::F32)
        }

        fn residual_layernorm_raw(
            residual: FloatTensor<Self>,
            delta: FloatTensor<Self>,
            weight: FloatTensor<Self>,
            bias: FloatTensor<Self>,
            eps: f32,
        ) -> (FloatTensor<Self>, FloatTensor<Self>) {
            let [b, t, d] = residual.shape().dims();
            let [db, dt, dd] = delta.shape().dims();
            assert_eq!(
                [b, t, d],
                [db, dt, dd],
                "fused_residual_layernorm shape mismatch: residual [{b}, {t}, {d}] vs delta [{db}, {dt}, {dd}]"
            );
            let [wd] = weight.shape().dims();
            let [bd] = bias.shape().dims();
            assert_eq!(wd, d, "weight len {wd} != residual last dim {d}");
            assert_eq!(bd, d, "bias len {bd} != residual last dim {d}");

            let device = residual.device();
            let r_vec = flex_to_f32_vec(residual);
            let d_vec = flex_to_f32_vec(delta);
            let w_vec = flex_to_f32_vec(weight);
            let b_vec = flex_to_f32_vec(bias);
            let (u_vec, y_vec) =
                fused_residual_layernorm_cpu(&r_vec, &d_vec, &w_vec, &b_vec, eps);
            (
                flex_from_f32_with_dtype(u_vec, [b, t, d], &device, FloatDType::F32),
                flex_from_f32_with_dtype(y_vec, [b, t, d], &device, FloatDType::F32),
            )
        }

        fn quantize_grad_blockwise_int8_raw(
            grad_1d: FloatTensor<Self>,
            slot: Int8PacketOutSlot,
        ) -> FloatTensor<Self> {
            let device = grad_1d.device();
            let g_vec = flex_to_f32_vec(grad_1d);
            let packet = quantize_grad_blockwise_int8_cpu(&g_vec);
            *slot.0.lock().expect("Int8PacketOutSlot mutex poisoned") = Some(packet);
            Flex::float_empty(Shape::new([0]), &device, FloatDType::F32)
        }

        fn dequantize_grad_blockwise_int8_raw(
            probe: FloatTensor<Self>,
            packet: PacketRef,
        ) -> FloatTensor<Self> {
            let device = probe.device();
            // SAFETY: `packet` is a live shared reference for the synchronous duration of this call.
            let pkt = unsafe { packet.as_ref() };
            let out_vec = dequantize_grad_blockwise_int8_cpu(pkt);
            flex_from_f32_with_dtype(out_vec, [pkt.numel], &device, FloatDType::F32)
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
    impl TrainFastBackend for Cube {
        fn ternary_weight_quant_raw(
            weight_f32: FloatTensor<Self>,
            eps: f32,
        ) -> TernaryQuantTensors<Self> {
            let weight = ensure_contiguous_cube(weight_f32, FloatDType::F32);
            let [d_in, d_out] = weight.shape().dims();
            let client = weight.client.clone();
            let device = weight.device.clone();

            let handles =
                launch_fused_ternary_weight_quant(&client, weight.handle, d_in, d_out, eps);

            TernaryQuantTensors {
                w_q_f32: cube_tensor_from_handle(
                    client.clone(),
                    device.clone(),
                    Shape::new([d_in, d_out]),
                    handles.w_q_f32,
                    FloatDType::F32,
                ),
                w_q_bf16: cube_tensor_from_handle(
                    client.clone(),
                    device.clone(),
                    Shape::new([d_in, d_out]),
                    handles.w_q_bf16,
                    FloatDType::BF16,
                ),
                gamma_f32: cube_tensor_from_handle(
                    client.clone(),
                    device.clone(),
                    Shape::new([1]),
                    handles.gamma_f32,
                    FloatDType::F32,
                ),
                zero_ratio_f32: cube_tensor_from_handle(
                    client,
                    device,
                    Shape::new([1]),
                    handles.zero_ratio_f32,
                    FloatDType::F32,
                ),
            }
        }

        fn int8_ternary_gemm_3d_raw(
            x_int_or_q: FloatTensor<Self>,
            _w_q_f32: FloatTensor<Self>,
            w_q_bf16: FloatTensor<Self>,
            act_scale_f32: OptionalFloatTensor<Self>,
            gamma_f32: FloatTensor<Self>,
            out_bf16: bool,
        ) -> FloatTensor<Self> {
            let x_dtype = if x_int_or_q.dtype == DType::BF16 {
                FloatDType::BF16
            } else {
                FloatDType::F32
            };
            let x = ensure_contiguous_cube(x_int_or_q, x_dtype);
            let w_bf16 = ensure_contiguous_cube(w_q_bf16, FloatDType::BF16);
            let gamma = ensure_contiguous_cube(gamma_f32, FloatDType::F32);

            let [batch, seq_len, d_in] = x.shape().dims();
            let [w_in, d_out] = w_bf16.shape().dims();
            assert_eq!(
                d_in, w_in,
                "int8_ternary_gemm_3d d_in mismatch: x has {d_in}, cached weight has {w_in}"
            );

            let scale_handle = match act_scale_f32 {
                OptionalFloatTensor::Some(s) => {
                    let [sb, st, s1] = s.shape().dims();
                    assert_eq!(
                        [sb, st, s1],
                        [batch, seq_len, 1],
                        "act_scale_f32 shape [{sb}, {st}, {s1}] must match [{batch}, {seq_len}, 1]"
                    );
                    Some(ensure_contiguous_cube(s, FloatDType::F32).handle)
                }
                OptionalFloatTensor::None => None,
            };

            let client = x.client.clone();
            let device = x.device.clone();
            let m = batch * seq_len;
            let out_dtype = if out_bf16 {
                FloatDType::BF16
            } else {
                FloatDType::F32
            };

            if m == 0 || d_in == 0 || d_out == 0 {
                return Cube::float_empty(
                    Shape::new([batch, seq_len, d_out]),
                    &device,
                    out_dtype,
                );
            }

            let out_h = match (x_dtype, out_bf16) {
                (FloatDType::BF16, true) => launch_int8_ternary_gemm_typed::<bf16, bf16>(
                    &client,
                    x.handle,
                    w_bf16.handle,
                    scale_handle,
                    gamma.handle,
                    m,
                    d_in,
                    d_out,
                ),
                (FloatDType::BF16, false) => launch_int8_ternary_gemm_typed::<bf16, f32>(
                    &client,
                    x.handle,
                    w_bf16.handle,
                    scale_handle,
                    gamma.handle,
                    m,
                    d_in,
                    d_out,
                ),
                (_, true) => launch_int8_ternary_gemm_typed::<f32, bf16>(
                    &client,
                    x.handle,
                    w_bf16.handle,
                    scale_handle,
                    gamma.handle,
                    m,
                    d_in,
                    d_out,
                ),
                (_, false) => launch_int8_ternary_gemm_typed::<f32, f32>(
                    &client,
                    x.handle,
                    w_bf16.handle,
                    scale_handle,
                    gamma.handle,
                    m,
                    d_in,
                    d_out,
                ),
            };

            cube_tensor_from_handle(
                client,
                device,
                Shape::new([batch, seq_len, d_out]),
                out_h,
                out_dtype,
            )
        }

        fn ln_tokenshift_quant_forward_raw(
            x_f32: FloatTensor<Self>,
            ln_gamma: FloatTensor<Self>,
            ln_beta: OptionalFloatTensor<Self>,
            time_mix: FloatTensor<Self>,
            ln_eps: f32,
        ) -> FusedLnShiftQuantTensors<Self> {
            let x = ensure_contiguous_cube(x_f32, FloatDType::F32);
            let gamma = ensure_contiguous_cube(ln_gamma, FloatDType::F32);
            let beta_h = match ln_beta {
                OptionalFloatTensor::Some(b) => {
                    Some(ensure_contiguous_cube(b, FloatDType::F32).handle)
                }
                OptionalFloatTensor::None => None,
            };
            let tm = ensure_contiguous_cube(time_mix, FloatDType::F32);

            let [batch, seq_len, channels] = x.shape().dims();
            let client = x.client.clone();
            let device = x.device.clone();

            let handles = launch_fused_ln_tokenshift_quant_forward(
                &client,
                x.handle,
                gamma.handle,
                beta_h,
                tm.handle,
                batch,
                seq_len,
                channels,
                ln_eps,
            );

            let shape_btc = Shape::new([batch, seq_len, channels]);
            FusedLnShiftQuantTensors {
                h_ln_f32: cube_tensor_from_handle(
                    client.clone(),
                    device.clone(),
                    shape_btc.clone(),
                    handles.h_ln_f32,
                    FloatDType::F32,
                ),
                x_shifted_f32: cube_tensor_from_handle(
                    client.clone(),
                    device.clone(),
                    shape_btc.clone(),
                    handles.x_shifted_f32,
                    FloatDType::F32,
                ),
                x_q_f32: cube_tensor_from_handle(
                    client.clone(),
                    device.clone(),
                    shape_btc,
                    handles.x_q_f32,
                    FloatDType::F32,
                ),
                act_scale_f32: cube_tensor_from_handle(
                    client,
                    device,
                    Shape::new([batch, seq_len, 1]),
                    handles.act_scale_f32,
                    FloatDType::F32,
                ),
            }
        }

        fn ln_tokenshift_backward_raw(
            grad_x_shifted: FloatTensor<Self>,
            grad_h_ln_extra: OptionalFloatTensor<Self>,
            x_f32: FloatTensor<Self>,
            ln_gamma: FloatTensor<Self>,
            ln_beta: OptionalFloatTensor<Self>,
            time_mix: FloatTensor<Self>,
            ln_eps: f32,
        ) -> FusedLnShiftBackwardTensors<Self> {
            let g_sh = ensure_contiguous_cube(grad_x_shifted, FloatDType::F32);
            let g_ex_h = match grad_h_ln_extra {
                OptionalFloatTensor::Some(g) => {
                    Some(ensure_contiguous_cube(g, FloatDType::F32).handle)
                }
                OptionalFloatTensor::None => None,
            };
            let x = ensure_contiguous_cube(x_f32, FloatDType::F32);
            let gamma = ensure_contiguous_cube(ln_gamma, FloatDType::F32);
            let beta_h = match ln_beta {
                OptionalFloatTensor::Some(b) => {
                    Some(ensure_contiguous_cube(b, FloatDType::F32).handle)
                }
                OptionalFloatTensor::None => None,
            };
            let tm = ensure_contiguous_cube(time_mix, FloatDType::F32);

            let [batch, seq_len, channels] = x.shape().dims();
            let client = x.client.clone();
            let device = x.device.clone();

            if batch == 0 || seq_len == 0 || channels == 0 {
                let grad_x = Cube::float_empty(
                    Shape::new([batch, seq_len, channels]),
                    &device,
                    FloatDType::F32,
                );
                let grad_ln_gamma =
                    Cube::float_zeros(Shape::new([channels]), &device, FloatDType::F32);
                let grad_time_mix =
                    Cube::float_zeros(Shape::new([channels]), &device, FloatDType::F32);
                return if beta_h.is_some() {
                    FusedLnShiftBackwardTensors::WithBeta {
                        grad_x,
                        grad_ln_gamma,
                        grad_ln_beta: Cube::float_zeros(
                            Shape::new([channels]),
                            &device,
                            FloatDType::F32,
                        ),
                        grad_time_mix,
                    }
                } else {
                    FusedLnShiftBackwardTensors::NoBeta {
                        grad_x,
                        grad_ln_gamma,
                        grad_time_mix,
                    }
                };
            }

            let handles = launch_fused_ln_tokenshift_backward(
                &client,
                g_sh.handle,
                g_ex_h,
                x.handle,
                gamma.handle,
                beta_h,
                tm.handle,
                batch,
                seq_len,
                channels,
                ln_eps,
            );

            let total_rows = batch * seq_len;
            let rows_shape = Shape::new([total_rows, channels]);
            let c_shape = Shape::new([channels]);

            let reduce_rows = |h: Handle| -> FloatTensor<Cube> {
                let rows_t = cube_tensor_from_handle(
                    client.clone(),
                    device.clone(),
                    rows_shape.clone(),
                    h,
                    FloatDType::F32,
                );
                let summed = Cube::float_sum_dim(rows_t, 0);
                Cube::float_reshape(summed, c_shape.clone())
            };

            let grad_ln_gamma = reduce_rows(handles.grad_gamma_rows_f32);
            let grad_ln_beta_opt = handles.grad_beta_rows_f32.map(reduce_rows);
            let grad_time_mix = reduce_rows(handles.grad_time_mix_rows_f32);
            let grad_x = cube_tensor_from_handle(
                client,
                device,
                Shape::new([batch, seq_len, channels]),
                handles.grad_x_f32,
                FloatDType::F32,
            );

            match grad_ln_beta_opt {
                Some(grad_ln_beta) => FusedLnShiftBackwardTensors::WithBeta {
                    grad_x,
                    grad_ln_gamma,
                    grad_ln_beta,
                    grad_time_mix,
                },
                None => FusedLnShiftBackwardTensors::NoBeta {
                    grad_x,
                    grad_ln_gamma,
                    grad_time_mix,
                },
            }
        }

        fn ln_tokenshift_ste_autodiff(
            x_f32: FloatTensor<Self>,
            ln_gamma: FloatTensor<Self>,
            ln_beta: OptionalFloatTensor<Self>,
            time_mix: FloatTensor<Self>,
            ln_eps: f32,
        ) -> FusedLnShiftSteTensors<Self> {
            let fwd = Self::ln_tokenshift_quant_forward_raw(
                x_f32, ln_gamma, ln_beta, time_mix, ln_eps,
            );
            FusedLnShiftSteTensors {
                h_ln_f32: fwd.h_ln_f32,
                x_q_ste: fwd.x_q_f32,
                act_scale_f32: fwd.act_scale_f32,
            }
        }

        fn adamw_fp32_step_1d_raw(
            weight_1d: FloatTensor<Self>,
            grad_1d: FloatTensor<Self>,
            m_1d: FloatTensor<Self>,
            v_1d: FloatTensor<Self>,
            params: AdamWParams,
        ) -> (FloatTensor<Self>, FloatTensor<Self>, FloatTensor<Self>) {
            let w = ensure_contiguous_cube(weight_1d, FloatDType::F32);
            let g = ensure_contiguous_cube(grad_1d, FloatDType::F32);
            let m = ensure_contiguous_cube(m_1d, FloatDType::F32);
            let v = ensure_contiguous_cube(v_1d, FloatDType::F32);

            let [numel] = w.shape().dims();
            let client = w.client.clone();
            let device = w.device.clone();

            let (wh, mh, vh) = launch_fused_adamw_fp32(
                &client,
                w.handle,
                g.handle,
                m.handle,
                v.handle,
                numel,
                params.lr,
                params.beta1,
                params.beta2,
                params.eps,
                params.weight_decay,
                params.step,
            );

            let shape = Shape::new([numel]);
            (
                cube_tensor_from_handle(
                    client.clone(),
                    device.clone(),
                    shape.clone(),
                    wh,
                    FloatDType::F32,
                ),
                cube_tensor_from_handle(
                    client.clone(),
                    device.clone(),
                    shape.clone(),
                    mh,
                    FloatDType::F32,
                ),
                cube_tensor_from_handle(client, device, shape, vh, FloatDType::F32),
            )
        }

        fn init_8bit_storage_raw(
            probe: FloatTensor<Self>,
            _numel: usize,
            num_blocks: usize,
            slot: StorageSlot,
        ) -> FloatTensor<Self> {
            let gpu_st = init_gpu_8bit_storage(probe.client.clone(), num_blocks);
            *slot.0.lock().expect("StorageSlot mutex poisoned") =
                Some(AdamW8BitStorage::Gpu(Box::new(gpu_st)));
            probe
        }

        fn adamw_8bit_step_1d_raw(
            weight_1d: FloatTensor<Self>,
            grad_1d: FloatTensor<Self>,
            params: AdamWParams,
            slot: StorageSlot,
        ) -> FloatTensor<Self> {
            let w = ensure_contiguous_cube(weight_1d, FloatDType::F32);
            let g = ensure_contiguous_cube(grad_1d, FloatDType::F32);
            let [numel] = w.shape().dims();
            let client = w.client.clone();
            let device = w.device.clone();

            let mut guard = slot.0.lock().expect("StorageSlot mutex poisoned");
            let wh = match guard.as_mut() {
                Some(AdamW8BitStorage::Gpu(gpu_st)) => launch_adamw_8bit_gpu(
                    w.handle,
                    g.handle,
                    gpu_st.as_mut(),
                    numel,
                    params.lr,
                    params.beta1,
                    params.beta2,
                    params.eps,
                    params.weight_decay,
                    params.step,
                ),
                Some(AdamW8BitStorage::Empty) => {
                    let _ = adamw_bias_corrections(params.beta1, params.beta2, params.step);
                    client.empty(size_of::<f32>())
                }
                _ => panic!("Blockwise8BitAdamWState backend mismatch (expected Cube GPU storage)"),
            };

            cube_tensor_from_handle(client, device, Shape::new([numel]), wh, FloatDType::F32)
        }

        fn sparse_spike_dw_raw(
            spikes: FloatTensor<Self>,
            grad_y: FloatTensor<Self>,
        ) -> FloatTensor<Self> {
            let s = ensure_contiguous_cube(spikes, FloatDType::F32);
            let gy = ensure_contiguous_cube(grad_y, FloatDType::F32);
            let [n_tok_s, d_in] = s.shape().dims();
            let [n_tok_g, d_out] = gy.shape().dims();
            assert_eq!(
                n_tok_s, n_tok_g,
                "sparse_spike_dw n_tok mismatch: spikes has {n_tok_s}, grad_y has {n_tok_g}"
            );
            let client = s.client.clone();
            let device = s.device.clone();

            if d_in == 0 || d_out == 0 {
                return Cube::float_empty(Shape::new([d_in, d_out]), &device, FloatDType::F32);
            }
            if n_tok_s == 0 {
                return Cube::float_zeros(Shape::new([d_in, d_out]), &device, FloatDType::F32);
            }

            let out_h = launch_sparse_spike_dw(&client, s.handle, gy.handle, n_tok_s, d_in, d_out);
            cube_tensor_from_handle(client, device, Shape::new([d_in, d_out]), out_h, FloatDType::F32)
        }

        fn residual_layernorm_raw(
            residual: FloatTensor<Self>,
            delta: FloatTensor<Self>,
            weight: FloatTensor<Self>,
            bias: FloatTensor<Self>,
            eps: f32,
        ) -> (FloatTensor<Self>, FloatTensor<Self>) {
            let r = ensure_contiguous_cube(residual, FloatDType::F32);
            let d_t = ensure_contiguous_cube(delta, FloatDType::F32);
            let w = ensure_contiguous_cube(weight, FloatDType::F32);
            let b_t = ensure_contiguous_cube(bias, FloatDType::F32);

            let [b, t, d] = r.shape().dims();
            let [db, dt, dd] = d_t.shape().dims();
            assert_eq!(
                [b, t, d],
                [db, dt, dd],
                "fused_residual_layernorm shape mismatch: residual [{b}, {t}, {d}] vs delta [{db}, {dt}, {dd}]"
            );
            let [wd] = w.shape().dims();
            let [bd] = b_t.shape().dims();
            assert_eq!(wd, d, "weight len {wd} != residual last dim {d}");
            assert_eq!(bd, d, "bias len {bd} != residual last dim {d}");

            let client = r.client.clone();
            let device = r.device.clone();
            let total_rows = b * t;
            let shape = Shape::new([b, t, d]);

            if total_rows == 0 || d == 0 {
                return (
                    Cube::float_empty(shape.clone(), &device, FloatDType::F32),
                    Cube::float_empty(shape, &device, FloatDType::F32),
                );
            }

            let (u_h, y_h) = launch_fused_residual_layernorm(
                &client,
                r.handle,
                d_t.handle,
                w.handle,
                b_t.handle,
                total_rows,
                d,
                eps,
            );

            (
                cube_tensor_from_handle(
                    client.clone(),
                    device.clone(),
                    shape.clone(),
                    u_h,
                    FloatDType::F32,
                ),
                cube_tensor_from_handle(client, device, shape, y_h, FloatDType::F32),
            )
        }

        fn quantize_grad_blockwise_int8_raw(
            grad_1d: FloatTensor<Self>,
            slot: Int8PacketOutSlot,
        ) -> FloatTensor<Self> {
            let is_bf16 = grad_1d.dtype == DType::BF16;
            let grad = ensure_contiguous_cube(
                grad_1d,
                if is_bf16 {
                    FloatDType::BF16
                } else {
                    FloatDType::F32
                },
            );
            let [numel] = grad.shape().dims();
            let client = grad.client.clone();
            let device = grad.device.clone();

            let packet = if numel == 0 {
                GpuInt8GradPacket {
                    q_i8: Vec::new(),
                    scales_f32: Vec::new(),
                    numel: 0,
                }
            } else {
                let (q_packed_h, scales_h, _packed_words, num_blocks) = if is_bf16 {
                    launch_quantize_grad_blockwise_int8_typed::<bf16>(&client, grad.handle, numel)
                } else {
                    launch_quantize_grad_blockwise_int8_typed::<f32>(&client, grad.handle, numel)
                };

                // Exact ~1 B/elem (packed u32) + 4 B/256-elem (FP32 scales) D2H transfers.
                let q_bytes = client
                    .read_one(q_packed_h)
                    .expect("failed to download GPU INT8 quantized gradients");
                let scale_bytes = client
                    .read_one(scales_h)
                    .expect("failed to download GPU INT8 block scales");

                let q_i8: Vec<i8> = if cfg!(target_endian = "little") {
                    q_bytes[..numel].iter().map(|&b| b as i8).collect()
                } else {
                    let words = u32::from_bytes(&q_bytes);
                    let mut out = Vec::with_capacity(numel);
                    for (w_idx, &w) in words.iter().enumerate() {
                        let base = w_idx * 4;
                        for lane in 0..4 {
                            if base + lane < numel {
                                out.push(((w >> (lane * 8)) & 0xFF) as u8 as i8);
                            }
                        }
                    }
                    out
                };
                let scales_f32 = f32::from_bytes(&scale_bytes)[..num_blocks].to_vec();

                GpuInt8GradPacket {
                    q_i8,
                    scales_f32,
                    numel,
                }
            };

            *slot.0.lock().expect("Int8PacketOutSlot mutex poisoned") = Some(packet);
            Cube::float_empty(Shape::new([0]), &device, FloatDType::F32)
        }

        fn dequantize_grad_blockwise_int8_raw(
            probe: FloatTensor<Self>,
            packet: PacketRef,
        ) -> FloatTensor<Self> {
            let client = probe.client.clone();
            let device = probe.device.clone();
            // SAFETY: `packet` is a live shared reference for the synchronous duration of this call.
            let pkt = unsafe { packet.as_ref() };
            let numel = pkt.numel;
            if numel == 0 {
                return Cube::float_empty(Shape::new([0]), &device, FloatDType::F32);
            }

            let packed_words = numel.div_ceil(4);
            // Exact ~1 B/elem (packed u32) + 4 B/256-elem (FP32 scales) H2D transfers.
            let q_packed_h = if cfg!(target_endian = "little") && numel.is_multiple_of(4) {
                client.create_from_slice(i8::as_bytes(&pkt.q_i8))
            } else {
                let mut words = vec![0u32; packed_words];
                for (idx, &q) in pkt.q_i8.iter().enumerate() {
                    words[idx / 4] |= ((q as u8) as u32) << ((idx % 4) * 8);
                }
                client.create_from_slice(u32::as_bytes(&words))
            };
            let scales_h = client.create_from_slice(f32::as_bytes(&pkt.scales_f32));

            let out_h =
                launch_dequantize_grad_blockwise_int8(&client, q_packed_h, scales_h, numel);
            cube_tensor_from_handle(client, device, Shape::new([numel]), out_h, FloatDType::F32)
        }
    }

    // ------------------------------------------------------------------------
    // Custom Autodiff Backward Nodes for Fused LayerNorm + TokenShift + STE
    // ------------------------------------------------------------------------

    #[inline]
    fn match_grad_dtype<B: Backend>(grad: FloatTensor<B>, target: FloatDType) -> FloatTensor<B> {
        if grad.dtype() == DType::from(target) {
            grad
        } else {
            B::float_cast(grad, target)
        }
    }

    #[derive(Debug)]
    struct FusedLnOnlyBackwardNoBeta;

    impl<B: Backend + TrainFastBackend> Backward<B, 2> for FusedLnOnlyBackwardNoBeta {
        type State = (FloatTensor<B>, FloatTensor<B>, f32, FloatDType, FloatDType);

        fn backward(
            self,
            ops: Ops<Self::State, 2>,
            grads: &mut Gradients,
            _checkpointer: &mut Checkpointer,
        ) {
            let [node_x, node_gamma] = ops.parents;
            let grad_h_ln = grads.consume::<B>(&ops.node);
            let (x_saved, gamma_saved, ln_eps, x_dt, g_dt) = ops.state;

            let shape_btc = x_saved.shape();
            let [_, _, c] = shape_btc.dims();
            let dev = x_saved.device();
            let zero_shift_grad = B::float_zeros(shape_btc, &dev, FloatDType::F32);
            let zero_tm = B::float_zeros(Shape::new([c]), &dev, FloatDType::F32);

            let bwd = B::ln_tokenshift_backward_raw(
                zero_shift_grad,
                OptionalFloatTensor::Some(grad_h_ln),
                x_saved,
                gamma_saved,
                OptionalFloatTensor::None,
                zero_tm,
                ln_eps,
            );
            let (gx, gg) = match bwd {
                FusedLnShiftBackwardTensors::NoBeta {
                    grad_x,
                    grad_ln_gamma,
                    ..
                }
                | FusedLnShiftBackwardTensors::WithBeta {
                    grad_x,
                    grad_ln_gamma,
                    ..
                } => (grad_x, grad_ln_gamma),
            };
            if let Some(node) = node_x {
                grads.register::<B>(node.id, match_grad_dtype::<B>(gx, x_dt));
            }
            if let Some(node) = node_gamma {
                grads.register::<B>(node.id, match_grad_dtype::<B>(gg, g_dt));
            }
        }
    }

    #[derive(Debug)]
    struct FusedLnOnlyBackwardWithBeta;

    impl<B: Backend + TrainFastBackend> Backward<B, 3> for FusedLnOnlyBackwardWithBeta {
        type State = (
            FloatTensor<B>,
            FloatTensor<B>,
            FloatTensor<B>,
            f32,
            FloatDType,
            FloatDType,
            FloatDType,
        );

        fn backward(
            self,
            ops: Ops<Self::State, 3>,
            grads: &mut Gradients,
            _checkpointer: &mut Checkpointer,
        ) {
            let [node_x, node_gamma, node_beta] = ops.parents;
            let grad_h_ln = grads.consume::<B>(&ops.node);
            let (x_saved, gamma_saved, beta_saved, ln_eps, x_dt, g_dt, b_dt) = ops.state;

            let shape_btc = x_saved.shape();
            let [_, _, c] = shape_btc.dims();
            let dev = x_saved.device();
            let zero_shift_grad = B::float_zeros(shape_btc, &dev, FloatDType::F32);
            let zero_tm = B::float_zeros(Shape::new([c]), &dev, FloatDType::F32);

            let bwd = B::ln_tokenshift_backward_raw(
                zero_shift_grad,
                OptionalFloatTensor::Some(grad_h_ln),
                x_saved,
                gamma_saved,
                OptionalFloatTensor::Some(beta_saved),
                zero_tm,
                ln_eps,
            );
            let (gx, gg, gb_opt) = match bwd {
                FusedLnShiftBackwardTensors::WithBeta {
                    grad_x,
                    grad_ln_gamma,
                    grad_ln_beta,
                    ..
                } => (grad_x, grad_ln_gamma, Some(grad_ln_beta)),
                FusedLnShiftBackwardTensors::NoBeta {
                    grad_x,
                    grad_ln_gamma,
                    ..
                } => (grad_x, grad_ln_gamma, None),
            };
            if let Some(node) = node_x {
                grads.register::<B>(node.id, match_grad_dtype::<B>(gx, x_dt));
            }
            if let Some(node) = node_gamma {
                grads.register::<B>(node.id, match_grad_dtype::<B>(gg, g_dt));
            }
            if let (Some(node), Some(gb)) = (node_beta, gb_opt) {
                grads.register::<B>(node.id, match_grad_dtype::<B>(gb, b_dt));
            }
        }
    }

    #[derive(Debug)]
    struct FusedTokenShiftSteBackward;

    impl<B: Backend + TrainFastBackend> Backward<B, 2> for FusedTokenShiftSteBackward {
        type State = (
            FloatTensor<B>,
            FloatTensor<B>,
            FloatTensor<B>,
            FloatDType,
            FloatDType,
        );

        fn backward(
            self,
            ops: Ops<Self::State, 2>,
            grads: &mut Gradients,
            _checkpointer: &mut Checkpointer,
        ) {
            let [node_h_ln, node_time_mix] = ops.parents;
            let grad_x_q_ste = grads.consume::<B>(&ops.node);
            let (h_ln, time_mix, act_scale, h_dt, tm_dt) = ops.state;

            let [batch, seq_len, channels] = h_ln.shape().dims();
            let shape_btc = Shape::new([batch, seq_len, channels]);
            let dev = h_ln.device();

            // Unit-scale STE: x_q_ste = x_q + (x_shifted - detach(x_shifted)) / act_scale
            // => dL / d(x_shifted) = (dL / d(x_q_ste)) / act_scale
            // IMPORTANT: Low-level `B::float_div` / `B::float_mul` require explicit `B::float_expand`
            // on CubeCL/CUDA; un-expanded `[B, T, 1]` or `[1, 1, C]` reads out-of-bounds VRAM!
            let grad_q_f32 = match_grad_dtype::<B>(grad_x_q_ste, FloatDType::F32);
            let act_scale_exp = B::float_expand(act_scale, shape_btc.clone());
            let grad_x_shifted = B::float_div(grad_q_f32, act_scale_exp);

            let tm_3d = B::float_reshape(time_mix, Shape::new([1, 1, channels]));

            if node_time_mix.is_some() {
                let h_prev = if seq_len <= 1 {
                    B::float_zeros(shape_btc.clone(), &dev, FloatDType::F32)
                } else {
                    let z0 =
                        B::float_zeros(Shape::new([batch, 1, channels]), &dev, FloatDType::F32);
                    let tail = B::float_slice(
                        h_ln.clone(),
                        &[
                            burn::tensor::Slice::from(0..batch),
                            burn::tensor::Slice::from(0..(seq_len - 1)),
                            burn::tensor::Slice::from(0..channels),
                        ],
                    );
                    B::float_cat(vec![z0, tail], 1)
                };
                let diff = B::float_sub(h_ln, h_prev);
                let prod = B::float_mul(grad_x_shifted.clone(), diff);
                let sum_b = B::float_sum_dim(prod, 0);
                let sum_bt = B::float_sum_dim(sum_b, 1);
                let grad_tm = B::float_reshape(sum_bt, Shape::new([channels]));
                if let Some(node) = node_time_mix {
                    grads.register::<B>(node.id, match_grad_dtype::<B>(grad_tm, tm_dt));
                }
            }

            if let Some(node) = node_h_ln {
                let tm_exp = B::float_expand(tm_3d.clone(), shape_btc.clone());
                let term_curr = B::float_mul(grad_x_shifted.clone(), tm_exp);
                let grad_h = if seq_len <= 1 {
                    term_curr
                } else {
                    let next_slice = B::float_slice(
                        grad_x_shifted,
                        &[
                            burn::tensor::Slice::from(0..batch),
                            burn::tensor::Slice::from(1..seq_len),
                            burn::tensor::Slice::from(0..channels),
                        ],
                    );
                    let z_last =
                        B::float_zeros(Shape::new([batch, 1, channels]), &dev, FloatDType::F32);
                    let g_next = B::float_cat(vec![next_slice, z_last], 1);
                    let one_minus_tm = B::float_add_scalar(B::float_neg(tm_3d), 1.0.into());
                    let one_minus_tm_exp = B::float_expand(one_minus_tm, shape_btc);
                    let term_next = B::float_mul(g_next, one_minus_tm_exp);
                    B::float_add(term_curr, term_next)
                };
                grads.register::<B>(node.id, match_grad_dtype::<B>(grad_h, h_dt));
            }
        }
    }

    #[derive(Debug)]
    struct FusedResidualAddBackward;

    impl<B: Backend> Backward<B, 2> for FusedResidualAddBackward {
        type State = (FloatDType, FloatDType);

        fn backward(
            self,
            ops: Ops<Self::State, 2>,
            grads: &mut Gradients,
            _checkpointer: &mut Checkpointer,
        ) {
            let [node_r, node_d] = ops.parents;
            let grad_u = grads.consume::<B>(&ops.node);
            let (r_dt, d_dt) = ops.state;
            if let Some(node) = node_r {
                grads.register::<B>(node.id, match_grad_dtype::<B>(grad_u.clone(), r_dt));
            }
            if let Some(node) = node_d {
                grads.register::<B>(node.id, match_grad_dtype::<B>(grad_u, d_dt));
            }
        }
    }

    impl<B: Backend + TrainFastBackend, C: CheckpointStrategy> TrainFastBackend for Autodiff<B, C> {
        fn ternary_weight_quant_raw(
            weight_f32: FloatTensor<Self>,
            eps: f32,
        ) -> TernaryQuantTensors<Self> {
            let out = B::ternary_weight_quant_raw(weight_f32.into_primitive(), eps);
            TernaryQuantTensors {
                w_q_f32: Self::from_inner(out.w_q_f32),
                w_q_bf16: Self::from_inner(out.w_q_bf16),
                gamma_f32: Self::from_inner(out.gamma_f32),
                zero_ratio_f32: Self::from_inner(out.zero_ratio_f32),
            }
        }

        fn int8_ternary_gemm_3d_raw(
            x_int_or_q: FloatTensor<Self>,
            w_q_f32: FloatTensor<Self>,
            w_q_bf16: FloatTensor<Self>,
            act_scale_f32: OptionalFloatTensor<Self>,
            gamma_f32: FloatTensor<Self>,
            out_bf16: bool,
        ) -> FloatTensor<Self> {
            let scale_inner = match act_scale_f32 {
                OptionalFloatTensor::Some(s) => OptionalFloatTensor::Some(s.into_primitive()),
                OptionalFloatTensor::None => OptionalFloatTensor::None,
            };
            Self::from_inner(B::int8_ternary_gemm_3d_raw(
                x_int_or_q.into_primitive(),
                w_q_f32.into_primitive(),
                w_q_bf16.into_primitive(),
                scale_inner,
                gamma_f32.into_primitive(),
                out_bf16,
            ))
        }

        fn ln_tokenshift_quant_forward_raw(
            x_f32: FloatTensor<Self>,
            ln_gamma: FloatTensor<Self>,
            ln_beta: OptionalFloatTensor<Self>,
            time_mix: FloatTensor<Self>,
            ln_eps: f32,
        ) -> FusedLnShiftQuantTensors<Self> {
            let beta_inner = match ln_beta {
                OptionalFloatTensor::Some(b) => OptionalFloatTensor::Some(b.into_primitive()),
                OptionalFloatTensor::None => OptionalFloatTensor::None,
            };
            let out = B::ln_tokenshift_quant_forward_raw(
                x_f32.into_primitive(),
                ln_gamma.into_primitive(),
                beta_inner,
                time_mix.into_primitive(),
                ln_eps,
            );
            FusedLnShiftQuantTensors {
                h_ln_f32: Self::from_inner(out.h_ln_f32),
                x_shifted_f32: Self::from_inner(out.x_shifted_f32),
                x_q_f32: Self::from_inner(out.x_q_f32),
                act_scale_f32: Self::from_inner(out.act_scale_f32),
            }
        }

        fn ln_tokenshift_backward_raw(
            grad_x_shifted: FloatTensor<Self>,
            grad_h_ln_extra: OptionalFloatTensor<Self>,
            x_f32: FloatTensor<Self>,
            ln_gamma: FloatTensor<Self>,
            ln_beta: OptionalFloatTensor<Self>,
            time_mix: FloatTensor<Self>,
            ln_eps: f32,
        ) -> FusedLnShiftBackwardTensors<Self> {
            let extra_inner = match grad_h_ln_extra {
                OptionalFloatTensor::Some(g) => OptionalFloatTensor::Some(g.into_primitive()),
                OptionalFloatTensor::None => OptionalFloatTensor::None,
            };
            let beta_inner = match ln_beta {
                OptionalFloatTensor::Some(b) => OptionalFloatTensor::Some(b.into_primitive()),
                OptionalFloatTensor::None => OptionalFloatTensor::None,
            };
            let out = B::ln_tokenshift_backward_raw(
                grad_x_shifted.into_primitive(),
                extra_inner,
                x_f32.into_primitive(),
                ln_gamma.into_primitive(),
                beta_inner,
                time_mix.into_primitive(),
                ln_eps,
            );
            match out {
                FusedLnShiftBackwardTensors::WithBeta {
                    grad_x,
                    grad_ln_gamma,
                    grad_ln_beta,
                    grad_time_mix,
                } => FusedLnShiftBackwardTensors::WithBeta {
                    grad_x: Self::from_inner(grad_x),
                    grad_ln_gamma: Self::from_inner(grad_ln_gamma),
                    grad_ln_beta: Self::from_inner(grad_ln_beta),
                    grad_time_mix: Self::from_inner(grad_time_mix),
                },
                FusedLnShiftBackwardTensors::NoBeta {
                    grad_x,
                    grad_ln_gamma,
                    grad_time_mix,
                } => FusedLnShiftBackwardTensors::NoBeta {
                    grad_x: Self::from_inner(grad_x),
                    grad_ln_gamma: Self::from_inner(grad_ln_gamma),
                    grad_time_mix: Self::from_inner(grad_time_mix),
                },
            }
        }

        fn ln_tokenshift_ste_autodiff(
            x_f32: FloatTensor<Self>,
            ln_gamma: FloatTensor<Self>,
            ln_beta: OptionalFloatTensor<Self>,
            time_mix: FloatTensor<Self>,
            ln_eps: f32,
        ) -> FusedLnShiftSteTensors<Self> {
            let x_dt: FloatDType = x_f32.dtype().into();
            let g_dt: FloatDType = ln_gamma.dtype().into();
            let tm_dt: FloatDType = time_mix.dtype().into();

            let x_node = x_f32.node();
            let g_node = ln_gamma.node();
            let tm_node = time_mix.node();

            let x_prim = x_f32.into_primitive();
            let g_prim = ln_gamma.into_primitive();
            let tm_prim = time_mix.into_primitive();

            let (h_ln_ad, fwd) = match ln_beta {
                OptionalFloatTensor::None => {
                    let fwd = B::ln_tokenshift_quant_forward_raw(
                        x_prim.clone(),
                        g_prim.clone(),
                        OptionalFloatTensor::None,
                        tm_prim.clone(),
                        ln_eps,
                    );
                    let h_ln_ad = match FusedLnOnlyBackwardNoBeta
                        .prepare::<C>([x_node, g_node])
                        .compute_bound()
                        .stateful()
                    {
                        OpsKind::Tracked(prep) => {
                            prep.finish((x_prim, g_prim, ln_eps, x_dt, g_dt), fwd.h_ln_f32.clone())
                        }
                        OpsKind::UnTracked(prep) => prep.finish(fwd.h_ln_f32.clone()),
                    };
                    (h_ln_ad, fwd)
                }
                OptionalFloatTensor::Some(beta) => {
                    let b_dt: FloatDType = beta.dtype().into();
                    let b_node = beta.node();
                    let b_prim = beta.into_primitive();
                    let fwd = B::ln_tokenshift_quant_forward_raw(
                        x_prim.clone(),
                        g_prim.clone(),
                        OptionalFloatTensor::Some(b_prim.clone()),
                        tm_prim.clone(),
                        ln_eps,
                    );
                    let h_ln_ad = match FusedLnOnlyBackwardWithBeta
                        .prepare::<C>([x_node, g_node, b_node])
                        .compute_bound()
                        .stateful()
                    {
                        OpsKind::Tracked(prep) => prep.finish(
                            (x_prim, g_prim, b_prim, ln_eps, x_dt, g_dt, b_dt),
                            fwd.h_ln_f32.clone(),
                        ),
                        OpsKind::UnTracked(prep) => prep.finish(fwd.h_ln_f32.clone()),
                    };
                    (h_ln_ad, fwd)
                }
            };

            let h_node = h_ln_ad.node();
            let h_prim = fwd.h_ln_f32;
            let act_scale_prim = fwd.act_scale_f32;

            let x_q_ste = match FusedTokenShiftSteBackward
                .prepare::<C>([h_node, tm_node])
                .compute_bound()
                .stateful()
            {
                OpsKind::Tracked(prep) => prep.finish(
                    (
                        h_prim,
                        tm_prim,
                        act_scale_prim.clone(),
                        FloatDType::F32,
                        tm_dt,
                    ),
                    fwd.x_q_f32,
                ),
                OpsKind::UnTracked(prep) => prep.finish(fwd.x_q_f32),
            };

            FusedLnShiftSteTensors {
                h_ln_f32: h_ln_ad,
                x_q_ste,
                act_scale_f32: Self::from_inner(act_scale_prim),
            }
        }

        fn adamw_fp32_step_1d_raw(
            weight_1d: FloatTensor<Self>,
            grad_1d: FloatTensor<Self>,
            m_1d: FloatTensor<Self>,
            v_1d: FloatTensor<Self>,
            params: AdamWParams,
        ) -> (FloatTensor<Self>, FloatTensor<Self>, FloatTensor<Self>) {
            let (w, m, v) = B::adamw_fp32_step_1d_raw(
                weight_1d.into_primitive(),
                grad_1d.into_primitive(),
                m_1d.into_primitive(),
                v_1d.into_primitive(),
                params,
            );
            (
                Self::from_inner(w),
                Self::from_inner(m),
                Self::from_inner(v),
            )
        }

        fn init_8bit_storage_raw(
            probe: FloatTensor<Self>,
            numel: usize,
            num_blocks: usize,
            slot: StorageSlot,
        ) -> FloatTensor<Self> {
            Self::from_inner(B::init_8bit_storage_raw(
                probe.into_primitive(),
                numel,
                num_blocks,
                slot,
            ))
        }

        fn adamw_8bit_step_1d_raw(
            weight_1d: FloatTensor<Self>,
            grad_1d: FloatTensor<Self>,
            params: AdamWParams,
            slot: StorageSlot,
        ) -> FloatTensor<Self> {
            Self::from_inner(B::adamw_8bit_step_1d_raw(
                weight_1d.into_primitive(),
                grad_1d.into_primitive(),
                params,
                slot,
            ))
        }

        fn sparse_spike_dw_raw(
            spikes: FloatTensor<Self>,
            grad_y: FloatTensor<Self>,
        ) -> FloatTensor<Self> {
            Self::from_inner(B::sparse_spike_dw_raw(
                spikes.into_primitive(),
                grad_y.into_primitive(),
            ))
        }

        fn residual_layernorm_raw(
            residual: FloatTensor<Self>,
            delta: FloatTensor<Self>,
            weight: FloatTensor<Self>,
            bias: FloatTensor<Self>,
            eps: f32,
        ) -> (FloatTensor<Self>, FloatTensor<Self>) {
            let r_dt: FloatDType = residual.dtype().into();
            let d_dt: FloatDType = delta.dtype().into();
            let w_dt: FloatDType = weight.dtype().into();
            let b_dt: FloatDType = bias.dtype().into();

            let r_node = residual.node();
            let d_node = delta.node();
            let w_node = weight.node();
            let b_node = bias.node();

            let r_prim = residual.into_primitive();
            let d_prim = delta.into_primitive();
            let w_prim = weight.into_primitive();
            let b_prim = bias.into_primitive();

            let (u_prim, y_prim) =
                B::residual_layernorm_raw(r_prim, d_prim, w_prim.clone(), b_prim.clone(), eps);

            let u_ad = match FusedResidualAddBackward
                .prepare::<C>([r_node, d_node])
                .compute_bound()
                .stateful()
            {
                OpsKind::Tracked(prep) => prep.finish((r_dt, d_dt), u_prim.clone()),
                OpsKind::UnTracked(prep) => prep.finish(u_prim.clone()),
            };

            let u_node = u_ad.node();
            let y_ad = match FusedLnOnlyBackwardWithBeta
                .prepare::<C>([u_node, w_node, b_node])
                .compute_bound()
                .stateful()
            {
                OpsKind::Tracked(prep) => prep.finish(
                    (u_prim, w_prim, b_prim, eps, FloatDType::F32, w_dt, b_dt),
                    y_prim,
                ),
                OpsKind::UnTracked(prep) => prep.finish(y_prim),
            };

            (u_ad, y_ad)
        }

        fn quantize_grad_blockwise_int8_raw(
            grad_1d: FloatTensor<Self>,
            slot: Int8PacketOutSlot,
        ) -> FloatTensor<Self> {
            Self::from_inner(B::quantize_grad_blockwise_int8_raw(
                grad_1d.into_primitive(),
                slot,
            ))
        }

        fn dequantize_grad_blockwise_int8_raw(
            probe: FloatTensor<Self>,
            packet: PacketRef,
        ) -> FloatTensor<Self> {
            Self::from_inner(B::dequantize_grad_blockwise_int8_raw(
                probe.into_primitive(),
                packet,
            ))
        }
    }

    pub(crate) fn init_8bit_adamw_storage(
        numel: usize,
        num_blocks: usize,
        device: &burn::prelude::Device,
    ) -> AdamW8BitStorage {
        let probe = BurnTensor::<1>::zeros([1], device).without_autodiff();
        let slot = StorageSlot(Arc::new(Mutex::new(None)));
        let _ = <Dispatch as TrainFastBackend>::init_8bit_storage_raw(
            probe.into_dispatch(),
            numel,
            num_blocks,
            slot.clone(),
        );
        slot.0
            .lock()
            .expect("StorageSlot mutex poisoned")
            .take()
            .expect("init_8bit_storage_raw must populate StorageSlot")
    }
}

macro_rules! restore_autodiff_state {
    ($tensor:expr, $was_ad:expr, $strategy:expr) => {{
        let tensor = $tensor;
        if !$was_ad {
            tensor
        } else {
            let t = tensor.autodiff();
            match $strategy {
                Some(s) => t.with_gradient_checkpointing_strategy(s),
                None => t,
            }
        }
    }};
}

// ============================================================================
// Public Burn-Facing Entrypoints (Zero `<B: Backend>` Generics Exposed)
// ============================================================================

/// Launches fused 1-pass ternary weight quantization (`abs_sum` -> `gamma` -> `W_q` + `zero_ratio`)
/// on `weight_f32 [d_in, d_out]` with zero host synchronization.
pub fn fused_ternary_weight_quant(weight_f32: BurnTensor<2>, eps: f32) -> TernaryQuantOutput {
    use burn::backend::Dispatch;
    use burn_bridge::TrainFastBackend;

    let [d_in, d_out] = weight_f32.dims();
    let was_ad = weight_f32.is_autodiff();
    let strat = weight_f32.gradient_checkpointing_strategy();

    let raw_in = weight_f32.without_autodiff().cast(FloatDType::F32);
    let out = <Dispatch as TrainFastBackend>::ternary_weight_quant_raw(raw_in.into_dispatch(), eps);

    TernaryQuantOutput {
        w_q_f32: restore_autodiff_state!(
            BurnTensor::<2>::from_dispatch(out.w_q_f32),
            was_ad,
            strat
        ),
        w_q_bf16: restore_autodiff_state!(
            BurnTensor::<2>::from_dispatch(out.w_q_bf16),
            was_ad,
            strat
        ),
        gamma_f32: restore_autodiff_state!(
            BurnTensor::<1>::from_dispatch(out.gamma_f32),
            was_ad,
            strat
        ),
        zero_ratio_f32: restore_autodiff_state!(
            BurnTensor::<1>::from_dispatch(out.zero_ratio_f32),
            was_ad,
            strat
        ),
        d_in,
        d_out,
    }
}

/// Executes lossless `i8 × ternary -> i32` GEMM on rank-3 `[B, T, d_in]` inputs with an **FP32**
/// scale epilogue (`acc_i32 as f32 * row_scale * gamma`), returning `FloatDType::BF16` when
/// `out_bf16 == true` else `FloatDType::F32`.
///
/// Safely accepts inputs from either `Autodiff` or `without_autodiff` (e.g. inside manual
/// gradient-checkpointing forward passes) against a shared `cached: &TernaryQuantOutput`.
pub fn int8_ternary_gemm_3d(
    x_int_or_q: BurnTensor<3>,
    act_scale_f32: Option<BurnTensor<3>>,
    cached: &TernaryQuantOutput,
    out_bf16: bool,
) -> BurnTensor<3> {
    use burn::backend::Dispatch;
    use burn_bridge::{OptionalFloatTensor, TrainFastBackend};

    let was_ad = x_int_or_q.is_autodiff();
    let strat = x_int_or_q.gradient_checkpointing_strategy();

    let x_raw = x_int_or_q.without_autodiff();
    let w_f32_raw = cached.w_q_f32.clone().without_autodiff();
    let w_bf16_raw = cached.w_q_bf16.clone().without_autodiff();
    let gamma_raw = cached.gamma_f32.clone().without_autodiff();
    let scale_ext = match act_scale_f32 {
        Some(s) => OptionalFloatTensor::Some(s.without_autodiff().into_dispatch()),
        None => OptionalFloatTensor::None,
    };

    let out = <Dispatch as TrainFastBackend>::int8_ternary_gemm_3d_raw(
        x_raw.into_dispatch(),
        w_f32_raw.into_dispatch(),
        w_bf16_raw.into_dispatch(),
        scale_ext,
        gamma_raw.into_dispatch(),
        out_bf16,
    );

    restore_autodiff_state!(BurnTensor::<3>::from_dispatch(out), was_ad, strat)
}

/// Convenience rank-2 `[M, d_in]` wrapper around [`int8_ternary_gemm_3d`].
pub fn int8_ternary_gemm_2d(
    x_int_or_q: BurnTensor<2>,
    act_scale_f32: Option<BurnTensor<2>>,
    cached: &TernaryQuantOutput,
    out_bf16: bool,
) -> BurnTensor<2> {
    let [m, d_in] = x_int_or_q.dims();
    let x_3d = x_int_or_q.reshape([m, 1, d_in]);
    let s_3d = act_scale_f32.map(|s| s.reshape([m, 1, 1]));
    let y_3d = int8_ternary_gemm_3d(x_3d, s_3d, cached, out_bf16);
    y_3d.reshape([m, cached.d_out])
}

/// Executes fused `LayerNorm + TokenShift + Rowwise Int8 AbsMax Quant` forward pass.
///
/// Produces `FusedLnShiftQuantOutput { h_ln_f32, x_shifted_f32, x_q, act_scale_f32 }` in a single
/// fused CubeCL kernel on GPU and a single pass per token row on CPU.
pub fn fused_ln_tokenshift_quant_forward(
    x_f32: BurnTensor<3>,
    ln_gamma: BurnTensor<1>,
    ln_beta: Option<BurnTensor<1>>,
    time_mix: BurnTensor<1>,
    ln_eps: f32,
) -> FusedLnShiftQuantOutput {
    use burn::backend::Dispatch;
    use burn_bridge::{OptionalFloatTensor, TrainFastBackend};

    let was_ad = x_f32.is_autodiff();
    let strat = x_f32.gradient_checkpointing_strategy();

    let x_raw = x_f32.without_autodiff().cast(FloatDType::F32);
    let g_raw = ln_gamma.without_autodiff().cast(FloatDType::F32);
    let b_ext = match ln_beta {
        Some(b) => {
            OptionalFloatTensor::Some(b.without_autodiff().cast(FloatDType::F32).into_dispatch())
        }
        None => OptionalFloatTensor::None,
    };
    let tm_raw = time_mix.without_autodiff().cast(FloatDType::F32);

    let out = <Dispatch as TrainFastBackend>::ln_tokenshift_quant_forward_raw(
        x_raw.into_dispatch(),
        g_raw.into_dispatch(),
        b_ext,
        tm_raw.into_dispatch(),
        ln_eps,
    );

    FusedLnShiftQuantOutput {
        h_ln_f32: restore_autodiff_state!(
            BurnTensor::<3>::from_dispatch(out.h_ln_f32),
            was_ad,
            strat
        ),
        x_shifted_f32: restore_autodiff_state!(
            BurnTensor::<3>::from_dispatch(out.x_shifted_f32),
            was_ad,
            strat
        ),
        x_q: restore_autodiff_state!(BurnTensor::<3>::from_dispatch(out.x_q_f32), was_ad, strat),
        act_scale_f32: restore_autodiff_state!(
            BurnTensor::<3>::from_dispatch(out.act_scale_f32),
            was_ad,
            strat
        ),
    }
}

/// Executes fused analytical backward pass for `LayerNorm + TokenShift`, returning
/// `(grad_x, grad_ln_gamma, grad_ln_beta, grad_time_mix)` on-device.
#[allow(clippy::too_many_arguments)]
pub fn fused_ln_tokenshift_backward(
    grad_x_shifted: BurnTensor<3>,
    grad_h_ln_extra: Option<BurnTensor<3>>,
    x_f32: BurnTensor<3>,
    ln_gamma: BurnTensor<1>,
    ln_beta: Option<BurnTensor<1>>,
    time_mix: BurnTensor<1>,
    ln_eps: f32,
) -> FusedLnShiftBackwardOutput {
    use burn::backend::Dispatch;
    use burn_bridge::{OptionalFloatTensor, TrainFastBackend};

    let was_ad = x_f32.is_autodiff();
    let strat = x_f32.gradient_checkpointing_strategy();

    let g_sh_raw = grad_x_shifted.without_autodiff().cast(FloatDType::F32);
    let g_ex_ext = match grad_h_ln_extra {
        Some(g) => {
            OptionalFloatTensor::Some(g.without_autodiff().cast(FloatDType::F32).into_dispatch())
        }
        None => OptionalFloatTensor::None,
    };
    let x_raw = x_f32.without_autodiff().cast(FloatDType::F32);
    let g_raw = ln_gamma.without_autodiff().cast(FloatDType::F32);
    let b_ext = match ln_beta {
        Some(b) => {
            OptionalFloatTensor::Some(b.without_autodiff().cast(FloatDType::F32).into_dispatch())
        }
        None => OptionalFloatTensor::None,
    };
    let tm_raw = time_mix.without_autodiff().cast(FloatDType::F32);

    let out = <Dispatch as TrainFastBackend>::ln_tokenshift_backward_raw(
        g_sh_raw.into_dispatch(),
        g_ex_ext,
        x_raw.into_dispatch(),
        g_raw.into_dispatch(),
        b_ext,
        tm_raw.into_dispatch(),
        ln_eps,
    );

    let (gx, gg, gb_opt, gtm) = match out {
        burn_bridge::FusedLnShiftBackwardTensors::WithBeta {
            grad_x,
            grad_ln_gamma,
            grad_ln_beta,
            grad_time_mix,
        } => (grad_x, grad_ln_gamma, Some(grad_ln_beta), grad_time_mix),
        burn_bridge::FusedLnShiftBackwardTensors::NoBeta {
            grad_x,
            grad_ln_gamma,
            grad_time_mix,
        } => (grad_x, grad_ln_gamma, None, grad_time_mix),
    };

    let grad_ln_beta = gb_opt.map(|gb| {
        restore_autodiff_state!(BurnTensor::<1>::from_dispatch(gb), was_ad, strat)
    });

    FusedLnShiftBackwardOutput {
        grad_x: restore_autodiff_state!(BurnTensor::<3>::from_dispatch(gx), was_ad, strat),
        grad_ln_gamma: restore_autodiff_state!(
            BurnTensor::<1>::from_dispatch(gg),
            was_ad,
            strat
        ),
        grad_ln_beta,
        grad_time_mix: restore_autodiff_state!(
            BurnTensor::<1>::from_dispatch(gtm),
            was_ad,
            strat
        ),
    }
}

/// Differentiable fused `LayerNorm + TokenShift + Rowwise Int8 AbsMax Quant` STE bridge.
///
/// Returns `(h_ln_f32, x_q_ste, act_scale_f32)`:
/// - Forward pass executes [`fused_ln_tokenshift_quant_forward`] in **one single fused kernel**:
///   - `h_ln_f32`: `[B, T, C]` FP32 LayerNorm output (differentiable wrt `x_f32`, `ln_gamma`, `ln_beta`).
///   - `x_q_ste`: `[B, T, C]` carrying exact quantized integers in `[-127.0, 127.0]` on forward
///     (so `.detach()` yields `x_q_detached`) while carrying unit-scale STE backward derivative
///     `d(x_q_ste) / d(x_shifted) = 1 / act_scale_f32` (so `x_q_ste * act_scale_f32` differentiates
///     with exact STE identity `1.0` back into `time_mix`, `ln_gamma`, `ln_beta`, and `x_f32`!).
///   - `act_scale_f32`: `[B, T, 1]` detached FP32 `alpha / 127.0`.
pub fn fused_ln_tokenshift_ste(
    x_f32: BurnTensor<3>,
    ln_gamma: BurnTensor<1>,
    ln_beta: Option<BurnTensor<1>>,
    time_mix: BurnTensor<1>,
    ln_eps: f32,
) -> (BurnTensor<3>, BurnTensor<3>, BurnTensor<3>) {
    use burn::backend::Dispatch;
    use burn_bridge::{OptionalFloatTensor, TrainFastBackend};

    if !x_f32.is_autodiff() {
        let out = fused_ln_tokenshift_quant_forward(x_f32, ln_gamma, ln_beta, time_mix, ln_eps);
        return (out.h_ln_f32, out.x_q, out.act_scale_f32);
    }

    let b_ext = match ln_beta {
        Some(b) => OptionalFloatTensor::Some(b.into_dispatch()),
        None => OptionalFloatTensor::None,
    };

    let out = <Dispatch as TrainFastBackend>::ln_tokenshift_ste_autodiff(
        x_f32.into_dispatch(),
        ln_gamma.into_dispatch(),
        b_ext,
        time_mix.into_dispatch(),
        ln_eps,
    );

    (
        BurnTensor::<3>::from_dispatch(out.h_ln_f32),
        BurnTensor::<3>::from_dispatch(out.x_q_ste),
        BurnTensor::<3>::from_dispatch(out.act_scale_f32),
    )
}

/// Fused single-pass FP32 Decoupled AdamW optimizer step for arbitrary tensor rank `D`.
///
/// Safely accepts mixed `Autodiff` / non-`Autodiff` arguments (e.g. `weight_f32` from `param.val()`
/// on an `Autodiff` device together with `grad_f32` from `GradientsParams::remove` on the inner
/// device), executing all arithmetic strictly in **FP32** and returning `(weight_new, m_new, v_new)`.
#[allow(clippy::too_many_arguments)]
pub fn fused_adamw_step<const D: usize>(
    weight_f32: BurnTensor<D>,
    grad_f32: BurnTensor<D>,
    m_f32: BurnTensor<D>,
    v_f32: BurnTensor<D>,
    lr: f32,
    beta1: f32,
    beta2: f32,
    eps: f32,
    weight_decay: f32,
    step: u64,
) -> (BurnTensor<D>, BurnTensor<D>, BurnTensor<D>) {
    use burn::backend::Dispatch;
    use burn_bridge::{AdamWParams, TrainFastBackend};

    let dims = weight_f32.dims();
    assert_eq!(grad_f32.dims(), dims, "grad_f32 shape must match weight_f32");
    assert_eq!(m_f32.dims(), dims, "m_f32 shape must match weight_f32");
    assert_eq!(v_f32.dims(), dims, "v_f32 shape must match weight_f32");

    let w_ad = weight_f32.is_autodiff();
    let w_strat = weight_f32.gradient_checkpointing_strategy();
    let m_ad = m_f32.is_autodiff();
    let m_strat = m_f32.gradient_checkpointing_strategy();
    let v_ad = v_f32.is_autodiff();
    let v_strat = v_f32.gradient_checkpointing_strategy();

    let numel: usize = dims.iter().product();
    let w_1d = weight_f32
        .without_autodiff()
        .cast(FloatDType::F32)
        .reshape([numel]);
    let g_1d = grad_f32
        .without_autodiff()
        .cast(FloatDType::F32)
        .reshape([numel]);
    let m_1d = m_f32
        .without_autodiff()
        .cast(FloatDType::F32)
        .reshape([numel]);
    let v_1d = v_f32
        .without_autodiff()
        .cast(FloatDType::F32)
        .reshape([numel]);

    let params = AdamWParams {
        lr,
        beta1,
        beta2,
        eps,
        weight_decay,
        step,
    };

    let (w_out, m_out, v_out) = <Dispatch as TrainFastBackend>::adamw_fp32_step_1d_raw(
        w_1d.into_dispatch(),
        g_1d.into_dispatch(),
        m_1d.into_dispatch(),
        v_1d.into_dispatch(),
        params,
    );

    let w_new = restore_autodiff_state!(
        BurnTensor::<1>::from_dispatch(w_out).reshape(dims),
        w_ad,
        w_strat
    );
    let m_new = restore_autodiff_state!(
        BurnTensor::<1>::from_dispatch(m_out).reshape(dims),
        m_ad,
        m_strat
    );
    let v_new = restore_autodiff_state!(
        BurnTensor::<1>::from_dispatch(v_out).reshape(dims),
        v_ad,
        v_strat
    );

    (w_new, m_new, v_new)
}

/// Fused Blockwise 8-bit Decoupled AdamW optimizer step (`OPTIM_8BIT_BLOCK_SIZE = 128`) for
/// arbitrary tensor rank `D`.
///
/// Keeps master `weight_f32` **100% FP32**, updates quantized `(m_i8, scale_m, v_sqrt_u8, scale_v)`
/// inside `state` in-place on device with zero D2H/H2D, and returns the updated FP32 master weight.
#[allow(clippy::too_many_arguments)]
pub fn fused_adamw_8bit_step<const D: usize>(
    weight_f32: BurnTensor<D>,
    grad_f32: BurnTensor<D>,
    state: &mut Blockwise8BitAdamWState,
    lr: f32,
    beta1: f32,
    beta2: f32,
    eps: f32,
    weight_decay: f32,
    step: u64,
) -> BurnTensor<D> {
    use burn::backend::Dispatch;
    use burn_bridge::{AdamWParams, StorageSlot, TrainFastBackend};

    let dims = weight_f32.dims();
    assert_eq!(grad_f32.dims(), dims, "grad_f32 shape must match weight_f32");
    let numel: usize = dims.iter().product();
    assert_eq!(
        state.numel, numel,
        "Blockwise8BitAdamWState numel ({}) != weight numel ({numel})",
        state.numel
    );

    let w_ad = weight_f32.is_autodiff();
    let w_strat = weight_f32.gradient_checkpointing_strategy();

    let w_1d = weight_f32
        .without_autodiff()
        .cast(FloatDType::F32)
        .reshape([numel]);
    let g_1d = grad_f32
        .without_autodiff()
        .cast(FloatDType::F32)
        .reshape([numel]);

    let params = AdamWParams {
        lr,
        beta1,
        beta2,
        eps,
        weight_decay,
        step,
    };

    let taken = std::mem::replace(&mut state.storage, AdamW8BitStorage::Empty);
    let slot = StorageSlot(Arc::new(Mutex::new(Some(taken))));

    let w_out = <Dispatch as TrainFastBackend>::adamw_8bit_step_1d_raw(
        w_1d.into_dispatch(),
        g_1d.into_dispatch(),
        params,
        slot.clone(),
    );

    state.storage = slot
        .0
        .lock()
        .expect("StorageSlot mutex poisoned")
        .take()
        .expect("adamw_8bit_step_1d_raw must return storage to StorageSlot");

    restore_autodiff_state!(
        BurnTensor::<1>::from_dispatch(w_out).reshape(dims),
        w_ad,
        w_strat
    )
}

/// Computes sparse spike weight gradient `dW = S^T @ dY` (`[d_in, d_out]` FP32) from
/// `spikes: [n_tok, d_in]` and `grad_y: [n_tok, d_out]`, skipping zero spike entries cleanly.
///
/// Dispatches [`sparse_spike_dw_kernel`] on GPU backends (`cuda`/`vulkan`/`metal`) and
/// [`sparse_spike_dw_cpu`] on CPU (`flex`), safely handling mixed autodiff/non-autodiff inputs.
pub fn sparse_spike_dw(spikes: BurnTensor<2>, grad_y: BurnTensor<2>) -> BurnTensor<2> {
    use burn::backend::Dispatch;
    use burn_bridge::TrainFastBackend;

    let [n_tok_s, _d_in] = spikes.dims();
    let [n_tok_g, _d_out] = grad_y.dims();
    assert_eq!(
        n_tok_s, n_tok_g,
        "sparse_spike_dw n_tok mismatch: spikes has {n_tok_s}, grad_y has {n_tok_g}"
    );

    let was_ad = spikes.is_autodiff() || grad_y.is_autodiff();
    let strat = spikes
        .gradient_checkpointing_strategy()
        .or_else(|| grad_y.gradient_checkpointing_strategy());

    let s_raw = spikes.without_autodiff().cast(FloatDType::F32);
    let gy_raw = grad_y.without_autodiff().cast(FloatDType::F32);

    let out =
        <Dispatch as TrainFastBackend>::sparse_spike_dw_raw(s_raw.into_dispatch(), gy_raw.into_dispatch());

    restore_autodiff_state!(BurnTensor::<2>::from_dispatch(out), was_ad, strat)
}

/// Executes vertically fused `Residual Add + LayerNorm` on `[B, T, D]` tensors, returning
/// `(updated_residual, normalized)` in FP32.
///
/// Dispatches [`fused_residual_layernorm_kernel`] on GPU backends and
/// [`fused_residual_layernorm_cpu`] on CPU (`flex`), with exact custom Autodiff backward support
/// when called on Autodiff tensors.
pub fn fused_residual_layernorm(
    residual: BurnTensor<3>,
    delta: BurnTensor<3>,
    weight: BurnTensor<1>,
    bias: BurnTensor<1>,
    eps: f32,
) -> (BurnTensor<3>, BurnTensor<3>) {
    use burn::backend::Dispatch;
    use burn_bridge::TrainFastBackend;

    let [b, t, d] = residual.dims();
    assert_eq!(
        delta.dims(),
        [b, t, d],
        "fused_residual_layernorm delta shape {:?} != residual shape [{b}, {t}, {d}]",
        delta.dims()
    );
    assert_eq!(
        weight.dims(),
        [d],
        "fused_residual_layernorm weight shape {:?} != [{d}]",
        weight.dims()
    );
    assert_eq!(
        bias.dims(),
        [d],
        "fused_residual_layernorm bias shape {:?} != [{d}]",
        bias.dims()
    );

    if residual.is_autodiff() && delta.is_autodiff() && weight.is_autodiff() && bias.is_autodiff() {
        let (u, y) = <Dispatch as TrainFastBackend>::residual_layernorm_raw(
            residual.cast(FloatDType::F32).into_dispatch(),
            delta.cast(FloatDType::F32).into_dispatch(),
            weight.cast(FloatDType::F32).into_dispatch(),
            bias.cast(FloatDType::F32).into_dispatch(),
            eps,
        );
        return (
            BurnTensor::<3>::from_dispatch(u),
            BurnTensor::<3>::from_dispatch(y),
        );
    }

    let was_ad = residual.is_autodiff();
    let strat = residual.gradient_checkpointing_strategy();

    let (u, y) = <Dispatch as TrainFastBackend>::residual_layernorm_raw(
        residual.without_autodiff().cast(FloatDType::F32).into_dispatch(),
        delta.without_autodiff().cast(FloatDType::F32).into_dispatch(),
        weight.without_autodiff().cast(FloatDType::F32).into_dispatch(),
        bias.without_autodiff().cast(FloatDType::F32).into_dispatch(),
        eps,
    );

    (
        restore_autodiff_state!(BurnTensor::<3>::from_dispatch(u), was_ad, strat),
        restore_autodiff_state!(BurnTensor::<3>::from_dispatch(y), was_ad, strat),
    )
}

/// Quantizes a flattened 1D gradient tensor on its active device (`CUDA`/`Vulkan`/`Flex`) into a
/// blockwise symmetric INT8 [`GpuInt8GradPacket`] (`DDP_INT8_BLOCK_SIZE = 256`) with **zero
/// persistent GPU state**.
///
/// Transfers only `~1 B/elem` (`q_i8` packed as `u32`) + `4 B / 256 elems` (`scales_f32`) over
/// PCIe D2H, reading `BF16` or `F32` gradients directly on GPU without allocating an extra FP32
/// cast copy for BF16 gradients.
pub fn quantize_grad_blockwise_int8_gpu(grad_flat: BurnTensor<1>) -> GpuInt8GradPacket {
    use burn::backend::Dispatch;
    use burn_bridge::{Int8PacketOutSlot, TrainFastBackend};

    let [numel] = grad_flat.dims();
    if numel == 0 {
        return GpuInt8GradPacket {
            q_i8: Vec::new(),
            scales_f32: Vec::new(),
            numel: 0,
        };
    }

    let slot = Int8PacketOutSlot(Arc::new(Mutex::new(None)));
    let _ = <Dispatch as TrainFastBackend>::quantize_grad_blockwise_int8_raw(
        grad_flat.without_autodiff().into_dispatch(),
        slot.clone(),
    );
    slot.0
        .lock()
        .expect("Int8PacketOutSlot mutex poisoned")
        .take()
        .expect("quantize_grad_blockwise_int8_raw must populate Int8PacketOutSlot")
}

/// Uploads a compressed [`GpuInt8GradPacket`] (`~1 B/elem` payload + `4 B / 256 elems` FP32 scales)
/// to `device` and dequantizes it on-device back to an FP32 `BurnTensor<1>` of length
/// `packet.numel` with **zero persistent GPU state**.
pub fn dequantize_grad_blockwise_int8_gpu(
    packet: &GpuInt8GradPacket,
    device: &Device,
) -> BurnTensor<1> {
    use burn::backend::Dispatch;
    use burn_bridge::{PacketRef, TrainFastBackend};

    let expected_blocks = packet.numel.div_ceil(DDP_INT8_BLOCK_SIZE);
    assert_eq!(
        packet.q_i8.len(),
        packet.numel,
        "GpuInt8GradPacket q_i8 len ({}) != numel ({})",
        packet.q_i8.len(),
        packet.numel
    );
    assert_eq!(
        packet.scales_f32.len(),
        expected_blocks,
        "GpuInt8GradPacket scales_f32 len ({}) != expected blocks ({expected_blocks})",
        packet.scales_f32.len()
    );

    if packet.numel == 0 {
        return BurnTensor::<1>::empty([0], device).cast(FloatDType::F32);
    }

    let probe = BurnTensor::<1>::empty([1], device);
    let was_ad = probe.is_autodiff();
    let strat = probe.gradient_checkpointing_strategy();

    let out = <Dispatch as TrainFastBackend>::dequantize_grad_blockwise_int8_raw(
        probe.without_autodiff().into_dispatch(),
        PacketRef::new(packet),
    );

    restore_autodiff_state!(BurnTensor::<1>::from_dispatch(out), was_ad, strat)
}

// ============================================================================
// Unit Tests
// ============================================================================

#[cfg(test)]
mod tests {
    use super::*;
    use burn::prelude::Device;
    use burn::prelude::Tensor;
    use burn::prelude::*;
    use burn::tensor::DType;

    fn test_device() -> Device {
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

    fn tensor_to_f32_vec<const D: usize>(t: &Tensor<D>) -> Vec<f32> {
        let data = t.clone().into_data();
        if data.dtype() == DType::F32 {
            data.try_to_vec::<f32>().expect("F32 tensor to Vec<f32>")
        } else {
            data.convert::<f32>()
                .try_to_vec::<f32>()
                .expect("converted tensor to Vec<f32>")
        }
    }

    fn max_abs_diff(a: &[f32], b: &[f32]) -> f32 {
        assert_eq!(a.len(), b.len());
        a.iter()
            .zip(b.iter())
            .map(|(x, y)| (x - y).abs())
            .fold(0.0_f32, f32::max)
    }

    fn deterministic_f32(len: usize, seed: u64, scale: f32) -> Vec<f32> {
        let mut s = seed;
        (0..len)
            .map(|i| {
                s = s.wrapping_add(0x9E37_79B9_7F4A_7C15);
                let mut z = s;
                z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
                z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
                z ^= z >> 31;
                let u = ((z >> 40) as f32) / ((1u32 << 24) as f32);
                (u * 2.0_f32 - 1.0_f32) * scale + 0.05_f32 * ((i as f32) * 0.37).sin()
            })
            .collect()
    }

    #[test]
    fn pillar1_fused_ternary_weight_quant_matches_reference_fp32_absmean() {
        let device = test_device();
        for &(d_in, d_out) in &[(64usize, 128usize), (19, 37), (257, 263)] {
            let raw = deterministic_f32(d_in * d_out, 0x1111_2222_3333_4444, 0.42);
            let w = Tensor::<2>::from_data(TensorData::new(raw.clone(), [d_in, d_out]), &device);

            // Reference Burn tensor AbsMean quantization
            let ref_gamma_t = w.clone().abs().mean().clamp_min(BITLINEAR_GAMMA_EPS);
            let ref_wq_t = (w.clone() / ref_gamma_t.clone().unsqueeze_dim::<2>(0))
                .round()
                .clamp(-1.0, 1.0);
            let ref_gamma = tensor_to_f32_vec(&ref_gamma_t)[0];
            let ref_wq = tensor_to_f32_vec(&ref_wq_t);
            let ref_zeros = ref_wq.iter().filter(|&&v| v == 0.0).count() as f32 / (raw.len() as f32);

            let out = fused_ternary_weight_quant(w.clone(), BITLINEAR_GAMMA_EPS);
            assert_eq!(out.d_in, d_in);
            assert_eq!(out.d_out, d_out);
            assert_eq!(out.w_q_f32.dtype(), DType::F32);
            assert_eq!(out.w_q_bf16.dtype(), DType::BF16);
            assert_eq!(out.gamma_f32.dtype(), DType::F32);
            assert_eq!(out.zero_ratio_f32.dtype(), DType::F32);

            let got_gamma = tensor_to_f32_vec(&out.gamma_f32)[0];
            let got_zero_ratio = tensor_to_f32_vec(&out.zero_ratio_f32)[0];
            let got_wq_f32 = tensor_to_f32_vec(&out.w_q_f32);
            let got_wq_bf16 = tensor_to_f32_vec(&out.w_q_bf16);

            assert!(
                (got_gamma - ref_gamma).abs() < 1e-6,
                "gamma mismatch for {d_in}x{d_out}: got {got_gamma}, ref {ref_gamma}"
            );
            assert!(
                (got_zero_ratio - ref_zeros).abs() < 1e-6,
                "zero_ratio mismatch for {d_in}x{d_out}: got {got_zero_ratio}, ref {ref_zeros}"
            );
            assert!(
                max_abs_diff(&got_wq_f32, &ref_wq) < 1e-6,
                "w_q_f32 mismatch for {d_in}x{d_out}"
            );
            assert!(
                max_abs_diff(&got_wq_bf16, &ref_wq) < 1e-6,
                "w_q_bf16 mismatch for {d_in}x{d_out}"
            );

            // Also verify CPU direct helper + eps floor edge case
            let (cpu_q, cpu_g, cpu_zc) =
                fused_ternary_weight_quant_cpu(&raw, d_in, d_out, BITLINEAR_GAMMA_EPS);
            assert!(
                (cpu_g - ref_gamma).abs() < 5e-6,
                "cpu_g={cpu_g} vs ref_gamma={ref_gamma} diff={:.3e} for {d_in}x{d_out}",
                (cpu_g - ref_gamma).abs()
            );
            assert_eq!(
                cpu_zc,
                ref_wq.iter().filter(|&&v| v == 0.0).count()
            );
            let cpu_q_f32: Vec<f32> = cpu_q.into_iter().map(|v| v as f32).collect();
            assert!(max_abs_diff(&cpu_q_f32, &ref_wq) < 1e-6);
        }

        // All-zero weight matrix hits BITLINEAR_GAMMA_EPS floor cleanly with zero_ratio == 1.0
        let w_zero = Tensor::<2>::zeros([16, 24], &device);
        let z_out = fused_ternary_weight_quant(w_zero, BITLINEAR_GAMMA_EPS);
        assert!((tensor_to_f32_vec(&z_out.gamma_f32)[0] - BITLINEAR_GAMMA_EPS).abs() < 1e-8);
        assert!((tensor_to_f32_vec(&z_out.zero_ratio_f32)[0] - 1.0).abs() < 1e-6);
    }

    #[test]
    fn pillar2_int8_ternary_gemm_exact_aligned_and_unaligned_f32_and_bf16() {
        let device = test_device();

        // Test both aligned (M=64 -> B=4,T=16, K=128, N=64) and odd/unaligned (M=19 -> B=1,T=19, K=37, N=45)
        let shapes = [(4usize, 16usize, 128usize, 64usize), (1, 19, 37, 45)];

        for &(b, t, k, n) in &shapes {
            let m = b * t;
            let init_scale = 1.5_f32 / (k as f32).sqrt();
            let raw_w =
                deterministic_f32(k * n, 0xAAAA_BBBB_CCCC_DDDD ^ (k as u64), init_scale);
            let w_tensor = Tensor::<2>::from_data(TensorData::new(raw_w.clone(), [k, n]), &device);
            let cached = fused_ternary_weight_quant(w_tensor, BITLINEAR_GAMMA_EPS);
            let (w_i8, gamma, _) =
                fused_ternary_weight_quant_cpu(&raw_w, k, n, BITLINEAR_GAMMA_EPS);

            // 1. Int8BitLinear mode (`x_q in [-127, 127]`, `act_scale = Some([B, T, 1])`)
            let x_i8: Vec<i8> = deterministic_f32(m * k, 0x1234_5678_9ABC_DEF0, 127.0)
                .into_iter()
                .map(|v| v.round().clamp(-127.0, 127.0) as i8)
                .collect();
            let x_f32_vec: Vec<f32> = x_i8.iter().map(|&v| v as f32).collect();
            // Realistic AbsMax INT8 row scales (`alpha in [0.5, 1.5] => alpha / 127.0`)
            let scales_vec: Vec<f32> = (0..m)
                .map(|r| (0.5_f32 + 1.0_f32 * ((r as f32) * 0.41).sin().abs()) / INT8_ACT_QMAX)
                .collect();

            // Naive i64 reference dot-product * FP32 scale
            let mut ref_out = vec![0.0_f32; m * n];
            for row in 0..m {
                for col in 0..n {
                    let mut acc: i64 = 0;
                    for kk in 0..k {
                        acc += (x_i8[row * k + kk] as i64) * (w_i8[kk * n + col] as i64);
                    }
                    ref_out[row * n + col] = ((acc as f32) * scales_vec[row]) * gamma;
                }
            }

            let cpu_out =
                int8_ternary_gemm_cpu(&x_i8, &w_i8, m, k, n, Some(&scales_vec), gamma);
            assert!(
                max_abs_diff(&cpu_out, &ref_out) < 1e-6,
                "int8_ternary_gemm_cpu mismatch on {m}x{k}x{n}"
            );

            let x_t = Tensor::<3>::from_data(TensorData::new(x_f32_vec, [b, t, k]), &device);
            let s_t =
                Tensor::<3>::from_data(TensorData::new(scales_vec.clone(), [b, t, 1]), &device);

            let out_f32 = int8_ternary_gemm_3d(x_t.clone(), Some(s_t.clone()), &cached, false);
            assert_eq!(out_f32.dtype(), DType::F32);
            assert_eq!(out_f32.dims(), [b, t, n]);
            assert!(
                max_abs_diff(&tensor_to_f32_vec(&out_f32), &ref_out) < 1e-5,
                "int8_ternary_gemm_3d F32 mismatch on {m}x{k}x{n}"
            );

            let out_bf16 = int8_ternary_gemm_3d(x_t, Some(s_t), &cached, true);
            assert_eq!(out_bf16.dtype(), DType::BF16);
            assert_eq!(out_bf16.dims(), [b, t, n]);
            let got_bf16_vec = tensor_to_f32_vec(&out_bf16);
            assert!(
                max_abs_diff(&got_bf16_vec, &ref_out) < 1e-2,
                "int8_ternary_gemm_3d BF16 mismatch on {m}x{k}x{n}: diff={}",
                max_abs_diff(&got_bf16_vec, &ref_out)
            );
            let expected_bf16_vec: Vec<f32> =
                ref_out.iter().map(|&v| bf16::from_f32(v).to_f32()).collect();
            assert!(
                max_abs_diff(&got_bf16_vec, &expected_bf16_vec) < 1e-6,
                "int8_ternary_gemm_3d BF16 rounding mismatch on {m}x{k}x{n}"
            );

            // 2. Spike BitLinear ISN mode (`x in {0, 1, 2}`, `act_scale = None`) + mixed autodiff/non-autodiff check
            let ad_dev = device.clone().autodiff();
            let w_ad =
                Tensor::<2>::from_data(TensorData::new(raw_w.clone(), [k, n]), &ad_dev);
            let cached_on_ad = fused_ternary_weight_quant(w_ad, BITLINEAR_GAMMA_EPS);

            let spike_i8: Vec<i8> = (0..(m * k))
                .map(|i| match i % 11 {
                    0 => 1,
                    5 => 2,
                    _ => 0,
                })
                .collect();
            let spike_f32: Vec<f32> = spike_i8.iter().map(|&v| v as f32).collect();
            let ref_spike = int8_ternary_gemm_cpu(&spike_i8, &w_i8, m, k, n, None, gamma);

            // Pass non-autodiff `x` against `cached_on_ad` (simulates `--grad-checkpoint` no-grad pass!)
            let spike_t_inner =
                Tensor::<3>::from_data(TensorData::new(spike_f32, [b, t, k]), &device);
            let out_spike = int8_ternary_gemm_3d(spike_t_inner, None, &cached_on_ad, false);
            assert!(!out_spike.is_autodiff());
            assert!(
                max_abs_diff(&tensor_to_f32_vec(&out_spike), &ref_spike) < 1e-5,
                "Spike BitLinear mixed-autodiff GEMM mismatch on {m}x{k}x{n}"
            );
        }
    }

    #[test]
    fn pillar3_fused_ln_tokenshift_quant_forward_backward_and_ste_gradients() {
        let device = test_device();
        let ad_dev = device.clone().autodiff();
        let (b, t, c) = (2usize, 4usize, 7usize);
        let ln_eps = 1e-5_f32;

        let x_raw = deterministic_f32(b * t * c, 0x3333_4444_5555_6666, 1.3);
        let gamma_raw: Vec<f32> = (0..c).map(|i| 0.75 + 0.1 * (i as f32)).collect();
        let beta_raw: Vec<f32> = (0..c).map(|i| -0.15 + 0.05 * (i as f32)).collect();
        let tm_raw: Vec<f32> = (0..c).map(|i| 0.2 + 0.1 * (i as f32)).collect();
        let g_sh_raw = deterministic_f32(b * t * c, 0x7777_8888_9999_AAAA, 0.8);
        let g_ex_raw = deterministic_f32(b * t * c, 0xBBBB_CCCC_DDDD_EEEE, 0.5);

        // 1. Reference Burn Autodiff forward + backward
        let x_ref = Tensor::<3>::from_data(TensorData::new(x_raw.clone(), [b, t, c]), &ad_dev)
            .require_grad();
        let g_ref =
            Tensor::<1>::from_data(TensorData::new(gamma_raw.clone(), [c]), &ad_dev).require_grad();
        let b_ref =
            Tensor::<1>::from_data(TensorData::new(beta_raw.clone(), [c]), &ad_dev).require_grad();
        let tm_ref =
            Tensor::<1>::from_data(TensorData::new(tm_raw.clone(), [c]), &ad_dev).require_grad();

        let mean = x_ref.clone().mean_dim(2);
        let centered = x_ref.clone() - mean;
        let var = (centered.clone() * centered.clone()).mean_dim(2);
        let inv_std = (var + ln_eps).sqrt().recip();
        let h_ln_ref = centered * inv_std * g_ref.clone().reshape([1, 1, c])
            + b_ref.clone().reshape([1, 1, c]);

        let zero_first = Tensor::<3>::zeros([b, 1, c], &ad_dev);
        let h_prev_ref = Tensor::cat(
            vec![
                zero_first,
                h_ln_ref.clone().slice([0..b, 0..(t - 1), 0..c]),
            ],
            1,
        );
        let mu_3d = tm_ref.clone().reshape([1, 1, c]);
        let x_sh_ref = h_ln_ref.clone() * mu_3d.clone() + h_prev_ref * (mu_3d.neg() + 1.0);

        let alpha_ref = x_sh_ref
            .clone()
            .detach()
            .abs()
            .max_dim(2)
            .clamp_min(INT8_ACT_EPS);
        let scale_ref = alpha_ref.clone() / INT8_ACT_QMAX;
        let x_q_ref = ((x_sh_ref.clone().detach() * INT8_ACT_QMAX) / alpha_ref)
            .round()
            .clamp(-127.0, 127.0);

        let w_sh = Tensor::<3>::from_data(TensorData::new(g_sh_raw.clone(), [b, t, c]), &ad_dev);
        let w_ex = Tensor::<3>::from_data(TensorData::new(g_ex_raw.clone(), [b, t, c]), &ad_dev);
        let ref_loss = (x_sh_ref.clone() * w_sh.clone()).sum() + (h_ln_ref.clone() * w_ex.clone()).sum();
        let ref_grads = ref_loss.backward();

        let ref_gx = tensor_to_f32_vec(&x_ref.grad(&ref_grads).unwrap());
        let ref_gg = tensor_to_f32_vec(&g_ref.grad(&ref_grads).unwrap());
        let ref_gb = tensor_to_f32_vec(&b_ref.grad(&ref_grads).unwrap());
        let ref_gtm = tensor_to_f32_vec(&tm_ref.grad(&ref_grads).unwrap());

        // 2. Verify fused_ln_tokenshift_quant_forward parity
        let x_in = Tensor::<3>::from_data(TensorData::new(x_raw.clone(), [b, t, c]), &device);
        let g_in = Tensor::<1>::from_data(TensorData::new(gamma_raw.clone(), [c]), &device);
        let b_in = Tensor::<1>::from_data(TensorData::new(beta_raw.clone(), [c]), &device);
        let tm_in = Tensor::<1>::from_data(TensorData::new(tm_raw.clone(), [c]), &device);

        let fwd = fused_ln_tokenshift_quant_forward(
            x_in.clone(),
            g_in.clone(),
            Some(b_in.clone()),
            tm_in.clone(),
            ln_eps,
        );
        assert!(max_abs_diff(&tensor_to_f32_vec(&fwd.h_ln_f32), &tensor_to_f32_vec(&h_ln_ref)) < 1e-5);
        assert!(
            max_abs_diff(
                &tensor_to_f32_vec(&fwd.x_shifted_f32),
                &tensor_to_f32_vec(&x_sh_ref)
            ) < 1e-5
        );
        assert!(max_abs_diff(&tensor_to_f32_vec(&fwd.x_q), &tensor_to_f32_vec(&x_q_ref)) < 1e-5);
        assert!(
            max_abs_diff(
                &tensor_to_f32_vec(&fwd.act_scale_f32),
                &tensor_to_f32_vec(&scale_ref)
            ) < 1e-6
        );

        // 3. Verify explicit fused_ln_tokenshift_backward parity vs Burn Autodiff
        let g_sh_t = Tensor::<3>::from_data(TensorData::new(g_sh_raw.clone(), [b, t, c]), &device);
        let g_ex_t = Tensor::<3>::from_data(TensorData::new(g_ex_raw.clone(), [b, t, c]), &device);
        let bwd = fused_ln_tokenshift_backward(
            g_sh_t,
            Some(g_ex_t),
            x_in,
            g_in,
            Some(b_in),
            tm_in,
            ln_eps,
        );
        assert!(max_abs_diff(&tensor_to_f32_vec(&bwd.grad_x), &ref_gx) < 1e-4);
        assert!(max_abs_diff(&tensor_to_f32_vec(&bwd.grad_ln_gamma), &ref_gg) < 1e-4);
        assert!(max_abs_diff(&tensor_to_f32_vec(&bwd.grad_ln_beta.unwrap()), &ref_gb) < 1e-4);
        assert!(max_abs_diff(&tensor_to_f32_vec(&bwd.grad_time_mix), &ref_gtm) < 1e-4);

        // 4. Verify differentiable fused_ln_tokenshift_ste bridge parity (including dual-branch h_ln + x_q_ste!)
        let x_ste_in = Tensor::<3>::from_data(TensorData::new(x_raw.clone(), [b, t, c]), &ad_dev)
            .require_grad();
        let g_ste_in =
            Tensor::<1>::from_data(TensorData::new(gamma_raw.clone(), [c]), &ad_dev).require_grad();
        let b_ste_in =
            Tensor::<1>::from_data(TensorData::new(beta_raw.clone(), [c]), &ad_dev).require_grad();
        let tm_ste_in =
            Tensor::<1>::from_data(TensorData::new(tm_raw.clone(), [c]), &ad_dev).require_grad();

        let (h_ln_ste, x_q_ste, act_scale_ste) = fused_ln_tokenshift_ste(
            x_ste_in.clone(),
            g_ste_in.clone(),
            Some(b_ste_in.clone()),
            tm_ste_in.clone(),
            ln_eps,
        );
        // Forward values of x_q_ste must be exact quantized integers!
        assert!(max_abs_diff(&tensor_to_f32_vec(&x_q_ste), &tensor_to_f32_vec(&x_q_ref)) < 1e-5);

        let x_deq_ste = x_q_ste * act_scale_ste;
        let ste_loss = (x_deq_ste * w_sh).sum() + (h_ln_ste * w_ex).sum();
        let ste_grads = ste_loss.backward();

        assert!(max_abs_diff(&tensor_to_f32_vec(&x_ste_in.grad(&ste_grads).unwrap()), &ref_gx) < 1e-4);
        assert!(max_abs_diff(&tensor_to_f32_vec(&g_ste_in.grad(&ste_grads).unwrap()), &ref_gg) < 1e-4);
        assert!(max_abs_diff(&tensor_to_f32_vec(&b_ste_in.grad(&ste_grads).unwrap()), &ref_gb) < 1e-4);
        assert!(max_abs_diff(&tensor_to_f32_vec(&tm_ste_in.grad(&ste_grads).unwrap()), &ref_gtm) < 1e-4);

        // 5. Finite-difference numerical gradient verification against fused_ln_tokenshift_backward_cpu
        let fd_eps = 1e-3_f32;
        let eval_loss = |xv: &[f32], gv: &[f32], bv: &[f32], tmv: &[f32]| -> f64 {
            let o = fused_ln_tokenshift_quant_forward_cpu(xv, gv, Some(bv), tmv, b, t, c, ln_eps);
            let mut loss = 0.0_f64;
            for i in 0..(b * t * c) {
                loss += (o.x_shifted[i] as f64) * (g_sh_raw[i] as f64)
                    + (o.h_ln[i] as f64) * (g_ex_raw[i] as f64);
            }
            loss
        };

        for idx in 0..x_raw.len() {
            let mut xp = x_raw.clone();
            let mut xm = x_raw.clone();
            xp[idx] += fd_eps;
            xm[idx] -= fd_eps;
            let num_g = ((eval_loss(&xp, &gamma_raw, &beta_raw, &tm_raw)
                - eval_loss(&xm, &gamma_raw, &beta_raw, &tm_raw))
                / (2.0 * fd_eps as f64)) as f32;
            assert!(
                (num_g - ref_gx[idx]).abs() < 1e-3,
                "FD grad_x[{idx}] mismatch: num={num_g}, analytical={}",
                ref_gx[idx]
            );
        }
        for idx in 0..c {
            let mut tm_p = tm_raw.clone();
            let mut tm_m = tm_raw.clone();
            tm_p[idx] += fd_eps;
            tm_m[idx] -= fd_eps;
            let num_gtm = ((eval_loss(&x_raw, &gamma_raw, &beta_raw, &tm_p)
                - eval_loss(&x_raw, &gamma_raw, &beta_raw, &tm_m))
                / (2.0 * fd_eps as f64)) as f32;
            assert!(
                (num_gtm - ref_gtm[idx]).abs() < 1e-3,
                "FD grad_time_mix[{idx}] mismatch: num={num_gtm}, analytical={}",
                ref_gtm[idx]
            );
        }
    }

    #[test]
    fn pillar5_fused_adamw_fp32_matches_reference_over_20_steps() {
        let device = test_device();
        let ad_dev = device.clone().autodiff();
        let (rows, cols) = (17usize, 29usize);
        let n = rows * cols;

        let lr = 3e-3_f32;
        let beta1 = 0.9_f32;
        let beta2 = 0.999_f32;
        let eps = 1e-8_f32;
        let wd = 0.05_f32;

        let mut ref_w: Vec<f64> = deterministic_f32(n, 0x5150_1111_2222_3333, 1.0)
            .into_iter()
            .map(|v| v as f64)
            .collect();
        let mut ref_m = vec![0.0_f64; n];
        let mut ref_v = vec![0.0_f64; n];

        let init_w_f32: Vec<f32> = ref_w.iter().map(|&v| v as f32).collect();
        // Put weight on Autodiff device and grad on inner device to verify mixed-backend safety!
        let mut w_t = Tensor::<2>::from_data(TensorData::new(init_w_f32, [rows, cols]), &ad_dev);
        let mut m_t = Tensor::<2>::zeros([rows, cols], &device);
        let mut v_t = Tensor::<2>::zeros([rows, cols], &device);

        for step in 1..=20u64 {
            let g_vec = deterministic_f32(n, 0x9999_0000_0000_0000 ^ step, 0.35);
            let g_t = Tensor::<2>::from_data(TensorData::new(g_vec.clone(), [rows, cols]), &device);

            let (w_next, m_next, v_next) =
                fused_adamw_step(w_t, g_t, m_t, v_t, lr, beta1, beta2, eps, wd, step);
            assert!(w_next.is_autodiff(), "weight autodiff status must be preserved");
            assert_eq!(w_next.dtype(), DType::F32);
            w_t = w_next;
            m_t = m_next;
            v_t = v_next;

            let bc1 = 1.0_f64 - (beta1 as f64).powf(step as f64);
            let bc2 = 1.0_f64 - (beta2 as f64).powf(step as f64);
            for i in 0..n {
                let g = g_vec[i] as f64;
                ref_m[i] = (beta1 as f64) * ref_m[i] + (1.0 - beta1 as f64) * g;
                ref_v[i] = (beta2 as f64) * ref_v[i] + (1.0 - beta2 as f64) * g * g;
                let m_hat = ref_m[i] / bc1;
                let v_hat = ref_v[i] / bc2;
                ref_w[i] = ref_w[i] * (1.0 - (lr as f64) * (wd as f64))
                    - (lr as f64) * m_hat / (v_hat.sqrt() + (eps as f64));
            }
        }

        let got_w = tensor_to_f32_vec(&w_t);
        let got_m = tensor_to_f32_vec(&m_t);
        let got_v = tensor_to_f32_vec(&v_t);
        let ref_w_f32: Vec<f32> = ref_w.into_iter().map(|v| v as f32).collect();
        let ref_m_f32: Vec<f32> = ref_m.into_iter().map(|v| v as f32).collect();
        let ref_v_f32: Vec<f32> = ref_v.into_iter().map(|v| v as f32).collect();

        assert!(
            max_abs_diff(&got_w, &ref_w_f32) < 1e-6,
            "20-step FP32 AdamW weight diff {} >= 1e-6",
            max_abs_diff(&got_w, &ref_w_f32)
        );
        assert!(max_abs_diff(&got_m, &ref_m_f32) < 1e-6);
        assert!(max_abs_diff(&got_v, &ref_v_f32) < 1e-6);
    }

    #[test]
    fn pillar5_blockwise_8bit_adamw_convergence_footprint_and_fp32_master_weights() {
        let device = test_device();
        let ad_dev = device.clone().autodiff();

        // 1. Exact state_bytes() footprint check (~2.0625 B/param vs 8.0 B/param FP32)
        let aligned_numel = 128 * 100; // 12,800 params
        let aligned_state = Blockwise8BitAdamWState::zeros(aligned_numel, &device);
        assert_eq!(aligned_state.numel(), aligned_numel);
        assert_eq!(aligned_state.state_bytes(), 100 * 264);
        let bytes_per_param = (aligned_state.state_bytes() as f64) / (aligned_numel as f64);
        assert!(
            (bytes_per_param - 2.0625).abs() < 1e-9,
            "expected 2.0625 B/param, got {bytes_per_param}"
        );

        // 2. Non-multiple-of-128 shape (300 params = 2 full blocks + 44-elem partial block)
        // Anisotropic quadratic + coupled Rosenbrock-like valley:
        // L(w) = 0.5 * sum_i a_i * (w_i - target_i)^2 + 0.25 * sum_{i=0..N-1} (w_{i+1} - w_i)^2
        let (rows, cols) = (15usize, 20usize);
        let n = rows * cols; // 300
        let a_coeff: Vec<f32> = (0..n)
            .map(|i| 0.5_f32 + 4.5_f32 * ((i % 17) as f32 / 16.0_f32))
            .collect();
        let target: Vec<f32> = deterministic_f32(n, 0xCAFE_BABE_1234_5678, 0.8);
        let init_w: Vec<f32> = deterministic_f32(n, 0xDEAD_BEEF_8765_4321, 1.5);

        let compute_loss_and_grad = |w: &[f32]| -> (f32, Vec<f32>) {
            let mut loss = 0.0_f32;
            let mut grad = vec![0.0_f32; n];
            for i in 0..n {
                let d = w[i] - target[i];
                loss += 0.5_f32 * a_coeff[i] * d * d;
                grad[i] += a_coeff[i] * d;
            }
            for i in 0..(n - 1) {
                let diff = w[i + 1] - w[i];
                loss += 0.25_f32 * diff * diff;
                grad[i] -= 0.5_f32 * diff;
                grad[i + 1] += 0.5_f32 * diff;
            }
            (loss, grad)
        };

        let (initial_loss, _) = compute_loss_and_grad(&init_w);
        assert!(initial_loss > 10.0, "initial loss should be nontrivial: {initial_loss}");

        let mut w_8bit =
            Tensor::<2>::from_data(TensorData::new(init_w.clone(), [rows, cols]), &ad_dev);
        let mut state_8bit = Blockwise8BitAdamWState::zeros(n, &ad_dev);

        let mut w_fp32 =
            Tensor::<2>::from_data(TensorData::new(init_w, [rows, cols]), &ad_dev);
        let mut m_fp32 = Tensor::<2>::zeros([rows, cols], &device);
        let mut v_fp32 = Tensor::<2>::zeros([rows, cols], &device);

        let lr = 0.20_f32;
        let beta1 = 0.65_f32;
        let beta2 = 0.99_f32;
        let eps = 1e-8_f32;
        let wd = 0.0_f32;

        for step in 1..=20u64 {
            let w8_vec = tensor_to_f32_vec(&w_8bit);
            let (_, g8_vec) = compute_loss_and_grad(&w8_vec);
            let g8_t = Tensor::<2>::from_data(TensorData::new(g8_vec, [rows, cols]), &device);
            w_8bit = fused_adamw_8bit_step(
                w_8bit,
                g8_t,
                &mut state_8bit,
                lr,
                beta1,
                beta2,
                eps,
                wd,
                step,
            );
            assert_eq!(w_8bit.dtype(), DType::F32, "master weight must remain strictly FP32");
            assert!(w_8bit.is_autodiff());

            let wf_vec = tensor_to_f32_vec(&w_fp32);
            let (_, gf_vec) = compute_loss_and_grad(&wf_vec);
            let gf_t = Tensor::<2>::from_data(TensorData::new(gf_vec, [rows, cols]), &device);
            let (wn, mn, vn) =
                fused_adamw_step(w_fp32, gf_t, m_fp32, v_fp32, lr, beta1, beta2, eps, wd, step);
            w_fp32 = wn;
            m_fp32 = mn;
            v_fp32 = vn;
        }

        let final_w8 = tensor_to_f32_vec(&w_8bit);
        let final_wf = tensor_to_f32_vec(&w_fp32);
        let (final_loss_8bit, _) = compute_loss_and_grad(&final_w8);
        let (final_loss_fp32, _) = compute_loss_and_grad(&final_wf);

        let reduction = 1.0_f32 - (final_loss_8bit / initial_loss);
        assert!(
            reduction > 0.95,
            "expected > 95% loss reduction in 20 steps, got {:.2}% (init={initial_loss}, final_8bit={final_loss_8bit}, final_fp32={final_loss_fp32})",
            reduction * 100.0
        );
        assert!(
            max_abs_diff(&final_w8, &final_wf) < 5e-2,
            "8-bit AdamW trajectory drifted from FP32 AdamW: max_diff={}",
            max_abs_diff(&final_w8, &final_wf)
        );
    }

    #[test]
    fn edge_cases_no_beta_large_channels_bipolar_2d_gemm_and_multirank_8bit_adamw() {
        let device = test_device();
        let ad_dev = device.clone().autodiff();

        // 1. Pillar 3 with ln_beta = None and C = 263 (> 256 workgroup threads)
        let (b, t, c) = (2usize, 3usize, 263usize);
        let x_raw = deterministic_f32(b * t * c, 0x4242_1337_9999_1111, 1.1);
        let g_raw = deterministic_f32(c, 0x1010_2020_3030_4040, 0.5)
            .into_iter()
            .map(|v| 1.0 + v)
            .collect::<Vec<_>>();
        let tm_raw: Vec<f32> = (0..c).map(|i| (i as f32) / (c as f32)).collect();

        let x_ad = Tensor::<3>::from_data(TensorData::new(x_raw.clone(), [b, t, c]), &ad_dev)
            .require_grad();
        let g_ad =
            Tensor::<1>::from_data(TensorData::new(g_raw.clone(), [c]), &ad_dev).require_grad();
        let tm_ad =
            Tensor::<1>::from_data(TensorData::new(tm_raw.clone(), [c]), &ad_dev).require_grad();

        let (h_ln, x_q_ste, act_scale) =
            fused_ln_tokenshift_ste(x_ad.clone(), g_ad.clone(), None, tm_ad.clone(), 1e-5);
        assert_eq!(h_ln.dims(), [b, t, c]);
        assert_eq!(x_q_ste.dims(), [b, t, c]);
        assert_eq!(act_scale.dims(), [b, t, 1]);

        let bwd_no_beta = fused_ln_tokenshift_backward(
            Tensor::<3>::ones([b, t, c], &device),
            None,
            Tensor::<3>::from_data(TensorData::new(x_raw, [b, t, c]), &device),
            Tensor::<1>::from_data(TensorData::new(g_raw, [c]), &device),
            None,
            Tensor::<1>::from_data(TensorData::new(tm_raw, [c]), &device),
            1e-5,
        );
        assert!(bwd_no_beta.grad_ln_beta.is_none());

        let loss = (x_q_ste * act_scale).sum();
        let grads = loss.backward();
        assert!(
            max_abs_diff(
                &tensor_to_f32_vec(&x_ad.grad(&grads).unwrap()),
                &tensor_to_f32_vec(&bwd_no_beta.grad_x)
            ) < 1e-4
        );
        assert!(
            max_abs_diff(
                &tensor_to_f32_vec(&g_ad.grad(&grads).unwrap()),
                &tensor_to_f32_vec(&bwd_no_beta.grad_ln_gamma)
            ) < 1e-4
        );
        assert!(
            max_abs_diff(
                &tensor_to_f32_vec(&tm_ad.grad(&grads).unwrap()),
                &tensor_to_f32_vec(&bwd_no_beta.grad_time_mix)
            ) < 1e-4
        );

        // 2. Bipolar spike 2D GEMM (`int8_ternary_gemm_2d`)
        let w2 = Tensor::<2>::from_data(
            TensorData::new(deterministic_f32(13 * 17, 0x7777, 0.4), [13, 17]),
            &device,
        );
        let cached = fused_ternary_weight_quant(w2, BITLINEAR_GAMMA_EPS);
        let x2_i8: Vec<i8> = (0..(5 * 13)).map(|i| (i as i8 % 5) - 2).collect();
        let x2_f32: Vec<f32> = x2_i8.iter().map(|&v| v as f32).collect();
        let y2 = int8_ternary_gemm_2d(
            Tensor::<2>::from_data(TensorData::new(x2_f32, [5, 13]), &device),
            None,
            &cached,
            false,
        );
        assert_eq!(y2.dims(), [5, 17]);

        // 3. 1D and 3D `fused_adamw_8bit_step` with weight decay & state clone isolation
        let w1 = Tensor::<1>::from_floats([1.0, -2.0, 3.0, -4.0], &device);
        let g1 = Tensor::<1>::from_floats([0.5, -0.5, 0.25, -0.25], &device);
        let mut st1 = Blockwise8BitAdamWState::zeros(4, &device);
        assert_eq!(st1.num_blocks(), 1);
        let w1_step1 =
            fused_adamw_8bit_step(w1.clone(), g1.clone(), &mut st1, 0.05, 0.9, 0.999, 1e-8, 0.1, 1);
        let mut st1_cloned = st1.clone();
        let w1_a =
            fused_adamw_8bit_step(w1_step1.clone(), g1.clone(), &mut st1, 0.05, 0.9, 0.999, 1e-8, 0.1, 2);
        let w1_b =
            fused_adamw_8bit_step(w1_step1, g1, &mut st1_cloned, 0.05, 0.9, 0.999, 1e-8, 0.1, 2);
        assert!(max_abs_diff(&tensor_to_f32_vec(&w1_a), &tensor_to_f32_vec(&w1_b)) < 1e-7);
    }

    #[test]
    fn spikecore_b2_sparse_spike_dw_parity_across_firing_rates_and_isn() {
        let device = test_device();
        let (n_tok, d_in, d_out) = (48usize, 37usize, 45usize);

        let grad_y = deterministic_f32(n_tok * d_out, 0xB2B2_1111_2222_3333, 0.9);
        let grad_y_t =
            Tensor::<2>::from_data(TensorData::new(grad_y.clone(), [n_tok, d_out]), &device);

        // Dense reference S^T @ dY in f64 -> f32
        let dense_ref = |spikes: &[f32]| -> Vec<f32> {
            let mut out = vec![0.0_f32; d_in * d_out];
            for i in 0..d_in {
                for j in 0..d_out {
                    let mut acc = 0.0_f64;
                    for t in 0..n_tok {
                        acc += (spikes[t * d_in + i] as f64) * (grad_y[t * d_out + j] as f64);
                    }
                    out[i * d_out + j] = acc as f32;
                }
            }
            out
        };

        // 1. Binary spikes across 5%, 9%, 25%, 100% firing rates
        for &(rate_pct, seed) in &[
            (5u64, 0x1005u64),
            (9, 0x1009),
            (25, 0x1025),
            (100, 0x1100),
        ] {
            let mut s = seed;
            let spikes: Vec<f32> = (0..(n_tok * d_in))
                .map(|_| {
                    s = splitmix64_mix(s);
                    if (s % 100) < rate_pct { 1.0_f32 } else { 0.0_f32 }
                })
                .collect();

            let expected = dense_ref(&spikes);
            let cpu_got = sparse_spike_dw_cpu(&spikes, &grad_y, n_tok, d_in, d_out);
            let cpu_diff = max_abs_diff(&cpu_got, &expected);
            assert!(
                cpu_diff < 1e-4,
                "sparse_spike_dw_cpu diff {cpu_diff:.3e} >= 1e-4 at {rate_pct}% firing rate"
            );

            let spikes_t =
                Tensor::<2>::from_data(TensorData::new(spikes, [n_tok, d_in]), &device);
            let tensor_got = sparse_spike_dw(spikes_t, grad_y_t.clone());
            assert_eq!(tensor_got.dims(), [d_in, d_out]);
            assert_eq!(tensor_got.dtype(), DType::F32);
            let t_diff = max_abs_diff(&tensor_to_f32_vec(&tensor_got), &expected);
            assert!(
                t_diff < 1e-4,
                "sparse_spike_dw tensor diff {t_diff:.3e} >= 1e-4 at {rate_pct}% firing rate"
            );
        }

        // 2. ISN {0, 1, 2} spikes (~9% active) + continuous non-zero values
        let mut s = 0x15A0_2027u64;
        let isn_spikes: Vec<f32> = (0..(n_tok * d_in))
            .map(|_| {
                s = splitmix64_mix(s);
                match s % 100 {
                    0..=5 => 1.0_f32,
                    6..=8 => 2.0_f32,
                    _ => 0.0_f32,
                }
            })
            .collect();
        let isn_expected = dense_ref(&isn_spikes);
        let isn_cpu = sparse_spike_dw_cpu(&isn_spikes, &grad_y, n_tok, d_in, d_out);
        assert!(
            max_abs_diff(&isn_cpu, &isn_expected) < 1e-4,
            "ISN CPU diff >= 1e-4"
        );
        let isn_t = Tensor::<2>::from_data(TensorData::new(isn_spikes, [n_tok, d_in]), &device);
        let isn_got = sparse_spike_dw(isn_t, grad_y_t.clone());
        assert!(
            max_abs_diff(&tensor_to_f32_vec(&isn_got), &isn_expected) < 1e-4,
            "ISN tensor diff >= 1e-4"
        );

        // Continuous non-zero values with mixed zeros
        let cont_spikes: Vec<f32> = deterministic_f32(n_tok * d_in, 0xC0A7_5555, 1.7)
            .into_iter()
            .enumerate()
            .map(|(i, v)| if i % 4 == 0 { v } else { 0.0_f32 })
            .collect();
        let cont_expected = dense_ref(&cont_spikes);
        let cont_cpu = sparse_spike_dw_cpu(&cont_spikes, &grad_y, n_tok, d_in, d_out);
        assert!(max_abs_diff(&cont_cpu, &cont_expected) < 1e-4);
        let cont_t = Tensor::<2>::from_data(TensorData::new(cont_spikes, [n_tok, d_in]), &device);
        let cont_got = sparse_spike_dw(cont_t, grad_y_t);
        assert!(max_abs_diff(&tensor_to_f32_vec(&cont_got), &cont_expected) < 1e-4);

        // Edge case: all-zero spikes -> exact zeros
        let zeros = vec![0.0_f32; n_tok * d_in];
        let zero_out = sparse_spike_dw_cpu(&zeros, &grad_y, n_tok, d_in, d_out);
        assert!(zero_out.iter().all(|&v| v == 0.0_f32));
    }

    #[test]
    fn spikecore_a2_stochastic_rounding_unbiased_and_ternary_threshold_crossing() {
        // 1. Exact preservation of NaN, +Inf, -Inf, +0.0, -0.0, and exact BF16 values
        let special = [
            f32::NAN,
            f32::from_bits(0x7F80_0001), // NaN with payload only in lower 16 bits
            f32::INFINITY,
            f32::NEG_INFINITY,
            0.0_f32,
            -0.0_f32,
            1.0_f32,
            -2.5_f32,
        ];
        let sr_special = stochastic_round_f32_to_bf16_cpu(&special, 0xA2A2_1234);
        assert!(sr_special[0].is_nan());
        assert!(sr_special[1].is_nan());
        assert!(sr_special[2].is_infinite() && sr_special[2].is_sign_positive());
        assert!(sr_special[3].is_infinite() && sr_special[3].is_sign_negative());
        assert_eq!(sr_special[4].to_bits(), 0x0000);
        assert_eq!(sr_special[5].to_bits(), 0x8000);
        assert_eq!(sr_special[6].to_f32(), 1.0_f32);
        assert_eq!(sr_special[7].to_f32(), -2.5_f32);

        // 2. Statistical unbiasedness |mean(SR(x)) - x| < 1e-3 over 10,000 trials
        let trials = 10_000usize;
        for &target in &[0.333_333_34_f32, -0.718_281_8_f32, 1.001_953_1_f32, 0.123_456_79_f32] {
            let mut sum = 0.0_f64;
            for trial in 0..trials {
                let r = stochastic_round_f32_to_bf16_cpu(&[target], 0x5EED_0000 + trial as u64);
                sum += r[0].to_f32() as f64;
            }
            let mean = (sum / (trials as f64)) as f32;
            let err = (mean - target).abs();
            assert!(
                err < 1e-3,
                "SR unbiasedness failed for x={target}: mean={mean}, err={err:.3e}"
            );
        }

        // 3. Tiny-gradient ternary boundary-crossing test:
        // gamma = 1.0 => ternary threshold 0.5*gamma = 0.5.
        // At w = 0.498046875 (exact BF16 = 0x3EFF, one ULP below 0.5000 = 0x3F00; ULP = 0.001953125),
        // an AdamW step with lr = 2e-4 (< 0.5 * ULP = 9.765e-4) gets completely STUCK under RTN
        // (bf16::from_f32(0.498046875 + 2e-4) == 0.498046875 forever!), whereas BF16+SR reliably
        // crosses 0.5*gamma into the +1 ternary state!
        let w_init = bf16::from_bits(0x3EFF); // 0.498046875 < 0.5
        assert!(w_init.to_f32() < 0.5_f32);
        let lr = 2e-4_f32;
        let grad = [-1.0_f32]; // negative gradient pushes weight UP toward +0.5

        // RTN baseline stays permanently stuck below 0.5
        let mut w_rtn = w_init;
        let mut m_rtn = 0.0_f32;
        let mut v_rtn = 0.0_f32;
        for step in 1..=200u64 {
            let (bc1, bc2) = adamw_bias_corrections(0.9, 0.999, step);
            m_rtn = 0.9 * m_rtn + 0.1 * grad[0];
            v_rtn = 0.999 * v_rtn + 0.001 * grad[0] * grad[0];
            let w_next = w_rtn.to_f32() - lr * (m_rtn / bc1) / ((v_rtn / bc2).sqrt() + 1e-8);
            w_rtn = bf16::from_f32(w_next);
        }
        assert!(
            w_rtn.to_f32() < 0.5_f32,
            "RTN baseline should remain stuck below 0.5 threshold, got {}",
            w_rtn.to_f32()
        );

        // BF16 + Stochastic Rounding crosses 0.5*gamma cleanly!
        let mut w_sr = vec![w_init];
        let mut m_sr = vec![0.0_f32];
        let mut v_sr = vec![0.0_f32];
        for step in 1..=200u64 {
            fused_adamw_bf16_sr_step_cpu(
                &mut w_sr,
                &grad,
                &mut m_sr,
                &mut v_sr,
                lr,
                0.9,
                0.999,
                1e-8,
                0.0,
                step,
                0xCAFE_1234,
            );
        }
        assert!(
            w_sr[0].to_f32() > 0.5_f32,
            "BF16+SR failed to cross ternary threshold 0.5*gamma: got {}",
            w_sr[0].to_f32()
        );
    }

    #[test]
    fn spikecore_b3_fused_residual_layernorm_forward_and_autodiff_parity() {
        let device = test_device();
        let ad_dev = device.clone().autodiff();
        let eps = 1e-5_f32;

        for &(b, t, d) in &[(2usize, 5usize, 19usize), (1, 4, 263)] {
            let total = b * t * d;
            let res_raw = deterministic_f32(total, 0xB301_1111 ^ (d as u64), 1.2);
            let del_raw = deterministic_f32(total, 0xB302_2222 ^ (d as u64), 0.7);
            let w_raw: Vec<f32> = (0..d).map(|c| 0.8 + 0.01 * ((c % 31) as f32)).collect();
            let b_raw: Vec<f32> = (0..d).map(|c| -0.15 + 0.01 * ((c % 23) as f32)).collect();

            // Reference separate residual add + LayerNorm
            let res_ref_t =
                Tensor::<3>::from_data(TensorData::new(res_raw.clone(), [b, t, d]), &ad_dev)
                    .require_grad();
            let del_ref_t =
                Tensor::<3>::from_data(TensorData::new(del_raw.clone(), [b, t, d]), &ad_dev)
                    .require_grad();
            let w_ref_t =
                Tensor::<1>::from_data(TensorData::new(w_raw.clone(), [d]), &ad_dev).require_grad();
            let b_ref_t =
                Tensor::<1>::from_data(TensorData::new(b_raw.clone(), [d]), &ad_dev).require_grad();

            let u_ref = res_ref_t.clone() + del_ref_t.clone();
            let mean = u_ref.clone().mean_dim(2);
            let centered = u_ref.clone() - mean;
            let var = (centered.clone() * centered.clone()).mean_dim(2);
            let inv_std = (var + eps).sqrt().recip();
            let y_ref = centered * inv_std * w_ref_t.clone().reshape([1, 1, d])
                + b_ref_t.clone().reshape([1, 1, d]);

            let u_ref_vec = tensor_to_f32_vec(&u_ref);
            let y_ref_vec = tensor_to_f32_vec(&y_ref);

            // 1. CPU helper parity
            let (u_cpu, y_cpu) =
                fused_residual_layernorm_cpu(&res_raw, &del_raw, &w_raw, &b_raw, eps);
            assert!(
                max_abs_diff(&u_cpu, &u_ref_vec) < 1e-5,
                "CPU updated_residual diff >= 1e-5 for [{b},{t},{d}]"
            );
            assert!(
                max_abs_diff(&y_cpu, &y_ref_vec) < 1e-5,
                "CPU normalized diff >= 1e-5 for [{b},{t},{d}]"
            );

            // 2. Non-autodiff Burn tensor parity
            let (u_got, y_got) = fused_residual_layernorm(
                Tensor::<3>::from_data(TensorData::new(res_raw.clone(), [b, t, d]), &device),
                Tensor::<3>::from_data(TensorData::new(del_raw.clone(), [b, t, d]), &device),
                Tensor::<1>::from_data(TensorData::new(w_raw.clone(), [d]), &device),
                Tensor::<1>::from_data(TensorData::new(b_raw.clone(), [d]), &device),
                eps,
            );
            assert_eq!(u_got.dims(), [b, t, d]);
            assert_eq!(y_got.dims(), [b, t, d]);
            assert!(max_abs_diff(&tensor_to_f32_vec(&u_got), &u_ref_vec) < 1e-5);
            assert!(max_abs_diff(&tensor_to_f32_vec(&y_got), &y_ref_vec) < 1e-5);

            // 3. Autodiff forward + backward parity (both u and y contributing to loss!)
            let g_u_raw = deterministic_f32(total, 0xB303_3333 ^ (d as u64), 0.6);
            let g_y_raw = deterministic_f32(total, 0xB304_4444 ^ (d as u64), 0.9);
            let gu_t = Tensor::<3>::from_data(TensorData::new(g_u_raw, [b, t, d]), &ad_dev);
            let gy_t = Tensor::<3>::from_data(TensorData::new(g_y_raw, [b, t, d]), &ad_dev);

            let ref_loss = (u_ref * gu_t.clone()).sum() + (y_ref * gy_t.clone()).sum();
            let ref_grads = ref_loss.backward();

            let res_ad =
                Tensor::<3>::from_data(TensorData::new(res_raw, [b, t, d]), &ad_dev).require_grad();
            let del_ad =
                Tensor::<3>::from_data(TensorData::new(del_raw, [b, t, d]), &ad_dev).require_grad();
            let w_ad =
                Tensor::<1>::from_data(TensorData::new(w_raw, [d]), &ad_dev).require_grad();
            let b_ad =
                Tensor::<1>::from_data(TensorData::new(b_raw, [d]), &ad_dev).require_grad();

            let (u_ad, y_ad) = fused_residual_layernorm(
                res_ad.clone(),
                del_ad.clone(),
                w_ad.clone(),
                b_ad.clone(),
                eps,
            );
            assert!(max_abs_diff(&tensor_to_f32_vec(&u_ad), &u_ref_vec) < 1e-5);
            assert!(max_abs_diff(&tensor_to_f32_vec(&y_ad), &y_ref_vec) < 1e-5);

            let fused_loss = (u_ad * gu_t).sum() + (y_ad * gy_t).sum();
            let fused_grads = fused_loss.backward();

            assert!(
                max_abs_diff(
                    &tensor_to_f32_vec(&res_ad.grad(&fused_grads).unwrap()),
                    &tensor_to_f32_vec(&res_ref_t.grad(&ref_grads).unwrap())
                ) < 1e-4
            );
            assert!(
                max_abs_diff(
                    &tensor_to_f32_vec(&del_ad.grad(&fused_grads).unwrap()),
                    &tensor_to_f32_vec(&del_ref_t.grad(&ref_grads).unwrap())
                ) < 1e-4
            );
            assert!(
                max_abs_diff(
                    &tensor_to_f32_vec(&w_ad.grad(&fused_grads).unwrap()),
                    &tensor_to_f32_vec(&w_ref_t.grad(&ref_grads).unwrap())
                ) < 1e-4
            );
            assert!(
                max_abs_diff(
                    &tensor_to_f32_vec(&b_ad.grad(&fused_grads).unwrap()),
                    &tensor_to_f32_vec(&b_ref_t.grad(&ref_grads).unwrap())
                ) < 1e-4
            );
        }
    }

    #[test]
    fn spikecore_c3_muon_newton_schulz_and_ternary_flip_rate() {
        // Helper: symmetric Jacobi eigenvalues of an m x m matrix (for exact singular value check of X X^T).
        let symmetric_eigenvalues = |mut a: Vec<f64>, m: usize| -> Vec<f64> {
            for _ in 0..(m * m * 8).max(32) {
                let mut p = 0usize;
                let mut q = 1usize;
                let mut max_val = 0.0_f64;
                for i in 0..m {
                    for j in (i + 1)..m {
                        let v = a[i * m + j].abs();
                        if v > max_val {
                            max_val = v;
                            p = i;
                            q = j;
                        }
                    }
                }
                if max_val < 1e-12 {
                    break;
                }
                let app = a[p * m + p];
                let aqq = a[q * m + q];
                let apq = a[p * m + q];
                let tau = (aqq - app) / (2.0 * apq);
                let t = if tau >= 0.0 {
                    1.0 / (tau + (1.0 + tau * tau).sqrt())
                } else {
                    -1.0 / (-tau + (1.0 + tau * tau).sqrt())
                };
                let c = 1.0 / (1.0 + t * t).sqrt();
                let s = t * c;
                for k in 0..m {
                    if k != p && k != q {
                        let akp = a[k * m + p];
                        let akq = a[k * m + q];
                        let new_kp = c * akp - s * akq;
                        let new_kq = s * akp + c * akq;
                        a[k * m + p] = new_kp;
                        a[p * m + k] = new_kp;
                        a[k * m + q] = new_kq;
                        a[q * m + k] = new_kq;
                    }
                }
                a[p * m + p] = app - t * apq;
                a[q * m + q] = aqq + t * apq;
                a[p * m + q] = 0.0;
                a[q * m + p] = 0.0;
            }
            (0..m).map(|i| a[i * m + i]).collect()
        };

        // 1. Muon Newton-Schulz orthogonalization on square, wide (rows < cols), and tall (rows > cols)
        for &(rows, cols) in &[(16usize, 16usize), (12, 24), (24, 12)] {
            // Well-conditioned full-rank test matrix (diagonal + deterministic random perturbation)
            let mut g =
                deterministic_f32(rows * cols, 0xC3C3_0000 ^ ((rows * 31 + cols) as u64), 0.6);
            for i in 0..rows.min(cols) {
                g[i * cols + i] += 1.5_f32 + 0.1 * (i as f32);
            }
            let ortho = newton_schulz_orthogonalize_2d_cpu(&g, rows, cols, 5);
            assert_eq!(ortho.len(), rows * cols);
            assert!(
                ortho.iter().all(|v| v.is_finite()),
                "non-finite value in Newton-Schulz output for {rows}x{cols}"
            );

            // Exact transpose equivariance: NS(G^T) == NS(G)^T
            let mut g_t = vec![0.0_f32; rows * cols];
            for r in 0..rows {
                for c in 0..cols {
                    g_t[c * rows + r] = g[r * cols + c];
                }
            }
            let ortho_t = newton_schulz_orthogonalize_2d_cpu(&g_t, cols, rows, 5);
            let mut ortho_transposed = vec![0.0_f32; rows * cols];
            for r in 0..rows {
                for c in 0..cols {
                    ortho_transposed[c * rows + r] = ortho[r * cols + c];
                }
            }
            assert!(
                max_abs_diff(&ortho_t, &ortho_transposed) < 1e-5,
                "transpose equivariance failed for {rows}x{cols}: diff={}",
                max_abs_diff(&ortho_t, &ortho_transposed)
            );

            // Undo sqrt(max/min) scaling and verify every singular value of X (sqrt eigenvalues of X X^T)
            // lies in Muon's quintic orthogonalization band (~[0.65, 1.25], near 1.0).
            let scale = ((rows.max(cols) as f32) / (rows.min(cols) as f32)).sqrt();
            let unscaled: Vec<f32> = ortho.iter().map(|&v| v / scale).collect();

            let m = rows.min(cols);
            let mut gram = vec![0.0_f64; m * m];
            for i in 0..m {
                for j in 0..m {
                    let mut dot = 0.0_f64;
                    if rows <= cols {
                        for k in 0..cols {
                            dot += (unscaled[i * cols + k] as f64)
                                * (unscaled[j * cols + k] as f64);
                        }
                    } else {
                        for k in 0..rows {
                            dot += (unscaled[k * cols + i] as f64)
                                * (unscaled[k * cols + j] as f64);
                        }
                    }
                    gram[i * m + j] = dot;
                }
            }
            let eigvals = symmetric_eigenvalues(gram, m);
            let mut sv_min = f64::INFINITY;
            let mut sv_max = 0.0_f64;
            for &lam in &eigvals {
                assert!(lam > 0.0, "expected positive Gram eigenvalue, got {lam}");
                let sv = lam.sqrt();
                sv_min = sv_min.min(sv);
                sv_max = sv_max.max(sv);
            }
            assert!(
                sv_min > 0.65 && sv_max < 1.25,
                "Muon singular values out of [0.65, 1.25] for {rows}x{cols}: [{sv_min:.4}, {sv_max:.4}]"
            );
            assert!(
                sv_max / sv_min < 1.8,
                "Muon condition number too high for {rows}x{cols}: {:.3}",
                sv_max / sv_min
            );
        }

        // Zero gradient returns exact zeros (finite, zero NaN)
        let zero_ortho = newton_schulz_orthogonalize_2d_cpu(&[0.0_f32; 16], 4, 4, 0);
        assert!(zero_ortho.iter().all(|&v| v == 0.0_f32));

        // 2. Ternary flip rate exact counting
        let w0 = [1.0_f32, -1.0, 0.0, 1.0, -1.0, 0.0, 1.0, -1.0];
        // mean(|w0|) = 6/8 = 0.75 => w0 / 0.75 = [1.33, -1.33, 0, 1.33, -1.33, 0, 1.33, -1.33]
        // signs0 = [1, -1, 0, 1, -1, 0, 1, -1]
        let mut prev_empty: Vec<i8> = Vec::new();
        assert_eq!(compute_ternary_flip_rate_cpu(&mut prev_empty, &w0, BITLINEAR_GAMMA_EPS), 0.0);

        // Vec helper initializes empty Vec and returns 0.0
        let mut prev_vec: Vec<i8> = Vec::new();
        let rate_init = compute_ternary_flip_rate_vec_cpu(&mut prev_vec, &w0, BITLINEAR_GAMMA_EPS);
        assert_eq!(rate_init, 0.0_f32);
        assert_eq!(prev_vec, vec![1, -1, 0, 1, -1, 0, 1, -1]);

        // Unchanged weights -> exact 0.0 flip rate
        assert_eq!(
            compute_ternary_flip_rate_cpu(&mut prev_vec, &w0, BITLINEAR_GAMMA_EPS),
            0.0_f32
        );

        // Flip exactly 2 of 8 signs -> flip rate == 0.25
        let w1 = [-1.0_f32, -1.0, 1.0, 1.0, -1.0, 0.0, 1.0, -1.0];
        // mean(|w1|) = 7/8 = 0.875 => signs1 = [-1, -1, 1, 1, -1, 0, 1, -1] (indices 0 and 2 flipped!)
        let rate1 = compute_ternary_flip_rate_cpu(&mut prev_vec, &w1, BITLINEAR_GAMMA_EPS);
        assert!(
            (rate1 - 0.25_f32).abs() < 1e-7,
            "expected flip rate 0.25, got {rate1}"
        );
        assert_eq!(prev_vec, vec![-1, -1, 1, 1, -1, 0, 1, -1]);

        // Sentinel-initialized slice initializes cleanly and returns 0.0
        let mut sentinel = vec![i8::MIN; w1.len()];
        assert_eq!(
            compute_ternary_flip_rate_cpu(&mut sentinel, &w1, BITLINEAR_GAMMA_EPS),
            0.0_f32
        );
        assert_eq!(sentinel, vec![-1, -1, 1, 1, -1, 0, 1, -1]);
    }

    #[test]
    fn ddp_gpu_int8_blockwise_quant_average_dequant_roundtrip_and_edge_cases() {
        let device = test_device();
        let ad_dev = device.clone().autodiff();

        let rel_l2_err = |got: &[f32], reference: &[f32]| -> f32 {
            assert_eq!(got.len(), reference.len());
            let mut num = 0.0_f64;
            let mut den = 0.0_f64;
            for (&g, &r) in got.iter().zip(reference.iter()) {
                let d = (g as f64) - (r as f64);
                num += d * d;
                den += (r as f64) * (r as f64);
            }
            if den == 0.0 {
                num.sqrt() as f32
            } else {
                (num.sqrt() / den.sqrt()) as f32
            }
        };

        // 1. Empty tensor edge case
        let empty_t = Tensor::<1>::empty([0], &device);
        let empty_pkt = quantize_grad_blockwise_int8_gpu(empty_t);
        assert_eq!(empty_pkt.numel, 0);
        assert!(empty_pkt.q_i8.is_empty());
        assert!(empty_pkt.scales_f32.is_empty());
        let empty_avg = average_int8_grad_packets_parallel(&[empty_pkt.clone(), empty_pkt]);
        assert_eq!(empty_avg.numel, 0);
        let empty_deq = dequantize_grad_blockwise_int8_gpu(&empty_avg, &device);
        assert_eq!(empty_deq.dims(), [0]);
        assert_eq!(empty_deq.dtype(), DType::F32);

        // 2. Exact multiples & non-multiples of DDP_INT8_BLOCK_SIZE (256), including large
        //    length (> 32K elems) that exercises multi-threaded std::thread::scope averaging.
        for &numel in &[1usize, 3, 7, 255, 256, 257, 777, 4096, 40_003] {
            let g0 = deterministic_f32(numel, 0xD1D1_0000 ^ (numel as u64), 0.75);
            let g1 = deterministic_f32(numel, 0xD2D2_0000 ^ (numel as u64), 0.65);

            let t0 = Tensor::<1>::from_data(TensorData::new(g0.clone(), [numel]), &device);
            let t1 = Tensor::<1>::from_data(TensorData::new(g1.clone(), [numel]), &device);

            let pkt0 = quantize_grad_blockwise_int8_gpu(t0);
            let pkt1 = quantize_grad_blockwise_int8_gpu(t1);

            assert_eq!(pkt0.numel, numel);
            assert_eq!(pkt0.q_i8.len(), numel);
            assert_eq!(pkt0.scales_f32.len(), numel.div_ceil(DDP_INT8_BLOCK_SIZE));
            assert!(pkt0.q_i8.iter().all(|&q| (-127..=127).contains(&q)));

            // Single-rank round-trip accuracy < 1.5%
            let deq0 = dequantize_grad_blockwise_int8_gpu(&pkt0, &device);
            assert_eq!(deq0.dims(), [numel]);
            assert_eq!(deq0.dtype(), DType::F32);
            let got0 = tensor_to_f32_vec(&deq0);
            let err0 = rel_l2_err(&got0, &g0);
            assert!(
                err0 < 0.015,
                "single-rank roundtrip rel_l2_err={err0:.5} >= 1.5% for numel={numel}"
            );

            // Single-packet parallel average identity
            let avg1 = average_int8_grad_packets_parallel(std::slice::from_ref(&pkt0));
            assert_eq!(avg1, pkt0);

            // 2-rank parallel averaging parity vs exact FP32 mean (< 1.5%)
            let avg2 = average_int8_grad_packets_parallel(&[pkt0, pkt1]);
            assert_eq!(avg2.numel, numel);
            assert_eq!(avg2.q_i8.len(), numel);
            assert_eq!(avg2.scales_f32.len(), numel.div_ceil(DDP_INT8_BLOCK_SIZE));
            let deq_avg2 = dequantize_grad_blockwise_int8_gpu(&avg2, &device);
            assert_eq!(deq_avg2.dims(), [numel]);
            assert_eq!(deq_avg2.dtype(), DType::F32);
            let got_avg2 = tensor_to_f32_vec(&deq_avg2);
            let ref_avg2: Vec<f32> = g0
                .iter()
                .zip(g1.iter())
                .map(|(&a, &b)| 0.5_f32 * (a + b))
                .collect();
            let err_avg2 = rel_l2_err(&got_avg2, &ref_avg2);
            assert!(
                err_avg2 < 0.015,
                "2-rank averaged rel_l2_err={err_avg2:.5} >= 1.5% for numel={numel}"
            );
        }

        // 3. Multi-rank (world_size = 4) averaging parity vs FP32 mean across multiple threads
        let numel_4r = 35_011usize;
        let ranks_f32: Vec<Vec<f32>> = (0..4u64)
            .map(|r| deterministic_f32(numel_4r, 0x4444_0000 ^ (r * 0x101), 0.5 + 0.1 * r as f32))
            .collect();
        let rank_pkts: Vec<GpuInt8GradPacket> = ranks_f32
            .iter()
            .map(|g| {
                quantize_grad_blockwise_int8_gpu(Tensor::<1>::from_data(
                    TensorData::new(g.clone(), [numel_4r]),
                    &device,
                ))
            })
            .collect();
        let avg4 = average_int8_grad_packets_parallel(&rank_pkts);
        let got_avg4 = tensor_to_f32_vec(&dequantize_grad_blockwise_int8_gpu(&avg4, &device));
        let ref_avg4: Vec<f32> = (0..numel_4r)
            .map(|i| {
                (ranks_f32[0][i] + ranks_f32[1][i] + ranks_f32[2][i] + ranks_f32[3][i]) * 0.25_f32
            })
            .collect();
        let err_avg4 = rel_l2_err(&got_avg4, &ref_avg4);
        assert!(
            err_avg4 < 0.015,
            "4-rank averaged rel_l2_err={err_avg4:.5} >= 1.5%"
        );

        // 4. All-zero blocks mixed with active blocks + exact cancellation to zero
        let mix_len = DDP_INT8_BLOCK_SIZE * 3 + 19;
        let mut g_pos = vec![0.0_f32; mix_len];
        let mut g_neg = vec![0.0_f32; mix_len];
        // Block 0: all zeros on both ranks
        // Block 1: active on rank 0, exact opposite on rank 1 -> mean is exact zero
        for i in DDP_INT8_BLOCK_SIZE..(2 * DDP_INT8_BLOCK_SIZE) {
            let v = ((i as f32) * 0.17).sin() * 2.5_f32;
            g_pos[i] = v;
            g_neg[i] = -v;
        }
        // Block 2 + tail: active on rank 0, zeros on rank 1
        for (i, slot) in g_pos
            .iter_mut()
            .enumerate()
            .skip(2 * DDP_INT8_BLOCK_SIZE)
        {
            *slot = ((i as f32) * 0.23).cos() * 0.4_f32;
        }
        let p_pos = quantize_grad_blockwise_int8_gpu(Tensor::<1>::from_data(
            TensorData::new(g_pos.clone(), [mix_len]),
            &device,
        ));
        let p_neg = quantize_grad_blockwise_int8_gpu(Tensor::<1>::from_data(
            TensorData::new(g_neg.clone(), [mix_len]),
            &device,
        ));
        assert_eq!(p_pos.scales_f32[0], 0.0_f32);
        assert!(p_pos.q_i8[..DDP_INT8_BLOCK_SIZE].iter().all(|&q| q == 0));

        let p_mix_avg = average_int8_grad_packets_parallel(&[p_pos, p_neg]);
        assert_eq!(p_mix_avg.scales_f32[0], 0.0_f32);
        assert_eq!(p_mix_avg.scales_f32[1], 0.0_f32);
        assert!(p_mix_avg.q_i8[..(2 * DDP_INT8_BLOCK_SIZE)]
            .iter()
            .all(|&q| q == 0));

        let mix_deq = tensor_to_f32_vec(&dequantize_grad_blockwise_int8_gpu(&p_mix_avg, &device));
        assert!(mix_deq[..(2 * DDP_INT8_BLOCK_SIZE)]
            .iter()
            .all(|&v| v == 0.0_f32));
        let mix_ref: Vec<f32> = g_pos
            .iter()
            .zip(g_neg.iter())
            .map(|(&a, &b)| 0.5_f32 * (a + b))
            .collect();
        assert!(
            rel_l2_err(&mix_deq, &mix_ref) < 0.015,
            "mixed zero/active block rel_l2_err >= 1.5%"
        );

        // 5. BF16 input + Autodiff device preservation
        let ad_len = 600usize;
        let g_ad_raw = deterministic_f32(ad_len, 0xBF16_AD00, 1.25);
        let g_bf16 = Tensor::<1>::from_data(TensorData::new(g_ad_raw.clone(), [ad_len]), &ad_dev)
            .cast(FloatDType::BF16);
        let pkt_bf16 = quantize_grad_blockwise_int8_gpu(g_bf16);
        let deq_ad = dequantize_grad_blockwise_int8_gpu(&pkt_bf16, &ad_dev);
        assert!(deq_ad.is_autodiff(), "autodiff device status must be preserved");
        assert_eq!(deq_ad.dtype(), DType::F32);
        assert_eq!(deq_ad.dims(), [ad_len]);
        let bf16_err = rel_l2_err(&tensor_to_f32_vec(&deq_ad), &g_ad_raw);
        assert!(
            bf16_err < 0.015,
            "BF16+Autodiff roundtrip rel_l2_err={bf16_err:.5} >= 1.5%"
        );

        // 6. Larger non-aligned shape for sparse_spike_dw (> 128 d_out columns & > 32 tokens)
        let (nt, di, do_wide) = (71usize, 19usize, 263usize);
        let mut rng = 0x5A1C_E263u64;
        let wide_spikes: Vec<f32> = (0..(nt * di))
            .map(|_| {
                rng = splitmix64_mix(rng);
                if rng.is_multiple_of(10) { 1.0_f32 } else { 0.0_f32 }
            })
            .collect();
        let wide_gy = deterministic_f32(nt * do_wide, 0x6A1D_0263, 0.7);
        let wide_ref = sparse_spike_dw_cpu(&wide_spikes, &wide_gy, nt, di, do_wide);
        let wide_got = sparse_spike_dw(
            Tensor::<2>::from_data(TensorData::new(wide_spikes, [nt, di]), &device),
            Tensor::<2>::from_data(TensorData::new(wide_gy, [nt, do_wide]), &device),
        );
        assert_eq!(wide_got.dims(), [di, do_wide]);
        assert!(
            max_abs_diff(&tensor_to_f32_vec(&wide_got), &wide_ref) < 1e-4,
            "wide sparse_spike_dw diff >= 1e-4"
        );
    }
}
