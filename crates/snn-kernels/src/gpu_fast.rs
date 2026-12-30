//! GPU Event-Driven, Multiplication-Free 2-Bit Fast Inference Kernels (`--gpu-fast`).
//!
//! Owned exclusively by Worker 1 (`@gpu-fast-infer`).
//!
//! Provides load-time 2-bit ternary weight repacking (`16 weights / u32`, encoding `00 = 0`,
//! `01 = +1`, `10 = -1`), per-row symmetric INT8 `lm_head` quantization, four CubeCL 0.11.4
//! inference kernels (plus pipeline helper kernels for zero-intermediate-sync full-model GPU
//! execution), and bit-exact CPU simulation functions operating on the exact same repacked
//! buffers so `--features cpu` tests exercise the entire `--gpu-fast` pipeline identically.

use cubecl::prelude::*;
use snn_core::LifConfig;

use crate::bitplane_gemv::{INT8_ACT_EPS, INT8_ACT_QMAX, cube_count_for_threads};

/// Re-exported CubeCL GPU client type so downstream crates (`snn-model`) do not need a direct
/// `cubecl` dependency in `Cargo.toml`.
pub use cubecl::client::Client as GpuFastClient;

/// Re-exported CubeCL GPU buffer handle type so downstream crates (`snn-model`) do not need a
/// direct `cubecl` dependency in `Cargo.toml`.
pub use cubecl::server::Handle as GpuFastHandle;

/// Maximum number of active `(col_idx, spike_val)` events cached in GPU shared memory per tile
/// in [`spike_bitlinear_event_driven_kernel`] (`1024 * (4 + 4) = 8 KiB < 16 KiB` Vulkan/WGPU cap).
/// Layers with more than `1024` active spikes seamlessly read remaining events from global memory.
pub const MAX_SHARED_ACTIVE_SPIKES: usize = 1024;

/// Active spike shared-memory tile capacity used by fused `v_proj + next_ln1 + shift + LoRA`
/// kernels (`512 * (4 + 4) = 4 KiB`), leaving headroom for FP32 LoRA shared memory within the
/// `16 KiB` Vulkan/WGPU workgroup storage limit while fitting 100% of typical `~8%` firing on 500M
/// (`K ~ 410`) in a single tile.
pub const FUSED_LORA_SHARED_ACTIVE_SPIKES: usize = 512;

/// Maximum input dimension `d_in` cached in GPU shared memory as unpacked `i32`/`f32` elements
/// (`3072 * 4 + 256 * 4 = 13 KiB < 16 KiB` Vulkan/WGPU workgroup storage limit).
/// Larger dimensions (`d_in > 3072`) automatically route to the zero-host-sync global-memory path.
pub const MAX_SHARED_FAST_DIM: usize = 3072;

/// Minimum floor for per-row symmetric INT8 `lm_head` weight scale denominator.
pub const LM_HEAD_SCALE_EPS: f32 = 1e-8_f32;

/// Default workgroup size (`256` threads) for GEMV, reduction, and scan kernels.
const FAST_CUBE_DIM: u32 = 256;

// ============================================================================
// 0. Device Buffer & Copy/Zero Helpers (Zero Direct CubeCL Dep in snn-model)
// ============================================================================

/// Allocates an uninitialized GPU buffer capable of holding `len.max(1)` `f32` elements.
#[inline]
pub fn gpu_alloc_f32(client: &GpuFastClient, len: usize) -> GpuFastHandle {
    client.empty(len.max(1) * size_of::<f32>())
}

/// Allocates an uninitialized GPU buffer capable of holding `len.max(1)` `u32` elements.
#[inline]
pub fn gpu_alloc_u32(client: &GpuFastClient, len: usize) -> GpuFastHandle {
    client.empty(len.max(1) * size_of::<u32>())
}

/// Allocates an uninitialized GPU buffer capable of holding `len.max(1)` `i32` elements.
#[inline]
pub fn gpu_alloc_i32(client: &GpuFastClient, len: usize) -> GpuFastHandle {
    client.empty(len.max(1) * size_of::<i32>())
}

/// Uploads a host `&[f32]` slice to a new GPU buffer (allocating 1 dummy element if empty).
#[inline]
pub fn gpu_upload_f32(client: &GpuFastClient, data: &[f32]) -> GpuFastHandle {
    if data.is_empty() {
        client.create_from_slice(f32::as_bytes(&[0.0_f32]))
    } else {
        client.create_from_slice(f32::as_bytes(data))
    }
}

/// Uploads a host `&[u32]` slice to a new GPU buffer (allocating 1 dummy element if empty).
#[inline]
pub fn gpu_upload_u32(client: &GpuFastClient, data: &[u32]) -> GpuFastHandle {
    if data.is_empty() {
        client.create_from_slice(u32::as_bytes(&[0u32]))
    } else {
        client.create_from_slice(u32::as_bytes(data))
    }
}

/// Uploads a host `&[i32]` slice to a new GPU buffer (allocating 1 dummy element if empty).
#[inline]
pub fn gpu_upload_i32(client: &GpuFastClient, data: &[i32]) -> GpuFastHandle {
    if data.is_empty() {
        client.create_from_slice(i32::as_bytes(&[0i32]))
    } else {
        client.create_from_slice(i32::as_bytes(data))
    }
}

/// Reads `len` `f32` elements synchronously from `handle` back to host memory.
#[inline]
pub fn gpu_read_f32(client: &GpuFastClient, handle: GpuFastHandle, len: usize) -> Vec<f32> {
    if len == 0 {
        return Vec::new();
    }
    let bytes = client
        .read_one(handle)
        .expect("failed to read f32 buffer from GPU");
    f32::from_bytes(&bytes)[..len].to_vec()
}

/// Reads `len` `u32` elements synchronously from `handle` back to host memory.
#[inline]
pub fn gpu_read_u32(client: &GpuFastClient, handle: GpuFastHandle, len: usize) -> Vec<u32> {
    if len == 0 {
        return Vec::new();
    }
    let bytes = client
        .read_one(handle)
        .expect("failed to read u32 buffer from GPU");
    u32::from_bytes(&bytes)[..len].to_vec()
}

/// Reads `len` `i32` elements synchronously from `handle` back to host memory.
#[inline]
pub fn gpu_read_i32(client: &GpuFastClient, handle: GpuFastHandle, len: usize) -> Vec<i32> {
    if len == 0 {
        return Vec::new();
    }
    let bytes = client
        .read_one(handle)
        .expect("failed to read i32 buffer from GPU");
    i32::from_bytes(&bytes)[..len].to_vec()
}

/// Synchronizes queued GPU kernels on `client` by reading a small fence handle (`4` bytes).
#[inline]
pub fn gpu_stream_sync(client: &GpuFastClient, fence_u32_handle: GpuFastHandle) {
    let _ = client
        .read_one(fence_u32_handle)
        .expect("failed to synchronize GPU command stream");
}

/// CubeCL kernel that fills `dst[0..len]` with `0.0_f32` in-place on GPU.
#[cube(launch)]
pub fn zero_f32_buffer_kernel(dst: &mut [f32], len: u32) {
    let idx = ABSOLUTE_POS;
    if idx >= len as usize {
        terminate!();
    }
    dst[idx] = f32::new(0.0_f32);
}

/// Launches [`zero_f32_buffer_kernel`] to zero `len` `f32` elements in `dst` in-place on GPU.
pub fn launch_zero_f32_buffer(client: &GpuFastClient, dst: GpuFastHandle, len: usize) {
    if len == 0 {
        return;
    }
    let cube_dim = CubeDim::new_1d(FAST_CUBE_DIM);
    let cube_count = cube_count_for_threads(len, FAST_CUBE_DIM);
    zero_f32_buffer_kernel::launch(
        client,
        cube_count,
        cube_dim,
        unsafe { BufferArg::from_raw_parts(dst, len) },
        len as u32,
    );
}

/// CubeCL kernel that performs a device-to-device subrange copy
/// `dst[dst_offset + i] = src[src_offset + i]` for `i in 0..len`.
#[cube(launch)]
pub fn copy_f32_subrange_kernel(
    src: &[f32],
    dst: &mut [f32],
    src_offset: u32,
    dst_offset: u32,
    len: u32,
) {
    let idx = ABSOLUTE_POS;
    if idx >= len as usize {
        terminate!();
    }
    dst[dst_offset as usize + idx] = src[src_offset as usize + idx];
}

/// Launches a device-to-device copy of `len` `f32` elements from `src[src_offset..]` into
/// `dst[dst_offset..]` (`src` and `dst` must be distinct buffer handles).
#[allow(clippy::too_many_arguments)]
pub fn launch_copy_f32_subrange(
    client: &GpuFastClient,
    src: GpuFastHandle,
    src_total_len: usize,
    src_offset: usize,
    dst: GpuFastHandle,
    dst_total_len: usize,
    dst_offset: usize,
    len: usize,
) {
    if len == 0 {
        return;
    }
    assert!(src_offset + len <= src_total_len);
    assert!(dst_offset + len <= dst_total_len);
    let cube_dim = CubeDim::new_1d(FAST_CUBE_DIM);
    let cube_count = cube_count_for_threads(len, FAST_CUBE_DIM);
    copy_f32_subrange_kernel::launch(
        client,
        cube_count,
        cube_dim,
        unsafe { BufferArg::from_raw_parts(src, src_total_len.max(1)) },
        unsafe { BufferArg::from_raw_parts(dst, dst_total_len.max(1)) },
        src_offset as u32,
        dst_offset as u32,
        len as u32,
    );
}

/// Launches a full device-to-device copy of `len` `f32` elements from `src` into `dst`.
#[inline]
pub fn launch_copy_f32_buffer(
    client: &GpuFastClient,
    src: GpuFastHandle,
    dst: GpuFastHandle,
    len: usize,
) {
    launch_copy_f32_subrange(client, src, len, 0, dst, len, 0, len);
}

#[inline]
fn shared_fast_bucket(elems: usize) -> usize {
    if elems <= 256 {
        256
    } else if elems <= 512 {
        512
    } else if elems <= 1024 {
        1024
    } else if elems <= 1280 {
        1280
    } else if elems <= 2048 {
        2048
    } else if elems <= 2560 {
        2560
    } else {
        MAX_SHARED_FAST_DIM
    }
}

#[inline]
fn shared_rank_bucket(rank: usize) -> usize {
    if rank <= 64 {
        64
    } else if rank <= 128 {
        128
    } else {
        256
    }
}

#[inline]
fn fused_quads_per_thread(d_out: usize) -> usize {
    if d_out <= 1024 {
        1
    } else if d_out <= 2048 {
        2
    } else {
        3
    }
}

/// Returns `true` when `ln1 + time_mix_shift_rkv + dynamic_decay_lora` fits in a single fused
/// 1-cube kernel within the `16 KiB` Vulkan/WGPU workgroup shared-memory cap.
#[inline]
pub fn can_fuse_ln_tmix_shift_lora(
    d_model: usize,
    has_dynamic_decay: bool,
    rank: usize,
) -> bool {
    if d_model == 0 {
        return false;
    }
    if !has_dynamic_decay {
        return true;
    }
    d_model <= MAX_SHARED_FAST_DIM && rank > 0 && rank <= 256
}

/// Returns `true` when `v_proj` (`SpikeBitLinear` + gate + residual) + next layer's
/// `ln1 + time_mix_shift_rkv + dynamic_decay_lora` fits in a single fused 1-cube kernel within
/// the `16 KiB` Vulkan/WGPU workgroup shared-memory cap (`<= 15,872 B` safety margin).
#[inline]
pub fn can_fuse_vproj_tmix_shift_lora(
    d_model: usize,
    has_dynamic_decay: bool,
    rank: usize,
) -> bool {
    if d_model == 0 || d_model > MAX_SHARED_FAST_DIM {
        return false;
    }
    if !has_dynamic_decay {
        return true;
    }
    if rank == 0 || rank > 256 || d_model > 2560 {
        return false;
    }
    let d_cap = shared_fast_bucket(d_model);
    let r_cap = shared_rank_bucket(rank);
    let total_bytes = FUSED_LORA_SHARED_ACTIVE_SPIKES * 8 + 256 * 4 + (d_cap + r_cap) * 4;
    total_bytes <= 15_872
}

/// Exact IEEE-754 round-ties-to-even inside CubeCL `#[cube]` kernels so activation quantization
/// matches `f32::round_ties_even()` on CPU identically across CUDA, Vulkan/SPIR-V, and Metal.
#[cube]
fn round_ties_even_cube(y: f32) -> f32 {
    let half = f32::new(0.5_f32);
    let one = f32::new(1.0_f32);
    let two = f32::new(2.0_f32);
    let fl = y.floor();
    let diff = y - fl;
    let is_even = ((fl * half).floor() * two) == fl;
    let tie_val = select(is_even, fl, fl + one);
    let gt_val = select(diff > half, fl + one, fl);
    select(diff == half, tie_val, gt_val)
}

// ============================================================================
// 1. Load-Time 2-Bit Weight Repacking & Per-Row INT8 LM Head Quantization
// ============================================================================

/// Encodes a ternary weight `(pos_bit, neg_bit)` into its 2-bit code:
/// - `00` (`0u32`) = `0`
/// - `01` (`1u32`) = `+1`
/// - `10` (`2u32`) = `-1`
#[inline]
fn encode_ternary_2bit(pos_bit: u32, neg_bit: u32) -> u32 {
    if pos_bit != 0 {
        0b01u32
    } else if neg_bit != 0 {
        0b10u32
    } else {
        0b00u32
    }
}

/// Repacks `PackedBitLinear` dual bit-planes (`pos_masks`, `neg_masks` in `[d_out, words_per_col]`
/// layout) into **column-major by input channel `i`**, contiguous along output channel `j`:
///
/// - Shape: `[d_in, out_words_per_in]` where `out_words_per_in = d_out.div_ceil(16)`.
/// - Each `u32` at `packed[i * out_words_per_in + ow]` packs 16 consecutive output weights
///   `W_q[i, ow * 16 + lane]` (`lane in 0..16`) at bit shift `2 * lane` (`00 = 0`, `01 = +1`,
///   `10 = -1`; tail lanes `>= d_out` are zero-padded).
/// - For 500M (`d_out = 1280`), each input column `i` is `80` contiguous `u32`s (`320 B`),
///   enabling coalesced warp fetches over ONLY the `~8%` firing input columns!
///
/// Returns `(packed_words, out_words_per_in)`.
pub fn repack_col_major_2bit_from_bitplanes(
    pos_masks: &[u32],
    neg_masks: &[u32],
    d_in: usize,
    d_out: usize,
    words_per_col: usize,
) -> (Vec<u32>, usize) {
    assert_eq!(
        words_per_col,
        d_in.div_ceil(32),
        "words_per_col ({words_per_col}) != ceil(d_in / 32) ({})",
        d_in.div_ceil(32)
    );
    assert_eq!(
        pos_masks.len(),
        d_out * words_per_col,
        "pos_masks len {} != d_out * words_per_col ({})",
        pos_masks.len(),
        d_out * words_per_col
    );
    assert_eq!(
        neg_masks.len(),
        d_out * words_per_col,
        "neg_masks len {} != d_out * words_per_col ({})",
        neg_masks.len(),
        d_out * words_per_col
    );

    let out_words_per_in = d_out.div_ceil(16);
    let mut packed = vec![0u32; d_in * out_words_per_in];

    for j in 0..d_out {
        let src_base = j * words_per_col;
        let ow = j / 16;
        let shift = (j % 16) * 2;
        for w in 0..words_per_col {
            let pos = pos_masks[src_base + w];
            let neg = neg_masks[src_base + w];
            let mut nz = pos | neg;
            let i_base = w * 32;
            while nz != 0 {
                let b = nz.trailing_zeros() as usize;
                let i = i_base + b;
                if i < d_in {
                    let code = encode_ternary_2bit((pos >> b) & 1, (neg >> b) & 1);
                    packed[i * out_words_per_in + ow] |= code << shift;
                }
                nz &= nz - 1;
            }
        }
    }

    (packed, out_words_per_in)
}

/// Repacks `PackedInt8BitLinear` dual bit-planes (`pos_masks`, `neg_masks` in
/// `[d_out, words_per_col]` layout) into a **warp-coalesced transposed 2-bit layout** for
/// [`int8_bitlinear_gemv_kernel`]:
///
/// - Shape: `[in_words_per_out, d_out]` (`packed[iw * d_out + j]`) where
///   `in_words_per_out = d_in.div_ceil(16)`.
/// - Each `u32` at `packed[iw * d_out + j]` packs 16 consecutive input weights
///   `W_q[iw * 16 + lane, j]` (`lane in 0..16`) for output channel `j` at bit shift `2 * lane`
///   (`00 = 0`, `01 = +1`, `10 = -1`; tail lanes `>= d_in` are zero-padded).
/// - In GPU execution, adjacent threads `j = 0..31` of a warp fetch `packed[iw * d_out + 0..31]`
///   (`128` contiguous bytes = 1 single coalesced VRAM/L2 transaction) while reading
///   `shared_x_q[iw * 16 + 0..15]` via zero-bank-conflict shared-memory broadcast.
///
/// Returns `(packed_words, in_words_per_out)`.
pub fn repack_row_major_2bit_from_bitplanes(
    pos_masks: &[u32],
    neg_masks: &[u32],
    d_in: usize,
    d_out: usize,
    words_per_col: usize,
) -> (Vec<u32>, usize) {
    assert_eq!(
        words_per_col,
        d_in.div_ceil(32),
        "words_per_col ({words_per_col}) != ceil(d_in / 32) ({})",
        d_in.div_ceil(32)
    );
    assert_eq!(
        pos_masks.len(),
        d_out * words_per_col,
        "pos_masks len {} != d_out * words_per_col ({})",
        pos_masks.len(),
        d_out * words_per_col
    );
    assert_eq!(
        neg_masks.len(),
        d_out * words_per_col,
        "neg_masks len {} != d_out * words_per_col ({})",
        neg_masks.len(),
        d_out * words_per_col
    );

    let in_words_per_out = d_in.div_ceil(16);
    let mut packed = vec![0u32; in_words_per_out * d_out];

    for j in 0..d_out {
        let src_base = j * words_per_col;
        for w in 0..words_per_col {
            let pos = pos_masks[src_base + w];
            let neg = neg_masks[src_base + w];
            let mut nz = pos | neg;
            let i_base = w * 32;
            while nz != 0 {
                let b = nz.trailing_zeros() as usize;
                let i = i_base + b;
                if i < d_in {
                    let iw = i / 16;
                    let shift = (i % 16) * 2;
                    let code = encode_ternary_2bit((pos >> b) & 1, (neg >> b) & 1);
                    packed[iw * d_out + j] |= code << shift;
                }
                nz &= nz - 1;
            }
        }
    }

    (packed, in_words_per_out)
}

/// Quantizes row-major `[vocab_size, d_model]` FP32 `lm_head` (or tied embedding) weights into
/// symmetric per-vocab-row `i8` (`[-127, 127]`) and FP32 `row_scale[v] = max_abs.max(1e-8) / 127.0`.
///
/// Returns `(weights_i8 [vocab_size * d_model], row_scales [vocab_size])`.
pub fn quantize_lm_head_rows_int8(
    weight_vocab_by_d: &[f32],
    vocab_size: usize,
    d_model: usize,
) -> (Vec<i8>, Vec<f32>) {
    assert_eq!(
        weight_vocab_by_d.len(),
        vocab_size * d_model,
        "weight_vocab_by_d len {} != vocab_size ({vocab_size}) * d_model ({d_model})",
        weight_vocab_by_d.len()
    );

    let mut weights_i8 = vec![0i8; vocab_size * d_model];
    let mut row_scales = vec![LM_HEAD_SCALE_EPS / INT8_ACT_QMAX; vocab_size];

    if vocab_size == 0 || d_model == 0 {
        return (weights_i8, row_scales);
    }

    for v in 0..vocab_size {
        let src = &weight_vocab_by_d[v * d_model..(v + 1) * d_model];
        let max_abs = src.iter().fold(0.0_f32, |m, &val| m.max(val.abs()));
        let denom = max_abs.max(LM_HEAD_SCALE_EPS);
        row_scales[v] = denom / INT8_ACT_QMAX;
        if max_abs > 0.0_f32 {
            let inv_scale = INT8_ACT_QMAX / denom;
            let dst = &mut weights_i8[v * d_model..(v + 1) * d_model];
            for (d, &val) in dst.iter_mut().zip(src.iter()) {
                *d = (val * inv_scale)
                    .round_ties_even()
                    .clamp(-127.0_f32, 127.0_f32) as i8;
            }
        }
    }

    (weights_i8, row_scales)
}

/// Transposes and quantizes untied `[d_model, vocab_size]` `CpuLinear` FP32 weights into
/// row-major `[vocab_size, d_model]` symmetric per-vocab-row `i8` (`[-127, 127]`) and FP32
/// `row_scale[v] = max_abs.max(1e-8) / 127.0`.
///
/// Produces bit-for-bit identical `(weights_i8, row_scales)` to transposing `[d_model, vocab_size]`
/// into `[vocab_size, d_model]` and calling [`quantize_lm_head_rows_int8`].
pub fn quantize_col_major_linear_rows_int8(
    weight_d_by_vocab: &[f32],
    d_model: usize,
    vocab_size: usize,
) -> (Vec<i8>, Vec<f32>) {
    assert_eq!(
        weight_d_by_vocab.len(),
        d_model * vocab_size,
        "weight_d_by_vocab len {} != d_model ({d_model}) * vocab_size ({vocab_size})",
        weight_d_by_vocab.len()
    );

    let mut weights_i8 = vec![0i8; vocab_size * d_model];
    let mut row_scales = vec![LM_HEAD_SCALE_EPS / INT8_ACT_QMAX; vocab_size];

    if vocab_size == 0 || d_model == 0 {
        return (weights_i8, row_scales);
    }

    let mut row_max = vec![0.0_f32; vocab_size];
    for i in 0..d_model {
        let src_row = &weight_d_by_vocab[i * vocab_size..(i + 1) * vocab_size];
        for (v, &val) in src_row.iter().enumerate() {
            let a = val.abs();
            if a > row_max[v] {
                row_max[v] = a;
            }
        }
    }

    let mut inv_scales = vec![0.0_f32; vocab_size];
    for v in 0..vocab_size {
        let denom = row_max[v].max(LM_HEAD_SCALE_EPS);
        row_scales[v] = denom / INT8_ACT_QMAX;
        if row_max[v] > 0.0_f32 {
            inv_scales[v] = INT8_ACT_QMAX / denom;
        }
    }

    for i in 0..d_model {
        let src_row = &weight_d_by_vocab[i * vocab_size..(i + 1) * vocab_size];
        for (v, &val) in src_row.iter().enumerate() {
            let inv = inv_scales[v];
            if inv > 0.0_f32 {
                weights_i8[v * d_model + i] = (val * inv)
                    .round_ties_even()
                    .clamp(-127.0_f32, 127.0_f32) as i8;
            }
        }
    }

    (weights_i8, row_scales)
}

/// Packs row-major `[vocab_size, d_model]` `i8` weights (`4 x i8` per little-endian `u32`) into
/// warp-coalesced `[d_words4, vocab_size]` layout (`packed[w4 * vocab_size + v]`, where
/// `d_words4 = d_model.div_ceil(4)`) for [`lm_head_int8_gemv_kernel`].
///
/// Returns `(packed_u32, d_words4)`.
pub fn pack_int8_rows_warp_coalesced_u32(
    weights_i8: &[i8],
    vocab_size: usize,
    d_model: usize,
) -> (Vec<u32>, usize) {
    assert_eq!(
        weights_i8.len(),
        vocab_size * d_model,
        "weights_i8 len {} != vocab_size ({vocab_size}) * d_model ({d_model})",
        weights_i8.len()
    );
    let d_words4 = d_model.div_ceil(4);
    let mut packed = vec![0u32; d_words4 * vocab_size];

    for v in 0..vocab_size {
        let row = &weights_i8[v * d_model..(v + 1) * d_model];
        for w4 in 0..d_words4 {
            let base = w4 * 4;
            let b0 = row.get(base).copied().unwrap_or(0) as u8 as u32;
            let b1 = row.get(base + 1).copied().unwrap_or(0) as u8 as u32;
            let b2 = row.get(base + 2).copied().unwrap_or(0) as u8 as u32;
            let b3 = row.get(base + 3).copied().unwrap_or(0) as u8 as u32;
            packed[w4 * vocab_size + v] = b0 | (b1 << 8) | (b2 << 16) | (b3 << 24);
        }
    }

    (packed, d_words4)
}

// ============================================================================
// 2. Kernel 1: Event-Driven Spike Compaction & 2-Bit Ternary GEMV
// ============================================================================

/// Converts a float spike activation `s` into its exact integer spike level matching
/// `snn_model::PackedBitLinear::forward_spikes` / `forward_spikes_bipolar`.
#[inline]
pub fn quantize_spike_level_cpu(s: f32, max_spike_level: u32, bipolar: bool) -> i32 {
    let _ = bipolar;
    if max_spike_level <= 1 {
        if s > 0.5_f32 {
            1
        } else if s < -0.5_f32 {
            -1
        } else {
            0
        }
    } else if s > 0.0_f32 {
        (s.round() as u32).min(max_spike_level) as i32
    } else if s < 0.0_f32 {
        -(((-s).round() as u32).min(max_spike_level) as i32)
    } else {
        0
    }
}

/// Compacts non-zero spikes from `spikes[0..d_in]` into pre-allocated slices
/// `active_idx_out[0..K]` and `active_val_out[0..K]`, returning the active spike count `K`.
pub fn spike_compaction_into_cpu(
    spikes: &[f32],
    max_spike_level: u32,
    bipolar: bool,
    active_idx_out: &mut [u32],
    active_val_out: &mut [i32],
) -> usize {
    assert!(active_idx_out.len() >= spikes.len());
    assert!(active_val_out.len() >= spikes.len());
    let mut k = 0usize;
    for (i, &s) in spikes.iter().enumerate() {
        let val = quantize_spike_level_cpu(s, max_spike_level, bipolar);
        if val != 0 {
            active_idx_out[k] = i as u32;
            active_val_out[k] = val;
            k += 1;
        }
    }
    k
}

/// Compacts non-zero spikes from `spikes` into `(active_idx[0..K], active_val[0..K], K)`.
pub fn spike_compaction_cpu(
    spikes: &[f32],
    max_spike_level: u32,
    bipolar: bool,
) -> (Vec<u32>, Vec<i32>, usize) {
    let mut active_idx = vec![0u32; spikes.len()];
    let mut active_val = vec![0i32; spikes.len()];
    let k = spike_compaction_into_cpu(
        spikes,
        max_spike_level,
        bipolar,
        &mut active_idx,
        &mut active_val,
    );
    active_idx.truncate(k);
    active_val.truncate(k);
    (active_idx, active_val, k)
}

/// Accumulates `w_code * val` (`w_code in {0b00=0, 0b01=+1, 0b10=-1}`) into `acc` with
/// **ZERO multiplications** (pure bit-test + signed integer addition/subtraction / shift):
/// - `val == 1`: `±1`
/// - `val == 2`: `±(1 << 1)`
/// - general signed integer `val` (`bipolar` or `|val| > 2`): `+val` on `01`, `-val` on `10`.
#[inline]
fn accum_ternary_2bit_mul_free_cpu(code: u32, val: i32) -> i32 {
    let pos = if (code & 1u32) != 0 { val } else { 0 };
    let neg = if (code & 2u32) != 0 { val } else { 0 };
    pos - neg
}

/// Zero-allocation CPU execution of Kernel 1 (`spike_bitlinear_event_driven_kernel`) on the
/// exact repacked column-major 2-bit buffer produced by [`repack_col_major_2bit_from_bitplanes`].
///
/// Visits ONLY `k in 0..k_active` active input columns, performs **zero multiplications** inside
/// the inner loop, and applies a single final FP32 multiply by `gamma`.
#[allow(clippy::too_many_arguments)]
pub fn spike_bitlinear_event_driven_into_cpu(
    active_idx: &[u32],
    active_val: &[i32],
    k_active: usize,
    packed_col_major_2bit: &[u32],
    d_in: usize,
    d_out: usize,
    out_words_per_in: usize,
    gamma: f32,
    out: &mut [f32],
    acc_scratch: &mut [i32],
) {
    assert_eq!(out.len(), d_out);
    assert_eq!(out_words_per_in, d_out.div_ceil(16));
    assert_eq!(packed_col_major_2bit.len(), d_in * out_words_per_in);
    assert!(active_idx.len() >= k_active && active_val.len() >= k_active);
    assert!(acc_scratch.len() >= d_out);

    if d_out == 0 {
        return;
    }
    if d_in == 0 || k_active == 0 {
        out.fill(0.0_f32);
        return;
    }

    let acc = &mut acc_scratch[..d_out];
    acc.fill(0);

    for k in 0..k_active {
        let col = active_idx[k] as usize;
        assert!(col < d_in, "active_idx[{k}] = {col} >= d_in ({d_in})");
        let val = active_val[k];
        if val == 0 {
            continue;
        }
        let col_words = &packed_col_major_2bit[col * out_words_per_in..(col + 1) * out_words_per_in];
        for (ow, &word) in col_words.iter().enumerate() {
            if word == 0 {
                continue;
            }
            let j_base = ow * 16;
            let lanes = (d_out - j_base).min(16);
            for lane in 0..lanes {
                let code = (word >> (lane * 2)) & 0b11u32;
                acc[j_base + lane] += accum_ternary_2bit_mul_free_cpu(code, val);
            }
        }
    }

    for (dst, &a) in out.iter_mut().zip(acc.iter()) {
        *dst = (a as f32) * gamma;
    }
}

/// CPU equivalent of Kernel 1 (`spike_bitlinear_event_driven_kernel`) operating on the exact
/// repacked column-major 2-bit buffer (`[d_in, out_words_per_in]`).
#[allow(clippy::too_many_arguments)]
pub fn spike_bitlinear_event_driven_cpu(
    active_idx: &[u32],
    active_val: &[i32],
    k_active: usize,
    packed_col_major_2bit: &[u32],
    d_in: usize,
    d_out: usize,
    out_words_per_in: usize,
    gamma: f32,
) -> Vec<f32> {
    let mut out = vec![0.0_f32; d_out];
    let mut acc = vec![0i32; d_out];
    spike_bitlinear_event_driven_into_cpu(
        active_idx,
        active_val,
        k_active,
        packed_col_major_2bit,
        d_in,
        d_out,
        out_words_per_in,
        gamma,
        &mut out,
        &mut acc,
    );
    out
}

/// Convenience CPU helper: compacts `spikes` via [`spike_compaction_cpu`] and runs
/// [`spike_bitlinear_event_driven_cpu`].
#[allow(clippy::too_many_arguments)]
pub fn spike_bitlinear_from_spikes_cpu(
    spikes: &[f32],
    max_spike_level: u32,
    bipolar: bool,
    packed_col_major_2bit: &[u32],
    d_in: usize,
    d_out: usize,
    out_words_per_in: usize,
    gamma: f32,
) -> Vec<f32> {
    assert_eq!(spikes.len(), d_in);
    let (active_idx, active_val, k) = spike_compaction_cpu(spikes, max_spike_level, bipolar);
    spike_bitlinear_event_driven_cpu(
        &active_idx,
        &active_val,
        k,
        packed_col_major_2bit,
        d_in,
        d_out,
        out_words_per_in,
        gamma,
    )
}

/// CubeCL 0.11.4 1-Cube Parallel Prefix-Sum Spike Compaction Kernel (`256` threads).
///
/// Streams `spikes[0..d_in]` in 256-channel tiles, converts each spike to its exact integer
/// level (`{0, 1, ..., D}` or `[-D, ..., +D]`), compacts non-zero spikes in deterministic
/// ascending channel order into:
/// - `active_idx_and_counts[idx_offset + k] = col_idx`
/// - `active_val[k] = spike_int`
/// - `active_idx_and_counts[count_offset] = K`
/// - (when `accum_total_spikes == true`) `active_idx_and_counts[total_offset] += K`
#[cube(launch)]
#[allow(
    clippy::too_many_arguments,
    clippy::manual_div_ceil,
    clippy::collapsible_if
)]
pub fn spike_compaction_kernel(
    spikes: &[f32],
    active_idx_and_counts: &mut [u32],
    active_val: &mut [i32],
    d_in: u32,
    count_offset: u32,
    total_offset: u32,
    idx_offset: u32,
    #[comptime] max_spike_level: u32,
    #[comptime] bipolar: bool,
    #[comptime] accum_total_spikes: bool,
    #[comptime] block_threads: usize,
) {
    let _ = bipolar;
    let mut s_scan = Shared::<[u32]>::new_slice(block_threads);
    let mut s_running = Shared::<[u32]>::new_slice(1usize);

    let tid = UNIT_POS as usize;
    let n_in = d_in as usize;
    let num_tiles = (n_in + block_threads - 1usize) / block_threads;

    if tid == 0usize {
        s_running[0usize] = 0u32;
    }
    sync_cube();

    let zero_f = f32::new(0.0_f32);
    let half_f = f32::new(0.5_f32);
    let neg_half_f = f32::new(-0.5_f32);

    for tile in 0..num_tiles {
        let i = tile * block_threads + tid;
        let mut val = i32::new(0);
        if i < n_in {
            let s = spikes[i];
            if comptime!(max_spike_level <= 1) {
                let pos = select(s > half_f, i32::new(1), i32::new(0));
                let neg = select(s < neg_half_f, i32::new(-1), i32::new(0));
                val = pos + neg;
            } else {
                let max_lvl = f32::cast_from(max_spike_level);
                let pos_lvl = round_ties_even_cube(s).clamp(zero_f, max_lvl);
                let neg_lvl = round_ties_even_cube(zero_f - s).clamp(zero_f, max_lvl);
                let pos_i = i32::cast_from(pos_lvl);
                let neg_i = i32::cast_from(neg_lvl);
                val = select(s > zero_f, pos_i, select(s < zero_f, i32::new(0) - neg_i, i32::new(0)));
            }
        }

        let is_active = select(val != i32::new(0), 1u32, 0u32);
        s_scan[tid] = is_active;
        sync_cube();

        let mut offset = 1usize;
        while offset < block_threads {
            let prev = if tid >= offset {
                s_scan[tid - offset]
            } else {
                0u32
            };
            sync_cube();
            if tid >= offset {
                s_scan[tid] += prev;
            }
            sync_cube();
            offset <<= 1usize;
        }

        let base_k = s_running[0usize];
        if is_active != 0u32 {
            let dst = (base_k + s_scan[tid] - 1u32) as usize;
            active_idx_and_counts[idx_offset as usize + dst] = u32::cast_from(i);
            active_val[dst] = val;
        }
        let tile_sum = s_scan[block_threads - 1usize];
        sync_cube();
        if tid == 0usize {
            s_running[0usize] = base_k + tile_sum;
        }
        sync_cube();
    }

    if tid == 0usize {
        let total_k = s_running[0usize];
        active_idx_and_counts[count_offset as usize] = total_k;
        if comptime!(accum_total_spikes) {
            active_idx_and_counts[total_offset as usize] += total_k;
        }
    }
}

/// Launches [`spike_compaction_kernel`] into pre-allocated GPU buffers with zero host sync.
#[allow(clippy::too_many_arguments)]
pub fn launch_spike_compaction_into(
    client: &GpuFastClient,
    spikes: GpuFastHandle,
    active_idx_and_counts: GpuFastHandle,
    idx_buf_len: usize,
    active_val: GpuFastHandle,
    val_buf_len: usize,
    d_in: usize,
    count_offset: usize,
    total_offset: usize,
    idx_offset: usize,
    max_spike_level: u32,
    bipolar: bool,
    accum_total_spikes: bool,
) {
    let cube_dim = CubeDim::new_1d(FAST_CUBE_DIM);
    let cube_count = CubeCount::Static(1, 1, 1);
    spike_compaction_kernel::launch(
        client,
        cube_count,
        cube_dim,
        unsafe { BufferArg::from_raw_parts(spikes, d_in.max(1)) },
        unsafe { BufferArg::from_raw_parts(active_idx_and_counts, idx_buf_len.max(1)) },
        unsafe { BufferArg::from_raw_parts(active_val, val_buf_len.max(1)) },
        d_in as u32,
        count_offset as u32,
        total_offset as u32,
        idx_offset as u32,
        max_spike_level.max(1),
        bipolar,
        accum_total_spikes,
        FAST_CUBE_DIM as usize,
    );
}

/// CubeCL 0.11.4 Kernel 1: Event-Driven, Multiplication-Free 2-Bit Ternary Spike GEMV.
///
/// - Reads `K = active_idx_and_counts[count_offset]` directly on GPU (zero host sync!).
/// - Collaboratively caches `(active_idx, active_val)` in GPU shared memory in tiles of
///   `shared_cap` (`MAX_SHARED_ACTIVE_SPIKES = 1024`, covering 100% of typical `~8%` sparse layers
///   in a single tile and seamlessly handling up to 100% dense spikes via multi-tile streaming).
/// - Each thread `quad_idx = ABSOLUTE_POS` owns 4 consecutive output channels
///   `j_base = quad_idx * 4` (`1 byte = 4 x 2-bit weights` inside `packed_weights[col * out_words_per_in + (quad_idx >> 2)]`),
///   giving 100% coalesced 32-byte L1 sector warp loads across active columns and 4x higher SM
///   warp occupancy.
/// - Accumulates `00 -> 0`, `01 -> +val`, `10 -> -val` into four `i32` registers with **ZERO
///   multiplications**, applying a single final FP32 multiply by `gamma`.
#[cube(launch)]
#[allow(
    clippy::too_many_arguments,
    clippy::manual_div_ceil,
    clippy::collapsible_if
)]
pub fn spike_bitlinear_event_driven_kernel(
    active_idx_and_counts: &[u32],
    active_val: &[i32],
    packed_weights: &[u32],
    out: &mut [f32],
    d_out: u32,
    out_words_per_in: u32,
    count_offset: u32,
    idx_offset: u32,
    gamma: f32,
    #[comptime] shared_cap: usize,
) {
    let mut s_idx = Shared::<[u32]>::new_slice(shared_cap);
    let mut s_val = Shared::<[i32]>::new_slice(shared_cap);

    let tid = UNIT_POS as usize;
    let stride = CUBE_DIM as usize;
    let quad_idx = ABSOLUTE_POS;
    let n_out = d_out as usize;
    let j_base = quad_idx * 4usize;
    let valid_thread = j_base < n_out;

    let ow = quad_idx >> 2usize;
    let byte_shift = u32::cast_from((quad_idx & 3usize) * 8usize);
    let out_words = out_words_per_in as usize;

    let k_total = active_idx_and_counts[count_offset as usize] as usize;
    let num_tiles = (k_total + shared_cap - 1usize) / shared_cap;

    let mut acc0 = i32::new(0);
    let mut acc1 = i32::new(0);
    let mut acc2 = i32::new(0);
    let mut acc3 = i32::new(0);

    for tile in 0..num_tiles {
        let tile_start = tile * shared_cap;
        let rem = k_total - tile_start;
        let tile_len = select(rem < shared_cap, rem, shared_cap);

        for local in range_stepped(tid, tile_len, stride) {
            s_idx[local] = active_idx_and_counts[idx_offset as usize + tile_start + local];
            s_val[local] = active_val[tile_start + local];
        }
        sync_cube();

        if valid_thread {
            for local in 0..tile_len {
                let col = s_idx[local] as usize;
                let val = s_val[local];
                let packed_byte = (packed_weights[col * out_words + ow] >> byte_shift) & 0xFFu32;
                if packed_byte != 0u32 {
                    let c0 = packed_byte & 3u32;
                    let c1 = (packed_byte >> 2u32) & 3u32;
                    let c2 = (packed_byte >> 4u32) & 3u32;
                    let c3 = (packed_byte >> 6u32) & 3u32;

                    acc0 += select((c0 & 1u32) != 0u32, val, i32::new(0))
                        - select((c0 & 2u32) != 0u32, val, i32::new(0));
                    acc1 += select((c1 & 1u32) != 0u32, val, i32::new(0))
                        - select((c1 & 2u32) != 0u32, val, i32::new(0));
                    acc2 += select((c2 & 1u32) != 0u32, val, i32::new(0))
                        - select((c2 & 2u32) != 0u32, val, i32::new(0));
                    acc3 += select((c3 & 1u32) != 0u32, val, i32::new(0))
                        - select((c3 & 2u32) != 0u32, val, i32::new(0));
                }
            }
        }
        sync_cube();
    }

    if !valid_thread {
        terminate!();
    }

    out[j_base] = f32::cast_from(acc0) * gamma;
    if j_base + 1usize < n_out {
        out[j_base + 1usize] = f32::cast_from(acc1) * gamma;
    }
    if j_base + 2usize < n_out {
        out[j_base + 2usize] = f32::cast_from(acc2) * gamma;
    }
    if j_base + 3usize < n_out {
        out[j_base + 3usize] = f32::cast_from(acc3) * gamma;
    }
}

/// Launches [`spike_bitlinear_event_driven_kernel`] into pre-allocated `out` with zero host sync.
#[allow(clippy::too_many_arguments)]
pub fn launch_spike_bitlinear_event_driven_into(
    client: &GpuFastClient,
    active_idx_and_counts: GpuFastHandle,
    idx_buf_len: usize,
    active_val: GpuFastHandle,
    val_buf_len: usize,
    packed_weights: GpuFastHandle,
    out: GpuFastHandle,
    d_in: usize,
    d_out: usize,
    out_words_per_in: usize,
    count_offset: usize,
    idx_offset: usize,
    gamma: f32,
) {
    assert_eq!(out_words_per_in, d_out.div_ceil(16));
    if d_out == 0 {
        return;
    }
    let total_quads = d_out.div_ceil(4);
    let cube_dim = CubeDim::new_1d(FAST_CUBE_DIM);
    let cube_count = cube_count_for_threads(total_quads, FAST_CUBE_DIM);

    spike_bitlinear_event_driven_kernel::launch(
        client,
        cube_count,
        cube_dim,
        unsafe { BufferArg::from_raw_parts(active_idx_and_counts, idx_buf_len.max(1)) },
        unsafe { BufferArg::from_raw_parts(active_val, val_buf_len.max(1)) },
        unsafe { BufferArg::from_raw_parts(packed_weights, (d_in * out_words_per_in).max(1)) },
        unsafe { BufferArg::from_raw_parts(out, d_out) },
        d_out as u32,
        out_words_per_in as u32,
        count_offset as u32,
        idx_offset as u32,
        gamma,
        MAX_SHARED_ACTIVE_SPIKES,
    );
}

/// Host convenience wrapper: uploads `spikes` and `packed_col_major_2bit`, runs GPU compaction +
/// [`spike_bitlinear_event_driven_kernel`], and reads back `out [d_out]`.
#[allow(clippy::too_many_arguments)]
pub fn spike_bitlinear_event_driven_gpu(
    client: &GpuFastClient,
    spikes: &[f32],
    max_spike_level: u32,
    bipolar: bool,
    packed_col_major_2bit: &[u32],
    d_in: usize,
    d_out: usize,
    out_words_per_in: usize,
    gamma: f32,
) -> Vec<f32> {
    assert_eq!(spikes.len(), d_in);
    assert_eq!(out_words_per_in, d_out.div_ceil(16));
    assert_eq!(packed_col_major_2bit.len(), d_in * out_words_per_in);
    if d_out == 0 {
        return Vec::new();
    }
    if d_in == 0 {
        return vec![0.0_f32; d_out];
    }

    let spikes_h = gpu_upload_f32(client, spikes);
    let idx_len = 2 + d_in;
    let zero_idx = vec![0u32; idx_len];
    let idx_counts_h = gpu_upload_u32(client, &zero_idx);
    let val_h = gpu_alloc_i32(client, d_in);
    let weights_h = gpu_upload_u32(client, packed_col_major_2bit);
    let out_h = gpu_alloc_f32(client, d_out);

    launch_spike_compaction_into(
        client,
        spikes_h,
        idx_counts_h.clone(),
        idx_len,
        val_h.clone(),
        d_in,
        d_in,
        0,
        1,
        2,
        max_spike_level,
        bipolar,
        false,
    );
    launch_spike_bitlinear_event_driven_into(
        client,
        idx_counts_h,
        idx_len,
        val_h,
        d_in,
        weights_h,
        out_h.clone(),
        d_in,
        d_out,
        out_words_per_in,
        0,
        2,
        gamma,
    );

    gpu_read_f32(client, out_h, d_out)
}

// ============================================================================
// 3. Kernel 2: On-the-Fly INT8 Activation x 2-Bit Ternary GEMV
// ============================================================================

/// Zero-allocation CPU equivalent of Kernel 2 (`int8_bitlinear_gemv_kernel`) operating on the
/// exact repacked `[in_words_per_out, d_out]` 2-bit buffer from
/// [`repack_row_major_2bit_from_bitplanes`].
///
/// Quantizes continuous FP32 `x` on-the-fly (`alpha = max(|x_i|).max(INT8_ACT_EPS)`,
/// `x_q = round_ties_even(x * 127.0 / alpha).clamp(-127, 127)`), accumulates `01 => +x_q`,
/// `10 => -x_q`, `00 => 0` into `i32` with **zero multiplications**, and scales once by
/// `(alpha / 127.0) * gamma` in FP32.
#[allow(clippy::too_many_arguments)]
pub fn int8_bitlinear_2bit_gemv_into_cpu(
    x: &[f32],
    packed_row_major_2bit: &[u32],
    d_in: usize,
    d_out: usize,
    in_words_per_out: usize,
    gamma: f32,
    out: &mut [f32],
    x_q_scratch: &mut [i32],
) {
    assert_eq!(x.len(), d_in);
    assert_eq!(out.len(), d_out);
    assert_eq!(in_words_per_out, d_in.div_ceil(16));
    assert_eq!(packed_row_major_2bit.len(), in_words_per_out * d_out);
    let padded_in = in_words_per_out * 16;
    assert!(x_q_scratch.len() >= padded_in);

    if d_out == 0 {
        return;
    }
    if d_in == 0 {
        out.fill(0.0_f32);
        return;
    }

    let alpha = x
        .iter()
        .fold(0.0_f32, |m, &v| m.max(v.abs()))
        .max(INT8_ACT_EPS);
    let inv_alpha = INT8_ACT_QMAX / alpha;
    let x_q = &mut x_q_scratch[..padded_in];
    for (dst, &v) in x_q[..d_in].iter_mut().zip(x.iter()) {
        *dst = (v * inv_alpha)
            .round_ties_even()
            .clamp(-127.0_f32, 127.0_f32) as i32;
    }
    x_q[d_in..padded_in].fill(0);

    let scale = (alpha / INT8_ACT_QMAX) * gamma;

    for (j, out_j) in out.iter_mut().enumerate() {
        let mut acc: i32 = 0;
        for iw in 0..in_words_per_out {
            let word = packed_row_major_2bit[iw * d_out + j];
            if word == 0 {
                continue;
            }
            let i_base = iw * 16;
            for lane in 0..16 {
                let code = (word >> (lane * 2)) & 0b11u32;
                let xv = x_q[i_base + lane];
                acc += accum_ternary_2bit_mul_free_cpu(code, xv);
            }
        }
        *out_j = (acc as f32) * scale;
    }
}

/// CPU equivalent of Kernel 2 (`int8_bitlinear_gemv_kernel`) on the repacked 2-bit buffer.
pub fn int8_bitlinear_2bit_gemv_cpu(
    x: &[f32],
    packed_row_major_2bit: &[u32],
    d_in: usize,
    d_out: usize,
    in_words_per_out: usize,
    gamma: f32,
) -> Vec<f32> {
    let mut out = vec![0.0_f32; d_out];
    let mut x_q_scratch = vec![0i32; in_words_per_out * 16];
    int8_bitlinear_2bit_gemv_into_cpu(
        x,
        packed_row_major_2bit,
        d_in,
        d_out,
        in_words_per_out,
        gamma,
        &mut out,
        &mut x_q_scratch,
    );
    out
}

/// CubeCL 0.11.4 Kernel 2: Fused Shared-Memory On-the-Fly INT8 Quantization + 2-Bit Ternary GEMV
/// (`in_words_per_out * 16 <= MAX_SHARED_FAST_DIM`).
///
/// 1. Collaboratively reduces `alpha = max(|x_i|).max(INT8_ACT_EPS)` in FP32 shared memory.
/// 2. Collaboratively quantizes `x[0..d_in]` via exact IEEE round-ties-even into `shared_x_q`
///    (zero-padded up to `in_words_per_out * 16`).
/// 3. Each thread `j = ABSOLUTE_POS` streams warp-coalesced 2-bit words `packed_weights[iw * d_out + j]`,
///    accumulating `+x_q` / `-x_q` / `0` into `i32` with **zero multiplications**, and scales once
///    by `(alpha / 127.0) * gamma` in FP32.
#[cube(launch)]
#[allow(clippy::too_many_arguments)]
pub fn int8_bitlinear_gemv_kernel(
    x: &[f32],
    packed_weights: &[u32],
    out: &mut [f32],
    d_in: u32,
    d_out: u32,
    in_words_per_out: u32,
    gamma: f32,
    #[comptime] shared_capacity: usize,
) {
    let mut s_max = Shared::<[f32]>::new_slice(256usize);
    let mut shared_x_q = Shared::<[i32]>::new_slice(shared_capacity);

    let tid = UNIT_POS as usize;
    let stride = CUBE_DIM as usize;
    let n_in = d_in as usize;
    let in_words = in_words_per_out as usize;
    let padded_in = in_words * 16usize;

    let mut local_max = f32::new(0.0_f32);
    for idx in range_stepped(tid, n_in, stride) {
        let a = x[idx].abs();
        local_max = select(a > local_max, a, local_max);
    }
    s_max[tid] = local_max;
    sync_cube();
    if tid < 128usize {
        let a = s_max[tid];
        let b = s_max[tid + 128usize];
        s_max[tid] = select(b > a, b, a);
    }
    sync_cube();
    if tid < 64usize {
        let a = s_max[tid];
        let b = s_max[tid + 64usize];
        s_max[tid] = select(b > a, b, a);
    }
    sync_cube();
    if tid < 32usize {
        let a = s_max[tid];
        let b = s_max[tid + 32usize];
        s_max[tid] = select(b > a, b, a);
    }
    sync_cube();
    if tid < 16usize {
        let a = s_max[tid];
        let b = s_max[tid + 16usize];
        s_max[tid] = select(b > a, b, a);
    }
    sync_cube();
    if tid < 8usize {
        let a = s_max[tid];
        let b = s_max[tid + 8usize];
        s_max[tid] = select(b > a, b, a);
    }
    sync_cube();
    if tid < 4usize {
        let a = s_max[tid];
        let b = s_max[tid + 4usize];
        s_max[tid] = select(b > a, b, a);
    }
    sync_cube();
    if tid < 2usize {
        let a = s_max[tid];
        let b = s_max[tid + 2usize];
        s_max[tid] = select(b > a, b, a);
    }
    sync_cube();
    if tid < 1usize {
        let a = s_max[tid];
        let b = s_max[tid + 1usize];
        s_max[tid] = select(b > a, b, a);
    }
    sync_cube();

    let eps = f32::new(1e-5_f32);
    let qmax = f32::new(127.0_f32);
    let neg_qmax = f32::new(-127.0_f32);
    let raw_max = s_max[0usize];
    let alpha = select(raw_max > eps, raw_max, eps);
    let inv_alpha = qmax / alpha;

    for idx in range_stepped(tid, padded_in, stride) {
        if idx < n_in {
            let qf = round_ties_even_cube(x[idx] * inv_alpha).clamp(neg_qmax, qmax);
            shared_x_q[idx] = i32::cast_from(qf);
        } else {
            shared_x_q[idx] = i32::new(0);
        }
    }
    sync_cube();

    let j = ABSOLUTE_POS;
    let n_out = d_out as usize;
    if j >= n_out {
        terminate!();
    }

    let mut acc = i32::new(0);
    for iw in 0..in_words {
        let word = packed_weights[iw * n_out + j];
        if word != 0u32 {
            let i_base = iw * 16usize;
            #[unroll]
            for lane in 0..16usize {
                let shift = u32::cast_from(lane * 2usize);
                let code = (word >> shift) & 3u32;
                let xv = shared_x_q[i_base + lane];
                acc += select((code & 1u32) != 0u32, xv, i32::new(0))
                    - select((code & 2u32) != 0u32, xv, i32::new(0));
            }
        }
    }

    let scale = (alpha / qmax) * gamma;
    out[j] = f32::cast_from(acc) * scale;
}

/// On-device AbsMax INT8 quantization helper kernel used automatically when
/// `in_words_per_out * 16 > MAX_SHARED_FAST_DIM` (zero host sync).
#[cube(launch)]
pub fn quantize_int8_absmax_global_kernel(
    x: &[f32],
    x_q_out: &mut [i32],
    act_scale_out: &mut [f32],
    d_in: u32,
    padded_in: u32,
) {
    let mut s_max = Shared::<[f32]>::new_slice(256usize);

    let tid = UNIT_POS as usize;
    let stride = CUBE_DIM as usize;
    let n_in = d_in as usize;
    let n_pad = padded_in as usize;

    let mut local_max = f32::new(0.0_f32);
    for idx in range_stepped(tid, n_in, stride) {
        let a = x[idx].abs();
        local_max = select(a > local_max, a, local_max);
    }
    s_max[tid] = local_max;
    sync_cube();
    if tid < 128usize {
        let a = s_max[tid];
        let b = s_max[tid + 128usize];
        s_max[tid] = select(b > a, b, a);
    }
    sync_cube();
    if tid < 64usize {
        let a = s_max[tid];
        let b = s_max[tid + 64usize];
        s_max[tid] = select(b > a, b, a);
    }
    sync_cube();
    if tid < 32usize {
        let a = s_max[tid];
        let b = s_max[tid + 32usize];
        s_max[tid] = select(b > a, b, a);
    }
    sync_cube();
    if tid < 16usize {
        let a = s_max[tid];
        let b = s_max[tid + 16usize];
        s_max[tid] = select(b > a, b, a);
    }
    sync_cube();
    if tid < 8usize {
        let a = s_max[tid];
        let b = s_max[tid + 8usize];
        s_max[tid] = select(b > a, b, a);
    }
    sync_cube();
    if tid < 4usize {
        let a = s_max[tid];
        let b = s_max[tid + 4usize];
        s_max[tid] = select(b > a, b, a);
    }
    sync_cube();
    if tid < 2usize {
        let a = s_max[tid];
        let b = s_max[tid + 2usize];
        s_max[tid] = select(b > a, b, a);
    }
    sync_cube();
    if tid < 1usize {
        let a = s_max[tid];
        let b = s_max[tid + 1usize];
        s_max[tid] = select(b > a, b, a);
    }
    sync_cube();

    let eps = f32::new(1e-5_f32);
    let qmax = f32::new(127.0_f32);
    let neg_qmax = f32::new(-127.0_f32);
    let raw_max = s_max[0usize];
    let alpha = select(raw_max > eps, raw_max, eps);
    let inv_alpha = qmax / alpha;

    for idx in range_stepped(tid, n_pad, stride) {
        if idx < n_in {
            let qf = round_ties_even_cube(x[idx] * inv_alpha).clamp(neg_qmax, qmax);
            x_q_out[idx] = i32::cast_from(qf);
        } else {
            x_q_out[idx] = i32::new(0);
        }
    }

    if tid == 0usize {
        act_scale_out[0usize] = alpha / qmax;
    }
}

/// Global-memory fallback kernel for [`int8_bitlinear_gemv_kernel`] when
/// `in_words_per_out * 16 > MAX_SHARED_FAST_DIM`.
#[cube(launch)]
pub fn int8_bitlinear_gemv_global_kernel(
    x_q: &[i32],
    act_scale: &[f32],
    packed_weights: &[u32],
    out: &mut [f32],
    d_out: u32,
    in_words_per_out: u32,
    gamma: f32,
) {
    let j = ABSOLUTE_POS;
    let n_out = d_out as usize;
    if j >= n_out {
        terminate!();
    }

    let in_words = in_words_per_out as usize;
    let mut acc = i32::new(0);

    for iw in 0..in_words {
        let word = packed_weights[iw * n_out + j];
        if word != 0u32 {
            let i_base = iw * 16usize;
            #[unroll]
            for lane in 0..16usize {
                let shift = u32::cast_from(lane * 2usize);
                let code = (word >> shift) & 3u32;
                let xv = x_q[i_base + lane];
                acc += select((code & 1u32) != 0u32, xv, i32::new(0))
                    - select((code & 2u32) != 0u32, xv, i32::new(0));
            }
        }
    }

    out[j] = f32::cast_from(acc) * (act_scale[0usize] * gamma);
}

/// Launches Kernel 2 (`int8_bitlinear_gemv_kernel`, or the zero-host-sync global fallback when
/// `in_words_per_out * 16 > MAX_SHARED_FAST_DIM`) into pre-allocated `out`.
#[allow(clippy::too_many_arguments)]
pub fn launch_int8_bitlinear_gemv_into(
    client: &GpuFastClient,
    x: GpuFastHandle,
    packed_weights: GpuFastHandle,
    out: GpuFastHandle,
    global_xq_scratch: Option<(GpuFastHandle, GpuFastHandle)>,
    d_in: usize,
    d_out: usize,
    in_words_per_out: usize,
    gamma: f32,
) {
    assert_eq!(in_words_per_out, d_in.div_ceil(16));
    if d_out == 0 {
        return;
    }
    let padded_in = in_words_per_out * 16;
    let cube_dim = CubeDim::new_1d(FAST_CUBE_DIM);
    let cube_count = cube_count_for_threads(d_out, FAST_CUBE_DIM);

    if padded_in <= MAX_SHARED_FAST_DIM {
        let shared_cap = shared_fast_bucket(padded_in);
        int8_bitlinear_gemv_kernel::launch(
            client,
            cube_count,
            cube_dim,
            unsafe { BufferArg::from_raw_parts(x, d_in.max(1)) },
            unsafe { BufferArg::from_raw_parts(packed_weights, (in_words_per_out * d_out).max(1)) },
            unsafe { BufferArg::from_raw_parts(out, d_out) },
            d_in as u32,
            d_out as u32,
            in_words_per_out as u32,
            gamma,
            shared_cap,
        );
    } else {
        let (xq_h, scale_h) = global_xq_scratch
            .unwrap_or_else(|| (gpu_alloc_i32(client, padded_in), gpu_alloc_f32(client, 1)));
        quantize_int8_absmax_global_kernel::launch(
            client,
            CubeCount::Static(1, 1, 1),
            cube_dim,
            unsafe { BufferArg::from_raw_parts(x, d_in.max(1)) },
            unsafe { BufferArg::from_raw_parts(xq_h.clone(), padded_in.max(1)) },
            unsafe { BufferArg::from_raw_parts(scale_h.clone(), 1) },
            d_in as u32,
            padded_in as u32,
        );
        int8_bitlinear_gemv_global_kernel::launch(
            client,
            cube_count,
            cube_dim,
            unsafe { BufferArg::from_raw_parts(xq_h, padded_in.max(1)) },
            unsafe { BufferArg::from_raw_parts(scale_h, 1) },
            unsafe { BufferArg::from_raw_parts(packed_weights, (in_words_per_out * d_out).max(1)) },
            unsafe { BufferArg::from_raw_parts(out, d_out) },
            d_out as u32,
            in_words_per_out as u32,
            gamma,
        );
    }
}

/// Host convenience wrapper: uploads `x` and `packed_row_major_2bit`, runs
/// [`launch_int8_bitlinear_gemv_into`], and reads back `out [d_out]`.
pub fn int8_bitlinear_2bit_gemv_gpu(
    client: &GpuFastClient,
    x: &[f32],
    packed_row_major_2bit: &[u32],
    d_in: usize,
    d_out: usize,
    in_words_per_out: usize,
    gamma: f32,
) -> Vec<f32> {
    assert_eq!(x.len(), d_in);
    assert_eq!(in_words_per_out, d_in.div_ceil(16));
    assert_eq!(packed_row_major_2bit.len(), in_words_per_out * d_out);
    if d_out == 0 {
        return Vec::new();
    }
    if d_in == 0 {
        return vec![0.0_f32; d_out];
    }

    let x_h = gpu_upload_f32(client, x);
    let w_h = gpu_upload_u32(client, packed_row_major_2bit);
    let out_h = gpu_alloc_f32(client, d_out);

    launch_int8_bitlinear_gemv_into(
        client,
        x_h,
        w_h,
        out_h.clone(),
        None,
        d_in,
        d_out,
        in_words_per_out,
        gamma,
    );

    gpu_read_f32(client, out_h, d_out)
}

// ============================================================================
// 4. Kernel 3: Fused FP32 RWKV State + LIF Step + Compaction (TimeMix & ChannelMix)
// ============================================================================

#[inline]
fn sigmoid_scalar_f32(x: f32) -> f32 {
    1.0_f32 / (1.0_f32 + (-x).exp())
}

#[inline]
fn lif_step_scalar_exact(input: f32, v_prev: f32, cfg: &LifConfig) -> (f32, f32) {
    let v = v_prev * cfg.beta + input;
    let spike = if cfg.bipolar {
        if cfg.max_spike_level == 1 {
            let pos = if (v - cfg.v_th) >= 0.0_f32 { 1.0_f32 } else { 0.0_f32 };
            let neg = if (-v - cfg.v_th) >= 0.0_f32 { 1.0_f32 } else { 0.0_f32 };
            pos - neg
        } else {
            let max_d = cfg.max_spike_level as f32;
            let pos = (v / cfg.v_th).floor().clamp(0.0_f32, max_d);
            let neg = (-v / cfg.v_th).floor().clamp(0.0_f32, max_d);
            pos - neg
        }
    } else if cfg.max_spike_level == 1 {
        if (v - cfg.v_th) >= 0.0_f32 { 1.0_f32 } else { 0.0_f32 }
    } else {
        (v / cfg.v_th)
            .floor()
            .clamp(0.0_f32, cfg.max_spike_level as f32)
    };
    let v_next = if cfg.hard_reset {
        let fired = spike.abs().clamp(0.0_f32, 1.0_f32);
        v * (1.0_f32 - fired)
    } else {
        v - spike * cfg.v_th
    };
    (spike, v_next)
}

/// Strictly FP32 CPU equivalent of Kernel 3 (`rwkv_lif_step_fused_kernel`).
///
/// Updates `time_state` (`S_t`) and `time_lif_v` (`V_t`) in-place, writes float spikes into
/// `spikes_out[0..d_model]`, compacts non-zero integer spikes into
/// `(active_idx_out[0..K], active_val_out[0..K])`, and returns the active spike count `K`
/// (`d_model` when `dense_baseline == true`).
///
/// - Dynamic decay (`delta_w == Some(dw)`): `decay_or_base_w` is `time_decay_raw` (`[d_model]`),
///   computing `decay_t = exp(-exp(clamp(base_w + dw, -8.0, 2.0)))` and
///   `scale_t = sqrt(max(1 - decay_t^2, 1e-6))` in FP32.
/// - Static decay (`delta_w == None`): `decay_or_base_w` is `time_decay` (`[d_model]`) and
///   `static_scale` is `state_norm_scale` (`[d_model]`).
#[allow(clippy::too_many_arguments)]
pub fn rwkv_lif_step_fused_cpu(
    k_raw: &[f32],
    v_buf: &[f32],
    decay_or_base_w: &[f32],
    static_scale: Option<&[f32]>,
    delta_w: Option<&[f32]>,
    time_state: &mut [f32],
    time_lif_v: &mut [f32],
    spikes_out: &mut [f32],
    active_idx_out: &mut [u32],
    active_val_out: &mut [i32],
    lif: &LifConfig,
    dense_baseline: bool,
) -> usize {
    let d_model = k_raw.len();
    assert_eq!(v_buf.len(), d_model);
    assert_eq!(decay_or_base_w.len(), d_model);
    assert_eq!(time_state.len(), d_model);
    assert_eq!(time_lif_v.len(), d_model);
    assert_eq!(spikes_out.len(), d_model);
    if !dense_baseline {
        assert!(active_idx_out.len() >= d_model);
        assert!(active_val_out.len() >= d_model);
    }

    let mut k_active = 0usize;

    if let Some(dw_slice) = delta_w {
        assert_eq!(dw_slice.len(), d_model);
        for c in 0..d_model {
            let w = (decay_or_base_w[c] + dw_slice[c]).clamp(-8.0_f32, 2.0_f32);
            let decay_t = (-w.exp()).exp();
            let scale_t = (1.0_f32 - decay_t * decay_t).max(1e-6_f32).sqrt();
            let next_s = time_state[c] * decay_t + sigmoid_scalar_f32(k_raw[c]) * v_buf[c];
            time_state[c] = next_s;
            let lif_in = next_s * scale_t;
            if dense_baseline {
                spikes_out[c] = lif_in * sigmoid_scalar_f32(lif_in);
                k_active += 1;
            } else {
                let (s, next_v) = lif_step_scalar_exact(lif_in, time_lif_v[c], lif);
                time_lif_v[c] = next_v;
                spikes_out[c] = s;
                let s_int = s as i32;
                if s_int != 0 {
                    active_idx_out[k_active] = c as u32;
                    active_val_out[k_active] = s_int;
                    k_active += 1;
                }
            }
        }
    } else {
        let scale_slice = static_scale.expect("static_scale required when delta_w is None");
        assert_eq!(scale_slice.len(), d_model);
        for c in 0..d_model {
            let decay_t = decay_or_base_w[c];
            let scale_t = scale_slice[c];
            let next_s = time_state[c] * decay_t + sigmoid_scalar_f32(k_raw[c]) * v_buf[c];
            time_state[c] = next_s;
            let lif_in = next_s * scale_t;
            if dense_baseline {
                spikes_out[c] = lif_in * sigmoid_scalar_f32(lif_in);
                k_active += 1;
            } else {
                let (s, next_v) = lif_step_scalar_exact(lif_in, time_lif_v[c], lif);
                time_lif_v[c] = next_v;
                spikes_out[c] = s;
                let s_int = s as i32;
                if s_int != 0 {
                    active_idx_out[k_active] = c as u32;
                    active_val_out[k_active] = s_int;
                    k_active += 1;
                }
            }
        }
    }

    k_active
}

/// ChannelMix activation mode: standard LIF spiking (`use_dense_baseline=false, no_spike_ternary=false`).
pub const CMIX_ACT_LIF: u32 = 0;
/// ChannelMix activation mode: continuous `relu(x)^2` (`use_dense_baseline=true`).
pub const CMIX_ACT_RELU_SQ: u32 = 1;
/// ChannelMix activation mode: continuous `silu(x) = x * sigmoid(x)` (`no_spike_ternary=true, use_dense_baseline=false`).
pub const CMIX_ACT_SILU: u32 = 2;

/// Strictly FP32 CPU equivalent of [`channel_mix_lif_step_fused_kernel`] supporting all three
/// activation modes (`CMIX_ACT_LIF`, `CMIX_ACT_RELU_SQ`, `CMIX_ACT_SILU`).
#[allow(clippy::too_many_arguments)]
pub fn channel_mix_lif_step_fused_cpu_with_act(
    k_ffn: &[f32],
    channel_lif_v: &mut [f32],
    spikes_out: &mut [f32],
    active_idx_out: &mut [u32],
    active_val_out: &mut [i32],
    lif: &LifConfig,
    act_mode: u32,
) -> usize {
    let d_ffn = k_ffn.len();
    assert_eq!(channel_lif_v.len(), d_ffn);
    assert_eq!(spikes_out.len(), d_ffn);
    if act_mode == CMIX_ACT_LIF {
        assert!(active_idx_out.len() >= d_ffn);
        assert!(active_val_out.len() >= d_ffn);
    }

    let mut k_active = 0usize;
    for c in 0..d_ffn {
        if act_mode == CMIX_ACT_RELU_SQ {
            let r = k_ffn[c].max(0.0_f32);
            spikes_out[c] = r * r;
            k_active += 1;
        } else if act_mode == CMIX_ACT_SILU {
            let v = k_ffn[c];
            spikes_out[c] = v * sigmoid_scalar_f32(v);
            k_active += 1;
        } else {
            let (s, next_v) = lif_step_scalar_exact(k_ffn[c], channel_lif_v[c], lif);
            channel_lif_v[c] = next_v;
            spikes_out[c] = s;
            let s_int = s as i32;
            if s_int != 0 {
                active_idx_out[k_active] = c as u32;
                active_val_out[k_active] = s_int;
                k_active += 1;
            }
        }
    }
    k_active
}

/// Strictly FP32 CPU equivalent of [`channel_mix_lif_step_fused_kernel`].
///
/// Updates `channel_lif_v[0..d_ffn]` in-place, writes `spikes_out[0..d_ffn]`, compacts active
/// integer spikes into `(active_idx_out[0..K], active_val_out[0..K])`, and returns `K`.
pub fn channel_mix_lif_step_fused_cpu(
    k_ffn: &[f32],
    channel_lif_v: &mut [f32],
    spikes_out: &mut [f32],
    active_idx_out: &mut [u32],
    active_val_out: &mut [i32],
    lif: &LifConfig,
    dense_baseline: bool,
) -> usize {
    let act_mode = if dense_baseline {
        CMIX_ACT_RELU_SQ
    } else {
        CMIX_ACT_LIF
    };
    channel_mix_lif_step_fused_cpu_with_act(
        k_ffn,
        channel_lif_v,
        spikes_out,
        active_idx_out,
        active_val_out,
        lif,
        act_mode,
    )
}

/// CubeCL 0.11.4 Kernel 3: Strictly FP32 Fused RWKV Decay + Recurrent State + LIF Update +
/// On-Chip Prefix-Sum Spike Compaction (`8` storage buffer bindings, `1 KiB` shared memory).
///
/// - When `has_dynamic_decay == true`:
///   `decay_params[0..d_model]` holds `base_w` (`time_decay_raw`), `delta_w[0..d_model]` holds
///   LoRA `delta_w`, computing `decay_t = exp(-exp(clamp(base_w + delta_w, -8.0, 2.0)))` and
///   `scale_t = sqrt(max(1 - decay_t^2, 1e-6))` in FP32.
/// - When `has_dynamic_decay == false`:
///   `decay_params[0..d_model]` holds `time_decay` and `decay_params[d_model..2*d_model]` holds
///   `state_norm_scale`.
/// - Updates `state_buf[time_state_offset + c]` (`S_t`) and `state_buf[time_lif_v_offset + c]`
///   (`V_t`) in-place in FP32, writes `spikes_f32[c]`, compacts non-zero integer spikes into
///   `active_idx_and_counts[idx_offset + k]` & `active_val[k]`, sets
///   `active_idx_and_counts[count_offset] = K`, and adds `K` into
///   `active_idx_and_counts[total_offset]`.
#[cube(launch)]
#[allow(
    clippy::too_many_arguments,
    clippy::manual_div_ceil,
    clippy::collapsible_if,
    clippy::assign_op_pattern
)]
pub fn rwkv_lif_step_fused_kernel(
    k_raw: &[f32],
    v_buf: &[f32],
    decay_params: &[f32],
    delta_w: &[f32],
    state_buf: &mut [f32],
    spikes_f32: &mut [f32],
    active_idx_and_counts: &mut [u32],
    active_val: &mut [i32],
    d_model: u32,
    time_state_offset: u32,
    time_lif_v_offset: u32,
    count_offset: u32,
    total_offset: u32,
    idx_offset: u32,
    beta: f32,
    v_th: f32,
    #[comptime] has_dynamic_decay: bool,
    #[comptime] hard_reset: bool,
    #[comptime] max_spike_level: u32,
    #[comptime] bipolar: bool,
    #[comptime] dense_baseline: bool,
    #[comptime] accum_total_spikes: bool,
) {
    let mut s_scan = Shared::<[u32]>::new_slice(256usize);
    let mut s_running = Shared::<[u32]>::new_slice(1usize);

    let tid = UNIT_POS as usize;
    let n = d_model as usize;
    let ts_off = time_state_offset as usize;
    let tlv_off = time_lif_v_offset as usize;
    let num_tiles = (n + 255usize) / 256usize;

    if tid == 0usize {
        s_running[0usize] = 0u32;
    }
    sync_cube();

    let zero_f = f32::new(0.0_f32);
    let one_f = f32::new(1.0_f32);
    let w_min = f32::new(-8.0_f32);
    let w_max = f32::new(2.0_f32);
    let scale_eps = f32::new(1e-6_f32);

    for tile in 0..num_tiles {
        let c = tile * 256usize + tid;
        let mut val_int = i32::new(0);

        if c < n {
            let decay_t = if comptime!(has_dynamic_decay) {
                let w = (decay_params[c] + delta_w[c]).clamp(w_min, w_max);
                (zero_f - w.exp()).exp()
            } else {
                decay_params[c]
            };
            let scale_t = if comptime!(has_dynamic_decay) {
                let one_minus = one_f - decay_t * decay_t;
                let clamped = select(one_minus > scale_eps, one_minus, scale_eps);
                clamped.sqrt()
            } else {
                decay_params[n + c]
            };

            let sig_k = one_f / (one_f + (zero_f - k_raw[c]).exp());
            let prev_s = state_buf[ts_off + c];
            let next_s = prev_s * decay_t + sig_k * v_buf[c];
            state_buf[ts_off + c] = next_s;
            let lif_in = next_s * scale_t;

            if comptime!(dense_baseline) {
                let sig_in = one_f / (one_f + (zero_f - lif_in).exp());
                spikes_f32[c] = lif_in * sig_in;
            } else {
                let v = state_buf[tlv_off + c] * beta + lif_in;
                let spike_f = if comptime!(bipolar) {
                    if comptime!(max_spike_level == 1) {
                        let pos = select((v - v_th) >= zero_f, one_f, zero_f);
                        let neg = select(((zero_f - v) - v_th) >= zero_f, one_f, zero_f);
                        pos - neg
                    } else {
                        let max_d = f32::cast_from(max_spike_level);
                        let pos = (v / v_th).floor().clamp(zero_f, max_d);
                        let neg = ((zero_f - v) / v_th).floor().clamp(zero_f, max_d);
                        pos - neg
                    }
                } else if comptime!(max_spike_level == 1) {
                    select((v - v_th) >= zero_f, one_f, zero_f)
                } else {
                    let max_d = f32::cast_from(max_spike_level);
                    (v / v_th).floor().clamp(zero_f, max_d)
                };

                let v_next = if comptime!(hard_reset) {
                    let fired = spike_f.abs().clamp(zero_f, one_f);
                    v * (one_f - fired)
                } else {
                    v - spike_f * v_th
                };

                state_buf[tlv_off + c] = v_next;
                spikes_f32[c] = spike_f;
                val_int = i32::cast_from(spike_f);
            }
        }

        if comptime!(!dense_baseline) {
            let is_active = select(val_int != i32::new(0), 1u32, 0u32);
            s_scan[tid] = is_active;
            sync_cube();

            let p1 = if tid >= 1usize { s_scan[tid - 1usize] } else { 0u32 };
            sync_cube();
            if tid >= 1usize { s_scan[tid] = s_scan[tid] + p1; }
            sync_cube();
            let p2 = if tid >= 2usize { s_scan[tid - 2usize] } else { 0u32 };
            sync_cube();
            if tid >= 2usize { s_scan[tid] = s_scan[tid] + p2; }
            sync_cube();
            let p4 = if tid >= 4usize { s_scan[tid - 4usize] } else { 0u32 };
            sync_cube();
            if tid >= 4usize { s_scan[tid] = s_scan[tid] + p4; }
            sync_cube();
            let p8 = if tid >= 8usize { s_scan[tid - 8usize] } else { 0u32 };
            sync_cube();
            if tid >= 8usize { s_scan[tid] = s_scan[tid] + p8; }
            sync_cube();
            let p16 = if tid >= 16usize { s_scan[tid - 16usize] } else { 0u32 };
            sync_cube();
            if tid >= 16usize { s_scan[tid] = s_scan[tid] + p16; }
            sync_cube();
            let p32 = if tid >= 32usize { s_scan[tid - 32usize] } else { 0u32 };
            sync_cube();
            if tid >= 32usize { s_scan[tid] = s_scan[tid] + p32; }
            sync_cube();
            let p64 = if tid >= 64usize { s_scan[tid - 64usize] } else { 0u32 };
            sync_cube();
            if tid >= 64usize { s_scan[tid] = s_scan[tid] + p64; }
            sync_cube();
            let p128 = if tid >= 128usize { s_scan[tid - 128usize] } else { 0u32 };
            sync_cube();
            if tid >= 128usize { s_scan[tid] = s_scan[tid] + p128; }
            sync_cube();

            let base_k = s_running[0usize];
            if is_active != 0u32 {
                let dst = (base_k + s_scan[tid] - 1u32) as usize;
                active_idx_and_counts[idx_offset as usize + dst] = u32::cast_from(c);
                active_val[dst] = val_int;
            }
            let tile_sum = s_scan[255usize];
            sync_cube();
            if tid == 0usize {
                s_running[0usize] = base_k + tile_sum;
            }
            sync_cube();
        }
    }

    if tid == 0usize {
        let total_k = if comptime!(dense_baseline) {
            d_model
        } else {
            s_running[0usize]
        };
        active_idx_and_counts[count_offset as usize] = total_k;
        if comptime!(accum_total_spikes) {
            active_idx_and_counts[total_offset as usize] += total_k;
        }
    }
}

/// Launches [`rwkv_lif_step_fused_kernel`] into pre-allocated GPU buffers with zero host sync.
#[allow(clippy::too_many_arguments)]
pub fn launch_rwkv_lif_step_fused_into(
    client: &GpuFastClient,
    k_raw: GpuFastHandle,
    v_buf: GpuFastHandle,
    decay_params: GpuFastHandle,
    decay_params_len: usize,
    delta_w: GpuFastHandle,
    delta_w_len: usize,
    state_buf: GpuFastHandle,
    state_buf_len: usize,
    spikes_f32: GpuFastHandle,
    active_idx_and_counts: GpuFastHandle,
    idx_buf_len: usize,
    active_val: GpuFastHandle,
    val_buf_len: usize,
    d_model: usize,
    time_state_offset: usize,
    time_lif_v_offset: usize,
    count_offset: usize,
    total_offset: usize,
    idx_offset: usize,
    lif: &LifConfig,
    has_dynamic_decay: bool,
    dense_baseline: bool,
    accum_total_spikes: bool,
) {
    if d_model == 0 {
        return;
    }
    let cube_dim = CubeDim::new_1d(FAST_CUBE_DIM);
    let cube_count = CubeCount::Static(1, 1, 1);

    rwkv_lif_step_fused_kernel::launch(
        client,
        cube_count,
        cube_dim,
        unsafe { BufferArg::from_raw_parts(k_raw, d_model) },
        unsafe { BufferArg::from_raw_parts(v_buf, d_model) },
        unsafe { BufferArg::from_raw_parts(decay_params, decay_params_len.max(1)) },
        unsafe { BufferArg::from_raw_parts(delta_w, delta_w_len.max(1)) },
        unsafe { BufferArg::from_raw_parts(state_buf, state_buf_len.max(1)) },
        unsafe { BufferArg::from_raw_parts(spikes_f32, d_model) },
        unsafe { BufferArg::from_raw_parts(active_idx_and_counts, idx_buf_len.max(1)) },
        unsafe { BufferArg::from_raw_parts(active_val, val_buf_len.max(1)) },
        d_model as u32,
        time_state_offset as u32,
        time_lif_v_offset as u32,
        count_offset as u32,
        total_offset as u32,
        idx_offset as u32,
        lif.beta,
        lif.v_th,
        has_dynamic_decay,
        lif.hard_reset,
        lif.max_spike_level.max(1),
        lif.bipolar,
        dense_baseline,
        accum_total_spikes,
    );
}

/// CubeCL 0.11.4 Fused ChannelMix LIF Step + On-Chip Prefix-Sum Spike Compaction Kernel
/// (`5` storage buffer bindings, `1 KiB` shared memory).
#[cube(launch)]
#[allow(
    clippy::too_many_arguments,
    clippy::manual_div_ceil,
    clippy::collapsible_if,
    clippy::assign_op_pattern
)]
pub fn channel_mix_lif_step_fused_kernel(
    k_ffn: &[f32],
    state_buf: &mut [f32],
    spikes_f32: &mut [f32],
    active_idx_and_counts: &mut [u32],
    active_val: &mut [i32],
    d_ffn: u32,
    chan_lif_v_offset: u32,
    count_offset: u32,
    total_offset: u32,
    idx_offset: u32,
    beta: f32,
    v_th: f32,
    #[comptime] hard_reset: bool,
    #[comptime] max_spike_level: u32,
    #[comptime] bipolar: bool,
    #[comptime] dense_baseline: bool,
    #[comptime] accum_total_spikes: bool,
) {
    let mut s_scan = Shared::<[u32]>::new_slice(256usize);
    let mut s_running = Shared::<[u32]>::new_slice(1usize);

    let tid = UNIT_POS as usize;
    let n = d_ffn as usize;
    let clv_off = chan_lif_v_offset as usize;
    let num_tiles = (n + 255usize) / 256usize;

    if tid == 0usize {
        s_running[0usize] = 0u32;
    }
    sync_cube();

    let zero_f = f32::new(0.0_f32);
    let one_f = f32::new(1.0_f32);

    for tile in 0..num_tiles {
        let c = tile * 256usize + tid;
        let mut val_int = i32::new(0);

        if c < n {
            let x_c = k_ffn[c];
            if comptime!(dense_baseline) {
                let r = select(x_c > zero_f, x_c, zero_f);
                spikes_f32[c] = r * r;
            } else {
                let v = state_buf[clv_off + c] * beta + x_c;
                let spike_f = if comptime!(bipolar) {
                    if comptime!(max_spike_level == 1) {
                        let pos = select((v - v_th) >= zero_f, one_f, zero_f);
                        let neg = select(((zero_f - v) - v_th) >= zero_f, one_f, zero_f);
                        pos - neg
                    } else {
                        let max_d = f32::cast_from(max_spike_level);
                        let pos = (v / v_th).floor().clamp(zero_f, max_d);
                        let neg = ((zero_f - v) / v_th).floor().clamp(zero_f, max_d);
                        pos - neg
                    }
                } else if comptime!(max_spike_level == 1) {
                    select((v - v_th) >= zero_f, one_f, zero_f)
                } else {
                    let max_d = f32::cast_from(max_spike_level);
                    (v / v_th).floor().clamp(zero_f, max_d)
                };

                let v_next = if comptime!(hard_reset) {
                    let fired = spike_f.abs().clamp(zero_f, one_f);
                    v * (one_f - fired)
                } else {
                    v - spike_f * v_th
                };

                state_buf[clv_off + c] = v_next;
                spikes_f32[c] = spike_f;
                val_int = i32::cast_from(spike_f);
            }
        }

        if comptime!(!dense_baseline) {
            let is_active = select(val_int != i32::new(0), 1u32, 0u32);
            s_scan[tid] = is_active;
            sync_cube();

            let p1 = if tid >= 1usize { s_scan[tid - 1usize] } else { 0u32 };
            sync_cube();
            if tid >= 1usize { s_scan[tid] = s_scan[tid] + p1; }
            sync_cube();
            let p2 = if tid >= 2usize { s_scan[tid - 2usize] } else { 0u32 };
            sync_cube();
            if tid >= 2usize { s_scan[tid] = s_scan[tid] + p2; }
            sync_cube();
            let p4 = if tid >= 4usize { s_scan[tid - 4usize] } else { 0u32 };
            sync_cube();
            if tid >= 4usize { s_scan[tid] = s_scan[tid] + p4; }
            sync_cube();
            let p8 = if tid >= 8usize { s_scan[tid - 8usize] } else { 0u32 };
            sync_cube();
            if tid >= 8usize { s_scan[tid] = s_scan[tid] + p8; }
            sync_cube();
            let p16 = if tid >= 16usize { s_scan[tid - 16usize] } else { 0u32 };
            sync_cube();
            if tid >= 16usize { s_scan[tid] = s_scan[tid] + p16; }
            sync_cube();
            let p32 = if tid >= 32usize { s_scan[tid - 32usize] } else { 0u32 };
            sync_cube();
            if tid >= 32usize { s_scan[tid] = s_scan[tid] + p32; }
            sync_cube();
            let p64 = if tid >= 64usize { s_scan[tid - 64usize] } else { 0u32 };
            sync_cube();
            if tid >= 64usize { s_scan[tid] = s_scan[tid] + p64; }
            sync_cube();
            let p128 = if tid >= 128usize { s_scan[tid - 128usize] } else { 0u32 };
            sync_cube();
            if tid >= 128usize { s_scan[tid] = s_scan[tid] + p128; }
            sync_cube();

            let base_k = s_running[0usize];
            if is_active != 0u32 {
                let dst = (base_k + s_scan[tid] - 1u32) as usize;
                active_idx_and_counts[idx_offset as usize + dst] = u32::cast_from(c);
                active_val[dst] = val_int;
            }
            let tile_sum = s_scan[255usize];
            sync_cube();
            if tid == 0usize {
                s_running[0usize] = base_k + tile_sum;
            }
            sync_cube();
        }
    }

    if tid == 0usize {
        let total_k = if comptime!(dense_baseline) {
            d_ffn
        } else {
            s_running[0usize]
        };
        active_idx_and_counts[count_offset as usize] = total_k;
        if comptime!(accum_total_spikes) {
            active_idx_and_counts[total_offset as usize] += total_k;
        }
    }
}

/// CubeCL 0.11.4 Fused ChannelMix Activation + Spike Compaction Kernel supporting all three
/// activation modes (`CMIX_ACT_LIF = 0`, `CMIX_ACT_RELU_SQ = 1`, `CMIX_ACT_SILU = 2`).
#[cube(launch)]
#[allow(
    clippy::too_many_arguments,
    clippy::manual_div_ceil,
    clippy::collapsible_if,
    clippy::assign_op_pattern
)]
pub fn channel_mix_lif_step_fused_act_kernel(
    k_ffn: &[f32],
    state_buf: &mut [f32],
    spikes_f32: &mut [f32],
    active_idx_and_counts: &mut [u32],
    active_val: &mut [i32],
    d_ffn: u32,
    chan_lif_v_offset: u32,
    count_offset: u32,
    total_offset: u32,
    idx_offset: u32,
    beta: f32,
    v_th: f32,
    #[comptime] hard_reset: bool,
    #[comptime] max_spike_level: u32,
    #[comptime] bipolar: bool,
    #[comptime] act_mode: u32,
    #[comptime] accum_total_spikes: bool,
) {
    let mut s_scan = Shared::<[u32]>::new_slice(256usize);
    let mut s_running = Shared::<[u32]>::new_slice(1usize);

    let tid = UNIT_POS as usize;
    let n = d_ffn as usize;
    let clv_off = chan_lif_v_offset as usize;
    let num_tiles = (n + 255usize) / 256usize;

    if tid == 0usize {
        s_running[0usize] = 0u32;
    }
    sync_cube();

    let zero_f = f32::new(0.0_f32);
    let one_f = f32::new(1.0_f32);

    for tile in 0..num_tiles {
        let c = tile * 256usize + tid;
        let mut val_int = i32::new(0);

        if c < n {
            let x_c = k_ffn[c];
            if comptime!(act_mode == 1u32) {
                let r = select(x_c > zero_f, x_c, zero_f);
                spikes_f32[c] = r * r;
            } else if comptime!(act_mode == 2u32) {
                let sig_c = one_f / (one_f + (zero_f - x_c).exp());
                spikes_f32[c] = x_c * sig_c;
            } else {
                let v = state_buf[clv_off + c] * beta + x_c;
                let spike_f = if comptime!(bipolar) {
                    if comptime!(max_spike_level == 1) {
                        let pos = select((v - v_th) >= zero_f, one_f, zero_f);
                        let neg = select(((zero_f - v) - v_th) >= zero_f, one_f, zero_f);
                        pos - neg
                    } else {
                        let max_d = f32::cast_from(max_spike_level);
                        let pos = (v / v_th).floor().clamp(zero_f, max_d);
                        let neg = ((zero_f - v) / v_th).floor().clamp(zero_f, max_d);
                        pos - neg
                    }
                } else if comptime!(max_spike_level == 1) {
                    select((v - v_th) >= zero_f, one_f, zero_f)
                } else {
                    let max_d = f32::cast_from(max_spike_level);
                    (v / v_th).floor().clamp(zero_f, max_d)
                };

                let v_next = if comptime!(hard_reset) {
                    let fired = spike_f.abs().clamp(zero_f, one_f);
                    v * (one_f - fired)
                } else {
                    v - spike_f * v_th
                };

                state_buf[clv_off + c] = v_next;
                spikes_f32[c] = spike_f;
                val_int = i32::cast_from(spike_f);
            }
        }

        if comptime!(act_mode == 0u32) {
            let is_active = select(val_int != i32::new(0), 1u32, 0u32);
            s_scan[tid] = is_active;
            sync_cube();

            let p1 = if tid >= 1usize { s_scan[tid - 1usize] } else { 0u32 };
            sync_cube();
            if tid >= 1usize { s_scan[tid] = s_scan[tid] + p1; }
            sync_cube();
            let p2 = if tid >= 2usize { s_scan[tid - 2usize] } else { 0u32 };
            sync_cube();
            if tid >= 2usize { s_scan[tid] = s_scan[tid] + p2; }
            sync_cube();
            let p4 = if tid >= 4usize { s_scan[tid - 4usize] } else { 0u32 };
            sync_cube();
            if tid >= 4usize { s_scan[tid] = s_scan[tid] + p4; }
            sync_cube();
            let p8 = if tid >= 8usize { s_scan[tid - 8usize] } else { 0u32 };
            sync_cube();
            if tid >= 8usize { s_scan[tid] = s_scan[tid] + p8; }
            sync_cube();
            let p16 = if tid >= 16usize { s_scan[tid - 16usize] } else { 0u32 };
            sync_cube();
            if tid >= 16usize { s_scan[tid] = s_scan[tid] + p16; }
            sync_cube();
            let p32 = if tid >= 32usize { s_scan[tid - 32usize] } else { 0u32 };
            sync_cube();
            if tid >= 32usize { s_scan[tid] = s_scan[tid] + p32; }
            sync_cube();
            let p64 = if tid >= 64usize { s_scan[tid - 64usize] } else { 0u32 };
            sync_cube();
            if tid >= 64usize { s_scan[tid] = s_scan[tid] + p64; }
            sync_cube();
            let p128 = if tid >= 128usize { s_scan[tid - 128usize] } else { 0u32 };
            sync_cube();
            if tid >= 128usize { s_scan[tid] = s_scan[tid] + p128; }
            sync_cube();

            let base_k = s_running[0usize];
            if is_active != 0u32 {
                let dst = (base_k + s_scan[tid] - 1u32) as usize;
                active_idx_and_counts[idx_offset as usize + dst] = u32::cast_from(c);
                active_val[dst] = val_int;
            }
            let tile_sum = s_scan[255usize];
            sync_cube();
            if tid == 0usize {
                s_running[0usize] = base_k + tile_sum;
            }
            sync_cube();
        }
    }

    if tid == 0usize {
        let total_k = if comptime!(act_mode != 0u32) {
            d_ffn
        } else {
            s_running[0usize]
        };
        active_idx_and_counts[count_offset as usize] = total_k;
        if comptime!(accum_total_spikes) {
            active_idx_and_counts[total_offset as usize] += total_k;
        }
    }
}

/// Launches [`channel_mix_lif_step_fused_act_kernel`] into pre-allocated GPU buffers with zero host sync.
#[allow(clippy::too_many_arguments)]
pub fn launch_channel_mix_lif_step_fused_act_into(
    client: &GpuFastClient,
    k_ffn: GpuFastHandle,
    state_buf: GpuFastHandle,
    state_buf_len: usize,
    spikes_f32: GpuFastHandle,
    active_idx_and_counts: GpuFastHandle,
    idx_buf_len: usize,
    active_val: GpuFastHandle,
    val_buf_len: usize,
    d_ffn: usize,
    chan_lif_v_offset: usize,
    count_offset: usize,
    total_offset: usize,
    idx_offset: usize,
    lif: &LifConfig,
    act_mode: u32,
    accum_total_spikes: bool,
) {
    if d_ffn == 0 {
        return;
    }
    let cube_dim = CubeDim::new_1d(FAST_CUBE_DIM);
    let cube_count = CubeCount::Static(1, 1, 1);

    channel_mix_lif_step_fused_act_kernel::launch(
        client,
        cube_count,
        cube_dim,
        unsafe { BufferArg::from_raw_parts(k_ffn, d_ffn) },
        unsafe { BufferArg::from_raw_parts(state_buf, state_buf_len.max(1)) },
        unsafe { BufferArg::from_raw_parts(spikes_f32, d_ffn) },
        unsafe { BufferArg::from_raw_parts(active_idx_and_counts, idx_buf_len.max(1)) },
        unsafe { BufferArg::from_raw_parts(active_val, val_buf_len.max(1)) },
        d_ffn as u32,
        chan_lif_v_offset as u32,
        count_offset as u32,
        total_offset as u32,
        idx_offset as u32,
        lif.beta,
        lif.v_th,
        lif.hard_reset,
        lif.max_spike_level.max(1),
        lif.bipolar,
        act_mode,
        accum_total_spikes,
    );
}

/// Launches [`channel_mix_lif_step_fused_kernel`] into pre-allocated GPU buffers with zero host sync.
#[allow(clippy::too_many_arguments)]
pub fn launch_channel_mix_lif_step_fused_into(
    client: &GpuFastClient,
    k_ffn: GpuFastHandle,
    state_buf: GpuFastHandle,
    state_buf_len: usize,
    spikes_f32: GpuFastHandle,
    active_idx_and_counts: GpuFastHandle,
    idx_buf_len: usize,
    active_val: GpuFastHandle,
    val_buf_len: usize,
    d_ffn: usize,
    chan_lif_v_offset: usize,
    count_offset: usize,
    total_offset: usize,
    idx_offset: usize,
    lif: &LifConfig,
    dense_baseline: bool,
    accum_total_spikes: bool,
) {
    if d_ffn == 0 {
        return;
    }
    let cube_dim = CubeDim::new_1d(FAST_CUBE_DIM);
    let cube_count = CubeCount::Static(1, 1, 1);

    channel_mix_lif_step_fused_kernel::launch(
        client,
        cube_count,
        cube_dim,
        unsafe { BufferArg::from_raw_parts(k_ffn, d_ffn) },
        unsafe { BufferArg::from_raw_parts(state_buf, state_buf_len.max(1)) },
        unsafe { BufferArg::from_raw_parts(spikes_f32, d_ffn) },
        unsafe { BufferArg::from_raw_parts(active_idx_and_counts, idx_buf_len.max(1)) },
        unsafe { BufferArg::from_raw_parts(active_val, val_buf_len.max(1)) },
        d_ffn as u32,
        chan_lif_v_offset as u32,
        count_offset as u32,
        total_offset as u32,
        idx_offset as u32,
        lif.beta,
        lif.v_th,
        lif.hard_reset,
        lif.max_spike_level.max(1),
        lif.bipolar,
        dense_baseline,
        accum_total_spikes,
    );
}

// ============================================================================
// 5. Kernel 4: On-the-Fly INT8 & FP32 LM Head / Dense GEMV Kernels
// ============================================================================

/// Zero-allocation CPU equivalent of Kernel 4 (`lm_head_int8_gemv_kernel`) operating on the
/// exact warp-coalesced `u32` (4x `i8`) weights from [`pack_int8_rows_warp_coalesced_u32`].
///
/// Quantizes `x_norm` symmetrically to `i8` (`[-127, 127]`) + FP32 `x_scale = x_max / 127.0`,
/// computes exact `i32` inner products, and scales by `row_scales[v] * x_scale` (+ optional bias).
#[allow(clippy::too_many_arguments)]
pub fn lm_head_int8_gemv_into_cpu(
    x_norm: &[f32],
    weights_packed_col_u32: &[u32],
    row_scales: &[f32],
    bias: Option<&[f32]>,
    vocab_size: usize,
    d_model: usize,
    d_words4: usize,
    out: &mut [f32],
    x_q_scratch: &mut [i32],
) {
    assert_eq!(x_norm.len(), d_model);
    assert_eq!(d_words4, d_model.div_ceil(4));
    assert_eq!(weights_packed_col_u32.len(), d_words4 * vocab_size);
    assert_eq!(row_scales.len(), vocab_size);
    assert!(out.len() >= vocab_size);
    let padded_d = d_words4 * 4;
    assert!(x_q_scratch.len() >= padded_d);
    if let Some(b) = bias {
        assert_eq!(b.len(), vocab_size);
    }

    if vocab_size == 0 {
        return;
    }
    if d_model == 0 {
        match bias {
            Some(b) => out[..vocab_size].copy_from_slice(b),
            None => out[..vocab_size].fill(0.0_f32),
        }
        return;
    }

    let x_max = x_norm.iter().fold(0.0_f32, |m, &v| m.max(v.abs()));
    if x_max == 0.0_f32 {
        match bias {
            Some(b) => out[..vocab_size].copy_from_slice(b),
            None => out[..vocab_size].fill(0.0_f32),
        }
        return;
    }

    let x_scale = x_max / INT8_ACT_QMAX;
    let inv_x = INT8_ACT_QMAX / x_max;
    let x_q = &mut x_q_scratch[..padded_d];
    for (dst, &v) in x_q[..d_model].iter_mut().zip(x_norm.iter()) {
        *dst = (v * inv_x)
            .round_ties_even()
            .clamp(-127.0_f32, 127.0_f32) as i32;
    }
    x_q[d_model..padded_d].fill(0);

    for v in 0..vocab_size {
        let mut acc: i32 = 0;
        for w4 in 0..d_words4 {
            let packed_w = weights_packed_col_u32[w4 * vocab_size + v];
            let base = w4 * 4;
            let w0 = (((packed_w & 0xFF) ^ 0x80) as i32) - 128;
            let w1 = ((((packed_w >> 8) & 0xFF) ^ 0x80) as i32) - 128;
            let w2 = ((((packed_w >> 16) & 0xFF) ^ 0x80) as i32) - 128;
            let w3 = ((((packed_w >> 24) & 0xFF) ^ 0x80) as i32) - 128;
            acc += x_q[base] * w0
                + x_q[base + 1] * w1
                + x_q[base + 2] * w2
                + x_q[base + 3] * w3;
        }
        let mut val = (acc as f32) * (row_scales[v] * x_scale);
        if let Some(b) = bias {
            val += b[v];
        }
        out[v] = val;
    }
}

/// CPU equivalent of Kernel 4 (`lm_head_int8_gemv_kernel`).
pub fn lm_head_int8_gemv_cpu(
    x_norm: &[f32],
    weights_packed_col_u32: &[u32],
    row_scales: &[f32],
    bias: Option<&[f32]>,
    vocab_size: usize,
    d_model: usize,
    d_words4: usize,
) -> Vec<f32> {
    let mut out = vec![0.0_f32; vocab_size];
    let mut scratch = vec![0i32; d_words4 * 4];
    lm_head_int8_gemv_into_cpu(
        x_norm,
        weights_packed_col_u32,
        row_scales,
        bias,
        vocab_size,
        d_model,
        d_words4,
        &mut out,
        &mut scratch,
    );
    out
}

/// Zero-allocation CPU equivalent of [`lm_head_fp32_gemv_kernel`] (supporting both tied
/// `[d_out, d_in]` row-major `col_major_by_in == false` and untied `CpuLinear` `[d_in, d_out]`
/// `col_major_by_in == true`, plus optional `bias` and optional `apply_tanh` for LoRA `decay_w1`).
#[allow(clippy::too_many_arguments)]
pub fn lm_head_fp32_gemv_into_cpu(
    x: &[f32],
    weights: &[f32],
    bias: Option<&[f32]>,
    d_in: usize,
    d_out: usize,
    col_major_by_in: bool,
    apply_tanh: bool,
    out: &mut [f32],
) {
    assert_eq!(x.len(), d_in);
    assert_eq!(weights.len(), d_in * d_out);
    assert!(out.len() >= d_out);
    if let Some(b) = bias {
        assert_eq!(b.len(), d_out);
    }

    for j in 0..d_out {
        let mut acc = bias.map_or(0.0_f32, |b| b[j]);
        if col_major_by_in {
            for (i, &xi) in x.iter().enumerate() {
                if xi != 0.0_f32 {
                    acc += xi * weights[i * d_out + j];
                }
            }
        } else {
            let row = &weights[j * d_in..(j + 1) * d_in];
            for (&xi, &wi) in x.iter().zip(row.iter()) {
                acc += xi * wi;
            }
        }
        out[j] = if apply_tanh { acc.tanh() } else { acc };
    }
}

/// CPU equivalent of [`lm_head_fp32_gemv_kernel`].
pub fn lm_head_fp32_gemv_cpu(
    x: &[f32],
    weights: &[f32],
    bias: Option<&[f32]>,
    d_in: usize,
    d_out: usize,
) -> Vec<f32> {
    let mut out = vec![0.0_f32; d_out];
    lm_head_fp32_gemv_into_cpu(x, weights, bias, d_in, d_out, false, false, &mut out);
    out
}

/// CubeCL 0.11.4 Kernel 4: Shared-Memory On-the-Fly Symmetric INT8 `lm_head` GEMV
/// (`d_words4 * 4 <= MAX_SHARED_FAST_DIM`, `6` storage buffer bindings).
///
/// Quantizes `x_norm[0..d_model]` on-the-fly in shared memory (`x_q in [-127, 127]`,
/// `x_scale = x_max / 127.0`), reads warp-coalesced `u32` (4x `i8`) weights
/// `weights_packed_col[w4 * vocab_size + v]`, computes exact `i32` inner products, and writes
/// `[vocab_size]` FP32 logits (plus optionally recording `spike_meta[total_offset]` into
/// `out[vocab_size]` when `write_spike_meta == true` so a single end-of-step `read_one` retrieves
/// both logits and total active spikes!).
#[cube(launch)]
#[allow(clippy::too_many_arguments, clippy::collapsible_if)]
pub fn lm_head_int8_gemv_kernel(
    x_norm: &[f32],
    weights_packed_col: &[u32],
    row_scales: &[f32],
    bias: &[f32],
    spike_meta: &[u32],
    out: &mut [f32],
    vocab_size: u32,
    d_model: u32,
    d_words4: u32,
    total_spikes_offset: u32,
    spike_meta_count: u32,
    #[comptime] has_bias: bool,
    #[comptime] write_spike_meta: bool,
    #[comptime] shared_capacity: usize,
) {
    let mut s_max = Shared::<[f32]>::new_slice(256usize);
    let mut shared_x_q = Shared::<[i32]>::new_slice(shared_capacity);

    let tid = UNIT_POS as usize;
    let stride = CUBE_DIM as usize;
    let n_in = d_model as usize;
    let words4 = d_words4 as usize;
    let padded_d = words4 * 4usize;

    let mut local_max = f32::new(0.0_f32);
    for idx in range_stepped(tid, n_in, stride) {
        let a = x_norm[idx].abs();
        local_max = select(a > local_max, a, local_max);
    }
    s_max[tid] = local_max;
    sync_cube();
    if tid < 128usize {
        let a = s_max[tid];
        let b = s_max[tid + 128usize];
        s_max[tid] = select(b > a, b, a);
    }
    sync_cube();
    if tid < 64usize {
        let a = s_max[tid];
        let b = s_max[tid + 64usize];
        s_max[tid] = select(b > a, b, a);
    }
    sync_cube();
    if tid < 32usize {
        let a = s_max[tid];
        let b = s_max[tid + 32usize];
        s_max[tid] = select(b > a, b, a);
    }
    sync_cube();
    if tid < 16usize {
        let a = s_max[tid];
        let b = s_max[tid + 16usize];
        s_max[tid] = select(b > a, b, a);
    }
    sync_cube();
    if tid < 8usize {
        let a = s_max[tid];
        let b = s_max[tid + 8usize];
        s_max[tid] = select(b > a, b, a);
    }
    sync_cube();
    if tid < 4usize {
        let a = s_max[tid];
        let b = s_max[tid + 4usize];
        s_max[tid] = select(b > a, b, a);
    }
    sync_cube();
    if tid < 2usize {
        let a = s_max[tid];
        let b = s_max[tid + 2usize];
        s_max[tid] = select(b > a, b, a);
    }
    sync_cube();
    if tid < 1usize {
        let a = s_max[tid];
        let b = s_max[tid + 1usize];
        s_max[tid] = select(b > a, b, a);
    }
    sync_cube();

    let zero_f = f32::new(0.0_f32);
    let qmax = f32::new(127.0_f32);
    let neg_qmax = f32::new(-127.0_f32);
    let x_max = s_max[0usize];
    let has_signal = x_max > zero_f;
    let safe_max = select(has_signal, x_max, f32::new(1.0_f32));
    let inv_x = select(has_signal, qmax / safe_max, zero_f);
    let x_scale = select(has_signal, x_max / qmax, zero_f);

    for idx in range_stepped(tid, padded_d, stride) {
        if idx < n_in {
            let qf = round_ties_even_cube(x_norm[idx] * inv_x).clamp(neg_qmax, qmax);
            shared_x_q[idx] = i32::cast_from(qf);
        } else {
            shared_x_q[idx] = i32::new(0);
        }
    }
    sync_cube();

    let v = ABSOLUTE_POS;
    let n_vocab = vocab_size as usize;
    if comptime!(write_spike_meta) {
        if v == 0usize {
            let m_off = total_spikes_offset as usize;
            let m_cnt = spike_meta_count as usize;
            for m in 0..m_cnt {
                out[n_vocab + m] = f32::cast_from(spike_meta[m_off + m]);
            }
        }
    }
    if v >= n_vocab {
        terminate!();
    }

    let mut acc = i32::new(0);
    if has_signal {
        for w4 in 0..words4 {
            let pw = weights_packed_col[w4 * n_vocab + v];
            let base = w4 * 4usize;
            let w0 = i32::cast_from((pw & 0xFFu32) ^ 0x80u32) - i32::new(128);
            let w1 = i32::cast_from(((pw >> 8u32) & 0xFFu32) ^ 0x80u32) - i32::new(128);
            let w2 = i32::cast_from(((pw >> 16u32) & 0xFFu32) ^ 0x80u32) - i32::new(128);
            let w3 = i32::cast_from(((pw >> 24u32) & 0xFFu32) ^ 0x80u32) - i32::new(128);
            acc += shared_x_q[base] * w0
                + shared_x_q[base + 1usize] * w1
                + shared_x_q[base + 2usize] * w2
                + shared_x_q[base + 3usize] * w3;
        }
    }

    let mut logit = f32::cast_from(acc) * (row_scales[v] * x_scale);
    if comptime!(has_bias) {
        logit += bias[v];
    }
    out[v] = logit;
}

/// Global-memory symmetric INT8 quantization helper for `lm_head_int8` when
/// `d_words4 * 4 > MAX_SHARED_FAST_DIM` (`x_max == 0.0` sets `x_scale = 0.0`).
#[cube(launch)]
pub fn quantize_lm_head_act_int8_global_kernel(
    x_norm: &[f32],
    x_q_out: &mut [i32],
    x_scale_out: &mut [f32],
    d_model: u32,
    padded_d: u32,
) {
    let mut s_max = Shared::<[f32]>::new_slice(256usize);
    let tid = UNIT_POS as usize;
    let stride = CUBE_DIM as usize;
    let n_in = d_model as usize;
    let n_pad = padded_d as usize;

    let mut local_max = f32::new(0.0_f32);
    for idx in range_stepped(tid, n_in, stride) {
        let a = x_norm[idx].abs();
        local_max = select(a > local_max, a, local_max);
    }
    s_max[tid] = local_max;
    sync_cube();
    if tid < 128usize {
        let a = s_max[tid];
        let b = s_max[tid + 128usize];
        s_max[tid] = select(b > a, b, a);
    }
    sync_cube();
    if tid < 64usize {
        let a = s_max[tid];
        let b = s_max[tid + 64usize];
        s_max[tid] = select(b > a, b, a);
    }
    sync_cube();
    if tid < 32usize {
        let a = s_max[tid];
        let b = s_max[tid + 32usize];
        s_max[tid] = select(b > a, b, a);
    }
    sync_cube();
    if tid < 16usize {
        let a = s_max[tid];
        let b = s_max[tid + 16usize];
        s_max[tid] = select(b > a, b, a);
    }
    sync_cube();
    if tid < 8usize {
        let a = s_max[tid];
        let b = s_max[tid + 8usize];
        s_max[tid] = select(b > a, b, a);
    }
    sync_cube();
    if tid < 4usize {
        let a = s_max[tid];
        let b = s_max[tid + 4usize];
        s_max[tid] = select(b > a, b, a);
    }
    sync_cube();
    if tid < 2usize {
        let a = s_max[tid];
        let b = s_max[tid + 2usize];
        s_max[tid] = select(b > a, b, a);
    }
    sync_cube();
    if tid < 1usize {
        let a = s_max[tid];
        let b = s_max[tid + 1usize];
        s_max[tid] = select(b > a, b, a);
    }
    sync_cube();

    let zero_f = f32::new(0.0_f32);
    let qmax = f32::new(127.0_f32);
    let neg_qmax = f32::new(-127.0_f32);
    let x_max = s_max[0usize];
    let has_signal = x_max > zero_f;
    let safe_max = select(has_signal, x_max, f32::new(1.0_f32));
    let inv_x = select(has_signal, qmax / safe_max, zero_f);

    for idx in range_stepped(tid, n_pad, stride) {
        if idx < n_in {
            let qf = round_ties_even_cube(x_norm[idx] * inv_x).clamp(neg_qmax, qmax);
            x_q_out[idx] = i32::cast_from(qf);
        } else {
            x_q_out[idx] = i32::new(0);
        }
    }

    if tid == 0usize {
        x_scale_out[0usize] = select(has_signal, x_max / qmax, zero_f);
    }
}

/// Global-memory fallback kernel for [`lm_head_int8_gemv_kernel`] when
/// `d_words4 * 4 > MAX_SHARED_FAST_DIM`.
#[cube(launch)]
#[allow(clippy::too_many_arguments, clippy::collapsible_if)]
pub fn lm_head_int8_gemv_global_kernel(
    x_q: &[i32],
    x_scale: &[f32],
    weights_packed_col: &[u32],
    row_scales: &[f32],
    bias: &[f32],
    spike_meta: &[u32],
    out: &mut [f32],
    vocab_size: u32,
    d_words4: u32,
    total_spikes_offset: u32,
    spike_meta_count: u32,
    #[comptime] has_bias: bool,
    #[comptime] write_spike_meta: bool,
) {
    let v = ABSOLUTE_POS;
    let n_vocab = vocab_size as usize;
    if comptime!(write_spike_meta) {
        if v == 0usize {
            let m_off = total_spikes_offset as usize;
            let m_cnt = spike_meta_count as usize;
            for m in 0..m_cnt {
                out[n_vocab + m] = f32::cast_from(spike_meta[m_off + m]);
            }
        }
    }
    if v >= n_vocab {
        terminate!();
    }

    let words4 = d_words4 as usize;
    let xs = x_scale[0usize];
    let mut acc = i32::new(0);
    if xs > f32::new(0.0_f32) {
        for w4 in 0..words4 {
            let pw = weights_packed_col[w4 * n_vocab + v];
            let base = w4 * 4usize;
            let w0 = i32::cast_from((pw & 0xFFu32) ^ 0x80u32) - i32::new(128);
            let w1 = i32::cast_from(((pw >> 8u32) & 0xFFu32) ^ 0x80u32) - i32::new(128);
            let w2 = i32::cast_from(((pw >> 16u32) & 0xFFu32) ^ 0x80u32) - i32::new(128);
            let w3 = i32::cast_from(((pw >> 24u32) & 0xFFu32) ^ 0x80u32) - i32::new(128);
            acc += x_q[base] * w0
                + x_q[base + 1usize] * w1
                + x_q[base + 2usize] * w2
                + x_q[base + 3usize] * w3;
        }
    }

    let mut logit = f32::cast_from(acc) * (row_scales[v] * xs);
    if comptime!(has_bias) {
        logit += bias[v];
    }
    out[v] = logit;
}

/// Launches Kernel 4 (`lm_head_int8_gemv_kernel`, or global fallback) into pre-allocated `out`,
/// optionally copying `spike_meta_count` per-layer spike counters inline into `out[vocab_size..]`.
#[allow(clippy::too_many_arguments)]
pub fn launch_lm_head_int8_gemv_with_meta_into(
    client: &GpuFastClient,
    x_norm: GpuFastHandle,
    weights_packed_col: GpuFastHandle,
    row_scales: GpuFastHandle,
    bias: GpuFastHandle,
    bias_len: usize,
    has_bias: bool,
    spike_meta: GpuFastHandle,
    spike_meta_len: usize,
    total_spikes_offset: usize,
    spike_meta_count: usize,
    write_spike_meta: bool,
    out: GpuFastHandle,
    out_len: usize,
    global_xq_scratch: Option<(GpuFastHandle, GpuFastHandle)>,
    vocab_size: usize,
    d_model: usize,
    d_words4: usize,
) {
    assert_eq!(d_words4, d_model.div_ceil(4));
    if vocab_size == 0 {
        return;
    }
    let padded_d = d_words4 * 4;
    let cube_dim = CubeDim::new_1d(FAST_CUBE_DIM);
    let cube_count = cube_count_for_threads(vocab_size, FAST_CUBE_DIM);

    if padded_d <= MAX_SHARED_FAST_DIM {
        let shared_cap = shared_fast_bucket(padded_d);
        lm_head_int8_gemv_kernel::launch(
            client,
            cube_count,
            cube_dim,
            unsafe { BufferArg::from_raw_parts(x_norm, d_model.max(1)) },
            unsafe { BufferArg::from_raw_parts(weights_packed_col, (d_words4 * vocab_size).max(1)) },
            unsafe { BufferArg::from_raw_parts(row_scales, vocab_size) },
            unsafe { BufferArg::from_raw_parts(bias, bias_len.max(1)) },
            unsafe { BufferArg::from_raw_parts(spike_meta, spike_meta_len.max(1)) },
            unsafe { BufferArg::from_raw_parts(out, out_len.max(vocab_size)) },
            vocab_size as u32,
            d_model as u32,
            d_words4 as u32,
            total_spikes_offset as u32,
            spike_meta_count as u32,
            has_bias,
            write_spike_meta,
            shared_cap,
        );
    } else {
        let (xq_h, scale_h) = global_xq_scratch
            .unwrap_or_else(|| (gpu_alloc_i32(client, padded_d), gpu_alloc_f32(client, 1)));
        quantize_lm_head_act_int8_global_kernel::launch(
            client,
            CubeCount::Static(1, 1, 1),
            cube_dim,
            unsafe { BufferArg::from_raw_parts(x_norm, d_model.max(1)) },
            unsafe { BufferArg::from_raw_parts(xq_h.clone(), padded_d.max(1)) },
            unsafe { BufferArg::from_raw_parts(scale_h.clone(), 1) },
            d_model as u32,
            padded_d as u32,
        );
        lm_head_int8_gemv_global_kernel::launch(
            client,
            cube_count,
            cube_dim,
            unsafe { BufferArg::from_raw_parts(xq_h, padded_d.max(1)) },
            unsafe { BufferArg::from_raw_parts(scale_h, 1) },
            unsafe { BufferArg::from_raw_parts(weights_packed_col, (d_words4 * vocab_size).max(1)) },
            unsafe { BufferArg::from_raw_parts(row_scales, vocab_size) },
            unsafe { BufferArg::from_raw_parts(bias, bias_len.max(1)) },
            unsafe { BufferArg::from_raw_parts(spike_meta, spike_meta_len.max(1)) },
            unsafe { BufferArg::from_raw_parts(out, out_len.max(vocab_size)) },
            vocab_size as u32,
            d_words4 as u32,
            total_spikes_offset as u32,
            spike_meta_count as u32,
            has_bias,
            write_spike_meta,
        );
    }
}

/// Launches Kernel 4 (`lm_head_int8_gemv_kernel`, or global fallback) into pre-allocated `out`.
#[allow(clippy::too_many_arguments)]
pub fn launch_lm_head_int8_gemv_into(
    client: &GpuFastClient,
    x_norm: GpuFastHandle,
    weights_packed_col: GpuFastHandle,
    row_scales: GpuFastHandle,
    bias: GpuFastHandle,
    bias_len: usize,
    has_bias: bool,
    spike_meta: GpuFastHandle,
    spike_meta_len: usize,
    total_spikes_offset: usize,
    write_spike_meta: bool,
    out: GpuFastHandle,
    out_len: usize,
    global_xq_scratch: Option<(GpuFastHandle, GpuFastHandle)>,
    vocab_size: usize,
    d_model: usize,
    d_words4: usize,
) {
    launch_lm_head_int8_gemv_with_meta_into(
        client,
        x_norm,
        weights_packed_col,
        row_scales,
        bias,
        bias_len,
        has_bias,
        spike_meta,
        spike_meta_len,
        total_spikes_offset,
        usize::from(write_spike_meta),
        write_spike_meta,
        out,
        out_len,
        global_xq_scratch,
        vocab_size,
        d_model,
        d_words4,
    );
}

/// CubeCL 0.11.4 Shared-Memory FP32 `lm_head` & General Dense GEMV Kernel
/// (`d_in <= MAX_SHARED_FAST_DIM`, `5` storage buffer bindings).
///
/// Supports both:
/// - `col_major_by_in == true`: `[d_in, d_out]` (`weights[i * d_out + j]`, Burn `Linear` / `CpuLinear`
///   layout — 100% warp-coalesced across output threads `j`!).
/// - `col_major_by_in == false`: `[d_out, d_in]` (`weights[j * d_in + i]`, tied `embed_weight`
///   layout — zero duplicate VRAM copy of the embedding table!).
/// Also supports optional `has_bias`, optional `apply_tanh` (fusing `tanh(xw @ decay_w1)` for
/// dynamic decay LoRA!), and optional `write_spike_meta` (`out[d_out] = total_spikes`).
#[cube(launch)]
#[allow(clippy::too_many_arguments, clippy::collapsible_if)]
pub fn lm_head_fp32_gemv_kernel(
    x: &[f32],
    weights: &[f32],
    bias: &[f32],
    spike_meta: &[u32],
    out: &mut [f32],
    d_in: u32,
    d_out: u32,
    total_spikes_offset: u32,
    spike_meta_count: u32,
    #[comptime] col_major_by_in: bool,
    #[comptime] has_bias: bool,
    #[comptime] apply_tanh: bool,
    #[comptime] write_spike_meta: bool,
    #[comptime] shared_capacity: usize,
) {
    let mut shared_x = Shared::<[f32]>::new_slice(shared_capacity);

    let tid = UNIT_POS as usize;
    let stride = CUBE_DIM as usize;
    let n_in = d_in as usize;

    for idx in range_stepped(tid, n_in, stride) {
        shared_x[idx] = x[idx];
    }
    sync_cube();

    let j = ABSOLUTE_POS;
    let n_out = d_out as usize;
    if comptime!(write_spike_meta) {
        if j == 0usize {
            let m_off = total_spikes_offset as usize;
            let m_cnt = spike_meta_count as usize;
            for m in 0..m_cnt {
                out[n_out + m] = f32::cast_from(spike_meta[m_off + m]);
            }
        }
    }
    if j >= n_out {
        terminate!();
    }

    let mut acc = if comptime!(has_bias) {
        bias[j]
    } else {
        f32::new(0.0_f32)
    };

    if comptime!(col_major_by_in) {
        for i in 0..n_in {
            acc += shared_x[i] * weights[i * n_out + j];
        }
    } else {
        let row_base = j * n_in;
        for i in 0..n_in {
            acc += shared_x[i] * weights[row_base + i];
        }
    }

    if comptime!(apply_tanh) {
        out[j] = acc.tanh();
    } else {
        out[j] = acc;
    }
}

/// Global-memory fallback kernel for [`lm_head_fp32_gemv_kernel`] (`d_in > MAX_SHARED_FAST_DIM`).
#[cube(launch)]
#[allow(clippy::too_many_arguments, clippy::collapsible_if)]
pub fn lm_head_fp32_gemv_global_kernel(
    x: &[f32],
    weights: &[f32],
    bias: &[f32],
    spike_meta: &[u32],
    out: &mut [f32],
    d_in: u32,
    d_out: u32,
    total_spikes_offset: u32,
    spike_meta_count: u32,
    #[comptime] col_major_by_in: bool,
    #[comptime] has_bias: bool,
    #[comptime] apply_tanh: bool,
    #[comptime] write_spike_meta: bool,
) {
    let j = ABSOLUTE_POS;
    let n_out = d_out as usize;
    if comptime!(write_spike_meta) {
        if j == 0usize {
            let m_off = total_spikes_offset as usize;
            let m_cnt = spike_meta_count as usize;
            for m in 0..m_cnt {
                out[n_out + m] = f32::cast_from(spike_meta[m_off + m]);
            }
        }
    }
    if j >= n_out {
        terminate!();
    }

    let n_in = d_in as usize;
    let mut acc = if comptime!(has_bias) {
        bias[j]
    } else {
        f32::new(0.0_f32)
    };

    if comptime!(col_major_by_in) {
        for i in 0..n_in {
            acc += x[i] * weights[i * n_out + j];
        }
    } else {
        let row_base = j * n_in;
        for i in 0..n_in {
            acc += x[i] * weights[row_base + i];
        }
    }

    if comptime!(apply_tanh) {
        out[j] = acc.tanh();
    } else {
        out[j] = acc;
    }
}

/// Launches [`lm_head_fp32_gemv_kernel`] (or its global fallback when `d_in > MAX_SHARED_FAST_DIM`)
/// into pre-allocated `out`, optionally copying `spike_meta_count` per-layer spike counters inline.
#[allow(clippy::too_many_arguments)]
pub fn launch_lm_head_fp32_gemv_with_meta_into(
    client: &GpuFastClient,
    x: GpuFastHandle,
    weights: GpuFastHandle,
    bias: GpuFastHandle,
    bias_len: usize,
    has_bias: bool,
    spike_meta: GpuFastHandle,
    spike_meta_len: usize,
    total_spikes_offset: usize,
    spike_meta_count: usize,
    write_spike_meta: bool,
    out: GpuFastHandle,
    out_len: usize,
    d_in: usize,
    d_out: usize,
    col_major_by_in: bool,
    apply_tanh: bool,
) {
    if d_out == 0 {
        return;
    }
    let cube_dim = CubeDim::new_1d(FAST_CUBE_DIM);
    let cube_count = cube_count_for_threads(d_out, FAST_CUBE_DIM);

    if d_in <= MAX_SHARED_FAST_DIM {
        let shared_cap = shared_fast_bucket(d_in);
        lm_head_fp32_gemv_kernel::launch(
            client,
            cube_count,
            cube_dim,
            unsafe { BufferArg::from_raw_parts(x, d_in.max(1)) },
            unsafe { BufferArg::from_raw_parts(weights, (d_in * d_out).max(1)) },
            unsafe { BufferArg::from_raw_parts(bias, bias_len.max(1)) },
            unsafe { BufferArg::from_raw_parts(spike_meta, spike_meta_len.max(1)) },
            unsafe { BufferArg::from_raw_parts(out, out_len.max(d_out)) },
            d_in as u32,
            d_out as u32,
            total_spikes_offset as u32,
            spike_meta_count as u32,
            col_major_by_in,
            has_bias,
            apply_tanh,
            write_spike_meta,
            shared_cap,
        );
    } else {
        lm_head_fp32_gemv_global_kernel::launch(
            client,
            cube_count,
            cube_dim,
            unsafe { BufferArg::from_raw_parts(x, d_in.max(1)) },
            unsafe { BufferArg::from_raw_parts(weights, (d_in * d_out).max(1)) },
            unsafe { BufferArg::from_raw_parts(bias, bias_len.max(1)) },
            unsafe { BufferArg::from_raw_parts(spike_meta, spike_meta_len.max(1)) },
            unsafe { BufferArg::from_raw_parts(out, out_len.max(d_out)) },
            d_in as u32,
            d_out as u32,
            total_spikes_offset as u32,
            spike_meta_count as u32,
            col_major_by_in,
            has_bias,
            apply_tanh,
            write_spike_meta,
        );
    }
}

/// Launches [`lm_head_fp32_gemv_kernel`] (or its global fallback when `d_in > MAX_SHARED_FAST_DIM`)
/// into pre-allocated `out`.
#[allow(clippy::too_many_arguments)]
pub fn launch_lm_head_fp32_gemv_into(
    client: &GpuFastClient,
    x: GpuFastHandle,
    weights: GpuFastHandle,
    bias: GpuFastHandle,
    bias_len: usize,
    has_bias: bool,
    spike_meta: GpuFastHandle,
    spike_meta_len: usize,
    total_spikes_offset: usize,
    write_spike_meta: bool,
    out: GpuFastHandle,
    out_len: usize,
    d_in: usize,
    d_out: usize,
    col_major_by_in: bool,
    apply_tanh: bool,
) {
    launch_lm_head_fp32_gemv_with_meta_into(
        client,
        x,
        weights,
        bias,
        bias_len,
        has_bias,
        spike_meta,
        spike_meta_len,
        total_spikes_offset,
        usize::from(write_spike_meta),
        write_spike_meta,
        out,
        out_len,
        d_in,
        d_out,
        col_major_by_in,
        apply_tanh,
    );
}

// ============================================================================
// 6. Supporting On-Device Pipeline Kernels (Zero Intermediate Host Syncs!)
// ============================================================================

/// Fetches `embed_weight[token_id * d_model .. (token_id + 1) * d_model]` into `x_out` on GPU
/// and resets `spike_meta[total_spikes_offset] = 0` at the start of a token step.
#[cube(launch)]
pub fn embed_lookup_and_reset_spikes_kernel(
    embed_weight: &[f32],
    x_out: &mut [f32],
    spike_meta: &mut [u32],
    token_id: u32,
    d_model: u32,
    total_spikes_offset: u32,
) {
    let c = ABSOLUTE_POS;
    if c == 0usize {
        spike_meta[total_spikes_offset as usize] = 0u32;
    }
    let n = d_model as usize;
    if c >= n {
        terminate!();
    }
    let base = (token_id as usize) * n;
    x_out[c] = embed_weight[base + c];
}

/// Launches [`embed_lookup_and_reset_spikes_kernel`] on GPU.
#[allow(clippy::too_many_arguments)]
pub fn launch_embed_lookup_and_reset_spikes(
    client: &GpuFastClient,
    embed_weight: GpuFastHandle,
    vocab_size: usize,
    x_out: GpuFastHandle,
    spike_meta: GpuFastHandle,
    spike_meta_len: usize,
    token_id: usize,
    d_model: usize,
    total_spikes_offset: usize,
) {
    assert!(token_id < vocab_size);
    let cube_dim = CubeDim::new_1d(FAST_CUBE_DIM);
    let cube_count = cube_count_for_threads(d_model.max(1), FAST_CUBE_DIM);
    embed_lookup_and_reset_spikes_kernel::launch(
        client,
        cube_count,
        cube_dim,
        unsafe { BufferArg::from_raw_parts(embed_weight, (vocab_size * d_model).max(1)) },
        unsafe { BufferArg::from_raw_parts(x_out, d_model.max(1)) },
        unsafe { BufferArg::from_raw_parts(spike_meta, spike_meta_len.max(1)) },
        token_id as u32,
        d_model as u32,
        total_spikes_offset as u32,
    );
}

/// Fused FP32 `ln1` LayerNorm + RWKV TimeMix Token-Shift (`xr`, `xk`, `xv`) +
/// in-place `time_prev_x` update for static-decay blocks (`6` storage buffer bindings, `1 KiB`
/// shared memory).
///
/// `tm_params_1d` packs `[ln1_gamma (d), ln1_beta (d), mix_r (d), mix_k (d), mix_v (d)]`.
#[cube(launch)]
#[allow(clippy::too_many_arguments, clippy::assign_op_pattern)]
pub fn ln_and_time_mix_shift_static_kernel(
    x: &[f32],
    tm_params_1d: &[f32],
    state_buf: &mut [f32],
    xr: &mut [f32],
    xk: &mut [f32],
    xv: &mut [f32],
    d_model: u32,
    time_prev_x_offset: u32,
    eps: f32,
) {
    let mut shared = Shared::<[f32]>::new_slice(256usize);

    let tid = UNIT_POS as usize;
    let stride = CUBE_DIM as usize;
    let n = d_model as usize;
    let tpx_off = time_prev_x_offset as usize;
    let inv_n = f32::new(1.0_f32) / f32::cast_from(d_model);

    let mut local_sum = f32::new(0.0_f32);
    for c in range_stepped(tid, n, stride) {
        local_sum += x[c];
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
        shared[tid] = shared[tid] + shared[tid + 1usize];
    }
    sync_cube();

    let mean = shared[0usize] * inv_n;

    let mut local_sq = f32::new(0.0_f32);
    for c in range_stepped(tid, n, stride) {
        let diff = x[c] - mean;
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
        shared[tid] = shared[tid] + shared[tid + 1usize];
    }
    sync_cube();

    let var = shared[0usize] * inv_n;
    let one_f = f32::new(1.0_f32);
    let inv_std = one_f / (var + eps).sqrt();

    for c in range_stepped(tid, n, stride) {
        let gamma = tm_params_1d[c];
        let beta = tm_params_1d[n + c];
        let mr = tm_params_1d[2usize * n + c];
        let mk = tm_params_1d[3usize * n + c];
        let mv = tm_params_1d[4usize * n + c];

        let h1 = (x[c] - mean) * inv_std * gamma + beta;
        let prev = state_buf[tpx_off + c];

        xr[c] = h1 * mr + prev * (one_f - mr);
        xk[c] = h1 * mk + prev * (one_f - mk);
        xv[c] = h1 * mv + prev * (one_f - mv);
        state_buf[tpx_off + c] = h1;
    }
}

/// Fused FP32 `ln1` LayerNorm + RWKV TimeMix Token-Shift (`xr`, `xk`, `xv`, `xw`) +
/// in-place `time_prev_x` update for dynamic-decay blocks (`7` storage buffer bindings, `1 KiB`
/// shared memory).
///
/// `tm_params_1d` packs `[ln1_gamma (d), ln1_beta (d), mix_r (d), mix_k (d), mix_v (d), mix_w (d)]`.
#[cube(launch)]
#[allow(clippy::too_many_arguments, clippy::assign_op_pattern)]
pub fn ln_and_time_mix_shift_dynamic_kernel(
    x: &[f32],
    tm_params_1d: &[f32],
    state_buf: &mut [f32],
    xr: &mut [f32],
    xk: &mut [f32],
    xv: &mut [f32],
    xw: &mut [f32],
    d_model: u32,
    time_prev_x_offset: u32,
    eps: f32,
) {
    let mut shared = Shared::<[f32]>::new_slice(256usize);

    let tid = UNIT_POS as usize;
    let stride = CUBE_DIM as usize;
    let n = d_model as usize;
    let tpx_off = time_prev_x_offset as usize;
    let inv_n = f32::new(1.0_f32) / f32::cast_from(d_model);

    let mut local_sum = f32::new(0.0_f32);
    for c in range_stepped(tid, n, stride) {
        local_sum += x[c];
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
        shared[tid] = shared[tid] + shared[tid + 1usize];
    }
    sync_cube();

    let mean = shared[0usize] * inv_n;

    let mut local_sq = f32::new(0.0_f32);
    for c in range_stepped(tid, n, stride) {
        let diff = x[c] - mean;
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
        shared[tid] = shared[tid] + shared[tid + 1usize];
    }
    sync_cube();

    let var = shared[0usize] * inv_n;
    let one_f = f32::new(1.0_f32);
    let inv_std = one_f / (var + eps).sqrt();

    for c in range_stepped(tid, n, stride) {
        let gamma = tm_params_1d[c];
        let beta = tm_params_1d[n + c];
        let mr = tm_params_1d[2usize * n + c];
        let mk = tm_params_1d[3usize * n + c];
        let mv = tm_params_1d[4usize * n + c];
        let mw = tm_params_1d[5usize * n + c];

        let h1 = (x[c] - mean) * inv_std * gamma + beta;
        let prev = state_buf[tpx_off + c];

        xr[c] = h1 * mr + prev * (one_f - mr);
        xk[c] = h1 * mk + prev * (one_f - mk);
        xv[c] = h1 * mv + prev * (one_f - mv);
        xw[c] = h1 * mw + prev * (one_f - mw);
        state_buf[tpx_off + c] = h1;
    }
}

/// Launches `ln_and_time_mix_shift_{static,dynamic}_kernel` on GPU.
#[allow(clippy::too_many_arguments)]
pub fn launch_ln_and_time_mix_shift_into(
    client: &GpuFastClient,
    x: GpuFastHandle,
    tm_params_1d: GpuFastHandle,
    tm_params_len: usize,
    state_buf: GpuFastHandle,
    state_buf_len: usize,
    xr: GpuFastHandle,
    xk: GpuFastHandle,
    xv: GpuFastHandle,
    xw: GpuFastHandle,
    xw_len: usize,
    d_model: usize,
    time_prev_x_offset: usize,
    eps: f32,
    has_dynamic_decay: bool,
) {
    if d_model == 0 {
        return;
    }
    let cube_dim = CubeDim::new_1d(FAST_CUBE_DIM);
    if has_dynamic_decay {
        ln_and_time_mix_shift_dynamic_kernel::launch(
            client,
            CubeCount::Static(1, 1, 1),
            cube_dim,
            unsafe { BufferArg::from_raw_parts(x, d_model) },
            unsafe { BufferArg::from_raw_parts(tm_params_1d, tm_params_len.max(1)) },
            unsafe { BufferArg::from_raw_parts(state_buf, state_buf_len.max(1)) },
            unsafe { BufferArg::from_raw_parts(xr, d_model) },
            unsafe { BufferArg::from_raw_parts(xk, d_model) },
            unsafe { BufferArg::from_raw_parts(xv, d_model) },
            unsafe { BufferArg::from_raw_parts(xw, xw_len.max(1)) },
            d_model as u32,
            time_prev_x_offset as u32,
            eps,
        );
    } else {
        ln_and_time_mix_shift_static_kernel::launch(
            client,
            CubeCount::Static(1, 1, 1),
            cube_dim,
            unsafe { BufferArg::from_raw_parts(x, d_model) },
            unsafe { BufferArg::from_raw_parts(tm_params_1d, tm_params_len.max(1)) },
            unsafe { BufferArg::from_raw_parts(state_buf, state_buf_len.max(1)) },
            unsafe { BufferArg::from_raw_parts(xr, d_model) },
            unsafe { BufferArg::from_raw_parts(xk, d_model) },
            unsafe { BufferArg::from_raw_parts(xv, d_model) },
            d_model as u32,
            time_prev_x_offset as u32,
            eps,
        );
    }
}

/// Fused FP32 `ln2` LayerNorm + ChannelMix Token-Shift (`ch_xk`, `ch_xr`) + in-place
/// `channel_prev_x` update (`5` storage buffer bindings, `1 KiB` shared memory).
///
/// `cm_params_1d` packs `[ln2_gamma (d), ln2_beta (d), ch_mix_k (d), ch_mix_r (d)]`.
#[cube(launch)]
#[allow(clippy::too_many_arguments, clippy::assign_op_pattern)]
pub fn ln_and_chan_mix_shift_kernel(
    x: &[f32],
    cm_params_1d: &[f32],
    state_buf: &mut [f32],
    ch_xk: &mut [f32],
    ch_xr: &mut [f32],
    d_model: u32,
    chan_prev_x_offset: u32,
    eps: f32,
) {
    let mut shared = Shared::<[f32]>::new_slice(256usize);

    let tid = UNIT_POS as usize;
    let stride = CUBE_DIM as usize;
    let n = d_model as usize;
    let cpx_off = chan_prev_x_offset as usize;
    let inv_n = f32::new(1.0_f32) / f32::cast_from(d_model);

    let mut local_sum = f32::new(0.0_f32);
    for c in range_stepped(tid, n, stride) {
        local_sum += x[c];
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
        shared[tid] = shared[tid] + shared[tid + 1usize];
    }
    sync_cube();

    let mean = shared[0usize] * inv_n;

    let mut local_sq = f32::new(0.0_f32);
    for c in range_stepped(tid, n, stride) {
        let diff = x[c] - mean;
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
        shared[tid] = shared[tid] + shared[tid + 1usize];
    }
    sync_cube();

    let var = shared[0usize] * inv_n;
    let one_f = f32::new(1.0_f32);
    let inv_std = one_f / (var + eps).sqrt();

    for c in range_stepped(tid, n, stride) {
        let gamma = cm_params_1d[c];
        let beta = cm_params_1d[n + c];
        let mk = cm_params_1d[2usize * n + c];
        let mr = cm_params_1d[3usize * n + c];

        let h2 = (x[c] - mean) * inv_std * gamma + beta;
        let prev = state_buf[cpx_off + c];

        ch_xk[c] = h2 * mk + prev * (one_f - mk);
        ch_xr[c] = h2 * mr + prev * (one_f - mr);
        state_buf[cpx_off + c] = h2;
    }
}

/// Launches [`ln_and_chan_mix_shift_kernel`] on GPU.
#[allow(clippy::too_many_arguments)]
pub fn launch_ln_and_chan_mix_shift_into(
    client: &GpuFastClient,
    x: GpuFastHandle,
    cm_params_1d: GpuFastHandle,
    state_buf: GpuFastHandle,
    state_buf_len: usize,
    ch_xk: GpuFastHandle,
    ch_xr: GpuFastHandle,
    d_model: usize,
    chan_prev_x_offset: usize,
    eps: f32,
) {
    if d_model == 0 {
        return;
    }
    let cube_dim = CubeDim::new_1d(FAST_CUBE_DIM);
    ln_and_chan_mix_shift_kernel::launch(
        client,
        CubeCount::Static(1, 1, 1),
        cube_dim,
        unsafe { BufferArg::from_raw_parts(x, d_model) },
        unsafe { BufferArg::from_raw_parts(cm_params_1d, (4 * d_model).max(1)) },
        unsafe { BufferArg::from_raw_parts(state_buf, state_buf_len.max(1)) },
        unsafe { BufferArg::from_raw_parts(ch_xk, d_model) },
        unsafe { BufferArg::from_raw_parts(ch_xr, d_model) },
        d_model as u32,
        chan_prev_x_offset as u32,
        eps,
    );
}

/// Standalone 1D FP32 LayerNorm kernel (`ln_params_1d` packs `[gamma (d), beta (d)]`), used for
/// `ln_out`.
#[cube(launch)]
#[allow(clippy::assign_op_pattern)]
pub fn layer_norm_1d_kernel(
    x: &[f32],
    ln_params_1d: &[f32],
    out: &mut [f32],
    d_model: u32,
    eps: f32,
) {
    let mut shared = Shared::<[f32]>::new_slice(256usize);

    let tid = UNIT_POS as usize;
    let stride = CUBE_DIM as usize;
    let n = d_model as usize;
    let inv_n = f32::new(1.0_f32) / f32::cast_from(d_model);

    let mut local_sum = f32::new(0.0_f32);
    for c in range_stepped(tid, n, stride) {
        local_sum += x[c];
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
        shared[tid] = shared[tid] + shared[tid + 1usize];
    }
    sync_cube();

    let mean = shared[0usize] * inv_n;

    let mut local_sq = f32::new(0.0_f32);
    for c in range_stepped(tid, n, stride) {
        let diff = x[c] - mean;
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
        shared[tid] = shared[tid] + shared[tid + 1usize];
    }
    sync_cube();

    let var = shared[0usize] * inv_n;
    let inv_std = f32::new(1.0_f32) / (var + eps).sqrt();

    for c in range_stepped(tid, n, stride) {
        out[c] = (x[c] - mean) * inv_std * ln_params_1d[c] + ln_params_1d[n + c];
    }
}

/// Launches [`layer_norm_1d_kernel`] on GPU.
pub fn launch_layer_norm_1d_into(
    client: &GpuFastClient,
    x: GpuFastHandle,
    ln_params_1d: GpuFastHandle,
    out: GpuFastHandle,
    d_model: usize,
    eps: f32,
) {
    if d_model == 0 {
        return;
    }
    let cube_dim = CubeDim::new_1d(FAST_CUBE_DIM);
    layer_norm_1d_kernel::launch(
        client,
        CubeCount::Static(1, 1, 1),
        cube_dim,
        unsafe { BufferArg::from_raw_parts(x, d_model) },
        unsafe { BufferArg::from_raw_parts(ln_params_1d, (2 * d_model).max(1)) },
        unsafe { BufferArg::from_raw_parts(out, d_model) },
        d_model as u32,
        eps,
    );
}

/// Fused Receptance Sigmoid Gate + In-Place Residual Addition:
/// `x[c] += sigmoid(r_raw[c]) * proj_out[c]`.
#[cube(launch)]
pub fn sigmoid_gate_residual_add_kernel(
    r_raw: &[f32],
    proj_out: &[f32],
    x: &mut [f32],
    d_model: u32,
) {
    let c = ABSOLUTE_POS;
    if c >= d_model as usize {
        terminate!();
    }
    let one_f = f32::new(1.0_f32);
    let zero_f = f32::new(0.0_f32);
    let sig_r = one_f / (one_f + (zero_f - r_raw[c]).exp());
    x[c] += sig_r * proj_out[c];
}

/// Launches [`sigmoid_gate_residual_add_kernel`] on GPU.
pub fn launch_sigmoid_gate_residual_add_into(
    client: &GpuFastClient,
    r_raw: GpuFastHandle,
    proj_out: GpuFastHandle,
    x: GpuFastHandle,
    d_model: usize,
) {
    if d_model == 0 {
        return;
    }
    let cube_dim = CubeDim::new_1d(FAST_CUBE_DIM);
    let cube_count = cube_count_for_threads(d_model, FAST_CUBE_DIM);
    sigmoid_gate_residual_add_kernel::launch(
        client,
        cube_count,
        cube_dim,
        unsafe { BufferArg::from_raw_parts(r_raw, d_model) },
        unsafe { BufferArg::from_raw_parts(proj_out, d_model) },
        unsafe { BufferArg::from_raw_parts(x, d_model) },
        d_model as u32,
    );
}

/// Simple in-place residual addition `x[c] += delta[c]`.
#[cube(launch)]
pub fn residual_add_inplace_kernel(delta: &[f32], x: &mut [f32], d_model: u32) {
    let c = ABSOLUTE_POS;
    if c >= d_model as usize {
        terminate!();
    }
    x[c] += delta[c];
}

/// Launches [`residual_add_inplace_kernel`] on GPU.
pub fn launch_residual_add_inplace(
    client: &GpuFastClient,
    delta: GpuFastHandle,
    x: GpuFastHandle,
    d_model: usize,
) {
    if d_model == 0 {
        return;
    }
    let cube_dim = CubeDim::new_1d(FAST_CUBE_DIM);
    let cube_count = cube_count_for_threads(d_model, FAST_CUBE_DIM);
    residual_add_inplace_kernel::launch(
        client,
        cube_count,
        cube_dim,
        unsafe { BufferArg::from_raw_parts(delta, d_model) },
        unsafe { BufferArg::from_raw_parts(x, d_model) },
        d_model as u32,
    );
}

// ============================================================================
// 7. SpikeCore Dispatch-Reduction Fused Kernels & ChannelMix.k_proj Mask Hooks
// ============================================================================

/// Fetches `embed_weight[token_id * d_model .. (token_id + 1) * d_model]` into `x_out` on GPU
/// and zeroes `spike_meta[meta_offset .. meta_offset + meta_count]` in a single launch.
#[cube(launch)]
pub fn embed_lookup_and_reset_layer_spikes_kernel(
    embed_weight: &[f32],
    x_out: &mut [f32],
    spike_meta: &mut [u32],
    token_id: u32,
    d_model: u32,
    meta_offset: u32,
    meta_count: u32,
) {
    let c = ABSOLUTE_POS;
    if c < meta_count as usize {
        spike_meta[meta_offset as usize + c] = 0u32;
    }
    let n = d_model as usize;
    if c >= n {
        terminate!();
    }
    let base = (token_id as usize) * n;
    x_out[c] = embed_weight[base + c];
}

/// Launches [`embed_lookup_and_reset_layer_spikes_kernel`] on GPU.
#[allow(clippy::too_many_arguments)]
pub fn launch_embed_lookup_and_reset_layer_spikes(
    client: &GpuFastClient,
    embed_weight: GpuFastHandle,
    vocab_size: usize,
    x_out: GpuFastHandle,
    spike_meta: GpuFastHandle,
    spike_meta_len: usize,
    token_id: usize,
    d_model: usize,
    meta_offset: usize,
    meta_count: usize,
) {
    assert!(token_id < vocab_size);
    let threads = d_model.max(meta_count).max(1);
    let cube_dim = CubeDim::new_1d(FAST_CUBE_DIM);
    let cube_count = cube_count_for_threads(threads, FAST_CUBE_DIM);
    embed_lookup_and_reset_layer_spikes_kernel::launch(
        client,
        cube_count,
        cube_dim,
        unsafe { BufferArg::from_raw_parts(embed_weight, (vocab_size * d_model).max(1)) },
        unsafe { BufferArg::from_raw_parts(x_out, d_model.max(1)) },
        unsafe { BufferArg::from_raw_parts(spike_meta, spike_meta_len.max(1)) },
        token_id as u32,
        d_model as u32,
        meta_offset as u32,
        meta_count as u32,
    );
}

/// Copies `meta_count` per-layer spike counters from `spike_meta[meta_offset..]` as FP32 into
/// `out[dst_offset..]` (or piggybacks inside `lm_head` launchers).
#[cube(launch)]
pub fn append_layer_spike_meta_kernel(
    spike_meta: &[u32],
    out: &mut [f32],
    meta_offset: u32,
    dst_offset: u32,
    meta_count: u32,
) {
    let i = ABSOLUTE_POS;
    if i >= meta_count as usize {
        terminate!();
    }
    out[dst_offset as usize + i] = f32::cast_from(spike_meta[meta_offset as usize + i]);
}

/// Launches [`append_layer_spike_meta_kernel`] (used only when copying multi-layer counters after
/// LM head without adding extra bindings to `lm_head`).
#[allow(clippy::too_many_arguments)]
pub fn launch_append_layer_spike_meta(
    client: &GpuFastClient,
    spike_meta: GpuFastHandle,
    spike_meta_len: usize,
    out: GpuFastHandle,
    out_len: usize,
    meta_offset: usize,
    dst_offset: usize,
    meta_count: usize,
) {
    if meta_count == 0 {
        return;
    }
    let cube_dim = CubeDim::new_1d(FAST_CUBE_DIM);
    let cube_count = cube_count_for_threads(meta_count, FAST_CUBE_DIM);
    append_layer_spike_meta_kernel::launch(
        client,
        cube_count,
        cube_dim,
        unsafe { BufferArg::from_raw_parts(spike_meta, spike_meta_len.max(1)) },
        unsafe { BufferArg::from_raw_parts(out, out_len.max(1)) },
        meta_offset as u32,
        dst_offset as u32,
        meta_count as u32,
    );
}

/// Fused Event-Driven 2-Bit Ternary Spike GEMV + Receptance Sigmoid Gate + In-Place Residual Add
/// (`x[j] += sigmoid(r_raw[j]) * (acc[j] * gamma)`), eliminating separate `o_out`/`kv_out` global
/// memory writes and saving **2 kernel launches per layer** (`44` launches/token on 500M).
///
/// Uses only `5` storage buffer bindings (`<= 8` Vulkan cap) and matches standalone
/// `spike_bitlinear_event_driven_kernel` + `sigmoid_gate_residual_add_kernel` identically.
#[cube(launch)]
#[allow(
    clippy::too_many_arguments,
    clippy::manual_div_ceil,
    clippy::collapsible_if
)]
pub fn spike_bitlinear_gated_residual_kernel(
    active_idx_and_counts: &[u32],
    active_val: &[i32],
    packed_weights: &[u32],
    r_raw: &[f32],
    x: &mut [f32],
    d_out: u32,
    out_words_per_in: u32,
    count_offset: u32,
    idx_offset: u32,
    r_offset: u32,
    gamma: f32,
    #[comptime] shared_cap: usize,
) {
    let mut s_idx = Shared::<[u32]>::new_slice(shared_cap);
    let mut s_val = Shared::<[i32]>::new_slice(shared_cap);

    let tid = UNIT_POS as usize;
    let stride = CUBE_DIM as usize;
    let quad_idx = ABSOLUTE_POS;
    let n_out = d_out as usize;
    let j_base = quad_idx * 4usize;
    let valid_thread = j_base < n_out;

    let ow = quad_idx >> 2usize;
    let byte_shift = u32::cast_from((quad_idx & 3usize) * 8usize);
    let out_words = out_words_per_in as usize;

    let k_total = active_idx_and_counts[count_offset as usize] as usize;
    let num_tiles = (k_total + shared_cap - 1usize) / shared_cap;

    let mut acc0 = i32::new(0);
    let mut acc1 = i32::new(0);
    let mut acc2 = i32::new(0);
    let mut acc3 = i32::new(0);

    for tile in 0..num_tiles {
        let tile_start = tile * shared_cap;
        let rem = k_total - tile_start;
        let tile_len = select(rem < shared_cap, rem, shared_cap);

        for local in range_stepped(tid, tile_len, stride) {
            s_idx[local] = active_idx_and_counts[idx_offset as usize + tile_start + local];
            s_val[local] = active_val[tile_start + local];
        }
        sync_cube();

        if valid_thread {
            for local in 0..tile_len {
                let col = s_idx[local] as usize;
                let val = s_val[local];
                let packed_byte = (packed_weights[col * out_words + ow] >> byte_shift) & 0xFFu32;
                if packed_byte != 0u32 {
                    let c0 = packed_byte & 3u32;
                    let c1 = (packed_byte >> 2u32) & 3u32;
                    let c2 = (packed_byte >> 4u32) & 3u32;
                    let c3 = (packed_byte >> 6u32) & 3u32;

                    acc0 += select((c0 & 1u32) != 0u32, val, i32::new(0))
                        - select((c0 & 2u32) != 0u32, val, i32::new(0));
                    acc1 += select((c1 & 1u32) != 0u32, val, i32::new(0))
                        - select((c1 & 2u32) != 0u32, val, i32::new(0));
                    acc2 += select((c2 & 1u32) != 0u32, val, i32::new(0))
                        - select((c2 & 2u32) != 0u32, val, i32::new(0));
                    acc3 += select((c3 & 1u32) != 0u32, val, i32::new(0))
                        - select((c3 & 2u32) != 0u32, val, i32::new(0));
                }
            }
        }
        sync_cube();
    }

    if !valid_thread {
        terminate!();
    }

    let one_f = f32::new(1.0_f32);
    let zero_f = f32::new(0.0_f32);
    let r_off = r_offset as usize;

    let o0 = f32::cast_from(acc0) * gamma;
    let s0 = one_f / (one_f + (zero_f - r_raw[r_off + j_base]).exp());
    x[j_base] += s0 * o0;

    if j_base + 1usize < n_out {
        let o1 = f32::cast_from(acc1) * gamma;
        let s1 = one_f / (one_f + (zero_f - r_raw[r_off + j_base + 1usize]).exp());
        x[j_base + 1usize] += s1 * o1;
    }
    if j_base + 2usize < n_out {
        let o2 = f32::cast_from(acc2) * gamma;
        let s2 = one_f / (one_f + (zero_f - r_raw[r_off + j_base + 2usize]).exp());
        x[j_base + 2usize] += s2 * o2;
    }
    if j_base + 3usize < n_out {
        let o3 = f32::cast_from(acc3) * gamma;
        let s3 = one_f / (one_f + (zero_f - r_raw[r_off + j_base + 3usize]).exp());
        x[j_base + 3usize] += s3 * o3;
    }
}

/// Launches [`spike_bitlinear_gated_residual_kernel`] into `x` with zero intermediate buffers.
#[allow(clippy::too_many_arguments)]
pub fn launch_spike_bitlinear_gated_residual_into(
    client: &GpuFastClient,
    active_idx_and_counts: GpuFastHandle,
    idx_buf_len: usize,
    active_val: GpuFastHandle,
    val_buf_len: usize,
    packed_weights: GpuFastHandle,
    r_raw: GpuFastHandle,
    r_raw_len: usize,
    x: GpuFastHandle,
    d_in: usize,
    d_out: usize,
    out_words_per_in: usize,
    count_offset: usize,
    idx_offset: usize,
    r_offset: usize,
    gamma: f32,
) {
    assert_eq!(out_words_per_in, d_out.div_ceil(16));
    if d_out == 0 {
        return;
    }
    let total_quads = d_out.div_ceil(4);
    let cube_dim = CubeDim::new_1d(FAST_CUBE_DIM);
    let cube_count = cube_count_for_threads(total_quads, FAST_CUBE_DIM);

    spike_bitlinear_gated_residual_kernel::launch(
        client,
        cube_count,
        cube_dim,
        unsafe { BufferArg::from_raw_parts(active_idx_and_counts, idx_buf_len.max(1)) },
        unsafe { BufferArg::from_raw_parts(active_val, val_buf_len.max(1)) },
        unsafe { BufferArg::from_raw_parts(packed_weights, (d_in * out_words_per_in).max(1)) },
        unsafe { BufferArg::from_raw_parts(r_raw, r_raw_len.max(1)) },
        unsafe { BufferArg::from_raw_parts(x, d_out) },
        d_out as u32,
        out_words_per_in as u32,
        count_offset as u32,
        idx_offset as u32,
        r_offset as u32,
        gamma,
        MAX_SHARED_ACTIVE_SPIKES,
    );
}

/// Fused Dynamic Decay LoRA (`delta_w = tanh(xw @ decay_w1 + b1) @ decay_w2 + b2`) in a SINGLE
/// 1-cube GPU kernel, keeping the rank-`r` hidden vector `h_lora` entirely in shared memory and
/// saving **1 kernel launch per layer** (`22` launches/token on 500M).
#[cube(launch)]
#[allow(clippy::too_many_arguments, clippy::collapsible_if)]
pub fn dynamic_decay_lora_fused_kernel(
    xw: &[f32],
    w1: &[f32],
    b1: &[f32],
    w2: &[f32],
    b2: &[f32],
    delta_w: &mut [f32],
    d_model: u32,
    rank: u32,
    #[comptime] has_b1: bool,
    #[comptime] has_b2: bool,
    #[comptime] shared_d_cap: usize,
    #[comptime] shared_r_cap: usize,
) {
    let mut s_xw = Shared::<[f32]>::new_slice(shared_d_cap);
    let mut s_h = Shared::<[f32]>::new_slice(shared_r_cap);

    let tid = UNIT_POS as usize;
    let stride = CUBE_DIM as usize;
    let n_d = d_model as usize;
    let n_r = rank as usize;

    for i in range_stepped(tid, n_d, stride) {
        s_xw[i] = xw[i];
    }
    sync_cube();

    for r in range_stepped(tid, n_r, stride) {
        let mut acc = if comptime!(has_b1) {
            b1[r]
        } else {
            f32::new(0.0_f32)
        };
        for i in 0..n_d {
            acc += s_xw[i] * w1[i * n_r + r];
        }
        s_h[r] = acc.tanh();
    }
    sync_cube();

    for c in range_stepped(tid, n_d, stride) {
        let mut acc = if comptime!(has_b2) {
            b2[c]
        } else {
            f32::new(0.0_f32)
        };
        for r in 0..n_r {
            acc += s_h[r] * w2[r * n_d + c];
        }
        delta_w[c] = acc;
    }
}

/// Launches [`dynamic_decay_lora_fused_kernel`] (when `d_model <= MAX_SHARED_FAST_DIM && rank <= 256`),
/// otherwise seamlessly falls back to the 2-launch `decay_w1` + `decay_w2` path.
#[allow(clippy::too_many_arguments)]
pub fn launch_dynamic_decay_lora_fused_into(
    client: &GpuFastClient,
    xw: GpuFastHandle,
    w1: GpuFastHandle,
    b1: GpuFastHandle,
    b1_len: usize,
    has_b1: bool,
    w2: GpuFastHandle,
    b2: GpuFastHandle,
    b2_len: usize,
    has_b2: bool,
    h_lora_fallback: GpuFastHandle,
    delta_w: GpuFastHandle,
    dummy_ro_u32: GpuFastHandle,
    d_model: usize,
    rank: usize,
) {
    if d_model == 0 || rank == 0 {
        return;
    }
    if d_model <= MAX_SHARED_FAST_DIM && rank <= 256 {
        let shared_d_cap = shared_fast_bucket(d_model);
        let shared_r_cap = if rank <= 64 {
            64
        } else if rank <= 128 {
            128
        } else {
            256
        };
        let cube_dim = CubeDim::new_1d(FAST_CUBE_DIM);
        dynamic_decay_lora_fused_kernel::launch(
            client,
            CubeCount::Static(1, 1, 1),
            cube_dim,
            unsafe { BufferArg::from_raw_parts(xw, d_model) },
            unsafe { BufferArg::from_raw_parts(w1, (d_model * rank).max(1)) },
            unsafe { BufferArg::from_raw_parts(b1, b1_len.max(1)) },
            unsafe { BufferArg::from_raw_parts(w2, (rank * d_model).max(1)) },
            unsafe { BufferArg::from_raw_parts(b2, b2_len.max(1)) },
            unsafe { BufferArg::from_raw_parts(delta_w, d_model) },
            d_model as u32,
            rank as u32,
            has_b1,
            has_b2,
            shared_d_cap,
            shared_r_cap,
        );
    } else {
        launch_lm_head_fp32_gemv_into(
            client,
            xw,
            w1,
            b1,
            b1_len,
            has_b1,
            dummy_ro_u32.clone(),
            1,
            0,
            false,
            h_lora_fallback.clone(),
            rank,
            d_model,
            rank,
            true,
            true,
        );
        launch_lm_head_fp32_gemv_into(
            client,
            h_lora_fallback,
            w2,
            b2,
            b2_len,
            has_b2,
            dummy_ro_u32,
            1,
            0,
            false,
            delta_w,
            d_model,
            rank,
            d_model,
            true,
            false,
        );
    }
}

/// Fused FP32 `ln1` LayerNorm + RWKV TimeMix Token-Shift writing `xr`, `xk`, `xv` contiguously
/// into a single `[3 * d_model]` `x_rkv` buffer (plus optional `xw`) in 1 launch.
#[cube(launch)]
#[allow(clippy::too_many_arguments, clippy::assign_op_pattern)]
pub fn ln_and_time_mix_shift_rkv_kernel(
    x: &[f32],
    tm_params_1d: &[f32],
    state_buf: &mut [f32],
    x_rkv: &mut [f32],
    xw: &mut [f32],
    d_model: u32,
    time_prev_x_offset: u32,
    eps: f32,
    #[comptime] has_dynamic_decay: bool,
) {
    let mut shared = Shared::<[f32]>::new_slice(256usize);

    let tid = UNIT_POS as usize;
    let stride = CUBE_DIM as usize;
    let n = d_model as usize;
    let tpx_off = time_prev_x_offset as usize;
    let inv_n = f32::new(1.0_f32) / f32::cast_from(d_model);

    let mut local_sum = f32::new(0.0_f32);
    for c in range_stepped(tid, n, stride) {
        local_sum += x[c];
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
        shared[tid] = shared[tid] + shared[tid + 1usize];
    }
    sync_cube();

    let mean = shared[0usize] * inv_n;

    let mut local_sq = f32::new(0.0_f32);
    for c in range_stepped(tid, n, stride) {
        let diff = x[c] - mean;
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
        shared[tid] = shared[tid] + shared[tid + 1usize];
    }
    sync_cube();

    let var = shared[0usize] * inv_n;
    let one_f = f32::new(1.0_f32);
    let inv_std = one_f / (var + eps).sqrt();

    for c in range_stepped(tid, n, stride) {
        let gamma = tm_params_1d[c];
        let beta = tm_params_1d[n + c];
        let mr = tm_params_1d[2usize * n + c];
        let mk = tm_params_1d[3usize * n + c];
        let mv = tm_params_1d[4usize * n + c];

        let h1 = (x[c] - mean) * inv_std * gamma + beta;
        let prev = state_buf[tpx_off + c];

        x_rkv[c] = h1 * mr + prev * (one_f - mr);
        x_rkv[n + c] = h1 * mk + prev * (one_f - mk);
        x_rkv[2usize * n + c] = h1 * mv + prev * (one_f - mv);
        if comptime!(has_dynamic_decay) {
            let mw = tm_params_1d[5usize * n + c];
            xw[c] = h1 * mw + prev * (one_f - mw);
        }
        state_buf[tpx_off + c] = h1;
    }
}

/// Launches [`ln_and_time_mix_shift_rkv_kernel`] on GPU.
#[allow(clippy::too_many_arguments)]
pub fn launch_ln_and_time_mix_shift_rkv_into(
    client: &GpuFastClient,
    x: GpuFastHandle,
    tm_params_1d: GpuFastHandle,
    tm_params_len: usize,
    state_buf: GpuFastHandle,
    state_buf_len: usize,
    x_rkv: GpuFastHandle,
    xw: GpuFastHandle,
    xw_len: usize,
    d_model: usize,
    time_prev_x_offset: usize,
    eps: f32,
    has_dynamic_decay: bool,
) {
    if d_model == 0 {
        return;
    }
    let cube_dim = CubeDim::new_1d(FAST_CUBE_DIM);
    ln_and_time_mix_shift_rkv_kernel::launch(
        client,
        CubeCount::Static(1, 1, 1),
        cube_dim,
        unsafe { BufferArg::from_raw_parts(x, d_model) },
        unsafe { BufferArg::from_raw_parts(tm_params_1d, tm_params_len.max(1)) },
        unsafe { BufferArg::from_raw_parts(state_buf, state_buf_len.max(1)) },
        unsafe { BufferArg::from_raw_parts(x_rkv, (3 * d_model).max(1)) },
        unsafe { BufferArg::from_raw_parts(xw, xw_len.max(1)) },
        d_model as u32,
        time_prev_x_offset as u32,
        eps,
        has_dynamic_decay,
    );
}

/// Fused 3-way `Int8BitLinear` (`r_proj`, `k_proj`, `v_proj`) executing all three `[d_model -> d_model]`
/// projections in ONE GPU launch (`CubeCount::Static(cubes_per_proj, 3, 1)`), saving **2 launches
/// per layer** (`44` launches/token on 500M) and tripling SM occupancy while remaining bit-exact
/// with three separate `int8_bitlinear_gemv_kernel` launches.
#[cube(launch)]
#[allow(clippy::too_many_arguments)]
pub fn int8_bitlinear_rkv_fused_kernel(
    x_rkv: &[f32],
    packed_weights_rkv: &[u32],
    y_rkv: &mut [f32],
    d_model: u32,
    in_words_per_out: u32,
    gamma_r: f32,
    gamma_k: f32,
    gamma_v: f32,
    #[comptime] shared_capacity: usize,
) {
    let mut s_max = Shared::<[f32]>::new_slice(256usize);
    let mut shared_x_q = Shared::<[i32]>::new_slice(shared_capacity);

    let tid = UNIT_POS as usize;
    let stride = CUBE_DIM as usize;
    let proj_idx = CUBE_POS_Y as usize; // 0 = r, 1 = k, 2 = v
    let n = d_model as usize;
    let in_words = in_words_per_out as usize;
    let padded_in = in_words * 16usize;
    let x_base = proj_idx * n;

    let mut local_max = f32::new(0.0_f32);
    for idx in range_stepped(tid, n, stride) {
        let a = x_rkv[x_base + idx].abs();
        local_max = select(a > local_max, a, local_max);
    }
    s_max[tid] = local_max;
    sync_cube();
    if tid < 128usize {
        let a = s_max[tid];
        let b = s_max[tid + 128usize];
        s_max[tid] = select(b > a, b, a);
    }
    sync_cube();
    if tid < 64usize {
        let a = s_max[tid];
        let b = s_max[tid + 64usize];
        s_max[tid] = select(b > a, b, a);
    }
    sync_cube();
    if tid < 32usize {
        let a = s_max[tid];
        let b = s_max[tid + 32usize];
        s_max[tid] = select(b > a, b, a);
    }
    sync_cube();
    if tid < 16usize {
        let a = s_max[tid];
        let b = s_max[tid + 16usize];
        s_max[tid] = select(b > a, b, a);
    }
    sync_cube();
    if tid < 8usize {
        let a = s_max[tid];
        let b = s_max[tid + 8usize];
        s_max[tid] = select(b > a, b, a);
    }
    sync_cube();
    if tid < 4usize {
        let a = s_max[tid];
        let b = s_max[tid + 4usize];
        s_max[tid] = select(b > a, b, a);
    }
    sync_cube();
    if tid < 2usize {
        let a = s_max[tid];
        let b = s_max[tid + 2usize];
        s_max[tid] = select(b > a, b, a);
    }
    sync_cube();
    if tid < 1usize {
        let a = s_max[tid];
        let b = s_max[tid + 1usize];
        s_max[tid] = select(b > a, b, a);
    }
    sync_cube();

    let eps = f32::new(1e-5_f32);
    let qmax = f32::new(127.0_f32);
    let neg_qmax = f32::new(-127.0_f32);
    let raw_max = s_max[0usize];
    let alpha = select(raw_max > eps, raw_max, eps);
    let inv_alpha = qmax / alpha;

    for idx in range_stepped(tid, padded_in, stride) {
        if idx < n {
            let qf = round_ties_even_cube(x_rkv[x_base + idx] * inv_alpha).clamp(neg_qmax, qmax);
            shared_x_q[idx] = i32::cast_from(qf);
        } else {
            shared_x_q[idx] = i32::new(0);
        }
    }
    sync_cube();

    let j = (CUBE_POS_X as usize) * stride + tid;
    if j >= n {
        terminate!();
    }

    let w_base = proj_idx * (in_words * n);
    let mut acc = i32::new(0);
    for iw in 0..in_words {
        let word = packed_weights_rkv[w_base + iw * n + j];
        if word != 0u32 {
            let i_base = iw * 16usize;
            #[unroll]
            for lane in 0..16usize {
                let shift = u32::cast_from(lane * 2usize);
                let code = (word >> shift) & 3u32;
                let xv = shared_x_q[i_base + lane];
                acc += select((code & 1u32) != 0u32, xv, i32::new(0))
                    - select((code & 2u32) != 0u32, xv, i32::new(0));
            }
        }
    }

    let gamma = select(
        proj_idx == 0usize,
        gamma_r,
        select(proj_idx == 1usize, gamma_k, gamma_v),
    );
    let scale = (alpha / qmax) * gamma;
    y_rkv[x_base + j] = f32::cast_from(acc) * scale;
}

/// Launches [`int8_bitlinear_rkv_fused_kernel`] when `in_words_per_out * 16 <= MAX_SHARED_FAST_DIM`,
/// accepting a packed `x_rkv` buffer of length `x_rkv_len >= 3 * d_model` (e.g. `[xr, xk, xv, delta_w]`).
#[allow(clippy::too_many_arguments)]
pub fn launch_int8_bitlinear_rkv_fused_buf_into(
    client: &GpuFastClient,
    x_rkv: GpuFastHandle,
    x_rkv_len: usize,
    packed_weights_rkv: GpuFastHandle,
    y_rkv: GpuFastHandle,
    d_model: usize,
    in_words_per_out: usize,
    gamma_r: f32,
    gamma_k: f32,
    gamma_v: f32,
) {
    assert_eq!(in_words_per_out, d_model.div_ceil(16));
    if d_model == 0 {
        return;
    }
    let padded_in = in_words_per_out * 16;
    assert!(
        padded_in <= MAX_SHARED_FAST_DIM,
        "launch_int8_bitlinear_rkv_fused_into requires padded_in ({padded_in}) <= {MAX_SHARED_FAST_DIM}"
    );
    let cubes_x = d_model.div_ceil(FAST_CUBE_DIM as usize) as u32;
    let shared_cap = shared_fast_bucket(padded_in);
    int8_bitlinear_rkv_fused_kernel::launch(
        client,
        CubeCount::Static(cubes_x, 3, 1),
        CubeDim::new_1d(FAST_CUBE_DIM),
        unsafe { BufferArg::from_raw_parts(x_rkv, x_rkv_len.max(3 * d_model).max(1)) },
        unsafe { BufferArg::from_raw_parts(packed_weights_rkv, (3 * in_words_per_out * d_model).max(1)) },
        unsafe { BufferArg::from_raw_parts(y_rkv, (3 * d_model).max(1)) },
        d_model as u32,
        in_words_per_out as u32,
        gamma_r,
        gamma_k,
        gamma_v,
        shared_cap,
    );
}

/// Launches [`int8_bitlinear_rkv_fused_kernel`] when `in_words_per_out * 16 <= MAX_SHARED_FAST_DIM`.
#[allow(clippy::too_many_arguments)]
pub fn launch_int8_bitlinear_rkv_fused_into(
    client: &GpuFastClient,
    x_rkv: GpuFastHandle,
    packed_weights_rkv: GpuFastHandle,
    y_rkv: GpuFastHandle,
    d_model: usize,
    in_words_per_out: usize,
    gamma_r: f32,
    gamma_k: f32,
    gamma_v: f32,
) {
    launch_int8_bitlinear_rkv_fused_buf_into(
        client,
        x_rkv,
        3 * d_model,
        packed_weights_rkv,
        y_rkv,
        d_model,
        in_words_per_out,
        gamma_r,
        gamma_k,
        gamma_v,
    );
}

/// Fused FP32 RWKV State + LIF Step + Compaction reading `k_raw = y_rkv[d..2*d]` and
/// `v_buf = y_rkv[2*d..3*d]` directly from the packed `[3 * d_model]` RKV buffer (`7` bindings).
#[cube(launch)]
#[allow(
    clippy::too_many_arguments,
    clippy::manual_div_ceil,
    clippy::collapsible_if,
    clippy::assign_op_pattern
)]
pub fn rwkv_lif_step_fused_packed_kernel(
    y_rkv: &[f32],
    decay_params: &[f32],
    delta_w: &[f32],
    state_buf: &mut [f32],
    spikes_f32: &mut [f32],
    active_idx_and_counts: &mut [u32],
    active_val: &mut [i32],
    d_model: u32,
    delta_w_offset: u32,
    time_state_offset: u32,
    time_lif_v_offset: u32,
    count_offset: u32,
    total_offset: u32,
    idx_offset: u32,
    beta: f32,
    v_th: f32,
    #[comptime] has_dynamic_decay: bool,
    #[comptime] hard_reset: bool,
    #[comptime] max_spike_level: u32,
    #[comptime] bipolar: bool,
    #[comptime] use_silu: bool,
    #[comptime] accum_total_spikes: bool,
) {
    let mut s_scan = Shared::<[u32]>::new_slice(256usize);
    let mut s_running = Shared::<[u32]>::new_slice(1usize);

    let tid = UNIT_POS as usize;
    let n = d_model as usize;
    let dw_off = delta_w_offset as usize;
    let ts_off = time_state_offset as usize;
    let tlv_off = time_lif_v_offset as usize;
    let num_tiles = (n + 255usize) / 256usize;

    if tid == 0usize {
        s_running[0usize] = 0u32;
    }
    sync_cube();

    let zero_f = f32::new(0.0_f32);
    let one_f = f32::new(1.0_f32);
    let w_min = f32::new(-8.0_f32);
    let w_max = f32::new(2.0_f32);
    let scale_eps = f32::new(1e-6_f32);

    for tile in 0..num_tiles {
        let c = tile * 256usize + tid;
        let mut val_int = i32::new(0);

        if c < n {
            let decay_t = if comptime!(has_dynamic_decay) {
                let w = (decay_params[c] + delta_w[dw_off + c]).clamp(w_min, w_max);
                (zero_f - w.exp()).exp()
            } else {
                decay_params[c]
            };
            let scale_t = if comptime!(has_dynamic_decay) {
                let one_minus = one_f - decay_t * decay_t;
                let clamped = select(one_minus > scale_eps, one_minus, scale_eps);
                clamped.sqrt()
            } else {
                decay_params[n + c]
            };

            let k_val = y_rkv[n + c];
            let v_val = y_rkv[2usize * n + c];
            let sig_k = one_f / (one_f + (zero_f - k_val).exp());
            let prev_s = state_buf[ts_off + c];
            let next_s = prev_s * decay_t + sig_k * v_val;
            state_buf[ts_off + c] = next_s;
            let lif_in = next_s * scale_t;

            if comptime!(use_silu) {
                let sig_in = one_f / (one_f + (zero_f - lif_in).exp());
                spikes_f32[c] = lif_in * sig_in;
            } else {
                let v = state_buf[tlv_off + c] * beta + lif_in;
                let spike_f = if comptime!(bipolar) {
                    if comptime!(max_spike_level == 1) {
                        let pos = select((v - v_th) >= zero_f, one_f, zero_f);
                        let neg = select(((zero_f - v) - v_th) >= zero_f, one_f, zero_f);
                        pos - neg
                    } else {
                        let max_d = f32::cast_from(max_spike_level);
                        let pos = (v / v_th).floor().clamp(zero_f, max_d);
                        let neg = ((zero_f - v) / v_th).floor().clamp(zero_f, max_d);
                        pos - neg
                    }
                } else if comptime!(max_spike_level == 1) {
                    select((v - v_th) >= zero_f, one_f, zero_f)
                } else {
                    let max_d = f32::cast_from(max_spike_level);
                    (v / v_th).floor().clamp(zero_f, max_d)
                };

                let v_next = if comptime!(hard_reset) {
                    let fired = spike_f.abs().clamp(zero_f, one_f);
                    v * (one_f - fired)
                } else {
                    v - spike_f * v_th
                };

                state_buf[tlv_off + c] = v_next;
                spikes_f32[c] = spike_f;
                val_int = i32::cast_from(spike_f);
            }
        }

        if comptime!(!use_silu) {
            let is_active = select(val_int != i32::new(0), 1u32, 0u32);
            s_scan[tid] = is_active;
            sync_cube();

            let p1 = if tid >= 1usize { s_scan[tid - 1usize] } else { 0u32 };
            sync_cube();
            if tid >= 1usize { s_scan[tid] = s_scan[tid] + p1; }
            sync_cube();
            let p2 = if tid >= 2usize { s_scan[tid - 2usize] } else { 0u32 };
            sync_cube();
            if tid >= 2usize { s_scan[tid] = s_scan[tid] + p2; }
            sync_cube();
            let p4 = if tid >= 4usize { s_scan[tid - 4usize] } else { 0u32 };
            sync_cube();
            if tid >= 4usize { s_scan[tid] = s_scan[tid] + p4; }
            sync_cube();
            let p8 = if tid >= 8usize { s_scan[tid - 8usize] } else { 0u32 };
            sync_cube();
            if tid >= 8usize { s_scan[tid] = s_scan[tid] + p8; }
            sync_cube();
            let p16 = if tid >= 16usize { s_scan[tid - 16usize] } else { 0u32 };
            sync_cube();
            if tid >= 16usize { s_scan[tid] = s_scan[tid] + p16; }
            sync_cube();
            let p32 = if tid >= 32usize { s_scan[tid - 32usize] } else { 0u32 };
            sync_cube();
            if tid >= 32usize { s_scan[tid] = s_scan[tid] + p32; }
            sync_cube();
            let p64 = if tid >= 64usize { s_scan[tid - 64usize] } else { 0u32 };
            sync_cube();
            if tid >= 64usize { s_scan[tid] = s_scan[tid] + p64; }
            sync_cube();
            let p128 = if tid >= 128usize { s_scan[tid - 128usize] } else { 0u32 };
            sync_cube();
            if tid >= 128usize { s_scan[tid] = s_scan[tid] + p128; }
            sync_cube();

            let base_k = s_running[0usize];
            if is_active != 0u32 {
                let dst = (base_k + s_scan[tid] - 1u32) as usize;
                active_idx_and_counts[idx_offset as usize + dst] = u32::cast_from(c);
                active_val[dst] = val_int;
            }
            let tile_sum = s_scan[255usize];
            sync_cube();
            if tid == 0usize {
                s_running[0usize] = base_k + tile_sum;
            }
            sync_cube();
        }
    }

    if tid == 0usize {
        let total_k = if comptime!(use_silu) {
            d_model
        } else {
            s_running[0usize]
        };
        active_idx_and_counts[count_offset as usize] = total_k;
        if comptime!(accum_total_spikes) {
            active_idx_and_counts[total_offset as usize] += total_k;
        }
    }
}

/// Launches [`rwkv_lif_step_fused_packed_kernel`] reading `k_raw, v_buf` from `y_rkv[d..3*d]`
/// and `delta_w` from `delta_w[delta_w_offset..delta_w_offset + d]`.
#[allow(clippy::too_many_arguments)]
pub fn launch_rwkv_lif_step_fused_packed_with_dw_offset_into(
    client: &GpuFastClient,
    y_rkv: GpuFastHandle,
    decay_params: GpuFastHandle,
    decay_params_len: usize,
    delta_w: GpuFastHandle,
    delta_w_len: usize,
    delta_w_offset: usize,
    state_buf: GpuFastHandle,
    state_buf_len: usize,
    spikes_f32: GpuFastHandle,
    active_idx_and_counts: GpuFastHandle,
    idx_buf_len: usize,
    active_val: GpuFastHandle,
    val_buf_len: usize,
    d_model: usize,
    time_state_offset: usize,
    time_lif_v_offset: usize,
    count_offset: usize,
    total_offset: usize,
    idx_offset: usize,
    lif: &LifConfig,
    has_dynamic_decay: bool,
    use_silu: bool,
    accum_total_spikes: bool,
) {
    if d_model == 0 {
        return;
    }
    let cube_dim = CubeDim::new_1d(FAST_CUBE_DIM);
    rwkv_lif_step_fused_packed_kernel::launch(
        client,
        CubeCount::Static(1, 1, 1),
        cube_dim,
        unsafe { BufferArg::from_raw_parts(y_rkv, (3 * d_model).max(1)) },
        unsafe { BufferArg::from_raw_parts(decay_params, decay_params_len.max(1)) },
        unsafe { BufferArg::from_raw_parts(delta_w, delta_w_len.max(1)) },
        unsafe { BufferArg::from_raw_parts(state_buf, state_buf_len.max(1)) },
        unsafe { BufferArg::from_raw_parts(spikes_f32, d_model) },
        unsafe { BufferArg::from_raw_parts(active_idx_and_counts, idx_buf_len.max(1)) },
        unsafe { BufferArg::from_raw_parts(active_val, val_buf_len.max(1)) },
        d_model as u32,
        delta_w_offset as u32,
        time_state_offset as u32,
        time_lif_v_offset as u32,
        count_offset as u32,
        total_offset as u32,
        idx_offset as u32,
        lif.beta,
        lif.v_th,
        has_dynamic_decay,
        lif.hard_reset,
        lif.max_spike_level.max(1),
        lif.bipolar,
        use_silu,
        accum_total_spikes,
    );
}

/// Launches [`rwkv_lif_step_fused_packed_kernel`] reading `k_raw, v_buf` from `y_rkv[d..3*d]`.
#[allow(clippy::too_many_arguments)]
pub fn launch_rwkv_lif_step_fused_packed_into(
    client: &GpuFastClient,
    y_rkv: GpuFastHandle,
    decay_params: GpuFastHandle,
    decay_params_len: usize,
    delta_w: GpuFastHandle,
    delta_w_len: usize,
    state_buf: GpuFastHandle,
    state_buf_len: usize,
    spikes_f32: GpuFastHandle,
    active_idx_and_counts: GpuFastHandle,
    idx_buf_len: usize,
    active_val: GpuFastHandle,
    val_buf_len: usize,
    d_model: usize,
    time_state_offset: usize,
    time_lif_v_offset: usize,
    count_offset: usize,
    total_offset: usize,
    idx_offset: usize,
    lif: &LifConfig,
    has_dynamic_decay: bool,
    use_silu: bool,
    accum_total_spikes: bool,
) {
    launch_rwkv_lif_step_fused_packed_with_dw_offset_into(
        client,
        y_rkv,
        decay_params,
        decay_params_len,
        delta_w,
        delta_w_len,
        0,
        state_buf,
        state_buf_len,
        spikes_f32,
        active_idx_and_counts,
        idx_buf_len,
        active_val,
        val_buf_len,
        d_model,
        time_state_offset,
        time_lif_v_offset,
        count_offset,
        total_offset,
        idx_offset,
        lif,
        has_dynamic_decay,
        use_silu,
        accum_total_spikes,
    );
}

/// GPU `ChannelMix.k_proj` `Int8Zero` mask verification kernel: zeroes `x[i]` in-place whenever
/// the exact AbsMax INT8 quantization step rounds `x[i]` to `0i8` (zero host sync).
#[cube(launch)]
pub fn cmix_k_prune_int8_zero_kernel(x: &mut [f32], d_model: u32) {
    let mut s_max = Shared::<[f32]>::new_slice(256usize);
    let tid = UNIT_POS as usize;
    let stride = CUBE_DIM as usize;
    let n = d_model as usize;

    let mut local_max = f32::new(0.0_f32);
    for idx in range_stepped(tid, n, stride) {
        let a = x[idx].abs();
        local_max = select(a > local_max, a, local_max);
    }
    s_max[tid] = local_max;
    sync_cube();
    if tid < 128usize {
        let a = s_max[tid];
        let b = s_max[tid + 128usize];
        s_max[tid] = select(b > a, b, a);
    }
    sync_cube();
    if tid < 64usize {
        let a = s_max[tid];
        let b = s_max[tid + 64usize];
        s_max[tid] = select(b > a, b, a);
    }
    sync_cube();
    if tid < 32usize {
        let a = s_max[tid];
        let b = s_max[tid + 32usize];
        s_max[tid] = select(b > a, b, a);
    }
    sync_cube();
    if tid < 16usize {
        let a = s_max[tid];
        let b = s_max[tid + 16usize];
        s_max[tid] = select(b > a, b, a);
    }
    sync_cube();
    if tid < 8usize {
        let a = s_max[tid];
        let b = s_max[tid + 8usize];
        s_max[tid] = select(b > a, b, a);
    }
    sync_cube();
    if tid < 4usize {
        let a = s_max[tid];
        let b = s_max[tid + 4usize];
        s_max[tid] = select(b > a, b, a);
    }
    sync_cube();
    if tid < 2usize {
        let a = s_max[tid];
        let b = s_max[tid + 2usize];
        s_max[tid] = select(b > a, b, a);
    }
    sync_cube();
    if tid < 1usize {
        let a = s_max[tid];
        let b = s_max[tid + 1usize];
        s_max[tid] = select(b > a, b, a);
    }
    sync_cube();

    let eps = f32::new(1e-5_f32);
    let qmax = f32::new(127.0_f32);
    let neg_qmax = f32::new(-127.0_f32);
    let zero_f = f32::new(0.0_f32);
    let raw_max = s_max[0usize];
    let alpha = select(raw_max > eps, raw_max, eps);
    let inv_alpha = qmax / alpha;

    for idx in range_stepped(tid, n, stride) {
        let v = x[idx];
        let qf = round_ties_even_cube(v * inv_alpha).clamp(neg_qmax, qmax);
        if qf == zero_f {
            x[idx] = zero_f;
        }
    }
}

/// Launches [`cmix_k_prune_int8_zero_kernel`] on GPU with explicit buffer length `x_buf_len >= d_model`
/// (e.g. modifying only `x_kr[0..d_model]` inside packed `[xk, xr]`).
pub fn launch_cmix_k_prune_int8_zero_buf_into(
    client: &GpuFastClient,
    x: GpuFastHandle,
    x_buf_len: usize,
    d_model: usize,
) {
    if d_model == 0 {
        return;
    }
    cmix_k_prune_int8_zero_kernel::launch(
        client,
        CubeCount::Static(1, 1, 1),
        CubeDim::new_1d(FAST_CUBE_DIM),
        unsafe { BufferArg::from_raw_parts(x, x_buf_len.max(d_model)) },
        d_model as u32,
    );
}

/// Launches [`cmix_k_prune_int8_zero_kernel`] on GPU.
pub fn launch_cmix_k_prune_int8_zero_into(
    client: &GpuFastClient,
    x: GpuFastHandle,
    d_model: usize,
) {
    launch_cmix_k_prune_int8_zero_buf_into(client, x, d_model, d_model);
}

/// GPU `ChannelMix.k_proj` `Teal` (`use_col_norms=false`) / `Wina` (`use_col_norms=true`)
/// exact top-k input-sparsity mask kernel: zeroes the exact `n_zero` channels with smallest
/// `|x[i]|` (or `|x[i]| * col_norms[i]`) via 1-cube shared-memory binary search + exact
/// index-ordered tie breaking (zero host sync).
#[cube(launch)]
#[allow(
    clippy::too_many_arguments,
    clippy::assign_op_pattern,
    clippy::manual_div_ceil
)]
pub fn cmix_k_prune_topk_kernel(
    x: &mut [f32],
    col_norms: &[f32],
    d_model: u32,
    n_zero: u32,
    #[comptime] use_col_norms: bool,
) {
    let mut s_f32 = Shared::<[f32]>::new_slice(256usize);
    let mut s_u32 = Shared::<[u32]>::new_slice(256usize);
    let mut s_running = Shared::<[u32]>::new_slice(1usize);

    let tid = UNIT_POS as usize;
    let stride = CUBE_DIM as usize;
    let n = d_model as usize;
    let target_zero = n_zero as usize;
    if target_zero == 0usize {
        terminate!();
    }

    let zero_f = f32::new(0.0_f32);
    let half_f = f32::new(0.5_f32);

    // 1. Find max score across [0..n)
    let mut local_max = zero_f;
    for idx in range_stepped(tid, n, stride) {
        let sc = if comptime!(use_col_norms) {
            x[idx].abs() * col_norms[idx]
        } else {
            x[idx].abs()
        };
        local_max = select(sc > local_max, sc, local_max);
    }
    s_f32[tid] = local_max;
    sync_cube();
    if tid < 128usize {
        let a = s_f32[tid];
        let b = s_f32[tid + 128usize];
        s_f32[tid] = select(b > a, b, a);
    }
    sync_cube();
    if tid < 64usize {
        let a = s_f32[tid];
        let b = s_f32[tid + 64usize];
        s_f32[tid] = select(b > a, b, a);
    }
    sync_cube();
    if tid < 32usize {
        let a = s_f32[tid];
        let b = s_f32[tid + 32usize];
        s_f32[tid] = select(b > a, b, a);
    }
    sync_cube();
    if tid < 16usize {
        let a = s_f32[tid];
        let b = s_f32[tid + 16usize];
        s_f32[tid] = select(b > a, b, a);
    }
    sync_cube();
    if tid < 8usize {
        let a = s_f32[tid];
        let b = s_f32[tid + 8usize];
        s_f32[tid] = select(b > a, b, a);
    }
    sync_cube();
    if tid < 4usize {
        let a = s_f32[tid];
        let b = s_f32[tid + 4usize];
        s_f32[tid] = select(b > a, b, a);
    }
    sync_cube();
    if tid < 2usize {
        let a = s_f32[tid];
        let b = s_f32[tid + 2usize];
        s_f32[tid] = select(b > a, b, a);
    }
    sync_cube();
    if tid < 1usize {
        let a = s_f32[tid];
        let b = s_f32[tid + 1usize];
        s_f32[tid] = select(b > a, b, a);
    }
    sync_cube();

    let mut lo = zero_f;
    let mut hi = s_f32[0usize];

    // 2. 32-iteration binary search on [lo, hi] for threshold where count(score <= mid) >= target_zero
    for _iter in 0..32usize {
        let mid = (lo + hi) * half_f;
        let mut local_le = 0u32;
        for idx in range_stepped(tid, n, stride) {
            let sc = if comptime!(use_col_norms) {
                x[idx].abs() * col_norms[idx]
            } else {
                x[idx].abs()
            };
            local_le += select(sc <= mid, 1u32, 0u32);
        }
        s_u32[tid] = local_le;
        sync_cube();
        if tid < 128usize { s_u32[tid] = s_u32[tid] + s_u32[tid + 128usize]; }
        sync_cube();
        if tid < 64usize { s_u32[tid] = s_u32[tid] + s_u32[tid + 64usize]; }
        sync_cube();
        if tid < 32usize { s_u32[tid] = s_u32[tid] + s_u32[tid + 32usize]; }
        sync_cube();
        if tid < 16usize { s_u32[tid] = s_u32[tid] + s_u32[tid + 16usize]; }
        sync_cube();
        if tid < 8usize { s_u32[tid] = s_u32[tid] + s_u32[tid + 8usize]; }
        sync_cube();
        if tid < 4usize { s_u32[tid] = s_u32[tid] + s_u32[tid + 4usize]; }
        sync_cube();
        if tid < 2usize { s_u32[tid] = s_u32[tid] + s_u32[tid + 2usize]; }
        sync_cube();
        if tid < 1usize { s_u32[tid] = s_u32[tid] + s_u32[tid + 1usize]; }
        sync_cube();

        let cnt_le = s_u32[0usize] as usize;
        if cnt_le >= target_zero {
            hi = mid;
        } else {
            lo = mid;
        }
        sync_cube();
    }

    let thresh = hi;

    // 3. Count strictly smaller than thresh
    let mut local_lt = 0u32;
    for idx in range_stepped(tid, n, stride) {
        let sc = if comptime!(use_col_norms) {
            x[idx].abs() * col_norms[idx]
        } else {
            x[idx].abs()
        };
        local_lt += select(sc < thresh, 1u32, 0u32);
    }
    s_u32[tid] = local_lt;
    sync_cube();
    if tid < 128usize { s_u32[tid] = s_u32[tid] + s_u32[tid + 128usize]; }
    sync_cube();
    if tid < 64usize { s_u32[tid] = s_u32[tid] + s_u32[tid + 64usize]; }
    sync_cube();
    if tid < 32usize { s_u32[tid] = s_u32[tid] + s_u32[tid + 32usize]; }
    sync_cube();
    if tid < 16usize { s_u32[tid] = s_u32[tid] + s_u32[tid + 16usize]; }
    sync_cube();
    if tid < 8usize { s_u32[tid] = s_u32[tid] + s_u32[tid + 8usize]; }
    sync_cube();
    if tid < 4usize { s_u32[tid] = s_u32[tid] + s_u32[tid + 4usize]; }
    sync_cube();
    if tid < 2usize { s_u32[tid] = s_u32[tid] + s_u32[tid + 2usize]; }
    sync_cube();
    if tid < 1usize { s_u32[tid] = s_u32[tid] + s_u32[tid + 1usize]; }
    sync_cube();

    let n_lt = s_u32[0usize];
    let rem_ties = select(n_zero > n_lt, n_zero - n_lt, 0u32);

    // 4. Zero all score < thresh, and first rem_ties indices with score == thresh in ascending order
    if tid == 0usize {
        s_running[0usize] = 0u32;
    }
    sync_cube();

    let num_tiles = (n + 255usize) / 256usize;
    for tile in 0..num_tiles {
        let c = tile * 256usize + tid;
        let mut is_lt = false;
        let mut is_eq = 0u32;
        if c < n {
            let sc = if comptime!(use_col_norms) {
                x[c].abs() * col_norms[c]
            } else {
                x[c].abs()
            };
            is_lt = sc < thresh;
            is_eq = select(sc == thresh, 1u32, 0u32);
        }

        s_u32[tid] = is_eq;
        sync_cube();
        let p1 = if tid >= 1usize { s_u32[tid - 1usize] } else { 0u32 };
        sync_cube();
        if tid >= 1usize { s_u32[tid] = s_u32[tid] + p1; }
        sync_cube();
        let p2 = if tid >= 2usize { s_u32[tid - 2usize] } else { 0u32 };
        sync_cube();
        if tid >= 2usize { s_u32[tid] = s_u32[tid] + p2; }
        sync_cube();
        let p4 = if tid >= 4usize { s_u32[tid - 4usize] } else { 0u32 };
        sync_cube();
        if tid >= 4usize { s_u32[tid] = s_u32[tid] + p4; }
        sync_cube();
        let p8 = if tid >= 8usize { s_u32[tid - 8usize] } else { 0u32 };
        sync_cube();
        if tid >= 8usize { s_u32[tid] = s_u32[tid] + p8; }
        sync_cube();
        let p16 = if tid >= 16usize { s_u32[tid - 16usize] } else { 0u32 };
        sync_cube();
        if tid >= 16usize { s_u32[tid] = s_u32[tid] + p16; }
        sync_cube();
        let p32 = if tid >= 32usize { s_u32[tid - 32usize] } else { 0u32 };
        sync_cube();
        if tid >= 32usize { s_u32[tid] = s_u32[tid] + p32; }
        sync_cube();
        let p64 = if tid >= 64usize { s_u32[tid - 64usize] } else { 0u32 };
        sync_cube();
        if tid >= 64usize { s_u32[tid] = s_u32[tid] + p64; }
        sync_cube();
        let p128 = if tid >= 128usize { s_u32[tid - 128usize] } else { 0u32 };
        sync_cube();
        if tid >= 128usize { s_u32[tid] = s_u32[tid] + p128; }
        sync_cube();

        let base_eq = s_running[0usize];
        if c < n {
            if is_lt {
                x[c] = zero_f;
            } else if is_eq != 0u32 {
                let rank_1based = base_eq + s_u32[tid];
                if rank_1based <= rem_ties {
                    x[c] = zero_f;
                }
            }
        }
        let tile_eq = s_u32[255usize];
        sync_cube();
        if tid == 0usize {
            s_running[0usize] = base_eq + tile_eq;
        }
        sync_cube();
    }
}

/// Launches [`cmix_k_prune_topk_kernel`] on GPU with explicit buffer length `x_buf_len >= d_model`
/// (e.g. modifying only `x_kr[0..d_model]` inside packed `[xk, xr]`).
#[allow(clippy::too_many_arguments)]
pub fn launch_cmix_k_prune_topk_buf_into(
    client: &GpuFastClient,
    x: GpuFastHandle,
    x_buf_len: usize,
    col_norms: GpuFastHandle,
    col_norms_len: usize,
    d_model: usize,
    n_zero: usize,
    use_col_norms: bool,
) {
    if d_model == 0 || n_zero == 0 {
        return;
    }
    let clamped = n_zero.min(d_model);
    cmix_k_prune_topk_kernel::launch(
        client,
        CubeCount::Static(1, 1, 1),
        CubeDim::new_1d(FAST_CUBE_DIM),
        unsafe { BufferArg::from_raw_parts(x, x_buf_len.max(d_model)) },
        unsafe { BufferArg::from_raw_parts(col_norms, col_norms_len.max(1)) },
        d_model as u32,
        clamped as u32,
        use_col_norms,
    );
}

/// Launches [`cmix_k_prune_topk_kernel`] on GPU.
pub fn launch_cmix_k_prune_topk_into(
    client: &GpuFastClient,
    x: GpuFastHandle,
    col_norms: GpuFastHandle,
    col_norms_len: usize,
    d_model: usize,
    n_zero: usize,
    use_col_norms: bool,
) {
    launch_cmix_k_prune_topk_buf_into(
        client,
        x,
        d_model,
        col_norms,
        col_norms_len,
        d_model,
        n_zero,
        use_col_norms,
    );
}

// ============================================================================
// 8. Phase 2 SpikeCore Fused Kernels (<= 6 Launches / Layer on 500M & 3B)
// ============================================================================

/// Fused FP32 `ln1` LayerNorm + TimeMix Token-Shift (`xr, xk, xv -> x_rkv_and_dw[0..3*d]`) +
/// in-place `state_buf[time_prev_x]` update + optional Dynamic Decay LoRA
/// (`delta_w -> x_rkv_and_dw[3*d..4*d]`, keeping `xw` and `h_lora` purely in shared memory!).
///
/// Layout of `tm_and_lora_params`:
/// - `[0..d]`: `ln1_gamma`, `[d..2d]`: `ln1_beta`
/// - `[2d..3d]`: `mix_r`, `[3d..4d]`: `mix_k`, `[4d..5d]`: `mix_v`
/// - When `has_dynamic_decay == true`:
///   - `[5d..6d]`: `mix_w`
///   - `[6d .. 6d + d*r]`: `decay_w1.weight` (`[d, r]`)
///   - `[6d + d*r .. 6d + d*r + r]`: `decay_w1.bias` (`[r]`, zero-padded if `!has_b1`)
///   - `[6d + d*r + r .. 6d + 2*d*r + r]`: `decay_w2.weight` (`[r, d]`)
///   - `[6d + 2*d*r + r .. 7d + 2*d*r + r]`: `decay_w2.bias` (`[d]`, zero-padded if `!has_b2`)
///
/// Uses only `4` storage buffer bindings (`<= 8` Vulkan cap) and `<= 14 KiB` shared memory.
#[cube(launch)]
#[allow(
    clippy::too_many_arguments,
    clippy::assign_op_pattern,
    clippy::collapsible_if
)]
pub fn ln_time_mix_shift_rkv_and_lora_kernel(
    x: &[f32],
    tm_and_lora_params: &[f32],
    state_buf: &mut [f32],
    x_rkv_and_dw: &mut [f32],
    d_model: u32,
    rank: u32,
    time_prev_x_offset: u32,
    eps: f32,
    #[comptime] has_dynamic_decay: bool,
    #[comptime] has_b1: bool,
    #[comptime] has_b2: bool,
    #[comptime] shared_d_cap: usize,
    #[comptime] shared_r_cap: usize,
) {
    let mut shared = Shared::<[f32]>::new_slice(256usize);
    let mut s_xw = Shared::<[f32]>::new_slice(shared_d_cap);
    let mut s_h = Shared::<[f32]>::new_slice(shared_r_cap);

    let tid = UNIT_POS as usize;
    let stride = CUBE_DIM as usize;
    let n = d_model as usize;
    let tpx_off = time_prev_x_offset as usize;
    let inv_n = f32::new(1.0_f32) / f32::cast_from(d_model);

    let mut local_sum = f32::new(0.0_f32);
    for c in range_stepped(tid, n, stride) {
        local_sum += x[c];
    }
    shared[tid] = local_sum;
    sync_cube();
    if tid < 128usize { shared[tid] = shared[tid] + shared[tid + 128usize]; }
    sync_cube();
    if tid < 64usize { shared[tid] = shared[tid] + shared[tid + 64usize]; }
    sync_cube();
    if tid < 32usize { shared[tid] = shared[tid] + shared[tid + 32usize]; }
    sync_cube();
    if tid < 16usize { shared[tid] = shared[tid] + shared[tid + 16usize]; }
    sync_cube();
    if tid < 8usize { shared[tid] = shared[tid] + shared[tid + 8usize]; }
    sync_cube();
    if tid < 4usize { shared[tid] = shared[tid] + shared[tid + 4usize]; }
    sync_cube();
    if tid < 2usize { shared[tid] = shared[tid] + shared[tid + 2usize]; }
    sync_cube();
    if tid < 1usize { shared[tid] = shared[tid] + shared[tid + 1usize]; }
    sync_cube();

    let mean = shared[0usize] * inv_n;

    let mut local_sq = f32::new(0.0_f32);
    for c in range_stepped(tid, n, stride) {
        let diff = x[c] - mean;
        local_sq += diff * diff;
    }
    shared[tid] = local_sq;
    sync_cube();
    if tid < 128usize { shared[tid] = shared[tid] + shared[tid + 128usize]; }
    sync_cube();
    if tid < 64usize { shared[tid] = shared[tid] + shared[tid + 64usize]; }
    sync_cube();
    if tid < 32usize { shared[tid] = shared[tid] + shared[tid + 32usize]; }
    sync_cube();
    if tid < 16usize { shared[tid] = shared[tid] + shared[tid + 16usize]; }
    sync_cube();
    if tid < 8usize { shared[tid] = shared[tid] + shared[tid + 8usize]; }
    sync_cube();
    if tid < 4usize { shared[tid] = shared[tid] + shared[tid + 4usize]; }
    sync_cube();
    if tid < 2usize { shared[tid] = shared[tid] + shared[tid + 2usize]; }
    sync_cube();
    if tid < 1usize { shared[tid] = shared[tid] + shared[tid + 1usize]; }
    sync_cube();

    let var = shared[0usize] * inv_n;
    let one_f = f32::new(1.0_f32);
    let inv_std = one_f / (var + eps).sqrt();

    for c in range_stepped(tid, n, stride) {
        let gamma = tm_and_lora_params[c];
        let beta = tm_and_lora_params[n + c];
        let mr = tm_and_lora_params[2usize * n + c];
        let mk = tm_and_lora_params[3usize * n + c];
        let mv = tm_and_lora_params[4usize * n + c];

        let h1 = (x[c] - mean) * inv_std * gamma + beta;
        let prev = state_buf[tpx_off + c];

        x_rkv_and_dw[c] = h1 * mr + prev * (one_f - mr);
        x_rkv_and_dw[n + c] = h1 * mk + prev * (one_f - mk);
        x_rkv_and_dw[2usize * n + c] = h1 * mv + prev * (one_f - mv);
        if comptime!(has_dynamic_decay) {
            let mw = tm_and_lora_params[5usize * n + c];
            s_xw[c] = h1 * mw + prev * (one_f - mw);
        }
        state_buf[tpx_off + c] = h1;
    }

    if comptime!(has_dynamic_decay) {
        sync_cube();
        let n_r = rank as usize;
        let w1_off = 6usize * n;
        let b1_off = w1_off + n * n_r;
        let w2_off = b1_off + n_r;
        let b2_off = w2_off + n_r * n;

        for r in range_stepped(tid, n_r, stride) {
            let mut acc = if comptime!(has_b1) {
                tm_and_lora_params[b1_off + r]
            } else {
                f32::new(0.0_f32)
            };
            for i in 0..n {
                acc += s_xw[i] * tm_and_lora_params[w1_off + i * n_r + r];
            }
            s_h[r] = acc.tanh();
        }
        sync_cube();

        for c in range_stepped(tid, n, stride) {
            let mut acc = if comptime!(has_b2) {
                tm_and_lora_params[b2_off + c]
            } else {
                f32::new(0.0_f32)
            };
            for r in 0..n_r {
                acc += s_h[r] * tm_and_lora_params[w2_off + r * n + c];
            }
            x_rkv_and_dw[3usize * n + c] = acc;
        }
    }
}

/// Launches [`ln_time_mix_shift_rkv_and_lora_kernel`] in a single 1-cube GPU launch.
#[allow(clippy::too_many_arguments)]
pub fn launch_ln_time_mix_shift_rkv_and_lora_into(
    client: &GpuFastClient,
    x: GpuFastHandle,
    tm_and_lora_params: GpuFastHandle,
    tm_and_lora_params_len: usize,
    state_buf: GpuFastHandle,
    state_buf_len: usize,
    x_rkv_and_dw: GpuFastHandle,
    x_rkv_and_dw_len: usize,
    d_model: usize,
    rank: usize,
    time_prev_x_offset: usize,
    eps: f32,
    has_dynamic_decay: bool,
    has_b1: bool,
    has_b2: bool,
) {
    if d_model == 0 {
        return;
    }
    assert!(
        can_fuse_ln_tmix_shift_lora(d_model, has_dynamic_decay, rank),
        "ln_time_mix_shift_rkv_and_lora_kernel requires can_fuse_ln_tmix_shift_lora(d={d_model}, dyn={has_dynamic_decay}, r={rank})"
    );
    let shared_d_cap = if has_dynamic_decay {
        shared_fast_bucket(d_model)
    } else {
        1
    };
    let shared_r_cap = if has_dynamic_decay {
        shared_rank_bucket(rank)
    } else {
        1
    };
    ln_time_mix_shift_rkv_and_lora_kernel::launch(
        client,
        CubeCount::Static(1, 1, 1),
        CubeDim::new_1d(FAST_CUBE_DIM),
        unsafe { BufferArg::from_raw_parts(x, d_model) },
        unsafe { BufferArg::from_raw_parts(tm_and_lora_params, tm_and_lora_params_len.max(1)) },
        unsafe { BufferArg::from_raw_parts(state_buf, state_buf_len.max(1)) },
        unsafe { BufferArg::from_raw_parts(x_rkv_and_dw, x_rkv_and_dw_len.max(3 * d_model)) },
        d_model as u32,
        rank as u32,
        time_prev_x_offset as u32,
        eps,
        has_dynamic_decay,
        has_b1,
        has_b2,
        shared_d_cap,
        shared_r_cap,
    );
}

/// Fused Embedding Lookup + Reset Per-Layer Spike Counters + Layer 0 `ln1` + TimeMix Token-Shift
/// + optional Dynamic Decay LoRA in ONE 1-cube GPU launch (`6` bindings, `<= 14 KiB` shared mem).
#[cube(launch)]
#[allow(
    clippy::too_many_arguments,
    clippy::assign_op_pattern,
    clippy::collapsible_if
)]
pub fn embed_ln_time_mix_shift_rkv_and_lora_kernel(
    embed_weight: &[f32],
    x_out: &mut [f32],
    spike_meta: &mut [u32],
    tm_and_lora_params: &[f32],
    state_buf: &mut [f32],
    x_rkv_and_dw: &mut [f32],
    token_id: u32,
    d_model: u32,
    rank: u32,
    meta_offset: u32,
    meta_count: u32,
    time_prev_x_offset: u32,
    eps: f32,
    #[comptime] has_dynamic_decay: bool,
    #[comptime] has_b1: bool,
    #[comptime] has_b2: bool,
    #[comptime] shared_d_cap: usize,
    #[comptime] shared_r_cap: usize,
) {
    let mut shared = Shared::<[f32]>::new_slice(256usize);
    let mut s_xw = Shared::<[f32]>::new_slice(shared_d_cap);
    let mut s_h = Shared::<[f32]>::new_slice(shared_r_cap);

    let tid = UNIT_POS as usize;
    let stride = CUBE_DIM as usize;
    let n = d_model as usize;
    let m_off = meta_offset as usize;
    let m_cnt = meta_count as usize;
    let tok_base = (token_id as usize) * n;
    let tpx_off = time_prev_x_offset as usize;
    let inv_n = f32::new(1.0_f32) / f32::cast_from(d_model);

    for m in range_stepped(tid, m_cnt, stride) {
        spike_meta[m_off + m] = 0u32;
    }

    let mut local_sum = f32::new(0.0_f32);
    for c in range_stepped(tid, n, stride) {
        let v = embed_weight[tok_base + c];
        x_out[c] = v;
        local_sum += v;
    }
    shared[tid] = local_sum;
    sync_cube();
    if tid < 128usize { shared[tid] = shared[tid] + shared[tid + 128usize]; }
    sync_cube();
    if tid < 64usize { shared[tid] = shared[tid] + shared[tid + 64usize]; }
    sync_cube();
    if tid < 32usize { shared[tid] = shared[tid] + shared[tid + 32usize]; }
    sync_cube();
    if tid < 16usize { shared[tid] = shared[tid] + shared[tid + 16usize]; }
    sync_cube();
    if tid < 8usize { shared[tid] = shared[tid] + shared[tid + 8usize]; }
    sync_cube();
    if tid < 4usize { shared[tid] = shared[tid] + shared[tid + 4usize]; }
    sync_cube();
    if tid < 2usize { shared[tid] = shared[tid] + shared[tid + 2usize]; }
    sync_cube();
    if tid < 1usize { shared[tid] = shared[tid] + shared[tid + 1usize]; }
    sync_cube();

    let mean = shared[0usize] * inv_n;

    let mut local_sq = f32::new(0.0_f32);
    for c in range_stepped(tid, n, stride) {
        let diff = x_out[c] - mean;
        local_sq += diff * diff;
    }
    shared[tid] = local_sq;
    sync_cube();
    if tid < 128usize { shared[tid] = shared[tid] + shared[tid + 128usize]; }
    sync_cube();
    if tid < 64usize { shared[tid] = shared[tid] + shared[tid + 64usize]; }
    sync_cube();
    if tid < 32usize { shared[tid] = shared[tid] + shared[tid + 32usize]; }
    sync_cube();
    if tid < 16usize { shared[tid] = shared[tid] + shared[tid + 16usize]; }
    sync_cube();
    if tid < 8usize { shared[tid] = shared[tid] + shared[tid + 8usize]; }
    sync_cube();
    if tid < 4usize { shared[tid] = shared[tid] + shared[tid + 4usize]; }
    sync_cube();
    if tid < 2usize { shared[tid] = shared[tid] + shared[tid + 2usize]; }
    sync_cube();
    if tid < 1usize { shared[tid] = shared[tid] + shared[tid + 1usize]; }
    sync_cube();

    let var = shared[0usize] * inv_n;
    let one_f = f32::new(1.0_f32);
    let inv_std = one_f / (var + eps).sqrt();

    for c in range_stepped(tid, n, stride) {
        let gamma = tm_and_lora_params[c];
        let beta = tm_and_lora_params[n + c];
        let mr = tm_and_lora_params[2usize * n + c];
        let mk = tm_and_lora_params[3usize * n + c];
        let mv = tm_and_lora_params[4usize * n + c];

        let h1 = (x_out[c] - mean) * inv_std * gamma + beta;
        let prev = state_buf[tpx_off + c];

        x_rkv_and_dw[c] = h1 * mr + prev * (one_f - mr);
        x_rkv_and_dw[n + c] = h1 * mk + prev * (one_f - mk);
        x_rkv_and_dw[2usize * n + c] = h1 * mv + prev * (one_f - mv);
        if comptime!(has_dynamic_decay) {
            let mw = tm_and_lora_params[5usize * n + c];
            s_xw[c] = h1 * mw + prev * (one_f - mw);
        }
        state_buf[tpx_off + c] = h1;
    }

    if comptime!(has_dynamic_decay) {
        sync_cube();
        let n_r = rank as usize;
        let w1_off = 6usize * n;
        let b1_off = w1_off + n * n_r;
        let w2_off = b1_off + n_r;
        let b2_off = w2_off + n_r * n;

        for r in range_stepped(tid, n_r, stride) {
            let mut acc = if comptime!(has_b1) {
                tm_and_lora_params[b1_off + r]
            } else {
                f32::new(0.0_f32)
            };
            for i in 0..n {
                acc += s_xw[i] * tm_and_lora_params[w1_off + i * n_r + r];
            }
            s_h[r] = acc.tanh();
        }
        sync_cube();

        for c in range_stepped(tid, n, stride) {
            let mut acc = if comptime!(has_b2) {
                tm_and_lora_params[b2_off + c]
            } else {
                f32::new(0.0_f32)
            };
            for r in 0..n_r {
                acc += s_h[r] * tm_and_lora_params[w2_off + r * n + c];
            }
            x_rkv_and_dw[3usize * n + c] = acc;
        }
    }
}

/// Launches [`embed_ln_time_mix_shift_rkv_and_lora_kernel`] in a single 1-cube GPU launch.
#[allow(clippy::too_many_arguments)]
pub fn launch_embed_ln_time_mix_shift_rkv_and_lora_into(
    client: &GpuFastClient,
    embed_weight: GpuFastHandle,
    vocab_size: usize,
    x_out: GpuFastHandle,
    spike_meta: GpuFastHandle,
    spike_meta_len: usize,
    tm_and_lora_params: GpuFastHandle,
    tm_and_lora_params_len: usize,
    state_buf: GpuFastHandle,
    state_buf_len: usize,
    x_rkv_and_dw: GpuFastHandle,
    x_rkv_and_dw_len: usize,
    token_id: usize,
    d_model: usize,
    rank: usize,
    meta_offset: usize,
    meta_count: usize,
    time_prev_x_offset: usize,
    eps: f32,
    has_dynamic_decay: bool,
    has_b1: bool,
    has_b2: bool,
) {
    assert!(token_id < vocab_size);
    if d_model == 0 {
        return;
    }
    assert!(
        can_fuse_ln_tmix_shift_lora(d_model, has_dynamic_decay, rank),
        "embed_ln_time_mix_shift_rkv_and_lora_kernel requires can_fuse_ln_tmix_shift_lora(d={d_model}, dyn={has_dynamic_decay}, r={rank})"
    );
    let shared_d_cap = if has_dynamic_decay {
        shared_fast_bucket(d_model)
    } else {
        1
    };
    let shared_r_cap = if has_dynamic_decay {
        shared_rank_bucket(rank)
    } else {
        1
    };
    embed_ln_time_mix_shift_rkv_and_lora_kernel::launch(
        client,
        CubeCount::Static(1, 1, 1),
        CubeDim::new_1d(FAST_CUBE_DIM),
        unsafe { BufferArg::from_raw_parts(embed_weight, (vocab_size * d_model).max(1)) },
        unsafe { BufferArg::from_raw_parts(x_out, d_model) },
        unsafe { BufferArg::from_raw_parts(spike_meta, spike_meta_len.max(1)) },
        unsafe { BufferArg::from_raw_parts(tm_and_lora_params, tm_and_lora_params_len.max(1)) },
        unsafe { BufferArg::from_raw_parts(state_buf, state_buf_len.max(1)) },
        unsafe { BufferArg::from_raw_parts(x_rkv_and_dw, x_rkv_and_dw_len.max(3 * d_model)) },
        token_id as u32,
        d_model as u32,
        rank as u32,
        meta_offset as u32,
        meta_count as u32,
        time_prev_x_offset as u32,
        eps,
        has_dynamic_decay,
        has_b1,
        has_b2,
        shared_d_cap,
        shared_r_cap,
    );
}

/// Fused FP32 `ln2` LayerNorm + ChannelMix Token-Shift writing `xk` (`[0..d]`) and `xr` (`[d..2*d]`)
/// into a single packed `x_kr [2 * d_model]` buffer + in-place `channel_prev_x` update (`4` bindings).
#[cube(launch)]
#[allow(clippy::too_many_arguments, clippy::assign_op_pattern)]
pub fn ln_and_chan_mix_shift_kr_kernel(
    x: &[f32],
    cm_params_1d: &[f32],
    state_buf: &mut [f32],
    x_kr: &mut [f32],
    d_model: u32,
    chan_prev_x_offset: u32,
    eps: f32,
) {
    let mut shared = Shared::<[f32]>::new_slice(256usize);

    let tid = UNIT_POS as usize;
    let stride = CUBE_DIM as usize;
    let n = d_model as usize;
    let cpx_off = chan_prev_x_offset as usize;
    let inv_n = f32::new(1.0_f32) / f32::cast_from(d_model);

    let mut local_sum = f32::new(0.0_f32);
    for c in range_stepped(tid, n, stride) {
        local_sum += x[c];
    }
    shared[tid] = local_sum;
    sync_cube();
    if tid < 128usize { shared[tid] = shared[tid] + shared[tid + 128usize]; }
    sync_cube();
    if tid < 64usize { shared[tid] = shared[tid] + shared[tid + 64usize]; }
    sync_cube();
    if tid < 32usize { shared[tid] = shared[tid] + shared[tid + 32usize]; }
    sync_cube();
    if tid < 16usize { shared[tid] = shared[tid] + shared[tid + 16usize]; }
    sync_cube();
    if tid < 8usize { shared[tid] = shared[tid] + shared[tid + 8usize]; }
    sync_cube();
    if tid < 4usize { shared[tid] = shared[tid] + shared[tid + 4usize]; }
    sync_cube();
    if tid < 2usize { shared[tid] = shared[tid] + shared[tid + 2usize]; }
    sync_cube();
    if tid < 1usize { shared[tid] = shared[tid] + shared[tid + 1usize]; }
    sync_cube();

    let mean = shared[0usize] * inv_n;

    let mut local_sq = f32::new(0.0_f32);
    for c in range_stepped(tid, n, stride) {
        let diff = x[c] - mean;
        local_sq += diff * diff;
    }
    shared[tid] = local_sq;
    sync_cube();
    if tid < 128usize { shared[tid] = shared[tid] + shared[tid + 128usize]; }
    sync_cube();
    if tid < 64usize { shared[tid] = shared[tid] + shared[tid + 64usize]; }
    sync_cube();
    if tid < 32usize { shared[tid] = shared[tid] + shared[tid + 32usize]; }
    sync_cube();
    if tid < 16usize { shared[tid] = shared[tid] + shared[tid + 16usize]; }
    sync_cube();
    if tid < 8usize { shared[tid] = shared[tid] + shared[tid + 8usize]; }
    sync_cube();
    if tid < 4usize { shared[tid] = shared[tid] + shared[tid + 4usize]; }
    sync_cube();
    if tid < 2usize { shared[tid] = shared[tid] + shared[tid + 2usize]; }
    sync_cube();
    if tid < 1usize { shared[tid] = shared[tid] + shared[tid + 1usize]; }
    sync_cube();

    let var = shared[0usize] * inv_n;
    let one_f = f32::new(1.0_f32);
    let inv_std = one_f / (var + eps).sqrt();

    for c in range_stepped(tid, n, stride) {
        let gamma = cm_params_1d[c];
        let beta = cm_params_1d[n + c];
        let mk = cm_params_1d[2usize * n + c];
        let mr = cm_params_1d[3usize * n + c];

        let h2 = (x[c] - mean) * inv_std * gamma + beta;
        let prev = state_buf[cpx_off + c];

        x_kr[c] = h2 * mk + prev * (one_f - mk);
        x_kr[n + c] = h2 * mr + prev * (one_f - mr);
        state_buf[cpx_off + c] = h2;
    }
}

/// Launches [`ln_and_chan_mix_shift_kr_kernel`] on GPU.
#[allow(clippy::too_many_arguments)]
pub fn launch_ln_and_chan_mix_shift_kr_into(
    client: &GpuFastClient,
    x: GpuFastHandle,
    cm_params_1d: GpuFastHandle,
    state_buf: GpuFastHandle,
    state_buf_len: usize,
    x_kr: GpuFastHandle,
    d_model: usize,
    chan_prev_x_offset: usize,
    eps: f32,
) {
    if d_model == 0 {
        return;
    }
    ln_and_chan_mix_shift_kr_kernel::launch(
        client,
        CubeCount::Static(1, 1, 1),
        CubeDim::new_1d(FAST_CUBE_DIM),
        unsafe { BufferArg::from_raw_parts(x, d_model) },
        unsafe { BufferArg::from_raw_parts(cm_params_1d, (4 * d_model).max(1)) },
        unsafe { BufferArg::from_raw_parts(state_buf, state_buf_len.max(1)) },
        unsafe { BufferArg::from_raw_parts(x_kr, (2 * d_model).max(1)) },
        d_model as u32,
        chan_prev_x_offset as u32,
        eps,
    );
}

/// CPU simulation counterpart of [`int8_bitlinear_kr_fused_kernel`] operating on the exact
/// concatenated `[k_pack (in_words * d_ffn), r_pack (in_words * d_model)]` 2-bit weight buffer
/// and packed `x_kr = [xk (d_model), xr (d_model)]` input vector.
#[allow(clippy::too_many_arguments)]
pub fn int8_bitlinear_kr_fused_into_cpu(
    x_kr: &[f32],
    packed_weights_kr: &[u32],
    d_model: usize,
    d_ffn: usize,
    in_words_per_out: usize,
    gamma_k: f32,
    gamma_r: f32,
    k_ffn_out: &mut [f32],
    r_ch_out: &mut [f32],
    x_q_scratch: &mut [i32],
) {
    assert_eq!(x_kr.len(), 2 * d_model);
    assert_eq!(in_words_per_out, d_model.div_ceil(16));
    assert_eq!(packed_weights_kr.len(), in_words_per_out * (d_ffn + d_model));
    let k_words = in_words_per_out * d_ffn;
    int8_bitlinear_2bit_gemv_into_cpu(
        &x_kr[..d_model],
        &packed_weights_kr[..k_words],
        d_model,
        d_ffn,
        in_words_per_out,
        gamma_k,
        k_ffn_out,
        x_q_scratch,
    );
    int8_bitlinear_2bit_gemv_into_cpu(
        &x_kr[d_model..2 * d_model],
        &packed_weights_kr[k_words..],
        d_model,
        d_model,
        in_words_per_out,
        gamma_r,
        r_ch_out,
        x_q_scratch,
    );
}

/// Fused ChannelMix `k_proj` (`[d_model -> d_ffn]`) + `r_proj` (`[d_model -> d_model]`) 2-bit
/// `Int8BitLinear` kernel using a 1D grid of `cubes_k + cubes_r` cubes (**zero idle cubes**!),
/// supporting arbitrary variable `d_ffn_per_layer` and `CmixKPruneConfig` (which prunes only
/// `x_kr[0..d_model]` before launch while leaving `x_kr[d_model..2*d_model]` untouched).
///
/// Saves **1 kernel launch per layer** (`22` launches/token on 500M) and executes `k_proj` and
/// `r_proj` concurrently across SMs (`4` storage buffer bindings, `<= 13 KiB` shared memory).
#[cube(launch)]
#[allow(clippy::too_many_arguments)]
pub fn int8_bitlinear_kr_fused_kernel(
    x_kr: &[f32],
    packed_weights_kr: &[u32],
    k_ffn_out: &mut [f32],
    r_ch_out: &mut [f32],
    d_model: u32,
    d_ffn: u32,
    in_words_per_out: u32,
    cubes_k: u32,
    gamma_k: f32,
    gamma_r: f32,
    #[comptime] shared_capacity: usize,
) {
    let mut s_max = Shared::<[f32]>::new_slice(256usize);
    let mut shared_x_q = Shared::<[i32]>::new_slice(shared_capacity);

    let tid = UNIT_POS as usize;
    let stride = CUBE_DIM as usize;
    let cube_id = CUBE_POS_X as usize;
    let n_cubes_k = cubes_k as usize;
    let is_r = cube_id >= n_cubes_k;

    let n_in = d_model as usize;
    let n_ffn = d_ffn as usize;
    let in_words = in_words_per_out as usize;
    let padded_in = in_words * 16usize;
    let x_base = select(is_r, n_in, 0usize);

    let mut local_max = f32::new(0.0_f32);
    for idx in range_stepped(tid, n_in, stride) {
        let a = x_kr[x_base + idx].abs();
        local_max = select(a > local_max, a, local_max);
    }
    s_max[tid] = local_max;
    sync_cube();
    if tid < 128usize {
        let a = s_max[tid];
        let b = s_max[tid + 128usize];
        s_max[tid] = select(b > a, b, a);
    }
    sync_cube();
    if tid < 64usize {
        let a = s_max[tid];
        let b = s_max[tid + 64usize];
        s_max[tid] = select(b > a, b, a);
    }
    sync_cube();
    if tid < 32usize {
        let a = s_max[tid];
        let b = s_max[tid + 32usize];
        s_max[tid] = select(b > a, b, a);
    }
    sync_cube();
    if tid < 16usize {
        let a = s_max[tid];
        let b = s_max[tid + 16usize];
        s_max[tid] = select(b > a, b, a);
    }
    sync_cube();
    if tid < 8usize {
        let a = s_max[tid];
        let b = s_max[tid + 8usize];
        s_max[tid] = select(b > a, b, a);
    }
    sync_cube();
    if tid < 4usize {
        let a = s_max[tid];
        let b = s_max[tid + 4usize];
        s_max[tid] = select(b > a, b, a);
    }
    sync_cube();
    if tid < 2usize {
        let a = s_max[tid];
        let b = s_max[tid + 2usize];
        s_max[tid] = select(b > a, b, a);
    }
    sync_cube();
    if tid < 1usize {
        let a = s_max[tid];
        let b = s_max[tid + 1usize];
        s_max[tid] = select(b > a, b, a);
    }
    sync_cube();

    let eps = f32::new(1e-5_f32);
    let qmax = f32::new(127.0_f32);
    let neg_qmax = f32::new(-127.0_f32);
    let raw_max = s_max[0usize];
    let alpha = select(raw_max > eps, raw_max, eps);
    let inv_alpha = qmax / alpha;

    for idx in range_stepped(tid, padded_in, stride) {
        if idx < n_in {
            let qf = round_ties_even_cube(x_kr[x_base + idx] * inv_alpha).clamp(neg_qmax, qmax);
            shared_x_q[idx] = i32::cast_from(qf);
        } else {
            shared_x_q[idx] = i32::new(0);
        }
    }
    sync_cube();

    let local_cube = if is_r {
        cube_id - n_cubes_k
    } else {
        cube_id
    };
    let j = local_cube * stride + tid;
    let n_out = select(is_r, n_in, n_ffn);
    if j >= n_out {
        terminate!();
    }

    let w_base = select(is_r, in_words * n_ffn, 0usize);
    let mut acc = i32::new(0);
    for iw in 0..in_words {
        let word = packed_weights_kr[w_base + iw * n_out + j];
        if word != 0u32 {
            let i_base = iw * 16usize;
            #[unroll]
            for lane in 0..16usize {
                let shift = u32::cast_from(lane * 2usize);
                let code = (word >> shift) & 3u32;
                let xv = shared_x_q[i_base + lane];
                acc += select((code & 1u32) != 0u32, xv, i32::new(0))
                    - select((code & 2u32) != 0u32, xv, i32::new(0));
            }
        }
    }

    let gamma = select(is_r, gamma_r, gamma_k);
    let out_val = f32::cast_from(acc) * ((alpha / qmax) * gamma);
    if is_r {
        r_ch_out[j] = out_val;
    } else {
        k_ffn_out[j] = out_val;
    }
}

/// Launches [`int8_bitlinear_kr_fused_kernel`] when `in_words_per_out * 16 <= MAX_SHARED_FAST_DIM`.
#[allow(clippy::too_many_arguments)]
pub fn launch_int8_bitlinear_kr_fused_into(
    client: &GpuFastClient,
    x_kr: GpuFastHandle,
    packed_weights_kr: GpuFastHandle,
    k_ffn_out: GpuFastHandle,
    k_ffn_buf_len: usize,
    r_ch_out: GpuFastHandle,
    d_model: usize,
    d_ffn: usize,
    in_words_per_out: usize,
    gamma_k: f32,
    gamma_r: f32,
) {
    assert_eq!(in_words_per_out, d_model.div_ceil(16));
    if d_model == 0 || d_ffn == 0 {
        return;
    }
    let padded_in = in_words_per_out * 16;
    assert!(
        padded_in <= MAX_SHARED_FAST_DIM,
        "launch_int8_bitlinear_kr_fused_into requires padded_in ({padded_in}) <= {MAX_SHARED_FAST_DIM}"
    );
    let cubes_k = d_ffn.div_ceil(FAST_CUBE_DIM as usize) as u32;
    let cubes_r = d_model.div_ceil(FAST_CUBE_DIM as usize) as u32;
    let total_cubes = cubes_k + cubes_r;
    let shared_cap = shared_fast_bucket(padded_in);

    int8_bitlinear_kr_fused_kernel::launch(
        client,
        CubeCount::Static(total_cubes, 1, 1),
        CubeDim::new_1d(FAST_CUBE_DIM),
        unsafe { BufferArg::from_raw_parts(x_kr, (2 * d_model).max(1)) },
        unsafe {
            BufferArg::from_raw_parts(
                packed_weights_kr,
                (in_words_per_out * (d_ffn + d_model)).max(1),
            )
        },
        unsafe { BufferArg::from_raw_parts(k_ffn_out, k_ffn_buf_len.max(d_ffn)) },
        unsafe { BufferArg::from_raw_parts(r_ch_out, d_model) },
        d_model as u32,
        d_ffn as u32,
        in_words_per_out as u32,
        cubes_k,
        gamma_k,
        gamma_r,
        shared_cap,
    );
}

/// Fused TimeMix `o_proj` (`SpikeBitLinear` event-driven 2-bit GEMV + receptance sigmoid gate +
/// in-place residual add `x`) + `ln2` LayerNorm + ChannelMix Token-Shift (`x_kr [xk, xr]`) +
/// in-place `state_buf[chan_prev_x]` update in ONE 1-cube GPU launch (`d_model <= 3072`).
///
/// Uses `8` storage buffer bindings (exact Vulkan cap) and `9 KiB` shared memory (`< 16 KiB`),
/// saving **1 kernel launch per layer** (`22` launches/token on 500M).
#[cube(launch)]
#[allow(
    clippy::too_many_arguments,
    clippy::manual_div_ceil,
    clippy::collapsible_if,
    clippy::assign_op_pattern
)]
pub fn spike_bitlinear_gated_residual_and_ln_cmix_shift_kernel(
    active_idx_and_counts: &[u32],
    active_val: &[i32],
    packed_weights: &[u32],
    r_raw: &[f32],
    x: &mut [f32],
    cm_params_1d: &[f32],
    state_buf: &mut [f32],
    x_kr: &mut [f32],
    d_model: u32,
    out_words_per_in: u32,
    count_offset: u32,
    idx_offset: u32,
    r_offset: u32,
    chan_prev_x_offset: u32,
    gamma_proj: f32,
    eps: f32,
    #[comptime] shared_cap: usize,
    #[comptime] num_quads_per_thread: usize,
) {
    let mut s_idx = Shared::<[u32]>::new_slice(shared_cap);
    let mut s_val = Shared::<[i32]>::new_slice(shared_cap);
    let mut shared = Shared::<[f32]>::new_slice(256usize);

    let tid = UNIT_POS as usize;
    let stride = CUBE_DIM as usize;
    let n = d_model as usize;
    let out_words = out_words_per_in as usize;

    let quad0 = tid;
    let j0 = quad0 * 4usize;
    let valid0 = j0 < n;
    let ow0 = quad0 >> 2usize;
    let byte_shift = u32::cast_from((quad0 & 3usize) * 8usize);

    let j1 = (tid + 256usize) * 4usize;
    let valid1 = j1 < n;
    let ow1 = ow0 + 64usize;

    let j2 = (tid + 512usize) * 4usize;
    let valid2 = j2 < n;
    let ow2 = ow0 + 128usize;

    let k_total = active_idx_and_counts[count_offset as usize] as usize;
    let num_tiles = (k_total + shared_cap - 1usize) / shared_cap;

    let mut a0_0 = i32::new(0);
    let mut a0_1 = i32::new(0);
    let mut a0_2 = i32::new(0);
    let mut a0_3 = i32::new(0);

    let mut a1_0 = i32::new(0);
    let mut a1_1 = i32::new(0);
    let mut a1_2 = i32::new(0);
    let mut a1_3 = i32::new(0);

    let mut a2_0 = i32::new(0);
    let mut a2_1 = i32::new(0);
    let mut a2_2 = i32::new(0);
    let mut a2_3 = i32::new(0);

    for tile in 0..num_tiles {
        let tile_start = tile * shared_cap;
        let rem = k_total - tile_start;
        let tile_len = select(rem < shared_cap, rem, shared_cap);

        for local in range_stepped(tid, tile_len, stride) {
            s_idx[local] = active_idx_and_counts[idx_offset as usize + tile_start + local];
            s_val[local] = active_val[tile_start + local];
        }
        sync_cube();

        for local in 0..tile_len {
            let col = s_idx[local] as usize;
            let val = s_val[local];
            let col_base = col * out_words;

            if valid0 {
                let pb = (packed_weights[col_base + ow0] >> byte_shift) & 0xFFu32;
                if pb != 0u32 {
                    let c0 = pb & 3u32;
                    let c1 = (pb >> 2u32) & 3u32;
                    let c2 = (pb >> 4u32) & 3u32;
                    let c3 = (pb >> 6u32) & 3u32;
                    a0_0 += select((c0 & 1u32) != 0u32, val, i32::new(0))
                        - select((c0 & 2u32) != 0u32, val, i32::new(0));
                    a0_1 += select((c1 & 1u32) != 0u32, val, i32::new(0))
                        - select((c1 & 2u32) != 0u32, val, i32::new(0));
                    a0_2 += select((c2 & 1u32) != 0u32, val, i32::new(0))
                        - select((c2 & 2u32) != 0u32, val, i32::new(0));
                    a0_3 += select((c3 & 1u32) != 0u32, val, i32::new(0))
                        - select((c3 & 2u32) != 0u32, val, i32::new(0));
                }
            }
            if comptime!(num_quads_per_thread >= 2) {
                if valid1 {
                    let pb = (packed_weights[col_base + ow1] >> byte_shift) & 0xFFu32;
                    if pb != 0u32 {
                        let c0 = pb & 3u32;
                        let c1 = (pb >> 2u32) & 3u32;
                        let c2 = (pb >> 4u32) & 3u32;
                        let c3 = (pb >> 6u32) & 3u32;
                        a1_0 += select((c0 & 1u32) != 0u32, val, i32::new(0))
                            - select((c0 & 2u32) != 0u32, val, i32::new(0));
                        a1_1 += select((c1 & 1u32) != 0u32, val, i32::new(0))
                            - select((c1 & 2u32) != 0u32, val, i32::new(0));
                        a1_2 += select((c2 & 1u32) != 0u32, val, i32::new(0))
                            - select((c2 & 2u32) != 0u32, val, i32::new(0));
                        a1_3 += select((c3 & 1u32) != 0u32, val, i32::new(0))
                            - select((c3 & 2u32) != 0u32, val, i32::new(0));
                    }
                }
            }
            if comptime!(num_quads_per_thread >= 3) {
                if valid2 {
                    let pb = (packed_weights[col_base + ow2] >> byte_shift) & 0xFFu32;
                    if pb != 0u32 {
                        let c0 = pb & 3u32;
                        let c1 = (pb >> 2u32) & 3u32;
                        let c2 = (pb >> 4u32) & 3u32;
                        let c3 = (pb >> 6u32) & 3u32;
                        a2_0 += select((c0 & 1u32) != 0u32, val, i32::new(0))
                            - select((c0 & 2u32) != 0u32, val, i32::new(0));
                        a2_1 += select((c1 & 1u32) != 0u32, val, i32::new(0))
                            - select((c1 & 2u32) != 0u32, val, i32::new(0));
                        a2_2 += select((c2 & 1u32) != 0u32, val, i32::new(0))
                            - select((c2 & 2u32) != 0u32, val, i32::new(0));
                        a2_3 += select((c3 & 1u32) != 0u32, val, i32::new(0))
                            - select((c3 & 2u32) != 0u32, val, i32::new(0));
                    }
                }
            }
        }
        sync_cube();
    }

    let one_f = f32::new(1.0_f32);
    let zero_f = f32::new(0.0_f32);
    let r_off = r_offset as usize;

    if valid0 {
        x[j0] += (one_f / (one_f + (zero_f - r_raw[r_off + j0]).exp()))
            * (f32::cast_from(a0_0) * gamma_proj);
        if j0 + 1usize < n {
            x[j0 + 1usize] += (one_f / (one_f + (zero_f - r_raw[r_off + j0 + 1usize]).exp()))
                * (f32::cast_from(a0_1) * gamma_proj);
        }
        if j0 + 2usize < n {
            x[j0 + 2usize] += (one_f / (one_f + (zero_f - r_raw[r_off + j0 + 2usize]).exp()))
                * (f32::cast_from(a0_2) * gamma_proj);
        }
        if j0 + 3usize < n {
            x[j0 + 3usize] += (one_f / (one_f + (zero_f - r_raw[r_off + j0 + 3usize]).exp()))
                * (f32::cast_from(a0_3) * gamma_proj);
        }
    }
    if comptime!(num_quads_per_thread >= 2) {
        if valid1 {
            x[j1] += (one_f / (one_f + (zero_f - r_raw[r_off + j1]).exp()))
                * (f32::cast_from(a1_0) * gamma_proj);
            if j1 + 1usize < n {
                x[j1 + 1usize] += (one_f / (one_f + (zero_f - r_raw[r_off + j1 + 1usize]).exp()))
                    * (f32::cast_from(a1_1) * gamma_proj);
            }
            if j1 + 2usize < n {
                x[j1 + 2usize] += (one_f / (one_f + (zero_f - r_raw[r_off + j1 + 2usize]).exp()))
                    * (f32::cast_from(a1_2) * gamma_proj);
            }
            if j1 + 3usize < n {
                x[j1 + 3usize] += (one_f / (one_f + (zero_f - r_raw[r_off + j1 + 3usize]).exp()))
                    * (f32::cast_from(a1_3) * gamma_proj);
            }
        }
    }
    if comptime!(num_quads_per_thread >= 3) {
        if valid2 {
            x[j2] += (one_f / (one_f + (zero_f - r_raw[r_off + j2]).exp()))
                * (f32::cast_from(a2_0) * gamma_proj);
            if j2 + 1usize < n {
                x[j2 + 1usize] += (one_f / (one_f + (zero_f - r_raw[r_off + j2 + 1usize]).exp()))
                    * (f32::cast_from(a2_1) * gamma_proj);
            }
            if j2 + 2usize < n {
                x[j2 + 2usize] += (one_f / (one_f + (zero_f - r_raw[r_off + j2 + 2usize]).exp()))
                    * (f32::cast_from(a2_2) * gamma_proj);
            }
            if j2 + 3usize < n {
                x[j2 + 3usize] += (one_f / (one_f + (zero_f - r_raw[r_off + j2 + 3usize]).exp()))
                    * (f32::cast_from(a2_3) * gamma_proj);
            }
        }
    }
    sync_cube();

    // Phase 2: Exact FP32 ln2 + ChannelMix token-shift into packed x_kr [xk, xr]
    let inv_n = one_f / f32::cast_from(d_model);
    let cpx_off = chan_prev_x_offset as usize;

    let mut local_sum = zero_f;
    for c in range_stepped(tid, n, stride) {
        local_sum += x[c];
    }
    shared[tid] = local_sum;
    sync_cube();
    if tid < 128usize { shared[tid] = shared[tid] + shared[tid + 128usize]; }
    sync_cube();
    if tid < 64usize { shared[tid] = shared[tid] + shared[tid + 64usize]; }
    sync_cube();
    if tid < 32usize { shared[tid] = shared[tid] + shared[tid + 32usize]; }
    sync_cube();
    if tid < 16usize { shared[tid] = shared[tid] + shared[tid + 16usize]; }
    sync_cube();
    if tid < 8usize { shared[tid] = shared[tid] + shared[tid + 8usize]; }
    sync_cube();
    if tid < 4usize { shared[tid] = shared[tid] + shared[tid + 4usize]; }
    sync_cube();
    if tid < 2usize { shared[tid] = shared[tid] + shared[tid + 2usize]; }
    sync_cube();
    if tid < 1usize { shared[tid] = shared[tid] + shared[tid + 1usize]; }
    sync_cube();

    let mean = shared[0usize] * inv_n;

    let mut local_sq = zero_f;
    for c in range_stepped(tid, n, stride) {
        let diff = x[c] - mean;
        local_sq += diff * diff;
    }
    shared[tid] = local_sq;
    sync_cube();
    if tid < 128usize { shared[tid] = shared[tid] + shared[tid + 128usize]; }
    sync_cube();
    if tid < 64usize { shared[tid] = shared[tid] + shared[tid + 64usize]; }
    sync_cube();
    if tid < 32usize { shared[tid] = shared[tid] + shared[tid + 32usize]; }
    sync_cube();
    if tid < 16usize { shared[tid] = shared[tid] + shared[tid + 16usize]; }
    sync_cube();
    if tid < 8usize { shared[tid] = shared[tid] + shared[tid + 8usize]; }
    sync_cube();
    if tid < 4usize { shared[tid] = shared[tid] + shared[tid + 4usize]; }
    sync_cube();
    if tid < 2usize { shared[tid] = shared[tid] + shared[tid + 2usize]; }
    sync_cube();
    if tid < 1usize { shared[tid] = shared[tid] + shared[tid + 1usize]; }
    sync_cube();

    let var = shared[0usize] * inv_n;
    let inv_std = one_f / (var + eps).sqrt();

    for c in range_stepped(tid, n, stride) {
        let ln_g = cm_params_1d[c];
        let ln_b = cm_params_1d[n + c];
        let mk = cm_params_1d[2usize * n + c];
        let mr = cm_params_1d[3usize * n + c];

        let h2 = (x[c] - mean) * inv_std * ln_g + ln_b;
        let prev = state_buf[cpx_off + c];

        x_kr[c] = h2 * mk + prev * (one_f - mk);
        x_kr[n + c] = h2 * mr + prev * (one_f - mr);
        state_buf[cpx_off + c] = h2;
    }
}

/// Launches [`spike_bitlinear_gated_residual_and_ln_cmix_shift_kernel`] (`d_model <= 3072`).
#[allow(clippy::too_many_arguments)]
pub fn launch_spike_bitlinear_gated_residual_and_ln_cmix_shift_into(
    client: &GpuFastClient,
    active_idx_and_counts: GpuFastHandle,
    idx_buf_len: usize,
    active_val: GpuFastHandle,
    val_buf_len: usize,
    packed_weights: GpuFastHandle,
    r_raw: GpuFastHandle,
    r_raw_len: usize,
    x: GpuFastHandle,
    cm_params_1d: GpuFastHandle,
    state_buf: GpuFastHandle,
    state_buf_len: usize,
    x_kr: GpuFastHandle,
    d_in: usize,
    d_model: usize,
    out_words_per_in: usize,
    count_offset: usize,
    idx_offset: usize,
    r_offset: usize,
    chan_prev_x_offset: usize,
    gamma_proj: f32,
    eps: f32,
) {
    assert_eq!(out_words_per_in, d_model.div_ceil(16));
    assert!(
        d_model <= MAX_SHARED_FAST_DIM,
        "fused o_proj + ln2_cmix_shift requires d_model ({d_model}) <= {MAX_SHARED_FAST_DIM}"
    );
    if d_model == 0 {
        return;
    }
    let num_quads = fused_quads_per_thread(d_model);
    spike_bitlinear_gated_residual_and_ln_cmix_shift_kernel::launch(
        client,
        CubeCount::Static(1, 1, 1),
        CubeDim::new_1d(FAST_CUBE_DIM),
        unsafe { BufferArg::from_raw_parts(active_idx_and_counts, idx_buf_len.max(1)) },
        unsafe { BufferArg::from_raw_parts(active_val, val_buf_len.max(1)) },
        unsafe { BufferArg::from_raw_parts(packed_weights, (d_in * out_words_per_in).max(1)) },
        unsafe { BufferArg::from_raw_parts(r_raw, r_raw_len.max(1)) },
        unsafe { BufferArg::from_raw_parts(x, d_model) },
        unsafe { BufferArg::from_raw_parts(cm_params_1d, (4 * d_model).max(1)) },
        unsafe { BufferArg::from_raw_parts(state_buf, state_buf_len.max(1)) },
        unsafe { BufferArg::from_raw_parts(x_kr, (2 * d_model).max(1)) },
        d_model as u32,
        out_words_per_in as u32,
        count_offset as u32,
        idx_offset as u32,
        r_offset as u32,
        chan_prev_x_offset as u32,
        gamma_proj,
        eps,
        MAX_SHARED_ACTIVE_SPIKES,
        num_quads,
    );
}

/// Fused ChannelMix `v_proj` (`SpikeBitLinear` event-driven 2-bit GEMV + receptance sigmoid gate +
/// in-place residual add `x`) + NEXT layer's `ln1` + TimeMix Token-Shift (`xr, xk, xv`) +
/// in-place `state_buf[next_time_prev_x]` update + optional Dynamic Decay LoRA (`delta_w`) in ONE
/// 1-cube GPU launch (`8` storage buffer bindings, `<= 15.5 KiB` shared memory).
///
/// Saves **2 kernel launches per layer** (`42` launches/token across layers `0..20` on 500M).
#[cube(launch)]
#[allow(
    clippy::too_many_arguments,
    clippy::manual_div_ceil,
    clippy::collapsible_if,
    clippy::assign_op_pattern
)]
pub fn spike_bitlinear_gated_residual_and_ln_tmix_shift_lora_kernel(
    active_idx_and_counts: &[u32],
    active_val: &[i32],
    packed_weights: &[u32],
    r_raw: &[f32],
    x: &mut [f32],
    next_tm_and_lora_params: &[f32],
    state_buf: &mut [f32],
    x_rkv_and_dw: &mut [f32],
    d_model: u32,
    rank: u32,
    out_words_per_in: u32,
    count_offset: u32,
    idx_offset: u32,
    next_time_prev_x_offset: u32,
    gamma_proj: f32,
    eps: f32,
    #[comptime] has_dynamic_decay: bool,
    #[comptime] has_b1: bool,
    #[comptime] has_b2: bool,
    #[comptime] spike_shared_cap: usize,
    #[comptime] shared_d_cap: usize,
    #[comptime] shared_r_cap: usize,
    #[comptime] num_quads_per_thread: usize,
) {
    let mut s_idx = Shared::<[u32]>::new_slice(spike_shared_cap);
    let mut s_val = Shared::<[i32]>::new_slice(spike_shared_cap);
    let mut shared = Shared::<[f32]>::new_slice(256usize);
    let mut s_xw = Shared::<[f32]>::new_slice(shared_d_cap);
    let mut s_h = Shared::<[f32]>::new_slice(shared_r_cap);

    let tid = UNIT_POS as usize;
    let stride = CUBE_DIM as usize;
    let n = d_model as usize;
    let out_words = out_words_per_in as usize;

    let quad0 = tid;
    let j0 = quad0 * 4usize;
    let valid0 = j0 < n;
    let ow0 = quad0 >> 2usize;
    let byte_shift = u32::cast_from((quad0 & 3usize) * 8usize);

    let j1 = (tid + 256usize) * 4usize;
    let valid1 = j1 < n;
    let ow1 = ow0 + 64usize;

    let j2 = (tid + 512usize) * 4usize;
    let valid2 = j2 < n;
    let ow2 = ow0 + 128usize;

    let k_total = active_idx_and_counts[count_offset as usize] as usize;
    let num_tiles = (k_total + spike_shared_cap - 1usize) / spike_shared_cap;

    let mut a0_0 = i32::new(0);
    let mut a0_1 = i32::new(0);
    let mut a0_2 = i32::new(0);
    let mut a0_3 = i32::new(0);

    let mut a1_0 = i32::new(0);
    let mut a1_1 = i32::new(0);
    let mut a1_2 = i32::new(0);
    let mut a1_3 = i32::new(0);

    let mut a2_0 = i32::new(0);
    let mut a2_1 = i32::new(0);
    let mut a2_2 = i32::new(0);
    let mut a2_3 = i32::new(0);

    for tile in 0..num_tiles {
        let tile_start = tile * spike_shared_cap;
        let rem = k_total - tile_start;
        let tile_len = select(rem < spike_shared_cap, rem, spike_shared_cap);

        for local in range_stepped(tid, tile_len, stride) {
            s_idx[local] = active_idx_and_counts[idx_offset as usize + tile_start + local];
            s_val[local] = active_val[tile_start + local];
        }
        sync_cube();

        for local in 0..tile_len {
            let col = s_idx[local] as usize;
            let val = s_val[local];
            let col_base = col * out_words;

            if valid0 {
                let pb = (packed_weights[col_base + ow0] >> byte_shift) & 0xFFu32;
                if pb != 0u32 {
                    let c0 = pb & 3u32;
                    let c1 = (pb >> 2u32) & 3u32;
                    let c2 = (pb >> 4u32) & 3u32;
                    let c3 = (pb >> 6u32) & 3u32;
                    a0_0 += select((c0 & 1u32) != 0u32, val, i32::new(0))
                        - select((c0 & 2u32) != 0u32, val, i32::new(0));
                    a0_1 += select((c1 & 1u32) != 0u32, val, i32::new(0))
                        - select((c1 & 2u32) != 0u32, val, i32::new(0));
                    a0_2 += select((c2 & 1u32) != 0u32, val, i32::new(0))
                        - select((c2 & 2u32) != 0u32, val, i32::new(0));
                    a0_3 += select((c3 & 1u32) != 0u32, val, i32::new(0))
                        - select((c3 & 2u32) != 0u32, val, i32::new(0));
                }
            }
            if comptime!(num_quads_per_thread >= 2) {
                if valid1 {
                    let pb = (packed_weights[col_base + ow1] >> byte_shift) & 0xFFu32;
                    if pb != 0u32 {
                        let c0 = pb & 3u32;
                        let c1 = (pb >> 2u32) & 3u32;
                        let c2 = (pb >> 4u32) & 3u32;
                        let c3 = (pb >> 6u32) & 3u32;
                        a1_0 += select((c0 & 1u32) != 0u32, val, i32::new(0))
                            - select((c0 & 2u32) != 0u32, val, i32::new(0));
                        a1_1 += select((c1 & 1u32) != 0u32, val, i32::new(0))
                            - select((c1 & 2u32) != 0u32, val, i32::new(0));
                        a1_2 += select((c2 & 1u32) != 0u32, val, i32::new(0))
                            - select((c2 & 2u32) != 0u32, val, i32::new(0));
                        a1_3 += select((c3 & 1u32) != 0u32, val, i32::new(0))
                            - select((c3 & 2u32) != 0u32, val, i32::new(0));
                    }
                }
            }
            if comptime!(num_quads_per_thread >= 3) {
                if valid2 {
                    let pb = (packed_weights[col_base + ow2] >> byte_shift) & 0xFFu32;
                    if pb != 0u32 {
                        let c0 = pb & 3u32;
                        let c1 = (pb >> 2u32) & 3u32;
                        let c2 = (pb >> 4u32) & 3u32;
                        let c3 = (pb >> 6u32) & 3u32;
                        a2_0 += select((c0 & 1u32) != 0u32, val, i32::new(0))
                            - select((c0 & 2u32) != 0u32, val, i32::new(0));
                        a2_1 += select((c1 & 1u32) != 0u32, val, i32::new(0))
                            - select((c1 & 2u32) != 0u32, val, i32::new(0));
                        a2_2 += select((c2 & 1u32) != 0u32, val, i32::new(0))
                            - select((c2 & 2u32) != 0u32, val, i32::new(0));
                        a2_3 += select((c3 & 1u32) != 0u32, val, i32::new(0))
                            - select((c3 & 2u32) != 0u32, val, i32::new(0));
                    }
                }
            }
        }
        sync_cube();
    }

    let one_f = f32::new(1.0_f32);
    let zero_f = f32::new(0.0_f32);

    if valid0 {
        x[j0] += (one_f / (one_f + (zero_f - r_raw[j0]).exp()))
            * (f32::cast_from(a0_0) * gamma_proj);
        if j0 + 1usize < n {
            x[j0 + 1usize] += (one_f / (one_f + (zero_f - r_raw[j0 + 1usize]).exp()))
                * (f32::cast_from(a0_1) * gamma_proj);
        }
        if j0 + 2usize < n {
            x[j0 + 2usize] += (one_f / (one_f + (zero_f - r_raw[j0 + 2usize]).exp()))
                * (f32::cast_from(a0_2) * gamma_proj);
        }
        if j0 + 3usize < n {
            x[j0 + 3usize] += (one_f / (one_f + (zero_f - r_raw[j0 + 3usize]).exp()))
                * (f32::cast_from(a0_3) * gamma_proj);
        }
    }
    if comptime!(num_quads_per_thread >= 2) {
        if valid1 {
            x[j1] += (one_f / (one_f + (zero_f - r_raw[j1]).exp()))
                * (f32::cast_from(a1_0) * gamma_proj);
            if j1 + 1usize < n {
                x[j1 + 1usize] += (one_f / (one_f + (zero_f - r_raw[j1 + 1usize]).exp()))
                    * (f32::cast_from(a1_1) * gamma_proj);
            }
            if j1 + 2usize < n {
                x[j1 + 2usize] += (one_f / (one_f + (zero_f - r_raw[j1 + 2usize]).exp()))
                    * (f32::cast_from(a1_2) * gamma_proj);
            }
            if j1 + 3usize < n {
                x[j1 + 3usize] += (one_f / (one_f + (zero_f - r_raw[j1 + 3usize]).exp()))
                    * (f32::cast_from(a1_3) * gamma_proj);
            }
        }
    }
    if comptime!(num_quads_per_thread >= 3) {
        if valid2 {
            x[j2] += (one_f / (one_f + (zero_f - r_raw[j2]).exp()))
                * (f32::cast_from(a2_0) * gamma_proj);
            if j2 + 1usize < n {
                x[j2 + 1usize] += (one_f / (one_f + (zero_f - r_raw[j2 + 1usize]).exp()))
                    * (f32::cast_from(a2_1) * gamma_proj);
            }
            if j2 + 2usize < n {
                x[j2 + 2usize] += (one_f / (one_f + (zero_f - r_raw[j2 + 2usize]).exp()))
                    * (f32::cast_from(a2_2) * gamma_proj);
            }
            if j2 + 3usize < n {
                x[j2 + 3usize] += (one_f / (one_f + (zero_f - r_raw[j2 + 3usize]).exp()))
                    * (f32::cast_from(a2_3) * gamma_proj);
            }
        }
    }
    sync_cube();

    // Phase 2: Exact FP32 next-layer ln1 + TimeMix token-shift + Dynamic Decay LoRA
    let inv_n = one_f / f32::cast_from(d_model);
    let tpx_off = next_time_prev_x_offset as usize;

    let mut local_sum = zero_f;
    for c in range_stepped(tid, n, stride) {
        local_sum += x[c];
    }
    shared[tid] = local_sum;
    sync_cube();
    if tid < 128usize { shared[tid] = shared[tid] + shared[tid + 128usize]; }
    sync_cube();
    if tid < 64usize { shared[tid] = shared[tid] + shared[tid + 64usize]; }
    sync_cube();
    if tid < 32usize { shared[tid] = shared[tid] + shared[tid + 32usize]; }
    sync_cube();
    if tid < 16usize { shared[tid] = shared[tid] + shared[tid + 16usize]; }
    sync_cube();
    if tid < 8usize { shared[tid] = shared[tid] + shared[tid + 8usize]; }
    sync_cube();
    if tid < 4usize { shared[tid] = shared[tid] + shared[tid + 4usize]; }
    sync_cube();
    if tid < 2usize { shared[tid] = shared[tid] + shared[tid + 2usize]; }
    sync_cube();
    if tid < 1usize { shared[tid] = shared[tid] + shared[tid + 1usize]; }
    sync_cube();

    let mean = shared[0usize] * inv_n;

    let mut local_sq = zero_f;
    for c in range_stepped(tid, n, stride) {
        let diff = x[c] - mean;
        local_sq += diff * diff;
    }
    shared[tid] = local_sq;
    sync_cube();
    if tid < 128usize { shared[tid] = shared[tid] + shared[tid + 128usize]; }
    sync_cube();
    if tid < 64usize { shared[tid] = shared[tid] + shared[tid + 64usize]; }
    sync_cube();
    if tid < 32usize { shared[tid] = shared[tid] + shared[tid + 32usize]; }
    sync_cube();
    if tid < 16usize { shared[tid] = shared[tid] + shared[tid + 16usize]; }
    sync_cube();
    if tid < 8usize { shared[tid] = shared[tid] + shared[tid + 8usize]; }
    sync_cube();
    if tid < 4usize { shared[tid] = shared[tid] + shared[tid + 4usize]; }
    sync_cube();
    if tid < 2usize { shared[tid] = shared[tid] + shared[tid + 2usize]; }
    sync_cube();
    if tid < 1usize { shared[tid] = shared[tid] + shared[tid + 1usize]; }
    sync_cube();

    let var = shared[0usize] * inv_n;
    let inv_std = one_f / (var + eps).sqrt();

    for c in range_stepped(tid, n, stride) {
        let ln_g = next_tm_and_lora_params[c];
        let ln_b = next_tm_and_lora_params[n + c];
        let mr = next_tm_and_lora_params[2usize * n + c];
        let mk = next_tm_and_lora_params[3usize * n + c];
        let mv = next_tm_and_lora_params[4usize * n + c];

        let h1 = (x[c] - mean) * inv_std * ln_g + ln_b;
        let prev = state_buf[tpx_off + c];

        x_rkv_and_dw[c] = h1 * mr + prev * (one_f - mr);
        x_rkv_and_dw[n + c] = h1 * mk + prev * (one_f - mk);
        x_rkv_and_dw[2usize * n + c] = h1 * mv + prev * (one_f - mv);
        if comptime!(has_dynamic_decay) {
            let mw = next_tm_and_lora_params[5usize * n + c];
            s_xw[c] = h1 * mw + prev * (one_f - mw);
        }
        state_buf[tpx_off + c] = h1;
    }

    if comptime!(has_dynamic_decay) {
        sync_cube();
        let n_r = rank as usize;
        let w1_off = 6usize * n;
        let b1_off = w1_off + n * n_r;
        let w2_off = b1_off + n_r;
        let b2_off = w2_off + n_r * n;

        for r in range_stepped(tid, n_r, stride) {
            let mut acc = if comptime!(has_b1) {
                next_tm_and_lora_params[b1_off + r]
            } else {
                zero_f
            };
            for i in 0..n {
                acc += s_xw[i] * next_tm_and_lora_params[w1_off + i * n_r + r];
            }
            s_h[r] = acc.tanh();
        }
        sync_cube();

        for c in range_stepped(tid, n, stride) {
            let mut acc = if comptime!(has_b2) {
                next_tm_and_lora_params[b2_off + c]
            } else {
                zero_f
            };
            for r in 0..n_r {
                acc += s_h[r] * next_tm_and_lora_params[w2_off + r * n + c];
            }
            x_rkv_and_dw[3usize * n + c] = acc;
        }
    }
}

/// Launches [`spike_bitlinear_gated_residual_and_ln_tmix_shift_lora_kernel`].
#[allow(clippy::too_many_arguments)]
pub fn launch_spike_bitlinear_gated_residual_and_ln_tmix_shift_lora_into(
    client: &GpuFastClient,
    active_idx_and_counts: GpuFastHandle,
    idx_buf_len: usize,
    active_val: GpuFastHandle,
    val_buf_len: usize,
    packed_weights: GpuFastHandle,
    r_raw: GpuFastHandle,
    x: GpuFastHandle,
    next_tm_and_lora_params: GpuFastHandle,
    next_tm_and_lora_params_len: usize,
    state_buf: GpuFastHandle,
    state_buf_len: usize,
    x_rkv_and_dw: GpuFastHandle,
    x_rkv_and_dw_len: usize,
    d_in: usize,
    d_model: usize,
    rank: usize,
    out_words_per_in: usize,
    count_offset: usize,
    idx_offset: usize,
    next_time_prev_x_offset: usize,
    gamma_proj: f32,
    eps: f32,
    has_dynamic_decay: bool,
    has_b1: bool,
    has_b2: bool,
) {
    assert_eq!(out_words_per_in, d_model.div_ceil(16));
    assert!(
        can_fuse_vproj_tmix_shift_lora(d_model, has_dynamic_decay, rank),
        "fused v_proj + next_ln1_shift_lora requires can_fuse_vproj_tmix_shift_lora(d={d_model}, dyn={has_dynamic_decay}, r={rank})"
    );
    if d_model == 0 {
        return;
    }
    let spike_shared_cap = if has_dynamic_decay {
        FUSED_LORA_SHARED_ACTIVE_SPIKES
    } else {
        MAX_SHARED_ACTIVE_SPIKES
    };
    let shared_d_cap = if has_dynamic_decay {
        shared_fast_bucket(d_model)
    } else {
        1
    };
    let shared_r_cap = if has_dynamic_decay {
        shared_rank_bucket(rank)
    } else {
        1
    };
    let num_quads = fused_quads_per_thread(d_model);

    spike_bitlinear_gated_residual_and_ln_tmix_shift_lora_kernel::launch(
        client,
        CubeCount::Static(1, 1, 1),
        CubeDim::new_1d(FAST_CUBE_DIM),
        unsafe { BufferArg::from_raw_parts(active_idx_and_counts, idx_buf_len.max(1)) },
        unsafe { BufferArg::from_raw_parts(active_val, val_buf_len.max(1)) },
        unsafe { BufferArg::from_raw_parts(packed_weights, (d_in * out_words_per_in).max(1)) },
        unsafe { BufferArg::from_raw_parts(r_raw, d_model) },
        unsafe { BufferArg::from_raw_parts(x, d_model) },
        unsafe {
            BufferArg::from_raw_parts(
                next_tm_and_lora_params,
                next_tm_and_lora_params_len.max(1),
            )
        },
        unsafe { BufferArg::from_raw_parts(state_buf, state_buf_len.max(1)) },
        unsafe { BufferArg::from_raw_parts(x_rkv_and_dw, x_rkv_and_dw_len.max(3 * d_model)) },
        d_model as u32,
        rank as u32,
        out_words_per_in as u32,
        count_offset as u32,
        idx_offset as u32,
        next_time_prev_x_offset as u32,
        gamma_proj,
        eps,
        has_dynamic_decay,
        has_b1,
        has_b2,
        spike_shared_cap,
        shared_d_cap,
        shared_r_cap,
        num_quads,
    );
}

/// Fused final-layer ChannelMix `v_proj` (`SpikeBitLinear` + receptance sigmoid gate + residual
/// add `x`) + final `ln_out(x) -> h_norm` in ONE 1-cube GPU launch (`7` bindings, `9 KiB` shared
/// memory), eliminating standalone `layer_norm_1d_kernel`.
#[cube(launch)]
#[allow(
    clippy::too_many_arguments,
    clippy::manual_div_ceil,
    clippy::collapsible_if,
    clippy::assign_op_pattern
)]
pub fn spike_bitlinear_gated_residual_and_ln_out_kernel(
    active_idx_and_counts: &[u32],
    active_val: &[i32],
    packed_weights: &[u32],
    r_raw: &[f32],
    x: &mut [f32],
    ln_out_params_1d: &[f32],
    h_norm_out: &mut [f32],
    d_model: u32,
    out_words_per_in: u32,
    count_offset: u32,
    idx_offset: u32,
    gamma_proj: f32,
    eps: f32,
    #[comptime] shared_cap: usize,
    #[comptime] num_quads_per_thread: usize,
) {
    let mut s_idx = Shared::<[u32]>::new_slice(shared_cap);
    let mut s_val = Shared::<[i32]>::new_slice(shared_cap);
    let mut shared = Shared::<[f32]>::new_slice(256usize);

    let tid = UNIT_POS as usize;
    let stride = CUBE_DIM as usize;
    let n = d_model as usize;
    let out_words = out_words_per_in as usize;

    let quad0 = tid;
    let j0 = quad0 * 4usize;
    let valid0 = j0 < n;
    let ow0 = quad0 >> 2usize;
    let byte_shift = u32::cast_from((quad0 & 3usize) * 8usize);

    let j1 = (tid + 256usize) * 4usize;
    let valid1 = j1 < n;
    let ow1 = ow0 + 64usize;

    let j2 = (tid + 512usize) * 4usize;
    let valid2 = j2 < n;
    let ow2 = ow0 + 128usize;

    let k_total = active_idx_and_counts[count_offset as usize] as usize;
    let num_tiles = (k_total + shared_cap - 1usize) / shared_cap;

    let mut a0_0 = i32::new(0);
    let mut a0_1 = i32::new(0);
    let mut a0_2 = i32::new(0);
    let mut a0_3 = i32::new(0);

    let mut a1_0 = i32::new(0);
    let mut a1_1 = i32::new(0);
    let mut a1_2 = i32::new(0);
    let mut a1_3 = i32::new(0);

    let mut a2_0 = i32::new(0);
    let mut a2_1 = i32::new(0);
    let mut a2_2 = i32::new(0);
    let mut a2_3 = i32::new(0);

    for tile in 0..num_tiles {
        let tile_start = tile * shared_cap;
        let rem = k_total - tile_start;
        let tile_len = select(rem < shared_cap, rem, shared_cap);

        for local in range_stepped(tid, tile_len, stride) {
            s_idx[local] = active_idx_and_counts[idx_offset as usize + tile_start + local];
            s_val[local] = active_val[tile_start + local];
        }
        sync_cube();

        for local in 0..tile_len {
            let col = s_idx[local] as usize;
            let val = s_val[local];
            let col_base = col * out_words;

            if valid0 {
                let pb = (packed_weights[col_base + ow0] >> byte_shift) & 0xFFu32;
                if pb != 0u32 {
                    let c0 = pb & 3u32;
                    let c1 = (pb >> 2u32) & 3u32;
                    let c2 = (pb >> 4u32) & 3u32;
                    let c3 = (pb >> 6u32) & 3u32;
                    a0_0 += select((c0 & 1u32) != 0u32, val, i32::new(0))
                        - select((c0 & 2u32) != 0u32, val, i32::new(0));
                    a0_1 += select((c1 & 1u32) != 0u32, val, i32::new(0))
                        - select((c1 & 2u32) != 0u32, val, i32::new(0));
                    a0_2 += select((c2 & 1u32) != 0u32, val, i32::new(0))
                        - select((c2 & 2u32) != 0u32, val, i32::new(0));
                    a0_3 += select((c3 & 1u32) != 0u32, val, i32::new(0))
                        - select((c3 & 2u32) != 0u32, val, i32::new(0));
                }
            }
            if comptime!(num_quads_per_thread >= 2) {
                if valid1 {
                    let pb = (packed_weights[col_base + ow1] >> byte_shift) & 0xFFu32;
                    if pb != 0u32 {
                        let c0 = pb & 3u32;
                        let c1 = (pb >> 2u32) & 3u32;
                        let c2 = (pb >> 4u32) & 3u32;
                        let c3 = (pb >> 6u32) & 3u32;
                        a1_0 += select((c0 & 1u32) != 0u32, val, i32::new(0))
                            - select((c0 & 2u32) != 0u32, val, i32::new(0));
                        a1_1 += select((c1 & 1u32) != 0u32, val, i32::new(0))
                            - select((c1 & 2u32) != 0u32, val, i32::new(0));
                        a1_2 += select((c2 & 1u32) != 0u32, val, i32::new(0))
                            - select((c2 & 2u32) != 0u32, val, i32::new(0));
                        a1_3 += select((c3 & 1u32) != 0u32, val, i32::new(0))
                            - select((c3 & 2u32) != 0u32, val, i32::new(0));
                    }
                }
            }
            if comptime!(num_quads_per_thread >= 3) {
                if valid2 {
                    let pb = (packed_weights[col_base + ow2] >> byte_shift) & 0xFFu32;
                    if pb != 0u32 {
                        let c0 = pb & 3u32;
                        let c1 = (pb >> 2u32) & 3u32;
                        let c2 = (pb >> 4u32) & 3u32;
                        let c3 = (pb >> 6u32) & 3u32;
                        a2_0 += select((c0 & 1u32) != 0u32, val, i32::new(0))
                            - select((c0 & 2u32) != 0u32, val, i32::new(0));
                        a2_1 += select((c1 & 1u32) != 0u32, val, i32::new(0))
                            - select((c1 & 2u32) != 0u32, val, i32::new(0));
                        a2_2 += select((c2 & 1u32) != 0u32, val, i32::new(0))
                            - select((c2 & 2u32) != 0u32, val, i32::new(0));
                        a2_3 += select((c3 & 1u32) != 0u32, val, i32::new(0))
                            - select((c3 & 2u32) != 0u32, val, i32::new(0));
                    }
                }
            }
        }
        sync_cube();
    }

    let one_f = f32::new(1.0_f32);
    let zero_f = f32::new(0.0_f32);

    if valid0 {
        x[j0] += (one_f / (one_f + (zero_f - r_raw[j0]).exp()))
            * (f32::cast_from(a0_0) * gamma_proj);
        if j0 + 1usize < n {
            x[j0 + 1usize] += (one_f / (one_f + (zero_f - r_raw[j0 + 1usize]).exp()))
                * (f32::cast_from(a0_1) * gamma_proj);
        }
        if j0 + 2usize < n {
            x[j0 + 2usize] += (one_f / (one_f + (zero_f - r_raw[j0 + 2usize]).exp()))
                * (f32::cast_from(a0_2) * gamma_proj);
        }
        if j0 + 3usize < n {
            x[j0 + 3usize] += (one_f / (one_f + (zero_f - r_raw[j0 + 3usize]).exp()))
                * (f32::cast_from(a0_3) * gamma_proj);
        }
    }
    if comptime!(num_quads_per_thread >= 2) {
        if valid1 {
            x[j1] += (one_f / (one_f + (zero_f - r_raw[j1]).exp()))
                * (f32::cast_from(a1_0) * gamma_proj);
            if j1 + 1usize < n {
                x[j1 + 1usize] += (one_f / (one_f + (zero_f - r_raw[j1 + 1usize]).exp()))
                    * (f32::cast_from(a1_1) * gamma_proj);
            }
            if j1 + 2usize < n {
                x[j1 + 2usize] += (one_f / (one_f + (zero_f - r_raw[j1 + 2usize]).exp()))
                    * (f32::cast_from(a1_2) * gamma_proj);
            }
            if j1 + 3usize < n {
                x[j1 + 3usize] += (one_f / (one_f + (zero_f - r_raw[j1 + 3usize]).exp()))
                    * (f32::cast_from(a1_3) * gamma_proj);
            }
        }
    }
    if comptime!(num_quads_per_thread >= 3) {
        if valid2 {
            x[j2] += (one_f / (one_f + (zero_f - r_raw[j2]).exp()))
                * (f32::cast_from(a2_0) * gamma_proj);
            if j2 + 1usize < n {
                x[j2 + 1usize] += (one_f / (one_f + (zero_f - r_raw[j2 + 1usize]).exp()))
                    * (f32::cast_from(a2_1) * gamma_proj);
            }
            if j2 + 2usize < n {
                x[j2 + 2usize] += (one_f / (one_f + (zero_f - r_raw[j2 + 2usize]).exp()))
                    * (f32::cast_from(a2_2) * gamma_proj);
            }
            if j2 + 3usize < n {
                x[j2 + 3usize] += (one_f / (one_f + (zero_f - r_raw[j2 + 3usize]).exp()))
                    * (f32::cast_from(a2_3) * gamma_proj);
            }
        }
    }
    sync_cube();

    // Phase 2: Exact FP32 final ln_out(x) -> h_norm_out
    let inv_n = one_f / f32::cast_from(d_model);

    let mut local_sum = zero_f;
    for c in range_stepped(tid, n, stride) {
        local_sum += x[c];
    }
    shared[tid] = local_sum;
    sync_cube();
    if tid < 128usize { shared[tid] = shared[tid] + shared[tid + 128usize]; }
    sync_cube();
    if tid < 64usize { shared[tid] = shared[tid] + shared[tid + 64usize]; }
    sync_cube();
    if tid < 32usize { shared[tid] = shared[tid] + shared[tid + 32usize]; }
    sync_cube();
    if tid < 16usize { shared[tid] = shared[tid] + shared[tid + 16usize]; }
    sync_cube();
    if tid < 8usize { shared[tid] = shared[tid] + shared[tid + 8usize]; }
    sync_cube();
    if tid < 4usize { shared[tid] = shared[tid] + shared[tid + 4usize]; }
    sync_cube();
    if tid < 2usize { shared[tid] = shared[tid] + shared[tid + 2usize]; }
    sync_cube();
    if tid < 1usize { shared[tid] = shared[tid] + shared[tid + 1usize]; }
    sync_cube();

    let mean = shared[0usize] * inv_n;

    let mut local_sq = zero_f;
    for c in range_stepped(tid, n, stride) {
        let diff = x[c] - mean;
        local_sq += diff * diff;
    }
    shared[tid] = local_sq;
    sync_cube();
    if tid < 128usize { shared[tid] = shared[tid] + shared[tid + 128usize]; }
    sync_cube();
    if tid < 64usize { shared[tid] = shared[tid] + shared[tid + 64usize]; }
    sync_cube();
    if tid < 32usize { shared[tid] = shared[tid] + shared[tid + 32usize]; }
    sync_cube();
    if tid < 16usize { shared[tid] = shared[tid] + shared[tid + 16usize]; }
    sync_cube();
    if tid < 8usize { shared[tid] = shared[tid] + shared[tid + 8usize]; }
    sync_cube();
    if tid < 4usize { shared[tid] = shared[tid] + shared[tid + 4usize]; }
    sync_cube();
    if tid < 2usize { shared[tid] = shared[tid] + shared[tid + 2usize]; }
    sync_cube();
    if tid < 1usize { shared[tid] = shared[tid] + shared[tid + 1usize]; }
    sync_cube();

    let var = shared[0usize] * inv_n;
    let inv_std = one_f / (var + eps).sqrt();

    for c in range_stepped(tid, n, stride) {
        h_norm_out[c] = (x[c] - mean) * inv_std * ln_out_params_1d[c] + ln_out_params_1d[n + c];
    }
}

/// Launches [`spike_bitlinear_gated_residual_and_ln_out_kernel`] (`d_model <= 3072`).
#[allow(clippy::too_many_arguments)]
pub fn launch_spike_bitlinear_gated_residual_and_ln_out_into(
    client: &GpuFastClient,
    active_idx_and_counts: GpuFastHandle,
    idx_buf_len: usize,
    active_val: GpuFastHandle,
    val_buf_len: usize,
    packed_weights: GpuFastHandle,
    r_raw: GpuFastHandle,
    x: GpuFastHandle,
    ln_out_params_1d: GpuFastHandle,
    h_norm_out: GpuFastHandle,
    d_in: usize,
    d_model: usize,
    out_words_per_in: usize,
    count_offset: usize,
    idx_offset: usize,
    gamma_proj: f32,
    eps: f32,
) {
    assert_eq!(out_words_per_in, d_model.div_ceil(16));
    assert!(
        d_model <= MAX_SHARED_FAST_DIM,
        "fused v_proj + ln_out requires d_model ({d_model}) <= {MAX_SHARED_FAST_DIM}"
    );
    if d_model == 0 {
        return;
    }
    let num_quads = fused_quads_per_thread(d_model);
    spike_bitlinear_gated_residual_and_ln_out_kernel::launch(
        client,
        CubeCount::Static(1, 1, 1),
        CubeDim::new_1d(FAST_CUBE_DIM),
        unsafe { BufferArg::from_raw_parts(active_idx_and_counts, idx_buf_len.max(1)) },
        unsafe { BufferArg::from_raw_parts(active_val, val_buf_len.max(1)) },
        unsafe { BufferArg::from_raw_parts(packed_weights, (d_in * out_words_per_in).max(1)) },
        unsafe { BufferArg::from_raw_parts(r_raw, d_model) },
        unsafe { BufferArg::from_raw_parts(x, d_model) },
        unsafe { BufferArg::from_raw_parts(ln_out_params_1d, (2 * d_model).max(1)) },
        unsafe { BufferArg::from_raw_parts(h_norm_out, d_model) },
        d_model as u32,
        out_words_per_in as u32,
        count_offset as u32,
        idx_offset as u32,
        gamma_proj,
        eps,
        MAX_SHARED_ACTIVE_SPIKES,
        num_quads,
    );
}

// ============================================================================
// Unit Tests
// ============================================================================

#[cfg(test)]
mod tests {
    use super::*;
    use crate::bitplane_gemv::{
        bitplane_gemv_cpu, bitplane_gemv_isn_cpu, bitplane_int8_gemv_cpu, pack_isn_spikes_cpu,
        pack_spikes_cpu, pack_ternary_weights_cpu, quantize_int8_absmax_cpu,
    };
    use crate::lif_kernel::lif_forward_cpu;

    #[inline]
    fn splitmix64(state: &mut u64) -> u64 {
        *state = state.wrapping_add(0x9E37_79B9_7F4A_7C15);
        let mut z = *state;
        z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
        z ^ (z >> 31)
    }

    fn max_abs_diff(a: &[f32], b: &[f32]) -> f32 {
        assert_eq!(a.len(), b.len());
        a.iter()
            .zip(b.iter())
            .map(|(x, y)| (x - y).abs())
            .fold(0.0_f32, f32::max)
    }

    fn gen_ternary_weights(
        d_in: usize,
        d_out: usize,
        seed: u64,
    ) -> (Vec<i8>, Vec<u32>, Vec<u32>, usize) {
        let mut rng = seed;
        let weights_q: Vec<i8> = (0..(d_in * d_out))
            .map(|_| match splitmix64(&mut rng) % 3 {
                0 => -1,
                1 => 0,
                _ => 1,
            })
            .collect();
        let (pos, neg, wpc) = pack_ternary_weights_cpu(&weights_q, d_in, d_out);
        (weights_q, pos, neg, wpc)
    }

    fn reference_integer_spike_gemv(
        spikes: &[f32],
        max_spike_level: u32,
        bipolar: bool,
        weights_q: &[i8],
        d_in: usize,
        d_out: usize,
        gamma: f32,
    ) -> Vec<f32> {
        let mut out = vec![0.0_f32; d_out];
        for j in 0..d_out {
            let mut acc: i64 = 0;
            for (i, &s) in spikes.iter().enumerate().take(d_in) {
                let lvl = quantize_spike_level_cpu(s, max_spike_level, bipolar) as i64;
                acc += lvl * (weights_q[i * d_out + j] as i64);
            }
            out[j] = (acc as f32) * gamma;
        }
        out
    }

    #[test]
    fn repack_2bit_col_and_row_major_roundtrip_and_non_multiple_dims() {
        for &(d_in, d_out) in &[(17, 29), (32, 32), (47, 73), (128, 256), (1280, 1280)] {
            let (weights_q, pos, neg, wpc) =
                gen_ternary_weights(d_in, d_out, 0xA001_0000 + (d_in * 97 + d_out) as u64);

            let (col_packed, out_words_per_in) =
                repack_col_major_2bit_from_bitplanes(&pos, &neg, d_in, d_out, wpc);
            assert_eq!(out_words_per_in, d_out.div_ceil(16));
            assert_eq!(col_packed.len(), d_in * out_words_per_in);
            if d_out == 1280 {
                assert_eq!(out_words_per_in, 80); // 80 u32s = 320 B coalesced per active input col
            }

            let (row_packed, in_words_per_out) =
                repack_row_major_2bit_from_bitplanes(&pos, &neg, d_in, d_out, wpc);
            assert_eq!(in_words_per_out, d_in.div_ceil(16));
            assert_eq!(row_packed.len(), in_words_per_out * d_out);

            // Decode every entry (i, j) from both repacked layouts and verify exact match + zero tail padding
            for i in 0..d_in {
                for j in 0..d_out {
                    let expected = weights_q[i * d_out + j];

                    let c_word = col_packed[i * out_words_per_in + (j / 16)];
                    let c_code = (c_word >> ((j % 16) * 2)) & 0b11;
                    let c_val = match c_code {
                        0b00 => 0i8,
                        0b01 => 1i8,
                        0b10 => -1i8,
                        _ => panic!("invalid 2-bit code 0b11 at ({i}, {j})"),
                    };
                    assert_eq!(c_val, expected, "col_major mismatch at ({i}, {j})");

                    let r_word = row_packed[(i / 16) * d_out + j];
                    let r_code = (r_word >> ((i % 16) * 2)) & 0b11;
                    let r_val = match r_code {
                        0b00 => 0i8,
                        0b01 => 1i8,
                        0b10 => -1i8,
                        _ => panic!("invalid 2-bit code 0b11 at ({i}, {j})"),
                    };
                    assert_eq!(r_val, expected, "row_major mismatch at ({i}, {j})");
                }
                // Verify tail output bits in col_packed are strictly zero
                for j_pad in d_out..(out_words_per_in * 16) {
                    let c_word = col_packed[i * out_words_per_in + (j_pad / 16)];
                    assert_eq!((c_word >> ((j_pad % 16) * 2)) & 0b11, 0);
                }
            }
            for j in 0..d_out {
                for i_pad in d_in..(in_words_per_out * 16) {
                    let r_word = row_packed[(i_pad / 16) * d_out + j];
                    assert_eq!((r_word >> ((i_pad % 16) * 2)) & 0b11, 0);
                }
            }
        }
    }

    #[test]
    fn kernel1_spike_bitlinear_event_driven_parity_across_rates_isn_bipolar_and_dims() {
        let dims = [
            (17, 29),
            (47, 73),
            (128, 256),
            (1280, 320),
            (1536, 128), // exercises > MAX_SHARED_ACTIVE_SPIKES (1024) at 100% firing rate!
        ];
        let rates = [0.0_f64, 0.05, 0.08, 0.15, 1.00];
        let gamma = 0.21875_f32;

        for (d_idx, &(d_in, d_out)) in dims.iter().enumerate() {
            let (weights_q, pos, neg, wpc) =
                gen_ternary_weights(d_in, d_out, 0xB100_0000 + d_idx as u64);
            let (col_packed, out_words_per_in) =
                repack_col_major_2bit_from_bitplanes(&pos, &neg, d_in, d_out, wpc);

            // 1. Unipolar Binary (D = 1) & ISN (D = 2, D = 5) across 0%, 5%, 8%, 15%, 100%
            for (r_idx, &rate) in rates.iter().enumerate() {
                let mut rng = 0xB200_0000 + (d_idx * 32 + r_idx) as u64;
                let thresh = (rate * 10_000.0).round() as u64;

                // D = 1 binary
                let bin_spikes: Vec<f32> = (0..d_in)
                    .map(|_| {
                        if (splitmix64(&mut rng) % 10_000) < thresh {
                            1.0
                        } else {
                            0.0
                        }
                    })
                    .collect();
                let spike_words = pack_spikes_cpu(&bin_spikes);
                let expected_bin = bitplane_gemv_cpu(&spike_words, &pos, &neg, d_out, wpc, gamma);
                let got_bin = spike_bitlinear_from_spikes_cpu(
                    &bin_spikes,
                    1,
                    false,
                    &col_packed,
                    d_in,
                    d_out,
                    out_words_per_in,
                    gamma,
                );
                assert!(
                    max_abs_diff(&got_bin, &expected_bin) < 1e-5,
                    "D=1 mismatch dim=({d_in},{d_out}) rate={rate}"
                );

                // D = 2 ISN (TerSpike v2 preset default!)
                let isn2_spikes: Vec<f32> = (0..d_in)
                    .map(|_| {
                        let r = splitmix64(&mut rng) % 10_000;
                        if r < thresh {
                            ((r % 2) + 1) as f32
                        } else {
                            0.0
                        }
                    })
                    .collect();
                let planes2 = pack_isn_spikes_cpu(&isn2_spikes, 2);
                let expected_isn2 =
                    bitplane_gemv_isn_cpu(&planes2, &pos, &neg, d_out, wpc, gamma);
                let got_isn2 = spike_bitlinear_from_spikes_cpu(
                    &isn2_spikes,
                    2,
                    false,
                    &col_packed,
                    d_in,
                    d_out,
                    out_words_per_in,
                    gamma,
                );
                assert!(
                    max_abs_diff(&got_isn2, &expected_isn2) < 1e-5,
                    "D=2 ISN mismatch dim=({d_in},{d_out}) rate={rate}"
                );

                // D = 5 general ISN (|val| > 2)
                let isn5_spikes: Vec<f32> = (0..d_in)
                    .map(|_| {
                        let r = splitmix64(&mut rng) % 10_000;
                        if r < thresh {
                            ((r % 5) + 1) as f32
                        } else {
                            0.0
                        }
                    })
                    .collect();
                let planes5 = pack_isn_spikes_cpu(&isn5_spikes, 5);
                let expected_isn5 =
                    bitplane_gemv_isn_cpu(&planes5, &pos, &neg, d_out, wpc, gamma);
                let got_isn5 = spike_bitlinear_from_spikes_cpu(
                    &isn5_spikes,
                    5,
                    false,
                    &col_packed,
                    d_in,
                    d_out,
                    out_words_per_in,
                    gamma,
                );
                assert!(
                    max_abs_diff(&got_isn5, &expected_isn5) < 1e-5,
                    "D=5 ISN mismatch dim=({d_in},{d_out}) rate={rate}"
                );

                // Bipolar ISN D = 2 & D = 4
                let bipolar_spikes: Vec<f32> = (0..d_in)
                    .map(|_| {
                        let r = splitmix64(&mut rng) % 10_000;
                        if r < thresh / 2 {
                            ((r % 2) + 1) as f32
                        } else if r < thresh {
                            -(((r % 2) + 1) as f32)
                        } else {
                            0.0
                        }
                    })
                    .collect();
                let expected_bip = reference_integer_spike_gemv(
                    &bipolar_spikes,
                    2,
                    true,
                    &weights_q,
                    d_in,
                    d_out,
                    gamma,
                );
                let got_bip = spike_bitlinear_from_spikes_cpu(
                    &bipolar_spikes,
                    2,
                    true,
                    &col_packed,
                    d_in,
                    d_out,
                    out_words_per_in,
                    gamma,
                );
                assert!(
                    max_abs_diff(&got_bip, &expected_bip) < 1e-5,
                    "Bipolar D=2 mismatch dim=({d_in},{d_out}) rate={rate}"
                );
            }
        }
    }

    #[test]
    fn kernel2_int8_bitlinear_2bit_gemv_parity_across_dims_and_scales() {
        let dims = [
            (17, 29),
            (50, 67),
            (128, 256),
            (1280, 320),
            (3105, 97), // > MAX_SHARED_FAST_DIM (3072) non-multiple dim!
        ];
        let gamma = 0.28125_f32;

        for (d_idx, &(d_in, d_out)) in dims.iter().enumerate() {
            let (_, pos, neg, wpc) =
                gen_ternary_weights(d_in, d_out, 0xC100_0000 + d_idx as u64);
            let (row_packed, in_words_per_out) =
                repack_row_major_2bit_from_bitplanes(&pos, &neg, d_in, d_out, wpc);

            let mut rng = 0xC200_0000 + d_idx as u64;
            let x: Vec<f32> = (0..d_in)
                .map(|_| {
                    let u = (splitmix64(&mut rng) >> 40) as f32 / ((1u32 << 24) as f32);
                    (u * 2.0 - 1.0) * 4.2
                })
                .collect();

            let (x_q_ref, act_scale) = quantize_int8_absmax_cpu(&x);
            let expected =
                bitplane_int8_gemv_cpu(&x_q_ref, act_scale, &pos, &neg, d_in, d_out, wpc, gamma);
            let got = int8_bitlinear_2bit_gemv_cpu(
                &x,
                &row_packed,
                d_in,
                d_out,
                in_words_per_out,
                gamma,
            );
            let diff = max_abs_diff(&got, &expected);
            assert!(
                diff < 1e-5,
                "Kernel 2 Int8BitLinear mismatch dim=({d_in},{d_out}): diff={diff}"
            );

            // All-zero input edge case
            let zeros = vec![0.0_f32; d_in];
            let got_zero = int8_bitlinear_2bit_gemv_cpu(
                &zeros,
                &row_packed,
                d_in,
                d_out,
                in_words_per_out,
                gamma,
            );
            assert!(got_zero.iter().all(|&v| v == 0.0));
        }
    }

    #[test]
    fn kernel3_rwkv_and_channel_mix_lif_fused_parity_across_decay_reset_isn_bipolar() {
        for &d_model in &[31usize, 64, 257, 1280] {
            let mut rng = 0xD100_0000 + d_model as u64;
            let mut rand_vec = |scale: f32| -> Vec<f32> {
                (0..d_model)
                    .map(|_| {
                        let u = (splitmix64(&mut rng) >> 40) as f32 / ((1u32 << 24) as f32);
                        (u * 2.0 - 1.0) * scale
                    })
                    .collect()
            };

            let k_raw = rand_vec(2.5);
            let v_buf = rand_vec(1.8);
            let base_w: Vec<f32> = (0..d_model)
                .map(|c| -0.4 - 5.0 * (c as f32 / d_model.max(1) as f32))
                .collect();
            let delta_w = rand_vec(3.5); // includes values pushing base_w + delta_w to clamp bounds [-8, 2]
            let static_decay: Vec<f32> = base_w.iter().map(|&w| (-w.exp()).exp()).collect();
            let static_scale: Vec<f32> = static_decay
                .iter()
                .map(|&d| (1.0_f32 - d * d).max(1e-6_f32).sqrt())
                .collect();

            for &use_dyn in &[false, true] {
                for &hard_reset in &[false, true] {
                    for &max_lvl in &[1u32, 2, 4] {
                        for &bipolar in &[false, true] {
                            let lif = LifConfig {
                                beta: 0.5,
                                v_th: 0.75,
                                surrogate_alpha: 2.0,
                                hard_reset,
                                max_spike_level: max_lvl,
                                bipolar,
                            };

                            let s_init = rand_vec(1.1);
                            let v_init = rand_vec(0.9);

                            // Reference step-by-step FP32 RWKV + lif_forward_cpu
                            let mut ref_state = s_init.clone();
                            let mut lif_in = vec![0.0_f32; d_model];
                            for c in 0..d_model {
                                let (d_t, sc_t) = if use_dyn {
                                    let w = (base_w[c] + delta_w[c]).clamp(-8.0, 2.0);
                                    let d = (-w.exp()).exp();
                                    let s = (1.0_f32 - d * d).max(1e-6_f32).sqrt();
                                    (d, s)
                                } else {
                                    (static_decay[c], static_scale[c])
                                };
                                let next_s = ref_state[c] * d_t
                                    + (1.0_f32 / (1.0_f32 + (-k_raw[c]).exp())) * v_buf[c];
                                ref_state[c] = next_s;
                                lif_in[c] = next_s * sc_t;
                            }
                            let lif_ref =
                                lif_forward_cpu(&lif_in, Some(&v_init), 1, 1, d_model, &lif);

                            // Fused Kernel 3 CPU execution
                            let mut got_state = s_init.clone();
                            let mut got_v = v_init.clone();
                            let mut got_spikes = vec![0.0_f32; d_model];
                            let mut active_idx = vec![0u32; d_model];
                            let mut active_val = vec![0i32; d_model];

                            let k_active = if use_dyn {
                                rwkv_lif_step_fused_cpu(
                                    &k_raw,
                                    &v_buf,
                                    &base_w,
                                    None,
                                    Some(&delta_w),
                                    &mut got_state,
                                    &mut got_v,
                                    &mut got_spikes,
                                    &mut active_idx,
                                    &mut active_val,
                                    &lif,
                                    false,
                                )
                            } else {
                                rwkv_lif_step_fused_cpu(
                                    &k_raw,
                                    &v_buf,
                                    &static_decay,
                                    Some(&static_scale),
                                    None,
                                    &mut got_state,
                                    &mut got_v,
                                    &mut got_spikes,
                                    &mut active_idx,
                                    &mut active_val,
                                    &lif,
                                    false,
                                )
                            };

                            assert!(max_abs_diff(&got_state, &ref_state) < 1e-5);
                            assert!(max_abs_diff(&got_v, &lif_ref.v_final) < 1e-5);
                            assert!(max_abs_diff(&got_spikes, &lif_ref.spikes) < 1e-5);

                            // Verify compacted active spikes match standalone spike_compaction_cpu
                            let (exp_idx, exp_val, exp_k) =
                                spike_compaction_cpu(&lif_ref.spikes, max_lvl, bipolar);
                            assert_eq!(k_active, exp_k);
                            assert_eq!(&active_idx[..k_active], exp_idx.as_slice());
                            assert_eq!(&active_val[..k_active], exp_val.as_slice());

                            // Also test ChannelMix fused LIF
                            let mut cm_v = v_init.clone();
                            let mut cm_spikes = vec![0.0_f32; d_model];
                            let mut cm_idx = vec![0u32; d_model];
                            let mut cm_val = vec![0i32; d_model];
                            let cm_k = channel_mix_lif_step_fused_cpu(
                                &lif_in,
                                &mut cm_v,
                                &mut cm_spikes,
                                &mut cm_idx,
                                &mut cm_val,
                                &lif,
                                false,
                            );
                            assert!(max_abs_diff(&cm_v, &lif_ref.v_final) < 1e-5);
                            assert!(max_abs_diff(&cm_spikes, &lif_ref.spikes) < 1e-5);
                            assert_eq!(cm_k, exp_k);
                            assert_eq!(&cm_idx[..cm_k], exp_idx.as_slice());
                            assert_eq!(&cm_val[..cm_k], exp_val.as_slice());
                        }
                    }
                }
            }
        }
    }

    #[test]
    fn kernel4_lm_head_fp32_and_int8_tied_untied_parity_and_top1() {
        for &(vocab_size, d_model) in &[(257usize, 50usize), (1029, 269)] {
            let mut rng = 0xE100_0000 + (vocab_size * 13 + d_model) as u64;

            let mut weights_row = Vec::with_capacity(vocab_size * d_model);
            for _ in 0..(vocab_size * d_model) {
                let u = (splitmix64(&mut rng) >> 40) as f32 / ((1u32 << 24) as f32);
                weights_row.push((u * 2.0 - 1.0) * 0.45);
            }
            let mut x_norm: Vec<f32> = (0..d_model)
                .map(|_| {
                    let u = (splitmix64(&mut rng) >> 40) as f32 / ((1u32 << 24) as f32);
                    (u * 2.0 - 1.0) * 1.3
                })
                .collect();
            let target_tok = vocab_size / 2;
            for i in 0..d_model {
                weights_row[target_tok * d_model + i] = x_norm[i] * 0.25;
            }
            x_norm[0] += 0.2;

            let mut weights_col = vec![0.0_f32; d_model * vocab_size];
            for v in 0..vocab_size {
                for i in 0..d_model {
                    weights_col[i * vocab_size + v] = weights_row[v * d_model + i];
                }
            }
            let bias: Vec<f32> = (0..vocab_size)
                .map(|v| ((v as f32) * 0.017).sin() * 0.05)
                .collect();

            // Exact FP32 CpuLinear reference (`out[v] = bias[v] + sum_i x[i] * W[i, v]` in f32)
            let mut expected_cpu_linear = bias.clone();
            for (i, &xi) in x_norm.iter().enumerate() {
                for v in 0..vocab_size {
                    expected_cpu_linear[v] += xi * weights_col[i * vocab_size + v];
                }
            }
            // High-precision FP64 oracle reference
            let expected_fp64: Vec<f32> = (0..vocab_size)
                .map(|v| {
                    let row = &weights_row[v * d_model..(v + 1) * d_model];
                    let dot: f64 = row
                        .iter()
                        .zip(x_norm.iter())
                        .map(|(&w, &x)| (w as f64) * (x as f64))
                        .sum();
                    (dot as f32) + bias[v]
                })
                .collect();

            let mut out_fp32_row = vec![0.0_f32; vocab_size];
            lm_head_fp32_gemv_into_cpu(
                &x_norm,
                &weights_row,
                Some(&bias),
                d_model,
                vocab_size,
                false,
                false,
                &mut out_fp32_row,
            );
            let mut out_fp32_col = vec![0.0_f32; vocab_size];
            lm_head_fp32_gemv_into_cpu(
                &x_norm,
                &weights_col,
                Some(&bias),
                d_model,
                vocab_size,
                true,
                false,
                &mut out_fp32_col,
            );
            assert!(max_abs_diff(&out_fp32_row, &expected_cpu_linear) < 1e-6);
            assert!(max_abs_diff(&out_fp32_col, &expected_cpu_linear) < 1e-6);
            assert!(max_abs_diff(&out_fp32_row, &expected_fp64) < 2e-5);

            // INT8 row-major vs col-major quantization exact equality
            let (q_row, sc_row) = quantize_lm_head_rows_int8(&weights_row, vocab_size, d_model);
            let (q_col, sc_col) =
                quantize_col_major_linear_rows_int8(&weights_col, d_model, vocab_size);
            assert_eq!(q_row, q_col);
            assert_eq!(sc_row, sc_col);

            let (packed_u32, d_words4) =
                pack_int8_rows_warp_coalesced_u32(&q_row, vocab_size, d_model);
            let out_int8 = lm_head_int8_gemv_cpu(
                &x_norm,
                &packed_u32,
                &sc_row,
                Some(&bias),
                vocab_size,
                d_model,
                d_words4,
            );

            // Cosine similarity > 0.999 and exact top-1 match
            let (mut dot, mut na, mut nb) = (0.0_f64, 0.0_f64, 0.0_f64);
            for (&a, &b) in expected_cpu_linear.iter().zip(out_int8.iter()) {
                dot += (a as f64) * (b as f64);
                na += (a as f64) * (a as f64);
                nb += (b as f64) * (b as f64);
            }
            let cos = dot / (na.sqrt() * nb.sqrt());
            assert!(cos > 0.999, "lm_head_int8 cosine similarity {cos} <= 0.999");

            let top1_fp32 = expected_cpu_linear
                .iter()
                .enumerate()
                .max_by(|a, b| a.1.total_cmp(b.1))
                .unwrap()
                .0;
            let top1_int8 = out_int8
                .iter()
                .enumerate()
                .max_by(|a, b| a.1.total_cmp(b.1))
                .unwrap()
                .0;
            assert_eq!(top1_fp32, target_tok);
            assert_eq!(top1_int8, top1_fp32);
        }
    }

    #[test]
    fn channel_mix_silu_act_mode_matches_exact_silu_and_leaves_lif_v_unchanged() {
        let k_ffn = vec![-2.5_f32, -0.5, 0.0, 0.75, 3.0];
        let mut lif_v = vec![0.25_f32; k_ffn.len()];
        let lif_v_orig = lif_v.clone();
        let mut spikes = vec![0.0_f32; k_ffn.len()];
        let mut idx = vec![0u32; k_ffn.len()];
        let mut val = vec![0i32; k_ffn.len()];
        let lif = LifConfig::default();

        let k_active = channel_mix_lif_step_fused_cpu_with_act(
            &k_ffn,
            &mut lif_v,
            &mut spikes,
            &mut idx,
            &mut val,
            &lif,
            CMIX_ACT_SILU,
        );
        assert_eq!(k_active, k_ffn.len());
        assert_eq!(lif_v, lif_v_orig);
        for (&x, &got) in k_ffn.iter().zip(spikes.iter()) {
            let expected = x / (1.0_f32 + (-x).exp());
            assert!((got - expected).abs() < 1e-6, "x={x} got={got} expected={expected}");
        }
    }

    #[test]
    fn phase2_int8_bitlinear_kr_fused_parity_across_variable_dffn_and_pruned_xk() {
        for (idx, &(d_model, d_ffn)) in [
            (17usize, 29usize),
            (50, 153),
            (64, 256),
            (128, 384),
            (1280, 5120),
        ]
        .iter()
        .enumerate()
        {
            let (_, k_pos, k_neg, wpc) =
                gen_ternary_weights(d_model, d_ffn, 0xF100_0000 + idx as u64);
            let (_, r_pos, r_neg, _) =
                gen_ternary_weights(d_model, d_model, 0xF200_0000 + idx as u64);
            let (k_pack, in_w) =
                repack_row_major_2bit_from_bitplanes(&k_pos, &k_neg, d_model, d_ffn, wpc);
            let (r_pack, in_w_r) =
                repack_row_major_2bit_from_bitplanes(&r_pos, &r_neg, d_model, d_model, wpc);
            assert_eq!(in_w, in_w_r);

            let mut packed_kr = Vec::with_capacity(k_pack.len() + r_pack.len());
            packed_kr.extend_from_slice(&k_pack);
            packed_kr.extend_from_slice(&r_pack);

            let mut rng = 0xF300_0000 + idx as u64;
            let mut xk: Vec<f32> = (0..d_model)
                .map(|_| {
                    let u = (splitmix64(&mut rng) >> 40) as f32 / ((1u32 << 24) as f32);
                    (u * 2.0 - 1.0) * 3.1
                })
                .collect();
            let xr: Vec<f32> = (0..d_model)
                .map(|_| {
                    let u = (splitmix64(&mut rng) >> 40) as f32 / ((1u32 << 24) as f32);
                    (u * 2.0 - 1.0) * 2.7
                })
                .collect();

            // Simulate CmixKPruneConfig zeroing half of xk while keeping xr untouched
            for (i, v) in xk.iter_mut().enumerate() {
                if i % 2 == 0 {
                    *v = 0.0;
                }
            }
            let mut x_kr = Vec::with_capacity(2 * d_model);
            x_kr.extend_from_slice(&xk);
            x_kr.extend_from_slice(&xr);

            let gamma_k = 0.1875_f32;
            let gamma_r = 0.25_f32;
            let exp_k = int8_bitlinear_2bit_gemv_cpu(&xk, &k_pack, d_model, d_ffn, in_w, gamma_k);
            let exp_r =
                int8_bitlinear_2bit_gemv_cpu(&xr, &r_pack, d_model, d_model, in_w, gamma_r);

            let mut got_k = vec![0.0_f32; d_ffn];
            let mut got_r = vec![0.0_f32; d_model];
            let mut scratch = vec![0i32; in_w * 16];
            int8_bitlinear_kr_fused_into_cpu(
                &x_kr,
                &packed_kr,
                d_model,
                d_ffn,
                in_w,
                gamma_k,
                gamma_r,
                &mut got_k,
                &mut got_r,
                &mut scratch,
            );

            assert_eq!(max_abs_diff(&got_k, &exp_k), 0.0);
            assert_eq!(max_abs_diff(&got_r, &exp_r), 0.0);
        }
    }

    #[test]
    fn phase2_shared_memory_fusion_guards_cover_125m_500m_1p5b_and_3b_safely() {
        // 125M, 500M, 1.5B, 3B with dynamic decay rank 64 all fit strictly under 16 KiB cap
        for &(d_model, rank) in &[(768usize, 64usize), (1280, 64), (2048, 64), (2560, 64)] {
            assert!(can_fuse_ln_tmix_shift_lora(d_model, true, rank));
            assert!(can_fuse_vproj_tmix_shift_lora(d_model, true, rank));
        }
        // Static decay fits up to MAX_SHARED_FAST_DIM (3072)
        assert!(can_fuse_vproj_tmix_shift_lora(3072, false, 0));
        assert!(!can_fuse_vproj_tmix_shift_lora(4096, false, 0));
        // 7B (d=4096) cleanly falls back
        assert!(!can_fuse_ln_tmix_shift_lora(4096, true, 64));
        assert!(!can_fuse_vproj_tmix_shift_lora(4096, true, 64));
        // Oversized rank (> 256) cleanly falls back
        assert!(!can_fuse_ln_tmix_shift_lora(1280, true, 512));
        assert!(!can_fuse_vproj_tmix_shift_lora(1280, true, 512));
    }
}
