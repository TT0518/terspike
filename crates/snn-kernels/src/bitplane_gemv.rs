//! BitPlane-SNN Ternary `AND + POPCNT` GEMV kernel (CubeCL 0.11.4 + CPU reference).
//!
//! Implements Section 2.4 of `design_snn_bitnet.md`:
//! - Binary spikes `s in {0, 1}^{d_in}` packed 32 channels per `u32` word (`words_per_col = ceil(d_in / 32)`).
//! - Ternary weights `W_q in {-1, 0, +1}^{d_in x d_out}` packed into two column-major bit-planes:
//!   `pos_masks[j * words_per_col + w]` (`+1` bits) and `neg_masks[j * words_per_col + w]` (`-1` bits).
//! - Inner loop uses zero-word skipping (`if s != 0`) and bitwise `AND + count_ones()`
//!   (`__popc` on CUDA, `popcount` on Metal, `countBits` on Vulkan/SPIR-V), performing zero
//!   floating-point multiplications in the inner loop and a single final scale `acc as f32 * gamma`.
//! - Uses GPU shared memory (`Shared::<[u32]>::new_slice`) to cache `spike_words` across all
//!   output-channel threads in a workgroup when `words_per_col <= MAX_SHARED_WORDS`, with an
//!   automatic global-memory fallback kernel for larger `words_per_col`.

use cubecl::prelude::*;
use cubecl::server::Handle;

/// Maximum number of `u32` spike words cached in GPU shared memory (2,048 words = 8 KB = 65,536
/// input channels). Inputs exceeding this threshold automatically fall back to the global-memory
/// kernel.
pub const MAX_SHARED_WORDS: usize = 2048;

/// Default workgroup size (threads per cube) for BitPlane-SNN GEMV kernels.
const GEMV_CUBE_DIM: u32 = 256;

/// Maximum number of ISN bit-planes supported by the fused GPU kernel (covers `D <= 65535`).
pub const MAX_ISN_PLANES: usize = 16;

/// Floor constant for per-token AbsMax INT8 activation scale `alpha` (matches `snn_model`).
pub const INT8_ACT_EPS: f32 = 1e-5_f32;

/// Symmetric INT8 activation quantization range maximum (`127.0`, matches `snn_model`).
pub const INT8_ACT_QMAX: f32 = 127.0_f32;

/// Maximum 1D workgroup count per dispatch dimension on Vulkan/WGPU (`65535`).
const MAX_WORKGROUPS_X: u32 = 65_535;

/// Computes a safe `CubeCount` for `total_threads` that stays 1D when `<= 65535` cubes and
/// wraps into a 2D grid (`65535 x ceil(cubes / 65535)`) for very large dispatches.
#[inline]
pub(crate) fn cube_count_for_threads(total_threads: usize, cube_dim_x: u32) -> CubeCount {
    let cubes = (total_threads as u32).div_ceil(cube_dim_x.max(1)).max(1);
    if cubes <= MAX_WORKGROUPS_X {
        CubeCount::Static(cubes, 1, 1)
    } else {
        CubeCount::Static(MAX_WORKGROUPS_X, cubes.div_ceil(MAX_WORKGROUPS_X), 1)
    }
}

/// Packs binary spike activations (`s > 0.0` => bit `1`, else `0`) into `ceil(d_in / 32)` `u32`
/// words (32 input channels per word, LSB-first).
///
/// Layout matches `PackedBitLinear::pack_spikes` in `snn-model`.
pub fn pack_spikes_cpu(spikes: &[f32]) -> Vec<u32> {
    let words = spikes.len().div_ceil(32);
    let mut packed = vec![0u32; words];
    for (i, &s) in spikes.iter().enumerate() {
        if s > 0.0_f32 {
            packed[i / 32] |= 1u32 << (i % 32);
        }
    }
    packed
}

/// Packs integer spike activations (`S in {0, ..., max_spike_level}`) into LSB-first bit-planes
/// (`plane[b]` carries bit `b` with weight `2^b`) for multiplication-free ISN (`D > 1`)
/// `AND + POPCNT` inference.
///
/// Layout matches `PackedBitLinear::pack_isn_spikes` in `snn-model`.
pub fn pack_isn_spikes_cpu(spikes: &[f32], max_spike_level: u32) -> Vec<Vec<u32>> {
    if max_spike_level <= 1 {
        let words = spikes.len().div_ceil(32);
        let mut packed = vec![0u32; words];
        for (i, &s) in spikes.iter().enumerate() {
            if s > 0.5_f32 {
                packed[i / 32] |= 1u32 << (i % 32);
            }
        }
        return vec![packed];
    }

    let n_bits = (u32::BITS - max_spike_level.leading_zeros()) as usize;
    let words = spikes.len().div_ceil(32);
    let mut planes = vec![vec![0u32; words]; n_bits];
    for (i, &s) in spikes.iter().enumerate() {
        let level = (s.round().max(0.0_f32) as u32).min(max_spike_level);
        if level == 0 {
            continue;
        }
        let word_idx = i / 32;
        let bit = 1u32 << (i % 32);
        for (p, plane) in planes.iter_mut().enumerate() {
            if ((level >> p) & 1) != 0 {
                plane[word_idx] |= bit;
            }
        }
    }
    planes
}

/// Packs row-major ternary weights `weights_q` of shape `[d_in, d_out]` (`-1, 0, +1`) into
/// column-major `pos_masks` and `neg_masks` of length `d_out * words_per_col`, where output
/// channel `j` starts at `base = j * words_per_col`.
///
/// Returns `(pos_masks, neg_masks, words_per_col)`.
pub fn pack_ternary_weights_cpu(
    weights_q: &[i8],
    d_in: usize,
    d_out: usize,
) -> (Vec<u32>, Vec<u32>, usize) {
    assert_eq!(
        weights_q.len(),
        d_in * d_out,
        "weights_q length {} does not match d_in={d_in} * d_out={d_out}",
        weights_q.len()
    );
    let words_per_col = d_in.div_ceil(32);
    let mut pos_masks = vec![0u32; d_out * words_per_col];
    let mut neg_masks = vec![0u32; d_out * words_per_col];

    for i in 0..d_in {
        let word = i / 32;
        let bit = 1u32 << (i % 32);
        let row_offset = i * d_out;
        for j in 0..d_out {
            let w = weights_q[row_offset + j];
            let dst = j * words_per_col + word;
            if w > 0 {
                pos_masks[dst] |= bit;
            } else if w < 0 {
                neg_masks[dst] |= bit;
            }
        }
    }

    (pos_masks, neg_masks, words_per_col)
}

/// Pure-Rust CPU reference BitPlane-SNN ternary `AND + POPCNT` GEMV.
///
/// Always available (including under default `--features cpu` with zero GPU dependencies).
pub fn bitplane_gemv_cpu(
    spike_words: &[u32],
    pos_masks: &[u32],
    neg_masks: &[u32],
    d_out: usize,
    words_per_col: usize,
    gamma: f32,
) -> Vec<f32> {
    assert_eq!(spike_words.len(), words_per_col);
    assert_eq!(pos_masks.len(), d_out * words_per_col);
    assert_eq!(neg_masks.len(), d_out * words_per_col);

    let mut out = vec![0.0_f32; d_out];
    for (j, out_j) in out.iter_mut().enumerate() {
        let base = j * words_per_col;
        let mut acc: i32 = 0;
        for (w, &s) in spike_words.iter().enumerate() {
            if s == 0 {
                continue;
            }
            let pos = (s & pos_masks[base + w]).count_ones() as i32;
            let neg = (s & neg_masks[base + w]).count_ones() as i32;
            acc += pos - neg;
        }
        *out_j = (acc as f32) * gamma;
    }
    out
}

/// Pure-Rust CPU reference ISN (`D >= 1`) bit-sliced BitPlane-SNN ternary `AND + POPCNT` GEMV.
///
/// Accumulates `sum_{p=0..num_planes} (2^p * (popcnt(plane_p & pos) - popcnt(plane_p & neg)))`
/// with zero-word skipping and a single final multiply by `gamma`.
pub fn bitplane_gemv_isn_cpu(
    bit_planes: &[Vec<u32>],
    pos_masks: &[u32],
    neg_masks: &[u32],
    d_out: usize,
    words_per_col: usize,
    gamma: f32,
) -> Vec<f32> {
    assert!(
        !bit_planes.is_empty(),
        "bit_planes must contain at least one plane"
    );
    assert!(
        bit_planes.len() <= MAX_ISN_PLANES,
        "bit_planes count ({}) exceeds MAX_ISN_PLANES ({MAX_ISN_PLANES})",
        bit_planes.len()
    );
    if bit_planes.len() == 1 {
        return bitplane_gemv_cpu(
            &bit_planes[0],
            pos_masks,
            neg_masks,
            d_out,
            words_per_col,
            gamma,
        );
    }
    for (p, plane) in bit_planes.iter().enumerate() {
        assert_eq!(
            plane.len(),
            words_per_col,
            "bit_planes[{p}] length {} != words_per_col {words_per_col}",
            plane.len()
        );
    }
    assert_eq!(pos_masks.len(), d_out * words_per_col);
    assert_eq!(neg_masks.len(), d_out * words_per_col);

    let mut out = vec![0.0_f32; d_out];
    for (j, out_j) in out.iter_mut().enumerate() {
        let base = j * words_per_col;
        let mut acc: i64 = 0;
        for (p, plane) in bit_planes.iter().enumerate() {
            let mut plane_acc: i32 = 0;
            for (w, &s) in plane.iter().enumerate() {
                if s == 0 {
                    continue;
                }
                let pos = (s & pos_masks[base + w]).count_ones() as i32;
                let neg = (s & neg_masks[base + w]).count_ones() as i32;
                plane_acc += pos - neg;
            }
            acc += (plane_acc as i64) << p;
        }
        *out_j = (acc as f32) * gamma;
    }
    out
}

/// CubeCL 0.11.4 Shared-Memory BitPlane-SNN Ternary `AND + POPCNT` GEMV Kernel.
///
/// Collaboratively loads `spike_words[0..words_per_col]` into on-chip GPU shared memory once per
/// cube (`CUBE_DIM` threads), synchronizes with `sync_cube()`, then each thread computes one
/// output channel `j = ABSOLUTE_POS` using zero-word skipping + `AND` + `count_ones()`.
#[cube(launch)]
pub fn bitplane_gemv_shared_kernel(
    spike_words: &[u32],
    pos_masks: &[u32],
    neg_masks: &[u32],
    out: &mut [f32],
    d_out: u32,
    words_per_col: u32,
    gamma: f32,
    #[comptime] shared_capacity: usize,
) {
    let mut shared_spikes = Shared::<[u32]>::new_slice(shared_capacity);

    let words = words_per_col as usize;
    let tid = UNIT_POS as usize;
    let stride = CUBE_DIM as usize;

    for w in range_stepped(tid, words, stride) {
        shared_spikes[w] = spike_words[w];
    }
    sync_cube();

    let j = ABSOLUTE_POS;
    if j >= d_out as usize {
        terminate!();
    }

    let base = j * words;
    let mut acc = i32::new(0);

    for w in 0..words {
        let s = shared_spikes[w];
        if s != 0u32 {
            let pos_bits = (s & pos_masks[base + w]).count_ones();
            let neg_bits = (s & neg_masks[base + w]).count_ones();
            acc += i32::cast_from(pos_bits) - i32::cast_from(neg_bits);
        }
    }

    out[j] = f32::cast_from(acc) * gamma;
}

/// CubeCL 0.11.4 Global-Memory Fallback BitPlane-SNN Ternary `AND + POPCNT` GEMV Kernel.
///
/// Used safely when `words_per_col > MAX_SHARED_WORDS` (more than 65,536 input channels), reading
/// `spike_words` directly from global/L2-cached memory with identical zero-word skip + `AND +
/// count_ones()` arithmetic.
#[cube(launch)]
pub fn bitplane_gemv_global_kernel(
    spike_words: &[u32],
    pos_masks: &[u32],
    neg_masks: &[u32],
    out: &mut [f32],
    d_out: u32,
    words_per_col: u32,
    gamma: f32,
) {
    let j = ABSOLUTE_POS;
    if j >= d_out as usize {
        terminate!();
    }

    let words = words_per_col as usize;
    let base = j * words;
    let mut acc = i32::new(0);

    for w in 0..words {
        let s = spike_words[w];
        if s != 0u32 {
            let pos_bits = (s & pos_masks[base + w]).count_ones();
            let neg_bits = (s & neg_masks[base + w]).count_ones();
            acc += i32::cast_from(pos_bits) - i32::cast_from(neg_bits);
        }
    }

    out[j] = f32::cast_from(acc) * gamma;
}

/// CubeCL 0.11.4 Fused Shared-Memory ISN (`D > 1`) BitPlane-SNN Ternary `AND + POPCNT` GEMV Kernel.
///
/// Takes `num_planes` bit-planes flattened into `bit_planes_flat` with layout
/// `[num_planes * words_per_col]` (plane `p` at `p * words_per_col + w`, representing bit
/// weight `2^p`). Collaboratively loads all `num_planes * words_per_col` spike words into
/// on-chip shared memory once per workgroup, skips word indices where every plane is zero,
/// loads `pos_masks[base + w]` and `neg_masks[base + w]` only once per active word across all
/// planes, and accumulates `2^p * (popcnt(s & pos) - popcnt(s & neg))` via unsigned bitwise
/// `AND + count_ones() + left-shift` (zero floating-point multiplications in the inner loop).
#[cube(launch)]
pub fn bitplane_gemv_isn_kernel(
    bit_planes_flat: &[u32],
    pos_masks: &[u32],
    neg_masks: &[u32],
    out: &mut [f32],
    d_out: u32,
    words_per_col: u32,
    num_planes: u32,
    gamma: f32,
    #[comptime] shared_capacity: usize,
) {
    let mut shared_planes = Shared::<[u32]>::new_slice(shared_capacity);

    let words = words_per_col as usize;
    let planes = num_planes as usize;
    let total_spike_words = planes * words;
    let tid = UNIT_POS as usize;
    let stride = CUBE_DIM as usize;

    for idx in range_stepped(tid, total_spike_words, stride) {
        shared_planes[idx] = bit_planes_flat[idx];
    }
    sync_cube();

    let j = ABSOLUTE_POS;
    if j >= d_out as usize {
        terminate!();
    }

    let base = j * words;
    let mut pos_acc = u32::new(0);
    let mut neg_acc = u32::new(0);

    for w in 0..words {
        let mut any_active = u32::new(0);
        for p in 0..planes {
            any_active |= shared_planes[p * words + w];
        }
        if any_active != 0u32 {
            let pos_w = pos_masks[base + w];
            let neg_w = neg_masks[base + w];
            for p in 0..planes {
                let s = shared_planes[p * words + w];
                if s != 0u32 {
                    let shift = u32::cast_from(p);
                    pos_acc += (s & pos_w).count_ones() << shift;
                    neg_acc += (s & neg_w).count_ones() << shift;
                }
            }
        }
    }

    let acc = i32::cast_from(pos_acc) - i32::cast_from(neg_acc);
    out[j] = f32::cast_from(acc) * gamma;
}

/// CubeCL 0.11.4 Global-Memory Fallback Fused ISN (`D > 1`) BitPlane-SNN GEMV Kernel.
///
/// Used safely when `num_planes * words_per_col > MAX_SHARED_WORDS`, reading `bit_planes_flat`
/// directly from global/L2-cached memory while still reusing `pos_masks`/`neg_masks` across all
/// bit-planes per active word.
#[cube(launch)]
pub fn bitplane_gemv_isn_global_kernel(
    bit_planes_flat: &[u32],
    pos_masks: &[u32],
    neg_masks: &[u32],
    out: &mut [f32],
    d_out: u32,
    words_per_col: u32,
    num_planes: u32,
    gamma: f32,
) {
    let j = ABSOLUTE_POS;
    if j >= d_out as usize {
        terminate!();
    }

    let words = words_per_col as usize;
    let planes = num_planes as usize;
    let base = j * words;
    let mut pos_acc = u32::new(0);
    let mut neg_acc = u32::new(0);

    for w in 0..words {
        let mut any_active = u32::new(0);
        for p in 0..planes {
            any_active |= bit_planes_flat[p * words + w];
        }
        if any_active != 0u32 {
            let pos_w = pos_masks[base + w];
            let neg_w = neg_masks[base + w];
            for p in 0..planes {
                let s = bit_planes_flat[p * words + w];
                if s != 0u32 {
                    let shift = u32::cast_from(p);
                    pos_acc += (s & pos_w).count_ones() << shift;
                    neg_acc += (s & neg_w).count_ones() << shift;
                }
            }
        }
    }

    let acc = i32::cast_from(pos_acc) - i32::cast_from(neg_acc);
    out[j] = f32::cast_from(acc) * gamma;
}

/// Computes a compact power-of-two shared-memory bucket size in `[32, MAX_SHARED_WORDS]` so
/// CubeCL compiles only a handful of cached specializations instead of one per `words_per_col`.
#[inline]
fn shared_capacity_bucket(words_per_col: usize) -> usize {
    words_per_col.max(32).next_power_of_two().min(MAX_SHARED_WORDS)
}

/// Launches the BitPlane-SNN Ternary `AND + POPCNT` GEMV kernel on `client`.
///
/// Automatically selects [`bitplane_gemv_shared_kernel`] when `words_per_col <= MAX_SHARED_WORDS`
/// and falls back safely to [`bitplane_gemv_global_kernel`] for larger `words_per_col`.
pub fn launch_bitplane_gemv(
    client: &Client,
    spike_words: Handle,
    pos_masks: Handle,
    neg_masks: Handle,
    d_out: usize,
    words_per_col: usize,
    gamma: f32,
) -> Handle {
    if words_per_col <= MAX_SHARED_WORDS {
        launch_bitplane_gemv_shared(
            client,
            spike_words,
            pos_masks,
            neg_masks,
            d_out,
            words_per_col,
            gamma,
        )
    } else {
        launch_bitplane_gemv_global(
            client,
            spike_words,
            pos_masks,
            neg_masks,
            d_out,
            words_per_col,
            gamma,
        )
    }
}

/// Explicitly launches the shared-memory BitPlane-SNN GEMV kernel (`words_per_col <= MAX_SHARED_WORDS`).
pub fn launch_bitplane_gemv_shared(
    client: &Client,
    spike_words: Handle,
    pos_masks: Handle,
    neg_masks: Handle,
    d_out: usize,
    words_per_col: usize,
    gamma: f32,
) -> Handle {
    assert!(
        words_per_col <= MAX_SHARED_WORDS,
        "words_per_col ({words_per_col}) exceeds MAX_SHARED_WORDS ({MAX_SHARED_WORDS}); use launch_bitplane_gemv or launch_bitplane_gemv_global"
    );

    let out = client.empty(d_out.max(1) * size_of::<f32>());
    if d_out == 0 {
        return out;
    }

    let shared_capacity = shared_capacity_bucket(words_per_col);
    let cube_dim = CubeDim::new_1d(GEMV_CUBE_DIM);
    let cube_count = cube_count_for_threads(d_out, GEMV_CUBE_DIM);

    bitplane_gemv_shared_kernel::launch(
        client,
        cube_count,
        cube_dim,
        unsafe { BufferArg::from_raw_parts(spike_words, words_per_col.max(1)) },
        unsafe { BufferArg::from_raw_parts(pos_masks, (d_out * words_per_col).max(1)) },
        unsafe { BufferArg::from_raw_parts(neg_masks, (d_out * words_per_col).max(1)) },
        unsafe { BufferArg::from_raw_parts(out.clone(), d_out) },
        d_out as u32,
        words_per_col as u32,
        gamma,
        shared_capacity,
    );

    out
}

/// Explicitly launches the global-memory fallback BitPlane-SNN GEMV kernel.
pub fn launch_bitplane_gemv_global(
    client: &Client,
    spike_words: Handle,
    pos_masks: Handle,
    neg_masks: Handle,
    d_out: usize,
    words_per_col: usize,
    gamma: f32,
) -> Handle {
    let out = client.empty(d_out.max(1) * size_of::<f32>());
    if d_out == 0 {
        return out;
    }

    let cube_dim = CubeDim::new_1d(GEMV_CUBE_DIM);
    let cube_count = cube_count_for_threads(d_out, GEMV_CUBE_DIM);

    bitplane_gemv_global_kernel::launch(
        client,
        cube_count,
        cube_dim,
        unsafe { BufferArg::from_raw_parts(spike_words, words_per_col.max(1)) },
        unsafe { BufferArg::from_raw_parts(pos_masks, (d_out * words_per_col).max(1)) },
        unsafe { BufferArg::from_raw_parts(neg_masks, (d_out * words_per_col).max(1)) },
        unsafe { BufferArg::from_raw_parts(out.clone(), d_out) },
        d_out as u32,
        words_per_col as u32,
        gamma,
    );

    out
}

/// Host convenience wrapper that uploads slices, executes [`launch_bitplane_gemv`], and reads back
/// `out [d_out]`.
pub fn bitplane_gemv_gpu(
    client: &Client,
    spike_words: &[u32],
    pos_masks: &[u32],
    neg_masks: &[u32],
    d_out: usize,
    words_per_col: usize,
    gamma: f32,
) -> Vec<f32> {
    assert_eq!(spike_words.len(), words_per_col);
    assert_eq!(pos_masks.len(), d_out * words_per_col);
    assert_eq!(neg_masks.len(), d_out * words_per_col);

    if d_out == 0 {
        return Vec::new();
    }
    if words_per_col == 0 {
        return vec![0.0_f32; d_out];
    }

    let spike_handle = client.create_from_slice(u32::as_bytes(spike_words));
    let pos_handle = client.create_from_slice(u32::as_bytes(pos_masks));
    let neg_handle = client.create_from_slice(u32::as_bytes(neg_masks));

    let out_handle = launch_bitplane_gemv(
        client,
        spike_handle,
        pos_handle,
        neg_handle,
        d_out,
        words_per_col,
        gamma,
    );

    let out_bytes = client
        .read_one(out_handle)
        .expect("failed to read BitPlane GEMV output from GPU");
    f32::from_bytes(&out_bytes)[..d_out].to_vec()
}

/// Flattens `bit_planes` (`num_planes` vectors of length `words_per_col`) into a contiguous
/// `[num_planes * words_per_col]` buffer for single-launch GPU ISN GEMV.
fn flatten_bit_planes(bit_planes: &[Vec<u32>], words_per_col: usize) -> Vec<u32> {
    assert!(
        !bit_planes.is_empty(),
        "bit_planes must contain at least one plane"
    );
    assert!(
        bit_planes.len() <= MAX_ISN_PLANES,
        "bit_planes count ({}) exceeds MAX_ISN_PLANES ({MAX_ISN_PLANES})",
        bit_planes.len()
    );
    let mut flat = Vec::with_capacity(bit_planes.len() * words_per_col);
    for (p, plane) in bit_planes.iter().enumerate() {
        assert_eq!(
            plane.len(),
            words_per_col,
            "bit_planes[{p}] length {} != words_per_col {words_per_col}",
            plane.len()
        );
        flat.extend_from_slice(plane);
    }
    flat
}

/// Launches the fused ISN (`D >= 1`) BitPlane-SNN Ternary `AND + POPCNT` GEMV kernel on `client`
/// in a single GPU launch.
///
/// - When `num_planes == 1`, delegates to the single-plane binary fast path [`launch_bitplane_gemv`].
/// - When `num_planes * words_per_col <= MAX_SHARED_WORDS`, launches [`bitplane_gemv_isn_kernel`].
/// - Otherwise falls back safely to [`bitplane_gemv_isn_global_kernel`].
#[allow(clippy::too_many_arguments)]
pub fn launch_bitplane_gemv_isn(
    client: &Client,
    bit_planes_flat: Handle,
    pos_masks: Handle,
    neg_masks: Handle,
    d_out: usize,
    words_per_col: usize,
    num_planes: usize,
    gamma: f32,
) -> Handle {
    assert!(
        (1..=MAX_ISN_PLANES).contains(&num_planes),
        "num_planes ({num_planes}) must be in 1..={MAX_ISN_PLANES}"
    );
    if num_planes == 1 {
        return launch_bitplane_gemv(
            client,
            bit_planes_flat,
            pos_masks,
            neg_masks,
            d_out,
            words_per_col,
            gamma,
        );
    }
    if num_planes.saturating_mul(words_per_col) <= MAX_SHARED_WORDS {
        launch_bitplane_gemv_isn_shared(
            client,
            bit_planes_flat,
            pos_masks,
            neg_masks,
            d_out,
            words_per_col,
            num_planes,
            gamma,
        )
    } else {
        launch_bitplane_gemv_isn_global(
            client,
            bit_planes_flat,
            pos_masks,
            neg_masks,
            d_out,
            words_per_col,
            num_planes,
            gamma,
        )
    }
}

/// Explicitly launches the shared-memory fused ISN BitPlane-SNN GEMV kernel
/// (`num_planes * words_per_col <= MAX_SHARED_WORDS`).
#[allow(clippy::too_many_arguments)]
pub fn launch_bitplane_gemv_isn_shared(
    client: &Client,
    bit_planes_flat: Handle,
    pos_masks: Handle,
    neg_masks: Handle,
    d_out: usize,
    words_per_col: usize,
    num_planes: usize,
    gamma: f32,
) -> Handle {
    assert!(
        (1..=MAX_ISN_PLANES).contains(&num_planes),
        "num_planes ({num_planes}) must be in 1..={MAX_ISN_PLANES}"
    );
    let total_spike_words = num_planes * words_per_col;
    assert!(
        total_spike_words <= MAX_SHARED_WORDS,
        "num_planes * words_per_col ({total_spike_words}) exceeds MAX_SHARED_WORDS ({MAX_SHARED_WORDS}); use launch_bitplane_gemv_isn or launch_bitplane_gemv_isn_global"
    );

    let out = client.empty(d_out.max(1) * size_of::<f32>());
    if d_out == 0 {
        return out;
    }

    let shared_capacity = shared_capacity_bucket(total_spike_words);
    let cube_dim = CubeDim::new_1d(GEMV_CUBE_DIM);
    let cube_count = cube_count_for_threads(d_out, GEMV_CUBE_DIM);

    bitplane_gemv_isn_kernel::launch(
        client,
        cube_count,
        cube_dim,
        unsafe { BufferArg::from_raw_parts(bit_planes_flat, total_spike_words.max(1)) },
        unsafe { BufferArg::from_raw_parts(pos_masks, (d_out * words_per_col).max(1)) },
        unsafe { BufferArg::from_raw_parts(neg_masks, (d_out * words_per_col).max(1)) },
        unsafe { BufferArg::from_raw_parts(out.clone(), d_out) },
        d_out as u32,
        words_per_col as u32,
        num_planes as u32,
        gamma,
        shared_capacity,
    );

    out
}

/// Explicitly launches the global-memory fallback fused ISN BitPlane-SNN GEMV kernel.
#[allow(clippy::too_many_arguments)]
pub fn launch_bitplane_gemv_isn_global(
    client: &Client,
    bit_planes_flat: Handle,
    pos_masks: Handle,
    neg_masks: Handle,
    d_out: usize,
    words_per_col: usize,
    num_planes: usize,
    gamma: f32,
) -> Handle {
    assert!(
        (1..=MAX_ISN_PLANES).contains(&num_planes),
        "num_planes ({num_planes}) must be in 1..={MAX_ISN_PLANES}"
    );

    let out = client.empty(d_out.max(1) * size_of::<f32>());
    if d_out == 0 {
        return out;
    }

    let total_spike_words = num_planes * words_per_col;
    let cube_dim = CubeDim::new_1d(GEMV_CUBE_DIM);
    let cube_count = cube_count_for_threads(d_out, GEMV_CUBE_DIM);

    bitplane_gemv_isn_global_kernel::launch(
        client,
        cube_count,
        cube_dim,
        unsafe { BufferArg::from_raw_parts(bit_planes_flat, total_spike_words.max(1)) },
        unsafe { BufferArg::from_raw_parts(pos_masks, (d_out * words_per_col).max(1)) },
        unsafe { BufferArg::from_raw_parts(neg_masks, (d_out * words_per_col).max(1)) },
        unsafe { BufferArg::from_raw_parts(out.clone(), d_out) },
        d_out as u32,
        words_per_col as u32,
        num_planes as u32,
        gamma,
    );

    out
}

/// Host convenience wrapper that uploads ISN bit-planes and weight masks, executes the fused
/// single-launch [`launch_bitplane_gemv_isn`] kernel on GPU, and reads back `out [d_out]`.
pub fn bitplane_gemv_isn_gpu(
    client: &Client,
    bit_planes: &[Vec<u32>],
    pos_masks: &[u32],
    neg_masks: &[u32],
    d_out: usize,
    words_per_col: usize,
    gamma: f32,
) -> Vec<f32> {
    assert_eq!(pos_masks.len(), d_out * words_per_col);
    assert_eq!(neg_masks.len(), d_out * words_per_col);
    let flat_planes = flatten_bit_planes(bit_planes, words_per_col);

    if d_out == 0 {
        return Vec::new();
    }
    if words_per_col == 0 {
        return vec![0.0_f32; d_out];
    }

    let planes_handle = client.create_from_slice(u32::as_bytes(&flat_planes));
    let pos_handle = client.create_from_slice(u32::as_bytes(pos_masks));
    let neg_handle = client.create_from_slice(u32::as_bytes(neg_masks));

    let out_handle = launch_bitplane_gemv_isn(
        client,
        planes_handle,
        pos_handle,
        neg_handle,
        d_out,
        words_per_col,
        bit_planes.len(),
        gamma,
    );

    let out_bytes = client
        .read_one(out_handle)
        .expect("failed to read ISN BitPlane GEMV output from GPU");
    f32::from_bytes(&out_bytes)[..d_out].to_vec()
}

/// GPU-resident packed ternary linear layer holding pre-uploaded `pos_masks` and `neg_masks`
/// bit-planes (2 bit/weight) for repeated zero-upload token-by-token inference.
#[derive(Clone)]
pub struct GpuPackedBitLinear {
    client: Client,
    pos_masks: Handle,
    neg_masks: Handle,
    d_in: usize,
    d_out: usize,
    words_per_col: usize,
    gamma: f32,
}

impl std::fmt::Debug for GpuPackedBitLinear {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("GpuPackedBitLinear")
            .field("d_in", &self.d_in)
            .field("d_out", &self.d_out)
            .field("words_per_col", &self.words_per_col)
            .field("gamma", &self.gamma)
            .finish()
    }
}

impl GpuPackedBitLinear {
    /// Uploads pre-packed bit-plane masks (e.g. from `snn_model::PackedBitLinear`) to GPU memory.
    pub fn from_packed_parts(
        client: Client,
        d_in: usize,
        d_out: usize,
        words_per_col: usize,
        gamma: f32,
        pos_masks: &[u32],
        neg_masks: &[u32],
    ) -> Self {
        assert_eq!(words_per_col, d_in.div_ceil(32));
        assert_eq!(pos_masks.len(), d_out * words_per_col);
        assert_eq!(neg_masks.len(), d_out * words_per_col);

        let pos_handle = if pos_masks.is_empty() {
            client.empty(size_of::<u32>())
        } else {
            client.create_from_slice(u32::as_bytes(pos_masks))
        };
        let neg_handle = if neg_masks.is_empty() {
            client.empty(size_of::<u32>())
        } else {
            client.create_from_slice(u32::as_bytes(neg_masks))
        };

        Self {
            client,
            pos_masks: pos_handle,
            neg_masks: neg_handle,
            d_in,
            d_out,
            words_per_col,
            gamma,
        }
    }

    /// Input dimension `d_in`.
    pub fn d_in(&self) -> usize {
        self.d_in
    }

    /// Output dimension `d_out`.
    pub fn d_out(&self) -> usize {
        self.d_out
    }

    /// Number of 32-bit packed words per output column (`ceil(d_in / 32)`).
    pub fn words_per_col(&self) -> usize {
        self.words_per_col
    }

    /// AbsMean ternary scaling factor `gamma`.
    pub fn gamma(&self) -> f32 {
        self.gamma
    }

    /// Packed 2-bit bit-plane weight size in bytes (`2 * d_out * words_per_col * 4`).
    pub fn packed_bytes(&self) -> usize {
        2 * self.d_out * self.words_per_col * size_of::<u32>()
    }

    /// Runs BitPlane `AND + POPCNT` GEMV on an already-uploaded GPU `spike_words` handle.
    pub fn forward_packed_handle(&self, spike_words: Handle) -> Handle {
        launch_bitplane_gemv(
            &self.client,
            spike_words,
            self.pos_masks.clone(),
            self.neg_masks.clone(),
            self.d_out,
            self.words_per_col,
            self.gamma,
        )
    }

    /// Uploads packed `spike_words`, runs GPU BitPlane `AND + POPCNT` GEMV, and returns `Vec<f32>`.
    pub fn forward_packed(&self, spike_words: &[u32]) -> Vec<f32> {
        assert_eq!(spike_words.len(), self.words_per_col);
        if self.d_out == 0 {
            return Vec::new();
        }
        if self.words_per_col == 0 {
            return vec![0.0_f32; self.d_out];
        }
        let spike_handle = self.client.create_from_slice(u32::as_bytes(spike_words));
        let out_handle = self.forward_packed_handle(spike_handle);
        let out_bytes = self
            .client
            .read_one(out_handle)
            .expect("failed to read GpuPackedBitLinear output");
        f32::from_bytes(&out_bytes)[..self.d_out].to_vec()
    }

    /// Runs fused single-launch ISN (`D >= 1`) BitPlane `AND + POPCNT` GEMV on an already-uploaded
    /// GPU `bit_planes_flat` handle of layout `[num_planes * words_per_col]`.
    pub fn forward_isn_handle(&self, bit_planes_flat: Handle, num_planes: usize) -> Handle {
        launch_bitplane_gemv_isn(
            &self.client,
            bit_planes_flat,
            self.pos_masks.clone(),
            self.neg_masks.clone(),
            self.d_out,
            self.words_per_col,
            num_planes,
            self.gamma,
        )
    }

    /// Uploads bit-sliced ISN spike planes (`bit_planes[b]` has weight `2^b`), runs the fused
    /// single-launch GPU `bitplane_gemv_isn_kernel` (or global fallback), and returns `Vec<f32>`.
    ///
    /// Delegates to [`Self::forward_packed`] when `bit_planes.len() == 1`.
    pub fn forward_isn(&self, bit_planes: &[Vec<u32>]) -> Vec<f32> {
        let flat = flatten_bit_planes(bit_planes, self.words_per_col);
        if self.d_out == 0 {
            return Vec::new();
        }
        if self.words_per_col == 0 {
            return vec![0.0_f32; self.d_out];
        }
        if bit_planes.len() == 1 {
            return self.forward_packed(&bit_planes[0]);
        }
        let planes_handle = self.client.create_from_slice(u32::as_bytes(&flat));
        let out_handle = self.forward_isn_handle(planes_handle, bit_planes.len());
        let out_bytes = self
            .client
            .read_one(out_handle)
            .expect("failed to read GpuPackedBitLinear ISN output");
        f32::from_bytes(&out_bytes)[..self.d_out].to_vec()
    }

    /// Alias for [`Self::forward_isn`] executing bit-sliced ISN (`D > 1`) BitPlane GEMV on GPU.
    #[inline]
    pub fn forward_gpu_isn(&self, bit_planes: &[Vec<u32>]) -> Vec<f32> {
        self.forward_isn(bit_planes)
    }

    /// Convenience helper: packs `spikes` according to `max_spike_level` and runs multiplication-free
    /// GPU BitPlane `AND + POPCNT` inference (binary fast path for `D <= 1`, fused ISN for `D > 1`).
    pub fn forward_spikes(&self, spikes: &[f32], max_spike_level: u32) -> Vec<f32> {
        assert_eq!(
            spikes.len(),
            self.d_in,
            "spikes length {} != d_in {}",
            spikes.len(),
            self.d_in
        );
        if max_spike_level <= 1 {
            let words = pack_spikes_cpu(spikes);
            self.forward_packed(&words)
        } else {
            let planes = pack_isn_spikes_cpu(spikes, max_spike_level);
            self.forward_isn(&planes)
        }
    }
}

// ============================================================================
// Phase 4B: BitPlane INT8 GEMV (2-bit Packed Ternary Weights x INT8 Activations)
// ============================================================================

/// Quantizes continuous token activations `x` via per-token AbsMax INT8 matching `snn_model`:
/// - `alpha = max(max(|x|), 1e-5)`
/// - `x_q[i] = clamp(round_ties_even(x[i] * 127.0 / alpha), -128, 127)` (stored as `i32`)
/// - `act_scale = alpha / 127.0`
///
/// Returns `(x_q, act_scale)`.
pub fn quantize_int8_absmax_cpu(x: &[f32]) -> (Vec<i32>, f32) {
    let alpha = x
        .iter()
        .fold(0.0_f32, |m, &v| m.max(v.abs()))
        .max(INT8_ACT_EPS);
    let x_q: Vec<i32> = x
        .iter()
        .map(|&v| {
            ((v * INT8_ACT_QMAX) / alpha)
                .round_ties_even()
                .clamp(-128.0_f32, 127.0_f32) as i32
        })
        .collect();
    let act_scale = alpha / INT8_ACT_QMAX;
    (x_q, act_scale)
}

/// Pure-Rust CPU reference multiplication-free 2-bit BitPlane INT8 GEMV.
///
/// Computes `out[j] = (gamma * act_scale) * sum_i (W_q[i, j] * x_q[i])` using ONLY integer
/// additions and subtractions driven by `pos_masks`/`neg_masks` bit iteration (`trailing_zeros`),
/// with zero floating-point multiplications inside the dot product.
#[allow(clippy::too_many_arguments)]
pub fn bitplane_int8_gemv_cpu(
    x_q: &[i32],
    act_scale: f32,
    pos_masks: &[u32],
    neg_masks: &[u32],
    d_in: usize,
    d_out: usize,
    words_per_col: usize,
    gamma: f32,
) -> Vec<f32> {
    assert_eq!(x_q.len(), d_in, "x_q length {} != d_in {d_in}", x_q.len());
    assert_eq!(
        words_per_col,
        d_in.div_ceil(32),
        "words_per_col ({words_per_col}) != ceil(d_in / 32) ({})",
        d_in.div_ceil(32)
    );
    assert_eq!(pos_masks.len(), d_out * words_per_col);
    assert_eq!(neg_masks.len(), d_out * words_per_col);

    if d_out == 0 {
        return Vec::new();
    }
    if d_in == 0 {
        return vec![0.0_f32; d_out];
    }

    let scale = act_scale * gamma;
    let tail_bits = d_in % 32;
    let tail_mask = if tail_bits == 0 {
        u32::MAX
    } else {
        (1u32 << tail_bits) - 1
    };
    let mut out = vec![0.0_f32; d_out];

    for (j, out_j) in out.iter_mut().enumerate() {
        let base = j * words_per_col;
        let mut acc: i32 = 0;

        for w in 0..words_per_col {
            let valid_mask = if w + 1 == words_per_col {
                tail_mask
            } else {
                u32::MAX
            };
            let row_base = w * 32;
            let mut pos = pos_masks[base + w] & valid_mask;
            while pos != 0 {
                let bit = pos.trailing_zeros() as usize;
                acc += x_q[row_base + bit];
                pos &= pos - 1;
            }
            let mut neg = neg_masks[base + w] & valid_mask;
            while neg != 0 {
                let bit = neg.trailing_zeros() as usize;
                acc -= x_q[row_base + bit];
                neg &= neg - 1;
            }
        }

        *out_j = (acc as f32) * scale;
    }

    out
}

/// CubeCL 0.11.4 Shared-Memory 2-bit BitPlane INT8 GEMV Kernel (`d_in <= MAX_SHARED_WORDS`).
///
/// Collaboratively loads quantized activations `x_q[0..d_in]` into on-chip shared memory
/// (`Shared::<[i32]>::new_slice`, zero-padded to `words_per_col * 32`), synchronizes with
/// `sync_cube()` before guarding `j >= d_out`, and computes each output channel `j` using
/// zero-word skipping + branchless bit-selected integer add/sub (ZERO floating-point or integer
/// multiplications inside the dot product), scaling once at the end by `scale = act_scale * gamma`.
#[cube(launch)]
pub fn bitplane_int8_gemv_shared_kernel(
    x_q: &[i32],
    pos_masks: &[u32],
    neg_masks: &[u32],
    out: &mut [f32],
    d_in: u32,
    d_out: u32,
    words_per_col: u32,
    scale: f32,
    #[comptime] shared_capacity: usize,
) {
    let mut shared_x = Shared::<[i32]>::new_slice(shared_capacity);

    let n_in = d_in as usize;
    let words = words_per_col as usize;
    let padded_elems = words * 32usize;
    let tid = UNIT_POS as usize;
    let stride = CUBE_DIM as usize;

    for idx in range_stepped(tid, padded_elems, stride) {
        if idx < n_in {
            shared_x[idx] = x_q[idx];
        } else {
            shared_x[idx] = i32::new(0);
        }
    }
    sync_cube();

    let j = ABSOLUTE_POS;
    if j >= d_out as usize {
        terminate!();
    }

    let base = j * words;
    let mut acc = i32::new(0);

    for w in 0..words {
        let mut pos = pos_masks[base + w];
        let mut neg = neg_masks[base + w];
        if (pos | neg) != 0u32 {
            let base_i = w * 32usize;
            for b in 0..32usize {
                let x_val = shared_x[base_i + b];
                acc += select((pos & 1u32) != 0u32, x_val, i32::new(0));
                acc -= select((neg & 1u32) != 0u32, x_val, i32::new(0));
                pos >>= 1u32;
                neg >>= 1u32;
            }
        }
    }

    out[j] = f32::cast_from(acc) * scale;
}

/// CubeCL 0.11.4 Global-Memory Fallback 2-bit BitPlane INT8 GEMV Kernel (`d_in > MAX_SHARED_WORDS`).
///
/// Used safely for large input dimensions (e.g. `d_in = 4096, 8192, 16384`), reading `x_q`
/// directly from global/L1/L2 memory with uniform warp-broadcast access and zero-word skipping,
/// performing ZERO floating-point or integer multiplications inside the dot product.
#[cube(launch)]
pub fn bitplane_int8_gemv_global_kernel(
    x_q: &[i32],
    pos_masks: &[u32],
    neg_masks: &[u32],
    out: &mut [f32],
    d_in: u32,
    d_out: u32,
    words_per_col: u32,
    scale: f32,
) {
    let j = ABSOLUTE_POS;
    if j >= d_out as usize {
        terminate!();
    }

    let n_in = d_in as usize;
    let words = words_per_col as usize;
    let base = j * words;
    let mut acc = i32::new(0);

    for w in 0..words {
        let mut pos = pos_masks[base + w];
        let mut neg = neg_masks[base + w];
        if (pos | neg) != 0u32 {
            let base_i = w * 32usize;
            let rem = n_in - base_i;
            let mut limit = 32usize;
            if rem < 32usize {
                limit = rem;
            }
            for b in 0..limit {
                let x_val = x_q[base_i + b];
                acc += select((pos & 1u32) != 0u32, x_val, i32::new(0));
                acc -= select((neg & 1u32) != 0u32, x_val, i32::new(0));
                pos >>= 1u32;
                neg >>= 1u32;
            }
        }
    }

    out[j] = f32::cast_from(acc) * scale;
}

/// Launches the 2-bit BitPlane INT8 GEMV kernel on `client`.
///
/// Automatically selects [`bitplane_int8_gemv_shared_kernel`] when `d_in <= MAX_SHARED_WORDS`
/// and falls back safely to [`bitplane_int8_gemv_global_kernel`] for larger `d_in` (e.g. 4096,
/// 8192, 16384).
#[allow(clippy::too_many_arguments)]
pub fn launch_bitplane_int8_gemv(
    client: &Client,
    x_q: Handle,
    act_scale: f32,
    pos_masks: Handle,
    neg_masks: Handle,
    d_in: usize,
    d_out: usize,
    words_per_col: usize,
    gamma: f32,
) -> Handle {
    if d_in <= MAX_SHARED_WORDS {
        launch_bitplane_int8_gemv_shared(
            client,
            x_q,
            act_scale,
            pos_masks,
            neg_masks,
            d_in,
            d_out,
            words_per_col,
            gamma,
        )
    } else {
        launch_bitplane_int8_gemv_global(
            client,
            x_q,
            act_scale,
            pos_masks,
            neg_masks,
            d_in,
            d_out,
            words_per_col,
            gamma,
        )
    }
}

/// Explicitly launches the shared-memory 2-bit BitPlane INT8 GEMV kernel
/// (`d_in <= MAX_SHARED_WORDS`).
#[allow(clippy::too_many_arguments)]
pub fn launch_bitplane_int8_gemv_shared(
    client: &Client,
    x_q: Handle,
    act_scale: f32,
    pos_masks: Handle,
    neg_masks: Handle,
    d_in: usize,
    d_out: usize,
    words_per_col: usize,
    gamma: f32,
) -> Handle {
    assert_eq!(words_per_col, d_in.div_ceil(32));
    assert!(
        d_in <= MAX_SHARED_WORDS,
        "d_in ({d_in}) exceeds MAX_SHARED_WORDS ({MAX_SHARED_WORDS}); use launch_bitplane_int8_gemv or launch_bitplane_int8_gemv_global"
    );

    let out = client.empty(d_out.max(1) * size_of::<f32>());
    if d_out == 0 {
        return out;
    }

    let shared_capacity = shared_capacity_bucket(d_in);
    let cube_dim = CubeDim::new_1d(GEMV_CUBE_DIM);
    let cube_count = cube_count_for_threads(d_out, GEMV_CUBE_DIM);
    let scale = act_scale * gamma;

    bitplane_int8_gemv_shared_kernel::launch(
        client,
        cube_count,
        cube_dim,
        unsafe { BufferArg::from_raw_parts(x_q, d_in.max(1)) },
        unsafe { BufferArg::from_raw_parts(pos_masks, (d_out * words_per_col).max(1)) },
        unsafe { BufferArg::from_raw_parts(neg_masks, (d_out * words_per_col).max(1)) },
        unsafe { BufferArg::from_raw_parts(out.clone(), d_out) },
        d_in as u32,
        d_out as u32,
        words_per_col as u32,
        scale,
        shared_capacity,
    );

    out
}

/// Explicitly launches the global-memory fallback 2-bit BitPlane INT8 GEMV kernel.
#[allow(clippy::too_many_arguments)]
pub fn launch_bitplane_int8_gemv_global(
    client: &Client,
    x_q: Handle,
    act_scale: f32,
    pos_masks: Handle,
    neg_masks: Handle,
    d_in: usize,
    d_out: usize,
    words_per_col: usize,
    gamma: f32,
) -> Handle {
    assert_eq!(words_per_col, d_in.div_ceil(32));

    let out = client.empty(d_out.max(1) * size_of::<f32>());
    if d_out == 0 {
        return out;
    }

    let cube_dim = CubeDim::new_1d(GEMV_CUBE_DIM);
    let cube_count = cube_count_for_threads(d_out, GEMV_CUBE_DIM);
    let scale = act_scale * gamma;

    bitplane_int8_gemv_global_kernel::launch(
        client,
        cube_count,
        cube_dim,
        unsafe { BufferArg::from_raw_parts(x_q, d_in.max(1)) },
        unsafe { BufferArg::from_raw_parts(pos_masks, (d_out * words_per_col).max(1)) },
        unsafe { BufferArg::from_raw_parts(neg_masks, (d_out * words_per_col).max(1)) },
        unsafe { BufferArg::from_raw_parts(out.clone(), d_out) },
        d_in as u32,
        d_out as u32,
        words_per_col as u32,
        scale,
    );

    out
}

/// Host convenience wrapper that quantizes `x` via per-token AbsMax INT8, uploads `x_q` and
/// weight bit-planes to `client`, executes [`launch_bitplane_int8_gemv`], and reads back
/// `out [d_out]`.
#[allow(clippy::too_many_arguments)]
pub fn bitplane_int8_gemv_gpu(
    client: &Client,
    x: &[f32],
    pos_masks: &[u32],
    neg_masks: &[u32],
    d_in: usize,
    d_out: usize,
    words_per_col: usize,
    gamma: f32,
) -> Vec<f32> {
    assert_eq!(x.len(), d_in, "x length {} != d_in {d_in}", x.len());
    assert_eq!(words_per_col, d_in.div_ceil(32));
    assert_eq!(pos_masks.len(), d_out * words_per_col);
    assert_eq!(neg_masks.len(), d_out * words_per_col);

    if d_out == 0 {
        return Vec::new();
    }
    if d_in == 0 {
        return vec![0.0_f32; d_out];
    }

    let (x_q, act_scale) = quantize_int8_absmax_cpu(x);
    let x_handle = client.create_from_slice(i32::as_bytes(&x_q));
    let pos_handle = client.create_from_slice(u32::as_bytes(pos_masks));
    let neg_handle = client.create_from_slice(u32::as_bytes(neg_masks));

    let out_handle = launch_bitplane_int8_gemv(
        client,
        x_handle,
        act_scale,
        pos_handle,
        neg_handle,
        d_in,
        d_out,
        words_per_col,
        gamma,
    );

    let out_bytes = client
        .read_one(out_handle)
        .expect("failed to read BitPlane INT8 GEMV output from GPU");
    f32::from_bytes(&out_bytes)[..d_out].to_vec()
}

/// GPU-resident packed 2-bit ternary linear layer for INT8-quantized continuous activations
/// (`--bitlinear-all` projections on GPU).
///
/// Holds pre-uploaded `pos_masks` and `neg_masks` bit-planes (2 bit/weight) in GPU memory for
/// repeated zero-upload token-by-token inference.
#[derive(Clone)]
pub struct GpuPackedInt8BitLinear {
    client: Client,
    pos_masks: Handle,
    neg_masks: Handle,
    d_in: usize,
    d_out: usize,
    words_per_col: usize,
    gamma: f32,
}

impl std::fmt::Debug for GpuPackedInt8BitLinear {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("GpuPackedInt8BitLinear")
            .field("d_in", &self.d_in)
            .field("d_out", &self.d_out)
            .field("words_per_col", &self.words_per_col)
            .field("gamma", &self.gamma)
            .finish()
    }
}

impl GpuPackedInt8BitLinear {
    /// Uploads pre-packed 2-bit bit-plane masks (e.g. from `snn_model::PackedInt8BitLinear`)
    /// to GPU memory.
    pub fn from_packed_parts(
        client: Client,
        d_in: usize,
        d_out: usize,
        words_per_col: usize,
        gamma: f32,
        pos_masks: &[u32],
        neg_masks: &[u32],
    ) -> Self {
        assert_eq!(words_per_col, d_in.div_ceil(32));
        assert_eq!(pos_masks.len(), d_out * words_per_col);
        assert_eq!(neg_masks.len(), d_out * words_per_col);

        let pos_handle = if pos_masks.is_empty() {
            client.empty(size_of::<u32>())
        } else {
            client.create_from_slice(u32::as_bytes(pos_masks))
        };
        let neg_handle = if neg_masks.is_empty() {
            client.empty(size_of::<u32>())
        } else {
            client.create_from_slice(u32::as_bytes(neg_masks))
        };

        Self {
            client,
            pos_masks: pos_handle,
            neg_masks: neg_handle,
            d_in,
            d_out,
            words_per_col,
            gamma,
        }
    }

    /// Input dimension `d_in`.
    pub fn d_in(&self) -> usize {
        self.d_in
    }

    /// Output dimension `d_out`.
    pub fn d_out(&self) -> usize {
        self.d_out
    }

    /// Number of 32-bit packed words per output column (`ceil(d_in / 32)`).
    pub fn words_per_col(&self) -> usize {
        self.words_per_col
    }

    /// AbsMean ternary scaling factor `gamma`.
    pub fn gamma(&self) -> f32 {
        self.gamma
    }

    /// Packed 2-bit bit-plane weight size in bytes (`2 * d_out * words_per_col * 4`).
    pub fn packed_bytes(&self) -> usize {
        2 * self.d_out * self.words_per_col * size_of::<u32>()
    }

    /// Runs 2-bit BitPlane INT8 GEMV on an already-uploaded GPU `x_q` handle (`[d_in] i32`).
    pub fn forward_quantized_handle(&self, x_q: Handle, act_scale: f32) -> Handle {
        launch_bitplane_int8_gemv(
            &self.client,
            x_q,
            act_scale,
            self.pos_masks.clone(),
            self.neg_masks.clone(),
            self.d_in,
            self.d_out,
            self.words_per_col,
            self.gamma,
        )
    }

    /// Uploads pre-quantized INT8 activations `x_q` (`[d_in]`, values in `[-128, 127]`) with
    /// `act_scale = alpha / 127.0`, runs multiplication-free GPU BitPlane INT8 GEMV, and returns
    /// `Vec<f32>`.
    pub fn forward_quantized(&self, x_q: &[i32], act_scale: f32) -> Vec<f32> {
        assert_eq!(
            x_q.len(),
            self.d_in,
            "x_q length {} != d_in {}",
            x_q.len(),
            self.d_in
        );
        if self.d_out == 0 {
            return Vec::new();
        }
        if self.d_in == 0 {
            return vec![0.0_f32; self.d_out];
        }
        let x_handle = self.client.create_from_slice(i32::as_bytes(x_q));
        let out_handle = self.forward_quantized_handle(x_handle, act_scale);
        let out_bytes = self
            .client
            .read_one(out_handle)
            .expect("failed to read GpuPackedInt8BitLinear output");
        f32::from_bytes(&out_bytes)[..self.d_out].to_vec()
    }

    /// Quantizes continuous activations `x` via per-token AbsMax INT8 and runs multiplication-free
    /// GPU BitPlane INT8 GEMV against the GPU-resident 2-bit packed ternary weights.
    pub fn forward(&self, x: &[f32]) -> Vec<f32> {
        assert_eq!(
            x.len(),
            self.d_in,
            "input length {} != d_in {}",
            x.len(),
            self.d_in
        );
        let (x_q, act_scale) = quantize_int8_absmax_cpu(x);
        self.forward_quantized(&x_q, act_scale)
    }
}
