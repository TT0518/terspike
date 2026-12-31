//! `SNNP0003` binary format and packed linear weight containers for RWKV-7
//! Ternary + Spiking PTQ inference.
//!
//! Wire layout (`SNNP0003` v1):
//! - `[0..8]`   : magic bytes `b"SNNP0003"`
//! - `[8..12]`  : format version (`u32` little-endian, `SNNP_V3_VERSION = 1`)
//! - `[12..16]` : header JSON length in bytes (`u32` little-endian)
//! - `[16..]`   : UTF-8 JSON-serialized [`SnnpV3Header`], zero-padded to 64-byte alignment
//! - `[payload_start..]` : 64-byte-aligned tensor payload blobs addressed by
//!   `payload_start + SnnpV3TensorEntry::byte_offset`.
//!
//! All linear weight matrices follow standard PyTorch `[rows, cols]` = `[d_out, d_in]`
//! row-major conventions so `matvec(x, out)` maps `x: [cols] -> out: [rows]`.

use std::collections::HashMap;
use std::fmt;
use std::fs::{self, File};
use std::io::{BufReader, BufWriter, Read, Seek, SeekFrom, Write};
use std::path::{Path, PathBuf};

use serde::{Deserialize, Serialize};
use snn_kernels::bitplane_gemv::{INT8_ACT_EPS, INT8_ACT_QMAX};

/// Magic bytes identifying an `SNNP0003` packed RWKV-7 file.
pub const SNNP_MAGIC_V3: &[u8; 8] = b"SNNP0003";

/// Current `SNNP0003` wire-format version.
pub const SNNP_V3_VERSION: u32 = 1;

/// Canonical architecture identifier written into [`SnnpV3Header::arch_kind`].
pub const SNNP_V3_ARCH_KIND: &str = "rwkv7_ternary_spike";

/// Byte alignment for header padding and every tensor payload blob.
pub const SNNP_V3_ALIGN: usize = 64;

const LAYER_NORM_EPS: f32 = 1e-5;
const STREAM_COPY_BUF_BYTES: usize = 1024 * 1024;

#[inline]
const fn align_up_u64(val: u64, align: u64) -> u64 {
    let rem = val % align;
    if rem == 0 { val } else { val + (align - rem) }
}

#[inline]
const fn align_up_usize(val: usize, align: usize) -> usize {
    let rem = val % align;
    if rem == 0 { val } else { val + (align - rem) }
}

// ============================================================================
// Header Enums & Metadata
// ============================================================================

/// Quantization scope across RWKV-7 TimeMix (`att`) and ChannelMix (`ffn`) projections.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum Rwkv7QuantScope {
    /// Stage 1: TimeMix stays symmetric INT8; ChannelMix FFN is 2-bit ternary + spiking.
    FfnTernary,
    /// Stage 2: Both TimeMix and ChannelMix target 2-bit ternary (with per-layer INT8 fallback).
    FullTernary,
    /// Hybrid: Stage 2 ternary+fallback on a selected layer range, Stage 1 INT8 elsewhere.
    Hybrid,
}

impl Rwkv7QuantScope {
    /// Canonical snake_case identifier.
    #[inline]
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::FfnTernary => "ffn_ternary",
            Self::FullTernary => "full_ternary",
            Self::Hybrid => "hybrid",
        }
    }

    /// Parses a scope name (case-insensitive, trimmed), accepting both kebab-case and snake_case.
    pub fn from_str_opt(s: &str) -> Option<Self> {
        match s.trim().to_ascii_lowercase().as_str() {
            "ffn-ternary" | "ffn_ternary" => Some(Self::FfnTernary),
            "full-ternary" | "full_ternary" => Some(Self::FullTernary),
            "hybrid" => Some(Self::Hybrid),
            _ => None,
        }
    }
}

impl fmt::Display for Rwkv7QuantScope {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(self.as_str())
    }
}

/// FFN post-ReLU^2 spike discretization mode.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum Rwkv7SpikeMode {
    /// 2-level integer spikes `{0, 1, 2}`: `clamp(floor(h / v_th), 0, 2)`.
    Isn2,
    /// Signed bipolar spikes `{-1, 0, +1}` with threshold `v_th`.
    Bipolar,
    /// Continuous `ReLU(k)^2` pass-through (no spike discretization).
    Relu2,
}

impl Rwkv7SpikeMode {
    /// Canonical lowercase identifier.
    #[inline]
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::Isn2 => "isn2",
            Self::Bipolar => "bipolar",
            Self::Relu2 => "relu2",
        }
    }

    /// Parses a spike mode name (case-insensitive, trimmed).
    pub fn from_str_opt(s: &str) -> Option<Self> {
        match s.trim().to_ascii_lowercase().as_str() {
            "isn2" => Some(Self::Isn2),
            "bipolar" => Some(Self::Bipolar),
            "relu2" => Some(Self::Relu2),
            _ => None,
        }
    }
}

impl fmt::Display for Rwkv7SpikeMode {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(self.as_str())
    }
}

/// Weight quantization kind applied to a sub-block (`att` or `ffn`).
#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum LayerQuantKind {
    /// Per-row symmetric INT8 (`[-127, 127]`).
    Int8,
    /// Packed 2-bit ternary (`{-1, 0, +1}`) with scalar `gamma`.
    #[serde(alias = "ternary_2bit")]
    Ternary2Bit,
}

impl LayerQuantKind {
    /// Canonical lowercase identifier (`"int8"` or `"ternary_2bit"`).
    #[inline]
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::Int8 => "int8",
            Self::Ternary2Bit => "ternary_2bit",
        }
    }
}

impl fmt::Display for LayerQuantKind {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(self.as_str())
    }
}

/// Per-layer quantization and spiking metadata stored in [`SnnpV3Header::layer_quant_mask`].
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct LayerQuantMeta {
    /// Zero-based layer index.
    pub layer: usize,
    /// Quantization applied to `att.{r,k,v,o}`.
    pub att_quant: LayerQuantKind,
    /// Quantization applied to `ffn.{key,value}`.
    pub ffn_quant: LayerQuantKind,
    /// Calibrated spike firing threshold `V_th` for FFN `h = ReLU(k)^2`.
    pub v_th: f32,
    /// Optimal post-spike output rescale `c*` applied after `ffn_value`.
    pub out_scale: f32,
    /// Block-wise Walsh-Hadamard transform block size (`0` = disabled, else power of two).
    pub hadamard_block_size: usize,
}

/// Directory entry for a single tensor payload blob in an `SNNP0003` file.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct SnnpV3TensorEntry {
    /// Canonical tensor name (e.g., `"blocks.0.ffn.value.weight"`).
    pub name: String,
    /// Encoded payload type (`"f32"`, `"sym_int8"`, `"ternary_2bit_row"`, `"ternary_2bit_col"`).
    pub dtype: String,
    /// Logical tensor dimensions (e.g., `[rows, cols]`).
    pub shape: Vec<usize>,
    /// Byte offset relative to the 64-byte-aligned payload start.
    pub byte_offset: u64,
    /// Exact payload length in bytes (excluding trailing alignment padding).
    pub byte_len: u64,
}

/// Self-describing JSON header for an `SNNP0003` file.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct SnnpV3Header {
    pub arch_kind: String,
    pub n_layers: usize,
    pub d_model: usize,
    pub d_ffn: usize,
    pub head_size: usize,
    pub n_heads: usize,
    pub vocab_size: usize,
    pub quant_scope: Rwkv7QuantScope,
    pub spike_mode: Rwkv7SpikeMode,
    pub hadamard_block_size: usize,
    pub lm_head_int8: bool,
    pub tokenizer_id: String,
    pub layer_quant_mask: Vec<LayerQuantMeta>,
    pub tensors: Vec<SnnpV3TensorEntry>,
}

impl SnnpV3Header {
    /// Extracts the core [`Rwkv7Config`] dimensions from this header.
    #[inline]
    pub fn config(&self) -> Rwkv7Config {
        Rwkv7Config {
            n_layers: self.n_layers,
            d_model: self.d_model,
            d_ffn: self.d_ffn,
            head_size: self.head_size,
            n_heads: self.n_heads,
            vocab_size: self.vocab_size,
        }
    }
}

// ============================================================================
// Portable SIMD Inner-Loop Helpers (Zero External Crates)
// ============================================================================

#[inline]
pub(crate) fn dot_f32_scalar(a: &[f32], b: &[f32]) -> f32 {
    debug_assert_eq!(a.len(), b.len());
    let n = a.len();
    let chunks = n / 4;
    let rem_start = chunks * 4;
    let mut a0 = 0.0_f32;
    let mut a1 = 0.0_f32;
    let mut a2 = 0.0_f32;
    let mut a3 = 0.0_f32;
    for k in 0..chunks {
        let c = k * 4;
        a0 += a[c] * b[c];
        a1 += a[c + 1] * b[c + 1];
        a2 += a[c + 2] * b[c + 2];
        a3 += a[c + 3] * b[c + 3];
    }
    let mut acc = (a0 + a1) + (a2 + a3);
    for c in rem_start..n {
        acc += a[c] * b[c];
    }
    acc
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
unsafe fn hsum256_ps(v: std::arch::x86_64::__m256) -> f32 {
    use std::arch::x86_64::*;
    let hi = _mm256_extractf128_ps(v, 1);
    let lo = _mm256_castps256_ps128(v);
    let sum128 = _mm_add_ps(lo, hi);
    let shuf = _mm_movehdup_ps(sum128);
    let sums = _mm_add_ps(sum128, shuf);
    let shuf2 = _mm_movehl_ps(shuf, sums);
    _mm_cvtss_f32(_mm_add_ss(sums, shuf2))
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,fma")]
unsafe fn dot_f32_avx2_fma(a: &[f32], b: &[f32]) -> f32 {
    use std::arch::x86_64::*;
    let n = a.len();
    let ap = a.as_ptr();
    let bp = b.as_ptr();
    let mut acc0 = _mm256_setzero_ps();
    let mut acc1 = _mm256_setzero_ps();
    let mut i = 0usize;
    while i + 16 <= n {
        let va0 = unsafe { _mm256_loadu_ps(ap.add(i)) };
        let vb0 = unsafe { _mm256_loadu_ps(bp.add(i)) };
        let va1 = unsafe { _mm256_loadu_ps(ap.add(i + 8)) };
        let vb1 = unsafe { _mm256_loadu_ps(bp.add(i + 8)) };
        acc0 = _mm256_fmadd_ps(va0, vb0, acc0);
        acc1 = _mm256_fmadd_ps(va1, vb1, acc1);
        i += 16;
    }
    while i + 8 <= n {
        let va0 = unsafe { _mm256_loadu_ps(ap.add(i)) };
        let vb0 = unsafe { _mm256_loadu_ps(bp.add(i)) };
        acc0 = _mm256_fmadd_ps(va0, vb0, acc0);
        i += 8;
    }
    let mut acc = unsafe { hsum256_ps(_mm256_add_ps(acc0, acc1)) };
    while i < n {
        acc += unsafe { *ap.add(i) * *bp.add(i) };
        i += 1;
    }
    acc
}

/// Runtime-dispatched SIMD FP32 dot product (`AVX2+FMA` on x86_64, scalar fallback elsewhere).
#[inline]
pub(crate) fn dot_f32_simd(a: &[f32], b: &[f32]) -> f32 {
    debug_assert_eq!(a.len(), b.len());
    #[cfg(target_arch = "x86_64")]
    {
        if a.len() >= 16
            && std::arch::is_x86_feature_detected!("avx2")
            && std::arch::is_x86_feature_detected!("fma")
        {
            return unsafe { dot_f32_avx2_fma(a, b) };
        }
    }
    dot_f32_scalar(a, b)
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,fma")]
unsafe fn dot_i8_f32_avx2_fma(row: &[i8], x: &[f32]) -> f32 {
    use std::arch::x86_64::*;
    let n = row.len();
    let rp = row.as_ptr();
    let xp = x.as_ptr();
    let mut acc0 = _mm256_setzero_ps();
    let mut acc1 = _mm256_setzero_ps();
    let mut i = 0usize;
    while i + 16 <= n {
        let r8_0 = unsafe { _mm_loadl_epi64(rp.add(i) as *const __m128i) };
        let r8_1 = unsafe { _mm_loadl_epi64(rp.add(i + 8) as *const __m128i) };
        let rf0 = _mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(r8_0));
        let rf1 = _mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(r8_1));
        let x0 = unsafe { _mm256_loadu_ps(xp.add(i)) };
        let x1 = unsafe { _mm256_loadu_ps(xp.add(i + 8)) };
        acc0 = _mm256_fmadd_ps(rf0, x0, acc0);
        acc1 = _mm256_fmadd_ps(rf1, x1, acc1);
        i += 16;
    }
    while i + 8 <= n {
        let r8_0 = unsafe { _mm_loadl_epi64(rp.add(i) as *const __m128i) };
        let rf0 = _mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(r8_0));
        let x0 = unsafe { _mm256_loadu_ps(xp.add(i)) };
        acc0 = _mm256_fmadd_ps(rf0, x0, acc0);
        i += 8;
    }
    let mut acc = unsafe { hsum256_ps(_mm256_add_ps(acc0, acc1)) };
    while i < n {
        acc += unsafe { (*rp.add(i) as f32) * *xp.add(i) };
        i += 1;
    }
    acc
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
unsafe fn ternary_row_dot_avx2(pos_words: &[u32], neg_words: &[u32], x: &[f32]) -> f32 {
    use std::arch::x86_64::*;
    let cols = x.len();
    let full_words = cols / 32;
    let shifts = _mm256_setr_epi32(31, 30, 29, 28, 27, 26, 25, 24);
    let zero = _mm256_setzero_ps();
    let mut pos_acc = zero;
    let mut neg_acc = zero;
    let xp = x.as_ptr();

    for w in 0..full_words {
        let mut pm = pos_words[w];
        let mut nm = neg_words[w];
        let base = w * 32;
        if (pm | nm) == 0 {
            continue;
        }
        for q in 0..4 {
            let xv = unsafe { _mm256_loadu_ps(xp.add(base + q * 8)) };
            if (pm & 0xFF) != 0 {
                let m = _mm256_sllv_epi32(_mm256_set1_epi32(pm as i32), shifts);
                pos_acc = _mm256_add_ps(pos_acc, _mm256_blendv_ps(zero, xv, _mm256_castsi256_ps(m)));
            }
            if (nm & 0xFF) != 0 {
                let m = _mm256_sllv_epi32(_mm256_set1_epi32(nm as i32), shifts);
                neg_acc = _mm256_add_ps(neg_acc, _mm256_blendv_ps(zero, xv, _mm256_castsi256_ps(m)));
            }
            pm >>= 8;
            nm >>= 8;
        }
    }

    let mut acc = unsafe { hsum256_ps(_mm256_sub_ps(pos_acc, neg_acc)) };
    if full_words < pos_words.len() {
        let c_base = full_words * 32;
        let mut pm = pos_words[full_words];
        while pm != 0 {
            let b = pm.trailing_zeros() as usize;
            acc += x[c_base + b];
            pm &= pm - 1;
        }
        let mut nm = neg_words[full_words];
        while nm != 0 {
            let b = nm.trailing_zeros() as usize;
            acc -= x[c_base + b];
            nm &= nm - 1;
        }
    }
    acc
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
unsafe fn ternary_col_accum_avx2(pos_words: &[u32], neg_words: &[u32], s: f32, out: &mut [f32]) {
    use std::arch::x86_64::*;
    let rows = out.len();
    let full_words = rows / 32;
    let shifts = _mm256_setr_epi32(31, 30, 29, 28, 27, 26, 25, 24);
    let zero = _mm256_setzero_ps();
    let sv = _mm256_set1_ps(s);
    let op = out.as_mut_ptr();

    for w in 0..full_words {
        let mut pm = pos_words[w];
        let mut nm = neg_words[w];
        if (pm | nm) == 0 {
            continue;
        }
        let base = w * 32;
        for q in 0..4 {
            let pb = pm & 0xFF;
            let nb = nm & 0xFF;
            if (pb | nb) != 0 {
                let ptr = unsafe { op.add(base + q * 8) };
                let mut ov = unsafe { _mm256_loadu_ps(ptr) };
                if pb != 0 {
                    let m = _mm256_sllv_epi32(_mm256_set1_epi32(pb as i32), shifts);
                    ov = _mm256_add_ps(ov, _mm256_blendv_ps(zero, sv, _mm256_castsi256_ps(m)));
                }
                if nb != 0 {
                    let m = _mm256_sllv_epi32(_mm256_set1_epi32(nb as i32), shifts);
                    ov = _mm256_sub_ps(ov, _mm256_blendv_ps(zero, sv, _mm256_castsi256_ps(m)));
                }
                unsafe { _mm256_storeu_ps(ptr, ov) };
            }
            pm >>= 8;
            nm >>= 8;
        }
    }

    if full_words < pos_words.len() {
        let r_base = full_words * 32;
        let mut pm = pos_words[full_words];
        while pm != 0 {
            let b = pm.trailing_zeros() as usize;
            out[r_base + b] += s;
            pm &= pm - 1;
        }
        let mut nm = neg_words[full_words];
        while nm != 0 {
            let b = nm.trailing_zeros() as usize;
            out[r_base + b] -= s;
            nm &= nm - 1;
        }
    }
}

// ============================================================================
// Packed Linear Weight Containers
// ============================================================================

/// Per-row symmetric INT8 matrix (`[-127, 127]`) of shape `[rows, cols]`.
#[derive(Clone, Debug, PartialEq)]
pub struct SymInt8Matrix {
    pub rows: usize,
    pub cols: usize,
    /// Row-major quantized weights of length `rows * cols`.
    pub data: Vec<i8>,
    /// Per-row dequantization scales of length `rows` (`w_approx[r, c] = data[r, c] * row_scales[r]`).
    pub row_scales: Vec<f32>,
}

impl SymInt8Matrix {
    /// Quantizes a row-major `[rows, cols]` FP32 weight matrix to per-row symmetric INT8.
    pub fn pack_from_f32(w: &[f32], rows: usize, cols: usize) -> Self {
        assert_eq!(
            w.len(),
            rows * cols,
            "SymInt8Matrix::pack_from_f32: len {} != {}x{}",
            w.len(),
            rows,
            cols
        );
        let mut data = vec![0i8; rows * cols];
        let mut row_scales = vec![0.0_f32; rows];

        for r in 0..rows {
            let src = &w[r * cols..(r + 1) * cols];
            let dst = &mut data[r * cols..(r + 1) * cols];
            let mut max_abs = 0.0_f32;
            for &v in src {
                let a = v.abs();
                if a > max_abs {
                    max_abs = a;
                }
            }
            if max_abs == 0.0 {
                row_scales[r] = 0.0;
                continue;
            }
            let scale = max_abs / 127.0_f32;
            let inv_scale = 127.0_f32 / max_abs;
            row_scales[r] = scale;
            for (q, &v) in dst.iter_mut().zip(src.iter()) {
                *q = (v * inv_scale).round().clamp(-127.0_f32, 127.0_f32) as i8;
            }
        }

        Self {
            rows,
            cols,
            data,
            row_scales,
        }
    }

    /// Computes `out[r] = sum_{c=0..cols} (data[r, c] * row_scales[r]) * x[c]`.
    pub fn matvec(&self, x: &[f32], out: &mut [f32]) {
        assert_eq!(x.len(), self.cols, "SymInt8Matrix::matvec x.len mismatch");
        assert_eq!(
            out.len(),
            self.rows,
            "SymInt8Matrix::matvec out.len mismatch"
        );
        self.matvec_row_range(x, 0..self.rows, out);
    }

    /// Computes `out[0..range.len()]` for output rows `range`.
    pub fn matvec_row_range(&self, x: &[f32], range: std::ops::Range<usize>, out_slice: &mut [f32]) {
        assert_eq!(x.len(), self.cols);
        assert_eq!(out_slice.len(), range.len());
        let cols = self.cols;

        #[cfg(target_arch = "x86_64")]
        let use_avx2_fma = cols >= 16
            && std::arch::is_x86_feature_detected!("avx2")
            && std::arch::is_x86_feature_detected!("fma");

        let chunks = cols / 4;
        let rem_start = chunks * 4;

        for (local_r, r) in range.enumerate() {
            let scale = self.row_scales[r];
            if scale == 0.0 {
                out_slice[local_r] = 0.0;
                continue;
            }
            let row = &self.data[r * cols..(r + 1) * cols];
            #[cfg(target_arch = "x86_64")]
            if use_avx2_fma {
                let acc = unsafe { dot_i8_f32_avx2_fma(row, x) };
                out_slice[local_r] = acc * scale;
                continue;
            }
            let mut acc0 = 0.0_f32;
            let mut acc1 = 0.0_f32;
            let mut acc2 = 0.0_f32;
            let mut acc3 = 0.0_f32;
            for k in 0..chunks {
                let c = k * 4;
                acc0 += (row[c] as f32) * x[c];
                acc1 += (row[c + 1] as f32) * x[c + 1];
                acc2 += (row[c + 2] as f32) * x[c + 2];
                acc3 += (row[c + 3] as f32) * x[c + 3];
            }
            let mut acc = (acc0 + acc1) + (acc2 + acc3);
            for c in rem_start..cols {
                acc += (row[c] as f32) * x[c];
            }
            out_slice[local_r] = acc * scale;
        }
    }

    /// Dequantizes a single row `row_idx` into `out` (used for INT8 embedding lookup).
    pub fn dequantize_row_into(&self, row_idx: usize, out: &mut [f32]) {
        assert!(row_idx < self.rows, "row_idx {row_idx} >= rows {}", self.rows);
        assert_eq!(out.len(), self.cols, "out.len() != cols");
        let scale = self.row_scales[row_idx];
        let row = &self.data[row_idx * self.cols..(row_idx + 1) * self.cols];
        for (dst, &q) in out.iter_mut().zip(row.iter()) {
            *dst = (q as f32) * scale;
        }
    }

    /// Exact serialized payload size in bytes.
    #[inline]
    pub fn byte_size(&self) -> usize {
        self.row_scales.len() * 4 + self.data.len()
    }

    /// Serializes `row_scales` (LE `f32`) followed by `data` (`i8` bytes).
    pub fn to_bytes(&self) -> Vec<u8> {
        let mut buf = Vec::with_capacity(self.byte_size());
        for &s in &self.row_scales {
            buf.extend_from_slice(&s.to_le_bytes());
        }
        buf.extend(self.data.iter().map(|&v| v as u8));
        buf
    }

    /// Deserializes a [`SymInt8Matrix`] of shape `[rows, cols]` from raw payload bytes.
    pub fn from_bytes(bytes: &[u8], rows: usize, cols: usize) -> Result<Self, String> {
        let scales_bytes = rows
            .checked_mul(4)
            .ok_or_else(|| "SymInt8Matrix row_scales size overflow".to_string())?;
        let data_bytes = rows
            .checked_mul(cols)
            .ok_or_else(|| "SymInt8Matrix data size overflow".to_string())?;
        let expected = scales_bytes
            .checked_add(data_bytes)
            .ok_or_else(|| "SymInt8Matrix total size overflow".to_string())?;
        if bytes.len() != expected {
            return Err(format!(
                "SymInt8Matrix::from_bytes: expected {expected} bytes for [{rows}, {cols}], got {}",
                bytes.len()
            ));
        }

        let mut row_scales = Vec::with_capacity(rows);
        for chunk in bytes[..scales_bytes].chunks_exact(4) {
            row_scales.push(f32::from_le_bytes([chunk[0], chunk[1], chunk[2], chunk[3]]));
        }
        let data: Vec<i8> = bytes[scales_bytes..].iter().map(|&b| b as i8).collect();

        Ok(Self {
            rows,
            cols,
            data,
            row_scales,
        })
    }
}

/// Row-major 2-bit packed ternary matrix (`{-1, 0, +1}`) of shape `[rows, cols]`.
///
/// Each output row `r` packs `cols` input weights into `words_per_row = ceil(cols / 32)`
/// `u32` bitmask words across two bit-planes (`pos_masks` for `+1`, `neg_masks` for `-1`).
#[derive(Clone, Debug, PartialEq)]
pub struct Ternary2BitRowMatrix {
    pub rows: usize,
    pub cols: usize,
    pub words_per_row: usize,
    pub pos_masks: Vec<u32>,
    pub neg_masks: Vec<u32>,
    pub gamma: f32,
    /// Per-row scale factors (`len == rows`). When all equal `gamma`, serialization stays
    /// compact and backward-compatible with legacy scalar-`gamma` `SNNP0003` payloads.
    pub row_gammas: Vec<f32>,
    pub w_zero: f32,
}

impl Ternary2BitRowMatrix {
    /// Packs row-major ternary weights `w_q` (`{-1, 0, +1}`, length `rows * cols`) with scalar `gamma`.
    pub fn pack_from_ternary_i8(w_q: &[i8], rows: usize, cols: usize, gamma: f32) -> Self {
        Self::pack_from_ternary_i8_per_row(w_q, rows, cols, vec![gamma; rows])
    }

    /// Packs row-major ternary weights `w_q` with per-row scale factors `row_gammas` (`len == rows`).
    pub fn pack_from_ternary_i8_per_row(
        w_q: &[i8],
        rows: usize,
        cols: usize,
        row_gammas: Vec<f32>,
    ) -> Self {
        assert_eq!(
            w_q.len(),
            rows * cols,
            "Ternary2BitRowMatrix::pack_from_ternary_i8: len {} != {}x{}",
            w_q.len(),
            rows,
            cols
        );
        assert_eq!(
            row_gammas.len(),
            rows,
            "Ternary2BitRowMatrix::pack_from_ternary_i8_per_row: row_gammas.len {} != rows {}",
            row_gammas.len(),
            rows
        );
        let words_per_row = cols.div_ceil(32);
        let mut pos_masks = vec![0u32; rows * words_per_row];
        let mut neg_masks = vec![0u32; rows * words_per_row];
        let mut zero_count: u64 = 0;

        for r in 0..rows {
            let src_base = r * cols;
            let dst_base = r * words_per_row;
            for c in 0..cols {
                let q = w_q[src_base + c];
                if q > 0 {
                    pos_masks[dst_base + (c / 32)] |= 1u32 << (c % 32);
                } else if q < 0 {
                    neg_masks[dst_base + (c / 32)] |= 1u32 << (c % 32);
                } else {
                    zero_count += 1;
                }
            }
        }

        let total = (rows * cols).max(1) as f64;
        let w_zero = (zero_count as f64 / total) as f32;
        let gamma = if rows > 0 {
            (row_gammas.iter().map(|&g| g as f64).sum::<f64>() / (rows as f64)) as f32
        } else {
            1.0
        };

        Self {
            rows,
            cols,
            words_per_row,
            pos_masks,
            neg_masks,
            gamma,
            row_gammas,
            w_zero,
        }
    }

    #[inline]
    fn has_per_row_scales(&self) -> bool {
        self.row_gammas.len() == self.rows
            && self
                .row_gammas
                .iter()
                .any(|&g| g.to_bits() != self.gamma.to_bits())
    }

    /// Multiplication-free inner-loop GEMV against FP32 input vector `x` (`out[r] = row_gammas[r] * (W_q[r] @ x)`).
    pub fn matvec_f32(&self, x: &[f32], out: &mut [f32]) {
        assert_eq!(x.len(), self.cols, "Ternary2BitRowMatrix::matvec_f32 x.len");
        assert_eq!(
            out.len(),
            self.rows,
            "Ternary2BitRowMatrix::matvec_f32 out.len"
        );
        self.matvec_f32_row_range(x, 0..self.rows, out);
    }

    /// Row-range helper for parallel or sliced multiplication-free FP32 GEMV.
    pub fn matvec_f32_row_range(
        &self,
        x: &[f32],
        range: std::ops::Range<usize>,
        out_slice: &mut [f32],
    ) {
        assert_eq!(x.len(), self.cols);
        assert_eq!(out_slice.len(), range.len());
        let wpr = self.words_per_row;

        #[cfg(target_arch = "x86_64")]
        let use_avx2 = self.cols >= 32 && std::arch::is_x86_feature_detected!("avx2");

        for (local_r, r) in range.enumerate() {
            let base = r * wpr;
            let row_gamma = self.row_gammas.get(r).copied().unwrap_or(self.gamma);
            #[cfg(target_arch = "x86_64")]
            if use_avx2 {
                let acc = unsafe {
                    ternary_row_dot_avx2(
                        &self.pos_masks[base..base + wpr],
                        &self.neg_masks[base..base + wpr],
                        x,
                    )
                };
                out_slice[local_r] = acc * row_gamma;
                continue;
            }
            let mut acc = 0.0_f32;
            for w in 0..wpr {
                let c_base = w * 32;
                let mut pm = self.pos_masks[base + w];
                while pm != 0 {
                    let b = pm.trailing_zeros() as usize;
                    acc += x[c_base + b];
                    pm &= pm - 1;
                }
                let mut nm = self.neg_masks[base + w];
                while nm != 0 {
                    let b = nm.trailing_zeros() as usize;
                    acc -= x[c_base + b];
                    nm &= nm - 1;
                }
            }
            out_slice[local_r] = acc * row_gamma;
        }
    }

    /// Multiplication-free per-token AbsMax INT8-activation ternary GEMV (`i32` inner add/sub).
    pub fn matvec_int8_act(&self, x: &[f32], out: &mut [f32]) {
        assert_eq!(
            x.len(),
            self.cols,
            "Ternary2BitRowMatrix::matvec_int8_act x.len"
        );
        assert_eq!(
            out.len(),
            self.rows,
            "Ternary2BitRowMatrix::matvec_int8_act out.len"
        );
        let alpha = x
            .iter()
            .fold(0.0_f32, |m, &v| m.max(v.abs()))
            .max(INT8_ACT_EPS);
        let inv_alpha = INT8_ACT_QMAX / alpha;
        let x_q: Vec<i32> = x
            .iter()
            .map(|&v| {
                (v * inv_alpha)
                    .round()
                    .clamp(-INT8_ACT_QMAX, INT8_ACT_QMAX) as i32
            })
            .collect();

        let act_scale = alpha / INT8_ACT_QMAX;
        let wpr = self.words_per_row;
        for (r, out_r) in out.iter_mut().enumerate() {
            let base = r * wpr;
            let row_gamma = self.row_gammas.get(r).copied().unwrap_or(self.gamma);
            let mut acc: i32 = 0;
            for w in 0..wpr {
                let c_base = w * 32;
                let mut pm = self.pos_masks[base + w];
                while pm != 0 {
                    let b = pm.trailing_zeros() as usize;
                    acc += x_q[c_base + b];
                    pm &= pm - 1;
                }
                let mut nm = self.neg_masks[base + w];
                while nm != 0 {
                    let b = nm.trailing_zeros() as usize;
                    acc -= x_q[c_base + b];
                    nm &= nm - 1;
                }
            }
            *out_r = (acc as f32) * (row_gamma * act_scale);
        }
    }

    /// Exact serialized payload size in bytes.
    #[inline]
    pub fn byte_size(&self) -> usize {
        let extra = if self.has_per_row_scales() {
            self.rows * 4
        } else {
            0
        };
        8 + extra + (self.pos_masks.len() + self.neg_masks.len()) * 4
    }

    /// Serializes `gamma`, `w_zero`, optional per-row `row_gammas`, `pos_masks`, and `neg_masks`.
    pub fn to_bytes(&self) -> Vec<u8> {
        let mut buf = Vec::with_capacity(self.byte_size());
        buf.extend_from_slice(&self.gamma.to_le_bytes());
        buf.extend_from_slice(&self.w_zero.to_le_bytes());
        if self.has_per_row_scales() {
            for &g in &self.row_gammas {
                buf.extend_from_slice(&g.to_le_bytes());
            }
        }
        for &word in &self.pos_masks {
            buf.extend_from_slice(&word.to_le_bytes());
        }
        for &word in &self.neg_masks {
            buf.extend_from_slice(&word.to_le_bytes());
        }
        buf
    }

    /// Deserializes a [`Ternary2BitRowMatrix`] of shape `[rows, cols]` (supports both
    /// legacy scalar-`gamma` and per-row `row_gammas` payloads).
    pub fn from_bytes(bytes: &[u8], rows: usize, cols: usize) -> Result<Self, String> {
        let words_per_row = cols.div_ceil(32);
        let plane_words = rows
            .checked_mul(words_per_row)
            .ok_or_else(|| "Ternary2BitRowMatrix plane size overflow".to_string())?;
        let plane_bytes = plane_words
            .checked_mul(4)
            .ok_or_else(|| "Ternary2BitRowMatrix plane bytes overflow".to_string())?;
        let legacy_expected = 8usize
            .checked_add(plane_bytes)
            .and_then(|v| v.checked_add(plane_bytes))
            .ok_or_else(|| "Ternary2BitRowMatrix total bytes overflow".to_string())?;
        let row_scales_bytes = rows
            .checked_mul(4)
            .ok_or_else(|| "Ternary2BitRowMatrix row_gammas bytes overflow".to_string())?;
        let per_row_expected = legacy_expected
            .checked_add(row_scales_bytes)
            .ok_or_else(|| "Ternary2BitRowMatrix per-row bytes overflow".to_string())?;

        let has_row_scales = if bytes.len() == legacy_expected {
            false
        } else if bytes.len() == per_row_expected {
            true
        } else {
            return Err(format!(
                "Ternary2BitRowMatrix::from_bytes: expected {legacy_expected} or {per_row_expected} bytes for [{rows}, {cols}], got {}",
                bytes.len()
            ));
        };

        let gamma = f32::from_le_bytes([bytes[0], bytes[1], bytes[2], bytes[3]]);
        let w_zero = f32::from_le_bytes([bytes[4], bytes[5], bytes[6], bytes[7]]);
        let mut cursor = 8usize;
        let row_gammas = if has_row_scales {
            let mut rg = Vec::with_capacity(rows);
            for chunk in bytes[cursor..cursor + row_scales_bytes].chunks_exact(4) {
                rg.push(f32::from_le_bytes([chunk[0], chunk[1], chunk[2], chunk[3]]));
            }
            cursor += row_scales_bytes;
            rg
        } else {
            vec![gamma; rows]
        };

        let mut pos_masks = Vec::with_capacity(plane_words);
        for chunk in bytes[cursor..cursor + plane_bytes].chunks_exact(4) {
            pos_masks.push(u32::from_le_bytes([chunk[0], chunk[1], chunk[2], chunk[3]]));
        }
        cursor += plane_bytes;
        let mut neg_masks = Vec::with_capacity(plane_words);
        for chunk in bytes[cursor..].chunks_exact(4) {
            neg_masks.push(u32::from_le_bytes([chunk[0], chunk[1], chunk[2], chunk[3]]));
        }
        Ok(Self {
            rows,
            cols,
            words_per_row,
            pos_masks,
            neg_masks,
            gamma,
            row_gammas,
            w_zero,
        })
    }
}

/// Column-major 2-bit packed ternary matrix (`{-1, 0, +1}`) of shape `[rows, cols]`.
///
/// Each input column `c` packs `rows` output connections into `words_per_col = ceil(rows / 32)`
/// `u32` words across `pos_masks` (`+1`) and `neg_masks` (`-1`), enabling strict event-driven
/// spike accumulation that completely skips silent (`s == 0.0`) input channels.
#[derive(Clone, Debug, PartialEq)]
pub struct Ternary2BitColMatrix {
    pub rows: usize,
    pub cols: usize,
    pub words_per_col: usize,
    pub pos_masks: Vec<u32>,
    pub neg_masks: Vec<u32>,
    pub gamma: f32,
    /// Per-output-row scale factors (`len == rows`).
    pub row_gammas: Vec<f32>,
    pub w_zero: f32,
}

impl Ternary2BitColMatrix {
    /// Packs row-major ternary weights `w_q` (`[rows, cols]`, `{-1, 0, +1}`) with scalar `gamma`.
    pub fn pack_from_ternary_i8(w_q: &[i8], rows: usize, cols: usize, gamma: f32) -> Self {
        Self::pack_from_ternary_i8_per_row(w_q, rows, cols, vec![gamma; rows])
    }

    /// Packs row-major ternary weights `w_q` (`[rows, cols]`) with per-output-row `row_gammas`.
    pub fn pack_from_ternary_i8_per_row(
        w_q: &[i8],
        rows: usize,
        cols: usize,
        row_gammas: Vec<f32>,
    ) -> Self {
        assert_eq!(
            w_q.len(),
            rows * cols,
            "Ternary2BitColMatrix::pack_from_ternary_i8: len {} != {}x{}",
            w_q.len(),
            rows,
            cols
        );
        assert_eq!(
            row_gammas.len(),
            rows,
            "Ternary2BitColMatrix::pack_from_ternary_i8_per_row: row_gammas.len {} != rows {}",
            row_gammas.len(),
            rows
        );
        let words_per_col = rows.div_ceil(32);
        let mut pos_masks = vec![0u32; cols * words_per_col];
        let mut neg_masks = vec![0u32; cols * words_per_col];
        let mut zero_count: u64 = 0;

        for r in 0..rows {
            let word = r / 32;
            let bit = 1u32 << (r % 32);
            let src_row = r * cols;
            for c in 0..cols {
                let q = w_q[src_row + c];
                if q > 0 {
                    pos_masks[c * words_per_col + word] |= bit;
                } else if q < 0 {
                    neg_masks[c * words_per_col + word] |= bit;
                } else {
                    zero_count += 1;
                }
            }
        }

        let total = (rows * cols).max(1) as f64;
        let w_zero = (zero_count as f64 / total) as f32;
        let gamma = if rows > 0 {
            (row_gammas.iter().map(|&g| g as f64).sum::<f64>() / (rows as f64)) as f32
        } else {
            1.0
        };

        Self {
            rows,
            cols,
            words_per_col,
            pos_masks,
            neg_masks,
            gamma,
            row_gammas,
            w_zero,
        }
    }

    #[inline]
    fn has_per_row_scales(&self) -> bool {
        self.row_gammas.len() == self.rows
            && self
                .row_gammas
                .iter()
                .any(|&g| g.to_bits() != self.gamma.to_bits())
    }

    /// Event-driven multiplication-free spike matrix-vector product (`out[r] = row_gammas[r] * (W_q[r] @ spikes)`).
    ///
    /// Strictly skips every silent input channel (`s == 0.0`) and performs pure add/sub
    /// accumulation in the inner loop for `{0, 1, 2}` (`Isn2`), `{-1, 0, +1}` (`Bipolar`),
    /// and continuous `Relu2` activations, followed by per-row output scaling by `row_gammas`.
    pub fn matvec_spikes_event_driven(&self, spikes: &[f32], out: &mut [f32]) {
        assert_eq!(
            spikes.len(),
            self.cols,
            "Ternary2BitColMatrix::matvec_spikes_event_driven spikes.len"
        );
        assert_eq!(
            out.len(),
            self.rows,
            "Ternary2BitColMatrix::matvec_spikes_event_driven out.len"
        );
        out.fill(0.0_f32);

        let wpc = self.words_per_col;
        #[cfg(target_arch = "x86_64")]
        let use_avx2 = self.rows >= 32 && std::arch::is_x86_feature_detected!("avx2");

        for (c, &s) in spikes.iter().enumerate() {
            if s == 0.0_f32 {
                continue;
            }
            let base = c * wpc;
            #[cfg(target_arch = "x86_64")]
            if use_avx2 {
                unsafe {
                    ternary_col_accum_avx2(
                        &self.pos_masks[base..base + wpc],
                        &self.neg_masks[base..base + wpc],
                        s,
                        out,
                    );
                }
                continue;
            }
            for w in 0..wpc {
                let r_base = w * 32;
                let mut pm = self.pos_masks[base + w];
                while pm != 0 {
                    let b = pm.trailing_zeros() as usize;
                    out[r_base + b] += s;
                    pm &= pm - 1;
                }
                let mut nm = self.neg_masks[base + w];
                while nm != 0 {
                    let b = nm.trailing_zeros() as usize;
                    out[r_base + b] -= s;
                    nm &= nm - 1;
                }
            }
        }

        if self.row_gammas.len() == self.rows {
            for (v, &g) in out.iter_mut().zip(self.row_gammas.iter()) {
                *v *= g;
            }
        } else {
            let gamma = self.gamma;
            for v in out.iter_mut() {
                *v *= gamma;
            }
        }
    }

    /// Exact serialized payload size in bytes.
    #[inline]
    pub fn byte_size(&self) -> usize {
        let extra = if self.has_per_row_scales() {
            self.rows * 4
        } else {
            0
        };
        8 + extra + (self.pos_masks.len() + self.neg_masks.len()) * 4
    }

    /// Serializes `gamma`, `w_zero`, optional per-row `row_gammas`, `pos_masks`, and `neg_masks`.
    pub fn to_bytes(&self) -> Vec<u8> {
        let mut buf = Vec::with_capacity(self.byte_size());
        buf.extend_from_slice(&self.gamma.to_le_bytes());
        buf.extend_from_slice(&self.w_zero.to_le_bytes());
        if self.has_per_row_scales() {
            for &g in &self.row_gammas {
                buf.extend_from_slice(&g.to_le_bytes());
            }
        }
        for &word in &self.pos_masks {
            buf.extend_from_slice(&word.to_le_bytes());
        }
        for &word in &self.neg_masks {
            buf.extend_from_slice(&word.to_le_bytes());
        }
        buf
    }

    /// Deserializes a [`Ternary2BitColMatrix`] of shape `[rows, cols]` (supports both
    /// legacy scalar-`gamma` and per-row `row_gammas` payloads).
    pub fn from_bytes(bytes: &[u8], rows: usize, cols: usize) -> Result<Self, String> {
        let words_per_col = rows.div_ceil(32);
        let plane_words = cols
            .checked_mul(words_per_col)
            .ok_or_else(|| "Ternary2BitColMatrix plane size overflow".to_string())?;
        let plane_bytes = plane_words
            .checked_mul(4)
            .ok_or_else(|| "Ternary2BitColMatrix plane bytes overflow".to_string())?;
        let legacy_expected = 8usize
            .checked_add(plane_bytes)
            .and_then(|v| v.checked_add(plane_bytes))
            .ok_or_else(|| "Ternary2BitColMatrix total bytes overflow".to_string())?;
        let row_scales_bytes = rows
            .checked_mul(4)
            .ok_or_else(|| "Ternary2BitColMatrix row_gammas bytes overflow".to_string())?;
        let per_row_expected = legacy_expected
            .checked_add(row_scales_bytes)
            .ok_or_else(|| "Ternary2BitColMatrix per-row bytes overflow".to_string())?;

        let has_row_scales = if bytes.len() == legacy_expected {
            false
        } else if bytes.len() == per_row_expected {
            true
        } else {
            return Err(format!(
                "Ternary2BitColMatrix::from_bytes: expected {legacy_expected} or {per_row_expected} bytes for [{rows}, {cols}], got {}",
                bytes.len()
            ));
        };

        let gamma = f32::from_le_bytes([bytes[0], bytes[1], bytes[2], bytes[3]]);
        let w_zero = f32::from_le_bytes([bytes[4], bytes[5], bytes[6], bytes[7]]);
        let mut cursor = 8usize;
        let row_gammas = if has_row_scales {
            let mut rg = Vec::with_capacity(rows);
            for chunk in bytes[cursor..cursor + row_scales_bytes].chunks_exact(4) {
                rg.push(f32::from_le_bytes([chunk[0], chunk[1], chunk[2], chunk[3]]));
            }
            cursor += row_scales_bytes;
            rg
        } else {
            vec![gamma; rows]
        };

        let mut pos_masks = Vec::with_capacity(plane_words);
        for chunk in bytes[cursor..cursor + plane_bytes].chunks_exact(4) {
            pos_masks.push(u32::from_le_bytes([chunk[0], chunk[1], chunk[2], chunk[3]]));
        }
        cursor += plane_bytes;
        let mut neg_masks = Vec::with_capacity(plane_words);
        for chunk in bytes[cursor..].chunks_exact(4) {
            neg_masks.push(u32::from_le_bytes([chunk[0], chunk[1], chunk[2], chunk[3]]));
        }
        Ok(Self {
            rows,
            cols,
            words_per_col,
            pos_masks,
            neg_masks,
            gamma,
            row_gammas,
            w_zero,
        })
    }
}

/// Polymorphic packed linear projection used inside [`Rwkv7PackedLayer`].
#[derive(Clone, Debug, PartialEq)]
pub enum Rwkv7Linear {
    Int8(SymInt8Matrix),
    TernaryRow(Ternary2BitRowMatrix),
    TernaryCol(Ternary2BitColMatrix),
}

impl Rwkv7Linear {
    /// Computes matrix-vector product `out = W @ x` (`x: [cols] -> out: [rows]`).
    #[inline]
    pub fn matvec(&self, x: &[f32], out: &mut [f32]) {
        match self {
            Self::Int8(m) => m.matvec(x, out),
            Self::TernaryRow(m) => m.matvec_f32(x, out),
            Self::TernaryCol(m) => m.matvec_spikes_event_driven(x, out),
        }
    }

    /// Multi-threaded matrix-vector product for large single-token projections (`infer-rwkv7`).
    pub fn matvec_parallel(&self, x: &[f32], out: &mut [f32], threads: usize) {
        if threads <= 1 || out.len().saturating_mul(x.len()) < 262_144 {
            self.matvec(x, out);
            return;
        }
        match self {
            Self::Int8(m) => {
                let chunk_rows = m.rows.div_ceil(threads);
                std::thread::scope(|scope| {
                    for (t_idx, out_chunk) in out.chunks_mut(chunk_rows).enumerate() {
                        let start = t_idx * chunk_rows;
                        let end = start + out_chunk.len();
                        scope.spawn(move || {
                            m.matvec_row_range(x, start..end, out_chunk);
                        });
                    }
                });
            }
            Self::TernaryRow(m) => {
                let chunk_rows = m.rows.div_ceil(threads);
                std::thread::scope(|scope| {
                    for (t_idx, out_chunk) in out.chunks_mut(chunk_rows).enumerate() {
                        let start = t_idx * chunk_rows;
                        let end = start + out_chunk.len();
                        scope.spawn(move || {
                            m.matvec_f32_row_range(x, start..end, out_chunk);
                        });
                    }
                });
            }
            Self::TernaryCol(m) => {
                // Event-driven column scatter is already sparse (~7-9% active cols) and fast on 1 thread.
                m.matvec_spikes_event_driven(x, out);
            }
        }
    }

    /// Output dimension (`rows`).
    #[inline]
    pub fn rows(&self) -> usize {
        match self {
            Self::Int8(m) => m.rows,
            Self::TernaryRow(m) => m.rows,
            Self::TernaryCol(m) => m.rows,
        }
    }

    /// Input dimension (`cols`).
    #[inline]
    pub fn cols(&self) -> usize {
        match self {
            Self::Int8(m) => m.cols,
            Self::TernaryRow(m) => m.cols,
            Self::TernaryCol(m) => m.cols,
        }
    }

    /// Ternary zero-weight fraction (`0.0` for dense INT8).
    #[inline]
    pub fn w_zero(&self) -> f32 {
        match self {
            Self::Int8(_) => 0.0,
            Self::TernaryRow(m) => m.w_zero,
            Self::TernaryCol(m) => m.w_zero,
        }
    }

    /// Serialized payload size in bytes.
    #[inline]
    pub fn byte_size(&self) -> usize {
        match self {
            Self::Int8(m) => m.byte_size(),
            Self::TernaryRow(m) => m.byte_size(),
            Self::TernaryCol(m) => m.byte_size(),
        }
    }

    /// Quantization kind (`Int8` vs `Ternary2Bit`).
    #[inline]
    pub const fn quant_kind(&self) -> LayerQuantKind {
        match self {
            Self::Int8(_) => LayerQuantKind::Int8,
            Self::TernaryRow(_) | Self::TernaryCol(_) => LayerQuantKind::Ternary2Bit,
        }
    }

    fn dtype_tag(&self) -> &'static str {
        match self {
            Self::Int8(_) => "sym_int8",
            Self::TernaryRow(_) => "ternary_2bit_row",
            Self::TernaryCol(_) => "ternary_2bit_col",
        }
    }

    fn to_bytes(&self) -> Vec<u8> {
        match self {
            Self::Int8(m) => m.to_bytes(),
            Self::TernaryRow(m) => m.to_bytes(),
            Self::TernaryCol(m) => m.to_bytes(),
        }
    }
}

/// Embedding or LM head weight storage (per-row symmetric INT8 or FP32).
#[derive(Clone, Debug, PartialEq)]
pub enum Rwkv7EmbHead {
    Int8(SymInt8Matrix),
    Fp32 {
        rows: usize,
        cols: usize,
        data: Vec<f32>,
    },
}

impl Rwkv7EmbHead {
    /// Creates an FP32 embedding/head matrix `[rows, cols]`.
    pub fn from_f32(data: Vec<f32>, rows: usize, cols: usize) -> Self {
        assert_eq!(
            data.len(),
            rows * cols,
            "Rwkv7EmbHead::from_f32: len {} != {}x{}",
            data.len(),
            rows,
            cols
        );
        Self::Fp32 { rows, cols, data }
    }

    /// Packs an FP32 `[rows, cols]` matrix into symmetric INT8.
    pub fn pack_int8(data: &[f32], rows: usize, cols: usize) -> Self {
        Self::Int8(SymInt8Matrix::pack_from_f32(data, rows, cols))
    }

    /// Number of rows (`vocab_size`).
    #[inline]
    pub fn rows(&self) -> usize {
        match self {
            Self::Int8(m) => m.rows,
            Self::Fp32 { rows, .. } => *rows,
        }
    }

    /// Number of columns (`d_model`).
    #[inline]
    pub fn cols(&self) -> usize {
        match self {
            Self::Int8(m) => m.cols,
            Self::Fp32 { cols, .. } => *cols,
        }
    }

    /// Returns `true` when stored as symmetric INT8.
    #[inline]
    pub const fn is_int8(&self) -> bool {
        matches!(self, Self::Int8(_))
    }

    /// Looks up embedding row `token_id` into `out` (`len == cols`).
    pub fn embed_row_into(&self, token_id: usize, out: &mut [f32]) {
        match self {
            Self::Int8(m) => m.dequantize_row_into(token_id, out),
            Self::Fp32 { rows, cols, data } => {
                assert!(token_id < *rows, "token_id {token_id} >= vocab_size {rows}");
                assert_eq!(out.len(), *cols);
                out.copy_from_slice(&data[token_id * cols..(token_id + 1) * cols]);
            }
        }
    }

    /// Computes `out = W @ x` (`x: [cols] -> out: [rows]`).
    pub fn matvec(&self, x: &[f32], out: &mut [f32]) {
        self.matvec_row_range(x, 0..self.rows(), out);
    }

    /// Computes output rows `range` into `out_slice`.
    pub fn matvec_row_range(
        &self,
        x: &[f32],
        range: std::ops::Range<usize>,
        out_slice: &mut [f32],
    ) {
        match self {
            Self::Int8(m) => m.matvec_row_range(x, range, out_slice),
            Self::Fp32 { cols, data, .. } => {
                assert_eq!(x.len(), *cols);
                assert_eq!(out_slice.len(), range.len());
                let cols = *cols;
                for (local_r, r) in range.enumerate() {
                    let row = &data[r * cols..(r + 1) * cols];
                    out_slice[local_r] = dot_f32_simd(row, x);
                }
            }
        }
    }

    /// Serialized payload size in bytes.
    #[inline]
    pub fn byte_size(&self) -> usize {
        match self {
            Self::Int8(m) => m.byte_size(),
            Self::Fp32 { data, .. } => data.len() * 4,
        }
    }
}

// ============================================================================
// RWKV-7 Architecture & Model Containers
// ============================================================================

/// Core architectural dimensions of an RWKV-7 model.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct Rwkv7Config {
    pub n_layers: usize,
    pub d_model: usize,
    pub d_ffn: usize,
    pub head_size: usize,
    pub n_heads: usize,
    pub vocab_size: usize,
}

impl Rwkv7Config {
    /// Validates basic architectural invariants.
    pub fn validate(&self) -> Result<(), String> {
        if self.n_layers == 0
            || self.d_model == 0
            || self.d_ffn == 0
            || self.head_size == 0
            || self.n_heads == 0
            || self.vocab_size == 0
        {
            return Err(format!("Rwkv7Config has zero dimension: {self:?}"));
        }
        if self.n_heads * self.head_size != self.d_model {
            return Err(format!(
                "Rwkv7Config mismatch: n_heads ({}) * head_size ({}) != d_model ({})",
                self.n_heads, self.head_size, self.d_model
            ));
        }
        Ok(())
    }
}

/// Affine LayerNorm / GroupNorm parameters (`weight` and `bias` of length `d_model`).
#[derive(Clone, Debug, PartialEq)]
pub struct Rwkv7LayerNorm {
    pub weight: Vec<f32>,
    pub bias: Vec<f32>,
}

impl Rwkv7LayerNorm {
    /// Standard LayerNorm (`eps = 1e-5`) writing normalized output into `out`.
    pub fn forward_into(&self, x: &[f32], out: &mut [f32]) {
        self.forward_into_eps(x, LAYER_NORM_EPS, out);
    }

    /// LayerNorm with explicit `eps`.
    pub fn forward_into_eps(&self, x: &[f32], eps: f32, out: &mut [f32]) {
        let d = self.weight.len();
        assert_eq!(x.len(), d, "Rwkv7LayerNorm::forward_into x.len mismatch");
        assert_eq!(out.len(), d, "Rwkv7LayerNorm::forward_into out.len mismatch");
        assert_eq!(self.bias.len(), d);

        let inv_d = 1.0_f64 / (d as f64);
        let mean = (x.iter().map(|&v| v as f64).sum::<f64>() * inv_d) as f32;
        let var = (x
            .iter()
            .map(|&v| {
                let diff = (v - mean) as f64;
                diff * diff
            })
            .sum::<f64>()
            * inv_d) as f32;
        let inv_std = 1.0_f32 / (var + eps).sqrt();

        for i in 0..d {
            out[i] = (x[i] - mean) * inv_std * self.weight[i] + self.bias[i];
        }
    }

    /// GroupNorm with `n_groups` equal groups and explicit `eps` (RWKV-7 `ln_x` uses `eps = 64e-5`).
    pub fn group_norm_into(&self, x: &[f32], n_groups: usize, eps: f32, out: &mut [f32]) {
        let d = self.weight.len();
        assert_eq!(x.len(), d, "Rwkv7LayerNorm::group_norm_into x.len mismatch");
        assert_eq!(
            out.len(),
            d,
            "Rwkv7LayerNorm::group_norm_into out.len mismatch"
        );
        assert_eq!(self.bias.len(), d);
        assert!(
            n_groups > 0 && d.is_multiple_of(n_groups),
            "group_norm_into: d_model ({d}) not divisible by n_groups ({n_groups})"
        );
        let gs = d / n_groups;
        let inv_gs = 1.0_f64 / (gs as f64);

        for g in 0..n_groups {
            let start = g * gs;
            let end = start + gs;
            let slice = &x[start..end];
            let mean = (slice.iter().map(|&v| v as f64).sum::<f64>() * inv_gs) as f32;
            let var = (slice
                .iter()
                .map(|&v| {
                    let diff = (v - mean) as f64;
                    diff * diff
                })
                .sum::<f64>()
                * inv_gs) as f32;
            let inv_std = 1.0_f32 / (var + eps).sqrt();
            for i in start..end {
                out[i] = (x[i] - mean) * inv_std * self.weight[i] + self.bias[i];
            }
        }
    }
}

/// Low-rank MLP (`w1: [d_model, rank]`, `w2: [rank, d_model]`, optional `base: [d_model]`)
/// used by RWKV-7 dynamic decay (`w`), in-context learning rate (`a`), value residual (`v`),
/// and output gate (`g`).
#[derive(Clone, Debug, PartialEq)]
pub struct Rwkv7Lora {
    /// Row-major `[d_model, rank]`.
    pub w1: Vec<f32>,
    /// Row-major `[rank, d_model]`.
    pub w2: Vec<f32>,
    /// Optional bias vector `[d_model]` (`w0`, `a0`, `v0`; `None` for `g`).
    pub base: Option<Vec<f32>>,
    pub rank: usize,
    pub d_model: usize,
}

impl Rwkv7Lora {
    /// Computes `out = base + tanh(x @ w1) @ w2` (used for RWKV-7 `w_lora`).
    pub fn forward_tanh_add_base(&self, x: &[f32], out: &mut [f32]) {
        self.forward_impl(x, out, LoraAct::Tanh);
    }

    /// Computes `out = base + (x @ w1) @ w2` (used for RWKV-7 `a_lora` and `v_lora`).
    pub fn forward_linear_add_base(&self, x: &[f32], out: &mut [f32]) {
        self.forward_impl(x, out, LoraAct::Identity);
    }

    /// Computes `out = sigmoid(x @ w1) @ w2` (used for RWKV-7 `g_lora`).
    pub fn forward_sigmoid_gate(&self, x: &[f32], out: &mut [f32]) {
        self.forward_impl(x, out, LoraAct::Sigmoid);
    }

    fn forward_impl(&self, x: &[f32], out: &mut [f32], act: LoraAct) {
        let d = self.d_model;
        let r = self.rank;
        assert_eq!(x.len(), d);
        assert_eq!(out.len(), d);
        assert_eq!(self.w1.len(), d * r);
        assert_eq!(self.w2.len(), r * d);

        let mut h = vec![0.0_f32; r];
        for (i, &xi) in x.iter().enumerate() {
            if xi == 0.0 {
                continue;
            }
            let row = &self.w1[i * r..(i + 1) * r];
            for (hj, &w) in h.iter_mut().zip(row.iter()) {
                *hj += xi * w;
            }
        }
        match act {
            LoraAct::Identity => {}
            LoraAct::Tanh => {
                for hj in &mut h {
                    *hj = hj.tanh();
                }
            }
            LoraAct::Sigmoid => {
                for hj in &mut h {
                    *hj = 1.0_f32 / (1.0_f32 + (-*hj).exp());
                }
            }
        }

        if let Some(base) = &self.base {
            out.copy_from_slice(base);
        } else {
            out.fill(0.0_f32);
        }
        for (j, &hj) in h.iter().enumerate() {
            if hj == 0.0 {
                continue;
            }
            let row = &self.w2[j * d..(j + 1) * d];
            for (oj, &w) in out.iter_mut().zip(row.iter()) {
                *oj += hj * w;
            }
        }
    }
}

#[derive(Clone, Copy)]
enum LoraAct {
    Identity,
    Tanh,
    Sigmoid,
}

/// Complete FP32 weights for a single RWKV-7 transformer block.
#[derive(Clone, Debug, PartialEq)]
pub struct Rwkv7LayerFp32 {
    pub ln0: Option<Rwkv7LayerNorm>,
    pub ln1: Rwkv7LayerNorm,
    pub ln2: Rwkv7LayerNorm,
    pub ln_x: Rwkv7LayerNorm,
    pub x_r: Vec<f32>,
    pub x_w: Vec<f32>,
    pub x_k: Vec<f32>,
    pub x_v: Vec<f32>,
    pub x_a: Vec<f32>,
    pub x_g: Vec<f32>,
    pub w_lora: Rwkv7Lora,
    pub a_lora: Rwkv7Lora,
    pub v_lora: Option<Rwkv7Lora>,
    pub g_lora: Rwkv7Lora,
    pub k_k: Vec<f32>,
    pub k_a: Vec<f32>,
    pub r_k: Vec<f32>,
    /// Row-major `[d_model, d_model]`.
    pub att_r: Vec<f32>,
    /// Row-major `[d_model, d_model]`.
    pub att_k: Vec<f32>,
    /// Row-major `[d_model, d_model]`.
    pub att_v: Vec<f32>,
    /// Row-major `[d_model, d_model]`.
    pub att_o: Vec<f32>,
    pub ffn_x_k: Vec<f32>,
    /// Row-major `[d_ffn, d_model]`.
    pub ffn_key: Vec<f32>,
    /// Row-major `[d_model, d_ffn]`.
    pub ffn_value: Vec<f32>,
}

/// Quantized / packed weights for a single RWKV-7 transformer block.
#[derive(Clone, Debug, PartialEq)]
pub struct Rwkv7PackedLayer {
    pub ln0: Option<Rwkv7LayerNorm>,
    pub ln1: Rwkv7LayerNorm,
    pub ln2: Rwkv7LayerNorm,
    pub ln_x: Rwkv7LayerNorm,
    pub x_r: Vec<f32>,
    pub x_w: Vec<f32>,
    pub x_k: Vec<f32>,
    pub x_v: Vec<f32>,
    pub x_a: Vec<f32>,
    pub x_g: Vec<f32>,
    pub w_lora: Rwkv7Lora,
    pub a_lora: Rwkv7Lora,
    pub v_lora: Option<Rwkv7Lora>,
    pub g_lora: Rwkv7Lora,
    pub k_k: Vec<f32>,
    pub k_a: Vec<f32>,
    pub r_k: Vec<f32>,
    pub att_r: Rwkv7Linear,
    pub att_k: Rwkv7Linear,
    pub att_v: Rwkv7Linear,
    pub att_o: Rwkv7Linear,
    pub ffn_x_k: Vec<f32>,
    pub ffn_key: Rwkv7Linear,
    pub ffn_value: Rwkv7Linear,
    pub meta: LayerQuantMeta,
}

/// Complete in-memory `SNNP0003` packed RWKV-7 model.
#[derive(Clone, Debug, PartialEq)]
pub struct Rwkv7PackedModel {
    pub header: SnnpV3Header,
    pub emb: Rwkv7EmbHead,
    pub ln_out: Rwkv7LayerNorm,
    pub head: Rwkv7EmbHead,
    pub layers: Vec<Rwkv7PackedLayer>,
}

impl Rwkv7PackedModel {
    /// Atomically saves this packed model in `SNNP0003` wire format (`write .tmp -> sync_all -> rename`).
    pub fn save_snnp_v3(&self, path: impl AsRef<Path>) -> Result<(), String> {
        let cfg = self.header.config();
        let mut writer = SnnpV3StreamingWriter::create(
            path,
            &cfg,
            self.header.quant_scope,
            self.header.spike_mode,
            self.header.hadamard_block_size,
            self.header.lm_head_int8,
            self.header.tokenizer_id.clone(),
        )?;
        writer.write_emb(&self.emb)?;
        for (idx, layer) in self.layers.iter().enumerate() {
            writer.write_layer(idx, layer)?;
        }
        writer.write_ln_out(&self.ln_out)?;
        writer.write_head(&self.head)?;
        writer.finish()?;
        Ok(())
    }

    /// Loads an `SNNP0003` packed RWKV-7 model from disk.
    pub fn load_snnp_v3(path: impl AsRef<Path>) -> Result<Self, String> {
        SnnpV3Reader::open(path)?.read_model()
    }
}

// ============================================================================
// Streaming SNNP0003 Writer & Reader
// ============================================================================

fn f32_slice_to_le_bytes(data: &[f32]) -> Vec<u8> {
    let mut buf = Vec::with_capacity(data.len() * 4);
    for &v in data {
        buf.extend_from_slice(&v.to_le_bytes());
    }
    buf
}

fn le_bytes_to_f32_vec(bytes: &[u8], expected_elems: usize, name: &str) -> Result<Vec<f32>, String> {
    let expected_bytes = expected_elems
        .checked_mul(4)
        .ok_or_else(|| format!("tensor '{name}' f32 byte size overflow"))?;
    if bytes.len() != expected_bytes {
        return Err(format!(
            "tensor '{name}': expected {expected_bytes} f32 bytes ({expected_elems} elems), got {}",
            bytes.len()
        ));
    }
    let mut out = Vec::with_capacity(expected_elems);
    for chunk in bytes.chunks_exact(4) {
        out.push(f32::from_le_bytes([chunk[0], chunk[1], chunk[2], chunk[3]]));
    }
    Ok(out)
}

fn sibling_tmp_path(target: &Path, suffix: &str) -> PathBuf {
    let mut os = target.as_os_str().to_os_string();
    os.push(suffix);
    PathBuf::from(os)
}

/// Streaming `SNNP0003` writer that writes tensor payloads sequentially to a temporary file
/// so 2.9B/7.2B conversions never hold all packed layers in RAM at once, then assembles
/// the final `.snnp` atomically (`write .tmp -> sync_all -> rename`).
pub struct SnnpV3StreamingWriter {
    output_path: PathBuf,
    payload_tmp_path: PathBuf,
    payload_writer: BufWriter<File>,
    payload_cursor: u64,
    header: SnnpV3Header,
}

impl SnnpV3StreamingWriter {
    /// Initializes a new streaming `SNNP0003` writer targeting `path`.
    pub fn create(
        path: impl AsRef<Path>,
        cfg: &Rwkv7Config,
        quant_scope: Rwkv7QuantScope,
        spike_mode: Rwkv7SpikeMode,
        hadamard_block_size: usize,
        lm_head_int8: bool,
        tokenizer_id: impl Into<String>,
    ) -> Result<Self, String> {
        cfg.validate()?;
        let output_path = path.as_ref().to_path_buf();
        if let Some(parent) = output_path.parent()
            && !parent.as_os_str().is_empty()
        {
            fs::create_dir_all(parent)
                .map_err(|e| format!("failed to create parent dir {}: {e}", parent.display()))?;
        }
        let payload_tmp_path = sibling_tmp_path(&output_path, ".payload.tmp");
        let payload_file = File::create(&payload_tmp_path).map_err(|e| {
            format!(
                "failed to create streaming payload temp file {}: {e}",
                payload_tmp_path.display()
            )
        })?;

        let header = SnnpV3Header {
            arch_kind: SNNP_V3_ARCH_KIND.to_string(),
            n_layers: cfg.n_layers,
            d_model: cfg.d_model,
            d_ffn: cfg.d_ffn,
            head_size: cfg.head_size,
            n_heads: cfg.n_heads,
            vocab_size: cfg.vocab_size,
            quant_scope,
            spike_mode,
            hadamard_block_size,
            lm_head_int8,
            tokenizer_id: tokenizer_id.into(),
            layer_quant_mask: Vec::with_capacity(cfg.n_layers),
            tensors: Vec::new(),
        };

        Ok(Self {
            output_path,
            payload_tmp_path,
            payload_writer: BufWriter::new(payload_file),
            payload_cursor: 0,
            header,
        })
    }

    fn write_aligned_blob(
        &mut self,
        name: String,
        dtype: &str,
        shape: Vec<usize>,
        bytes: &[u8],
    ) -> Result<(), String> {
        let aligned_offset = align_up_u64(self.payload_cursor, SNNP_V3_ALIGN as u64);
        let pad_before = (aligned_offset - self.payload_cursor) as usize;
        if pad_before > 0 {
            let zeros = [0u8; SNNP_V3_ALIGN];
            self.payload_writer
                .write_all(&zeros[..pad_before])
                .map_err(|e| format!("failed writing alignment padding for '{name}': {e}"))?;
            self.payload_cursor = aligned_offset;
        }

        self.payload_writer
            .write_all(bytes)
            .map_err(|e| format!("failed writing payload for '{name}': {e}"))?;
        let byte_len = bytes.len() as u64;
        self.payload_cursor += byte_len;

        self.header.tensors.push(SnnpV3TensorEntry {
            name,
            dtype: dtype.to_string(),
            shape,
            byte_offset: aligned_offset,
            byte_len,
        });
        Ok(())
    }

    fn write_f32(&mut self, name: String, shape: Vec<usize>, data: &[f32]) -> Result<(), String> {
        let bytes = f32_slice_to_le_bytes(data);
        self.write_aligned_blob(name, "f32", shape, &bytes)
    }

    fn write_layer_norm(&mut self, prefix: &str, ln: &Rwkv7LayerNorm) -> Result<(), String> {
        self.write_f32(format!("{prefix}.weight"), vec![ln.weight.len()], &ln.weight)?;
        self.write_f32(format!("{prefix}.bias"), vec![ln.bias.len()], &ln.bias)?;
        Ok(())
    }

    fn write_lora(&mut self, prefix: &str, lora: &Rwkv7Lora) -> Result<(), String> {
        if let Some(base) = &lora.base {
            self.write_f32(format!("{prefix}0"), vec![base.len()], base)?;
        }
        self.write_f32(format!("{prefix}1"), vec![lora.d_model, lora.rank], &lora.w1)?;
        self.write_f32(format!("{prefix}2"), vec![lora.rank, lora.d_model], &lora.w2)?;
        Ok(())
    }

    fn write_linear(&mut self, name: String, lin: &Rwkv7Linear) -> Result<(), String> {
        let bytes = lin.to_bytes();
        self.write_aligned_blob(name, lin.dtype_tag(), vec![lin.rows(), lin.cols()], &bytes)
    }

    fn write_emb_head(&mut self, name: &str, mat: &Rwkv7EmbHead) -> Result<(), String> {
        match mat {
            Rwkv7EmbHead::Int8(m) => {
                let bytes = m.to_bytes();
                self.write_aligned_blob(name.to_string(), "sym_int8", vec![m.rows, m.cols], &bytes)
            }
            Rwkv7EmbHead::Fp32 { rows, cols, data } => {
                self.write_f32(name.to_string(), vec![*rows, *cols], data)
            }
        }
    }

    /// Streams the token embedding table (`emb.weight`).
    pub fn write_emb(&mut self, emb: &Rwkv7EmbHead) -> Result<(), String> {
        self.write_emb_head("emb.weight", emb)
    }

    /// Streams all tensors and metadata for a single packed RWKV-7 block `layer_idx`.
    pub fn write_layer(&mut self, layer_idx: usize, layer: &Rwkv7PackedLayer) -> Result<(), String> {
        let p = format!("blocks.{layer_idx}");
        if let Some(ln0) = &layer.ln0 {
            self.write_layer_norm(&format!("{p}.ln0"), ln0)?;
        }
        self.write_layer_norm(&format!("{p}.ln1"), &layer.ln1)?;
        self.write_layer_norm(&format!("{p}.ln2"), &layer.ln2)?;
        self.write_layer_norm(&format!("{p}.att.ln_x"), &layer.ln_x)?;

        self.write_f32(format!("{p}.att.x_r"), vec![layer.x_r.len()], &layer.x_r)?;
        self.write_f32(format!("{p}.att.x_w"), vec![layer.x_w.len()], &layer.x_w)?;
        self.write_f32(format!("{p}.att.x_k"), vec![layer.x_k.len()], &layer.x_k)?;
        self.write_f32(format!("{p}.att.x_v"), vec![layer.x_v.len()], &layer.x_v)?;
        self.write_f32(format!("{p}.att.x_a"), vec![layer.x_a.len()], &layer.x_a)?;
        self.write_f32(format!("{p}.att.x_g"), vec![layer.x_g.len()], &layer.x_g)?;

        self.write_lora(&format!("{p}.att.w"), &layer.w_lora)?;
        self.write_lora(&format!("{p}.att.a"), &layer.a_lora)?;
        if let Some(v_lora) = &layer.v_lora {
            self.write_lora(&format!("{p}.att.v"), v_lora)?;
        }
        self.write_lora(&format!("{p}.att.g"), &layer.g_lora)?;

        self.write_f32(format!("{p}.att.k_k"), vec![layer.k_k.len()], &layer.k_k)?;
        self.write_f32(format!("{p}.att.k_a"), vec![layer.k_a.len()], &layer.k_a)?;
        self.write_f32(format!("{p}.att.r_k"), vec![layer.r_k.len()], &layer.r_k)?;

        self.write_linear(format!("{p}.att.receptance.weight"), &layer.att_r)?;
        self.write_linear(format!("{p}.att.key.weight"), &layer.att_k)?;
        self.write_linear(format!("{p}.att.value.weight"), &layer.att_v)?;
        self.write_linear(format!("{p}.att.output.weight"), &layer.att_o)?;

        self.write_f32(format!("{p}.ffn.x_k"), vec![layer.ffn_x_k.len()], &layer.ffn_x_k)?;
        self.write_linear(format!("{p}.ffn.key.weight"), &layer.ffn_key)?;
        self.write_linear(format!("{p}.ffn.value.weight"), &layer.ffn_value)?;

        let mut meta = layer.meta.clone();
        meta.layer = layer_idx;
        self.header.layer_quant_mask.push(meta);
        Ok(())
    }

    /// Streams the final LayerNorm (`ln_out.{weight,bias}`).
    pub fn write_ln_out(&mut self, ln_out: &Rwkv7LayerNorm) -> Result<(), String> {
        self.write_layer_norm("ln_out", ln_out)
    }

    /// Streams the output projection head (`head.weight`).
    pub fn write_head(&mut self, head: &Rwkv7EmbHead) -> Result<(), String> {
        self.write_emb_head("head.weight", head)
    }

    /// Finalizes the `SNNP0003` file atomically (`write .tmp -> sync_all -> rename`) and cleans up
    /// the temporary payload buffer.
    pub fn finish(mut self) -> Result<SnnpV3Header, String> {
        self.payload_writer
            .flush()
            .map_err(|e| format!("failed flushing payload temp file: {e}"))?;
        drop(self.payload_writer);

        self.header.layer_quant_mask.sort_by_key(|m| m.layer);
        let header_json = serde_json::to_vec(&self.header)
            .map_err(|e| format!("failed serializing SnnpV3Header JSON: {e}"))?;
        let header_len_u32 = u32::try_from(header_json.len())
            .map_err(|_| format!("SnnpV3Header JSON too large ({} bytes)", header_json.len()))?;

        let final_tmp_path = sibling_tmp_path(&self.output_path, ".tmp");
        let assemble_res = (|| -> Result<(), String> {
            let out_file = File::create(&final_tmp_path).map_err(|e| {
                format!(
                    "failed to create staging output {}: {e}",
                    final_tmp_path.display()
                )
            })?;
            let mut w = BufWriter::new(out_file);

            w.write_all(SNNP_MAGIC_V3)
                .map_err(|e| format!("failed writing SNNP0003 magic: {e}"))?;
            w.write_all(&SNNP_V3_VERSION.to_le_bytes())
                .map_err(|e| format!("failed writing SNNP0003 version: {e}"))?;
            w.write_all(&header_len_u32.to_le_bytes())
                .map_err(|e| format!("failed writing SNNP0003 header_len: {e}"))?;
            w.write_all(&header_json)
                .map_err(|e| format!("failed writing SNNP0003 header JSON: {e}"))?;

            let raw_header_end = 16usize + header_json.len();
            let padded_header_end = align_up_usize(raw_header_end, SNNP_V3_ALIGN);
            let pad = padded_header_end - raw_header_end;
            if pad > 0 {
                let zeros = [0u8; SNNP_V3_ALIGN];
                w.write_all(&zeros[..pad])
                    .map_err(|e| format!("failed writing header alignment padding: {e}"))?;
            }

            // Stream-copy payload bytes in 1 MiB chunks so peak RAM stays tiny.
            let mut payload_in = File::open(&self.payload_tmp_path).map_err(|e| {
                format!(
                    "failed reopening payload temp {}: {e}",
                    self.payload_tmp_path.display()
                )
            })?;
            let mut copy_buf = vec![0u8; STREAM_COPY_BUF_BYTES];
            loop {
                let n = payload_in
                    .read(&mut copy_buf)
                    .map_err(|e| format!("failed reading payload temp: {e}"))?;
                if n == 0 {
                    break;
                }
                w.write_all(&copy_buf[..n])
                    .map_err(|e| format!("failed writing payload chunk: {e}"))?;
            }

            w.flush()
                .map_err(|e| format!("failed flushing staging file: {e}"))?;
            let inner = w
                .into_inner()
                .map_err(|e| format!("failed unwrapping BufWriter: {e}"))?;
            inner
                .sync_all()
                .map_err(|e| format!("failed fsync on {}: {e}", final_tmp_path.display()))?;
            Ok(())
        })();

        let _ = fs::remove_file(&self.payload_tmp_path);
        if let Err(err) = assemble_res {
            let _ = fs::remove_file(&final_tmp_path);
            return Err(err);
        }

        fs::rename(&final_tmp_path, &self.output_path).map_err(|e| {
            let _ = fs::remove_file(&final_tmp_path);
            format!(
                "failed atomic rename {} -> {}: {e}",
                final_tmp_path.display(),
                self.output_path.display()
            )
        })?;

        Ok(self.header)
    }
}

/// Random-access reader for `SNNP0003` packed RWKV-7 files.
pub struct SnnpV3Reader {
    file: BufReader<File>,
    header: SnnpV3Header,
    payload_start: u64,
    tensor_index: HashMap<String, usize>,
}

impl SnnpV3Reader {
    /// Opens an `SNNP0003` file, validates its magic/version, and parses the JSON header.
    pub fn open(path: impl AsRef<Path>) -> Result<Self, String> {
        let path_ref = path.as_ref();
        let file = File::open(path_ref)
            .map_err(|e| format!("failed to open {}: {e}", path_ref.display()))?;
        let mut reader = BufReader::new(file);

        let mut prefix = [0u8; 16];
        reader
            .read_exact(&mut prefix)
            .map_err(|e| format!("failed reading SNNP0003 prefix from {}: {e}", path_ref.display()))?;

        if &prefix[0..8] != SNNP_MAGIC_V3 {
            return Err(format!(
                "{} is not an SNNP0003 file (got magic {:?})",
                path_ref.display(),
                &prefix[0..8]
            ));
        }
        let version = u32::from_le_bytes([prefix[8], prefix[9], prefix[10], prefix[11]]);
        if version != SNNP_V3_VERSION {
            return Err(format!(
                "unsupported SNNP0003 version {version} (expected {SNNP_V3_VERSION})"
            ));
        }
        let header_len =
            u32::from_le_bytes([prefix[12], prefix[13], prefix[14], prefix[15]]) as usize;
        let mut header_bytes = vec![0u8; header_len];
        reader
            .read_exact(&mut header_bytes)
            .map_err(|e| format!("failed reading SNNP0003 header JSON: {e}"))?;

        let header: SnnpV3Header = serde_json::from_slice(&header_bytes)
            .map_err(|e| format!("failed parsing SNNP0003 header JSON: {e}"))?;
        header.config().validate()?;

        let payload_start = align_up_u64(16u64 + header_len as u64, SNNP_V3_ALIGN as u64);
        let mut tensor_index = HashMap::with_capacity(header.tensors.len());
        for (idx, entry) in header.tensors.iter().enumerate() {
            tensor_index.insert(entry.name.clone(), idx);
        }

        Ok(Self {
            file: reader,
            header,
            payload_start,
            tensor_index,
        })
    }

    /// Returns the parsed [`SnnpV3Header`].
    #[inline]
    pub fn header(&self) -> &SnnpV3Header {
        &self.header
    }

    /// Returns the 64-byte-aligned byte offset where tensor payloads begin.
    #[inline]
    pub fn payload_start(&self) -> u64 {
        self.payload_start
    }

    /// Returns `true` if a tensor with `name` is present in the header directory.
    #[inline]
    pub fn has_tensor(&self, name: &str) -> bool {
        self.tensor_index.contains_key(name)
    }

    /// Reads the raw payload bytes and directory entry of tensor `name`.
    pub fn read_tensor_bytes(&mut self, name: &str) -> Result<(SnnpV3TensorEntry, Vec<u8>), String> {
        let &idx = self
            .tensor_index
            .get(name)
            .ok_or_else(|| format!("missing tensor '{name}' in SNNP0003 header"))?;
        let entry = self.header.tensors[idx].clone();
        let abs_offset = self
            .payload_start
            .checked_add(entry.byte_offset)
            .ok_or_else(|| format!("tensor '{name}' file offset overflow"))?;
        self.file
            .seek(SeekFrom::Start(abs_offset))
            .map_err(|e| format!("failed seeking to tensor '{name}' at {abs_offset}: {e}"))?;
        let len = usize::try_from(entry.byte_len)
            .map_err(|_| format!("tensor '{name}' byte_len {} overflows usize", entry.byte_len))?;
        let mut buf = vec![0u8; len];
        self.file
            .read_exact(&mut buf)
            .map_err(|e| format!("failed reading tensor '{name}' ({len} bytes): {e}"))?;
        Ok((entry, buf))
    }

    /// Reads an `"f32"` tensor as `Vec<f32>`.
    pub fn read_f32_vec(&mut self, name: &str) -> Result<Vec<f32>, String> {
        let (entry, bytes) = self.read_tensor_bytes(name)?;
        if entry.dtype != "f32" {
            return Err(format!(
                "tensor '{name}': expected dtype 'f32', got '{}'",
                entry.dtype
            ));
        }
        let elems: usize = entry.shape.iter().copied().product();
        le_bytes_to_f32_vec(&bytes, elems, name)
    }

    /// Reads a packed linear weight tensor (`sym_int8`, `ternary_2bit_row`, or `ternary_2bit_col`).
    pub fn read_linear(&mut self, name: &str) -> Result<Rwkv7Linear, String> {
        let (entry, bytes) = self.read_tensor_bytes(name)?;
        if entry.shape.len() != 2 {
            return Err(format!(
                "linear tensor '{name}': expected 2D shape, got {:?}",
                entry.shape
            ));
        }
        let rows = entry.shape[0];
        let cols = entry.shape[1];
        match entry.dtype.as_str() {
            "sym_int8" => Ok(Rwkv7Linear::Int8(SymInt8Matrix::from_bytes(&bytes, rows, cols)?)),
            "ternary_2bit_row" => Ok(Rwkv7Linear::TernaryRow(Ternary2BitRowMatrix::from_bytes(
                &bytes, rows, cols,
            )?)),
            "ternary_2bit_col" => Ok(Rwkv7Linear::TernaryCol(Ternary2BitColMatrix::from_bytes(
                &bytes, rows, cols,
            )?)),
            other => Err(format!(
                "linear tensor '{name}': unsupported dtype '{other}'"
            )),
        }
    }

    /// Reads an embedding or LM head matrix (`sym_int8` or `f32`).
    pub fn read_emb_head(&mut self, name: &str) -> Result<Rwkv7EmbHead, String> {
        let (entry, bytes) = self.read_tensor_bytes(name)?;
        if entry.shape.len() != 2 {
            return Err(format!(
                "emb/head tensor '{name}': expected 2D shape, got {:?}",
                entry.shape
            ));
        }
        let rows = entry.shape[0];
        let cols = entry.shape[1];
        match entry.dtype.as_str() {
            "sym_int8" => Ok(Rwkv7EmbHead::Int8(SymInt8Matrix::from_bytes(
                &bytes, rows, cols,
            )?)),
            "f32" => {
                let data = le_bytes_to_f32_vec(&bytes, rows * cols, name)?;
                Ok(Rwkv7EmbHead::Fp32 { rows, cols, data })
            }
            other => Err(format!(
                "emb/head tensor '{name}': unsupported dtype '{other}'"
            )),
        }
    }

    fn read_layer_norm(&mut self, prefix: &str) -> Result<Rwkv7LayerNorm, String> {
        let weight = self.read_f32_vec(&format!("{prefix}.weight"))?;
        let bias = self.read_f32_vec(&format!("{prefix}.bias"))?;
        Ok(Rwkv7LayerNorm { weight, bias })
    }

    fn read_lora(&mut self, prefix: &str, has_base: bool) -> Result<Rwkv7Lora, String> {
        let base = if has_base {
            Some(self.read_f32_vec(&format!("{prefix}0"))?)
        } else {
            None
        };
        let (w1_entry, w1_bytes) = self.read_tensor_bytes(&format!("{prefix}1"))?;
        if w1_entry.shape.len() != 2 {
            return Err(format!(
                "LoRA tensor '{prefix}1': expected 2D shape [d_model, rank], got {:?}",
                w1_entry.shape
            ));
        }
        let d_model = w1_entry.shape[0];
        let rank = w1_entry.shape[1];
        let w1 = le_bytes_to_f32_vec(&w1_bytes, d_model * rank, &format!("{prefix}1"))?;
        let w2 = self.read_f32_vec(&format!("{prefix}2"))?;
        if w2.len() != rank * d_model {
            return Err(format!(
                "LoRA tensor '{prefix}2': expected {} elems, got {}",
                rank * d_model,
                w2.len()
            ));
        }
        Ok(Rwkv7Lora {
            w1,
            w2,
            base,
            rank,
            d_model,
        })
    }

    /// Reads a single packed RWKV-7 block `layer_idx`.
    pub fn read_layer(&mut self, layer_idx: usize) -> Result<Rwkv7PackedLayer, String> {
        let p = format!("blocks.{layer_idx}");
        let ln0 = if self.has_tensor(&format!("{p}.ln0.weight")) {
            Some(self.read_layer_norm(&format!("{p}.ln0"))?)
        } else {
            None
        };
        let ln1 = self.read_layer_norm(&format!("{p}.ln1"))?;
        let ln2 = self.read_layer_norm(&format!("{p}.ln2"))?;
        let ln_x = self.read_layer_norm(&format!("{p}.att.ln_x"))?;

        let x_r = self.read_f32_vec(&format!("{p}.att.x_r"))?;
        let x_w = self.read_f32_vec(&format!("{p}.att.x_w"))?;
        let x_k = self.read_f32_vec(&format!("{p}.att.x_k"))?;
        let x_v = self.read_f32_vec(&format!("{p}.att.x_v"))?;
        let x_a = self.read_f32_vec(&format!("{p}.att.x_a"))?;
        let x_g = self.read_f32_vec(&format!("{p}.att.x_g"))?;

        let w_lora = self.read_lora(&format!("{p}.att.w"), true)?;
        let a_lora = self.read_lora(&format!("{p}.att.a"), true)?;
        let v_lora = if self.has_tensor(&format!("{p}.att.v1")) {
            Some(self.read_lora(
                &format!("{p}.att.v"),
                self.has_tensor(&format!("{p}.att.v0")),
            )?)
        } else {
            None
        };
        let g_lora = self.read_lora(&format!("{p}.att.g"), false)?;

        let k_k = self.read_f32_vec(&format!("{p}.att.k_k"))?;
        let k_a = self.read_f32_vec(&format!("{p}.att.k_a"))?;
        let r_k = self.read_f32_vec(&format!("{p}.att.r_k"))?;

        let att_r = self.read_linear(&format!("{p}.att.receptance.weight"))?;
        let att_k = self.read_linear(&format!("{p}.att.key.weight"))?;
        let att_v = self.read_linear(&format!("{p}.att.value.weight"))?;
        let att_o = self.read_linear(&format!("{p}.att.output.weight"))?;

        let ffn_x_k = self.read_f32_vec(&format!("{p}.ffn.x_k"))?;
        let ffn_key = self.read_linear(&format!("{p}.ffn.key.weight"))?;
        let ffn_value = self.read_linear(&format!("{p}.ffn.value.weight"))?;

        let meta = self
            .header
            .layer_quant_mask
            .iter()
            .find(|m| m.layer == layer_idx)
            .cloned()
            .ok_or_else(|| format!("missing LayerQuantMeta for layer {layer_idx}"))?;

        Ok(Rwkv7PackedLayer {
            ln0,
            ln1,
            ln2,
            ln_x,
            x_r,
            x_w,
            x_k,
            x_v,
            x_a,
            x_g,
            w_lora,
            a_lora,
            v_lora,
            g_lora,
            k_k,
            k_a,
            r_k,
            att_r,
            att_k,
            att_v,
            att_o,
            ffn_x_k,
            ffn_key,
            ffn_value,
            meta,
        })
    }

    /// Reads the entire [`Rwkv7PackedModel`] into memory.
    pub fn read_model(&mut self) -> Result<Rwkv7PackedModel, String> {
        let emb = self.read_emb_head("emb.weight")?;
        let ln_out = self.read_layer_norm("ln_out")?;
        let head = self.read_emb_head("head.weight")?;
        let n_layers = self.header.n_layers;
        let mut layers = Vec::with_capacity(n_layers);
        for l in 0..n_layers {
            layers.push(self.read_layer(l)?);
        }
        Ok(Rwkv7PackedModel {
            header: self.header.clone(),
            emb,
            ln_out,
            head,
            layers,
        })
    }
}

/// Returns `true` if `path` exists and begins with the 8-byte `SNNP0003` magic header.
pub fn is_snnp_v3_file(path: &Path) -> bool {
    let Ok(mut f) = File::open(path) else {
        return false;
    };
    let mut magic = [0u8; 8];
    if f.read_exact(&mut magic).is_err() {
        return false;
    }
    &magic == SNNP_MAGIC_V3
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_enum_parsing_and_display() {
        assert_eq!(
            Rwkv7QuantScope::from_str_opt("ffn-ternary"),
            Some(Rwkv7QuantScope::FfnTernary)
        );
        assert_eq!(
            Rwkv7QuantScope::from_str_opt("ffn_ternary"),
            Some(Rwkv7QuantScope::FfnTernary)
        );
        assert_eq!(
            Rwkv7QuantScope::from_str_opt("full-ternary"),
            Some(Rwkv7QuantScope::FullTernary)
        );
        assert_eq!(
            Rwkv7QuantScope::from_str_opt("full_ternary"),
            Some(Rwkv7QuantScope::FullTernary)
        );
        assert_eq!(
            Rwkv7QuantScope::from_str_opt("hybrid"),
            Some(Rwkv7QuantScope::Hybrid)
        );
        assert_eq!(Rwkv7QuantScope::from_str_opt("unknown"), None);

        assert_eq!(Rwkv7SpikeMode::from_str_opt("isn2"), Some(Rwkv7SpikeMode::Isn2));
        assert_eq!(Rwkv7SpikeMode::from_str_opt("bipolar"), Some(Rwkv7SpikeMode::Bipolar));
        assert_eq!(Rwkv7SpikeMode::from_str_opt("relu2"), Some(Rwkv7SpikeMode::Relu2));
        assert_eq!(LayerQuantKind::Int8.as_str(), "int8");
        assert_eq!(LayerQuantKind::Ternary2Bit.as_str(), "ternary_2bit");
    }

    #[test]
    fn test_sym_int8_and_int8_act_ternary_matvec() {
        let rows = 8;
        let cols = 37;
        let w: Vec<f32> = (0..rows * cols)
            .map(|i| (((i * 17) % 23) as f32 - 11.0) * 0.05)
            .collect();
        let x: Vec<f32> = (0..cols)
            .map(|c| (((c * 13) % 19) as f32 - 9.0) * 0.1)
            .collect();

        let sym = SymInt8Matrix::pack_from_f32(&w, rows, cols);
        assert_eq!(sym.byte_size(), sym.to_bytes().len());
        let sym_rt = SymInt8Matrix::from_bytes(&sym.to_bytes(), rows, cols).unwrap();
        assert_eq!(sym, sym_rt);

        let mut out_q = vec![0.0_f32; rows];
        sym.matvec(&x, &mut out_q);
        for r in 0..rows {
            let ref_v: f32 = (0..cols).map(|c| w[r * cols + c] * x[c]).sum();
            assert!((out_q[r] - ref_v).abs() < 0.03, "int8 error too large: {} vs {}", out_q[r], ref_v);
        }

        let w_q: Vec<i8> = (0..rows * cols)
            .map(|i| match i % 3 {
                0 => 1,
                1 => -1,
                _ => 0,
            })
            .collect();
        let t_row = Ternary2BitRowMatrix::pack_from_ternary_i8(&w_q, rows, cols, 0.2);
        let mut out_f32 = vec![0.0_f32; rows];
        let mut out_i8 = vec![0.0_f32; rows];
        t_row.matvec_f32(&x, &mut out_f32);
        t_row.matvec_int8_act(&x, &mut out_i8);
        for r in 0..rows {
            assert!(
                (out_f32[r] - out_i8[r]).abs() < 0.05,
                "int8_act parity drift: {} vs {}",
                out_f32[r],
                out_i8[r]
            );
        }
    }

    #[test]
    fn test_simd_kernels_exact_parity_with_scalar() {
        for &(rows, cols) in &[(73usize, 137usize), (128, 256)] {
            let a: Vec<f32> = (0..cols)
                .map(|i| (((i * 29 + 7) % 41) as f32 - 20.0) * 0.13)
                .collect();
            let b: Vec<f32> = (0..cols)
                .map(|i| (((i * 19 + 3) % 37) as f32 - 18.0) * 0.11)
                .collect();
            let d_simd = dot_f32_simd(&a, &b);
            let d_scalar = dot_f32_scalar(&a, &b);
            assert!(
                (d_simd - d_scalar).abs() < 1e-4,
                "dot_f32_simd drift ({rows}x{cols}): {d_simd} vs {d_scalar}"
            );

            // SymInt8Matrix exact match against dequantized scalar reference
            let w: Vec<f32> = (0..rows * cols)
                .map(|i| (((i * 13 + 5) % 53) as f32 - 26.0) * 0.04)
                .collect();
            let sym = SymInt8Matrix::pack_from_f32(&w, rows, cols);
            let mut out_sym = vec![0.0_f32; rows];
            sym.matvec(&a, &mut out_sym);
            for (r, &got) in out_sym.iter().enumerate() {
                let ref_acc: f32 = sym.data[r * cols..(r + 1) * cols]
                    .iter()
                    .zip(a.iter())
                    .map(|(&q, &xv)| (q as f32) * xv)
                    .sum();
                let expected = ref_acc * sym.row_scales[r];
                assert!(
                    (got - expected).abs() < 1e-4,
                    "SymInt8Matrix SIMD drift r={r} ({rows}x{cols}): {got} vs {expected}"
                );
            }

            // Ternary2BitRowMatrix exact match against scalar reference
            let w_q: Vec<i8> = (0..rows * cols)
                .map(|i| match (i * 7 + (i / cols) * 3) % 5 {
                    0 | 1 => 1,
                    2 => -1,
                    _ => 0,
                })
                .collect();
            let gamma = 0.37_f32;
            let t_row = Ternary2BitRowMatrix::pack_from_ternary_i8(&w_q, rows, cols, gamma);
            let mut out_row = vec![0.0_f32; rows];
            t_row.matvec_f32(&a, &mut out_row);
            for (r, &got) in out_row.iter().enumerate() {
                let ref_acc: f32 = w_q[r * cols..(r + 1) * cols]
                    .iter()
                    .zip(a.iter())
                    .map(|(&q, &xv)| (q as f32) * xv)
                    .sum();
                let expected = ref_acc * gamma;
                assert!(
                    (got - expected).abs() < 1e-4,
                    "Ternary2BitRowMatrix SIMD drift r={r} ({rows}x{cols}): {got} vs {expected}"
                );
            }

            // Ternary2BitColMatrix exact match against scalar reference (sparse spikes)
            let t_col = Ternary2BitColMatrix::pack_from_ternary_i8(&w_q, rows, cols, gamma);
            let spikes: Vec<f32> = (0..cols)
                .map(|c| match c % 11 {
                    0 => 1.0,
                    3 => 2.0,
                    7 => -1.0,
                    _ => 0.0,
                })
                .collect();
            let mut out_col = vec![0.0_f32; rows];
            t_col.matvec_spikes_event_driven(&spikes, &mut out_col);
            for (r, &got) in out_col.iter().enumerate() {
                let ref_acc: f32 = w_q[r * cols..(r + 1) * cols]
                    .iter()
                    .zip(spikes.iter())
                    .map(|(&q, &sv)| (q as f32) * sv)
                    .sum();
                let expected = ref_acc * gamma;
                assert!(
                    (got - expected).abs() < 1e-4,
                    "Ternary2BitColMatrix SIMD drift r={r} ({rows}x{cols}): {got} vs {expected}"
                );
            }
            // Per-row scale serialization roundtrip + SIMD parity for both Row and Col matrices
            let row_gammas: Vec<f32> = (0..rows).map(|r| 0.1 + (r as f32) * 0.015).collect();
            let t_row_pr =
                Ternary2BitRowMatrix::pack_from_ternary_i8_per_row(&w_q, rows, cols, row_gammas.clone());
            assert_eq!(t_row_pr.byte_size(), t_row_pr.to_bytes().len());
            let t_row_pr_rt =
                Ternary2BitRowMatrix::from_bytes(&t_row_pr.to_bytes(), rows, cols).unwrap();
            assert_eq!(t_row_pr, t_row_pr_rt);
            let mut out_row_pr = vec![0.0_f32; rows];
            t_row_pr_rt.matvec_f32(&a, &mut out_row_pr);
            for (r, &got) in out_row_pr.iter().enumerate() {
                let ref_acc: f32 = w_q[r * cols..(r + 1) * cols]
                    .iter()
                    .zip(a.iter())
                    .map(|(&q, &xv)| (q as f32) * xv)
                    .sum();
                let expected = ref_acc * row_gammas[r];
                assert!(
                    (got - expected).abs() < 1e-4,
                    "Per-row Ternary2BitRowMatrix drift r={r}: {got} vs {expected}"
                );
            }

            let t_col_pr =
                Ternary2BitColMatrix::pack_from_ternary_i8_per_row(&w_q, rows, cols, row_gammas.clone());
            assert_eq!(t_col_pr.byte_size(), t_col_pr.to_bytes().len());
            let t_col_pr_rt =
                Ternary2BitColMatrix::from_bytes(&t_col_pr.to_bytes(), rows, cols).unwrap();
            assert_eq!(t_col_pr, t_col_pr_rt);
            let mut out_col_pr = vec![0.0_f32; rows];
            t_col_pr_rt.matvec_spikes_event_driven(&spikes, &mut out_col_pr);
            for (r, &got) in out_col_pr.iter().enumerate() {
                let ref_acc: f32 = w_q[r * cols..(r + 1) * cols]
                    .iter()
                    .zip(spikes.iter())
                    .map(|(&q, &sv)| (q as f32) * sv)
                    .sum();
                let expected = ref_acc * row_gammas[r];
                assert!(
                    (got - expected).abs() < 1e-4,
                    "Per-row Ternary2BitColMatrix drift r={r}: {got} vs {expected}"
                );
            }
        }
    }

    #[test]
    fn test_is_snnp_v3_file_negative() {
        let mut p = std::env::temp_dir();
        p.push(format!("terspike_not_v3_{}.bin", std::process::id()));
        std::fs::write(&p, b"SNNP0002dummy").unwrap();
        assert!(!is_snnp_v3_file(&p));
        let _ = std::fs::remove_file(&p);
    }
}
