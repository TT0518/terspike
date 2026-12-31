//! Layer-wise streaming RWKV-7 Post-Training Quantization (PTQ) & calibration engine.
//!
//! Converts FP32 / FP16 / BF16 RWKV-7 `.safetensors` checkpoints directly into packed
//! `SNNP0003` binary models one transformer block at a time (`O(1)` layer RAM), supporting:
//! - Pure-`std` lazy `.safetensors` streaming reader (`F32` / `F16` / `BF16` / `F64`) & atomic writer
//! - SmoothQuant-style channel scaling (`smooth_alpha`, zero runtime overhead via LayerNorm absorption)
//! - Block-wise orthonormal Walsh-Hadamard rotation (`hadamard_block_size`: `0 | 64 | 128`)
//! - Output-based ternary quantization via alternating minimization
//! - 20-point percentile grid search for FFN spike threshold `v_th` and output scale `c*`
//! - 2-stage quantization scope (`FfnTernary`, `FullTernary`, `Hybrid`) with automatic
//!   per-layer TimeMix cosine-similarity INT8 fallback (`fallback_cos_sim`)
//! - Cumulative error-aware layer propagation (`X_{l+1} = Block_Q(X_l)`) and streaming
//!   latent checkpoint export (`--export-latent-ckpt`)

use std::collections::BTreeMap;
use std::fs::{self, File};
use std::io::{BufReader, BufWriter, Read, Seek, SeekFrom, Write};
use std::path::{Path, PathBuf};
use std::time::Instant;

use serde::{Deserialize, Serialize};
use serde_json::{Map, Value, json};

use crate::rwkv7_engine::{
    Rwkv7LayerState, build_synthetic_mini_rwkv7_fp32, fwht_in_place, rwkv7_apply_spike_activation,
    rwkv7_att_layer_fp32_seq, rwkv7_att_packed_pre_o_seq, rwkv7_att_packed_seq,
    rwkv7_block_fp32_seq, rwkv7_ffn_layer_fp32_seq, rwkv7_ffn_packed_step,
};
use crate::rwkv7_format::{
    LayerQuantKind, LayerQuantMeta, Rwkv7Config, Rwkv7EmbHead, Rwkv7LayerFp32, Rwkv7LayerNorm,
    Rwkv7Linear, Rwkv7Lora, Rwkv7PackedLayer, Rwkv7QuantScope, Rwkv7SpikeMode,
    SnnpV3StreamingWriter, SymInt8Matrix, Ternary2BitColMatrix, Ternary2BitRowMatrix, dot_f32_simd,
};

/// Maximum JSON header length accepted by [`LazySafetensorsReader`] (128 MiB).
const MAX_SAFETENSORS_HEADER_BYTES: u64 = 128 * 1024 * 1024;

/// Maximum calibration tokens used directly inside dense alternating-minimization loops.
/// When total calibration tokens exceed this cap, tokens are uniformly stride-subsampled so
/// 2.9B / 7.2B CPU calibration stays fast and memory-bounded.
const MAX_ALT_MIN_TOKENS: usize = 512;

/// Maximum token positions evaluated for validation cross-entropy / PPL so huge vocabularies
/// (e.g. RWKV World 65,536) finish quickly on CPU.
const MAX_LOSS_EVAL_TOKENS: usize = 256;

/// SmoothQuant channel scale clamping range to prevent numerical blowup on dead channels.
const SMOOTH_SCALE_MIN: f32 = 1e-3;
const SMOOTH_SCALE_MAX: f32 = 1e3;

// ============================================================================
// Pure-Std Lazy .safetensors Reader & Writer
// ============================================================================

/// Metadata for a single tensor entry inside a `.safetensors` header.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct SafetensorsTensorMeta {
    /// Safetensors dtype tag (`"F32"`, `"F16"`, `"BF16"`, `"F64"`, ...).
    pub dtype: String,
    /// Tensor dimensions.
    pub shape: Vec<usize>,
    /// Byte offsets `[start, end)` relative to the start of the binary payload (`8 + header_len`).
    pub data_offsets: [u64; 2],
}

impl SafetensorsTensorMeta {
    /// Total number of scalar elements in the tensor.
    #[inline]
    pub fn numel(&self) -> usize {
        self.shape.iter().copied().product::<usize>()
    }

    /// Byte length of the tensor payload.
    #[inline]
    pub fn byte_len(&self) -> u64 {
        self.data_offsets[1].saturating_sub(self.data_offsets[0])
    }
}

/// Converts an IEEE 754 binary16 (`F16`) bit pattern to `f32` without external dependencies.
#[inline]
pub fn f16_to_f32(bits: u16) -> f32 {
    let sign = ((bits >> 15) as u32) << 31;
    let exp = ((bits >> 10) & 0x1F) as u32;
    let mant = (bits & 0x03FF) as u32;

    if exp == 0 {
        if mant == 0 {
            return f32::from_bits(sign);
        }
        // Subnormal binary16: value = (-1)^sign * 2^-14 * (mant / 2^10)
        let mut m = mant;
        let mut e: i32 = -14;
        while (m & 0x0400) == 0 {
            m <<= 1;
            e -= 1;
        }
        m &= 0x03FF;
        let f32_exp = ((e + 127) as u32) << 23;
        let f32_mant = m << 13;
        f32::from_bits(sign | f32_exp | f32_mant)
    } else if exp == 0x1F {
        if mant == 0 {
            f32::from_bits(sign | 0x7F80_0000)
        } else {
            f32::from_bits(sign | 0x7FC0_0000 | (mant << 13))
        }
    } else {
        let f32_exp = (exp + 112) << 23;
        let f32_mant = mant << 13;
        f32::from_bits(sign | f32_exp | f32_mant)
    }
}

/// Converts a `BF16` bit pattern to `f32` via `(bits as u32) << 16`.
#[inline]
pub fn bf16_to_f32(bits: u16) -> f32 {
    f32::from_bits((bits as u32) << 16)
}

/// Pure-`std` lazy streaming `.safetensors` reader.
///
/// Opening a checkpoint reads **only** the 8-byte header length and JSON tensor index, keeping
/// memory usage negligible even for 7.2B+ checkpoints. Individual tensors or single RWKV-7 blocks
/// are read on demand via `Seek`.
pub struct LazySafetensorsReader {
    file: File,
    path: PathBuf,
    file_len: u64,
    data_base: u64,
    tensors: BTreeMap<String, SafetensorsTensorMeta>,
}

impl LazySafetensorsReader {
    /// Opens a `.safetensors` file and parses only its header index.
    pub fn open(path: &Path) -> Result<Self, String> {
        let mut file = File::open(path)
            .map_err(|e| format!("failed to open safetensors '{}': {e}", path.display()))?;
        let file_len = file
            .metadata()
            .map_err(|e| format!("failed to stat safetensors '{}': {e}", path.display()))?
            .len();
        if file_len < 8 {
            return Err(format!(
                "safetensors file '{}' is truncated ({file_len} bytes < 8)",
                path.display()
            ));
        }

        let mut len_buf = [0u8; 8];
        file.read_exact(&mut len_buf)
            .map_err(|e| format!("failed to read safetensors header length: {e}"))?;
        let header_len = u64::from_le_bytes(len_buf);
        if header_len == 0 || header_len > MAX_SAFETENSORS_HEADER_BYTES {
            return Err(format!(
                "invalid safetensors header_len {header_len} in '{}'",
                path.display()
            ));
        }
        let data_base = 8u64
            .checked_add(header_len)
            .ok_or_else(|| "safetensors header_len overflow".to_string())?;
        if data_base > file_len {
            return Err(format!(
                "safetensors header extends past EOF ({data_base} > {file_len}) in '{}'",
                path.display()
            ));
        }

        let mut header_bytes = vec![0u8; header_len as usize];
        file.read_exact(&mut header_bytes)
            .map_err(|e| format!("failed to read safetensors header JSON: {e}"))?;
        let header_val: Value = serde_json::from_slice(&header_bytes)
            .map_err(|e| format!("invalid safetensors header JSON: {e}"))?;
        let header_obj = header_val
            .as_object()
            .ok_or_else(|| "safetensors header JSON root must be an object".to_string())?;

        let mut tensors = BTreeMap::new();
        for (name, val) in header_obj {
            if name == "__metadata__" {
                continue;
            }
            let obj = val
                .as_object()
                .ok_or_else(|| format!("safetensors entry '{name}' is not a JSON object"))?;
            let dtype = obj
                .get("dtype")
                .and_then(Value::as_str)
                .ok_or_else(|| format!("safetensors entry '{name}' missing string 'dtype'"))?
                .to_string();
            let shape_arr = obj
                .get("shape")
                .and_then(Value::as_array)
                .ok_or_else(|| format!("safetensors entry '{name}' missing array 'shape'"))?;
            let mut shape = Vec::with_capacity(shape_arr.len());
            for dim in shape_arr {
                let d = dim
                    .as_u64()
                    .ok_or_else(|| format!("safetensors entry '{name}' has non-integer shape"))?;
                shape.push(d as usize);
            }
            let offsets_arr = obj
                .get("data_offsets")
                .and_then(Value::as_array)
                .ok_or_else(|| {
                    format!("safetensors entry '{name}' missing array 'data_offsets'")
                })?;
            if offsets_arr.len() != 2 {
                return Err(format!(
                    "safetensors entry '{name}' data_offsets must have length 2"
                ));
            }
            let start = offsets_arr[0]
                .as_u64()
                .ok_or_else(|| format!("safetensors entry '{name}' invalid start offset"))?;
            let end = offsets_arr[1]
                .as_u64()
                .ok_or_else(|| format!("safetensors entry '{name}' invalid end offset"))?;
            if start > end {
                return Err(format!(
                    "safetensors entry '{name}' has inverted offsets [{start}, {end}]"
                ));
            }
            let abs_end = data_base
                .checked_add(end)
                .ok_or_else(|| format!("safetensors entry '{name}' offset overflow"))?;
            if abs_end > file_len {
                return Err(format!(
                    "safetensors entry '{name}' exceeds file size ({abs_end} > {file_len})"
                ));
            }
            tensors.insert(
                name.clone(),
                SafetensorsTensorMeta {
                    dtype,
                    shape,
                    data_offsets: [start, end],
                },
            );
        }

        Ok(Self {
            file,
            path: path.to_path_buf(),
            file_len,
            data_base,
            tensors,
        })
    }

    /// Returns the source file path.
    #[inline]
    pub fn path(&self) -> &Path {
        &self.path
    }

    /// Returns the total `.safetensors` file size in bytes.
    #[inline]
    pub fn file_len(&self) -> u64 {
        self.file_len
    }

    /// Returns all tensor names present in the header index.
    pub fn tensor_names(&self) -> Vec<&str> {
        self.tensors.keys().map(String::as_str).collect()
    }

    /// Returns metadata for tensor `name`, if present.
    #[inline]
    pub fn tensor_meta(&self, name: &str) -> Option<&SafetensorsTensorMeta> {
        self.tensors.get(name)
    }

    /// Returns `true` if tensor `name` exists in this `.safetensors` file.
    #[inline]
    pub fn contains(&self, name: &str) -> bool {
        self.tensors.contains_key(name)
    }

    /// Auto-detects [`Rwkv7Config`] (`n_layers`, `d_model`, `d_ffn`, `head_size`, `n_heads`,
    /// `vocab_size`) strictly from header tensor shapes (zero payload reads).
    ///
    /// Works unmodified for synthetic mini (`L=2, D=64, d_h=32`), `2.9B` (`L=32, D=2560, d_h=64`),
    /// and `7.2B` (`L=32, D=4096, d_h=64`) checkpoints.
    pub fn detect_rwkv7_config(&self) -> Result<Rwkv7Config, String> {
        let emb_meta = self
            .tensor_meta("emb.weight")
            .ok_or_else(|| "missing required tensor 'emb.weight' in safetensors".to_string())?;
        if emb_meta.shape.len() != 2 {
            return Err(format!(
                "expected 2D 'emb.weight' [vocab_size, d_model], got {:?}",
                emb_meta.shape
            ));
        }
        let vocab_size = emb_meta.shape[0];
        let d_model = emb_meta.shape[1];

        let rec_meta = self
            .tensor_meta("blocks.0.att.receptance.weight")
            .ok_or_else(|| {
                "missing required tensor 'blocks.0.att.receptance.weight' in safetensors".to_string()
            })?;
        if rec_meta.shape != [d_model, d_model] {
            return Err(format!(
                "'blocks.0.att.receptance.weight' shape {:?} mismatches d_model={d_model}",
                rec_meta.shape
            ));
        }

        let ffn_key_meta = self
            .tensor_meta("blocks.0.ffn.key.weight")
            .ok_or_else(|| {
                "missing required tensor 'blocks.0.ffn.key.weight' in safetensors".to_string()
            })?;
        if ffn_key_meta.shape.len() != 2 || ffn_key_meta.shape[1] != d_model {
            return Err(format!(
                "expected 'blocks.0.ffn.key.weight' [d_ffn, {d_model}], got {:?}",
                ffn_key_meta.shape
            ));
        }
        let d_ffn = ffn_key_meta.shape[0];

        let rk_meta = self
            .tensor_meta("blocks.0.att.r_k")
            .ok_or_else(|| "missing required tensor 'blocks.0.att.r_k' in safetensors".to_string())?;
        let (n_heads, head_size) = infer_heads_from_r_k(&rk_meta.shape, d_model)?;

        let mut max_layer: Option<usize> = None;
        for key in self.tensors.keys() {
            if let Some(rest) = key.strip_prefix("blocks.")
                && let Some(dot) = rest.find('.')
                && let Ok(idx) = rest[..dot].parse::<usize>()
            {
                max_layer = Some(max_layer.map_or(idx, |m| m.max(idx)));
            }
        }
        let n_layers = max_layer
            .map(|m| m + 1)
            .ok_or_else(|| "no 'blocks.{l}.*' tensors found in safetensors".to_string())?;

        Ok(Rwkv7Config {
            n_layers,
            d_model,
            d_ffn,
            head_size,
            n_heads,
            vocab_size,
        })
    }

    /// Seeks directly to tensor `name` and decodes its raw payload (`F32`, `F16`, `BF16`, `F64`)
    /// into a contiguous `Vec<f32>`.
    pub fn load_tensor_f32(&mut self, name: &str) -> Result<(Vec<usize>, Vec<f32>), String> {
        let meta = self
            .tensors
            .get(name)
            .ok_or_else(|| format!("tensor '{name}' not found in '{}'", self.path.display()))?
            .clone();

        let elem_bytes: usize = match meta.dtype.as_str() {
            "F32" => 4,
            "F16" | "BF16" => 2,
            "F64" => 8,
            other => {
                return Err(format!(
                    "unsupported safetensors dtype '{other}' for tensor '{name}'"
                ));
            }
        };
        let numel = meta.numel();
        let expected_bytes = (numel as u64)
            .checked_mul(elem_bytes as u64)
            .ok_or_else(|| format!("tensor '{name}' byte length overflow"))?;
        if meta.byte_len() != expected_bytes {
            return Err(format!(
                "tensor '{name}' byte length mismatch: header has {}, expected {expected_bytes} ({} x {elem_bytes})",
                meta.byte_len(),
                numel
            ));
        }

        let offset = self.data_base + meta.data_offsets[0];
        self.file
            .seek(SeekFrom::Start(offset))
            .map_err(|e| format!("failed to seek to tensor '{name}' at {offset}: {e}"))?;

        let mut raw = vec![0u8; expected_bytes as usize];
        self.file
            .read_exact(&mut raw)
            .map_err(|e| format!("failed to read tensor '{name}' bytes: {e}"))?;

        let mut out = Vec::with_capacity(numel);
        match meta.dtype.as_str() {
            "F32" => {
                for chunk in raw.chunks_exact(4) {
                    out.push(f32::from_le_bytes([chunk[0], chunk[1], chunk[2], chunk[3]]));
                }
            }
            "BF16" => {
                for chunk in raw.chunks_exact(2) {
                    let bits = u16::from_le_bytes([chunk[0], chunk[1]]);
                    out.push(bf16_to_f32(bits));
                }
            }
            "F16" => {
                for chunk in raw.chunks_exact(2) {
                    let bits = u16::from_le_bytes([chunk[0], chunk[1]]);
                    out.push(f16_to_f32(bits));
                }
            }
            "F64" => {
                for chunk in raw.chunks_exact(8) {
                    let v = f64::from_le_bytes([
                        chunk[0], chunk[1], chunk[2], chunk[3], chunk[4], chunk[5], chunk[6],
                        chunk[7],
                    ]);
                    out.push(v as f32);
                }
            }
            _ => unreachable!(),
        }

        Ok((meta.shape, out))
    }

    /// Loads a 1D (or squeezed `[1, ..., len]` / `[H, d_h]`) vector tensor with exact element count.
    fn load_vec_checked(&mut self, name: &str, expected_len: usize) -> Result<Vec<f32>, String> {
        let (shape, data) = self.load_tensor_f32(name)?;
        if data.len() != expected_len {
            return Err(format!(
                "tensor '{name}' has {} elements (shape {:?}), expected {expected_len}",
                data.len(),
                shape
            ));
        }
        Ok(data)
    }

    /// Loads a 2D weight matrix `[rows, cols]`.
    fn load_mat_checked(
        &mut self,
        name: &str,
        rows: usize,
        cols: usize,
    ) -> Result<Vec<f32>, String> {
        let (shape, data) = self.load_tensor_f32(name)?;
        if shape != [rows, cols] {
            return Err(format!(
                "tensor '{name}' has shape {:?}, expected [{rows}, {cols}]",
                shape
            ));
        }
        Ok(data)
    }

    /// Loads a `Rwkv7LayerNorm` pair (`{prefix}.weight` and `{prefix}.bias`).
    fn load_layer_norm(&mut self, prefix: &str, d_model: usize) -> Result<Rwkv7LayerNorm, String> {
        let weight = self.load_vec_checked(&format!("{prefix}.weight"), d_model)?;
        let bias = self.load_vec_checked(&format!("{prefix}.bias"), d_model)?;
        Ok(Rwkv7LayerNorm { weight, bias })
    }

    /// Loads an RWKV-7 low-rank LoRA projection (`base` optional + `w1: [d_model, rank]` + `w2: [rank, d_model]`).
    fn load_lora(
        &mut self,
        base_key: Option<&str>,
        w1_key: &str,
        w2_key: &str,
        d_model: usize,
    ) -> Result<Rwkv7Lora, String> {
        let (w1_shape, w1) = self.load_tensor_f32(w1_key)?;
        if w1_shape.len() != 2 || w1_shape[0] != d_model {
            return Err(format!(
                "LoRA '{w1_key}' expected shape [{d_model}, rank], got {:?}",
                w1_shape
            ));
        }
        let rank = w1_shape[1];
        let w2 = self.load_mat_checked(w2_key, rank, d_model)?;
        let base = match base_key {
            Some(k) => Some(self.load_vec_checked(k, d_model)?),
            None => None,
        };
        Ok(Rwkv7Lora {
            w1,
            w2,
            base,
            rank,
            d_model,
        })
    }

    /// Loads **only** `blocks.{layer_idx}.*` from disk into FP32.
    pub fn load_layer_fp32(
        &mut self,
        layer_idx: usize,
        cfg: &Rwkv7Config,
    ) -> Result<Rwkv7LayerFp32, String> {
        let d = cfg.d_model;
        let d_ffn = cfg.d_ffn;
        let p = format!("blocks.{layer_idx}");

        let ln0 = if self.contains(&format!("{p}.ln0.weight")) {
            Some(self.load_layer_norm(&format!("{p}.ln0"), d)?)
        } else {
            None
        };
        let ln1 = self.load_layer_norm(&format!("{p}.ln1"), d)?;
        let ln2 = self.load_layer_norm(&format!("{p}.ln2"), d)?;
        let ln_x = self.load_layer_norm(&format!("{p}.att.ln_x"), d)?;

        let x_r = self.load_vec_checked(&format!("{p}.att.x_r"), d)?;
        let x_w = self.load_vec_checked(&format!("{p}.att.x_w"), d)?;
        let x_k = self.load_vec_checked(&format!("{p}.att.x_k"), d)?;
        let x_v = self.load_vec_checked(&format!("{p}.att.x_v"), d)?;
        let x_a = self.load_vec_checked(&format!("{p}.att.x_a"), d)?;
        let x_g = self.load_vec_checked(&format!("{p}.att.x_g"), d)?;

        let w_lora = self.load_lora(
            Some(&format!("{p}.att.w0")),
            &format!("{p}.att.w1"),
            &format!("{p}.att.w2"),
            d,
        )?;
        let a_lora = self.load_lora(
            Some(&format!("{p}.att.a0")),
            &format!("{p}.att.a1"),
            &format!("{p}.att.a2"),
            d,
        )?;
        let v_lora = if self.contains(&format!("{p}.att.v1")) {
            let v0_key = format!("{p}.att.v0");
            let base_opt = if self.contains(&v0_key) {
                Some(v0_key.as_str())
            } else {
                None
            };
            Some(self.load_lora(
                base_opt,
                &format!("{p}.att.v1"),
                &format!("{p}.att.v2"),
                d,
            )?)
        } else {
            None
        };
        let g_lora = self.load_lora(None, &format!("{p}.att.g1"), &format!("{p}.att.g2"), d)?;

        let k_k = self.load_vec_checked(&format!("{p}.att.k_k"), d)?;
        let k_a = self.load_vec_checked(&format!("{p}.att.k_a"), d)?;
        let r_k = self.load_vec_checked(&format!("{p}.att.r_k"), d)?;

        let att_r = self.load_mat_checked(&format!("{p}.att.receptance.weight"), d, d)?;
        let att_k = self.load_mat_checked(&format!("{p}.att.key.weight"), d, d)?;
        let att_v = self.load_mat_checked(&format!("{p}.att.value.weight"), d, d)?;
        let att_o = self.load_mat_checked(&format!("{p}.att.output.weight"), d, d)?;

        let ffn_x_k = self.load_vec_checked(&format!("{p}.ffn.x_k"), d)?;
        let ffn_key = self.load_mat_checked(&format!("{p}.ffn.key.weight"), d_ffn, d)?;
        let ffn_value = self.load_mat_checked(&format!("{p}.ffn.value.weight"), d, d_ffn)?;

        Ok(Rwkv7LayerFp32 {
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
        })
    }
}

/// Infers `(n_heads, head_size)` from `blocks.0.att.r_k` shape and `d_model`.
fn infer_heads_from_r_k(shape: &[usize], d_model: usize) -> Result<(usize, usize), String> {
    let squeezed: Vec<usize> = shape.iter().copied().filter(|&d| d > 1).collect();
    if squeezed.len() == 2 && squeezed[0] * squeezed[1] == d_model {
        return Ok((squeezed[0], squeezed[1]));
    }
    if shape.len() == 2 && shape[0] * shape[1] == d_model {
        return Ok((shape[0], shape[1]));
    }
    let total: usize = shape.iter().copied().product();
    if total == d_model {
        let head_size = if d_model.is_multiple_of(64) {
            64
        } else if d_model.is_multiple_of(32) {
            32
        } else {
            d_model
        };
        return Ok((d_model / head_size, head_size));
    }
    Err(format!(
        "cannot infer (n_heads, head_size) from 'blocks.0.att.r_k' shape {:?} and d_model={d_model}",
        shape
    ))
}

/// Atomically writes a slice of FP32 tensors to a `.safetensors` file (`.tmp` -> `sync_all` -> `rename`).
pub fn write_safetensors_f32(
    path: &Path,
    tensors: &[(&str, &[usize], &[f32])],
) -> Result<(), String> {
    if let Some(parent) = path.parent()
        && !parent.as_os_str().is_empty()
    {
        fs::create_dir_all(parent)
            .map_err(|e| format!("failed to create directory '{}': {e}", parent.display()))?;
    }

    let mut header_map = Map::new();
    let mut offset: u64 = 0;
    for &(name, shape, data) in tensors {
        let numel: usize = shape.iter().copied().product();
        if numel != data.len() {
            return Err(format!(
                "write_safetensors_f32: tensor '{name}' shape {:?} ({numel}) != data.len() ({})",
                shape,
                data.len()
            ));
        }
        let byte_len = (numel as u64) * 4;
        let end = offset + byte_len;
        header_map.insert(
            name.to_string(),
            json!({
                "dtype": "F32",
                "shape": shape,
                "data_offsets": [offset, end],
            }),
        );
        offset = end;
    }

    let header_bytes = serde_json::to_vec(&Value::Object(header_map))
        .map_err(|e| format!("failed to serialize safetensors header: {e}"))?;
    let header_len = header_bytes.len() as u64;

    let tmp_path = temp_sibling_path(path, "tmp");
    {
        let file = File::create(&tmp_path)
            .map_err(|e| format!("failed to create '{}': {e}", tmp_path.display()))?;
        let mut writer = BufWriter::new(file);
        writer
            .write_all(&header_len.to_le_bytes())
            .map_err(|e| format!("failed to write header_len: {e}"))?;
        writer
            .write_all(&header_bytes)
            .map_err(|e| format!("failed to write header JSON: {e}"))?;
        for &(_, _, data) in tensors {
            write_f32_slice_le(&mut writer, data)?;
        }
        writer
            .flush()
            .map_err(|e| format!("failed to flush '{}': {e}", tmp_path.display()))?;
        writer
            .get_ref()
            .sync_all()
            .map_err(|e| format!("failed to sync '{}': {e}", tmp_path.display()))?;
    }

    atomic_replace(&tmp_path, path)
}

/// Streaming FP32 `.safetensors` writer for `--export-latent-ckpt` (`O(1)` memory footprint).
struct StreamingSafetensorsWriter {
    final_path: PathBuf,
    payload_tmp_path: PathBuf,
    payload_writer: BufWriter<File>,
    offset: u64,
    header_entries: BTreeMap<String, (Vec<usize>, u64, u64)>,
}

impl StreamingSafetensorsWriter {
    fn create(final_path: &Path) -> Result<Self, String> {
        if let Some(parent) = final_path.parent()
            && !parent.as_os_str().is_empty()
        {
            fs::create_dir_all(parent)
                .map_err(|e| format!("failed to create directory '{}': {e}", parent.display()))?;
        }
        let payload_tmp_path = temp_sibling_path(final_path, "payload.tmp");
        let file = File::create(&payload_tmp_path)
            .map_err(|e| format!("failed to create '{}': {e}", payload_tmp_path.display()))?;
        Ok(Self {
            final_path: final_path.to_path_buf(),
            payload_tmp_path,
            payload_writer: BufWriter::new(file),
            offset: 0,
            header_entries: BTreeMap::new(),
        })
    }

    fn write_f32_tensor(
        &mut self,
        name: &str,
        shape: &[usize],
        data: &[f32],
    ) -> Result<(), String> {
        let numel: usize = shape.iter().copied().product();
        if numel != data.len() {
            return Err(format!(
                "streaming safetensors: tensor '{name}' shape {:?} ({numel}) != data.len() ({})",
                shape,
                data.len()
            ));
        }
        let start = self.offset;
        let end = start + (numel as u64) * 4;
        write_f32_slice_le(&mut self.payload_writer, data)?;
        self.header_entries
            .insert(name.to_string(), (shape.to_vec(), start, end));
        self.offset = end;
        Ok(())
    }

    fn write_layer_fp32(
        &mut self,
        layer_idx: usize,
        cfg: &Rwkv7Config,
        layer: &Rwkv7LayerFp32,
    ) -> Result<(), String> {
        let d = cfg.d_model;
        let d_ffn = cfg.d_ffn;
        let p = format!("blocks.{layer_idx}");

        if let Some(ln0) = &layer.ln0 {
            self.write_f32_tensor(&format!("{p}.ln0.weight"), &[d], &ln0.weight)?;
            self.write_f32_tensor(&format!("{p}.ln0.bias"), &[d], &ln0.bias)?;
        }
        self.write_f32_tensor(&format!("{p}.ln1.weight"), &[d], &layer.ln1.weight)?;
        self.write_f32_tensor(&format!("{p}.ln1.bias"), &[d], &layer.ln1.bias)?;
        self.write_f32_tensor(&format!("{p}.ln2.weight"), &[d], &layer.ln2.weight)?;
        self.write_f32_tensor(&format!("{p}.ln2.bias"), &[d], &layer.ln2.bias)?;
        self.write_f32_tensor(&format!("{p}.att.ln_x.weight"), &[d], &layer.ln_x.weight)?;
        self.write_f32_tensor(&format!("{p}.att.ln_x.bias"), &[d], &layer.ln_x.bias)?;

        self.write_f32_tensor(&format!("{p}.att.x_r"), &[1, 1, d], &layer.x_r)?;
        self.write_f32_tensor(&format!("{p}.att.x_w"), &[1, 1, d], &layer.x_w)?;
        self.write_f32_tensor(&format!("{p}.att.x_k"), &[1, 1, d], &layer.x_k)?;
        self.write_f32_tensor(&format!("{p}.att.x_v"), &[1, 1, d], &layer.x_v)?;
        self.write_f32_tensor(&format!("{p}.att.x_a"), &[1, 1, d], &layer.x_a)?;
        self.write_f32_tensor(&format!("{p}.att.x_g"), &[1, 1, d], &layer.x_g)?;

        if let Some(base) = &layer.w_lora.base {
            self.write_f32_tensor(&format!("{p}.att.w0"), &[1, 1, d], base)?;
        }
        self.write_f32_tensor(
            &format!("{p}.att.w1"),
            &[d, layer.w_lora.rank],
            &layer.w_lora.w1,
        )?;
        self.write_f32_tensor(
            &format!("{p}.att.w2"),
            &[layer.w_lora.rank, d],
            &layer.w_lora.w2,
        )?;

        if let Some(base) = &layer.a_lora.base {
            self.write_f32_tensor(&format!("{p}.att.a0"), &[1, 1, d], base)?;
        }
        self.write_f32_tensor(
            &format!("{p}.att.a1"),
            &[d, layer.a_lora.rank],
            &layer.a_lora.w1,
        )?;
        self.write_f32_tensor(
            &format!("{p}.att.a2"),
            &[layer.a_lora.rank, d],
            &layer.a_lora.w2,
        )?;

        if let Some(v_lora) = &layer.v_lora {
            if let Some(base) = &v_lora.base {
                self.write_f32_tensor(&format!("{p}.att.v0"), &[1, 1, d], base)?;
            }
            self.write_f32_tensor(&format!("{p}.att.v1"), &[d, v_lora.rank], &v_lora.w1)?;
            self.write_f32_tensor(&format!("{p}.att.v2"), &[v_lora.rank, d], &v_lora.w2)?;
        }

        self.write_f32_tensor(
            &format!("{p}.att.g1"),
            &[d, layer.g_lora.rank],
            &layer.g_lora.w1,
        )?;
        self.write_f32_tensor(
            &format!("{p}.att.g2"),
            &[layer.g_lora.rank, d],
            &layer.g_lora.w2,
        )?;

        self.write_f32_tensor(&format!("{p}.att.k_k"), &[1, 1, d], &layer.k_k)?;
        self.write_f32_tensor(&format!("{p}.att.k_a"), &[1, 1, d], &layer.k_a)?;
        self.write_f32_tensor(
            &format!("{p}.att.r_k"),
            &[cfg.n_heads, cfg.head_size],
            &layer.r_k,
        )?;

        self.write_f32_tensor(&format!("{p}.att.receptance.weight"), &[d, d], &layer.att_r)?;
        self.write_f32_tensor(&format!("{p}.att.key.weight"), &[d, d], &layer.att_k)?;
        self.write_f32_tensor(&format!("{p}.att.value.weight"), &[d, d], &layer.att_v)?;
        self.write_f32_tensor(&format!("{p}.att.output.weight"), &[d, d], &layer.att_o)?;

        self.write_f32_tensor(&format!("{p}.ffn.x_k"), &[1, 1, d], &layer.ffn_x_k)?;
        self.write_f32_tensor(&format!("{p}.ffn.key.weight"), &[d_ffn, d], &layer.ffn_key)?;
        self.write_f32_tensor(
            &format!("{p}.ffn.value.weight"),
            &[d, d_ffn],
            &layer.ffn_value,
        )?;
        Ok(())
    }

    fn finish(mut self) -> Result<(), String> {
        self.payload_writer
            .flush()
            .map_err(|e| format!("failed to flush latent payload: {e}"))?;
        drop(self.payload_writer);

        let mut header_map = Map::new();
        for (name, (shape, start, end)) in &self.header_entries {
            header_map.insert(
                name.clone(),
                json!({
                    "dtype": "F32",
                    "shape": shape,
                    "data_offsets": [start, end],
                }),
            );
        }
        let header_bytes = serde_json::to_vec(&Value::Object(header_map))
            .map_err(|e| format!("failed to serialize latent safetensors header: {e}"))?;
        let header_len = header_bytes.len() as u64;

        let out_tmp = temp_sibling_path(&self.final_path, "tmp");
        {
            let out_file = File::create(&out_tmp)
                .map_err(|e| format!("failed to create '{}': {e}", out_tmp.display()))?;
            let mut out_w = BufWriter::new(out_file);
            out_w
                .write_all(&header_len.to_le_bytes())
                .map_err(|e| format!("failed to write header_len: {e}"))?;
            out_w
                .write_all(&header_bytes)
                .map_err(|e| format!("failed to write header JSON: {e}"))?;

            let mut payload_r = BufReader::new(
                File::open(&self.payload_tmp_path)
                    .map_err(|e| format!("failed to reopen payload tmp: {e}"))?,
            );
            std::io::copy(&mut payload_r, &mut out_w)
                .map_err(|e| format!("failed to copy latent payload: {e}"))?;
            out_w
                .flush()
                .map_err(|e| format!("failed to flush '{}': {e}", out_tmp.display()))?;
            out_w
                .get_ref()
                .sync_all()
                .map_err(|e| format!("failed to sync '{}': {e}", out_tmp.display()))?;
        }
        let _ = fs::remove_file(&self.payload_tmp_path);
        atomic_replace(&out_tmp, &self.final_path)
    }
}

/// Generates a deterministic synthetic mini RWKV-7 `.safetensors` file (`L=2, D=64, D_ffn=128,
/// n_heads=2, d_h=32, V=256`) using [`build_synthetic_mini_rwkv7_fp32`] for unit and CLI E2E tests.
pub fn write_synthetic_mini_rwkv7_safetensors(
    path: &Path,
    seed: u64,
) -> Result<Rwkv7Config, String> {
    let (cfg, emb, ln_out, head, layers) = build_synthetic_mini_rwkv7_fp32(seed);
    let mut writer = StreamingSafetensorsWriter::create(path)?;
    writer.write_f32_tensor("emb.weight", &[cfg.vocab_size, cfg.d_model], &emb)?;
    for (l, layer) in layers.iter().enumerate() {
        writer.write_layer_fp32(l, &cfg, layer)?;
    }
    writer.write_f32_tensor("ln_out.weight", &[cfg.d_model], &ln_out.weight)?;
    writer.write_f32_tensor("ln_out.bias", &[cfg.d_model], &ln_out.bias)?;
    writer.write_f32_tensor("head.weight", &[cfg.vocab_size, cfg.d_model], &head)?;
    writer.finish()?;
    Ok(cfg)
}

fn write_f32_slice_le<W: Write>(writer: &mut W, data: &[f32]) -> Result<(), String> {
    let mut buf = [0u8; 4096];
    let mut pos = 0usize;
    for &v in data {
        let b = v.to_le_bytes();
        buf[pos..pos + 4].copy_from_slice(&b);
        pos += 4;
        if pos == buf.len() {
            writer
                .write_all(&buf)
                .map_err(|e| format!("failed to write f32 tensor bytes: {e}"))?;
            pos = 0;
        }
    }
    if pos > 0 {
        writer
            .write_all(&buf[..pos])
            .map_err(|e| format!("failed to write trailing f32 tensor bytes: {e}"))?;
    }
    Ok(())
}

fn temp_sibling_path(path: &Path, suffix: &str) -> PathBuf {
    let mut os = path.as_os_str().to_os_string();
    os.push(format!(".{suffix}"));
    PathBuf::from(os)
}

fn atomic_replace(tmp_path: &Path, dst_path: &Path) -> Result<(), String> {
    #[cfg(windows)]
    if dst_path.exists() {
        let _ = fs::remove_file(dst_path);
    }
    fs::rename(tmp_path, dst_path).map_err(|e| {
        format!(
            "failed to rename '{}' -> '{}': {e}",
            tmp_path.display(),
            dst_path.display()
        )
    })
}

// ============================================================================
// PTQ Math Primitives: SmoothQuant, Hadamard, Alt-Min Ternary, Spike Grid Search
// ============================================================================

/// Computes cosine similarity between two equal-length `f32` vectors using `f64` accumulation.
pub fn cosine_similarity(a: &[f32], b: &[f32]) -> f32 {
    assert_eq!(a.len(), b.len(), "cosine_similarity length mismatch");
    let mut dot = 0.0_f64;
    let mut na = 0.0_f64;
    let mut nb = 0.0_f64;
    for (&x, &y) in a.iter().zip(b.iter()) {
        let xf = x as f64;
        let yf = y as f64;
        dot += xf * yf;
        na += xf * xf;
        nb += yf * yf;
    }
    if na <= 1e-24 && nb <= 1e-24 {
        return 1.0;
    }
    if na <= 1e-24 || nb <= 1e-24 {
        return 0.0;
    }
    (dot / (na.sqrt() * nb.sqrt())).clamp(-1.0, 1.0) as f32
}

/// Computes SmoothQuant channel scales `s[j] = (max(|X[:,j]|)^alpha) / (max(|W[:,j]|)^(1-alpha))`.
///
/// `weights` may contain multiple row-major `[rows_k, cols]` matrices sharing the same input
/// channel dimension `cols` (e.g., `W_r`, `W_k`, `W_v` after `ln1`).
pub fn compute_smoothquant_scales(
    x_tokens: &[f32],
    cols: usize,
    weights: &[(&[f32], usize)],
    alpha: f32,
) -> Vec<f32> {
    if alpha <= 0.0 || cols == 0 {
        return vec![1.0_f32; cols];
    }
    let alpha = alpha.clamp(0.0, 1.0);
    let mut m_x = vec![0.0_f32; cols];
    for tok in x_tokens.chunks_exact(cols) {
        for (dst, &v) in m_x.iter_mut().zip(tok.iter()) {
            let a = v.abs();
            if a > *dst {
                *dst = a;
            }
        }
    }

    let mut m_w = vec![0.0_f32; cols];
    for &(w, rows) in weights {
        debug_assert_eq!(w.len(), rows * cols);
        for row in w.chunks_exact(cols) {
            for (dst, &v) in m_w.iter_mut().zip(row.iter()) {
                let a = v.abs();
                if a > *dst {
                    *dst = a;
                }
            }
        }
    }

    let mut scales = vec![1.0_f32; cols];
    for j in 0..cols {
        let num = m_x[j].max(1e-5).powf(alpha);
        let den = m_w[j].max(1e-5).powf(1.0 - alpha);
        let s = num / den;
        scales[j] = if s.is_finite() {
            s.clamp(SMOOTH_SCALE_MIN, SMOOTH_SCALE_MAX)
        } else {
            1.0
        };
    }
    scales
}

/// Absorbs `1 / s[j]` into a preceding LayerNorm's `weight` and `bias` (zero runtime overhead).
fn absorb_inv_scales_into_ln(ln: &mut Rwkv7LayerNorm, scales: &[f32]) {
    assert_eq!(ln.weight.len(), scales.len());
    assert_eq!(ln.bias.len(), scales.len());
    for (j, &s) in scales.iter().enumerate() {
        let inv = 1.0_f32 / s;
        ln.weight[j] *= inv;
        ln.bias[j] *= inv;
    }
}

/// Multiplies each column `j` of a row-major `[rows, cols]` weight matrix by `scales[j]`.
fn scale_weight_columns_in_place(w: &mut [f32], rows: usize, cols: usize, scales: &[f32]) {
    assert_eq!(w.len(), rows * cols);
    assert_eq!(scales.len(), cols);
    for row in w.chunks_exact_mut(cols) {
        for (dst, &s) in row.iter_mut().zip(scales.iter()) {
            *dst *= s;
        }
    }
}

/// Multiplies each row `j` of a LoRA input matrix `w1: [d_model, rank]` by `scales[j]`
/// so `(x / s) @ (diag(s) @ w1) == x @ w1`.
fn scale_lora_input_rows_in_place(lora: &mut Rwkv7Lora, scales: &[f32]) {
    assert_eq!(lora.d_model, scales.len());
    let rank = lora.rank;
    for (j, &s) in scales.iter().enumerate() {
        let row = &mut lora.w1[j * rank..(j + 1) * rank];
        for v in row.iter_mut() {
            *v *= s;
        }
    }
}

/// Divides each activation vector's channel `j` by `scales[j]`.
fn div_activations_by_scales_in_place(x: &mut [f32], cols: usize, scales: &[f32]) {
    assert_eq!(scales.len(), cols);
    for tok in x.chunks_exact_mut(cols) {
        for (dst, &s) in tok.iter_mut().zip(scales.iter()) {
            *dst /= s;
        }
    }
}

/// Applies orthonormal block-wise FWHT to every row of a `[rows, cols]` weight matrix (`W -> W @ H`).
pub fn apply_hadamard_to_weight_rows(w: &mut [f32], rows: usize, cols: usize, block_size: usize) {
    if block_size == 0 {
        return;
    }
    assert_eq!(w.len(), rows * cols);
    for row in w.chunks_exact_mut(cols) {
        fwht_in_place(row, block_size);
    }
}

/// Applies orthonormal block-wise FWHT to every token activation vector (`x -> H @ x`).
pub fn apply_hadamard_to_activations(x: &mut [f32], cols: usize, block_size: usize) {
    if block_size == 0 {
        return;
    }
    for tok in x.chunks_exact_mut(cols) {
        fwht_in_place(tok, block_size);
    }
}

/// Uniformly subsamples token rows `[n_tok, cols]` down to at most `max_tokens`.
fn subsample_token_indices(n_tok: usize, max_tokens: usize) -> Vec<usize> {
    if n_tok <= max_tokens || max_tokens == 0 {
        return (0..n_tok).collect();
    }
    let mut indices = Vec::with_capacity(max_tokens);
    for k in 0..max_tokens {
        let idx = (k * n_tok) / max_tokens;
        indices.push(idx);
    }
    indices
}

fn gather_rows(src: &[f32], cols: usize, indices: &[usize]) -> Vec<f32> {
    let mut out = Vec::with_capacity(indices.len() * cols);
    for &idx in indices {
        out.extend_from_slice(&src[idx * cols..(idx + 1) * cols]);
    }
    out
}

/// Dense `Y = X @ W^T` where `X: [n_tok, cols]`, `W: [rows, cols]` -> `Y: [n_tok, rows]`.
fn matmul_nt_parallel(
    x: &[f32],
    w: &[f32],
    n_tok: usize,
    rows: usize,
    cols: usize,
    threads: usize,
) -> Vec<f32> {
    let mut y = vec![0.0_f32; n_tok * rows];
    if n_tok == 0 || rows == 0 || cols == 0 {
        return y;
    }
    let n_threads = threads.max(1).min(n_tok);
    if n_threads <= 1 || n_tok * rows < 16_384 {
        for t in 0..n_tok {
            let xt = &x[t * cols..(t + 1) * cols];
            let yt = &mut y[t * rows..(t + 1) * rows];
            for (r, dst) in yt.iter_mut().enumerate() {
                let wr = &w[r * cols..(r + 1) * cols];
                *dst = dot_f32_simd(xt, wr);
            }
        }
        return y;
    }

    let chunk_toks = n_tok.div_ceil(n_threads);
    std::thread::scope(|s| {
        for (chunk_idx, y_chunk) in y.chunks_mut(chunk_toks * rows).enumerate() {
            let t_start = chunk_idx * chunk_toks;
            let t_count = y_chunk.len() / rows;
            let x_chunk = &x[t_start * cols..(t_start + t_count) * cols];
            s.spawn(move || {
                for local_t in 0..t_count {
                    let xt = &x_chunk[local_t * cols..(local_t + 1) * cols];
                    let yt = &mut y_chunk[local_t * rows..(local_t + 1) * rows];
                    for (r, dst) in yt.iter_mut().enumerate() {
                        let wr = &w[r * cols..(r + 1) * cols];
                        *dst = dot_f32_simd(xt, wr);
                    }
                }
            });
        }
    });
    y
}

/// Output-based ternary quantization via alternating minimization.
///
/// Given weight `W: [rows, cols]`, calibration inputs `X: [n_tok, cols]`, and reference outputs
/// `Y_fp: [n_tok, rows]` (if `None`, computed as `X_sub @ W^T`), alternates:
/// 1. `W_q = clamp(round(W / gamma), -1, 1) as i8`
/// 2. `Y_q = X @ W_q^T`
/// 3. `gamma = (dot(Y_fp, Y_q) / (dot(Y_q, Y_q) + 1e-8)).max(1e-6)`
///
/// Returns `(w_q_i8, gamma, w_zero)`.
pub fn quantize_ternary_alt_min(
    w: &[f32],
    rows: usize,
    cols: usize,
    x: &[f32],
    y_fp_opt: Option<&[f32]>,
    alt_min_iters: usize,
    threads: usize,
) -> (Vec<i8>, f32, f32) {
    assert_eq!(w.len(), rows * cols, "weight shape mismatch");
    let n_tok_all = x.len().checked_div(cols).unwrap_or(0);
    assert_eq!(x.len(), n_tok_all * cols, "activation shape mismatch");

    let abs_mean =
        (w.iter().map(|v| v.abs() as f64).sum::<f64>() / (w.len().max(1) as f64)) as f32;
    let mut gamma = abs_mean.max(1e-6);
    let mut w_q = vec![0i8; w.len()];

    if n_tok_all == 0 || alt_min_iters == 0 {
        for (dst, &val) in w_q.iter_mut().zip(w.iter()) {
            *dst = (val / gamma).round().clamp(-1.0, 1.0) as i8;
        }
        let zeros = w_q.iter().filter(|&&q| q == 0).count();
        let w_zero = zeros as f32 / (w_q.len().max(1) as f32);
        return (w_q, gamma, w_zero);
    }

    let indices = subsample_token_indices(n_tok_all, MAX_ALT_MIN_TOKENS);
    let n_tok = indices.len();
    let x_sub = if n_tok == n_tok_all {
        x.to_vec()
    } else {
        gather_rows(x, cols, &indices)
    };
    let y_fp_sub = match y_fp_opt {
        Some(y_fp) => {
            assert_eq!(y_fp.len(), n_tok_all * rows, "y_fp shape mismatch");
            if n_tok == n_tok_all {
                y_fp.to_vec()
            } else {
                gather_rows(y_fp, rows, &indices)
            }
        }
        None => matmul_nt_parallel(&x_sub, w, n_tok, rows, cols, threads),
    };

    let n_threads = threads.max(1).min(rows.max(1));
    let iters = alt_min_iters.max(1);

    for _ in 0..iters {
        let inv_gamma = 1.0_f32 / gamma;
        for (dst, &val) in w_q.iter_mut().zip(w.iter()) {
            *dst = (val * inv_gamma).round().clamp(-1.0, 1.0) as i8;
        }

        // Compute dot(Y_fp, Y_q) and dot(Y_q, Y_q) row-by-row (multiplication-free ternary dot!)
        let (dot_fp_q, dot_q_q) = if n_threads <= 1 || rows * n_tok < 16_384 {
            ternary_dot_stats_range(&w_q, &x_sub, &y_fp_sub, 0..rows, rows, cols, n_tok)
        } else {
            let chunk_rows = rows.div_ceil(n_threads);
            let mut partials = vec![(0.0_f64, 0.0_f64); n_threads];
            std::thread::scope(|s| {
                for (tid, slot) in partials.iter_mut().enumerate() {
                    let r_start = tid * chunk_rows;
                    if r_start >= rows {
                        continue;
                    }
                    let r_end = (r_start + chunk_rows).min(rows);
                    let w_q_ref = &w_q;
                    let x_ref = &x_sub;
                    let y_ref = &y_fp_sub;
                    s.spawn(move || {
                        *slot = ternary_dot_stats_range(
                            w_q_ref,
                            x_ref,
                            y_ref,
                            r_start..r_end,
                            rows,
                            cols,
                            n_tok,
                        );
                    });
                }
            });
            partials
                .into_iter()
                .fold((0.0_f64, 0.0_f64), |(a0, b0), (a1, b1)| (a0 + a1, b0 + b1))
        };

        if dot_q_q > 1e-12 {
            let next_gamma = (dot_fp_q / (dot_q_q + 1e-8)) as f32;
            if next_gamma.is_finite() && next_gamma > 1e-6 {
                gamma = next_gamma;
            }
        }
    }

    let zeros = w_q.iter().filter(|&&q| q == 0).count();
    let w_zero = zeros as f32 / (w_q.len().max(1) as f32);
    (w_q, gamma, w_zero)
}

/// Output-based **per-row** ternary quantization via alternating minimization.
///
/// Optimizes an independent scale `row_gammas[r]` for every output row `r`, dramatically
/// improving PTQ cosine similarity on pretrained dense models with heavy-tailed row norms
/// while keeping the inner ternary GEMV 100% multiplication-free.
pub fn quantize_ternary_alt_min_per_row(
    w: &[f32],
    rows: usize,
    cols: usize,
    x: &[f32],
    y_fp_opt: Option<&[f32]>,
    alt_min_iters: usize,
    threads: usize,
) -> (Vec<i8>, Vec<f32>, f32) {
    assert_eq!(w.len(), rows * cols, "weight shape mismatch");
    let n_tok_all = x.len().checked_div(cols).unwrap_or(0);
    assert_eq!(x.len(), n_tok_all * cols, "activation shape mismatch");

    let mut row_gammas = vec![1e-6_f32; rows];
    let mut w_q = vec![0i8; w.len()];

    for r in 0..rows {
        let wr = &w[r * cols..(r + 1) * cols];
        let abs_mean =
            (wr.iter().map(|v| v.abs() as f64).sum::<f64>() / (cols.max(1) as f64)) as f32;
        row_gammas[r] = abs_mean.max(1e-6);
    }

    if n_tok_all == 0 || alt_min_iters == 0 {
        for r in 0..rows {
            let inv_g = 1.0_f32 / row_gammas[r];
            let wr = &w[r * cols..(r + 1) * cols];
            let dst = &mut w_q[r * cols..(r + 1) * cols];
            for (q, &v) in dst.iter_mut().zip(wr.iter()) {
                *q = (v * inv_g).round().clamp(-1.0, 1.0) as i8;
            }
        }
        let zeros = w_q.iter().filter(|&&q| q == 0).count();
        let w_zero = zeros as f32 / (w_q.len().max(1) as f32);
        return (w_q, row_gammas, w_zero);
    }

    let indices = subsample_token_indices(n_tok_all, MAX_ALT_MIN_TOKENS);
    let n_tok = indices.len();
    let x_sub = if n_tok == n_tok_all {
        x.to_vec()
    } else {
        gather_rows(x, cols, &indices)
    };
    let y_fp_sub = match y_fp_opt {
        Some(y_fp) => {
            assert_eq!(y_fp.len(), n_tok_all * rows, "y_fp shape mismatch");
            if n_tok == n_tok_all {
                y_fp.to_vec()
            } else {
                gather_rows(y_fp, rows, &indices)
            }
        }
        None => matmul_nt_parallel(&x_sub, w, n_tok, rows, cols, threads),
    };

    let iters = alt_min_iters.max(1);
    let n_threads = threads.max(1).min(rows.max(1));

    let process_row_slice = |r_start: usize,
                             wq_chunk: &mut [i8],
                             rg_chunk: &mut [f32],
                             w_all: &[f32],
                             x_ref: &[f32],
                             y_ref: &[f32]| {
        let mut pos_idx = Vec::with_capacity(cols / 2);
        let mut neg_idx = Vec::with_capacity(cols / 2);
        for (local_r, gamma_slot) in rg_chunk.iter_mut().enumerate() {
            let r = r_start + local_r;
            let wr = &w_all[r * cols..(r + 1) * cols];
            let wqr = &mut wq_chunk[local_r * cols..(local_r + 1) * cols];
            let mut g = *gamma_slot;

            for _ in 0..iters {
                let inv_g = 1.0_f32 / g;
                pos_idx.clear();
                neg_idx.clear();
                for (c, (dst, &val)) in wqr.iter_mut().zip(wr.iter()).enumerate() {
                    let q = (val * inv_g).round().clamp(-1.0, 1.0) as i8;
                    *dst = q;
                    if q > 0 {
                        pos_idx.push(c);
                    } else if q < 0 {
                        neg_idx.push(c);
                    }
                }
                if pos_idx.is_empty() && neg_idx.is_empty() {
                    break;
                }
                let mut dot_fp_q = 0.0_f64;
                let mut dot_q_q = 0.0_f64;
                for t in 0..n_tok {
                    let xt = &x_ref[t * cols..(t + 1) * cols];
                    let mut yq = 0.0_f32;
                    for &c in &pos_idx {
                        yq += xt[c];
                    }
                    for &c in &neg_idx {
                        yq -= xt[c];
                    }
                    let yq64 = yq as f64;
                    let yf64 = y_ref[t * rows + r] as f64;
                    dot_fp_q += yf64 * yq64;
                    dot_q_q += yq64 * yq64;
                }
                if dot_q_q > 1e-12 {
                    let next_g = (dot_fp_q / (dot_q_q + 1e-8)) as f32;
                    if next_g.is_finite() && next_g > 1e-6 {
                        g = next_g;
                    }
                }
            }
            *gamma_slot = g;
        }
    };

    if n_threads <= 1 || rows * n_tok < 16_384 {
        process_row_slice(0, &mut w_q, &mut row_gammas, w, &x_sub, &y_fp_sub);
    } else {
        let chunk_rows = rows.div_ceil(n_threads);
        let x_ref = &x_sub;
        let y_ref = &y_fp_sub;
        std::thread::scope(|s| {
            for (ci, (wq_chunk, rg_chunk)) in w_q
                .chunks_mut(chunk_rows * cols)
                .zip(row_gammas.chunks_mut(chunk_rows))
                .enumerate()
            {
                let r_start = ci * chunk_rows;
                s.spawn(move || {
                    process_row_slice(r_start, wq_chunk, rg_chunk, w, x_ref, y_ref);
                });
            }
        });
    }

    let zeros = w_q.iter().filter(|&&q| q == 0).count();
    let w_zero = zeros as f32 / (w_q.len().max(1) as f32);
    (w_q, row_gammas, w_zero)
}

fn ternary_dot_stats_range(
    w_q: &[i8],
    x: &[f32],
    y_fp: &[f32],
    row_range: std::ops::Range<usize>,
    rows: usize,
    cols: usize,
    n_tok: usize,
) -> (f64, f64) {
    let mut dot_fp_q = 0.0_f64;
    let mut dot_q_q = 0.0_f64;
    let mut pos_idx = Vec::with_capacity(cols / 2);
    let mut neg_idx = Vec::with_capacity(cols / 2);

    for r in row_range {
        let wr = &w_q[r * cols..(r + 1) * cols];
        pos_idx.clear();
        neg_idx.clear();
        for (c, &q) in wr.iter().enumerate() {
            if q > 0 {
                pos_idx.push(c);
            } else if q < 0 {
                neg_idx.push(c);
            }
        }
        if pos_idx.is_empty() && neg_idx.is_empty() {
            continue;
        }
        for t in 0..n_tok {
            let xt = &x[t * cols..(t + 1) * cols];
            let mut yq = 0.0_f32;
            for &c in &pos_idx {
                yq += xt[c];
            }
            for &c in &neg_idx {
                yq -= xt[c];
            }
            let yq64 = yq as f64;
            let yf64 = y_fp[t * rows + r] as f64;
            dot_fp_q += yf64 * yq64;
            dot_q_q += yq64 * yq64;
        }
    }
    (dot_fp_q, dot_q_q)
}

/// Result of FFN spike threshold `v_th` grid search and optimal output rescale `out_scale`.
#[derive(Clone, Copy, Debug)]
pub struct FfnSpikeCalibResult {
    /// Selected spike firing threshold `v_th` (`0.0` for `Relu2`).
    pub v_th: f32,
    /// Closed-form optimal output rescale `c*` minimizing `||Y_fp - c * S @ W_{v,q}^T||_2^2`.
    pub out_scale: f32,
    /// Empirical FFN spike firing rate across calibration tokens.
    pub fire_rate: f32,
    /// Mean squared error achieved on the calibration subset.
    pub mse: f64,
}

/// Runs the 20-point percentile grid search across `[50%, 98%]` of non-zero `|h|` values
/// (or solves `c*` directly for `Relu2`) to find `(v_th*, c*)` minimizing
/// `||Y_fp - c * (S(h, v_th) @ W_{v,q}^T)||_2^2`.
pub fn calibrate_ffn_spike_threshold(
    h_act: &[f32],
    y_fp: &[f32],
    d_ffn: usize,
    d_model: usize,
    ffn_value_packed: &Ternary2BitColMatrix,
    spike_mode: Rwkv7SpikeMode,
) -> FfnSpikeCalibResult {
    calibrate_ffn_spike_threshold_parallel(
        h_act,
        y_fp,
        d_ffn,
        d_model,
        ffn_value_packed,
        spike_mode,
        1,
    )
}

/// Multi-threaded variant of [`calibrate_ffn_spike_threshold`] that evaluates the 20 percentile
/// threshold candidates in parallel across `threads` worker threads.
pub fn calibrate_ffn_spike_threshold_parallel(
    h_act: &[f32],
    y_fp: &[f32],
    d_ffn: usize,
    d_model: usize,
    ffn_value_packed: &Ternary2BitColMatrix,
    spike_mode: Rwkv7SpikeMode,
    threads: usize,
) -> FfnSpikeCalibResult {
    let n_tok_all = h_act.len().checked_div(d_ffn).unwrap_or(0);
    assert_eq!(h_act.len(), n_tok_all * d_ffn);
    assert_eq!(y_fp.len(), n_tok_all * d_model);

    if n_tok_all == 0 {
        return FfnSpikeCalibResult {
            v_th: if matches!(spike_mode, Rwkv7SpikeMode::Relu2) {
                0.0
            } else {
                1.0
            },
            out_scale: 1.0,
            fire_rate: 0.0,
            mse: 0.0,
        };
    }

    let indices = subsample_token_indices(n_tok_all, MAX_ALT_MIN_TOKENS);
    let n_tok = indices.len();
    let h_sub = if n_tok == n_tok_all {
        h_act.to_vec()
    } else {
        gather_rows(h_act, d_ffn, &indices)
    };
    let y_fp_sub = if n_tok == n_tok_all {
        y_fp.to_vec()
    } else {
        gather_rows(y_fp, d_model, &indices)
    };

    let norm2_fp: f64 = y_fp_sub.iter().map(|&v| (v as f64) * (v as f64)).sum();

    let eval_candidate_stateless = |v_th: f32| -> Option<FfnSpikeCalibResult> {
        let mut spikes_buf = vec![0.0_f32; d_ffn];
        let mut ys_buf = vec![0.0_f32; d_model];
        let mut dot_fp_s = 0.0_f64;
        let mut dot_s_s = 0.0_f64;
        let mut total_nz = 0usize;
        for t in 0..n_tok {
            let ht = &h_sub[t * d_ffn..(t + 1) * d_ffn];
            total_nz += rwkv7_apply_spike_activation(ht, spike_mode, v_th, &mut spikes_buf);
            ffn_value_packed.matvec_spikes_event_driven(&spikes_buf, &mut ys_buf);
            let yf = &y_fp_sub[t * d_model..(t + 1) * d_model];
            for (&a, &b) in yf.iter().zip(ys_buf.iter()) {
                let af = a as f64;
                let bf = b as f64;
                dot_fp_s += af * bf;
                dot_s_s += bf * bf;
            }
        }
        let fire_rate = total_nz as f32 / ((n_tok * d_ffn).max(1) as f32);
        if dot_s_s <= 1e-12 {
            return None;
        }
        let c = (dot_fp_s / (dot_s_s + 1e-8)).max(1e-6);
        let mse = (norm2_fp - 2.0 * c * dot_fp_s + c * c * dot_s_s).max(0.0)
            / ((n_tok * d_model).max(1) as f64);
        Some(FfnSpikeCalibResult {
            v_th,
            out_scale: c as f32,
            fire_rate,
            mse,
        })
    };

    if matches!(spike_mode, Rwkv7SpikeMode::Relu2) {
        return eval_candidate_stateless(0.0).unwrap_or(FfnSpikeCalibResult {
            v_th: 0.0,
            out_scale: 1.0,
            fire_rate: 0.0,
            mse: norm2_fp / ((n_tok * d_model).max(1) as f64),
        });
    }

    // Collect non-zero |h| values for 20-point percentile grid across [50%, 98%].
    let mut nz_abs: Vec<f32> = h_sub
        .iter()
        .map(|v| v.abs())
        .filter(|&a| a > 1e-8 && a.is_finite())
        .collect();
    if nz_abs.is_empty() {
        return FfnSpikeCalibResult {
            v_th: 1.0,
            out_scale: 1.0,
            fire_rate: 0.0,
            mse: norm2_fp / ((n_tok * d_model).max(1) as f64),
        };
    }
    nz_abs.sort_by(f32::total_cmp);

    let n_nz = nz_abs.len();
    // 24-point percentile grid spanning [5%, 95%] of non-zero |h| values so naturally
    // sparse early ReLU^2 layers (~97% zeros) are not over-pruned to <0.1% firing rate.
    let candidates: Vec<f32> = (0..24)
        .map(|k| {
            let p = 0.05_f64 + (0.95_f64 - 0.05_f64) * (k as f64 / 23.0_f64);
            let idx = ((p * ((n_nz - 1) as f64)).round() as usize).min(n_nz - 1);
            nz_abs[idx].max(1e-6)
        })
        .collect();

    let n_threads = threads.max(1).min(candidates.len());
    let results: Vec<Option<FfnSpikeCalibResult>> = if n_threads <= 1 {
        candidates.iter().map(|&v| eval_candidate_stateless(v)).collect()
    } else {
        let mut out = vec![None; candidates.len()];
        let chunk = candidates.len().div_ceil(n_threads);
        std::thread::scope(|s| {
            for (ci, out_chunk) in out.chunks_mut(chunk).enumerate() {
                let start = ci * chunk;
                let cand_slice = &candidates[start..start + out_chunk.len()];
                let eval_ref = &eval_candidate_stateless;
                s.spawn(move || {
                    for (slot, &v_th) in out_chunk.iter_mut().zip(cand_slice.iter()) {
                        *slot = eval_ref(v_th);
                    }
                });
            }
        });
        out
    };

    let mut best: Option<FfnSpikeCalibResult> = None;
    for cand in results.into_iter().flatten() {
        let is_better = match best {
            None => true,
            Some(prev) => cand.mse < prev.mse,
        };
        if is_better {
            best = Some(cand);
        }
    }

    best.unwrap_or(FfnSpikeCalibResult {
        v_th: nz_abs[n_nz / 2].max(1e-6),
        out_scale: 1.0,
        fire_rate: 0.0,
        mse: norm2_fp / ((n_tok * d_model).max(1) as f64),
    })
}

// ============================================================================
// Public Conversion Config, Report Types & Streaming Converter
// ============================================================================

/// Configuration for [`Rwkv7Converter::convert_streaming`].
#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct Rwkv7ConvertConfig {
    /// Input `.safetensors` checkpoint path.
    pub input_path: PathBuf,
    /// Output `SNNP0003` `.snnp` path.
    pub output_path: PathBuf,
    /// Optional JSON report output path.
    pub report_path: Option<PathBuf>,
    /// Optional directory to export calibrated FP32 latent weights + `config_rwkv7_convert.json`.
    pub export_latent_ckpt: Option<PathBuf>,
    /// 2-stage quantization scope (`FfnTernary`, `FullTernary`, or `Hybrid`).
    pub quant_scope: Rwkv7QuantScope,
    /// Optional `[start, end)` layer range for `Hybrid` TimeMix ternary conversion.
    pub att_ternary_layers: Option<(usize, usize)>,
    /// Cosine similarity threshold below which a TimeMix layer falls back to symmetric INT8.
    pub fallback_cos_sim: f32,
    /// FFN spike activation mode (`Isn2`, `Bipolar`, or `Relu2`).
    pub spike_mode: Rwkv7SpikeMode,
    /// SmoothQuant channel scaling exponent (`0.0` disables SmoothQuant; default `0.5`).
    pub smooth_alpha: f32,
    /// Block-wise Hadamard rotation size (`0`, `64`, or `128`).
    pub hadamard_block_size: usize,
    /// Whether `head.weight` is packed as symmetric INT8 (`true`) or kept FP32 (`false`).
    pub lm_head_int8: bool,
    /// Alternating-minimization iterations per ternary matrix (default `5`).
    pub alt_min_iters: usize,
    /// CPU worker threads for calibration matmuls.
    pub threads: usize,
    /// Tokenizer identifier stored in the `SNNP0003` header.
    pub tokenizer_id: String,
}

impl Default for Rwkv7ConvertConfig {
    fn default() -> Self {
        Self {
            input_path: PathBuf::new(),
            output_path: PathBuf::new(),
            report_path: None,
            export_latent_ckpt: None,
            quant_scope: Rwkv7QuantScope::FfnTernary,
            att_ternary_layers: None,
            fallback_cos_sim: 0.96,
            spike_mode: Rwkv7SpikeMode::Isn2,
            smooth_alpha: 0.5,
            hadamard_block_size: 0,
            lm_head_int8: true,
            alt_min_iters: 5,
            threads: 4,
            tokenizer_id: "rwkv_world_v20230424".to_string(),
        }
    }
}

/// Per-layer conversion telemetry recorded in [`Rwkv7ConvertReport`].
#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct LayerConvertReport {
    /// Zero-based layer index.
    pub layer: usize,
    /// Final applied TimeMix quantization (`"int8"` or `"ternary_2bit"`).
    pub att_quant_applied: String,
    /// Final applied FFN quantization (`"ternary_2bit"`).
    pub ffn_quant_applied: String,
    /// `true` if TimeMix ternary fell back to symmetric INT8 due to `att_cos_sim < fallback_cos_sim`.
    pub fallback_triggered: bool,
    /// TimeMix output cosine similarity vs FP32 reference (`Y_att_fp` vs `Y_att_q`).
    pub att_cos_sim: f32,
    /// FFN output cosine similarity vs FP32 reference (`Y_ffn_fp` vs `Y_ffn_q`).
    pub ffn_cos_sim: f32,
    /// Calibrated FFN spike firing threshold `v_th`.
    pub v_th: f32,
    /// Calibrated FFN output rescale `out_scale` (`c*`).
    pub out_scale: f32,
    /// Empirical FFN spike firing rate on calibration tokens.
    pub fire_rate: f32,
    /// Average zero-weight fraction across TimeMix projections (`0.0` when INT8).
    pub w_zero_att: f32,
    /// Average zero-weight fraction across FFN ternary projections.
    pub w_zero_ffn: f32,
    /// Effective sparse synapse operations factor `fire_rate * (1 - w_zero_ffn)`.
    pub eff_ops: f32,
    /// Applied SmoothQuant exponent.
    pub smooth_alpha: f32,
    /// Applied Hadamard block size (`0`, `64`, or `128`).
    pub hadamard_block_size: usize,
}

/// Full conversion report returned by [`Rwkv7Converter::convert_streaming`] and written to `--report`.
#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct Rwkv7ConvertReport {
    pub input_path: String,
    pub output_path: String,
    pub n_layers: usize,
    pub d_model: usize,
    pub d_ffn: usize,
    pub head_size: usize,
    pub n_heads: usize,
    pub vocab_size: usize,
    pub quant_scope: Rwkv7QuantScope,
    pub spike_mode: Rwkv7SpikeMode,
    pub smooth_alpha: f32,
    pub hadamard_block_size: usize,
    pub fallback_cos_sim: f32,
    pub lm_head_int8: bool,
    pub calib_sequences: usize,
    pub calib_tokens: usize,
    pub input_bytes: u64,
    pub output_bytes: u64,
    pub compression_ratio: f32,
    pub fallback_layers: Vec<usize>,
    pub avg_att_cos_sim: f32,
    pub avg_ffn_cos_sim: f32,
    pub avg_fire_rate: f32,
    pub avg_w_zero: f32,
    pub avg_eff_ops: f32,
    pub fp_val_loss: f32,
    pub fp_ppl: f32,
    pub quant_val_loss: f32,
    pub quant_ppl: f32,
    pub delta_ppl: f32,
    pub rel_delta_ppl_pct: f32,
    pub elapsed_secs: f64,
    pub layers: Vec<LayerConvertReport>,
}

/// Streaming layer-wise RWKV-7 PTQ & calibration converter.
pub struct Rwkv7Converter;

impl Rwkv7Converter {
    /// Streams an input `.safetensors` RWKV-7 checkpoint one layer at a time, calibrates
    /// SmoothQuant / Hadamard / ternary weights / FFN spike thresholds with cumulative error-aware
    /// propagation and automatic INT8 TimeMix fallback, and emits an atomic `SNNP0003` file.
    pub fn convert_streaming(
        cfg: &Rwkv7ConvertConfig,
        calib_sequences: &[Vec<usize>],
    ) -> Result<Rwkv7ConvertReport, String> {
        let t0 = Instant::now();
        validate_convert_config(cfg)?;
        if calib_sequences.is_empty() {
            return Err("calib_sequences must contain at least one sequence".to_string());
        }

        let mut reader = LazySafetensorsReader::open(&cfg.input_path)?;
        let model_cfg = reader.detect_rwkv7_config()?;
        if cfg.hadamard_block_size > 0 && !model_cfg.d_model.is_multiple_of(cfg.hadamard_block_size)
        {
            return Err(format!(
                "hadamard_block_size ({}) must divide d_model ({})",
                cfg.hadamard_block_size, model_cfg.d_model
            ));
        }

        let input_bytes = reader.file_len();
        let d = model_cfg.d_model;
        let d_ffn = model_cfg.d_ffn;

        // Sanitize sequences (require >= 1 token, map into vocab range cleanly).
        let clean_seqs: Vec<Vec<usize>> = calib_sequences
            .iter()
            .filter(|s| !s.is_empty())
            .map(|s| s.iter().map(|&tok| tok % model_cfg.vocab_size).collect())
            .collect();
        if clean_seqs.is_empty() {
            return Err("all calibration sequences were empty".to_string());
        }
        let total_tokens: usize = clean_seqs.iter().map(Vec::len).sum();

        // Optional streaming latent safetensors exporter.
        let mut latent_writer = if let Some(dir) = &cfg.export_latent_ckpt {
            fs::create_dir_all(dir).map_err(|e| {
                format!(
                    "failed to create export_latent_ckpt directory '{}': {e}",
                    dir.display()
                )
            })?;
            Some(StreamingSafetensorsWriter::create(
                &dir.join("rwkv7_latent.safetensors"),
            )?)
        } else {
            None
        };

        // 1. Load & pack embedding table first, build initial FP32 & quantized activation streams.
        let emb_fp32 = reader.load_mat_checked("emb.weight", model_cfg.vocab_size, d)?;
        if let Some(lw) = latent_writer.as_mut() {
            lw.write_f32_tensor("emb.weight", &[model_cfg.vocab_size, d], &emb_fp32)?;
        }
        let emb_packed = Rwkv7EmbHead::pack_int8(&emb_fp32, model_cfg.vocab_size, d);

        let mut seqs_fp: Vec<Vec<f32>> = Vec::with_capacity(clean_seqs.len());
        let mut seqs_q: Vec<Vec<f32>> = Vec::with_capacity(clean_seqs.len());
        for seq in &clean_seqs {
            let mut x_fp = vec![0.0_f32; seq.len() * d];
            let mut x_q = vec![0.0_f32; seq.len() * d];
            for (t, &tok) in seq.iter().enumerate() {
                x_fp[t * d..(t + 1) * d].copy_from_slice(&emb_fp32[tok * d..(tok + 1) * d]);
                emb_packed.embed_row_into(tok, &mut x_q[t * d..(t + 1) * d]);
            }
            seqs_fp.push(x_fp);
            seqs_q.push(x_q);
        }
        drop(emb_fp32);

        // Initialize SNNP0003 streaming writer and immediately write embedding payload.
        let mut snnp_writer = SnnpV3StreamingWriter::create(
            &cfg.output_path,
            &model_cfg,
            cfg.quant_scope,
            cfg.spike_mode,
            cfg.hadamard_block_size,
            cfg.lm_head_int8,
            cfg.tokenizer_id.clone(),
        )?;
        snnp_writer.write_emb(&emb_packed)?;
        drop(emb_packed);

        // Track per-sequence layer-0 value residual `v_first` (`[n_seq][seq_len] Option<Vec<f32>>`).
        let mut v_first_fp: Vec<Vec<Option<Vec<f32>>>> = clean_seqs
            .iter()
            .map(|s| vec![None; s.len()])
            .collect();
        let mut v_first_q: Vec<Vec<Option<Vec<f32>>>> = clean_seqs
            .iter()
            .map(|s| vec![None; s.len()])
            .collect();

        let mut layer_reports = Vec::with_capacity(model_cfg.n_layers);
        let mut fallback_layers = Vec::new();
        let ptq_threads = cfg.threads.max(1);
        let log_progress = model_cfg.n_layers >= 4 && d >= 512;
        if log_progress {
            eprintln!(
                "[rwkv7-ptq] start | L={} D={} D_ffn={} V={} | scope={} spike={} threads={} | calib={}x{} ({} tok)",
                model_cfg.n_layers,
                d,
                d_ffn,
                model_cfg.vocab_size,
                cfg.quant_scope,
                cfg.spike_mode,
                ptq_threads,
                clean_seqs.len(),
                clean_seqs.first().map_or(0, Vec::len),
                total_tokens,
            );
        }

        // 2. Layer-wise streaming PTQ & calibration loop (only 1 FP32 layer in RAM at a time).
        for layer_idx in 0..model_cfg.n_layers {
            let layer_t0 = Instant::now();
            let layer_fp32 = reader.load_layer_fp32(layer_idx, &model_cfg)?;

            // (A) Advance true end-to-end FP32 reference activation stream for fp_val_loss/fp_ppl.
            if ptq_threads <= 1 || seqs_fp.len() <= 1 {
                for (si, x_fp_seq) in seqs_fp.iter_mut().enumerate() {
                    let x_next = rwkv7_block_fp32_seq(
                        &layer_fp32,
                        &model_cfg,
                        x_fp_seq,
                        &mut v_first_fp[si],
                    );
                    *x_fp_seq = x_next;
                }
            } else {
                let n_seq = seqs_fp.len();
                let chunk = n_seq.div_ceil(ptq_threads.min(n_seq));
                let layer_ref = &layer_fp32;
                let cfg_ref = &model_cfg;
                std::thread::scope(|s| {
                    for (x_chunk, vf_chunk) in seqs_fp
                        .chunks_mut(chunk)
                        .zip(v_first_fp.chunks_mut(chunk))
                    {
                        s.spawn(move || {
                            for (x_fp_seq, vf_seq) in x_chunk.iter_mut().zip(vf_chunk.iter_mut()) {
                                let x_next =
                                    rwkv7_block_fp32_seq(layer_ref, cfg_ref, x_fp_seq, vf_seq);
                                *x_fp_seq = x_next;
                            }
                        });
                    }
                });
            }

            // (B) Apply layer-0 ln0 on quantized stream (both FP32 target & quantized path use ln0).
            if let Some(ln0) = &layer_fp32.ln0 {
                let mut tmp = vec![0.0_f32; d];
                for x_seq in &mut seqs_q {
                    for tok in x_seq.chunks_exact_mut(d) {
                        ln0.forward_into(tok, &mut tmp);
                        tok.copy_from_slice(&tmp);
                    }
                }
            }

            // Working calibrated FP32 copy (receives SmoothQuant absorption; Hadamard applied
            // selectively ONLY to Ternary2Bit linear projections to match `rwkv7_engine`).
            let mut layer_cal = layer_fp32.clone();

            // ----------------------------------------------------------------
            // TimeMix Calibration
            // ----------------------------------------------------------------
            type AttFpSeqParts = (Vec<f32>, Vec<f32>, Vec<f32>, Vec<f32>, Vec<f32>);
            let att_fp_parts: Vec<AttFpSeqParts> =
                if ptq_threads <= 1 || seqs_q.len() <= 1 {
                    seqs_q
                        .iter()
                        .enumerate()
                        .map(|(si, x_seq)| {
                            let xs_ln1 = apply_ln_seq(&layer_fp32.ln1, x_seq, d);
                            let mut vf_tmp = v_first_q[si].clone();
                            let y_att_fp = rwkv7_att_layer_fp32_seq(
                                &layer_fp32,
                                &model_cfg,
                                &xs_ln1,
                                &mut vf_tmp,
                            );
                            let mut x_ln1_p = Vec::with_capacity(x_seq.len());
                            let mut xr_p = Vec::with_capacity(x_seq.len());
                            let mut xk_p = Vec::with_capacity(x_seq.len());
                            let mut xv_p = Vec::with_capacity(x_seq.len());
                            collect_att_shifted_inputs_from_ln1(
                                &layer_fp32,
                                &xs_ln1,
                                d,
                                &mut x_ln1_p,
                                &mut xr_p,
                                &mut xk_p,
                                &mut xv_p,
                            );
                            (y_att_fp, x_ln1_p, xr_p, xk_p, xv_p)
                        })
                        .collect()
                } else {
                    let n_seq = seqs_q.len();
                    let chunk = n_seq.div_ceil(ptq_threads.min(n_seq));
                    let mut out: Vec<Option<AttFpSeqParts>> =
                        (0..n_seq).map(|_| None).collect();
                    let layer_ref = &layer_fp32;
                    let cfg_ref = &model_cfg;
                    let seqs_ref = &seqs_q;
                    let vf_ref = &v_first_q;
                    std::thread::scope(|s| {
                        for (ci, out_chunk) in out.chunks_mut(chunk).enumerate() {
                            let start = ci * chunk;
                            s.spawn(move || {
                                for (off, slot) in out_chunk.iter_mut().enumerate() {
                                    let si = start + off;
                                    let x_seq = &seqs_ref[si];
                                    let xs_ln1 = apply_ln_seq(&layer_ref.ln1, x_seq, d);
                                    let mut vf_tmp = vf_ref[si].clone();
                                    let y_att_fp = rwkv7_att_layer_fp32_seq(
                                        layer_ref,
                                        cfg_ref,
                                        &xs_ln1,
                                        &mut vf_tmp,
                                    );
                                    let mut x_ln1_p = Vec::with_capacity(x_seq.len());
                                    let mut xr_p = Vec::with_capacity(x_seq.len());
                                    let mut xk_p = Vec::with_capacity(x_seq.len());
                                    let mut xv_p = Vec::with_capacity(x_seq.len());
                                    collect_att_shifted_inputs_from_ln1(
                                        layer_ref,
                                        &xs_ln1,
                                        d,
                                        &mut x_ln1_p,
                                        &mut xr_p,
                                        &mut xk_p,
                                        &mut xv_p,
                                    );
                                    *slot = Some((y_att_fp, x_ln1_p, xr_p, xk_p, xv_p));
                                }
                            });
                        }
                    });
                    out.into_iter().map(|o| o.expect("att fp part")).collect()
                };

            let mut y_att_fp_all = Vec::with_capacity(total_tokens * d);
            let mut x_ln1_all = Vec::with_capacity(total_tokens * d);
            let mut xr_all = Vec::with_capacity(total_tokens * d);
            let mut xk_all = Vec::with_capacity(total_tokens * d);
            let mut xv_all = Vec::with_capacity(total_tokens * d);
            for (y_p, ln1_p, xr_p, xk_p, xv_p) in att_fp_parts {
                y_att_fp_all.extend_from_slice(&y_p);
                x_ln1_all.extend_from_slice(&ln1_p);
                xr_all.extend_from_slice(&xr_p);
                xk_all.extend_from_slice(&xk_p);
                xv_all.extend_from_slice(&xv_p);
            }

            // SmoothQuant for TimeMix (ln1 -> {att_r, att_k, att_v, w/a/v/g_lora.w1})
            if cfg.smooth_alpha > 0.0 {
                let s_att = compute_smoothquant_scales(
                    &x_ln1_all,
                    d,
                    &[
                        (&layer_cal.att_r, d),
                        (&layer_cal.att_k, d),
                        (&layer_cal.att_v, d),
                    ],
                    cfg.smooth_alpha,
                );
                absorb_inv_scales_into_ln(&mut layer_cal.ln1, &s_att);
                scale_weight_columns_in_place(&mut layer_cal.att_r, d, d, &s_att);
                scale_weight_columns_in_place(&mut layer_cal.att_k, d, d, &s_att);
                scale_weight_columns_in_place(&mut layer_cal.att_v, d, d, &s_att);
                scale_lora_input_rows_in_place(&mut layer_cal.w_lora, &s_att);
                scale_lora_input_rows_in_place(&mut layer_cal.a_lora, &s_att);
                if let Some(v_lora) = &mut layer_cal.v_lora {
                    scale_lora_input_rows_in_place(v_lora, &s_att);
                }
                scale_lora_input_rows_in_place(&mut layer_cal.g_lora, &s_att);

                div_activations_by_scales_in_place(&mut xr_all, d, &s_att);
                div_activations_by_scales_in_place(&mut xk_all, d, &s_att);
                div_activations_by_scales_in_place(&mut xv_all, d, &s_att);
            }

            let try_att_ternary = match cfg.quant_scope {
                Rwkv7QuantScope::FfnTernary => false,
                Rwkv7QuantScope::FullTernary => true,
                Rwkv7QuantScope::Hybrid => match cfg.att_ternary_layers {
                    Some((start, end)) => layer_idx >= start && layer_idx < end,
                    None => false,
                },
            };

            let (
                att_r_lin,
                att_k_lin,
                att_v_lin,
                att_o_lin,
                att_quant_kind,
                fallback_triggered,
                att_cos_sim,
                y_att_q_seqs,
                v_first_cand_seqs,
                w_zero_att,
            ) = if try_att_ternary {
                // Prepare Hadamard-rotated copies ONLY for Ternary2Bit TimeMix weights/inputs
                // (engine applies FWHT to att ONLY when att_quant == Ternary2Bit).
                let mut w_r_cal = layer_cal.att_r.clone();
                let mut w_k_cal = layer_cal.att_k.clone();
                let mut w_v_cal = layer_cal.att_v.clone();
                let mut w_o_cal = layer_cal.att_o.clone();
                let mut xr_cal = xr_all.clone();
                let mut xk_cal = xk_all.clone();
                let mut xv_cal = xv_all.clone();
                if cfg.hadamard_block_size > 0 {
                    apply_hadamard_to_weight_rows(&mut w_r_cal, d, d, cfg.hadamard_block_size);
                    apply_hadamard_to_weight_rows(&mut w_k_cal, d, d, cfg.hadamard_block_size);
                    apply_hadamard_to_weight_rows(&mut w_v_cal, d, d, cfg.hadamard_block_size);
                    apply_hadamard_to_weight_rows(&mut w_o_cal, d, d, cfg.hadamard_block_size);

                    apply_hadamard_to_activations(&mut xr_cal, d, cfg.hadamard_block_size);
                    apply_hadamard_to_activations(&mut xk_cal, d, cfg.hadamard_block_size);
                    apply_hadamard_to_activations(&mut xv_cal, d, cfg.hadamard_block_size);
                }

                let (rq, rg, rz) = quantize_ternary_alt_min_per_row(
                    &w_r_cal,
                    d,
                    d,
                    &xr_cal,
                    None,
                    cfg.alt_min_iters,
                    cfg.threads,
                );
                let (kq, kg, kz) = quantize_ternary_alt_min_per_row(
                    &w_k_cal,
                    d,
                    d,
                    &xk_cal,
                    None,
                    cfg.alt_min_iters,
                    cfg.threads,
                );
                let (vq, vg, vz) = quantize_ternary_alt_min_per_row(
                    &w_v_cal,
                    d,
                    d,
                    &xv_cal,
                    None,
                    cfg.alt_min_iters,
                    cfg.threads,
                );

                let att_r_tern = Rwkv7Linear::TernaryRow(
                    Ternary2BitRowMatrix::pack_from_ternary_i8_per_row(&rq, d, d, rg),
                );
                let att_k_tern = Rwkv7Linear::TernaryRow(
                    Ternary2BitRowMatrix::pack_from_ternary_i8_per_row(&kq, d, d, kg),
                );
                let att_v_tern = Rwkv7Linear::TernaryRow(
                    Ternary2BitRowMatrix::pack_from_ternary_i8_per_row(&vq, d, d, vg),
                );

                // Collect pre-output-projection activations (already FWHT-rotated when
                // hadamard_block_size > 0, matching `rwkv7_att_packed_step`).
                let pre_o_all = collect_att_pre_o_activations(
                    &layer_cal,
                    &model_cfg,
                    &att_r_tern,
                    &att_k_tern,
                    &att_v_tern,
                    &seqs_q,
                    &v_first_q,
                    cfg.hadamard_block_size,
                    ptq_threads,
                );
                let (oq, og, oz) = quantize_ternary_alt_min_per_row(
                    &w_o_cal,
                    d,
                    d,
                    &pre_o_all,
                    Some(&y_att_fp_all),
                    cfg.alt_min_iters,
                    cfg.threads,
                );
                let att_o_tern = Rwkv7Linear::TernaryRow(
                    Ternary2BitRowMatrix::pack_from_ternary_i8_per_row(&oq, d, d, og),
                );

                let (y_att_q_seqs, v_first_cand_seqs, y_att_q_flat) = run_packed_att_all_seqs(
                    &layer_cal,
                    &model_cfg,
                    &att_r_tern,
                    &att_k_tern,
                    &att_v_tern,
                    &att_o_tern,
                    &seqs_q,
                    &v_first_q,
                    cfg.hadamard_block_size,
                    ptq_threads,
                );
                let cos_tern = cosine_similarity(&y_att_fp_all, &y_att_q_flat);

                if cos_tern < cfg.fallback_cos_sim {
                    // Automatic INT8 fallback using unrotated SmoothQuant-calibrated weights.
                    let att_r_i8 =
                        Rwkv7Linear::Int8(SymInt8Matrix::pack_from_f32(&layer_cal.att_r, d, d));
                    let att_k_i8 =
                        Rwkv7Linear::Int8(SymInt8Matrix::pack_from_f32(&layer_cal.att_k, d, d));
                    let att_v_i8 =
                        Rwkv7Linear::Int8(SymInt8Matrix::pack_from_f32(&layer_cal.att_v, d, d));
                    let att_o_i8 =
                        Rwkv7Linear::Int8(SymInt8Matrix::pack_from_f32(&layer_cal.att_o, d, d));
                    let (y_att_i8_seqs, vf_i8_seqs, y_att_i8_flat) = run_packed_att_all_seqs(
                        &layer_cal,
                        &model_cfg,
                        &att_r_i8,
                        &att_k_i8,
                        &att_v_i8,
                        &att_o_i8,
                        &seqs_q,
                        &v_first_q,
                        cfg.hadamard_block_size,
                        ptq_threads,
                    );
                    let cos_i8 = cosine_similarity(&y_att_fp_all, &y_att_i8_flat);
                    (
                        att_r_i8,
                        att_k_i8,
                        att_v_i8,
                        att_o_i8,
                        LayerQuantKind::Int8,
                        true,
                        cos_i8,
                        y_att_i8_seqs,
                        vf_i8_seqs,
                        0.0_f32,
                    )
                } else {
                    // Keep Hadamard-rotated latent weights in layer_cal when Ternary2Bit accepted.
                    if cfg.hadamard_block_size > 0 {
                        layer_cal.att_r = w_r_cal;
                        layer_cal.att_k = w_k_cal;
                        layer_cal.att_v = w_v_cal;
                        layer_cal.att_o = w_o_cal;
                    }
                    (
                        att_r_tern,
                        att_k_tern,
                        att_v_tern,
                        att_o_tern,
                        LayerQuantKind::Ternary2Bit,
                        false,
                        cos_tern,
                        y_att_q_seqs,
                        v_first_cand_seqs,
                        (rz + kz + vz + oz) * 0.25,
                    )
                }
            } else {
                // Stage 1 (FfnTernary) or Hybrid non-ternary layer: symmetric INT8 TimeMix
                // (unrotated SmoothQuant-calibrated weights; engine skips FWHT for INT8).
                let att_r_i8 =
                    Rwkv7Linear::Int8(SymInt8Matrix::pack_from_f32(&layer_cal.att_r, d, d));
                let att_k_i8 =
                    Rwkv7Linear::Int8(SymInt8Matrix::pack_from_f32(&layer_cal.att_k, d, d));
                let att_v_i8 =
                    Rwkv7Linear::Int8(SymInt8Matrix::pack_from_f32(&layer_cal.att_v, d, d));
                let att_o_i8 =
                    Rwkv7Linear::Int8(SymInt8Matrix::pack_from_f32(&layer_cal.att_o, d, d));
                let (y_att_i8_seqs, vf_i8_seqs, y_att_i8_flat) = run_packed_att_all_seqs(
                    &layer_cal,
                    &model_cfg,
                    &att_r_i8,
                    &att_k_i8,
                    &att_v_i8,
                    &att_o_i8,
                    &seqs_q,
                    &v_first_q,
                    cfg.hadamard_block_size,
                    ptq_threads,
                );
                let cos_i8 = cosine_similarity(&y_att_fp_all, &y_att_i8_flat);
                (
                    att_r_i8,
                    att_k_i8,
                    att_v_i8,
                    att_o_i8,
                    LayerQuantKind::Int8,
                    false,
                    cos_i8,
                    y_att_i8_seqs,
                    vf_i8_seqs,
                    0.0_f32,
                )
            };

            if layer_idx == 0 {
                v_first_q = v_first_cand_seqs;
            }
            if fallback_triggered {
                fallback_layers.push(layer_idx);
            }

            // Residual update after TimeMix: x_mid = x_in + y_att_q
            for (x_seq, y_att) in seqs_q.iter_mut().zip(y_att_q_seqs.iter()) {
                for (dst, &dy) in x_seq.iter_mut().zip(y_att.iter()) {
                    *dst += dy;
                }
            }

            // ----------------------------------------------------------------
            // FFN (ChannelMix) Calibration
            // ----------------------------------------------------------------
            let ffn_fp_parts: Vec<(Vec<f32>, Vec<f32>)> = if ptq_threads <= 1 || seqs_q.len() <= 1 {
                seqs_q
                    .iter()
                    .map(|x_seq| {
                        let xs_ln2 = apply_ln_seq(&layer_fp32.ln2, x_seq, d);
                        let y_ffn_fp = rwkv7_ffn_layer_fp32_seq(&layer_fp32, &model_cfg, &xs_ln2);
                        let mut xk_p = Vec::with_capacity(x_seq.len());
                        collect_ffn_shifted_inputs_from_ln2(&layer_fp32, &xs_ln2, d, &mut xk_p);
                        (y_ffn_fp, xk_p)
                    })
                    .collect()
            } else {
                let n_seq = seqs_q.len();
                let chunk = n_seq.div_ceil(ptq_threads.min(n_seq));
                let mut out: Vec<Option<(Vec<f32>, Vec<f32>)>> =
                    (0..n_seq).map(|_| None).collect();
                let layer_ref = &layer_fp32;
                let cfg_ref = &model_cfg;
                let seqs_ref = &seqs_q;
                std::thread::scope(|s| {
                    for (ci, out_chunk) in out.chunks_mut(chunk).enumerate() {
                        let start = ci * chunk;
                        s.spawn(move || {
                            for (off, slot) in out_chunk.iter_mut().enumerate() {
                                let x_seq = &seqs_ref[start + off];
                                let xs_ln2 = apply_ln_seq(&layer_ref.ln2, x_seq, d);
                                let y_ffn_fp =
                                    rwkv7_ffn_layer_fp32_seq(layer_ref, cfg_ref, &xs_ln2);
                                let mut xk_p = Vec::with_capacity(x_seq.len());
                                collect_ffn_shifted_inputs_from_ln2(
                                    layer_ref,
                                    &xs_ln2,
                                    d,
                                    &mut xk_p,
                                );
                                *slot = Some((y_ffn_fp, xk_p));
                            }
                        });
                    }
                });
                out.into_iter().map(|o| o.expect("ffn fp part")).collect()
            };
            let mut y_ffn_fp_all = Vec::with_capacity(total_tokens * d);
            let mut ffn_xk_all = Vec::with_capacity(total_tokens * d);
            for (y_p, xk_p) in ffn_fp_parts {
                y_ffn_fp_all.extend_from_slice(&y_p);
                ffn_xk_all.extend_from_slice(&xk_p);
            }

            // SmoothQuant for FFN (ln2 -> ffn_key)
            if cfg.smooth_alpha > 0.0 {
                let s_ffn = compute_smoothquant_scales(
                    &ffn_xk_all,
                    d,
                    &[(&layer_cal.ffn_key, d_ffn)],
                    cfg.smooth_alpha,
                );
                absorb_inv_scales_into_ln(&mut layer_cal.ln2, &s_ffn);
                scale_weight_columns_in_place(&mut layer_cal.ffn_key, d_ffn, d, &s_ffn);
                div_activations_by_scales_in_place(&mut ffn_xk_all, d, &s_ffn);
            }

            // Block-wise Hadamard rotation for ffn_key (always Ternary2Bit; engine rotates ffn_xk).
            if cfg.hadamard_block_size > 0 {
                apply_hadamard_to_weight_rows(
                    &mut layer_cal.ffn_key,
                    d_ffn,
                    d,
                    cfg.hadamard_block_size,
                );
                apply_hadamard_to_activations(&mut ffn_xk_all, d, cfg.hadamard_block_size);
            }

            // Quantize ffn_key (row-major 2-bit ternary with per-row scales)
            let (fk_q, fk_gammas, fk_zero) = quantize_ternary_alt_min_per_row(
                &layer_cal.ffn_key,
                d_ffn,
                d,
                &ffn_xk_all,
                None,
                cfg.alt_min_iters,
                cfg.threads,
            );
            let mut ffn_key_packed =
                Ternary2BitRowMatrix::pack_from_ternary_i8_per_row(&fk_q, d_ffn, d, fk_gammas);

            // Compute post-ReLU^2 hidden activations h_q using quantized ffn_key (parallelized over tokens)
            let mut h_q_all = vec![0.0_f32; total_tokens * d_ffn];
            if ptq_threads <= 1 || total_tokens <= 1 {
                for t in 0..total_tokens {
                    let xk_t = &ffn_xk_all[t * d..(t + 1) * d];
                    let h_t = &mut h_q_all[t * d_ffn..(t + 1) * d_ffn];
                    ffn_key_packed.matvec_f32(xk_t, h_t);
                    for v in h_t.iter_mut() {
                        let r = v.max(0.0);
                        *v = r * r;
                    }
                }
            } else {
                let chunk_toks = total_tokens.div_ceil(ptq_threads.min(total_tokens));
                let fk_ref = &ffn_key_packed;
                let xk_ref = &ffn_xk_all;
                std::thread::scope(|s| {
                    for (ci, h_chunk) in h_q_all.chunks_mut(chunk_toks * d_ffn).enumerate() {
                        let t_start = ci * chunk_toks;
                        let t_count = h_chunk.len() / d_ffn;
                        s.spawn(move || {
                            for lt in 0..t_count {
                                let t = t_start + lt;
                                let xk_t = &xk_ref[t * d..(t + 1) * d];
                                let h_t = &mut h_chunk[lt * d_ffn..(lt + 1) * d_ffn];
                                fk_ref.matvec_f32(xk_t, h_t);
                                for v in h_t.iter_mut() {
                                    let r = v.max(0.0);
                                    *v = r * r;
                                }
                            }
                        });
                    }
                });
            }

            // Exact-identity SmoothQuant migration across ReLU^2 (`ffn_key` <-> `ffn_value`):
            // Since ReLU(k / sqrt(s))^2 == ReLU(k)^2 / s for s > 0, scaling ffn_key row j by
            // 1/sqrt(s_j) and ffn_value column j by s_j is an exact mathematical identity that
            // tames ReLU^2 activation outliers and prevents critical ffn_value columns from
            // rounding to zero under ternary quantization (zero runtime overhead!).
            if cfg.smooth_alpha > 0.0 && total_tokens > 0 {
                let mut a_max = vec![0.0_f32; d_ffn];
                for t in 0..total_tokens {
                    let ht = &h_q_all[t * d_ffn..(t + 1) * d_ffn];
                    for (m, &v) in a_max.iter_mut().zip(ht.iter()) {
                        let a = v.abs();
                        if a > *m {
                            *m = a;
                        }
                    }
                }
                let mut w_max = vec![0.0_f32; d_ffn];
                for r in 0..d {
                    let row = &layer_cal.ffn_value[r * d_ffn..(r + 1) * d_ffn];
                    for (m, &v) in w_max.iter_mut().zip(row.iter()) {
                        let a = v.abs();
                        if a > *m {
                            *m = a;
                        }
                    }
                }
                let mut s_mid = vec![1.0_f32; d_ffn];
                let alpha = cfg.smooth_alpha;
                for j in 0..d_ffn {
                    if a_max[j] > 1e-6 && w_max[j] > 1e-6 {
                        let raw = a_max[j].powf(alpha) / w_max[j].powf(1.0 - alpha);
                        if raw.is_finite() {
                            s_mid[j] = raw.clamp(0.05, 20.0);
                        }
                    }
                }
                for (j, &sj) in s_mid.iter().enumerate() {
                    if (sj - 1.0).abs() > 1e-6 {
                        let inv_sqrt_s = 1.0_f32 / sj.sqrt();
                        ffn_key_packed.row_gammas[j] *= inv_sqrt_s;
                        let key_row = &mut layer_cal.ffn_key[j * d..(j + 1) * d];
                        for v in key_row.iter_mut() {
                            *v *= inv_sqrt_s;
                        }
                    }
                }
                ffn_key_packed.gamma = (ffn_key_packed
                    .row_gammas
                    .iter()
                    .map(|&g| g as f64)
                    .sum::<f64>()
                    / (d_ffn.max(1) as f64)) as f32;
                scale_weight_columns_in_place(&mut layer_cal.ffn_value, d, d_ffn, &s_mid);
                div_activations_by_scales_in_place(&mut h_q_all, d_ffn, &s_mid);
            }

            // Quantize ffn_value (col-major 2-bit ternary with per-row scales for event-driven spikes)
            let (fv_q, fv_gammas, mut fv_zero) = quantize_ternary_alt_min_per_row(
                &layer_cal.ffn_value,
                d,
                d_ffn,
                &h_q_all,
                Some(&y_ffn_fp_all),
                cfg.alt_min_iters,
                cfg.threads,
            );
            let mut ffn_val_packed =
                Ternary2BitColMatrix::pack_from_ternary_i8_per_row(&fv_q, d, d_ffn, fv_gammas);

            // 24-point spike threshold grid search for (v_th*, out_scale*)
            let mut spike_calib = calibrate_ffn_spike_threshold_parallel(
                &h_q_all,
                &y_ffn_fp_all,
                d_ffn,
                d,
                &ffn_val_packed,
                cfg.spike_mode,
                ptq_threads,
            );

            // Optional 1-pass spike-aware refinement of ffn_value (accepted only if MSE improves).
            if !matches!(cfg.spike_mode, Rwkv7SpikeMode::Relu2) {
                let mut spikes_all = vec![0.0_f32; total_tokens * d_ffn];
                for t in 0..total_tokens {
                    rwkv7_apply_spike_activation(
                        &h_q_all[t * d_ffn..(t + 1) * d_ffn],
                        cfg.spike_mode,
                        spike_calib.v_th,
                        &mut spikes_all[t * d_ffn..(t + 1) * d_ffn],
                    );
                }
                let (fv_q2, fv_gammas2, fv_zero2) = quantize_ternary_alt_min_per_row(
                    &layer_cal.ffn_value,
                    d,
                    d_ffn,
                    &spikes_all,
                    Some(&y_ffn_fp_all),
                    cfg.alt_min_iters,
                    cfg.threads,
                );
                let ffn_val_packed2 =
                    Ternary2BitColMatrix::pack_from_ternary_i8_per_row(&fv_q2, d, d_ffn, fv_gammas2);
                let spike_calib2 = calibrate_ffn_spike_threshold_parallel(
                    &h_q_all,
                    &y_ffn_fp_all,
                    d_ffn,
                    d,
                    &ffn_val_packed2,
                    cfg.spike_mode,
                    ptq_threads,
                );
                if spike_calib2.mse < spike_calib.mse {
                    ffn_val_packed = ffn_val_packed2;
                    spike_calib = spike_calib2;
                    fv_zero = fv_zero2;
                }
            }

            let layer_meta = LayerQuantMeta {
                layer: layer_idx,
                att_quant: att_quant_kind,
                ffn_quant: LayerQuantKind::Ternary2Bit,
                v_th: spike_calib.v_th,
                out_scale: spike_calib.out_scale,
                hadamard_block_size: cfg.hadamard_block_size,
            };

            let packed_layer = Rwkv7PackedLayer {
                ln0: layer_cal.ln0.clone(),
                ln1: layer_cal.ln1.clone(),
                ln2: layer_cal.ln2.clone(),
                ln_x: layer_cal.ln_x.clone(),
                x_r: layer_cal.x_r.clone(),
                x_w: layer_cal.x_w.clone(),
                x_k: layer_cal.x_k.clone(),
                x_v: layer_cal.x_v.clone(),
                x_a: layer_cal.x_a.clone(),
                x_g: layer_cal.x_g.clone(),
                w_lora: layer_cal.w_lora.clone(),
                a_lora: layer_cal.a_lora.clone(),
                v_lora: layer_cal.v_lora.clone(),
                g_lora: layer_cal.g_lora.clone(),
                k_k: layer_cal.k_k.clone(),
                k_a: layer_cal.k_a.clone(),
                r_k: layer_cal.r_k.clone(),
                att_r: att_r_lin,
                att_k: att_k_lin,
                att_v: att_v_lin,
                att_o: att_o_lin,
                ffn_x_k: layer_cal.ffn_x_k.clone(),
                ffn_key: Rwkv7Linear::TernaryRow(ffn_key_packed),
                ffn_value: Rwkv7Linear::TernaryCol(ffn_val_packed),
                meta: layer_meta,
            };

            // Propagate quantized FFN output -> seqs_q = x_mid + y_ffn_q (cumulative error-aware!)
            let (y_ffn_q_flat, fire_rate_sum) = if ptq_threads <= 1 || seqs_q.len() <= 1 {
                let mut y_flat = Vec::with_capacity(total_tokens * d);
                let mut fr_sum = 0.0_f64;
                let mut x_norm_buf = vec![0.0_f32; d];
                for x_seq in &mut seqs_q {
                    let seq_len = x_seq.len() / d;
                    let mut state = Rwkv7LayerState::new(d, model_cfg.n_heads, model_cfg.head_size);
                    for t in 0..seq_len {
                        let xt = &mut x_seq[t * d..(t + 1) * d];
                        packed_layer.ln2.forward_into(xt, &mut x_norm_buf);
                        let (out_tok, fr) = rwkv7_ffn_packed_step(
                            &packed_layer,
                            &model_cfg,
                            cfg.spike_mode,
                            &x_norm_buf,
                            &mut state,
                        );
                        fr_sum += fr as f64;
                        y_flat.extend_from_slice(&out_tok);
                        for (dst, &dy) in xt.iter_mut().zip(out_tok.iter()) {
                            *dst += dy;
                        }
                    }
                }
                (y_flat, fr_sum)
            } else {
                let n_seq = seqs_q.len();
                let chunk = n_seq.div_ceil(ptq_threads.min(n_seq));
                let mut parts: Vec<(Vec<f32>, f64)> =
                    (0..n_seq).map(|_| (Vec::new(), 0.0_f64)).collect();
                let packed_ref = &packed_layer;
                let cfg_ref = &model_cfg;
                let spike_mode = cfg.spike_mode;
                std::thread::scope(|s| {
                    for (x_chunk, part_chunk) in seqs_q
                        .chunks_mut(chunk)
                        .zip(parts.chunks_mut(chunk))
                    {
                        s.spawn(move || {
                            let mut x_norm_buf = vec![0.0_f32; d];
                            for (x_seq, slot) in x_chunk.iter_mut().zip(part_chunk.iter_mut()) {
                                let seq_len = x_seq.len() / d;
                                let mut state =
                                    Rwkv7LayerState::new(d, cfg_ref.n_heads, cfg_ref.head_size);
                                let mut y_p = Vec::with_capacity(x_seq.len());
                                let mut fr_p = 0.0_f64;
                                for t in 0..seq_len {
                                    let xt = &mut x_seq[t * d..(t + 1) * d];
                                    packed_ref.ln2.forward_into(xt, &mut x_norm_buf);
                                    let (out_tok, fr) = rwkv7_ffn_packed_step(
                                        packed_ref,
                                        cfg_ref,
                                        spike_mode,
                                        &x_norm_buf,
                                        &mut state,
                                    );
                                    fr_p += fr as f64;
                                    y_p.extend_from_slice(&out_tok);
                                    for (dst, &dy) in xt.iter_mut().zip(out_tok.iter()) {
                                        *dst += dy;
                                    }
                                }
                                *slot = (y_p, fr_p);
                            }
                        });
                    }
                });
                let mut y_flat = Vec::with_capacity(total_tokens * d);
                let mut fr_sum = 0.0_f64;
                for (y_p, fr_p) in parts {
                    y_flat.extend_from_slice(&y_p);
                    fr_sum += fr_p;
                }
                (y_flat, fr_sum)
            };
            let ffn_cos_sim = cosine_similarity(&y_ffn_fp_all, &y_ffn_q_flat);
            let fire_rate = (fire_rate_sum / (total_tokens.max(1) as f64)) as f32;
            let w_zero_ffn = 0.5 * (fk_zero + fv_zero);
            let eff_ops = fire_rate * (1.0 - fv_zero);

            // Stream packed layer immediately to SNNP0003 writer & optional latent ckpt writer.
            snnp_writer.write_layer(layer_idx, &packed_layer)?;
            if let Some(lw) = latent_writer.as_mut() {
                lw.write_layer_fp32(layer_idx, &model_cfg, &layer_cal)?;
            }

            if log_progress {
                let layer_secs = layer_t0.elapsed().as_secs_f64();
                let elapsed = t0.elapsed().as_secs_f64();
                let done = layer_idx + 1;
                let rem = model_cfg.n_layers - done;
                let eta_secs = (elapsed / (done as f64)) * (rem as f64);
                eprintln!(
                    "[rwkv7-ptq] layer {:02}/{:02} | att={:<11}{} cos={:.4} | ffn=ternary_2bit cos={:.4} fire={:5.2}% w0={:5.2}% | {:5.1}s (elapsed {:5.1}s, eta {:5.1}s)",
                    done,
                    model_cfg.n_layers,
                    att_quant_kind.as_str(),
                    if fallback_triggered { "(FB)" } else { "    " },
                    att_cos_sim,
                    ffn_cos_sim,
                    fire_rate * 100.0,
                    w_zero_ffn * 100.0,
                    layer_secs,
                    elapsed,
                    eta_secs,
                );
            }

            layer_reports.push(LayerConvertReport {
                layer: layer_idx,
                att_quant_applied: att_quant_kind.as_str().to_string(),
                ffn_quant_applied: LayerQuantKind::Ternary2Bit.as_str().to_string(),
                fallback_triggered,
                att_cos_sim,
                ffn_cos_sim,
                v_th: packed_layer.meta.v_th,
                out_scale: packed_layer.meta.out_scale,
                fire_rate,
                w_zero_att,
                w_zero_ffn,
                eff_ops,
                smooth_alpha: cfg.smooth_alpha,
                hadamard_block_size: cfg.hadamard_block_size,
            });
            // Drop layer_fp32, layer_cal, packed_layer at end of scope before loading layer_idx + 1!
        }

        // 3. Final LayerNorm & LM Head: compute FP32 & quantized val loss / PPL, finalize SNNP0003.
        let ln_out = reader.load_layer_norm("ln_out", d)?;
        let head_fp32 = reader.load_mat_checked("head.weight", model_cfg.vocab_size, d)?;
        if let Some(lw) = latent_writer.as_mut() {
            lw.write_f32_tensor("ln_out.weight", &[d], &ln_out.weight)?;
            lw.write_f32_tensor("ln_out.bias", &[d], &ln_out.bias)?;
            lw.write_f32_tensor("head.weight", &[model_cfg.vocab_size, d], &head_fp32)?;
        }

        let fp_head_ref = Rwkv7EmbHead::from_f32(head_fp32.clone(), model_cfg.vocab_size, d);
        let (fp_val_loss, fp_ppl) =
            eval_hidden_streams_loss(&seqs_fp, &clean_seqs, &ln_out, &fp_head_ref, d, ptq_threads);
        drop(fp_head_ref);

        let head_packed = if cfg.lm_head_int8 {
            Rwkv7EmbHead::pack_int8(&head_fp32, model_cfg.vocab_size, d)
        } else {
            Rwkv7EmbHead::from_f32(head_fp32, model_cfg.vocab_size, d)
        };
        let (quant_val_loss, quant_ppl) =
            eval_hidden_streams_loss(&seqs_q, &clean_seqs, &ln_out, &head_packed, d, ptq_threads);

        snnp_writer.write_ln_out(&ln_out)?;
        snnp_writer.write_head(&head_packed)?;
        let _header = snnp_writer.finish()?;

        if let Some(lw) = latent_writer {
            lw.finish()?;
        }

        let output_bytes = fs::metadata(&cfg.output_path)
            .map_err(|e| format!("failed to stat output '{}': {e}", cfg.output_path.display()))?
            .len();
        let compression_ratio = if output_bytes > 0 {
            input_bytes as f32 / output_bytes as f32
        } else {
            0.0
        };

        let n_l = layer_reports.len().max(1) as f32;
        let avg_att_cos_sim = layer_reports.iter().map(|r| r.att_cos_sim).sum::<f32>() / n_l;
        let avg_ffn_cos_sim = layer_reports.iter().map(|r| r.ffn_cos_sim).sum::<f32>() / n_l;
        let avg_fire_rate = layer_reports.iter().map(|r| r.fire_rate).sum::<f32>() / n_l;
        let avg_w_zero = layer_reports.iter().map(|r| r.w_zero_ffn).sum::<f32>() / n_l;
        let avg_eff_ops = layer_reports.iter().map(|r| r.eff_ops).sum::<f32>() / n_l;

        let delta_ppl = quant_ppl - fp_ppl;
        let rel_delta_ppl_pct = if fp_ppl > 1e-8 {
            (delta_ppl / fp_ppl) * 100.0
        } else {
            0.0
        };

        let report = Rwkv7ConvertReport {
            input_path: cfg.input_path.display().to_string(),
            output_path: cfg.output_path.display().to_string(),
            n_layers: model_cfg.n_layers,
            d_model: model_cfg.d_model,
            d_ffn: model_cfg.d_ffn,
            head_size: model_cfg.head_size,
            n_heads: model_cfg.n_heads,
            vocab_size: model_cfg.vocab_size,
            quant_scope: cfg.quant_scope,
            spike_mode: cfg.spike_mode,
            smooth_alpha: cfg.smooth_alpha,
            hadamard_block_size: cfg.hadamard_block_size,
            fallback_cos_sim: cfg.fallback_cos_sim,
            lm_head_int8: cfg.lm_head_int8,
            calib_sequences: clean_seqs.len(),
            calib_tokens: total_tokens,
            input_bytes,
            output_bytes,
            compression_ratio,
            fallback_layers,
            avg_att_cos_sim,
            avg_ffn_cos_sim,
            avg_fire_rate,
            avg_w_zero,
            avg_eff_ops,
            fp_val_loss,
            fp_ppl,
            quant_val_loss,
            quant_ppl,
            delta_ppl,
            rel_delta_ppl_pct,
            elapsed_secs: t0.elapsed().as_secs_f64(),
            layers: layer_reports,
        };

        if let Some(dir) = &cfg.export_latent_ckpt {
            let meta_json = json!({
                "arch_kind": crate::rwkv7_format::SNNP_V3_ARCH_KIND,
                "config": model_cfg,
                "convert_config": cfg,
                "layer_quant_mask": report.layers,
            });
            write_pretty_json(&dir.join("config_rwkv7_convert.json"), &meta_json)?;
        }

        if let Some(report_path) = &cfg.report_path {
            write_pretty_json(report_path, &report)?;
        }

        Ok(report)
    }
}

fn validate_convert_config(cfg: &Rwkv7ConvertConfig) -> Result<(), String> {
    if !matches!(cfg.hadamard_block_size, 0 | 64 | 128) {
        return Err(format!(
            "invalid hadamard_block_size {} (expected 0, 64, or 128)",
            cfg.hadamard_block_size
        ));
    }
    if !cfg.smooth_alpha.is_finite() || !(0.0..=1.0).contains(&cfg.smooth_alpha) {
        return Err(format!(
            "invalid smooth_alpha {} (expected finite value in [0.0, 1.0])",
            cfg.smooth_alpha
        ));
    }
    if !cfg.fallback_cos_sim.is_finite() || !(-1.0..=1.0).contains(&cfg.fallback_cos_sim) {
        return Err(format!(
            "invalid fallback_cos_sim {} (expected finite value in [-1.0, 1.0])",
            cfg.fallback_cos_sim
        ));
    }
    if let Some((start, end)) = cfg.att_ternary_layers
        && start > end
    {
        return Err(format!(
            "invalid att_ternary_layers range {start}..{end} (start > end)"
        ));
    }
    Ok(())
}

fn write_pretty_json<T: Serialize>(path: &Path, value: &T) -> Result<(), String> {
    if let Some(parent) = path.parent()
        && !parent.as_os_str().is_empty()
    {
        fs::create_dir_all(parent)
            .map_err(|e| format!("failed to create directory '{}': {e}", parent.display()))?;
    }
    let bytes = serde_json::to_vec_pretty(value)
        .map_err(|e| format!("failed to serialize JSON for '{}': {e}", path.display()))?;
    let tmp = temp_sibling_path(path, "tmp");
    fs::write(&tmp, &bytes).map_err(|e| format!("failed to write '{}': {e}", tmp.display()))?;
    atomic_replace(&tmp, path)
}

fn apply_ln_seq(ln: &Rwkv7LayerNorm, x_seq: &[f32], d: usize) -> Vec<f32> {
    let mut out = vec![0.0_f32; x_seq.len()];
    for (src, dst) in x_seq.chunks_exact(d).zip(out.chunks_exact_mut(d)) {
        ln.forward_into(src, dst);
    }
    out
}

fn eval_hidden_streams_loss(
    hidden_seqs: &[Vec<f32>],
    token_seqs: &[Vec<usize>],
    ln_out: &Rwkv7LayerNorm,
    head: &Rwkv7EmbHead,
    d_model: usize,
    threads: usize,
) -> (f32, f32) {
    let mut positions: Vec<(usize, usize, usize)> = Vec::new();
    for (si, seq) in token_seqs.iter().enumerate() {
        if seq.len() < 2 {
            continue;
        }
        for t in 0..(seq.len() - 1) {
            positions.push((si, t, seq[t + 1]));
        }
    }
    if positions.is_empty() {
        return (0.0, 1.0);
    }

    let selected = subsample_token_indices(positions.len(), MAX_LOSS_EVAL_TOKENS);
    let vocab_size = head.rows();
    let n_threads = threads.max(1).min(selected.len());

    let total_nll: f64 = if n_threads <= 1 {
        let mut x_norm = vec![0.0_f32; d_model];
        let mut logits = vec![0.0_f32; vocab_size];
        let mut nll = 0.0_f64;
        for &pos_idx in &selected {
            let (si, t, target) = positions[pos_idx];
            let h = &hidden_seqs[si][t * d_model..(t + 1) * d_model];
            ln_out.forward_into(h, &mut x_norm);
            head.matvec(&x_norm, &mut logits);

            let max_l = logits
                .iter()
                .copied()
                .fold(f32::NEG_INFINITY, f32::max);
            let sum_exp: f64 = logits.iter().map(|&l| ((l - max_l) as f64).exp()).sum();
            let log_prob = (logits[target] - max_l) as f64 - sum_exp.ln();
            nll += -log_prob;
        }
        nll
    } else {
        let chunk = selected.len().div_ceil(n_threads);
        let mut partials = vec![0.0_f64; n_threads];
        let pos_ref = &positions;
        let sel_ref = &selected;
        std::thread::scope(|s| {
            for (tid, slot) in partials.iter_mut().enumerate() {
                let start = tid * chunk;
                if start >= sel_ref.len() {
                    continue;
                }
                let end = (start + chunk).min(sel_ref.len());
                let slice = &sel_ref[start..end];
                s.spawn(move || {
                    let mut x_norm = vec![0.0_f32; d_model];
                    let mut logits = vec![0.0_f32; vocab_size];
                    let mut nll = 0.0_f64;
                    for &pos_idx in slice {
                        let (si, t, target) = pos_ref[pos_idx];
                        let h = &hidden_seqs[si][t * d_model..(t + 1) * d_model];
                        ln_out.forward_into(h, &mut x_norm);
                        head.matvec(&x_norm, &mut logits);

                        let max_l = logits
                            .iter()
                            .copied()
                            .fold(f32::NEG_INFINITY, f32::max);
                        let sum_exp: f64 =
                            logits.iter().map(|&l| ((l - max_l) as f64).exp()).sum();
                        let log_prob = (logits[target] - max_l) as f64 - sum_exp.ln();
                        nll += -log_prob;
                    }
                    *slot = nll;
                });
            }
        });
        partials.into_iter().sum()
    };

    let avg_loss = (total_nll / (selected.len() as f64)) as f32;
    let ppl = avg_loss.min(80.0).exp();
    (avg_loss, ppl)
}

fn collect_att_shifted_inputs_from_ln1(
    layer: &Rwkv7LayerFp32,
    xs_ln1: &[f32],
    d: usize,
    x_ln1_all: &mut Vec<f32>,
    xr_all: &mut Vec<f32>,
    xk_all: &mut Vec<f32>,
    xv_all: &mut Vec<f32>,
) {
    let seq_len = xs_ln1.len() / d;
    let mut prev = vec![0.0_f32; d];
    let mut xr = vec![0.0_f32; d];
    let mut xk = vec![0.0_f32; d];
    let mut xv = vec![0.0_f32; d];

    for t in 0..seq_len {
        let x_norm = &xs_ln1[t * d..(t + 1) * d];
        x_ln1_all.extend_from_slice(x_norm);
        for j in 0..d {
            let delta = prev[j] - x_norm[j];
            xr[j] = x_norm[j] + delta * layer.x_r[j];
            xk[j] = x_norm[j] + delta * layer.x_k[j];
            xv[j] = x_norm[j] + delta * layer.x_v[j];
        }
        xr_all.extend_from_slice(&xr);
        xk_all.extend_from_slice(&xk);
        xv_all.extend_from_slice(&xv);
        prev.copy_from_slice(x_norm);
    }
}

fn collect_ffn_shifted_inputs_from_ln2(
    layer: &Rwkv7LayerFp32,
    xs_ln2: &[f32],
    d: usize,
    ffn_xk_all: &mut Vec<f32>,
) {
    let seq_len = xs_ln2.len() / d;
    let mut prev = vec![0.0_f32; d];
    let mut xk = vec![0.0_f32; d];

    for t in 0..seq_len {
        let x_norm = &xs_ln2[t * d..(t + 1) * d];
        for j in 0..d {
            xk[j] = x_norm[j] + (prev[j] - x_norm[j]) * layer.ffn_x_k[j];
        }
        ffn_xk_all.extend_from_slice(&xk);
        prev.copy_from_slice(x_norm);
    }
}

/// Runs the packed TimeMix sequence helper (`rwkv7_att_packed_seq`) across all calibration sequences.
#[allow(clippy::too_many_arguments, clippy::type_complexity)]
fn run_packed_att_all_seqs(
    layer_cal: &Rwkv7LayerFp32,
    cfg: &Rwkv7Config,
    att_r: &Rwkv7Linear,
    att_k: &Rwkv7Linear,
    att_v: &Rwkv7Linear,
    att_o: &Rwkv7Linear,
    seqs_q: &[Vec<f32>],
    v_first_in: &[Vec<Option<Vec<f32>>>],
    hadamard_block_size: usize,
    threads: usize,
) -> (Vec<Vec<f32>>, Vec<Vec<Option<Vec<f32>>>>, Vec<f32>) {
    let d = cfg.d_model;
    let dummy_packed = Rwkv7PackedLayer {
        ln0: None,
        ln1: layer_cal.ln1.clone(),
        ln2: layer_cal.ln2.clone(),
        ln_x: layer_cal.ln_x.clone(),
        x_r: layer_cal.x_r.clone(),
        x_w: layer_cal.x_w.clone(),
        x_k: layer_cal.x_k.clone(),
        x_v: layer_cal.x_v.clone(),
        x_a: layer_cal.x_a.clone(),
        x_g: layer_cal.x_g.clone(),
        w_lora: layer_cal.w_lora.clone(),
        a_lora: layer_cal.a_lora.clone(),
        v_lora: layer_cal.v_lora.clone(),
        g_lora: layer_cal.g_lora.clone(),
        k_k: layer_cal.k_k.clone(),
        k_a: layer_cal.k_a.clone(),
        r_k: layer_cal.r_k.clone(),
        att_r: att_r.clone(),
        att_k: att_k.clone(),
        att_v: att_v.clone(),
        att_o: att_o.clone(),
        ffn_x_k: Vec::new(),
        ffn_key: Rwkv7Linear::Int8(SymInt8Matrix {
            rows: 0,
            cols: 0,
            data: Vec::new(),
            row_scales: Vec::new(),
        }),
        ffn_value: Rwkv7Linear::Int8(SymInt8Matrix {
            rows: 0,
            cols: 0,
            data: Vec::new(),
            row_scales: Vec::new(),
        }),
        meta: LayerQuantMeta {
            layer: 0,
            att_quant: att_r.quant_kind(),
            ffn_quant: LayerQuantKind::Ternary2Bit,
            v_th: 0.0,
            out_scale: 1.0,
            hadamard_block_size,
        },
    };

    let n_seq = seqs_q.len();
    let n_threads = threads.max(1).min(n_seq.max(1));
    let parts: Vec<(Vec<f32>, Vec<Option<Vec<f32>>>)> = if n_threads <= 1 {
        seqs_q
            .iter()
            .enumerate()
            .map(|(si, x_seq)| {
                let xs_ln1 = apply_ln_seq(&dummy_packed.ln1, x_seq, d);
                let mut vf_seq = v_first_in[si].clone();
                let y_seq = rwkv7_att_packed_seq(&dummy_packed, cfg, &xs_ln1, &mut vf_seq);
                (y_seq, vf_seq)
            })
            .collect()
    } else {
        let chunk = n_seq.div_ceil(n_threads);
        let mut out: Vec<Option<(Vec<f32>, Vec<Option<Vec<f32>>>)>> =
            (0..n_seq).map(|_| None).collect();
        let dummy_ref = &dummy_packed;
        std::thread::scope(|s| {
            for (ci, out_chunk) in out.chunks_mut(chunk).enumerate() {
                let start = ci * chunk;
                s.spawn(move || {
                    for (off, slot) in out_chunk.iter_mut().enumerate() {
                        let si = start + off;
                        let xs_ln1 = apply_ln_seq(&dummy_ref.ln1, &seqs_q[si], d);
                        let mut vf_seq = v_first_in[si].clone();
                        let y_seq = rwkv7_att_packed_seq(dummy_ref, cfg, &xs_ln1, &mut vf_seq);
                        *slot = Some((y_seq, vf_seq));
                    }
                });
            }
        });
        out.into_iter().map(|o| o.expect("packed att part")).collect()
    };

    let mut y_seqs = Vec::with_capacity(n_seq);
    let mut vf_seqs = Vec::with_capacity(n_seq);
    let mut y_flat = Vec::new();
    for (y_seq, vf_seq) in parts {
        y_flat.extend_from_slice(&y_seq);
        y_seqs.push(y_seq);
        vf_seqs.push(vf_seq);
    }

    (y_seqs, vf_seqs, y_flat)
}

/// Collects pre-`W_o` TimeMix activations (already FWHT-rotated when `hadamard_block_size > 0`,
/// matching `rwkv7_att_packed_step`) using quantized `att_{r,k,v}` for `att_o` alt-min.
#[allow(clippy::too_many_arguments)]
fn collect_att_pre_o_activations(
    layer_cal: &Rwkv7LayerFp32,
    cfg: &Rwkv7Config,
    att_r: &Rwkv7Linear,
    att_k: &Rwkv7Linear,
    att_v: &Rwkv7Linear,
    seqs_q: &[Vec<f32>],
    v_first_in: &[Vec<Option<Vec<f32>>>],
    hadamard_block_size: usize,
    threads: usize,
) -> Vec<f32> {
    let d = cfg.d_model;
    let empty_i8 = || {
        Rwkv7Linear::Int8(SymInt8Matrix {
            rows: 0,
            cols: 0,
            data: Vec::new(),
            row_scales: Vec::new(),
        })
    };
    let dummy_packed = Rwkv7PackedLayer {
        ln0: None,
        ln1: layer_cal.ln1.clone(),
        ln2: layer_cal.ln2.clone(),
        ln_x: layer_cal.ln_x.clone(),
        x_r: layer_cal.x_r.clone(),
        x_w: layer_cal.x_w.clone(),
        x_k: layer_cal.x_k.clone(),
        x_v: layer_cal.x_v.clone(),
        x_a: layer_cal.x_a.clone(),
        x_g: layer_cal.x_g.clone(),
        w_lora: layer_cal.w_lora.clone(),
        a_lora: layer_cal.a_lora.clone(),
        v_lora: layer_cal.v_lora.clone(),
        g_lora: layer_cal.g_lora.clone(),
        k_k: layer_cal.k_k.clone(),
        k_a: layer_cal.k_a.clone(),
        r_k: layer_cal.r_k.clone(),
        att_r: att_r.clone(),
        att_k: att_k.clone(),
        att_v: att_v.clone(),
        att_o: empty_i8(),
        ffn_x_k: Vec::new(),
        ffn_key: empty_i8(),
        ffn_value: empty_i8(),
        meta: LayerQuantMeta {
            layer: 0,
            att_quant: att_r.quant_kind(),
            ffn_quant: LayerQuantKind::Ternary2Bit,
            v_th: 0.0,
            out_scale: 1.0,
            hadamard_block_size,
        },
    };

    let n_seq = seqs_q.len();
    let n_threads = threads.max(1).min(n_seq.max(1));
    let parts: Vec<Vec<f32>> = if n_threads <= 1 {
        seqs_q
            .iter()
            .enumerate()
            .map(|(si, x_seq)| {
                let xs_ln1 = apply_ln_seq(&dummy_packed.ln1, x_seq, d);
                let mut vf_seq = v_first_in[si].clone();
                rwkv7_att_packed_pre_o_seq(&dummy_packed, cfg, &xs_ln1, &mut vf_seq)
            })
            .collect()
    } else {
        let chunk = n_seq.div_ceil(n_threads);
        let mut out: Vec<Option<Vec<f32>>> = (0..n_seq).map(|_| None).collect();
        let dummy_ref = &dummy_packed;
        std::thread::scope(|s| {
            for (ci, out_chunk) in out.chunks_mut(chunk).enumerate() {
                let start = ci * chunk;
                s.spawn(move || {
                    for (off, slot) in out_chunk.iter_mut().enumerate() {
                        let si = start + off;
                        let xs_ln1 = apply_ln_seq(&dummy_ref.ln1, &seqs_q[si], d);
                        let mut vf_seq = v_first_in[si].clone();
                        *slot = Some(rwkv7_att_packed_pre_o_seq(
                            dummy_ref,
                            cfg,
                            &xs_ln1,
                            &mut vf_seq,
                        ));
                    }
                });
            }
        });
        out.into_iter().map(|o| o.expect("pre_o part")).collect()
    };

    let mut pre_o_flat = Vec::new();
    for p in parts {
        pre_o_flat.extend_from_slice(&p);
    }
    pre_o_flat
}

// ============================================================================
// Unit Tests
// ============================================================================

#[cfg(test)]
mod tests {
    use super::*;
    use crate::rwkv7_engine::Rwkv7InferenceEngine;
    use crate::rwkv7_format::{SNNP_MAGIC_V3, is_snnp_v3_file};
    use std::sync::atomic::{AtomicU64, Ordering};

    static TEST_TMP_COUNTER: AtomicU64 = AtomicU64::new(0);

    fn temp_test_dir(tag: &str) -> PathBuf {
        let id = TEST_TMP_COUNTER.fetch_add(1, Ordering::Relaxed);
        let dir = std::env::temp_dir().join(format!(
            "terspike_rwkv7_ptq_{}_{}_{}",
            std::process::id(),
            tag,
            id
        ));
        let _ = fs::remove_dir_all(&dir);
        fs::create_dir_all(&dir).expect("create temp test dir");
        dir
    }

    fn synthetic_calib_sequences() -> Vec<Vec<usize>> {
        vec![
            (0..24).map(|i| (i * 7 + 3) % 256).collect(),
            (0..24).map(|i| (i * 13 + 11) % 256).collect(),
            (0..24).map(|i| (i * 5 + 19) % 256).collect(),
        ]
    }

    #[test]
    fn test_f16_bf16_conversion_and_lazy_safetensors_config_detect() {
        // Exact IEEE 754 binary16 cases: 0.0, -0.0, 1.0, -2.0, 65504.0, subnormal 2^-24
        assert_eq!(f16_to_f32(0x0000), 0.0);
        assert!(f16_to_f32(0x8000).is_sign_negative() && f16_to_f32(0x8000) == 0.0);
        assert_eq!(f16_to_f32(0x3C00), 1.0);
        assert_eq!(f16_to_f32(0xC000), -2.0);
        assert_eq!(f16_to_f32(0x7BFF), 65504.0);
        assert!((f16_to_f32(0x0001) - 2.0_f32.powi(-24)).abs() < 1e-12);
        // BF16: 1.5 = 0x3FC0, -0.25 = 0xBE80
        assert_eq!(bf16_to_f32(0x3FC0), 1.5);
        assert_eq!(bf16_to_f32(0xBE80), -0.25);

        // Synthetic mini safetensors roundtrip + auto-detection
        let dir = temp_test_dir("lazy_st");
        let st_path = dir.join("mini.safetensors");
        let cfg_written =
            write_synthetic_mini_rwkv7_safetensors(&st_path, 42).expect("write mini safetensors");
        let mut reader = LazySafetensorsReader::open(&st_path).expect("open lazy safetensors");
        let cfg_detected = reader.detect_rwkv7_config().expect("detect config");
        assert_eq!(cfg_detected, cfg_written);
        assert_eq!(cfg_detected.n_layers, 2);
        assert_eq!(cfg_detected.d_model, 64);
        assert_eq!(cfg_detected.d_ffn, 128);
        assert_eq!(cfg_detected.n_heads, 2);
        assert_eq!(cfg_detected.head_size, 32);
        assert_eq!(cfg_detected.vocab_size, 256);

        let layer0 = reader
            .load_layer_fp32(0, &cfg_detected)
            .expect("load layer 0");
        assert_eq!(layer0.att_r.len(), 64 * 64);
        assert_eq!(layer0.ffn_key.len(), 128 * 64);

        // Also test mixed F16 + BF16 + F32 file decoding directly
        let mixed_path = dir.join("mixed.safetensors");
        let header = json!({
            "__metadata__": {"format": "pt"},
            "t_f32": {"dtype": "F32", "shape": [2], "data_offsets": [0, 8]},
            "t_f16": {"dtype": "F16", "shape": [2], "data_offsets": [8, 12]},
            "t_bf16": {"dtype": "BF16", "shape": [2], "data_offsets": [12, 16]},
        });
        let h_bytes = serde_json::to_vec(&header).unwrap();
        let mut raw = Vec::new();
        raw.extend_from_slice(&(h_bytes.len() as u64).to_le_bytes());
        raw.extend_from_slice(&h_bytes);
        raw.extend_from_slice(&1.25_f32.to_le_bytes());
        raw.extend_from_slice(&(-3.5_f32).to_le_bytes());
        raw.extend_from_slice(&0x3C00_u16.to_le_bytes()); // 1.0
        raw.extend_from_slice(&0xC000_u16.to_le_bytes()); // -2.0
        raw.extend_from_slice(&0x3FC0_u16.to_le_bytes()); // 1.5
        raw.extend_from_slice(&0xBE80_u16.to_le_bytes()); // -0.25
        fs::write(&mixed_path, &raw).unwrap();

        let mut mixed_r = LazySafetensorsReader::open(&mixed_path).unwrap();
        assert_eq!(mixed_r.load_tensor_f32("t_f32").unwrap().1, vec![1.25, -3.5]);
        assert_eq!(mixed_r.load_tensor_f32("t_f16").unwrap().1, vec![1.0, -2.0]);
        assert_eq!(
            mixed_r.load_tensor_f32("t_bf16").unwrap().1,
            vec![1.5, -0.25]
        );

        let _ = fs::remove_dir_all(&dir);
    }

    #[test]
    fn test_ptq_stage1_ffn_ternary_end_to_end() {
        let dir = temp_test_dir("stage1");
        let st_path = dir.join("mini.safetensors");
        let snnp_path = dir.join("mini_s1.snnp");
        let report_path = dir.join("report_s1.json");
        write_synthetic_mini_rwkv7_safetensors(&st_path, 101).unwrap();

        let cfg = Rwkv7ConvertConfig {
            input_path: st_path,
            output_path: snnp_path.clone(),
            report_path: Some(report_path.clone()),
            quant_scope: Rwkv7QuantScope::FfnTernary,
            spike_mode: Rwkv7SpikeMode::Isn2,
            smooth_alpha: 0.5,
            hadamard_block_size: 0,
            fallback_cos_sim: 0.96,
            ..Default::default()
        };

        let seqs = synthetic_calib_sequences();
        let report = Rwkv7Converter::convert_streaming(&cfg, &seqs).expect("stage1 convert");

        assert_eq!(report.layers.len(), 2);
        assert!(report.fallback_layers.is_empty());
        for l in &report.layers {
            assert_eq!(l.att_quant_applied, "int8");
            assert_eq!(l.ffn_quant_applied, "ternary_2bit");
            assert!(!l.fallback_triggered);
            assert!(l.att_cos_sim.is_finite() && l.att_cos_sim > 0.9);
        }
        assert!(report.fp_val_loss.is_finite() && report.quant_val_loss.is_finite());
        assert!(is_snnp_v3_file(&snnp_path));
        assert!(report_path.exists());

        // Verify magic bytes directly and load into inference engine with 0 NaNs.
        let magic = &fs::read(&snnp_path).unwrap()[..8];
        assert_eq!(magic, SNNP_MAGIC_V3);

        let engine = Rwkv7InferenceEngine::load(&snnp_path, 2).expect("load snnp v3");
        let mut state = engine.init_state();
        let (logits, metrics) = engine.forward_step(5, &mut state);
        assert_eq!(logits.len(), 256);
        assert!(logits.iter().all(|v| v.is_finite()));
        assert!(metrics.fire_rate.is_finite() && metrics.eff_ops.is_finite());

        let _ = fs::remove_dir_all(&dir);
    }

    #[test]
    fn test_ptq_stage2_full_ternary_strict_fallback() {
        let dir = temp_test_dir("stage2_fb");
        let st_path = dir.join("mini.safetensors");
        let snnp_path = dir.join("mini_s2_fb.snnp");
        write_synthetic_mini_rwkv7_safetensors(&st_path, 202).unwrap();

        let cfg = Rwkv7ConvertConfig {
            input_path: st_path,
            output_path: snnp_path.clone(),
            quant_scope: Rwkv7QuantScope::FullTernary,
            fallback_cos_sim: 0.9999,
            spike_mode: Rwkv7SpikeMode::Isn2,
            ..Default::default()
        };

        let seqs = synthetic_calib_sequences();
        let report = Rwkv7Converter::convert_streaming(&cfg, &seqs).expect("stage2 fb convert");

        assert!(
            !report.fallback_layers.is_empty(),
            "expected strict fallback_cos_sim=0.9999 to trigger automatic INT8 fallback"
        );
        for &fl in &report.fallback_layers {
            assert!(report.layers[fl].fallback_triggered);
            assert_eq!(report.layers[fl].att_quant_applied, "int8");
        }
        let engine = Rwkv7InferenceEngine::load(&snnp_path, 2).expect("load fallback snnp v3");
        for &fl in &report.fallback_layers {
            assert_eq!(engine.header().layer_quant_mask[fl].att_quant, LayerQuantKind::Int8);
        }

        let _ = fs::remove_dir_all(&dir);
    }

    #[test]
    fn test_ptq_stage1_beats_stage2_no_fallback_att_cos_sim() {
        let dir = temp_test_dir("s1_vs_s2");
        let st_path = dir.join("mini.safetensors");
        write_synthetic_mini_rwkv7_safetensors(&st_path, 303).unwrap();
        let seqs = synthetic_calib_sequences();

        let cfg_s1 = Rwkv7ConvertConfig {
            input_path: st_path.clone(),
            output_path: dir.join("s1.snnp"),
            quant_scope: Rwkv7QuantScope::FfnTernary,
            ..Default::default()
        };
        let cfg_s2_nofb = Rwkv7ConvertConfig {
            input_path: st_path,
            output_path: dir.join("s2_nofb.snnp"),
            quant_scope: Rwkv7QuantScope::FullTernary,
            fallback_cos_sim: 0.0,
            ..Default::default()
        };

        let r_s1 = Rwkv7Converter::convert_streaming(&cfg_s1, &seqs).unwrap();
        let r_s2 = Rwkv7Converter::convert_streaming(&cfg_s2_nofb, &seqs).unwrap();

        assert!(
            r_s1.avg_att_cos_sim > r_s2.avg_att_cos_sim,
            "expected Stage 1 avg_att_cos_sim ({}) > Stage 2 no-fallback ({})",
            r_s1.avg_att_cos_sim,
            r_s2.avg_att_cos_sim
        );

        let _ = fs::remove_dir_all(&dir);
    }

    #[test]
    fn test_ptq_smoothquant_hadamard_and_export_latent_ckpt() {
        let dir = temp_test_dir("smooth_had_latent");
        let st_path = dir.join("mini.safetensors");
        let latent_dir = dir.join("latent_ckpt");
        write_synthetic_mini_rwkv7_safetensors(&st_path, 404).unwrap();
        let seqs = synthetic_calib_sequences();

        // 1) Direct SmoothQuant verification on a synthetic outlier-heavy channel matrix
        let rows = 32;
        let cols = 32;
        let n_tok = 16;
        let mut x = vec![0.1_f32; n_tok * cols];
        let mut w = vec![0.05_f32; rows * cols];
        for t in 0..n_tok {
            for c in 0..cols {
                let sign = if (t + c) % 2 == 0 { 1.0 } else { -1.0 };
                x[t * cols + c] = sign * if c == 0 { 50.0 } else { 0.2 };
            }
        }
        for r in 0..rows {
            for c in 0..cols {
                let sign = if (r * 3 + c) % 2 == 0 { 1.0 } else { -1.0 };
                w[r * cols + c] = sign * if c == 0 { 0.01 } else { 0.25 };
            }
        }
        let y_ref = matmul_nt_parallel(&x, &w, n_tok, rows, cols, 1);

        // No SmoothQuant (alpha=0)
        let (wq0, g0, _) = quantize_ternary_alt_min(&w, rows, cols, &x, Some(&y_ref), 5, 1);
        let w0_deq: Vec<f32> = wq0.iter().map(|&q| q as f32 * g0).collect();
        let y0 = matmul_nt_parallel(&x, &w0_deq, n_tok, rows, cols, 1);
        let cos0 = cosine_similarity(&y_ref, &y0);

        // SmoothQuant (alpha=0.5)
        let scales = compute_smoothquant_scales(&x, cols, &[(&w, rows)], 0.5);
        let mut x_s = x.clone();
        let mut w_s = w.clone();
        div_activations_by_scales_in_place(&mut x_s, cols, &scales);
        scale_weight_columns_in_place(&mut w_s, rows, cols, &scales);
        let (wq1, g1, _) = quantize_ternary_alt_min(&w_s, rows, cols, &x_s, Some(&y_ref), 5, 1);
        let w1_deq: Vec<f32> = wq1.iter().map(|&q| q as f32 * g1).collect();
        let y1 = matmul_nt_parallel(&x_s, &w1_deq, n_tok, rows, cols, 1);
        let cos1 = cosine_similarity(&y_ref, &y1);
        assert!(
            cos1 >= cos0,
            "SmoothQuant should improve or match cosine sim on outlier channel: cos1={cos1} vs cos0={cos0}"
        );

        // 2) Full pipeline with SmoothQuant (0.5) + Hadamard (64) + --export-latent-ckpt
        let snnp_had = dir.join("mini_had64.snnp");
        let cfg_had = Rwkv7ConvertConfig {
            input_path: st_path.clone(),
            output_path: snnp_had.clone(),
            export_latent_ckpt: Some(latent_dir.clone()),
            quant_scope: Rwkv7QuantScope::FfnTernary,
            smooth_alpha: 0.5,
            hadamard_block_size: 64,
            ..Default::default()
        };
        let r_had = Rwkv7Converter::convert_streaming(&cfg_had, &seqs).expect("had64 convert");
        assert_eq!(r_had.hadamard_block_size, 64);
        assert!(r_had.fp_val_loss.is_finite() && r_had.quant_val_loss.is_finite());

        // Verify exported latent checkpoint files exist and are valid safetensors + JSON
        let latent_st = latent_dir.join("rwkv7_latent.safetensors");
        let latent_cfg = latent_dir.join("config_rwkv7_convert.json");
        assert!(latent_st.exists());
        assert!(latent_cfg.exists());
        let latent_reader = LazySafetensorsReader::open(&latent_st).expect("open latent st");
        let detected = latent_reader.detect_rwkv7_config().expect("detect latent cfg");
        assert_eq!(detected.n_layers, 2);
        assert_eq!(detected.d_model, 64);

        // Verify Hadamard SNNP0003 runs cleanly in inference engine
        let engine = Rwkv7InferenceEngine::load(&snnp_had, 2).expect("load had64 snnp");
        assert_eq!(engine.header().hadamard_block_size, 64);
        let (loss, ppl, metrics) = engine.eval_sequence_loss(&seqs[0]);
        assert!(loss.is_finite() && ppl.is_finite() && metrics.fire_rate.is_finite());

        // 3) Also compare SmoothQuant alpha=0.0 run cleanly
        let cfg_nosmooth = Rwkv7ConvertConfig {
            input_path: st_path,
            output_path: dir.join("mini_nosmooth.snnp"),
            quant_scope: Rwkv7QuantScope::FfnTernary,
            smooth_alpha: 0.0,
            hadamard_block_size: 0,
            ..Default::default()
        };
        let r_nosmooth = Rwkv7Converter::convert_streaming(&cfg_nosmooth, &seqs).unwrap();
        assert!(r_nosmooth.quant_val_loss.is_finite());

        let _ = fs::remove_dir_all(&dir);
    }

    #[test]
    fn test_ptq_hybrid_scope_spike_modes_and_large_scale_config_detect() {
        let dir = temp_test_dir("hybrid_modes_scale");

        // 1) Verify standalone write_safetensors_f32 roundtrip
        let st_standalone = dir.join("standalone.safetensors");
        let a_data = vec![1.0_f32, -2.5, 3.25, 0.0];
        let b_data = vec![4.0_f32, 5.0];
        write_safetensors_f32(
            &st_standalone,
            &[("a", &[2, 2], &a_data), ("b", &[2], &b_data)],
        )
        .expect("write_safetensors_f32");
        let mut r_st = LazySafetensorsReader::open(&st_standalone).unwrap();
        let (sa, da) = r_st.load_tensor_f32("a").unwrap();
        let (sb, db) = r_st.load_tensor_f32("b").unwrap();
        assert_eq!(sa, vec![2, 2]);
        assert_eq!(da, a_data);
        assert_eq!(sb, vec![2]);
        assert_eq!(db, b_data);

        // 2) Verify header-only config auto-detection for 2.9B and 7.2B shapes
        for (tag, n_layers, d_model, d_ffn, n_heads, head_size, vocab_size) in [
            ("2.9B", 32usize, 2560usize, 10240usize, 40usize, 64usize, 65536usize),
            ("7.2B", 32usize, 4096usize, 16384usize, 64usize, 64usize, 65536usize),
        ] {
            let p = dir.join(format!("mock_{tag}.safetensors"));
            let mut h = Map::new();
            h.insert(
                "emb.weight".to_string(),
                json!({"dtype": "BF16", "shape": [vocab_size, d_model], "data_offsets": [0, 0]}),
            );
            h.insert(
                "blocks.0.att.receptance.weight".to_string(),
                json!({"dtype": "BF16", "shape": [d_model, d_model], "data_offsets": [0, 0]}),
            );
            h.insert(
                "blocks.0.att.r_k".to_string(),
                json!({"dtype": "BF16", "shape": [n_heads, head_size], "data_offsets": [0, 0]}),
            );
            h.insert(
                "blocks.0.ffn.key.weight".to_string(),
                json!({"dtype": "BF16", "shape": [d_ffn, d_model], "data_offsets": [0, 0]}),
            );
            h.insert(
                format!("blocks.{}.ffn.value.weight", n_layers - 1),
                json!({"dtype": "BF16", "shape": [d_model, d_ffn], "data_offsets": [0, 0]}),
            );
            let h_bytes = serde_json::to_vec(&Value::Object(h)).unwrap();
            let mut buf = Vec::new();
            buf.extend_from_slice(&(h_bytes.len() as u64).to_le_bytes());
            buf.extend_from_slice(&h_bytes);
            fs::write(&p, &buf).unwrap();

            let reader = LazySafetensorsReader::open(&p).unwrap();
            let det = reader.detect_rwkv7_config().unwrap();
            assert_eq!(det.n_layers, n_layers);
            assert_eq!(det.d_model, d_model);
            assert_eq!(det.d_ffn, d_ffn);
            assert_eq!(det.n_heads, n_heads);
            assert_eq!(det.head_size, head_size);
            assert_eq!(det.vocab_size, vocab_size);
        }

        // 3) Hybrid scope (`att_ternary_layers = Some((1, 2))`, fallback disabled) + Bipolar & Relu2
        let st_path = dir.join("mini.safetensors");
        write_synthetic_mini_rwkv7_safetensors(&st_path, 505).unwrap();
        let seqs = synthetic_calib_sequences();

        let cfg_hyb = Rwkv7ConvertConfig {
            input_path: st_path.clone(),
            output_path: dir.join("mini_hybrid.snnp"),
            quant_scope: Rwkv7QuantScope::Hybrid,
            att_ternary_layers: Some((1, 2)),
            fallback_cos_sim: 0.0,
            spike_mode: Rwkv7SpikeMode::Bipolar,
            ..Default::default()
        };
        let r_hyb = Rwkv7Converter::convert_streaming(&cfg_hyb, &seqs).expect("hybrid convert");
        assert_eq!(r_hyb.layers[0].att_quant_applied, "int8");
        assert!(!r_hyb.layers[0].fallback_triggered);
        assert_eq!(r_hyb.layers[1].att_quant_applied, "ternary_2bit");
        assert!(!r_hyb.layers[1].fallback_triggered);

        let eng_hyb = Rwkv7InferenceEngine::load(&cfg_hyb.output_path, 2).unwrap();
        let (loss_b, ppl_b, _) = eng_hyb.eval_sequence_loss(&seqs[0]);
        assert!(loss_b.is_finite() && ppl_b.is_finite());

        let cfg_relu2 = Rwkv7ConvertConfig {
            input_path: st_path,
            output_path: dir.join("mini_relu2.snnp"),
            quant_scope: Rwkv7QuantScope::FfnTernary,
            spike_mode: Rwkv7SpikeMode::Relu2,
            lm_head_int8: false,
            ..Default::default()
        };
        let r_relu2 = Rwkv7Converter::convert_streaming(&cfg_relu2, &seqs).expect("relu2 convert");
        assert_eq!(r_relu2.layers[0].v_th, 0.0);
        assert!(!r_relu2.lm_head_int8);
        let eng_relu2 = Rwkv7InferenceEngine::load(&cfg_relu2.output_path, 2).unwrap();
        let (loss_r, ppl_r, _) = eng_relu2.eval_sequence_loss(&seqs[0]);
        assert!(loss_r.is_finite() && ppl_r.is_finite());

        let _ = fs::remove_dir_all(&dir);
    }
}
