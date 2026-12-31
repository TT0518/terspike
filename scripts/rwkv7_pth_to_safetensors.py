#!/usr/bin/env python3
"""Convert official RWKV-7 (.pth) checkpoints into normalized .safetensors files.

Features:
- Key normalization (`blocks.{l}.att.*`, `blocks.{l}.ffn.*`, `emb.weight`,
  `ln_out.*`, `head.weight`), stripping wrapper prefixes (`model.`, `module.`,
  `_orig_mod.`) and squeezing singleton broadcast dims `(1, 1, C)` -> `(C,)` on
  1D vector parameters while preserving 2D `r_k` (`[n_heads, head_size]`) and
  all linear / LoRA matrices.
- Architecture & shape/dtype validation (`n_layers`, `d_model`, `d_ffn`,
  `head_size`, `n_heads`, `vocab_size`).
- Memory-conscious streaming `.safetensors` writer (zero external `safetensors`
  package required; atomic `.tmp` -> `os.replace` write).
- Built-in `--self-test` verifying both PyTorch `.pth` (when `torch` is
  installed) and pure-Python fallback `.pth` archives end-to-end with
  bit-for-bit tensor parity.

Usage:
  python scripts/rwkv7_pth_to_safetensors.py --input rwkv7.pth --output rwkv7.safetensors
  python scripts/rwkv7_pth_to_safetensors.py --self-test
"""

from __future__ import annotations

import argparse
import json
import os
import re
import struct
import sys
import tempfile
import zipfile
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional, Tuple

import numpy as np

# Canonical 1D vector suffixes in RWKV-7 that official BlinkDL checkpoints often
# store as (1, 1, d_model) or (1, d_model).
_VECTOR_1D_SUFFIXES = frozenset(
    {
        "ln0.weight",
        "ln0.bias",
        "ln1.weight",
        "ln1.bias",
        "ln2.weight",
        "ln2.bias",
        "ln_out.weight",
        "ln_out.bias",
        "att.x_r",
        "att.x_w",
        "att.x_k",
        "att.x_v",
        "att.x_a",
        "att.x_g",
        "att.w0",
        "att.a0",
        "att.v0",
        "att.k_k",
        "att.k_a",
        "att.ln_x.weight",
        "att.ln_x.bias",
        "ffn.x_k",
    }
)

# Common key aliases -> canonical RWKV-7 sub-key
_SUBKEY_ALIASES = {
    "att.r.weight": "att.receptance.weight",
    "att.k.weight": "att.key.weight",
    "att.v.weight": "att.value.weight",
    "att.o.weight": "att.output.weight",
    "ffn.k.weight": "ffn.key.weight",
    "ffn.v.weight": "ffn.value.weight",
    "att.time_maa_r": "att.x_r",
    "att.time_maa_w": "att.x_w",
    "att.time_maa_k": "att.x_k",
    "att.time_maa_v": "att.x_v",
    "att.time_maa_a": "att.x_a",
    "att.time_maa_g": "att.x_g",
    "ffn.time_maa_k": "ffn.x_k",
}

_BLOCK_RE = re.compile(r"^blocks\.(\d+)\.(.+)$")

_DTYPE_ELEM_BYTES = {
    "F32": 4,
    "F16": 2,
    "BF16": 2,
}

# Sentinel filename inside fallback pure-Python .pth zip archives (no torch).
_FALLBACK_MANIFEST = "terspike_rwkv7_fallback_manifest.json"


@dataclass
class Rwkv7Meta:
    n_layers: int
    d_model: int
    d_ffn: int
    head_size: int
    n_heads: int
    vocab_size: int


@dataclass
class TensorDescriptor:
    name: str
    dtype: str  # "F32", "F16", "BF16"
    shape: Tuple[int, ...]
    nbytes: int
    read_bytes: Callable[[], bytes]


def _f32_to_bf16_bytes(arr: np.ndarray) -> bytes:
    """Convert contiguous float32 ndarray to little-endian BF16 raw bytes (RNE)."""
    f32 = np.ascontiguousarray(arr, dtype="<f4")
    u32 = f32.view("<u4")
    # Round-to-nearest-even (handles NaN cleanly by preserving quiet NaN bits)
    rounding_bias = np.uint32(0x7FFF) + ((u32 >> np.uint32(16)) & np.uint32(1))
    bf16 = ((u32 + rounding_bias) >> np.uint32(16)).astype("<u2")
    return bf16.tobytes()


def _bf16_bytes_to_f32(raw: bytes, shape: Tuple[int, ...]) -> np.ndarray:
    """Convert little-endian BF16 raw bytes to float32 ndarray."""
    u16 = np.frombuffer(raw, dtype="<u2")
    u32 = u16.astype("<u4") << np.uint32(16)
    return u32.view("<f4").reshape(shape).copy()


def _convert_bytes_dtype(
    raw: bytes, src_dtype: str, dst_dtype: str, shape: Tuple[int, ...]
) -> bytes:
    """Convert raw tensor bytes between F32, F16, and BF16."""
    if src_dtype == dst_dtype:
        return raw
    if src_dtype == "F32":
        f32 = np.frombuffer(raw, dtype="<f4").reshape(shape)
    elif src_dtype == "F16":
        f32 = np.frombuffer(raw, dtype="<f2").reshape(shape).astype("<f4")
    elif src_dtype == "BF16":
        f32 = _bf16_bytes_to_f32(raw, shape)
    else:
        raise ValueError(f"Unsupported source dtype: {src_dtype}")

    if dst_dtype == "F32":
        return np.ascontiguousarray(f32, dtype="<f4").tobytes()
    if dst_dtype == "F16":
        return np.ascontiguousarray(f32, dtype="<f2").tobytes()
    if dst_dtype == "BF16":
        return _f32_to_bf16_bytes(f32)
    raise ValueError(f"Unsupported target dtype: {dst_dtype}")


def normalize_key(raw_key: str) -> str:
    """Normalize wrapper prefixes and RWKV-7 alias names."""
    key = raw_key
    changed = True
    while changed:
        changed = False
        for prefix in ("_orig_mod.", "module.", "model."):
            if key.startswith(prefix):
                key = key[len(prefix) :]
                changed = True

    if key in ("embed.weight", "wte.weight"):
        return "emb.weight"
    if key in ("lm_head.weight",):
        return "head.weight"

    m = _BLOCK_RE.match(key)
    if m:
        layer_idx, rest = m.group(1), m.group(2)
        rest = _SUBKEY_ALIASES.get(rest, rest)
        return f"blocks.{layer_idx}.{rest}"
    return key


def normalize_shape(key: str, shape: Tuple[int, ...]) -> Tuple[int, ...]:
    """Squeeze singleton broadcast dims on known 1D RWKV-7 vector parameters."""
    m = _BLOCK_RE.match(key)
    suffix = m.group(2) if m else key
    if suffix in _VECTOR_1D_SUFFIXES:
        # e.g. (1, 1, d_model) or (1, d_model) -> (d_model,)
        if len(shape) > 1 and all(d == 1 for d in shape[:-1]):
            return (shape[-1],)
        if len(shape) == 2 and shape[1] == 1:
            return (shape[0],)
    return shape


def _expected_target_dtype(src_dtype: str, requested_dtype: str) -> str:
    if requested_dtype == "auto":
        return src_dtype
    mapping = {"f32": "F32", "f16": "F16", "bf16": "BF16"}
    if requested_dtype not in mapping:
        raise ValueError(f"Invalid --dtype '{requested_dtype}' (expected auto|f32|f16|bf16)")
    return mapping[requested_dtype]


def _load_fallback_zip_descriptors(
    pth_path: Path, target_dtype: str
) -> List[TensorDescriptor]:
    """Load a pure-Python fallback .pth zip archive (used when torch is absent)."""
    if not zipfile.is_zipfile(pth_path):
        raise RuntimeError(
            f"PyTorch is not installed and '{pth_path}' is not a fallback zip archive. "
            "Install PyTorch (`pip install torch`) to load standard .pth checkpoints."
        )
    with zipfile.ZipFile(pth_path, "r") as zf:
        if _FALLBACK_MANIFEST not in zf.namelist():
            raise RuntimeError(
                f"PyTorch is not installed and '{pth_path}' is a torch zip checkpoint "
                f"without '{_FALLBACK_MANIFEST}'. Install PyTorch to convert it."
            )
        manifest = json.loads(zf.read(_FALLBACK_MANIFEST).decode("utf-8"))

    descriptors: List[TensorDescriptor] = []
    for entry in manifest["tensors"]:
        norm_name = normalize_key(entry["name"])
        src_dtype = entry["dtype"]
        dst_dtype = _expected_target_dtype(src_dtype, target_dtype)
        raw_shape = tuple(int(d) for d in entry["shape"])
        norm_shape = normalize_shape(norm_name, raw_shape)
        member = entry["member"]
        numel = int(np.prod(norm_shape)) if norm_shape else 1
        nbytes = numel * _DTYPE_ELEM_BYTES[dst_dtype]

        def _make_reader(
            p: Path = pth_path,
            mem: str = member,
            sd: str = src_dtype,
            dd: str = dst_dtype,
            sh: Tuple[int, ...] = norm_shape,
        ) -> bytes:
            with zipfile.ZipFile(p, "r") as zf_local:
                raw = zf_local.read(mem)
            return _convert_bytes_dtype(raw, sd, dd, sh)

        descriptors.append(
            TensorDescriptor(
                name=norm_name,
                dtype=dst_dtype,
                shape=norm_shape,
                nbytes=nbytes,
                read_bytes=_make_reader,
            )
        )
    return descriptors


def _load_torch_descriptors(
    pth_path: Path, target_dtype: str, *, force_fallback: bool = False
) -> List[TensorDescriptor]:
    """Load tensors from a PyTorch `.pth` checkpoint (or fallback archive)."""
    if force_fallback:
        return _load_fallback_zip_descriptors(pth_path, target_dtype)

    # Check if this is explicitly a fallback archive first
    if zipfile.is_zipfile(pth_path):
        with zipfile.ZipFile(pth_path, "r") as zf:
            if _FALLBACK_MANIFEST in zf.namelist():
                return _load_fallback_zip_descriptors(pth_path, target_dtype)

    try:
        import torch  # type: ignore
    except ImportError:
        return _load_fallback_zip_descriptors(pth_path, target_dtype)

    # Load on CPU with mmap=True when supported to avoid duplicating tensor memory.
    load_kwargs: Dict[str, Any] = {"map_location": "cpu", "weights_only": True}
    try:
        state = torch.load(str(pth_path), mmap=True, **load_kwargs)
    except TypeError:
        # Older torch without mmap or weights_only
        try:
            state = torch.load(str(pth_path), map_location="cpu", weights_only=True)
        except TypeError:
            state = torch.load(str(pth_path), map_location="cpu")
    except Exception:
        # Some official checkpoints wrap dicts or need weights_only=False
        state = torch.load(str(pth_path), map_location="cpu", weights_only=False)

    if isinstance(state, dict):
        for container_key in ("state_dict", "model", "model_state_dict"):
            if container_key in state and isinstance(state[container_key], dict):
                state = state[container_key]
                break
    else:
        raise ValueError(f"Expected dict state_dict in '{pth_path}', got {type(state).__name__}")

    torch_dtype_map = {
        torch.float32: "F32",
        torch.float16: "F16",
        torch.bfloat16: "BF16",
        torch.float64: "F32",
    }

    descriptors: List[TensorDescriptor] = []
    for raw_key, tensor in state.items():
        if not isinstance(tensor, torch.Tensor):
            continue
        if tensor.dtype not in torch_dtype_map:
            raise ValueError(
                f"Unsupported tensor dtype '{tensor.dtype}' for key '{raw_key}'"
            )
        norm_name = normalize_key(str(raw_key))
        src_dtype = torch_dtype_map[tensor.dtype]
        dst_dtype = _expected_target_dtype(src_dtype, target_dtype)
        norm_shape = normalize_shape(norm_name, tuple(int(d) for d in tensor.shape))
        numel = int(tensor.numel())
        nbytes = numel * _DTYPE_ELEM_BYTES[dst_dtype]

        def _make_torch_reader(t: Any = tensor, dd: str = dst_dtype) -> bytes:
            tc = t.detach().cpu()
            if dd == "F32":
                tc = tc.to(dtype=torch.float32).contiguous()
                return tc.numpy().astype("<f4", copy=False).tobytes()
            if dd == "F16":
                tc = tc.to(dtype=torch.float16).contiguous()
                return tc.numpy().astype("<f2", copy=False).tobytes()
            if dd == "BF16":
                tc = tc.to(dtype=torch.bfloat16).contiguous()
                # View raw 16-bit payload without lossy float cast
                return tc.view(torch.int16).numpy().view("<u2").tobytes()
            raise ValueError(f"Unsupported target dtype: {dd}")

        descriptors.append(
            TensorDescriptor(
                name=norm_name,
                dtype=dst_dtype,
                shape=norm_shape,
                nbytes=nbytes,
                read_bytes=_make_torch_reader,
            )
        )
    return descriptors


def validate_rwkv7_tensors(
    descriptors: List[TensorDescriptor], *, strict: bool = True
) -> Rwkv7Meta:
    """Infer & validate RWKV-7 architecture dimensions, keys, shapes, and dtypes."""
    by_name: Dict[str, TensorDescriptor] = {}
    for desc in descriptors:
        if desc.name in by_name:
            raise ValueError(f"Duplicate normalized tensor key: '{desc.name}'")
        by_name[desc.name] = desc

    for required in ("emb.weight", "ln_out.weight", "ln_out.bias", "head.weight"):
        if required not in by_name:
            raise ValueError(f"Missing required RWKV-7 tensor: '{required}'")

    emb = by_name["emb.weight"]
    head = by_name["head.weight"]
    if len(emb.shape) != 2:
        raise ValueError(f"emb.weight must be 2D [vocab_size, d_model], got {emb.shape}")
    vocab_size, d_model = emb.shape
    if head.shape != (vocab_size, d_model):
        raise ValueError(
            f"head.weight shape {head.shape} does not match emb.weight {(vocab_size, d_model)}"
        )
    if by_name["ln_out.weight"].shape != (d_model,) or by_name["ln_out.bias"].shape != (d_model,):
        raise ValueError(
            f"ln_out weight/bias must have shape ({d_model},), got "
            f"{by_name['ln_out.weight'].shape} / {by_name['ln_out.bias'].shape}"
        )

    layer_indices = set()
    for name in by_name:
        m = _BLOCK_RE.match(name)
        if m:
            layer_indices.add(int(m.group(1)))
    if not layer_indices:
        raise ValueError("No `blocks.{l}.*` layers found in checkpoint")

    n_layers = max(layer_indices) + 1
    expected_layers = set(range(n_layers))
    if layer_indices != expected_layers:
        missing = sorted(expected_layers - layer_indices)
        raise ValueError(f"Non-contiguous block indices; missing layers: {missing}")

    # Infer d_ffn, n_heads, head_size from layer 0
    k0_name = "blocks.0.ffn.key.weight"
    if k0_name not in by_name or len(by_name[k0_name].shape) != 2:
        raise ValueError(f"Missing or non-2D '{k0_name}'")
    d_ffn, k0_in = by_name[k0_name].shape
    if k0_in != d_model:
        raise ValueError(f"'{k0_name}' input dim {k0_in} != d_model {d_model}")

    rk0_name = "blocks.0.att.r_k"
    if rk0_name not in by_name:
        raise ValueError(f"Missing '{rk0_name}' (required to infer n_heads & head_size)")
    rk0_shape = by_name[rk0_name].shape
    if len(rk0_shape) == 2:
        n_heads, head_size = rk0_shape
    elif len(rk0_shape) == 1 and rk0_shape[0] == d_model:
        # Fallback if r_k was flattened; infer standard 64 or divide evenly
        head_size = 64 if d_model % 64 == 0 else (32 if d_model % 32 == 0 else d_model)
        n_heads = d_model // head_size
    else:
        raise ValueError(
            f"'{rk0_name}' must be 2D [n_heads, head_size] (or 1D [d_model]), got {rk0_shape}"
        )
    if n_heads * head_size != d_model:
        raise ValueError(
            f"n_heads ({n_heads}) * head_size ({head_size}) != d_model ({d_model})"
        )

    # Validate every block
    for l in range(n_layers):
        p = f"blocks.{l}"
        required_1d = [
            f"{p}.ln1.weight",
            f"{p}.ln1.bias",
            f"{p}.ln2.weight",
            f"{p}.ln2.bias",
            f"{p}.att.x_r",
            f"{p}.att.x_w",
            f"{p}.att.x_k",
            f"{p}.att.x_v",
            f"{p}.att.x_a",
            f"{p}.att.x_g",
            f"{p}.att.w0",
            f"{p}.att.a0",
            f"{p}.att.k_k",
            f"{p}.att.k_a",
            f"{p}.att.ln_x.weight",
            f"{p}.att.ln_x.bias",
            f"{p}.ffn.x_k",
        ]
        if l > 0:
            required_1d.append(f"{p}.att.v0")
        for key in required_1d:
            if key not in by_name:
                raise ValueError(f"Missing required tensor '{key}'")
            if by_name[key].shape != (d_model,):
                raise ValueError(
                    f"Tensor '{key}' expected shape ({d_model},), got {by_name[key].shape}"
                )

        # Optional layer-0 pre-norm ln0
        for opt_ln0 in (f"{p}.ln0.weight", f"{p}.ln0.bias"):
            if opt_ln0 in by_name and by_name[opt_ln0].shape != (d_model,):
                raise ValueError(
                    f"Tensor '{opt_ln0}' expected shape ({d_model},), got {by_name[opt_ln0].shape}"
                )

        # Attention 2D linear projections
        for proj in ("receptance", "key", "value", "output"):
            key = f"{p}.att.{proj}.weight"
            if key not in by_name:
                raise ValueError(f"Missing required tensor '{key}'")
            if by_name[key].shape != (d_model, d_model):
                raise ValueError(
                    f"Tensor '{key}' expected shape ({d_model}, {d_model}), got {by_name[key].shape}"
                )

        # r_k shape
        rk_key = f"{p}.att.r_k"
        if rk_key not in by_name:
            raise ValueError(f"Missing required tensor '{rk_key}'")
        if by_name[rk_key].shape not in ((n_heads, head_size), (d_model,)):
            raise ValueError(
                f"Tensor '{rk_key}' expected shape ({n_heads}, {head_size}), got {by_name[rk_key].shape}"
            )

        # LoRA pairs: (w1, w2), (a1, a2), (g1, g2), and (v1, v2) for l > 0
        lora_pairs = [("w1", "w2"), ("a1", "a2"), ("g1", "g2")]
        if l > 0:
            lora_pairs.append(("v1", "v2"))
        for k1, k2 in lora_pairs:
            n1, n2 = f"{p}.att.{k1}", f"{p}.att.{k2}"
            if n1 not in by_name or n2 not in by_name:
                raise ValueError(f"Missing required LoRA tensors '{n1}' / '{n2}'")
            s1, s2 = by_name[n1].shape, by_name[n2].shape
            if len(s1) != 2 or len(s2) != 2 or s1[0] != d_model or s2[1] != d_model or s1[1] != s2[0]:
                raise ValueError(
                    f"Invalid LoRA shapes for '{n1}' {s1} and '{n2}' {s2} (expected [d_model, r] & [r, d_model])"
                )

        # FFN projections
        fk = f"{p}.ffn.key.weight"
        fv = f"{p}.ffn.value.weight"
        if fk not in by_name or fv not in by_name:
            raise ValueError(f"Missing required FFN tensors '{fk}' / '{fv}'")
        if by_name[fk].shape != (d_ffn, d_model):
            raise ValueError(f"Tensor '{fk}' expected ({d_ffn}, {d_model}), got {by_name[fk].shape}")
        if by_name[fv].shape != (d_model, d_ffn):
            raise ValueError(f"Tensor '{fv}' expected ({d_model}, {d_ffn}), got {by_name[fv].shape}")

    if strict:
        # Validate every tensor has a supported safetensors float dtype
        for desc in descriptors:
            if desc.dtype not in _DTYPE_ELEM_BYTES:
                raise ValueError(f"Unsupported safetensors dtype '{desc.dtype}' on '{desc.name}'")

    return Rwkv7Meta(
        n_layers=n_layers,
        d_model=d_model,
        d_ffn=d_ffn,
        head_size=head_size,
        n_heads=n_heads,
        vocab_size=vocab_size,
    )


def write_safetensors_streaming(
    output_path: Path,
    descriptors: List[TensorDescriptor],
    meta: Rwkv7Meta,
) -> int:
    """Stream tensors sequentially into an atomic `.safetensors` file.

    Returns total bytes written.
    """
    sorted_descs = sorted(descriptors, key=lambda d: d.name)
    header: Dict[str, Any] = {
        "__metadata__": {
            "format": "pt",
            "arch": "rwkv7",
            "n_layers": str(meta.n_layers),
            "d_model": str(meta.d_model),
            "d_ffn": str(meta.d_ffn),
            "head_size": str(meta.head_size),
            "n_heads": str(meta.n_heads),
            "vocab_size": str(meta.vocab_size),
        }
    }

    offset = 0
    for desc in sorted_descs:
        end = offset + desc.nbytes
        header[desc.name] = {
            "dtype": desc.dtype,
            "shape": list(desc.shape),
            "data_offsets": [offset, end],
        }
        offset = end

    header_bytes = json.dumps(header, separators=(",", ":")).encode("utf-8")
    # Pad header with spaces to 8-byte alignment (safetensors convention)
    pad = (8 - (len(header_bytes) % 8)) % 8
    if pad:
        header_bytes += b" " * pad

    output_path.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = output_path.with_suffix(output_path.suffix + ".tmp")

    total_written = 0
    try:
        with open(tmp_path, "wb") as f:
            hdr_len_bytes = struct.pack("<Q", len(header_bytes))
            f.write(hdr_len_bytes)
            f.write(header_bytes)
            total_written += 8 + len(header_bytes)

            for desc in sorted_descs:
                raw = desc.read_bytes()
                if len(raw) != desc.nbytes:
                    raise RuntimeError(
                        f"Tensor '{desc.name}' byte length mismatch: expected {desc.nbytes}, got {len(raw)}"
                    )
                f.write(raw)
                total_written += len(raw)
                del raw

            f.flush()
            os.fsync(f.fileno())
        os.replace(tmp_path, output_path)
    except Exception:
        if tmp_path.exists():
            try:
                tmp_path.unlink()
            except OSError:
                pass
        raise

    return total_written


def convert_pth_to_safetensors(
    input_path: Path,
    output_path: Path,
    *,
    dtype: str = "auto",
    strict: bool = True,
    force_fallback: bool = False,
) -> Tuple[Rwkv7Meta, int, int]:
    """Convert a `.pth` RWKV-7 checkpoint to `.safetensors`.

    Returns `(meta, n_tensors, total_bytes)`.
    """
    descriptors = _load_torch_descriptors(
        input_path, dtype, force_fallback=force_fallback
    )
    meta = validate_rwkv7_tensors(descriptors, strict=strict)
    total_bytes = write_safetensors_streaming(output_path, descriptors, meta)
    return meta, len(descriptors), total_bytes


def _read_safetensors(path: Path) -> Tuple[Dict[str, Any], bytes]:
    """Read header JSON and data section of a `.safetensors` file (for verification)."""
    data = path.read_bytes()
    if len(data) < 8:
        raise ValueError("Truncated safetensors file (<8 bytes)")
    (header_len,) = struct.unpack("<Q", data[:8])
    if 8 + header_len > len(data):
        raise ValueError("Safetensors header_len exceeds file size")
    header = json.loads(data[8 : 8 + header_len].decode("utf-8"))
    payload = data[8 + header_len :]
    return header, payload


def _build_dummy_mini_rwkv7_tensors(
    seed: int = 42,
) -> Tuple[Rwkv7Meta, Dict[str, Tuple[str, Tuple[int, ...], bytes]]]:
    """Create deterministic synthetic mini RWKV-7 tensors matching Rust tests.

    Architecture: L=2, D=64, D_ffn=128, n_heads=2, head_size=32, V=256.
    Includes wrapper prefixes (`model.`) and `(1, 1, D)` broadcast shapes so
    key/shape normalization is exercised during `--self-test`.
    """
    rng = np.random.default_rng(seed)
    n_layers, d_model, d_ffn, n_heads, head_size, vocab_size = 2, 64, 128, 2, 32, 256
    lora_rank = 16
    meta = Rwkv7Meta(
        n_layers=n_layers,
        d_model=d_model,
        d_ffn=d_ffn,
        head_size=head_size,
        n_heads=n_heads,
        vocab_size=vocab_size,
    )

    # raw_key -> (dtype, raw_shape, raw_bytes)
    tensors: Dict[str, Tuple[str, Tuple[int, ...], bytes]] = {}

    def add_f32(key: str, shape: Tuple[int, ...], scale: float = 0.05) -> None:
        arr = (rng.standard_normal(shape).astype("<f4") * scale).astype("<f4")
        tensors[key] = ("F32", shape, np.ascontiguousarray(arr, dtype="<f4").tobytes())

    def add_bf16(key: str, shape: Tuple[int, ...], scale: float = 0.05) -> None:
        arr = (rng.standard_normal(shape).astype("<f4") * scale).astype("<f4")
        tensors[key] = ("BF16", shape, _f32_to_bf16_bytes(arr))

    # Deliberately add `model.` prefix on a subset of keys to test normalization
    add_bf16("model.emb.weight", (vocab_size, d_model))
    add_f32("model.ln_out.weight", (d_model,), 1.0)
    add_f32("ln_out.bias", (d_model,), 0.01)
    add_bf16("head.weight", (vocab_size, d_model))

    for l in range(n_layers):
        p = f"blocks.{l}"
        if l == 0:
            add_f32(f"{p}.ln0.weight", (d_model,), 1.0)
            add_f32(f"{p}.ln0.bias", (d_model,), 0.01)
        add_f32(f"{p}.ln1.weight", (d_model,), 1.0)
        add_f32(f"{p}.ln1.bias", (d_model,), 0.01)
        add_f32(f"{p}.ln2.weight", (d_model,), 1.0)
        add_f32(f"{p}.ln2.bias", (d_model,), 0.01)

        # Official BlinkDL (1, 1, C) broadcast shape on token-shift & vector params
        for vec_name in ("x_r", "x_w", "x_k", "x_v", "x_a", "x_g", "w0", "a0", "k_k", "k_a"):
            add_f32(f"model.{p}.att.{vec_name}", (1, 1, d_model), 0.1)
        if l > 0:
            add_f32(f"{p}.att.v0", (1, 1, d_model), 0.1)

        for lora in ("w", "a", "g") + (("v",) if l > 0 else ()):
            add_f32(f"{p}.att.{lora}1", (d_model, lora_rank), 0.05)
            add_f32(f"{p}.att.{lora}2", (lora_rank, d_model), 0.05)

        add_f32(f"{p}.att.r_k", (n_heads, head_size), 0.1)
        add_f32(f"{p}.att.ln_x.weight", (d_model,), 1.0)
        add_f32(f"{p}.att.ln_x.bias", (d_model,), 0.01)

        for proj in ("receptance", "key", "value", "output"):
            add_bf16(f"{p}.att.{proj}.weight", (d_model, d_model), 0.05)

        add_f32(f"{p}.ffn.x_k", (1, 1, d_model), 0.1)
        add_bf16(f"{p}.ffn.key.weight", (d_ffn, d_model), 0.05)
        add_bf16(f"{p}.ffn.value.weight", (d_model, d_ffn), 0.05)

    return meta, tensors


def _write_fallback_pth(
    path: Path, tensors: Dict[str, Tuple[str, Tuple[int, ...], bytes]]
) -> None:
    manifest_entries = []
    with zipfile.ZipFile(path, "w", compression=zipfile.ZIP_STORED) as zf:
        for idx, (name, (dtype, shape, raw)) in enumerate(tensors.items()):
            member = f"tensors/{idx:05d}.bin"
            zf.writestr(member, raw)
            manifest_entries.append(
                {
                    "name": name,
                    "dtype": dtype,
                    "shape": list(shape),
                    "member": member,
                }
            )
        zf.writestr(
            _FALLBACK_MANIFEST,
            json.dumps({"tensors": manifest_entries}, indent=2).encode("utf-8"),
        )


def _verify_converted_safetensors(
    st_path: Path,
    expected_meta: Rwkv7Meta,
    source_tensors: Dict[str, Tuple[str, Tuple[int, ...], bytes]],
) -> None:
    header, payload = _read_safetensors(st_path)
    md = header.get("__metadata__", {})
    assert md.get("arch") == "rwkv7", f"Unexpected arch metadata: {md}"
    assert int(md["n_layers"]) == expected_meta.n_layers
    assert int(md["d_model"]) == expected_meta.d_model
    assert int(md["d_ffn"]) == expected_meta.d_ffn
    assert int(md["head_size"]) == expected_meta.head_size
    assert int(md["n_heads"]) == expected_meta.n_heads
    assert int(md["vocab_size"]) == expected_meta.vocab_size

    expected_normalized: Dict[str, Tuple[str, Tuple[int, ...], bytes]] = {}
    for raw_k, (dt, sh, raw) in source_tensors.items():
        nk = normalize_key(raw_k)
        ns = normalize_shape(nk, sh)
        expected_normalized[nk] = (dt, ns, raw)

    actual_keys = sorted(k for k in header if k != "__metadata__")
    expected_keys = sorted(expected_normalized.keys())
    assert actual_keys == expected_keys, (
        f"Key mismatch: missing={set(expected_keys) - set(actual_keys)}, "
        f"extra={set(actual_keys) - set(expected_keys)}"
    )

    for key in expected_keys:
        exp_dt, exp_sh, exp_raw = expected_normalized[key]
        entry = header[key]
        assert entry["dtype"] == exp_dt, f"{key}: dtype {entry['dtype']} != {exp_dt}"
        assert tuple(entry["shape"]) == exp_sh, f"{key}: shape {entry['shape']} != {exp_sh}"
        start, end = entry["data_offsets"]
        got_raw = payload[start:end]
        assert got_raw == exp_raw, f"{key}: bit-for-bit tensor bytes mismatch!"


def run_self_test() -> int:
    """Run end-to-end self-test (PyTorch .pth if installed + fallback archive)."""
    expected_meta, source_tensors = _build_dummy_mini_rwkv7_tensors(seed=42)
    tested_modes: List[str] = []

    with tempfile.TemporaryDirectory(prefix="rwkv7_pth_selftest_") as tmp_dir:
        tmp = Path(tmp_dir)

        # 1) Pure-Python fallback archive path (always tested)
        fb_pth = tmp / "mini_rwkv7_fallback.pth"
        fb_st = tmp / "mini_rwkv7_fallback.safetensors"
        _write_fallback_pth(fb_pth, source_tensors)
        meta, n_tensors, n_bytes = convert_pth_to_safetensors(
            fb_pth, fb_st, dtype="auto", force_fallback=True
        )
        assert meta == expected_meta
        _verify_converted_safetensors(fb_st, expected_meta, source_tensors)
        tested_modes.append(f"fallback-zip ({n_tensors} tensors, {n_bytes} B)")

        # 2) Real PyTorch torch.save `.pth` path (when torch is installed)
        try:
            import torch  # type: ignore

            state_dict: Dict[str, Any] = {}
            for raw_k, (dt, sh, raw) in source_tensors.items():
                if dt == "F32":
                    arr = np.frombuffer(raw, dtype="<f4").reshape(sh).copy()
                    state_dict[raw_k] = torch.from_numpy(arr)
                elif dt == "BF16":
                    u16 = np.frombuffer(raw, dtype="<u2").reshape(sh).copy()
                    state_dict[raw_k] = (
                        torch.from_numpy(u16.view("<i2")).view(torch.bfloat16)
                    )
                else:
                    arr = np.frombuffer(raw, dtype="<f2").reshape(sh).copy()
                    state_dict[raw_k] = torch.from_numpy(arr)

            pt_pth = tmp / "mini_rwkv7_torch.pth"
            pt_st = tmp / "mini_rwkv7_torch.safetensors"
            torch.save(state_dict, str(pt_pth))
            meta_pt, n_tensors_pt, n_bytes_pt = convert_pth_to_safetensors(
                pt_pth, pt_st, dtype="auto"
            )
            assert meta_pt == expected_meta
            _verify_converted_safetensors(pt_st, expected_meta, source_tensors)
            tested_modes.append(f"torch-{torch.__version__} ({n_tensors_pt} tensors, {n_bytes_pt} B)")
        except ImportError:
            tested_modes.append("torch=absent (fallback verified)")

    print(
        f"[PASS] rwkv7_pth_to_safetensors --self-test: "
        f"L={expected_meta.n_layers} D={expected_meta.d_model} D_ffn={expected_meta.d_ffn} "
        f"H={expected_meta.n_heads}x{expected_meta.head_size} V={expected_meta.vocab_size} | "
        f"modes: {', '.join(tested_modes)} | bit-for-bit parity OK"
    )
    return 0


def parse_args(argv: Optional[List[str]] = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Convert RWKV-7 PyTorch .pth checkpoints into normalized .safetensors"
    )
    parser.add_argument("--input", type=Path, help="Input RWKV-7 .pth checkpoint path")
    parser.add_argument("--output", type=Path, help="Output .safetensors path")
    parser.add_argument(
        "--dtype",
        choices=("auto", "f32", "f16", "bf16"),
        default="auto",
        help="Target tensor storage dtype (default: auto preserves source dtype)",
    )
    parser.add_argument(
        "--no-strict",
        action="store_true",
        help="Disable strict dtype checks for extra metadata tensors",
    )
    parser.add_argument(
        "--self-test",
        action="store_true",
        help="Run built-in end-to-end self-test with synthetic mini RWKV-7 checkpoint",
    )
    return parser.parse_args(argv)


def main(argv: Optional[List[str]] = None) -> int:
    args = parse_args(argv)
    if args.self_test:
        return run_self_test()

    if args.input is None or args.output is None:
        print(
            "[ERROR] --input and --output are required unless --self-test is passed.",
            file=sys.stderr,
        )
        return 2

    if not args.input.is_file():
        print(f"[ERROR] Input checkpoint not found: {args.input}", file=sys.stderr)
        return 1

    meta, n_tensors, total_bytes = convert_pth_to_safetensors(
        args.input,
        args.output,
        dtype=args.dtype,
        strict=not args.no_strict,
    )
    size_mib = total_bytes / (1024.0 * 1024.0)
    print(
        f"[OK] Converted {args.input} -> {args.output} "
        f"({n_tensors} tensors, {size_mib:.2f} MiB) | "
        f"n_layers={meta.n_layers} d_model={meta.d_model} d_ffn={meta.d_ffn} "
        f"head_size={meta.head_size} n_heads={meta.n_heads} vocab_size={meta.vocab_size}"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
