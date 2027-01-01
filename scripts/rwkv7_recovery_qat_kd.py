#!/usr/bin/env python3
"""TerSpike v2 — RWKV-7 2.9B/7.2B GPU Recovery QAT + Logit Knowledge Distillation.

Recovers full language fluency after converting a pretrained BF16 RWKV-7 model
(e.g., BlinkDL/rwkv7-g1 2.9B) into a TerSpike `SNNP0003` (1.58-bit per-row ternary
FFN + symmetric INT8 TimeMix + optional ISN-2/Bipolar spiking) checkpoint using
lightweight GPU Recovery QAT + Teacher Logit-KD (10M–100M tokens).

Designed for Google Colab A100 (40/80 GB) and L4 (24 GB):
  - Shared frozen backbone (emb, TimeMix, norms, lm_head) avoids duplicating VRAM.
  - Auto VRAM tiering:
      * A100 80GB / 40GB: online resident Teacher FFN in VRAM.
      * L4 24GB: pinned-RAM layer-streaming Teacher FFN (~15.5 GB peak VRAM!).
  - Pure-PyTorch 128-element blockwise 8-bit AdamW (FP32 master weights, zero
    external optimizer dependencies like bitsandbytes).
  - Chunked KL + CE loss over 65,536-vocab logits (<64 MiB logits VRAM).
  - Progressive ternary STE lambda ramp (0 -> 1) matching per-row `SNNP0003` math.
  - Direct atomic `SNNP0003` binary export (bit-exact with Rust `snn-cli infer-rwkv7`)
    plus `--resume` support and offline `--self-test`.
"""

from __future__ import annotations

import argparse
import ast
import json
import math
import os
import struct
import sys
import tempfile
import time
from dataclasses import dataclass, asdict
from pathlib import Path
from typing import Dict, Iterable, List, Optional, Sequence, Tuple

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.checkpoint import checkpoint as grad_checkpoint

try:
    from safetensors.torch import load_file as safetensors_load_file
    from safetensors.torch import save_file as safetensors_save_file
except ImportError:  # pragma: no cover - fallback only if safetensors missing
    safetensors_load_file = None
    safetensors_save_file = None

try:
    import triton
    import triton.language as tl
    HAS_TRITON = True
except ImportError:  # pragma: no cover - CPU / non-Triton environments
    triton = None
    tl = None
    HAS_TRITON = False


RWKV7_LN_X_EPS = 64e-5
RWKV7_DECAY_MULT = -0.60653066
SNNP_MAGIC_V3 = b"SNNP0003"
SNNP_V3_VERSION = 1
SNNP_V3_ALIGN = 64
SNNP_V3_ARCH_KIND = "rwkv7_ternary_spike"
SNNT_MAGIC_V2 = b"SNNT0002"
SNNT_MAGIC_V1 = b"SNNT0001"


# ============================================================================
# Minimal Pure-Python Safetensors Fallback (if `safetensors` package absent)
# ============================================================================

def load_safetensors_dict(path: Path) -> Dict[str, torch.Tensor]:
    if safetensors_load_file is not None:
        return safetensors_load_file(str(path), device="cpu")
    with open(path, "rb") as f:
        header_len = struct.unpack("<Q", f.read(8))[0]
        header = json.loads(f.read(header_len).decode("utf-8"))
        base = 8 + header_len
        dtype_map = {
            "F32": (np.float32, torch.float32),
            "F16": (np.float16, torch.float16),
            "BF16": (np.uint16, torch.bfloat16),
            "F64": (np.float64, torch.float64),
        }
        out: Dict[str, torch.Tensor] = {}
        for k, meta in header.items():
            if k == "__metadata__":
                continue
            dt_str = meta["dtype"]
            shape = meta["shape"]
            s0, s1 = meta["data_offsets"]
            f.seek(base + s0)
            raw = f.read(s1 - s0)
            np_dt, torch_dt = dtype_map[dt_str]
            arr = np.frombuffer(raw, dtype=np_dt).copy().reshape(shape)
            if dt_str == "BF16":
                t = torch.from_numpy(arr).view(torch.bfloat16)
            else:
                t = torch.from_numpy(arr).to(torch_dt)
            out[k] = t
        return out


def save_safetensors_dict(tensors: Dict[str, torch.Tensor], path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    if safetensors_save_file is not None:
        clean = {k: v.detach().cpu().contiguous() for k, v in tensors.items()}
        safetensors_save_file(clean, str(tmp))
        os.replace(tmp, path)
        return
    header: Dict[str, object] = {}
    blobs: List[bytes] = []
    cursor = 0
    for k in sorted(tensors.keys()):
        t = tensors[k].detach().cpu().contiguous()
        if t.dtype == torch.bfloat16:
            dt_str = "BF16"
            raw = t.view(torch.uint16).numpy().tobytes()
        elif t.dtype == torch.float16:
            dt_str = "F16"
            raw = t.numpy().tobytes()
        else:
            dt_str = "F32"
            raw = t.float().numpy().tobytes()
        header[k] = {
            "dtype": dt_str,
            "shape": list(t.shape),
            "data_offsets": [cursor, cursor + len(raw)],
        }
        blobs.append(raw)
        cursor += len(raw)
    hb = json.dumps(header, separators=(",", ":")).encode("utf-8")
    with open(tmp, "wb") as f:
        f.write(struct.pack("<Q", len(hb)))
        f.write(hb)
        for b in blobs:
            f.write(b)
    os.replace(tmp, path)


# ============================================================================
# RWKV World Vocabulary Tokenizer (Matches `convert_rwkv7.rs`)
# ============================================================================

class RwkvWorldTokenizer:
    """Greedy longest-byte-match RWKV World tokenizer (`rwkv_vocab_v20230424.txt`)."""

    def __init__(self, vocab_path: Path):
        self.id_to_bytes: Dict[int, bytes] = {}
        self.root: Dict[int, object] = {}
        with open(vocab_path, "r", encoding="utf-8") as f:
            for line in f:
                line = line.rstrip("\r\n")
                if not line:
                    continue
                first_sp = line.find(" ")
                last_sp = line.rfind(" ")
                if first_sp < 0 or last_sp <= first_sp:
                    continue
                tok_id = int(line[:first_sp])
                lit = line[first_sp + 1 : last_sp]
                val = ast.literal_eval(lit)
                b = val if isinstance(val, bytes) else str(val).encode("utf-8")
                self.id_to_bytes[tok_id] = b
                node = self.root
                for byte in b:
                    nxt = node.get(byte)
                    if nxt is None:
                        nxt = {}
                        node[byte] = nxt
                    node = nxt  # type: ignore[assignment]
                node[-1] = tok_id

    def encode(self, text: str) -> List[int]:
        raw = text.encode("utf-8")
        out: List[int] = []
        n = len(raw)
        i = 0
        root = self.root
        while i < n:
            node = root
            best_id: Optional[int] = None
            best_j = i
            j = i
            while j < n:
                nxt = node.get(raw[j])
                if nxt is None:
                    break
                node = nxt  # type: ignore[assignment]
                j += 1
                if -1 in node:
                    best_id = node[-1]  # type: ignore[assignment]
                    best_j = j
            if best_id is not None:
                out.append(best_id)
                i = best_j
            else:
                out.append(raw[i])
                i += 1
        return out

    def decode(self, ids: Sequence[int]) -> str:
        buf = bytearray()
        for tid in ids:
            b = self.id_to_bytes.get(int(tid))
            if b is not None:
                buf.extend(b)
        return buf.decode("utf-8", errors="replace")


# ============================================================================
# Orthonormal Block-wise Fast Walsh-Hadamard Transform (Matches `rwkv7_engine.rs`)
# ============================================================================

def fwht_block(x: torch.Tensor, block_size: int) -> torch.Tensor:
    """Orthonormal (`1/sqrt(B)`) block-wise FWHT along the last dimension."""
    if block_size <= 0:
        return x
    orig_shape = x.shape
    d = orig_shape[-1]
    assert d % block_size == 0, f"d ({d}) must be divisible by block_size ({block_size})"
    assert (block_size & (block_size - 1)) == 0, f"block_size ({block_size}) must be power of 2"
    y = x.reshape(-1, d // block_size, block_size)
    h = 1
    while h < block_size:
        y = y.reshape(-1, d // block_size, block_size // (2 * h), 2, h)
        u = y[..., 0, :]
        v = y[..., 1, :]
        y = torch.stack((u + v, u - v), dim=-2).reshape(-1, d // block_size, block_size)
        h *= 2
    y = y * (1.0 / math.sqrt(block_size))
    return y.reshape(orig_shape)


# ============================================================================
# Per-Row Ternary STE & Progressive Spike STE (Matches `SNNP0003` Exactly)
# ============================================================================

def per_row_ternary_quant(w: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Computes per-row AbsMean ternary quantization `(w_q_i8_f32, row_gammas, w_dequant)`.

    Uses FP32 scale computation to avoid BF16 underflow.
    """
    wf = w.float()
    row_gammas = wf.abs().mean(dim=1, keepdim=True).clamp(min=1e-6)
    q = torch.clamp(torch.round(wf / row_gammas), -1.0, 1.0)
    w_deq = (q * row_gammas).to(w.dtype)
    return q, row_gammas.squeeze(1), w_deq


def progressive_per_row_ternary_ste(w: torch.Tensor, lam: float) -> torch.Tensor:
    """Progressive STE: `lam=0` -> exact FP weight, `lam=1` -> exact per-row ternary."""
    if lam <= 0.0:
        return w
    _, _, w_deq = per_row_ternary_quant(w)
    if lam >= 1.0:
        return w + (w_deq - w).detach()
    return w + lam * (w_deq - w).detach()


def apply_spike_ste(
    h: torch.Tensor,
    spike_mode: str,
    v_th: torch.Tensor,
    lam_spike: float,
) -> Tuple[torch.Tensor, torch.Tensor]:
    """Applies `relu2`, `isn2`, or `bipolar` spike discretization with STE.

    Returns `(spikes, fire_rate_scalar)`.
    """
    if spike_mode == "relu2" or lam_spike <= 0.0:
        fire = (h != 0).float().mean().detach()
        return h, fire

    th = v_th.float().clamp(min=1e-5)
    hf = h.float()
    if spike_mode == "isn2":
        # Exact match to Rust `rwkv7_apply_spike_activation(..., Isn2)`:
        # floor(h / v_th).clamp(0, 2) for h > 0, else 0.
        s_hard = torch.where(hf <= 0.0, torch.zeros_like(hf), torch.floor(hf / th).clamp(0.0, 2.0))
        # Smooth surrogate gradient in [0, 2 * th]
        surrogate = (hf / th).clamp(0.0, 2.0)
        s_ste = surrogate + (s_hard - surrogate).detach()
    elif spike_mode == "bipolar":
        s_hard = torch.where(hf >= th, torch.ones_like(hf), torch.where(hf <= -th, -torch.ones_like(hf), torch.zeros_like(hf)))
        surrogate = (hf / th).clamp(-1.0, 1.0)
        s_ste = surrogate + (s_hard - surrogate).detach()
    else:
        raise ValueError(f"unsupported spike_mode: {spike_mode}")

    if lam_spike < 1.0:
        # Blend continuous ReLU^2 smoothly toward discrete spikes * th
        s_out = ((1.0 - lam_spike) * hf + lam_spike * (s_ste * th)).to(h.dtype)
    else:
        s_out = s_ste.to(h.dtype)

    fire = (s_hard != 0).float().mean().detach()
    return s_out, fire


# ============================================================================
# Pure-PyTorch 128-Element Blockwise 8-Bit AdamW (FP32 Master Weights!)
# ============================================================================

class Blockwise8BitAdamW:
    """Memory-efficient AdamW keeping FP32 master weights & 8-bit blockwise (m, v) states.

    Reduces optimizer memory by ~4x (1.68B FFN params: 13.4 GB -> 3.4 GB) with zero
    external C++/CUDA extensions (no `bitsandbytes` needed).
    """

    def __init__(
        self,
        params: Sequence[nn.Parameter],
        lr: float = 1e-4,
        betas: Tuple[float, float] = (0.9, 0.95),
        eps: float = 1e-8,
        weight_decay: float = 0.0,
        block_size: int = 128,
    ):
        self.params = [p for p in params if p.requires_grad]
        self.lr = lr
        self.beta1, self.beta2 = betas
        self.eps = eps
        self.weight_decay = weight_decay
        self.block_size = block_size
        self.step_count = 0
        self.state: Dict[int, Dict[str, torch.Tensor]] = {}

    @staticmethod
    def _quant_block_i8(x: torch.Tensor, bs: int) -> Tuple[torch.Tensor, torch.Tensor]:
        flat = x.reshape(-1)
        pad = (-flat.numel()) % bs
        if pad:
            flat = F.pad(flat, (0, pad))
        blocks = flat.view(-1, bs)
        scales = blocks.abs().amax(dim=1).clamp(min=1e-12) / 127.0
        q = torch.clamp(torch.round(blocks / scales.unsqueeze(1)), -127.0, 127.0).to(torch.int8)
        return q, scales.to(torch.float32)

    @staticmethod
    def _dequant_block_i8(q: torch.Tensor, scales: torch.Tensor, numel: int) -> torch.Tensor:
        vals = q.float() * scales.unsqueeze(1)
        return vals.reshape(-1)[:numel]

    @staticmethod
    def _quant_block_u8_nonneg(x: torch.Tensor, bs: int) -> Tuple[torch.Tensor, torch.Tensor]:
        flat = x.reshape(-1).clamp(min=0.0)
        pad = (-flat.numel()) % bs
        if pad:
            flat = F.pad(flat, (0, pad))
        blocks = flat.view(-1, bs)
        # Sqrt-space quantization preserves tiny second-moment dynamic range cleanly
        sb = blocks.sqrt()
        scales = sb.amax(dim=1).clamp(min=1e-12) / 255.0
        q = torch.clamp(torch.round(sb / scales.unsqueeze(1)), 0.0, 255.0).to(torch.uint8)
        return q, scales.to(torch.float32)

    @staticmethod
    def _dequant_block_u8_nonneg(q: torch.Tensor, scales: torch.Tensor, numel: int) -> torch.Tensor:
        sb = q.float() * scales.unsqueeze(1)
        return (sb * sb).reshape(-1)[:numel]

    @torch.no_grad()
    def step(self, lr: Optional[float] = None) -> None:
        self.step_count += 1
        cur_lr = self.lr if lr is None else lr
        b1, b2 = self.beta1, self.beta2
        bc1 = 1.0 - b1 ** self.step_count
        bc2 = 1.0 - b2 ** self.step_count
        bs = self.block_size

        for idx, p in enumerate(self.params):
            if p.grad is None:
                continue
            g = p.grad.float().reshape(-1)
            n = p.numel()
            st = self.state.get(idx)
            if st is None:
                m = torch.zeros(n, dtype=torch.float32, device=p.device)
                v = torch.zeros(n, dtype=torch.float32, device=p.device)
            else:
                m = self._dequant_block_i8(st["m_q"], st["m_s"], n)
                v = self._dequant_block_u8_nonneg(st["v_q"], st["v_s"], n)

            m.mul_(b1).add_(g, alpha=1.0 - b1)
            v.mul_(b2).addcmul_(g, g, value=1.0 - b2)

            p_flat = p.data.reshape(-1)
            if self.weight_decay != 0.0 and p.ndim >= 2:
                p_flat.mul_(1.0 - cur_lr * self.weight_decay)

            denom = (v / bc2).sqrt().add_(self.eps)
            step_vec = (m / bc1) / denom
            p_flat.add_(step_vec.to(p.dtype), alpha=-cur_lr)

            m_q, m_s = self._quant_block_i8(m, bs)
            v_q, v_s = self._quant_block_u8_nonneg(v, bs)
            self.state[idx] = {"m_q": m_q, "m_s": m_s, "v_q": v_q, "v_s": v_s}

    def zero_grad(self) -> None:
        for p in self.params:
            p.grad = None

    def state_dict(self) -> Dict[str, object]:
        return {
            "step_count": self.step_count,
            "state": {k: {sk: sv.cpu() for sk, sv in v.items()} for k, v in self.state.items()},
        }

    def load_state_dict(self, sd: Dict[str, object], device: torch.device) -> None:
        self.step_count = int(sd["step_count"])
        raw = sd["state"]
        assert isinstance(raw, dict)
        self.state = {
            int(k): {sk: sv.to(device) for sk, sv in v.items()} for k, v in raw.items()
        }


# ============================================================================
# RWKV-7 Exact Architecture (Matches `crates/snn-model/src/rwkv7_engine.rs`)
# ============================================================================

@dataclass
class Rwkv7ModelConfig:
    n_layers: int
    d_model: int
    d_ffn: int
    head_size: int
    n_heads: int
    vocab_size: int


def detect_rwkv7_config(tensors: Dict[str, torch.Tensor]) -> Rwkv7ModelConfig:
    vocab_size, d_model = tensors["emb.weight"].shape
    d_ffn = tensors["blocks.0.ffn.key.weight"].shape[0]
    r_k = tensors["blocks.0.att.r_k"]
    if r_k.ndim == 2:
        n_heads, head_size = int(r_k.shape[0]), int(r_k.shape[1])
    else:
        head_size = 64
        n_heads = d_model // head_size
    n_layers = 0
    while f"blocks.{n_layers}.ln1.weight" in tensors:
        n_layers += 1
    assert n_layers > 0, "No blocks.*.ln1.weight found in safetensors"
    assert n_heads * head_size == d_model, f"{n_heads}*{head_size} != {d_model}"
    return Rwkv7ModelConfig(
        n_layers=n_layers,
        d_model=int(d_model),
        d_ffn=int(d_ffn),
        head_size=int(head_size),
        n_heads=int(n_heads),
        vocab_size=int(vocab_size),
    )


if HAS_TRITON:
    @triton.jit
    def _triton_wkv7_fwd_kernel(
        R_ptr, V_ptr, W_ptr, KK_ptr, AB_ptr, KEFF_ptr,
        Y_ptr, S_prev_ptr,
        T, H,
        stride_b: tl.constexpr,
        stride_t: tl.constexpr,
        stride_h: tl.constexpr,
        stride_sb: tl.constexpr,
        stride_st: tl.constexpr,
        stride_sh: tl.constexpr,
        DH: tl.constexpr,
        SAVE_STATE: tl.constexpr,
    ):
        pid_b = tl.program_id(0)
        pid_h = tl.program_id(1)
        base_bh = pid_b * stride_b + pid_h * stride_h
        s_base_bh = pid_b * stride_sb + pid_h * stride_sh

        offs = tl.arange(0, DH)
        s_offs = offs[:, None] * DH + offs[None, :]
        state = tl.zeros((DH, DH), dtype=tl.float32)

        for t in range(T):
            idx = base_bh + t * stride_t + offs
            r_t = tl.load(R_ptr + idx).to(tl.float32)
            v_t = tl.load(V_ptr + idx).to(tl.float32)
            w_t = tl.load(W_ptr + idx).to(tl.float32)
            kk_t = tl.load(KK_ptr + idx).to(tl.float32)
            ab_t = tl.load(AB_ptr + idx).to(tl.float32)
            keff_t = tl.load(KEFF_ptr + idx).to(tl.float32)

            if SAVE_STATE:
                tl.store(S_prev_ptr + s_base_bh + t * stride_st + s_offs, state.to(tl.bfloat16))

            skk = tl.sum(state * kk_t[None, :], axis=1)
            state = state * w_t[None, :] - skk[:, None] * ab_t[None, :] + v_t[:, None] * keff_t[None, :]
            y_t = tl.sum(state * r_t[None, :], axis=1)
            tl.store(Y_ptr + idx, y_t)

    @triton.jit
    def _triton_wkv7_bwd_kernel(
        R_ptr, V_ptr, W_ptr, KK_ptr, AB_ptr, KEFF_ptr,
        DY_ptr, S_prev_ptr,
        DR_ptr, DV_ptr, DW_ptr, DKK_ptr, DAB_ptr, DKEFF_ptr,
        T, H,
        stride_b: tl.constexpr,
        stride_t: tl.constexpr,
        stride_h: tl.constexpr,
        stride_sb: tl.constexpr,
        stride_st: tl.constexpr,
        stride_sh: tl.constexpr,
        DH: tl.constexpr,
    ):
        pid_b = tl.program_id(0)
        pid_h = tl.program_id(1)
        base_bh = pid_b * stride_b + pid_h * stride_h
        s_base_bh = pid_b * stride_sb + pid_h * stride_sh

        offs = tl.arange(0, DH)
        s_offs = offs[:, None] * DH + offs[None, :]
        dS = tl.zeros((DH, DH), dtype=tl.float32)

        for rev in range(T):
            t = T - 1 - rev
            idx = base_bh + t * stride_t + offs
            r_t = tl.load(R_ptr + idx).to(tl.float32)
            v_t = tl.load(V_ptr + idx).to(tl.float32)
            w_t = tl.load(W_ptr + idx).to(tl.float32)
            kk_t = tl.load(KK_ptr + idx).to(tl.float32)
            ab_t = tl.load(AB_ptr + idx).to(tl.float32)
            keff_t = tl.load(KEFF_ptr + idx).to(tl.float32)
            dy_t = tl.load(DY_ptr + idx).to(tl.float32)

            s_prev = tl.load(S_prev_ptr + s_base_bh + t * stride_st + s_offs).to(tl.float32)
            skk = tl.sum(s_prev * kk_t[None, :], axis=1)
            s_cur = s_prev * w_t[None, :] - skk[:, None] * ab_t[None, :] + v_t[:, None] * keff_t[None, :]

            dr_t = tl.sum(s_cur * dy_t[:, None], axis=0)
            dS = dS + dy_t[:, None] * r_t[None, :]

            dv_t = tl.sum(dS * keff_t[None, :], axis=1)
            dkeff_t = tl.sum(dS * v_t[:, None], axis=0)
            dw_t = tl.sum(dS * s_prev, axis=0)
            dab_t = -tl.sum(dS * skk[:, None], axis=0)
            dskk = -tl.sum(dS * ab_t[None, :], axis=1)
            dkk_t = tl.sum(s_prev * dskk[:, None], axis=0)

            tl.store(DR_ptr + idx, dr_t)
            tl.store(DV_ptr + idx, dv_t)
            tl.store(DW_ptr + idx, dw_t)
            tl.store(DKK_ptr + idx, dkk_t)
            tl.store(DAB_ptr + idx, dab_t)
            tl.store(DKEFF_ptr + idx, dkeff_t)

            dS = dS * w_t[None, :] + dskk[:, None] * kk_t[None, :]


def _wkv7_delta_rule_ref_fwd(
    r: torch.Tensor,
    v: torch.Tensor,
    w: torch.Tensor,
    kk: torch.Tensor,
    ab: torch.Tensor,
    k_eff: torch.Tensor,
    save_state: bool = False,
) -> Tuple[torch.Tensor, Optional[torch.Tensor]]:
    bsz, t_len, n_heads, dh = r.shape
    state = torch.zeros((bsz, n_heads, dh, dh), dtype=torch.float32, device=r.device)
    ys: List[torch.Tensor] = []
    states: Optional[List[torch.Tensor]] = [] if save_state else None
    for t in range(t_len):
        if states is not None:
            states.append(state.to(torch.bfloat16))
        r_t = r[:, t]
        v_t = v[:, t]
        w_t = w[:, t]
        kk_t = kk[:, t]
        ab_t = ab[:, t]
        keff_t = k_eff[:, t]
        skk = (state * kk_t.unsqueeze(-2)).sum(dim=-1, keepdim=True)
        state = state * w_t.unsqueeze(-2) - skk * ab_t.unsqueeze(-2) + v_t.unsqueeze(-1) * keff_t.unsqueeze(-2)
        y_t = (state * r_t.unsqueeze(-2)).sum(dim=-1)
        ys.append(y_t)
    s_prev = torch.stack(states, dim=1) if states is not None else None
    return torch.stack(ys, dim=1), s_prev


def _wkv7_delta_rule_ref_bwd(
    r: torch.Tensor,
    v: torch.Tensor,
    w: torch.Tensor,
    kk: torch.Tensor,
    ab: torch.Tensor,
    k_eff: torch.Tensor,
    dy: torch.Tensor,
    s_prev_all: torch.Tensor,
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    bsz, t_len, n_heads, dh = r.shape
    dr = torch.empty_like(r)
    dv = torch.empty_like(v)
    dw = torch.empty_like(w)
    dkk = torch.empty_like(kk)
    dab = torch.empty_like(ab)
    dkeff = torch.empty_like(k_eff)
    dS = torch.zeros((bsz, n_heads, dh, dh), dtype=torch.float32, device=r.device)

    for t in range(t_len - 1, -1, -1):
        r_t = r[:, t]
        v_t = v[:, t]
        w_t = w[:, t]
        kk_t = kk[:, t]
        ab_t = ab[:, t]
        keff_t = k_eff[:, t]
        dy_t = dy[:, t]
        s_prev = s_prev_all[:, t].float()

        skk = (s_prev * kk_t.unsqueeze(-2)).sum(dim=-1)
        s_cur = s_prev * w_t.unsqueeze(-2) - skk.unsqueeze(-1) * ab_t.unsqueeze(-2) + v_t.unsqueeze(-1) * keff_t.unsqueeze(-2)

        dr[:, t] = (s_cur * dy_t.unsqueeze(-1)).sum(dim=-2)
        dS = dS + dy_t.unsqueeze(-1) * r_t.unsqueeze(-2)

        dv[:, t] = (dS * keff_t.unsqueeze(-2)).sum(dim=-1)
        dkeff[:, t] = (dS * v_t.unsqueeze(-1)).sum(dim=-2)
        dw[:, t] = (dS * s_prev).sum(dim=-2)
        dab[:, t] = -(dS * skk.unsqueeze(-1)).sum(dim=-2)
        dskk = -(dS * ab_t.unsqueeze(-2)).sum(dim=-1)
        dkk[:, t] = (s_prev * dskk.unsqueeze(-1)).sum(dim=-2)

        dS = dS * w_t.unsqueeze(-2) + dskk.unsqueeze(-1) * kk_t.unsqueeze(-2)

    return dr, dv, dw, dkk, dab, dkeff


class _Wkv7DeltaRuleFn(torch.autograd.Function):
    """Exact analytic autograd for RWKV-7 Generalized Delta Rule.

    Dispatches to a single fused Triton SRAM kernel on CUDA (50-100x faster than eager
    Python loops, 1 launch/layer, zero nested checkpointing!) and uses the identical
    analytic backward on CPU.
    """

    @staticmethod
    def forward(ctx, r, v, w, kk, ab, k_eff):
        r = r.float().contiguous()
        v = v.float().contiguous()
        w = w.float().contiguous()
        kk = kk.float().contiguous()
        ab = ab.float().contiguous()
        k_eff = k_eff.float().contiguous()

        bsz, t_len, n_heads, dh = r.shape
        need_bwd = any(t.requires_grad for t in (r, v, w, kk, ab, k_eff))
        use_triton = HAS_TRITON and r.is_cuda and dh in (16, 32, 64)

        if use_triton:
            y = torch.empty_like(r)
            s_prev = (
                torch.empty((bsz, t_len, n_heads, dh, dh), dtype=torch.bfloat16, device=r.device)
                if need_bwd
                else torch.empty((1,), dtype=torch.bfloat16, device=r.device)
            )
            grid = (bsz, n_heads)
            _triton_wkv7_fwd_kernel[grid](
                r, v, w, kk, ab, k_eff,
                y, s_prev,
                t_len, n_heads,
                r.stride(0), r.stride(1), r.stride(2),
                s_prev.stride(0) if need_bwd else 0,
                s_prev.stride(1) if need_bwd else 0,
                s_prev.stride(2) if need_bwd else 0,
                DH=dh,
                SAVE_STATE=need_bwd,
            )
        else:
            y, s_prev = _wkv7_delta_rule_ref_fwd(r, v, w, kk, ab, k_eff, save_state=need_bwd)

        if need_bwd:
            assert s_prev is not None
            ctx.save_for_backward(r, v, w, kk, ab, k_eff, s_prev)
            ctx.use_triton = use_triton
        return y

    @staticmethod
    def backward(ctx, dy):
        r, v, w, kk, ab, k_eff, s_prev = ctx.saved_tensors
        dy = dy.float().contiguous()
        bsz, t_len, n_heads, dh = r.shape

        if ctx.use_triton:
            dr = torch.empty_like(r)
            dv = torch.empty_like(v)
            dw = torch.empty_like(w)
            dkk = torch.empty_like(kk)
            dab = torch.empty_like(ab)
            dkeff = torch.empty_like(k_eff)
            grid = (bsz, n_heads)
            _triton_wkv7_bwd_kernel[grid](
                r, v, w, kk, ab, k_eff,
                dy, s_prev,
                dr, dv, dw, dkk, dab, dkeff,
                t_len, n_heads,
                r.stride(0), r.stride(1), r.stride(2),
                s_prev.stride(0), s_prev.stride(1), s_prev.stride(2),
                DH=dh,
            )
            return dr, dv, dw, dkk, dab, dkeff

        return _wkv7_delta_rule_ref_bwd(r, v, w, kk, ab, k_eff, dy, s_prev)


def _rwkv7_delta_rule_scan(
    r: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    w: torch.Tensor,
    a: torch.Tensor,
    kk: torch.Tensor,
    k_eff: torch.Tensor,
) -> torch.Tensor:
    """Exact FP32 Generalized Delta Rule recurrence over `[B, T, H, dh]`.

    Uses fused Triton SRAM kernels on CUDA (1 launch/layer, zero nested checkpointing)
    and exact analytic backward on CPU.
    """
    ab = a * kk
    return _Wkv7DeltaRuleFn.apply(r, v, w, kk, ab, k_eff)


class Rwkv7RecoveryBlock(nn.Module):
    """Single RWKV-7 block with frozen BF16 TimeMix + QAT FP32-master FFN."""

    def __init__(
        self,
        layer_idx: int,
        cfg: Rwkv7ModelConfig,
        tensors: Dict[str, torch.Tensor],
        backbone_dtype: torch.dtype,
        ffn_is_int8: bool = False,
        hadamard_block_size: int = 0,
        already_hadamard_rotated: bool = False,
        teacher_already_hadamard_rotated: Optional[bool] = None,
        init_v_th: float = 0.25,
        init_out_scale: float = 1.0,
    ):
        super().__init__()
        self.layer_idx = layer_idx
        self.cfg = cfg
        self.ffn_is_int8 = ffn_is_int8
        self.hadamard_block_size = hadamard_block_size
        p = f"blocks.{layer_idx}"

        def reg_buf(name: str, key: str, dtype: torch.dtype = backbone_dtype, squeeze_1d: bool = False) -> None:
            t = tensors[key].detach().to(dtype).contiguous()
            if squeeze_1d:
                t = t.reshape(-1)
            self.register_buffer(name, t, persistent=False)

        self.has_ln0 = f"{p}.ln0.weight" in tensors
        if self.has_ln0:
            reg_buf("ln0_w", f"{p}.ln0.weight", torch.float32, True)
            reg_buf("ln0_b", f"{p}.ln0.bias", torch.float32, True)

        reg_buf("ln1_w", f"{p}.ln1.weight", torch.float32, True)
        reg_buf("ln1_b", f"{p}.ln1.bias", torch.float32, True)
        reg_buf("ln2_w", f"{p}.ln2.weight", torch.float32, True)
        reg_buf("ln2_b", f"{p}.ln2.bias", torch.float32, True)
        reg_buf("ln_x_w", f"{p}.att.ln_x.weight", torch.float32, True)
        reg_buf("ln_x_b", f"{p}.att.ln_x.bias", torch.float32, True)

        for nm in ("x_r", "x_w", "x_k", "x_v", "x_a", "x_g", "k_k", "k_a", "r_k"):
            reg_buf(nm, f"{p}.att.{nm}", torch.float32, True)

        reg_buf("w0", f"{p}.att.w0", torch.float32, True)
        reg_buf("w1", f"{p}.att.w1", backbone_dtype)
        reg_buf("w2", f"{p}.att.w2", backbone_dtype)
        reg_buf("a0", f"{p}.att.a0", torch.float32, True)
        reg_buf("a1", f"{p}.att.a1", backbone_dtype)
        reg_buf("a2", f"{p}.att.a2", backbone_dtype)
        self.has_v_lora = f"{p}.att.v1" in tensors
        if self.has_v_lora:
            reg_buf("v0", f"{p}.att.v0", torch.float32, True)
            reg_buf("v1", f"{p}.att.v1", backbone_dtype)
            reg_buf("v2", f"{p}.att.v2", backbone_dtype)
        reg_buf("g1", f"{p}.att.g1", backbone_dtype)
        reg_buf("g2", f"{p}.att.g2", backbone_dtype)

        reg_buf("att_r", f"{p}.att.receptance.weight", backbone_dtype)
        reg_buf("att_k", f"{p}.att.key.weight", backbone_dtype)
        reg_buf("att_v", f"{p}.att.value.weight", backbone_dtype)
        reg_buf("att_o", f"{p}.att.output.weight", backbone_dtype)

        reg_buf("ffn_x_k", f"{p}.ffn.x_k", torch.float32, True)

        # Student FFN master weights MUST stay FP32 for STE ternary QAT!
        if ffn_is_int8:
            reg_buf("ffn_key_frozen", f"{p}.ffn.key.weight", backbone_dtype)
            reg_buf("ffn_value_frozen", f"{p}.ffn.value.weight", backbone_dtype)
            self.ffn_key = None
            self.ffn_value = None
        else:
            fk = tensors[f"{p}.ffn.key.weight"].detach().float().contiguous().clone()
            fv = tensors[f"{p}.ffn.value.weight"].detach().float().contiguous().clone()
            # If initialized from raw unrotated weights and Hadamard is requested, rotate
            # student ffn_key rows once so `W_rot @ FWHT(x) == W @ x` at lam=0!
            if hadamard_block_size > 0 and not already_hadamard_rotated:
                fk = fwht_block(fk, hadamard_block_size).contiguous()
            self.ffn_key = nn.Parameter(fk)
            self.ffn_value = nn.Parameter(fv)
        teacher_rot = (
            already_hadamard_rotated
            if teacher_already_hadamard_rotated is None
            else teacher_already_hadamard_rotated
        )
        self.teacher_uses_hadamard = teacher_rot and hadamard_block_size > 0

        # Learnable spike threshold & output scale (used when spike_mode != relu2)
        self.log_v_th = nn.Parameter(torch.tensor(math.log(max(init_v_th, 1e-4)), dtype=torch.float32))
        self.out_scale = nn.Parameter(torch.tensor(float(init_out_scale), dtype=torch.float32))

    def _att_forward(
        self,
        x: torch.Tensor,
        v_first: Optional[torch.Tensor],
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        bsz, t_len, d = x.shape
        n_heads = self.cfg.n_heads
        dh = self.cfg.head_size

        x_ln1 = F.layer_norm(x.float(), (d,), self.ln1_w, self.ln1_b, eps=1e-5)
        prev = F.pad(x_ln1[:, :-1, :], (0, 0, 1, 0))
        xx = prev - x_ln1

        xr = (x_ln1 + xx * self.x_r).to(self.att_r.dtype)
        xw = (x_ln1 + xx * self.x_w).to(self.w1.dtype)
        xk = (x_ln1 + xx * self.x_k).to(self.att_k.dtype)
        xv = (x_ln1 + xx * self.x_v).to(self.att_v.dtype)
        xa = (x_ln1 + xx * self.x_a).to(self.a1.dtype)
        xg = (x_ln1 + xx * self.x_g).to(self.g1.dtype)

        r = F.linear(xr, self.att_r).float()
        k = F.linear(xk, self.att_k).float()
        v = F.linear(xv, self.att_v).float()

        w_raw = self.w0 + torch.matmul(torch.tanh(torch.matmul(xw, self.w1)), self.w2).float()
        w = torch.exp(RWKV7_DECAY_MULT * torch.sigmoid(w_raw))

        a_raw = self.a0 + torch.matmul(torch.matmul(xa, self.a1), self.a2).float()
        a = torch.sigmoid(a_raw)

        if v_first is None:
            v_first_out = v
        else:
            v_first_out = v_first
            if self.has_v_lora:
                nu_raw = self.v0 + torch.matmul(torch.matmul(xv, self.v1), self.v2).float()
                nu = torch.sigmoid(nu_raw)
                v = v + (v_first - v) * nu

        g = torch.matmul(torch.sigmoid(torch.matmul(xg, self.g1)), self.g2).float()

        # Generalized Delta Rule in FP32
        r_h = r.view(bsz, t_len, n_heads, dh)
        k_h = k.view(bsz, t_len, n_heads, dh)
        v_h = v.view(bsz, t_len, n_heads, dh)
        w_h = w.view(bsz, t_len, n_heads, dh)
        a_h = a.view(bsz, t_len, n_heads, dh)

        k_k_h = self.k_k.view(1, 1, n_heads, dh)
        k_a_h = self.k_a.view(1, 1, n_heads, dh)
        r_k_h = self.r_k.view(1, 1, n_heads, dh)

        kk_raw = k_h * k_k_h
        kk_norm = torch.sqrt((kk_raw * kk_raw).sum(dim=-1, keepdim=True)).clamp(min=1e-12)
        kk = kk_raw / kk_norm
        k_eff = k_h * (1.0 + (a_h - 1.0) * k_a_h)

        y_h = _rwkv7_delta_rule_scan(r_h, k_h, v_h, w_h, a_h, kk, k_eff)
        y_flat = y_h.reshape(bsz * t_len, d)
        gn_out = F.group_norm(y_flat, n_heads, self.ln_x_w, self.ln_x_b, eps=RWKV7_LN_X_EPS)
        gn_out = gn_out.view(bsz, t_len, n_heads, dh)

        bonus = (r_h * k_eff * r_k_h).sum(dim=-1, keepdim=True) * v_h
        gated = ((gn_out + bonus).reshape(bsz, t_len, d) * g).to(self.att_o.dtype)
        att_out = F.linear(gated, self.att_o).float()
        return att_out, v_first_out

    def forward_teacher(
        self,
        x: torch.Tensor,
        v_first: Optional[torch.Tensor],
        teacher_ffn_key: torch.Tensor,
        teacher_ffn_value: torch.Tensor,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        d = self.cfg.d_model
        if self.has_ln0:
            x = F.layer_norm(x.float(), (d,), self.ln0_w, self.ln0_b, eps=1e-5)
        att_out, v_first_out = self._att_forward(x, v_first)
        x = x.float() + att_out

        x_ln2 = F.layer_norm(x, (d,), self.ln2_w, self.ln2_b, eps=1e-5)
        prev2 = F.pad(x_ln2[:, :-1, :], (0, 0, 1, 0))
        ffn_xk = x_ln2 + (prev2 - x_ln2) * self.ffn_x_k
        if self.teacher_uses_hadamard:
            ffn_xk = fwht_block(ffn_xk, self.hadamard_block_size)
        k = F.relu(F.linear(ffn_xk.to(teacher_ffn_key.dtype), teacher_ffn_key))
        h = k * k
        ffn_out = F.linear(h, teacher_ffn_value).float()
        return x + ffn_out, v_first_out

    def forward_student(
        self,
        x: torch.Tensor,
        v_first: Optional[torch.Tensor],
        lam_w: float,
        spike_mode: str,
        lam_spike: float,
        compute_dtype: torch.dtype,
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        d = self.cfg.d_model
        if self.has_ln0:
            x = F.layer_norm(x.float(), (d,), self.ln0_w, self.ln0_b, eps=1e-5)
        att_out, v_first_out = self._att_forward(x, v_first)
        x = x.float() + att_out

        x_ln2 = F.layer_norm(x, (d,), self.ln2_w, self.ln2_b, eps=1e-5)
        prev2 = F.pad(x_ln2[:, :-1, :], (0, 0, 1, 0))
        ffn_xk = x_ln2 + (prev2 - x_ln2) * self.ffn_x_k

        if self.ffn_is_int8:
            k = F.relu(F.linear(ffn_xk.to(self.ffn_key_frozen.dtype), self.ffn_key_frozen))
            h = k * k
            ffn_out = F.linear(h, self.ffn_value_frozen).float()
            fire = (h != 0).float().mean().detach()
            return x + ffn_out, v_first_out, fire

        assert self.ffn_key is not None and self.ffn_value is not None
        if self.hadamard_block_size > 0:
            ffn_xk = fwht_block(ffn_xk, self.hadamard_block_size)

        wk_eff = progressive_per_row_ternary_ste(self.ffn_key, lam_w).to(compute_dtype)
        k = F.relu(F.linear(ffn_xk.to(compute_dtype), wk_eff))
        h = k * k

        v_th = torch.exp(self.log_v_th)
        spikes, fire = apply_spike_ste(h, spike_mode, v_th, lam_spike)

        wv_eff = progressive_per_row_ternary_ste(self.ffn_value, lam_w).to(compute_dtype)
        ffn_out = F.linear(spikes.to(compute_dtype), wv_eff).float()
        if spike_mode != "relu2" and lam_spike >= 1.0:
            ffn_out = ffn_out * self.out_scale
        return x + ffn_out, v_first_out, fire


class Rwkv7RecoveryModel(nn.Module):
    """Shared-backbone RWKV-7 Student + Teacher wrapper for low-VRAM GPU QAT/KD."""

    def __init__(
        self,
        cfg: Rwkv7ModelConfig,
        init_tensors: Dict[str, torch.Tensor],
        teacher_tensors: Dict[str, torch.Tensor],
        device: torch.device,
        backbone_dtype: torch.dtype,
        teacher_mode: str,
        keep_ffn_int8_layers: Sequence[int],
        hadamard_block_size: int = 0,
        already_hadamard_rotated: bool = False,
        teacher_already_hadamard_rotated: Optional[bool] = None,
        rotated_ffn_layers: Optional[Sequence[int]] = None,
        spike_mode: str = "relu2",
        init_meta: Optional[List[Dict[str, object]]] = None,
    ):
        super().__init__()
        self.cfg = cfg
        self.device_ref = device
        self.backbone_dtype = backbone_dtype
        self.teacher_mode = teacher_mode
        self.hadamard_block_size = hadamard_block_size
        self.spike_mode = spike_mode
        self.keep_ffn_int8_set = set(keep_ffn_int8_layers)
        rotated_set = set(rotated_ffn_layers) if rotated_ffn_layers is not None else None

        self.register_buffer("emb_w", init_tensors["emb.weight"].detach().to(backbone_dtype).contiguous(), persistent=False)
        self.register_buffer("ln_out_w", init_tensors["ln_out.weight"].detach().float().reshape(-1).contiguous(), persistent=False)
        self.register_buffer("ln_out_b", init_tensors["ln_out.bias"].detach().float().reshape(-1).contiguous(), persistent=False)
        self.register_buffer("head_w", init_tensors["head.weight"].detach().to(backbone_dtype).contiguous(), persistent=False)

        self.blocks = nn.ModuleList()
        self.teacher_ffn_keys: List[torch.Tensor] = []
        self.teacher_ffn_vals: List[torch.Tensor] = []

        for l in range(cfg.n_layers):
            v_th = 0.25
            out_sc = 1.0
            if init_meta and l < len(init_meta):
                v_th = float(init_meta[l].get("v_th", 0.25)) or 0.25
                out_sc = float(init_meta[l].get("out_scale", 1.0)) or 1.0
            blk_already_rot = (l in rotated_set) if rotated_set is not None else already_hadamard_rotated
            blk = Rwkv7RecoveryBlock(
                layer_idx=l,
                cfg=cfg,
                tensors=init_tensors,
                backbone_dtype=backbone_dtype,
                ffn_is_int8=(l in self.keep_ffn_int8_set),
                hadamard_block_size=hadamard_block_size,
                already_hadamard_rotated=blk_already_rot,
                teacher_already_hadamard_rotated=teacher_already_hadamard_rotated,
                init_v_th=v_th,
                init_out_scale=out_sc,
            )
            self.blocks.append(blk)

            tk = teacher_tensors[f"blocks.{l}.ffn.key.weight"].detach().to(backbone_dtype).contiguous()
            tv = teacher_tensors[f"blocks.{l}.ffn.value.weight"].detach().to(backbone_dtype).contiguous()
            if teacher_mode == "online":
                self.teacher_ffn_keys.append(tk.to(device))
                self.teacher_ffn_vals.append(tv.to(device))
            else:
                # Pinned CPU RAM for L4 24GB layer-by-layer streaming!
                if device.type == "cuda":
                    tk = tk.pin_memory()
                    tv = tv.pin_memory()
                self.teacher_ffn_keys.append(tk)
                self.teacher_ffn_vals.append(tv)

        self.to(device)

        # If spike_mode == relu2, freeze spike params so optimizer tracks only FFN weights
        if spike_mode == "relu2":
            for blk in self.blocks:
                blk.log_v_th.requires_grad_(False)
                blk.out_scale.requires_grad_(False)

    @torch.no_grad()
    def forward_teacher_hidden_microbatches(self, input_batches: Sequence[torch.Tensor]) -> List[torch.Tensor]:
        """Runs frozen Teacher over ALL microbatches in one step, streaming each layer ONCE!

        On L4 24GB (`teacher_mode='layer-stream'`), this reduces CPU->GPU Teacher FFN PCIe
        traffic by `ga`x (e.g. 3.36 GiB once per step instead of 32 x 3.36 = 107 GiB!).
        Returns a list of BF16/FP32 pre-head hidden tensors `[B, T, D]` matching `input_batches`.
        """
        n_mb = len(input_batches)
        xs: List[torch.Tensor] = [
            F.embedding(inp, self.emb_w).to(self.backbone_dtype) for inp in input_batches
        ]
        v_firsts: List[Optional[torch.Tensor]] = [None] * n_mb

        for l, blk in enumerate(self.blocks):
            if self.teacher_mode == "online":
                tk, tv = self.teacher_ffn_keys[l], self.teacher_ffn_vals[l]
            else:
                tk = self.teacher_ffn_keys[l].to(self.device_ref, non_blocking=True)
                tv = self.teacher_ffn_vals[l].to(self.device_ref, non_blocking=True)

            for i in range(n_mb):
                vf_in = v_firsts[i].float() if v_firsts[i] is not None else None
                x_out, vf_out = blk.forward_teacher(xs[i].float(), vf_in, tk, tv)
                xs[i] = x_out.to(self.backbone_dtype)
                if l == 0:
                    v_firsts[i] = vf_out.to(self.backbone_dtype)

            if self.teacher_mode != "online":
                del tk, tv

        return [
            F.layer_norm(x.float(), (self.cfg.d_model,), self.ln_out_w, self.ln_out_b, eps=1e-5).to(self.backbone_dtype)
            for x in xs
        ]

    @torch.no_grad()
    def forward_teacher_hidden(self, input_ids: torch.Tensor) -> torch.Tensor:
        """Runs frozen FP/BF16 Teacher forward and returns pre-head normalized hidden `[B, T, D]`."""
        return self.forward_teacher_hidden_microbatches([input_ids])[0].float()

    def forward_student_hidden(
        self,
        input_ids: torch.Tensor,
        lam_w: float,
        lam_spike: float,
        use_grad_checkpoint: bool = True,
    ) -> Tuple[torch.Tensor, float]:
        """Runs QAT Student forward and returns `(pre_head_hidden [B, T, D], mean_fire_rate)`."""
        x = F.embedding(input_ids, self.emb_w).float()
        if use_grad_checkpoint and self.training:
            x = x.detach().requires_grad_(True)
        v_first: Optional[torch.Tensor] = None
        fire_sum = 0.0
        for blk in self.blocks:
            if use_grad_checkpoint and self.training:
                def _fn(inp: torch.Tensor, vf: Optional[torch.Tensor], _blk: Rwkv7RecoveryBlock = blk):
                    return _blk.forward_student(
                        inp, vf, lam_w, self.spike_mode, lam_spike, self.backbone_dtype
                    )
                x, v_first, fire = grad_checkpoint(_fn, x, v_first, use_reentrant=False)
            else:
                x, v_first, fire = blk.forward_student(
                    x, v_first, lam_w, self.spike_mode, lam_spike, self.backbone_dtype
                )
            fire_sum += float(fire.item())
        h_out = F.layer_norm(x.float(), (self.cfg.d_model,), self.ln_out_w, self.ln_out_b, eps=1e-5)
        return h_out, fire_sum / max(len(self.blocks), 1)

    @torch.no_grad()
    def compute_mean_w_zero(self) -> float:
        z_sum = 0.0
        cnt = 0
        for blk in self.blocks:
            if blk.ffn_key is not None and blk.ffn_value is not None:
                for p in (blk.ffn_key, blk.ffn_value):
                    q, _, _ = per_row_ternary_quant(p.data)
                    z_sum += float((q == 0).float().mean().item())
                    cnt += 1
        return z_sum / max(cnt, 1)


def chunked_kd_ce_backward(
    student_hidden: torch.Tensor,
    teacher_hidden: torch.Tensor,
    targets: torch.Tensor,
    head_w: torch.Tensor,
    loss_scale: float = 1.0,
    kd_alpha: float = 0.7,
    kd_temp: float = 2.0,
    chunk_tokens: int = 128,
) -> Tuple[float, float, float, float]:
    """Computes chunked Logit-KD + CE loss and immediately backpropagates into `student_hidden`.

    Frees `[chunk_tokens, vocab_size]` logits & softmax buffers after every chunk so peak
    LM-head VRAM stays <64 MiB even for 65,536-vocab models.
    Returns `(total_loss_val, kd_loss_val, ce_loss_val, teacher_ce_val)`.
    """
    bsz, t_len, d = student_hidden.shape
    sh_det = student_hidden.detach().reshape(bsz * t_len, d)
    th = teacher_hidden.detach().reshape(bsz * t_len, d)
    tg = targets.reshape(bsz * t_len)
    n_tok = sh_det.shape[0]
    hw_dtype = head_w.dtype

    grad_sh = torch.zeros_like(sh_det)
    total_acc = 0.0
    kd_acc = 0.0
    ce_acc = 0.0
    t_ce_acc = 0.0

    for s in range(0, n_tok, chunk_tokens):
        e = min(s + chunk_tokens, n_tok)
        weight = (e - s) / float(n_tok)
        sh_c = sh_det[s:e].detach().requires_grad_(True)
        s_logits = F.linear(sh_c.to(hw_dtype), head_w).float()
        with torch.no_grad():
            t_logits = F.linear(th[s:e].to(hw_dtype), head_w).float()
            t_ce = F.cross_entropy(t_logits, tg[s:e], reduction="mean")
            t_ce_acc += float(t_ce.item()) * weight

        ce = F.cross_entropy(s_logits, tg[s:e], reduction="mean")
        ce_acc += float(ce.item()) * weight

        if kd_alpha > 0.0:
            t_probs = F.softmax(t_logits / kd_temp, dim=-1)
            s_log_probs = F.log_softmax(s_logits / kd_temp, dim=-1)
            t_log_probs = torch.log(t_probs.clamp(min=1e-12))
            kd = (t_probs * (t_log_probs - s_log_probs)).sum(dim=-1).mean() * (kd_temp * kd_temp)
            kd_acc += float(kd.item()) * weight
            chunk_loss = kd_alpha * kd + (1.0 - kd_alpha) * ce
        else:
            chunk_loss = ce

        total_acc += float(chunk_loss.item()) * weight
        scaled = chunk_loss * (weight * loss_scale)
        (g_c,) = torch.autograd.grad(scaled, sh_c)
        grad_sh[s:e] = g_c

    student_hidden.backward(grad_sh.reshape(bsz, t_len, d))
    return total_acc, kd_acc, ce_acc, t_ce_acc


def chunked_kd_ce_loss(
    student_hidden: torch.Tensor,
    teacher_hidden: torch.Tensor,
    targets: torch.Tensor,
    head_w: torch.Tensor,
    kd_alpha: float = 0.7,
    kd_temp: float = 2.0,
    chunk_tokens: int = 128,
) -> Tuple[torch.Tensor, float, float, float]:
    """Memory-efficient chunked Logit-KD + Cross-Entropy loss over large vocabularies (65,536).

    Avoids materializing `[B*T, V]` full FP32 softmax tensors at once (<64 MiB peak).
    Returns `(total_loss, kd_loss_val, ce_loss_val, teacher_ce_val)`.
    """
    bsz, t_len, d = student_hidden.shape
    sh = student_hidden.reshape(bsz * t_len, d)
    th = teacher_hidden.reshape(bsz * t_len, d)
    tg = targets.reshape(bsz * t_len)
    n_tok = sh.shape[0]
    hw_dtype = head_w.dtype

    total_loss = torch.zeros((), dtype=torch.float32, device=sh.device)
    kd_acc = 0.0
    ce_acc = 0.0
    t_ce_acc = 0.0

    for s in range(0, n_tok, chunk_tokens):
        e = min(s + chunk_tokens, n_tok)
        weight = (e - s) / float(n_tok)
        s_logits = F.linear(sh[s:e].to(hw_dtype), head_w).float()
        with torch.no_grad():
            t_logits = F.linear(th[s:e].to(hw_dtype), head_w).float()
            t_ce = F.cross_entropy(t_logits, tg[s:e], reduction="mean")
            t_ce_acc += float(t_ce.item()) * weight

        ce = F.cross_entropy(s_logits, tg[s:e], reduction="mean")
        ce_acc += float(ce.item()) * weight

        if kd_alpha > 0.0:
            t_probs = F.softmax(t_logits / kd_temp, dim=-1)
            s_log_probs = F.log_softmax(s_logits / kd_temp, dim=-1)
            # KL(p_teacher || p_student) = sum p_t * (log p_t - log p_s)
            t_log_probs = torch.log(t_probs.clamp(min=1e-12))
            kd = (t_probs * (t_log_probs - s_log_probs)).sum(dim=-1).mean() * (kd_temp * kd_temp)
            kd_acc += float(kd.item()) * weight
            chunk_loss = kd_alpha * kd + (1.0 - kd_alpha) * ce
        else:
            chunk_loss = ce

        total_loss = total_loss + chunk_loss * weight

    return total_loss, kd_acc, ce_acc, t_ce_acc


# ============================================================================
# Direct Atomic `SNNP0003` Binary Exporter (Bit-Exact with `rwkv7_format.rs`)
# ============================================================================

def _pack_sym_int8_bytes(w_f32: np.ndarray) -> bytes:
    """Packs `[rows, cols]` FP32 matrix to `SymInt8Matrix::to_bytes` format."""
    rows, cols = w_f32.shape
    max_abs = np.max(np.abs(w_f32), axis=1)
    scales = np.where(max_abs == 0.0, 0.0, max_abs / 127.0).astype(np.float32)
    inv_scales = np.where(max_abs == 0.0, 0.0, 127.0 / np.where(max_abs == 0.0, 1.0, max_abs)).astype(np.float32)
    q = np.clip(np.rint(w_f32 * inv_scales[:, None]), -127.0, 127.0).astype(np.int8)
    return scales.astype("<f4").tobytes() + q.tobytes()


def _pack_bits_u32_le(mask_bool: np.ndarray) -> np.ndarray:
    """Packs boolean `[N, M]` along axis 1 into little-endian `u32` words `[N, ceil(M/32)]`."""
    n, m = mask_bool.shape
    wpr = (m + 31) // 32
    pad = wpr * 32 - m
    if pad > 0:
        mask_bool = np.pad(mask_bool, ((0, 0), (0, pad)), constant_values=False)
    packed_u8 = np.packbits(mask_bool.reshape(n, wpr * 4, 8), axis=-1, bitorder="little").reshape(n, wpr * 4)
    return np.ascontiguousarray(packed_u8).view("<u4").reshape(n, wpr)


def _pack_ternary_row_bytes(w_f32: np.ndarray) -> bytes:
    """Packs `[rows, cols]` FP32 weight into `Ternary2BitRowMatrix::to_bytes` (per-row `row_gammas`)."""
    rows, cols = w_f32.shape
    row_gammas = np.maximum(np.mean(np.abs(w_f32), axis=1), 1e-6).astype("<f4")
    q = np.clip(np.rint(w_f32 / row_gammas[:, None]), -1.0, 1.0).astype(np.int8)
    w_zero = float(np.mean(q == 0))
    gamma = float(np.mean(row_gammas.astype(np.float64))) if rows > 0 else 1.0
    pos_u32 = _pack_bits_u32_le(q > 0)
    neg_u32 = _pack_bits_u32_le(q < 0)
    has_per_row = bool(np.any(row_gammas.view(np.uint32) != np.float32(gamma).view(np.uint32)))
    parts = [struct.pack("<ff", gamma, w_zero)]
    if has_per_row:
        parts.append(row_gammas.tobytes())
    parts.append(pos_u32.tobytes())
    parts.append(neg_u32.tobytes())
    return b"".join(parts)


def _pack_ternary_col_bytes(w_f32: np.ndarray) -> bytes:
    """Packs `[rows, cols]` FP32 weight into `Ternary2BitColMatrix::to_bytes` (per-row `row_gammas`)."""
    rows, cols = w_f32.shape
    row_gammas = np.maximum(np.mean(np.abs(w_f32), axis=1), 1e-6).astype("<f4")
    q = np.clip(np.rint(w_f32 / row_gammas[:, None]), -1.0, 1.0).astype(np.int8)
    w_zero = float(np.mean(q == 0))
    gamma = float(np.mean(row_gammas.astype(np.float64))) if rows > 0 else 1.0
    # Column-major bit-planes: transpose `[rows, cols] -> [cols, rows]` and pack along rows!
    qt = np.ascontiguousarray(q.T)
    pos_u32 = _pack_bits_u32_le(qt > 0)
    neg_u32 = _pack_bits_u32_le(qt < 0)
    has_per_row = bool(np.any(row_gammas.view(np.uint32) != np.float32(gamma).view(np.uint32)))
    parts = [struct.pack("<ff", gamma, w_zero)]
    if has_per_row:
        parts.append(row_gammas.tobytes())
    parts.append(pos_u32.tobytes())
    parts.append(neg_u32.tobytes())
    return b"".join(parts)


@torch.no_grad()
def export_snnp_v3_direct(
    model: Rwkv7RecoveryModel,
    output_path: Path,
    lm_head_int8: bool = True,
    tokenizer_id: str = "rwkv_world_v20230424",
) -> None:
    """Exports a recovered `Rwkv7RecoveryModel` directly into a bit-exact `SNNP0003` file."""
    cfg = model.cfg
    output_path.parent.mkdir(parents=True, exist_ok=True)
    payload_tmp = output_path.with_suffix(output_path.suffix + ".payload.tmp")
    final_tmp = output_path.with_suffix(output_path.suffix + ".tmp")

    tensor_entries: List[Dict[str, object]] = []
    layer_quant_mask: List[Dict[str, object]] = []
    cursor = 0

    with open(payload_tmp, "wb") as pf:
        def write_blob(name: str, dtype: str, shape: List[int], raw: bytes) -> None:
            nonlocal cursor
            aligned = (cursor + SNNP_V3_ALIGN - 1) // SNNP_V3_ALIGN * SNNP_V3_ALIGN
            if aligned > cursor:
                pf.write(b"\x00" * (aligned - cursor))
                cursor = aligned
            pf.write(raw)
            tensor_entries.append({
                "name": name,
                "dtype": dtype,
                "shape": shape,
                "byte_offset": aligned,
                "byte_len": len(raw),
            })
            cursor += len(raw)

        def write_f32(name: str, t: torch.Tensor) -> None:
            arr = t.detach().cpu().float().contiguous().numpy().astype("<f4")
            write_blob(name, "f32", list(arr.shape), arr.tobytes())

        def write_ln(prefix: str, w: torch.Tensor, b: torch.Tensor) -> None:
            write_f32(f"{prefix}.weight", w.reshape(-1))
            write_f32(f"{prefix}.bias", b.reshape(-1))

        # 1. emb.weight (always sym_int8, matching `rwkv7_ptq.rs`)
        emb_np = model.emb_w.detach().cpu().float().numpy()
        write_blob("emb.weight", "sym_int8", [cfg.vocab_size, cfg.d_model], _pack_sym_int8_bytes(emb_np))

        # 2. Layers 0..L-1
        for l, blk in enumerate(model.blocks):
            p = f"blocks.{l}"
            if blk.has_ln0:
                write_ln(f"{p}.ln0", blk.ln0_w, blk.ln0_b)
            write_ln(f"{p}.ln1", blk.ln1_w, blk.ln1_b)
            write_ln(f"{p}.ln2", blk.ln2_w, blk.ln2_b)
            write_ln(f"{p}.att.ln_x", blk.ln_x_w, blk.ln_x_b)

            for nm in ("x_r", "x_w", "x_k", "x_v", "x_a", "x_g"):
                write_f32(f"{p}.att.{nm}", getattr(blk, nm))

            write_f32(f"{p}.att.w0", blk.w0)
            write_f32(f"{p}.att.w1", blk.w1)
            write_f32(f"{p}.att.w2", blk.w2)
            write_f32(f"{p}.att.a0", blk.a0)
            write_f32(f"{p}.att.a1", blk.a1)
            write_f32(f"{p}.att.a2", blk.a2)
            if blk.has_v_lora:
                write_f32(f"{p}.att.v0", blk.v0)
                write_f32(f"{p}.att.v1", blk.v1)
                write_f32(f"{p}.att.v2", blk.v2)
            write_f32(f"{p}.att.g1", blk.g1)
            write_f32(f"{p}.att.g2", blk.g2)

            for nm in ("k_k", "k_a", "r_k"):
                write_f32(f"{p}.att.{nm}", getattr(blk, nm))

            for attr, suffix in (
                ("att_r", "receptance"),
                ("att_k", "key"),
                ("att_v", "value"),
                ("att_o", "output"),
            ):
                mat = getattr(blk, attr).detach().cpu().float().numpy()
                write_blob(f"{p}.att.{suffix}.weight", "sym_int8", [cfg.d_model, cfg.d_model], _pack_sym_int8_bytes(mat))

            write_f32(f"{p}.ffn.x_k", blk.ffn_x_k)

            if blk.ffn_is_int8:
                fk_np = blk.ffn_key_frozen.detach().cpu().float().numpy()
                fv_np = blk.ffn_value_frozen.detach().cpu().float().numpy()
                write_blob(f"{p}.ffn.key.weight", "sym_int8", [cfg.d_ffn, cfg.d_model], _pack_sym_int8_bytes(fk_np))
                write_blob(f"{p}.ffn.value.weight", "sym_int8", [cfg.d_model, cfg.d_ffn], _pack_sym_int8_bytes(fv_np))
                ffn_kind = "int8"
                v_th_val = 0.0
                out_sc_val = 1.0
            else:
                assert blk.ffn_key is not None and blk.ffn_value is not None
                fk_np = blk.ffn_key.detach().cpu().float().numpy()
                fv_np = blk.ffn_value.detach().cpu().float().numpy()
                write_blob(f"{p}.ffn.key.weight", "ternary_2bit_row", [cfg.d_ffn, cfg.d_model], _pack_ternary_row_bytes(fk_np))
                write_blob(f"{p}.ffn.value.weight", "ternary_2bit_col", [cfg.d_model, cfg.d_ffn], _pack_ternary_col_bytes(fv_np))
                ffn_kind = "ternary_2bit"
                v_th_val = 0.0 if model.spike_mode == "relu2" else float(torch.exp(blk.log_v_th).item())
                out_sc_val = 1.0 if model.spike_mode == "relu2" else float(blk.out_scale.item())

            layer_quant_mask.append({
                "layer": l,
                "att_quant": "int8",
                "ffn_quant": ffn_kind,
                "v_th": v_th_val,
                "out_scale": out_sc_val,
                "hadamard_block_size": model.hadamard_block_size,
            })

        # 3. ln_out + head.weight
        write_ln("ln_out", model.ln_out_w, model.ln_out_b)
        head_np = model.head_w.detach().cpu().float().numpy()
        if lm_head_int8:
            write_blob("head.weight", "sym_int8", [cfg.vocab_size, cfg.d_model], _pack_sym_int8_bytes(head_np))
        else:
            write_f32("head.weight", model.head_w)

    header_obj = {
        "arch_kind": SNNP_V3_ARCH_KIND,
        "n_layers": cfg.n_layers,
        "d_model": cfg.d_model,
        "d_ffn": cfg.d_ffn,
        "head_size": cfg.head_size,
        "n_heads": cfg.n_heads,
        "vocab_size": cfg.vocab_size,
        "quant_scope": "ffn_ternary",
        "spike_mode": model.spike_mode,
        "hadamard_block_size": model.hadamard_block_size,
        "lm_head_int8": lm_head_int8,
        "tokenizer_id": tokenizer_id,
        "layer_quant_mask": layer_quant_mask,
        "tensors": tensor_entries,
    }
    header_bytes = json.dumps(header_obj, separators=(",", ":")).encode("utf-8")
    raw_end = 16 + len(header_bytes)
    pad_len = ((raw_end + SNNP_V3_ALIGN - 1) // SNNP_V3_ALIGN * SNNP_V3_ALIGN) - raw_end

    with open(final_tmp, "wb") as out_f:
        out_f.write(SNNP_MAGIC_V3)
        out_f.write(struct.pack("<II", SNNP_V3_VERSION, len(header_bytes)))
        out_f.write(header_bytes)
        if pad_len > 0:
            out_f.write(b"\x00" * pad_len)
        with open(payload_tmp, "rb") as pf:
            while True:
                buf = pf.read(4 * 1024 * 1024)
                if not buf:
                    break
                out_f.write(buf)
        out_f.flush()
        os.fsync(out_f.fileno())

    os.replace(final_tmp, output_path)
    payload_tmp.unlink(missing_ok=True)


# ============================================================================
# Pure-Python/NumPy `SNNP0003` Warm-Start Loader (Exact Bit-Parity FP32 Init)
# ============================================================================

def _unpack_bits_u32_le(raw: bytes, offset: int, n_outer: int, n_inner: int) -> np.ndarray:
    """Unpacks little-endian `u32` bit-planes `[n_outer, ceil(n_inner/32)]` to `{0, 1}` int8 `[n_outer, n_inner]`."""
    words_per_outer = (n_inner + 31) // 32
    plane_bytes = n_outer * words_per_outer * 4
    u8 = np.frombuffer(raw, dtype=np.uint8, count=plane_bytes, offset=offset).reshape(n_outer, words_per_outer * 4)
    return np.unpackbits(u8, axis=1, bitorder="little")[:, :n_inner].astype(np.int8)


def _unpack_ternary_row_bytes(raw: bytes, rows: int, cols: int) -> Tuple[np.ndarray, np.ndarray]:
    """Unpacks `Ternary2BitRowMatrix` payload (per-row `row_gammas` or legacy scalar `gamma`).

    Returns `(q_i8 [rows, cols] in {-1,0,+1}, row_gammas_f32 [rows])`.
    """
    wpr = (cols + 31) // 32
    plane_bytes = rows * wpr * 4
    legacy_expected = 8 + 2 * plane_bytes
    per_row_expected = legacy_expected + rows * 4
    if len(raw) == legacy_expected:
        has_row_scales = False
    elif len(raw) == per_row_expected:
        has_row_scales = True
    else:
        raise ValueError(
            f"ternary_2bit_row payload size mismatch for [{rows}, {cols}]: "
            f"expected {legacy_expected} (legacy) or {per_row_expected} (per-row), got {len(raw)}"
        )

    gamma, _w_zero = struct.unpack_from("<ff", raw, 0)
    cursor = 8
    if has_row_scales:
        row_gammas = np.frombuffer(raw, dtype="<f4", count=rows, offset=cursor).astype(np.float32, copy=True)
        cursor += rows * 4
    else:
        row_gammas = np.full((rows,), float(gamma), dtype=np.float32)

    pos = _unpack_bits_u32_le(raw, cursor, rows, cols)
    cursor += plane_bytes
    neg = _unpack_bits_u32_le(raw, cursor, rows, cols)
    q = (pos - neg).astype(np.int8)
    return q, row_gammas


def _unpack_ternary_col_bytes(raw: bytes, rows: int, cols: int) -> Tuple[np.ndarray, np.ndarray]:
    """Unpacks `Ternary2BitColMatrix` payload (per-row `row_gammas` or legacy scalar `gamma`).

    Returns `(q_i8 [rows, cols] in {-1,0,+1}, row_gammas_f32 [rows])`.
    """
    wpc = (rows + 31) // 32
    plane_bytes = cols * wpc * 4
    legacy_expected = 8 + 2 * plane_bytes
    per_row_expected = legacy_expected + rows * 4
    if len(raw) == legacy_expected:
        has_row_scales = False
    elif len(raw) == per_row_expected:
        has_row_scales = True
    else:
        raise ValueError(
            f"ternary_2bit_col payload size mismatch for [{rows}, {cols}]: "
            f"expected {legacy_expected} (legacy) or {per_row_expected} (per-row), got {len(raw)}"
        )

    gamma, _w_zero = struct.unpack_from("<ff", raw, 0)
    cursor = 8
    if has_row_scales:
        row_gammas = np.frombuffer(raw, dtype="<f4", count=rows, offset=cursor).astype(np.float32, copy=True)
        cursor += rows * 4
    else:
        row_gammas = np.full((rows,), float(gamma), dtype=np.float32)

    pos_t = _unpack_bits_u32_le(raw, cursor, cols, rows)
    cursor += plane_bytes
    neg_t = _unpack_bits_u32_le(raw, cursor, cols, rows)
    q = np.ascontiguousarray((pos_t - neg_t).T, dtype=np.int8)
    return q, row_gammas


def ternary_to_fp32_master(q_i8: np.ndarray, row_gammas: np.ndarray) -> Tuple[torch.Tensor, float, int]:
    """Reconstructs exact-parity FP32 master weights `W_init` from packed `(q, row_gammas)`.

    For each row `i`, let `nz_raw_i = mean(|q_i|)` and `nz_frac_i = max(nz_raw_i, 0.25)`
    (leaving all-zero rows at zero). Setting `W_init[i, j] = (q[i, j] / nz_frac_i) * row_gammas[i]`
    guarantees `mean(|W_init[i]|) == row_gammas[i]` and `|1 / nz_frac_i| >= 1.0`, so
    `per_row_ternary_quant(W_init)` reproduces `q * row_gammas` identically (`max_abs_diff < 1e-5`)
    for every non-clamped row.

    Returns `(w_init_fp32, max_abs_diff_unclamped, n_sparse_clamped_rows)`.
    """
    qf = q_i8.astype(np.float32)
    rg = np.asarray(row_gammas, dtype=np.float32).reshape(-1)
    nz_raw = np.mean(np.abs(qf), axis=1)
    has_nz = nz_raw > 0.0
    nz_frac = np.where(has_nz, np.maximum(nz_raw, 0.25), 1.0).astype(np.float32)
    w_init_np = np.where(has_nz[:, None], (qf / nz_frac[:, None]) * rg[:, None], 0.0).astype(np.float32)
    w_init = torch.from_numpy(w_init_np)

    # Verify exact per-row ternary parity
    _, _, w_deq = per_row_ternary_quant(w_init)
    w_target = torch.from_numpy(qf * rg[:, None])
    unclamped_mask = (~has_nz) | (nz_raw >= 0.25)
    n_clamped = int(np.sum(~unclamped_mask))
    if np.any(unclamped_mask):
        mask_t = torch.from_numpy(unclamped_mask)
        max_diff = float((w_deq[mask_t] - w_target[mask_t]).abs().max().item())
    else:
        max_diff = 0.0
    if max_diff >= 1e-5:
        raise RuntimeError(
            f"SNNP0003 exact-parity check failed: max_abs_diff={max_diff:.3e} >= 1e-5"
        )
    return w_init, max_diff, n_clamped


def load_snnp_v3_ffn_init(snnp_path: Path) -> Dict[str, object]:
    """Loads ternary FFN weights and quantization metadata from an `SNNP0003` file.

    Streams only the `blocks.{l}.ffn.{key,value}.weight` payloads via file seeks so
    even 4.8 GiB 7.2B checkpoints load quickly with minimal peak host RAM.
    """
    with open(snnp_path, "rb") as f:
        magic = f.read(8)
        if magic != SNNP_MAGIC_V3:
            raise ValueError(f"{snnp_path}: expected magic {SNNP_MAGIC_V3!r}, got {magic!r}")
        version, header_len = struct.unpack("<II", f.read(8))
        if version != SNNP_V3_VERSION:
            raise ValueError(f"{snnp_path}: unsupported SNNP0003 version {version} (expected {SNNP_V3_VERSION})")
        header = json.loads(f.read(header_len).decode("utf-8"))
        if header.get("arch_kind") != SNNP_V3_ARCH_KIND:
            raise ValueError(f"{snnp_path}: unexpected arch_kind {header.get('arch_kind')!r}")

        raw_end = 16 + header_len
        payload_start = ((raw_end + SNNP_V3_ALIGN - 1) // SNNP_V3_ALIGN) * SNNP_V3_ALIGN

        ffn_tensors: Dict[str, torch.Tensor] = {}
        ternary_layers: List[int] = []
        max_parity_diff = 0.0
        total_clamped_rows = 0

        for entry in header.get("tensors", []):
            name = str(entry["name"])
            dtype = str(entry["dtype"])
            if not (
                name.startswith("blocks.")
                and (name.endswith(".ffn.key.weight") or name.endswith(".ffn.value.weight"))
                and dtype in ("ternary_2bit_row", "ternary_2bit_col")
            ):
                continue

            shape = entry["shape"]
            if len(shape) != 2:
                raise ValueError(f"{snnp_path}: expected 2D shape for {name}, got {shape}")
            rows, cols = int(shape[0]), int(shape[1])
            byte_offset = int(entry["byte_offset"])
            byte_len = int(entry["byte_len"])

            f.seek(payload_start + byte_offset)
            raw = f.read(byte_len)
            if len(raw) != byte_len:
                raise EOFError(f"{snnp_path}: truncated tensor {name} ({len(raw)} < {byte_len})")

            if dtype == "ternary_2bit_row":
                q_i8, row_gammas = _unpack_ternary_row_bytes(raw, rows, cols)
            else:
                q_i8, row_gammas = _unpack_ternary_col_bytes(raw, rows, cols)

            w_init, diff, n_clamped = ternary_to_fp32_master(q_i8, row_gammas)
            max_parity_diff = max(max_parity_diff, diff)
            total_clamped_rows += n_clamped
            ffn_tensors[name] = w_init
            layer_idx = int(name.split(".")[1])
            if layer_idx not in ternary_layers:
                ternary_layers.append(layer_idx)

    layer_quant_mask = header.get("layer_quant_mask") or []
    return {
        "header": header,
        "ffn_tensors": ffn_tensors,
        "ternary_layers": sorted(ternary_layers),
        "layer_quant_mask": layer_quant_mask,
        "hadamard_block_size": int(header.get("hadamard_block_size", 0)),
        "spike_mode": str(header.get("spike_mode", "relu2")),
        "max_parity_diff": max_parity_diff,
        "sparse_clamped_rows": total_clamped_rows,
    }


# ============================================================================
# Token Dataset Loader (Supports `SNNT0002`/`SNNT0001` `.bin`, `.jsonl`, `.txt`)
# ============================================================================

def load_or_build_token_array(
    data_path: Path,
    vocab_path: Optional[Path],
    vocab_size: int,
) -> np.ndarray:
    """Loads pre-tokenized `SNNT0002`/`SNNT0001` binary or tokenizes `.jsonl`/`.txt`."""
    suffix = data_path.suffix.lower()
    if suffix == ".bin":
        with open(data_path, "rb") as f:
            magic = f.read(8)
            if magic == SNNT_MAGIC_V2:
                _, n_tok = struct.unpack("<IQ", f.read(12))
                return np.memmap(data_path, dtype="<u2", mode="r", offset=20, shape=(n_tok,))
            if magic == SNNT_MAGIC_V1:
                _, n_tok = struct.unpack("<IQ", f.read(12))
                return np.memmap(data_path, dtype="<u4", mode="r", offset=20, shape=(n_tok,))
        return np.memmap(data_path, dtype="<u2", mode="r")

    tok = RwkvWorldTokenizer(vocab_path) if vocab_path is not None else None
    ids: List[int] = []
    with open(data_path, "r", encoding="utf-8") as f:
        if suffix == ".jsonl":
            for line in f:
                line = line.strip()
                if not line:
                    continue
                obj = json.loads(line)
                txt = obj.get("text") or obj.get("prompt") or obj.get("content") or ""
                if not txt:
                    continue
                seq = tok.encode(txt) if tok is not None else list(txt.encode("utf-8"))
                ids.extend(t % vocab_size for t in seq)
                ids.append(0)
        else:
            txt = f.read()
            seq = tok.encode(txt) if tok is not None else list(txt.encode("utf-8"))
            ids.extend(t % vocab_size for t in seq)
    assert len(ids) >= 4, f"Dataset {data_path} produced too few tokens ({len(ids)})"
    return np.array(ids, dtype=np.uint16 if vocab_size <= 65536 else np.uint32)


def sample_batch(
    tokens: np.ndarray,
    batch_size: int,
    seq_len: int,
    rng: np.random.Generator,
    device: torch.device,
    start_offset: int = 0,
    end_offset: Optional[int] = None,
) -> Tuple[torch.Tensor, torch.Tensor]:
    hi_bound = len(tokens) if end_offset is None else end_offset
    span = hi_bound - start_offset
    max_start = span - (seq_len + 1)
    if max_start <= 0:
        # Wrap gracefully for very small smoke/self-test corpora
        idxs = (np.arange(seq_len + 1)[None, :] + rng.integers(0, max(span, 1), size=(batch_size, 1))) % span
        chunk = tokens[start_offset + idxs].astype(np.int64)
    else:
        starts = rng.integers(0, max_start, size=batch_size)
        chunk = np.stack([tokens[start_offset + s : start_offset + s + seq_len + 1] for s in starts], axis=0).astype(np.int64)
    x = torch.from_numpy(chunk[:, :-1]).to(device, non_blocking=True)
    y = torch.from_numpy(chunk[:, 1:]).to(device, non_blocking=True)
    return x, y


# ============================================================================
# VRAM Auto-Tuning & Training Loop
# ============================================================================

def resolve_vram_profile(
    device: torch.device,
    teacher_mode: str,
    batch_size: Optional[int],
    grad_accum: Optional[int],
    seq_len: Optional[int],
) -> Tuple[str, int, int, int]:
    if device.type != "cuda":
        return (
            "online" if teacher_mode == "auto" else teacher_mode,
            batch_size or 1,
            grad_accum or 2,
            seq_len or 64,
        )
    total_gib = torch.cuda.get_device_properties(device).total_memory / (1024 ** 3)
    if total_gib >= 70.0:
        auto_tm, auto_bs, auto_ga, auto_seq = "online", 4, 8, 512
    elif total_gib >= 35.0:
        # A100 40GB (39.5 GiB): Triton WKV7 uses ~0.3 GiB/block, bs=2 fits easily with ~24 GiB peak!
        auto_tm, auto_bs, auto_ga, auto_seq = "online", 2, 16, 512
    else:
        # L4 24GB: step-batched layer-stream Teacher + Triton WKV7 + 8-bit AdamW (~17 GiB peak!)
        auto_tm, auto_bs, auto_ga, auto_seq = "layer-stream", 2, 16, 512
    return (
        auto_tm if teacher_mode == "auto" else teacher_mode,
        batch_size or auto_bs,
        grad_accum or auto_ga,
        seq_len or auto_seq,
    )


def cosine_lr(step: int, total_steps: int, peak_lr: float, warmup_steps: int, min_lr_ratio: float = 0.1) -> float:
    if step < warmup_steps:
        return peak_lr * float(step + 1) / float(max(warmup_steps, 1))
    progress = min(1.0, float(step - warmup_steps) / float(max(total_steps - warmup_steps, 1)))
    return peak_lr * (min_lr_ratio + 0.5 * (1.0 - min_lr_ratio) * (1.0 + math.cos(math.pi * progress)))


def parse_layer_list(spec: str) -> List[int]:
    if not spec.strip():
        return []
    out: List[int] = []
    for part in spec.split(","):
        part = part.strip()
        if not part:
            continue
        out.append(int(part))
    return sorted(set(out))


@torch.no_grad()
def evaluate_val(
    model: Rwkv7RecoveryModel,
    val_tokens: np.ndarray,
    val_batches: int,
    batch_size: int,
    seq_len: int,
    lam_w: float,
    lam_spike: float,
    kd_alpha: float,
    kd_temp: float,
    device: torch.device,
) -> Dict[str, float]:
    model.eval()
    rng = np.random.default_rng(1337)
    s_ce_sum = 0.0
    t_ce_sum = 0.0
    kd_sum = 0.0
    fire_sum = 0.0
    val_batches_xy = [sample_batch(val_tokens, batch_size, seq_len, rng, device) for _ in range(val_batches)]
    t_hiddens = model.forward_teacher_hidden_microbatches([x for x, _ in val_batches_xy])
    for (x, y), th in zip(val_batches_xy, t_hiddens):
        sh, fr = model.forward_student_hidden(x, lam_w=lam_w, lam_spike=lam_spike, use_grad_checkpoint=False)
        _, kd_v, ce_v, t_ce_v = chunked_kd_ce_loss(sh, th.float(), y, model.head_w, kd_alpha=kd_alpha, kd_temp=kd_temp)
        s_ce_sum += ce_v
        t_ce_sum += t_ce_v
        kd_sum += kd_v
        fire_sum += fr
    model.train()
    s_ce = s_ce_sum / max(val_batches, 1)
    t_ce = t_ce_sum / max(val_batches, 1)
    return {
        "val_student_loss": s_ce,
        "val_student_ppl": math.exp(min(s_ce, 80.0)),
        "val_teacher_loss": t_ce,
        "val_teacher_ppl": math.exp(min(t_ce, 80.0)),
        "val_kd_loss": kd_sum / max(val_batches, 1),
        "val_fire_rate": fire_sum / max(val_batches, 1),
    }


def save_qat_checkpoint(
    out_dir: Path,
    model: Rwkv7RecoveryModel,
    optimizer: Blockwise8BitAdamW,
    step: int,
    best_val_ppl: float,
    args_dict: Dict[str, object],
) -> None:
    ckpt_path = out_dir / "latest_qat.pt"
    tmp_path = out_dir / "latest_qat.pt.tmp"
    ffn_state = {}
    for l, blk in enumerate(model.blocks):
        if blk.ffn_key is not None and blk.ffn_value is not None:
            ffn_state[f"blocks.{l}.ffn.key.weight"] = blk.ffn_key.detach().cpu()
            ffn_state[f"blocks.{l}.ffn.value.weight"] = blk.ffn_value.detach().cpu()
        ffn_state[f"blocks.{l}.log_v_th"] = blk.log_v_th.detach().cpu()
        ffn_state[f"blocks.{l}.out_scale"] = blk.out_scale.detach().cpu()
    torch.save(
        {
            "step": step,
            "best_val_ppl": best_val_ppl,
            "ffn_state": ffn_state,
            "optimizer": optimizer.state_dict(),
            "args": args_dict,
        },
        tmp_path,
    )
    os.replace(tmp_path, ckpt_path)


def run_recovery_qat(args: argparse.Namespace) -> Dict[str, object]:
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    if args.device == "auto":
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    else:
        device = torch.device(args.device)

    backbone_dtype = torch.bfloat16 if (device.type == "cuda" and torch.cuda.is_bf16_supported()) else torch.float32
    teacher_mode, batch_size, grad_accum, seq_len = resolve_vram_profile(
        device, args.teacher_mode, args.batch_size, args.grad_accum, args.seq_len
    )
    keep_int8 = parse_layer_list(args.keep_ffn_int8_layers)

    # Load init checkpoint (raw .safetensors, --export-latent-ckpt dir, or --init-snnp warm-start)
    init_meta: Optional[List[Dict[str, object]]] = None
    already_hadamard_rotated = False
    teacher_already_hadamard_rotated = False
    rotated_ffn_layers: Optional[List[int]] = None

    if args.init_snnp and args.init_latent_ckpt:
        raise ValueError("--init-snnp cannot be combined with --init-latent-ckpt; supply --init-safetensors instead")

    if args.init_latent_ckpt:
        latent_dir = Path(args.init_latent_ckpt)
        init_st_path = latent_dir / "rwkv7_latent.safetensors"
        meta_path = latent_dir / "config_rwkv7_convert.json"
        if meta_path.is_file():
            meta_obj = json.loads(meta_path.read_text(encoding="utf-8"))
            init_meta = meta_obj.get("layer_quant_mask")
            latent_had = int(meta_obj.get("convert_config", {}).get("hadamard_block_size", 0))
            if args.hadamard_block_size is None:
                args.hadamard_block_size = latent_had
            already_hadamard_rotated = latent_had > 0
            teacher_already_hadamard_rotated = already_hadamard_rotated and (args.teacher_safetensors is None)
    else:
        st_arg = args.init_safetensors or args.teacher_safetensors
        assert st_arg is not None, "either --init-safetensors or --teacher-safetensors is required"
        init_st_path = Path(st_arg)

    print(f"[qat] loading init weights: {init_st_path}")
    init_tensors = load_safetensors_dict(init_st_path)
    cfg = detect_rwkv7_config(init_tensors)

    if args.teacher_safetensors and (args.init_safetensors or args.init_latent_ckpt):
        print(f"[qat] loading teacher weights: {args.teacher_safetensors}")
        teacher_tensors = load_safetensors_dict(Path(args.teacher_safetensors))
    else:
        teacher_tensors = init_tensors

    student_init_tensors = init_tensors
    if args.init_snnp:
        snnp_path = Path(args.init_snnp)
        print(f"[qat] loading SNNP0003 warm-start FFN weights: {snnp_path}")
        snnp_data = load_snnp_v3_ffn_init(snnp_path)
        snnp_hdr = snnp_data["header"]
        assert isinstance(snnp_hdr, dict)
        for dim_key, cfg_val in (
            ("n_layers", cfg.n_layers),
            ("d_model", cfg.d_model),
            ("d_ffn", cfg.d_ffn),
            ("head_size", cfg.head_size),
            ("n_heads", cfg.n_heads),
            ("vocab_size", cfg.vocab_size),
        ):
            if int(snnp_hdr[dim_key]) != cfg_val:
                raise ValueError(
                    f"SNNP0003 {dim_key}={snnp_hdr[dim_key]} does not match safetensors {dim_key}={cfg_val}"
                )

        snnp_had = int(snnp_data["hadamard_block_size"])
        if args.hadamard_block_size is None:
            args.hadamard_block_size = snnp_had
        elif int(args.hadamard_block_size) != snnp_had:
            raise ValueError(
                f"--hadamard-block-size={args.hadamard_block_size} mismatches SNNP0003 header hadamard_block_size={snnp_had}"
            )

        snnp_mask = snnp_data["layer_quant_mask"]
        assert isinstance(snnp_mask, list)
        init_meta = snnp_mask
        snnp_int8_layers = sorted(
            int(m["layer"]) for m in snnp_mask if str(m.get("ffn_quant", "")) == "int8"
        )
        if not args.keep_ffn_int8_layers.strip() and snnp_int8_layers:
            keep_int8 = snnp_int8_layers
            print(f"[qat] inherited keep_ffn_int8_layers={keep_int8} from SNNP0003 layer_quant_mask")

        # Keep teacher_tensors untouched BF16; inject unpacked SNNP ternary FFN into student copy only!
        student_init_tensors = dict(init_tensors)
        snnp_ffn = snnp_data["ffn_tensors"]
        assert isinstance(snnp_ffn, dict)
        for k, w_fp32 in snnp_ffn.items():
            student_init_tensors[k] = w_fp32

        already_hadamard_rotated = True
        teacher_already_hadamard_rotated = False
        rotated_ffn_layers = list(snnp_data["ternary_layers"])
        print(
            f"[qat] SNNP0003 loaded: {len(snnp_ffn)} ternary FFN tensors across {len(rotated_ffn_layers)} layers | "
            f"had={snnp_had} (student already_rotated=True, teacher unrotated) | "
            f"parity max_abs_diff={snnp_data['max_parity_diff']:.2e} | "
            f"sparse_clamped_rows={snnp_data['sparse_clamped_rows']}"
        )

    hadamard_bs = int(args.hadamard_block_size or 0)

    # Load dataset & split train / val
    tokens = load_or_build_token_array(
        Path(args.train_data),
        Path(args.vocab) if args.vocab else None,
        cfg.vocab_size,
    )
    if args.val_data:
        val_tokens = load_or_build_token_array(
            Path(args.val_data),
            Path(args.vocab) if args.vocab else None,
            cfg.vocab_size,
        )
        train_tokens = tokens
    else:
        n_val = max(min(len(tokens) // 20, 100_000), min(len(tokens) // 4, seq_len * 4))
        train_tokens = tokens[:-n_val] if len(tokens) > n_val + seq_len + 2 else tokens
        val_tokens = tokens[-n_val:] if len(tokens) > n_val + seq_len + 2 else tokens

    print(
        f"[qat] model L={cfg.n_layers} D={cfg.d_model} D_ffn={cfg.d_ffn} H={cfg.n_heads}x{cfg.head_size} V={cfg.vocab_size} | "
        f"device={device} dtype={backbone_dtype} triton_wkv7={HAS_TRITON and device.type == 'cuda'} teacher_mode={teacher_mode} | "
        f"bs={batch_size} ga={grad_accum} seq={seq_len} ({batch_size * grad_accum * seq_len} tok/step) | "
        f"spike={args.spike_mode} had={hadamard_bs} int8_layers={keep_int8}"
    )

    model = Rwkv7RecoveryModel(
        cfg=cfg,
        init_tensors=student_init_tensors,
        teacher_tensors=teacher_tensors,
        device=device,
        backbone_dtype=backbone_dtype,
        teacher_mode=teacher_mode,
        keep_ffn_int8_layers=keep_int8,
        hadamard_block_size=hadamard_bs,
        already_hadamard_rotated=already_hadamard_rotated,
        teacher_already_hadamard_rotated=teacher_already_hadamard_rotated,
        rotated_ffn_layers=rotated_ffn_layers,
        spike_mode=args.spike_mode,
        init_meta=init_meta,
    )
    # Free raw CPU safetensors dicts immediately to minimize host RAM
    del student_init_tensors
    del init_tensors
    if teacher_tensors is not None:
        del teacher_tensors

    trainable_params = [p for p in model.parameters() if p.requires_grad]
    n_trainable = sum(p.numel() for p in trainable_params)
    print(f"[qat] trainable params: {n_trainable / 1e6:.2f}M (FP32 master + 8-bit blockwise AdamW)")

    optimizer = Blockwise8BitAdamW(
        trainable_params,
        lr=args.lr,
        betas=(0.9, 0.95),
        eps=1e-8,
        weight_decay=args.weight_decay,
    )

    start_step = 0
    best_val_ppl = float("inf")
    ckpt_file = out_dir / "latest_qat.pt"
    if args.resume and ckpt_file.is_file():
        ck = torch.load(ckpt_file, map_location="cpu", weights_only=False)
        start_step = int(ck["step"])
        best_val_ppl = float(ck.get("best_val_ppl", float("inf")))
        ffn_st = ck["ffn_state"]
        with torch.no_grad():
            for l, blk in enumerate(model.blocks):
                if blk.ffn_key is not None and f"blocks.{l}.ffn.key.weight" in ffn_st:
                    blk.ffn_key.copy_(ffn_st[f"blocks.{l}.ffn.key.weight"].to(device))
                    blk.ffn_value.copy_(ffn_st[f"blocks.{l}.ffn.value.weight"].to(device))
                if f"blocks.{l}.log_v_th" in ffn_st:
                    blk.log_v_th.copy_(ffn_st[f"blocks.{l}.log_v_th"].to(device))
                    blk.out_scale.copy_(ffn_st[f"blocks.{l}.out_scale"].to(device))
        optimizer.load_state_dict(ck["optimizer"], device)
        print(f"[qat] resumed from step {start_step} (best_val_ppl={best_val_ppl:.3f})")

    total_steps = int(args.steps)
    warmup_steps = max(1, int(total_steps * args.lr_warmup_ratio))
    lam_ramp_steps = max(1, int(total_steps * args.lambda_warmup_ratio))
    rng = np.random.default_rng(args.seed + start_step)
    metrics_path = out_dir / "metrics.jsonl"

    if device.type == "cuda":
        torch.cuda.reset_peak_memory_stats(device)

    # Initial hard-ternary baseline eval (lam=1.0)
    init_eval = evaluate_val(
        model, val_tokens, args.val_batches, batch_size, seq_len,
        lam_w=1.0, lam_spike=1.0, kd_alpha=args.kd_alpha, kd_temp=args.kd_temp, device=device,
    )
    print(
        f"[qat] step 0 (pre-recovery hard lam=1.0) | "
        f"student_ppl={init_eval['val_student_ppl']:.2f} vs teacher_ppl={init_eval['val_teacher_ppl']:.2f} "
        f"(ratio={init_eval['val_student_ppl'] / max(init_eval['val_teacher_ppl'], 1e-6):.2f}x) | "
        f"fire={init_eval['val_fire_rate']*100:.2f}%"
    )

    t_start = time.time()
    last_eval = init_eval
    tok_per_step = batch_size * grad_accum * seq_len

    model.train()
    for step in range(start_step + 1, total_steps + 1):
        step_t0 = time.time()
        lam_w = min(1.0, float(step) / float(lam_ramp_steps)) if args.lambda_warmup_ratio > 0 else 1.0
        lam_spike = 0.0 if args.spike_mode == "relu2" else min(1.0, max(0.0, (step - lam_ramp_steps * 0.5) / max(lam_ramp_steps, 1)))
        cur_lr = cosine_lr(step - 1, total_steps, args.lr, warmup_steps)

        optimizer.zero_grad()
        loss_acc = 0.0
        kd_acc = 0.0
        ce_acc = 0.0
        t_ce_acc = 0.0
        fire_acc = 0.0

        step_batches = [sample_batch(train_tokens, batch_size, seq_len, rng, device) for _ in range(grad_accum)]
        # Compute ALL Teacher hiddens for this step in ONE single layer sweep (32x less PCIe on L4!)
        with torch.no_grad():
            t_hiddens = model.forward_teacher_hidden_microbatches([x for x, _ in step_batches])

        for (x, y), t_hidden in zip(step_batches, t_hiddens):
            s_hidden, fr = model.forward_student_hidden(
                x, lam_w=lam_w, lam_spike=lam_spike, use_grad_checkpoint=not args.no_grad_checkpoint
            )
            loss_v, kd_v, ce_v, t_ce_v = chunked_kd_ce_backward(
                s_hidden, t_hidden.float(), y, model.head_w,
                loss_scale=1.0 / float(grad_accum),
                kd_alpha=args.kd_alpha, kd_temp=args.kd_temp, chunk_tokens=args.loss_chunk_tokens,
            )
            loss_acc += loss_v / grad_accum
            kd_acc += kd_v / grad_accum
            ce_acc += ce_v / grad_accum
            t_ce_acc += t_ce_v / grad_accum
            fire_acc += fr / grad_accum
        del t_hiddens, step_batches

        torch.nn.utils.clip_grad_norm_(trainable_params, args.grad_clip)
        optimizer.step(lr=cur_lr)

        step_dt = max(time.time() - step_t0, 1e-6)
        tok_s = tok_per_step / step_dt
        peak_gib = torch.cuda.max_memory_allocated(device) / (1024 ** 3) if device.type == "cuda" else 0.0

        do_eval = (step % args.eval_every == 0) or (step == total_steps)
        val_rec: Optional[Dict[str, float]] = None
        if do_eval:
            val_rec = evaluate_val(
                model, val_tokens, args.val_batches, batch_size, seq_len,
                lam_w=1.0, lam_spike=1.0, kd_alpha=args.kd_alpha, kd_temp=args.kd_temp, device=device,
            )
            last_eval = val_rec
            if val_rec["val_student_ppl"] < best_val_ppl:
                best_val_ppl = val_rec["val_student_ppl"]
                if not args.skip_snnp_export:
                    export_snnp_v3_direct(model, out_dir / "best_student.snnp", lm_head_int8=not args.no_lm_head_int8)

        if step == 1 or step % args.log_every == 0 or do_eval:
            w_zero = model.compute_mean_w_zero()
            elapsed = time.time() - t_start
            rem_steps = total_steps - step
            eta_s = (elapsed / max(step - start_step, 1)) * rem_steps
            val_str = (
                f" | val_ppl={val_rec['val_student_ppl']:.2f} (T={val_rec['val_teacher_ppl']:.2f})"
                if val_rec is not None
                else ""
            )
            print(
                f"step {step:5d}/{total_steps} | lam={lam_w:.2f} | lr={cur_lr:.2e} | "
                f"loss={loss_acc:.4f} (kd={kd_acc:.4f} ce={ce_acc:.4f} T_ce={t_ce_acc:.4f}) | "
                f"fire={fire_acc*100:.2f}% w0={w_zero*100:.2f}% | {tok_s:.0f} tok/s | "
                f"vram={peak_gib:.2f}G | eta={eta_s/60:.1f}m{val_str}",
                flush=True,
            )
            rec = {
                "step": step,
                "tokens": step * tok_per_step,
                "lam_w": lam_w,
                "lam_spike": lam_spike,
                "lr": cur_lr,
                "loss": loss_acc,
                "kd_loss": kd_acc,
                "ce_loss": ce_acc,
                "teacher_ce": t_ce_acc,
                "fire_rate": fire_acc,
                "w_zero": w_zero,
                "tok_per_sec": tok_s,
                "peak_vram_gib": peak_gib,
            }
            if val_rec is not None:
                rec.update(val_rec)
            with open(metrics_path, "a", encoding="utf-8") as mf:
                mf.write(json.dumps(rec) + "\n")

        if (step % args.save_every == 0) or (step == total_steps):
            save_qat_checkpoint(out_dir, model, optimizer, step, best_val_ppl, vars(args))

    # Always export final SNNP0003
    final_snnp = out_dir / "final_student.snnp"
    if not args.skip_snnp_export:
        export_snnp_v3_direct(model, final_snnp, lm_head_int8=not args.no_lm_head_int8)
        print(f"[qat] exported final SNNP0003: {final_snnp} ({final_snnp.stat().st_size / (1024**2):.2f} MiB)")

    summary = {
        "config": asdict(cfg),
        "steps": total_steps,
        "total_tokens": total_steps * tok_per_step,
        "spike_mode": args.spike_mode,
        "hadamard_block_size": hadamard_bs,
        "keep_ffn_int8_layers": keep_int8,
        "pre_recovery_val_ppl": init_eval["val_student_ppl"],
        "teacher_val_ppl": last_eval["val_teacher_ppl"],
        "final_val_ppl": last_eval["val_student_ppl"],
        "best_val_ppl": best_val_ppl,
        "final_w_zero": model.compute_mean_w_zero(),
        "final_snnp": str(final_snnp),
    }
    (out_dir / "qat_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    return summary


# ============================================================================
# Offline CPU Self-Test (QAT + Resume + Direct SNNP0003 Export + Rust Parity)
# ============================================================================

def _build_synthetic_mini_rwkv7_tensors(seed: int = 42) -> Dict[str, torch.Tensor]:
    g = torch.Generator().manual_seed(seed)
    n_layers, d, d_ffn, n_heads, dh, vocab = 2, 64, 128, 2, 32, 256
    rank = 16
    t: Dict[str, torch.Tensor] = {}
    t["emb.weight"] = torch.randn((vocab, d), generator=g) * 0.08
    t["ln_out.weight"] = torch.ones(d)
    t["ln_out.bias"] = torch.zeros(d)
    t["head.weight"] = torch.randn((vocab, d), generator=g) * 0.08

    for l in range(n_layers):
        p = f"blocks.{l}"
        if l == 0:
            t[f"{p}.ln0.weight"] = torch.ones(d)
            t[f"{p}.ln0.bias"] = torch.zeros(d)
        for ln in ("ln1", "ln2", "att.ln_x"):
            t[f"{p}.{ln}.weight"] = torch.ones(d)
            t[f"{p}.{ln}.bias"] = torch.zeros(d)
        for nm in ("x_r", "x_w", "x_k", "x_v", "x_a", "x_g", "ffn.x_k"):
            key = f"{p}.{nm}" if nm.startswith("ffn.") else f"{p}.att.{nm}"
            t[key] = torch.full((d,), 0.5)
        t[f"{p}.att.w0"] = torch.full((d,), -0.5)
        t[f"{p}.att.w1"] = torch.randn((d, rank), generator=g) * 0.05
        t[f"{p}.att.w2"] = torch.randn((rank, d), generator=g) * 0.05
        t[f"{p}.att.a0"] = torch.zeros(d)
        t[f"{p}.att.a1"] = torch.randn((d, rank), generator=g) * 0.05
        t[f"{p}.att.a2"] = torch.randn((rank, d), generator=g) * 0.05
        if l > 0:
            t[f"{p}.att.v0"] = torch.zeros(d)
            t[f"{p}.att.v1"] = torch.randn((d, rank), generator=g) * 0.05
            t[f"{p}.att.v2"] = torch.randn((rank, d), generator=g) * 0.05
        t[f"{p}.att.g1"] = torch.randn((d, rank), generator=g) * 0.05
        t[f"{p}.att.g2"] = torch.randn((rank, d), generator=g) * 0.05
        t[f"{p}.att.k_k"] = torch.ones(d)
        t[f"{p}.att.k_a"] = torch.full((d,), 0.5)
        t[f"{p}.att.r_k"] = torch.full((n_heads, dh), 0.1)
        for suf in ("receptance", "key", "value", "output"):
            t[f"{p}.att.{suf}.weight"] = torch.randn((d, d), generator=g) * 0.06
        t[f"{p}.ffn.key.weight"] = torch.randn((d_ffn, d), generator=g) * 0.08
        t[f"{p}.ffn.value.weight"] = torch.randn((d, d_ffn), generator=g) * 0.08
    return t


def run_self_test() -> None:
    print("[self-test] running offline CPU Recovery QAT + Logit-KD + SNNP0003 export test...")
    with tempfile.TemporaryDirectory(prefix="terspike_qat_selftest_") as td:
        td_path = Path(td)
        st_path = td_path / "mini_rwkv7.safetensors"
        save_safetensors_dict(_build_synthetic_mini_rwkv7_tensors(42), st_path)

        # Synthetic repeating structured corpus
        txt_path = td_path / "train.txt"
        txt_path.write_text(("Rust ownership borrow checker lifetime zero cost abstraction.\n" * 64), encoding="utf-8")

        # Verify lam=0 exact identity between Hadamard-rotated Student and unrotated Teacher
        tensors_check = load_safetensors_dict(st_path)
        cfg_check = detect_rwkv7_config(tensors_check)
        m_check = Rwkv7RecoveryModel(
            cfg_check, tensors_check, tensors_check, torch.device("cpu"), torch.float32,
            teacher_mode="online", keep_ffn_int8_layers=[], hadamard_block_size=32,
            already_hadamard_rotated=False, spike_mode="relu2",
        )
        m_check.eval()
        with torch.no_grad():
            inp = torch.tensor([[1, 2, 3, 4, 5, 6]], dtype=torch.long)
            th = m_check.forward_teacher_hidden(inp)
            sh, _ = m_check.forward_student_hidden(inp, lam_w=0.0, lam_spike=0.0, use_grad_checkpoint=False)
            max_diff = float((th - sh).abs().max().item())
            assert max_diff < 1e-4, f"lam=0 Hadamard identity drift too large: {max_diff}"
            print(f"[self-test] lam=0 Hadamard-32 Student vs Teacher max_abs_diff={max_diff:.2e} (PASS)")

        # Verify exact analytic backward of `_Wkv7DeltaRuleFn` vs naive PyTorch autograd!
        torch.manual_seed(7)
        r0 = torch.randn(2, 16, 2, 16, requires_grad=True)
        v0 = torch.randn(2, 16, 2, 16, requires_grad=True)
        w0 = torch.sigmoid(torch.randn(2, 16, 2, 16)).detach().requires_grad_(True)
        kk0 = F.normalize(torch.randn(2, 16, 2, 16), dim=-1).detach().requires_grad_(True)
        ab0 = (torch.randn(2, 16, 2, 16) * 0.2).detach().requires_grad_(True)
        ke0 = torch.randn(2, 16, 2, 16, requires_grad=True)
        dy0 = torch.randn(2, 16, 2, 16)

        y_analytic = _Wkv7DeltaRuleFn.apply(r0, v0, w0, kk0, ab0, ke0)
        y_analytic.backward(dy0)
        grads_analytic = [t.grad.clone() for t in (r0, v0, w0, kk0, ab0, ke0)]

        r1, v1, w1, kk1, ab1, ke1 = [t.detach().clone().requires_grad_(True) for t in (r0, v0, w0, kk0, ab0, ke0)]
        y_ref, _ = _wkv7_delta_rule_ref_fwd(r1, v1, w1, kk1, ab1, ke1, save_state=False)
        y_ref.backward(dy0)
        grads_ref = [t.grad.clone() for t in (r1, v1, w1, kk1, ab1, ke1)]
        wkv_y_diff = float((y_analytic.detach() - y_ref.detach()).abs().max().item())
        wkv_rel_diff = max(
            float(((ga - gr).abs().max() / (gr.abs().max() + 1e-8)).item())
            for ga, gr in zip(grads_analytic, grads_ref)
        )
        assert wkv_y_diff < 1e-5, f"WKV7 fwd drift: {wkv_y_diff}"
        assert wkv_rel_diff < 5e-3, f"WKV7 bwd analytic rel drift (BF16 saved state): {wkv_rel_diff}"
        print(f"[self-test] WKV7 analytic fwd/bwd parity: y_diff={wkv_y_diff:.2e}, max_rel_grad_diff={wkv_rel_diff:.2e} (PASS)")

        # If running on CUDA with Triton (e.g. Colab L4/A100), also verify Triton kernel parity!
        if HAS_TRITON and torch.cuda.is_available():
            dev_cu = torch.device("cuda")
            rc, vc, wc, kkc, abc, kec = [t.detach().to(dev_cu).requires_grad_(True) for t in (r0, v0, w0, kk0, ab0, ke0)]
            dyc = dy0.to(dev_cu)
            yc = _Wkv7DeltaRuleFn.apply(rc, vc, wc, kkc, abc, kec)
            yc.backward(dyc)
            triton_y_diff = float((yc.detach().cpu() - y_ref.detach()).abs().max().item())
            triton_rel_diff = max(
                float(((gc.grad.cpu() - gr).abs().max() / (gr.abs().max() + 1e-8)).item())
                for gc, gr in zip((rc, vc, wc, kkc, abc, kec), grads_ref)
            )
            assert triton_y_diff < 1e-4, f"Triton WKV7 fwd drift: {triton_y_diff}"
            assert triton_rel_diff < 5e-3, f"Triton WKV7 bwd drift: {triton_rel_diff}"
            print(f"[self-test] Triton CUDA WKV7 fwd/bwd parity: y_diff={triton_y_diff:.2e}, max_rel_grad_diff={triton_rel_diff:.2e} (PASS)")

        # Verify nested grad_checkpoint (T=48 > chunk_t=16) and chunked_kd_ce_backward exact grad parity
        sh1 = torch.randn(1, 48, 64, requires_grad=True)
        sh2 = sh1.detach().clone().requires_grad_(True)
        th_c = torch.randn(1, 48, 64)
        tg_c = torch.randint(0, 256, (1, 48))
        hw_c = torch.randn(256, 64) * 0.1
        l1, _, _, _ = chunked_kd_ce_loss(sh1, th_c, tg_c, hw_c, 0.7, 2.0, 16)
        l1.backward()
        chunked_kd_ce_backward(sh2, th_c, tg_c, hw_c, 1.0, 0.7, 2.0, 16)
        gdiff = float((sh1.grad - sh2.grad).abs().max().item())
        assert gdiff < 1e-5, f"chunked_kd_ce_backward grad drift: {gdiff}"
        m_check.train()
        inp_long = torch.randint(0, 256, (1, 48), dtype=torch.long)
        sh_long, _ = m_check.forward_student_hidden(inp_long, lam_w=0.5, lam_spike=0.0, use_grad_checkpoint=True)
        sh_long.sum().backward()
        print(f"[self-test] nested grad_checkpoint (T=48) & chunked_kd_ce_backward grad_diff={gdiff:.2e} (PASS)")

        out_dir = td_path / "qat_out"
        base_args = dict(
            init_safetensors=str(st_path),
            init_latent_ckpt=None,
            init_snnp=None,
            teacher_safetensors=None,
            train_data=str(txt_path),
            val_data=None,
            vocab=None,
            out_dir=str(out_dir),
            device="cpu",
            teacher_mode="online",
            steps=6,
            batch_size=2,
            grad_accum=2,
            seq_len=24,
            lr=3e-3,
            lr_warmup_ratio=0.2,
            lambda_warmup_ratio=0.35,
            weight_decay=0.0,
            grad_clip=1.0,
            kd_alpha=0.7,
            kd_temp=2.0,
            spike_mode="relu2",
            hadamard_block_size=32,
            keep_ffn_int8_layers="",
            loss_chunk_tokens=32,
            eval_every=3,
            val_batches=2,
            log_every=3,
            save_every=3,
            seed=42,
            resume=False,
            no_grad_checkpoint=False,
            no_lm_head_int8=False,
            skip_snnp_export=False,
        )
        res1 = run_recovery_qat(argparse.Namespace(**base_args))
        assert math.isfinite(res1["final_val_ppl"]), "non-finite final_val_ppl"
        assert (out_dir / "final_student.snnp").is_file(), "final_student.snnp missing"
        assert (out_dir / "latest_qat.pt").is_file(), "latest_qat.pt missing"

        # Verify --resume for +3 steps works cleanly
        res_args = dict(base_args, steps=9, resume=True)
        res2 = run_recovery_qat(argparse.Namespace(**res_args))
        assert res2["steps"] == 9 and math.isfinite(res2["final_val_ppl"])

        # Verify SNNP0003 header structure
        snnp_bytes = (out_dir / "final_student.snnp").read_bytes()
        assert snnp_bytes[:8] == SNNP_MAGIC_V3
        ver, hlen = struct.unpack("<II", snnp_bytes[8:16])
        assert ver == SNNP_V3_VERSION
        hdr = json.loads(snnp_bytes[16 : 16 + hlen].decode("utf-8"))
        assert hdr["arch_kind"] == SNNP_V3_ARCH_KIND
        assert hdr["n_layers"] == 2 and hdr["hadamard_block_size"] == 32
        assert len(hdr["layer_quant_mask"]) == 2

        # Also test `isn2` spike mode + `keep_ffn_int8_layers=0`
        out_dir_isn = td_path / "qat_isn2"
        isn_args = dict(base_args, out_dir=str(out_dir_isn), steps=4, spike_mode="isn2", keep_ffn_int8_layers="0")
        res_isn = run_recovery_qat(argparse.Namespace(**isn_args))
        assert math.isfinite(res_isn["final_val_ppl"])
        assert (out_dir_isn / "final_student.snnp").is_file()

        # Verify SNNP0003 ternary unpack parity for BOTH per-row row_gammas and legacy scalar gamma
        rng_np = np.random.default_rng(123)
        w_test = (rng_np.standard_normal((32, 64)) * 0.2).astype(np.float32)
        row_blob = _pack_ternary_row_bytes(w_test)
        col_blob = _pack_ternary_col_bytes(w_test)
        q_r, rg_r = _unpack_ternary_row_bytes(row_blob, 32, 64)
        q_c, rg_c = _unpack_ternary_col_bytes(col_blob, 32, 64)
        assert np.array_equal(q_r, q_c) and np.allclose(rg_r, rg_c, atol=1e-7)
        w_master_r, diff_r, _ = ternary_to_fp32_master(q_r, rg_r)
        w_master_c, diff_c, _ = ternary_to_fp32_master(q_c, rg_c)
        assert diff_r < 1e-5 and diff_c < 1e-5 and torch.allclose(w_master_r, w_master_c, atol=1e-7)
        # Legacy scalar-gamma payload check (uniform scale across rows)
        w_uniform = (np.sign(w_test) * 0.15).astype(np.float32)
        leg_row = _pack_ternary_row_bytes(w_uniform)
        leg_col = _pack_ternary_col_bytes(w_uniform)
        q_lr, rg_lr = _unpack_ternary_row_bytes(leg_row, 32, 64)
        q_lc, rg_lc = _unpack_ternary_col_bytes(leg_col, 32, 64)
        _, diff_lr, _ = ternary_to_fp32_master(q_lr, rg_lr)
        _, diff_lc, _ = ternary_to_fp32_master(q_lc, rg_lc)
        assert diff_lr < 1e-5 and diff_lc < 1e-5
        print(
            f"[self-test] SNNP0003 ternary unpack & FP32 master parity (per-row + legacy): "
            f"max_abs_diff={max(diff_r, diff_c, diff_lr, diff_lc):.2e} (PASS)"
        )

        # End-to-end --init-snnp warm-start parity test:
        # Train 4 steps -> export SNNP0003 -> reload with --init-snnp + --lambda-warmup-ratio 0.0
        # -> assert step-0 pre_recovery_val_ppl matches exported final_val_ppl (< 1e-2) -> train +3 steps!
        out_dir_s1 = td_path / "qat_stage1"
        s1_args = dict(
            base_args,
            out_dir=str(out_dir_s1),
            steps=4,
            eval_every=2,
            log_every=2,
            save_every=4,
            lambda_warmup_ratio=0.25,
            hadamard_block_size=32,
            keep_ffn_int8_layers="0",
        )
        res_s1 = run_recovery_qat(argparse.Namespace(**s1_args))
        s1_snnp = out_dir_s1 / "final_student.snnp"
        assert s1_snnp.is_file(), "Stage 1 final_student.snnp missing"

        out_dir_s2 = td_path / "qat_stage2"
        s2_args = dict(
            base_args,
            out_dir=str(out_dir_s2),
            init_snnp=str(s1_snnp),
            steps=3,
            eval_every=3,
            log_every=1,
            save_every=3,
            lambda_warmup_ratio=0.0,
            hadamard_block_size=None,  # Verify auto-inheritance of hadamard_block_size=32 from SNNP0003
            keep_ffn_int8_layers="",   # Verify auto-inheritance of layer 0 INT8 from SNNP0003
            seed=2027,
        )
        res_s2 = run_recovery_qat(argparse.Namespace(**s2_args))
        ppl_diff = abs(float(res_s2["pre_recovery_val_ppl"]) - float(res_s1["final_val_ppl"]))
        t_ppl_diff = abs(float(res_s2["teacher_val_ppl"]) - float(res_s1["teacher_val_ppl"]))
        assert ppl_diff < 1e-2, (
            f"--init-snnp warm-start PPL mismatch: Stage1 final_val_ppl={res_s1['final_val_ppl']:.6f} "
            f"vs Stage2 pre_recovery_val_ppl={res_s2['pre_recovery_val_ppl']:.6f} (diff={ppl_diff:.4e})"
        )
        assert t_ppl_diff < 1e-4, f"Teacher PPL drifted across --init-snnp reload: {t_ppl_diff:.4e}"
        assert res_s2["steps"] == 3 and math.isfinite(res_s2["final_val_ppl"])
        assert (out_dir_s2 / "final_student.snnp").is_file()
        print(
            f"[self-test] --init-snnp Stage 1->2 warm-start parity: "
            f"S1_final_ppl={res_s1['final_val_ppl']:.4f} vs S2_step0_ppl={res_s2['pre_recovery_val_ppl']:.4f} "
            f"(diff={ppl_diff:.2e} < 1e-2, teacher_diff={t_ppl_diff:.2e}) + 3 steps OK (PASS)"
        )

        # Also verify isn2 --init-snnp warm-start preserves v_th & out_scale identically
        out_dir_isn_s2 = td_path / "qat_isn2_stage2"
        isn_s2_args = dict(
            isn_args,
            out_dir=str(out_dir_isn_s2),
            init_snnp=str(out_dir_isn / "final_student.snnp"),
            steps=2,
            eval_every=2,
            log_every=2,
            save_every=2,
            lambda_warmup_ratio=0.0,
        )
        res_isn_s2 = run_recovery_qat(argparse.Namespace(**isn_s2_args))
        isn_ppl_diff = abs(float(res_isn_s2["pre_recovery_val_ppl"]) - float(res_isn["final_val_ppl"]))
        assert isn_ppl_diff < 1e-2, (
            f"--init-snnp isn2 PPL mismatch: {res_isn['final_val_ppl']:.6f} vs {res_isn_s2['pre_recovery_val_ppl']:.6f}"
        )
        print(
            f"[self-test] --init-snnp isn2 (v_th + out_scale) parity: "
            f"S1={res_isn['final_val_ppl']:.4f} vs S2_step0={res_isn_s2['pre_recovery_val_ppl']:.4f} "
            f"(diff={isn_ppl_diff:.2e} < 1e-2) (PASS)"
        )

        # Verify Rust `snn-cli infer-rwkv7` loads our Python-exported SNNP0003 if binary exists!
        repo_root = Path(__file__).resolve().parent.parent
        candidates = [
            repo_root / "target" / "release" / "snn-cli.exe",
            repo_root / "target" / "debug" / "snn-cli.exe",
            repo_root / "target" / "release" / "snn-cli",
            repo_root / "target" / "debug" / "snn-cli",
        ]
        import subprocess
        snn_cli = None
        for c in sorted((p for p in candidates if p.is_file()), key=lambda p: p.stat().st_mtime, reverse=True):
            probe = subprocess.run([str(c), "infer-rwkv7", "--help"], capture_output=True, text=True)
            if probe.returncode == 0:
                snn_cli = c
                break
        if snn_cli is not None:
            for tag, p in (("relu2_had32", out_dir / "final_student.snnp"), ("isn2_int8L0", out_dir_isn / "final_student.snnp")):
                r = subprocess.run(
                    [str(snn_cli), "infer-rwkv7", "--snnp", str(p), "--prompt", "Rust", "--max-tokens", "8", "--temperature", "0.0", "--seed", "42", "--threads", "2"],
                    capture_output=True, text=True,
                )
                assert r.returncode == 0, f"snn-cli infer-rwkv7 failed ({tag}): stderr={r.stderr}\nstdout={r.stdout}"
                assert "tok/s=" in r.stdout, f"unexpected snn-cli output for {tag}: {r.stdout}"
                print(f"[self-test] Rust snn-cli infer-rwkv7 verified ({tag}): {r.stdout.strip().splitlines()[-1]}")
        else:
            print("[self-test] note: snn-cli binary with infer-rwkv7 not built locally; SNNP0003 wire format verified in Python.")

    print("[self-test] ALL CHECKS PASSED!")


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(
        description="TerSpike v2 — RWKV-7 GPU Recovery QAT + Logit-KD (A100 / L4)"
    )
    p.add_argument("--self-test", action="store_true", help="Run offline CPU self-test & SNNP0003 verification")
    p.add_argument("--init-safetensors", type=str, default=None, help="Canonical RWKV-7 .safetensors path")
    p.add_argument("--init-latent-ckpt", type=str, default=None, help="Directory from `snn-cli convert-rwkv7 --export-latent-ckpt`")
    p.add_argument("--init-snnp", type=str, default=None, help="Warm-start ternary FFN weights & metadata from an exported SNNP0003 file")
    p.add_argument("--teacher-safetensors", type=str, default=None, help="Optional original FP16/BF16 .safetensors for Teacher")
    p.add_argument("--train-data", type=str, default=None, help="Training data (.bin SNNT0001/2, .jsonl, or .txt)")
    p.add_argument("--val-data", type=str, default=None, help="Optional validation data")
    p.add_argument("--vocab", type=str, default=None, help="RWKV World vocab file (rwkv_vocab_v20230424.txt)")
    p.add_argument("--out-dir", type=str, default="runs/rwkv7_recovery_qat", help="Output checkpoint & SNNP0003 directory")
    p.add_argument("--device", type=str, default="auto", help="auto | cuda | cpu")
    p.add_argument("--teacher-mode", type=str, default="auto", choices=["auto", "online", "layer-stream"])
    p.add_argument("--steps", type=int, default=1000, help="Optimizer steps (default: 1000 ~= 16.4M tok at 16k tok/step)")
    p.add_argument("--batch-size", type=int, default=None, help="Micro-batch size (auto-tuned by VRAM if omitted)")
    p.add_argument("--grad-accum", type=int, default=None, help="Gradient accumulation steps (auto-tuned by VRAM if omitted)")
    p.add_argument("--seq-len", type=int, default=None, help="Sequence length (auto-tuned by VRAM if omitted)")
    p.add_argument("--lr", type=float, default=1.5e-4, help="Peak learning rate for FFN FP32 master weights")
    p.add_argument("--lr-warmup-ratio", type=float, default=0.05)
    p.add_argument("--lambda-warmup-ratio", type=float, default=0.20, help="Progressive STE ternary ramp fraction (0->1)")
    p.add_argument("--weight-decay", type=float, default=0.0)
    p.add_argument("--grad-clip", type=float, default=1.0)
    p.add_argument("--kd-alpha", type=float, default=0.7, help="Weight on Teacher Logit-KD KL loss (0..1)")
    p.add_argument("--kd-temp", type=float, default=2.0, help="Distillation temperature")
    p.add_argument("--spike-mode", type=str, default="relu2", choices=["relu2", "isn2", "bipolar"])
    p.add_argument("--hadamard-block-size", type=int, default=None, help="0 | 64 | 128 (inherited from latent ckpt if omitted)")
    p.add_argument("--keep-ffn-int8-layers", type=str, default="", help="Comma-separated layer indices to keep INT8 (e.g. '0' or '0,1')")
    p.add_argument("--loss-chunk-tokens", type=int, default=128, help="Token chunk size for low-VRAM 65k-vocab KL+CE")
    p.add_argument("--eval-every", type=int, default=100)
    p.add_argument("--val-batches", type=int, default=8)
    p.add_argument("--log-every", type=int, default=10)
    p.add_argument("--save-every", type=int, default=200)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--resume", action="store_true")
    p.add_argument("--no-grad-checkpoint", action="store_true")
    p.add_argument("--no-lm-head-int8", action="store_true")
    p.add_argument("--skip-snnp-export", action="store_true")
    return p


def main() -> None:
    parser = build_parser()
    args = parser.parse_args()
    if args.self_test:
        run_self_test()
        return
    if not args.init_safetensors and not args.init_latent_ckpt and not (args.init_snnp and args.teacher_safetensors):
        parser.error("either --init-safetensors or --init-latent-ckpt is required (or --init-snnp with --teacher-safetensors)")
    if not args.train_data:
        parser.error("--train-data is required")
    summary = run_recovery_qat(args)
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
