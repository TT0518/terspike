#!/usr/bin/env python3
"""TerSpike v2 — World-Standard Benchmark Evaluator for RWKV-7 (BF16 & SNNP0003).

Evaluates BF16 `.safetensors` checkpoints and exact `SNNP0003` (1.58-bit per-row
ternary FFN + symmetric INT8 TimeMix/emb/head + Hadamard-128) checkpoints on
standard EleutherAI `lm-eval`-compatible benchmarks:

  - WikiText-2 (test full sliding-window token PPL)
  - ARC-Easy & ARC-Challenge (0-shot acc / acc_norm)
  - PIQA (0-shot acc / acc_norm, via `lighteval/piqa` Parquet)
  - WinoGrande (0-shot acc)
  - HellaSwag (0-shot acc / acc_norm)
  - BoolQ (0-shot acc)
  - MMLU (0-shot acc across 57 subjects)
  - JCommonsenseQA (Japanese 0-shot acc, via `sbintuitions/JCommonsenseQA` Parquet)
  - GSM8K (batched O(1)-state generative exact match with optional `<think>` budget)

Inference-only footprint for 7.2B is ~15.5 GiB BF16, fitting comfortably on both
Colab L4 24GB and A100 80GB using the fused Triton WKV7 SRAM kernel.
"""

from __future__ import annotations

import argparse
import gc
import json
import math
import os
import re
import struct
import sys
import tempfile
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np
import torch
import torch.nn.functional as F

SCRIPT_DIR = Path(__file__).resolve().parent
if str(SCRIPT_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPT_DIR))

from rwkv7_recovery_qat_kd import (  # noqa: E402
    HAS_TRITON,
    RWKV7_DECAY_MULT,
    RWKV7_LN_X_EPS,
    SNNP_MAGIC_V3,
    Rwkv7ModelConfig as Rwkv7Config,
    Rwkv7RecoveryModel,
    RwkvWorldTokenizer,
    _build_synthetic_mini_rwkv7_tensors,
    _unpack_ternary_col_bytes,
    _unpack_ternary_row_bytes,
    detect_rwkv7_config,
    export_snnp_v3_direct,
    fwht_block,
    load_safetensors_dict,
    save_safetensors_dict,
    _Wkv7DeltaRuleFn,
)


# ============================================================================
# Exact `SNNP0003` Standalone Unpacker (100% Bit-Exact with Rust `snn-cli`)
# ============================================================================

def _unpack_sym_int8_bytes(raw: bytes, rows: int, cols: int) -> np.ndarray:
    """Unpacks `SymInt8Matrix::to_bytes` back to dequantized FP32 `[rows, cols]`."""
    scale_bytes = rows * 4
    scales = np.frombuffer(raw, dtype="<f4", count=rows, offset=0)
    q = np.frombuffer(raw, dtype=np.int8, count=rows * cols, offset=scale_bytes).reshape(rows, cols)
    return q.astype(np.float32) * scales[:, None]


def load_snnp_v3_as_eval_model(
    snnp_path: Path,
    device: torch.device,
    dtype: torch.dtype,
) -> "Rwkv7EvalModel":
    """Loads every tensor directly from an `SNNP0003` file (exact INT8 + 1.58-bit ternary math)."""
    with open(snnp_path, "rb") as f:
        magic = f.read(8)
        assert magic == SNNP_MAGIC_V3, f"Invalid SNNP magic: {magic!r}"
        ver, hlen = struct.unpack("<II", f.read(8))
        assert ver == 1, f"Unsupported SNNP0003 version: {ver}"
        hdr = json.loads(f.read(hlen).decode("utf-8"))
        payload_start = ((16 + hlen + 63) // 64) * 64

        cfg = Rwkv7Config(
            n_layers=int(hdr["n_layers"]),
            d_model=int(hdr["d_model"]),
            d_ffn=int(hdr["d_ffn"]),
            head_size=int(hdr["head_size"]),
            n_heads=int(hdr["n_heads"]),
            vocab_size=int(hdr["vocab_size"]),
        )
        hadamard_bs = int(hdr.get("hadamard_block_size", 0))
        spike_mode = str(hdr.get("spike_mode", "relu2"))
        layer_meta = {int(m["layer"]): m for m in hdr.get("layer_quant_mask", [])}

        tensors: Dict[str, torch.Tensor] = {}
        for entry in hdr["tensors"]:
            name = entry["name"]
            dt = entry["dtype"]
            shape = [int(x) for x in entry["shape"]]
            f.seek(payload_start + int(entry["byte_offset"]))
            raw = f.read(int(entry["byte_len"]))
            if dt == "f32":
                arr = np.frombuffer(raw, dtype="<f4").reshape(shape).copy()
                t = torch.from_numpy(arr)
            elif dt == "sym_int8":
                arr = _unpack_sym_int8_bytes(raw, shape[0], shape[1])
                t = torch.from_numpy(arr).to(dtype)
            elif dt == "ternary_2bit_row":
                q, rg = _unpack_ternary_row_bytes(raw, shape[0], shape[1])
                t = torch.from_numpy((q.astype(np.float32) * rg[:, None])).to(dtype)
            elif dt == "ternary_2bit_col":
                q, rg = _unpack_ternary_col_bytes(raw, shape[0], shape[1])
                t = torch.from_numpy((q.astype(np.float32) * rg[:, None])).to(dtype)
            else:
                raise ValueError(f"Unsupported SNNP0003 tensor dtype: {dt} ({name})")
            tensors[name] = t

    return Rwkv7EvalModel(
        cfg=cfg,
        tensors=tensors,
        device=device,
        dtype=dtype,
        hadamard_block_size=hadamard_bs,
        spike_mode=spike_mode,
        layer_meta=layer_meta,
    )


def load_bf16_as_eval_model(
    st_path: Path,
    device: torch.device,
    dtype: torch.dtype,
) -> "Rwkv7EvalModel":
    """Loads an unrotated BF16/FP32 `.safetensors` RWKV-7 checkpoint."""
    tensors = load_safetensors_dict(st_path)
    cfg = detect_rwkv7_config(tensors)
    return Rwkv7EvalModel(
        cfg=cfg,
        tensors=tensors,
        device=device,
        dtype=dtype,
        hadamard_block_size=0,
        spike_mode="relu2",
        layer_meta={},
    )


# ============================================================================
# Fast Inference-Only RWKV-7 Model (Parallel Prefill + Batched O(1) Step)
# ============================================================================

class Rwkv7EvalBlock:
    def __init__(
        self,
        layer_idx: int,
        cfg: Rwkv7Config,
        tensors: Dict[str, torch.Tensor],
        device: torch.device,
        dtype: torch.dtype,
        meta: Dict[str, Any],
    ):
        self.layer_idx = layer_idx
        self.cfg = cfg
        p = f"blocks.{layer_idx}"
        self.ffn_is_ternary = str(meta.get("ffn_quant", "int8")) == "ternary_2bit"
        self.had_bs = int(meta.get("hadamard_block_size", 0)) if self.ffn_is_ternary else 0
        self.v_th = float(meta.get("v_th", 0.0))
        self.out_scale = float(meta.get("out_scale", 1.0))

        def get_f32(k: str) -> torch.Tensor:
            return tensors.pop(k).float().to(device, non_blocking=True)

        def get_mat(k: str) -> torch.Tensor:
            return tensors.pop(k).to(device=device, dtype=dtype, non_blocking=True)

        self.has_ln0 = f"{p}.ln0.weight" in tensors
        if self.has_ln0:
            self.ln0_w = get_f32(f"{p}.ln0.weight").reshape(-1)
            self.ln0_b = get_f32(f"{p}.ln0.bias").reshape(-1)
        self.ln1_w = get_f32(f"{p}.ln1.weight").reshape(-1)
        self.ln1_b = get_f32(f"{p}.ln1.bias").reshape(-1)
        self.ln2_w = get_f32(f"{p}.ln2.weight").reshape(-1)
        self.ln2_b = get_f32(f"{p}.ln2.bias").reshape(-1)
        self.ln_x_w = get_f32(f"{p}.att.ln_x.weight").reshape(-1)
        self.ln_x_b = get_f32(f"{p}.att.ln_x.bias").reshape(-1)

        for nm in ("x_r", "x_w", "x_k", "x_v", "x_a", "x_g"):
            setattr(self, nm, get_f32(f"{p}.att.{nm}").reshape(-1))
        self.w0 = get_f32(f"{p}.att.w0").reshape(-1)
        self.w1 = get_f32(f"{p}.att.w1")
        self.w2 = get_f32(f"{p}.att.w2")
        self.a0 = get_f32(f"{p}.att.a0").reshape(-1)
        self.a1 = get_f32(f"{p}.att.a1")
        self.a2 = get_f32(f"{p}.att.a2")
        self.has_v_lora = f"{p}.att.v0" in tensors
        if self.has_v_lora:
            self.v0 = get_f32(f"{p}.att.v0").reshape(-1)
            self.v1 = get_f32(f"{p}.att.v1")
            self.v2 = get_f32(f"{p}.att.v2")
        self.g1 = get_f32(f"{p}.att.g1")
        self.g2 = get_f32(f"{p}.att.g2")
        self.k_k = get_f32(f"{p}.att.k_k").reshape(-1)
        self.k_a = get_f32(f"{p}.att.k_a").reshape(-1)
        self.r_k = get_f32(f"{p}.att.r_k").reshape(cfg.n_heads, cfg.head_size)

        self.att_r = get_mat(f"{p}.att.receptance.weight")
        self.att_k = get_mat(f"{p}.att.key.weight")
        self.att_v = get_mat(f"{p}.att.value.weight")
        self.att_o = get_mat(f"{p}.att.output.weight")

        self.ffn_x_k = get_f32(f"{p}.ffn.x_k").reshape(-1)
        self.ffn_key = get_mat(f"{p}.ffn.key.weight")
        self.ffn_value = get_mat(f"{p}.ffn.value.weight")

    @torch.no_grad()
    def forward_parallel(
        self,
        x: torch.Tensor,
        v_first: Optional[torch.Tensor],
        spike_mode: str,
        dtype: torch.dtype,
    ) -> Tuple[torch.Tensor, torch.Tensor, float]:
        bsz, t_len, d = x.shape
        h_cnt, dh = self.cfg.n_heads, self.cfg.head_size
        if self.has_ln0:
            x = F.layer_norm(x, (d,), self.ln0_w, self.ln0_b, eps=1e-5)

        xx = F.layer_norm(x, (d,), self.ln1_w, self.ln1_b, eps=1e-5)
        x_prev = torch.zeros_like(xx)
        if t_len > 1:
            x_prev[:, 1:, :] = xx[:, :-1, :]
        dx = x_prev - xx

        xr = xx + dx * self.x_r
        xw = xx + dx * self.x_w
        xk = xx + dx * self.x_k
        xv = xx + dx * self.x_v
        xa = xx + dx * self.x_a
        xg = xx + dx * self.x_g

        r = F.linear(xr.to(dtype), self.att_r).float()
        k = F.linear(xk.to(dtype), self.att_k).float()
        v = F.linear(xv.to(dtype), self.att_v).float()

        if v_first is None:
            v_first = v
        elif self.has_v_lora:
            v_gate = torch.sigmoid(self.v0 + (xv @ self.v1) @ self.v2)
            v = v + (v_first - v) * v_gate

        w_raw = self.w0 + torch.tanh(xw @ self.w1) @ self.w2
        w_decay = torch.exp(RWKV7_DECAY_MULT * torch.sigmoid(w_raw))
        a = torch.sigmoid(self.a0 + (xa @ self.a1) @ self.a2)
        g = (torch.sigmoid(xg @ self.g1) @ self.g2).float()

        kk = (k * self.k_k).view(bsz, t_len, h_cnt, dh)
        kk = F.normalize(kk, p=2, dim=-1, eps=1e-12)
        k_eff = k * (1.0 + (a - 1.0) * self.k_a)

        r_h = r.view(bsz, t_len, h_cnt, dh)
        v_h = v.view(bsz, t_len, h_cnt, dh)
        w_h = w_decay.view(bsz, t_len, h_cnt, dh)
        a_h = a.view(bsz, t_len, h_cnt, dh)
        k_eff_h = k_eff.view(bsz, t_len, h_cnt, dh)
        ab_h = kk * a_h

        y_h = _Wkv7DeltaRuleFn.apply(r_h, v_h, w_h, kk, ab_h, k_eff_h)
        y_gn = F.group_norm(
            y_h.reshape(bsz * t_len, d),
            num_groups=h_cnt,
            weight=self.ln_x_w,
            bias=self.ln_x_b,
            eps=RWKV7_LN_X_EPS,
        ).view(bsz, t_len, d)

        bonus = ((r_h * k_eff_h * self.r_k.view(1, 1, h_cnt, dh)).sum(dim=-1, keepdim=True) * v_h).view(bsz, t_len, d)
        att_out = F.linear(((y_gn + bonus) * g).to(dtype), self.att_o).float()
        x = x + att_out

        # ChannelMix FFN
        x2 = F.layer_norm(x, (d,), self.ln2_w, self.ln2_b, eps=1e-5)
        x2_prev = torch.zeros_like(x2)
        if t_len > 1:
            x2_prev[:, 1:, :] = x2[:, :-1, :]
        xk_f = x2 + (x2_prev - x2) * self.ffn_x_k
        if self.had_bs > 0:
            xk_f = fwht_block(xk_f, self.had_bs)
        h = F.relu(F.linear(xk_f.to(dtype), self.ffn_key).float()).square()
        if self.ffn_is_ternary and spike_mode == "isn2" and self.v_th > 0.0:
            h = torch.where(h <= 0.0, torch.zeros_like(h), torch.floor(h / self.v_th).clamp(0.0, 2.0))
        elif self.ffn_is_ternary and spike_mode == "bipolar" and self.v_th > 0.0:
            h = torch.where(h >= self.v_th, torch.ones_like(h), torch.where(h <= -self.v_th, -torch.ones_like(h), torch.zeros_like(h)))
        fire = float((h != 0).float().mean().item())
        ffn_out = F.linear(h.to(dtype), self.ffn_value).float()
        if self.ffn_is_ternary and spike_mode != "relu2":
            ffn_out = ffn_out * self.out_scale
        x = x + ffn_out
        return x, v_first, fire

    @torch.no_grad()
    def step_batch(
        self,
        x: torch.Tensor,
        v_first: Optional[torch.Tensor],
        att_x_prev: torch.Tensor,
        ffn_x_prev: torch.Tensor,
        wkv_state: torch.Tensor,
        spike_mode: str,
        dtype: torch.dtype,
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        """Single-token O(1)-state batched step: `x [B, D]`, `wkv_state [B, H, Dh, Dh]`."""
        bsz, d = x.shape
        h_cnt, dh = self.cfg.n_heads, self.cfg.head_size
        if self.has_ln0:
            x = F.layer_norm(x, (d,), self.ln0_w, self.ln0_b, eps=1e-5)

        xx = F.layer_norm(x, (d,), self.ln1_w, self.ln1_b, eps=1e-5)
        dx = att_x_prev - xx
        new_att_prev = xx

        xr = xx + dx * self.x_r
        xw = xx + dx * self.x_w
        xk = xx + dx * self.x_k
        xv = xx + dx * self.x_v
        xa = xx + dx * self.x_a
        xg = xx + dx * self.x_g

        r = F.linear(xr.to(dtype), self.att_r).float()
        k = F.linear(xk.to(dtype), self.att_k).float()
        v = F.linear(xv.to(dtype), self.att_v).float()

        if v_first is None:
            v_first = v
        elif self.has_v_lora:
            v_gate = torch.sigmoid(self.v0 + (xv @ self.v1) @ self.v2)
            v = v + (v_first - v) * v_gate

        w_raw = self.w0 + torch.tanh(xw @ self.w1) @ self.w2
        w_decay = torch.exp(RWKV7_DECAY_MULT * torch.sigmoid(w_raw))
        a = torch.sigmoid(self.a0 + (xa @ self.a1) @ self.a2)
        g = (torch.sigmoid(xg @ self.g1) @ self.g2).float()

        kk = F.normalize((k * self.k_k).view(bsz, h_cnt, dh), p=2, dim=-1, eps=1e-12)
        k_eff = k * (1.0 + (a - 1.0) * self.k_a)

        r_h = r.view(bsz, h_cnt, dh)
        v_h = v.view(bsz, h_cnt, dh)
        w_h = w_decay.view(bsz, h_cnt, dh)
        a_h = a.view(bsz, h_cnt, dh)
        k_eff_h = k_eff.view(bsz, h_cnt, dh)
        ab_h = kk * a_h

        # Exact Generalized Delta Rule state update: S' = S * w - (S @ kk) (ab)^T + v k_eff^T
        sk = torch.einsum("bhij,bhj->bhi", wkv_state, kk)
        wkv_state = (
            wkv_state * w_h.unsqueeze(2)
            - sk.unsqueeze(3) * ab_h.unsqueeze(2)
            + v_h.unsqueeze(3) * k_eff_h.unsqueeze(2)
        )
        y_h = torch.einsum("bhij,bhj->bhi", wkv_state, r_h)

        y_gn = F.group_norm(
            y_h.reshape(bsz, d),
            num_groups=h_cnt,
            weight=self.ln_x_w,
            bias=self.ln_x_b,
            eps=RWKV7_LN_X_EPS,
        )
        bonus = ((r_h * k_eff_h * self.r_k.view(1, h_cnt, dh)).sum(dim=-1, keepdim=True) * v_h).view(bsz, d)
        x = x + F.linear(((y_gn + bonus) * g).to(dtype), self.att_o).float()

        x2 = F.layer_norm(x, (d,), self.ln2_w, self.ln2_b, eps=1e-5)
        xk_f = x2 + (ffn_x_prev - x2) * self.ffn_x_k
        new_ffn_prev = x2
        if self.had_bs > 0:
            xk_f = fwht_block(xk_f, self.had_bs)
        h = F.relu(F.linear(xk_f.to(dtype), self.ffn_key).float()).square()
        if self.ffn_is_ternary and spike_mode == "isn2" and self.v_th > 0.0:
            h = torch.where(h <= 0.0, torch.zeros_like(h), torch.floor(h / self.v_th).clamp(0.0, 2.0))
        elif self.ffn_is_ternary and spike_mode == "bipolar" and self.v_th > 0.0:
            h = torch.where(h >= self.v_th, torch.ones_like(h), torch.where(h <= -self.v_th, -torch.ones_like(h), torch.zeros_like(h)))
        ffn_out = F.linear(h.to(dtype), self.ffn_value).float()
        if self.ffn_is_ternary and spike_mode != "relu2":
            ffn_out = ffn_out * self.out_scale
        x = x + ffn_out
        return x, v_first, new_att_prev, new_ffn_prev, wkv_state


class Rwkv7EvalModel:
    def __init__(
        self,
        cfg: Rwkv7Config,
        tensors: Dict[str, torch.Tensor],
        device: torch.device,
        dtype: torch.dtype,
        hadamard_block_size: int = 0,
        spike_mode: str = "relu2",
        layer_meta: Optional[Dict[int, Dict[str, Any]]] = None,
    ):
        self.cfg = cfg
        self.device = device
        self.dtype = dtype
        self.hadamard_block_size = hadamard_block_size
        self.spike_mode = spike_mode
        layer_meta = layer_meta or {}

        self.emb_w = tensors.pop("emb.weight").to(device=device, dtype=dtype, non_blocking=True)
        self.ln_out_w = tensors.pop("ln_out.weight").float().reshape(-1).to(device, non_blocking=True)
        self.ln_out_b = tensors.pop("ln_out.bias").float().reshape(-1).to(device, non_blocking=True)
        self.head_w = tensors.pop("head.weight").to(device=device, dtype=dtype, non_blocking=True)

        self.blocks: List[Rwkv7EvalBlock] = []
        for l in range(cfg.n_layers):
            self.blocks.append(Rwkv7EvalBlock(l, cfg, tensors, device, dtype, layer_meta.get(l, {})))
        tensors.clear()
        gc.collect()

    @torch.no_grad()
    def forward_logits(self, input_ids: torch.Tensor) -> Tuple[torch.Tensor, float]:
        """Parallel forward `[B, T]` -> `(logits [B, T, V] fp32, mean_fire_rate)`."""
        x = F.embedding(input_ids, self.emb_w).float()
        v_first: Optional[torch.Tensor] = None
        fire_sum = 0.0
        for blk in self.blocks:
            x, v_first, fr = blk.forward_parallel(x, v_first, self.spike_mode, self.dtype)
            fire_sum += fr
        h = F.layer_norm(x, (self.cfg.d_model,), self.ln_out_w, self.ln_out_b, eps=1e-5)
        logits = F.linear(h.to(self.dtype), self.head_w).float()
        return logits, fire_sum / max(len(self.blocks), 1)

    @torch.no_grad()
    def score_continuations(
        self,
        items: List[Tuple[List[int], List[int]]],
        batch_size: int = 8,
        max_len: int = 1024,
    ) -> Tuple[List[Tuple[float, int]], float]:
        """Scores `(ctx_ids, cont_ids)` pairs returning `(sum_logprob, n_cont_tokens)` per item."""
        # Sort by total length for minimal padding waste
        indexed = []
        for idx, (ctx, cont) in enumerate(items):
            if not cont:
                indexed.append((idx, [0], [0]))
                continue
            full = ctx + cont
            if len(full) > max_len:
                trim = len(full) - max_len
                if trim < len(ctx):
                    ctx = ctx[trim:]
                else:
                    ctx = [0]
                    cont = cont[-(max_len - 1):]
            indexed.append((idx, ctx, cont))
        indexed.sort(key=lambda z: len(z[1]) + len(z[2]))

        out: List[Tuple[float, int]] = [(0.0, 0)] * len(items)
        fire_acc = 0.0
        n_batches = 0

        for s in range(0, len(indexed), batch_size):
            batch = indexed[s : s + batch_size]
            max_t = max(len(c) + len(k) for _, c, k in batch)
            inp = torch.zeros((len(batch), max_t), dtype=torch.long, device=self.device)
            for bi, (_, ctx, cont) in enumerate(batch):
                seq = ctx + cont
                inp[bi, : len(seq)] = torch.tensor(seq, dtype=torch.long, device=self.device)

            logits, fr = self.forward_logits(inp)
            fire_acc += fr
            n_batches += 1

            for bi, (orig_idx, ctx, cont) in enumerate(batch):
                c_len = len(ctx)
                k_len = len(cont)
                # Predict token at position p from logits at p-1 (for p in c_len .. c_len+k_len-1)
                start_pos = max(c_len - 1, 0)
                pred_logits = logits[bi, start_pos : c_len + k_len - 1, :]
                targets = inp[bi, start_pos + 1 : c_len + k_len]
                log_probs = F.log_softmax(pred_logits, dim=-1)
                tok_lp = log_probs.gather(-1, targets.unsqueeze(-1)).squeeze(-1)
                out[orig_idx] = (float(tok_lp.sum().item()), int(targets.numel()))

        return out, fire_acc / max(n_batches, 1)

    @torch.no_grad()
    def generate_batch_greedy(
        self,
        prompts_ids: List[List[int]],
        max_new_tokens: int = 384,
        stop_strings: Sequence[str] = ("\nUser:", "User:"),
        tokenizer: Optional[RwkvWorldTokenizer] = None,
    ) -> List[str]:
        """Batched O(1)-state greedy decoding (processes all prompts in parallel!)."""
        bsz = len(prompts_ids)
        d = self.cfg.d_model
        h_cnt, dh = self.cfg.n_heads, self.cfg.head_size
        n_l = self.cfg.n_layers

        att_prev = [torch.zeros((bsz, d), dtype=torch.float32, device=self.device) for _ in range(n_l)]
        ffn_prev = [torch.zeros((bsz, d), dtype=torch.float32, device=self.device) for _ in range(n_l)]
        wkv_states = [torch.zeros((bsz, h_cnt, dh, dh), dtype=torch.float32, device=self.device) for _ in range(n_l)]

        max_p = max(len(p) for p in prompts_ids)
        # Left-pad prompts with token 0? No — step through each prompt's exact tokens using active mask!
        last_logits = torch.zeros((bsz, self.cfg.vocab_size), dtype=torch.float32, device=self.device)
        for t in range(max_p):
            active = torch.tensor([t < len(p) for p in prompts_ids], dtype=torch.bool, device=self.device)
            toks = torch.tensor([p[t] if t < len(p) else 0 for p in prompts_ids], dtype=torch.long, device=self.device)
            x = F.embedding(toks, self.emb_w).float()
            v_first: Optional[torch.Tensor] = None
            mask_d = active.unsqueeze(-1)
            mask_s = active.view(bsz, 1, 1, 1)
            for l, blk in enumerate(self.blocks):
                nx, nvf, nap, nfp, nws = blk.step_batch(
                    x, v_first, att_prev[l], ffn_prev[l], wkv_states[l], self.spike_mode, self.dtype
                )
                x = torch.where(mask_d, nx, x)
                v_first = nvf if v_first is None else torch.where(mask_d, nvf, v_first)
                att_prev[l] = torch.where(mask_d, nap, att_prev[l])
                ffn_prev[l] = torch.where(mask_d, nfp, ffn_prev[l])
                wkv_states[l] = torch.where(mask_s, nws, wkv_states[l])
            # Capture logits right at the final prompt token of each sequence
            is_last = torch.tensor([t == len(p) - 1 for p in prompts_ids], dtype=torch.bool, device=self.device)
            if is_last.any():
                h_out = F.layer_norm(x, (d,), self.ln_out_w, self.ln_out_b, eps=1e-5)
                lg = F.linear(h_out.to(self.dtype), self.head_w).float()
                last_logits = torch.where(is_last.unsqueeze(-1), lg, last_logits)

        gen_ids: List[List[int]] = [[] for _ in range(bsz)]
        finished = [False] * bsz
        next_tok = last_logits.argmax(dim=-1)

        for _ in range(max_new_tokens):
            tok_list = next_tok.tolist()
            for bi in range(bsz):
                if not finished[bi]:
                    tid = int(tok_list[bi])
                    if tid == 0:
                        finished[bi] = True
                        continue
                    gen_ids[bi].append(tid)
                    if tokenizer is not None and stop_strings and len(gen_ids[bi]) >= 4:
                        tail_txt = tokenizer.decode(gen_ids[bi][-16:])
                        if any(st in tail_txt for st in stop_strings):
                            finished[bi] = True
            if all(finished):
                break

            x = F.embedding(next_tok, self.emb_w).float()
            v_first = None
            for l, blk in enumerate(self.blocks):
                x, v_first, att_prev[l], ffn_prev[l], wkv_states[l] = blk.step_batch(
                    x, v_first, att_prev[l], ffn_prev[l], wkv_states[l], self.spike_mode, self.dtype
                )
            h_out = F.layer_norm(x, (d,), self.ln_out_w, self.ln_out_b, eps=1e-5)
            lg = F.linear(h_out.to(self.dtype), self.head_w).float()
            next_tok = lg.argmax(dim=-1)

        decoded: List[str] = []
        for ids in gen_ids:
            txt = tokenizer.decode(ids) if tokenizer is not None else bytes(i % 256 for i in ids).decode("utf-8", errors="replace")
            for st in stop_strings:
                pos = txt.find(st)
                if pos >= 0:
                    txt = txt[:pos]
            decoded.append(txt)
        return decoded


# ============================================================================
# World-Standard Benchmark Suite Runners
# ============================================================================

def eval_wikitext2(
    model: Rwkv7EvalModel,
    tok: RwkvWorldTokenizer,
    seq_len: int = 1024,
    stride: int = 512,
    batch_size: int = 4,
) -> Dict[str, Any]:
    from datasets import load_dataset
    ds = load_dataset("Salesforce/wikitext", "wikitext-2-raw-v1", split="test")
    full_text = "\n\n".join(row["text"] for row in ds if row["text"])
    ids = tok.encode(full_text)
    windows: List[Tuple[List[int], int]] = []
    n = len(ids)
    for begin in range(0, n - 1, stride):
        end = min(begin + seq_len, n)
        trg_len = end - begin - 1 if begin == 0 else end - (begin + seq_len - stride)
        trg_len = max(1, min(trg_len, end - begin - 1))
        windows.append((ids[begin:end], trg_len))
        if end == n:
            break

    nll_sum = 0.0
    tok_cnt = 0
    fire_sum = 0.0
    n_b = 0
    for s in range(0, len(windows), batch_size):
        batch = windows[s : s + batch_size]
        max_t = max(len(w) for w, _ in batch)
        inp = torch.zeros((len(batch), max_t), dtype=torch.long, device=model.device)
        for bi, (w, _) in enumerate(batch):
            inp[bi, : len(w)] = torch.tensor(w, dtype=torch.long, device=model.device)
        logits, fr = model.forward_logits(inp)
        fire_sum += fr
        n_b += 1
        for bi, (w, trg_len) in enumerate(batch):
            wlen = len(w)
            pred = logits[bi, wlen - 1 - trg_len : wlen - 1, :]
            targ = inp[bi, wlen - trg_len : wlen]
            nll_sum += float(F.cross_entropy(pred, targ, reduction="sum").item())
            tok_cnt += int(targ.numel())

    ppl = math.exp(min(nll_sum / max(tok_cnt, 1), 80.0))
    return {"ppl": ppl, "tokens": tok_cnt, "fire_rate": fire_sum / max(n_b, 1)}


def _eval_mc_dataset(
    model: Rwkv7EvalModel,
    tok: RwkvWorldTokenizer,
    examples: List[Tuple[str, List[str], int]],
    batch_size: int = 16,
) -> Dict[str, Any]:
    """Standard EleutherAI `lm-eval` 0-shot MC evaluation (`acc` and `acc_norm`)."""
    flat_items: List[Tuple[List[int], List[int]]] = []
    flat_char_lens: List[int] = []
    spans: List[Tuple[int, int, int]] = []
    for ctx_txt, choices, gold in examples:
        ctx_ids = tok.encode(ctx_txt)
        if not ctx_ids:
            ctx_ids = [0]
        start = len(flat_items)
        for ch in choices:
            c_txt = ch if ch.startswith((" ", "\n")) else (" " + ch)
            c_ids = tok.encode(c_txt)
            flat_items.append((ctx_ids, c_ids))
            flat_char_lens.append(max(len(ch.strip()), 1))
        spans.append((start, len(flat_items), gold))

    scored, fire_rate = model.score_continuations(flat_items, batch_size=batch_size)
    correct_raw = 0
    correct_norm = 0
    for start, end, gold in spans:
        raw_scores = [scored[i][0] for i in range(start, end)]
        norm_scores = [scored[i][0] / flat_char_lens[i] for i in range(start, end)]
        if int(np.argmax(raw_scores)) == gold:
            correct_raw += 1
        if int(np.argmax(norm_scores)) == gold:
            correct_norm += 1

    n = max(len(spans), 1)
    return {
        "n": len(spans),
        "acc": correct_raw / n,
        "acc_norm": correct_norm / n,
        "fire_rate": fire_rate,
    }


def eval_arc(model: Rwkv7EvalModel, tok: RwkvWorldTokenizer, subset: str, max_n: int, bs: int) -> Dict[str, Any]:
    from datasets import load_dataset
    ds = load_dataset("allenai/ai2_arc", subset, split="test")
    ex = []
    for row in ds:
        labels = row["choices"]["label"]
        texts = row["choices"]["text"]
        if row["answerKey"] not in labels:
            continue
        gold = labels.index(row["answerKey"])
        ex.append((f"Question: {row['question']}\nAnswer:", texts, gold))
        if max_n > 0 and len(ex) >= max_n:
            break
    return _eval_mc_dataset(model, tok, ex, batch_size=bs)


def eval_piqa(model: Rwkv7EvalModel, tok: RwkvWorldTokenizer, max_n: int, bs: int) -> Dict[str, Any]:
    from datasets import load_dataset
    ds = load_dataset("lighteval/piqa", split="validation")
    ex = []
    for row in ds:
        ex.append((f"Question: {row['goal']}\nAnswer:", [row["sol1"], row["sol2"]], int(row["label"])))
        if max_n > 0 and len(ex) >= max_n:
            break
    return _eval_mc_dataset(model, tok, ex, batch_size=bs)


def eval_winogrande(model: Rwkv7EvalModel, tok: RwkvWorldTokenizer, max_n: int, bs: int) -> Dict[str, Any]:
    from datasets import load_dataset
    ds = load_dataset("allenai/winogrande", "winogrande_xl", split="validation")
    flat_items: List[Tuple[List[int], List[int]]] = []
    golds: List[int] = []
    for row in ds:
        sent = row["sentence"]
        if "_" not in sent:
            continue
        idx = sent.index("_")
        prefix = sent[:idx]
        suffix = sent[idx + 1 :]
        c1 = tok.encode(prefix + row["option1"])
        c2 = tok.encode(prefix + row["option2"])
        suf = tok.encode(suffix)
        flat_items.append((c1, suf))
        flat_items.append((c2, suf))
        golds.append(int(row["answer"]) - 1)
        if max_n > 0 and len(golds) >= max_n:
            break
    scored, fire = model.score_continuations(flat_items, batch_size=bs)
    corr = sum(1 for i, g in enumerate(golds) if (0 if scored[2 * i][0] >= scored[2 * i + 1][0] else 1) == g)
    return {"n": len(golds), "acc": corr / max(len(golds), 1), "acc_norm": corr / max(len(golds), 1), "fire_rate": fire}


def eval_hellaswag(model: Rwkv7EvalModel, tok: RwkvWorldTokenizer, max_n: int, bs: int) -> Dict[str, Any]:
    from datasets import load_dataset
    ds = load_dataset("Rowan/hellaswag", split="validation")
    ex = []
    for row in ds:
        ctx = f"{row['activity_label']}: {row['ctx']}"
        ex.append((ctx, list(row["endings"]), int(row["label"])))
        if max_n > 0 and len(ex) >= max_n:
            break
    return _eval_mc_dataset(model, tok, ex, batch_size=bs)


def eval_boolq(model: Rwkv7EvalModel, tok: RwkvWorldTokenizer, max_n: int, bs: int) -> Dict[str, Any]:
    from datasets import load_dataset
    ds = load_dataset("google/boolq", split="validation")
    ex = []
    for row in ds:
        ctx = f"{row['passage']}\nQuestion: {row['question']}?\nAnswer:"
        ex.append((ctx, ["no", "yes"], 1 if row["answer"] else 0))
        if max_n > 0 and len(ex) >= max_n:
            break
    return _eval_mc_dataset(model, tok, ex, batch_size=bs)


def eval_mmlu(model: Rwkv7EvalModel, tok: RwkvWorldTokenizer, per_subject: int, bs: int) -> Dict[str, Any]:
    from datasets import load_dataset
    ds = load_dataset("cais/mmlu", "all", split="test")
    by_subj: Dict[str, int] = {}
    ex = []
    letters = ["A", "B", "C", "D"]
    for row in ds:
        subj = row["subject"]
        cnt = by_subj.get(subj, 0)
        if per_subject > 0 and cnt >= per_subject:
            continue
        by_subj[subj] = cnt + 1
        ch_lines = "\n".join(f"{letters[i]}. {c}" for i, c in enumerate(row["choices"]))
        ctx = f"Question: {row['question']}\n{ch_lines}\nAnswer:"
        ex.append((ctx, letters, int(row["answer"])))
    return _eval_mc_dataset(model, tok, ex, batch_size=bs)


def eval_jcommonsenseqa(model: Rwkv7EvalModel, tok: RwkvWorldTokenizer, max_n: int, bs: int) -> Dict[str, Any]:
    from datasets import load_dataset
    ds = load_dataset("sbintuitions/JCommonsenseQA", split="validation")
    ex = []
    for row in ds:
        choices = [row[f"choice{i}"] for i in range(5)]
        ctx = f"質問: {row['question']}\n回答:"
        ex.append((ctx, choices, int(row["label"])))
        if max_n > 0 and len(ex) >= max_n:
            break
    return _eval_mc_dataset(model, tok, ex, batch_size=bs)


_NUM_RE = re.compile(r"-?\d[\d,]*(?:\.\d+)?")


def _extract_last_number(text: str) -> Optional[str]:
    if "####" in text:
        after = text.split("####")[-1]
        m = _NUM_RE.search(after)
        if m:
            return m.group(0).replace(",", "").rstrip(".")
    # Check \boxed{...}
    mb = re.findall(r"\\boxed\{([^{}]+)\}", text)
    if mb:
        m = _NUM_RE.search(mb[-1])
        if m:
            return m.group(0).replace(",", "").rstrip(".")
    nums = _NUM_RE.findall(text)
    return nums[-1].replace(",", "").rstrip(".") if nums else None


def eval_gsm8k(
    model: Rwkv7EvalModel,
    tok: RwkvWorldTokenizer,
    max_n: int = 50,
    gen_bs: int = 25,
    max_new_tokens: int = 384,
    use_think: bool = True,
) -> Dict[str, Any]:
    from datasets import load_dataset
    ds = load_dataset("openai/gsm8k", "main", split="test")
    rows = [ds[i] for i in range(min(max_n, len(ds)))]
    prompts = []
    golds = []
    for r in rows:
        prefix = "Assistant: <think>\n" if use_think else "Assistant: <think>\n</think>\n"
        p_txt = f"User: Solve the following math problem step by step and put your final numerical answer after ####.\n\n{r['question']}\n\n{prefix}"
        prompts.append(tok.encode(p_txt))
        golds.append(_extract_last_number(r["answer"]))

    preds: List[str] = []
    for s in range(0, len(prompts), gen_bs):
        preds.extend(
            model.generate_batch_greedy(
                prompts[s : s + gen_bs],
                max_new_tokens=max_new_tokens,
                stop_strings=("\nUser:", "User:"),
                tokenizer=tok,
            )
        )

    correct = 0
    non_empty_think = 0
    samples = []
    for i, (pred_txt, gold) in enumerate(zip(preds, golds)):
        ext = _extract_last_number(pred_txt)
        ok = (ext is not None and gold is not None and abs(float(ext) - float(gold)) < 1e-4)
        if ok:
            correct += 1
        if use_think and "</think>" in pred_txt and len(pred_txt.split("</think>")[0].strip()) >= 20:
            non_empty_think += 1
        if i < 3:
            samples.append({"gold": gold, "pred": ext, "ok": ok, "text_head": pred_txt[:220]})

    n = max(len(rows), 1)
    return {
        "n": len(rows),
        "exact_match": correct / n,
        "non_empty_think_rate": non_empty_think / n,
        "samples": samples,
    }


def run_benchmark_suite(
    label: str,
    model: Rwkv7EvalModel,
    tok: RwkvWorldTokenizer,
    args: argparse.Namespace,
) -> Dict[str, Any]:
    t0 = time.time()
    out: Dict[str, Any] = {
        "label": label,
        "config": {
            "n_layers": model.cfg.n_layers,
            "d_model": model.cfg.d_model,
            "d_ffn": model.cfg.d_ffn,
            "hadamard_block_size": model.hadamard_block_size,
            "spike_mode": model.spike_mode,
        },
        "tasks": {},
    }
    bs = args.batch_size
    task_list = [
        ("wikitext2", lambda: eval_wikitext2(model, tok, seq_len=1024, stride=512, batch_size=max(1, bs // 4))),
        ("arc_easy", lambda: eval_arc(model, tok, "ARC-Easy", args.arc_limit, bs)),
        ("arc_challenge", lambda: eval_arc(model, tok, "ARC-Challenge", args.arc_limit, bs)),
        ("piqa", lambda: eval_piqa(model, tok, args.piqa_limit, bs)),
        ("winogrande", lambda: eval_winogrande(model, tok, args.wg_limit, bs)),
        ("hellaswag", lambda: eval_hellaswag(model, tok, args.hs_limit, bs)),
        ("boolq", lambda: eval_boolq(model, tok, args.boolq_limit, max(1, bs // 2))),
        ("mmlu", lambda: eval_mmlu(model, tok, args.mmlu_per_subject, bs)),
        ("jcommonsenseqa", lambda: eval_jcommonsenseqa(model, tok, args.jcsqa_limit, bs)),
        ("gsm8k", lambda: eval_gsm8k(model, tok, max_n=args.gsm8k_limit, gen_bs=args.gsm8k_batch_size, max_new_tokens=args.gsm8k_max_tokens, use_think=True)),
    ]
    enabled = set(x.strip() for x in args.tasks.split(",") if x.strip())
    for tname, fn in task_list:
        if "all" not in enabled and tname not in enabled:
            continue
        ts = time.time()
        res = fn()
        res["elapsed_s"] = round(time.time() - ts, 1)
        out["tasks"][tname] = res
        if tname == "wikitext2":
            print(f"[{label}] {tname:15s}: ppl={res['ppl']:.3f} | fire={res['fire_rate']*100:.2f}% ({res['elapsed_s']}s)", flush=True)
        elif tname == "gsm8k":
            print(f"[{label}] {tname:15s}: exact_match={res['exact_match']*100:.1f}% (n={res['n']}) | think_nonempty={res['non_empty_think_rate']*100:.1f}% ({res['elapsed_s']}s)", flush=True)
        else:
            print(f"[{label}] {tname:15s}: acc={res['acc']*100:.2f}% acc_norm={res['acc_norm']*100:.2f}% (n={res['n']}) | fire={res['fire_rate']*100:.2f}% ({res['elapsed_s']}s)", flush=True)
    out["total_elapsed_s"] = round(time.time() - t0, 1)
    return out


# ============================================================================
# Offline CPU Self-Test (Standalone SNNP0003 Parity + Batched O(1) Step Parity)
# ============================================================================

def run_self_test() -> None:
    print("[self-test] verifying standalone SNNP0003 eval loader & batched O(1) step parity...")
    with tempfile.TemporaryDirectory(prefix="terspike_eval_selftest_") as td:
        td_path = Path(td)
        st_path = td_path / "mini.safetensors"
        snnp_path = td_path / "mini.snnp"
        tensors = _build_synthetic_mini_rwkv7_tensors(42)
        save_safetensors_dict(tensors, st_path)

        # 1. BF16 eval model vs Rwkv7RecoveryModel Teacher parity
        dev = torch.device("cpu")
        cfg = detect_rwkv7_config(tensors)
        ref_model = Rwkv7RecoveryModel(
            cfg, load_safetensors_dict(st_path), load_safetensors_dict(st_path),
            dev, torch.float32, teacher_mode="online",
            keep_ffn_int8_layers=[0], hadamard_block_size=32, spike_mode="relu2",
        )
        ref_model.eval()
        bf16_eval = load_bf16_as_eval_model(st_path, dev, torch.float32)

        inp = torch.tensor([[1, 5, 12, 7, 3, 9]], dtype=torch.long)
        with torch.no_grad():
            th = ref_model.forward_teacher_hidden(inp)
            ref_logits = F.linear(th, ref_model.head_w).float()
            eval_logits, _ = bf16_eval.forward_logits(inp)
            bf16_diff = float((ref_logits - eval_logits).abs().max().item())
            assert bf16_diff < 1e-4, f"BF16 eval parity drift: {bf16_diff}"
            print(f"[self-test] BF16 eval vs Teacher parity: max_logit_diff={bf16_diff:.2e} (PASS)")

        # 2. Export SNNP0003 and verify standalone SNNP0003 eval loader matches Student forward!
        export_snnp_v3_direct(ref_model, snnp_path, lm_head_int8=True)
        snnp_eval = load_snnp_v3_as_eval_model(snnp_path, dev, torch.float32)
        snnp_logits, fr = snnp_eval.forward_logits(inp)
        assert torch.isfinite(snnp_logits).all(), "Non-finite SNNP0003 eval logits"
        with torch.no_grad():
            sh_ref, _ = ref_model.forward_student_hidden(inp, lam_w=1.0, lam_spike=1.0, use_grad_checkpoint=False)
            ref_snnp_logits = F.linear(sh_ref, ref_model.head_w).float()
            snnp_vs_student_diff = float((snnp_logits - ref_snnp_logits).abs().max().item())
            assert snnp_vs_student_diff < 0.05, f"SNNP0003 vs QAT Student parity drift: {snnp_vs_student_diff}"
        print(f"[self-test] Standalone SNNP0003 vs QAT Student parity: max_logit_diff={snnp_vs_student_diff:.2e}, fire={fr*100:.2f}% (PASS)")

        # 3. Verify batched O(1) recurrent step_batch matches parallel forward_logits!
        inp2 = torch.tensor([[1, 5, 12, 7], [2, 8, 4, 6]], dtype=torch.long)
        par_logits, _ = snnp_eval.forward_logits(inp2)
        bsz, t_len = inp2.shape
        att_p = [torch.zeros((bsz, cfg.d_model)) for _ in range(cfg.n_layers)]
        ffn_p = [torch.zeros((bsz, cfg.d_model)) for _ in range(cfg.n_layers)]
        wkv_s = [torch.zeros((bsz, cfg.n_heads, cfg.head_size, cfg.head_size)) for _ in range(cfg.n_layers)]
        step_logits = []
        for t in range(t_len):
            x = F.embedding(inp2[:, t], snnp_eval.emb_w).float()
            vf = None
            for l, blk in enumerate(snnp_eval.blocks):
                x, vf, att_p[l], ffn_p[l], wkv_s[l] = blk.step_batch(
                    x, vf, att_p[l], ffn_p[l], wkv_s[l], snnp_eval.spike_mode, snnp_eval.dtype
                )
            h = F.layer_norm(x, (cfg.d_model,), snnp_eval.ln_out_w, snnp_eval.ln_out_b, eps=1e-5)
            step_logits.append(F.linear(h, snnp_eval.head_w).float())
        rec_logits = torch.stack(step_logits, dim=1)
        step_diff = float((par_logits - rec_logits).abs().max().item())
        assert step_diff < 1e-4, f"Batched step vs parallel drift: {step_diff}"
        print(f"[self-test] Batched O(1) step vs parallel forward parity: max_logit_diff={step_diff:.2e} (PASS)")

        # 4. Verify batched greedy generation & GSM8K extractor
        outs = snnp_eval.generate_batch_greedy([[1, 5, 12], [2, 8]], max_new_tokens=6, stop_strings=(), tokenizer=None)
        assert len(outs) == 2
        assert _extract_last_number("1200 * 0.75 = 900\n#### 900") == "900"
        assert _extract_last_number(r"Therefore the answer is \boxed{1,234}.") == "1234"
        print("[self-test] Batched greedy generation & answer extraction (PASS)")

    print("[self-test] ALL WORLD-BENCHMARK EVALUATOR CHECKS PASSED!")


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description="TerSpike v2 — World-Standard Benchmark Suite (BF16 & SNNP0003)")
    p.add_argument("--self-test", action="store_true")
    p.add_argument("--vocab", type=str, default=None, help="Path to rwkv_vocab_v20230424.txt")
    p.add_argument("--models", type=str, nargs="+", default=[], help="List of `label=type:path` (type: bf16 or snnp)")
    p.add_argument("--tasks", type=str, default="all", help="Comma-separated tasks or 'all'")
    p.add_argument("--batch-size", type=int, default=16)
    p.add_argument("--arc-limit", type=int, default=0, help="0 = full test set")
    p.add_argument("--piqa-limit", type=int, default=0, help="0 = full validation set")
    p.add_argument("--wg-limit", type=int, default=0, help="0 = full validation set")
    p.add_argument("--hs-limit", type=int, default=1000, help="HellaSwag sample count (0 = full 10k)")
    p.add_argument("--boolq-limit", type=int, default=1000, help="BoolQ sample count (0 = full 3270)")
    p.add_argument("--mmlu-per-subject", type=int, default=20, help="MMLU items per 57 subjects (20=1140, 0=full 14k)")
    p.add_argument("--jcsqa-limit", type=int, default=0, help="0 = full 1119 validation set")
    p.add_argument("--gsm8k-limit", type=int, default=50)
    p.add_argument("--gsm8k-batch-size", type=int, default=25)
    p.add_argument("--gsm8k-max-tokens", type=int, default=384)
    p.add_argument("--out-json", type=str, default="world_benchmarks.json")
    return p


def main() -> None:
    args = build_parser().parse_args()
    if args.self_test:
        run_self_test()
        return
    assert args.vocab and args.models, "--vocab and --models are required"
    tok = RwkvWorldTokenizer(Path(args.vocab))
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    dtype = torch.bfloat16 if (device.type == "cuda" and torch.cuda.is_bf16_supported()) else torch.float32

    all_results: Dict[str, Any] = {
        "device": torch.cuda.get_device_name(0) if device.type == "cuda" else "cpu",
        "triton_wkv7": bool(HAS_TRITON and device.type == "cuda"),
        "models": {},
    }
    for spec in args.models:
        label, rhs = spec.split("=", 1)
        kind, path_str = rhs.split(":", 1)
        print(f"\n{'='*72}\n[BENCH] Loading {label} ({kind}: {path_str})\n{'='*72}", flush=True)
        if kind == "bf16":
            model = load_bf16_as_eval_model(Path(path_str), device, dtype)
        elif kind == "snnp":
            model = load_snnp_v3_as_eval_model(Path(path_str), device, dtype)
        else:
            raise ValueError(f"Unknown model kind: {kind} (expected bf16 or snnp)")
        all_results["models"][label] = run_benchmark_suite(label, model, tok, args)
        del model
        gc.collect()
        if device.type == "cuda":
            torch.cuda.empty_cache()

    out_path = Path(args.out_json)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(all_results, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"\n[BENCH DONE] Saved full results -> {out_path}", flush=True)


if __name__ == "__main__":
    main()
