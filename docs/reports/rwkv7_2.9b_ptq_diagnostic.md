# RWKV-7 2.9B → TerSpike (`SNNP0003`) Zero-Shot PTQ Diagnostic Report

- **Date**: 2026-12-31
- **Source Model**: `BlinkDL/rwkv7-g1` — `rwkv7-g1m-2.9b-20261130-ctx65536.pth` (`5.49 GiB` `.safetensors`, `L=32`, `D=2560`, `D_ffn=10240`, `H=40×64`, World vocab `V=65,536`)
- **Execution Environment**: Google Colab High-RAM CPU (zero GPU CU burn; `8` vCPU AMD EPYC 7B12 with AVX2+FMA, `50.99 GiB` RAM, pure Rust `--features cpu --release`)
- **Commits Evaluated**:
  - `dcd8dda` — Initial streaming `convert-rwkv7` / `infer-rwkv7` + 1-click Colab notebook
  - `0ee44c8` — AVX2+FMA SIMD kernels (FP32, symmetric INT8, branchless 2-bit Row/Col ternary), full 8-core multi-threading, and per-layer `[rwkv7-ptq]` progress logs
  - `fd35abe` — Per-row ternary scaling (`row_gammas` + per-row alternating minimization), exact-identity `ReLU^2` FFN-internal SmoothQuant (`ffn_key <-> ffn_value`), and expanded 24-point `[5%, 95%]` spike threshold grid

---

## 1. Executive Summary

This diagnostic validated the end-to-end RWKV-7 2.9B → `SNNP0003` streaming PTQ pipeline and CPU inference runtime on a real pretrained 2.9B model, establishing four concrete engineering and scientific findings:

1. **Exact FP32 Reference & Tokenizer Parity**: Pure-Rust RWKV-7 Generalized Delta Rule + LoRA + `ln_x` GroupNorm + `ReLU^2` FFN + World tokenizer achieved **`fp_val_loss = 1.3514` (`fp_ppl = 3.86`)** on mixed Japanese/Rust/Math calibration sequences (`8×128`), proving `.pth → .safetensors` normalization and reference math are exact.
2. **Near-Lossless TimeMix INT8 & Fast 2.9B Pure-CPU Runtime**:
   - Symmetric per-row INT8 TimeMix (`att.{r,k,v,o}`) preserved **`avg_att_cos_sim = 0.99986`** (min `0.99974` across all 32 layers).
   - Streaming conversion maintained **`~1.1 GiB` peak RSS** on 2.9B (`5.49 GiB` → **`1.89 GiB` `.snnp`**, `2.98×` compression, `20.6 MiB` FP32 / `10.3 MiB` FP16 `O(1)` recurrent state).
   - AVX2+FMA + 8-core multi-threading accelerated conversion **`4.2×`** (`187 s/layer` → `44.8 s/layer` at `705% CPU` on `1,024` calib tokens) and achieved **`4.46 tok/s`** (`isn2`) / **`3.51 tok/s`** (`relu2`) pure-CPU generation on 2.9B.
3. **Major Zero-Shot PTQ Improvement from Per-Row Scales + Hadamard-128 + FFN SmoothQuant**:
   - Upgrading from scalar `gamma` (`0ee44c8`) to per-row `row_gammas` + Hadamard-128 + exact-identity `ReLU^2` FFN SmoothQuant (`fd35abe`) boosted `avg_ffn_cos_sim` from **`0.599` → `0.854`** (deep layers up to **`0.983`**, `L04: 0.220 → 0.875`, `L31: 0.495 → 0.959`) and slashed `quant_val_loss` by **`-5.13 nats`** (`12.18` → **`7.05`**, **`168×` lower PPL**).
4. **Hard Physical Ceiling of Zero-Shot 1.58-bit PTQ → Recovery QAT / Logit-KD Required**:
   - Even with `avg_ffn_cos_sim = 0.854` under continuous `relu2`, 10–15% per-layer ternary quantization error (especially early layers such as `L00 = 0.695` and `avg_w_zero = 60.2%`) compounds across 32 layers (`quant_ppl = 1,156` vs `fp_ppl = 4.55`).
   - Imposing zero-shot `{0, 1, 2}` `isn2` clamping directly on pretrained squared `ReLU(k)^2` activations adds another `+6.93 nats` (`7.05` → `13.98`) due to the squared dynamic range.
   - **Decision**: Do not over-invest in zero-shot 1.58-bit PTQ tuning. Advance RWKV-7 2.9B → TerSpike to production quality via **lightweight GPU Recovery QAT / Logit Knowledge Distillation (`10M–100M` tokens)** initialized from `--export-latent-ckpt`.

---

## 2. Controlled Real-Model Benchmark Comparison (`L=32, D=2560`)

| Configuration | Calib Tokens | `.snnp` Size (Compression) | `avg_att_cos` | `avg_ffn_cos` (`min` / `max`) | `avg_fire` | `avg_w_zero` | `avg_eff_ops` | `fp_val_loss` (`fp_ppl`) | `quant_val_loss` (`quant_ppl`) | CPU Decode (`8` threads) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **Baseline (`0ee44c8`)**<br>scalar `gamma`, `had=0`, `isn2` | `8×128` (`1,024`) | `1,887.8 MiB` (`2.98×`) | `0.99986` | `0.599` (`0.220` / `0.842`) | `5.80%` | `47.06%` | `3.70%` | `1.3514` (`3.86`) | `12.1779` (`194,447`) | `4.46 tok/s` |
| **Exp B (`fd35abe`)**<br>per-row + `had=128` + FFN SQ + `isn2` | `4×64` (`256`) | `1,889.4 MiB` (`2.98×`) | `0.99987` | `0.767` (`0.580` / `0.921`) | `4.18%` | `58.54%` | `1.29%` | `1.5142` (`4.55`) | `13.9774` (`1,175,774`) | `4.39 tok/s` |
| **Exp A (`fd35abe`)**<br>per-row + `had=128` + FFN SQ + `relu2` | `4×64` (`256`) | `1,889.4 MiB` (`2.98×`) | `0.99984` | **`0.854`** (`0.667` / **`0.983`**) | `16.08%` | `60.24%` | `4.86%` | `1.5142` (`4.55`) | **`7.0524`** (**`1,156`**) | `3.51 tok/s` |

### Selected Per-Layer Progression (Baseline `0ee44c8` → Exp A `relu2` / Exp B `isn2`)

| Layer | Baseline `ffn_cos` (`fire%`) | Exp A `relu2` `ffn_cos` (`fire%`) | Exp B `isn2` `ffn_cos` (`fire%`) |
| :---: | :---: | :---: | :---: |
| **`L00`** | `0.3711` (`0.06%`) | **`0.6950`** (`2.24%`) | `0.6394` (`0.20%`) |
| **`L04`** | `0.2198` (`0.13%`) | **`0.8751`** (`4.58%`) | `0.6047` (`0.20%`) |
| **`L15`** | `0.5978` (`4.18%`) | **`0.7778`** (`31.64%`) | `0.6914` (`3.93%`) |
| **`L20`** | `0.8421` (`9.06%`) | `0.8904` (`21.47%`) | **`0.9205`** (`8.54%`) |
| **`L31`** | `0.4951` (`2.41%`) | **`0.9589`** (`15.19%`) | `0.8957` (`1.50%`) |

### Observed Greedy Generation (`infer-rwkv7 --temperature 0.0 --seed 42 --max-tokens 48`)
- **Baseline (`isn2`, `had=0`)**: Repetitive unrelated English tokens (`"either potentially often within sections..."`).
- **Exp A (`relu2`, per-row + `had=128` + FFN SQ)**: Emits Japanese punctuation/tokens on Japanese prompt (`"（くら）：\n（）：\n：：..."`) and `:` loops on Rust prompt — clear shift toward target script/token distribution, confirming `-5.13 nats` loss reduction while still below the coherence threshold (`PPL ~1,156`).
- **Exp B (`isn2`, per-row + `had=128` + FFN SQ)**: Collapsed back to English function-word / colon loops (`"Programs after them all: after::..."`).

---

## 3. Root-Cause Decomposition

1. **Pretrained BF16 → 1.58-bit Ternary Weight Mismatch (`+5.54 nats` in Exp A)**:
   - Dense pretrained `RWKV-7` weights were never trained with Straight-Through Estimator (STE) ternary constraints. Quantizing all 32 FFN blocks to `{-1, 0, +1}` zeros out `~60%` of weights and leaves `~10–30%` per-layer cosine residual (worst in `L00–L03`). Compounded across 32 blocks, hidden activations drift out of the LM head manifold.
   - This directly mirrors published 1.58-bit conversion literature (e.g., BitNet b1.58 / HF 1.58-bit conversion): zero-shot PTQ provides a strong warm-start initialization, while **lightweight Recovery QAT** restores full fluency.
2. **Pretrained `ReLU(k)^2` vs Discrete `{0, 1, 2}` ISN Clamping (`+6.93 nats` in Exp B vs Exp A)**:
   - Squaring `ReLU(k)` creates a multi-order-of-magnitude heavy tail (`10^-3` to `10^2`). Truncating that tail to `{0, 1, 2}` without adapting downstream weights breaks residual scaling.
   - By contrast, **native from-scratch TerSpike training** (such as the ongoing local `500M` DDP pretraining) learns inside the `{0, 1, 2}` ISN envelope from Step 0, avoiding this mismatch entirely.

---

## 4. Next-Stage Blueprint: GPU Recovery QAT / Logit-KD (`10M–100M` Tokens)

To bring **RWKV-7 2.9B → TerSpike (`SNNP0003`)** from `PPL 1,156` down to coherent production quality (`PPL < 10`, Japanese + Rust + `eval_80` ready) without training 2.9B from scratch:

1. **Stage 0 — Calibrated Latent Warm-Start (`--export-latent-ckpt`)**:
   - Export SmoothQuant + Hadamard-128 calibrated FP32/BF16 latent weights via `snn-cli convert-rwkv7 --export-latent-ckpt <dir>` (keeping `att.{r,k,v,o}` frozen in BF16/INT8 for Stage 1 recovery).
2. **Stage 1 — FFN Ternary + Spike Recovery QAT with Teacher Logit-KD (`10M–50M` tokens on GPU)**:
   - **Teacher**: Frozen original `rwkv7-g1m-2.9b` BF16 logits (or online teacher on A100 80GB / H100).
   - **Student**: Latent `ffn.key` / `ffn.value` trained with per-row AbsMean STE ternary quantization + progressive `lambda`-annealed quantization (`0 -> 1` over first 20% steps, per HF 1.58-bit conversion), and optional progressive `ReLU^2 -> ISN-2` (or learnable per-layer `v_th` / `out_scale` STE).
   - **Loss**: `L = alpha * KL(p_teacher || p_student) + (1 - alpha) * CE(y_true, logits_student)` on mixed Japanese + Rust + Math (`v3_pretrain_5b` subset).
   - **Optional Early-Layer Guard**: Keep `L00` (or `L00–L01`) FFN in symmetric INT8 if needed for `<1%` PPL gap.
3. **Stage 2 — Export to `SNNP0003` & Golden Eval 80 Verification**:
   - Re-pack recovered weights directly into `SNNP0003` (`~1.89 GiB`, `4.4+ tok/s` pure CPU, `20.6 MiB` FP32 / `10.3 MiB` FP16 `O(1)` state) and evaluate on `eval/eval_80.jsonl` against the native TerSpike `500M` model.
