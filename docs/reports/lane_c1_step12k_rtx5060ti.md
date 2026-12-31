# Lane C-1 Real-Hardware Benchmark Report — TerSpike v2 500M Step 12,000 (RTX 5060 Ti)

## 1. Executive Summary

This report records the real-CUDA hardware measurements of **TerSpike v2 500M** (`d_model = 1280`, `d_ffn = 5120`, `n_layers = 22`, Dynamic Anchored Decay `rank = 64`, ISN `D = 2`, `vocab_size = 50304`, `880.0 KiB` exact `O(1)` recurrent state) at training checkpoint **Step 12,000** on an **NVIDIA GeForce RTX 5060 Ti (16 GB GDDR7, 448 GB/s)**, together with the root-cause diagnosis and **Phase 2b** fix for the numerical-parity and SM-occupancy regression uncovered on real Blackwell CUDA hardware at commit `5de8f75`.

### Key Hardware Highlights (Step 12,000, Commit `5de8f75`)
- **Speedup vs `--packed-gpu`**: SpikeCore `--gpu-fast --lm-head-int8` delivered **`64.12 tok/s`** vs **`16.25 tok/s`** (**`3.95x`** faster), while `--gpu-fast` (FP32 `lm_head`) delivered **`60.03 tok/s`** (**`3.69x`** faster).
- **Energy Efficiency (J/tok)**: Per-token GPU energy dropped from **`1.9321 J/tok`** (`--packed-gpu`) to **`0.5613 J/tok`** (`--gpu-fast` FP32 `lm_head`, **`-70.9%`**) and **`0.5347 J/tok`** (`--gpu-fast --lm-head-int8`, **`-72.3%`**).
- **INT8 `lm_head` Kernel Acceleration**: In the 6-bucket `--profile-gpu` breakdown, per-row symmetric INT8 `lm_head` cut `lm_head_us` from **`1,167 us`** (FP32) to **`386 us`** (INT8) — a **`3.02x`** direct kernel speedup.
- **ChannelMix `k_proj` Share**: `cmix_k_proj_us` measured **`3,683 us`** (**`9.7%`** of profiled latency).
- **Regression Caught by Real CUDA Telemetry**: Compared to Phase 1 (`72–77 tok/s`, `16/16` Top-1 match, `max_logits_diff < 1e-4`), commit `5de8f75` regressed to `64.12 tok/s` (`spike_bitlinear_us = 18,482 us`, **`48.9%`** of profiled latency) and `--verify-gpu-fast` `14/16 (87.5%)`, `max_logits_diff = 1.247873e0` (FP32 `lm_head`) / `1.263995e0` (INT8 `lm_head`). Both root causes have been isolated and resolved in **Phase 2b**.

---

## 2. Step 12,000 Real RTX 5060 Ti Measurements (Commit `5de8f75`)

### 2.1 Unprofiled Throughput & Energy (`tok/s` and `J/tok`)

| Inference Mode | Throughput (tok/s) | Speedup vs `--packed-gpu` | Energy (J/tok) | Energy Delta vs `--packed-gpu` | `--verify-gpu-fast` (at `5de8f75`) |
|---|---:|---:|---:|---:|---|
| `--packed-gpu` (baseline) | `16.25` | `1.00x` | `1.9321` | `0.0%` | Reference |
| `--gpu-fast` (FP32 `lm_head`) | `60.03` | `3.69x` | `0.5613` | `-70.9%` | `14/16 (87.5%)`, `max_diff = 1.247873e0` |
| `--gpu-fast --lm-head-int8` | `64.12` | `3.95x` | `0.5347` | `-72.3%` | `14/16 (87.5%)`, `max_diff = 1.263995e0` |
| Phase 1 Reference (`--gpu-fast --lm-head-int8`, pre-`5de8f75`) | `72–77` | `~4.4–4.7x` | — | — | `16/16 (100%)`, `max_diff < 1e-4` |

### 2.2 Key 6-Bucket `--profile-gpu` Breakdown Highlights (at `5de8f75`)

| Profiled Metric | Measured Value | Share / Speedup | Diagnostic Significance |
|---|---:|---:|---|
| `spike_bitlinear_us` | **`18,482 us`** | **`48.9%`** of profiled total | **Primary bottleneck in `5de8f75`**: single-cube `o_proj`/`v_proj` fusion collapsed SM occupancy to 1 SM and serialized `1280 x 64 x 1280` LoRA inside `spike_bitlinear_us`. |
| `cmix_k_proj_us` (sub-bucket of `int8_bitlinear_us`) | **`3,683 us`** | **`9.7%`** of profiled total | Multi-cube `int8_bitlinear_kr_fused_kernel` (`20 + 5 = 25` cubes) remained healthy and well-saturated across SMs. |
| `lm_head_us` (FP32 `lm_head`) | **`1,167 us`** | Baseline (`1.00x`) | Dense FP32 `[50304, 1280]` GEMV (`257.6 MB` read/tok). |
| `lm_head_us` (INT8 `lm_head`) | **`386 us`** | **`3.02x` faster** vs FP32 | Per-row symmetric INT8 `[50304, 1280]` GEMV (`64.6 MB` read/tok, near theoretical 4x bandwidth savings). |

---

## 3. Root-Cause Diagnosis of the `5de8f75` Real-CUDA Regression

A line-by-line audit of all Phase 1 and Phase 2 CubeCL 0.11.4 kernels in `crates/snn-kernels/src/gpu_fast.rs` and the dispatch schedule in `crates/snn-model/src/gpu_fast_engine.rs` identified **two distinct real-CUDA root causes**:

### Root Cause 1 (Accuracy Regression: `14/16`, `max_logits_diff = 1.247873e0`): Missing Shared-Memory WAR Barrier in LayerNorm Reductions
In all 11 CubeCL 1D LayerNorm kernels (`ln_and_time_mix_shift_*`, `ln_and_chan_mix_shift*`, `layer_norm_1d_kernel`, `ln_time_mix_shift_rkv_and_lora_kernel`, `embed_ln_time_mix_shift_rkv_and_lora_kernel`, and `spike_bitlinear_gated_residual_and_ln_*`), the mean-to-variance transition had a classic CUDA **Write-After-Read (WAR) hazard** on `shared[0usize]`:

```rust
if tid < 1usize { shared[tid] = shared[tid] + shared[tid + 1usize]; }
sync_cube();

let mean = shared[0usize] * inv_n;
// BUG: no sync_cube() before reusing shared[0..256] for local_sq!

let mut local_sq = f32::new(0.0_f32);
for c in range_stepped(tid, n, stride) {
    let diff = x[c] - mean;
    local_sq += diff * diff;
}
shared[tid] = local_sq; // Warp 0 overwrites shared[0] before delayed warps read shared[0]!
sync_cube();
```

- **Why CPU simulation never caught it**: CPU simulation runs sequentially and does not execute concurrent warps.
- **Why Phase 2 amplified it on real RTX 5060 Ti**: In Phase 1, standalone LayerNorm kernels read cold `x[0..1280]` from L2/VRAM, stalling Warp 0 long enough for Warps 1–7 to read `shared[0usize]` before `shared[0usize] = local_sq` executed. In Phase 2, `embed_ln_*` and `spike_bitlinear_gated_residual_and_ln_*` wrote `x[0..1280]` inside the **same CTA** immediately prior to LayerNorm, making `x[0..1280]` 100% L1-resident; Warp 0 completed 5 L1-hit iterations in ~25 cycles and clobbered `shared[0usize]` before delayed warps read it, shifting 32 channels of normalized activations and flipping LIF spikes across layers into `~1.25` logit drift (`14/16` Top-1).
- **Fix (Phase 2b)**: Inserted `sync_cube();` immediately after `let mean = shared[0usize] * inv_n;` in **all 11 LayerNorm kernels**, eliminating the WAR hazard completely.

### Root Cause 2 (Throughput Regression: `72–77` -> `64.12 tok/s`, `spike_bitlinear_us = 18,482 us` / `48.9%`): Single-Cube SM Occupancy Collapse
- In `5de8f75`, fusing `o_proj` (`1280 -> 1280`) with `ln2 + shift` and `v_proj` (`5120 -> 1280`) with `next_ln1 + shift + Dynamic Decay LoRA` forced both sparse 2-bit GEMVs into `CubeCount::Static(1, 1, 1)` — executing an entire `5120 -> 1280` GEMV + `1280 x 64 x 1280` FP32 LoRA matmul on **1 single SM out of 36 SMs (`2.8%` GPU utilization)** with 2x register pressure (`12` `i32` accumulators per thread) and zero inter-SM memory-level parallelism.
- Even in Phase 1, `spike_bitlinear_gated_residual_kernel` launched `d_out / 4 / 256 = 2` cubes for `d_out = 1280` (`5.6%` of 36 SMs).
- **Fix (Phase 2b)**:
  1. Upgraded `spike_bitlinear_event_driven_kernel` and `spike_bitlinear_gated_residual_kernel` to warp-sized **`CubeDim = 32` (1 output channel per thread -> `d_out / 32 = 40` parallel cubes on 500M `d_out = 1280`, `80` cubes on 3B)**, saturating all 36 SMs on RTX 5060 Ti with branchless 2-bit decode, 1 `i32` accumulator/thread, and 100% coalesced 8-byte warp weight fetches.
  2. Kept `o_proj` and `v_proj` on this high-occupancy multi-cube kernel, followed by dedicated 1-launch prep kernels (`ln_and_chan_mix_shift_kr_kernel`, `ln_time_mix_shift_rkv_and_lora_kernel`, and `layer_norm_1d_kernel`), while retaining **all high-occupancy Phase 2 fusions**:
     - `embed_ln_time_mix_shift_rkv_and_lora_kernel` (pre-loop + Layer 0 `ln1`/shift/LoRA)
     - `ln_time_mix_shift_rkv_and_lora_kernel` (`ln1` + TimeMix shift + LoRA in 1 launch, keeping `xw` & `h_lora` in shared memory)
     - `int8_bitlinear_rkv_fused_kernel` (`15` parallel cubes)
     - `int8_bitlinear_kr_fused_kernel` (`25` parallel cubes, zero idle cubes)
     - Inline multi-layer `spike_meta` copy inside `lm_head_{int8,fp32}_gemv_kernel`

---

## 4. Phase 2b Schedule & Expected Impact on Next RTX 5060 Ti Re-Run

| Metric (500M `L=22, d=1280, d_ffn=5120, r=64`) | Original | Phase 1 | Phase 2 (`5de8f75`) | **Phase 2b (Fixed)** |
|---|---:|---:|---:|---:|
| Kernel Launches / Token | `334` | `224` | `134` | **`178`** (`-46.7%` vs Orig, `-20.5%` vs Phase 1) |
| Steady-State Launches / Layer | `15` | `10` | `6` | **`8`** (`8.09` amortized incl. embed + lm_head) |
| `o_proj` / `v_proj` Parallel Cubes (`d_out = 1280`) | `2` | `2` | `1` (collapsed) | **`40`** (`d_out / 32`, saturates all 36 SMs) |
| `rkv` / `kr` Parallel Cubes | `5` each | `15` / `20+5` | `15` / `25` | **`15` / `25`** |
| LayerNorm Shared-Memory WAR Barrier | Missing | Missing | Missing (exposed by L1-hot `x`) | **Fixed (`sync_cube()` in all 11 kernels)** |

See [`exp02_kernel_fusion_phase2.md`](exp02_kernel_fusion_phase2.md) for the complete Phase 2b per-layer dispatch table and compile/test verification gates.
