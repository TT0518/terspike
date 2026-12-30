# Experiment 02 — Phase 2: SpikeCore (`--gpu-fast`) Kernel Fusion & Launch-Overhead Reduction

## Executive Summary

Phase 2 of Experiment 02 reduces GPU kernel launch count in SpikeCore (`--gpu-fast`) from **10 launches/layer (224 launches/tok on 500M)** down to **6 launches/layer (134 launches/tok on 500M)** — a **-40.2% reduction in host dispatch overhead vs Phase 1** and a **-59.8% reduction vs the Original 15 launches/layer (333–334 launches/tok) baseline** — while preserving strict FP32 residual/state/LIF precision, CubeCL 0.11.4 CUDA-MLIR safety, Vulkan/WGPU binding (`<= 8`) and shared-memory (`<= 16 KiB`) limits, and `< 1e-4` numerical parity with 100% Top-1 token match across all inference modes.

The same 6 launches/layer schedule also covers the official **3B** preset (`d_model = 2560`, `n_layers = 34`, `decay_lora_rank = 64`), reducing 3B dispatches from **344 launches/tok** (Phase 1) to **206 launches/tok** (**-40.1%**).

---

## Per-Layer & Total Kernel Launch Comparison

### TerSpike v2 500M (`n_layers = 22`, `d_model = 1280`, `d_ffn = 5120`, Dynamic Anchored Decay `rank = 64`, ISN `D = 2`)

| Pipeline Stage | Original (Pre-Exp02) | Phase 1 | Phase 2 | Fusion / Elimination Mechanism |
|---|---:|---:|---:|---|
| **Pre-Loop** (`embed` + reset layer spike counters + L0 `ln1`/shift/LoRA) | 1 | 1 | **1** | Fused into `embed_ln_time_mix_shift_rkv_and_lora_kernel` |
| TimeMix `ln1` + token-shift | 1 | 1 | **0** | Fused into previous layer `v_proj` (or pre-loop for Layer 0) |
| TimeMix Dynamic Decay LoRA (`w1` + `w2`) | 2 | 1 | **0** | Fused into previous layer `v_proj` (or pre-loop for Layer 0); `xw` & `h_lora` stay in shared memory |
| TimeMix `r_proj`, `k_proj`, `v_proj` | 3 | 1 | **1** | `int8_bitlinear_rkv_fused_kernel` reading packed `x_rkv_and_dw[0..3*d]` |
| TimeMix RWKV + LIF + spike compaction + layer counter | 1 | 1 | **1** | `rwkv_lif_step_fused_packed_kernel` with `delta_w_offset = 3*d` |
| TimeMix `o_proj` + sigmoid gate + residual add | 2 | 1 | **1** | Fused with `ln2` + ChannelMix shift in `spike_bitlinear_gated_residual_and_ln_cmix_shift_kernel` |
| ChannelMix `ln2` + token-shift | 1 | 1 | **0** | Fused into TimeMix `o_proj` kernel |
| ChannelMix `k_proj` + `r_proj` | 2 | 2 | **1** | Fused 1D zero-idle-cube `int8_bitlinear_kr_fused_kernel` (`cubes_k + cubes_r` cubes) |
| ChannelMix LIF/SiLU/ReLU² + spike compaction + layer counter | 1 | 1 | **1** | `channel_mix_lif_step_fused_act_kernel` |
| ChannelMix `v_proj` + sigmoid gate + residual add | 2 | 1 | **1** | Fused with next layer `ln1`+shift+LoRA (`0..L-2`) or final `ln_out` (`L-1`) |
| **Per-Layer Total (Dynamic Decay)** | **15** | **10** | **6** | **-40.0% vs Phase 1 / -60.0% vs Original** |
| **Post-Loop** (`ln_out`, `lm_head`, `append_layer_spike_meta`) | 3 | 3 | **1** | `ln_out` fused into final `v_proj`; multi-layer `spike_meta` copy piggybacked inside `lm_head_{int8,fp32}_gemv` |
| **500M Total Launches / Token** | **334** | **224** | **134** | **-90 launches/tok (-40.2%) vs Phase 1; -200 (-59.9%) vs Original** |
| **Amortized Launches / Layer (incl. embed + lm_head)** | **15.18** | **10.18** | **6.09** | Strictly `<= 7.0` launches/layer |

### Scaling Across Presets & Runtime Modes

| Configuration | Phase 1 Launches/tok | Phase 2 Launches/tok | Amortized / Layer | Delta vs Phase 1 |
|---|---:|---:|---:|---:|
| **500M** (`L=22, d=1280`, Dynamic Decay, FP32 or INT8 `lm_head`) | 224 | **134** | **6.09** | **-40.2%** |
| **500M** (`L=22, d=1280`, Static Decay, FP32 or INT8 `lm_head`) | 202 | **134** | **6.09** | **-33.7%** |
| **500M** (`L=22, d=1280`, Dynamic Decay + `CmixKPruneConfig` enabled) | 246 | **156** | **7.09** | **-36.6%** |
| **3B** (`L=34, d=2560`, Dynamic Decay `rank=64`, FP32 or INT8 `lm_head`) | 344 | **206** | **6.06** | **-40.1%** |

---

## New & Enhanced CubeCL 0.11.4 Kernels (`crates/snn-kernels/src/gpu_fast.rs`)

All new kernels follow CubeCL 0.11.4 CUDA-MLIR-safe manually unrolled tree reductions (`tid < 128 .. tid < 1`), keep all `sync_cube()` barriers outside divergent `terminate!()` paths, stay strictly within `<= 8` storage buffer bindings, and enforce `<= 15,872 B < 16 KiB` workgroup shared memory via compile/launch guards (`can_fuse_ln_tmix_shift_lora`, `can_fuse_vproj_tmix_shift_lora`).

1. **`embed_ln_time_mix_shift_rkv_and_lora_kernel`** (`6` bindings, `<= 14 KiB` shared mem):
   - Fuses token embedding fetch, per-layer spike counter reset (`active_idx_and_counts[1..1+n_layers] = 0`), Layer 0 FP32 `ln1`, TimeMix token-shift (`xr, xk, xv -> x_rkv_and_dw[0..3*d]`), in-place `time_prev_x` update, and Dynamic Decay LoRA (`delta_w -> x_rkv_and_dw[3*d..4*d]`).
2. **`ln_time_mix_shift_rkv_and_lora_kernel`** (`4` bindings, `<= 14 KiB` shared mem):
   - Standalone fused `ln1` + TimeMix shift + Dynamic Decay LoRA (used whenever a previous layer did not fuse `v_proj` with `next_ln1`, e.g., `--no-spike-ternary` or `d > 2560`). Eliminates the global memory write/read round-trip of `xw`.
3. **`int8_bitlinear_kr_fused_kernel`** (`4` bindings, `<= 13 KiB` shared mem) + `int8_bitlinear_kr_fused_into_cpu`:
   - Fuses ChannelMix `k_proj [d_model -> d_ffn]` and `r_proj [d_model -> d_model]` into a single 1D grid of `cubes_k + cubes_r` cubes (zero idle cubes, full concurrent SM occupancy across `k_proj` and `r_proj`).
   - Supports arbitrary per-layer `d_ffn_per_layer` and `CmixKPruneConfig` (pruning operates in-place on `x_kr[0..d_model]`, leaving `x_kr[d_model..2*d_model]` untouched).
   - Preserves `cmix_k_proj_us` profiling attribution proportionally by output projection weight share `d_ffn / (d_ffn + d_model)` while benchmarking the exact fused dispatch count.
4. **`ln_and_chan_mix_shift_kr_kernel`** (`4` bindings, `1 KiB` shared mem):
   - Writes `xk` and `xr` into packed `x_kr [2*d_model]` when `o_proj` is not fused with `ln2` (e.g., `--no-spike-ternary`).
5. **`spike_bitlinear_gated_residual_and_ln_cmix_shift_kernel`** (`8` bindings, `9 KiB` shared mem):
   - Fuses TimeMix `o_proj` event-driven 2-bit GEMV + receptance sigmoid gate + in-place residual add `x` + FP32 `ln2` + ChannelMix token-shift (`x_kr [xk, xr]`) + `chan_prev_x` update in 1 cube (`num_quads_per_thread in {1, 2, 3}` covering up to `d_model = 3072` in a single pass over active spike tiles).
6. **`spike_bitlinear_gated_residual_and_ln_tmix_shift_lora_kernel`** (`8` bindings, `<= 15.5 KiB` shared mem):
   - Fuses ChannelMix `v_proj` event-driven 2-bit GEMV + receptance sigmoid gate + in-place residual add `x` + next layer's FP32 `ln1` + TimeMix token-shift + optional Dynamic Decay LoRA into `x_rkv_and_dw [4*d_model]` in 1 cube (`FUSED_LORA_SHARED_ACTIVE_SPIKES = 512`, fitting typical 500M `~8%` firing `K ~ 410` in one tile and streaming multi-tile cleanly at higher firing rates).
7. **`spike_bitlinear_gated_residual_and_ln_out_kernel`** (`7` bindings, `9 KiB` shared mem):
   - Fuses final-layer ChannelMix `v_proj` + gate + residual add + final `ln_out(x) -> h_norm`, eliminating standalone `layer_norm_1d_kernel`.
8. **Inline Multi-Layer Spike Meta Copy in `lm_head_{int8,fp32}_gemv{_global}_kernel`** + `delta_w_offset` in `rwkv_lif_step_fused_packed_kernel`:
   - Thread 0 of `lm_head` copies all `n_layers` per-layer spike counters directly into `logits_and_meta[vocab_size..vocab_size + n_layers]`, completely eliminating `launch_append_layer_spike_meta`.
   - `shared_fast_bucket` now includes exact `1280` (500M) and `2560` (3B) buckets, saving `2–3 KiB` of shared memory per workgroup for higher SM occupancy.

---

## Launch-Count Telemetry (`crates/snn-model/src/gpu_fast_engine.rs`)

- Added `#[serde(default)] pub kernel_launches: usize` to `GpuStepProfile` (100% backward-compatible with legacy JSON lacking the field).
- Added `GpuProfileAccumulator::record_step_with_launches(...)` (retaining `record_step_detailed` and `record_step` unchanged) and updated `GpuProfileAccumulator::format_table(...)` to print `Kernel Launches    : <N> launches/tok (<L> launches/layer)` directly alongside `dispatch_us`, `tok/s`, `MB/tok`, and `GB/s`.
- Added `estimate_gpu_fast_kernel_launches_per_token(config, lm_head_int8, cmix_k_prune)` and `FastGpuSpikingRwkv::estimated_kernel_launches_per_token()`, cross-checked against the live CubeCL launch counter in `forward_hardware_inner` via `debug_assert_eq!`.

---

## Verification & Parity Results

All four required verification gates passed cleanly with **0 failures** and **0 warnings**:

| Check | Command | Result |
|---|---|---|
| Full Workspace CPU Tests | `CARGO_BUILD_JOBS=4 cargo test --workspace --features cpu --locked -- --test-threads=1` | **PASS — 239 passed, 0 failed, 0 ignored** (`snn-cli`: 75+8, `snn-core`: 14, `snn-harness`: 38+2+1+3+5, `snn-kernels`: 38, `snn-model`: 55) |
| Workspace Clippy (all targets) | `CARGO_BUILD_JOBS=4 cargo clippy --workspace --features cpu --all-targets --locked -- -D warnings` | **PASS — 0 warnings** |
| Vulkan Feature Compile Check | `CARGO_BUILD_JOBS=4 cargo check --workspace --no-default-features --features vulkan --locked` | **PASS — 0 warnings** |
| CUDA Feature Compile Check | `CARGO_BUILD_JOBS=4 cargo check --workspace --no-default-features --features cuda --locked` | **PASS — 0 warnings** |

### Numerical Parity & New Unit Tests Covered
- `snn_kernels::gpu_fast::tests::phase2_int8_bitlinear_kr_fused_parity_across_variable_dffn_and_pruned_xk`: Exact `0.0` diff across `(17,29)`, `(50,153)`, `(64,256)`, `(128,384)`, `(1280,5120)` with `CmixKPruneConfig`-style masked `xk` and untouched `xr`.
- `snn_kernels::gpu_fast::tests::phase2_shared_memory_fusion_guards_cover_125m_500m_1p5b_and_3b_safely`: Verifies `<= 16 KiB` shared-memory invariants for 125M, 500M, 1.5B, 3B, static decay up to `3072`, and clean fallback for 7B (`d=4096`) and oversized ranks.
- `snn_model::gpu_fast_engine::tests::phase2_kernel_launch_reduction_500m_3b_and_all_modes`: Verifies exact `134` launches/tok (`6.09/layer <= 7.0`) on 500M (dynamic & static decay, FP32 & INT8 `lm_head`), `156` launches/tok with `CmixKPruneConfig`, `206` launches/tok (`6.06/layer`) on 3B, and end-to-end `GpuStepProfile.kernel_launches` + `format_table()` + serde roundtrip.
- `snn_model::gpu_fast_engine::tests::phase2_parity_no_spike_ternary_variable_dffn_and_cmix_k_prune`: Verifies 16-step `max_logits_diff < 1e-4` and 16/16 (100%) Top-1 match vs `PackedSpikingRwkv` across `--no-spike-ternary`, variable `d_ffn_per_layer` (`[192,128,256]` and `[160,224,128]`), ISN `D=2`, and all `CmixKPruneConfig` modes (`Int8Zero`, `Teal`, `Wina`), alongside all existing standard TerSpike, bipolar, tied/untied, dense, and `--lm-head-int8` parity tests.
