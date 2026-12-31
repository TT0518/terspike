# Experiment 02 — Phase 2 / 2b: SpikeCore (`--gpu-fast`) Kernel Fusion & High-Occupancy Dispatch Schedule

## Executive Summary

Experiment 02 Phase 2b refines SpikeCore (`--gpu-fast`) kernel fusion based on real **RTX 5060 Ti** CUDA hardware profiling of TerSpike v2 500M at Step 12,000 (see [`lane_c1_step12k_rtx5060ti.md`](lane_c1_step12k_rtx5060ti.md)). It achieves **8 steady-state launches/layer (`178` launches/tok on 500M — `-46.7%` vs Original `334` and `-20.5%` vs Phase 1 `224`)** while preserving **100% multi-cube SM occupancy across every GEMV** (`d_out / 32 = 40` parallel cubes for `o_proj`/`v_proj`, `15` cubes for `rkv`, `25` cubes for `kr`, `197` cubes for `lm_head`) and fixing the real-CUDA shared-memory WAR race condition across all 11 LayerNorm kernels.

On the official **3B** preset (`d_model = 2560`, `n_layers = 34`, `decay_lora_rank = 64`), Phase 2b reduces total dispatches from **344 launches/tok** (Phase 1) to **274 launches/tok** (**`-20.3%`**) while expanding `o_proj`/`v_proj` parallelism to **`80` cubes**.

---

## Real-CUDA Phase 2 -> Phase 2b Findings & Fixes

Real RTX 5060 Ti Step 12,000 runs on initial Phase 2 (`5de8f75`, `134` launches/tok) revealed two real-CUDA regressions that did not manifest in sequential CPU simulation:

1. **CUDA Shared-Memory WAR Race Condition (`14/16`, `max_logits_diff = 1.247873e0`)**:
   - All 11 CubeCL 1D LayerNorm kernels read `let mean = shared[0usize] * inv_n;` after the sum reduction and immediately entered the `local_sq` loop + `shared[tid] = local_sq;` with **no separating `sync_cube()`**.
   - When `x[0..1280]` was L1-hot from an in-CTA producer (`embed_ln_*` and fused `spike_bitlinear_gated_residual_and_ln_*`), Warp 0 finished `local_sq` and overwrote `shared[0usize]` before delayed warps read `shared[0usize]`.
   - **Phase 2b Fix**: Added `sync_cube();` immediately after `let mean = shared[0usize] * inv_n;` in all 11 LayerNorm kernels (`crates/snn-kernels/src/gpu_fast.rs`).
2. **Single-Cube SM Occupancy Collapse (`spike_bitlinear_us = 18,482 us` = `48.9%`, `64.12 tok/s` vs Phase 1 `72–77 tok/s`)**:
   - Fusing `o_proj`/`v_proj` GEMVs with subsequent 1D LayerNorm/shift/LoRA forced `CubeCount::Static(1, 1, 1)` (1 SM out of 36 SMs on RTX 5060 Ti) and serialized the entire `1280 x 64 x 1280` FP32 LoRA matmul inside the 1-cube `v_proj` kernel.
   - **Phase 2b Fix**:
     - Upgraded `spike_bitlinear_event_driven_kernel` and `spike_bitlinear_gated_residual_kernel` to warp-sized **`SPIKE_GEMV_CUBE_DIM = 32`** (1 output channel per thread, 1 `i32` accumulator, branchless 2-bit decode -> **`d_out / 32 = 40` parallel cubes on 500M**, saturating all 36 SMs at full GDDR7 bandwidth).
     - Kept `o_proj` and `v_proj` exclusively on multi-cube `spike_bitlinear_gated_residual_kernel`, followed by dedicated 1-launch prep kernels (`ln_and_chan_mix_shift_kr_kernel`, `ln_time_mix_shift_rkv_and_lora_kernel`, and `layer_norm_1d_kernel`).

---

## Per-Layer & Total Kernel Launch Comparison

### TerSpike v2 500M (`n_layers = 22`, `d_model = 1280`, `d_ffn = 5120`, Dynamic Anchored Decay `rank = 64`, ISN `D = 2`)

| Pipeline Stage | Original (Pre-Exp02) | Phase 1 | Phase 2 (`5de8f75`, 1-cube GEMV) | **Phase 2b (High-Occupancy)** | Active Cubes (500M) & Mechanism |
|---|---:|---:|---:|---:|---|
| **Pre-Loop** (`embed` + reset layer spike counters + L0 `ln1`/shift/LoRA) | 1 | 1 | 1 | **1** | `embed_ln_time_mix_shift_rkv_and_lora_kernel` (saves L0 `ln1` + LoRA) |
| TimeMix `ln1` + token-shift + Dynamic Decay LoRA (`w1` + `w2`) | 3 | 2 | 0 | **1** (L1..L21) | `ln_time_mix_shift_rkv_and_lora_kernel` (`xw` & `h_lora` stay in shared mem; 0 on L0) |
| TimeMix `r_proj`, `k_proj`, `v_proj` | 3 | 1 | 1 | **1** | `int8_bitlinear_rkv_fused_kernel` (`5 x 3 = 15` cubes) |
| TimeMix RWKV + LIF + spike compaction + layer counter | 1 | 1 | 1 | **1** | `rwkv_lif_step_fused_packed_kernel` (`delta_w_offset = 3*d`) |
| TimeMix `o_proj` + sigmoid gate + residual add | 2 | 1 | 1 (1 cube) | **1** | Multi-cube `spike_bitlinear_gated_residual_kernel` (**`40` cubes**, `d_out / 32`) |
| ChannelMix `ln2` + token-shift | 1 | 1 | 0 | **1** | `ln_and_chan_mix_shift_kr_kernel` -> packed `x_kr [2*d]` |
| ChannelMix `k_proj` + `r_proj` | 2 | 2 | 1 | **1** | `int8_bitlinear_kr_fused_kernel` (**`20 + 5 = 25` cubes**, zero idle cubes) |
| ChannelMix LIF/SiLU/ReLU² + spike compaction + layer counter | 1 | 1 | 1 | **1** | `channel_mix_lif_step_fused_act_kernel` |
| ChannelMix `v_proj` + sigmoid gate + residual add | 2 | 1 | 1 (1 cube) | **1** | Multi-cube `spike_bitlinear_gated_residual_kernel` (**`40` cubes**, `d_out / 32`) |
| **Steady-State Per-Layer Total (Dynamic Decay)** | **15** | **10** | **6** | **8** | **-20.0% vs Phase 1 / -46.7% vs Original, ZERO SM collapse** |
| **Post-Loop** (`ln_out`, `lm_head` + inline `spike_meta`) | 3 | 3 | 1 | **2** | `layer_norm_1d_kernel` + `lm_head_{int8,fp32}_gemv` (**`197` cubes**) |
| **500M Total Launches / Token** | **334** | **224** | **134** | **178** | **-46 launches/tok (-20.5%) vs Phase 1; -156 (-46.7%) vs Original** |
| **Amortized Launches / Layer (incl. embed + lm_head)** | **15.18** | **10.18** | **6.09** | **8.09** | Exact `1 + 22 * 8 + 1 = 178` |

### Scaling Across Presets & Runtime Modes

| Configuration | Phase 1 Launches/tok | Phase 2b Launches/tok | Amortized / Layer | Delta vs Phase 1 |
|---|---:|---:|---:|---:|
| **500M** (`L=22, d=1280`, Dynamic Decay, FP32 or INT8 `lm_head`) | 224 | **178** | **8.09** | **-20.5%** |
| **500M** (`L=22, d=1280`, Static Decay, FP32 or INT8 `lm_head`) | 202 | **178** | **8.09** | **-11.9%** |
| **500M** (`L=22, d=1280`, Dynamic Decay + `CmixKPruneConfig` enabled) | 246 | **200** | **9.09** | **-18.7%** |
| **3B** (`L=34, d=2560`, Dynamic Decay `rank=64`, FP32 or INT8 `lm_head`) | 344 | **274** | **8.06** | **-20.3%** |

---

## Active Phase 2b CubeCL 0.11.4 Kernels (`crates/snn-kernels/src/gpu_fast.rs`)

All kernels follow CubeCL 0.11.4 CUDA-MLIR-safe manually unrolled tree reductions (`tid < 128 .. tid < 1`), enforce strict `sync_cube()` separation between every shared-memory read and reuse (including `mean` -> `local_sq`), keep all barriers outside divergent `terminate!()` paths, stay within `<= 8` storage buffer bindings, and remain strictly under `16 KiB` Vulkan/WGPU workgroup shared memory:

1. **`embed_ln_time_mix_shift_rkv_and_lora_kernel`** (`6` bindings, `<= 14 KiB` shared mem, WAR-safe):
   - Fuses token embedding fetch, per-layer spike counter reset (`active_idx_and_counts[1..1+n_layers] = 0`), Layer 0 FP32 `ln1`, TimeMix token-shift (`xr, xk, xv -> x_rkv_and_dw[0..3*d]`), in-place `time_prev_x` update, and Dynamic Decay LoRA (`delta_w -> x_rkv_and_dw[3*d..4*d]`).
2. **`ln_time_mix_shift_rkv_and_lora_kernel`** (`4` bindings, `<= 14 KiB` shared mem, WAR-safe):
   - Dedicated 1-launch fused `ln1` + TimeMix shift + Dynamic Decay LoRA executed cleanly after multi-cube `v_proj` finishes (`xw` and `h_lora` stay purely in shared memory).
3. **`int8_bitlinear_rkv_fused_kernel`** (`3` bindings, `<= 13 KiB` shared mem, `15` cubes on 500M):
   - Fuses TimeMix `r_proj`, `k_proj`, `v_proj` reading packed `x_rkv_and_dw[0..3*d]`.
4. **`rwkv_lif_step_fused_packed_kernel`** (`7` bindings, `1 KiB` shared mem):
   - Reads `delta_w` directly at `delta_w_offset = 3 * d` from `x_rkv_and_dw`.
5. **`spike_bitlinear_gated_residual_kernel` & `spike_bitlinear_event_driven_kernel`** (`5` / `4` bindings, `8 KiB` shared mem, **`d_out / 32 = 40` cubes on 500M**):
   - Warp-sized `CubeDim = 32`, 1 output channel/thread, branchless 2-bit ternary decode (`00 -> 0`, `01 -> +val`, `10 -> -val`), 1 `i32` accumulator/thread, saturating all SMs across both TimeMix `o_proj` and ChannelMix `v_proj`.
6. **`ln_and_chan_mix_shift_kr_kernel`** (`4` bindings, `1 KiB` shared mem, WAR-safe):
   - Dedicated 1-launch FP32 `ln2` + ChannelMix shift writing packed `x_kr [2*d_model]` after multi-cube `o_proj`.
7. **`int8_bitlinear_kr_fused_kernel`** (`4` bindings, `<= 13 KiB` shared mem, **`25` cubes on 500M**):
   - Fuses ChannelMix `k_proj [d_model -> d_ffn]` and `r_proj [d_model -> d_model]` into a zero-idle-cube 1D grid (`cubes_k + cubes_r`), supporting arbitrary `d_ffn_per_layer` and `CmixKPruneConfig`.
8. **Inline Multi-Layer Spike Meta Copy in `lm_head_{int8,fp32}_gemv{_global}_kernel`**:
   - Thread 0 of `lm_head` copies all `n_layers` per-layer spike counters directly into `logits_and_meta[vocab_size..vocab_size + n_layers]`, eliminating `launch_append_layer_spike_meta`.
9. *(Retained for API compatibility, unused by `FastGpuSpikingRwkv`)*: `spike_bitlinear_gated_residual_and_ln_{cmix_shift,tmix_shift_lora,out}_kernel` remain exported with the same LayerNorm WAR `sync_cube()` fix applied.

---

## Verification & Parity Results (Phase 2b)

All four required verification gates passed cleanly with **0 failures** and **0 warnings**:

| Check | Command | Result |
|---|---|---|
| Crate CPU Unit Tests (`snn-kernels` + `snn-model`) | `CARGO_BUILD_JOBS=4 cargo test -p snn-kernels -p snn-model --features cpu --locked -- --test-threads=1` | **PASS — 94 passed, 0 failed, 0 ignored** (`snn-kernels`: 38, `snn-model`: 56) |
| Crate Clippy (all targets) | `CARGO_BUILD_JOBS=4 cargo clippy -p snn-kernels -p snn-model --features cpu --all-targets --locked -- -D warnings` | **PASS — 0 warnings** |
| Vulkan Feature Compile Check | `CARGO_BUILD_JOBS=4 cargo check -p snn-kernels -p snn-model --no-default-features --features vulkan --locked` | **PASS — 0 warnings** |
| CUDA Feature Compile Check | `CARGO_BUILD_JOBS=4 cargo check -p snn-kernels -p snn-model --no-default-features --features cuda --locked` | **PASS — 0 warnings** |

### Numerical Parity & New Unit Tests Covered
- `snn_model::gpu_fast_engine::tests::phase2b_multi_stride_parity_d_gt_256_fp32_and_int8_lm_head`: Exercises multi-stride dimensions **`d_model = 512 (> CUBE_DIM = 256)`, `d_ffn = 1024`, `r = 64`, `n_layers = 2`** across `PackedSpikingRwkv` vs `FastGpuSpikingRwkv` over 16 steps for both FP32 `lm_head` (`max_abs_diff < 1e-4`, `16/16` Top-1 match, exact fire-rate parity) and INT8 `lm_head` (exact fire-rate parity, bounded diff, `>= 14/16` Top-1 match), plus exact `1 + 2 * 8 + 1 = 18` launches/tok.
- `snn_model::gpu_fast_engine::tests::phase2_kernel_launch_reduction_500m_3b_and_all_modes`: Verifies exact **`178` launches/tok (`8.09/layer`)** on 500M (dynamic & static decay, FP32 & INT8 `lm_head`), **`200` launches/tok** with `CmixKPruneConfig`, **`274` launches/tok (`8.06/layer`)** on 3B, and end-to-end `GpuStepProfile.kernel_launches` + `format_table()` + serde roundtrip.
- `snn_model::gpu_fast_engine::tests::phase2_parity_no_spike_ternary_variable_dffn_and_cmix_k_prune`: Verifies 16-step `max_logits_diff < 1e-4` and 16/16 (100%) Top-1 match across `--no-spike-ternary`, variable `d_ffn_per_layer`, ISN `D=2`, and all `CmixKPruneConfig` modes (`Int8Zero`, `Teal`, `Wina`).
- `snn_kernels::gpu_fast::tests::phase2_int8_bitlinear_kr_fused_parity_across_variable_dffn_and_pruned_xk`: Exact `0.0` diff across `(17,29)`..`(1280,5120)`.
- `snn_kernels::gpu_fast::tests::phase2_shared_memory_fusion_guards_cover_125m_500m_1p5b_and_3b_safely`: Verifies `<= 16 KiB` shared-memory invariants for 125M, 500M, 1.5B, 3B, and clean 7B fallback.
