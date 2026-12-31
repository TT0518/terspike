# TerSpike v2 — Lane B-1: P0 105.9M 3-Way Zero-Training Ablation Report (NVIDIA L4 24GB)

> **English Abstract (Prior-Art & Benchmark Summary)**: Controlled 3-way from-scratch ablation at the `115m` preset (`105.88M` parameters, tied embeddings, `vocab=16,384`, `seed=42`, `2,000` steps × `32,768` tok/step = `65.54M` tokens on `v3_pretrain_5b_u16.bin`, `--no-cli-assist`) isolating BitNet b1.58 ternary quantization from Token-as-Time LIF spiking (`1_dense_rwkv` vs `2_no_spike_ternary` vs `3_terspike`) on a single NVIDIA L4 24GB GPU at commit `7c64369`. **Hardware Efficiency (PASS)**: Standard TerSpike achieves the fastest decode throughput (`151.20 tok/s`, `+20.5%` vs Dense, `+11.3%` vs Non-Spiking Ternary), lowest inference energy (`0.2353 J/tok`, `-22.1%` vs Dense, `-9.4%` vs Non-Spiking Ternary), half the inference Peak VRAM (`302 MiB` vs `652 MiB`, `-53.7%`), `5.01%` effective synaptic density, and `1.44×` faster training than Non-Spiking Ternary (`7,832` vs `5,429 tok/s`). **Short-Horizon PPL Decomposition**: At `65.54M` tokens (`~0.6 tok/param`, uniform `lr=6e-4`), the `+5%` short-horizon PPL gate is not yet met (`15.48 -> 24.03 -> 29.57`); roughly **~70%** of the early-horizon PPL gap stems from BitNet ternary STE warm-up (`+55.2%`) and **~30%** from LIF spike discretization (`+23.0%` over non-spiking ternary), empirically confirming ROADMAP v1.1 Principle 4 (long-horizon pretraining + optional development-time teacher distillation to close the convergence gap while preserving TerSpike's hardware efficiency and pure-blood nighttime Sleep at deployment).

---

## 1. Execution Metadata

| Field | Value |
| :--- | :--- |
| **Baseline Commit SHA** | `7c64369` (`7c64369f7aeea382e441e83affa614b9bd7ae830`) |
| **Execution Window (UTC)** | `2026-12-30T09:06:36Z` → `2026-12-30T16:59:21Z` (`472.75 min` / `7h 52m 45s`, exit code `0`) |
| **Hardware** | `1× NVIDIA L4` (`22.49 GiB` VRAM, Driver `580.82.07`, `sm_89`) |
| **Notebook / Script** | [`colab/terspike_p0_ablation_105m.ipynb`](../../colab/terspike_p0_ablation_105m.ipynb) → [`scripts/run_p0_ablation_105m.sh`](../../scripts/run_p0_ablation_105m.sh) |
| **Model Preset** | `115m` (`d_model=768, n_layers=12, ffn_mult=4, vocab=16,384`, `105,878,016` params, tied embeddings) |
| **Training Budget** | `2,000` steps × `32,768` tok/step (`bs=8, ga=4, seq=1024`) = **`65,536,000` tokens** (`seed=42`) |
| **Optimizer / Precision** | `--bf16 --grad-checkpoint --train-fast`, WSD (`lr=6e-4`, `wsd_decay_ratio=0.2`), identical across all 3 arms |
| **Evaluation Protocol** | Pure-model (`--no-cli-assist`), fixed `2,047`-token window on `v3_val_u16.bin`, `128`-token greedy decode (`--gpu-fast`, Phase 1 `7c64369`), 8-session `model_only` task hook (`eval/bench_64_sessions.py`) |
| **Overall GPU Telemetry** | `28,358` samples (`nvidia-smi` 150ms polling) \| Avg `71.46 W` \| Peak `75.06 W` \| Peak VRAM `8,794.0 MiB` \| Avg Util `98.2%` |

---

## 2. Main 3-Way Controlled Ablation Results

| Arm | Condition | CLI Flags | Fixed Val PPL (`2047 tok`) | Rel Δ PPL vs Dense | Rel Δ PPL vs Ternary | Train Step-2000 Val PPL | Fire (%) | `w_zero` (%) | `eff_ops` (%) | Decode `tok/s` | `p50 / p95` (ms) | Avg GPU W | Energy (`J/tok`) | Rel Δ `J/tok` | Infer Peak VRAM | Train Peak VRAM | Train Speed (`tok/s`) |
| :--- | :--- | :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | :---: | ---: | ---: | ---: | ---: | ---: | ---: |
| **`1_dense_rwkv`** | Standard FP/Dense RWKV | `--preset 115m --dense-rwkv` | **`15.4800`** | `0.0%` | — | `30.68` (`3.4235`) | `100.00%` | `0.00%` | `100.00%` | `125.47` | `7.96 / 8.14` | `37.92 W` | `0.3022` | `0.0%` | `652 MiB` | `8,196 MiB` | `8,744.7` |
| **`2_no_spike_ternary`** | Non-Spiking Ternary RWKV | `--preset 115m --no-spike-ternary` | **`24.0324`** | `+55.2%` | `0.0%` | `40.55` (`3.7026`) | `100.00%` | `31.04%` | `68.96%` | `135.81` (`+8.2%`) | `7.35 / 7.50` | `35.29 W` | `0.2598` | `-14.0%` | **`302 MiB`** (`-53.7%`) | `8,792 MiB` | `5,429.0` |
| **`3_terspike`** | **Standard TerSpike (Ternary + LIF)** | `--preset 115m` | **`29.5692`** | `+91.0%` | `+23.0%` | `48.41` (`3.8797`) | **`7.28%`** | **`31.22%`** | **`5.01%`** | **`151.20`** (**`+20.5%`**) | **`6.64 / 6.80`** | `35.57 W` | **`0.2353`** | **`-22.1%`** | **`302 MiB`** (`-53.7%`) | `8,794 MiB` | **`7,832.0`** |

- **Task Success (`eval/bench_64_sessions.py --conditions model_only --session-counts 8 --no-cli-assist`)**: `0.0% (0/8)` across all three base pretrained arms (`contam=0`), expected prior to structured-JSON SFT/RFT alignment.
- **`3_terspike` Per-Layer Fire Rates (`eval-ppl`, 12 layers)**: `mean = 7.28%`, `min = 3.94%`, `max = 12.81%` (`infer_bench`: `mean = 7.66%`, `min = 4.58%`, `max = 12.64%`).
- **`3_terspike` Effective VRAM I/O (`--profile-gpu`, FP32 `lm_head`)**: `70.95 MB/tok` (`Read: 70.59 MB/tok`, `cmix_k_proj_us = 886.20 us` = `9.6%` of profiled step).

---

## 3. P0 Gate Evaluation & Scientific Takeaways

| P0 Gate Criterion | Target | Observed (`65.5M tok`, `lr=6e-4`) | Verdict |
| :--- | :--- | :--- | :---: |
| **Inference Speed Advantage** (`3_terspike` vs Dense & Ternary) | Faster on real GPU | **`151.20 tok/s`** (`+20.5%` vs Dense, `+11.3%` vs Ternary) | **PASS** |
| **Inference Energy Advantage** (`J/tok`) | Lower `J/tok` on real GPU | **`0.2353 J/tok`** (`-22.1%` vs Dense, `-9.4%` vs Ternary) | **PASS** |
| **Inference Peak VRAM Footprint** | Compact edge footprint | **`302 MiB`** (`-53.7%` vs Dense `652 MiB`, `O(1)` state `288 KiB`) | **PASS** |
| **Short-Horizon PPL Parity** (`3_terspike` vs `1_dense_rwkv`) | `<= +5.0%` | `+91.0%` (`15.48 -> 29.57`: `+55.2%` ternary + `+23.0%` LIF) | **FAIL (short horizon)** |
| **Pure-Model Task Delta** (`3_terspike` vs `2_no_spike_ternary`) | `>= -2.0 pt` | `0.0 pt` (`0.0%` vs `0.0%`, pre-SFT floor) | **INCONCLUSIVE (pre-SFT)** |

### Key Conclusions for ROADMAP v1.1
1. **Real Hardware Efficiency of Both Ternary Weights and LIF Spiking Is Proven**: On identical L4 hardware and identical prompts, BitNet ternary weights alone deliver `+8.2%` throughput / `-14.0% J/tok` / `-53.7%` VRAM, and adding LIF spiking on top delivers an **additional `+11.3%` throughput / `-9.4% J/tok`** (total **`+20.5%` faster, `-22.1%` energy/token, `5.01%` `eff_ops`**) even *before* SpikeCore Phase 2b's 40-cube occupancy upgrade. Training throughput is also **`1.44×` faster** for `3_terspike` (`7,832 tok/s`) than `2_no_spike_ternary` (`5,429 tok/s`).
2. **Exact Separation of Convergence Cost (~70% Ternary STE vs ~30% LIF)**: Under a short `65.5M`-token budget (`~0.6 tok/param`) with a conservative dense learning rate (`6e-4`), the majority of the early PPL gap comes from BitNet STE weight discretization (`15.48 -> 24.03`) rather than LIF spiking (`24.03 -> 29.57`). BitNet b1.58 is known to require both higher peak LR (`1.5e-3–2e-3`) and multi-billion-token horizons / larger parameter counts (`500M–3B`) to close the gap with FP dense baselines (consistent with TerSpike's `105.9M` `1.64B`-token run reaching `PPL 12.35` and `500M` reaching `PPL 19.29` at `1.21B` tokens).
3. **Empirical Validation of ROADMAP v1.1 Principle 4**: Development-time pretraining (`500M × 5B+ tok` currently underway) and optional external-teacher knowledge distillation (Logit KL / Hidden MSE) should be used to close the quality gap during model creation, while deployment locks in TerSpike's `-22% J/tok` / `-54% VRAM` hardware win and zero-external-teacher Pure-Blood Sleep.

---

## 4. Related Reports
- [Lane A-2 / Experiment 03: ChannelMix.k_proj Mask CPU Screening](./exp03_cmix_k_mask_cpu_screening.md)
- [Lane A-1: 64-Session Multi-Session Baseline (105.9M CPU)](./lane_a1_64sessions_105m_cpu.md)
- [Lane C-1: RTX 5060 Ti Step 12,000 Profile & Energy](./lane_c1_step12k_rtx5060ti.md)
- [Experiment 02 Phase 2/2b: SpikeCore Kernel Fusion & WAR Fix](./exp02_kernel_fusion_phase2.md)
- [Revised Roadmap v1.1](../ROADMAP_v1_1.md)
