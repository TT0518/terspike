# TerSpike / SpikeCore (`snn-llm`)

[![License: MIT OR Apache-2.0](https://img.shields.io/badge/License-MIT%20OR%20Apache--2.0-blue.svg)](#license)
[![DOI](https://zenodo.org/badge/DOI/10.5281/zenodo.25775410.svg)](https://doi.org/10.5281/zenodo.25775410)
[![Status: Research Preview](https://img.shields.io/badge/Status-v0.1.0--alpha%20(Research%20Preview)-orange.svg)](#status-v010-alpha--research-preview)
[![Rust](https://img.shields.io/badge/Built%20with-Rust%20%7C%20Burn%200.22%20%7C%20CubeCL%200.11-black.svg)](#workspace-structure)

> **Language**: English | [日本語 (Japanese)](./README_ja.md)

**TerSpike** is a **purely KV-cache-free, multiplication-free Spiking Language Model** combining **Spiking-RWKV** ($O(1)$ recurrent state + sparse discrete spikes) and **BitNet b1.58** ($\{-1, 0, +1\}$ ternary weights), trained from scratch via Surrogate Gradients and Straight-Through Estimator (STE) in a single **Rust + Burn 0.22 + CubeCL 0.11** codebase.

**SpikeCore** is its native software-neuromorphic execution engine designed to unlock event-driven, multiplication-free efficiency directly on **commodity GPUs and CPUs** (CUDA, Vulkan, Metal, and Pure Rust CPU) without requiring proprietary neuromorphic ASICs.

---

## Status (`v0.1.0-alpha` — Research Preview)

This repository is an **early Research Preview** released openly under `MIT OR Apache-2.0` to share the architecture, custom GPU/CPU kernels, external memory harness, and autonomous sleep-consolidation framework with the community.

- **Verified**: End-to-end zero-distillation training at `105.9M` scale (Val PPL `12.35`, combined effective synaptic density $\rho_{\text{eff}} \approx 4.0\%$), bit-exact numerical verification across dense / packed / `--cpu-fast` / `--gpu-fast` engines, Semantic Salience Auto-Pinning (`snn-harness`), and NREM/REM sleep topology growth/pruning tests.
- **In Progress**: `500M` scale pretraining on a 5B-token bilingual (JA/EN/Code/Math) corpus, `3B` scaling runs, and full real-hardware `tok/s` & wattage benchmarks (results will be updated continuously).

---

## Key Innovations

### 1. Spiking-RWKV $\times$ BitNet b1.58 (From-Scratch, KV-Free, $O(1)$ State)
- **Token-as-Time LIF / ISN Neurons**: Treats each token position as a single time step ($T=1$/token) with soft-reset LIF ($D=1$ binary spikes $\{0, 1\}$ or $D=2$ integer spikes $\{0, 1, 2\}$) and FastSigmoid surrogate gradients.
- **Dynamic Anchored Multi-Scale Decay**: Per-channel learnable log-scale decay ($\text{decay}_c = \exp(-\exp(w_c))$) with long-memory anchor channels and LoRA-based dynamic modulation—maintaining $O(1)$ state memory regardless of context length.
- **Combined Sparsity ($\approx 25\times$ Effective Op Reduction)**: Temporal spike sparsity ($r_{\text{spike}} \approx 6\text{–}8\%$) multiplied by structural ternary weight sparsity ($r_{w=0} \approx 33\text{–}34\%$) reduces active synaptic operations to $\rho_{\text{eff}} = r_{\text{spike}} \cdot (1 - r_{w=0}) \approx 4.0\%$ with **zero floating-point multiplications** in spike-input layers.
- **Mixed-Precision Numerical Invariants (`--bf16`)**: Large `[B, T, C]` activation tensors travel through VRAM in `BF16` (halving bandwidth), while membrane potentials $V_t$, surrogate backward scans, and recurrent states accumulate strictly in **FP32 GPU registers** using mixed `(u: BF16, decay: F32)` inputs to prevent long-horizon half-life collapse.

### 2. SpikeCore: Event-Driven Execution on Commodity Hardware
LLM decoding is memory-bandwidth bound, not compute bound. Instead of fighting dense Tensor Cores, SpikeCore exploits sparsity and 2-bit packing directly on commodity GPUs and CPUs:
- **Inference (`--gpu-fast` / `--cpu-fast`)**:
  - Repacks ternary weights into **Column-major 2-bit format** (16 weights/`u32`) for spike-input layers and **Row-major 2-bit** for dense-input (`Int8BitLinear`) layers.
  - **Event-Driven Spike Compaction**: Extracts only active spike indices ($\sim 8\%$) and fetches only their corresponding 2-bit columns, skipping $\sim 92\%$ of VRAM weight reads with pure integer add/sub (no multiplications).
  - **Fused Step & INT8 `lm_head`**: Fuses RWKV state updates + LIF firing in FP32 with optional row-wise symmetric INT8 `lm_head` GEMV (`--lm-head-int8`).
- **Training (`--train-fast` / `--optim-8bit` / `--ddp-overlap`)**:
  - 1-pass fused ternary quantization + `StepWeightCache` (quantizes strictly once per optimizer step even with gradient accumulation and gradient checkpointing).
  - Chunked fused `Linear + CrossEntropy` (avoids materializing full `[B, T, V]` logits) with `<|obs|>` loss masking.
  - 128-element **Blockwise 8-bit AdamW** preserving **FP32 master latent weights** to prevent BitNet STE weight stagnation.

### 3. Externalizing Structural Weaknesses (`crates/snn-harness`)
Rather than bloating the model with attention layers, TerSpike stays strictly $O(1)$ and offloads exact retrieval, arithmetic, and syntax verification to a zero-dependency Rust harness:
- **Semantic Salience Auto-Pinning**: Clean-room, zero-heap-allocation information-theoretic detector computed directly from Prefill logits (excess surprisal, bimodal/oligomodal decision forks, violated-expectation ratio). Automatically pins high-salience spans (e.g., UUIDs, single-token policy flips like `ALLOW -> DENY`) into volatile memory before exponential decay erases them.
- **Tag-Based Tool Protocol (No JSON Overhead)**: Uses 4 special tokens (`<|call|>`, `</|call|>`, `<|obs|>`, `</|obs|>`) for `rust_check`, `calc`, `mem_get`, and `mem_put`, injecting observations directly into the live `RwkvState`.
- **3-Tier Anti-Poisoning Memory**:
  - **L1 (SQLite `:memory:`)**: Volatile scratchpad freely writable by the model and auto-salience; survives `/reset` of the recurrent state.
  - **L2 (SQLite + FTS5)**: Persistent RAG protected by verification gates (entries promote from L1 only after `rust_check`/`calc` passes or manual approval via the built-in web cockpit).
  - **L3 (DuckDB-native NDJSON + SQL / optional `--features duckdb`)**: Analytics and trace store for Rejection Sampling Fine-Tuning (RFT) and GRPO.

### 4. Biphasic Sleep Consolidation (NREM / REM Autonomous Growth)
Inspired by biological sleep, TerSpike separates **awake inference** (frozen 2-bit `.snnp`, never corrupts) from **shadow offline sleep** (FP32 latent weights):
- **REM Sleep (Growth & Dreaming)**: Expands FFN width or layer depth with **exact identity-mapping initialization** (`max_abs_diff < 1e-5`) and explores verified solutions via shadow rollouts.
- **NREM Sleep (Consolidation & Physical Pruning)**: Replays verified L2/L3 traces mixed with base corpora, scores neurons via $I_i = r_i \cdot \|W_{q,\text{out},i}\|_1$, and physically slices dead channels in 32-channel blocks (preserving BitPlane alignment) with automatic Width / Depth / Stop transitions.
- **Nightmare Rollback (`ABORT_NIGHTMARE`)**: Automatically discards shadow branches on NaN, Val Loss spikes, firing collapse, or `eval_80` regressions before atomic promotion.

---

## Model Presets & Memory Footprint

Measured via `snn-cli --dry-run-vram` (`vocab_size=16384`, `bitlinear_all`, `dynamic_decay`, `anchored_decay`, `tie_embeddings`, `BF16` + Gradient Checkpointing):

| Preset | Arch (`d_model × L`) | Total Params | `.snnp` Size (`FP32` / `BF16` embed) | $O(1)$ State (`bs=1`) | Est. Training VRAM (`BF16 + GC`) |
| :--- | :---: | ---: | ---: | ---: | :--- |
| **`115m`** | `768 × 12` | 105.88M | **74.83 / 50.83 MiB** | **288.00 KiB** | 3.74 GiB (`bs=8, seq=512, GC`; 6.26 GiB no GC) |
| **`500m`** | `1280 × 22` | 493.47M | **206.66 / 166.66 MiB** | **880.00 KiB** | 11.07 GiB (`bs=4, seq=1024, GC`) |
| **`3b`** | `2560 × 34` | 2.962B | **939.30 / 859.30 MiB** (< 1 GB) | **2.66 MiB** | 53.63 GiB (`bs=1, seq=1024, GC`) |

### Early Experimental Baseline (`115m` From-Scratch, No Distillation)
- **Step 40,000 (328M tokens)**: Val PPL `12.35`, `fire ~6.0%`, `w_zero ~33.4%`, **`eff_ops ~4.0%`**.
- **BF16 Fused Kernel A/B Verification (RTX 5060 Ti 16GB)**: `+31%` throughput (`6,500 -> 8,635 tok/s`), `w_zero` drift `0.00%`, packed parity `max_logits_diff = 1.19e-7`.

---

## Workspace Structure

```text
crates/
├── snn-core/     # LIF / ISN neurons, FastSigmoid STE, firing & SOPs metrics
├── snn-kernels/  # CubeCL 0.11 fused LIF/TimeDecay (BF16 I/O + FP32 reg), SpikeCore GPU/train kernels
├── snn-model/    # BitLinear, Int8BitLinear, PackedBitLinear, SpikingRwkv, FastGpu/Cpu engines, Presets
├── snn-harness/  # Semantic Salience Auto-Pinning, tag protocol, L1/L2 SQLite + L3 DuckDB, Web cockpit
└── snn-cli/      # Training, SFT/RFT/GRPO/KD, Sleep-Cycle controller, Packed inference & Chat CLI
```

---

## Quick Start

### Build & Test (Pure Rust CPU — No GPU/LLVM Required)
```bash
cargo test --workspace --features cpu
```

### Build with GPU Backends
```bash
# CUDA (Linux / WSL2)
cargo build --release --no-default-features --features cuda

# Vulkan (Windows / Linux)
cargo build --release --no-default-features --features vulkan

# Metal (macOS / Apple Silicon)
cargo build --release --no-default-features --features metal
```

### Inspect Memory Footprint (Zero-Allocation Dry Run)
```bash
cargo run --release --features cpu --bin snn-cli -- \
  --preset 500m --bf16 --grad-checkpoint --bitlinear-all --dry-run-vram
```

### Run Chat with Packed Model & Auto-Salience
```bash
# GPU event-driven 2-bit inference (--gpu-fast)
./target/release/snn-cli --chat \
  --load-packed model.snnp --gpu-fast --lm-head-int8 \
  --tokenizer v2_bpe16k.json --auto-salience --show-salience

# Pure-Rust SIMD CPU inference (--cpu-fast, no GPU required)
./target/release/snn-cli --chat \
  --load-packed model.snnp --cpu-fast --lm-head-int8 \
  --tokenizer v2_bpe16k.json --auto-salience --show-salience
```

---

## Documentation

- [Architecture & Roadmap v2](./docs/design_snn_bitnet_v2.md) (EN Abstract + JA)
- [Initial Architecture Specification v1](./docs/design_snn_bitnet.md) (EN Abstract + JA)
- [SpikeCore GPU/CPU Execution Engine — Basic Design](./docs/GPU_ENGINE_BASIC_DESIGN.md) (EN Abstract + JA)
- [SpikeCore GPU/CPU Execution Engine — Detailed Design](./docs/GPU_ENGINE_DETAILED_DESIGN.md) (EN Abstract + JA)
- [Biphasic Sleep (NREM/REM) Autonomous Growth Design](./docs/BIPHASIC_SLEEP_DESIGN.md) (EN Abstract + JA)
- [TerSpike v2 105.9M Model Card & Benchmarks](./docs/HF_MODEL_CARD_105M.md) (EN/JA)
- [OSS Release & Zenodo DOI Checklist](./docs/RELEASE_CHECKLIST.md) (EN/JA)
- [Colab / Multi-GPU Scaling Guide](./colab/README.md)
- [Golden Eval 80 Benchmark Suite](./eval/README.md)

---

## Citation

If you use TerSpike / SpikeCore or reference its architecture, kernels, or design documents, please cite this repository using [CITATION.cff](./CITATION.cff) (or GitHub's **"Cite this repository"** button):

```bibtex
@software{terspike_spikecore_2026,
  title   = {TerSpike / SpikeCore: KV-Cache-Free, Multiplication-Free Spiking-RWKV x BitNet b1.58 Language Model and Software-Neuromorphic Execution Engine},
  author  = {{TerSpike Contributors}},
  version = {0.1.0-alpha.1},
  year    = {2026},
  doi     = {10.5281/zenodo.25775410},
  url     = {https://github.com/TT0518/terspike}
}
```

---

## License

Dual-licensed under either of:
- **Apache License, Version 2.0** ([LICENSE-APACHE](./LICENSE-APACHE)) — includes explicit patent grant & retaliation clauses.
- **MIT License** ([LICENSE-MIT](./LICENSE-MIT))

at your option.

Unless you explicitly state otherwise, any contribution intentionally submitted for inclusion in this work shall be dual licensed as above, without any additional terms or conditions.
