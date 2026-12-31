# TerSpike v2 — Production 500M & 3B Launch, Eval & Cloud Runbooks (`Colab` & `Vast.ai`)

End-to-end production runbooks for **Zero-From-Scratch Pretraining**, **Spot-Resilient Sync/Resume**, and **Post-Training Export & Salience Evaluation** of **TerSpike v2** (`Spiking-RWKV × BitNet b1.58`, ISN `max_spike_level=2`, RWKV-6 Dynamic LoRA Decay, Anchored Multiscale Decay, Tied Embeddings, BF16 Autocast + Block Gradient Checkpointing, WSD LR schedule) at **`500m`** and **`3b`** scale.

## Files in `colab/`

| File | Purpose |
| :--- | :--- |
| `colab/run_500m.sh` | Production `500m` launcher: auto-detects GPU tier (`l4` / `a100_40g` / `a100_80g`), selects VRAM-safe `(bs, ga)` for `65k–131k` tok/step, supports WSD `PHASE=stable` & `PHASE=decay`, auto `--resume`, portable `SYNC_TARGET=drive\|hf\|none`, and `--dry-run` |
| `colab/run_3b_a100_80g.sh` | Production `3b` launcher for **Colab A100 80GB** & **Vast.ai A100 80GB Spot**: hard `>= 75 GiB` guardrail, live `bs=1/2/4` `--dry-run-vram` pre-flight table, WSD `PHASE=stable\|decay`, HF spot auto-pull & auto `--resume`, portable `SYNC_TARGET=drive\|hf\|none`, and `--dry-run` |
| `colab/eval_scaled_model.sh` | Single-command post-training pipeline (`best.safetensors` → `.snnp` size verification → `--verify-packed` numerical parity → `--diagnose-decay` → 3 deterministic `--auto-salience --show-salience` probes) + `--dry-run` |
| `colab/terspike_browser_smoke.ipynb` | **1-Click Browser Colab Auto-Smoke & Auto-Disconnect**: auto-detects GPU (`A100/H100/G4 -> 3b`, `L4/A100-40G -> 500m`), downloads private HF source & 5B corpus in parallel with CUDA build (with Drive SHA-256 binary cache), runs `--dry-run-vram` + smoke benchmark + 2s VRAM trace + OOM fallback, syncs checkpoints & logs to HF Private, verifies roundtrip `--resume --bf16`, and calls `google.colab.runtime.unassign()` for **zero idle CU burn** |
| `colab/terspike_p0_ablation_105m.ipynb` | **Lane B-1 P0 105.9M 3-Way Ablation (L4 / A100)**: turnkey 8-cell notebook executing [`scripts/run_p0_ablation_105m.sh`](../scripts/run_p0_ablation_105m.sh) (`--dense-rwkv` vs `--no-spike-ternary` vs standard TerSpike, anchored to commit `7c64369`) with VRAM-tier auto-tuning (`32,768 tok/step`), `--dry-run-vram` pre-flight, `nvidia-smi` wattage telemetry, automated P0 Go/No-Go gate evaluation, Private HF / Drive artifact upload, and CU-safe runtime disconnect |
| `colab/terspike_rwkv7_convert.ipynb` | **High-RAM CPU 1-Click RWKV-7 2.9B → `SNNP0003` Stage 1 / Stage 2 Converter**: zero-GPU-CU Colab High-RAM CPU notebook that builds `snn-cli` (`--features cpu`), fetches the latest official `BlinkDL/rwkv7-g1` 2.9B `.pth` & World vocabulary (`rwkv_vocab_v20230424.txt`), converts `.pth` → `.safetensors` via [`scripts/rwkv7_pth_to_safetensors.py`](../scripts/rwkv7_pth_to_safetensors.py), runs streaming PTQ Stage 1 (`ffn-ternary`) and Stage 2 (`full-ternary --fallback-cos-sim 0.96`), benchmarks Japanese/Rust `infer-rwkv7` generation, optionally uploads artifacts to Private HF, and disconnects cleanly |
| `colab/terspike_rwkv7_recovery_qat.ipynb` | **A100 / L4 GPU 1-Click RWKV-7 2.9B Recovery QAT + Logit-KD**: turnkey 8-cell GPU notebook running [`scripts/rwkv7_recovery_qat_kd.py`](../scripts/rwkv7_recovery_qat_kd.py) (`10M–100M` mixed JA/Rust/Math/EN tokens, shared frozen backbone, auto-tiered `online` A100 vs `layer-stream` L4 24GB Teacher, pure-PyTorch 8-bit blockwise AdamW with FP32 master weights, progressive per-row ternary STE `0 -> 1`, direct `SNNP0003` export, Rust `snn-cli infer-rwkv7` verification, Private HF upload, and CU-safe disconnect) |
| `colab/terspike_colab_train.ipynb` | 7-stage Colab notebook integrating GPU auto-detect, Drive binary cache, `--dry-run-vram` sweep, `v3_pretrain_5b_u16.bin` / `v3_val_u16.bin` staging, `run_500m.sh` / `run_3b_a100_80g.sh`, `sync_ckpt.sh`, and `eval_scaled_model.sh` |
| `colab/prepare_corpus_v3.py` | Anti-Wikipedia-Bias streaming corpus builder emitting sharded `SNNT0002` (`u16` LE, 2 B/tok) `.bin` files with `manifest.json` resume and constant-RAM `--merge-shards` |
| `colab/sync_ckpt.sh` | Crash-safe background checkpoint & log synchronizer (`cp -> .tmp -> mv`) mirroring local SSD checkpoints (`config.json`, `latest.safetensors`, `best.safetensors`, `trainer_state.json`, `metrics.jsonl`, logs) to Google Drive |

---

## 1-Click Browser Colab Auto-Smoke & Auto-Disconnect (`colab/terspike_browser_smoke.ipynb`)

Hands-free Colab Browser workflow that benchmarks `3b` or `500m`, syncs checkpoints and logs to Private Hugging Face repos, verifies `--resume --bf16`, and **automatically disconnects the runtime** (`google.colab.runtime.unassign()`) so idle Compute Unit (CU) burn is **zero** (even on fatal crashes via `try/finally` error-log upload + unassign).

1. **Open in Colab Browser UI & select GPU**: Upload/open `colab/terspike_browser_smoke.ipynb` in Google Colab (**Runtime → Change runtime type**):
   - **A100 80GB / H100 80GB / G4 96GB** (`>= 75,000 MiB`) → auto-selects **`3b`** (`<your-org>/terspike-v2-3b-ckpt`)
   - **L4 24GB / A100 40GB** (`>= 20,000 MiB`) → auto-selects **`500m`** (`<your-org>/terspike-v2-500m-ckpt`)
   - *(T4 / CPU `< 20,000 MiB` fails fast and auto-disconnects before wasting time.)*
2. **Add `HF_TOKEN` once in Colab Secrets**: Open the **🔑 Secrets** sidebar in Colab, add `HF_TOKEN` (with write access to `<your-org>/*`), and toggle **Notebook access ON** (`HF_TOKEN` is loaded silently via `google.colab.userdata` and is never printed).
3. **Click `Runtime → Run All`**: Automatically detects GPU tier → downloads `src/terspike_src.tar.gz` + 5B corpus (`v3_pretrain_5b_u16.bin`, `v3_val_u16.bin`, `v2_bpe16k.json`) via `HF_XET_HIGH_PERFORMANCE=1` in parallel with the Rust CUDA release build (or restores cached binary from Google Drive by SHA-256) → runs `--dry-run-vram` → runs smoke benchmark with 2s `nvidia-smi` VRAM trace & automatic OOM fallback → uploads checkpoints & logs to HF Private → downloads checkpoint into a fresh directory to verify **+5 steps `--resume --bf16`** (0 NaNs) → **auto-disconnects the Colab VM**.
4. **Pull the verified smoke logs & VRAM trace locally**:
   ```bash
   # For 3B (A100 80GB / H100 80GB / G4 96GB)
   hf download <your-org>/terspike-v2-3b-ckpt --include "smoke_logs/*" --local-dir logs

   # For 500M (L4 24GB / A100 40GB)
   hf download <your-org>/terspike-v2-500m-ckpt --include "smoke_logs/*" --local-dir logs
   ```

*(Switch `MODE = "train"` in Cell 1 to run continuous HF-synced pretraining with the same 1-click setup.)*

---

## Lane B-1: P0 105.9M 3-Way Zero-Training Ablation (`colab/terspike_p0_ablation_105m.ipynb`)

Turnkey Google Colab **L4 (24 GB)** / **A100 (40/80 GB)** notebook executing [`scripts/run_p0_ablation_105m.sh`](../scripts/run_p0_ablation_105m.sh) without touching local GPUs, anchored to baseline commit **`7c64369`** (see [ROADMAP_v1_1.md](../docs/ROADMAP_v1_1.md) Principle 2 & Gate G1):

- **3 Controlled Arms** (identical dataset, `v2_bpe16k.json`, seed `42`, `32,768 tok/step`, `--no-cli-assist` evaluation):
  1. `1_dense_rwkv` (`--preset 115m --dense-rwkv`) — Standard FP/Dense RWKV
  2. `2_no_spike_ternary` (`--preset 115m --no-spike-ternary`) — Non-Spiking Ternary RWKV
  3. `3_terspike` (`--preset 115m`) — Standard TerSpike (ISN + BitNet b1.58)
- **VRAM-Tier Auto-Tuning** (constant `32,768 tok/step` across tiers): L4 24GB (`bs=8, ga=4`), A100 40GB (`bs=16, ga=2`), A100 80GB (`bs=32, ga=1`); set `QUICK_SMOKE = True` in Cell 2 for a fast `200`-step smoke check before the full `2000`-step run.
- **Automated P0 Go/No-Go Gate Evaluator (Cell 7)**: Parses `p0_ablation_105m_summary.json` and evaluates `PPL <= +5.0%` vs `1_dense_rwkv`, pure-model `task success >= -2.0 pt` vs `2_no_spike_ternary`, and energy advantage (`J/tok` ratio + `eff_ops < 10%`).
- **Safe Artifact Upload & CU Protection (Cell 8)**: Uploads `p0_ablation_105m_summary.md`, `p0_ablation_105m_summary.json`, `p0_gate_verdict.json`, per-arm metrics, and `.snnp` files to Private HF (`<your-org>/terspike-v2-p0-ablation-105m`) or Google Drive, with a built-in `disconnect_colab_runtime()` helper (and optional `AUTO_UNASSIGN_ON_FINISH = True`). Record completed runs using [EXPERIMENT_LOG_TEMPLATE.md](../docs/reports/EXPERIMENT_LOG_TEMPLATE.md).

---

## High-RAM CPU 1-Click RWKV-7 2.9B → `SNNP0003` Conversion (`colab/terspike_rwkv7_convert.ipynb`)

Zero-GPU-CU Google Colab **High-RAM CPU** (`~51 GB RAM`) notebook for converting an official pretrained **RWKV-7 2.9B** (`L=32, D=2560`) checkpoint into TerSpike **`SNNP0003`** and comparing **Stage 1 vs Stage 2** live on CPU:

1. **Runtime**: Select **Runtime → Change runtime type → CPU** with **High-RAM ON** (no GPU needed; `convert-rwkv7` and `infer-rwkv7` use multi-threaded pure Rust CPU execution).
2. **Pipeline**:
   - **Cell 2**: Configuration (`HF_NAMESPACE`, `SPIKE_MODE = "isn2"`, `FALLBACK_COS_SIM = 0.96`, `CALIB_SAMPLES = 8`, `CALIB_SEQ_LEN = 128`, `RUN_STAGE1`, `RUN_STAGE2`) + `disconnect_colab_runtime()` CU-safety helper.
   - **Cell 3**: Installs Rust toolchain, clones `TT0518/terspike`, and builds `snn-cli` (`--no-default-features --features cpu --release`).
   - **Cell 4**: Auto-discovers the latest `2.9b` `.pth` in `BlinkDL/rwkv7-g1`, downloads the official World vocabulary (`rwkv_vocab_v20230424.txt`), and generates a mixed Japanese / Rust / Math calibration JSONL.
   - **Cell 5**: Streams `.pth` → `.safetensors` via [`scripts/rwkv7_pth_to_safetensors.py`](../scripts/rwkv7_pth_to_safetensors.py) and deletes the raw `.pth` to reclaim disk space.
   - **Cell 6**: Runs **Stage 1 (`--quant-scope ffn-ternary`)** and **Stage 2 (`--quant-scope full-ternary --fallback-cos-sim 0.96`)**, prints a side-by-side summary (`.snnp` size, `O(1)` state bytes, layer cosine similarity, INT8 fallback count, decode `tok/s`), and generates Japanese + Rust samples via `infer-rwkv7`.
   - **Cell 7**: Optional Private HF upload (`<your-org>/terspike-v2-rwkv7-2.9b-snnp`) + `disconnect_colab_runtime()`.

---

## A100 / L4 GPU Recovery QAT + Logit-KD (`colab/terspike_rwkv7_recovery_qat.ipynb`)

Turnkey Google Colab **A100 (40/80 GB)** or **L4 (24 GB)** notebook executing [`scripts/rwkv7_recovery_qat_kd.py`](../scripts/rwkv7_recovery_qat_kd.py) to recover full Japanese/Rust fluency after converting a pretrained BF16 **RWKV-7 2.9B** model into TerSpike **`SNNP0003`** (see [rwkv7_2.9b_ptq_diagnostic.md](../docs/reports/rwkv7_2.9b_ptq_diagnostic.md)):

- **Auto VRAM Tiering**:
  - **A100 80GB**: `teacher_mode=online`, `bs=4, ga=8, seq=512` (`16,384 tok/step`)
  - **A100 40GB**: `teacher_mode=online`, `bs=2, ga=16, seq=512` (`16,384 tok/step`)
  - **L4 24GB**: `teacher_mode=layer-stream` (pinned-RAM Teacher FFN streaming + pure-PyTorch 8-bit blockwise AdamW with FP32 master weights, `~15.5 GiB` peak VRAM)
- **Progressive STE & Direct `SNNP0003` Export**: Supports `--init-latent-ckpt` (`USE_LATENT_INIT = True`) or direct Hadamard-128 rotated BF16 init, ramps ternary STE `lam: 0 -> 1`, exports bit-exact `best_student.snnp` / `final_student.snnp`, verifies live Japanese + Rust generation in Rust `snn-cli infer-rwkv7`, and uploads artifacts to `<your-org>/terspike-v2-rwkv7-2.9b-qat-snnp`.

---

## Model Presets & Analytical VRAM Sweep (`snn-cli --dry-run-vram`)

All numbers below are measured directly from `cargo run --features cpu -p snn-cli -- --preset <500m|3b> --bf16 --grad-checkpoint --bitlinear-all --dynamic-decay --anchored-decay --tie-embeddings --batch-size <bs> --seq-len 1024 --dry-run-vram` (`vocab_size=16384`, `max_spike_level=2`, `ffn_mult=4`).

### Parameter & Inference Footprint

| Preset | Dims (`d_model × n_layers`, `lora_rank`) | Total Params | Ternary BitLinear | `.snnp` Size (FP32 / BF16 embed) | Compression vs FP32 | `O(1)` `RwkvState` (`bs=1`) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **`500m`** | `1280 × 22`, `rank=64` | **493.47M** (`493,470,720`) | 468.58M (`94.96%`) | **206.66 MiB** / **166.66 MiB** | `9.11×` / `11.30×` | **880.00 KiB** |
| **`3b`** | `2560 × 34`, `rank=128` | **2.962B** (`2,961,879,040`) | 2.897B (`97.80%`) | **939.30 MiB** / **859.30 MiB** | `12.03×` / `13.15×` | **2.66 MiB** |

### `500m` Training VRAM Comparison (`bs=4`, `bs=8`, `bs=16`, `--bf16 --grad-checkpoint --seq-len 1024`)

| `bs` | Micro-Batch Tokens | Static VRAM (FP32 master/grad/AdamW + BF16 work) | Activation VRAM (GC `O(1)`) | CUDA Overhead | **Total Est. VRAM** | RTX 5060 Ti (16 GB) | L4 (24 GB) | A100 40GB | A100 80GB |
| :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **`4`** | `4,096` | `8.27 GiB` (`8471.0 MiB`) | `1.56 GiB` (`1593.0 MiB`) | `1.24 GiB` | **`11.07 GiB`** | OK (`~4.4 GiB`) | OK (`~11.4 GiB`) | OK (`~27.9 GiB`) | OK (`~67.4 GiB`) |
| **`8`** | `8,192` | `8.27 GiB` (`8471.0 MiB`) | `3.11 GiB` (`3186.0 MiB`) | `1.32 GiB` | **`12.70 GiB`** | OK (`~2.8 GiB`) | **OK (`~9.8 GiB`) ★** | OK (`~26.3 GiB`) | OK (`~65.8 GiB`) |
| **`16`** | `16,384` | `8.27 GiB` (`8471.0 MiB`) | `6.22 GiB` (`6372.0 MiB`) | `1.47 GiB` | **`15.97 GiB`** | OOM (`reduce bs`) | OK (`~6.5 GiB`) | **OK (`~23.0 GiB`) ★** | **OK (`~62.5 GiB`) ★** |

### `3b` Training VRAM Comparison (`bs=1`, `bs=2`, `bs=4`, `--bf16 --grad-checkpoint --seq-len 1024`)

| `bs` | Micro-Batch Tokens | Static VRAM (FP32 master/grad/AdamW + BF16 work) | Activation VRAM (GC `O(1)`) | CUDA Overhead | **Total Est. VRAM** | 16 / 24 / 40 GB GPUs | **A100 80GB / H100 80GB** |
| :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **`1`** | `1,024` | `49.65 GiB` (`50844.0 MiB`) | `0.71 GiB` (`728.5 MiB`) | `3.27 GiB` | **`53.63 GiB`** | 単一GPU不可 | OK (`~24.9 GiB` spare) |
| **`2`** | `2,048` | `49.65 GiB` (`50844.0 MiB`) | `1.42 GiB` (`1457.0 MiB`) | `3.30 GiB` | **`54.38 GiB`** | 単一GPU不可 | OK (`~24.1 GiB` spare) |
| **`4`** | `4,096` | `49.65 GiB` (`50844.0 MiB`) | `2.85 GiB` (`2914.0 MiB`) | `3.37 GiB` | **`55.87 GiB`** | 単一GPU不可 | **OK (`~22.6 GiB` spare) ★** |

> **Why `bs=4` is the default for `3b` on A100 80GB**: Going from `bs=1` (`53.63 GiB`) to `bs=4` (`55.87 GiB`) costs only **`+2.24 GiB`** out of the `~24.9 GiB` spare window while delivering 4× micro-batch Tensor Core occupancy and keeping **`~22.6 GiB`** headroom. If CUDA allocator fragmentation occurs, drop immediately via `BATCH_SIZE=2 GRAD_ACCUM=32` (`54.38 GiB`, `~24.1 GiB` spare) or `BATCH_SIZE=1 GRAD_ACCUM=64` (`53.63 GiB`, `~24.9 GiB` spare).

---

## Auto-Selected Production Hyperparameters (`65,536–131,072 tok/step`)

| Runbook | GPU Tier | `bs` | `ga` | Eff. Batch (`tok/step`) | Peak `lr` | `warmup_steps` | WSD Schedule (`PHASE`) | 5B Token Horizon (`TOTAL_STEPS`) |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :--- | :---: |
| `colab/run_500m.sh` | **L4 24GB** | `8` | `8` | `64 seqs` (**65,536**) | `5e-4` | `1,000` | `stable` (`decay=0.0`) → `decay` (`0.2`) | `76,294` |
| `colab/run_500m.sh` | **A100 40GB** | `16` | `4` | `64 seqs` (**65,536**) | `5e-4` | `1,000` | `stable` (`decay=0.0`) → `decay` (`0.2`) | `76,294` |
| `colab/run_500m.sh` | **A100 80GB** | `16` | `8` | `128 seqs` (**131,072**) | `5e-4` | `1,000` | `stable` (`decay=0.0`) → `decay` (`0.2`) | `38,147` |
| `colab/run_3b_a100_80g.sh` | **A100 80GB** | `4` | `32` | `128 seqs` (**131,072**) | `3e-4` | `1,500` | `stable` (`decay=0.0`) → `decay` (`0.2`) | `38,147` |

*(Note: `snn-cli` reads pre-tokenized `SNNT0002` `u16` binaries via `--data-bin` and splits validation internally via `--val-ratio`; `--val-bin` is not a `snn-cli` CLI flag, so `VAL_BIN=v3_val_u16.bin` is preserved for external evaluation.)*

---

## 1-Command Production Launch Recipes

### A. Google Colab A100 80GB (or L4 / A100 40GB)

```bash
# 0. Pre-flight check (instant, zero GPU allocation)
bash colab/run_500m.sh --dry-run
bash colab/run_3b_a100_80g.sh --dry-run

# 1. Launch 500M (auto-detects L4 / A100 40GB / A100 80GB, Drive sync + auto --resume)
DATA_BIN=/content/work/data/v3_pretrain_5b_u16.bin \
TOKENIZER=/content/work/data/v2_bpe16k.json \
SYNC_TARGET=drive \
PHASE=stable \
  bash colab/run_500m.sh

# 2. Launch 3B on Colab A100 80GB (hard >=75 GiB check, bs=1/2/4 preflight, Drive sync + auto --resume)
DATA_BIN=/content/work/data/v3_pretrain_5b_u16.bin \
TOKENIZER=/content/work/data/v2_bpe16k.json \
SYNC_TARGET=drive \
PHASE=stable \
  bash colab/run_3b_a100_80g.sh
```

### B. Vast.ai A100 80GB Spot (HF Checkpoint Sync & Preemption Auto-Resume)

On Vast.ai spot instances, local `/workspace` is lost upon preemption. Use **`SYNC_TARGET=hf`** with a private **`HF_CKPT_REPO`** so checkpoints (`config.json`, `latest.safetensors`, `best.safetensors`, `trainer_state.json`, `metrics.jsonl`, logs) upload automatically on every save and on `SIGINT`/`SIGTERM`, and **auto-pull + `--resume`** automatically on a freshly booted replacement instance:

```bash
# 1. One-time instance setup (CUDA release build + huggingface_hub)
pip install -q huggingface_hub
cargo build --release -p snn-cli --no-default-features --features cuda

# 2. Launch 3B on Vast.ai A100 80GB Spot (auto-pulls existing checkpoints from HF if local CKPT_DIR is empty!)
export HF_TOKEN="<YOUR_HF_TOKEN>"
SYNC_TARGET=hf \
HF_CKPT_REPO="<your-org>/terspike-v2-3b-ckpt" \
HF_AUTO_PULL=1 \
SNN_CLI="$(pwd)/target/release/snn-cli" \
DATA_BIN="/workspace/data/v3_pretrain_5b_u16.bin" \
VAL_BIN="/workspace/data/v3_val_u16.bin" \
TOKENIZER="/workspace/data/v2_bpe16k.json" \
CKPT_DIR="/workspace/ckpt_3b" \
PHASE=stable \
  bash colab/run_3b_a100_80g.sh
```

- **After Vast.ai Spot Preemption**: Rent a new A100 80GB spot instance, stage `v3_pretrain_5b_u16.bin` + `v2_bpe16k.json`, and run the **exact same command** above. `run_3b_a100_80g.sh` automatically detects empty `/workspace/ckpt_3b`, pulls `config.json` + `latest.safetensors` + `trainer_state.json` from `HF_CKPT_REPO`, appends `--resume`, and continues from the exact `completed_steps`!
- **For `500m` on Vast.ai Spot**: Run the exact same command replacing `run_3b_a100_80g.sh` with `run_500m.sh` and `CKPT_DIR="/workspace/ckpt_500m"`.

### C. Switching WSD from Stable Continuation (`PHASE=stable`) to Decay (`PHASE=decay`)

WSD (Warmup-Stable-Decay) lets you train arbitrarily long on the flat peak-LR plateau (`PHASE=stable`, `--wsd-decay-ratio 0.0`) and then trigger a smooth cosine annealing tail (`PHASE=decay`) when ready:

```bash
# Example: 3B completed ~30,500 steps in PHASE=stable -> anneal over final 20% to total_steps=38,147
PHASE=decay \
TOTAL_STEPS=38147 \
WSD_DECAY_RATIO=0.20 \
  bash colab/run_3b_a100_80g.sh

# Or specify exact annealing length via DECAY_STEPS (e.g., 5,000 decay steps ending at step 45,000):
PHASE=decay \
TOTAL_STEPS=45000 \
DECAY_STEPS=5000 \
  bash colab/run_500m.sh
```

---

## Single-Command Post-Training Export, Verification & Salience Benchmark

`colab/eval_scaled_model.sh` evaluates `best.safetensors` cleanly (staging an ephemeral read-only symlink directory so your real `latest.safetensors` is never modified) in 4 automated steps:
1. **`--export-packed`**: converts `best.safetensors` → `.snnp` and verifies exact MiB (`~166.7–206.7 MiB` for `500m` / `~859.3–939.3 MiB` for `3b`).
2. **`--verify-packed`**: runs Burn FP32 vs packed `.snnp` side-by-side (`--temperature 0.0`) and reports `max_logits_diff` and `matched_tokens`.
3. **`--diagnose-decay`**: verifies ultra-long multiscale decay half-life survival (`decay_diagnostics_<preset>.json`).
4. **3 Deterministic Probes with `--auto-salience --show-salience`**:
   - **Probe 1**: Japanese technical explanation (Rust ownership, borrow checker, lifetimes)
   - **Probe 2**: Safe Rust coding (`pub fn binary_search<T: Ord>...`)
   - **Probe 3a vs 3b**: Long prompt with embedded UUID (`7f3c9a12-8b4e-4d91-a2f0-c61e5b80d49a`) + single-token/1-char condition flip (`ALLOW` → `DENY`, `許可` → `禁止`) to verify Semantic Salience Auto-Pinning!

```bash
# Dry-run check (CPU-safe)
PRESET=500m bash colab/eval_scaled_model.sh --dry-run
PRESET=3b   bash colab/eval_scaled_model.sh --dry-run

# Run full evaluation on 500m best checkpoint
PRESET=500m \
CKPT_PATH=/content/work/ckpt_500m/best.safetensors \
TOKENIZER=/content/work/data/v2_bpe16k.json \
OUT_DIR=/content/drive/MyDrive/terspike/eval_500m \
  bash colab/eval_scaled_model.sh

# Run full evaluation on 3b best checkpoint (Vast.ai or Colab A100 80GB)
PRESET=3b \
CKPT_PATH=/workspace/ckpt_3b/best.safetensors \
TOKENIZER=/workspace/data/v2_bpe16k.json \
OUT_DIR=/workspace/eval_3b \
  bash colab/eval_scaled_model.sh
```

---

## Anti-Wikipedia-Bias v3 Corpus Pipeline (`SNNT0002` `u16`)

`colab/prepare_corpus_v3.py` streams Hugging Face datasets with low RAM, encodes with `v2_bpe16k.json` (`vocab_size=16384`), and writes `SNNT0002` (`u16` LE, 20-byte header = `b"SNNT0002" + u32 LE vocab_size + u64 LE num_tokens` + raw `<u2` token IDs), cutting storage by **50%** compared to `SNNT0001` (`u32`):

| Domain | Share | Sources | Guardrails |
| :--- | :---: | :--- | :--- |
| **Japanese** | **45.0%** | `hotchpotch/fineweb-2-edu-japanese` (`24.86%`, `score >= 2.5`), `tohoku-nlp/nanochat-jp-pretrain` (`v4`, `13.39%`), `wikimedia/wikipedia` `20231101.ja` (`6.75%`) | **Wikipedia strictly capped `<= 15%` of JA (`<= 6.75%` of total)** |
| **Coding** | **30.0%** | `ammarnasr/the-stack-rust-clean` (`13.5%`), `codeparrot/codeparrot-clean` (`12.0%`), `Nan-Do/code-search-net-python` (`4.5%`) | **100% ungated Rust/Python + strict C/C++ contamination regex filter** (`#include`, `std::vector`, `malloc(`, `nullptr`, `template<`, etc.) |
| **Logic & Math** | **20.0%** | `HuggingFaceTB/finemath` (`finemath-4plus` `9.0%`), `open-web-math/open-web-math` (`7.0%`), `meta-math/MetaMathQA` (`2.4%`), `ryota39/gsm8k-ja` (`1.6%`) | Bilingual EN/JA reasoning & math |
| **English Baseline** | **5.0%** | `HuggingFaceFW/fineweb-edu` (`sample-10BT`, `score >= 3.0`) | High-edu baseline |

```bash
# Offline plan & self-test (no network / HF credentials needed)
python3 colab/prepare_corpus_v3.py --dry-run --target-tokens 5000000000
python3 colab/prepare_corpus_v3.py --self-test

# Build 10M held-out validation slice (v3_val_u16.bin, ~19 MiB)
python3 colab/prepare_corpus_v3.py \
  --tokenizer /content/drive/MyDrive/terspike/data/v2_bpe16k.json \
  --out-dir /content/drive/MyDrive/terspike/data/v3_val_shards \
  --target-tokens 10000000 --shard-tokens 10000000 --format snnt0002 --seed 1337 \
  --merge-shards --out /content/drive/MyDrive/terspike/data/v3_val_u16.bin

# Build shared 5B pretraining corpus (v3_pretrain_5b_u16.bin, ~9.31 GiB vs 18.63 GiB u32)
python3 colab/prepare_corpus_v3.py \
  --tokenizer /content/drive/MyDrive/terspike/data/v2_bpe16k.json \
  --out-dir /content/drive/MyDrive/terspike/data/v3_corpus_5b_shards \
  --target-tokens 5000000000 --shard-tokens 100000000 --format snnt0002 --seed 42 \
  --merge-shards --out /content/drive/MyDrive/terspike/data/v3_pretrain_5b_u16.bin
```

---

## Drive Binary Cache & Crash-Safe Resume Workflow

1. **Drive Binary Cache (`Stage 2` of `terspike_colab_train.ipynb`)**:
   - Compiled CUDA binaries are cached at `/content/drive/MyDrive/terspike/bin_cache/snn-cli-<git_sha>-<cuda_arch>` (e.g., `snn-cli-a1b2c3d4e5f6-sm80`).
   - Subsequent Colab runtimes restore the binary in **~2 seconds** instead of waiting 5–8 minutes for Rust compilation.
2. **Crash-Safe Atomic Checkpoint Sync (`colab/sync_ckpt.sh`)**:
   - `run_500m.sh` and `run_3b_a100_80g.sh` automatically start `sync_ckpt.sh` in the background (when `SYNC_TARGET=drive`) and register an `EXIT`/`INT`/`TERM` trap that executes a guaranteed final `--once` atomic sync (`cp -> .tmp.$$ -> mv -f`).
   - Manual one-shot sync at any time:
     ```bash
     bash colab/sync_ckpt.sh \
       --src /content/work/ckpt_500m \
       --dst /content/drive/MyDrive/terspike/ckpt_500m \
       --log-file /content/work/train_500m.log \
       --once
     ```
