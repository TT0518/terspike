# TerSpike / SpikeCore — Commit-Anchored Experiment Log Template
# TerSpike / SpikeCore — コミット固定 実験記録テンプレート（EN / JA）

> **Usage / 使い方**: Copy this template to `docs/reports/<exp_name>_<date>.md` (or your run directory), fill in every placeholder `<...>` with measured values, and verify the pre-commit privacy checklist at the bottom before committing.  
> **Baseline Commit Anchor / 基準コミットアンカー**: `7c64369` (update if running on a newer commit; always record exact `git rev-parse --short HEAD` and full 40-char SHA).

---

## 0. Experiment Metadata / 実験メタデータ

| Field / 項目 | Value / 記録値 |
| :--- | :--- |
| **Experiment Title / 実験名** | `<e.g., P0 105.9M 3-Way Ablation / Exp 01-03 RTX 5060 Ti>` |
| **Lane / Track / 担当レーン** | `<Lane A-1 \| Lane A-2 (Exp 03) \| Lane B-1 (P0 105.9M) \| Lane C-1 (Exp 01-02)>` |
| **Date (UTC) / 実施日時** | `<YYYY-MM-DDTHH:MM:SSZ>` |
| **Git Commit SHA (Baseline Anchor: `7c64369`)** | `<short_sha> (<full_40_char_sha>)` — dirty working tree? `<no \| yes (describe)>` |
| **Host OS & Kernel / OS・カーネル** | `<e.g., Ubuntu 22.04 (Colab) / Windows 11 / WSL2 Arch Linux>` |
| **CPU & System RAM / CPU・メモリ** | `<e.g., AMD Ryzen / Intel Xeon, XX vCPU, XX GiB RAM>` |
| **GPU Model & VRAM / GPU・VRAM** | `<e.g., NVIDIA L4 24GB / A100-SXM4-40GB / A100-SXM4-80GB / RTX 5060 Ti 16GB / CPU-only>` |
| **GPU Driver & CUDA / ドライバ・CUDA** | `<e.g., Driver 5xx.xx / CUDA 12.x>` |
| **Toolchain & Build Flags / ビルド条件** | `rustc <ver>`, `cargo build -p snn-cli --release <--features cpu \| --no-default-features --features cuda> --locked` |
| **Precision / 数値精度** | `<e.g., Train: BF16 autocast + FP32 master/LIF/CE; Infer: 2-bit .snnp + FP32/INT8 lm_head>` |
| **Model Checkpoint / `.snnp` & SHA-256** | `<generic relative path or HF repo/tag>` (`sha256:<...>`) |
| **Tokenizer (`v2_bpe16k.json`) SHA-256** | `<tokenizer filename>` (`sha256:<...>`) |
| **Dataset Bin(s) & SHA-256** | Train: `<filename>` (`sha256:<...>`) / Val: `<filename>` (`sha256:<...>`) |
| **RNG Seed & Pure-Model Guard / 乱数シード** | `--seed 42`, `--no-cli-assist` (`<enforced \| n/a>`) |
| **Raw Logs / JSON Artifacts / 生ログ保存先** | `<generic path or <your-org>/<repo>/runs/<tag>>` |

### Exact Reproduction Command / 再現コマンド

```bash
# Paste the exact self-contained command (generic/relative paths only; no personal paths or secrets)
<command>
```

---

## 1. Lane A-1 — 64-Session Interleaved Multi-Session & Energy Benchmark
## レーン A-1：64 案件インターリーブ実務・省エネルギーベンチマーク (`eval/bench_64_sessions.py`)

- **Reference Spec / 仕様**: [ROADMAP_v1_1.md](../ROADMAP_v1_1.md) (Principle 5 & Gate G5), [eval/bench_64_sessions.py](../../eval/bench_64_sessions.py)
- **Conditions / 4 統制条件**:
  - `rule_sqlite` (Cond 0): Pure deterministic rule parser + SQLite (0 LLM) / 決定論ルール＋SQLite のみ
  - `model_only` (Cond 1): Pure model (`--no-cli-assist`, memory & tools OFF) / モデル単体
  - `model_memory` (Cond 2): Model + External Memory (Salience L1 / L2 SQLite) / モデル＋外部記憶
  - `model_memory_tools` (Cond 3): Model + External Memory + Fixed Tool Set (capped budget) / モデル＋外部記憶＋固定ツール

### 1.1 Results Table / 計測結果テーブル (`N = 1, 8, 64` Sessions)

| Backend / Model | Condition | Sessions (`N`) | Cross-Session Contamination (Target: `0`) | Latest-Value Exact Match (%) | Hold-on-Missing-Evidence (%) | RAM: Model State (MiB) | RAM: SQLite (MiB) | Peak VRAM (MiB) | Latency `p50` (ms) | Latency `p95` (ms) | GPU Energy (`J/success`) | System Energy (`J/success`) |
| :--- | :--- | :---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `rule_sqlite` (Cond 0) | `rule_sqlite` | `1` | `<0>` | `<pct>` | `<pct>` | `<mib>` | `<mib>` | `0.0` | `<ms>` | `<ms>` | `N/A` | `<j \| N/A>` |
| `rule_sqlite` (Cond 0) | `rule_sqlite` | `8` | `<0>` | `<pct>` | `<pct>` | `<mib>` | `<mib>` | `0.0` | `<ms>` | `<ms>` | `N/A` | `<j \| N/A>` |
| `rule_sqlite` (Cond 0) | `rule_sqlite` | `64` | `<0>` | `<pct>` | `<pct>` | `<mib>` | `<mib>` | `0.0` | `<ms>` | `<ms>` | `N/A` | `<j \| N/A>` |
| `snn-cli` (`<105.9M/500M>`) | `model_only` | `1 / 8 / 64` | `<n>` | `<pct>` | `<pct>` | `<mib>` | `0.0` | `<mib>` | `<ms>` | `<ms>` | `<j \| N/A>` | `<j \| N/A>` |
| `snn-cli` (`<105.9M/500M>`) | `model_memory` | `1 / 8 / 64` | `<n>` | `<pct>` | `<pct>` | `<mib>` | `<mib>` | `<mib>` | `<ms>` | `<ms>` | `<j \| N/A>` | `<j \| N/A>` |
| `snn-cli` (`<105.9M/500M>`) | `model_memory_tools` | `1` | `<n>` | `<pct>` | `<pct>` | `<mib>` | `<mib>` | `<mib>` | `<ms>` | `<ms>` | `<j \| N/A>` | `<j \| N/A>` |
| `snn-cli` (`<105.9M/500M>`) | `model_memory_tools` | `8` | `<n>` | `<pct>` | `<pct>` | `<mib>` | `<mib>` | `<mib>` | `<ms>` | `<ms>` | `<j \| N/A>` | `<j \| N/A>` |
| `snn-cli` (`<105.9M/500M>`) | `model_memory_tools` | `64` | `<n>` | `<pct>` | `<pct>` | `<mib>` | `<mib>` | `<mib>` | `<ms>` | `<ms>` | `<j \| N/A>` | `<j \| N/A>` |
| `<Transformer Baseline e.g. Qwen2.5-0.5B>` | `model_memory_tools` | `64` | `<n>` | `<pct>` | `<pct>` | `<mib>` | `<mib>` | `<mib>` | `<ms>` | `<ms>` | `<j \| N/A>` | `<j \| N/A>` |

> **Energy Accounting Rule / エネルギー計上ルール**: `J/success = Total Joules across ALL attempts (incl. failures & retries) / success_count`. Record **`N/A`** whenever `success_count == 0`. Always keep GPU-only (`nvidia-smi`) and System/Device power (RAPL / external meter) separate.

### 1.2 Gate G5 Assessment / Gate G5 判定

- [ ] `N=64` Cond 3 (`model_memory_tools`) cross-session contamination == **`0`**
- [ ] Cond 3 clearly outperforms Cond 0 (`rule_sqlite`) and Cond 1 (`model_only`) on latest-value exact match & hold-on-missing-evidence
- [ ] Memory footprint (`O(1)` state + SQLite) & `J/success` comparison documented against fair Transformer baseline
- **Gate G5 Verdict / 判定**: `<PASS \| FAIL \| PARTIAL (CPU-only pre-baseline)>` — Notes: `<...>`

---

## 2. Lane A-2 / Experiment 03 — `ChannelMix.k_proj` Mask Screening
## レーン A-2 / 実験 03：`ChannelMix.k_proj` マスク品質スクリーニング（撤退ゲート `PPL 悪化 <= 1.0%`）

- **Reference Spec / 仕様**: [ROADMAP_v1_1.md](../ROADMAP_v1_1.md) (Principle 3 & Gate G3), [colab/bench_gpu_fast_all.sh](../../colab/bench_gpu_fast_all.sh)
- **Model & Window / 対象モデル・評価窓**: `<e.g., 105.9M pretrain_1.64b.snnp / 500M step10k.snnp>`, `--eval-ppl-tokens <2048>`, `--no-cli-assist`, `--seed 42`, Backend: `<--cpu-fast \| --gpu-fast>`

### 2.1 Mask Sweep Results / マスクスイープ計測結果

| Arm # | Prune Mode (`--cmix-k-prune-mode`) | Sparsity (`--cmix-k-sparsity`) | Fixed Val PPL | Abs Δ PPL | Rel Δ PPL (%) | Throughput (`tok/s`) | Parity / Note | Gate (`<= +1.0%`) |
| :---: | :--- | :---: | ---: | ---: | ---: | ---: | :--- | :---: |
| 1 | `none` (Baseline) | `0.000` | `<ppl>` | `0.0000` | `0.00%` | `<tok/s>` | Reference baseline | `BASELINE` |
| 2 | `int8-zero` (Sanity) | `0.000` | `<ppl>` | `<0.0000>` | `<0.00%>` | `<tok/s>` | Expect exact `0.00%` parity | `<PASS \| FAIL>` |
| 3 | `teal` | `0.125` | `<ppl>` | `<delta>` | `<pct%>` | `<tok/s>` | Activation magnitude | `<PASS \| WITHDRAW>` |
| 4 | `teal` | `0.250` | `<ppl>` | `<delta>` | `<pct%>` | `<tok/s>` | Activation magnitude | `<PASS \| WITHDRAW>` |
| 5 | `teal` | `0.375` | `<ppl>` | `<delta>` | `<pct%>` | `<tok/s>` | Activation magnitude | `<PASS \| WITHDRAW>` |
| 6 | `teal` | `0.500` | `<ppl>` | `<delta>` | `<pct%>` | `<tok/s>` | Activation magnitude | `<PASS \| WITHDRAW>` |
| 7 | `wina` | `0.125` | `<ppl>` | `<delta>` | `<pct%>` | `<tok/s>` | Weight-informed norm | `<PASS \| WITHDRAW>` |
| 8 | `wina` | `0.250` | `<ppl>` | `<delta>` | `<pct%>` | `<tok/s>` | Weight-informed norm | `<PASS \| WITHDRAW>` |
| 9 | `wina` | `0.375` | `<ppl>` | `<delta>` | `<pct%>` | `<tok/s>` | Weight-informed norm | `<PASS \| WITHDRAW>` |
| 10 | `wina` | `0.500` | `<ppl>` | `<delta>` | `<pct%>` | `<tok/s>` | Weight-informed norm | `<PASS \| WITHDRAW>` |

*(Optional / 任意: Duplicate table above for a 500M scaling spot-check if executed.)*

### 2.2 Experiment 03 Withdrawal Gate Verdict / 撤退ゲート判定 (`<= 1.0%` PPL)

- **Sanity Check (`int8-zero` == `0.00%` Δ PPL)**: `<PASS \| FAIL>`
- **Highest Sparsity Passing `<= 1.0%` PPL Gate**: `mode=<none|teal|wina>`, `sparsity=<0.xxx>`, `Δ PPL=<+x.xx%>`
- **Decision / 判定**:
  - [ ] **PASS (Candidate for Exp 04)** — At least one `(mode, sparsity >= 0.25)` clears `<= 1.0%` PPL; eligible for conditional Exp 04 GPU kernel evaluation ONLY if `cmix_k_proj_us` is a top bottleneck in Lane C-1.
  - [ ] **WITHDRAW (Immediate Withdrawal)** — `PPL degradation > 1.0%` at actionable sparsity; do NOT build custom column-selection GPU kernel, focus 100% on Exp 02 dispatch/CUDA-graph optimization.

---

## 3. Lane B-1 — 105.9M P0 3-Way Controlled Zero-Training Ablation
## レーン B-1：105.9M P0 3 系統ゼロ学習アブレーション (`scripts/run_p0_ablation_105m.sh`)

- **Launcher / 実行手段**: [colab/terspike_p0_ablation_105m.ipynb](../../colab/terspike_p0_ablation_105m.ipynb) → [scripts/run_p0_ablation_105m.sh](../../scripts/run_p0_ablation_105m.sh)
- **Shared Controlled Budget / 統一学習条件**:
  - Preset: `115m` (~105.9M params, tied embeddings), `--seed <42>`
  - Budget: `--steps <2000>`, `--batch-size <bs>` × `--grad-accum <ga>` × `--seq-len 1024` = **`32,768 tok/step`** (`<65,536,000>` total tokens)
  - Optimizer / Schedule: `--lr 6e-4`, `--lr-schedule wsd`, `--wsd-decay-ratio 0.2`, `--bf16 --grad-checkpoint --train-fast`
  - Evaluation: `--eval-ppl-tokens <2048>`, `--gen-tokens <128>`, `--no-cli-assist` enforced on all 3 arms

### 3.1 3-Way Comparison Table / 3 系統比較テーブル (`p0_ablation_105m_summary.json`)

| Arm | Condition | CLI Flags | Fixed Val PPL (`--no-cli-assist`) | Δ PPL vs Dense (%) | Fire (%) | `w_zero` (%) | `eff_ops` (%) | Task Success (`--no-cli-assist`) | Δ Task vs No-Spike (pt) | Decode `tok/s` | `p50` (ms) | `p95` (ms) | Avg GPU W | Energy (`J/tok`) | Infer Peak VRAM (MiB) | Train Peak VRAM (MiB) |
| :--- | :--- | :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `1_dense_rwkv` | Standard FP/Dense RWKV | `--preset 115m --dense-rwkv` | `<ppl>` | `0.00%` | `<pct>` | `<pct>` | `<pct>` | `<score>` | `<pt>` | `<tok/s>` | `<ms>` | `<ms>` | `<W>` | `<J/tok>` | `<MiB>` | `<MiB>` |
| `2_no_spike_ternary` | Non-Spiking Ternary RWKV | `--preset 115m --no-spike-ternary` | `<ppl>` | `<pct%>` | `<pct>` | `<pct>` | `<pct>` | `<score>` | `0.00 pt` | `<tok/s>` | `<ms>` | `<ms>` | `<W>` | `<J/tok>` | `<MiB>` | `<MiB>` |
| `3_terspike` | Standard TerSpike (ISN+1.58) | `--preset 115m` | `<ppl>` | `<pct%>` | `<pct>` | `<pct>` | `<pct>` | `<score>` | `<pt>` | `<tok/s>` | `<ms>` | `<ms>` | `<W>` | `<J/tok>` | `<MiB>` | `<MiB>` |

### 3.2 P0 Go/No-Go Gate Evaluation / P0 Go/No-Go ゲート判定

| Gate Criterion / 判定基準 | Threshold / 閾値 | Measured Value / 実測値 | Status / 判定 |
| :--- | :--- | :---: | :---: |
| **G1-a: Val PPL vs Dense (`1_dense_rwkv`)** | `Δ PPL <= +5.0%` | `<+x.xx%>` | `<PASS \| FAIL>` |
| **G1-b: Pure-Model Task Success vs `2_no_spike_ternary`** | `Δ Task >= -2.0 pt` | `<±x.xx pt>` | `<PASS \| FAIL \| N/A>` |
| **G1-c: Energy Advantage (`J/tok`)** | `J/tok(3_terspike) < J/tok(1_dense_rwkv)` (and ratio vs `2_no_spike_ternary`) | `<ratio_vs_dense>x` (`<pct%>` saving) | `<PASS \| FAIL>` |
| **G1-d: Effective Ops Density (Roadmap Gate G1)** | `eff_ops < 10.0%` | `<x.xx%>` | `<PASS \| WARN>` |

- **Overall Lane B-1 Verdict / 総合判定**: `<GO \| NO-GO>`
- **Action if NO-GO / 不合格時アクション**: Retune LIF threshold, anchored decay initialization, or ISN discrete levels ($D=1$ vs $D=2$) strictly within `105.9M` before any `500M` architectural changes.

---

## 4. Lane C-1 / Experiments 01–02 — 500M RTX 5060 Ti 3-Stage Inference & 6-Bucket `--profile-gpu`
## レーン C-1 / 実験 01–02：500M RTX 5060 Ti 3 段階推論・6 バケットプロファイル・次工程分岐判定

- **Launcher / 実行スクリプト**: [colab/bench_gpu_fast_all.sh](../../colab/bench_gpu_fast_all.sh) (Suites 1 & 2, plus optional Suite 3 training A/B)
- **Model / モデル**: `500m` (`493.47M` params, `terspike_500m_<step>.snnp`), `--no-cli-assist`, `--seed 42`, `--max-tokens <128>`
- **Numerical Parity Check (`--verify-gpu-fast`, 16 steps)**:
  - FP32 `lm_head`: `max_logits_diff = <val>` (target `< 1e-4`), `top1_match = <16/16>`
  - INT8 `lm_head` (`--lm-head-int8`): `max_logits_diff = <val>`, `top1_match = <16/16>`

### 4.1 3-Stage Inference & Energy Table / 3 段階推論・消費電力比較表

| Stage | CLI Flags | Prefill (ms) | Decode (`tok/s`) | Speedup vs Stage 2a | Speedup vs Stage 2b | Latency `p50` (ms) | Latency `p95` (ms) | Peak VRAM (MiB) | Avg GPU W | Energy (`J/tok`) | `J/tok` Reduction vs 2a (%) |
| :--- | :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| **Stage 2a** (Baseline Packed GPU) | `--packed-gpu` | `<ms>` | `<tok/s>` | `1.00×` | `—` | `<ms>` | `<ms>` | `<MiB>` | `<W>` | `<J/tok>` | `0.0%` |
| **Stage 2b** (Event 2-bit + FP32 `lm_head`) | `--gpu-fast --profile-gpu` | `<ms>` | `<tok/s>` | `<x.xx×>` | `1.00×` | `<ms>` | `<ms>` | `<MiB>` | `<W>` | `<J/tok>` | `<pct%>` |
| **Stage 2c** (Event 2-bit + INT8 `lm_head`) | `--gpu-fast --lm-head-int8 --profile-gpu` | `<ms>` | `<tok/s>` | `<x.xx×>` | `<x.xx×>` | `<ms>` | `<ms>` | `<MiB>` | `<W>` | `<J/tok>` | `<pct%>` |

- **Separated Speedup Attribution / 高速化寄与の分離**:
  - Engine Speedup (`--gpu-fast` FP32 vs `--packed-gpu`): **`<x.xx×>`**
  - Output-Head INT8 Speedup (`--gpu-fast --lm-head-int8` vs `--gpu-fast` FP32): **`<x.xx×>`**
  - Combined End-to-End Speedup (Stage 2c vs Stage 2a): **`<x.xx×>`**

### 4.2 6-Bucket `--profile-gpu` Breakdown (`GpuStepProfile`) / 6 バケット詳細内訳

| # | Profile Bucket (`GpuStepProfile`) | Description / 処理内容 | Stage 2b FP32 (`us/tok`) | Stage 2b Share (%) | Stage 2c INT8 (`us/tok`) | Stage 2c Share (%) | Bottleneck Rank |
| :---: | :--- | :--- | ---: | ---: | ---: | ---: | :---: |
| 1 | `dispatch_us` | CubeCL kernel launch & host dispatch overhead / カーネル起動・ホストディスパッチ | `<us>` | `<pct%>` | `<us>` | `<pct%>` | `<#>` |
| 2 | `bit_linear_us` | Event-driven 2-bit Spike BitLinear / スパイク駆動 2-bit BitLinear | `<us>` | `<pct%>` | `<us>` | `<pct%>` | `<#>` |
| 3 | `int8_bit_linear_us` *(incl. `cmix_k_proj_us`)* | Row-major 2-bit Int8BitLinear *(sub-bucket `cmix_k_proj_us`: `<us>` / `<pct%>`)* | `<us>` | `<pct%>` | `<us>` | `<pct%>` | `<#>` |
| 4 | `lif_rwkv_us` | Fused FP32 RWKV + LIF + on-chip spike compaction / 融合 RWKV+LIF+スパイク圧縮 | `<us>` | `<pct%>` | `<us>` | `<pct%>` | `<#>` |
| 5 | `lm_head_us` | Output projection GEMV (FP32 vs INT8) / 出力ヘッド GEMV | `<us>` | `<pct%>` | `<us>` | `<pct%>` | `<#>` |
| 6 | `d2h_sync_us` | Device-to-Host sync & logits/meta copy / D2H 同期・転送 | `<us>` | `<pct%>` | `<us>` | `<pct%>` | `<#>` |
| — | **Total Step Time** | Sum of 6 buckets (`1e6 / tok_s` cross-check) | **`<total_us>`** | **`100.0%`** | **`<total_us>`** | **`100.0%`** | — |

### 4.3 Next-Step Engineering Branch Decision / 次工程分岐判定（Exp 02 vs Exp 04）

Evaluate this branch matrix using **Stage 2c (`--gpu-fast --lm-head-int8`) 6-bucket shares** AND **Lane A-2 (Experiment 03) PPL gate results**:

| Decision Branch / 分岐案 | Trigger Condition / 採用トリガー | Selected? | Rationale / 根拠メモ |
| :--- | :--- | :---: | :--- |
| **Branch A: Exp 02 (CUDA Graph / Kernel Dispatch Reduction & Fusion)** | `dispatch_us + d2h_sync_us >= 25%` of Stage 2c step time, **OR** Exp 03 failed the `<= 1.0%` PPL withdrawal gate. | `[ ]` | `<e.g., dispatch_us is XX% -> fuse small ops / capture CUDA Graph>` |
| **Branch B: Exp 04 (`ChannelMix.k_proj` Column-Selection Sparse GPU Kernel)** | **BOTH** (1) Exp 03 passed `<= 1.0%` PPL at `sparsity >= 0.25` **AND** (2) `cmix_k_proj_us` is a #1/#2 bottleneck (`>= 20%`) in Stage 2c. *(Subject to Gate G3 immediate withdrawal if wall-time `tok/s` or `J/tok` regresses.)* | `[ ]` | `<e.g., wina@0.25 passed +0.xx% PPL and cmix_k_proj_us is XX%>` |
| **Branch C: Staged Exp 02 → Exp 04** | Both `dispatch_us` and `cmix_k_proj_us` exceed `20%` AND Exp 03 passed `<= 1.0%` PPL -> land Exp 02 dispatch reduction first, then re-profile before building Exp 04 kernel. | `[ ]` | `<...>` |

- **Chosen Next Step / 確定した次工程**: `<Branch A (Exp 02) \| Branch B (Exp 04) \| Branch C (Exp 02 -> Exp 04)>`
- **Owner & Target Commit / 担当・ターゲット**: `<...>`

---

## 5. Pre-Commit Privacy & Reproducibility Checklist / コミット前衛生チェックリスト

- [ ] Exact commit SHA (`git rev-parse --short HEAD`, anchored to `7c64369` or later) recorded in Section 0
- [ ] All numerical tables populated directly from JSON/log outputs (no hand-estimated placeholders left)
- [ ] **Zero personal paths** (no local user home directories), **zero private LAN IPs**, **zero tokens/API keys**, and **zero private HF usernames** (use `<your-org>` for private HF repos)
- [ ] All relative markdown links verified against repository paths
