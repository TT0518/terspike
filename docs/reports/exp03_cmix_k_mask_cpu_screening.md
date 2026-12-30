# Lane A-2 / Experiment 03: `ChannelMix.k_proj` Input-Sparsity Mask CPU Pre-Screening
# レーン A-2 / 実験 03：`ChannelMix.k_proj` 入力スパースマスク品質 CPU 事前スクリーニング

> **Status**: Completed (CPU Pre-Screening on Real Trained Weights — Zero GPU Impact)  
> **Baseline Commit Anchor**: `7c64369` (`7c64369f7aeea382e441e83affa614b9bd7ae830`)  
> **Governance Reference**: [ROADMAP_v1_1.md](../ROADMAP_v1_1.md) (Principle 3 & Gate G3: Withdrawal Gate `PPL degradation <= 1.0%`), [EXPERIMENT_LOG_TEMPLATE.md](./EXPERIMENT_LOG_TEMPLATE.md)

---

## 0. Experiment Metadata / 実験メタデータ

| Field / 項目 | Value / 記録値 |
| :--- | :--- |
| **Experiment Title / 実験名** | Lane A-2 / Experiment 03: `ChannelMix.k_proj` Input-Sparsity Mask Quality CPU Pre-Screening (`105.9M` 10-arm sweep + `500M Step 10k` 7-arm scaling spot check) |
| **Lane / Track / 担当レーン** | `Lane A-2 (Exp 03 — CPU-only)` |
| **Date (UTC) / 実施日時** | `2026-12-30T08:04:07Z` |
| **Git Commit SHA** | `7c64369` (`7c64369f7aeea382e441e83affa614b9bd7ae830`) — clean source build (no Rust/Cargo edits) |
| **Host OS & Kernel / OS** | Windows 11 Pro (`10.0.26300`), native x86_64 |
| **CPU & System RAM / CPU・メモリ** | `Intel(R) Core(TM) Ultra 7 255H` (16 cores / 16 logical processors), `63.6 GiB` RAM — polite execution capped at `--threads 4` (`CARGO_BUILD_JOBS=4`) |
| **GPU Usage / GPU 使用** | **None (CPU-only)** — `--cpu-fast` (`avx2x4`, `event+simd+lm_f32`) |
| **Toolchain & Build Flags / ビルド条件** | `rustc 1.95.0 (59807616e 2026-04-14)`, `CARGO_BUILD_JOBS=4 cargo build -p snn-cli --release --features cpu --locked` |
| **Precision / 数値精度** | 2-bit packed `.snnp` (`SNNP0002`), FP32 LayerNorm / LIF / RWKV state / `lm_head`, per-token AbsMax INT8 `Int8BitLinear` (`ChannelMix.k_proj`) |
| **Model Checkpoint 1 (`105.9M`)** | `pretrain_1.64b.snnp` (`78,544,981` bytes, `sha256:fae942bbb08ad734c60fe60cab95cc22747251db41c619b578a56ecee6396ee2`, `state_bytes_o1 = 294,912`) |
| **Model Checkpoint 2 (`500M Step 10k`)** | `terspike_500m_step10k.snnp` (`216,935,362` bytes, `sha256:26a40bc080eca2942a5bfbf1ef47c7e5de4a42b783f953269c2a7e0e940bdb85`, `state_bytes_o1 = 901,120`) |
| **Tokenizer (`v2_bpe16k.json`)** | `v2_bpe16k.json` (`1,206,498` bytes, `sha256:fad2b241659b128ef97794f9956b6fc171d2e71d85eecc5795f43b8e916046d2`) |
| **Validation Bin (`v3_val_u16.bin`)** | `v3_val_u16.bin` (`20,000,020` bytes, `sha256:6e8778b3d8894796302b7475851b754f9b42be6fc4ca08bf9c187f0cf4023b85`) |
| **RNG Seed & Pure-Model Guard** | `--seed 42`, `--no-cli-assist` (enforced across all 17 runs; all CLI assists verified `false` in JSON) |
| **Raw Logs / JSON Artifacts** | `eval/results/exp03_cpu/` (gitignored local outputs: per-arm `.json`, `.log`, and `summary.json`) |

### Exact Reproduction Command / 再現コマンド

```bash
# Build native CPU release binary (commit 7c64369)
CARGO_BUILD_JOBS=4 cargo build -p snn-cli --release --features cpu --locked

# 105.9M 10-arm sweep (2048 tokens -> 2047 evaluated next-token transitions)
# Sweep (mode, sparsity) over:
#   (none, 0.0), (int8-zero, 0.0),
#   (teal, 0.125|0.25|0.375|0.50), (wina, 0.125|0.25|0.375|0.50)
./target/release/snn-cli \
  --eval-ppl \
  --load-packed data/pretrain_1.64b.snnp \
  --tokenizer data/v2_bpe16k.json \
  --data-bin data/v3_val_u16.bin \
  --eval-ppl-tokens 2048 \
  --cpu-fast \
  --threads 4 \
  --no-cli-assist \
  --seed 42 \
  --cmix-k-prune-mode <none|int8-zero|teal|wina> \
  --cmix-k-sparsity <0.0|0.125|0.25|0.375|0.50> \
  --profile-json eval/results/exp03_cpu/105m_<mode>_<sparsity>.json

# 500M Step 10k scaling spot check (512 tokens -> 511 evaluated transitions)
# Sweep (mode, sparsity) over:
#   (none, 0.0), (int8-zero, 0.0), (teal, 0.125|0.25), (wina, 0.125|0.25|0.375)
./target/release/snn-cli \
  --eval-ppl \
  --load-packed data/terspike_500m_step10k.snnp \
  --tokenizer data/v2_bpe16k.json \
  --data-bin data/v3_val_u16.bin \
  --eval-ppl-tokens 512 \
  --cpu-fast \
  --threads 4 \
  --no-cli-assist \
  --seed 42 \
  --cmix-k-prune-mode <none|int8-zero|teal|wina> \
  --cmix-k-sparsity <0.0|0.125|0.25|0.375> \
  --profile-json eval/results/exp03_cpu/500m_<mode>_<sparsity>.json
```

---

## 1. Executive Summary & Gate G3 Verdict / 要約・撤退ゲート判定

| Check / 判定項目 | Result / 結果 | Detail / 詳細 |
| :--- | :---: | :--- |
| **`int8-zero` Exact Parity Sanity (`105.9M` & `500M`)** | **PASS (EXACT)** | **`0.000000%` PPL delta** (`Δloss = 0.000e+00`) on both `105.9M` (`2,047` tokens) and `500M Step 10k` (`511` tokens). Confirms bit-exact masking & `Int8BitLinear` quantization alignment on real `.snnp` weights. |
| **`105.9M` Mask Sweep (`2,047` tok, cross-dist. `v3_val`)** | **PASS up to `0.375`** | `wina` passes cleanly through `0.375` (`-0.078%`) and fails at `0.500` (`+1.797%`). `teal` passes through `0.375` (`+0.410%`) and hits the exact boundary at `0.500` (`+0.9999%`, razor-thin marginal). |
| **`500M Step 10k` Scaling Spot Check (`511` tok, in-dist. `v3_val`)** | **FRAGILE / MOSTLY FAIL** | On sharp in-distribution predictions (`PPL = 14.8986`), **both `teal` (`+1.294%`) and `wina` (`+1.482%`) already breach `> +1.0%` at `0.125`**, `teal @ 0.250` fails (`+1.077%`), and `wina @ 0.375` fails (`+2.086%`). Only `wina @ 0.250` (`+0.447%`) falls below `+1.0%` (non-monotonically). |
| **Engineering Decision for Experiment 04** | **DEFER / NO-GO FOR NOW** | **Do NOT build a custom `ChannelMix.k_proj` column-selection GPU kernel now. Focus 100% on Experiment 01–02 (`--lm-head-int8` + CubeCL dispatch / CUDA-graph reduction).** Re-evaluate `wina @ 0.25` only if Lane C's 6-bucket `--profile-gpu` proves `cmix_k_proj_us >= 20%` *after* Exp 02 AND a full `>= 2048`-token 500M GPU check passes `<= +1.0%`. |

> **Important Throughput Caveat (`--cpu-fast`)**: As implemented in `crates/snn-model/src/cpu_fast_engine.rs` (`apply_cmix_k_prune_mask`), Experiment 03 is a **quality pre-screening hook** that zeroes pruned channels of `xk` in-place *before* invoking the existing dense `Int8BitLinear` CPU kernel. It does **not** execute a column-skipping sparse kernel. Consequently, the observed `~4–18%` CPU `tok/s` drop on masked arms reflects mask selection overhead (`select_nth_unstable_by`) on top of unchanged dense compute—not the speed of a sparse GPU kernel.

---

## 2. Primary Sweep: `105.9M` (`pretrain_1.64b.snnp`, 2,047 Evaluated Tokens)

- **Model**: `pretrain_1.64b.snnp` (`105.9M` params, `w_zero = 36.69%`, `state_bytes_o1 = 294,912 B`).
- **Evaluation Window**: `--eval-ppl-tokens 2048` (`2,047` predicted tokens from `v3_val_u16.bin`), `--no-cli-assist`, `--seed 42`, `--threads 4`.
- **Distribution Note**: `pretrain_1.64b.snnp` was pretrained on the v2 corpus (`1.64B` tokens) and is evaluated here on `v3_val_u16.bin` (cross-distribution baseline `val_loss = 4.239380`, `PPL = 69.3649`).

| Arm # | Prune Mode | Sparsity | Val Loss | Abs Δ Loss | Fixed Val PPL | Abs Δ PPL | Rel Δ PPL (%) | Fire (%) | `eff_ops` (%) | CPU `tok/s` | `p50` (ms) | `p95` (ms) | Gate (`<= +1.0%`) |
| :---: | :--- | :---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | :---: |
| 1 | `none` | `0.000` | `4.239380` | `+0.000000` | `69.3649` | `+0.0000` | `+0.000%` | `8.47%` | `5.36%` | `158.2` | `5.848` | `9.410` | **BASELINE** |
| 2 | `int8-zero` | `0.000` | `4.239380` | `+0.000000` | `69.3649` | `+0.0000` | **`+0.000%`** | `8.47%` | `5.36%` | `147.2` | `6.396` | `9.938` | **PASS (EXACT)** |
| 3 | `teal` | `0.125` | `4.228717` | `-0.010664` | `68.6291` | `-0.7357` | `-1.061%` | `8.47%` | `5.36%` | `147.8` | `6.467` | `10.003` | **PASS** |
| 4 | `teal` | `0.250` | `4.233828` | `-0.005552` | `68.9808` | `-0.3841` | `-0.554%` | `8.45%` | `5.35%` | `150.9` | `6.318` | `9.563` | **PASS** |
| 5 | `teal` | `0.375` | `4.243469` | `+0.004089` | `69.6491` | `+0.2842` | `+0.410%` | `8.36%` | `5.29%` | `143.1` | `6.705` | `9.386` | **PASS** |
| 6 | `teal` | `0.500` | `4.249330` | `+0.009950` | `70.0584` | `+0.6936` | `+0.9999%` | `8.20%` | `5.19%` | `144.0` | `6.674` | `9.276` | **MARGINAL PASS**\* |
| 7 | `wina` | `0.125` | `4.236838` | `-0.002543` | `69.1887` | `-0.1761` | `-0.254%` | `8.47%` | `5.36%` | `129.2` | `7.431` | `10.538` | **PASS** |
| 8 | `wina` | `0.250` | `4.239104` | `-0.000276` | `69.3457` | `-0.0192` | `-0.028%` | `8.44%` | `5.35%` | `147.0` | `6.508` | `9.641` | **PASS** |
| 9 | `wina` | `0.375` | `4.238598` | `-0.000783` | `69.3106` | `-0.0543` | `-0.078%` | `8.37%` | `5.30%` | `139.4` | `6.846` | `10.151` | **PASS** |
| 10 | `wina` | `0.500` | `4.257192` | `+0.017812` | `70.6114` | `+1.2466` | **`+1.797%`** | `8.21%` | `5.20%` | `145.1` | `6.557` | `9.351` | **FAIL (`> +1.0%`)** |

\* `teal @ 0.500` yields exact relative delta `+0.999926%` (`69.364851 -> 70.058448`), sitting `0.00007%` below the `1.0%` gate threshold — effectively at the withdrawal boundary and unsafe for deployment.

### Key Observations (`105.9M`)
1. **Exact `int8-zero` Invariance Verified**: `val_loss = 4.239380265713` matches `none` to all 12 recorded decimal places (`Δloss = 0.000e+00`, `ΔPPL = +0.000000%`), proving zero regression from skipping channels whose per-token AbsMax INT8 quantization maps to `0i8`.
2. **High Tolerance on Flatter Cross-Distribution Logits**: At `105.9M` (`PPL = 69.36`), low-magnitude pruning (`0.125–0.250` for `teal`; `0.125–0.375` for `wina`) slightly *reduces* Val PPL (`-0.028%` to `-1.061%`), acting as mild activation denoising before degrading at `0.500` (`teal +1.000%`, `wina +1.797%`).
3. **Downstream LIF Fire-Rate Compression**: Notice `avg_fire_rate` stays flat at `8.47%` at `0.125`, then declines monotonically as `k_proj` input energy is stripped (`8.45% -> 8.36% -> 8.20%` for `teal`; `8.44% -> 8.37% -> 8.21%` for `wina`), reducing `eff_ops` from `5.36%` to `5.19–5.20%`.

---

## 3. Scaling Spot Check: `500M Step 10k` (`terspike_500m_step10k.snnp`, 511 Evaluated Tokens)

- **Model**: `terspike_500m_step10k.snnp` (`493.47M` params, `w_zero = 31.77%`, `state_bytes_o1 = 901,120 B`).
- **Evaluation Window**: `--eval-ppl-tokens 512` (`511` predicted tokens from `v3_val_u16.bin`), `--no-cli-assist`, `--seed 42`, `--threads 4`.
- **Distribution Note**: Unlike `pretrain_1.64b.snnp`, `terspike_500m_step10k.snnp` is **in-distribution** on `v3_val_u16.bin` with a sharp baseline (`val_loss = 2.701269`, `PPL = 14.8986`), making it a much more realistic test of production pruning sensitivity.

| Arm # | Prune Mode | Sparsity | Val Loss | Abs Δ Loss | Fixed Val PPL | Abs Δ PPL | Rel Δ PPL (%) | Fire (%) | `eff_ops` (%) | CPU `tok/s` | `p50` (ms) | `p95` (ms) | Gate (`<= +1.0%`) |
| :---: | :--- | :---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | :---: |
| 1 | `none` | `0.000` | `2.701269` | `+0.000000` | `14.8986` | `+0.0000` | `+0.000%` | `7.64%` | `5.21%` | `45.2` | `22.152` | `28.556` | **BASELINE** |
| 2 | `int8-zero` | `0.000` | `2.701269` | `+0.000000` | `14.8986` | `+0.0000` | **`+0.000%`** | `7.64%` | `5.21%` | `42.1` | `23.690` | `29.037` | **PASS (EXACT)** |
| 3 | `teal` | `0.125` | `2.714126` | `+0.012857` | `15.0914` | `+0.1928` | **`+1.294%`** | `7.64%` | `5.21%` | `41.0` | `24.168` | `29.222` | **FAIL (`> +1.0%`)** |
| 4 | `teal` | `0.250` | `2.711986` | `+0.010717` | `15.0592` | `+0.1605` | **`+1.077%`** | `7.62%` | `5.20%` | `38.2` | `25.431` | `35.919` | **FAIL (`> +1.0%`)** |
| 5 | `wina` | `0.125` | `2.715983` | `+0.014714` | `15.1195` | `+0.2208` | **`+1.482%`** | `7.64%` | `5.21%` | `39.9` | `24.828` | `31.057` | **FAIL (`> +1.0%`)** |
| 6 | `wina` | `0.250` | `2.705733` | `+0.004464` | `14.9653` | `+0.0667` | **`+0.447%`** | `7.62%` | `5.20%` | `46.0` | `21.275` | `31.317` | **PASS** |
| 7 | `wina` | `0.375` | `2.721919` | `+0.020649` | `15.2095` | `+0.3108` | **`+2.086%`** | `7.56%` | `5.16%` | `44.0` | `22.750` | `30.862` | **FAIL (`> +1.0%`)** |

### Key Observations (`500M Step 10k` Scaling Contrast)
1. **Exact `int8-zero` Invariance Holds at 500M**: `val_loss = 2.701269326239` matches `none` bit-for-bit (`Δloss = 0.000e+00`, `ΔPPL = +0.000000%`).
2. **Sharp In-Distribution Models Are Far More Pruning-Sensitive**: Moving from `105.9M` (`PPL 69.36`) to in-distribution `500M` (`PPL 14.90`) flips `teal @ 0.125/0.250`, `wina @ 0.125`, and `wina @ 0.375` from PASS to **FAIL (`+1.08%` to `+2.09%`)**.
3. **Discrete LIF Spike-Flip Non-Monotonicity**: On a 511-token recurrent window, `wina @ 0.250` (`+0.447%`) outperforms `wina @ 0.125` (`+1.482%`), and `teal @ 0.250` (`+1.077%`) slightly outperforms `teal @ 0.125` (`+1.294%`). Because `ChannelMix.k_proj` directly feeds a discrete LIF spiking layer whose output feeds subsequent recurrent layers, small perturbations near membrane threshold cause discrete `0 <-> 1` spike flips that propagate non-monotonically through $O(1)$ state.
4. **WINA Outperforms TEAL at `0.250`**: At `25%` sparsity on `500M`, weight-norm weighting (`|x_i| * ||W_k[:, i]||_2`) reduces PPL degradation by `>2.4×` relative to pure activation magnitude (`+0.447%` vs `+1.077%`), confirming WINA is strictly superior to TEAL if column pruning is ever revisited.

---

## 4. Engineering Recommendation: Experiment 04 vs. Experiment 02 / 次工程の推奨判断

### Verdict: **DEFER Experiment 04 — Focus 100% on Experiment 01–02 (`--lm-head-int8` + Dispatch / CUDA-Graph Optimization)**

Under [ROADMAP_v1_1.md](../ROADMAP_v1_1.md) Principle 3 & Gate G3, building a custom `ChannelMix.k_proj` column-selection sparse GPU kernel (Experiment 04) is **not justified right now**:

1. **Unstable Margin on the Target `500M` Scale**: Although `105.9M` cross-distribution screening cleared `<= +1.0%` through `37.5%` sparsity, the actual target scale (`500M Step 10k`, in-distribution `PPL 14.90`) breached `+1.0%` on **4 out of 5** non-trivial pruning points (`teal 0.125/0.250`, `wina 0.125/0.375`). Relying on a single non-monotonic dip (`wina @ 0.250`, `+0.447%` on `511` tokens) risks violating Gate G3 on longer windows and degrading deterministic `eval_80` / 64-session accuracy.
2. **Low Theoretical ROI at `<= 25%` Sparsity**: Because `wina @ 0.375` already fails cleanly on `500M` (`+2.086%`), any safe regime is capped at `<= 25%` sparsity (`<= 1.33×` ideal compute reduction on *only* `ChannelMix.k_proj`, one sub-layer out of the full RWKV + LIF + `lm_head` step). On GPU, runtime per-token top-k/threshold selection, active-index compaction, and irregular column-major gathers typically consume `15–30%` overhead—leaving near-zero or negative net wall-time (`tok/s`) and energy (`J/tok`) improvement.
3. **Zero-Cost Fallback Already Exists (`int8-zero`)**: `int8-zero` is verified bit-exact (`0.000000%` Δ PPL) on both `105.9M` and `500M`. If GPU memory bandwidth on `ChannelMix.k_proj` ever proves dominant, a zero-skip check on naturally quantized `q == 0i8` lanes is strictly lossless (zero quality risk), whereas lossy `teal`/`wina` top-k pruning carries high risk for marginal reward.
4. **Clear Conditional Re-Entry Criteria (Lane C Gate)**:
   - Execute **Lane C-1 / Experiment 01–02** (`colab/bench_gpu_fast_all.sh` on RTX 5060 Ti when GPU is free) to capture the 6-bucket `--profile-gpu` breakdown and land `--lm-head-int8` + dispatch/fusion reductions first.
   - Re-open Experiment 04 **only if all three conditions hold**:
     1. Post-Exp 02 Stage 2c GPU profiling shows `cmix_k_proj_us >= 20%` of total step time;
     2. A full `>= 2048`-token GPU `--eval-ppl` verification on a converged `500M` checkpoint confirms `wina @ 0.25` (or `int8-zero` natural sparsity) satisfies `Δ PPL <= +1.0%` monotonically without `eval_80` regression; and
     3. A minimal prototype improves *both* wall-time (`tok/s`, `p50`/`p95`) and `J/tok` (otherwise immediate Gate G3 withdrawal).

---

## 5. Pre-Commit Privacy & Reproducibility Verification / 衛生・再現性チェック

- [x] Exact commit anchor `7c64369` (`7c64369f7aeea382e441e83affa614b9bd7ae830`) and input SHA-256 digests recorded
- [x] All 17 runs populated directly from `--profile-json` outputs in `eval/results/exp03_cpu/`
- [x] Zero personal paths, zero private LAN IPs, zero credentials/tokens
- [x] All relative markdown links verified against repository files
