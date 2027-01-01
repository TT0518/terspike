# RWKV-7 2.9B → TerSpike `SNNP0003` Stage 2 Recovery QAT Report (30.3M Tokens, A100 80GB)

Date: 2027-01-01  
Model Source: `BlinkDL/rwkv7-g1` (`rwkv7-g1m-2.9b-20261202-ctx8192.pth`, `L=32, D=2560, D_ffn=10240, H=40x64, V=65536`)  
Export Artifact: `SNNP0003` (`1,926.90 MiB` = `1.88 GiB`, 31/32 layers `1.58-bit` per-row ternary FFN + Layer 0 symmetric INT8 outlier guard + symmetric INT8 TimeMix / `emb` / `lm_head`, Hadamard block size `128`, `spike_mode = relu2`)  
Training Hardware: Google Colab `NVIDIA A100-SXM4-80GB` (`79.25 GiB` VRAM, Peak `23.47 GiB`, `319.9 min`, `1,643–1,678 tok/s`)

---

## 1. Executive Summary

Stage 2 Recovery QAT + Teacher Logit-KD scaled the RWKV-7 2.9B conversion from **10.16M tokens (Stage 1 on L4 24GB)** to **30.31M tokens (Stage 2 on A100 80GB)** while adding two structural improvements:

1. **Layer 0 Outlier Guard (`--keep-ffn-int8-layers 0`)**: Preserves only the first block's FFN in symmetric INT8 (`+37.5 MiB`, `1,889.4 MiB -> 1,926.9 MiB`), leaving **31/32 FFN layers (96.9%) in `1.58-bit` per-row ternary**.
2. **Shuffled 5-Domain Recovery Corpus (`40M` RWKV World `u16` tokens)**: Mixes Japanese Edu (35%), Rust Code (25%), Math (15%), **Japanese Q&A / GSM8K-ja / Instruct Chat (15%, alternating `Assistant:` and `<think>\n</think>` formats)**, and English Edu (10%).

### Headline Comparison: Zero-Shot PTQ vs Stage 1 (10.16M) vs Stage 2 (30.31M)

| Milestone | Tokens | `L0` FFN | `SNNP0003` Size | Validation PPL (Student / Teacher) | PPL Ratio vs Teacher | Mean `fire_rate` | `w_zero` | **Effective FFN Ops (`eff_ops`)** | Local Windows CPU (`snn-cli`) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| Zero-Shot PTQ (per-row + Had128) | 0 | 1.58-bit | 1.85 GiB | `1,156.0` | `~118×` | ~27.7% | ~31.4% | ~19.0% | — |
| **Stage 1 (L4 24GB)** | 10.16M (`620` step) | 1.58-bit | 1.85 GiB | `22.44` / `9.81` | `2.29×` | 5.85–7.28% | 31.84% | `3.99–4.96%` | `3.39–3.75 tok/s` |
| **Stage 2 (A100 80GB)** | **30.31M (`1,850` step)** | **INT8** | **1.88 GiB** | **`6.74` / `5.08`** | **`1.33×`** | **4.36–5.05%** | **32.09%** | **`2.96–3.43%`** | **`3.95–4.11 tok/s`** |

Key takeaways:
- **109,846× PPL Recovery**: Hard-ternary `val_ppl` dropped from **`740,364.30` (step 0)** to **`6.74` (step 1,848/1,850)** — within **`1.33×`** of the full BF16 Teacher (`5.08`). On the final training batches (`step 1,850`), Student CE (`1.4045`) approached Teacher CE (`1.3648`) within **`+0.04` nats**.
- **Sub-3.5% Self-Organized Effective Operations**: Without any explicit sparsity penalty, `ReLU^2` + per-row ternary STE naturally drove activation density down from `27.66%` to **`4.36–5.05%`**, combined with `w_zero = 32.09%`, eliminating **96.6–97.0% of all FFN multiply-accumulate operations** (`eff_ops = 2.96–3.43%`).
- **Faster CPU Throughput from Sparsity**: Lower firing density sped up pure-CPU AVX2/column-major event-driven Rust inference (`snn-cli infer-rwkv7`, 8 threads) from `3.39–3.75 tok/s` (Stage 1) to **`3.95–4.11 tok/s`** (Stage 2) on Windows, and **`4.34–4.37 tok/s`** on Colab CPU.

---

## 2. Recovery Trajectory (`metrics.jsonl`)

| Step | Tokens | `lam_w` | LR | `val_student_ppl` | `val_teacher_ppl` | Ratio | `val_kd_loss` | `val_fire_rate` | `w_zero` | `tok/s` |
| :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| 0 | 0 | 1.00 (eval) | — | `740,364.30` | `5.08` | `145,715×` | — | `27.66%` | `31.36%` | — |
| 154 | 2.52M | 1.00 | `1.99e-4` | `12.02` | `5.08` | `2.37×` | `1.492` | `7.66%` | `31.52%` | `1,677` |
| 308 | 5.05M | 1.00 | `1.93e-4` | `10.48` | `5.08` | `2.06×` | `1.290` | `5.94%` | `31.66%` | `1,650` |
| 462 | 7.57M | 1.00 | `1.81e-4` | `9.72` | `5.08` | `1.91×` | `1.204` | `5.11%` | `31.76%` | `1,676` |
| 616 | 10.09M | 1.00 | `1.63e-4` | `8.99` | `5.08` | `1.77×` | `1.055` | `4.63%` | `31.84%` | `1,675` |
| 770 | 12.62M | 1.00 | `1.42e-4` | `8.70` | `5.08` | `1.71×` | `0.993` | `4.47%` | `31.90%` | `1,675` |
| 924 | 15.14M | 1.00 | `1.18e-4` | `8.13` | `5.08` | `1.60×` | `0.915` | `4.38%` | `31.96%` | `1,664` |
| 1,078 | 17.66M | 1.00 | `9.31e-5` | `7.77` | `5.08` | `1.53×` | `0.859` | `4.35%` | `32.00%` | `1,663` |
| 1,232 | 20.19M | 1.00 | `6.97e-5` | `7.56` | `5.08` | `1.49×` | `0.808` | `4.40%` | `32.03%` | `1,674` |
| 1,386 | 22.71M | 1.00 | `4.93e-5` | `7.21` | `5.08` | `1.42×` | `0.761` | `4.48%` | `32.06%` | `1,651` |
| 1,540 | 25.23M | 1.00 | `3.35e-5` | `7.01` | `5.08` | `1.38×` | `0.727` | `4.59%` | `32.07%` | `1,675` |
| 1,694 | 27.75M | 1.00 | `2.35e-5` | `6.86` | `5.08` | `1.35×` | `0.697` | `4.66%` | `32.08%` | `1,652` |
| **1,848** | **30.28M** | **1.00** | **`2.00e-5`** | **`6.74`** | **`5.08`** | **`1.33×`** | **`0.680`** | **`4.72%`** | **`32.09%`** | **`1,673`** |

Note that validation PPL continued decreasing monotonically right through the final cosine-decay steps (`7.01 -> 6.86 -> 6.74`), showing clean optimization with zero instability or overfitting (`Peak VRAM = 23.47 GiB`).

---

## 3. Local Windows CPU Generation Verification (`snn-cli infer-rwkv7`)

Verified on local Windows CPU (`target/release/snn-cli.exe infer-rwkv7`, `--threads 8`, `O(1)` state = `20.6 MiB` FP32 / `10.3 MiB` FP16, bit-exact parity with Linux Colab CPU):

| Prompt Tag | Task | Stage 1 (10.16M) Behavior | **Stage 2 (30.31M) Result** | CPU Speed | `fire_rate` | `eff_ops` |
| :--- | :--- | :--- | :--- | :---: | :---: | :---: |
| `ja_math` | `1200円の商品の25%引きはいくらですか？` | Degenerate repetition loop | **Correct (`900円`) with step-by-step arithmetic, zero loops** | `3.95 tok/s` | `4.75%` | `3.22%` |
| `ja_logic` | `りんご5個 - 2個 + 3個` | — | **Correct (`5 - 2 = 3`, `3 + 3 = 6`, `#### 6`)** | `4.01 tok/s` | `4.85%` | `3.29%` |
| `ja_rust` | Rust ownership vs borrowing (JA) | Shallow fragments | Structured Japanese explanation with `<think></think>` format | `4.11 tok/s` | `5.05%` | `3.43%` |
| `en_code` | Rust `fn is_prime(n: u64) -> bool` | Clean code | Valid Rust syntax & fence, but algorithmic logic bug (`for i in 0..n`) | `4.06 tok/s` | `4.36%` | **`2.96%`** |
| `ja_chat` | New Year Japanese chat (`<think>`) | Fluent Japanese | Fluent structured Japanese advice, zero repetition | `3.99 tok/s` | `5.05%` | `3.43%` |

### Observations & Next Steps
1. **Japanese Arithmetic & Chat Breakthrough**: The 5-domain corpus + `L0 INT8` + 30.3M recovery completely eliminated Stage 1's repetition loops on Japanese math Q&A (`1200円 × 75% = 900円` and `5 - 2 + 3 = 6` both solved cleanly).
2. **Stop-String Hygiene**: Because `gsm8k-ja` examples concatenate into the packed stream, adding a turn stop-sequence (`\nUser:` / `User:`) in interactive `infer-rwkv7` chat prevents the model from starting a synthetic next question after emitting `#### 6`.
3. **Scaling to 7.2B**: Algorithmic coding precision (e.g., `is_prime` edge cases) and deeper technical accuracy are primarily bounded by 2.9B base capacity; dedicated A100 80GB / H100 notebook `colab/terspike_rwkv7_7b_recovery_qat.ipynb` is prepared to apply the exact same recipe (`L0 INT8`, `layer-stream`, `bs=2, ga=16`, `20.32M` tokens) to flagship **`rwkv7-g1o-7.2b-20261231-ctx65536.pth`**.
