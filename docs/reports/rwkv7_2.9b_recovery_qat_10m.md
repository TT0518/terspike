# RWKV-7 2.9B → TerSpike (`SNNP0003`) 10M-Token Recovery QAT + Logit-KD Report

- **Date**: 2027-01-01
- **Source Model**: `BlinkDL/rwkv7-g1` — `rwkv7-g1m-2.9b-20261130-ctx65536.pth` (`L=32`, `D=2560`, `D_ffn=10240`, `H=40×64`, World vocab `V=65,536`, `5.49 GiB` BF16 `.safetensors`)
- **Trainer & Commit**: `fd7b6c6` — [scripts/rwkv7_recovery_qat_kd.py](../../scripts/rwkv7_recovery_qat_kd.py) + [colab/terspike_rwkv7_recovery_qat.ipynb](../../colab/terspike_rwkv7_recovery_qat.ipynb)
- **Previous Baseline**: [rwkv7_2.9b_ptq_diagnostic.md](rwkv7_2.9b_ptq_diagnostic.md) (Zero-Shot PTQ ceiling: `val_ppl = 1,156`–`55,390`)
- **Training Hardware**: Google Colab NVIDIA L4 (`22.03 GiB` usable VRAM), `497.9 min` (`8.30 h`), Peak VRAM **`19.81 GiB / 22.03 GiB`** (zero OOM)
- **Local Inference Hardware**: Windows CPU (`8` threads, pure Rust `snn-cli infer-rwkv7 --features cpu --release`, zero GPU)

---

## 1. Executive Summary

This overnight **620-step (`10.16M`-token)** Recovery QAT + Teacher Logit Knowledge Distillation (Logit-KD) run validated that a pretrained dense BF16 **RWKV-7 2.9B** model can be recovered into a **1.58-bit per-row ternary FFN + symmetric INT8 TimeMix `SNNP0003`** checkpoint on a single **24 GB L4 GPU** with zero OOM and dramatic quality recovery:

1. **`2,469×` Perplexity Recovery in 10.16M Tokens (Still Decreasing Monotonically)**:
   - Hard ternary validation perplexity dropped from **`55,389.59`** at Step 0 (`5,648×` Teacher) down to **`22.44`** at Step 620 vs Teacher **`9.81`** (`2.29×` Teacher, `+0.828 nats`), with training CE converging to **`1.6772`** vs Teacher **`1.5674`** (`+0.110 nats` gap).
   - Every single validation checkpoint from Step 62 (`36.15`) to Step 620 (`22.44`) improved monotonically, confirming the model has **not yet plateaued** at 10M tokens.
2. **High Sparsity & Compact Pure-CPU Deployment (`1.89 GiB`, `4.0%–5.0%` Effective Ops)**:
   - Exported `best_student.snnp` (`SNNP0003`): **`1,889.40 MiB`** (`1,981,182,656` bytes, **`2.98×`** smaller than the `5.49 GiB` BF16 source) with **`O(1)` recurrent state** (`20.6 MiB` FP32 / `10.3 MiB` FP16).
   - FFN activation fire rate dropped from `27.43%` (Step 0) to **`6.40%`** train / **`6.61%`** val alongside **`w_zero = 31.84%`**, yielding **`eff_ops = 4.0%–5.0%`** (down to **`3.88%`** during Rust code generation).
3. **Single-L4 24GB Engineering Breakthrough (`fd7b6c6`)**:
   - Combining a **fused Triton WKV7 SRAM kernel** (verified forward parity **`y_diff = 2.86e-06`**), **step-batched `layer-stream` Teacher** (pinned-RAM FFN streaming amortized across all 16 microbatches per step), **pure-PyTorch 128-element blockwise 8-bit AdamW** (`1,677.72M` trainable FFN params), and **chunked 65k-vocab KL+CE backward** sustained **`375–384 tok/s`** at **`19.81 GiB / 22.03 GiB`** peak VRAM for `497.9 min`.
4. **Coherent Pure-CPU Rust & Japanese Generation + Actionable Stage 2 Diagnosis**:
   - Adding Keskar repetition penalty, RWKV-style additive presence/frequency penalties, and `top-p` / `min-p` sampling to [crates/snn-cli/src/convert_rwkv7.rs](../../crates/snn-cli/src/convert_rwkv7.rs) enabled clean pure-CPU generation at **`3.39–3.75 tok/s`** on 8 threads — including syntactically valid Rust (`fn is_prime(n: u64) -> bool` at **`3.75 tok/s`**, **`eff_ops = 3.88%`**) and coherent Japanese ownership prose.
   - Japanese math / `<think>` turns still exhibit repetition loops because of (a) the remaining `22.44` vs `9.81` PPL gap and (b) **0% chat/Q&A (`User: ... Assistant: ...`) coverage** in the 10M raw-text corpus. Section 5 details the concrete Stage 2 recipe to reach **`val_ppl = 11–14`**.

---

## 2. Training Configuration & System Telemetry

| Parameter | Verified Value |
| :--- | :--- |
| **Base Checkpoint** | `BlinkDL/rwkv7-g1` (`rwkv7-g1m-2.9b-20261130-ctx65536.pth`) |
| **Architecture** | `L=32`, `D=2560`, `D_ffn=10240`, `H=40×64`, `V=65,536` |
| **Quantization Scope** | All 32 FFN blocks (`ffn.key`, `ffn.value`) 1.58-bit per-row ternary (`keep_ffn_int8_layers=[]`); `att.{r,k,v,o}`, `emb`, `head` symmetric per-row INT8 |
| **Activation & Transform** | `spike_mode = relu2`, `hadamard_block_size = 128` |
| **Trainable Parameters** | `1,677.72M` (all 64 FFN matrices in FP32 master + blockwise 8-bit AdamW) |
| **WKV7 Kernel** | Fused Triton WKV7 SRAM forward/backward (`y_diff = 2.86e-06`) |
| **Teacher Mode** | Step-batched `layer-stream` (frozen BF16 backbone shared in VRAM; Teacher FFN streamed from pinned host RAM) |
| **Batch & Sequence** | `bs=2`, `ga=16`, `seq=512` → **`16,384 tok/step`** |
| **Total Budget** | **`620 steps`** = **`10,158,080` tokens (`10.16M`)** |
| **Schedules** | `lr`: 5% linear warmup (`31` steps) → peak `2.0e-4` → cosine decay to `2.0e-5`; `lam_w`: progressive STE ramp `0 → 1` over `49` steps (`~8%`) |
| **Loss Function** | `0.7 × KL(p_teacher ‖ p_student; T=2.0) + 0.3 × CE(y, logits_student)` (chunked over `128` tokens) |
| **Recovery Corpus** | Anti-Wikipedia raw text (`SNNT0002` World `u16`): 45% JA (`fineweb-2-edu-japanese`), 30% Rust (`the-stack-rust-clean`), 15% Math (`finemath-4plus`), 10% EN (`fineweb-edu`); **0% chat format** |
| **Throughput & Wall Time** | **`375–384 tok/s`** steady-state (`360–365 tok/s` during `lam_w` ramp), **`497.9 min`** total |
| **Peak VRAM** | **`19.81 GiB / 22.03 GiB`** (`18.90 GiB` at step 1, flat `19.81 GiB` from step 15–620) |
| **Exported Artifact** | `best_student.snnp` / `final_student.snnp` = **`1,889.40 MiB`** (`SNNP0003`, `2.98×` compression) |

---

## 3. Full Recovery Trajectory (`Step 0 → Step 620`)

Every validation milestone from `metrics.jsonl` and `run.log` (evaluated at hard `lam_w = 1.0` against the fixed frozen Teacher **`val_teacher_loss = 2.2831`**, **`val_teacher_ppl = 9.81`**):

| Step | Tokens | `lam_w` | LR | `train_loss` | `train_kd` | `train_ce` (`T_ce`) | `train_fire` | `w_zero` | `val_loss` | **`val_ppl`** (`vs T`) | `val_kd` | `val_fire` |
| ---: | ---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **0** | `0` | `1.00` | — | — | — | — | — | — | `10.9221` | **`55,389.59`** (`5,648×`) | — | `27.43%` |
| 1 | `0.02M` | `0.02` | `6.45e-6` | `0.4686` | `0.0111` | `1.5360` (`1.5348`) | `11.81%` | `31.35%` | — | — | — | — |
| 45 | `0.74M` | `0.92` | `2.00e-4` | `1.9990` | `1.7281` | `2.6310` (`1.6578`) | `8.99%` | `31.41%` | — | — | — | — |
| **62** | `1.02M` | `1.00` | `1.99e-4` | `2.0359` | `1.8269` | `2.5236` (`1.4910`) | `9.02%` | `31.46%` | `3.5876` | **`36.15`** (`3.69×`) | `2.0575` | `9.35%` |
| **124** | `2.03M` | `1.00` | `1.89e-4` | `1.8090` | `1.5389` | `2.4393` (`1.5741`) | `7.34%` | `31.57%` | `3.5816` | **`35.93`** (`3.66×`) | `1.9186` | `7.67%` |
| **186** | `3.05M` | `1.00` | `1.71e-4` | `1.5672` | `1.3324` | `2.1149` (`1.5063`) | `6.51%` | `31.67%` | `3.5382` | **`34.40`** (`3.51×`) | `1.8017` | `6.85%` |
| **248** | `4.06M` | `1.00` | `1.47e-4` | `1.4635` | `1.0637` | `2.3966` (`1.8294`) | `6.28%` | `31.73%` | `3.4324` | **`30.95`** (`3.16×`) | `1.7316` | `6.39%` |
| **310** | `5.08M` | `1.00` | `1.18e-4` | `1.3026` | `1.0291` | `1.9406` (`1.5128`) | `6.01%` | `31.78%` | `3.3786` | **`29.33`** (`2.99×`) | `1.6201` | `6.27%` |
| **372** | `6.09M` | `1.00` | `8.84e-5` | `1.2720` | `1.0466` | `1.7978` (`1.4311`) | `5.96%` | `31.81%` | `3.3235` | **`27.76`** (`2.83×`) | `1.5641` | `6.29%` |
| **434** | `7.11M` | `1.00` | `6.12e-5` | `1.3109` | `0.9944` | `2.0494` (`1.6508`) | `6.06%` | `31.82%` | `3.2335` | **`25.37`** (`2.59×`) | `1.4405` | `6.34%` |
| **496** | `8.13M` | `1.00` | `3.93e-5` | `1.0606` | `0.7306` | `1.8305` (`1.6707`) | `6.32%` | `31.83%` | `3.1778` | **`23.99`** (`2.45×`) | `1.3715` | `6.42%` |
| **558** | `9.14M` | `1.00` | `2.50e-5` | `1.0549` | `0.7379` | `1.7946` (`1.6505`) | `6.35%` | `31.84%` | `3.1378` | **`23.05`** (`2.35×`) | `1.3211` | `6.51%` |
| **620** | **`10.16M`** | **`1.00`** | `2.00e-5` | **`0.9824`** | **`0.6846`** | **`1.6772`** (`1.5674`) | **`6.40%`** | **`31.84%`** | **`3.1107`** | **`22.44`** (**`2.29×`**) | **`1.2894`** | **`6.61%`** |

### Key Trajectory Observations
- **Progressive `lam_w` Ramp Prevented Collapse**: At Step 1 (`lam_w = 0.02`), the Hadamard-128 rotated student matched the Teacher (`ce = 1.5360` vs `T_ce = 1.5348`, `kd = 0.0111`). By Step 62 (`1.02M` tokens, first eval at hard `lam_w = 1.00`), `val_ppl` had already collapsed from `55,389.59` to `36.15` (**`1,532×`** recovery in the first 1M tokens).
- **Spontaneous Activation Sparsification**: Without any explicit L1 fire-rate penalty (`lam_spike = 0.0`), `val_fire` dropped naturally from `27.43%` (noisy pre-recovery activations) to **`6.27%–6.61%`** as per-row ternary scales and STE weights re-aligned to the `ReLU^2` manifold. Combined with `w_zero = 31.84%`, effective non-zero ternary FFN operations (`fire × (1 - w_zero)`) settled into **`4.0%–5.0%`**.
- **Healthy Un-Plateaud Slope**: Validation KD loss fell steadily across every interval (`2.058 → 1.919 → 1.802 → 1.732 → 1.620 → 1.564 → 1.441 → 1.372 → 1.321 → 1.289`), and even during the low-LR tail (Steps 496 → 620), `val_ppl` dropped another `-1.55` points (`23.99 → 22.44`).

---

## 4. Generation Quality & Pure-CPU `infer-rwkv7` Evaluation

### 4.1 Colab Cell 7 Greedy Decode (`--temperature 0.0 --seed 42 --max-tokens 96`)
Immediately after Step 620 export, `best_student.snnp` (`1,889.40 MiB`) was run through the compiled Rust `snn-cli infer-rwkv7` binary under pure greedy decoding (`--temperature 0.0`, no repetition/presence penalties):
- **Major Qualitative Leap vs Zero-Shot PTQ**: Whereas zero-shot PTQ (`PPL 1,156`) emitted broken punctuation/colon loops (`"（くら）：\n（）：\n：：..."`), the 10M-token QAT student immediately produced valid target-script Japanese sentences and structured Rust syntax.
- **Greedy Degeneration Mode**: Without repetition/presence penalties, greedy `argmax` on a `PPL 22.44` model remained susceptible to short phrase loops on open-ended Japanese Q&A and multi-step arithmetic prompts.

### 4.2 Local Windows CPU `infer-rwkv7` with Sampling Penalties (`8` Threads, Pure CPU)
To support standard RWKV inference dynamics natively in Rust without external crates, [crates/snn-cli/src/convert_rwkv7.rs](../../crates/snn-cli/src/convert_rwkv7.rs) was extended with `--repetition-penalty` (alias `--rep-penalty`), `--presence-penalty`, `--frequency-penalty`, `--penalty-window`, `--top-p`, and `--min-p`. Evaluating `best_student.snnp` locally on Windows CPU (`8` threads, zero GPU):

| Prompt Domain | Decode Speed (`8` threads) | Effective FFN Ops | Observed Behavior |
| :--- | :---: | :---: | :--- |
| **Rust Code (`en_code`)** | **`3.75 tok/s`** | **`3.88%`** | Generated clean, syntactically valid Rust `fn is_prime(n: u64) -> bool` with proper control flow and types. |
| **Japanese Ownership (`ja_rust`)** | **`3.39–3.75 tok/s`** | **`4.0%–5.0%`** | Produced coherent Japanese prose explaining Rust's ownership concepts when decoded with repetition/presence penalties and `top-p`. |
| **Japanese Math & `<think>` (`ja_math`)** | **`3.39–3.75 tok/s`** | **`4.0%–5.0%`** | Still loops or loses arithmetic state inside `<think>` / `User: ... Assistant:` Japanese math derivations. |

### 4.3 Diagnostic: Why Japanese Math / `<think>` Still Loops
Two orthogonal factors explain the gap between strong Rust/prose fluency and unstable Japanese math Q&A:

1. **Unfinished Recovery at `10.16M` Tokens (`val_ppl = 22.44` vs `9.81`)**:
   - Multi-step arithmetic and `<think>` chains are sensitive to small logit perturbations; at `val_ppl = 22.44` (`+0.83 nats` above the BF16 Teacher), minor token errors compound into repetitive reasoning traces.
   - Because all 32 layers were quantized (`keep_ffn_int8_layers=[]`), early outlier amplification in `blocks.0` (which exhibited the lowest cosine similarity `0.695` in the [PTQ diagnostic](rwkv7_2.9b_ptq_diagnostic.md)) propagates through all 31 downstream blocks.
2. **Distribution Mismatch — `0%` Chat / `<think>` Format in the 10M Corpus**:
   - The Stage 1 corpus (`45%` JA web prose + `30%` Rust + `15%` English-heavy FineMath + `10%` EN web) contained **0% `User: ... Assistant:` dialogue or `<think>...</think>` reasoning trajectories**.
   - `rwkv7-g1m-2.9b` is a post-trained reasoning model whose instruction-following and `<think>` state transitions rely on narrow post-training circuits. Running 620 steps of ternary STE updates solely on raw pretraining prose gradually erodes those formatting pathways while preserving raw code and expository prose.

---

## 5. Stage 2 Scaling Recipe (`val_ppl: 22.44 → 11–14`)

To push **RWKV-7 2.9B → TerSpike (`SNNP0003`)** from `val_ppl = 22.44` down to production **`val_ppl = 11–14`** (and unlock clean Japanese Q&A, math reasoning, and `eval/eval_80.jsonl` readiness):

1. **Scale Token Budget to `30M–50M` Tokens on A100 (40/80 GB)**:
   - Run **`--steps 1850`–`3050`** (`30.3M–50.0M` tokens at `16,384 tok/step`).
   - On **A100 40/80 GB**, `scripts/rwkv7_recovery_qat_kd.py` automatically switches to `teacher_mode=online` (eliminating pinned-RAM layer-streaming overhead) with `bs=4, ga=8` (80 GB) or `bs=2, ga=16` (40 GB), delivering substantially higher throughput than L4 24GB.
2. **Protect Early Outlier FFN Layer (`--keep-ffn-int8-layers 0`)**:
   - Keep `blocks.0.ffn.{key,value}` in symmetric per-row INT8 (`~37 MiB` size delta → `~1.93 GiB` total `.snnp`, negligible CPU speed impact) so `L00` does not inject irreversible ternary quantization error into layers `1..31`.
3. **Mix `10–15%` Japanese Q&A & Math (`User: ... Assistant:` / `<think>`) into Logit-KD Data**:
   - Retain the core `85–90%` anti-Wikipedia JA/Rust/Math/EN mix, and blend **`10–15%` formatted Japanese Q&A + step-by-step arithmetic** (`User: ...\n\nAssistant: ...`).
   - Under `kd_alpha = 0.7, kd_temp = 2.0`, the frozen `rwkv7-g1m-2.9b` Teacher directly distills its exact chat, `<think>`, and Japanese arithmetic logit distributions back into the 1.58-bit student without requiring a separate SFT stage.
4. **Reference Stage 2 Launch Command**:
   ```bash
   python3 -u scripts/rwkv7_recovery_qat_kd.py \
     --init-safetensors <path-to-rwkv7_2.9b.safetensors> \
     --train-data <path-to-mixed_50m_with_15pct_ja_qa.bin> \
     --val-data <path-to-val.bin> \
     --vocab <path-to-rwkv_vocab_v20230424.txt> \
     --out-dir <out-dir> \
     --steps 3050 \
     --lr 1.5e-4 \
     --lambda-warmup-ratio 0.10 \
     --kd-alpha 0.7 \
     --kd-temp 2.0 \
     --spike-mode relu2 \
     --hadamard-block-size 128 \
     --keep-ffn-int8-layers 0 \
     --resume
   ```
5. **Recommended Pure-CPU Decode Flags (`snn-cli infer-rwkv7`)**:
   ```bash
   snn-cli infer-rwkv7 \
     --snnp <path-to-best_student.snnp> \
     --vocab <path-to-rwkv_vocab_v20230424.txt> \
     --prompt "User: Rustの所有権とは何ですか？簡潔に説明してください。\n\nAssistant:" \
     --max-tokens 160 \
     --temperature 0.7 \
     --top-p 0.7 \
     --repetition-penalty 1.15 \
     --presence-penalty 0.3 \
     --frequency-penalty 0.3 \
     --threads 8
   ```
   Upload recovered checkpoints to Private Hugging Face (`<your-org>/terspike-v2-rwkv7-2.9b-qat-snnp`) via Cell 8 rather than committing binary `.snnp` files to Git.
