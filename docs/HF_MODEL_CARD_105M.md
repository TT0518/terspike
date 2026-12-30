---
language:
  - ja
  - en
license: apache-2.0 # Customizable (workspace Cargo.toml is dual-licensed: MIT OR Apache-2.0)
library_name: burn
pipeline_tag: text-generation
tags:
  - snn
  - spiking-neural-network
  - rwkv
  - bitnet
  - 1.58-bit
  - ternary
  - multiplication-free
  - rust
  - cubecl
model-index:
  - name: TerSpike-v2-105M
    results:
      - task:
          type: text-generation
          name: Language Modeling (3-Domain JA / Code / Reasoning)
        dataset:
          name: TerSpike v2 Pretrain Validation Split (BPE-16k)
          type: custom
        metrics:
          - name: Validation Perplexity (Step 40k Base, 328M tok)
            type: perplexity
            value: 12.35
          - name: Validation Perplexity (1.64B CPT Best @ Step 111k)
            type: perplexity
            value: 15.42
          - name: Validation Perplexity (1.64B CPT Final @ Step 160k)
            type: perplexity
            value: 15.87
          - name: Validation Perplexity (SFT v3 Final @ Step 3k)
            type: perplexity
            value: 4.78
      - task:
          type: text-generation
          name: TerSpike v2 Automated Eval Suite (scripts/eval_benchmark.py)
        dataset:
          name: TerSpike v2 4-Suite Benchmark (Rust / Math-Logic / JA Fluency / Distant Recall, 45 tasks)
          type: custom
        metrics:
          - name: Rust Compile Pass Rate (%)
            type: accuracy
            value: 41.7
          - name: Rust Unit Test Pass Rate (%)
            type: accuracy
            value: 0.0
          - name: Rust C-Syntax Leak Rate (%)
            type: custom
            value: 0.0
          - name: JA/EN Math & Logic CoT Accuracy (%)
            type: accuracy
            value: 0.0
          - name: Math Think-Tag Format Compliance (%)
            type: accuracy
            value: 93.8
          - name: JA Natural Fluency Pass Rate (%)
            type: accuracy
            value: 62.5
          - name: JA Non-List-Drift Rate (%)
            type: accuracy
            value: 100.0
          - name: Distant Recall (100 / 250 / 450 tok) (%)
            type: accuracy
            value: 0.0
      - task:
          type: text-generation
          name: TerSpike v2 Golden Eval 80 (eval/run_eval_80.py --no-llm-judge)
        dataset:
          name: Golden Eval 80 (rust / math_logic / harness_memory / ja_quality)
          type: custom
        metrics:
          - name: Rust Unit Test Pass (0/25) (%)
            type: accuracy
            value: 0.0
          - name: Math & Logic Exact Match (0/20) (%)
            type: accuracy
            value: 0.0
          - name: Harness & Memory Protocol (0/20) (%)
            type: accuracy
            value: 0.0
          - name: JA Quality Mechanical Gate Pass (2/15 PENDING Mac Studio LLM Judge) (%)
            type: custom
            value: 13.3
          - name: C/C++ Contamination Rate (%)
            type: custom
            value: 0.0
          - name: Repetition Loop Rate (%)
            type: custom
            value: 23.75
---

# TerSpike v2 (105.9M) — Spiking-RWKV × BitNet b1.58

**Zero-Distillation, Multiplication-Free Spiking Language Model in Pure Rust (`Burn 0.22.1` + `CubeCL 0.11.4`)**  
**蒸留なし・ゼロから学習した完全乗算レス Spiking-RWKV × BitNet b1.58 言語モデル（105.9M）**

> [!NOTE]
> **Release Status / 公開ステータス**:
> - **English Abstract**: This model card and technical report documents **TerSpike v2 (105.9M)**, a zero-distillation, multiplication-free Spiking-RWKV × BitNet b1.58 language model (`92.0M` ternary parameters = `86.9%`, `SNNP0002` packed inference, $O(1)$ recurrent state `288 KiB`, trained from scratch in pure Rust with Burn 0.22.1 + CubeCL 0.11.4). All reported metrics—Step 40k pretraining baseline (`Val PPL 12.35`, `eff_ops ~4.0%`), BF16 mixed-precision A/B verification, 1.64B-token CPT (`--anchored-decay --bf16`) + 3,000-step SFT v3, `--diagnose-decay` half-life diagnostics, 45-task `scripts/eval_benchmark.py`, 80-task `Golden Eval 80` (`--no-llm-judge`), and 7B-class BitPlane GEMV / 64k $O(1)$ benchmarks—are hardware-verified measurements on NVIDIA RTX 5060 Ti 16 GB.
> - **日本語**: 本ドキュメントは **TerSpike v2 (105.9M)** の Hugging Face Model Card 兼テクニカルレポートです。Step 40k ベースライン、BF16 Mixed Precision A/B 実測、**1.64B 累計トークン継続事前学習（CPT, `--anchored-decay` + `--bf16`）＋ 3,000 ステップ脱テンプレート化 SFT v3**、全チェックポイントの `--diagnose-decay` 長期記憶診断、`scripts/eval_benchmark.py`（45 問）、`Golden Eval 80`（80 問、`--no-llm-judge`）、および 7B 級 BitPlane GEMV / 64k $O(1)$ ベンチマークはすべて実機（NVIDIA RTX 5060 Ti 16 GB）で計測済みの確定実測値です（`Golden Eval 80` の `ja_quality` 機械ゲート通過 2 問のみ、ローカル Mac Studio での `--rejudge-only` LLM ジャッジ待ち）。

---

## 1. Model Overview & Key Highlights / モデル概要とハイライト

**TerSpike v2 (105.9M)** は、FP32 教師モデルからの知識蒸留を一切行わず、**Surrogate Gradient（FastSigmoid STE）** と **BitNet b1.58 AbsMean QAT + STE** によりゼロから事前学習された、**完全乗算レス推論（BitPlane `AND + POPCNT`）** 対応の日英・コード・論理推論向けスパイク言語モデルです。単一の Rust ワークスペース（`Burn 0.22.1` + `CubeCL 0.11.4`）で学習・量子化・パック化・推論・検証ハーネスまでを一貫実装しています。

### Key Highlights / 主な技術的特徴

- **Zero-Distillation From-Scratch SNN × 1.58-bit QAT**:
  - 総パラメータ数 **`105,878,016`（105.9M）** のうち **`92,012,544`（92.0M = 86.9%）が $\{-1, 0, +1\}$ 3値重み**（`--bitlinear-all`: スパイク入力層に `BitLinear`、連続入力層に `Int8BitLinear` を適用）。
  - **Weight Tying（`--tie-embeddings`）** により埋め込み層と出力ヘッドを共有し、**12.58M パラメータ（FP32 換算 50.3 MB）** を削減。
- **Spiking-RWKV + ISN ($D=2$) + Dynamic & Fixed-Anchor Multiscale Decay**:
  - **Token-as-Time LIF（$T=1$/token）＋ Integer Spiking Neuron（ISN, $D=2$, Soft Reset）** により、発火スパース性と表現力のバランスを最適化。
  - **RWKV-6 風 LoRA 動的減衰（`rank=64`）** に加え、AdamW の Weight Decay による長期記憶チャネル崩壊を防ぐ **Fixed-Anchor Multiscale Decay（`--anchored-decay`）** を導入。
- **Ultra-Compact `SNNP0002` Footprint & Constant $O(1)$ Memory**:
  - 2-bit ビットプレーン格納形式 **`SNNP0002`** のモデルサイズは **75 MB（`78,465,024 B`）** — FP32 チェックポイント（**404 MB**）比で **5.40× 圧縮**（うち 3値重み全体はわずか **23.0 MB / `23,003,136 B`**）。
  - 推論時の再帰状態は **$O(1)$ 定数 = 288 KiB（`294,912 B`）**。コンテキスト長が 64k トークン以上に伸びてもメモリ使用量は一切増加せず、同次元 Transformer の 64k FP16 KV-Cache 比で **8,192× 省メモリ**。
- **Multiplication-Free Sparse Inference (`eff_ops` = 4.0%–6.6%)**:
  - スパイク発火率（Base ~6.0% → 1.64B CPT Final 9.11% → SFT v3 Final 10.38%）と 3値重みのゼロ率（~33.4% → **36.4%–36.7%**）の積である実質有効シナプス率 **`eff_ops` は Base 4.0% / 1.64B CPT 5.32%–5.77% / SFT v3 6.60%**（実推論プローブ `5.04%–6.42%`、**約 15–25× の演算削減**）。
  - 内積演算は 32 シナプス一括の 2-bit ビットプレーン **`AND + POPCNT`** に還元され（CUDA `__popc` / Metal `popcount` / CPU `POPCNT`）、浮動小数点乗算を一切使用しません。

### Model Specifications / アーキテクチャ仕様

| 項目 (Specification) | 値 (Value) |
| :--- | :--- |
| **Model Name** | `TerSpike-v2-105M` |
| **Architecture** | Spiking-RWKV × BitNet b1.58 (`--bitlinear-all`) |
| **Hidden Dimension (`d_model`)** | `768` |
| **Layers (`n_layers`)** | `12` |
| **FFN Multiplier (`ffn_mult`)** | `4` (`d_ffn = 3,072`) |
| **Vocabulary / Tokenizer** | `16,384` (Pure-Rust ByteLevel BPE `v2_bpe16k.json`, 0 `<unk>`, 10 control tokens) |
| **Total Parameters** | **`105,878,016`** (105.9M) |
| **Ternary Parameters ($\{-1, 0, +1\}$)** | **`92,012,544`** (92.0M / **86.9%**) |
| **Weight Tying** | Enabled (`--tie-embeddings`, saves 12.58M params / 50.3 MB FP32) |
| **Spiking Neuron** | Token-as-Time LIF, ISN $D=2$ (`--max-spike-level 2`), Soft Reset, FastSigmoid STE |
| **Time Decay** | RWKV-6 LoRA Dynamic Decay (`rank=64`) + Fixed-Anchor Multiscale Decay (`--anchored-decay`) |
| **Packed Format (`SNNP0002`) Size** | **75 MB** (`78,465,024 B`: **23.0 MB** 2-bit ternary + 55.5 MB dense) vs 404 MB FP32 (**5.40×**) |
| **$O(1)$ Recurrent State** | **288 KiB** (`294,912 B`, constant across 64k+ context) |
| **Effective Synaptic Ops (`eff_ops`)** | **4.0%–6.6%** (Base 4.0% / CPT 5.32%–5.77% / SFT v3 6.60%; ~15–25× op reduction, zero FP multiplies in BitPlane layers) |
| **Training Precision** | FP32 (0–62k steps) → Native BF16 Autocast + FP32 Master Weights & Scan Registers (62k–200k steps) |
| **Sequence Length (Train / Infer)** | Train `512` / Inference: Arbitrary ($O(1)$ streaming state) |
| **Framework / Runtime** | Rust (`edition 2024`) + Burn `0.22.1` + CubeCL `0.11.4` (`cpu`, `cuda`, `vulkan`, `metal`) |

---

## 2. Architecture & Mathematical Formulation / 数理設計

### 2.1 Token-as-Time LIF (ISN $D=2$) + FastSigmoid STE

トークン位置 $t$ を時間ステップ（$T=1$/token）として扱うことで、RNN と同等の計算量・メモリで BPTT 学習を行います。

$$V_t = \beta V_{t-1} + I_t, \qquad S_t = \text{clamp}\!\left(\left\lfloor \frac{V_t}{V_{\text{th}}} \right\rfloor,\ 0,\ D\right) \quad (D=2), \qquad V_t \leftarrow V_t - S_t V_{\text{th}}$$

逆伝播には FastSigmoid 代理勾配（STE）を適用し、CubeCL 融合カーネルにより `seq_len` ループ全体を GPU レジスタ内で完結させています。

### 2.2 Fixed-Anchor Multiscale Dynamic Decay (`--anchored-decay`)

チャネル $c \in [0, d_{\text{model}}-1]$ の基準対数マルチスケール減衰アンカー $w_c^{\text{base}} = -0.37 - 5.13 \cdot \frac{c}{d_{\text{model}} - 1}$（半減期 約 1〜170 トークン）に対し、学習パラメータを差分 $\Delta w_c$ として表現します。

$$w_{t,c} = \text{clamp}\!\Bigl(w_c^{\text{base}} + \Delta w_c + \bigl(\tanh(x_{w,t} W_1) W_2\bigr)_c,\ -8.0,\ 2.0\Bigr), \qquad \text{decay}_{t,c} = \exp\!\bigl(-\exp(w_{t,c})\bigr)$$

$$\text{state}_t = \text{decay}_t \odot \text{state}_{t-1} + \sigma(k_t) \odot v_t$$

- 従来の直接パラメータ化 $w_c$ では AdamW の Weight Decay が負の $w_c$ を $0$（短期記憶側）へ潰してしまう問題がありました。
- `--anchored-decay` では Weight Decay が $\Delta w_c \to 0$（＝全チャネルの初期マルチスケール分布への回帰）として働くため、長期減衰チャネルが構造的に保護されます。レガシーチェックポイントからは $\Delta w_c = w_c^{\text{loaded}} - w_c^{\text{base}}$ により **出力不連続ゼロ（$< 10^{-5}$）** でシームレスに移行できます。

### 2.3 BitNet b1.58 QAT & Multiplication-Free `AND + POPCNT`

学習時は FP32 潜在重み $W$ を AbsMean スケール $\gamma = \max(\text{mean}(|W|), 10^{-5})$ で 3値量子化 $W_q = \text{clamp}(\text{round}(W / \gamma), -1, +1)$ して STE 更新します。推論時は 32 入力チャネルを 1 つの `u32` ワードにビットパックした 2 枚のビットプレーン（`pos_masks`, `neg_masks` = **2 bit/weight**）を用い、浮動小数点乗算ゼロで内積を計算します。

```rust
acc += (spike_word & pos_masks[base + w]).count_ones() as i32;
acc -= (spike_word & neg_masks[base + w]).count_ones() as i32;
```

結合スパース性指標 $\rho_{\text{eff}} = r_{\text{spike}} \cdot (1 - r_{w=0})$ により、発火スパース性と重みゼロ率の相乗削減効果を定量監視しています。

---

## 3. Verified Engineering Results / 検証済みベンチマーク結果

すべての数値は **NVIDIA RTX 5060 Ti 16 GB（Blackwell `sm_120`, WSL2 Arch Linux CUDA / Windows Vulkan）** および CPU（`burn/flex`）での実測ログに基づきます。

### 3.1 Pretraining & Scaling Trajectory / 事前学習・スケーリング推移

| マイルストーン (Model / Stage) | パラメータ数 | 主な構成 | 累計トークン | Val Loss / **PPL** | Fire Rate | `w_zero` | `eff_ops` | `.snnp` サイズ (圧縮率) |
| :--- | ---: | :--- | ---: | ---: | ---: | ---: | ---: | :--- |
| **Phase 1 Baseline** | 3.30 M | 固定減衰・Dense・Byte (`vocab=256`, `ja.txt`) | 4.10 M | 1.5621 / — | 11.30% | 0.00% | 11.30% | — |
| **Phase 3B Full-BitNet** | 3.55 M | `--bitlinear-all` (96.0% 3値), Multiscale, Byte | 4.10 M | 1.5314 *(best)* | 9.62% | 31.85% | 6.55% | 1.36 MiB (**10.00×**) |
| **Phase 4B JA BPE Showcase** | 31.50 M | `d=512, L=8`, BPE-4k, Full-BitNet + ISN $D=2$ | 4.10 M | 5.1258 *(FT 5.0475)* | 7.30% | 31.33% | 5.01% | 22.68 MiB (**5.30×**) |
| **TerSpike v1 (63.8M Trial)** | 63.80 M | `d=640, L=10`, BPE-8k (`ja_wiki`), Full-BitNet + ISN $D=2$ | 16.38 M | 4.4167 / **82.82** | 4.59% | 32.05% | **3.12%** | 53 MB (**4.6×**) |
| **TerSpike v2 (105.9M) — Step 2k** | 105.88 M | `d=768, L=12`, BPE-16k, 3-Domain, LoRA `r=64`, Tied | 16.38 M | 4.1952 / **66.37** | 4.19% | 31.72% | **2.86%** | 75 MB (**5.40×**) |
| **TerSpike v2 (105.9M) — Step 24k** | 105.88 M | 同上（FP32, 蒸留なし） | 196.6 M | — / **19.90** | 6.04% | 33.40% | **4.02%** | 75 MB (**5.40×**) |
| **TerSpike v2 (105.9M) — Step 40k** | 105.88 M | 同上（Base Best チェックポイント） | 328.0 M | — / **12.35** | ~6.0% | ~33.4% | **~4.0%** | 75 MB (**5.40×**, 288 KiB state) |
| **TerSpike v2 (105.9M) — 1.64B CPT (Stage 1)** | **105.88 M** | Step 40k → +160k CPT (`--anchored-decay` + `--bf16`, `8,515 tok/s`) | **~1.64 B** | Best @111k `2.7356` / **15.42**<br>Final @160k `2.7645` / **15.87** *(train `2.4750`)* | 8.36% *(Best)*<br>9.11% *(Final)* | 36.42% *(Best)*<br>36.69% *(Final)* | **5.32%** *(Best)*<br>**5.77%** *(Final)* | 75 MB (`78,465,024 B` payload, **5.40×**, 288 KiB state) |
| **TerSpike v2 (105.9M) — SFT v3 (Stage 2)** | **105.88 M** | Stage 1 Best → 3,000-step SFT v3 (`sft_v3_balanced.jsonl`, `6,255.6 tok/s`) | **+24.58 M** *(SFT)* | Final & Best `1.5635` / **4.78** *(train `1.3067`)* | 10.38% | 36.40% | **6.60%** *(infer 5.04–6.42%)* | 75 MB (`78,465,024 B` payload / `78,544,981 B` file, **5.40×**, 288 KiB state) |

> **ISN 次数選定根拠（3.55M 比較実験）**: 同一条件での ISN アブレーションでは、$D=1$（Val `1.4993`, `eff_ops 7.62%`）→ **$D=2$（Best Val `1.4976`, `eff_ops 5.29%`）** → $D=4$（Val `1.5011`, `eff_ops 4.82%`）となり、精度とスパース性のバランスに最も優れる **$D=2$** を TerSpike v2 に採用しました。

---

### 3.2 BF16 Mixed Precision (Autocast + FP32 Scan Register Accumulation) — RTX 5060 Ti A/B 実測

Burn 0.22.1 + CubeCL 0.11.4 において、**FP32 マスター重み・AdamW・LayerNorm・AbsMean/AbsMax スケール・`time_decay_raw`・CrossEntropy を厳密に FP32 維持**（BitNet 特有の **Stuck Weights** を構造的に防止）しつつ、行列積および融合 LIF / Time-Decay Scan の VRAM I/O を **BF16** 化（カーネル内部の膜電位 $V_t$・FastSigmoid STE・指数再帰 $h_t = d_{\text{f32}} h_{t-1} + u_{\text{f32}}$ は **FP32 レジスタ累積** で実行し、`decay = 0.996–0.9985` の丸め崩壊を防止）しました。

以下は CPT Step 22,000 チェックポイント（`--anchored-decay`, `--seed 42`, `eff_batch=16 = 8,192 tok/step`）からの 20 ステップ実機 CUDA A/B 比較です。

| 構成 (`eff_batch=16`) | `train_loss` (22001 → 22020) | `val_loss` (`PPL`) | Fire Rate | `w_zero` | `eff_ops` | 定常スループット | Peak VRAM |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| **FP32 (`bs=4, ga=4`)** | `3.1461 -> 3.1895` | `3.3061` (`27.28`) | `6.88%` | `34.42%` | `4.51%` | `6,700.0 tok/s` *(1.00×)* | `11,659 MiB` (`11.39 GiB`) |
| **BF16 (`bs=4, ga=4`)** | `3.1456 -> 3.1880` *(Δ `-0.0015`)* | `3.3102` (`27.39`) | `6.92%` | **`34.42%` (`0.00%` diff)** | `4.54%` | `7,402.4 tok/s` (**+10.5%**) | **`8,786 MiB` (`8.58 GiB`, -24.6% / 約 -25% VRAM)** |
| **BF16 (`bs=8, ga=2`) ★採用** | `3.1456 -> 3.1880` *(Δ `-0.0015`)* | `3.2535` (`25.88`) | `6.86%` | **`34.42%` (`0.00%` diff)** | `4.50%` | **`8,550.5 tok/s` (+27.6% A/B) / 実運用定常 `8,635 tok/s` (+31% vs FP32 実効 ~6,500)** | `13,394 MiB` (`13.08 GiB`) |

- **数値等価性＆安定性**: NaN ゼロ、`w_zero` 差分 **0.00%**、`train_loss` 差分 **`-0.0015`**、FP32 チェックポイントからの `--resume --bf16` シームレス継続で CUDA BF16 テスト **95/95 パス**（`clippy -D warnings` 警告ゼロ）。
- **実効短縮効果**: BF16 の VRAM 約 25% 削減により `bs=8, ga=2` が 16 GB VRAM に収まり、138,000 残余ステップの所要時間を約 **10 時間短縮** しました。

---

### 3.3 `--anchored-decay` Long-Range Memory Recovery / 長期記憶減衰チャネルの回復

`snn-cli --diagnose-decay` による全 12 層 × 768 チャネル（計 9,216 チャネル）の `time_decay_raw` 半減期診断結果です。Step 40k（アンカーなし）から `--anchored-decay` を導入した 1.64B CPT（Step 160k 完了時点）および Stage 2 SFT v3（Step 3k 完了時点）において、長期記憶チャネルが構造的に維持・拡大されることが実証されました（Stage 2 `latest.safetensors` と `terspike_v2_115m_2b_sft.snnp` の診断値は全項目ビット完全一致）。

| 診断指標 (`--diagnose-decay`) | Step 40k（Un-anchored） | Step 64k（途中経過） | Stage 1 Best（111k CPT） | **Stage 1 Final（160k CPT）** | **Stage 2 Final（SFT v3 3k）** |
| :--- | ---: | ---: | ---: | ---: | ---: |
| **`mean_decay`** | `0.8332` | `0.8565` | `0.86221` | **`0.86362`** (`+0.0304`) | **`0.86237`** (`+0.0292`) |
| **Median Half-Life (`med_hl`)** | `5.91 tok` | `7.96 tok` | `8.64 tok` | **`8.82 tok`** (**1.49×**) | **`8.66 tok`** (**1.47×**) |
| **Max Half-Life (`max_hl`)** | `39.91 tok` | `71.60 tok` | `79.92 tok` | **`82.13 tok`** (**2.06×**) | **`79.15 tok`** (**1.98×**) |
| **Long-Range Share (`decay >= 0.95`, HL $\ge 13.5$ tok)** | `27.03%` | `37.02%` | `39.31%` (`3,623 ch`) | **`39.92%`** (`3,679 ch`, **`+12.89 pt`**) | **`39.36%`** (`3,627 ch`, **`+12.33 pt`**) |
| **`32–128 tok` Half-Life Band** | `317 ch` | `1,448 ch` | `1,710 ch` | **`1,771 ch`** (**5.59×**) | **`1,722 ch`** (**5.43×**) |
| **Ultra-Long Share (`decay >= 0.99`, HL $\ge 69$ tok)** | `0.00%` (`0 ch`) | Layer 9 で復活 | `1.25%` (`115 ch`, 11/12 層) | **`1.91%`** (`176 ch`, L1–L11 全 11 層) | **`1.29%`** (`119 ch`, L1–L11 全 11 層) |
| **Full Band Histogram (`<2 / 2-8 / 8-32 / 32-128 / >=128`)** | `— / — / — / 317 / 0` | `— / — / — / 1448 / 0` | `1539 / 2899 / 3068 / 1710 / 0` | **`1525 / 2864 / 3056 / 1771 / 0`** | **`1539 / 2893 / 3062 / 1722 / 0`** |

---

### 3.4 7B-Dimension BitPlane GEMV & 64k $O(1)$ Context Benchmarks / スケール＆長文脈ベンチマーク

#### A. Live CUDA 2-bit BitPlane GEMV（`snn-cli --bench-scale --bench-iters 100`, RTX 5060 Ti `sm_120`）

| 行列形状 (Matrix Shape) | 2-bit パック (MB) | FP32 (MB) | Spike `AND+POPCNT` (us) | Spike 実効 GOPS | `BitPlane-INT8` (us) | INT8 実効 GOPS |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: |
| `3M FFN (1024->256)` | 0.062 | 1.000 | 19.28 | 27.19 | 24.96 | 21.00 |
| `34M FFN (2048->512)` | 0.250 | 4.000 | 33.18 | 63.20 | 70.11 | 29.91 |
| `50M FFN (3072->768)` | 0.562 | 9.000 | 50.84 | 92.81 | 90.83 | 51.95 |
| `1B FFN (8192->2048)` | 4.000 | 64.000 | 60.73 | 552.51 | 210.57 | 159.35 |
| `3B FFN (10240->2560)` | 6.250 | 100.000 | 85.84 | 610.75 | 280.94 | 186.62 |
| **`7B FFN (16384->4096)`** | **16.000** | 256.000 | **111.83** | **1,200.21 (1.20 TOPS)** | **419.14** | **320.22** |
| **`7B Attn (4096->4096)`** | **4.000** | 64.000 | **41.68** | **805.00** | **108.24** | **309.99** |

#### B. 64k Long-Context $O(1)$ Recurrent State Streaming（`--bench-context`, `constant_o1=true`）

| トークン位置 (Context) | 3.55M Full-BitNet (CPU Packed) `tok/s` (`ms/tok`) | SNN $O(1)$ 状態サイズ | 同次元 Transformer FP16 KV-Cache | KV-Cache 削減倍率 |
| ---: | ---: | ---: | ---: | ---: |
| 1,024 | 322.0 (`3.1056`) | **32,768 B (32 KiB)** | 4.000 MB | 128× |
| 4,096 | 269.0 (`3.7173`) | **32,768 B (32 KiB)** | 16.000 MB | 512× |
| 16,384 | 286.6 (`3.4893`) | **32,768 B (32 KiB)** | 64.000 MB | 2,048× |
| 32,768 | 275.3 (`3.6320`) | **32,768 B (32 KiB)** | 128.000 MB | 4,096× |
| **65,536 (64k)** | **281.6 (`3.5512`)** | **32,768 B (32 KiB)** | **256.000 MB** | **8,192×** |

- **31.5M BPE + ISN $D=2$（`ja_bpe_30m.snnp`, 4,096 tok）**: `--packed-gpu`（CUDA）は `70.3–74.4 tok/s`（CPU パック `34.6–36.5 tok/s` の約 2.0×）、状態サイズは完全一定 `131,072 B (128 KiB)`（64 MB FP16 KV-Cache 比 **512× 小**）。
- **1B–7B メモリ試算（`--bitlinear-all` 2-bit パック + 64k $O(1)$ 状態）**:
  - **1B (`1,440.19M`)**: 2-bit パック **0.795 GB** (FP32 `5.365 GB`, 6.75×) + $O(1)$ 状態 **1.500 MB**（vs 64k FP16 KV `12.000 GB` = **8,192× 削減**）
  - **3B (`2,890.96M`)**: 2-bit パック **1.248 GB** (FP32 `10.770 GB`, 8.63×) + $O(1)$ 状態 **2.500 MB**（vs 64k FP16 KV `20.000 GB` = **8,192× 削減**）
  - **7B (`7,242.78M`)**: 2-bit パック **2.606 GB** (FP32 `26.981 GB`, **10.35×**) + $O(1)$ 状態 **4.000 MB**（vs 64k FP16 KV `32.000 GB` = **8,192× 削減**）
  - **TerSpike v2 105.9M**: 2-bit パック **75 MB** + $O(1)$ 状態 **288 KiB**（64k コンテキスト時、同次元 FP16 KV-Cache 比 **8,192× 削減**）。

---

### 3.5 Final Benchmark Scorecard (`scripts/eval_benchmark.py`, 45 Tasks)

1.64B CPT（`--anchored-decay` + `--bf16`）＋ 3,000 ステップ SFT v3 完了後の `terspike_v2_115m_2b_sft.snnp` を、実機 NVIDIA RTX 5060 Ti 上で `scripts/eval_benchmark.py`（`--packed-gpu`, `--chat`, `max_tokens=192`, `T=0.2`, `--rep-penalty 1.12`, `top_k=40`, `seed=42`, 総所要 `286.52s`）により全 45 問自動計測した確定結果です。

| 評価スイート (Suite) | 評価指標 (Metric) | **1.64B CPT (`--anchored-decay`) + SFT v3** | 補足・診断 (Notes) |
| :--- | :--- | :---: | :--- |
| **Suite 1: Rust コーディング (12 問)** | `rustc --edition=2021` コンパイル通過率 (`compile_pass_rate`) | **`41.7%` (5/12)** | コード抽出率 `91.7%` (11/12) |
| **Suite 1: Rust コーディング (12 問)** | 隠し `#[test]` ユニットテスト通過率 (`unit_test_pass_rate`) | **`0.0%` (0/12)** | 構文は通るが指定シグネチャ・アルゴリズム乖離（SFT テンプレート過適合） |
| **Suite 1: Rust コーディング (12 問)** | C 構文ドリフト検出率（低いほど良） | **`0.0%` (0/12)** | C/C++ 混入完全ゼロを達成 |
| **Suite 2: 算数・論理推論（16 問）** | 日本語 多段算数・論理推論 正答率 | **`0.0%` (0/8)** | 105M 単体での暗算誤差（`calc` 外化 / RFT 対象） |
| **Suite 2: 算数・論理推論（16 問）** | 英語 GSM8K 風 算数・論理推論 正答率 | **`0.0%` (0/8)** | 同上 |
| **Suite 2: 算数・論理推論（16 問）** | `<\|think\|>...</\|think\|>` フォーマット遵守率 | **`93.8%` (15/16)** | CoT 構造化出力を高精度に獲得 |
| **Suite 3: 日本語自然解説 (8 問)** | 総合流暢性パス率 (`fluency_pass_rate`) | **`62.5%` (5/8)** | 日本語文字比率 **`95.9%`** / 4-gram 多様性 `0.521` |
| **Suite 3: 日本語自然解説 (8 問)** | 非反復（ループ回避）率 / 正常 `<\|eos\|>` 停止率 | **`62.5%` (5/8) / `50.0%` (4/8)** | 3 問で低多様性または連続フレーズ反復 |
| **Suite 3: 日本語自然解説 (8 問)** | 非百科事典リスト品質 (`non_list_drift_rate`) | **`100.0%` (8/8)** | SFT v3 による Wikipedia 箇条書きドリフト完全解消 |
| **Suite 4: 長文脈記憶 (9 問)** | ~100 トークン距離 完全再現率 (平均 112.3 tok) | **`0.0%` (0/3)** | 288 KiB 固定長状態の逐語コピー限界（`mem_put/get` 外化領域） |
| **Suite 4: 長文脈記憶 (9 問)** | ~250 トークン距離 完全再現率 (平均 235.7 tok) | **`0.0%` (0/3)** | 同上 |
| **Suite 4: 長文脈記憶 (9 問)** | ~450 トークン距離 完全再現率 (平均 438.3 tok) | **`0.0%` (0/3)** | 同上 |

---

### 3.6 Golden Eval 80 Scorecard (`eval/run_eval_80.py --no-llm-judge`)

`eval/eval_80.jsonl`（全 80 問、`--backend gpu`, `T=0.0`, `rep_penalty=1.1`, `top_k=40`, `seed=42`, 総所要 `609.71s`）の実測結果です。`ja_quality` の機械ゲートを通過した 2 問（`ja_13`, `ja_14`）はローカル Mac Studio での `--rejudge-only` LLM ジャッジ待ちです。

| カテゴリ (Category) | 通過 / 総数 | 確定率 (Graded) | 状態内訳 & 主な診断所見 |
| :--- | :---: | :---: | :--- |
| **`rust` (25 問)** | **0 / 25** | `0.0%` (25 graded) | コード抽出 `20/25`、**C/C++ 汚染 `0.0%` (0/25)**、ループ `1/25`。`rustc` 側では指定関数名ではなく SFT v3 合成イテレータ系テンプレート（`filtered`, `compute_filtered` 等）を出力してテスト結合時に `unused import` / 名前不一致で失敗 |
| **`math_logic` (20 問)** | **0 / 20** | `0.0%` (20 graded) | 数値出力形式は維持されるが 105M 単体の多段暗算で数値ズレ、ループ `3/20` |
| **`harness_memory` (20 問)** | **0 / 20** | `0.0%` (20 graded) | `<\|call\|>...</\|call\|>` ツール起動プロトコルが SFT v3 データに未収録のため `mem_01–08` で未発火、逐語コピー系 `mem_09–20` も単体未達、ループ `5/20` |
| **`ja_quality` (15 問)** | **0 / 15** *(2 PENDING)* | Pending Mac Studio `--rejudge-only` | 機械ゲート通過 **`2/15`（`PENDING`: `ja_13`, `ja_14`）**、`MECH_FAILED` `13/15`（内訳: Greedy `T=0.0` 起因の反復ループ `10/15`、文字数不足 `3/15`） |
| **全体診断 & 推論性能** | **0 / 80** *(78 graded, 2 pending)* | — | **C/C++ 汚染 `0.00%` (0/80)**、**ループ率 `23.75%` (19/80)**、タイムアウト `0`、平均レイテンシ **`7.62s`**、平均スループット **`35.23 tok/s`**（RTX 5060 Ti `--packed-gpu`） |

> **実測からのエンジニアリング結論（次段 RFT / v3 500M への直接指針）**:
> 1. **インフラ・量子化・減衰の完全実証**: 105.9M ゼロ蒸留・3値 BitPlane `AND+POPCNT`・BF16 FP32-Register Scan・`--anchored-decay`（`32–128 tok` 帯 **5.59×** 回復、`>=0.99` 11/12 層復活）は数値破綻ゼロで完走し、C 構文混入 `0.0%`、`<|think|>` 形式遵守 `93.8%`、日本語非リスト化 `100.0%`、GPU 実測 `35.2 tok/s` を達成しました。
> 2. **105M + SFT v3 の明確なボトルネック 4 点**: (a) SFT v3 合成 Rust イテレータ問題への過適合による指定シグネチャ無視、(b) `<|call|>` / `rust_check` / `calc` / `mem_get` / `mem_put` 軌跡の SFT 未収録、(c) 105M 単体での多段暗算・逐語記憶の容量限界、(d) Greedy (`T=0.0`) 長文生成での反復ループ増加（`T=0.2, rep=1.12` では日本語流暢性 `62.5%` に対し `T=0.0, rep=1.1` ではループ `10/15`）。これらは次段の **Verified RFT（`rustc` / `calc` / `<|call|>` 検証済み軌跡での強化）** および **5B 教育コーパス＋500M スケール（TerSpike v3）** で重点解消します。

---

### 3.7 Task 7 Post-Training (`115m_sftv4_rft1`) — Balanced Annealing + SFT v4 + Verified RFT Round 1

上記 SFT v3 の 3 ボトルネック（Rust テンプレート過適合・`<|call|>` 軌跡ゼロ・Greedy 日本語反復）に対し、**評価セット完全非汚染（`eval_80.jsonl` / `eval_tasks.json` 非参照）** を厳守した 3 段階ポストトレーニングを RTX 5060 Ti 実機で実施しました。

- **Stage 7a (Balanced Anti-Wikipedia Annealing)**: Stage 1 Best → `v3_pretrain_5b_u16.bin`（非 Wiki 日本語 45% + Rust/Python 30% + Math 20% + EN 5%）で `3,000` steps (`24.58M tok`, `~8,450 tok/s`, 49m17s)。Best & Final @ 3k: `val_loss = 3.1712` (`ppl = 23.84`), `fire = 8.56%`, `w_zero = 36.44%`, `eff_ops = 5.44%`。
- **Stage 7b (Diverse `<|call|>`-Rich SFT v4)**: `sft_v4_harness_diverse.jsonl`（**9,483 件**, 全件 `<= 480 tok`, C 汚染 `0`, テンプレート過適合 `0`: 60 系統 `rustc --test` 検証済み Rust 3,500 件 + `<|call|>`/`<|obs|>` マスク済みハーネス＆記憶軌跡 2,446 件 + 反復除去済み自然日本語 2,037 件 + 検証済み算数/論理 CoT 1,500 件）で `3,000` steps (`~7,150 tok/s`, 57m41s)。Best @ 2k `val_loss = 0.8313` (`ppl = 2.30`), Final @ 3k `train_loss = 0.8083`, `val_loss = 1.4532` (`ppl = 4.28`), `eff_ops = 7.24%`。
- **Stage 7c (Verified RFT Round 1)**: 評価非重複の 160 プロンプト × `K=4` (`640` ロールアウト, `T=0.6, rep=1.12`) を機械検証（`rustc --edition=2021 --test` / 厳密計算 / `<|call|>` / 状態反転）。**実測合格率 `20/640` (`3.12%`) / `pass@4 = 13/160` (`8.12%`)**（`flip` 33.3%, `math` 6.7%, 17 固有検証済み軌跡）を SFT v4 高品質アンカーと混合（計 `2,395` 件）し、`1,000` steps (`lr=5e-5`, 19m11s) 強化学習を実施。Best @ 250 `val_loss = 0.6704` (`ppl = 1.95`), Final @ 1k `train_loss = 0.5025`, `val_loss = 1.2042` (`ppl = 3.33`), `eff_ops = 7.24%`。
- **`--diagnose-decay` 長期記憶チャネル維持確認**: `mean_dec = 0.86242`, `med_hl = 8.68 tok`, `max_hl = 80.38 tok`, `>=0.95` **39.38%** (`3,629 ch`), `>=0.99` **1.30%** (`120 ch`, L1–L11 全 11 層), `32–128 tok` 帯 **`1,725 ch`**（SFT v3 比で全指標維持〜微増）。

#### Before / After Comparison (`115m_cpt_sftv3` vs `115m_sftv4_rft1`)

| Benchmark / Metric | `115m_cpt_sftv3` (Baseline) | **`115m_sftv4_rft1` (Task 7)** | Delta | Notes |
| :--- | ---: | ---: | ---: | :--- |
| **Golden Eval 80 — Total Passed** | `0/80` (2P) | **`6/80` (13P)** | **`+6` (`0` regressions)** | `compare_runs.py` 警告ゼロ (`PASS->FAIL: 0`) |
| **Golden Eval 80 — `rust` (/25, `rustc --test`)** | `0/25` (0.0%) | **`3/25` (12.0%)** | **`+3` (+12.0 pt)** | `rust_17` (brackets), `rust_21` (coin DP), `rust_22` (intervals) PASS |
| **Golden Eval 80 — `math_logic` (/20)** | `0/20` (0.0%) | **`1/20` (5.0%)** | **`+1` (+5.0 pt)** | `math_17` (transitive height logic) PASS |
| **Golden Eval 80 — `harness_memory` (/20)** | `0/20` (0.0%) | **`2/20` (10.0%)** | **`+2` (+10.0 pt)** | `mem_01` (`<\|call\|> rust_check`) & `mem_17` (`有効->無効`) PASS |
| **Golden Eval 80 — `ja_quality` Mech Gate (/15)** | `2/15` (13.3% PENDING) | **`13/15` (86.7% PENDING)** | **`+11` (+73.3 pt)** | `MECH_FAILED` 13 → **2**（Mac Studio LLM Judge 待ち） |
| **Golden Eval 80 — Loop Rate (Greedy `T=0.0`)** | `23.75%` (19/80) | **`6.25%` (5/80)** | **`-17.50 pt` (3.8× 減)** | Greedy 反復崩壊を大幅改善 |
| **Golden Eval 80 — C/C++ Contamination Rate** | `0.00%` (0/80) | **`0.00%` (0/80)** | `0.00 pt` | C/C++ 混入完全ゼロを維持 |
| **Golden Eval 80 — Avg GPU Speed (`--packed-gpu`)** | `35.23 tok/s` | **`36.54 tok/s`** | `+1.31 tok/s` | `75 MB` `.snnp` / `288 KiB` $O(1)$ state |
| **`eval_benchmark.py` — JA Natural Fluency (/8)** | `62.5%` (5/8) | **`87.5%` (7/8)** | **`+25.0 pt`** | Loop-Free `62.5% → 87.5%`, Non-List-Drift `100.0%` |
| **`eval_benchmark.py` — Rust Compile / Unit Test (/12)** | `41.7%` (5/12) / `0.0%` | `16.7%` (2/12) / `0.0%` | `-25.0 pt` / `0.0` | テンプレート過適合解消により実アルゴリズム実装へ移行（105M の変数/識別子コピー精度が次段 500M の焦点） |

---

## 4. Training Data Mix / 学習データ構成

### 4.1 Continued Pretraining Corpus (`pretrain_mix_2b.txt` / `v2_pretrain_2b_bpe16k.bin`)

初期 40k ステップ事前学習（`pretrain_mix.txt`: `1,673.15 MB` / `597,500` 文書 / `471,611,257` トークン → `328M` トークン消化）に続き、1.64B 累計トークン継続事前学習には以下の **3 領域均等シャッフルコーパス** を使用しています。

- **総量**: 生テキスト **5.505 GB（5.126 GiB）** / **1,737,942 文書**（64 バケット均等シャッフル、`<|eos|>\n` 区切り、100% 有効 UTF-8）
- **トークン数（`v2_bpe16k.json`, `vocab=16,384`）**: **`1,583,074,128` 固有トークン（1.583B）**（`train = 1,424,766,713` / `val = 158,307,415`、`SNNT0001` バイナリ `6.332 GB`）

| 領域 (Domain) | テキスト量 (割合) | 主な収録ソース |
| :--- | ---: | :--- |
| **Japanese（日本語）** | **2.435 GB (44.24%)** | `wikimedia/wikipedia` `20231101.ja` shards `00000`–`00003` (`2.286 GB`) + JA QA/Instruction (`149.2 MB`) |
| **Coding（コード）** | **1.577 GB (28.65%)** | **Rust `417.2 MB`**（`the-stack-rust-clean` 00/01 `337.2 MB` + `Strandset-Rust-v1` `80.0 MB`）、**Python `570.0 MB`**（`codeparrot-clean` 01/02）、多言語 `github-code-clean` 00/01 (`350.0 MB`)、Code-Instruct（`Magicoder Evol/OSS` + `Evol-Code`, `240.0 MB`） |
| **Reasoning & Math CoT** | **1.492 GB (27.11%)** | `finemath-4plus` shards `000`–`003` (`900.0 MB`) + `MetaMathQA-395K` 全量 (`299.0 MB`) + `Orca-Math-200k` 全量 (`229.7 MB`) + `GSM8K` EN/JA + 合成日英 CoT (`63.6 MB`) |

> **次段アニーリング予定**: 日本語 Wikipedia 由来の百科事典調バイアスを低減するため、`hotchpotch/fineweb-2-edu-japanese`（高教育スコア層）および `tohoku-nlp/nanochat-jp-pretrain` を中心とした非 Wikipedia 偏重の日本語教育コーパスによるアニーリング仕上げを計画しています。

### 4.2 De-Templated SFT v3 (`sft_v3_balanced.jsonl`)

応答部および `<|think|>...</|/think|>` のみに損失を計算し、プロンプトおよびハーネス観測区間（`<|obs|>...</|obs|>`）を厳密に **`loss_mask = 0.0`** でマスクする指示・推論チューニングデータセットです。

- **総件数**: **57,837 行**（`{"user", "think", "assistant"}` 形式、v2 の 62,156 行からテンプレート偏重を徹底除去）
  - HF 実データ（プロンプト固有の思考文へ再接地済み）: `16,006` 行
  - ネイティブ多様データ: `41,235` 行
  - バランス補強 Rust アルゴリズム＆トレース（`binary_search`, `is_prime`, sieve, quicksort/mergesort, DP, Dijkstra/BFS/topo/UF, traits/RingBuffer）: `+204` 行
  - Python 検証済み日本語算数 CoT: `+392` 行
- **言語・領域比率**: 日本語 **31,283 行（54.1%）** / Rust **9,237 行（16.0%, C 構文リーク `0` 件）** / Python **6,719 行（11.6%）** / 英語算数・論理 CoT（`GSM8K`, `MetaMathQA`, `Orca-Math` 等）
- **トークン長制約**: `min=40`, `p50=172`, `p95=422`, **`max=480`**（`>480: 0` — `seq_len=512` 内で `<|eos|>` 切り詰めゼロを保証）
- **脱テンプレート品質ゲート**: 同一 `think[:40]` 接頭辞の上限 `138`（`<= 150`）、`think[:28]` 上限 `140`（`<= 150`）、`Iterator::partition` 偏り上限 `<= 80`。

---

## 5. Quickstart Usage / クイックスタート

### 5.1 Build from Source / ビルド

```bash
git clone https://github.com/TT0518/terspike.git
cd terspike

# NVIDIA GPU (Linux / WSL2 CUDA)
# ※ Arch Linux WSL2 の場合は事前に CUDA 環境変数を設定:
# export CUDA_PATH=/opt/cuda CUDARC_CUDA_VERSION=13040 LD_LIBRARY_PATH="/usr/lib/wsl/lib:/opt/cuda/lib64:${LD_LIBRARY_PATH:-}"
cargo build --release -p snn-cli --no-default-features --features cuda

# Windows / Linux Vulkan GPU
cargo build --release -p snn-cli --no-default-features --features vulkan

# Pure-Rust CPU (burn/flex, LLVM 不要)
cargo build --release -p snn-cli
```

### 5.2 Interactive Chat & Generation (`snn-cli --chat --packed-gpu`)

`.snnp`（75 MB）を直接ロードするため、FP32 チェックポイント（404 MB）をメモリに展開せず、**288 KiB の永続 $O(1)$ 状態**で対話推論を実行できます。

```bash
# GPU 2-bit BitPlane (AND+POPCNT) 対話チャット
./target/release/snn-cli \
  --chat \
  --load-packed model.snnp \
  --tokenizer v2_bpe16k.json \
  --packed-gpu \
  --temperature 0.7 \
  --top-k 40 \
  --rep-penalty 1.15

# 単発生成（--packed-gpu を外すと CPU 2-bit パック推論）
./target/release/snn-cli \
  --generate \
  --load-packed model.snnp \
  --tokenizer v2_bpe16k.json \
  --packed-gpu \
  --prompt "Rustで二分探索 binary_search を実装してください。" \
  --max-tokens 192 \
  --temperature 0.2 \
  --rep-penalty 1.12

# time_decay_raw のチャネル別半減期・長期減衰生存率を診断
./target/release/snn-cli \
  --diagnose-decay \
  --load-packed model.snnp \
  --diagnose-json decay_diagnostics.json
```

### 5.3 Verification Harness & L1/L2/L3 Web Cockpit (`snn-harness`)

105.9M モデルの弱点（厳密な型検査・多桁四則演算・セッション横断記憶）を外化するため、特殊タグプロトコル（`<|call|>`, `</|call|>`, `<|obs|>`, `</|obs|>`）と 3 層メモリを備えた Rust ネイティブ検証ハーネス＋`axum` Web コックピット UI を同梱しています。

- **4 つの最小サンドボックスツール**: `rust_check`（`rustc`/`cargo test`）、`calc`（厳密計算）、`mem_get`（L1/L2 FTS5 検索）、`mem_put`（L1 保存・検証ゲート昇格）
- **3 層メモリ構成**:
  - **L1（揮発スクラッチパッド）**: SQLite `:memory:`（Web UI からリアルタイム閲覧・手動編集・削除、`/reset` で状態ループ解消）
  - **L2（永続 RAG）**: SQLite ファイル + FTS5（自己汚染防止のため、直前の `rust_check` / `calc` が `OK` の直後、または人間承認時のみ昇格可能）
  - **L3（分析・RFT 出力）**: DuckDB 互換トレースログ＆次フェーズ RFT/SFT 用 JSONL エクスポータ

```bash
# 実モデル（.snnp）接続で Web コックピット起動 (http://127.0.0.1:8080)
cargo run --release -p snn-harness -- \
  --load-packed model.snnp \
  --tokenizer v2_bpe16k.json \
  --port 8080

# モデル未取得でも rustc / calc / L1-L2-L3 UI を試せるモックモード
cargo run -p snn-harness -- --mock --port 8080
```

### 5.4 Reproducible Evaluation & HF Bundle Export

```bash
# 4 スイート自動評価の実行（Rust / 算数・論理 CoT / 日本語流暢性 / 長文脈 Distant Recall）
python3 scripts/eval_benchmark.py \
  --load-packed model.snnp \
  --tokenizer v2_bpe16k.json \
  --packed-gpu \
  --max-tokens 192 \
  --temperature 0.2 \
  --rep-penalty 1.12 \
  --out-json eval_report.json \
  --out-md eval_report.md

# Hugging Face 公開バンドルの書き出し (model.snnp, config.json, tokenizer.json, decay_diagnostics.json, README.md)
./target/release/snn-cli \
  --export-hf hf_release_105m \
  --ckpt-dir path/to/ckpt \
  --tokenizer v2_bpe16k.json
```

---

## 6. Limitations, Bias & Safety / 制約事項・バイアス・安全性

1. **105.9M パラメータ規模の構造的限界**:
   - 本モデルは超軽量・完全乗算レスの検証ベースライン（105.9M, 75 MB）であり、7B〜70B 級大規模モデルのような網羅的事実知識や複雑な多段推論を単体で完結させる設計ではありません。厳密な Rust コンパイル・四則演算・事実保持には `snn-harness`（`rust_check` / `calc` / L1–L2 RAG）との併用を推奨します。
2. **日本語 Wikipedia 偏重バイアス**:
   - 1.64B CPT コーパスの日本語領域は `ja_wiki` 比率が高いため（2.286 GB / 2.435 GB）、プロンプトによっては百科事典調・箇条書き調へ引っ張られる場合があります。SFT v3 で緩和していますが、完全な脱百科事典化は次段の教育コーパス（`fineweb-2-edu-japanese` + `nanochat-jp-pretrain`）アニーリングおよび 500M+ スケールでさらに改善予定です。
3. **状態飽和（State Saturation）と反復ループ**:
   - 再帰型 SNN 構造上、Greedy（`T=0.0`）や極端に低い温度での長文生成では反復ループが発生しやすくなります。`--rep-penalty 1.10–1.20` の併用、および別タスク切替時の `/reset` を推奨します。
4. **長文脈における逐語コピーの限界**:
   - `--anchored-decay` により `32–128 tok` 帯チャネルは **5.59×**（CPT Final: `1,771 ch` / SFT v3: **5.43×**, `1,722 ch`）回復し、$O(1)$ メモリで任意長ストリーム処理が可能ですが、数百〜数千トークン前の任意文字列の厳密な逐語コピーは固定長状態の本質的制約を受けます（実測 Distant Recall `0/9`）。重要事項の退避・検索には `mem_put` / `mem_get` の外化を前提としています。
5. **安全性・アライメント**:
   - 本モデルは研究・技術実証目的であり、RLHF / DPO 等の安全性アライメントは未実施です。ハルシネーションや不正確なコード・数式を出力する可能性があるため、出力コードは必ずサンドボックス環境（`snn-harness` 等）で検証してください。

---

## 7. Citation & Acknowledgments / 引用・謝辞

本モデル、実装（`snn-llm` / TerSpike）、または `--anchored-decay` / BF16 FP32-Register Scan / BitPlane `AND + POPCNT` 推論結果を研究・開発で参照する場合は、以下を引用してください。

```bibtex
@misc{terspike2026,
  title        = {TerSpike v2 (105.9M): Zero-Distillation, Multiplication-Free Spiking-RWKV x BitNet b1.58 Language Model in Pure Rust},
  author       = {TerSpike Contributors},
  year         = {2026},
  howpublished = {\url{https://huggingface.co/<your-org>/TerSpike-v2-105M}},
  note         = {Built with Burn 0.22.1 and CubeCL 0.11.4; 75 MB SNNP0002 packed weights, 288 KiB O(1) recurrent state, 4.0--6.6\% effective synaptic ops}
}
```

### Related Works / 主な参考文献・基盤プロジェクト

- **BitNet b1.58**: Ma et al., *The Era of 1-bit LLMs: All Large Language Models are in 1.58 Bits* (2024)
- **RWKV / RWKV-6**: Peng et al., *RWKV: Reinventing RNNs for the Transformer Era* (2023) & *Eagle and Finch: RWKV with Matrix-Valued States and Dynamic Recurrence* (2024)
- **Spiking Neural Networks & Surrogate Gradients**: Neftci et al., *Surrogate Gradient Learning in Spiking Neural Networks* (2019)
- **Rust Deep Learning Stack**: [Burn (`0.22.1`)](https://github.com/tracel-ai/burn) & [CubeCL (`0.11.4`)](https://github.com/tracel-ai/cubecl)
