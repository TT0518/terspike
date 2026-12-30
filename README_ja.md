# TerSpike / SpikeCore (`snn-llm`)

[![License: MIT OR Apache-2.0](https://img.shields.io/badge/License-MIT%20OR%20Apache--2.0-blue.svg)](#ライセンス)
[![DOI](https://zenodo.org/badge/DOI/10.5281/zenodo.25775410.svg)](https://doi.org/10.5281/zenodo.25775410)
[![Status: Research Preview](https://img.shields.io/badge/Status-v0.1.0--alpha%20(Research%20Preview)-orange.svg)](#現在のステータスv010-alpha--research-preview)
[![Rust](https://img.shields.io/badge/Built%20with-Rust%20%7C%20Burn%200.22%20%7C%20CubeCL%200.11-black.svg)](#ワークスペース構成)

> **Language**: [English](./README.md) | 日本語 (Japanese)

**TerSpike** は、**Spiking-RWKV**（$O(1)$ 再帰状態＋スパースな離散スパイク）と **BitNet b1.58**（$\{-1, 0, +1\}$ 3 値重み）を組み合わせた **完全 KV キャッシュレス・乗算レス Spiking Language Model** です。**Rust + Burn 0.22 + CubeCL 0.11** の単一コードベースで、代理勾配（Surrogate Gradient）と STE によりゼロから学習します。

**SpikeCore** は、研究用の専用ニューロモーフィックチップを待たず、**手元の汎用 GPU / CPU（CUDA / Vulkan / Metal / Pure Rust CPU）上でソフトウェアの力だけでイベント駆動・乗算レスの省メモリ・高速推論を引き出す**ために設計されたネイティブ実行エンジンです。

---

## 現在のステータス（`v0.1.0-alpha` — Research Preview）

本リポジトリは、アーキテクチャ・自作 GPU/CPU カーネル・外部記憶ハーネス・二相睡眠による自律成長フレームワークを早期にコミュニティへ共有するための **Research Preview** です（`MIT OR Apache-2.0`）。

- **実証済み**: `105.9M` 規模での教師なしゼロ学習収束（Val PPL `12.35`・実質有効シナプス率 $\rho_{\text{eff}} \approx 4.0\%$）、密モデル／パック推論／`--cpu-fast`／`--gpu-fast` 間の厳密な数値一致検証、Semantic Salience Auto-Pinning（`snn-harness`）、NREM/REM 二相睡眠による構造成長・物理刈り込み・悪夢ロールバックの E2E 検証。
- **進行中**: 脱 Wikipedia 偏重 5B トークン（日本語・英語・Rust/Python・数学）コーパスでの `500M` 本格学習、`3B` スケーリング検証、実機 GPU での `tok/s`・消費電力ベンチマーク（結果は順次追記します）。

---

## 主な技術的特徴

### 1. Spiking-RWKV $\times$ BitNet b1.58（ゼロ学習・完全 KV レス・$O(1)$ 状態）
- **Token-as-Time LIF / ISN ニューロン**: 各トークン位置を 1 時間ステップ（$T=1$/token）とみなし、ソフトリセット付き LIF（バイナリ $\{0, 1\}$ または整数スパイク ISN $D=2$ $\{0, 1, 2\}$）と FastSigmoid 代理勾配で学習。
- **Dynamic Anchored Multi-Scale Decay**: チャネル別学習可能減衰（$\text{decay}_c = \exp(-\exp(w_c))$）に長期記憶アンカーと LoRA 動的変調を組み合わせ、文脈長に関わらず **$O(1)$ の一定メモリ** を維持。
- **結合スパース性（約 25 倍の実質演算削減）**: 時間的スパイクスパース性（発火率 $r_{\text{spike}} \approx 6\text{–}8\%$）と 3 値重みの構造的スパース性（ゼロ率 $r_{w=0} \approx 33\text{–}34\%$）の掛け算により、実質有効シナプス率 $\rho_{\text{eff}} \approx 4.0\%$・**浮動小数点乗算ゼロ**を実現。
- **BF16 混合精度の数値不変条件（`--bf16`）**: 大容量 `[B, T, C]` 活性化の VRAM 転送のみ `BF16` で半減し、膜電位 $V_t$・代理勾配・再帰状態更新は **`(u: BF16, decay: F32)` の混合入力＋GPU レジスタ内 FP32 累積** で長期減衰の半減期崩壊を完全防止。

### 2. SpikeCore：汎用 GPU / CPU 上でのソフトウェア・ニューロモーフィック実行
LLM のデコード推論は計算量ではなく **VRAM 帯域律速** です。SpikeCore は密行列積（Tensor Core）で正面衝突せず、スパース性と 2-bit パックでメモリ読込量そのものを劇的に削ります。
- **高速推論（`--gpu-fast` / `--cpu-fast`）**:
  - スパイク入力層を **Column-major 2-bit パック**（16 重み/`u32`）、密入力層（`Int8BitLinear`）を **Row-major 2-bit** へ常駐展開。
  - **イベント駆動スパイク集約**: 発火した約 8% のチャネルインデックスだけを抽出し、対応する 2-bit 重み列だけを読み込んで整数加減算（乗算ゼロ）で累積。非発火の約 92% の VRAM 読込を完全スキップ。
  - 融合 RWKV 状態更新＋LIF ステップカーネル、および行別対称 INT8 `lm_head` GEMV（`--lm-head-int8`）に対応。
- **省 VRAM・高速学習（`--train-fast` / `--optim-8bit` / `--ddp-overlap`）**:
  - 1 パス融合 3 値量子化＋`StepWeightCache`（勾配累積・Gradient Checkpointing 時も 1 ステップ 1 回のみ量子化）。
  - `[B, T, V]` フルロジットを実体化しない Chunked Fused `Linear + CrossEntropy`（`<|obs|>` Loss マスク対応）。
  - **FP32 潜在マスター重みを厳守**する 128 要素 Blockwise 8-bit AdamW（BitNet STE の重み停滞を防止）。

### 3. 構造的弱点の「外化」（`crates/snn-harness`）
モデル本体は純粋な $O(1)$ 状態のまま肥大化させず、厳密な文字列コピー・四則演算・型検証を Rust ネイティブハーネスへ外化します。
- **Semantic Salience Auto-Pinning**: Prefill 時の次トークン確率分布のみから超過驚異度・二峰性分岐・予測裏切り比率を算出するクリーンルーム純粋 Rust 検出器（1 トークンあたりヒープ確保ゼロ）。UUID や 1 トークン条件反転（`ALLOW -> DENY` 等）を減衰前に自動ピン留め。
- **脱 JSON 特殊タグプロトコル**: 4 タグ（`<|call|>`, `</|call|>`, `<|obs|>`, `</|obs|>`）で `rust_check` / `calc` / `mem_get` / `mem_put` を実行し、`RwkvState` を維持したまま観測結果を逐次注入。
- **自己汚染を防ぐ 3 層外部メモリ**:
  - **L1（SQLite `:memory:`）**: 自由に読み書きでき、`/reset`（モデル状態クリア）を跨いで作業記憶を保持する揮発スクラッチパッド。
  - **L2（SQLite + FTS5）**: `rust_check` / `calc` 通過または Web コックピットでの人間承認を経たエントリのみ昇格できる永続 RAG。
  - **L3（DuckDB ネイティブ NDJSON＋SQL / オプション `--features duckdb`）**: 全試行トレースの分析・RFT / GRPO 用データ生成基盤。

### 4. 二相睡眠による自律成長（NREM / REM Sleep Consolidation）
覚醒中（本番稼働）の 2-bit `.snnp` は凍結して安全・高速に動かし、裏の分身（FP32 潜在重み）だけで二相睡眠を回します。
- **REM 睡眠（構造成長・夢見探索）**: 恒等写像スタート（`max_abs_diff < 1e-5`）で FFN 幅や層を増設し、検証器付きロールアウトで新解法を探索。
- **NREM 睡眠（記憶定着・物理刈り込み）**: 検証済み記憶と基礎コーパスをリプレイ定着し、重要度 $I_i = r_i \cdot \|W_{q,\text{out},i}\|_1$ の低い死んだニューロンを 32ch 単位で物理スライス削除。生存率に基づき幅・層・停止を自動判定。
- **悪夢ロールバック（`ABORT_NIGHTMARE`）**: NaN・Val Loss 急悪化・発火崩壊・評価退行を検知した分身は即破棄し、本番モデルを 1 ビットも汚さない。

---

## モデルプリセット＆メモリ試算

`snn-cli --dry-run-vram` による解析試算（`vocab_size=16384`, `bitlinear_all`, `dynamic_decay`, `anchored_decay`, `tie_embeddings`, `BF16` + Gradient Checkpointing）：

| プリセット | 構成 (`d_model × L`) | 総パラメータ数 | `.snnp` サイズ (`FP32` / `BF16` embed) | $O(1)$ 状態 (`bs=1`) | 推定学習 VRAM (`BF16 + GC`) |
| :--- | :---: | ---: | ---: | ---: | :--- |
| **`115m`** | `768 × 12` | 105.88M | **74.83 / 50.83 MiB** | **288.00 KiB** | 3.74 GiB (`bs=8, seq=512, GC`; 非GC 6.26 GiB) |
| **`500m`** | `1280 × 22` | 493.47M | **206.66 / 166.66 MiB** | **880.00 KiB** | 11.07 GiB (`bs=4, seq=1024, GC`) |
| **`3b`** | `2560 × 34` | 2.962B | **939.30 / 859.30 MiB**（1 GB 未満） | **2.66 MiB** | 53.63 GiB (`bs=1, seq=1024, GC`) |

### 初期ベースライン実測（`115m` 蒸留なしゼロ学習）
- **Step 40,000（3.28 億トークン）**: Val PPL `12.35`、`fire ~6.0%`、`w_zero ~33.4%`、**`eff_ops ~4.0%`**。
- **BF16 融合カーネル実機 A/B 検証（RTX 5060 Ti 16GB）**: 速度 `+31%`（`6,500 -> 8,635 tok/s`）、`w_zero` 乖離 `0.00%`、パック一致 `max_logits_diff = 1.19e-7`。

---

## ワークスペース構成

```text
crates/
├── snn-core/     # LIF / ISN ニューロン、FastSigmoid STE、発火率・SOPs メトリクス
├── snn-kernels/  # CubeCL 0.11 融合 LIF/TimeDecay（BF16入出力＋FP32累積）、SpikeCore GPU/学習カーネル
├── snn-model/    # BitLinear, Int8BitLinear, PackedBitLinear, SpikingRwkv, FastGpu/Cpu エンジン、Presets
├── snn-harness/  # Semantic Salience Auto-Pinning、タグプロトコル、L1/L2 SQLite + L3 DuckDB、Web UI
└── snn-cli/      # 学習、SFT/RFT/GRPO/KD、睡眠コントローラ、パック推論・チャット CLI
```

---

## クイックスタート

### ビルド＆テスト（Pure Rust CPU — GPU / LLVM 不要）
```bash
cargo test --workspace --features cpu
```

### GPU バックエンドでのビルド
```bash
# CUDA (Linux / WSL2)
cargo build --release --no-default-features --features cuda

# Vulkan (Windows / Linux)
cargo build --release --no-default-features --features vulkan

# Metal (macOS / Apple Silicon)
cargo build --release --no-default-features --features metal
```

### VRAM 事前試算（テンソル非確保）
```bash
cargo run --release --features cpu --bin snn-cli -- \
  --preset 500m --bf16 --grad-checkpoint --bitlinear-all --dry-run-vram
```

### パックモデル推論＆オートサリエンス付きチャット
```bash
# GPU イベント駆動 2-bit 推論 (--gpu-fast)
./target/release/snn-cli --chat \
  --load-packed model.snnp --gpu-fast --lm-head-int8 \
  --tokenizer v2_bpe16k.json --auto-salience --show-salience

# Pure-Rust SIMD CPU 推論 (--cpu-fast、GPU 不要)
./target/release/snn-cli --chat \
  --load-packed model.snnp --cpu-fast --lm-head-int8 \
  --tokenizer v2_bpe16k.json --auto-salience --show-salience
```

---

## ドキュメント

- [アーキテクチャ・ロードマップ設計書 v2](./docs/design_snn_bitnet_v2.md)
- [初期アーキテクチャ設計書 v1](./docs/design_snn_bitnet.md)
- [SpikeCore GPU/CPU 実行エンジン 基本設計書](./docs/GPU_ENGINE_BASIC_DESIGN.md)
- [SpikeCore GPU/CPU 実行エンジン 詳細設計書](./docs/GPU_ENGINE_DETAILED_DESIGN.md)
- [自律成長・二相睡眠アーキテクチャ（NREM/REM）統合設計書](./docs/BIPHASIC_SLEEP_DESIGN.md)
- [TerSpike v2 105.9M モデルカード＆実測ベンチマーク](./docs/HF_MODEL_CARD_105M.md)
- [OSS リリース＆Zenodo DOI 取得チェックリスト](./docs/RELEASE_CHECKLIST.md)
- [Colab / マルチ GPU スケーリング手順書](./colab/README.md)
- [Golden Eval 80 ベンチマーク運用ガイド](./eval/README.md)

---

## 引用（Citation）

TerSpike / SpikeCore のアーキテクチャ・カーネル・設計文書を利用または参照される場合は、[CITATION.cff](./CITATION.cff)（または GitHub の **「Cite this repository」** ボタン）をご利用ください。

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

## ライセンス

以下のいずれかのデュアルライセンスで公開しています（利用者が選択可能）：
- **Apache License, Version 2.0**（[LICENSE-APACHE](./LICENSE-APACHE)）— 明示的な特許ライセンス付与および特許報復条項を含みます。
- **MIT License**（[LICENSE-MIT](./LICENSE-MIT)）

明示的な別段の意思表示がない限り、本プロジェクトへ意図的に提出されたすべてのコントリビューションは、追加条件なしで上記デュアルライセンスの下で提供されるものとします。
