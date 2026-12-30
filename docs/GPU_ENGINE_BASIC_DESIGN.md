# SpikeCore GPU/CPU Execution Engine — Basic Design (`TERSPIKE-ENG-BD-001`)
# SpikeCore GPU 実行エンジン 基本設計書

> **English Abstract (Prior-Art Summary)**: This specification defines the high-level architecture of **SpikeCore**, the native software-neuromorphic execution engine for **TerSpike v2** (purely KV-cache-free, multiplication-free Spiking-RWKV × BitNet b1.58 in Rust + Burn 0.22 + CubeCL 0.11). It covers: (1) event-driven 2-bit packed GPU/CPU inference (`--gpu-fast` / `--cpu-fast`) with $O(1)$ device-resident recurrent state (`GpuRwkvState`), Column/Row-major 2-bit repacking, spike compaction, and optional INT8 `lm_head`; (2) memory-efficient fused training (`--train-fast`, `StepWeightCache`, Chunked Fused `Linear + CrossEntropy`, 128-element Blockwise 8-bit AdamW with FP32 master weights, and zero-NCCL Pure-Rust Sync-DDP); (3) Software KV-Assist and 3-tier external memory (`snn-harness`); and (4) Biphasic Sleep dynamic topology support (`d_ffn_per_layer`) and standalone packaging/security design. Dual-licensed under `MIT OR Apache-2.0`.

| 項目 | 内容 |
| :--- | :--- |
| **文書番号** | `TERSPIKE-ENG-BD-001` |
| **対象エンジン名** | **SpikeCore**（正式ブランド名: `SpikeCore Engine` / Windows 配布製品名: `TerSpike SpikeCore`） |
| **対象アーキテクチャ** | TerSpike v2（Spiking-RWKV × BitNet b1.58、純粋 RWKV およびハイブリッド SWA/TTT 対応） |
| **対象バージョン** | v1.0 設計ベースライン（ワークスペース現行 `0.1.0` / Rust Edition 2024 / Burn `0.22.1` / CubeCL `0.11.4`） |
| **ライセンス** | `MIT OR Apache-2.0`（デュアルライセンス） |
| **配布ターゲット** | Windows x64（`.msi` インストーラ / 単体ポータブル `.exe`）・Linux x64/ARM64・macOS Apple Silicon |
| **文書ステータス** | 公開版（OSS 公開・製品パッケージング基準） |

---

## 1. 概要・目的・エンジン名称定義

### 1.1 背景と目的

従来の大規模言語モデル（Transformer ベース）は、推論時にコンテキスト長 $L$ に比例して肥大化する $O(L)$ KV キャッシュと、全パラメータに対する密な浮動小数点乗算（GEMV/GEMM）がメモリ帯域および VRAM 容量の支配的ボトルネックとなっている。

TerSpike v2 は、**Spiking-RWKV**（$O(1)$ 再帰状態＋Token-as-Time LIF 発火スパイク）と **BitNet b1.58**（$\{-1, 0, +1\}$ 3 値量子化重み）を融合した独自アーキテクチャである。本設計書は、この TerSpike v2 モデルをコンシューマ向け GPU（NVIDIA RTX 等）および汎用 CPU 上で最大限の効率で推論・学習させるための独自実行エンジン **SpikeCore** の基本設計を定義する。

本基本設計書の目的は以下の 3 点にある。

1. **独自 GPU/CPU 実行エンジンのブランドと設計境界の確立**: 2-bit イベント駆動 GPU 推論（`--gpu-fast`）、高速学習（`--train-fast` / `--optim-8bit` / Pure-Rust Sync-DDP）、CubeCL カスタムカーネル群（`snn-kernels`）、`.snnp` バイナリランタイム、および AVX2/NEON CPU フォールバックを統合する統一実行基盤の仕様を明文化する。
2. **OSS 公開品質の透明性確保**: すべての性能指標・精度境界・メモリ特性を実コードベースおよび実機計測値（RTX 5060 Ti 16GB Blackwell / WSL2 CUDA 13.4）に基づき検証可能な形で提示する。
3. **エンドユーザー向け配布設計の標準化**: Rust 開発環境を持たない一般ユーザーや企業端末へ、**Windows `.msi` インストーラ**および**単体ポータブル `.exe`**（ならびに Linux/macOS 向け CLI/SDK）として安全・確実・オフラインで導入できるパッケージ設計を確立する。

### 1.2 エンジン名称定義とブランド選定根拠

本エンジンの正式名称を **SpikeCore（スパイクコア）** と定義する。

| ブランド属性 | 定義値 | 用途 |
| :--- | :--- | :--- |
| **エンジン正式名称** | **SpikeCore Engine** | 技術文書・OSS リポジトリ・アーキテクチャ図 |
| **略称 / ブランド名** | **SpikeCore** | Web サイト・リリースノート・SDK 名称 |
| **Windows MSI 製品名** | **TerSpike SpikeCore** | Windows「インストールされているアプリ」表示名・インストーラ UI |
| **配布 CLI バイナリ名** | `spikecore.exe`（開発クレート: `snn-cli`） | エンドユーザー実行コマンド（Linux/macOS は `spikecore`） |
| **標準インストール先** | `C:\Program Files\SpikeCore\` | Windows `.msi` 既定インストールディレクトリ |
| **モデル形式拡張子** | `.snnp`（`SNNP0001` / `SNNP0002` / `SNNP0003`） | BitPlane / 2-bit パック済みモデルファイル |
| **データセット拡張子** | `.bin`（`SNNT0001` / `SNNT0002`） | 事前トークン化済み学習用バイナリデータセット |

#### 名称選定比較マトリクス

| 候補名 | 技術的適合性（SNN / 2-bit / GPU） | OSS 検索性・記憶定着性 | Windows MSI / CLI 親和性 | 総合評価・判定 |
| :--- | :--- | :--- | :--- | :--- |
| **SpikeCore** | **最優**: スパイク駆動（Spike）＋低レイヤ実行核（Core）を直感的に表現 | **最優**: 日英ともに発音・綴りが明快で技術基盤としての信頼感が高い | **最優**: `spikecore.exe` / `Program Files\SpikeCore` / `SpikeCore-1.0.0-x64.msi` が自然 | **採用** |
| **VoltBit** | **優**: 膜電位（Volt）＋ 2-bit（Bit）を想起 | 良: 印象的だが、電源制御ツールや暗号資産系と誤認される懸念 | 良: `voltbit.exe` は短いが SNN ランタイムと一目で分かりにくい | 次点 1 |
| **PulseBit** | 良: パルス＋ビットで親しみやすい | 良: 語感は良いが汎用オーディオ・IoT ツール寄りの印象 | 良: 企業向け GPU 計算エンジンとしてはやや軽快寄り | 次点 2 |
| **SpikR** | 良: Spike + Rust + RWKV の造語 | 中: 省略綴り（R 止め）は口頭共有・検索時にスペル揺れを起こしやすい | 中: Windows アプリ一覧や公式 MSI 名称としてややカジュアル | 次点 3 |

### 1.3 コンポーネント構成

SpikeCore は 5 つの Rust ワークスペースクレートから構成され、レイヤ間の責務を厳密に分離する。

| ワークスペースクレート | SpikeCore サブシステム役割 | 主な実装モジュール・機能 |
| :--- | :--- | :--- |
| `snn-core` | **Core Primitives** | LIF ニューロン設定（`LifConfig`）・発火率計算・実効シナプス演算率（`effective_synapse_rate`） |
| `snn-kernels` | **Compute Kernel Layer** | CubeCL 0.11.4 GPU 推論カーネル（`gpu_fast`）・学習カーネル（`train_fast`）・Fused LIF/TimeDecay（`lif_kernel`, `time_decay_kernel`）・BitPlane GEMV（`bitplane_gemv`）・ゼロ依存 CPU SIMD/スレッドプール（`cpu_fast`） |
| `snn-model` | **Runtime & Model Engine** | GPU 高速推論エンジン（`FastGpuSpikingRwkv`, `GpuRwkvState`）・CPU 高速推論エンジン（`FastPackedSpikingRwkv`）・高速学習コンテキスト（`StepWeightCache`, Chunked Fused CE）・`.snnp` ローダ/エクスポータ・プリセット＆VRAM 解析（`presets`）・動的トポロジ演算子（`topology`）・ハイブリッド層（`hybrid_swa`, `hybrid_ttt`） |
| `snn-harness` | **Memory & Harness Layer** | ソフトウェア KV 代替（Layer A `SymbolTable` / Layer B `TokenTrie` / Layer C `RecallGate`）・3 層外部記憶（L1 SQLite / L2 / L3 DuckDB・NDJSON）・検証ハーネス（ツール実行・RFT）・軽量 Web Cockpit（Axum） |
| `snn-cli` | **CLI & Orchestration** | `spikecore` エンドユーザー CLI・`FastAdamWOptimizer`（FP32 / 8-bit）・Pure-Rust Multi-GPU `Sync-DDP`・二相睡眠コントローラ（`sleep`）・BPE 学習 / `.bin` 生成 / HF 公開バンドル出力 |

---

## 2. アーキテクチャ全体像

### 2.1 システム全体アーキテクチャ

SpikeCore は、単一のモデル定義（`SpikingRwkvConfig` / `.snnp`）を中心に、**イベント駆動推論パス**、**高速分散学習パス**、**外部記憶・ソフトウェア KV 代替パス（`snn-harness`）**、および**二相睡眠・動的トポロジ進化パス**の 4 つのサブシステムを疎結合かつ低オーバーヘッドに統合する。

```mermaid
flowchart TB
    subgraph UserEntry["エンドユーザー / 開発者インターフェース"]
        CLI["spikecore CLI (snn-cli)"]
        WebUI["Web Cockpit UI (snn-harness / Axum)"]
        Files[".snnp モデル / .bin データセット / tokenizer.json"]
    end

    subgraph InferPath["イベント駆動 2-bit 推論パス (ゼロ KV キャッシュ / O(1) 状態)"]
        GpuFast["FastGpuSpikingRwkv (--gpu-fast) — 2-bit Repack + 4大 CubeCL カーネル + INT8 lm_head"]
        GpuState["GpuRwkvState (VRAM 常駐 O(1): 500M = 880 KiB)"]
        CpuFast["FastPackedSpikingRwkv (--cpu-fast) — AVX2 / NEON / Scalar + CpuThreadPool"]
        PackedRef["PackedSpikingRwkv / GpuPackedSpikingRwkv (AND + POPCNT リファレンス)"]
    end

    subgraph HarnessPath["ソフトウェア KV 代替 & 外部記憶 (snn-harness)"]
        LayerA["Layer A: SymbolTable / StreamExpander (UUID / HEX / IP 等を可逆仮想化)"]
        LayerB["Layer B: TokenTrie + TrieBiasConfig (エントロピー駆動 Logit バイアス)"]
        LayerC["Layer C: RecallGate (O(1) 状態 clone フォーク & 情報利得ロールバック)"]
        ExtMem["3層外部記憶 L1 SQLite / L2 / L3 DuckDB-NDJSON"]
    end

    subgraph TrainPath["高速学習・分散同期パス (--train-fast / Sync-DDP)"]
        StepCache["StepWeightCache (1x/step 量子化・BF16専用解放)"]
        SteEngine["1-Node Custom STE + Chunked Fused CE (C=1024)"]
        FastOpt["FastAdamWOptimizer (Fused FP32 / 128要素 Blockwise 8-bit)"]
        SyncDDP["Pure-Rust Sync-DDP (ゼロ NCCL / BF16 ストリーミング同期)"]
    end

    subgraph SleepPath["自律成長・二相睡眠動的トポロジ (NREM <-> REM)"]
        SleepCtrl["Sleep Controller (snn-cli::sleep)"]
        TopoOps["topology.rs (grow_ffn_width / grow_depth / prune_ffn_channels / prune_layer)"]
        VarFFN["可変 d_ffn_per_layer (32ch アライメント)"]
    end

    subgraph Backends["ハードウェア実行バックエンド (CubeCL 0.11.4 / std::arch)"]
        CUDA["NVIDIA CUDA (Blackwell / Ada / Ampere)"]
        Vulkan["Vulkan / WGPU (AMD / Intel / NVIDIA)"]
        Metal["Apple Metal (macOS Apple Silicon)"]
        CPU["CPU SIMD (x86_64 AVX2 / ARM64 NEON / Scalar)"]
    end

    Files --> CLI
    CLI --> WebUI
    CLI --> GpuFast
    CLI --> CpuFast
    CLI --> PackedRef
    CLI --> StepCache
    CLI --> SleepCtrl

    GpuFast <--> GpuState
    GpuFast <--> LayerA
    GpuFast <--> LayerB
    GpuState <--> LayerC
    LayerC <--> ExtMem
    CpuFast <--> LayerA

    StepCache --> SteEngine --> FastOpt
    SteEngine <--> SyncDDP

    SleepCtrl --> TopoOps --> VarFFN
    TopoOps --> StepCache
    TopoOps --> FastOpt

    GpuFast --> CUDA
    GpuFast --> Vulkan
    GpuFast --> Metal
    GpuFast --> CPU
    CpuFast --> CPU
    SteEngine --> CUDA
    SteEngine --> Vulkan
    SteEngine --> Metal
    SteEngine --> CPU
```

### 2.2 `--gpu-fast` 1 トークン推論データフロー（ゼロ中間ホスト同期）

`FastGpuSpikingRwkv::forward_step` は、トークン ID 入力から最終語彙ロジット出力まで、**トークン毎の動的 VRAM 確保ゼロ・中間 CPU-GPU 同期ゼロ**で全層をデバイス常駐のまま直列パイプライン実行し、ステップ末尾の**単一 D2H 転送**で `[vocab_size]` ロジットと累積スパイク数を一括回収する。

```mermaid
flowchart LR
    Tok["token_id (u32)"] --> Emb["Embed Lookup & Reset Spike Counter"]
    Emb --> LN1["Fused LN1 + TimeMix Shift (in-place time_prev_x 更新)"]
    LN1 --> Int8TM["Kernel 2: Int8BitLinear r/k/v (On-the-Fly INT8 x 2-bit)"]
    LN1 -.-> DynLoRA["動的減衰 LoRA (任意: tanh(xw @ W1) @ W2)"]
    Int8TM --> RwkvLif["Kernel 3: Fused FP32 RWKV + LIF Step + Prefix-Sum 圧縮"]
    DynLoRA -.-> RwkvLif
    RwkvLif --> SpikeO["Kernel 1: Event-Driven 2-bit o_proj (発火 ~8% 列のみ加算)"]
    SpikeO --> Gate1["Fused Sigmoid Gate + Residual Add"]
    Gate1 --> LN2["Fused LN2 + ChanMix Shift (in-place chan_prev_x 更新)"]
    LN2 --> Int8CM["Kernel 2: Int8BitLinear ch_k / ch_r"]
    Int8CM --> ChanLif["Kernel 3b: Fused FP32 ChanMix LIF Step + Prefix-Sum 圧縮"]
    ChanLif --> SpikeV["Kernel 1: Event-Driven 2-bit v_proj (発火列のみ加算)"]
    SpikeV --> Gate2["Fused Sigmoid Gate + Residual Add (x n_layers)"]
    Gate2 --> LNOut["LayerNorm 1D (ln_out)"]
    LNOut --> LmHead["Kernel 4: lm_head GEMV (INT8 1B/w or FP32 4B/w + spike_meta)"]
    LmHead --> SingleRead["単一 D2H Read (logits[V] + total_spikes)"]
```

### 2.3 外部記憶（ソフトウェア KV 代替）と動的トポロジとの統合

SpikeCore は、$O(1)$ 再帰モデルの弱点（長距離の厳密なトークン列コピーや未知の識別子記憶）と、固定サイズモデルの表現力天井を、以下の 2 つの統合機構で補完する。

1. **ソフトウェア KV 代替（`snn-harness` Layers A / B / C）**:
   - **Layer A（可逆シンボル仮想化: `SymbolTable` / `StreamExpander`）**: Prefill 前に UUID・SHA/HEX・IPv4・MAC・Base64 等の高エントロピー文字列を短い記号（`ID_1`, `ID_2`, ...）へ可逆圧縮し、Decode 中にストリーム展開する。
   - **Layer B（エントロピー駆動 Token Trie バイアス: `TokenTrie` / `TrieBiasConfig`）**: 出現済みエンティティ・ツール出力・記憶スパンの接尾辞一致に対し、最大 `trie_bias_max`（既定 `1.5`）の保守的な加算ロジットバイアスを付与し、基底分布を壊さず厳密記憶を補助する。
   - **Layer C（迷い検知型 $O(1)$ 自動想起: `RecallGate`）**: 出力ロジットのエントロピー急増（相対 EMA 差分 `H_t - ema_H >= 1.2 bits` または絶対閾値 `3.5 bits`）を検知すると、`GpuRwkvState::clone_state()`（VRAM 内の単一カーネルコピー、`880 KiB`）で瞬時に状態をフォークし、L1 SQLite 記憶を注入して再評価する。エントロピー改善（`H_recall < H_orig - 1.0 bit`）が得られた場合のみ採用し、不成立時はゼロコストでロールバックする。
2. **二相睡眠・動的トポロジ（`topology.rs` / `sleep.rs`）**:
   - 覚醒学習（NREM）と構造再編（REM）を交互に行い、チャネル幅拡張（`grow_ffn_width`）、層挿入（`grow_depth`）、重要度 $I_{l,i} = r_{l,i} \cdot \|W_{q,\text{out},l,i}\|_1$ に基づく 32ch 単位の物理枝刈り（`prune_ffn_channels`）、および残差寄与度 $S_{\text{depth}}$ が低い層の除去（`prune_layer`）を恒等写像保存（`max_abs_diff < 1e-5`）のもとで実行する。
   - 層ごとに異なる FFN 幅を表現する `d_ffn_per_layer: Option<Vec<usize>>` により、学習・チェックポイント・最適化状態（`OptimizerResizeOp`）・`StepWeightCache` 無効化（`refresh_or_invalidate_step_cache`）まで一貫して連携する。

---

## 3. 機能要件

### 3.1 推論エンジン機能要件

| 要件 ID | 機能区分 | 要件詳細 | 対応 CLI / API |
| :--- | :--- | :--- | :--- |
| `FR-INF-01` | GPU イベント駆動 2-bit 推論 | 発火スパイクのみを処理する乗算ゼロ 2-bit GEMV（Kernel 1）と On-the-Fly INT8×2-bit GEMV（Kernel 2）により、中間ホスト同期なしで 1 トークン推論を実行できること。 | `--gpu-fast` / `FastGpuSpikingRwkv` |
| `FR-INF-02` | `lm_head` INT8 量子化推論 | ロード時に語彙行単位の対称 INT8（`[-127, 127]`＋FP32 行スケール）へ量子化し、VRAM 帯域を 4 分の 1 に削減しつつ FP32 互換の Top-1 精度を維持できること。 | `--lm-head-int8` |
| `FR-INF-03` | CPU SIMD 高速推論 | GPU 非搭載環境でも、AVX2 / NEON / Scalar と固定スレッドプールにより高速推論できること。 | `--cpu-fast [--threads N]` / `FastPackedSpikingRwkv` |
| `FR-INF-04` | $O(1)$ 再帰状態管理 | コンテキスト長に依存しない定数サイズ状態（`GpuRwkvState` / `PackedRwkvState`）を提供し、単一操作で `reset()` および独立ディープコピー `clone_state()` が可能であること。 | `GpuRwkvState::{reset, clone_state}` |
| `FR-INF-05` | 対話・バッチ生成・ハイブリッド層 | 単発生成（`--generate`）、永続状態チャット（`--chat`、`/reset`・`/quit`・`<|think|>` 表示切替）、およびハイブリッド SWA/TTT 層を含むモデル推論をサポートすること。 | `--generate`, `--chat`, `--show-think`, `SNNP0003` |
| `FR-INF-06` | ソフトウェア KV 代替統合 | Layer A（シンボル仮想化）、Layer B（Trie Logit バイアス）、Layer C（自動想起フォーク）および Semantic Salience 自動ピン留めを推論ループに透過統合すること。 | `--symbol-virtualize`, `--trie-bias`, `--auto-recall`, `--auto-salience` |

### 3.2 高速学習・分散学習機能要件

| 要件 ID | 機能区分 | 要件詳細 | 対応 CLI / API |
| :--- | :--- | :--- | :--- |
| `FR-TRN-01` | 高速学習エンジン | 1 Optimizer Step あたり 1 回の 3 値量子化（`StepWeightCache`）、1-Node カスタム STE、Chunked Fused `Linear + CrossEntropy`（`C=1024`）、デバイス常駐メトリクス集計（`DeviceMetricsAccumulator`）、およびダブルバッファ先読みデータローダを統合実行できること。 | `--train-fast [--ce-chunk-tokens C]` |
| `FR-TRN-02` | Fused FP32 / 8-bit AdamW | 単一パス Fused FP32 AdamW および 128 要素ブロック単位 8-bit AdamW（`~2.0625 B/param`）を提供し、マスター重みを厳格に FP32 維持し 1D パラメータ Weight Decay 除外規則を遵守すること。 | `--optim-8bit` / `FastAdamWOptimizer` |
| `FR-TRN-03` | Pure-Rust Multi-GPU Sync-DDP | NCCL 非依存の OS スレッド GPU ピン留め＋Ping-Pong CPU All-Reduce により 2 基以上の GPU で完全同期データ並列学習ができること。既定で大型 2D 勾配（`numel > 4096`）を BF16 ワイヤ圧縮し、`--no-ddp-bf16-sync` で厳密 FP32 同期、`--ddp-overlap` で 16 MiB バケット重複転送を選択可能とすること。 | `--devices 0,1`, `--ddp-bf16-sync`, `--ddp-overlap` |
| `FR-TRN-04` | 事後学習・蒸留・チェックポイント | BF16 混合精度（`--bf16`）、勾配チェックポイント（`--grad-checkpoint`）、応答マスク付き SFT（`--sft`）、GRPO 強化学習（`--grpo`）、知識蒸留（`--kd-teacher`）、再開（`--resume`）、転移学習（`--finetune`）をサポートすること。 | `--bf16`, `--grad-checkpoint`, `--sft`, `--grpo`, `--kd-teacher` |

### 3.3 バイナリ形式・プロファイリング・診断機能要件

| 要件 ID | 機能区分 | 要件詳細 | 対応 CLI / API |
| :--- | :--- | :--- | :--- |
| `FR-FMT-01` | `.snnp` パック形式互換 | `SNNP0001`（v1 レガシー）、`SNNP0002`（v2 動的減衰＋Tied Embedding）、`SNNP0003`（ハイブリッド SWA/TTT）を単一ローダで読み込み、保存時は `.tmp` 経由のアトミック置換を行うこと。 | `--export-packed`, `--load-packed`, `--export-hf` |
| `FR-FMT-02` | `.bin` 学習データセット形式 | `SNNT0001`（`u32`, 4 B/tok）および `SNNT0002`（`u16`, 2 B/tok, `vocab_size <= 65536`）を自動判別し、`< 0.5s` でロードできること。 | `--prepare-data`, `--data-bin` |
| `FR-DIAG-01` | プロファイリング＆VRAM 事前解析 | ゼロ確保の解析的 VRAM・`.snnp` 容量・GPU 適合性診断（`--dry-run-vram`）、GPU/CPU 1 トークンカテゴリ別レイテンシ集計（`--profile-gpu`, `--profile-cpu`）、学習ステップ内訳（`--profile-train`）、長文 $O(1)$ ベンチ（`--bench-context`）、スケール GEMV ベンチ（`--bench-scale`）を提供すること。 | `--dry-run-vram`, `--profile-gpu`, `--profile-cpu`, `--profile-train`, `--bench-context`, `--bench-scale` |
| `FR-DIAG-02` | 数値パリティ検証 | リファレンス実装と高速実装の並列実行により、`max_logits_diff` と Top-1 一致率を自動検証できること。 | `--verify-gpu-fast`, `--verify-packed` |

### 3.4 ハードウェア自動検出とフォールバック要件

SpikeCore は、ビルド時 Feature と実行時ハードウェア検出を組み合わせ、利用可能な最速バックエンドへ自動ルーティングする。

1. **GPU バックエンド優先順位（`snn_kernels::default_gpu_client_with_name`）**:
   - 第 1 優先: `cuda`（`cubecl::Device::cuda(0)` または `--devices` 指定 GPU）
   - 第 2 優先: `vulkan`（`cubecl::Device::vulkan(...)` — NVIDIA/AMD/Intel 汎用）
   - 第 3 優先: `metal`（`cubecl::Device::metal_msl(...)` — macOS Apple Silicon）
   - フォールバック: GPU 非検出または `cpu` ビルド時は、`--gpu-fast` では同一 2-bit リパックバッファ上の決定論的 `"cpu-sim"` へ、通常推論では `FastPackedSpikingRwkv`（`--cpu-fast`）へフォールバック。
2. **CPU SIMD 自動選択（`snn_kernels::cpu_fast::active_simd_isa`）**:
   - `x86_64`: 実行時 `is_x86_feature_detected!("avx2")` により `avx2` を選択、非対応 CPU では `scalar` へフォールバック。
   - `aarch64`: `neon` を選択。
   - その他アーキテクチャ: ポータブルな `scalar` 実装を実行。
3. **混合精度フォールバック（`AmpPolicy::resolve`）**:
   - `--bf16` 指定時に `Device::supports_dtype(FloatDType::BF16)` が `false` の場合、警告ログ（`[WARN][precision]`）を出力して安全に `FP32` へ自動フォールバックする。

---

## 4. 非機能要件

### 4.1 性能目標および実機検証ベースライン

以下は **RTX 5060 Ti 16GB（Blackwell、WSL2 CUDA 13.4）** にて実測・検証済みのベースライン値、および v1.0 以降の非機能性能目標である。

#### モデル基準（TerSpike v2 500M プリセット）
- パラメータ総数: **`493.47M`**（Tied Embedding、うち **`94.96%`** が 3 値量子化）
- 構成: `d_model = 1280`, `n_layers = 22`, `ffn_mult = 4`（`d_ffn = 5120`）, `vocab_size = 16384`, `decay_lora_rank = 64`, ISN `max_spike_level = 2`

#### 実測性能ベースライン＆目標表

| ワークロード | 構成・条件 | 実測値（検証済み） | 比較ベースライン / 改善率 | v1.x 目標 |
| :--- | :--- | :--- | :--- | :--- |
| **GPU 推論（500M）** | `--gpu-fast --lm-head-int8`（RTX 5060 Ti 16GB） | **`72.0–77.7 tok/s`** | `--packed-gpu` (`18.1 tok/s`) 比 **`4.0×–4.3×`** | CUDA Graph 化で `150–250+ tok/s` |
| **GPU 1トークン VRAM I/O** | 500M `--gpu-fast --lm-head-int8` | **`114.44 MB/tok`** | 非イベント駆動密モデル比で大幅削減 | 動的トポロジ枝刈りで `< 95 MB/tok` |
| **GPU `lm_head` レイテンシ** | 500M INT8 vs FP32 | **`422 µs/tok`** | FP32 (`1,211 µs/tok`) 比 **`2.87×`** 高速 | `< 350 µs/tok` |
| **CPU 推論（500M）** | `--cpu-fast --lm-head-int8`（AVX2×8 スレッド） | **`56.2 tok/s`** | 汎用 GPU なしでリアルタイム対話水準 | AVX-512 対応で `70+ tok/s` |
| **CPU 推論（115M / 105.9M）** | `--cpu-fast --lm-head-int8`（AVX2×8 スレッド） | **`189.5–225.4 tok/s`** | ベースライン比 **`12.15×`** 高速化 | `230+ tok/s` |
| **GPU 高速学習（500M）** | `--train-fast` / 2× RTX 5060 Ti Sync-DDP | **`4,283–4,296 tok/s`** | ベースライン (`3,571 tok/s`) 比 **`+20.0%`** | Overlap 最適化で `4,600+ tok/s` |
| **学習フェーズ高速化** | Forward / AdamW 単体改善率 | Forward **`1.62×`** / AdamW **`1.59×`** | ベースライン学習パス比 | 維持・向上 |
| **DDP ストリーミング同期** | 2× RTX 5060 Ti BF16 Wire Sync | **`1,833–1,853 ms`** / step | FP32 同期比 PCIe 帯域半減 | Bucket Overlap で隠蔽 |

> **ボトルネック分析（v1.0 時点）**: `--gpu-fast` 実行時の実効 VRAM I/O は `114.44 MB/tok` であり、RTX 5060 Ti（帯域 ~448 GB/s）のメモリ帯域理論限界は ~0.26 ms/tok である一方、実測の ~13 ms/tok の大半（約 10 ms/tok）は CubeCL 0.11.4 の Rust ホスト側カーネルディスパッチ遅延に起因する。これを解消する **CUDA Graph キャプチャ**が v1.1 の最重要ロードマップ項目である。

### 4.2 メモリ・ストレージ制約

| 指標 | 500M 実測値 | 制約・保証内容 |
| :--- | :--- | :--- |
| **`.snnp`（`SNNP0002`）ディスクサイズ** | **`207 MB`** | FP32 換算比 **`9.11×` 圧縮**（105.9M はさらに小型、3B でもコンシューマ SSD/VRAM に収容可能） |
| **$O(1)$ 再帰状態サイズ（`GpuRwkvState`）** | **`880 KiB`（`901,120 B`）** | `22 * (4 * 1280 + 5120) * 4 B`。コンテキスト長 1K / 64K / 1M のいずれでも**完全定数・KV キャッシュ増加ゼロ** |
| **ホスト RAM 削減（`SNNT0002`）** | **`-9.31 GiB` 削減** | 大規模事前学習コーパスを `u32` からネイティブ `u16` 格納へ移行 |
| **学習 VRAM 削減（`StepWeightCache` BF16）** | **`-1.87 GiB` 削減** | BF16 混合精度時、`w_q_f32` を即時解放し `w_q_bf16` のみ保持 |
| **最適化状態 VRAM 削減（`--optim-8bit`）** | **`2.0625 B/param`** | FP32 AdamW（`8.0 B/param`）比 **`74.2%` 削減**（500M で約 `2.93 GiB` 節約） |

### 4.3 厳格 FP32 精度境界（数値安定性不変条件）

BitNet b1.58 および Spiking-RWKV の学習崩壊・推論ドリフトを防止するため、以下の計算要素は BF16/INT8 有効時であっても**例外なく FP32 で演算・保持**しなければならない。

1. **マスター重み（`Param<Tensor<D>>`）**: BitNet STE における微小勾配更新の消失（Stuck Weights）を防ぐため常に `DType::F32`。
2. **LayerNorm 平均・分散・逆標準偏差（`ln1`, `ln2`, `ln_out`, `ttt_norm`）**: 常に FP32 リダクション。
3. **量子化スケール（AbsMean `gamma`、AbsMax `alpha`、行スケール `row_scales`）**: 常に FP32 算出・保持。
4. **RWKV 時間減衰および再帰状態（`time_decay_raw`, `exp(-exp(w))`, `state_norm_scale`, `time_state`, `time_lif_v`, `channel_lif_v`）**: 長期記憶の指数減衰と LIF 閾値判定精度を守るため常に FP32。
5. **CrossEntropy / Max-Shift LogSumExp / Softmax / GRPO・KD 損失**: オーバーフロー・アンダーフロー防止のため常に FP32。
6. **Sync-DDP 小型・1D 勾配（`numel <= 4096`）**: LayerNorm・バイアス・`time_decay_raw` は常に FP32 ワイヤ転送＋FP64 決定論的平均。

### 4.4 決定性・パリティ・信頼性・オフライン性

- **推論パリティ**: 500M `--gpu-fast --lm-head-int8` において、CPU リファレンス（`PackedSpikingRwkv`）に対し **`16/16`（100%）Top-1 トークン完全一致**を確認済み。GPU カーネル内 INT8 丸めは IEEE-754 `round_ties_even_cube` により CUDA / Vulkan / Metal / CPU 間でビット互換を保証する。
- **学習パリティ**: `--train-fast`（Sync-DDP 含む）において 20 ステップ連続実行で **NaN 発生 0 件**、ベースラインに対する `loss` / `val_loss` / `w_zero` の厳密一致を確認済み。
- **クラッシュ耐性**: `.snnp`、`.safetensors`、`config.json`、`trainer_state.json` の全ファイル保存は一時ファイルへの書き出し＋`flush` 後にアトミック `rename` を行い、電源断・強制終了時のチェックポイント破損を防止する。
- **完全オフライン動作**: モデルのロード・推論・学習・外部記憶（SQLite/NDJSON）・Web Cockpit の全機能がインターネット接続なしで完結する。

---

## 5. OSS 公開・配布パッケージ設計

### 5.1 配布アーティファクトマトリクス

エンドユーザー（非 Rust 開発者）と開発者（SDK/OSS コントリビュータ）の双方をカバーするため、以下のパッケージ体系を採用する。

| プラットフォーム | 配布形式 | ファイル名規約 | 収録バックエンド | 対象ユーザー |
| :--- | :--- | :--- | :--- | :--- |
| **Windows x64** | **MSI インストーラ（推奨）** | `SpikeCore-vX.Y.Z-x64.msi` | Vulkan + CUDA 動的対応 + CPU AVX2 | 一般ユーザー・企業端末・GUI/CLI 利用者 |
| **Windows x64** | **ポータブル単体 EXE** | `SpikeCore-vX.Y.Z-win-x64-portable.zip`（内包 `spikecore.exe`） | CPU AVX2 + Vulkan（または CUDA 別ビルド） | 管理者権限なし環境・USB 持ち運び・CI |
| **Windows x64** | **Winget パッケージ** | `TerSpike.SpikeCore`（`.msi` を参照） | MSI と同一 | パワーユーザー・自動プロビジョニング |
| **Linux x64 / ARM64** | **TAR.GZ / `.deb`** | `spikecore-vX.Y.Z-linux-{x64,arm64}-{cuda,vulkan,cpu}.tar.gz` | CUDA / Vulkan / CPU | サーバー・WSL2・学習クラスタ |
| **macOS ARM64** | **PKG / Homebrew** | `SpikeCore-vX.Y.Z-macos-arm64.pkg` | Metal + CPU NEON | Apple Silicon 開発者・研究者 |
| **Rust 開発者** | **crates.io** | `snn-core`, `snn-kernels`, `snn-model`, `snn-harness` | Feature フラグ選択 | Rust アプリケーション組み込み |

### 5.2 Windows `.msi` インストーラ機能設計

Windows エンドユーザーがダウンロードから 1 分以内に `.snnp` モデルを動かせる UX を実現する。

1. **インストールディレクトリ構成**:
   - システム領域（管理者・読み取り専用）: `C:\Program Files\SpikeCore\`（`bin\spikecore.exe`、`LICENSE-MIT`、`LICENSE-APACHE`、`README.txt`、`.snnp` アイコンリソース）
   - ユーザーデータ領域（書き込み可能）: `%LOCALAPPDATA%\SpikeCore\`（モデル保存先 `models\`、L1 SQLite メモリ `memory\`、CubeCL カーネルキャッシュ `cache\`、ログ `logs\`）
2. **システム PATH 自動登録**:
   - 既定で有効（カスタマイズ可能 Feature）。インストール直後から PowerShell / コマンドプロンプト / Windows Terminal で `spikecore --version` や `spikecore --load-packed model.snnp --gpu-fast --chat` が実行可能。
3. **`.snnp` ファイル関連付け（Shell Integration）**:
   - レジストリへ `.snnp`（ProgID: `SpikeCore.Model.1`）を登録し、専用アイコンを表示。
   - エクスプローラの右クリックメニュー（コンテキストメニュー）に以下を追加（オプトアウト可能 Feature）:
     - `Open Chat with SpikeCore`（ターミナルで `--load-packed "%1" --gpu-fast --chat` を起動）
     - `Inspect Model Info`（モデル構成・圧縮率・$O(1)$ 状態サイズ・減衰診断を表示）
4. **アップグレードとアンインストール**:
   - WiX `UpgradeCode` GUID を固定し、`MajorUpgrade` による上書きインプレース更新をサポート。
   - アンインストール時は `Program Files\SpikeCore\` と PATH / `.snnp` 関連付けを完全に撤去し、ユーザーがダウンロードした `%LOCALAPPDATA%\SpikeCore\models\` はデフォルトで保護する（誤削除防止）。

### 5.3 CUDA / Vulkan ランタイム検出・フォールバック戦略

エンドユーザーの Windows PC は「NVIDIA ドライバのみ（CUDA Toolkit 未導入）」「AMD/Intel GPU」「GPU なし仮想環境」など多様であるため、**「Zero-Dependency Out-of-the-Box（事前 SDK インストール不要で必ず動く）」**を設計原則とする。

- **既定 `.msi` バイナリ戦略**:
  - **Vulkan + CPU AVX2 統合版**、または **CUDA 動的ロード＋CPU AVX2 フォールバック版** の 2 フレーバー（あるいは MSI Feature 選択で `spikecore.exe` 起動時に `nvcuda.dll` / `nvrtc` / `vulkan-1.dll` の存在をプローブして最適サブバイナリまたはバックエンドへディスパッチするランチャ構成）を提供する。
  - CUDA ランタイム DLL（`nvcuda.dll` / NVRTC）が未導入でもクラッシュせず、明確なガイダンスメッセージとともに Vulkan または `--cpu-fast`（AVX2×8 で 500M `56.2 tok/s`）へ自動切替する。
  - Visual C++ 再頒布可能パッケージ（UCRT / `vcruntime140.dll`）は、ポータブル `.exe` 向けに静的リンク（`+crt-static`、対応可能な依存構成時）または `.msi` 内の Merge Module / 事前チェックで欠損エラーを防止する。

### 5.4 OSS ライセンスおよびコントリビューション構成

- **ライセンス**: Rust エコシステム標準の **`MIT OR Apache-2.0`** デュアルライセンスを採用（`Cargo.toml` 記載済み）。商用製品組み込み・企業内再配布・学術利用の障壁を最小化する。
- **リポジトリ公開構成**:
  - `LICENSE-MIT` / `LICENSE-APACHE`: デュアルライセンス全文
  - `README.md`: クイックスタート（Windows MSI / Winget / Cargo）、実測ベンチマーク、アーキテクチャ概要
  - `CONTRIBUTING.md`: コーディング規約、パリティテスト実行手順（`cargo test` / `--verify-gpu-fast`）、PR チェックリスト
  - `SECURITY.md`: 脆弱性報告フロー、署名検証手順
  - `docs/GPU_ENGINE_BASIC_DESIGN.md`（本書）および `docs/GPU_ENGINE_DETAILED_DESIGN.md`（詳細設計書）
  - バージョニング: Semantic Versioning 2.0.0（`.snnp` フォーマットのマジックバージョン `SNNP000x` は後方互換読み込みを維持）

---

## 6. セキュリティ・プライバシー・テレメトリ方針

### 6.1 完全ローカル実行・ゼロテレメトリ

- **外部通信ゼロ（Air-Gapped Ready）**: SpikeCore バイナリは、起動時・推論時・学習時・クラッシュ時のいずれにおいても、**一切のテレメトリ、利用統計、自動アップデート問い合わせ、モデル内容の外部送信を行わない**。
- **ローカル Web Cockpit の境界制御**: `snn-harness` が提供する Web Cockpit UI（Axum）は既定でループバックアドレス `127.0.0.1` のみにバインドし、明示的なオプション指定なしに LAN/外部へ公開しない。
- **外部記憶データの主権**: L1 SQLite（`MemoryStore`）および L3 NDJSON/DuckDB トレースはすべてローカルファイルシステム（`%LOCALAPPDATA%\SpikeCore\` またはユーザー指定パス）に平文または OS 標準暗号化（BitLocker 等）下で保存され、ユーザーが任意に削除・エクスポートできる。

### 6.2 配布物の完全性検証とコード署名

- **SHA-256 チェックサム**: GitHub Releases の全配布物（`.msi`, `.exe`, `.zip`, `.tar.gz`, `.pkg`）に対して `SHA256SUMS.txt` を自動生成・公開し、ドキュメントに PowerShell `Get-FileHash` 検証コマンドを明記する。
- **Windows Authenticode コード署名**: 公式リリースの `.msi` および `.exe` に対し、Azure Trusted Signing または EV コード署名証明書による Authenticode 署名＋RFC 3161 タイムスタンプ付与を実施し、Windows Defender SmartScreen 警告を抑止する。
- **ビルド来歴証明（SLSA / Attestation）**: GitHub Actions の Artifact Attestations（Sigstore）を有効化し、公開バイナリが公式リポジトリの特定コミットから改ざんなくビルドされたことを暗号学的に検証可能とする。

### 6.3 入力・ファイルパーサの堅牢性

- **`.snnp` パーサ検証**: 読み込み時に 8 バイトマジック検証、Config JSON 長さ上限チェック（`0 < cfg_len <= 16 MiB`）、全ハイパーパラメータの有限性・正値性検証（`beta in [0, 1]`, `v_th > 0`, `surrogate_alpha > 0`, `max_spike_level >= 1`）、ブロック数整合性、および配列要素数の厳密一致（`read_f32_vec_exact`）を強制し、細工されたバイナリによる OOM やパニック・メモリ破壊を防止する。
- **`.bin` データセット検証**: `SNNT0001`/`SNNT0002` ヘッダ（20 バイト）と実ファイルサイズの厳密照合、`u16` 時の `vocab_size <= 65536` 上限チェックを行う。
- **`unsafe` コードの最小化**: Rust のメモリ安全性を基盤とし、`unsafe` ブロックは CubeCL `BufferArg::from_raw_parts`、CPU SIMD イントリンシック（`std::arch`）、および `CpuThreadPool` の排他スライス分割に限定し、すべて安全不変条件（`// SAFETY:`）を明記する。

---

## 7. ロードマップ

```mermaid
flowchart LR
    V10["v1.0: OSS 公開 & Windows MSI / EXE 正式リリース (SpikeCore 基盤確立)"]
    V11["v1.1: CUDA Graph キャプチャ & 起動遅延解消 (500M 150-250+ tok/s 目標)"]
    V12["v1.2: C-ABI 共有ライブラリ & Python / Node バインディング (libspikecore / spikecore-py)"]
    V13["v1.3: GUI コックピット同梱 & 動的トポロジ推論完全対応 (可変 d_ffn_per_layer GPU 最適化)"]

    V10 --> V11 --> V12 --> V13
```

| フェーズ | マイルストーン | 主要成果物・技術目標 |
| :--- | :--- | :--- |
| **Phase 1（v1.0）** | **OSS 公開 & Windows `.msi` / `.exe` 正式リリース** | `SpikeCore` ブランド統一、WiX v4 `.msi` インストーラ・単体 `.exe`・Winget 公開、GitHub Actions CI/CD 署名パイプライン、`.snnp` 関連付け、`--gpu-fast`（500M `72–78 tok/s`）＆`--cpu-fast`（`56 tok/s`）安定提供。 |
| **Phase 2（v1.1）** | **CUDA Graph キャプチャ & カーネル融合高度化** | 1 トークン推論の全カーネル列（22 層分）を CUDA Graph（および Vulkan Secondary Command Buffer）へキャプチャし、約 `10 ms/tok` の CubeCL Rust ホストディスパッチ遅延を排除。500M で `150–250+ tok/s`（帯域律速領域）へ到達。 |
| **Phase 3（v1.2）** | **C-ABI / Python / 多言語 SDK 公開** | `spikecore.dll` / `libspikecore.so` / `libspikecore.dylib` の安定 C-ABI、PyO3 ベース `spikecore` Python パッケージ（PyPI 配布）、OpenAI 互換ローカル HTTP API サーバ（`spikecore serve`）を提供。 |
| **Phase 4（v1.3）** | **GUI コックピット同梱 & 動的トポロジ完全統合** | Web Cockpit UI のネイティブデスクトップ同梱（システムトレイ起動）、二相睡眠で進化した可変 `d_ffn_per_layer` モデルの `FastGpuSpikingRwkv` / `SNNP0003` ネイティブ高速推論、および AVX-512 / Apple Metal 最適化。 |

---

## 関連文書 / Related Documents

- 詳細設計書 / Detailed Design: [GPU_ENGINE_DETAILED_DESIGN.md](./GPU_ENGINE_DETAILED_DESIGN.md)
- 105M モデルカード（参考実績） / 105M Model Card: [HF_MODEL_CARD_105M.md](./HF_MODEL_CARD_105M.md)
