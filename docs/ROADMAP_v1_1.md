# TerSpike / SpikeCore Revised Research & Engineering Roadmap v1.1
# TerSpike / SpikeCore 改訂ロードマップ v1.1（予算制約適合・5大原則・Go/No-Go ゲート仕様）

> **English Abstract (Prior-Art & Technical Governance Summary)**: Roadmap v1.1 adapts the public TerSpike / SpikeCore development plan to realistic single-node / Colab GPU budgets while locking five non-negotiable engineering invariants: (1) **Architectural Purity** — mainline stays strictly KV-cache-free ($O(1)$ recurrent state) and multiplication-free compatible (`Spiking-RWKV × BitNet b1.58`) for commodity GPU/CPU and future Edge/FPGA targets, explicitly rejecting local Attention or TTT-Linear grafting in mainline; (2) **P0 Scale Separation** — multi-family from-scratch ablations (`dense-rwkv` vs `no-spike-ternary` vs standard TerSpike under `--no-cli-assist`) are completed exclusively at `105.9M` (`scripts/run_p0_ablation_105m.sh`), preserving `500M` GPU budget for the main pretraining run and the `500M × 30B tok` vs `3B × 5B tok` capital-allocation gate; (3) **SpikeCore Priority & Withdrawal Gate** — output-head separation (`--lm-head-int8`) and kernel launch/dispatch reduction (Experiments 01–02 in `colab/bench_gpu_fast_all.sh`) precede `ChannelMix.k_proj` column-selection kernels (`int8-zero` / `teal` / `wina`, Experiments 03–04), which are adopted **only** if mask validation yields `PPL degradation <= 1.0%` AND real hardware wall-time + `J/tok` improve (immediate withdrawal on slowdown); (4) **Distillation vs. Pure-Blood Sleep Boundary** — external teacher distillation is permitted during offline vessel creation (pretraining / `3B` transfer / `7B` conversion), whereas deployed nighttime `Sleep Engine` (`crates/snn-cli/src/sleep.rs`) strictly enforces zero external teachers (deterministic verification only), physically disjoint Calibration vs. Holdout Wake Gate validation partitions, and automated `eval_80` / unverified-L1 contamination blocks; and (5) **7B Role & Long-Context Evaluation** — `7B` is fixed as a weight-conversion / distillation / calibration slot (zero from-scratch pretraining), and long-context evaluation centers on $O(1)$ operational reliability with the external memory harness (`Salience + L1/L2 SQLite`) via the 64-session interleaved incident benchmark (`eval/bench_64_sessions.py`) with fair Transformer comparison under identical SQLite corpora and tool budgets. Dual-licensed under `MIT OR Apache-2.0`.

**対象リポジトリ**: `terspike`（Rust / Burn 0.22.1 / CubeCL 0.11.4）  
**ステータス**: Active Governance Specification (`v1.1`)  
**関連設計書**: [設計書 v2](./design_snn_bitnet_v2.md) / [SpikeCore GPU 詳細設計](./GPU_ENGINE_DETAILED_DESIGN.md) / [二相睡眠（NREM/REM）設計](./BIPHASIC_SLEEP_DESIGN.md) / [評価ガイド](../eval/README.md)

---

## 1. 改訂の背景と狙い

`v0.1.0-alpha` において、TerSpike / SpikeCore は以下を実証済みである。

- `105.9M` ゼロ学習（蒸留なし）での収束（Val PPL `12.35`、発火率 `~6.0%`、重みゼロ率 `~33.4%`、実質有効シナプス率 $\rho_{\text{eff}} \approx 4.0\%$）
- 2-bit パック（`.snnp`）・$O(1)$ 状態（`115m`: 288 KiB、`500m`: 880 KiB、`3b`: 2.66 MiB）・`--gpu-fast` / `--cpu-fast` のビット一致検証
- 外部記憶ハーネス（`crates/snn-harness`: Semantic Salience Auto-Pinning + L1/L2 SQLite + L3 DuckDB）および二相睡眠（NREM/REM）プロトタイプ

一方で、外部レビュー・公開提案を踏まえて「限られた GPU 予算で再現性の高い科学的証拠と実運用価値を最速で積み上げる」ために、**アーキテクチャの純血性・実験スケールの分離・最適化の撤退基準・睡眠の衛生境界・評価軸**を明文化したものが本 **ロードマップ v1.1** である。

---

## 2. 5大原則（Core Architectural & Experimental Principles）

### 原則 1：アーキテクチャ不変条件（Edge / FPGA 直結・純粋 $O(1)$・乗算レス互換）

- **メインライン不変条件**:
  - **完全 KV-キャッシュレス（$O(1)$ 再帰状態）** かつ **乗算レス推論互換（スパイク $\{0,1\}$ / ISN 整数スパイク × $\{-1,0,+1\}$ 3値重み）** を厳守する。
  - **メインラインへの Local Attention・Sliding-Window Attention・TTT-Linear 等のハイブリッド接ぎ木は一切行わない**。これにより、汎用 GPU/CPU だけでなく将来の Edge / FPGA / 乗算レス専用回路への展開パスを無傷のまま維持する。
- **弱点の外化原則**:
  - 厳密な長文コピー・UUID/設定値のピン留め・四則演算・構文検証はモデル内部へ Attention を足して解くのではなく、Rust ネイティブの外部ハーネス（`crates/snn-harness`: Semantic Salience + L1/L2 SQLite + 決定論的ツール群）へ外化する。
- **FP32 数値境界の保護**:
  - 潜在マスター重み $W$、LayerNorm、残差ストリーム、AbsMean/AbsMax スケール、`time_decay_raw` / `decay_t`、融合 LIF / TimeDecay スキャン内部レジスタ、Chunked Cross-Entropy の LogSumExp は完全 FP32 を維持する。

---

### 原則 2：P0 アブレーションのスケール分離と `500M` 予算集中

- **アブレーションは `105.9M`（`--preset 115m`）で完結させる**:
  - 同一データ・同一語彙（`v2_bpe16k.json`）・同一乱数シード・同一ステップ予算の下で、以下 3 系統をゼロから比較する（実装：[scripts/run_p0_ablation_105m.sh](../scripts/run_p0_ablation_105m.sh)）。
    1. **Standard FP/Dense RWKV** (`--preset 115m --dense-rwkv`)
    2. **Non-Spiking Ternary RWKV** (`--preset 115m --no-spike-ternary`：重み 3 値化のみ維持し、LIF を連続 SiLU ＋ `Int8BitLinear` へ置換)
    3. **Standard TerSpike** (`--preset 115m`：LIF/ISN スパイク ＋ BitNet b1.58 3 値重み)
  - 純粋モデル能力の分離を担保するため、評価時は **`--no-cli-assist`**（エイリアス `--pure-model`：Auto-Salience / Symbol Virtualization / Trie Bias / Auto-Recall を完全 OFF）を必須化する。
- **`500M` GPU 予算の集中と投資判断ゲート**:
  - `500M` スケールで重複アブレーション（Dense 500M 等の別系統ゼロ学習）は行わない。
  - `500M` 予算は **本戦事前学習ラン** と、その損失曲線・実務ベンチ推移に基づく **`500M × 30B tok`（深く焼く） vs `3B × 5B tok`（器を大きくする）の投資判断ゲート** に集中配分する。

---

### 原則 3：SpikeCore 最適化の優先順位と撤退ゲート（Withdrawal Gate）

SpikeCore（`--gpu-fast`）の高速化は推測ではなく実機プロファイル（`GpuStepProfile` の 6 バケット：`dispatch_us`, `bit_linear_us`, `int8_bit_linear_us` + `cmix_k_proj_us`, `lif_rwkv_us`, `lm_head_us`, `d2h_sync_us`）に基づき、以下の優先順位で段階実行する（実装：[colab/bench_gpu_fast_all.sh](../colab/bench_gpu_fast_all.sh)）。

1. **最優先（Experiments 01 & 02）— 出力ヘッド分離 ＆ カーネル起動オーバーヘッド削減**:
   - **Experiment 01（3 段階分離計測）**: 同一プロンプト・同一シードで `--packed-gpu` / `--gpu-fast`（FP32 `lm_head`） / `--gpu-fast --lm-head-int8` を並列比較し、「本体エンジン高速化」と「出力ヘッド INT8 化」の寄与を完全分離する。あわせて `nvidia-smi` 高頻度ポーリングにより Prefill 時間・Decode `tok/s`・`p50`/`p95` 遅延・Peak VRAM・平均 GPU 電力（W）・**`J/tok`** を記録する。
   - **Experiment 02（ディスパッチ削減）**: CubeCL 0.11.4 内の 1-token デコード経路から不要な中間同期・小粒カーネル起動を削減し、`max_logits_diff < 1e-4` と Top-1 100% 一致を保ったまま実測 `dispatch_us` を圧縮する。
2. **次段・条件付き（Experiments 03 & 04）— `ChannelMix.k_proj` 列選択 GPU カーネルと即時撤退ゲート**:
   - **Experiment 03（マスク品質スイープ）**: `--cmix-k-prune-mode int8-zero|teal|wina` を `--cmix-k-sparsity 0.125, 0.25, 0.375, 0.50` でスイープし、固定評価ウィンドウでの PPL 劣化を計測する（`int8-zero` は理論上ビット完全一致 `max_abs_diff < 1e-6` の健全性基準を兼ねる）。
   - **Experiment 04（実機カーネル採用ゲート）**: GPU 列選択カーネルの本採用は **以下の 2 条件を両方満たす場合のみ** とする。
     - **品質関門**: `PPL 悪化 <= 1.0%`（かつ `eval_80` / 64 案件ベンチの劣化なし）
     - **実測効率関門**: 実機ハードウェアでの **ウォールタイム（`tok/s`・`p50`/`p95`）および `J/tok` がベースライン比で両方明確に改善**
   - **即時撤退ルール**: マスク検証で `PPL 悪化 > 1.0%` となるか、列選択オーバーヘッドにより実機速度または `J/tok` が悪化した場合は **即座に撤退（Withdrawal）** し、Experiment 01–02 のクリーンな経路を維持する。

---

### 原則 4：外部教師蒸留（開発フェーズ）と純血睡眠（運用フェーズ）の厳格な境界

| ライフサイクル | 外部教師モデル（KD） | 学習データソース・検証器 | 目的 |
| :--- | :---: | :--- | :--- |
| **開発・器（Vessel）生成**<br>（事前学習 / `3B` 転移 / `7B` 変換） | **許可**（予算効率優先） | 大規模コーパス + 外部教師ロジット/生成（オフライン構築） | 基礎言語能力・初期回路の高速立ち上げ |
| **運用時の夜間睡眠（Sleep Engine）**<br>（[crates/snn-cli/src/sleep.rs](../crates/snn-cli/src/sleep.rs)） | **厳禁（ゼロ外部教師）** | **決定論的検証器のみ**（`rustc` / `calc` / 厳密ルール検証）＋ L2 確定知識 ＋ 基礎コーパス混合 | 外部 API/教師に依存しない自律適応とモデル崩壊防止 |

さらに、`Sleep Engine` には以下の **データ衛生・リーク遮断不変条件** を強制する。

1. **物理的完全分離（Calibration/Pruning vs. Holdout Wake Gate）**:
   - NREM の重要度計測（`profile_ffn_importance` / `measure_layer_contribution`）に使う検証トークン範囲（Calibration スライス + 独立 `cal_seed`）と、起床昇格判定（`val_loss_before` / `val_loss_after` / `NightmareDetector` / Atomic Wake Gate）に使う検証トークン範囲（Holdout スライス + 独立 `wake_seed`）を **物理オフセットで完全分割（重複トークン数 = 0）** する。
2. **評価セットおよび未検証記憶の汚染遮断**:
   - [`eval/eval_80.jsonl`](../eval/eval_80.jsonl) の問題 ID / 正規化テキストハッシュ、および未検証 L1 エントリ（`source == "auto_salience"` / `tier == "L1"` / `promoted == false`）を夢見・リプレイ候補から自動除外し、除外件数を世代ログへ記録する。

---

### 原則 5：`7B` の位置づけ固定と長文脈評価軸の再定義

- **`7B` の役割固定（ゼロから事前学習しない）**:
  - `7B` 規模のゼロから事前学習は予算対効果が見合わないため計画から除外する。
  - `7B` は **公開 RWKV 系重みからの 3 値化変換・蒸留・キャリブレーション枠** として位置づけを固定し、M4 Max 等のユニファイドメモリ環境での長文運用・検証スロットとする。
- **長文脈評価の主軸：$O(1)$ メモリ × 外部記憶ハーネスの 64 案件インターリーブ実務評価**:
  - Attention 型モデル土俵の生トークン針探し（Needle-in-a-Haystack）を主 KPI にせず、エッジ／常駐エージェントとしての本質的価値である **「多案件インターリーブ運用における $O(1)$ 状態＋外部記憶ハーネスの実務精度・無混入性・省エネルギー性」** を主軸に据える。
  - 評価スイート（[eval/generate_64_incidents.py](../eval/generate_64_incidents.py) / [eval/bench_64_sessions.py](../eval/bench_64_sessions.py)）により、`1 -> 8 -> 64` 案件のセッション切替・状態保存/復元・`/reset` 後再開を、以下 4 統制条件で比較する。
    - **Condition 0 (`rule_sqlite`)**: 決定論的ルールパーサ＋SQLite のみ（ゼロ LLM — 自然言語訂正・曖昧保留におけるモデル寄与を分離）
    - **Condition 1 (`model_only`)**: モデル単体（`--no-cli-assist`、外部記憶・ツール OFF）
    - **Condition 2 (`model_memory`)**: モデル＋外部記憶（Salience L1 / 検証済 L2 SQLite）
    - **Condition 3 (`model_memory_tools`)**: モデル＋外部記憶＋固定 4 ツール（同一ツール呼出予算上限）
  - **公平な小型 Transformer 比較**: `--backend openai-http` / `--backend cmd` アダプタを通じ、`Qwen2.5-0.5B-Instruct` 等の小型 Transformer にも **完全に同一の SQLite 検索コーパス・同一ツールスキーマ・同一ツール予算上限** を与え、以下の 6 指標で正面比較する。
    1. 案件間の情報混入件数（Cross-session contamination、目標 **`0`**）
    2. 最新値の完全一致率（Latest-value exact match rate）
    3. 欠損・矛盾時の保留正解率（Hold-on-missing-evidence accuracy）
    4. 外部記憶込みの総メモリフットプリント（RAM [モデル状態 / SQLite 分離] + VRAM）
    5. セッション数 `1 / 8 / 64` 横断のレイテンシ `p50` / `p95`（ms）
    6. 成功タスクあたり消費エネルギー（**`J/success`** = 失敗・リトライ含む全試行の総ジュール ÷ 成功件数、`success == 0` 時は **`N/A`**；GPU 単体 `nvidia-smi` とシステム全体電力を分離計測）

---

## 3. P0 / P1 / P2 実行スケジュール

### Phase P0：科学的土台・計測基盤・衛生修正（最優先・低予算完結）

| タスク ID | 内容 | 対象スクリプト / コード | 完了条件（Exit Criteria） |
| :--- | :--- | :--- | :--- |
| **P0-1** | Sleep 検証リーク修正 ＆ 純血睡眠ガード実装 | [crates/snn-cli/src/sleep.rs](../crates/snn-cli/src/sleep.rs) | Calibration / Holdout 重複トークン `0` テスト通過；`eval_80` / 未検証 L1 除外テスト通過 |
| **P0-2** | `--no-cli-assist` / `--no-spike-ternary` / `--cmix-k-prune-*` 実装 | `crates/snn-model`, `crates/snn-cli` | CPU 単体テスト 100% 通過；`SNNP0002` 後方互換維持 |
| **P0-3** | `105.9M` 3 系統ゼロ学習アブレーション実行 | [scripts/run_p0_ablation_105m.sh](../scripts/run_p0_ablation_105m.sh) | `dense-rwkv` / `no-spike-ternary` / `terspike` の PPL・`eff_ops`・`tok/s`・`J/tok` 比較表確定 |
| **P0-4** | SpikeCore Experiments 01–03 実機ベンチ（GPU 空き時） | [colab/bench_gpu_fast_all.sh](../colab/bench_gpu_fast_all.sh) | 3 段階速度/電力分離表 ＋ `int8-zero`/`teal`/`wina` マスク PPL 表確定 |
| **P0-5** | 64 案件インターリーブ実務ベンチ基盤整備 ＆ ベースライン取得 | [eval/bench_64_sessions.py](../eval/bench_64_sessions.py) | `--self-test` PASS；`rule_sqlite` + TerSpike + 小型 Transformer 比較表取得 |

### Phase P1：`500M` 本戦完走・資本配分ゲート・SpikeCore 選別適用

| タスク ID | 内容 | 対象・成果物 | 完了条件（Exit Criteria） |
| :--- | :--- | :--- | :--- |
| **P1-1** | `500M` 事前学習本戦（5B tok マイルストーン）＋ SFT/RFT | `500M` `.snnp` チェックポイント | `eval_80` ＆ 64 案件ベンチ（4 条件）で `105.9M` 比の明確な向上 |
| **P1-2** | **投資判断ゲート**：`500M × 30B tok` vs `3B × 5B tok` | 学習曲線・評価レポート | 下記 Gate G2 の定量指標に基づき主投資先を 1 本化 |
| **P1-3** | SpikeCore Experiment 04 採否判定（`ChannelMix.k_proj`） | `crates/snn-kernels`, `crates/snn-model` | Gate G3 通過時のみ採用、未達時は即撤退して Exp 01–02 経路を固定 |
| **P1-4** | 15M〜100M 純血二相睡眠（NREM/REM）A/B 実証 | [scripts/bench_sleep_grow.sh](../scripts/bench_sleep_grow.sh) | Disjoint Holdout 基準で固定サイズ対照群との優位性・無退行を検証 |

### Phase P2：スケール展開（`3B` 主力 or `500M` 熟成 ＋ `7B` 変換枠 ＋ 実機 Edge/FPGA 展開）

| タスク ID | 内容 | 方針・制約 | 完了条件（Exit Criteria） |
| :--- | :--- | :--- | :--- |
| **P2-1** | Gate G2 採択モデル（`500M × 30B` または `3B × 5B` + 開発時 KD）の本格仕上げ | 原則 1（純粋 $O(1)$・乗算レス互換）厳守 | `eval_80`・64 案件（混入 `0`・高保留精度・低 `J/success`）公開 |
| **P2-2** | `7B` 変換・蒸留・キャリブレーション枠の構築 | 原則 5（ゼロから事前学習なし、公開 RWKV 系重み起点） | 2-bit `.snnp` 変換・M4 Max / ローカル長文実務ベンチ検証 |
| **P2-3** | 運用環境での純血夜間睡眠（ゼロ外部教師）連続運転検証 | 原則 4（決定論的検証器のみ・悪夢自動ロールバック） | 複数世代にわたり Holdout / `eval_80` 無退行を実証 |
| **P2-4** | Edge / FPGA 乗算レス推論リファレンス展開 | 2-bit Column-major / BitPlane 仕様流用 | 消費電力（System `J/success`）での優位性を実測公開 |

---

## 4. Go / No-Go・撤退ゲート一覧（Quantitative Decision Gates）

| ゲート | 判定タイミング | Go（続行・採用）条件 | No-Go / 撤退（Withdrawal）アクション |
| :--- | :--- | :--- | :--- |
| **Gate G1**<br>*105.9M アブレーション健全性* | P0-3 完了時 | TerSpike が `no-spike-ternary` 比で実質演算密度 $\rho_{\text{eff}} < 10\%$ を維持しつつ、PPL 劣化が許容範囲内で実機 `J/tok` またはメモリ帯域優位を示す | LIF 閾値・減衰初期化・ISN 離散段数（$D=1$ vs $D=2$）を `105.9M` 内で再調整（`500M` への無駄な横展開を禁止） |
| **Gate G2**<br>*`500M × 30B` vs `3B × 5B` 資本配分* | P1-1（`500M` 5B tok 到達時） | `500M` の Val Loss 勾配が十分急かつ 64 案件ベンチ（Cond 3）でボトルネックが知識量なら **`500M × 30B`** へ継続投資；`500M` が早期飽和し表現容量が律速なら **`3B × 5B`（開発時 KD 併用）** へ切替 | 両方を中途半端に並走させない（予算枯渇防止） |
| **Gate G3**<br>*`ChannelMix.k_proj` 列選択撤退ゲート* | P0-4 / P1-3 | Exp 03 マスク検証で **`PPL 悪化 <= 1.0%`** **かつ** Exp 04 実機計測で **ウォールタイム（`tok/s`, `p50`/`p95`）と `J/tok` の両方が明確に改善** | **即時撤退**：列選択カーネルを非採用とし、Exp 01–02（`--lm-head-int8` + ディスパッチ削減）を正式デフォルトに固定 |
| **Gate G4**<br>*純血睡眠（Sleep Engine）昇格ゲート* | 各夜間睡眠世代終了時 | Disjoint Holdout Val Loss 無悪化 ＋ `eval_80 --no-llm-judge` 無退行 ＋ $\rho_{\text{eff}} < 10\%$ ＋ 発火率 $[1\%, 35\%]$ ＋ 外部教師 0・汚染件数 0 | `ABORT_NIGHTMARE` により分身を即破棄し、本番 `.snnp` とマスター FP32 重みを無傷維持 |
| **Gate G5**<br>*64 案件実務運用リリースゲート* | P1 / P2 各マイルストーン | Cond 3 (`model_memory_tools`) にて `N=64` 案件の **情報混入 `0` 件**、Cond 0 (`rule_sqlite`) ＆ Cond 1 (`model_only`) を明確に上回る最新値一致率・保留正解率、かつ小型 Transformer 比較でメモリ／`J/success` 優位 | ハーネスの検索粒度・Salience しきい値・ツール検証ロジックを見直し、混入 `0` を達成するまで公開昇格を保留 |

---

## 5. 実装済みツール・スクリプト一覧（Verification Cross-Reference）

| 役割 | パス | オフライン / ゼロ GPU 検証コマンド |
| :--- | :--- | :--- |
| P0 `105.9M` 3 系統アブレーション | [scripts/run_p0_ablation_105m.sh](../scripts/run_p0_ablation_105m.sh) | `bash scripts/run_p0_ablation_105m.sh --dry-run` |
| SpikeCore GPU 3 段階 ＆ `k_proj` マスクベンチ | [colab/bench_gpu_fast_all.sh](../colab/bench_gpu_fast_all.sh) | `bash colab/bench_gpu_fast_all.sh --preset 500m --dry-run` |
| 64 案件インターリーブデータ生成器 | [eval/generate_64_incidents.py](../eval/generate_64_incidents.py) | `python eval/generate_64_incidents.py --help` |
| 64 案件 4 条件・電力効率ベンチマーク | [eval/bench_64_sessions.py](../eval/bench_64_sessions.py) | `python eval/bench_64_sessions.py --self-test` |
| Golden Eval 80 ＋ 64 案件評価運用ガイド | [eval/README.md](../eval/README.md) | `python eval/test_eval_80_e2e.py` |
| 純血睡眠（Disjoint Holdout ＋ 汚染遮断） | [crates/snn-cli/src/sleep.rs](../crates/snn-cli/src/sleep.rs) | `cargo test -p snn-cli --features cpu --locked sleep::tests` |
