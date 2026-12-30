# TerSpike v2: Biphasic Sleep (NREM <-> REM) Autonomous Growth & Dynamic Topology Design
# TerSpike v2: 自律成長・二相睡眠アーキテクチャ（NREM $\leftrightarrow$ REM）統合設計書

> **English Abstract (Prior-Art Summary)**: This specification defines the **Biphasic Sleep (NREM <-> REM) Autonomous Growth** architecture for **TerSpike v2** (Spiking-RWKV × BitNet b1.58). Separating frozen awake inference (2-bit `.snnp` with $O(1)$ state) from offline shadow consolidation (FP32 latent master weights), the framework starts from a compact seed model and alternates between: (1) **REM Sleep (Structural Growth & Dream Rollouts)** — expanding per-layer FFN width (`d_ffn_per_layer`, 32-channel BitPlane aligned) or inserting residual blocks with exact identity-mapping initialization (`max_abs_diff < 1e-5`), Cold-Start LR Boost (`1.5x–2.0x`), and verified shadow rollouts via `clone_state()` with `<|obs|>` loss masking; and (2) **NREM Sleep (Consolidation & Physical Pruning)** — replaying verified L2/L3 traces mixed with base corpora, scoring FFN neurons via $I_{l,i} = r_{l,i} \cdot \|W_{q,\text{out},l,i}\|_1$ and layer contribution $S_{\text{depth}}$, physically slicing dead channels in 32-channel blocks, and executing automatic `GROW_WIDTH` / `GROW_DEPTH` / `STOP` state transitions with `ABORT_NIGHTMARE` rollback protection and Atomic Wake promotion. Dual-licensed under `MIT OR Apache-2.0`.

本設計書は、純正 **Spiking-RWKV $\times$ BitNet b1.58** および既存の高速学習エンジン（`--train-fast`）・高速推論エンジン（`--gpu-fast`）・外部記憶ハーネス（`snn-harness`）を基盤として、**小型シードモデルから出発し、「構造成長・夢見探索（REM）」と「記憶定着・物理的刈り込み（NREM）」を自律的に往復する二相睡眠アーキテクチャ**の仕様を定義します。

---

## 1. 背景と設計思想

生物の神経回路が覚醒中に重みを大きく書き換えず、無防備になってまで「睡眠」をとるのは、リアルタイム更新による既存記憶・運動能力の破壊を防ぐためです。これは、推論時に 2-bit パック（`.snnp`）および完全 $O(1)$ 状態へ固定される TerSpike v2 の物理制約と完全に一致します。

本アーキテクチャでは、モデルのライフサイクルを **覚醒（Wake）・ノンレム睡眠（NREM）・レム睡眠（REM）** の 3 相に分離し、既存エンジンと以下のように連携させます。

| フェーズ | 実行エンジン・対象 | 主な処理内容 | 役割・狙い |
| :--- | :--- | :--- | :--- |
| **覚醒（Wake）** | 本番 `.snnp` 固定<br>（`--gpu-fast` / `--cpu-fast`） | 無停止推論・ツール実行（`rust_check`, `calc`, `mem_get`, `mem_put`）・Semantic Salience Auto-Pinning による L1 退避、L2 確定知識昇格、L3 DuckDB ログ蓄積 | 本番モデルの絶対的な安全性維持と、経験（海馬データ）の収集 |
| **ノンレム睡眠（NREM）**<br>*定着・物理刈り込み・圧縮* | 分身チェックポイント<br>（`--train-fast` / FP32 潜在重み ＋ BF16 活性） | L2 確定知識 ＋ L3 成功トレース ＋ 基礎コーパスを低 LR でクールダウン定着 $\to$ 重要度 $I_{l,i}$ 計測 $\to$ 32ch 単位の **物理的削除（圧縮）** $\to$ 短い再適応 FT | 知識の高密度化・省エネ化（$\rho_{\text{eff}}$ 低減）・破滅的忘却の防止 |
| **レム睡眠（REM）**<br>*構造成長・夢見探索* | 分身チェックポイント<br>（`--train-fast` ＋ `GpuRwkvState::clone_state()` 並列探索） | 自動成長コントローラによる **幅（FFN）または層（Depth）の恒等写像スタート増設** $\to$ 外部出力遮断下での高 Temperature 並列ロールアウト（夢見） $\to$ 検証器通過トレースによる高 LR 焼き込み | 新規回路の開拓・知識の結合・思考の深化（悪夢時は分身を即破棄） |

---

## 2. 動的トポロジ対応モデル構造と既存エンジン整合

物理的な増設・削除を、`SafetensorsStore`・`SNNP0002`（`.snnp`）・`--train-fast`・`--gpu-fast` と矛盾なく両立させるため、以下の構造仕様を定めます。

### 2.1 層別 FFN 幅（`d_ffn_per_layer`）の導入
* `ModelConfig`（および `config.json`）に `d_ffn_per_layer: Option<Vec<usize>>` を追加します。
  * `None` の場合は従来通り全層一律 `4 * d_model` として解釈し、既存の `115m` / `500m` / `3b` チェックポイントとの $100\%$ 後方互換性を維持します。
* **BitPlane / Warp 整合不変条件**: すべての層 $l \in [0, L)$ において以下を強制します。
  $$d_{\text{ffn}}[l] \bmod 32 = 0, \qquad d_{\text{ffn}}[l] \ge \max(128,\ d_{\text{model}})$$
* **`.snnp` / `--gpu-fast` 整合**: `PackedSpikingRwkv` および `FastGpuSpikingRwkv` のロード・推論時に、層ごとの `d_ffn[l]` を参照して Column-major 2-bit パック列長および Shared Memory バッファサイズを決定します。

### 2.2 既存回路を壊さない「恒等写像スタート」増設オペレータ
FP16/BF16 活性実行（FP32 潜在マスター重み保持）での途中増設時に既存回路の出力をノイズで破壊しないため、出力側を厳密ゼロ初期化します。

1. **幅の増設（`grow_ffn_width(layer, delta_ch)`）**
   * `delta_ch` は $32$ の倍数（既定：現行幅の $+15\% \sim 20\%$ を $32$ の倍数へ丸め）。
   * 入力側射影（`SpikingChannelMix::k_proj` 等）の新設スライスは微小ランダム初期化（例：$\mathcal{N}(0, 0.02^2)$）を行い、勾配の通り道を確保します。
   * 出力側射影（`SpikingChannelMix::v_proj`、残差ストリーム合流側）の新設スライスは **厳密 $0.0$** で初期化します。
   * オプティマイザ状態（標準 AdamW / `FastAdamWOptimizer` / `--optim-8bit` のブロック状態）は既存パラメータ分をそのまま引き継ぎ、新設スライスのみ $0.0$ で拡張します。
2. **層の増設（`grow_depth(insert_idx)`）**
   * 指定位置（既定：ネットワーク後半 $2/3$ 付近、または入出力コサイン類似度が最小＝変換負荷が最も高い層の直後）に新規 Spiking-RWKV ブロックを $1$ 層挿入します。
   * 残差合流点となる `SpikingTimeMix::o_proj` および `SpikingChannelMix::v_proj` の潜在重みを **厳密 $0.0$** で初期化します。
   * `time_decay_raw` は `--anchored-decay` 準拠の対数マルチスケール初期化を適用し、長期記憶アンカーチャネルを保護します。
3. **`--train-fast` キャッシュ整合**:
   * 増設・削除オペレータ実行直後に、`StepWeightCache`（Pillar 1 の 3 値キャッシュ）および `FusedLnTokenShiftQuant` 等のバッファ形状を新トポロジに合わせて再構築します。

### 2.3 物理的刈り込みオペレータ（Physical Pruning）
NREM のクールダウン完了後、固定検証データ（約 $16\text{k} \sim 32\text{k}$ トークン）を流して各ニューロンの活動をプロファイルし、テンソルを物理的にスライス縮小します。

* **FFN ニューロン重要度スコア $I_{l, i}$**
  層 $l$ の `SpikingChannelMix::v_proj` の各入力チャネル $i$ について、平均発火率 $r_{l, i}$ と 3 値化後出力重み $W_{q,\text{out}, l, i} \in \{-1, 0, +1\}^{d_{\text{model}}}$ の $L_1$ ノルムの積を算出します。
  $$I_{l, i} = r_{l, i} \cdot \|W_{q,\text{out}, l, i}\|_1$$
  * $I_{l, i}$ がしきい値 $\tau_{\text{prune}}$ 未満のチャネルを重要度昇順で抽出し、**$32$ チャネル単位で切り捨て**ます（`k_proj`, `v_proj`, LIF 関連パラメータ、およびオプティマイザ状態を整合的に物理スライス縮小）。
* **層貢献度スコア $S_{\text{depth}}(l_{\text{new}})$（不要層の物理ロールバック）**
  直前の REM で増設した層 $l_{\text{new}}$ について、残差ストリームに対する出力寄与比を計測します。
  $$S_{\text{depth}}(l_{\text{new}}) = \mathbb{E}\left[\frac{\|\operatorname{block}_{l_{\text{new}}}(x)\|_2}{\|x\|_2 + \epsilon}\right]$$
  * $S_{\text{depth}}(l_{\text{new}}) < \theta_{\text{layer}}$（初期目安 $0.05$）かつ層平均発火率 $r_{\text{layer}} < 0.01$ の場合、素通り層と判定して物理削除します。

---

## 3. 自律成長コントローラ（NREM $\leftrightarrow$ REM ステートマシン）

### 3.1 1 睡眠サイクルの実行手順
1. **分身分岐（Snapshot Fork）**: 稼働中の本番 `.snnp` を止めず、マスター FP32 チェックポイント $W_{\text{base}}$ から分身を作成。
2. **NREM-1（事前整理・任意）**: 日中に蓄積した L2 確定知識 ＋ 基礎コーパスを低 LR で短くリプレイ定着させ、土台を安定化。
3. **REM（構造成長 ＋ 夢見探索）**:
   * コントローラ状態（初回は知識基盤を先に広げるため必ず **`GROW_WIDTH`**）に従い、幅または層を恒等写像スタートで増設。
   * **新人いじめ防止（Cold-Start LR Boost）**: 新設パラメータのみ序盤の学習率を既存回路の $1.5 \sim 2.0$ 倍（ウォームアップ付き）とし、未成熟なまま刈り込まれるのを防ぐ。
   * **夢見探索（Dream Rollout）**: 外部出力を遮断し、`GpuRwkvState::clone_state()` 等による高 Temperature（$T \in [0.9, 1.1]$）の並列ロールアウトで L2/L3 難問や基礎タスクの解法を自己生成。検証器（`rust_check` / `calc`）を通過した「良い夢」トレースのみを抽出し、基礎コーパスと混合して焼き込む（`<|obs|> ... </|obs|>` は Loss マスク厳守）。
4. **NREM-2（定着クールダウン $\to$ 物理刈り込み $\to$ 再適応 FT）**:
   * WSD Decay 相当の低 LR クールダウンで収束させ、仕事をしている回路と死んだ回路のコントラストを確定。
   * 重要度 $I_{l, i}$ / $S_{\text{depth}}$ を計測して物理刈り込みを実行し、生存率を算出。
     $$S_{\text{width}} = \frac{\Delta W_{\text{net}}}{\Delta W_{\text{added}}}$$
   * 物理削除直後の微小な欠損を吸収するため、短い再適応 FT（全体の $5\% \sim 10\%$ ステップ・低 LR）を実行。
5. **起床ゲート（Atomic Wake）**: 全品質ゲート通過時のみ、マスター FP32 更新および本番 `.snnp` のアトミック置換（`tmp` $\to$ `std::fs::rename`）を実施。

### 3.2 幅・層・停止の自動遷移ルール

生存率だけでなく検証損失の改善幅 $\Delta L_{\text{val}} = L_{\text{val, after}} - L_{\text{val, before}}$ を併用することで、既存回路の仕事を奪っただけの無意味な膨張を防ぎます。

| 直前の REM 行動 | NREM-2 観測結果 | 次の遷移先 | 判定意図 |
| :--- | :--- | :--- | :--- |
| **`GROW_WIDTH`** | $S_{\text{width}} \ge 0.60$ かつ $\Delta L_{\text{val}} < -\epsilon_{\text{val}}$<br>（連続幅増設回数 $< K_{\max}$、既定 $K_{\max} = 2$） | **`GROW_WIDTH`** | 知識の引き出しが不足。さらに幅を拡張 |
| **`GROW_WIDTH`** | $S_{\text{width}} < 0.60$ または $\Delta L_{\text{val}} \ge -\epsilon_{\text{val}}$<br>（または連続上限 $K_{\max}$ 到達） | **`GROW_DEPTH`** | 幅が飽和気味。思考の段数を増やすフェーズへ移行 |
| **`GROW_DEPTH`** | $S_{\text{depth}} \ge \theta_{\text{layer}}$ かつ $\Delta L_{\text{val}} < -\epsilon_{\text{val}}$ | **`GROW_WIDTH`** | 新設層が定着。深さに合わせて再び幅を育成 |
| **`GROW_DEPTH`** | 新設層が素通り（ロールバック）または $\Delta L_{\text{val}} \ge -\epsilon_{\text{val}}$ | 直近の幅サイクルも飽和済みなら **`STOP`**<br>未飽和なら **`GROW_WIDTH`** | 層が飽和。幅・層の両軸が頭打ちなら成人期（停止）へ |

* **ハード上限ガードレール**: `--sleep-max-params`、`--sleep-max-layers`、`--sleep-max-generations`、`--sleep-max-vram-gb` のいずれかに到達した場合は即座に `STOP` へ遷移します。

---

## 4. 悪夢対策（3 層フェイルセーフと起床ゲート）

REM 中の自己汚染ループ（Model Collapse）・発火崩壊・破滅的忘却から本番モデルを完全に隔離します。

1. **検証器フィルタ ＆ 基礎リプレイ混合（REM 中）**:
   * 自己生成トレースは機械検証（`rust_check` / `calc`）通過分のみ採用し、基礎事前学習コーパス（`SNNT0002`）を最低 $30\% \sim 50\%$ 混合して文体・基礎能力の崩壊を防ぎます。
2. **悪夢の即時検知と分身破棄（`ABORT_NIGHTMARE`）**:
   * REM / NREM 中に以下のいずれかを検知した時点で分身を即座に破棄し、マスター $W_{\text{base}}$ および本番 `.snnp` を無傷のまま維持します。
     * 損失に `NaN` / `Inf` が発生、または移動平均 Val Loss が起床前比で $+20\%$ 以上悪化
     * 平均発火率 $r_{\text{spike}}$ が異常域（$< 1.0\%$ の全沈黙、または $> 35.0\%$ の過発火）へ逸脱
     * 3 値重みゼロ率 $r_{w=0}$ が $< 10\%$ または $> 80\%$ へ急変（3 値境界の崩壊）
3. **起床ゲート（昇格条件）**:
   * 固定検証セットおよび `eval_80 --no-llm-judge` での能力退行ゼロ。
   * 実質有効シナプス率 $\rho_{\text{eff}} = r_{\text{spike}} \cdot (1 - r_{w=0}) < 10\%$ の維持。
   * `--diagnose-decay` による長期記憶アンカー減衰半減期の健全性維持。

---

## 5. 15M〜100M ミニ実験プロトコル（A/B 実証）

ローカル GPU（RTX 5060 Ti 16GB、`--bf16 --train-fast`）上で数時間〜半日以内に完走する A/B 実験を定義します。

* **共通条件**: トークナイザ `v2_bpe16k.json`（$V = 16384$）、コーパス `SNNT0002`（`u16`）、`--bf16 --train-fast --anchored-decay --bitlinear-all`、同一乱数シード。
* **実験群（Sleep-Grow）**:
  * シード構成：約 $18\text{M} \sim 20\text{M}$（例：$d_{\text{model}} = 384,\ L = 6,\ d_{\text{ffn}} = 1536$）
  * 上限：`--sleep-max-params 80000000 --sleep-max-generations 5` で自律成長 $\leftrightarrow$ 物理刈り込みを完走。
* **対照群（Fixed-Baseline）**:
  * 実験群が自動停止した時点の **最終パラメータ数・総学習トークン数** と完全に一致させた固定サイズモデルを、同一 WSD スケジュールでゼロ学習。
* **評価指標**:
  1. 最終 Val PPL および `eval_80 --no-llm-judge` スコア
  2. `fire` / `w_zero` / `eff_ops`・最終 `.snnp` サイズ（MiB）・`--gpu-fast` / `--cpu-fast` 推論速度（`tok/s`）
  3. 世代ごとの `d_ffn_per_layer` 推移と遷移ログ（`sleep_history.jsonl`）

---

## 6. 技術ガードレール（実装時厳守）

* **外部 Rust クレート追加ゼロ**。CPU 検証は `burn/flex`（`--features cpu`）で完結させること。
* **Burn 0.22.1 API 厳守**: `<B: Backend>` なし、設定フィールドに `#[module(skip)]`、`try_to_vec::<f32>()` 使用。
* **FP32 境界の絶対保護**: 潜在マスター重み $W$、`LayerNorm`、残差ストリーム `x`、AbsMean $\gamma$ / AbsMax $\alpha$、`time_decay_raw` / `decay_t`、融合 LIF / TimeDecay スキャン内部レジスタ、Chunked CE の LogSumExp は完全 FP32 を維持すること。
* **チェックポイント保護**: 実験用出力先（`--ckpt-dir`）を既存稼働ディレクトリから完全に分離し、`latest.tmp.safetensors` $\to$ `std::fs::rename` によるアトミック保存を徹底すること。
