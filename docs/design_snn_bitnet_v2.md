# TerSpike v2: Spiking-RWKV × BitNet b1.58 Architecture & Roadmap Specification (`snn-llm`)
# **Spiking-RWKV × BitNet b1.58 設計書 v2（snn-llm / TerSpike）**

> **English Abstract (Prior-Art Summary)**: Integrated architecture specification and roadmap (v2) for **TerSpike (`snn-llm`)**, scaling purely multiplication-free, KV-cache-free **Spiking-RWKV × BitNet b1.58** from `105.9M` (verified zero-distillation Val PPL `12.35`, combined effective synaptic density $\rho_{\text{eff}} \approx 4.0\%$) through `500M` and `3B/7B`. Covers Token-as-Time LIF / ISN ($D=2$) neurons, per-channel multiscale decay, BitPlane `AND + POPCNT` inference, CubeCL 0.11 fused kernels, the tag-based verification harness and 3-tier anti-poisoning external memory (`crates/snn-harness`: L1/L2 SQLite + L3 DuckDB), RFT/GRPO/KD post-training, and the anti-Wikipedia-bias multilingual/code/math corpus strategy. Dual-licensed under `MIT OR Apache-2.0`.

**対象リポジトリ**: `snn-llm`（Rust / Burn 0.22.1 / CubeCL 0.11.4）  
**最終更新**: 2026-12-24  
**用途**: Antigravity 等のコーディングエージェントおよび開発者向け統合実装仕様書・ロードマップ

---

## **1. プロジェクトゴールと前提環境**

### **1.1 North Star（最終ゴール）**
Rust + Burn 0.22 + CubeCL の単一コードベースで、**Spiking-RWKV（0/1 スパイク活性化＋$O(1)$ 状態）** と **BitNet b1.58（$\{-1, 0, +1\}$ 3値重み）** を組み合わせた**完全乗算レス言語モデル**をゼロから学習（Surrogate Gradient + STE）する。  
モデル本体は「超軽量な推論・制御エンジン」に徹し、構造的弱点（厳密なコピー・四則演算・長期記憶の減衰）を **Rust ネイティブ検証ハーネス＋モデル主導の 2 層外部メモリ（RAG）** へ外化することで、小規模（105M）から 500M → 1.5B → 3B / 7B 推論・FT まで実用的にスケールさせる。

### **1.2 ターゲット環境とバックエンド役割分担**
| 実行環境 | Cargo Feature / 構成 | バックエンド | 主な役割 |
| :--- | :--- | :--- | :--- |
| **デバッグ（共通）** | `--features cpu`（既定） | `burn/flex`（Pure Rust CPU） | 単体テスト、数値一致検証、LLVM 非依存の高速ビルド |
| **RTX 5060 Ti 16GB（Arch WSL2）** | `--no-default-features --features cuda` | `burn/cuda` + `burn/cubecl` | 105M 級の本格学習・RFT/GRPO、融合カーネル開発、`--packed-gpu` 検証 |
| **RTX 5060 Ti 16GB（Windows）** | `--no-default-features --features vulkan` | `burn/vulkan` + `burn/cubecl` | LLVM 不要のネイティブ Windows GPU 検証 |
| **Colab GPU（A100 40GB / 80GB）** | `--no-default-features --features cuda` | `burn/cuda` + `burn/cubecl` | 500M〜1.5B モデルのゼロから事前学習（10〜50 億トークン級） |
| **M4 Max（macOS）** | `--no-default-features --features metal` | `burn/metal` + `burn/cubecl` | 大容量ユニファイドメモリによる 3B〜7B 長文脈（64k+）推論・FT |

### **1.3 達成済みベースライン**

#### **Phase 1 完了時点（3.3M・UTF-8 バイト単位・固定 `time_decay=0.85`）**
`d_model=256, n_layers=4`（約 3.3M パラメータ、`vocab_size=256`）を RTX 5060 Ti（CUDA）で学習した初期実測値。

| コーパス | ステップ数 | Train Loss | Val Loss | 平均発火率 | スパース率 | 推論速度 |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: |
| TinyStories（英語・valid） | 500 | 1.3471 | 1.3492 | 13.6% | 86.4% | 149.4 tok/s |
| 青空文庫 500 作品（日本語） | 1,000 | 1.4859 | 1.5621 | 11.3% | 88.7% | 172.0 tok/s |

#### **Phase 1.5 到達時点（TerSpike v2・105.9M・BPE 16k・マルチスケール減衰＋3値化）**
`v2_bpe16k.json`（`vocab=16384`）を用い、FP32 教師からの蒸留なし（純粋なゼロからの QAT + STE）で RTX 5060 Ti（11.35 GB VRAM）にて学習した最新実測値。

| マイルストーン | 累計トークン | Val PPL | 発火率 | `w_zero` | `eff_ops` | 推論・状態実測 |
| :--- | ---: | ---: | ---: | ---: | ---: | :--- |
| Step 24,000 | 196.6M | 19.90 | 6.04% | 33.40% | **4.02%**（約 25 倍削減） | CPU パック推論 `16.6–17.4 tok/s` |
| Step 40,000（best） | 328.0M | **12.35** | ~6.0% | ~33.4% | **~4.0%** | `--packed-gpu`（AND+POPCNT）実動 / `state_o1_bytes=294912`（約 288 KB） |
| 進行中：CPT + SFT v3 | 1.64B 目標 | 計測中 | — | — | — | Step 40k から +160k ステップ継続学習 → 脱テンプレート化 SFT v3 自動実行 |

### **1.4 ワークスペース構成（5 クレート）**
| クレート | 責務 |
| :--- | :--- |
| `crates/snn-core` | LIF ニューロン（`LifConfig`, `surrogate_spike_ste`, `lif_forward_seq`, `lif_step`）、発火率・SOPs メトリクス |
| `crates/snn-kernels` | Phase 2 用 `#[cube]` 融合 LIF カーネルおよび 32ch ビットパック AND + POPCNT GPU カーネル |
| `crates/snn-model` | `BitLinear` / `PackedBitLinear`、マルチスケール減衰 `SpikingTimeMix`、3値化 `SpikingChannelMix`、`RwkvState` |
| `crates/snn-cli` | BPE / Byte データローダ、`burn::store::SafetensorsStore` チェックポイント、学習・推論・診断 CLI |
| `crates/snn-harness` *(新規)* | 特殊タグプロトコル実行器、`rustc`/`calc` サンドボックス、L1/L2 SQLite 外部メモリ、L3 DuckDB ログ、軽量 Web コックピット UI |

---

## **2. 数理仕様：SNN × BitNet b1.58**

### **2.1 Token-as-Time LIF ニューロンと Surrogate Gradient**
トークン位置 $t$ をそのまま時間ステップ（$T=1$/token）とみなすことで、BPTT のメモリと計算量を通常 RNN と同等に抑える。

- **膜電位更新**: $V_t = \beta V_{t-1} + I_t$
- **発火（順伝播）**:
  - バイナリモード（$D = 1$）: $S_t = H(V_t - V_{\text{th}}) \in \{0, 1\}$
  - Phase 5 拡張 ISN モード（$D > 1$）: 単極 $S_t = \text{clamp}(\lfloor V_t / V_{\text{th}} \rfloor, 0, D)$、および双極スパイク $\{-1, 0, +1\}$ の比較検証
- **リセット**:
  - Soft reset（既定）: $V_t \leftarrow V_t - S_t V_{\text{th}}$
  - Hard reset: $V_t \leftarrow V_t (1 - S_t)$
- **代理勾配（FastSigmoid STE）**:

$$x = V_t - V_{\text{th}}, \quad S_{\text{soft}} = \frac{1}{2}\left(\frac{x}{1 + \alpha |x|} + 1\right), \quad S_{\text{ste}} = \text{detach}(S_{\text{hard}}) + \bigl(S_{\text{soft}} - \text{detach}(S_{\text{soft}})\bigr)$$

### **2.2 チャネル別・学習可能マルチスケール減衰（SpikingTimeMix）**
チャネル $c \in [0, d_{\text{model}}-1]$ ごとに学習可能パラメータ $w_c$ を持たせる。

$$\text{decay}_c = \exp\bigl(-\exp(w_c)\bigr) \in (0, 1)$$

- **対数マルチスケール初期化**: $w_c = -0.37 - 5.13 \cdot \frac{c}{d_{\text{model}} - 1}$（半減期 約 1 〜 170 ステップをカバー）
- **状態更新（$O(1)$ メモリ）**: $\text{state}_t = \text{state}_{t-1} \odot \text{decay} + \sigma(k_t) \odot v_t$
- **診断要件**: 学習後に `time_decay_raw` が短い半減期側へ潰れていないか（長期減衰チャネルの生存率）を定期的に可視化する。

### **2.3 BitNet b1.58 AbsMean 3値量子化（学習時 QAT / STE）**
学習時は FP32 潜在重み $W \in \mathbb{R}^{d_{\text{in}} \times d_{\text{out}}}$ を AdamW で更新し、順伝播のみ 3値量子化する。

1. **AbsMean スケール**: $\gamma = \max\left(\frac{1}{d_{\text{in}} d_{\text{out}}} \sum_{i, j} |W_{ij}|,\ 10^{-5}\right)$
2. **3値量子化**: $W_q = \text{clamp}\left(\text{round}\left(\frac{W}{\gamma}\right),\ -1,\ +1\right) \in \{-1, 0, +1\}$
3. **STE 適用**: $W_{\text{ste}} = W + \text{detach}(W_q \cdot \gamma - W)$

### **2.4 完全乗算レス推論（BitPlane × AND + POPCNT）**
入力が 0/1 スパイク $s \in \{0, 1\}^{d_{\text{in}}}$、重みが 3値 $W_q \in \{-1, 0, +1\}^{d_{\text{in}} \times d_{\text{out}}}$ のとき、各出力チャネル $j$ の内積は浮動小数点乗算を一切使わず整数カウントに還元される。

$$y_j = \gamma \cdot \left(\sum_{i:\, W_{q, ij}=+1} s_i - \sum_{i:\, W_{q, ij}=-1} s_i\right)$$

32 入力チャネルを 1 つの `u32` ワードにビットパックすると、重みは 2 枚のビットプレーン（`pos_masks`, `neg_masks`、合計 **2 bit/weight = FP32 比 1/16 サイズ**）で表現でき、32 シナプス分の演算が以下 2 行で完結する。

```rust
acc += (spike_word & pos_masks[base + w]).count_ones() as i32;
acc -= (spike_word & neg_masks[base + w]).count_ones() as i32;
```

- CUDA では `__popc`、Metal では `popcount`、x86/ARM CPU ではネイティブ `POPCNT` 命令へ 1 サイクルで落ちる。
- `spike_word == 0` 時のロードスキップは補助効果とし、主たる高速化要因は **32 シナプス一括の `AND + POPCNT` とメモリ帯域 1/16 削減** に置く。

### **2.5 実質演算密度（Combined Sparsity）の評価指標**
学習・推論ログには以下 3 指標を出力して効率を定量監視する。

- **スパイク発火率**: $r_{\text{spike}} = \text{mean}(S > 0)$
- **重みゼロ率**: $r_{w=0} = \text{mean}(W_q == 0)$
- **実質有効シナプス率**: $\rho_{\text{eff}} = r_{\text{spike}} \cdot (1 - r_{w=0})$（105.9M 実測値: $0.0604 \times (1 - 0.334) \approx 4.02\%$ → **約 25 倍の演算削減・乗算ゼロ**）

---

## **3. モジュール・API・システム設計**

### **3.1 `crates/snn-model/src/bit_linear.rs`**
| 型 / メソッド | 役割 |
| :--- | :--- |
| `BitLinear` (`#[derive(Module, Debug)]`) | `weight: Param<Tensor<2>>` を保持。`quantized_weight_ste()` で `(W_ste, zero_ratio)` を返す |
| `BitLinear::forward_3d(&self, x: Tensor<3>) -> (Tensor<3>, f32)` | 学習用。`x.matmul(w_ste.unsqueeze_dim::<3>(0))` を実行 |
| `BitLinear::forward_2d(&self, x: Tensor<2>) -> Tensor<2>` | 推論・検証用（密テンソル版） |
| `PackedBitLinear` | `d_in, d_out, words_per_col, gamma, pos_masks: Vec<u32>, neg_masks: Vec<u32>` |
| `PackedBitLinear::from_bit_linear(&BitLinear) -> Self` | 学習済み重みをビットプレーンへ変換（`.snnp` 形式） |
| `PackedBitLinear::pack_spikes(&[f32]) -> Vec<u32>` | 0/1 スパイクを 32ch / `u32` にパック |
| `PackedBitLinear::forward_packed(&self, &[u32]) -> Vec<f32>` | `AND + POPCNT` のみで完全乗算レス推論を実行 |

### **3.2 `crates/snn-model/src/lib.rs` の 3値化適用範囲**
| 層 | 入力の種類 | 重み種別（現行 v2） | Phase 5（500M+）拡張方針 |
| :--- | :--- | :--- | :--- |
| `SpikingChannelMix::v_proj` | **0/1 LIF スパイク**（`4 * d_model`） | **BitLinear（適用済）** | 維持（乗算レス効果最大） |
| `SpikingTimeMix::o_proj` | **0/1 LIF スパイク**（`d_model`） | **BitLinear（適用済）** | 維持 |
| `r_proj`, `k_proj`, `v_proj` (TimeMix) | 連続値（LayerNorm 後） | Linear（FP32 / BF16） | **INT8 活性化＋BitLinear 化（フル 3値化）** |
| `embed`, `lm_head` | トークン ID / Logits | Embedding / Linear | BitNet 慣例通り高精度（BF16/FP32）を維持 |

※ **7B 推論メモリ試算（Phase 5 フル 3値化時）**: 内部線形層 2-bit パック（約 1.68 GB）＋ `embed`/`lm_head`（0.6〜1.2 GB）＋ $O(1)$ 状態（64k+ 長文脈でも約 10〜30 MB）＝ **合計 約 2.6〜3.4 GB**。

### **3.3 `crates/snn-kernels`（Phase 2 GPU カーネル仕様）**
1. **融合 LIF + Surrogate Backward カーネル**:
   - CubeCL 0.11 の `Array<Vector<F, N>>` 仕様に合わせ、系列長 `seq_len` のループを GPU スレッド内で完結させる。
   - VRAM 往復を `seq_len` 回から 1 回へ削減し、学習スループットと活性化 VRAM 効率を大幅改善する。
2. **ビットパック 3値加算累積（BitPlane-SNN GEMV）カーネル**:
   - 推論用に `pos_masks` / `neg_masks` と `spike_words` を GPU 共有メモリに載せ、CUDA `__popc` / Metal `popcount` で完全乗算レス推論を実行する。

### **3.4 `crates/snn-harness`（検証ハーネス＆モデル主導 2層外部メモリ設計）**
100M〜500M 級モデルの構造的弱点を外化するため、脱 JSON の超軽量プロトコルと 3 層 DB 構成を採用する。

#### **① 特殊タグプロトコル（1 行目＝コマンド名、2 行目以降＝引数）**
- 制御トークン 4 種: `<|call|>`, `</|call|>`, `<|obs|>`, `</|obs|>`
- **実行ループ**: `</|call|>` 検出で生成を中断し、**`RwkvState` をメモリ上に維持したまま**ハーネスを実行。結果を最大 100〜150 トークンに要約した `<|obs|>...</|obs|>` として同じ `RwkvState` へ逐次注入して生成を再開する。
- **学習時厳守ルール**: SFT / RFT / GRPO 時は **`<|obs|> ... </|obs|>` 区間を必ず Loss マスク**し、実行結果のハルシネーションを防ぐ。

#### **② 最小ツールセット（初期 4 コマンド）**
| コマンド名 | 引数 | ハーネス処理 | 外化する弱点 |
| :--- | :--- | :--- | :--- |
| `rust_check` | Rust コード本体 | `rustc` / `cargo test` をサンドボックス実行し、`OK` または要約エラーを返却 | 型整合性・借用チェッカ・C 構文ドリフト |
| `calc` | 数式 / 短い Python | 電卓または制限付き Python で厳密な計算結果を返却 | 四則演算・桁上がりミス |
| `mem_get` | 検索クエリ（1 行） | L1 / L2 SQLite（FTS5）から上位 2〜3 件の短いスニペットを返却 | 事実知識不足・減衰による詳細忘れ |
| `mem_put` | `キー \| 内容` | L1 へ保存（検証ゲート通過時のみ L2 へ昇格）し `SAVED` / `REJECTED` を返却 | 重要情報の退避・解決済みパターンの蓄積 |

#### **③ 検証（L1）・本番（L2）・分析（L3）の 3 層メモリ構成**
| 層 | DB エンジン | 役割とライフサイクル |
| :--- | :--- | :--- |
| **L1（検証 / スクラッチパッド）** | **SQLite (`:memory:`)** | Todo アプリのようにモデルが自由に `INSERT` / `DELETE` でき、リロード・セッション終了で消える揮発作業メモリ。タスク区切りでの `/reset` と併用して状態ループを防ぐ。 |
| **L2（本番 / 永続 RAG）** | **SQLite（ファイル + FTS5）** | セッションを跨ぐ長期知識ベース。自己汚染（Memory Poisoning）防止のため、**直前の `rust_check` / `calc` が `OK` の直後、または人間承認時のみ** L1 から昇格（Promote）可能。 |
| **L3（分析 / RFT データ生成）** | **DuckDB** | 全試行ログ・ツール成否トレースを蓄積し、成功パターンを高速集計して次フェーズの RFT / SFT 用 JSONL を直接エクスポートする。 |

- **UI 構成**: 推論器・ハーネス・SQLite を単一 Rust バイナリ（`axum` 等）に統合し、L1 メモのリアルタイム閲覧・手動削除・L2 昇格ボタンを備えた軽量ブラウザ UI を提供する（将来的に Rust + WASM / WebGPU 展開も視野）。

### **3.5 データパイプライン＆脱 Wikipedia 偏重の日本語コーパス戦略**
Wikipedia 偏重による「百科事典調への引っ張られ」を防ぐため、1.64B CPT 後の追加仕上げ（アニーリング）および 500M 以降の事前学習では以下の配合方針を標準とする。

| 領域 | 推奨データソース（Hugging Face 等） | 配合目安 | 狙い |
| :--- | :--- | :---: | :--- |
| **日本語（自然文・解説）** | **`hotchpotch/fineweb-2-edu-japanese`**（高スコア層）、**`tohoku-nlp/nanochat-jp-pretrain`**、`Podtech/llm-jp-corpus-v4-*`、日本語 Wikipedia（10〜20% に抑制） | **35〜45%** | 脱百科事典調。自然な解説・対話・技術文書の文体を確立する（追加フィルタには `tokyotech-llm/edu-classifier` を活用）。 |
| **コーディング（Rust / Python）** | The Stack v2 / StarCoderData（Rust・Python 厳格フィルタ、C/C++ 混入禁止）、Python-Edu、Rust 公式ドキュメント（The Book / std docs） | **30%** | Rust の C 構文ドリフト根絶。仕様説明と実装の対応を学習。 |
| **論理推論・数学** | `finemath-4plus`、OpenWebMath、Cosmopedia v2、MetaMathQA / `gsm8k-ja` | **20〜25%** | ステップ分解・数式処理の土台構築。 |
| **英語ベースライン** | FineWeb-Edu（教育スコア上位） | **5〜10%** | 英語 CoT・エラーメッセージ・技術用語の理解維持。 |

---

## **4. Antigravity 実装タスク＆完了条件（DoD）**

### **完了済みタスク（Phase 1 〜 Phase 1.5）**
- **Task 1 [DONE]**: チャネル別・学習可能マルチスケール減衰（`time_decay_raw`）の導入。
- **Task 2 [DONE]**: `BitLinear`（AbsMean 3値 QAT + STE）および `PackedBitLinear`（`AND + POPCNT`）の実装＋数値一致テスト。
- **Task 3 [DONE]**: `SpikingChannelMix::v_proj` / `SpikingTimeMix::o_proj` の 3値化、`w_zero` / `eff_ops` メトリクス統合、`--packed` / `--packed-gpu` 推論実装。
- **Task 4 [DONE]**: 日本語 BPE トークナイザ（`v2_bpe16k.json`）対応および 105.9M スケール学習（PPL `12.35`, `eff_ops ~4.0%` 到達、1.64B CPT + SFT v3 稼働中）。

---

### **Task 5: Phase 2 — CubeCL 0.11 融合カーネル化＆学習・推論インフラ強化**
- **対象**: `crates/snn-kernels/src/lib.rs`, `crates/snn-core/src/lib.rs`, `crates/snn-model/src/lib.rs`, `crates/snn-cli/src/main.rs`
- **内容**:
  - **CubeCL 0.11 融合カーネルの完成**:
    - `Array<Vector<F, N>>` 仕様に合わせた **融合 LIF + Surrogate Backward カーネル** を実装し、`seq_len` ループの VRAM 往復とカーネル起動オーバーヘッドを削減する。
    - 推論用 **ビットパック 3値加算累積（BitPlane-SNN GEMV）カーネル** の共有メモリ最適化・CPU 参照実装との数値一致テストを整備する。
  - **500M〜1.5B を見据えた省メモリ学習機能**:
    - Gradient Checkpointing（層単位の再計算）、勾配累積（Gradient Accumulation）、WSD（Warmup-Stable-Decay）学習率スケジュールを導入する。
    - `<|obs|> ... </|obs|>` 区間を損失計算から除外する **Loss マスク機能** を追加する。
  - **推論品質・観測性の改善**:
    - 状態ループ（State Saturation）対策として Repetition Penalty（1.1〜1.2 推奨）と PowerShell ↔ WSL2 間の UTF-8 標準入力ハンドリングを整備する。
    - 学習済みチェックポイントの `time_decay_raw` 分布（チャネル別半減期）を出力・可視化する診断コマンドを追加する。
- **DoD**:
  - 融合 LIF カーネルにより学習スループットが大幅向上し、CPU 参照実装との誤差が許容範囲内に収まる。
  - Gradient Checkpointing 併用で 500M 規模の 1 ステップ学習が 16GB VRAM（RTX 5060 Ti）上でも OOM せず動作検証できる。
  - 推論チャットで同一単語ループと UTF-8 入力エラーが解消される。

### **Task 6: Phase 3 — 検証ハーネス＆モデル主導 2層外部メモリ（RAG）の構築**
- **対象**: `crates/snn-harness`（新規）, `crates/snn-cli`
- **内容**:
  - 特殊タグプロトコル（`<|call|>`, `</|call|>`, `<|obs|>`, `</|obs|>`）と、`RwkvState` を維持したまま観測結果を逐次注入する推論ループを実装する。
  - 最小 4 コマンド（`rust_check`, `calc`, `mem_get`, `mem_put`）のサンドボックス実行器を実装する。
  - **L1（SQLite `:memory:`）**・**L2（SQLite ファイル + FTS5、検証ゲート付き昇格）**・**L3（DuckDB ログ・RFT エクスポータ）** を統合する。
  - Rust バックエンド（`axum` 等）＋軽量ブラウザ UI による L1 メモ監視・手動編集・L2 昇格コックピットを構築する。
- **DoD**:
  - `rust_check` を経由してコンパイルエラーを自己修正し、`OK` に到達する 1〜2 往復ループが `--packed-gpu` 推論で安定動作する。
  - L1 書き出し → `/reset` → `mem_get` による正確な情報復元、および検証ゲート経由の L2 昇格が一気通貫で動作する。

### **Task 7: Phase 4 — Post-Training 高度化（RFT → GRPO / 知識蒸留）と 105.9M 完成版公開**
- **対象**: `crates/snn-cli`, `crates/snn-harness`, データパイプライン
- **内容**:
  - **105.9M 超軽量ベースラインの完成と HF 公開**:
    - 1.64B トークン CPT ＋脱テンプレート化 SFT v3 の結果を評価。日本語文体が硬い場合は 3.5 節の `fineweb-2-edu-japanese` / `nanochat-jp-pretrain` 主体でアニーリング仕上げを行い、Hugging Face へ公開する。
  - **Stage A: RFT（Rejection Sampling Fine-Tuning / STaR）**:
    - ハーネス上で 1 問あたり複数回ロールアウトし、`rust_check` 通過・算数正答・`<|obs|>` 適切利用の成功トレースのみを DuckDB（L3）から抽出して SFT を回す。
  - **Stage B: GRPO による強化学習（RLVR）**:
    - RFT 頭打ち後、検証可能報酬（コンパイル成否・テスト通過・正誤）による GRPO を導入（強めの KL ペナルティ＋低学習率を厳守）。
  - **Stage C: 知識蒸留（On-Policy / 内部層 KD）**:
    - 表現力や知識密度の壁を突破するための、FP32 教師または上位モデル（7B〜32B）からのロジット／中間層蒸留パイプラインを整備する。
- **DoD**:
  - 105.9M モデルで SFT v3 単体から RFT 適用後にかけて、Rust コンパイル通過率および算数・論理推論の正答率が有意に向上する。
  - 105.9M の `.snnp`・トークナイザ・評価ベンチマーク一式が再現可能な形で HF に公開される。

### **Task 8: Phase 5 — 段階的スケールアップ（500M → 1.5B → 3B / 7B）とフル 3値化**
- **計算資源ポリシー**:
  - **105.9M**: ローカル（RTX 5060 Ti 16GB）での高速実験・RFT・ハーネス検証。
  - **500M〜1.5B**: **Colab GPU（A100 40GB / 80GB）** でのゼロから事前学習（500M 静的メモリ約 8GB、1.5B 静的メモリ約 24GB）。
  - **3B〜7B**: マルチ GPU クラウド学習または既存 RWKV からの変換・蒸留 → **M4 Max（および 16GB GPU）** での超省メモリ推論・FT。
- **段階マイルストーン**:
  1. **500M（目下の主戦場 / Colab A100 40GB+）**:
     - 3.5 節の脱 Wikipedia 偏重コーパスで 10〜50 億トークン学習。
     - ISN（単極 $D>1$ vs 双極 $\{-1, 0, +1\}$ スパイク）比較、全内部線形層のフル 3値化、同条件の密 RWKV ベースラインとの Val Loss 差を定量計測。
  2. **1.5B（Colab A100 40GB〜80GB）**:
     - Gradient Checkpointing 併用でのゼロから事前学習＋ハーネス・2 層 RAG 統合評価。
  3. **3B / 7B（M4 Max 推論・FT）**:
     - フル 3値 2-bit パック推論（7B 試算 約 2.6〜3.4 GB）と長文脈（64k+）での $O(1)$ State ベンチマークを実施する。
- **DoD**:
  - 500M モデルで 105.9M 比の明確なスケーリング向上（PPL・コード通過率・ツール呼び出し成功率）と `eff_ops < 10%` の維持を実証する。
  - 7B 級パックモデルが M4 Max 上で数 GB のメモリ消費・$O(1)$ 状態で長文脈推論できることをベンチマークで証明する。

---

## **5. 既知のハマりどころ・環境ガードレール（実装時厳守）**

1. **Burn 0.22.1 の API 仕様**:
   - ユーザー API から `<B: Backend>` 型パラメータは廃止済み。`Tensor<D>`, `Linear`, `Embedding`, `LayerNorm`, `Device` をそのまま使う。
   - `#[derive(Module)]` 内の設定フィールド（`LifConfig` 等）には必ず `#[module(skip)]` を付ける。
   - `TensorData::to_vec` は非推奨。必ず `try_to_vec::<f32>()` を使う。
   - 3D テンソルの行列積は両辺ランク 3 が必要（`x.matmul(w.unsqueeze_dim::<3>(0))`）。
2. **CPU デバッグは `burn/flex` を使う**:
   - `burn/cpu`（`cubecl-cpu`）は上流の `pliron-llvm 0.19.0` / `llvm-sys` 依存不整合でビルド失敗するため、CPU テストは `burn/flex`（`Device::flex()`）を維持する。
3. **Arch Linux（WSL2）での CUDA 実行環境＆UTF-8 入力**:
   - Arch の `cuda` パッケージは `/opt/cuda` に入り CUDA 13.5 が先行しているため、ビルド・実行時は以下を維持する。
     ```bash
     export CUDA_PATH=/opt/cuda
     export CUDARC_CUDA_VERSION=13040
     export LD_LIBRARY_PATH="/usr/lib/wsl/lib:/opt/cuda/lib64:$LD_LIBRARY_PATH"
     ```
   - ビルド速度のため、プロジェクトは Linux ローカル領域（`~/dev/snn-llm` や `~/snn-llm-v2` 等）に配置する。
   - PowerShell 経由で WSL2 CLI へ日本語を渡す際の文字コード崩れ（`stream did not contain valid UTF-8`）を防ぐため、CLI 側で堅牢な UTF-8 入力処理を行う。
4. **チェックポイントの互換性とアトミック保存**:
   - `burn::store::SafetensorsStore` は既定で上書き不可のため、`latest.tmp.safetensors` へ書き出してから `std::fs::rename` するアトミック保存方式を維持する。
   - パラメータ名変更を伴う改修時は必ず `--ckpt-dir` を新規ディレクトリへ分けること。
5. **SNN × 3値重み＋ハーネス学習時の安全策**:
   - 継続事前学習（CPT）は必ず SFT 前の事前学習チェックポイントから再開し、SFT 後モデルから直接 CPT しない。
   - `<|obs|> ... </|obs|>` の Loss マスク抜け、L2 永続 RAG への未検証書き込み（自己汚染）、GRPO 時の高すぎる学習率による発火率・3値境界崩壊を厳重に防止する。