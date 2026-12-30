# TerSpike v1: Spiking-RWKV × BitNet b1.58 Initial Architecture Specification (`snn-llm`)
# Spiking-RWKV × BitNet b1.58 設計書（snn-llm）

> **English Abstract (Prior-Art Summary)**: Initial architecture specification (v1) for **TerSpike (`snn-llm`)**, a purely multiplication-free, KV-cache-free Spiking Language Model combining **Spiking-RWKV** (Token-as-Time LIF neurons, $T=1$/token, FastSigmoid surrogate gradients, per-channel learnable multiscale decay $\text{decay}_c = \exp(-\exp(w_c))$, $O(1)$ recurrent state) and **BitNet b1.58** (AbsMean ternary QAT + STE, $\{-1, 0, +1\}$ weights, and 2-bit BitPlane `AND + POPCNT` multiplication-free inference) in Rust + Burn 0.22.1 + CubeCL 0.11.4. See [design_snn_bitnet_v2.md](./design_snn_bitnet_v2.md) for the v2 specification and roadmap. Dual-licensed under `MIT OR Apache-2.0`.

**対象リポジトリ**: `snn-llm`（Rust / Burn 0.22.1 / CubeCL 0.11.4）  
**最終更新**: 2026-12-23  
**用途**: Antigravity 等のコーディングエージェントおよび開発者向け実装仕様書

---

## 1. プロジェクトゴールと前提環境

### 1.1 North Star（最終ゴール）
Rust + Burn 0.22 + CubeCL の単一コードベースで、**Spiking-RWKV（0/1 スパイク活性化＋$O(1)$ 状態）** と **BitNet b1.58（$\{-1, 0, +1\}$ 3値重み）** を組み合わせた**完全乗算レス言語モデル**をゼロから学習（Surrogate Gradient + STE）し、小規模（3M〜50M）から 3B〜7B 推論・FT まで段階的にスケールさせる。

### 1.2 ターゲット環境とバックエンド役割分担

| 実行環境 | Cargo Feature | バックエンド | 主な役割 |
| :--- | :--- | :--- | :--- |
| **デバッグ（共通）** | `--features cpu`（既定） | `burn/flex`（Pure Rust CPU） | 単体テスト、数値一致検証、LLVM 非依存の高速ビルド |
| **RTX 5060 Ti（Arch WSL2）** | `--no-default-features --features cuda` | `burn/cuda` + `burn/cubecl` | 本格学習、Surrogate Gradient / QAT 実験 |
| **RTX 5060 Ti（Windows）** | `--no-default-features --features vulkan` | `burn/vulkan` + `burn/cubecl` | LLVM 不要のネイティブ Windows GPU 検証 |
| **M4 Max（macOS）** | `--no-default-features --features metal` | `burn/metal` + `burn/cubecl` | 大容量ユニファイドメモリによる 3B〜7B 長文脈推論 |

### 1.3 達成済みベースライン（Phase 1 完了時点の実測）
`d_model=256, n_layers=4`（約 3.3M パラメータ、固定 `time_decay=0.85`、UTF-8 バイト単位 `vocab_size=256`）を RTX 5060 Ti（CUDA）で学習した実測値。以後の改修はこの数値を基準に比較する。

| コーパス | ステップ数 | Train Loss | Val Loss | 平均発火率 | スパース率 | 推論速度 |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: |
| TinyStories（英語・valid） | 500 | 1.3471 | 1.3492 | 13.6% | 86.4% | 149.4 tok/s |
| 青空文庫 500作品（日本語） | 1,000 | 1.4859 | 1.5621 | 11.3% | 88.7% | 172.0 tok/s |

### 1.4 ワークスペース構成（4クレート）

| クレート | 責務 |
| :--- | :--- |
| `crates/snn-core` | LIF ニューロン（`LifConfig`, `surrogate_spike_ste`, `lif_forward_seq`, `lif_step`）、発火率・SOPs メトリクス |
| `crates/snn-kernels` | Phase 2 用 `#[cube]` 融合 LIF カーネルおよび 32ch ビットパック `AND + POPCNT` GPU カーネル |
| `crates/snn-model` | `BitLinear` / `PackedBitLinear`、マルチスケール減衰 `SpikingTimeMix`、3値化 `SpikingChannelMix`、`RwkvState` |
| `crates/snn-cli` | `ByteDataset`（＋将来 BPE ローダ）、`burn::store::SafetensorsStore` チェックポイント、学習・`--generate` CLI |

---

## 2. 数理仕様：SNN × BitNet b1.58

### 2.1 Token-as-Time LIF ニューロンと Surrogate Gradient
トークン位置 $t$ をそのまま時間ステップ（$T=1$/token）とみなすことで、BPTT のメモリと計算量を通常 RNN と同等に抑える。

- **膜電位更新**:
  $$V_t = \beta V_{t-1} + I_t$$
- **発火（順伝播）**:
  - バイナリモード（$D = 1$）: $S_t = H(V_t - V_{\text{th}}) \in \{0, 1\}$
  - Phase 3 拡張 ISN モード（$D > 1$）: $S_t = \text{clamp}(\lfloor V_t / V_{\text{th}} \rfloor, 0, D)$
- **リセット**:
  - Soft reset（既定）: $V_t \leftarrow V_t - S_t V_{\text{th}}$
  - Hard reset: $V_t \leftarrow V_t (1 - S_t)$
- **代理勾配（FastSigmoid STE）**:
  $$x = V_t - V_{\text{th}}, \quad S_{\text{soft}} = \frac{1}{2}\left(\frac{x}{1 + \alpha |x|} + 1\right)$$
  $$S_{\text{ste}} = \text{detach}(S_{\text{hard}}) + \bigl(S_{\text{soft}} - \text{detach}(S_{\text{soft}})\bigr)$$

### 2.2 チャネル別・学習可能マルチスケール減衰（SpikingTimeMix）
固定 `time_decay = 0.85` では半減期が $\ln(0.5)/\ln(0.85) \approx 4.3$ バイト（日本語約 1.4 文字）で文脈が消失する。本家 RWKV 同様、チャネル $c \in [0, d_{\text{model}}-1]$ ごとに学習可能パラメータ $w_c$ を持たせる。

$$\text{decay}_c = \exp\bigl(-\exp(w_c)\bigr) \in (0, 1)$$

- **対数マルチスケール初期化**:
  $$w_c = -0.37 - 5.13 \cdot \frac{c}{d_{\text{model}} - 1}$$
  - $c = 0$: $\text{decay} \approx 0.50$（半減期 約 1 バイト：UTF-8 バイト組立て）
  - $c = d_{\text{model}} - 1$: $\text{decay} \approx 0.996$（半減期 約 170 バイト ≒ 日本語約 55 文字の文脈保持）
- **状態更新（$O(1)$ メモリ）**:
  $$\text{state}_t = \text{state}_{t-1} \odot \text{decay} + \sigma(k_t) \odot v_t$$

### 2.3 BitNet b1.58 AbsMean 3値量子化（学習時 QAT / STE）
学習時は FP32 潜在重み $W \in \mathbb{R}^{d_{\text{in}} \times d_{\text{out}}}$ を `AdamW` で更新し、順伝播のみ 3値量子化する。

1. **AbsMean スケール**:
   $$\gamma = \max\left(\frac{1}{d_{\text{in}} d_{\text{out}}} \sum_{i, j} |W_{ij}|,\ 10^{-5}\right)$$
2. **3値量子化**:
   $$W_q = \text{clamp}\left(\text{round}\left(\frac{W}{\gamma}\right),\ -1,\ +1\right) \in \{-1, 0, +1\}$$
3. **STE 適用**:
   $$W_{\text{ste}} = W + \text{detach}(W_q \cdot \gamma - W)$$

### 2.4 完全乗算レス推論（BitPlane × `AND + POPCNT`）
入力が 0/1 スパイク $s \in \{0, 1\}^{d_{\text{in}}}$、重みが 3値 $W_q \in \{-1, 0, +1\}^{d_{\text{in}} \times d_{\text{out}}}$ のとき、各出力チャネル $j$ の内積は浮動小数点乗算を一切使わず整数カウントに還元される。

$$y_j = \gamma \cdot \left(\sum_{i:\, W_{q, ij}=+1} s_i - \sum_{i:\, W_{q, ij}=-1} s_i\right)$$

32 入力チャネルを 1 つの `u32` ワードにビットパックすると、重みは 2 枚のビットプレーン（`pos_masks`: $+1$ の位置、`neg_masks`: $-1$ の位置、合計 **2 bit/weight = FP32 比 1/16 サイズ**）で表現でき、32 シナプス分の演算が以下 2 行で完結する。

```rust
acc += (spike_word & pos_masks[base + w]).count_ones() as i32;
acc -= (spike_word & neg_masks[base + w]).count_ones() as i32;
```

- `spike_word == 0`（32 ニューロン連続未発火）のときは重みのロードごとスキップできる。
- CUDA では `__popc`、Metal では `popcount`、x86/ARM CPU ではネイティブ `POPCNT` 命令へ 1 サイクルで落ちる。

### 2.5 実質演算密度（Combined Sparsity）の評価指標
学習・推論ログには以下 3 指標を出力して効率を定量監視する。

- **スパイク発火率**: $r_{\text{spike}} = \text{mean}(S > 0)$
- **重みゼロ率**: $r_{w=0} = \text{mean}(W_q == 0)$
- **実質有効シナプス率**: $\rho_{\text{eff}} = r_{\text{spike}} \cdot (1 - r_{w=0})$（例: $0.113 \times (1 - 0.35) \approx 7.3\%$ → **約 13.6 倍の演算削減・乗算ゼロ**）

---

## 3. モジュール・API 設計

### 3.1 `crates/snn-model/src/bit_linear.rs`（新規）

| 型 / メソッド | 役割 |
| :--- | :--- |
| `BitLinear` (`#[derive(Module, Debug)]`) | `weight: Param<Tensor<2>>` を保持。`quantized_weight_ste()` で `(W_ste, zero_ratio)` を返す |
| `BitLinear::forward_3d(&self, x: Tensor<3>) -> (Tensor<3>, f32)` | 学習用。`x.matmul(w_ste.unsqueeze_dim::<3>(0))` を実行 |
| `BitLinear::forward_2d(&self, x: Tensor<2>) -> Tensor<2>` | 推論・検証用（密テンソル版） |
| `PackedBitLinear` | `d_in`, `d_out`, `words_per_col`, `gamma`, `pos_masks: Vec<u32>`, `neg_masks: Vec<u32>` |
| `PackedBitLinear::from_bit_linear(&BitLinear) -> Self` | 学習済み重みをビットプレーンへ変換 |
| `PackedBitLinear::pack_spikes(&[f32]) -> Vec<u32>` | 0/1 スパイクを 32ch / `u32` にパック |
| `PackedBitLinear::forward_packed(&self, &[u32]) -> Vec<f32>` | `AND + POPCNT` のみで完全乗算レス推論を実行 |

### 3.2 `crates/snn-model/src/lib.rs` の適用範囲

| 層 | 入力の種類 | 重み種別（Phase 1.5） | 備考 |
| :--- | :--- | :--- | :--- |
| `SpikingChannelMix::v_proj` | **0/1 LIF スパイク**（`4 * d_model`） | **`BitLinear`（必須）** | モデル内で最もパラメータ数が多く、直前がスパイクのため乗算レス効果が最大 |
| `SpikingTimeMix::o_proj` | **0/1 LIF スパイク**（`d_model`） | **`BitLinear`（推奨）** | `v_proj` と同じく直前がスパイク。第2ステップで適用 |
| `r_proj`, `k_proj`, `v_proj` (TimeMix) | 連続値（LayerNorm 後） | `Linear`（FP32/BF16） | Phase 3 で INT8 活性化＋BitLinear 化を検討 |
| `embed`, `lm_head` | トークン ID / Logits | `Embedding` / `Linear` | BitNet 論文の慣例通り高精度を維持 |

### 3.3 推論時の `PackedBitLinear` 切り替え設計
`SpikingRwkv` に `into_packed_inference()`（または `PackedSpikingRwkv` ラッパー）を持たせ、`load_checkpoint` 後に `BitLinear` 層を `PackedBitLinear` へ変換して推論できるようにする。`--packed` フラグで通常テンソル推論と `AND + POPCNT` 推論の出力一致・速度比較を行う。

### 3.4 `crates/snn-kernels`（Phase 2 GPU カーネル仕様）
現状の `for t in 0..seq_len` の Rust ループによるカーネル起動オーバーヘッド（RTX 5060 Ti で約 5,000 tok/s 頭打ちの原因）を解消するため、以下 2 本の CubeCL 0.11 カーネルを実装する。

1. **融合 LIF + Surrogate Backward カーネル**:
   - CubeCL 0.11 の `Array<Vector<F, N>>` 仕様に合わせ、系列長 `seq_len` のループを GPU スレッド内で完結させる。
   - VRAM 往復を `seq_len` 回から 1 回へ削減し、学習スループットを数万〜10万 tok/s 級へ引き上げる。
2. **ビットパック 3値加算累積（BitPlane-SNN GEMV）カーネル**:
   - 推論用に `pos_masks` / `neg_masks` と `spike_words` を GPU 共有メモリに載せ、CUDA `__popc` / Metal `popcount` で完全乗算レス推論を GPU 上で実行する。

---

## 4. Antigravity 実装タスク＆完了条件（DoD）

以下の順序でタスクを実行し、各ステップの DoD（完了条件）を満たしてから次へ進むこと。

### Task 1: チャネル別・学習可能マルチスケール減衰の導入
- **対象**: `crates/snn-model/src/lib.rs`
- **内容**: `SpikingTimeMix` の固定 `time_decay: f32` を `time_decay_raw: Param<Tensor<1>>`（$\exp(-\exp(w_c))$、対数初期化 `-0.37 .. -5.50`）へ置換。`forward` と `forward_step` の両方に適用。
- **DoD**:
  - `cargo test` が通る。
  - 青空文庫 1,000 ステップ（`--ckpt-dir checkpoints_ja_ms`）で、固定減衰ベースライン（Val Loss `1.5621`）を有意に下回る。

### Task 2: `BitLinear` と `PackedBitLinear` の実装＋数値一致テスト
- **対象**: `crates/snn-model/src/bit_linear.rs`, `crates/snn-model/src/lib.rs`
- **内容**: `BitLinear`（AbsMean 3値 QAT + STE）と `PackedBitLinear`（`pos_masks`/`neg_masks` + `AND + POPCNT`）を実装。
- **DoD**:
  - ランダムな重みと 0/1 スパイク入力に対し、`BitLinear::forward_2d` と `PackedBitLinear::forward_packed` の全要素誤差が `1e-5` 未満であることを検証する `#[test]` が `cargo test -p snn-model` でパスする。

### Task 3: `SpikingChannelMix::v_proj`（＋`SpikingTimeMix::o_proj`）の 3値化とメトリクス統合
- **対象**: `crates/snn-model/src/lib.rs`, `crates/snn-cli/src/main.rs`
- **内容**:
  - `SpikingChannelMix::v_proj` を `BitLinear` に差し替え（設定フラグで `o_proj` も切替可能にする）。
  - 学習ログに `w_zero`（重みゼロ率）と `eff_ops`（実質有効シナプス率 `fire * (1 - w_zero)`）を追加。
  - `--generate` で `PackedBitLinear` を使う `--packed` オプションを追加し、通常推論と生成結果が一致することを確認。
- **DoD**:
  - RTX 5060 Ti（CUDA）で Loss が発散せず収束し、`eff_ops < 10%` かつ Val Loss が通常 `Linear` 版と遜色ない水準に収まる。

### Task 4: 日本語 BPE トークナイザ対応（オプショナル切替）
- **対象**: `crates/snn-cli/Cargo.toml`, `crates/snn-cli/src/data.rs`, `crates/snn-cli/src/main.rs`
- **内容**: `tokenizers` クレートを導入し、`--tokenizer <path/to/tokenizer.json>` 指定時は BPE ID 列で学習・生成、未指定時は従来の UTF-8 バイトモード（`vocab_size=256`）で動くようにする。
- **DoD**:
  - 既存のバイトモードとの後方互換を保ったまま、日本語 `tokenizer.json` で学習・日本語生成が通る。

### Task 5: Phase 2 — CubeCL 0.11 融合カーネル化（`snn-kernels`）
- **対象**: `crates/snn-kernels/src/lib.rs`, `crates/snn-core/src/lib.rs`
- **内容**: CubeCL 0.11 の `Vector` 型仕様に合わせた融合 LIF カーネルとビットパック `AND + POPCNT` カーネルを実装し、CPU 参照実装との一致テストを整備。
- **DoD**:
  - `d_model=256, layers=4, seq_len=256` の学習スループットが現状（約 4,500〜5,300 tok/s）から大幅向上する。

### Task 6: Phase 3〜4 — 段階的スケールアップ
- **15M〜50M（RTX 5060 Ti 学習）**: `d_model=512〜768, layers=8〜12`、整数スパイク上限 $D$（ISN）の比較実験。
- **1B〜3B / 7B（M4 Max 推論・FT）**: `PackedBitLinear`（2 bit/weight）による超省メモリ推論と長文脈（64k+）での $O(1)$ State ベンチマーク。

---

## 5. 既知のハマりどころ・環境ガードレール（実装時厳守）

1. **Burn 0.22.1 の API 仕様**:
   - ユーザー API から `<B: Backend>` 型パラメータは廃止済み。`Tensor<D>`, `Linear`, `Embedding`, `LayerNorm`, `Device` をそのまま使う。
   - `#[derive(Module)]` 内の設定フィールド（`LifConfig` 等）には必ず `#[module(skip)]` を付ける。
   - `TensorData::to_vec` は非推奨。必ず `try_to_vec::<f32>()` を使う。
   - 3D テンソルの行列積は両辺ランク 3 が必要（`x.matmul(w.unsqueeze_dim::<3>(0))`）。
2. **CPU デバッグは `burn/flex` を使う**:
   - `burn/cpu`（`cubecl-cpu`）は上流の `pliron-llvm 0.19.0` / `llvm-sys` 依存不整合でビルド失敗するため、CPU テストは `burn/flex`（`Device::flex()`）を維持する。
3. **Arch Linux（WSL2）での CUDA 実行環境**:
   - Arch の `cuda` パッケージは `/opt/cuda` に入り CUDA 13.5 が先行しているため、ビルド・実行時は以下を維持する。
     ```bash
     export CUDA_PATH=/opt/cuda
     export CUDARC_CUDA_VERSION=13040
     export LD_LIBRARY_PATH="/usr/lib/wsl/lib:/opt/cuda/lib64:$LD_LIBRARY_PATH"
     ```
   - ビルド速度のため、プロジェクトは Windows 側マウント（`/mnt/d/...` や Google Drive）ではなく Linux ローカル領域（`~/dev/snn-llm` 等）に配置することを推奨。
4. **チェックポイントの互換性とアトミック保存**:
   - `burn::store::SafetensorsStore` は既定で上書き不可のため、`latest.tmp.safetensors` へ書き出してから `std::fs::rename` する現在のアトミック保存方式を維持する。
   - `time_decay_raw` や `BitLinear` 導入でパラメータ名が変わるため、改修ごとに `--ckpt-dir` を新規ディレクトリへ分けること。
