# SpikeCore GPU/CPU Execution Engine — Detailed Design (`TERSPIKE-ENG-DD-001`)
# SpikeCore GPU 実行エンジン 詳細設計書

> **English Abstract (Prior-Art Summary)**: This document specifies the low-level crate dependency graph, binary formats (`SNNP0001`/`SNNP0002`/`SNNP0003` packed models and `SNNT0001`/`SNNT0002` pre-tokenized datasets), CubeCL 0.11.4 GPU inference kernels (event-driven 2-bit spike BitLinear, warp-coalesced row-major 2-bit `Int8BitLinear`, fused FP32 RWKV+LIF step with on-chip Kogge-Stone spike compaction, INT8 `lm_head` GEMV), fused training kernels (`StepWeightCache`, 1-node custom STE with explicit `B::float_expand`, Chunked Fused CE, Blockwise 8-bit AdamW), Pure-Rust zero-NCCL Sync-DDP, and zero-dependency AVX2/NEON CPU SIMD fallback (`snn-kernels::cpu_fast`). Dual-licensed under `MIT OR Apache-2.0`.

| 項目 | 内容 |
| :--- | :--- |
| **文書番号** | `TERSPIKE-ENG-DD-001` |
| **対象エンジン名** | **SpikeCore**（`SpikeCore Engine` / Windows 製品名: `TerSpike SpikeCore` / CLI: `spikecore.exe`） |
| **上位設計書** | [GPU_ENGINE_BASIC_DESIGN.md](./GPU_ENGINE_BASIC_DESIGN.md)（`TERSPIKE-ENG-BD-001`） |
| **対象コードベース** | Rust Edition 2024 / Burn `0.22.1` / CubeCL `0.11.4` / Workspace `crates/snn-*` |
| **ライセンス** | `MIT OR Apache-2.0` |
| **文書ステータス** | 公開版（実装・パッケージング・検証基準） |

---

## 1. クレート・モジュール詳細構成と依存グラフ

### 1.1 ワークスペース依存グラフ

SpikeCore は 5 つのクレートで構成され、下位クレートから上位クレートへの一方向依存（DAG）を厳守する。特に `snn-model` には `cubecl` への直接依存を持たせず、`snn-kernels::gpu_fast` が `GpuFastClient`（`cubecl::client::Client`）および `GpuFastHandle`（`cubecl::server::Handle`）とバッファ操作ヘルパを再エクスポートすることで、バックエンド抽象境界を維持している。

```mermaid
flowchart TD
    Core["snn-core (LifConfig / firing_rate / effective_synapse_rate)"]
    Kernels["snn-kernels (gpu_fast / train_fast / lif_kernel / time_decay_kernel / bitplane_gemv / cpu_fast)"]
    Model["snn-model (SpikingRwkv / PackedSpikingRwkv / FastGpuSpikingRwkv / FastPackedSpikingRwkv / train_fast_ctx / presets / topology / hybrid_*)"]
    Harness["snn-harness (memory L1-L3 / salience / symbol_table / token_trie / protocol / tools / rft / web)"]
    Cli["snn-cli — 配布バイナリ spikecore.exe (main / data / ddp / fast_optim / sleep)"]

    Burn["burn 0.22.1 (std, optim, autodiff)"]
    CubeCL["cubecl 0.11.4 (std, stdlib)"]

    Core --> Burn
    Kernels --> Core
    Kernels --> Burn
    Kernels --> CubeCL
    Model --> Core
    Model --> Kernels
    Model --> Burn
    Harness --> Core
    Harness --> Kernels
    Harness --> Model
    Harness --> Burn
    Cli --> Core
    Cli --> Kernels
    Cli --> Model
    Cli --> Harness
    Cli --> Burn
```

### 1.2 主要ソースモジュール対応表

| クレート | モジュールパス | 主要公開型・関数 | 責務 |
| :--- | :--- | :--- | :--- |
| `snn-kernels` | [gpu_fast.rs](../crates/snn-kernels/src/gpu_fast.rs) | `repack_{col,row}_major_2bit_from_bitplanes`, `spike_bitlinear_event_driven_kernel`, `int8_bitlinear_gemv_kernel`, `rwkv_lif_step_fused_kernel`, `lm_head_int8_gemv_kernel` | `--gpu-fast` 向け 2-bit リパック、4 大推論カーネル＋補助カーネル、CPU 模擬関数 |
| `snn-kernels` | [train_fast.rs](../crates/snn-kernels/src/train_fast.rs) | `TernaryQuantOutput`, `fused_ternary_weight_quant`, `int8_ternary_gemm_tiled_kernel`, `fused_ln_tokenshift_ste`, `Blockwise8BitAdamWState`, `fused_adamw_{step,8bit_step}` | `--train-fast` / `--optim-8bit` 向け融合学習カーネルと Autodiff ブリッジ |
| `snn-kernels` | [lif_kernel.rs](../crates/snn-kernels/src/lif_kernel.rs) | `fused_lif_forward_kernel`, `fused_lif_backward_kernel`, `fused_lif_forward_seq` | 1 カーネルで `t=0..seq_len` を FP32 レジスタ完結する LIF Forward + Surrogate BPTT |
| `snn-kernels` | [cpu_fast.rs](../crates/snn-kernels/src/cpu_fast.rs) | `CpuThreadPool`, `FastColMajorBitLinear`, `FastInt8BitLinear`, `FastLmHeadInt8`, `FastLmHeadF32`, `active_simd_isa` | 外部クレート 0 の CPU SIMD（AVX2 / NEON / Scalar）＆スピン待機付きスレッドプール |
| `snn-kernels` | [lib.rs](../crates/snn-kernels/src/lib.rs) | `default_gpu_client_with_name`, `active_backend_name`, `benchmark_scale_gemv_suite`, `benchmark_int8_gemv_suite` | バックエンド優先検出（`cuda` > `vulkan` > `metal` > `cpu`）とスケールベンチマーク |
| `snn-model` | [gpu_fast_engine.rs](../crates/snn-model/src/gpu_fast_engine.rs) | `FastGpuSpikingRwkv`, `GpuRwkvState`, `GpuStepProfile`, `GpuProfileAccumulator`, `estimate_gpu_fast_vram_bytes_per_token` | VRAM 常駐 2-bit 推論エンジン、$O(1)$ 状態、プロファイラ、理論帯域推定 |
| `snn-model` | [train_fast_ctx.rs](../crates/snn-model/src/train_fast_ctx.rs) | `StepWeightCache`, `DeviceMetricsAccumulator`, `ChunkedCeOutput`, `chunked_fused_ce_forward_backward`, `TrainFastBackwardOutput` | 1×/step 重みキャッシュ、1-Node カスタム STE、Chunked Fused CE |
| `snn-model` | [presets.rs](../crates/snn-model/src/presets.rs) | `ModelPreset` (`115m`, `500m`, `3b`), `reference_7b_config`, `count_parameters`, `estimate_memory_with_fast` | プリセット定義とゼロ確保解析的 VRAM・`.snnp` 容量・GPU 適合性判定 |
| `snn-model` | [topology.rs](../crates/snn-model/src/topology.rs) | `OptimizerResizeOp`, `grow_ffn_width`, `grow_depth`, `prune_ffn_channels`, `prune_layer`, `refresh_or_invalidate_step_cache` | 二相睡眠向け恒等保存成長・32ch 物理枝刈り・最適化状態リサイズ |
| `snn-model` | [lib.rs](../crates/snn-model/src/lib.rs) | `SpikingRwkvConfig`, `SpikingRwkv`, `PackedSpikingRwkv`, `AmpPolicy`, `HybridLayerConfig`, `SNNP_MAGIC_V{1,2,3}` | モデル本体・`.snnp` 直列化/逆直列化・BF16 Autocast ポリシー |
| `snn-cli` | [fast_optim.rs](../crates/snn-cli/src/fast_optim.rs) | `FastAdamWOptimizer`, `FastAdamWConfig`, `FastOptimMode`, `resolve_param_weight_decay` | Fused FP32 / Blockwise 8-bit AdamW ラッパ・1D WD 除外・グローバル L2 クリップ |
| `snn-cli` | [ddp.rs](../crates/snn-cli/src/ddp.rs) | `parse_devices`, `AllReduceBus`, `DDP_BF16_SYNC_MIN_ELEMS`, `MicroBatch` | ゼロ NCCL Pure-Rust Multi-GPU Sync-DDP（BF16 ワイヤ圧縮・Bucket Overlap） |
| `snn-cli` | [main.rs](../crates/snn-cli/src/main.rs) | `CliArgs`, `LrSchedule`, `CliPrecision`, 推論・学習・診断エントリポイント | CLI パーサおよび全実行モードのオーケストレーション |

### 1.3 外部クレート最小化ポリシーと Feature フラグマトリクス

- **外部依存の厳格統制**:
  - `snn-core`: `burn`, `serde` のみ。
  - `snn-kernels`: `snn-core`, `burn` (`extension`), `cubecl` のみ（`cpu_fast.rs` は `std` のみで外部クレート 0）。
  - `snn-model`: `snn-core`, `snn-kernels`, `burn`, `serde`, `serde_json` のみ（`cubecl` 直接依存なし）。
  - `snn-harness`: `rusqlite`（`bundled` で Windows でも SQLite DLL 不要）、`axum`, `tokio`, `tokenizers`（`fancy-regex`）。`duckdb` は C++ ツールチェイン回避のためオプショナル Feature（既定オフ、純 Rust NDJSON＋SQL エクスポート）。
  - `snn-cli`: `anyhow`, `clap`, `rand`, `tokenizers`, `burn/safetensors`。

#### Cargo Feature フラグマトリクス

| Feature | 既定 | `snn-core` | `snn-kernels` | `snn-model` | `snn-harness` | `snn-cli` | 用途・対象環境 |
| :--- | :---: | :--- | :--- | :--- | :--- | :--- | :--- |
| `cpu` | **ON** | `burn/flex` | `snn-core/cpu`, `burn/flex` | `snn-kernels/cpu`, `burn/flex` | `snn-model/cpu`, `burn/flex` | 全下位 `cpu` | GPU 非依存ビルド・CI 単体テスト・CPU ポータブル版 |
| `cuda` | OFF | `burn/cuda`, `burn/cubecl` | `+ cubecl/cuda` | `+ burn/cuda` | `+ burn/cuda` | 全下位 `cuda` | NVIDIA GPU 最高性能ビルド（WSL2 / Linux / Windows CUDA） |
| `vulkan` | OFF | `burn/vulkan`, `burn/cubecl` | `+ cubecl/vulkan` | `+ burn/vulkan` | `+ burn/vulkan` | 全下位 `vulkan` | クロスベンダ GPU（Windows 標準 MSI 既定バックエンド候補） |
| `metal` | OFF | `burn/metal`, `burn/cubecl` | `+ cubecl/metal` | `+ burn/metal` | `+ burn/metal` | 全下位 `metal` | macOS Apple Silicon ネイティブビルド |
| `duckdb` | OFF | — | — | — | `dep:duckdb` (`bundled`) | — | 組み込み DuckDB 実行が必要な分析環境向け（任意） |

> **ビルド例**: `cargo build --release -p snn-cli --no-default-features --features cuda`（`cpu` と GPU Feature は排他的に指定可能、または MSI ランチャ構成でバックエンド別バイナリを同梱）。

---

## 2. バイナリフォーマット詳細仕様

すべての多バイト整数・浮動小数点値は **Little-Endian（LE）** で格納する。

### 2.1 `.snnp` パック済みモデル形式（`SNNP0001` / `SNNP0002` / `SNNP0003`）

実装: `PackedSpikingRwkv::save_packed` / `load_packed`（[snn-model/src/lib.rs](../crates/snn-model/src/lib.rs#L4625-L4860)）。

| セクション | フィールド | 型 / サイズ | バージョン差異・説明 |
| :--- | :--- | :--- | :--- |
| **1. Header** | `magic` | `[u8; 8]` | `"SNNP0001"`（v1 純 RWKV）、`"SNNP0002"`（v2 動的減衰＋Tied Embed 既定）、`"SNNP0003"`（v3 ハイブリッド SWA/TTT） |
| **2. Config** | `cfg_len` | `u32` (4 B) | `1 <= cfg_len <= 16 MiB` を強制検証 |
| | `cfg_json` | `[u8; cfg_len]` | UTF-8 JSON シリアライズ済み `SpikingRwkvConfig` |
| **3. Embed** | `embed_weight` | `len(u64)` + `[f32; V * d_model]` | トークン埋め込み行列（行優先 `[vocab_size, d_model]`） |
| **4. Blocks** | `n_blocks` | `u64` (8 B) | `n_blocks == config.n_layers` を検証 |
| (各層 `l`) | `ln1` | `CpuLayerNorm` | `gamma: Vec<f32>`, `has_beta: u8`, `beta?: Vec<f32>`, `eps: f32` |
| | `time_mix_tag` | `u8` (1 B) | **`SNNP0003` のみ**（`0 = Rwkv`, `1 = Swa`, `2 = Ttt`）。v1/v2 は暗黙的に `0 (Rwkv)` |
| | `time_mix` ペイロード | 可変 | **Rwkv**: `time_decay`, `state_norm_scale`, `time_mix_{r,k,v}` (各 `[d]` FP32)、`has_dyn: u8`（**v2/v3 のみ**; 1 なら `time_decay_raw`, `time_mix_w`, `decay_w1`, `decay_w2`）、`{r,k,v}_proj`（`PackedContProj`）、`o_proj`（`PackedSpikeProj`）。<br>**Swa (v3)**: `{q,k,v,o}_proj`（各 BF16 生 `u16` ビット列）。<br>**Ttt (v3)**: `{q,k,v,o,gate}_proj`（BF16 `u16`）、`w_init`（FP32）、`ttt_norm`（FP32 LN）。 |
| | `ln2` | `CpuLayerNorm` | ChannelMix 前 LayerNorm |
| | `channel_mix` | 可変 | `time_mix_{k,r}` (`[d]` FP32)、`k_proj`・`r_proj`（`PackedContProj`）、`v_proj`（`PackedSpikeProj`） |
| **5. Head** | `ln_out` | `CpuLayerNorm` | 最終 LayerNorm |
| | `has_lm_head` | `u8` (1 B) | **v2/v3**: `0` = `tie_embeddings`（`embed_weight` 再利用でペイロード 0 B）、`1` = `CpuLinear` 格納。**v1**: 常に `CpuLinear` 格納。 |

#### 3 値射影の内部格納（BitPlane 形式）
- `PackedBitLinear` / `PackedInt8BitLinear` は、ディスク上では `[d_out, words_per_col]`（`words_per_col = ceil(d_in / 32)`）のデュアルビットプレーン `pos_masks: Vec<u32>`（`w == +1`）、`neg_masks: Vec<u32>`（`w == -1`、`pos & neg == 0`）、および FP32 スケール `gamma: f32` として格納される（1 重みあたり実質 2 bit）。
- 500M（`493.47M` パラメータ、94.96% 3 値）の `SNNP0002` ファイルサイズは **`207 MB`**（FP32 換算比 **`9.11×`** 圧縮）。
- 保存時は `<path>.tmp` へ書き込み・`flush()` 後に `fs::rename` するアトミック置換を行い、失敗時は `.tmp` を自動削除する。

### 2.2 可変 `d_ffn_per_layer` ヘッダ互換仕様（二相睡眠動的トポロジ対応）

`SpikingRwkvConfig` は以下のオプショナルフィールドにより、既存 `.snnp` および `config.json` との 100% 後方互換性を維持しつつ層ごとの可変 FFN 幅を表現する。

```rust
#[serde(default, skip_serializing_if = "Option::is_none")]
pub d_ffn_per_layer: Option<Vec<usize>>,
```

- **後方互換規則**: `d_ffn_per_layer` が省略（`None`）された既存 `SNNP0001/0002/0003` では、全層が `ffn_mult * d_model` として解釈される。
- **アライメント・下限不変条件（`try_validate_d_ffn_per_layer`）**:
  - `widths.len() == n_layers`
  - すべての層 `l` について `w > 0` かつ `w % 32 == 0`（`FFN_CHANNEL_ALIGN = 32`、BitPlane `u32` パック境界に整合）
  - トポロジ運用時は `w >= min_ffn_width_for_model(d_model) = align_up_32(max(128, d_model))`
- **状態・スクラッチ拡張方針**: `GpuRwkvState` および `HwScratch` は、可変幅モデル向けに各層 `l` の `chan_lif_v_off` を `d_ffn_for_layer(l)` 単位で積み上げ、`spikes_f32` / `k_ffn` / `active_idx_and_counts` 等の共有スクラッチは `config.max_d_ffn()` で一括確保する設計とする。

### 2.3 `.bin` 事前トークン化データセット形式（`SNNT0001` / `SNNT0002`）

実装: [snn-cli/src/data.rs](../crates/snn-cli/src/data.rs#L28-L88)。

| オフセット | サイズ | フィールド | 仕様 |
| :--- | :--- | :--- | :--- |
| `0x00` | 8 B | `magic` | `b"SNNT0001"`（`u32`, 4 B/tok）または `b"SNNT0002"`（`u16`, 2 B/tok, `vocab_size <= 65536`） |
| `0x08` | 4 B | `vocab_size` | `u32` LE（`SNNT0002` では `<= 65536` を検証） |
| `0x0C` | 8 B | `num_tokens` | `u64` LE（総トークン数） |
| `0x14` | 可変 | `tokens` | `SNNT0001`: `[u32; num_tokens]`、`SNNT0002`: `[u16; num_tokens]` |

- **メモリ効率**: `SNNT0002` はメモリ上でもネイティブ `u16` 配列として保持し、マイクロバッチ生成時のみ `i64` へ変換する。大規模コーパス学習でホスト RAM を **`-9.31 GiB`** 削減し、ロード時間 `< 0.5s` を達成している。
- **特殊トークン（`SPECIAL_TOKENS` 10 個）**: `<|bos|>`, `<|eos|>`, `<|user|>`, `<|assistant|>`, `<|think|>`, `<|/think|>`, `<|call|>`, `</|call|>`, `<|obs|>`, `</|obs|>`（`<|obs|>...</|obs|>` 区間は SFT/RFT/GRPO で `loss_mask = 0.0` を強制）。

---

## 3. GPU 推論エンジン詳細設計（`--gpu-fast`）

### 3.1 `FastGpuSpikingRwkv` とゼロ動的確保ワークスペース

`FastGpuSpikingRwkv`（[gpu_fast_engine.rs](../crates/snn-model/src/gpu_fast_engine.rs)）は `FastGpuBackend` により以下の 2 モードを統一 API で提供する。

- `FastGpuBackend::Hardware(Box<HwGpuFastEngine>)`: `cuda` / `vulkan` / `metal` 実機 GPU 実行。モデルロード時に全 2-bit リパック重み・1D パラメータ結合バッファ（`tm_params_1d`, `cm_params_1d`）・`HwScratch` を VRAM へ事前確保し、`forward_step()` 中の `client.empty()` 呼び出しを **0 回**とする。
- `FastGpuBackend::CpuSim(Box<CpuSimFastEngine>)`: GPU 非搭載環境・`--features cpu` テスト向け。ハードウェア GPU と**完全に同一の 2-bit リパック済みバッファおよび INT8 パック済み `lm_head`** に対して CPU 等価関数を実行する。

#### 1 ステップ 1 回 D2H 同期の仕組み（`logits_and_meta`）
- `HwScratch::active_idx_and_counts` は単一の `u32` VRAM バッファであり、`[0] = 層ごとの発火数 K`、`[1] = ステップ累積発火数`、`[2..2+max_dim] = 発火チャネル添字` を格納する。
- ステップ開始時（`embed_lookup_and_reset_spikes_kernel`）に `[1]` を `0` へリセットし、各層の Kernel 3（RWKV LIF / ChannelMix LIF）が `[1] += K` を累積する。
- 最終の Kernel 4（`lm_head_{int8,fp32}_gemv_kernel`）の `write_spike_meta = true` オプションにより、スレッド 0 が `logits_and_meta[vocab_size] = active_idx_and_counts[1] as f32` を追記する。
- ホスト側は `gpu_read_f32(client, logits_and_meta, vocab_size + 1)` の**ただ 1 回の D2H リード**で全ロジットと実効発火率を同時取得する。

### 3.2 `GpuRwkvState` メモリマップ（厳密 $O(1)$ デバイス常駐状態）

`GpuRwkvState` は全 `n_layers` 層の再帰状態を単一のフラット FP32 VRAM バッファ（`GpuStateStorage::Gpu { client, handle, flat_len }`）に連続パッキングする。

```text
GpuRwkvState フラット VRAM バッファ (要素型: f32, 総要素数: state_flat_len)
├── Layer 0
│   ├── [time_state_off  .. +d_model]   : RWKV 再帰状態 S_t        (FP32, 4 * d_model B)
│   ├── [time_lif_v_off  .. +d_model]   : TimeMix LIF 膜電位 V_t   (FP32, 4 * d_model B)
│   ├── [time_prev_x_off .. +d_model]   : TimeMix TokenShift 前値  (FP32, 4 * d_model B)
│   ├── [chan_lif_v_off  .. +d_ffn]     : ChannelMix LIF 膜電位    (FP32, 4 * d_ffn B)
│   └── [chan_prev_x_off .. +d_model]   : ChannelMix TokenShift    (FP32, 4 * d_model B)
├── Layer 1 ...
└── Layer (n_layers - 1)
```

- **500M 純 RWKV 厳密サイズ**: $22 \times (4 \times 1280 + 5120) \times 4\text{ B} = 901,120\text{ B} = \mathbf{880.0\text{ KiB}}$（コンテキスト長に一切依存しない）。
- **`reset()`**: `launch_zero_f32_buffer` の **1 カーネル起動**で全層状態を一括ゼロクリア。
- **`clone_state()`**: `gpu_alloc_f32` + `launch_copy_f32_buffer` の **1 カーネル VRAM-to-VRAM コピー**で独立フォーク（`snn-harness` Layer C 自動想起の基盤）。
- **ハイブリッド層併用時**: SWA 層の BF16 リングバッファ KV キャッシュ（`HybridSwaHostState`）および TTT 層の Fast Weights（`HybridTttHostState`）を同一 `GpuRwkvState` 内で一貫管理し、`to_packed_state()` / `load_from_packed_state()` でホスト `PackedRwkvState` と相互変換可能。

### 3.3 ロード時 2-bit リパックとワープコアレッシング設計

`.snnp` の BitPlane（`pos_masks`, `neg_masks`）をそのまま GPU で読むと、スパイク駆動時のランダム列アクセスやワープ内ストライドアクセスで帯域効率が劣化する。SpikeCore はロード時に 3 値の 2-bit 符号（**`00 = 0`, `01 = +1`, `10 = -1`**, 16 重み / `u32`）へ演算種別ごとに最適化リパックする。

| 対象射影 | リパック関数 | テンソル形状・添字式 | 1 `u32` の中身 | GPU ワープ（32 スレッド）アクセスパターン |
| :--- | :--- | :--- | :--- | :--- |
| **Spike `BitLinear`** (`o_proj`, `v_proj`) | `repack_col_major_2bit_from_bitplanes` | `[d_in, ceil(d_out / 16)]`<br>`packed[i * out_words + ow]` | 入力 `i` の連続 16 出力重み `W_q[i, ow*16 + 0..15]` | 発火した ~8% の列 `i` のみ訪問。各スレッドが 1 バイト（4 出力チャネル `quad_idx`）を担当し、ワープ 32 スレッドで連続 32 B（L1 1 セクタ）を **100% コアレッシング**。500M (`d_out=1280`) で 1 発火列 = `80 u32 = 320 B` 連続フェッチ。 |
| **Continuous `Int8BitLinear`** (`r,k,v`, `ch_k,ch_r`) | `repack_row_major_2bit_from_bitplanes` | `[ceil(d_in / 16), d_out]`<br>`packed[iw * d_out + j]` | 出力 `j` の連続 16 入力重み `W_q[iw*16 + 0..15, j]` | 隣接スレッド `j = 0..31` が `packed[iw * d_out + 0..31]` の **128 B 連続キャッシュラインを 1 トランザクションでコアレッシング読み込み**。`shared_x_q` はバンクコンフリクト 0 のブロードキャスト読み出し。 |
| **INT8 `lm_head`** (`--lm-head-int8`) | `quantize_lm_head_rows_int8` + `pack_int8_rows_warp_coalesced_u32` | `[ceil(d_model / 4), vocab_size]`<br>`packed[w4 * vocab_size + v]` | 語彙 `v` の連続 4 つの対称 `i8` 重み（LE 4 バイト）＋FP32 `row_scales[v]` | 隣接スレッド `v = 0..31` が `packed[w4 * vocab_size + 0..31]` を 128 B コアレッシング取得。各バイトは `((byte ^ 0x80) as i32) - 128` のブランチレス符号拡張で高速復号。 |

### 3.4 4 大推論カーネルおよび補助パイプラインカーネル詳細

| カーネル分類 | CubeCL カーネル名 | ストレージバインディング数 | Workgroup / Grid | Shared Memory | 主要処理と数値特性 |
| :--- | :--- | :---: | :--- | :--- | :--- |
| **Kernel 1a** | `spike_compaction_kernel` | 3 | `256` / `(1,1,1)` | `1 KiB` (`s_scan[256]`) | 非ゼロスパイク（Binary / ISN / Bipolar）を 256ch タイルでプレフィックスサム圧縮。 |
| **Kernel 1b** | `spike_bitlinear_event_driven_kernel` | 4 | `256` / `ceil(ceil(d_out/4)/256)` | **`8 KiB`** (`1024 x (u32+i32)`) | GPU 上の `K` を直接参照（ゼロホスト同期）。`MAX_SHARED_ACTIVE_SPIKES = 1024` タイル単位で活性イベントを共有メモリへキャッシュし、**乗算 0 回**のビット判定＋`i32` 加減算で 4 出力チャネル（`acc0..acc3`）を並列累積、最後に FP32 `gamma` を 1 回乗算。 |
| **Kernel 2** | `int8_bitlinear_gemv_kernel` | 3 | `256` / `ceil(d_out/256)` | **`<= 13 KiB`** (`256 f32 + bucket i32`) | 共有メモリで `alpha = max(\|x\|).max(1e-5)` を木リダクションし、`round_ties_even_cube` で `[-127, 127]` へ On-the-Fly 量子化。16 レーン展開の**乗算 0 回** `i32` 累積後、FP32 `(alpha/127)*gamma` を乗算。`padded_in > 3072` は自動でグローバルフォールバック（ゼロ同期）。 |
| **Kernel 3a** | `rwkv_lif_step_fused_kernel` | **8** | `256` / `(1,1,1)` | `1 KiB` (`s_scan[256]`) | 厳格 FP32 で動的減衰 `exp(-exp(clamp(w+dw,-8,2)))` / 静的減衰・`scale_t`・再帰状態 `S_t`・LIF 発火（ソフト/ハードリセット、単極/双極、Binary/ISN）を更新し、同一カーネル内でオンチップ Kogge-Stone プレフィックスサム圧縮と `total_spikes` 累積を完結。 |
| **Kernel 3b** | `channel_mix_lif_step_fused_kernel` | **5** | `256` / `(1,1,1)` | `1 KiB` (`s_scan[256]`) | 厳格 FP32 で ChannelMix の LIF 状態更新＋オンチップスパイク圧縮を 1 起動で完結。 |
| **Kernel 4a** | `lm_head_int8_gemv_kernel` | **6** | `256` / `ceil(V/256)` | **`<= 13 KiB`** | `x_norm` を共有メモリで対称 INT8 量子化し、ワープコアレッシング `u32` (4×`i8`) と `i32` 内積、`row_scales[v] * x_scale` 適用、スレッド 0 が `out[V] = total_spikes` を同時格納。 |
| **Kernel 4b** | `lm_head_fp32_gemv_kernel` | **5** | `256` / `ceil(d_out/256)` | **`<= 12 KiB`** | FP32 `lm_head`（Tied/Untied 両対応）および動的減衰 LoRA（`apply_tanh = true` で `tanh(xw @ decay_w1)` を融合）兼用の汎用密 GEMV。 |
| **補助群** | `embed_lookup_and_reset_spikes`, `ln_and_time_mix_shift_{static,dynamic}`, `ln_and_chan_mix_shift`, `layer_norm_1d`, `sigmoid_gate_residual_add`, `residual_add_inplace` | 3–7 | `256` / 1 or `ceil(d/256)` | `0–1 KiB` | 層間の端数演算を極限まで融合し、1 層あたりのカーネル起動回数を圧縮。 |

### 3.5 Shared Memory バケットと CubeCL 0.11.4 CUDA MLIR / WGPU 回避設計

CubeCL 0.11.4 のバックエンド（CUDA PTX/MLIR・Vulkan/SPIR-V・Metal MSL）を単一 Rust ソースから安定駆動するため、以下の 6 つの設計規律を全カーネルへ適用している。

1. **Shared Memory バケット量子化（`shared_fast_bucket`）と 16 KiB 上限厳守**:
   - `#[comptime] shared_capacity` を `{256, 512, 1024, 2048, 3072}` の 5 バケットに離散化し、モデル次元差異によるカーネル再コンパイル爆発を防止。
   - `MAX_SHARED_FAST_DIM = 3072`（`3072*4 + 256*4 = 13 KiB < 16 KiB`）、`MAX_SHARED_ACTIVE_SPIKES = 1024`（`8 KiB < 16 KiB`）とし、Vulkan/WGPU の最小保証ワークグループ共有メモリ上限 `16 KiB` を厳守。超過時は自動的に 2 パスグローバルメモリ経路へフォールバックする。
2. **明示アンロール木リダクション ＆ 明示アンロール Kogge-Stone スキャン**:
   - `while` ループ＋動的ストライドによる共有メモリ更新が CubeCL 0.11.4 の CUDA/MLIR 変換で SSA/バリア最適化不具合やレジスタスピルを誘発する問題を回避するため、`tid < 128`〜`tid < 1` の明示アンロール木リダクションおよび `p1, p2, p4, p8, p16, p32, p64, p128` の明示アンロール Kogge-Stone プレフィックスサムを採用し、各段の前後で `sync_cube()` と明示代入（`shared[tid] = shared[tid] + ...`）を記述する。
3. **ストレージバッファバインディング数 `<= 8` 制約の遵守**:
   - WGPU/Vulkan 既定上限（`maxStorageBuffersPerShaderStage = 8`）を超えないよう、1D パラメータ配列を `tm_params_1d`（`ln1_gamma/beta + mix_{r,k,v,w}`）や `cm_params_1d`、`active_idx_and_counts` へ事前パッキングする。
4. **バックエンド非依存の厳密 IEEE-754 丸め（`round_ties_even_cube`）**:
   - GPU バックエンド間で `.round()` の tie-breaking 挙動（ties-away-from-zero vs ties-to-even）が揺れる問題を回避し、`floor()` と `select()` のみで構成した `round_ties_even_cube` により CPU `f32::round_ties_even()` と全バックエンドでビット一致させる。
5. **非ゼロスライスオフセット回避**:
   - CubeCL/CUDA の `gather` / `scatter` / `matmul` で非ゼロスライスオフセットが不正参照を起こす既知挙動に対し、`chunked_fused_ce_forward_backward` では `start > 0` チャンクへ `.add_scalar(0.0)` を適用してオフセット 0 の新規連続バッファを強制確保する。
6. **16-bit グリッド次元上限回避（`MAX_GRID_DIM = 65_535`）**:
   - 学習 GEMM 等では `tile_m = CUBE_POS_Y + CUBE_POS_Z * tiles_m_y_stride` の 3D グリッド展開を行い、Vulkan/WGPU の `65535` グリッド制限を超える長シーケンス・大バッチでも安全に起動できる。

---

## 4. GPU 高速学習エンジン詳細設計（`--train-fast` / `--optim-8bit` / `Sync-DDP`）

### 4.1 全体フローと `StepWeightCache`（BF16 専用解放）

従来の BitNet 学習では、勾配累積 `ga` マイクロステップと勾配チェックポイント再計算（`2x`）のたびに全 3 値層の量子化が `2 * ga` 回（500M `ga=8` で 16 回/step）反復されていた。`StepWeightCache`（[train_fast_ctx.rs](../crates/snn-model/src/train_fast_ctx.rs)）はこれを **1 Optimizer Step あたり厳密 1 回**へ削減する。

```mermaid
flowchart LR
    StepStart["Step 開始: StepWeightCache::refresh()"] --> Quant1["fused_ternary_weight_quant (全 3値層を 1回だけ量子化)"]
    Quant1 --> Bf16Drop["BF16 有効時: w_q_f32 を [1,1] へ即時解放 (500M で ~1.87 GiB 節約)"]
    Bf16Drop --> MicroLoop["Microstep ループ (x grad_accum)"]
    MicroLoop --> Fwd["Hidden Forward (StepWeightCache 参照 + 1-Node Custom STE 接続)"]
    Fwd --> ChunkCE["Chunked Fused CE (C=1024 チャンク / FP32 LogSumExp / Tied Embed 勾配合算)"]
    ChunkCE --> Bwd["Backbone Backward (BF16 Tensor Core dX/dW + DeviceMetricsAccumulator ゼロ同期集計)"]
    Bwd --> Sync["Sync-DDP All-Reduce (numel > 4096 は BF16 Wire / <= 4096 は FP32+FP64 厳密平均)"]
    Sync --> Opt["FastAdamWOptimizer::step() (Fused FP32 or Blockwise 8-bit / FP32 マスター重み更新)"]
```

- **量子化カーネル（Pillar 1）**: `total_elems <= 65,536` は単一ワークグループ 1 起動（`fused_ternary_weight_quant_single_kernel`）、大型行列は `<= 256` ブロックのグリッドストライド 3 パス（`ternary_abs_sum_blocks_kernel` → `fused_ternary_weight_quant_kernel` → `ternary_finalize_zero_ratio_kernel`）により、アトミック演算ゼロ・ホスト同期ゼロで `(w_q_f32, w_q_bf16, gamma_f32, zero_ratio_f32)` を生成する。
- **BF16 専用メモリ解放**: `mixed_precision_bf16 && supports_dtype(BF16)` 環境では、Forward/Backward ともに `w_q_bf16` のみを使用するため、`StepWeightCache::refresh` 内で `entry.w_q_f32 = Tensor::zeros([1, 1], &dev)` と即座に置換して VRAM を **約 `1.87 GiB`（500M）** 解放する。
- **Forward 実行パス（Pillar 2）**:
  - BF16 混合精度時: スパイク（`{0..D}`）および INT8 量子化活性値（`[-127, 127]`）と 3 値重み（`{-1, 0, +1}`）はいずれも BF16 で丸め誤差ゼロ（Lossless）表現可能であるため、`StepWeightCache` の `w_q_bf16` をそのまま cuBLAS Tensor Core `matmul` へ投入し、FP32 の `act_scale * gamma` を適用する。
  - FP32 時: 2D タイル化共有メモリカーネル `int8_ternary_gemm_tiled_kernel`（`16×16 = 256` スレッド、`64×64` 出力タイル、`BK=16`、`shared_x[64×17]` パディングでゼロバンクコンフリクト、`4×4` VGPR レジスタブロック、厳密 `i32` 累積 → FP32 エピローグ）を実行する。

### 4.2 1-Node カスタム STE ブリッジと `B::float_expand` 不変条件

Burn 標準の自動微分で量子化式を構築すると、1 射影あたり十数個の Autodiff ノードが生成されグラフ管理・メモリ負荷が肥大化する。SpikeCore は `#[backend_extension]` を用いた **1-Node カスタム STE（`CachedTernarySteBackend` / `CachedTernarySteBackward`）** で `[x, weight] -> y_fwd` を単一ノードへ圧縮する。

- **Backward 厳密式**:
  - 入力勾配: $\frac{\partial L}{\partial x} = \left(\frac{\partial L}{\partial y} W_q^\top\right) \cdot \gamma$（事前量子化入力時は $\cdot (\text{act\_scale} \cdot \gamma)$）
  - マスター重み勾配: $\frac{\partial L}{\partial W} = X_{\text{for\_dw}}^\top \frac{\partial L}{\partial y}$（出力は常に FP32 へ戻して `Param<Tensor<2>>` へ登録）
- **厳格不変条件（`B::float_expand` ルール）**:
  - Burn 0.22.1 の低レベル `Backend` プリミティブ（`B::float_mul`, `B::float_div`）は、高レベル `Tensor` API と異なり CubeCL/CUDA 上で自動ブロードキャストを行わない。`[B, T, 1]` や `[1, 1, C]`、`[1, 1]` のまま演算すると VRAM 範囲外読み出し（OOB / NaN / サイレント破損）を引き起こす。
  - そのため、`CachedTernarySteBackward`（`gamma_2d`, `scale_2d`）および `fused_ln_tokenshift_ste`（`act_scale`, `tm_3d`, `one_minus_tm`）のすべての低レベル二項演算前に、ターゲット形状 `[m, d_in]` や `[B, T, C]` への**明示的 `B::float_expand` を必須不変条件**として強制する。

### 4.3 Chunked Fused `Linear + CrossEntropy`（`chunked_fused_ce_forward_backward`）

`[B, T, vocab_size]` の全ロジット・Softmax 確率テンソルを同時展開すると、大バッチ・大語彙時に数 GiB のピーク VRAM を消費する。SpikeCore はトークン軸を `C = DEFAULT_CE_CHUNK_TOKENS (1024)` 単位に分割し、以下の 4 段をチャンクごとに実行して中間バッファを即時破棄する。

1. `Z_c = H_c @ W_proj`（`[c_len, V]`、BF16 射影後ただちに FP32 キャスト）。
2. 厳格 FP32 Max-Shift LogSumExp でチャンク損失 `chunk_loss` を算出（オプション `loss_mask` 適用）。
3. 解析的ロジット勾配 $G_c = (\text{softmax}(Z_c) - \text{one\_hot}(y_c)) \cdot \frac{\text{mask}_c \cdot \text{loss\_scale}}{N_{\text{valid}}}$ を `scatter(IndexingUpdateOp::Add, -1.0)` で算出。
4. `grad_H_c = G_c @ W_bwd` と `grad_lm_weight_f32 += ...` を FP32 累積。Tied Embedding 時（`weight_is_vocab_by_d == true`）は `embed.weight` の入力勾配と出力勾配を正確に合算する。
5. **ゼロ除算ガード**: 全トークンが `<|obs|>` / pad マスクで `N_valid == 0` となった場合、即座に `loss = 0.0`, `grad_h = 0`, `grad_w = 0` を返し、NaN を完全防止する。

### 4.4 `FastAdamWOptimizer`（Fused FP32 / 128 要素 Blockwise 8-bit）

実装: [fast_optim.rs](../crates/snn-cli/src/fast_optim.rs)、[train_fast.rs](../crates/snn-kernels/src/train_fast.rs#L2131-L2480)。

| 項目 | `FastOptimMode::FusedFp32` | `FastOptimMode::Blockwise8Bit` (`--optim-8bit`) |
| :--- | :--- | :--- |
| **マスター重み精度** | **厳格 FP32**（不変条件） | **厳格 FP32**（不変条件） |
| **1 次モーメント $m$** | FP32（4 B/param） | 128 要素ブロック対称 `i8`（`[-127, 127]`）＋ FP32 `scale_m` |
| **2 次モーメント $v$** | FP32（4 B/param） | 128 要素ブロック符号なし `u8`（`[0, 255]` で $\sqrt{v}$ を格納し低分散分解能を最大化）＋ FP32 `scale_v` |
| **最適化状態フットプリント** | `8.0 B/param` | `ceil(numel / 128) * 264 B` = **`2.0625 B/param`**（74.2% 削減） |
| **GPU カーネル構成** | `fused_adamw_fp32_kernel`（ベクトル化 1 パス） | `fused_adamw_8bit_kernel`（128 スレッド/ブロック、4 バイトを `u32` へパック読み書き、ブロック内 max リダクション再量子化） |
| **Weight Decay 除外規則** | `D >= 2` は適用。`D == 1` は既定除外（ただし `anchored_decay == true` 時の `time_decay_raw` はアンカー周辺デルタを 0 へ正則化するため適用） | 同一規則（`resolve_param_weight_decay`） |
| **グローバル L2 クリップ** | 全学習パラメータの二乗和を FP64 集計し、`coef < 1.0` の場合のみ勾配スケーリング | 同一 |

### 4.5 Pure-Rust Multi-GPU `Sync-DDP`（ゼロ NCCL・ストリーミング BF16 同期）

実装: [ddp.rs](../crates/snn-cli/src/ddp.rs)。Windows/WSL2 や異種 GPU（内蔵 GPU + eGPU 等）でも NCCL 構築なしで動作する純 Rust 同期データ並列エンジンである。

- **スレッド構成**: `world_size` 個の永続 OS スレッドを起動し、各スレッドを専属 GPU（`Device::cuda(dev_id)`）へ固定バインド。
- **2-Slot Ping-Pong `AllReduceBus`**: 世代カウンタ `generation & 1` で 2 スロットを交互使用し、高速ランクが低速ランクの未読スロットを上書きする競合を構造的に排除。異常終了・パニック時は RAII ガード `BusAbortGuard` が全ランクの待機バリアを即座に解除しデッドロックを防止する。
- **ストリーミング 1 パラメータ単位転送**: `ModuleVisitor` 順にローカル GPU 勾配を取り出して削除してからホスト同期・再アップロードするため、同期時の追加 VRAM は最大 1 パラメータ分に抑えられる。
- **ハイブリッドワイヤ精度（既定 `--ddp-bf16-sync`）**:
  - `numel > 4096`（`DDP_BF16_SYNC_MIN_ELEMS`）の大型 2D 重み勾配: GPU 上で BF16 へキャストして D2H → CPU で `std::thread::scope` 並列平均（`world_size == 2` はゼロ確保・ゼロクローン in-place 平均）→ H2D 後に GPU 上で FP32 へ復元。PCIe 転送量を半減し、2× RTX 5060 Ti で **`1,833–1,853 ms`** を達成。
  - `numel <= 4096`（LayerNorm、バイアス、`time_decay_raw` 等）および `--no-ddp-bf16-sync` 指定時: 厳密 FP32 ワイヤ＋固定ランク順 FP64 平均によりビット同一の勾配を全ランクへ配信。
- **バケット非同期重複（`--ddp-overlap`）**: 16 MiB パラメータバケット単位で D2H・CPU 平均・H2D をパイプライン重複させる。

---

## 5. CPU フォールバック＆ハイブリッド・外部記憶連携

### 5.1 CPU 高速推論エンジン（`FastPackedSpikingRwkv` / `snn-kernels::cpu_fast`）

GPU 非搭載端末や Windows CPU ポータブル版では、外部クレート依存ゼロの `snn-kernels::cpu_fast` が自動的に起動する。

- **`CpuThreadPool`**:
  - `default_cpu_threads()` は論理コア数の半分を `1..=8` にクランプ（SMT スラッシングと帯域飽和を回避）。
  - 世代カウンタ `AtomicU64` によるロックフリー起動と `WORKER_SPIN_ITERS = 4000` の短時間スピン待機後、`Condvar` パークへ移行（連続 GEMV 時はサブマイクロ秒起動、アイドル時 CPU 使用率 0%）。
  - 並列分割境界を 16 要素（64 バイト = 1 キャッシュライン）へアラインし、False Sharing を防止。
- **3 種の SIMD カーネル**:
  - `FastColMajorBitLinear`: ロード時に `[d_in, padded_d_out]`（32B アライン `i8`）へ展開。発火チャネルのみ走査し、バイナリ時は `i16` へ SIMD 加減算（オーバーフロー防止のため `SPIKE_I16_FLUSH_BLOCK = 16,384` ごとに `i32` へフラッシュ）。
  - `FastInt8BitLinear`: 出力優先 `[d_out, padded_d_in]` 展開。AVX2 では `_mm256_sign_epi8` + `_mm256_maddubs_epi16` の 4 行アンロール乗算ゼロ内積、ARM64 では NEON ビット符号選択を実行。
  - `FastLmHeadInt8` / `FastLmHeadF32`: 語彙行単位対称 INT8（AVX2 `_mm256_maddubs_epi16` / NEON `vmull_s8`、メモリ 4 分の 1）および AVX2/FMA FP32。

### 5.2 ハイブリッド層（SWA / TTT）および `snn-harness` 接続インターフェース

- **ハイブリッド層（`SNNP0003`）**:
  - `HybridLayerConfig::preset_500m()` では 22 層のうち `ttt_layers = [6, 13]`（10 ヘッド・Woodbury チャンク 16・Sherman-Morrison 更新）および `swa_layers = [19, 21]`（Window `512`・10Q/2KV GQA・RoPE $\theta=10000$）を接木可能。`FastGpuSpikingRwkv` は RWKV 層を VRAM 常駐で実行しつつ、ハイブリッド層は `FastSwaTimeMix` / `FastTttTimeMix` へシームレスに橋渡しする。
- **`snn-harness` ソフトウェア KV 代替＆3 層外部記憶連携**:
  - `TokenGenerator` トレイト（`PackedCpuGenerator` / `PackedGpuGenerator`）を介して `HarnessEngine` が推論エンジンを抽象化。
  - **Layer A**: Prefill 入力テキストを `SymbolTable::virtualize()` で圧縮し、生成トークン列を `StreamExpander` で逐次展開。
  - **Layer B**: 記憶エントリ・プロンプト重要スパン（`SalienceTracker`）を `TokenTrie` へ登録し、ステップごとの `logits` へ `TrieBiasConfig` に基づく保守的バイアスを適用。
  - **Layer C**: `logits_entropy_bits(&logits)` が `RecallGate` の発火条件（相対 EMA 差分 `>= 1.2 bits` 等）を満たすと、`GpuRwkvState::clone_state()` で VRAM 状態を O(1) フォーク → L1 SQLite（`MemoryStore`）から検索した記憶スパンを注入 → エントロピー改善が `>= 1.0 bit` ならフォーク状態を採用、未達なら元状態へロールバック（最大 `auto_recall_max_forks = 4` 回/ターン、クールダウン `16` ステップ）。

---

## 6. エラーハンドリング・異常検知・ログ＆プロファイリング仕様

### 6.1 終了コードとエラー処理規約

| 終了コード | 分類 | 発生条件・挙動 |
| :---: | :--- | :--- |
| `0` | 正常終了 | 推論・学習・診断・`--dry-run-vram` の正常完了 |
| `1` | 実行時 / I/O / 検証エラー | 不正な `.snnp` / `.bin` マジック・破損ファイル・VRAM 不足・パリティ検証不一致・DDP ランク異常終了 |
| `2` | CLI 引数エラー | `clap` による未定義フラグ・排他フラグ矛盾（例: `--bf16` と `--precision fp32` 併用、`--devices` 重複/負値） |

- **GPU 初期化フォールバック**: `--gpu-fast` 実行時にハードウェア GPU が見つからない場合、エラー終了せず `backend = "cpu-sim"` へフォールバックし、バナーに明示表示する（ハードウェア必須モードの API `try_from_packed_hardware_gpu` は `Option::None` を返却）。
- **学習時異常ガード**:
  - **NaN / ゼロ除算防止**: Chunked CE の `N_valid == 0` ガード、AbsMean `gamma >= 1e-5`、AbsMax `alpha >= 1e-5`、動的減衰 `clamp(-8.0, 2.0)`、状態正規化 `max(1 - decay^2, 1e-6).sqrt()`。
  - **GRPO 発火率ガードレール**: 発火率が `[grpo_fire_min (0.01), grpo_fire_max (0.40)]` を逸脱した場合に崩壊/飽和を検知・警告。
  - **DDP パニック波及**: いずれかのランクがエラー・パニックした場合、`BusAbortGuard::drop` が全ランクの `Condvar` 待機を解放し、ハングを防止して詳細理由を標準エラー出力へ出力する。

### 6.2 プロファイリング＆メトリクス出力仕様

| プロファイラ | 有効化フラグ | 計測項目 | 出力形式 |
| :--- | :--- | :--- | :--- |
| **GPU 1トークン** | `--profile-gpu` | `spike_bitlinear_us`, `int8_bitlinear_us`, `rwkv_decay_lif_us`, `lm_head_us`, `host_sync_us`, `effective_vram_mb_per_tok`, `tok_per_sec`, `effective_bandwidth_gb_per_sec` | `GpuProfileAccumulator::format_table`（Markdown テーブル） |
| **CPU 1トークン** | `--profile-cpu` | `bit_linear_us`, `int8_bit_linear_us`, `lif_us`, `rwkv_state_us`, `swa_us`, `ttt_us`, `lm_head_us`, `other_us` | `CpuProfileAccumulator::format_table`（Markdown テーブル） |
| **高速学習ステップ** | `--profile-train` | `weight_quant_ms`, `forward_ms`, `ce_loss_ms`, `backward_ms`, `ddp_sync_ms`, `optim_step_ms`, `tok/s` | ステップ平均サマリ＋`metrics.jsonl` |
| **解析的 VRAM 診断** | `--dry-run-vram` | 静的 VRAM（Master / Grad / AdamW / BF16・StepCache）、動的活性化 VRAM、ランタイム余裕（`768 MiB + 5%`）、`.snnp` 圧縮サイズ、$O(1)$ 状態サイズ、16/24/40/80 GB GPU 適合判定（`GpuFitStatus`） | ゼロ確保即時レポート出力 |

---

## 7. Windows `.msi` / `.exe` ビルド＆パッケージング詳細設計

本セクションは、SpikeCore を OSS プロジェクトとして公式の **Windows `.msi` インストーラ**および**単体ポータブル `.exe`** へパッケージングするための詳細実装仕様を定義する。

### 7.1 リリースビルド構成

エンドユーザー向けリリースビルドでは、ワークスペースルート `Cargo.toml` に以下相当の最適化プロファイルを適用する。

```toml
[profile.release]
opt-level = 3
lto = "thin"
codegen-units = 1
strip = "symbols"
panic = "abort"
```

- **出力バイナリ名**: `snn-cli` クレートから生成されたバイナリをパッケージング工程で `spikecore.exe` へリネーム配置する（または将来 `[[bin]] name = "spikecore"` エイリアスを追加）。
- **ビルドフレーバー**:
  1. **Standard Windows MSI（推奨）**: Vulkan + CPU AVX2（`--no-default-features --features vulkan`）を標準収録し、任意 Feature として NVIDIA CUDA アクセラレータバイナリ（`spikecore-cuda.exe`、`--no-default-features --features cuda`）を同梱可能。
  2. **Portable Single-File EXE**: `spikecore.exe`（CPU AVX2 版および Vulkan 版）を単一 ZIP として配布。レジストリ無変更で展開即実行可能。

### 7.2 ディレクトリ配置仕様

```text
[システム領域 — 管理者権限・MSI 管理]
C:\Program Files\SpikeCore\
├── bin\
│   ├── spikecore.exe              # メイン CLI（自動バックエンド検出 / ランチャ）
│   └── spikecore-cuda.exe         # (任意 Feature) NVIDIA CUDA 最適化バイナリ
├── docs\
│   ├── README.txt                 # クイックスタートガイド
│   ├── LICENSE-MIT.txt
│   └── LICENSE-APACHE.txt
└── assets\
    └── spikecore-snnp.ico         # .snnp モデルファイル用アイコン

[ユーザーデータ領域 — 一般ユーザー権限・アンインストール時保護]
%LOCALAPPDATA%\SpikeCore\
├── models\                        # ユーザー配置の *.snnp / tokenizer.json
├── memory\                        # snn-harness L1 SQLite DB / L3 NDJSON トレース
├── cache\
│   └── cubecl\                    # CubeCL コンパイル済みシェーダ / PTX キャッシュ
└── logs\                          # 診断ログ

[ユーザー設定領域]
%APPDATA%\SpikeCore\
└── config.toml                    # 既定デバイス・スレッド数・Web Cockpit ポート設定
```

### 7.3 WiX Toolset v4（`cargo-wix` / `.wxs`）パッケージ設計

WiX Toolset v4（XML スキーマ `http://wixtoolset.org/schemas/v4/wxs`）による `.wxs` マニフェスト設計方針を以下に示す。

#### MSI 識別子とアップグレード規約
- **`UpgradeCode` GUID**: リリース系統（v1.x）を通じて**永久固定**（例: `{A8D4E210-6C9F-4B7A-9E31-51C0F8429B01}`）。
- **`ProductCode` / `Package/@Version`**: 各リリースで自動更新（`Major.Minor.Patch`、SemVer 同期）。
- **`MajorUpgrade`**: `DowngradeErrorMessage="A newer version of TerSpike SpikeCore is already installed."` を設定し、`Schedule="afterInstallInitialize"` により旧版をクリーン置換。

#### Feature ツリー設計

| Feature ID | 既定状態 | 内容 |
| :--- | :--- | :--- |
| `CoreRuntime` | **必須（Level=1）** | `spikecore.exe`, ライセンス文書, `%LOCALAPPDATA%\SpikeCore` 初期フォルダ案内 |
| `CudaAccelerator` | **既定 ON（Level=1）** | `spikecore-cuda.exe`（NVIDIA CUDA 12/13 最適化バックエンド） |
| `SystemPath` | **既定 ON（Level=1）** | システム環境変数 `PATH` へ `[INSTALLFOLDER]bin` を追記（`Environment Action="set" Part="last" System="yes"`） |
| `SnnpAssociation` | **既定 ON（Level=1）** | `.snnp` 拡張子 → `SpikeCore.Model.1` ProgID、専用アイコン、右クリックメニュー（Chat / Inspect）登録 |
| `StartMenuShortcuts` | **既定 ON（Level=1）** | スタートメニュー「SpikeCore CLI」「SpikeCore Documentation」ショートカット |

#### WiX v4 `.wxs` 構造テンプレート

```xml
<Wix xmlns="http://wixtoolset.org/schemas/v4/wxs">
  <Package Name="TerSpike SpikeCore"
           Manufacturer="TerSpike Project"
           Version="$(var.ProductVersion)"
           UpgradeCode="A8D4E210-6C9F-4B7A-9E31-51C0F8429B01"
           Scope="perMachine">
    <MajorUpgrade DowngradeErrorMessage="A newer version of TerSpike SpikeCore is already installed." />
    <MediaTemplate EmbedCab="yes" CompressionLevel="high" />

    <StandardDirectory Id="ProgramFiles64Folder">
      <Directory Id="INSTALLFOLDER" Name="SpikeCore">
        <Directory Id="BINFOLDER" Name="bin" />
        <Directory Id="DOCSFOLDER" Name="docs" />
        <Directory Id="ASSETSFOLDER" Name="assets" />
      </Directory>
    </StandardDirectory>

    <ComponentGroup Id="CoreComponents" Directory="BINFOLDER">
      <Component Id="SpikeCoreExe" Guid="*">
        <File Id="SpikeCoreExeFile" Source="$(var.BinDir)\spikecore.exe" KeyPath="yes" />
      </Component>
      <Component Id="PathEnv" Guid="*">
        <Environment Id="PATH" Name="PATH" Value="[BINFOLDER]"
                     Permanent="no" Part="last" Action="set" System="yes" />
      </Component>
      <Component Id="SnnpAssoc" Guid="*">
        <ProgId Id="SpikeCore.Model.1" Description="SpikeCore Packed SNN Model (.snnp)"
                Icon="SnnpIcon.ico" IconIndex="0">
          <Extension Id="snnp" ContentType="application/x-spikecore-model">
            <Verb Id="chat" Command="Open Chat with SpikeCore"
                  TargetFile="SpikeCoreExeFile"
                  Argument="--load-packed &quot;%1&quot; --gpu-fast --chat" />
          </Extension>
        </ProgId>
      </Component>
    </ComponentGroup>

    <Feature Id="CoreRuntime" Title="SpikeCore Engine Core" Level="1" Absent="disallow">
      <ComponentGroupRef Id="CoreComponents" />
    </Feature>
  </Package>
</Wix>
```

### 7.4 VC++ Redist & CUDA Driver / NVRTC / Vulkan 動的ロード戦略

Windows エンドユーザー端末で DLL 欠損クラッシュ（`0xC0000135 STATUS_DLL_NOT_FOUND`）を根絶するため、以下の実行時プローブ＆ディスパッチシーケンスを採用する。

```mermaid
flowchart TD
    Start["spikecore.exe 起動"] --> CrtCheck["UCRT / VC++ Runtime (Windows 10/11 標準 UCRT + 静的リンク/同梱確認)"]
    CrtCheck --> ProbeCuda{"nvcuda.dll & NVRTC DLL LoadLibraryW 成功 かつ GPU >= 1 基検出?"}
    ProbeCuda -- "Yes" --> RunCuda["CUDA バックエンド起動 (spikecore-cuda / CubeCL CUDA)"]
    ProbeCuda -- "No" --> ProbeVk{"vulkan-1.dll LoadLibraryW 成功 かつ Compute Queue 検出?"}
    ProbeVk -- "Yes" --> RunVk["Vulkan バックエンド起動 (CubeCL Vulkan/WGPU)"]
    ProbeVk -- "No" --> ProbeAvx2{"x86_64 AVX2 検出?"}
    ProbeAvx2 -- "Yes" --> RunAvx2["CPU Fast AVX2 起動 (--cpu-fast, 500M 56.2 tok/s)"]
    ProbeAvx2 -- "No" --> RunScalar["CPU Fast Scalar 起動 (100% 互換フォールバック)"]
```

- **CUDA 動的検出の要点**:
  - `spikecore.exe` 自体を `nvcuda.dll` / `nvrtc64_*.dll` へ直接ロード時リンク（Import Table 静的依存）しない。代わりに起動時プローブ（`LoadLibraryW`）で NVIDIA ドライバ＋NVRTC 利用可否を確認し、利用可能な場合のみ CUDA 実行パス（`spikecore-cuda.exe` への透過委譲または遅延ロード `delay-load`）を選択する。
  - NVIDIA ドライバが古い（CUDA 12 未満）または未導入の場合、エラーダイアログを出さず Vulkan → CPU AVX2 へ自動フォールバックし、コンソールへ 1 行の情報ログを出力する。
- **サイレントインストール・アンインストール CLI**:
  - 企業配布（Intune / SCCM / Winget）向けサイレント導入:
    ```powershell
    msiexec /i SpikeCore-v1.0.0-x64.msi /qn /norestart ADDLOCAL=CoreRuntime,CudaAccelerator,SystemPath,SnnpAssociation
    ```
  - サイレントアンインストール:
    ```powershell
    msiexec /x SpikeCore-v1.0.0-x64.msi /qn /norestart
    ```

### 7.5 GitHub Actions CI/CD リリース＆署名ワークフロー設計

タグプッシュ（`v*.*.*`）をトリガに以下の 4 ステージパイプラインを自動実行する。

1. **Stage 1: Build & Parity Gate**
   - `windows-latest`, `ubuntu-latest`, `macos-14` マトリクスで `cargo fmt --check`, `cargo clippy -- -D warnings`, `cargo test --workspace` を実行。
   - 自己ホスト GPU ランナー（RTX 5060 Ti 相当）では `--features cuda` ビルド＋`--verify-gpu-fast` パリティ検証を実施。
2. **Stage 2: Package Construction**
   - Windows: `wix build`（WiX v4）で `.msi` 生成、ポータブル ZIP 生成。
   - Linux/macOS: `tar.gz` / `.deb` / `.pkg` 生成。
3. **Stage 3: Authenticode Signing & Checksums**
   - Windows `.msi` と `.exe` へ Azure Trusted Signing（または EV 証明書 + `signtool.exe sign /fd SHA256 /tr http://timestamp.digicert.com /td SHA256`）で署名。
   - 全アーティファクトの `SHA256SUMS.txt` を生成し、GitHub Artifact Attestations を付与。
4. **Stage 4: Publish & Winget PR**
   - GitHub Releases へ下書きまたは正式公開し、`wingetcreate update` により `microsoft/winget-pkgs` へのマニフェスト更新 PR を自動作成。

---

## 8. テスト・検証・ベンチマーク仕様

### 8.1 数値一致基準およびパリティマトリクス

すべてのリリース候補（RC）は、以下の 6 項目の数値パリティ基準を満たさなければならない。

| 検証項目 | 基準（Reference） | 比較対象（Target） | 合格基準 | 自動テスト / コマンド |
| :--- | :--- | :--- | :--- | :--- |
| **1. Kernel 1–4 単体パリティ** | `bitplane_gemv_cpu` / `lif_forward_cpu` / 密参照 | `gpu_fast` CPU模擬 ＆ GPU カーネル | `max_abs_diff < 1e-5`（全発火率 `0%–100%`、非 32 倍数次元含む） | `cargo test -p snn-kernels gpu_fast` |
| **2. GPU 高速推論 E2E パリティ** | `PackedSpikingRwkv`（CPU リファレンス） | `FastGpuSpikingRwkv`（`--gpu-fast --lm-head-int8`） | **Top-1 トークン一致率 `16/16`（100%）**（FP32 `lm_head` 時は `max_logits_diff < 1e-4`） | `--verify-gpu-fast` |
| **3. 高速学習 1 ステップ勾配パリティ** | 標準 `forward_backward_checkpointed` | `forward_backward_train_fast`（`StepWeightCache` + 1-Node STE + Chunked CE） | 損失差 `< 1e-5`、全パラメータ勾配差 `< 1e-5`（CPU）/ `< 1e-4`（CUDA）、`w_zero` 差 `< 1e-6`、0 NaN | `cargo test -p snn-model train_fast_ctx` |
| **4. 高速学習 20 ステップ収束パリティ** | ベースライン学習（2× RTX 5060 Ti Sync-DDP） | `--train-fast`（2× RTX 5060 Ti Sync-DDP） | 20 ステップ連続実行で `loss` / `val_loss` / `w_zero` 厳密一致、0 NaN | 2× RTX 5060 Ti E2E 検証 |
| **5. 8-bit AdamW 安定性・容量** | `FastOptimMode::FusedFp32` | `FastOptimMode::Blockwise8Bit`（`--optim-8bit`） | 全マスター重み `DType::F32` 維持、損失単調減少、状態バイト `< 1/3`（実測 `2.0625 B/param`） | `cargo test -p snn-cli fast_optim` |
| **6. 動的トポロジ恒等保存性** | 成長前モデル出力 | `grow_ffn_width` / `grow_depth` 直後出力 | `max_abs_diff < 1e-5`（残差出力ゼロ初期化による完全恒等性） | `cargo test -p snn-model topology` |

### 8.2 実測ベンチマークベースライン表（RTX 5060 Ti 16GB Blackwell / WSL2 CUDA 13.4）

#### (A) 推論性能・メモリ実測ベースライン

| モデル | 実行モード | スループット | 比較 / 改善倍率 | VRAM I/O・レイテンシ詳細 | 精度パリティ |
| :--- | :--- | ---: | :--- | :--- | :--- |
| **500M** (`493.47M`, 94.96% 3値) | `--gpu-fast --lm-head-int8` | **`72.0–77.7 tok/s`** | `--packed-gpu` (`18.1 tok/s`) 比 **`4.0×–4.3×`** | `114.44 MB/tok` VRAM I/O、INT8 `lm_head` **`422 µs/tok`**（FP32 `1,211 µs/tok` 比 **`2.87×`**） | `16/16` Top-1 完全一致 |
| **500M** (`493.47M`) | `--cpu-fast --lm-head-int8`（AVX2×8） | **`56.2 tok/s`** | GPU なしリアルタイム推論 | ゼロ外部依存 `CpuThreadPool` + AVX2 SIMD | リファレンス一致 |
| **115M** (`105.9M` tied) | `--cpu-fast --lm-head-int8`（AVX2×8） | **`189.5–225.4 tok/s`** | ベースライン比 **`12.15×`** | 1 トークン ~`4.4–5.3 ms` | リファレンス一致 |
| **500M** ストレージ＆状態 | `.snnp` (`SNNP0002`) + `GpuRwkvState` | — | FP32 比 **`9.11×` 圧縮** | ディスク **`207 MB`**、$O(1)$ 再帰状態 **`880 KiB` (`901,120 B`)**、KV キャッシュ **`0 B`** | — |

#### (B) 学習性能実測ベースライン（500M / 2× RTX 5060 Ti 16GB Sync-DDP）

| 項目 | ベースライン | `--train-fast` | 改善効果 | 備考 |
| :--- | ---: | ---: | :--- | :--- |
| **学習スループット** | `3,571 tok/s` | **`4,283–4,296 tok/s`** | **`+20.0%`** | 2× RTX 5060 Ti Pure-Rust Sync-DDP |
| **Forward 高速化** | `1.00×` | **`1.62×`** | `-38.3%` 時間短縮 | `StepWeightCache` 1×/step + BF16 Tensor Core |
| **AdamW ステップ高速化** | `1.00×` | **`1.59×`** | `-37.1%` 時間短縮 | `FastAdamWOptimizer` 融合カーネル |
| **DDP 勾配同期時間** | FP32 全転送 | **`1,833–1,853 ms`** | PCIe 帯域半減 | ストリーミング BF16 Wire（`numel > 4096`） |
| **データセットホスト RAM** | `SNNT0001` (`u32`) | **`SNNT0002` (`u16`)** | **`-9.31 GiB`** | ネイティブ `u16` メモリ保持 |
| **数値安定性・パリティ** | 基準 | **0 NaNs** | 20-step 完全一致 | `loss` / `val_loss` / `w_zero` パリティ確認済 |

### 8.3 代表検証・ベンチマークコマンドリファレンス

```powershell
# 1. ゼロ確保 VRAM・.snnp 容量・GPU 適合性事前診断 (500M / --train-fast / --optim-8bit)
spikecore --preset 500m --bf16 --grad-checkpoint --train-fast --optim-8bit --devices 0,1 --dry-run-vram

# 2. GPU イベント駆動 2-bit 推論 + INT8 lm_head + プロファイリング + パリティ検証
spikecore --load-packed model_500m.snnp --tokenizer v2_bpe16k.json `
  --gpu-fast --lm-head-int8 --profile-gpu --verify-gpu-fast `
  --generate --prompt "TerSpike v2 is" --max-tokens 64 --temperature 0.0

# 3. CPU 高速 SIMD 推論 + ソフトウェア KV 代替 (Layers A/B/C) 対話モード
spikecore --load-packed model_500m.snnp --tokenizer v2_bpe16k.json `
  --cpu-fast --lm-head-int8 --auto-recall --show-kv-assist --chat

# 4. 2-GPU Sync-DDP 高速学習 + プロファイリング
spikecore --preset 500m --data-bin corpus_u16.bin --tokenizer v2_bpe16k.json `
  --devices 0,1 --batch-size 4 --grad-accum 8 --seq-len 1024 `
  --bf16 --grad-checkpoint --train-fast --profile-train --steps 1000
```

---

## 関連文書 / Related Documents

- 基本設計書 / Basic Design: [GPU_ENGINE_BASIC_DESIGN.md](./GPU_ENGINE_BASIC_DESIGN.md)
- 105M モデルカード / 105M Model Card: [HF_MODEL_CARD_105M.md](./HF_MODEL_CARD_105M.md)
