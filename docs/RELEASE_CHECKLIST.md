# TerSpike / SpikeCore — OSS Release & Zenodo DOI Checklist (`v0.1.0-alpha`)
# TerSpike / SpikeCore — OSS 公開・Zenodo DOI 取得チェックリスト（`v0.1.0-alpha`）

> **Scope / 対象**: Copy-paste-ready manual release workflow for publishing TerSpike / SpikeCore (`snn-llm`) to GitHub under `MIT OR Apache-2.0` and archiving the `v0.1.0-alpha` snapshot on Zenodo for a permanent, timestamped DOI (defensive prior-art publication).  
> 本書は、TerSpike / SpikeCore を `MIT OR Apache-2.0` で GitHub 公開し、Zenodo 連携によりタイムスタンプ付き永続 DOI（公知技術・先願証明）を取得するための手動実行手順書です。

---

## 0. Replace `<your-org>` Placeholder / `<your-org>` プレースホルダの置換

Before creating the initial commit, replace `<your-org>` with your actual GitHub username or organization name across metadata and docs (`Cargo.toml`, `crates/*/Cargo.toml`, `README.md`, `README_ja.md`, `CITATION.cff`, `docs/HF_MODEL_CARD_105M.md`, `colab/`). Also optionally update `authors` and `date-released` in `CITATION.cff`.

初回コミット前に、`<your-org>` をご自身の GitHub ユーザー名または Organization 名へ一括置換し、必要に応じて `CITATION.cff` の `authors`・`date-released` を調整してください。

```powershell
# Inspect all remaining <your-org> placeholders (PowerShell)
Get-ChildItem -Recurse -File -Exclude Cargo.lock | Where-Object { $_.FullName -notmatch '\\target\\|\\\.git\\' } | Select-String -Pattern "<your-org>"
```

---

## 1. Clean Initial Git Initialization / クリーンな Git 初期化

This repository currently has **no prior `.git` history**, so `git init -b main` guarantees a 100% clean initial history with zero leaked local commits or artifacts.

本リポジトリには既存の `.git` 履歴が存在しないため、`git init -b main` によりローカル履歴の混入がない完全クリーンな初回コミットを作成できます。

```bash
git init -b main
```

<details>
<summary>Optional: Orphan-branch recipe (only if converting an existing repo with prior history / 既存履歴を完全に切り離す場合)</summary>

```bash
git checkout --orphan clean-main
git rm -rf --cached .
git add .
git commit -m "chore: initial OSS research preview (v0.1.0-alpha)"
git branch -D main
git branch -m main
```

</details>

---

## 2. Pre-Push Verification / プッシュ前最終確認

Run all checks below **before** pushing anything to GitHub. Verify zero weights/binaries (`*.safetensors`, `*.snnp`, `*.bin`, `*.db`, `*.duckdb`), zero secrets/private IPs/personal paths, and passing CPU tests.

GitHub へプッシュする前に、以下をすべて実行し、重み・バイナリ・秘匿情報・ローカルパスが 0 件であること、および CPU テストが全件パスすることを確認してください。

```bash
# 1. Stage all non-ignored files and inspect status
git add .
git status

# 2. Verify tracked file list (confirm ZERO target/, *.safetensors, *.snnp, *.bin, *.db, logs/, eval/results/)
git ls-files

# 3. Check for any tracked files larger than 1 MB (Linux/macOS/Git Bash)
git ls-files -z | xargs -0 ls -lh | awk '$5 ~ /[MG]/ {print $5, $9}'

# 4. Run full pure-Rust CPU workspace tests (no GPU / LLVM required)
cargo test --workspace --features cpu
```

```powershell
# PowerShell equivalent for checking tracked files > 1 MB and scanning tracked files for leaks
git ls-files | ForEach-Object { Get-Item $_ } | Where-Object { $_.Length -gt 1MB } | Select-Object FullName, Length
git ls-files | Select-String -Pattern "hf_[A-Za-z0-9]{15,}|ghp_|github_pat_|sk-[A-Za-z0-9]|AIza|192\.168\.|202\.79\.159\.|C:\\Users\\|/home/<user>|file:///d:" -CaseSensitive:$false
```

- [ ] `git ls-files` contains **zero** model weights (`*.safetensors`, `*.snnp`, `*.bin`), databases (`*.db`, `*.duckdb`), `.env` files, `target/`, or `logs/`.
- [ ] Tracked files > 1 MB check returns **0** unexpected large files.
- [ ] Secret / IP / local-path scan returns **0** matches.
- [ ] `cargo test --workspace --features cpu` passes completely.

---

## 3. Initial Commit, Annotated Tag & Push / 初回コミット・タグ作成・プッシュ

1. Create a new **public** empty repository on GitHub (do **not** add README or LICENSE in the GitHub UI, since this repo already includes them).
2. Commit, tag `v0.1.0-alpha`, and push manually:

```bash
git commit -m "chore: initial OSS research preview (v0.1.0-alpha)"
git tag -a v0.1.0-alpha -m "TerSpike / SpikeCore v0.1.0-alpha — Research Preview"

git remote add origin https://github.com/<your-org>/terspike.git
git push -u origin main
git push origin v0.1.0-alpha
```

---

## 4. Enable GitHub <-> Zenodo Integration **BEFORE** Publishing the Release
## 4. リリース公開「前」に GitHub ↔ Zenodo 連携を有効化

> [!IMPORTANT]
> **Order Matters / 順序厳守**: Enable the repository toggle in Zenodo **BEFORE** clicking **"Publish release"** on GitHub! Zenodo only archives GitHub Releases published *after* the webhook is activated.  
> **必ず GitHub Release を公開する前に** Zenodo 側でリポジトリ連携を ON にしてください。ON にする前に公開したリリースは自動アーカイブされません。

1. Sign in to [Zenodo](https://zenodo.org/) using **Log in with GitHub**.
2. Open **Account menu → GitHub** (`https://zenodo.org/account/settings/github/`).
3. Click **Sync now** if your new `terspike` repository does not appear immediately.
4. Flip the switch **ON** for `<your-org>/terspike`.
5. Confirm GitHub **Settings → Webhooks** now shows an active `zenodo.org` webhook.

---

## 5. Create the GitHub Release (`v0.1.0-alpha`) / GitHub Release の作成

1. On GitHub, go to **Releases → Draft a new release**.
2. Choose existing tag **`v0.1.0-alpha`**.
3. Set Release title: **`TerSpike / SpikeCore v0.1.0-alpha — Research Preview`**.
4. Check **Set as a pre-release**.
5. Paste the release notes template below and click **Publish release**.

### Release Notes Template (Copy-Paste Ready)

```markdown
## TerSpike / SpikeCore `v0.1.0-alpha` (Research Preview)

First public open-source Research Preview of **TerSpike** (purely KV-cache-free, multiplication-free Spiking-RWKV × BitNet b1.58 language model) and **SpikeCore** (software-neuromorphic execution engine in Rust + Burn 0.22 + CubeCL 0.11), dual-licensed under **`MIT OR Apache-2.0`**.

### Highlights
- **Spiking-RWKV × BitNet b1.58 (`snn-core`, `snn-model`)**: Token-as-Time LIF/ISN neurons ($T=1$/token, $D=1/2$), dynamic anchored multiscale decay, $O(1)$ recurrent state (`288 KiB` @ 115M, `880 KiB` @ 500M, `2.66 MiB` @ 3B), and BitNet b1.58 ternary weights (`~4.0%` effective synaptic ops density verified at `105.9M`, Val PPL `12.35`, zero distillation).
- **SpikeCore Execution Engine (`snn-kernels`, `snn-model`, `snn-cli`)**:
  - Event-driven 2-bit packed inference (`--gpu-fast` on CUDA/Vulkan/Metal, `--cpu-fast` zero-dependency AVX2/NEON/Scalar CPU SIMD) + optional INT8 `lm_head` (`--lm-head-int8`).
  - Fast training engine (`--train-fast` with `StepWeightCache`, 1-node custom STE, Chunked Fused CE, `--optim-8bit` Blockwise 8-bit AdamW with FP32 master weights, and zero-NCCL Pure-Rust Sync-DDP).
- **External Memory & Salience Harness (`snn-harness`)**: Clean-room, zero-heap-allocation Semantic Salience Auto-Pinning, tag-based tool protocol (`rust_check`, `calc`, `mem_get`, `mem_put`), 3-tier anti-poisoning memory (L1/L2 SQLite + L3 DuckDB-native NDJSON), and Web Cockpit UI.
- **Biphasic Sleep Consolidation (`--sleep-cycle`)**: Offline shadow NREM/REM autonomous topology growth (exact identity-mapping init) + 32-channel aligned physical pruning + `ABORT_NIGHTMARE` rollback.
- **Design & Benchmark Docs**: Basic/Detailed SpikeCore engine specs, Biphasic Sleep design spec, 105.9M Model Card, Colab/Multi-GPU runbooks, and Golden Eval 80 benchmark suite.

### Verification
- `cargo test --workspace --features cpu`: passes with zero GPU/LLVM dependencies.
- Zero external copyleft dependencies (`MIT OR Apache-2.0` dual-licensed).

### Notes
- Model weights (`.snnp` / `.safetensors`) and pretraining corpora are intentionally excluded from git and distributed separately.
```

---

## 6. Mint Zenodo DOI & Add Citation Badge / Zenodo DOI 確認・バッジ追記

Within 1–5 minutes of publishing the GitHub Release:
1. Check `https://zenodo.org/account/settings/github/` — your release will show a green **DOI badge** (e.g., `10.5281/zenodo.XXXXXXX`).
2. Verify Zenodo automatically imported metadata from `CITATION.cff` (title, version `0.1.0-alpha`, license, abstract, authors).
3. Update `CITATION.cff` (uncomment `doi: "10.5281/zenodo.XXXXXXX"`) and add the Zenodo DOI badge to `README.md` and `README_ja.md`:

```markdown
[![DOI](https://zenodo.org/badge/DOI/10.5281/zenodo.XXXXXXX.svg)](https://doi.org/10.5281/zenodo.XXXXXXX)
```

4. Commit & push the DOI badge update to `main`:

```bash
git add CITATION.cff README.md README_ja.md
git commit -m "docs: add Zenodo DOI for v0.1.0-alpha"
git push origin main
```
