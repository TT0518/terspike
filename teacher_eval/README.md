# TerSpike v2 教師モデル実力見極めスイート（Head-to-Head Probe）

Mac Studio 上のローカル教師候補（改造 **Gemma 4 TTT-MLP** vs **Qwen 4 TTT+PHOTON** など）が、**TerSpike v2 500M の SFT v5 蒸留教師としてどれだけ優秀か**を実測・比較するための専用ベンチマークです。

- **評価用 Golden Eval 80（`eval/eval_80.jsonl`）とは完全隔離**（重複ゼロを `verify_and_test.py` で機械保証）。
- **完全ローカル / LAN 完結**（外部クラウド API への送信はコードレベルでブロック）。
- **標準ライブラリのみ**（追加 `pip` インストール不要）。

---

## 30 問の内訳（`probe_30.jsonl`）

| カテゴリ | 件数 | 採点方法 | 確認する教師適性 |
| :--- | ---: | :--- | :--- |
| `ja_dialogue` | 8 問 | 機械足切り ＋ **フロンティア直接精査** | 単発 4 問 ＋ **ライブ 2〜3 ターン対話 4 問**（的を射た自然な日本語・はぐらかし無し・文脈保持） |
| `rust_coding` | 8 問 | **`rustc --edition=2021 --test`** 自動実行 | コンパイル通過・0 warnings・C/C++ 構文混入ゼロ（全 8 問の模範解答を `rustc -D warnings` 検証済み） |
| `compact_cot` | 7 問 | 数値/選択肢厳密一致 ＋ 文字数効率 | 500M 生徒が真似できる **コンパクトな `<\|think\|>` 推論**（冗長ループ無し） |
| `harness_format` | 7 問 | 厳密プロトコル・JSON 検証 | `<\|call\|>` (`calc` / `mem_put` / `mem_get` / `rust_check`)・`<\|obs\|>` 捏造禁止・厳密 JSON |

---

## 実行手順（ローカル / LAN モデルマネージャ `http://127.0.0.1:11440/v1`）

ローカルまたは LAN 内の OpenAI 互換サーバ（モデルマネージャ等）のエンドポイントを指定して実行します（LAN サーバを使う場合は `127.0.0.1` を `<YOUR_HOST>` に置き換えてください。外部クラウド API への送信はコードレベルでブロックされます）。
`--preload` で推論前に `/api/load` を叩いてロード時間を計測から除外し、最後のランで `--unload-after` を付けて GPU メモリを解放します。

```powershell
# 疎通確認（モデルはロードされない）
$BASE_URL = if ($env:TEACHER_BASE_URL) { $env:TEACHER_BASE_URL } else { "http://127.0.0.1:11440/v1" }
python teacher_eval/run_teacher_probe.py list-models --base-url $BASE_URL

# ① Gemma 4 + TTT（推奨サンプリング gemma4 プリセット）
python teacher_eval/run_teacher_probe.py run `
  --base-url $BASE_URL `
  --model gemma4-26b-a4b-ttt `
  --run-name gemma4_ttt `
  --sampling-preset gemma4 --max-tokens 2048 --preload

# ② Qwen 4 + TTT + PHOTON（Gemma 4 は自動アンロード後に切替）
python teacher_eval/run_teacher_probe.py run `
  --base-url $BASE_URL `
  --model qwen4-35b-a3b-ttt-photon `
  --run-name qwen4_ttt_photon `
  --max-tokens 2048 --preload --unload-after

# ③（任意）Qwen 4 HorizonKV 128K
python teacher_eval/run_teacher_probe.py run `
  --base-url $BASE_URL `
  --model qwen4-35b-a3b-ttt-photon-hkv `
  --run-name qwen4_hkv `
  --max-tokens 2048 --preload --unload-after

# ④ 横並び比較レポート生成
python teacher_eval/run_teacher_probe.py compare `
  --run-a gemma4_ttt `
  --run-b qwen4_ttt_photon
```
比較レポートは `teacher_eval/results/comparison_<run_a>_vs_<run_b>.md` に出力されます。
