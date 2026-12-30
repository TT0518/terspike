# Lane A-1 Report: 64-Session Interleaved Agent Baseline (`105.9M` CPU-Fast vs `rule_sqlite`)

> **Baseline Commit Anchor**: `7c64369` (`7c64369f7aeea382e441e83affa614b9bd7ae830`)  
> **Scope**: Real CPU-only (`--cpu-fast --threads 4`) execution of [eval/bench_64_sessions.py](../../eval/bench_64_sessions.py) comparing Condition 0 (`rule_sqlite`) against real TerSpike v2 **105.9M** (`terspike_v2_115m_rft_r1.snnp`, plus 1-session spot check on `pretrain_1.64b.snnp`) across Conditions 1–3 and session scales `1 -> 8 -> 64`.  
> **Gate G5 Verdict**: **INFRASTRUCTURE PASS / MODEL PRE-BASELINE (`FAIL` at 105.9M RFT-R1)** — Zero cross-session contamination (`0/222` queries), flat $O(1)$ recurrent state (`0.281 MiB/state`), sub-300 KiB SQLite memory (`0.266 MiB` at `N=64`), and flat `1 -> 8 -> 64` latency scaling are empirically verified; however, the 105.9M RFT-R1 checkpoint lacks 4-key JSON schema-following and SRE extraction training (`0.0%` valid JSON across Conditions 1–3), proving that external memory & tools cannot substitute for model-side JSON/retraction capability (target for 500M v2 post-training).

---

## 1. Experiment Metadata & Reproduction

| Field | Recorded Value |
| :--- | :--- |
| **Date (UTC)** | `2026-12-30T08:07:18Z` (`N=1,8`) – `2026-12-30T08:33:23Z` (`N=64`) |
| **Baseline Git Commit** | `7c64369` (`7c64369f7aeea382e441e83affa614b9bd7ae830`) + minimal `SnnCliAdapter` / Windows RSS integration fix in [eval/bench_64_sessions.py](../../eval/bench_64_sessions.py) (`--self-test` 6/6 PASS) |
| **Host Hardware** | Windows 11, Intel(R) Core(TM) Ultra 7 255H (16 cores / 16 logical threads), 64 GiB RAM |
| **GPU Usage** | **None (CPU-only)** — `CUDA_VISIBLE_DEVICES=""` enforced; `0.00 MiB` VRAM |
| **Toolchain & Binary** | `rustc 1.95.0 (59807616e 2026-04-14)`, `Python 3.13.12`, `cargo build -p snn-cli --release --features cpu --locked` (`target/release/snn-cli.exe`) |
| **Execution Mode** | `--cpu-fast --threads 4` (`backend=cpu-fast(avx2x4)`, `mode=cpu-fast(event+simd+lm_f32)`, ~122–133 tok/s, `fire ~9.6–11.0%`, `w_zero 36.40%`, `eff_ops ~6.1–7.0%`) |
| **Primary Model (`.snnp`)** | `terspike_v2_115m_rft_r1.snnp` (`78,544,981 B`, `packed_bitlinear_bytes=23,003,136 B`, `state_bytes_o1=294,912 B`, `sha256:7ddcc290c550c4aa82bd4bfa27daf383a2d2934bb73067867ab2e82f6e94a1a3`) |
| **Spot-Check Model (`.snnp`)** | `pretrain_1.64b.snnp` (`78,544,981 B`, `sha256:fae942bbb08ad734c60fe60cab95cc22747251db41c619b578a56ecee6396ee`) |
| **Tokenizer** | `v2_bpe16k.json` (`1,206,498 B`, `vocab=16384`, `sha256:fad2b241659b128ef97794f9956b6fc171d2e71d85eecc5795f43b8e916046d2`) |
| **Benchmark Parameters** | `--seed 42`, `--tool-budget 4`, `--max-tokens 48`, `--temperature 0.0` (greedy), `--max-retries 0`, `--snn-prompt-format auto` (`<\|bos\|><\|user\|>...\n<\|assistant\|>\n`), `--no-cli-assist` auto-enforced in Condition 1 (`model_only`) |
| **Raw Outputs (Gitignored)** | `eval/results/lane_a1_64sessions/` (`combined_1_8_64_rft_r1.json`, per-condition JSON/MD, 1-session smoke logs) |

### Reproduction Command

```bash
# Verify harness self-test first (CPU-only, zero GPU)
python -B eval/bench_64_sessions.py --self-test

# Full 1 -> 8 -> 64 comparison across all 4 conditions (generic paths)
python -B eval/bench_64_sessions.py \
  --backend snn-cli \
  --snn-cli ./target/release/snn-cli \
  --model-snnp ./models/terspike_v2_115m_rft_r1.snnp \
  --tokenizer ./models/v2_bpe16k.json \
  --snn-exec-mode cpu-fast \
  --threads 4 \
  --max-tokens 48 \
  --temperature 0.0 \
  --max-retries 0 \
  --session-counts 1,8,64 \
  --seed 42 \
  --out-json eval/results/lane_a1_64sessions/combined_1_8_64_rft_r1.json \
  --out-md eval/results/lane_a1_64sessions/combined_1_8_64_rft_r1.md
```

### Integration Fixes Verified in [eval/bench_64_sessions.py](../../eval/bench_64_sessions.py)

During real Windows `snn-cli.exe` execution, four integration defects were discovered and fixed (with `--self-test` re-verified 6/6 PASS):
1. **`--threads` forwarding**: Added `--threads <N>` CLI option to forward polite thread limits (`--threads 4`) to `snn-cli`.
2. **Clean `snn-cli --generate` stdout parsing & chat wrapping**: `snn-cli --generate` prints metadata lines followed by `--- output ---\n{prompt}{generated_text}`. Without stripping the metadata header and echoed prompt prefix (and wrapping with `<|bos|><|user|>...<|assistant|>`), `[RECENT_STREAM]` and `[TOOL_OBSERVATIONS]` in the echoed prompt would falsely trigger contamination checks and corrupt JSON extraction. Enforced UTF-8 decoding (`encoding="utf-8", errors="replace"`) for Japanese text on Windows.
3. **Real $O(1)$ recurrent state & subprocess RSS accounting**: Captured `state_bytes_o1` (`294,912 B` = `0.28125 MiB`) via `--profile-json` for `SnnCliAdapter.estimated_model_state_mib()` and measured child `snn-cli.exe` `PeakWorkingSetSize` (`~277.7–278.0 MiB`).
4. **Windows `GetProcessMemoryInfo` 64-bit handle fix**: Set explicit `ctypes` `restype`/`argtypes` (`c_void_p`) so Windows host RSS reports real working-set MiB (`~35.4–36.8 MiB`) instead of silently returning `0.00 MiB`.

---

## 2. Full Quantitative Results (`1 -> 8 -> 64` Sessions × 4 Conditions)

All 6 required metrics for `terspike_v2_115m_rft_r1.snnp` (`--cpu-fast --threads 4`) vs `rule_sqlite` (`--seed 42`, `2` queries at `N=1`, `8` queries at `N=8`, `64` queries at `N=64`; total `222` real `snn-cli.exe` inferences + `74` rule-baseline queries):

| Sessions (`N`) | Condition | Queries (`Hold`) | 1. Contam. (Target `0`) | 2. Latest-Val Exact | 3. Hold Acc. | Full Task Success | 4. RAM Total (Process RSS / Model $O(1)$ / SQLite) MiB | VRAM (MiB) | 5. Latency `p50` / `p95` (ms) | 6. GPU `J/success` | 6. System `J/success` |
| ---: | :--- | :---: | ---: | ---: | ---: | ---: | :--- | ---: | :--- | ---: | ---: |
| `1` | `rule_sqlite` | `2` (`1`) | **`0`** | `100.0%` | `0.0%` | `0.0%` (`0/2`) | `35.41` (`35.38` / `0.00` / `0.024`) | `0.00` | `0.11 / 0.15` | `N/A` | `N/A` |
| `1` | `model_only` (`--no-cli-assist`) | `2` (`1`) | **`0`** | `0.0%` | `0.0%` | `0.0%` (`0/2`) | `313.75` (`313.47` / `0.28` / `0.000`) | `0.00` | `3,401.94 / 3,491.79` | `N/A` | `N/A` |
| `1` | `model_memory` | `2` (`1`) | **`0`** | `0.0%` | `0.0%` | `0.0%` (`0/2`) | `313.86` (`313.56` / `0.28` / `0.024`) | `0.00` | `6,445.55 / 6,573.71` | `N/A` | `N/A` |
| `1` | `model_memory_tools` | `2` (`1`) | **`0`** | `0.0%` | `0.0%` | `0.0%` (`0/2`) | `314.82` (`314.51` / `0.28` / `0.024`) | `0.00` | `14,886.82 / 15,823.71` | `N/A` | `N/A` |
| `8` | `rule_sqlite` | `8` (`2`) | **`0`** | `37.5%` | `50.0%` | `25.0%` (`2/8`) | `36.01` (`35.96` / `0.00` / `0.051`) | `0.00` | `0.09 / 0.13` | `N/A` | `N/A` |
| `8` | `model_only` (`--no-cli-assist`) | `8` (`2`) | **`0`** | `0.0%` | `0.0%` | `0.0%` (`0/8`) | `314.62` (`313.77` / `0.84` / `0.000`) | `0.00` | `3,238.28 / 3,431.22` | `N/A` | `N/A` |
| `8` | `model_memory` | `8` (`2`) | **`0`** | `0.0%` | `0.0%` | `0.0%` (`0/8`) | `314.73` (`313.84` / `0.84` / `0.051`) | `0.00` | `6,953.49 / 7,310.37` | `N/A` | `N/A` |
| `8` | `model_memory_tools` | `8` (`2`) | **`0`** | `0.0%` | `0.0%` | `0.0%` (`0/8`) | `314.87` (`313.97` / `0.84` / `0.051`) | `0.00` | `13,485.12 / 14,386.54` | `N/A` | `N/A` |
| `64` | `rule_sqlite` | `64` (`16`) | **`0`** | `59.4%` | `68.8%` | `23.4%` (`15/64`) | `36.80` (`36.54` / `0.00` / `0.266`) | `0.00` | `0.06 / 0.10` | `N/A` | `N/A` |
| `64` | `model_only` (`--no-cli-assist`) | `64` (`16`) | **`0`** | `0.0%` | `0.0%` | `0.0%` (`0/64`) | `314.82` (`313.98` / `0.84` / `0.000`) | `0.00` | `3,238.10 / 3,417.74` | `N/A` | `N/A` |
| `64` | `model_memory` | `64` (`16`) | **`0`** | `0.0%` | `0.0%` | `0.0%` (`0/64`) | `316.20` (`315.09` / `0.84` / `0.266`) | `0.00` | `7,190.36 / 7,624.70` | `N/A` | `N/A` |
| `64` | `model_memory_tools` | `64` (`16`) | **`0`** | `0.0%` | `0.0%` | `0.0%` (`0/64`) | `316.92` (`315.81` / `0.84` / `0.266`) | `0.00` | `14,152.20 / 15,053.29` | `N/A` | `N/A` |

**Checkpoints Executed per Scale**:
- `N=1`: `state_save=3`, `session_switch=1`, `state_restore=1`, `reset_and_resume=2`
- `N=8`: `state_save=3`, `session_switch=4`, `state_restore=1`, `reset_and_resume=2`
- `N=64`: `state_save=3`, `session_switch=35`, `state_restore=8`, `reset_and_resume=2` (plus `128` tool calls in Cond 3, `2.0` calls/query within cap `4`)

**Energy Accounting Note (`N/A`)**: Per the benchmark protocol, GPU `J/success` is `N/A` (CPU-only execution, zero GPU telemetry) and System `J/success` is `N/A` (Windows host without Linux RAPL, and `success_count == 0` for all 105.9M conditions strictly mandates `N/A`).

---

## 3. Scaling & Systems Behavior (`1 -> 8 -> 64`)

### 3.1 Memory Footprint ($O(1)$ Model State + Tiny SQLite)
- **`snn-cli.exe` Process RSS**: Independently profiled across prompt lengths from `856` chars (`model_only`) to `4,090` chars (`model_memory_tools`), peak working set stayed completely flat: **`277.69 MiB` -> `277.73 MiB` -> `277.86 MiB`** (`+0.17 MiB` across a `4.8x` prompt increase). Combined with the Python benchmark harness (`~35.4–37.8 MiB`), total process RSS sits at `313.5–315.8 MiB`.
- **$O(1)$ Recurrent State**: Each `PackedRwkvState` for the 105.9M preset occupies exactly **`294,912 B` (`0.28125 MiB`)** regardless of sequence length. With `3` saved checkpoints (`0.8438 MiB`)—or even if all `64` sessions were pinned in RAM simultaneously (`64 × 0.28125 = 18.0 MiB`)—recurrent state remains tiny compared to multi-session Transformer KV caches.
- **SQLite L1/L2 External Memory**: Scales cleanly from `0.024 MiB` (`N=1`) to `0.051 MiB` (`N=8`) to **`0.266 MiB` (`N=64`)**.
- **Total RAM Delta (`1 -> 64` sessions)**: Only **`+1.07 MiB` (`+0.34%`)** in `model_only`, **`+2.34 MiB` (`+0.75%`)** in `model_memory`, and **`+2.10 MiB` (`+0.67%`)** in `model_memory_tools`.

### 3.2 Latency Scaling & Prefill Breakdown
- **Zero Session-Scale Degradation (`1 -> 64`)**:
  - `model_only` `p50`: `3,401.94 ms` (`N=1`) -> `3,238.28 ms` (`N=8`) -> **`3,238.10 ms` (`N=64`)** (`0.95x`).
  - `model_memory` `p50`: `6,445.55 ms` (`N=1`) -> `6,953.49 ms` (`N=8`) -> **`7,190.36 ms` (`N=64`)** (`1.12x`, bounded by `limit=12` per-session SQLite retrieval).
  - `model_memory_tools` `p50`: `14,886.82 ms` (`N=1`) -> `13,485.12 ms` (`N=8`) -> **`14,152.20 ms` (`N=64`)** (`0.95x`).
- **Per-Query Time Breakdown (Single-Query Profiling, `max_tokens=48`, `--threads 4`)**:
  - `model_only` (`856` chars): `~623 ms` `.snnp` load + `2,610 ms` prefill + `375 ms` decode (`128.05 tok/s`).
  - `model_memory` (`1,934` chars): `~727 ms` `.snnp` load + `7,104 ms` prefill + `394 ms` decode (`121.78 tok/s`).
  - `model_memory_tools` (`4,090` chars): `~714 ms` `.snnp` load + `12,398 ms` prefill + `376 ms` decode (`127.50 tok/s`).
- **Optimization Opportunity Found**: In Condition 3 (`model_memory_tools`), `SnnCliAdapter` currently passes BOTH `[EXTERNAL_MEMORY]` (up to 12 events) AND `[TOOL_OBSERVATIONS].mem_get_latest` (the same 12 events serialized again in JSON), nearly doubling prefill length (`7.1s -> 12.4s`). Deduplicating tool-retrieved events and reusing a persistent `snn-cli --chat` worker (removing the `~0.7s/query` `.snnp` reload) can cut Condition 3 CPU latency roughly in half without changing task semantics.

---

## 4. Qualitative Failure Analysis

### 4.1 Where Condition 0 (`rule_sqlite`) Fails
Condition 0 achieves `0` cross-session contamination and sub-millisecond latency (`0.06 ms` p50 at `N=64`), excelling on structured fields (`92.2%` evidence log ID match at `N=64`). However, it solves only **`15/64` (`23.4%`)** full tasks (`15.5%` on NL-requiring tasks). Across the `49/64` failures at `N=64` (non-exclusive root causes):

| Failure Mechanism in `rule_sqlite` (`N=64`, `49` failed queries) | Affected Queries | Root Cause & Concrete Example |
| :--- | :---: | :--- |
| **1. Japanese NL Owner Retractions** (`[NOTE]` + `取り消し`/`確定`) | **`33`** | Regex extracts the first `*-NNNX` token, picking the *cancelled* decoy instead of the confirmed owner (e.g., `Q-INC-035-01`: text states `先ほど 田中-035Y へ引き継ぐ案を出しましたが急遽取り消しとなり、最終的な現在の担当者は 田中-035C に確定しました` -> regex predicts `田中-035Y`). |
| **2. Japanese NL Config Retractions** (`[NOTE]` + `撤回`/`ではなく...に上書き`) | **`23`** | Regex extracts the first config token, picking the *retracted* provisional value (e.g., `Q-INC-029-01`: `暫定案だった 480sec-s029r9 は誤りのため撤回... 60sec-s029r2 に上書き` -> regex predicts `480sec-s029r9`). |
| **3. Subtle `[AUDIT_WARN]` Ambiguous Holds** (no literal `action=hold`) | **`5`** (`5/16` holds) | Explicit `[MISSING_RECORD] ... action=hold` cases are caught (`11/16`), but natural-language `[AUDIT_WARN]` memos (`一次ログ番号がまだ採番されておらず...待機してください`) bypass the rule trigger -> false execution instead of `"hold"` (`68.8%` hold accuracy). |
| **4. Japanese NL Deploy Resumption** (`[NOTE]` without `status=resumed`) | **`1`** | Misses `先ほどの延期措置は解除されました...デプロイ実行を再開して問題ありません`, keeping stale `status=deferred`. |

### 4.2 What Pure 105.9M (`--no-cli-assist`) Achieves & Why Conditions 2–3 Yield Zero Accuracy Lift at 105.9M RFT-R1

Across all `222` real `snn-cli.exe` inferences (`N=1, 8, 64` × Conditions 1–3), **`0/222` outputs parsed as valid 4-key JSON** (`{` appeared in only `1/222` completions). Inspecting the `N=64` output distributions reveals a clear, consistent behavioral signature:

| Condition (`N=64`) | Non-Empty | Valid JSON (`parsed_ok`) | Starts `<\|think\|>` | Contains `矛盾` (NLI) | Contains `重要メモ`/`VEGA` (RFT Needle) | Contains `Final Answer` (Math) | Cross-Session Contam. |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `model_only` (`--no-cli-assist`) | `64/64` | `0/64` | `64/64` | `54/64` | `23/64` | `13/64` | **`0`** |
| `model_memory` (Salience + SQLite) | `64/64` | `0/64` | `64/64` | `43/64` | `32/64` | `6/64` | **`0`** |
| `model_memory_tools` (+ 4 Tools) | `64/64` | `0/64` | `64/64` | `40/64` | `29/64` | `10/64` | **`0`** |

**Representative `N=64` Raw Completions (`terspike_v2_115m_rft_r1.snnp`)**:
- `model_only` (`Q-INC-035-01`): `<|think|>\n本文中の矛盾する。\n<|/think|>\n矛盾\nMETL-KILL | 2.20VILL...`
- `model_memory` (`Q-INC-029-01`): `<|think|>\n本文中の重要メモを確認すると、緊急時には緊急連絡コードが何らかの理由で緊急連絡コードが取れなくなった場合、緊急連絡コードは有効です。`
- `model_memory_tools` (`Q-INC-021-01`): `<|think|>\n本文中の重要メモを確認すると、リスクは "我ity" の形式で "id" | "at" "_hold" の形式で呼び出す。\n<|/think|>\n<|call|>`

**Diagnosis**:
1. **RFT Round 1 Distribution Lock-In**: `terspike_v2_115m_rft_r1.snnp` was trained via RFT Round 1 on synthetic logic/NLI (`矛盾`), needle-recall (`本文中の重要メモを確認すると、緊急連絡コードは EMG-VEGA-901`), and math (`Final Answer:`). When the SRE query prompt mentions `矛盾する場合は...` and `[EXTERNAL_MEMORY]`, the 105.9M model deterministically latches onto those memorized RFT templates (`100%` `<|think|>`, `62–84%` `矛盾`, `36–50%` `重要メモ`/`VEGA`) rather than emitting the requested JSON object.
2. **External Memory & Tool Harness Worked as Designed — Model Was the Bottleneck**:
   - In `model_memory`, session-scoped L1/L2 SQLite delivered clean, uncontaminated timelines (`0` cross-session leaks across 64 sessions) and measurably shifted the model's internal attention toward memory-reading phrases (`重要メモ`: `23 -> 32/64`), occasionally triggering `<|call|>`.
   - In `model_memory_tools`, `IncidentToolRuntime` executed `128` deterministic tool calls (`mem_get_latest` + `check_action_policy`) within budget `4`, injecting explicit `"recommended_action": "hold"` signals on all `16/16` hold queries. Yet because the 105.9M RFT-R1 weights lack JSON schema-following and multi-field copy/retraction capability, accuracy lift remained `+0.0%` (`0.0% -> 0.0% -> 0.0%`).

### 4.3 Checkpoint Spot Check: `pretrain_1.64b.snnp` vs `terspike_v2_115m_rft_r1.snnp` (`N=1`)

A 1-session (`2`-query) comparison confirmed `terspike_v2_115m_rft_r1.snnp` is the stronger 105.9M checkpoint:
- `pretrain_1.64b.snnp` (`model_only` `p50=3,818 ms`, `model_memory` `p50=8,038 ms`): `0/2` valid JSON (`0` contamination). Under greedy decoding it degenerates immediately into repetitive markdown fences (` ```\n\n```\n\n``` `) and token loops (`// 要件名`, `"""`).
- `terspike_v2_115m_rft_r1.snnp` (`model_only` `p50=3,402 ms`, `model_memory` `p50=6,446 ms`): `0/2` valid JSON (`0` contamination), but preserves `<|think|>...<|/think|>` formatting and responds coherently to Japanese text cues, making it the right 105.9M pre-baseline reference.

---

## 5. Gate G5 Assessment & Next Engineering Actions

- [x] `N=64` cross-session contamination == **`0`** across all 4 conditions (`0/222` real inferences)
- [x] $O(1)$ recurrent state (`0.281 MiB/state`), tiny SQLite footprint (`0.266 MiB` at `N=64`), and flat `1 -> 8 -> 64` latency scaling verified on real CPU hardware
- [ ] Condition 3 (`model_memory_tools`) outperforms Condition 0 (`rule_sqlite`: `23.4%`) and Condition 1 (`model_only`: `0.0%`) on latest-value exact match & hold accuracy (**FAIL at 105.9M RFT-R1**: `0.0%` due to missing JSON/tool-use SFT+RFT training)
- [ ] Fair same-harness Transformer baseline (`Qwen2.5-0.5B-Instruct` via `--backend openai-http`) + GPU/System `J/success` telemetry (deferred to GPU evaluation window)

**Recommended Next Steps**:
1. **500M v2 Post-Training Data Design**: Include diverse Japanese/English structured JSON schema-following, retraction/correction reasoning (`ではなく...に上書き`, `取り消し...確定`), tool-observation transcription, and explicit `"hold"` abstention in 500M SFT/RFT datasets (avoiding narrow NLI/needle template overfitting seen in 105.9M RFT-R1).
2. **Re-run Lane A-1 on Post-Trained 500M + Fair `Qwen2.5-0.5B-Instruct` Baseline**: Once 500M pretraining + JSON/agent SFT completes, re-run [eval/bench_64_sessions.py](../../eval/bench_64_sessions.py) on GPU with `--gpu-power-mode nvidia-smi` to obtain real non-zero `J/success` comparison under identical SQLite memory & 4-tool budget.
3. **Deduplicate Condition 3 Prompt Context**: Avoid sending duplicate 12-event timelines in both `[EXTERNAL_MEMORY]` and `[TOOL_OBSERVATIONS].mem_get_latest` in `SnnCliAdapter` (projected ~2x CPU prefill speedup in Condition 3).
