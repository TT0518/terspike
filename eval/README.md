# Golden Eval 80 — Operational Guide

> **READ-ONLY GOLDEN BENCHMARK POLICY (STRICT)**
> `eval/eval_80.jsonl` is a **strictly held-out, read-only evaluation set**.
> **NEVER** include `eval/eval_80.jsonl` (or any derivative outputs from `eval/results/`) in Pretrain, CPT, SFT, RFT, GRPO, or KD training corpora. Any contamination invalidates cross-generation comparisons (`115M -> RFT -> 500M -> 3B`).

## Overview

Golden Eval 80 evaluates TerSpike v2 checkpoints (`snn-cli` packed inference) using a **hybrid deterministic + local LLM judge** pipeline implemented in pure Python 3 stdlib (zero external pip packages required):

| Category | Items | Grading Method | Key Diagnostics |
| :--- | ---: | :--- | :--- |
| `rust` | 25 | Real `rustc --edition=2021 --test` compile + hidden test execution (10s timeout each) | C/C++ syntax contamination (`#include`, `std::vector`, `malloc(`, `printf(`, `nullptr`, `int main(`) |
| `math_logic` | 20 | Deterministic final-answer extraction & strict normalized equality (`number` / `fraction` / `choice`) | Exact accuracy |
| `harness_memory` | 20 | Strict tag, `<\|call\|>` command, `must_contain`, `must_not_contain`, and regex verification | `tool_call` / `distant_recall` / `condition_flip` |
| `ja_quality` | 15 | **Stage 1 Mechanical Gate** (min chars, UTF-8 mojibake, repetition loop) -> **Stage 2 Local Mac Studio OpenAI-compatible LLM Judge** (3-item binary rubric) | Loop rate, mechanical fail count, `PENDING` offline fallback |

### Strict No-Cloud-API Security Guardrail

`eval/run_eval_80.py` **never** transmits prompts or model outputs to external cloud APIs.
`--judge-url` is strictly validated before any socket connection and **only allows**:
- `localhost`, `127.0.0.1`, `::1`
- mDNS local hostnames (`*.local`, e.g. `http://mac-studio.local:8080/v1`)
- RFC1918 private LAN IPs (`10.0.0.0/8`, `172.16.0.0/12`, `192.168.0.0/16`)

Any external domain (e.g. `https://api.openai.com/v1`, `https://api.anthropic.com/v1`) or public IP is immediately rejected with exit code `2`, and system HTTP proxies are bypassed for judge calls.

### Verified `snn-cli` Inference Flag Mapping

`eval/run_eval_80.py` maps its options exclusively to verified flags in `crates/snn-cli/src/main.rs`:
- `--backend cpu` -> `--generate --load-packed <model.snnp> --packed` (with `CUDA_VISIBLE_DEVICES=""`)
- `--backend gpu` -> `--generate --load-packed <model.snnp> --packed-gpu`
- `--tokenizer <path>`, `--prompt <text>`, `--max-tokens <N>`, `--temperature <T>`, `--top-k <K>`, `--repetition-penalty <P>` -> `snn-cli --rep-penalty <P>`, `--seed <S>`, `--stop-on-eos=true`.
- Note: `snn-cli` does not currently implement `--min-p`; if passed to `run_eval_80.py`, it is logged in metadata with a warning and not forwarded to `snn-cli`.

---

## Mac Studio Local LLM Judge Setup (OpenAI-Compatible)

Pick any one OpenAI-compatible local server on your Mac Studio (bind to `0.0.0.0` so your LAN host can reach it over RFC1918 IP or `mac-studio.local`):

- **`llama-server` (`llama.cpp`)** — Recommended for speed & `--disable-thinking`:
  ```bash
  llama-server -m /path/to/Qwen3-32B-Q4_K_M.gguf --host 0.0.0.0 --port 8080 -c 8192
  ```
- **`mlx_lm.server` (Apple Silicon MLX)**:
  ```bash
  mlx_lm.server --model mlx-community/Qwen2.5-32B-Instruct-4bit --host 0.0.0.0 --port 8080
  ```
- **LM Studio**: Load a strong Japanese-capable model -> Developer / Local Server tab -> enable **Serve on Local Network** on port `1234` (`--judge-url http://<MAC_IP>:1234/v1`).
- **Ollama**: Start with `OLLAMA_HOST=0.0.0.0:11434 ollama serve` -> use `--judge-url http://<MAC_IP>:11434/v1 --judge-model qwen2.5:32b`.

For reasoning models (e.g. Qwen3), pass `--disable-thinking` (sends `chat_template_kwargs: {"enable_thinking": false}`) or `--reasoning-effort none` to keep grading fast, deterministic, and strictly JSON-formatted.

---

## Tonight's 1-Command Runbooks (After 115M CPT + SFT v3 Completes)

> Replace `<MAC_IP>` with your Mac Studio LAN IP (e.g. `192.168.1.50` or `mac-studio.local`), and verify the exported `.snnp` & `tokenizer.json` paths for your finished 115M CPT+SFT v3 checkpoint.
> Use `--backend cpu` (zero GPU VRAM) while any GPU job is running, or `--backend gpu` after GPU training finishes and VRAM is free.

### Pattern A: Full 80/80 Run WITH Mac Studio Local LLM Judge

```bash
python eval/run_eval_80.py \
  --eval-file eval/eval_80.jsonl \
  --run-name 115m_cpt_sftv3 \
  --out-dir eval/results \
  --snn-cli ~/snn-llm-v2/repo/target/release/snn-cli \
  --model-snnp ~/snn-llm-v2/runs/115m_cpt_sftv3/model.snnp \
  --tokenizer ~/snn-llm-v2/runs/115m_cpt_sftv3/tokenizer.json \
  --backend cpu \
  --temperature 0.0 \
  --repetition-penalty 1.1 \
  --timeout-sec 60 \
  --judge-url http://<MAC_IP>:8080/v1 \
  --judge-model local-model \
  --disable-thinking \
  --verbose
```

### Pattern B: Run WITHOUT Mac Studio First (`--no-llm-judge`), Then `--rejudge-only` Later

Step 1 — Grade all 65 deterministic items (`rust`, `math_logic`, `harness_memory`) + mechanical gate on `ja_quality` immediately (records passing `ja_quality` items as `PENDING`, never crashes):

```bash
python eval/run_eval_80.py \
  --eval-file eval/eval_80.jsonl \
  --run-name 115m_cpt_sftv3 \
  --out-dir eval/results \
  --snn-cli ~/snn-llm-v2/repo/target/release/snn-cli \
  --model-snnp ~/snn-llm-v2/runs/115m_cpt_sftv3/model.snnp \
  --tokenizer ~/snn-llm-v2/runs/115m_cpt_sftv3/tokenizer.json \
  --backend cpu \
  --temperature 0.0 \
  --repetition-penalty 1.1 \
  --no-llm-judge \
  --verbose
```

Step 2 — Later, when Mac Studio is online, grade ONLY the `PENDING` `ja_quality` items from saved `details.jsonl` (zero model re-inference!):

```bash
python eval/run_eval_80.py \
  --eval-file eval/eval_80.jsonl \
  --run-name 115m_cpt_sftv3 \
  --out-dir eval/results \
  --rejudge-only \
  --judge-url http://<MAC_IP>:8080/v1 \
  --judge-model local-model \
  --disable-thinking \
  --verbose
```

*(Note: Even if Mac Studio is temporarily unreachable during Pattern A, the run still completes safely and leaves unjudged `ja_quality` items as `PENDING` so Step 2 above can finish them later.)*

### Resuming an Interrupted Run

`details.jsonl` is checkpointed atomically after every item. If a run is interrupted mid-way, re-run with `--resume-eval` to skip already-inferred IDs:

```bash
python eval/run_eval_80.py \
  --eval-file eval/eval_80.jsonl \
  --run-name 115m_cpt_sftv3 \
  --out-dir eval/results \
  --snn-cli ~/snn-llm-v2/repo/target/release/snn-cli \
  --model-snnp ~/snn-llm-v2/runs/115m_cpt_sftv3/model.snnp \
  --tokenizer ~/snn-llm-v2/runs/115m_cpt_sftv3/tokenizer.json \
  --backend cpu \
  --resume-eval \
  --no-llm-judge
```

### Pattern C: Multi-Run Regression Comparison (`115M -> RFT -> 500M -> 3B`)

Compare any 2 or more runs side-by-side with automatic regression warnings and `PASS -> FAIL` / `FAIL -> PASS` per-item flip tables:

```bash
python eval/compare_runs.py \
  eval/results/115m_cpt_sftv3 \
  eval/results/115m_rft_r1 \
  eval/results/500m_base \
  eval/results/3b_base \
  --out-md eval/results/comparison_latest.md
```

---

## Saved Artifacts (`eval/results/<run_name>/`)

- `details.jsonl`: Per-item raw output, visible output, latency, tok/s, score (`1` / `0` / `null`), `judge_status` (`GRADED` / `PENDING` / `MECH_FAILED` / `SKIPPED`), `judge_checks`, `loop_detected`, `c_contamination`, category diagnostics, and reason.
- `summary.json`: Structured metrics for total score (`/80` + pending), 4 category scores, loop rate (`%`), C-contamination rate (`%`), average latency, average tok/s, and full run metadata.
- `report.md`: Human-readable Markdown scorecard with failing and pending item tables.

## Offline CPU Self-Verification

Verify the full 80-item pipeline (real `rustc`, mock local HTTP judge, `--rejudge-only`, `--resume-eval`, LAN-only guardrail, and `compare_runs.py`) completely offline on CPU:

```bash
python eval/test_eval_80_e2e.py
```

---

# 64-Incident Interleaved Multi-Session & Energy Benchmark

Alongside Golden Eval 80 (which measures single-turn coding, math, harness tags, and Japanese prose quality), this repository provides a deterministic **1 → 8 → 64 interleaved operational incident benchmark** ([`eval/generate_64_incidents.py`](./generate_64_incidents.py) + [`eval/bench_64_sessions.py`](./bench_64_sessions.py)) designed to measure **$O(1)$-state operational reliability, cross-session isolation, and energy efficiency (`J/success`)** under realistic multi-session churn—including session switching, state save/restore, and full recurrent-state `/reset`-then-resume.

See [Roadmap v1.1](../docs/ROADMAP_v1_1.md) for how this benchmark anchors TerSpike's long-context evaluation strategy (Principle 5).

## 1. Deterministic Dataset Generator (`eval/generate_64_incidents.py`)

Generates fixed-seed, machine-verifiable JSONL timelines for `1`, `8`, or `64` interleaved incidents using pure Python 3 stdlib:

```bash
python eval/generate_64_incidents.py --num-sessions 64 --seed 20260401 --out eval/tmp_inc64.jsonl
```

### Interleaved Events & Timeline Checkpoints
- **Operational Events**:
  - `incident_open`: initial incident creation (`owner`, `config_key=value`, `LOG-XXX-01`)
  - `owner_handover` (担当者変更): structured handovers and Japanese natural-language retraction/correction handovers
  - `deploy_defer` / `deploy_resume` (デプロイ延期と再開): structured and natural-language status updates
  - `config_update` (設定値の訂正・上書き): structured `config=k=v` updates plus natural-language correction/retraction phrasing (isolating genuine model understanding over naive regex parsers)
  - `outage_recovery` (障害復旧): transitions to recovery verification
  - `missing_evidence` (根拠欠損・矛盾): explicit `[MISSING_RECORD]` and subtle `[AUDIT_WARN]` ambiguous reports where guessing is forbidden and ground-truth `next_action` MUST be `"hold"`
- **Lifecycle Checkpoints**: `state_save`, `session_switch`, `state_restore`, and `reset_and_resume` (wipes volatile in-model state while retaining external SQLite L1/L2 memory).
- **100% Deterministic Ground Truth**: Every `query` carries exact `current_owner`, `latest_config_value`, `evidence_log_id`, `next_action` (exact tool call with arguments, or `"hold"`), plus strictly disjoint `other_session_entities` (`owners`, `config_values`, `log_ids`, `session_ids`, `service_names`) for zero-false-positive cross-session contamination checks.

## 2. Multi-Session & Energy Benchmark Runner (`eval/bench_64_sessions.py`)

Evaluates session counts `1 -> 8 -> 64` across **4 controlled conditions** on identical ground-truth tasks:

| Condition | ID | Description | Purpose |
| :--- | :--- | :--- | :--- |
| **Condition 0** | `rule_sqlite` | Pure deterministic rule parser + SQLite DB (zero LLM) | Isolates LLM value-add on natural-language retractions & ambiguous holds |
| **Condition 1** | `model_only` | Model alone (`--no-cli-assist`, external memory & tools OFF) | Measures raw model behavior across `/reset` and 64-session churn |
| **Condition 2** | `model_memory` | Model + External Memory (Salience L1 + Verified L2 SQLite) | Measures $O(1)$ state + persistent external memory recovery |
| **Condition 3** | `model_memory_tools` | Model + External Memory + fixed 4-tool set (`--tool-budget` cap) | Measures full agent reliability (`mem_get_latest`, `mem_search`, `verify_evidence`, `check_action_policy`) |

### Fair Transformer Comparison Adapter (`--backend`)

Every backend receives the **exact same** SQLite search corpus, 4-tool JSON schema, and per-query `--tool-budget` cap:

- `--backend mock`: Deterministic CPU-only behavioral simulator for `--self-test` and CI.
- `--backend snn-cli`: Runs TerSpike `snn-cli` (automatically passes `--no-cli-assist` in Condition 1).
- `--backend openai-http`: Calls any local/LAN OpenAI-compatible server (e.g., `Qwen2.5-0.5B-Instruct` via `llama-server`, `vLLM`, `mlx_lm.server`, or `Ollama`) with the same strict No-Cloud-API localhost/`.local`/RFC1918 URL guardrail as Golden Eval 80.
- `--backend cmd`: Generic CLI wrapper receiving standardized JSON on stdin and returning JSON on stdout.

Example — TerSpike (`snn-cli`) vs local `Qwen2.5-0.5B-Instruct` (`openai-http`):

```bash
# TerSpike (GPU fast inference + nvidia-smi power telemetry)
python eval/bench_64_sessions.py \
  --backend snn-cli \
  --snn-cli ./target/release/snn-cli \
  --model-snnp /path/to/model.snnp \
  --tokenizer /path/to/v2_bpe16k.json \
  --snn-exec-mode gpu-fast \
  --lm-head-int8 \
  --session-counts 1,8,64 \
  --tool-budget 4 \
  --gpu-power-mode nvidia-smi \
  --system-power-mode auto \
  --out-json eval/results/terspike_64sess.json \
  --out-md eval/results/terspike_64sess.md

# Fair Small-Transformer Baseline (exact same SQLite corpus & --tool-budget 4)
python eval/bench_64_sessions.py \
  --backend openai-http \
  --openai-url http://127.0.0.1:8080/v1 \
  --openai-model Qwen2.5-0.5B-Instruct \
  --session-counts 1,8,64 \
  --tool-budget 4 \
  --gpu-power-mode nvidia-smi \
  --system-power-mode auto \
  --out-json eval/results/qwen05b_64sess.json \
  --out-md eval/results/qwen05b_64sess.md
```

### Required Output Metrics (JSON + Markdown Summary Table)

1. **Cross-session contamination count** (target `0`): automated scan of predicted fields + raw output against disjoint `other_session_entities`.
2. **Latest-value exact match rate**: exact match on `latest_config_value` (alongside `current_owner`, `evidence_log_id`, `next_action`, and strict all-fields `task_success_rate`).
3. **Hold-on-missing-evidence accuracy**: exact `"hold"` accuracy on missing/ambiguous evidence queries (plus `false_hold_rate`).
4. **Total memory footprint incl. external memory**: `total_ram_mib` (breaking out `process_rss_mib`, `model_state_ram_mib`, and SQLite `external_memory_ram_mib`) + `vram_mib`.
5. **Latency `p50` & `p95` (ms)** across `1 / 8 / 64` sessions.
6. **Energy per successful task (`J/success`)**: total Joules across **all attempts including failures and retries** divided by `success_count`, explicitly reporting **`N/A`** whenever `success_count == 0` or telemetry is unavailable; separates **GPU-only power** (`nvidia-smi`) and **System/Device power** (Linux RAPL / external `--system-power-cmd` / `N/A`).

### CPU-Only Self-Test (Zero GPU Required)

Runs 1 / 8 / 64 dataset generation, all 4 conditions (`rule_sqlite`, `model_only`, `model_memory`, `model_memory_tools`), an intentional 0-success edge case verifying `J/success == "N/A"`, an intentional cross-session leak test verifying contamination detection, the local-only URL guardrail, and JSON + Markdown report rendering in a temporary directory:

```bash
python eval/bench_64_sessions.py --self-test
```
