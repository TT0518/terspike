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
