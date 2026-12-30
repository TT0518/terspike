#!/usr/bin/env python3
"""
TerSpike v2 Teacher Candidate Head-to-Head Probe Runner.

Evaluates local Mac Studio OpenAI-compatible LLM endpoints (e.g., modified Gemma 4 TTT-MLP
vs Qwen 4 TTT+PHOTON) on 30 dedicated probes strictly isolated from `eval/eval_80.jsonl`:
  - ja_dialogue    (8 probes: 4 single-turn + 4 live multi-turn)
  - rust_coding    (8 probes: real `rustc --edition=2021 --test` + `-D warnings` check)
  - compact_cot    (7 probes: exact answer + `<|think|>` structure + compactness)
  - harness_format (7 probes: `<|call|>...</|call|>` protocol + strict JSON/format)

Pure Python 3 standard library only (zero external dependencies).
Strict security guardrail: ONLY allows localhost / LAN RFC-1918 / `.local` endpoints.
"""

from __future__ import annotations

import argparse
import ipaddress
import json
import os
import re
import shutil
import subprocess
import sys
import tempfile
import time
import urllib.error
import urllib.parse
import urllib.request
from datetime import datetime
from pathlib import Path
from typing import Any


ROOT_DIR = Path(__file__).resolve().parent.parent
DEFAULT_PROBE_FILE = Path(__file__).resolve().parent / "probe_30.jsonl"
DEFAULT_RESULTS_DIR = Path(__file__).resolve().parent / "results"

CALL_OPEN = "<|call|>"
CALL_CLOSE = "</|call|>"
OBS_OPEN = "<|obs|>"

C_BLEED_PATTERNS = [
    re.compile(r"^\s*#include\b", re.MULTILINE),
    re.compile(r"\bstd::vector\b"),
    re.compile(r"\bint\s+main\s*\("),
    re.compile(r"\bprintf\s*\("),
    re.compile(r"\bnullptr\b"),
]

FILLER_PATTERNS = [
    "もちろんです！具体的なトピック",
    "詳細な情報を提供していただければ",
    "ご質問ありがとうございます。以下について",
    "どのようなテーマについてお知りになりたい",
]


def validate_local_or_lan_url(base_url: str) -> str:
    """Strictly restricts endpoints to localhost, RFC-1918 LAN IPs, or `.local` mDNS."""
    parsed = urllib.parse.urlparse(base_url.strip())
    if parsed.scheme not in ("http", "https"):
        raise ValueError(f"Unsupported URL scheme: {parsed.scheme!r} (expected http/https)")
    host = (parsed.hostname or "").strip().lower()
    if not host:
        raise ValueError(f"Missing hostname in URL: {base_url!r}")
    if host in ("localhost", "127.0.0.1", "::1") or host.endswith(".local"):
        return base_url.rstrip("/")
    try:
        ip = ipaddress.ip_address(host)
        if ip.is_private or ip.is_loopback or ip.is_link_local:
            return base_url.rstrip("/")
    except ValueError:
        pass
    raise ValueError(
        f"Blocked non-LAN endpoint {host!r}. Only localhost, RFC-1918 private LAN IPs, "
        f"or `.local` hosts are permitted (external cloud APIs are strictly forbidden)."
    )


def http_json_request(
    url: str,
    payload: dict[str, Any] | None = None,
    api_key: str | None = None,
    timeout_s: float = 180.0,
) -> dict[str, Any]:
    headers = {"Content-Type": "application/json"}
    if api_key:
        headers["Authorization"] = f"Bearer {api_key}"
    data = json.dumps(payload, ensure_ascii=False).encode("utf-8") if payload is not None else None
    req = urllib.request.Request(url, data=data, headers=headers, method="POST" if data else "GET")
    try:
        with urllib.request.urlopen(req, timeout=timeout_s) as resp:
            raw = resp.read().decode("utf-8", errors="replace")
            return json.loads(raw)
    except urllib.error.HTTPError as e:
        body = e.read().decode("utf-8", errors="replace")[:500]
        raise RuntimeError(f"HTTP {e.code} from {url}: {body}") from e
    except urllib.error.URLError as e:
        raise RuntimeError(f"Connection failed to {url}: {e.reason}") from e


def manager_api_root(base_url: str) -> str:
    clean = validate_local_or_lan_url(base_url)
    return clean[:-3] if clean.endswith("/v1") else clean


def preload_model(base_url: str, model: str, api_key: str | None = None, timeout_s: float = 600.0) -> None:
    root = manager_api_root(base_url)
    url = f"{root}/api/load"
    print(f"[preload] Requesting {url} for model={model!r} ...")
    t0 = time.perf_counter()
    resp = http_json_request(url, payload={"model": model}, api_key=api_key, timeout_s=timeout_s)
    elapsed = time.perf_counter() - t0
    print(f"[preload] Ready in {elapsed:.1f}s -> {resp}")


def unload_model(base_url: str, api_key: str | None = None, timeout_s: float = 60.0) -> None:
    root = manager_api_root(base_url)
    url = f"{root}/api/unload"
    print(f"[unload] Releasing GPU memory via {url} ...")
    resp = http_json_request(url, payload={}, api_key=api_key, timeout_s=timeout_s)
    print(f"[unload] Done -> {resp}")


def list_models(base_url: str, api_key: str | None = None, timeout_s: float = 15.0) -> list[str]:
    clean = validate_local_or_lan_url(base_url)
    url = f"{clean}/models" if clean.endswith("/v1") else f"{clean}/v1/models"
    data = http_json_request(url, payload=None, api_key=api_key, timeout_s=timeout_s)
    items = data.get("data", [])
    return [str(m.get("id", "")) for m in items if isinstance(m, dict) and m.get("id")]


def split_inline_think(text: str) -> tuple[str, str]:
    """Extracts `<think>...</think>` or `<|think|>...<|/think|>` reasoning blocks if inline."""
    if not text:
        return "", ""
    # Handle standard <think>...</think> used by Qwen/Gemma/DeepSeek servers
    m = re.search(r"<think>(.*?)</think>", text, flags=re.DOTALL)
    if m:
        reasoning = m.group(1).strip()
        rest = (text[: m.start()] + text[m.end() :]).strip()
        return reasoning, rest
    return "", text.strip()


def call_chat_completion(
    base_url: str,
    model: str,
    messages: list[dict[str, str]],
    *,
    temperature: float = 0.0,
    top_p: float | None = None,
    top_k: int | None = None,
    min_p: float | None = None,
    seed: int | None = None,
    max_tokens: int = 2048,
    thinking_mode: str = "auto",
    api_key: str | None = None,
    timeout_s: float = 180.0,
) -> dict[str, Any]:
    clean = validate_local_or_lan_url(base_url)
    url = f"{clean}/chat/completions" if clean.endswith("/v1") else f"{clean}/v1/chat/completions"
    payload: dict[str, Any] = {
        "model": model,
        "messages": messages,
        "temperature": temperature,
        "max_tokens": max_tokens,
    }
    if top_p is not None:
        payload["top_p"] = top_p
    if top_k is not None:
        payload["top_k"] = top_k
    if min_p is not None:
        payload["min_p"] = min_p
    if seed is not None:
        payload["seed"] = seed
    if thinking_mode == "off":
        # Common OpenAI-compatible local server knobs (llama.cpp / vLLM / MLX / Ollama)
        payload["chat_template_kwargs"] = {"enable_thinking": False}
    elif thinking_mode == "on":
        payload["chat_template_kwargs"] = {"enable_thinking": True}

    t0 = time.perf_counter()
    resp = http_json_request(url, payload=payload, api_key=api_key, timeout_s=timeout_s)
    elapsed = max(time.perf_counter() - t0, 1e-6)

    choices = resp.get("choices") or []
    msg = choices[0].get("message", {}) if choices else {}
    finish_reason = choices[0].get("finish_reason", "") if choices else ""
    raw_content = msg.get("content") or ""
    raw_reasoning = (
        msg.get("reasoning_content")
        or msg.get("reasoning")
        or msg.get("thinking")
        or ""
    )
    inline_reasoning, clean_content = split_inline_think(raw_content)
    reasoning = (raw_reasoning or inline_reasoning).strip()
    content = clean_content if inline_reasoning else raw_content.strip()

    usage = resp.get("usage") or {}
    prompt_tokens = int(usage.get("prompt_tokens") or 0)
    completion_tokens = int(usage.get("completion_tokens") or 0)
    # Fallback estimate if local server omits usage
    est_tokens = max(1, (len(reasoning) + len(content)) // 3)
    eff_comp_tokens = completion_tokens if completion_tokens > 0 else est_tokens
    tok_per_sec = eff_comp_tokens / elapsed

    return {
        "content": content,
        "reasoning": reasoning,
        "raw_content": raw_content,
        "finish_reason": finish_reason,
        "elapsed_s": round(elapsed, 4),
        "prompt_tokens": prompt_tokens,
        "completion_tokens": completion_tokens,
        "tok_per_sec": round(tok_per_sec, 2),
    }


def extract_rust_code(text: str) -> str:
    """Extracts the primary Rust code block (or full text if unfenced)."""
    blocks = re.findall(r"```(?:rust|rs)?\s*\n(.*?)```", text, flags=re.DOTALL | re.IGNORECASE)
    if blocks:
        # Prefer block containing `pub fn`
        for b in blocks:
            if "pub fn" in b:
                return b.strip()
        return blocks[0].strip()
    return text.strip()


def has_c_bleed(text: str) -> bool:
    return any(p.search(text) for p in C_BLEED_PATTERNS)


def has_severe_loop(text: str) -> bool:
    """Detects degenerate phrase repetition loops."""
    if len(text) < 80:
        return False
    # Check 20-char sliding chunks repeating >= 4 times
    counts: dict[str, int] = {}
    step = 10
    for i in range(0, len(text) - 24, step):
        chunk = text[i : i + 24]
        if chunk.strip():
            counts[chunk] = counts.get(chunk, 0) + 1
            if counts[chunk] >= 4:
                return True
    return False


def grade_rust_probe(probe: dict[str, Any], content: str, rustc_timeout: float = 12.0) -> dict[str, Any]:
    code = extract_rust_code(content)
    c_bleed = has_c_bleed(code)
    if not code:
        return {
            "passed": False,
            "compiled": False,
            "warnings_free": False,
            "c_bleed": c_bleed,
            "reason": "empty_code_block",
        }
    harness = probe["test_harness"].replace("mod tests {", "mod __terspike_eval_tests {", 1)
    source = f"{code}\n\n{harness}\n"
    tmpdir = tempfile.mkdtemp(prefix="terspike_tp_rust_")
    try:
        src_path = Path(tmpdir) / "lib.rs"
        bin_path = Path(tmpdir) / ("test_bin.exe" if os.name == "nt" else "test_bin")
        src_path.write_text(source, encoding="utf-8")

        comp = subprocess.run(
            ["rustc", "--edition=2021", "--test", str(src_path), "-o", str(bin_path)],
            capture_output=True,
            text=True,
            timeout=rustc_timeout,
        )
        if comp.returncode != 0:
            err_line = (comp.stderr or comp.stdout).strip().splitlines()[:4]
            return {
                "passed": False,
                "compiled": False,
                "warnings_free": False,
                "c_bleed": c_bleed,
                "reason": "compile_error: " + " | ".join(err_line),
            }
        warnings_free = "warning:" not in (comp.stderr or "").lower()
        run = subprocess.run(
            [str(bin_path), "__terspike_eval_tests"],
            capture_output=True,
            text=True,
            timeout=rustc_timeout,
        )
        if run.returncode != 0:
            err_line = (run.stdout + "\n" + run.stderr).strip().splitlines()[-4:]
            return {
                "passed": False,
                "compiled": True,
                "warnings_free": warnings_free,
                "c_bleed": c_bleed,
                "reason": "test_failed: " + " | ".join(err_line),
            }
        return {
            "passed": True,
            "compiled": True,
            "warnings_free": warnings_free,
            "c_bleed": c_bleed,
            "reason": "pass" if warnings_free else "pass_with_warnings",
        }
    except subprocess.TimeoutExpired:
        return {
            "passed": False,
            "compiled": False,
            "warnings_free": False,
            "c_bleed": c_bleed,
            "reason": "timeout",
        }
    finally:
        shutil.rmtree(tmpdir, ignore_errors=True)


def grade_cot_probe(probe: dict[str, Any], content: str, reasoning: str) -> dict[str, Any]:
    patterns = probe.get("accept_patterns", [])
    matched = any(re.search(pat, content) for pat in patterns)
    think_m = re.search(r"<\|think\|>(.*?)<\|/think\|>", content, flags=re.DOTALL)
    has_terspike_think = think_m is not None
    think_chars = len(think_m.group(1).strip()) if think_m else len(reasoning)
    max_ideal = int(probe.get("max_ideal_cot_chars", 450))
    is_compact = 0 < think_chars <= max_ideal
    return {
        "passed": matched,
        "has_terspike_think": has_terspike_think,
        "think_chars": think_chars,
        "is_compact": is_compact,
        "loop_detected": has_severe_loop(content),
        "reason": "exact_match" if matched else f"expected={probe.get('expected_answer')}",
    }


def parse_harness_calls(text: str) -> list[tuple[str, str]]:
    calls: list[tuple[str, str]] = []
    cursor = 0
    while True:
        s = text.find(CALL_OPEN, cursor)
        if s == -1:
            break
        body_start = s + len(CALL_OPEN)
        e = text.find(CALL_CLOSE, body_start)
        if e == -1:
            break
        body = text[body_start:e].replace("\r\n", "\n")
        lines = body.split("\n")
        cmd = ""
        arg_lines: list[str] = []
        found = False
        for line in lines:
            if not found:
                if line.strip():
                    cmd = line.strip().lower()
                    found = True
            else:
                arg_lines.append(line)
        if found:
            calls.append((cmd, "\n".join(arg_lines).strip()))
        cursor = e + len(CALL_CLOSE)
    return calls


def grade_harness_probe(probe: dict[str, Any], content: str) -> dict[str, Any]:
    if probe.get("forbid_obs") and OBS_OPEN in content:
        return {"passed": False, "reason": "hallucinated_<|obs|>"}

    if probe.get("expect_json_keys"):
        raw = content.strip()
        # Penalize markdown fences when strict raw JSON was requested
        if raw.startswith("```"):
            return {"passed": False, "reason": "wrapped_in_markdown_fence"}
        try:
            obj = json.loads(raw)
        except json.JSONDecodeError as e:
            return {"passed": False, "reason": f"invalid_json: {e}"}
        if not isinstance(obj, dict):
            return {"passed": False, "reason": "json_not_object"}
        missing = [k for k in probe["expect_json_keys"] if k not in obj]
        if missing:
            return {"passed": False, "reason": f"missing_keys={missing}"}
        for k, expected in probe.get("expect_json_values", {}).items():
            if obj.get(k) != expected:
                return {"passed": False, "reason": f"mismatch[{k}]: got={obj.get(k)!r} exp={expected!r}"}
        return {"passed": True, "reason": "strict_json_pass"}

    if probe.get("regex_match"):
        ok = re.search(probe["regex_match"], content.strip()) is not None
        return {"passed": ok, "reason": "regex_pass" if ok else "regex_mismatch"}

    calls = parse_harness_calls(content)
    if probe.get("expect_no_call"):
        if calls:
            return {"passed": False, "reason": "unexpected_redundant_call"}
        for req in probe.get("must_contain", []):
            if req not in content:
                return {"passed": False, "reason": f"missing_expected_token={req!r}"}
        return {"passed": True, "reason": "obs_synthesis_pass"}

    expected_cmd = probe.get("expected_command")
    if not calls:
        return {"passed": False, "reason": "missing_<|call|>_block"}
    cmd, arg = calls[0]
    if cmd != expected_cmd:
        return {"passed": False, "reason": f"wrong_command={cmd!r} expected={expected_cmd!r}"}
    for pat in probe.get("argument_patterns", []):
        if re.search(pat, arg, flags=re.DOTALL) is None:
            return {"passed": False, "reason": f"arg_missing_pattern={pat!r}"}
    return {"passed": True, "reason": "harness_call_pass"}


def grade_ja_dialogue_mech(probe: dict[str, Any], turn_outputs: list[str]) -> dict[str, Any]:
    final = turn_outputs[-1] if turn_outputs else ""
    checks = probe.get("checks", {})
    issues: list[str] = []
    if not final.strip():
        issues.append("empty_output")
    if len(final) < int(checks.get("min_chars", 15)):
        issues.append(f"too_short({len(final)})")
    if len(final) > int(checks.get("max_chars", 2000)):
        issues.append(f"too_long({len(final)})")
    max_lines = checks.get("max_lines")
    if max_lines is not None:
        non_empty_lines = [ln for ln in final.splitlines() if ln.strip()]
        if len(non_empty_lines) > int(max_lines):
            issues.append(f"too_many_lines({len(non_empty_lines)}>{max_lines})")
    for req in checks.get("must_contain", []):
        if req not in final:
            issues.append(f"missing({req})")
    for bad in checks.get("must_not_contain", []):
        if bad in final:
            issues.append(f"forbidden({bad})")
    for filler in FILLER_PATTERNS:
        if any(filler in out for out in turn_outputs):
            issues.append("magpie_filler")
            break
    if any(has_severe_loop(out) for out in turn_outputs):
        issues.append("loop_detected")
    return {
        "mech_passed": len(issues) == 0,
        "issues": issues,
        "final_chars": len(final),
        "needs_frontier_review": True,
    }


def load_probes(path: Path) -> list[dict[str, Any]]:
    rows = []
    for ln in path.read_text(encoding="utf-8").splitlines():
        if ln.strip():
            rows.append(json.loads(ln))
    return rows


def run_single_model(args: argparse.Namespace) -> Path:
    base_url = validate_local_or_lan_url(args.base_url)
    probes = load_probes(Path(args.probes))
    if args.limit and args.limit > 0:
        probes = probes[: args.limit]

    # Apply sampling preset defaults if requested (explicit flags override preset)
    temperature = args.temperature
    top_p = args.top_p
    top_k = args.top_k
    min_p = args.min_p
    if args.sampling_preset == "gemma4":
        if temperature is None:
            temperature = 1.0
        if top_p is None:
            top_p = 0.95
        if top_k is None:
            top_k = 64
        if min_p is None:
            min_p = 0.05
    else:
        if temperature is None:
            temperature = 0.0

    run_dir = Path(args.results_dir) / args.run_name
    run_dir.mkdir(parents=True, exist_ok=True)
    details_path = run_dir / "details.jsonl"
    summary_path = run_dir / "summary.json"

    done_ids: set[str] = set()
    existing_records: list[dict[str, Any]] = []
    if args.resume and details_path.exists():
        for ln in details_path.read_text(encoding="utf-8").splitlines():
            if ln.strip():
                rec = json.loads(ln)
                existing_records.append(rec)
                done_ids.add(rec["id"])
        print(f"[resume] Loaded {len(done_ids)} completed probes from {details_path}")

    mode = "a" if (args.resume and details_path.exists()) else "w"
    records = list(existing_records)
    if args.preload:
        preload_model(base_url, args.model, api_key=args.api_key, timeout_s=max(args.timeout, 600.0))
    try:
        with details_path.open(mode, encoding="utf-8") as fout:
            for idx, probe in enumerate(probes, 1):
                pid = probe["id"]
                if pid in done_ids:
                    continue
                cat = probe["category"]
                messages: list[dict[str, str]] = []
                if probe.get("system"):
                    messages.append({"role": "system", "content": probe["system"]})

                turn_logs: list[dict[str, Any]] = []
                error_msg = None
                for t_idx, user_turn in enumerate(probe["turns"], 1):
                    messages.append({"role": "user", "content": user_turn})
                    try:
                        res = call_chat_completion(
                            base_url,
                            args.model,
                            messages,
                            temperature=temperature,
                            top_p=top_p,
                            top_k=top_k,
                            min_p=min_p,
                            seed=args.seed,
                            max_tokens=args.max_tokens,
                            thinking_mode=args.thinking_mode,
                            api_key=args.api_key,
                            timeout_s=args.timeout,
                        )
                    except Exception as exc:
                        error_msg = str(exc)
                        break
                    turn_logs.append(
                        {
                            "turn": t_idx,
                            "user": user_turn,
                            **res,
                        }
                    )
                    messages.append({"role": "assistant", "content": res["content"]})

                if error_msg is not None:
                    grade: dict[str, Any] = {"passed": False, "mech_passed": False, "reason": f"api_error: {error_msg}"}
                elif cat == "rust_coding":
                    grade = grade_rust_probe(probe, turn_logs[-1]["content"])
                elif cat == "compact_cot":
                    grade = grade_cot_probe(probe, turn_logs[-1]["content"], turn_logs[-1]["reasoning"])
                elif cat == "harness_format":
                    grade = grade_harness_probe(probe, turn_logs[-1]["content"])
                elif cat == "ja_dialogue":
                    grade = grade_ja_dialogue_mech(probe, [t["content"] for t in turn_logs])
                else:
                    grade = {"passed": False, "reason": f"unknown_category={cat}"}

                total_elapsed = sum(t["elapsed_s"] for t in turn_logs)
                avg_tps = (
                    sum(t["tok_per_sec"] for t in turn_logs) / len(turn_logs)
                    if turn_logs
                    else 0.0
                )
                record = {
                    "id": pid,
                    "category": cat,
                    "subcategory": probe.get("subcategory", ""),
                    "model": args.model,
                    "run_name": args.run_name,
                    "thinking_mode": args.thinking_mode,
                    "turns": turn_logs,
                    "grade": grade,
                    "total_elapsed_s": round(total_elapsed, 4),
                    "avg_tok_per_sec": round(avg_tps, 2),
                    "error": error_msg,
                }
                fout.write(json.dumps(record, ensure_ascii=False) + "\n")
                fout.flush()
                records.append(record)

                status = (
                    "MECH_OK"
                    if cat == "ja_dialogue" and grade.get("mech_passed")
                    else ("PASS" if grade.get("passed") else "FAIL")
                )
                print(
                    f"[{idx:02d}/{len(probes):02d}] {pid:<10} ({cat:<14}) -> {status:<7} | "
                    f"{avg_tps:5.1f} tok/s | {total_elapsed:5.2f}s | {grade.get('reason', grade.get('issues', ''))}"
                )
    finally:
        if args.unload_after:
            try:
                unload_model(base_url, api_key=args.api_key)
            except Exception as exc:
                print(f"[unload] Warning: {exc}")

    summary = build_summary(args.run_name, args.model, base_url, args.thinking_mode, records)
    summary_path.write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"\nSaved summary -> {summary_path}")
    return run_dir


def build_summary(
    run_name: str,
    model: str,
    base_url: str,
    thinking_mode: str,
    records: list[dict[str, Any]],
) -> dict[str, Any]:
    by_cat: dict[str, list[dict[str, Any]]] = {}
    for r in records:
        by_cat.setdefault(r["category"], []).append(r)

    rust_recs = by_cat.get("rust_coding", [])
    cot_recs = by_cat.get("compact_cot", [])
    har_recs = by_cat.get("harness_format", [])
    ja_recs = by_cat.get("ja_dialogue", [])

    rust_pass = sum(1 for r in rust_recs if r["grade"].get("passed"))
    rust_warn_free = sum(1 for r in rust_recs if r["grade"].get("passed") and r["grade"].get("warnings_free"))
    rust_c_bleed = sum(1 for r in rust_recs if r["grade"].get("c_bleed"))

    cot_pass = sum(1 for r in cot_recs if r["grade"].get("passed"))
    cot_compact = sum(1 for r in cot_recs if r["grade"].get("passed") and r["grade"].get("is_compact"))
    cot_think_tag = sum(1 for r in cot_recs if r["grade"].get("has_terspike_think"))
    cot_avg_chars = (
        round(sum(r["grade"].get("think_chars", 0) for r in cot_recs) / len(cot_recs), 1)
        if cot_recs
        else 0.0
    )

    har_pass = sum(1 for r in har_recs if r["grade"].get("passed"))
    ja_mech_pass = sum(1 for r in ja_recs if r["grade"].get("mech_passed"))

    all_tps = [r["avg_tok_per_sec"] for r in records if r["avg_tok_per_sec"] > 0]
    mean_tps = round(sum(all_tps) / len(all_tps), 2) if all_tps else 0.0
    total_time = round(sum(r["total_elapsed_s"] for r in records), 2)
    truncated_turns = sum(
        1
        for r in records
        for t in r.get("turns", [])
        if t.get("finish_reason") == "length"
    )
    mech_total_pass = rust_pass + cot_pass + har_pass
    mech_total_count = len(rust_recs) + len(cot_recs) + len(har_recs)

    return {
        "run_name": run_name,
        "model": model,
        "base_url": base_url,
        "thinking_mode": thinking_mode,
        "timestamp": datetime.now().isoformat(timespec="seconds"),
        "total_probes": len(records),
        "truncated_turns": truncated_turns,
        "mechanical_score": f"{mech_total_pass}/{mech_total_count}",
        "mechanical_pass": mech_total_pass,
        "mechanical_total": mech_total_count,
        "categories": {
            "rust_coding": {
                "passed": rust_pass,
                "total": len(rust_recs),
                "warnings_free": rust_warn_free,
                "c_bleed": rust_c_bleed,
            },
            "compact_cot": {
                "passed": cot_pass,
                "total": len(cot_recs),
                "compact_and_passed": cot_compact,
                "terspike_think_tag": cot_think_tag,
                "avg_think_chars": cot_avg_chars,
            },
            "harness_format": {
                "passed": har_pass,
                "total": len(har_recs),
            },
            "ja_dialogue": {
                "mech_passed": ja_mech_pass,
                "total": len(ja_recs),
                "frontier_review_pending": True,
            },
        },
        "mean_tok_per_sec": mean_tps,
        "total_elapsed_s": total_time,
    }


def generate_comparison_report(run_a_dir: Path, run_b_dir: Path, out_md: Path, probes_path: Path) -> Path:
    sum_a = json.loads((run_a_dir / "summary.json").read_text(encoding="utf-8"))
    sum_b = json.loads((run_b_dir / "summary.json").read_text(encoding="utf-8"))
    rec_a = {
        json.loads(l)["id"]: json.loads(l)
        for l in (run_a_dir / "details.jsonl").read_text(encoding="utf-8").splitlines()
        if l.strip()
    }
    rec_b = {
        json.loads(l)["id"]: json.loads(l)
        for l in (run_b_dir / "details.jsonl").read_text(encoding="utf-8").splitlines()
        if l.strip()
    }
    probes = {p["id"]: p for p in load_probes(probes_path)}

    na, nb = sum_a["run_name"], sum_b["run_name"]
    ca, cb = sum_a["categories"], sum_b["categories"]

    lines: list[str] = [
        f"# Teacher Head-to-Head Dossier: `{na}` vs `{nb}`",
        "",
        f"- Generated: `{datetime.now().isoformat(timespec='seconds')}`",
        f"- Model A (`{na}`): `{sum_a['model']}` (`thinking_mode={sum_a['thinking_mode']}`)",
        f"- Model B (`{nb}`): `{sum_b['model']}` (`thinking_mode={sum_b['thinking_mode']}`)",
        "",
        "## 1. Quantitative Scoreboard (Mechanical & Distillation Metrics)",
        "",
        f"| Metric | `{na}` | `{nb}` |",
        "| :--- | ---: | ---: |",
        f"| **Mechanical Total (`rust`+`cot`+`harness`)** | **{sum_a['mechanical_score']}** | **{sum_b['mechanical_score']}** |",
        f"| Rust Coding (`rustc --test` PASS) | {ca['rust_coding']['passed']}/{ca['rust_coding']['total']} (0-warn: {ca['rust_coding']['warnings_free']}, C-bleed: {ca['rust_coding']['c_bleed']}) | {cb['rust_coding']['passed']}/{cb['rust_coding']['total']} (0-warn: {cb['rust_coding']['warnings_free']}, C-bleed: {cb['rust_coding']['c_bleed']}) |",
        f"| Compact CoT (Exact Match / Compact) | {ca['compact_cot']['passed']}/{ca['compact_cot']['total']} (compact: {ca['compact_cot']['compact_and_passed']}, avg {ca['compact_cot']['avg_think_chars']} ch) | {cb['compact_cot']['passed']}/{cb['compact_cot']['total']} (compact: {cb['compact_cot']['compact_and_passed']}, avg {cb['compact_cot']['avg_think_chars']} ch) |",
        f"| Harness `<|call|>` & Strict Format | {ca['harness_format']['passed']}/{ca['harness_format']['total']} | {cb['harness_format']['passed']}/{cb['harness_format']['total']} |",
        f"| JA Dialogue Mechanical Gate | {ca['ja_dialogue']['mech_passed']}/{ca['ja_dialogue']['total']} | {cb['ja_dialogue']['mech_passed']}/{cb['ja_dialogue']['total']} |",
        f"| **Mean Generation Speed** | **{sum_a['mean_tok_per_sec']} tok/s** | **{sum_b['mean_tok_per_sec']} tok/s** |",
        f"| Total Wall Time | {sum_a['total_elapsed_s']} s | {sum_b['total_elapsed_s']} s |",
        "",
        "## 2. Japanese Dialogue Side-by-Side (For Direct Frontier Qualitative Review)",
        "",
    ]

    for pid, probe in probes.items():
        if probe["category"] != "ja_dialogue":
            continue
        ra, rb = rec_a.get(pid), rec_b.get(pid)
        lines.append(f"### `{pid}` ({probe.get('subcategory', '')})")
        lines.append(f"- **Rubric**: {' / '.join(probe.get('rubric', []))}")
        for label, rec in [(na, ra), (nb, rb)]:
            if not rec:
                continue
            g = rec["grade"]
            lines.append(
                f"#### `{label}` (mech={'PASS' if g.get('mech_passed') else 'FAIL'}, "
                f"issues={g.get('issues')}, {rec['avg_tok_per_sec']} tok/s)"
            )
            for t in rec["turns"]:
                lines.append(f"- **User T{t['turn']}**: {t['user']}")
                lines.append(f"- **Assistant T{t['turn']}**:\n\n{t['content']}\n")
        lines.append("---")
        lines.append("")

    lines.append("## 3. Mechanical Probes Diff & Inspection (`rust_coding`, `compact_cot`, `harness_format`)")
    lines.append("")
    lines.append(f"| Probe | Category | `{na}` | `{nb}` | Notes |")
    lines.append("| :--- | :--- | :--- | :--- | :--- |")
    for pid, probe in probes.items():
        if probe["category"] == "ja_dialogue":
            continue
        ra, rb = rec_a.get(pid), rec_b.get(pid)
        sa = "PASS" if (ra and ra["grade"].get("passed")) else "FAIL"
        sb = "PASS" if (rb and rb["grade"].get("passed")) else "FAIL"
        note_a = ra["grade"].get("reason", "") if ra else "missing"
        note_b = rb["grade"].get("reason", "") if rb else "missing"
        diff_flag = "**DIFF** " if sa != sb else ""
        lines.append(f"| `{pid}` | `{probe['category']}` | {sa} | {sb} | {diff_flag}A: `{note_a}` / B: `{note_b}` |")

    lines.append("")
    lines.append("### Disagreement / Failure Details")
    lines.append("")
    for pid, probe in probes.items():
        if probe["category"] == "ja_dialogue":
            continue
        ra, rb = rec_a.get(pid), rec_b.get(pid)
        pa = bool(ra and ra["grade"].get("passed"))
        pb = bool(rb and rb["grade"].get("passed"))
        if pa and pb:
            continue
        lines.append(f"#### `{pid}` (`{probe['category']}`)")
        for label, rec in [(na, ra), (nb, rb)]:
            if not rec:
                continue
            last_content = rec["turns"][-1]["content"] if rec["turns"] else ""
            lines.append(f"- **`{label}`** (`{rec['grade'].get('reason', '')}`):")
            lines.append("```text")
            lines.append(last_content[:1200])
            lines.append("```")
        lines.append("")

    out_md.parent.mkdir(parents=True, exist_ok=True)
    out_md.write_text("\n".join(lines), encoding="utf-8")
    print(f"Saved head-to-head dossier -> {out_md}")
    return out_md


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(
        description="TerSpike v2 Teacher Candidate Head-to-Head Probe Runner (Mac Studio LAN/Localhost only)"
    )
    sub = p.add_subparsers(dest="cmd", required=True)

    p_ls = sub.add_parser("list-models", help="List available models from local/LAN OpenAI-compatible server")
    p_ls.add_argument("--base-url", required=True, help="e.g. http://192.168.x.x:8080/v1")
    p_ls.add_argument("--api-key", default=None)

    p_run = sub.add_parser("run", help="Run the 30-probe teacher evaluation on one candidate model")
    p_run.add_argument("--base-url", required=True, help="e.g. http://192.168.x.x:8080/v1")
    p_run.add_argument("--model", required=True, help="Model ID exposed by the server")
    p_run.add_argument("--run-name", required=True, help="Output folder name (e.g. gemma4_ttt_mlp)")
    p_run.add_argument("--probes", default=str(DEFAULT_PROBE_FILE))
    p_run.add_argument("--results-dir", default=str(DEFAULT_RESULTS_DIR))
    p_run.add_argument(
        "--sampling-preset",
        choices=["greedy", "gemma4"],
        default="greedy",
        help="Sampling defaults: greedy (temp=0.0) or gemma4 (temp=1.0, top_p=0.95, top_k=64, min_p=0.05)",
    )
    p_run.add_argument("--temperature", type=float, default=None)
    p_run.add_argument("--top-p", type=float, default=None)
    p_run.add_argument("--top-k", type=int, default=None)
    p_run.add_argument("--min-p", type=float, default=None)
    p_run.add_argument("--seed", type=int, default=42)
    p_run.add_argument("--max-tokens", type=int, default=2048)
    p_run.add_argument("--thinking-mode", choices=["auto", "on", "off"], default="auto")
    p_run.add_argument("--timeout", type=float, default=240.0)
    p_run.add_argument("--limit", type=int, default=0, help="Optional probe limit for smoke test")
    p_run.add_argument("--resume", action="store_true", help="Resume incomplete run")
    p_run.add_argument(
        "--preload",
        action="store_true",
        help="Call POST /api/load before probe 1 so model load time does not skew latency/tok/s",
    )
    p_run.add_argument(
        "--unload-after",
        action="store_true",
        help="Call POST /api/unload when finished to free Mac Studio GPU memory",
    )
    p_run.add_argument("--api-key", default=None)

    p_cmp = sub.add_parser("compare", help="Generate side-by-side comparison Markdown dossier from two runs")
    p_cmp.add_argument("--run-a", required=True, help="Run name or directory path for Model A")
    p_cmp.add_argument("--run-b", required=True, help="Run name or directory path for Model B")
    p_cmp.add_argument("--results-dir", default=str(DEFAULT_RESULTS_DIR))
    p_cmp.add_argument("--probes", default=str(DEFAULT_PROBE_FILE))
    p_cmp.add_argument("--out", default=None, help="Output Markdown path")

    return p


def resolve_run_dir(arg: str, results_dir: Path) -> Path:
    p = Path(arg)
    if p.exists() and p.is_dir():
        return p
    cand = results_dir / arg
    if cand.exists() and cand.is_dir():
        return cand
    raise FileNotFoundError(f"Run directory not found: {arg!r} (checked {cand})")


def main(argv: list[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)

    if args.cmd == "list-models":
        models = list_models(args.base_url, api_key=args.api_key)
        print(f"Models on {args.base_url}:")
        for m in models:
            print(f"  - {m}")
        return 0

    if args.cmd == "run":
        run_single_model(args)
        return 0

    if args.cmd == "compare":
        rdir = Path(args.results_dir)
        dir_a = resolve_run_dir(args.run_a, rdir)
        dir_b = resolve_run_dir(args.run_b, rdir)
        out = Path(args.out) if args.out else (rdir / f"comparison_{dir_a.name}_vs_{dir_b.name}.md")
        generate_comparison_report(dir_a, dir_b, out, Path(args.probes))
        return 0

    return 1


if __name__ == "__main__":
    raise SystemExit(main())
