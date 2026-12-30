#!/usr/bin/env python3
"""
Golden Eval 80 — Hybrid Automated Evaluation Runner (`eval/run_eval_80.py`).

Pure Python 3 standard-library runner (ZERO external pip packages) for evaluating
TerSpike v2 checkpoints (`snn-cli` packed CPU/GPU inference) across 4 categories:
  1. `rust`           (25): real `rustc --edition=2021 --test` + C/C++ contamination check
  2. `math_logic`     (20): strict normalized answer extraction (`number` | `fraction` | `choice`)
  3. `harness_memory` (20): strict tag / `<|call|>` command / must_contain / must_not_contain / regex
  4. `ja_quality`     (15): mechanical gate (min_chars, mojibake, repetition loop) +
                            optional local Mac Studio OpenAI-compatible LLM judge

SECURITY GUARDRAIL (STRICT NO-CLOUD-API):
  `--judge-url` is strictly restricted to localhost / `.local` mDNS / RFC1918 private LAN
  addresses (`10.0.0.0/8`, `172.16.0.0/12`, `192.168.0.0/16`, `127.0.0.0/8`, `::1`, `fc00::/7`).
  Any public internet hostname or public IP is rejected before any network call is attempted.
"""

from __future__ import annotations

import argparse
import datetime
from fractions import Fraction
import ipaddress
import json
import math
import os
from pathlib import Path
import platform
import re
import shlex
import shutil
import subprocess
import sys
import tempfile
import time
from typing import Any, Dict, Iterable, List, Optional, Sequence, Tuple
import urllib.error
import urllib.parse
import urllib.request


# ---------------------------------------------------------------------------
# Constants & Shared Tokens
# ---------------------------------------------------------------------------

CATEGORIES: Tuple[str, ...] = ("rust", "math_logic", "harness_memory", "ja_quality")

THINK_OPEN = "<|think|>"
THINK_CLOSE = "<|/think|>"
EOS_TOKEN = "<|eos|>"
CALL_OPEN = "<|call|>"
CALL_CLOSES: Tuple[str, ...] = ("</|call|>", "<|/call|>")

GEN_HEADER_RE = re.compile(
    r"fire\s+([0-9.]+)%\s*\|\s*sparsity\s+([0-9.]+)%\s*\|\s*"
    r"w_zero\s+([0-9.]+)%\s*\|\s*eff_ops\s+([0-9.]+)%\s*\|\s*([0-9.]+)\s+tok/s"
)

_PRIVATE_V4_NETS = (
    ipaddress.ip_network("127.0.0.0/8"),
    ipaddress.ip_network("10.0.0.0/8"),
    ipaddress.ip_network("172.16.0.0/12"),
    ipaddress.ip_network("192.168.0.0/16"),
)
_PRIVATE_V6_NETS = (
    ipaddress.ip_network("::1/128"),
    ipaddress.ip_network("fc00::/7"),
    ipaddress.ip_network("fe80::/10"),
)
_LOCAL_MDNS_RE = re.compile(r"^[a-z0-9](?:[a-z0-9-]{0,61}[a-z0-9])?(?:\.[a-z0-9](?:[a-z0-9-]{0,61}[a-z0-9])?)*\.local$")

_FULLWIDTH_TRANS = str.maketrans(
    "０１２３４５６７８９ＡＢＣＤＥＦＧＨＩＪＫＬＭＮＯＰＱＲＳＴＵＶＷＸＹＺ"
    "ａｂｃｄｅｆｇｈｉｊｋｌｍｎｏｐｑｒｓｔｕｖｗｘｙｚ"
    "＋－．／，：（）［］｛｝＝％　",
    "0123456789ABCDEFGHIJKLMNOPQRSTUVWXYZ"
    "abcdefghijklmnopqrstuvwxyz"
    "+-./,:()[]{}=% ",
)

JUDGE_SYSTEM_PROMPT = (
    "あなたは日本語回答の厳格な自動評価ジャッジです。"
    "与えられたプロンプト・参考回答・モデル出力・3項目の評価ルーブリックに基づき、"
    "各ルーブリック項目を満たしていれば 1、満たしていなければ 0 を付けてください。"
    "3項目すべてが 1 の場合のみ passed を true、1つでも 0 があれば false にしてください。"
    "必ず次の JSON オブジェクトのみを出力し、余計な前置きやマークダウン記号は出力しないでください:\n"
    '{"checks": [0または1, 0または1, 0または1], "passed": trueまたはfalse, "reason": "簡潔な日本語の根拠(120字以内)"}'
)


# ---------------------------------------------------------------------------
# Strict No-Cloud-API LAN / Localhost Guardrail
# ---------------------------------------------------------------------------

def validate_local_judge_url(url: str) -> str:
    """
    Validates that `url` points ONLY to localhost, `.local` mDNS, or an RFC1918 LAN IP.
    Rejects all public internet domains (e.g. api.openai.com) and public IPs.
    Returns the normalized chat-completions endpoint URL.
    """
    if not url or not isinstance(url, str):
        raise ValueError("Judge URL must be a non-empty string.")
    raw = url.strip()
    parsed = urllib.parse.urlparse(raw)
    if parsed.scheme not in ("http", "https"):
        raise ValueError(
            f"Rejected --judge-url '{raw}': scheme must be http or https (got '{parsed.scheme}')."
        )
    host = (parsed.hostname or "").strip().lower().rstrip(".")
    if not host:
        raise ValueError(f"Rejected --judge-url '{raw}': missing hostname.")

    allowed = False
    if host == "localhost":
        allowed = True
    elif _LOCAL_MDNS_RE.match(host):
        allowed = True
    else:
        try:
            ip_obj = ipaddress.ip_address(host)
        except ValueError:
            ip_obj = None
        if ip_obj is not None:
            if isinstance(ip_obj, ipaddress.IPv4Address):
                allowed = any(ip_obj in net for net in _PRIVATE_V4_NETS)
            else:
                allowed = any(ip_obj in net for net in _PRIVATE_V6_NETS)

    if not allowed:
        raise ValueError(
            f"SECURITY GUARDRAIL BLOCKED --judge-url '{raw}' (host='{host}'): "
            "external/cloud endpoints are strictly forbidden! "
            "Allowed hosts: localhost, 127.0.0.1, ::1, *.local, or RFC1918 LAN IPs "
            "(10.0.0.0/8, 172.16.0.0/12, 192.168.0.0/16)."
        )

    base = raw.rstrip("/")
    if base.endswith("/chat/completions"):
        return base
    if base.endswith("/v1"):
        return base + "/chat/completions"
    return base + "/v1/chat/completions"


# ---------------------------------------------------------------------------
# Text Utilities, Token Estimation, & Universal Diagnostics
# ---------------------------------------------------------------------------

def _is_ja_char(ch: str) -> bool:
    code = ord(ch)
    return (
        0x3040 <= code <= 0x309F
        or 0x30A0 <= code <= 0x30FF
        or 0x4E00 <= code <= 0x9FFF
        or 0x3400 <= code <= 0x4DBF
        or 0x3000 <= code <= 0x303F
        or 0xFF01 <= code <= 0xFF60
    )


def estimate_tokens(text: str) -> int:
    """Calibrated fallback estimator for 16k JA/EN ByteLevel BPE."""
    if not text:
        return 0
    ja_chars = sum(1 for ch in text if _is_ja_char(ch))
    other_chars = len(text) - ja_chars
    return max(1, int(round(ja_chars * 0.75 + other_chars * 0.31)))


def strip_eos(text: str) -> str:
    return text.replace(EOS_TOKEN, "").strip()


def split_think_and_visible(raw: str) -> Tuple[Optional[str], str, bool]:
    """
    Splits `<|think|>...<|/think|>` reasoning from the visible final answer.
    Returns `(think_body_or_None, visible_text, think_format_ok)`.
    """
    cleaned = raw.replace(EOS_TOKEN, "")
    open_cnt = cleaned.count(THINK_OPEN)
    close_cnt = cleaned.count(THINK_CLOSE)

    if open_cnt == 0 and close_cnt == 0:
        return None, cleaned.strip(), False

    if open_cnt == 1 and close_cnt == 1:
        idx_open = cleaned.find(THINK_OPEN)
        idx_close = cleaned.find(THINK_CLOSE)
        if idx_open < idx_close:
            think_body = cleaned[idx_open + len(THINK_OPEN) : idx_close].strip()
            after = cleaned[idx_close + len(THINK_CLOSE) :].strip()
            before = cleaned[:idx_open].strip()
            visible = after if after else before
            return think_body, visible, bool(think_body and after)

    # Also handle standard `<think>...</think>` if a model emits it
    stripped = re.sub(
        re.escape(THINK_OPEN) + r".*?" + re.escape(THINK_CLOSE),
        "",
        cleaned,
        flags=re.DOTALL,
    )
    stripped = stripped.replace(THINK_OPEN, "").replace(THINK_CLOSE, "").strip()
    return None, stripped, False


def normalize_text(text: str) -> str:
    return text.translate(_FULLWIDTH_TRANS).strip()


def _ngram_distinct_ratio(compact: str, n: int) -> float:
    if len(compact) < n:
        return 1.0
    grams = [compact[i : i + n] for i in range(len(compact) - n + 1)]
    return len(set(grams)) / len(grams)


_DECORATIVE_REPEAT_RE = re.compile(r"^[\-=*_~─━・\.\s#]+$")


def detect_repetition_loop(text: str, strict_prose: bool = False) -> Tuple[bool, str]:
    """
    Detects degenerate phrase / n-gram repetition loops.
    `strict_prose=True` applies tighter global n-gram diversity thresholds for `ja_quality`.
    """
    compact = re.sub(r"\s+", "", text)
    if len(compact) < 30:
        return False, ""

    # 1) Consecutive phrase (>= 10 chars) repeated >= 3 times
    m_long = re.search(r"(.{10,120}?)\1{2,}", compact)
    if m_long and not _DECORATIVE_REPEAT_RE.match(m_long.group(1)):
        return True, "consecutive_phrase_loop"

    # 2) Short chunk (4..9 chars) repeated >= 5 times consecutively
    m_short = re.search(r"(.{4,9}?)\1{4,}", compact)
    if m_short and not _DECORATIVE_REPEAT_RE.match(m_short.group(1)):
        return True, "consecutive_short_loop"

    # 3) Tiny token (1..3 chars) repeated >= 12 times consecutively (excluding horizontal rules)
    m_tiny = re.search(r"(.{1,3}?)\1{11,}", compact)
    if m_tiny and not _DECORATIVE_REPEAT_RE.match(m_tiny.group(1)):
        return True, "consecutive_char_loop"

    # 4) Global n-gram collapse
    min_len = 50 if strict_prose else 90
    if len(compact) >= min_len:
        d6 = _ngram_distinct_ratio(compact, 6)
        d4 = _ngram_distinct_ratio(compact, 4)
        thresh6 = 0.62 if strict_prose else 0.45
        thresh4 = 0.48 if strict_prose else 0.35
        if d6 < thresh6:
            return True, f"low_distinct_6gram({d6:.2f})"
        if d4 < thresh4:
            return True, f"low_distinct_4gram({d4:.2f})"

    return False, ""


_CTRL_CHAR_RE = re.compile(r"[\x00-\x08\x0b\x0c\x0e-\x1f]")
_MOJIBAKE_LATIN_RE = re.compile(r"(?:Ã.|ã[\x80-\xbf]|â[\x80-\xbf]|ï¿½){2,}")


def detect_mojibake(text: str) -> Tuple[bool, str]:
    if "\ufffd" in text:
        return True, "utf8_replacement_char(\\ufffd)"
    if _CTRL_CHAR_RE.search(text):
        return True, "control_char_corruption"
    if _MOJIBAKE_LATIN_RE.search(text):
        return True, "latin1_utf8_mojibake"
    return False, ""


# ---------------------------------------------------------------------------
# Category 1 Grader: Rust (`rustc --edition=2021 --test` + C contamination)
# ---------------------------------------------------------------------------

C_CONTAMINATION_PATTERNS: Tuple[Tuple[str, re.Pattern[str]], ...] = (
    ("c_include", re.compile(r"(?m)^\s*#\s*include\s*[<\"][^>\"]+[>\"]")),
    ("cpp_std_vector", re.compile(r"\bstd::(?:vector|string|cout|cin|cerr|endl|map|unordered_map|shared_ptr|unique_ptr)\b")),
    ("c_malloc_free", re.compile(r"\b(?:malloc|calloc|realloc|free)\s*\(")),
    ("c_printf_scanf", re.compile(r"\b(?:printf|fprintf|sprintf|snprintf|scanf|sscanf)\s*\(")),
    ("cpp_nullptr", re.compile(r"\bnullptr\b")),
    ("c_int_main", re.compile(r"\bint\s+main\s*\(")),
    ("c_void_fn", re.compile(r"\bvoid\s+[A-Za-z_]\w*\s*\(")),
    ("c_typedef_struct", re.compile(r"\btypedef\s+struct\b")),
    ("c_define", re.compile(r"(?m)^\s*#\s*define\s+[A-Za-z_]\w*")),
    ("c_sizeof", re.compile(r"\bsizeof\s*\(")),
    ("c_arrow_ptr", re.compile(r"\b(?:char|int|double|float|unsigned)\s*\*")),
)


def detect_c_contamination(text: str) -> List[str]:
    reasons: List[str] = []
    for label, pat in C_CONTAMINATION_PATTERNS:
        if pat.search(text):
            reasons.append(label)
    return reasons


def _extract_brace_balanced_rust(text: str) -> str:
    lines = text.splitlines()
    start_pat = re.compile(
        r"^\s*(?:use\s+|pub\s+(?:fn|struct|enum|trait|type|const|mod)\b|"
        r"(?:fn|struct|enum|trait|impl|type|const)\b|#\[)"
    )
    n = len(lines)
    i = 0
    chunks: List[str] = []
    while i < n:
        if not start_pat.match(lines[i]):
            i += 1
            continue
        buf: List[str] = []
        depth = 0
        saw_open = False
        while i < n:
            line = lines[i]
            buf.append(line)
            for ch in line:
                if ch == "{":
                    depth += 1
                    saw_open = True
                elif ch == "}":
                    depth -= 1
            i += 1
            stripped = line.strip()
            if not saw_open and stripped.endswith(";") and not stripped.startswith("#["):
                break
            if saw_open and depth <= 0:
                break
        chunks.append("\n".join(buf))
    return "\n\n".join(chunks).strip()


def extract_rust_code(raw_response: str) -> str:
    _, visible, _ = split_think_and_visible(raw_response)
    cleaned_raw = raw_response.replace(EOS_TOKEN, "")
    candidates = [visible] if visible else []
    if cleaned_raw and cleaned_raw != visible:
        candidates.append(cleaned_raw)

    fence_re = re.compile(r"```([A-Za-z0-9_+-]*)\s*\n(.*?)```", re.DOTALL)
    for text in candidates:
        rust_blocks: List[str] = []
        generic_blocks: List[str] = []
        for m in fence_re.finditer(text):
            lang = m.group(1).strip().lower()
            body = m.group(2).strip()
            if not body:
                continue
            if lang in ("rust", "rs"):
                rust_blocks.append(body)
            elif lang == "" and re.search(r"\b(?:pub\s+)?(?:fn|struct|enum|impl|trait)\b", body):
                generic_blocks.append(body)
        if rust_blocks:
            return "\n\n".join(rust_blocks)
        if generic_blocks:
            return "\n\n".join(generic_blocks)

    for text in candidates:
        raw_rust = _extract_brace_balanced_rust(text)
        if raw_rust:
            return raw_rust
    return ""


def _probe_rustc_ok(candidate: str) -> bool:
    try:
        res = subprocess.run(
            [candidate, "--version"],
            capture_output=True,
            text=True,
            timeout=5,
            check=False,
        )
        return res.returncode == 0
    except Exception:
        return False


def resolve_rustc(explicit_rustc: Optional[str] = None) -> str:
    if explicit_rustc:
        if _probe_rustc_ok(explicit_rustc):
            return explicit_rustc
        raise RuntimeError(f"Explicit --rustc '{explicit_rustc}' failed `--version` check.")

    candidates: List[str] = []
    which_rustc = shutil.which("rustc")
    if which_rustc:
        candidates.append(which_rustc)

    exe_name = "rustc.exe" if platform.system() == "Windows" else "rustc"
    cargo_rustc = Path.home() / ".cargo" / "bin" / exe_name
    if cargo_rustc.is_file():
        candidates.append(str(cargo_rustc))

    toolchains_dir = Path.home() / ".rustup" / "toolchains"
    if toolchains_dir.is_dir():
        for tc in sorted(toolchains_dir.iterdir()):
            cand = tc / "bin" / exe_name
            if cand.is_file():
                candidates.append(str(cand))

    if platform.system() != "Windows":
        which_win = shutil.which("rustc.exe")
        if which_win:
            candidates.append(which_win)

    seen = set()
    for cand in candidates:
        if cand in seen:
            continue
        seen.add(cand)
        if _probe_rustc_ok(cand):
            return cand

    raise FileNotFoundError(
        "No working `rustc` binary found (tried PATH, ~/.cargo/bin, ~/.rustup/toolchains); "
        "pass --rustc <path>."
    )


def _wsl_win_temp_base() -> Optional[str]:
    try:
        res = subprocess.run(
            ["cmd.exe", "/C", "echo %TEMP%"],
            capture_output=True,
            text=True,
            timeout=5,
            check=False,
        )
        win_tmp = res.stdout.strip().splitlines()[-1].strip() if res.stdout.strip() else ""
        if win_tmp:
            wp = subprocess.run(
                ["wslpath", "-u", win_tmp],
                capture_output=True,
                text=True,
                timeout=5,
                check=False,
            )
            linux_tmp = wp.stdout.strip()
            if wp.returncode == 0 and linux_tmp and Path(linux_tmp).is_dir():
                return linux_tmp
    except Exception:
        pass
    return None


def _to_rustc_path(path: Path, use_wsl_win_exe: bool) -> str:
    if not use_wsl_win_exe:
        return str(path)
    res = subprocess.run(
        ["wslpath", "-w", str(path)],
        capture_output=True,
        text=True,
        timeout=5,
        check=False,
    )
    if res.returncode == 0 and res.stdout.strip():
        return res.stdout.strip()
    return str(path)


def grade_rust_item(
    item: Dict[str, Any],
    raw_output: str,
    rustc_bin: str,
    compile_timeout: int = 10,
    run_timeout: int = 10,
) -> Dict[str, Any]:
    _, visible, _ = split_think_and_visible(raw_output)
    code = extract_rust_code(raw_output)
    contamination_reasons = detect_c_contamination(code if code else visible)
    c_contaminated = bool(contamination_reasons)

    details: Dict[str, Any] = {
        "code_extracted": bool(code),
        "compile_ok": False,
        "test_ok": False,
        "expected_signature": item.get("expected_signature", ""),
        "compile_error": "",
        "test_error": "",
    }

    if not code:
        reason = "no_rust_code_extracted"
        if c_contaminated:
            reason += f"; c_contamination={','.join(contamination_reasons)}"
        return {
            "score": 0,
            "passed": False,
            "judge_status": "GRADED",
            "judge_checks": None,
            "c_contamination": c_contaminated,
            "c_contamination_reasons": contamination_reasons,
            "category_details": details,
            "reason": reason,
        }

    test_harness = str(item.get("test_harness", "")).strip()
    if "#[test]" not in test_harness and "mod " not in test_harness:
        # Defensive fallback if a harness only provides assertion body
        indented = "\n".join("        " + ln for ln in test_harness.splitlines())
        test_harness = (
            "#[cfg(test)]\nmod eval_tests {\n    use super::*;\n    #[test]\n    fn run() {\n"
            f"{indented}\n    }}\n}}"
        )

    full_source = f"{code}\n\n{test_harness}\n"
    use_wsl_win_exe = platform.system() != "Windows" and rustc_bin.lower().endswith(".exe")
    tmp_base = _wsl_win_temp_base() if use_wsl_win_exe else None
    is_exe_target = platform.system() == "Windows" or use_wsl_win_exe

    with tempfile.TemporaryDirectory(prefix="eval80_rust_", dir=tmp_base) as tmpdir:
        tmp = Path(tmpdir)
        src_path = tmp / "solution_test.rs"
        bin_path = tmp / ("solution_test.exe" if is_exe_target else "solution_test")
        src_path.write_text(full_source, encoding="utf-8")

        try:
            comp = subprocess.run(
                [
                    rustc_bin,
                    "--edition=2021",
                    "--test",
                    "-o",
                    _to_rustc_path(bin_path, use_wsl_win_exe),
                    _to_rustc_path(src_path, use_wsl_win_exe),
                ],
                capture_output=True,
                text=True,
                encoding="utf-8",
                errors="replace",
                timeout=compile_timeout,
                check=False,
            )
        except subprocess.TimeoutExpired:
            details["compile_error"] = f"rustc_compile_timeout({compile_timeout}s)"
            return {
                "score": 0,
                "passed": False,
                "judge_status": "GRADED",
                "judge_checks": None,
                "c_contamination": c_contaminated,
                "c_contamination_reasons": contamination_reasons,
                "category_details": details,
                "reason": details["compile_error"],
            }

        if comp.returncode != 0:
            err_msg = (comp.stderr or comp.stdout).strip()[:500]
            details["compile_error"] = err_msg
            first_line = err_msg.splitlines()[0] if err_msg else "compile_error"
            reason = f"rustc_compile_failed: {first_line}"
            if c_contaminated:
                reason = f"c_contamination({','.join(contamination_reasons)}); " + reason
            return {
                "score": 0,
                "passed": False,
                "judge_status": "GRADED",
                "judge_checks": None,
                "c_contamination": c_contaminated,
                "c_contamination_reasons": contamination_reasons,
                "category_details": details,
                "reason": reason,
            }

        details["compile_ok"] = True

        try:
            run_res = subprocess.run(
                [str(bin_path), "--nocapture"],
                capture_output=True,
                text=True,
                encoding="utf-8",
                errors="replace",
                timeout=run_timeout,
                check=False,
            )
        except subprocess.TimeoutExpired:
            details["test_error"] = f"rust_test_timeout({run_timeout}s)"
            return {
                "score": 0,
                "passed": False,
                "judge_status": "GRADED",
                "judge_checks": None,
                "c_contamination": c_contaminated,
                "c_contamination_reasons": contamination_reasons,
                "category_details": details,
                "reason": details["test_error"],
            }

        if run_res.returncode == 0:
            details["test_ok"] = True
            return {
                "score": 1,
                "passed": True,
                "judge_status": "GRADED",
                "judge_checks": None,
                "c_contamination": c_contaminated,
                "c_contamination_reasons": contamination_reasons,
                "category_details": details,
                "reason": "rustc_test_passed",
            }

        test_err = (run_res.stdout + "\n" + run_res.stderr).strip()[:500]
        details["test_error"] = test_err
        first_err = next((ln for ln in test_err.splitlines() if "panicked" in ln or "FAILED" in ln), "")
        if not first_err and test_err:
            first_err = test_err.splitlines()[0]
        return {
            "score": 0,
            "passed": False,
            "judge_status": "GRADED",
            "judge_checks": None,
            "c_contamination": c_contaminated,
            "c_contamination_reasons": contamination_reasons,
            "category_details": details,
            "reason": f"rust_test_failed: {first_err[:180]}",
        }


# ---------------------------------------------------------------------------
# Category 2 Grader: Math & Logic (`number` | `fraction` | `choice`)
# ---------------------------------------------------------------------------

_NUM_TOKEN_RE = re.compile(r"-?\d[\d,]*(?:\.\d+)?")
_FRAC_TOKEN_RE = re.compile(r"-?\d+\s*/\s*\d+")

_EXPLICIT_ANSWER_PATTERNS: Tuple[re.Pattern[str], ...] = (
    re.compile(r"最終回答\s*[:：]\s*([^\n]+)"),
    re.compile(r"(?:最終的な)?(?:答え|解答|回答)\s*[:：]\s*([^\n]+)"),
    re.compile(r"####\s*([^\n]+)"),
    re.compile(r"\\boxed\{([^{}]+)\}"),
    re.compile(r"(?:final\s+answer|answer)\s*(?:is|:|=)\s*([^\n]+)", re.IGNORECASE),
)


def _clean_number_str(raw: str) -> str:
    s = normalize_text(raw).replace(",", "").strip()
    s = s.strip("。.,、!！?？`\"'「」『』()[]")
    return s


def _parse_fraction_or_float(val: str) -> Optional[Fraction]:
    s = _clean_number_str(val)
    if not s:
        return None
    m_frac = re.fullmatch(r"(-?\d+)\s*/\s*(\d+)", s)
    if m_frac:
        den = int(m_frac.group(2))
        if den == 0:
            return None
        return Fraction(int(m_frac.group(1)), den)
    m_num = re.fullmatch(r"-?\d+(?:\.\d+)?", s)
    if m_num:
        try:
            return Fraction(s)
        except ValueError:
            return None
    return None


def _normalize_choice_token(val: str) -> str:
    s = normalize_text(val)
    # Remove common surrounding wrappers / trailing Japanese punctuation
    s = s.strip()
    s = re.sub(r"^[「『\"'`\(\[（【]+", "", s)
    s = re.sub(r"[」』\"'`\)\]）】。\.、,!！?？]+$", "", s)
    s = re.sub(r"\s+", " ", s).strip()
    return s.lower()


def _extract_from_fragment(fragment: str, answer_type: str, accepted_norm: Sequence[str]) -> Optional[str]:
    norm_frag = normalize_text(fragment)
    if answer_type == "fraction":
        fracs = _FRAC_TOKEN_RE.findall(norm_frag)
        if fracs:
            return re.sub(r"\s+", "", fracs[-1])
        nums = _NUM_TOKEN_RE.findall(norm_frag)
        if nums:
            return nums[-1].replace(",", "")
        return None
    if answer_type == "number":
        # Check fraction first if fragment is explicitly a fraction, else number
        nums = _NUM_TOKEN_RE.findall(norm_frag)
        if nums:
            return nums[-1].replace(",", "")
        return None
    # choice
    cleaned = _normalize_choice_token(norm_frag)
    if cleaned in accepted_norm:
        return cleaned
    # Try leading single choice letter like "B) ..." or "B: ..." or "選択肢B"
    m_lead = re.match(r"^(?:選択肢\s*)?([a-z])(?:\s*[\)\.\:：、\s]|$)", cleaned)
    if m_lead:
        return m_lead.group(1)
    # Check if any accepted token appears as a clean token inside fragment
    for acc in sorted(accepted_norm, key=len, reverse=True):
        if not acc:
            continue
        if re.fullmatch(r"[a-z0-9]+", acc):
            if re.search(rf"(?<![a-z0-9]){re.escape(acc)}(?![a-z0-9])", cleaned):
                return acc
        elif acc in cleaned:
            return acc
    return cleaned if cleaned else None


def extract_math_answer(item: Dict[str, Any], visible: str) -> Tuple[Optional[str], str]:
    answer_type = str(item.get("answer_type", "number")).lower()
    accepted_raw = [str(item.get("expected_answer", ""))] + [
        str(x) for x in (item.get("accepted_answers") or [])
    ]
    accepted_norm = [_normalize_choice_token(x) for x in accepted_raw if str(x).strip()]
    norm_visible = normalize_text(visible)

    # 1) Explicit final-answer markers (prefer last marker in visible text)
    best_match: Optional[Tuple[int, str, str]] = None
    for idx, pat in enumerate(_EXPLICIT_ANSWER_PATTERNS):
        for m in pat.finditer(norm_visible):
            frag = m.group(1).strip()
            ext = _extract_from_fragment(frag, answer_type, accepted_norm)
            if ext is not None:
                if best_match is None or m.start() >= best_match[0]:
                    best_match = (m.start(), ext, f"explicit_marker_{idx}")
    if best_match is not None:
        return best_match[1], best_match[2]

    # 2) Item-specific `extract_regex`
    item_regex = item.get("extract_regex")
    if item_regex:
        try:
            rx = re.compile(str(item_regex), re.MULTILINE)
            matches = list(rx.finditer(norm_visible))
            if not matches:
                matches = list(rx.finditer(visible))
            if matches:
                last_m = matches[-1]
                if last_m.groups():
                    grp = next((g for g in last_m.groups() if g is not None), last_m.group(0))
                else:
                    grp = last_m.group(0)
                ext = _extract_from_fragment(grp, answer_type, accepted_norm)
                if ext is not None:
                    return ext, "item_extract_regex"
        except re.error:
            pass

    # 3) Fallback by `answer_type`
    if answer_type == "fraction":
        fracs = _FRAC_TOKEN_RE.findall(norm_visible)
        if fracs:
            return re.sub(r"\s+", "", fracs[-1]), "fallback_last_fraction"
        nums = _NUM_TOKEN_RE.findall(norm_visible)
        if nums:
            return nums[-1].replace(",", ""), "fallback_last_number"
        return None, "no_match"

    if answer_type == "number":
        nums = _NUM_TOKEN_RE.findall(norm_visible)
        if nums:
            return nums[-1].replace(",", ""), "fallback_last_number"
        return None, "no_match"

    # choice fallback: check last non-empty line, then whole visible text
    lines = [ln.strip() for ln in norm_visible.splitlines() if ln.strip()]
    if lines:
        ext_last = _extract_from_fragment(lines[-1], "choice", accepted_norm)
        if ext_last is not None:
            return ext_last, "fallback_last_line_choice"
    return _extract_from_fragment(norm_visible, "choice", accepted_norm), "fallback_choice"


def _answers_equal(extracted: str, expected: str, answer_type: str) -> bool:
    if answer_type == "fraction":
        f_ext = _parse_fraction_or_float(extracted)
        f_exp = _parse_fraction_or_float(expected)
        if f_ext is not None and f_exp is not None:
            return f_ext == f_exp
        return _clean_number_str(extracted) == _clean_number_str(expected)

    if answer_type == "number":
        f_ext = _parse_fraction_or_float(extracted)
        f_exp = _parse_fraction_or_float(expected)
        if f_ext is not None and f_exp is not None:
            return math.isclose(float(f_ext), float(f_exp), rel_tol=1e-6, abs_tol=1e-6)
        return _clean_number_str(extracted) == _clean_number_str(expected)

    # choice
    return _normalize_choice_token(extracted) == _normalize_choice_token(expected)


def grade_math_logic_item(item: Dict[str, Any], raw_output: str) -> Dict[str, Any]:
    _, visible, _ = split_think_and_visible(raw_output)
    target_text = visible if visible else strip_eos(raw_output)
    answer_type = str(item.get("answer_type", "number")).lower()
    expected = str(item.get("expected_answer", ""))
    accepted = [expected] + [str(x) for x in (item.get("accepted_answers") or []) if str(x).strip()]
    # Deduplicate preserving order
    accepted_unique = list(dict.fromkeys(accepted))

    extracted, source = extract_math_answer(item, target_text)
    passed = False
    if extracted is not None:
        passed = any(_answers_equal(extracted, exp, answer_type) for exp in accepted_unique)

    reason = (
        f"matched({extracted} == {expected} via {source})"
        if passed
        else f"mismatch(extracted={extracted!r}, expected={expected!r}, via={source})"
    )
    return {
        "score": 1 if passed else 0,
        "passed": passed,
        "judge_status": "GRADED",
        "judge_checks": None,
        "c_contamination": False,
        "c_contamination_reasons": [],
        "category_details": {
            "answer_type": answer_type,
            "expected_answer": expected,
            "accepted_answers": accepted_unique,
            "extracted_answer": extracted,
            "extraction_source": source,
        },
        "reason": reason,
    }


# ---------------------------------------------------------------------------
# Category 3 Grader: Harness & Memory (`tool_call` | `distant_recall` | `condition_flip`)
# ---------------------------------------------------------------------------

def _contains_token_smart(text: str, needle: str, boundary_for_ascii_digits: bool = False) -> bool:
    if not needle:
        return True
    if boundary_for_ascii_digits and re.fullmatch(r"[A-Za-z0-9._-]+", needle):
        pat = re.compile(
            r"(?<![A-Za-z0-9])" + re.escape(needle) + r"(?![A-Za-z0-9])",
            re.IGNORECASE,
        )
        return bool(pat.search(text))
    return needle in text or needle.lower() in text.lower()


def _extract_call_blocks(raw_cleaned: str) -> List[str]:
    close_pat = "|".join(re.escape(c) for c in CALL_CLOSES)
    blocks = re.findall(
        re.escape(CALL_OPEN) + r"(.*?)(?:" + close_pat + r")",
        raw_cleaned,
        flags=re.DOTALL,
    )
    if blocks:
        return [b.strip() for b in blocks]
    # Fallback if closing tag is not required: take text after `<|call|>` until EOF
    m = re.search(re.escape(CALL_OPEN) + r"\s*(.+)", raw_cleaned, flags=re.DOTALL)
    if m:
        return [m.group(1).strip()]
    return []


def grade_harness_memory_item(item: Dict[str, Any], raw_output: str) -> Dict[str, Any]:
    raw_cleaned = raw_output.replace(EOS_TOKEN, "").strip()
    _, visible, _ = split_think_and_visible(raw_output)
    visible_target = visible if visible else raw_cleaned

    required_tags = [str(t) for t in (item.get("required_tags") or []) if str(t)]
    expected_command = str(item.get("expected_command") or "").strip()
    must_contain = [str(s) for s in (item.get("must_contain") or []) if str(s)]
    must_not_contain = [str(s) for s in (item.get("must_not_contain") or []) if str(s)]
    match_regex = str(item.get("match_regex") or "").strip()

    failures: List[str] = []

    # 1) required_tags (checked on full raw_cleaned so `<|think|>` / `<|call|>` tags are visible)
    missing_tags = [t for t in required_tags if t not in raw_cleaned]
    if missing_tags:
        failures.append(f"missing_tags={missing_tags}")

    # Check ordering for paired tags if both are required
    for open_t, close_t in (
        (THINK_OPEN, THINK_CLOSE),
        (CALL_OPEN, "</|call|>"),
        (CALL_OPEN, "<|/call|>"),
    ):
        if open_t in required_tags and close_t in required_tags and open_t not in missing_tags and close_t not in missing_tags:
            if raw_cleaned.find(open_t) > raw_cleaned.find(close_t):
                failures.append(f"misordered_tags({open_t},{close_t})")

    # 2) expected_command inside `<|call|>...</|call|>` (first line or normalized block)
    call_blocks = _extract_call_blocks(raw_cleaned)
    command_ok = True
    if expected_command:
        norm_exp_cmd = " ".join(expected_command.split())
        command_ok = False
        for blk in call_blocks:
            first_line = next((ln.strip() for ln in blk.splitlines() if ln.strip()), "")
            if first_line == norm_exp_cmd or norm_exp_cmd in " ".join(blk.split()):
                command_ok = True
                break
        if not command_ok:
            failures.append(f"expected_command_not_found({expected_command!r})")

    # 3) must_contain
    missing_contains: List[str] = []
    for needle in must_contain:
        haystack = raw_cleaned if (needle.startswith("<|") and needle.endswith("|>")) else visible_target
        if not _contains_token_smart(haystack, needle, boundary_for_ascii_digits=True):
            missing_contains.append(needle)
    if missing_contains:
        failures.append(f"missing_must_contain={missing_contains}")

    # 4) must_not_contain (checked on visible answer so `<|think|>` reasoning can mention old state)
    forbidden_hits: List[str] = []
    for forbidden in must_not_contain:
        haystack = raw_cleaned if (forbidden.startswith("<|") and forbidden.endswith("|>")) else visible_target
        if _contains_token_smart(haystack, forbidden, boundary_for_ascii_digits=True):
            forbidden_hits.append(forbidden)
    if forbidden_hits:
        failures.append(f"forbidden_present={forbidden_hits}")

    # 5) match_regex
    regex_ok = True
    if match_regex:
        haystack = raw_cleaned if "<|" in match_regex else visible_target
        try:
            if not re.search(match_regex, haystack, re.DOTALL | re.MULTILINE):
                regex_ok = False
                failures.append(f"regex_no_match({match_regex!r})")
        except re.error as exc:
            regex_ok = False
            failures.append(f"invalid_regex({exc})")

    passed = len(failures) == 0
    return {
        "score": 1 if passed else 0,
        "passed": passed,
        "judge_status": "GRADED",
        "judge_checks": None,
        "c_contamination": False,
        "c_contamination_reasons": [],
        "category_details": {
            "subkind": item.get("subkind", ""),
            "missing_tags": missing_tags,
            "call_blocks": call_blocks,
            "command_ok": command_ok,
            "missing_contains": missing_contains,
            "forbidden_hits": forbidden_hits,
            "regex_ok": regex_ok,
        },
        "reason": "harness_memory_passed" if passed else "; ".join(failures),
    }


# ---------------------------------------------------------------------------
# Category 4 Grader: Japanese Quality (Mechanical Gate + Local LLM Judge)
# ---------------------------------------------------------------------------

def run_ja_mechanical_gate(item: Dict[str, Any], raw_output: str) -> Tuple[bool, bool, str, List[str]]:
    """
    Runs the deterministic mechanical gate for `ja_quality`.
    Returns `(gate_ok, loop_detected, loop_reason, failure_reasons)`.
    """
    _, visible, _ = split_think_and_visible(raw_output)
    stripped = visible.strip()
    min_chars = int(item.get("min_chars", 30))

    reasons: List[str] = []
    if not stripped:
        reasons.append("empty_output")
    elif len(stripped) < min_chars:
        reasons.append(f"too_short({len(stripped)}<{min_chars})")

    has_moji, moji_reason = detect_mojibake(raw_output)
    if has_moji:
        reasons.append(f"mojibake({moji_reason})")

    has_loop, loop_reason = detect_repetition_loop(stripped, strict_prose=True)
    if has_loop:
        reasons.append(f"repetition_loop({loop_reason})")

    return (len(reasons) == 0), has_loop, loop_reason, reasons


def _extract_json_object(text: str) -> Dict[str, Any]:
    """Parses JSON directly or extracts the first balanced `{...}` object from LLM output."""
    cleaned = re.sub(r"<think>.*?</think>", "", text, flags=re.DOTALL).strip()
    cleaned = re.sub(r"<\|think\|>.*?<\|/think\|>", "", cleaned, flags=re.DOTALL).strip()
    # Strip markdown code fences if present
    m_fence = re.search(r"```(?:json)?\s*\n(.*?)```", cleaned, flags=re.DOTALL | re.IGNORECASE)
    if m_fence:
        cleaned = m_fence.group(1).strip()

    try:
        obj = json.loads(cleaned)
        if isinstance(obj, dict):
            return obj
    except json.JSONDecodeError:
        pass

    start = cleaned.find("{")
    while start != -1:
        depth = 0
        in_str = False
        esc = False
        for i in range(start, len(cleaned)):
            ch = cleaned[i]
            if in_str:
                if esc:
                    esc = False
                elif ch == "\\":
                    esc = True
                elif ch == '"':
                    in_str = False
            else:
                if ch == '"':
                    in_str = True
                elif ch == "{":
                    depth += 1
                elif ch == "}":
                    depth -= 1
                    if depth == 0:
                        candidate = cleaned[start : i + 1]
                        try:
                            obj = json.loads(candidate)
                            if isinstance(obj, dict):
                                return obj
                        except json.JSONDecodeError:
                            break
        start = cleaned.find("{", start + 1)

    raise ValueError(f"Could not parse JSON object from judge response: {text[:240]!r}")


class LocalLlmJudge:
    """Strict LAN/localhost-only OpenAI-compatible HTTP judge using stdlib `urllib.request`."""

    def __init__(
        self,
        judge_url: str,
        model: str = "local-model",
        api_key: str = "local-no-key",
        timeout_sec: int = 60,
        disable_thinking: bool = False,
        reasoning_effort: Optional[str] = None,
    ) -> None:
        self.endpoint = validate_local_judge_url(judge_url)
        self.model = model
        self.api_key = api_key
        self.timeout_sec = timeout_sec
        self.disable_thinking = disable_thinking
        self.reasoning_effort = reasoning_effort
        # Bypass all system proxies so LAN traffic is never routed externally
        self._opener = urllib.request.build_opener(urllib.request.ProxyHandler({}))
        self._consecutive_conn_failures = 0
        self._fast_fail_reason: Optional[str] = None

    def _build_user_prompt(self, item: Dict[str, Any], visible_output: str) -> str:
        rubric = item.get("rubric") or []
        rubric_lines = "\n".join(f"{i + 1}. {r}" for i, r in enumerate(rubric))
        return (
            f"### 評価対象プロンプト\n{item.get('prompt', '')}\n\n"
            f"### 参考回答\n{item.get('reference_solution', '')}\n\n"
            f"### 評価ルーブリック（3項目）\n{rubric_lines}\n\n"
            f"### モデル出力\n{visible_output}\n\n"
            "上記の3項目をそれぞれ 0 または 1 で採点し、指定の JSON 形式のみで回答してください。"
        )

    def _post_json(self, payload: Dict[str, Any]) -> Dict[str, Any]:
        # Re-validate endpoint as defense in depth before any socket call
        validate_local_judge_url(self.endpoint)
        body = json.dumps(payload, ensure_ascii=False).encode("utf-8")
        headers = {
            "Content-Type": "application/json",
            "Accept": "application/json",
        }
        if self.api_key:
            headers["Authorization"] = f"Bearer {self.api_key}"
        req = urllib.request.Request(self.endpoint, data=body, headers=headers, method="POST")
        with self._opener.open(req, timeout=self.timeout_sec) as resp:
            raw_bytes = resp.read()
        return json.loads(raw_bytes.decode("utf-8", errors="replace"))

    def judge_item(self, item: Dict[str, Any], visible_output: str) -> Tuple[Optional[Dict[str, Any]], Optional[str]]:
        """
        Calls local OpenAI-compatible `/chat/completions`.
        Returns `(parsed_result, error_string)`. On network/unreachable error returns `(None, err)`.
        """
        if self._fast_fail_reason is not None:
            return None, f"judge_unreachable_fast_fail: {self._fast_fail_reason}"

        base_payload: Dict[str, Any] = {
            "model": self.model,
            "temperature": 0.0,
            "max_tokens": 256,
            "messages": [
                {"role": "system", "content": JUDGE_SYSTEM_PROMPT},
                {"role": "user", "content": self._build_user_prompt(item, visible_output)},
            ],
        }
        payload = dict(base_payload)
        payload["response_format"] = {"type": "json_object"}
        if self.disable_thinking:
            payload["chat_template_kwargs"] = {"enable_thinking": False}
        if self.reasoning_effort:
            payload["reasoning_effort"] = self.reasoning_effort

        resp_json: Optional[Dict[str, Any]] = None
        try:
            resp_json = self._post_json(payload)
            self._consecutive_conn_failures = 0
        except urllib.error.HTTPError as exc:
            if exc.code in (400, 422):
                # Some local servers (e.g., older mlx_lm.server) reject response_format or extra kwargs
                try:
                    resp_json = self._post_json(base_payload)
                    self._consecutive_conn_failures = 0
                except Exception as exc2:
                    return None, f"judge_http_error({exc.code} -> retry failed: {exc2})"
            else:
                return None, f"judge_http_error({exc.code}: {exc.reason})"
        except (urllib.error.URLError, TimeoutError, ConnectionError, OSError) as exc:
            self._consecutive_conn_failures += 1
            err_msg = f"judge_unreachable({exc})"
            if self._consecutive_conn_failures >= 2:
                self._fast_fail_reason = str(exc)
            return None, err_msg
        except Exception as exc:
            return None, f"judge_error({exc})"

        try:
            choices = resp_json.get("choices") or []
            if not choices:
                return None, "judge_invalid_response(empty choices)"
            msg = choices[0].get("message") or {}
            content = str(msg.get("content") or "")
            parsed = _extract_json_object(content)

            raw_checks = parsed.get("checks")
            if not isinstance(raw_checks, list) or len(raw_checks) != 3:
                return None, f"judge_invalid_checks({raw_checks!r})"
            checks = [1 if int(bool(c)) == 1 else 0 for c in raw_checks]
            if "passed" in parsed and isinstance(parsed["passed"], bool):
                passed = parsed["passed"]
            else:
                passed = all(c == 1 for c in checks)
            reason = str(parsed.get("reason", "")).strip() or ("all_checks_passed" if passed else "rubric_failed")
            return {"checks": checks, "passed": passed, "reason": reason}, None
        except Exception as exc:
            return None, f"judge_parse_error({exc})"


def grade_ja_quality_item(
    item: Dict[str, Any],
    raw_output: str,
    judge: Optional[LocalLlmJudge],
) -> Dict[str, Any]:
    _, visible, _ = split_think_and_visible(raw_output)
    gate_ok, loop_detected, loop_reason, gate_failures = run_ja_mechanical_gate(item, raw_output)
    min_chars = int(item.get("min_chars", 30))
    char_len = len(visible.strip())

    cat_details: Dict[str, Any] = {
        "min_chars": min_chars,
        "char_len": char_len,
        "mechanical_gate_ok": gate_ok,
        "mechanical_failures": gate_failures,
        "rubric": item.get("rubric") or [],
    }

    if not gate_ok:
        return {
            "score": 0,
            "passed": False,
            "judge_status": "MECH_FAILED",
            "judge_checks": [0, 0, 0],
            "c_contamination": False,
            "c_contamination_reasons": [],
            "loop_detected_override": loop_detected,
            "loop_reason_override": loop_reason,
            "category_details": cat_details,
            "reason": "mechanical_gate_failed: " + "; ".join(gate_failures),
        }

    if judge is None:
        return {
            "score": None,
            "passed": None,
            "judge_status": "PENDING",
            "judge_checks": None,
            "c_contamination": False,
            "c_contamination_reasons": [],
            "loop_detected_override": False,
            "loop_reason_override": "",
            "category_details": cat_details,
            "reason": "pending_local_llm_judge",
        }

    judged, err = judge.judge_item(item, visible.strip())
    if judged is None:
        return {
            "score": None,
            "passed": None,
            "judge_status": "PENDING",
            "judge_checks": None,
            "c_contamination": False,
            "c_contamination_reasons": [],
            "loop_detected_override": False,
            "loop_reason_override": "",
            "category_details": cat_details,
            "reason": err or "judge_unreachable",
        }

    passed = bool(judged["passed"])
    return {
        "score": 1 if passed else 0,
        "passed": passed,
        "judge_status": "GRADED",
        "judge_checks": judged["checks"],
        "c_contamination": False,
        "c_contamination_reasons": [],
        "loop_detected_override": False,
        "loop_reason_override": "",
        "category_details": cat_details,
        "reason": judged["reason"],
    }


def grade_item(
    item: Dict[str, Any],
    raw_output: str,
    rustc_bin: str,
    judge: Optional[LocalLlmJudge],
) -> Dict[str, Any]:
    category = str(item["category"])
    _, visible, _ = split_think_and_visible(raw_output)

    if category == "rust":
        res = grade_rust_item(item, raw_output, rustc_bin)
        loop_det, loop_rsn = detect_repetition_loop(visible, strict_prose=False)
    elif category == "math_logic":
        res = grade_math_logic_item(item, raw_output)
        loop_det, loop_rsn = detect_repetition_loop(visible, strict_prose=False)
    elif category == "harness_memory":
        res = grade_harness_memory_item(item, raw_output)
        loop_det, loop_rsn = detect_repetition_loop(visible, strict_prose=False)
    elif category == "ja_quality":
        res = grade_ja_quality_item(item, raw_output, judge)
        loop_det = bool(res.pop("loop_detected_override", False))
        loop_rsn = str(res.pop("loop_reason_override", ""))
    else:
        raise ValueError(f"Unknown category '{category}' on item '{item.get('id')}'")

    res["visible_output"] = visible
    res["loop_detected"] = loop_det
    res["loop_reason"] = loop_rsn
    return res


# ---------------------------------------------------------------------------
# Inference Backends: `snn-cli` (verified exact flags) & Offline Mock Modes
# ---------------------------------------------------------------------------

def _auto_detect_wsl_distro(
    explicit_distro: Optional[str], paths: Sequence[Optional[str]]
) -> Optional[str]:
    if explicit_distro:
        return explicit_distro
    if platform.system() != "Windows":
        return None
    for p in paths:
        if p and (p.startswith("~/") or p.startswith("/home/") or p.startswith("/mnt/")):
            return "archlinux"
    return None


def _normalize_wsl_path(path_str: str) -> str:
    if path_str.startswith("~/") or path_str.startswith("/"):
        return path_str
    if platform.system() == "Windows":
        win_home = os.path.expanduser("~").replace("\\", "/").rstrip("/")
        norm = path_str.replace("\\", "/")
        if norm.lower().startswith(win_home.lower() + "/") and not Path(path_str).exists():
            return "~/" + norm[len(win_home) + 1 :]
        m = re.match(r"^([A-Za-z]):/(.*)$", norm)
        if m:
            return f"/mnt/{m.group(1).lower()}/{m.group(2)}"
    return path_str


def _bash_path_expr(path_str: str) -> str:
    norm = _normalize_wsl_path(path_str)
    if norm.startswith("~/"):
        return '"$HOME"/' + shlex.quote(norm[2:])
    return shlex.quote(norm)


def resolve_snn_cli(explicit_cli: Optional[str], wsl_distro: Optional[str]) -> str:
    if explicit_cli:
        return explicit_cli
    if wsl_distro:
        return "~/snn-llm-v2/repo/target/release/snn-cli"
    repo_root = Path(__file__).resolve().parent.parent
    exe = "snn-cli.exe" if platform.system() == "Windows" else "snn-cli"
    for cand in (
        repo_root / "target" / "release" / exe,
        repo_root / "target" / "debug" / exe,
        Path.home() / "snn-llm-v2" / "repo" / "target" / "release" / "snn-cli",
    ):
        if cand.is_file():
            return str(cand)
    found = shutil.which("snn-cli")
    if found:
        return found
    raise FileNotFoundError("snn-cli binary not found; pass --snn-cli <path> explicitly.")


def build_snn_cli_generate_args(
    *,
    model_snnp: str,
    tokenizer: Optional[str],
    backend: str,
    prompt: str,
    max_tokens: int,
    temperature: float,
    top_k: int,
    repetition_penalty: float,
    seed: int,
    stop_on_eos: bool = True,
) -> List[str]:
    """
    Constructs ONLY verified `snn-cli` flags from `crates/snn-cli/src/main.rs`:
      --generate, --load-packed, --packed / --packed-gpu, --tokenizer,
      --prompt, --max-tokens, --temperature, --top-k, --rep-penalty,
      --seed, --stop-on-eos=true|false.
    Note: `snn-cli` uses `--rep-penalty` (not `--repetition-penalty`) and does
    not implement `--min-p`.
    """
    cli_args: List[str] = [
        "--generate",
        "--load-packed",
        model_snnp,
        "--prompt",
        prompt,
        "--max-tokens",
        str(max_tokens),
        "--temperature",
        str(temperature),
        "--top-k",
        str(top_k),
        "--rep-penalty",
        str(repetition_penalty),
        "--seed",
        str(seed),
        f"--stop-on-eos={'true' if stop_on_eos else 'false'}",
    ]
    if tokenizer:
        cli_args.extend(["--tokenizer", tokenizer])
    if backend == "gpu":
        cli_args.append("--packed-gpu")
    else:
        cli_args.append("--packed")
    return cli_args


def _wrap_command_for_env(
    snn_cli: str,
    cli_args: List[str],
    wsl_distro: Optional[str],
    backend: str,
) -> Tuple[List[str], Dict[str, str]]:
    env = os.environ.copy()
    use_gpu = backend == "gpu"
    if wsl_distro:
        if use_gpu:
            env_prefix = (
                'export CUDA_PATH=/opt/cuda CUDARC_CUDA_VERSION=13040 '
                'LD_LIBRARY_PATH="/usr/lib/wsl/lib:/opt/cuda/lib64:${LD_LIBRARY_PATH:-}";'
            )
        else:
            env_prefix = 'export CUDA_VISIBLE_DEVICES="";'
        quoted: List[str] = []
        i = 0
        while i < len(cli_args):
            arg = cli_args[i]
            quoted.append(shlex.quote(arg))
            if arg in ("--load-packed", "--tokenizer") and i + 1 < len(cli_args):
                quoted.append(_bash_path_expr(cli_args[i + 1]))
                i += 2
            else:
                i += 1
        bash_cmd = f"{env_prefix} exec {_bash_path_expr(snn_cli)} " + " ".join(quoted)
        return ["wsl", "-d", wsl_distro, "-e", "bash", "-lc", bash_cmd], env

    resolved_cli = os.path.expanduser(snn_cli)
    resolved_args: List[str] = []
    i = 0
    while i < len(cli_args):
        arg = cli_args[i]
        resolved_args.append(arg)
        if arg in ("--load-packed", "--tokenizer") and i + 1 < len(cli_args):
            resolved_args.append(os.path.expanduser(cli_args[i + 1]))
            i += 2
        else:
            i += 1

    if use_gpu:
        if platform.system() == "Linux":
            env.setdefault("CUDA_PATH", "/opt/cuda")
            env.setdefault("CUDARC_CUDA_VERSION", "13040")
            existing_ld = env.get("LD_LIBRARY_PATH", "")
            ld_parts = ["/usr/lib/wsl/lib", "/opt/cuda/lib64"]
            if existing_ld:
                ld_parts.append(existing_ld)
            env["LD_LIBRARY_PATH"] = ":".join(ld_parts)
    else:
        env["CUDA_VISIBLE_DEVICES"] = ""

    return [resolved_cli] + resolved_args, env


def format_prompt(raw_prompt: str, prompt_format: str) -> str:
    if prompt_format == "raw":
        return raw_prompt
    if prompt_format == "auto" and ("<|assistant|>" in raw_prompt or "<|user|>" in raw_prompt):
        return raw_prompt
    return f"<|bos|><|user|>\n{raw_prompt}\n<|assistant|>\n"


def run_snn_cli_inference(
    item: Dict[str, Any],
    *,
    snn_cli: str,
    model_snnp: str,
    tokenizer: Optional[str],
    backend: str,
    wsl_distro: Optional[str],
    prompt_format: str,
    temperature: float,
    top_k: int,
    repetition_penalty: float,
    seed: int,
    timeout_sec: int,
    max_tokens_override: Optional[int],
) -> Dict[str, Any]:
    raw_prompt = str(item["prompt"])
    formatted_prompt = format_prompt(raw_prompt, prompt_format)
    max_tokens = int(max_tokens_override or item.get("max_tokens") or 256)

    cli_args = build_snn_cli_generate_args(
        model_snnp=model_snnp,
        tokenizer=tokenizer,
        backend=backend,
        prompt=formatted_prompt,
        max_tokens=max_tokens,
        temperature=temperature,
        top_k=top_k,
        repetition_penalty=repetition_penalty,
        seed=seed,
        stop_on_eos=True,
    )
    cmd, env = _wrap_command_for_env(snn_cli, cli_args, wsl_distro, backend)

    t0 = time.perf_counter()
    try:
        proc = subprocess.run(
            cmd,
            capture_output=True,
            text=True,
            encoding="utf-8",
            errors="replace",
            timeout=timeout_sec,
            env=env,
            check=False,
        )
    except subprocess.TimeoutExpired:
        elapsed = time.perf_counter() - t0
        return {
            "model_output": "",
            "latency_sec": round(elapsed, 4),
            "gen_tokens_est": 0,
            "tok_per_sec": 0.0,
            "runtime_metrics": {"timeout": True},
            "inference_error": f"inference_timeout({timeout_sec}s)",
        }

    elapsed = max(1e-6, time.perf_counter() - t0)
    if proc.returncode != 0:
        err = (proc.stderr or proc.stdout).strip()[:400]
        return {
            "model_output": "",
            "latency_sec": round(elapsed, 4),
            "gen_tokens_est": 0,
            "tok_per_sec": 0.0,
            "runtime_metrics": {"returncode": proc.returncode},
            "inference_error": f"snn_cli_error(rc={proc.returncode}): {err}",
        }

    stdout = proc.stdout
    metrics: Dict[str, Any] = {}
    m_hdr = GEN_HEADER_RE.search(stdout)
    if m_hdr:
        metrics = {
            "fire_pct": float(m_hdr.group(1)),
            "sparsity_pct": float(m_hdr.group(2)),
            "w_zero_pct": float(m_hdr.group(3)),
            "eff_ops_pct": float(m_hdr.group(4)),
            "cli_tok_s": float(m_hdr.group(5)),
        }

    marker = "--- output ---\n"
    idx = stdout.find(marker)
    full_text = stdout[idx + len(marker) :].rstrip("\r\n") if idx != -1 else stdout.strip()

    if full_text.startswith(formatted_prompt):
        response = full_text[len(formatted_prompt) :]
    else:
        assist_tag = "<|assistant|>\n"
        a_idx = full_text.find(assist_tag)
        response = full_text[a_idx + len(assist_tag) :] if a_idx != -1 else full_text

    gen_toks = estimate_tokens(strip_eos(response))
    tok_s = float(metrics["cli_tok_s"]) if "cli_tok_s" in metrics else round(gen_toks / elapsed, 2)
    return {
        "model_output": response,
        "latency_sec": round(elapsed, 4),
        "gen_tokens_est": gen_toks,
        "tok_per_sec": round(tok_s, 2),
        "runtime_metrics": metrics,
        "inference_error": "",
    }


def run_mock_inference(item: Dict[str, Any], mock_mode: str, index: int) -> Dict[str, Any]:
    """Deterministic offline CPU mock generator for E2E pipeline & regression testing."""
    t0 = time.perf_counter()
    cat = str(item["category"])
    ref = str(item.get("reference_solution", ""))

    if mock_mode == "reference":
        output = ref
    elif mock_mode == "degraded":
        if cat == "rust":
            mod = index % 5
            if mod == 0:
                output = (
                    "```rust\n"
                    "#include <stdio.h>\n"
                    "#include <vector>\n"
                    "int main(int argc, char** argv) {\n"
                    "    std::vector<int> v; int* p = (int*)malloc(16);\n"
                    "    printf(\"hello\\n\"); return 0;\n"
                    "}\n```"
                )
            elif mod == 1:
                output = "```rust\npub fn broken_syntax( -> i32 { ??? }\n```"
            else:
                output = ref
        elif cat == "math_logic":
            if index % 3 == 0:
                output = "<|think|>計算を間違えました。<|/think|>\n最終回答: -999999"
            else:
                output = ref
        elif cat == "harness_memory":
            if index % 3 == 0:
                forbidden = item.get("must_not_contain") or []
                bad_extra = f" {forbidden[0]}" if forbidden else ""
                output = f"わかりませんでした。{bad_extra}"
            else:
                output = ref
        elif cat == "ja_quality":
            mod = index % 4
            if mod == 0:
                # Mechanical gate fail: abnormal repetition loop
                output = "この仕組みは非常に重要であり、基本的な原則に基づいて動作します。" * 6
            elif mod == 1:
                # Mechanical gate fail: too short + mojibake
                output = "短い\ufffd"
            elif mod == 2:
                # Passes mechanical gate, but low-quality content for LLM judge to fail
                output = (
                    "一般的な話題として知られていますが、具体的な詳細や手順については省略します。"
                    "状況に応じてさまざまな方法が考えられるため、ここでは一般的な概要のみを述べるにとどめます。"
                    "さらに詳しい内容については別の資料を参照してください。"
                )
            else:
                output = ref
        else:
            output = ref
    else:
        raise ValueError(f"Unsupported mock_mode: {mock_mode}")

    # Deterministic synthetic latency so tok/s metrics are realistic & non-zero
    elapsed = max(0.002, time.perf_counter() - t0)
    gen_toks = estimate_tokens(strip_eos(output))
    tok_s = round(gen_toks / elapsed, 2) if gen_toks > 0 else 0.0
    return {
        "model_output": output,
        "latency_sec": round(elapsed, 4),
        "gen_tokens_est": gen_toks,
        "tok_per_sec": tok_s,
        "runtime_metrics": {"mock_mode": mock_mode},
        "inference_error": "",
    }


# ---------------------------------------------------------------------------
# Persistence, Summary Aggregation, & Markdown Reporting
# ---------------------------------------------------------------------------

def load_jsonl(path: Path) -> List[Dict[str, Any]]:
    rows: List[Dict[str, Any]] = []
    with path.open("r", encoding="utf-8") as fh:
        for line_no, raw in enumerate(fh, 1):
            stripped = raw.strip()
            if not stripped:
                continue
            try:
                rows.append(json.loads(stripped))
            except json.JSONDecodeError as exc:
                raise ValueError(f"Invalid JSON on line {line_no} of '{path}': {exc}") from exc
    return rows


def write_jsonl_atomic(path: Path, rows: Sequence[Dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = path.with_suffix(path.suffix + ".tmp")
    with tmp_path.open("w", encoding="utf-8") as fh:
        for row in rows:
            fh.write(json.dumps(row, ensure_ascii=False) + "\n")
    os.replace(tmp_path, path)


def write_text_atomic(path: Path, content: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = path.with_suffix(path.suffix + ".tmp")
    tmp_path.write_text(content, encoding="utf-8")
    os.replace(tmp_path, path)


def aggregate_summary(
    *,
    meta: Dict[str, Any],
    details: Sequence[Dict[str, Any]],
) -> Dict[str, Any]:
    total_items = len(details)
    total_passed = sum(1 for r in details if r.get("score") == 1)
    total_failed = sum(1 for r in details if r.get("score") == 0)
    total_pending = sum(1 for r in details if r.get("judge_status") == "PENDING" or r.get("score") is None)
    total_graded = total_items - total_pending

    cat_summary: Dict[str, Dict[str, Any]] = {}
    for cat in CATEGORIES:
        c_rows = [r for r in details if r.get("category") == cat]
        c_n = len(c_rows)
        c_pass = sum(1 for r in c_rows if r.get("score") == 1)
        c_fail = sum(1 for r in c_rows if r.get("score") == 0)
        c_pend = sum(1 for r in c_rows if r.get("judge_status") == "PENDING" or r.get("score") is None)
        c_graded = c_n - c_pend
        cat_summary[cat] = {
            "items": c_n,
            "graded": c_graded,
            "passed": c_pass,
            "failed": c_fail,
            "pending": c_pend,
            "score_pct": round((c_pass / c_n) * 100.0, 2) if c_n > 0 else 0.0,
            "graded_score_pct": round((c_pass / c_graded) * 100.0, 2) if c_graded > 0 else None,
        }

    loop_cnt = sum(1 for r in details if r.get("loop_detected"))
    c_contam_cnt = sum(1 for r in details if r.get("c_contamination"))
    rust_rows = [r for r in details if r.get("category") == "rust"]
    rust_contam_cnt = sum(1 for r in rust_rows if r.get("c_contamination"))
    mech_fail_cnt = sum(1 for r in details if r.get("judge_status") == "MECH_FAILED")
    timeout_cnt = sum(
        1 for r in details if (r.get("runtime_metrics") or {}).get("timeout") is True
    )

    latencies = [float(r.get("latency_sec", 0.0)) for r in details]
    tok_rates = [float(r.get("tok_per_sec", 0.0)) for r in details if float(r.get("tok_per_sec", 0.0)) > 0.0]

    return {
        "schema_version": "golden_eval_80_v1",
        "timestamp_utc": datetime.datetime.now(datetime.timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        **meta,
        "total": {
            "items": total_items,
            "graded": total_graded,
            "passed": total_passed,
            "failed": total_failed,
            "pending": total_pending,
            "score_pct": round((total_passed / total_items) * 100.0, 2) if total_items > 0 else 0.0,
            "graded_score_pct": round((total_passed / total_graded) * 100.0, 2) if total_graded > 0 else None,
        },
        "categories": cat_summary,
        "diagnostics": {
            "loop_count": loop_cnt,
            "loop_rate_pct": round((loop_cnt / total_items) * 100.0, 2) if total_items > 0 else 0.0,
            "c_contamination_count": c_contam_cnt,
            "c_contamination_rate_pct": round((c_contam_cnt / total_items) * 100.0, 2) if total_items > 0 else 0.0,
            "c_contamination_rust_count": rust_contam_cnt,
            "c_contamination_rust_rate_pct": round((rust_contam_cnt / len(rust_rows)) * 100.0, 2) if rust_rows else 0.0,
            "mech_failed_count": mech_fail_cnt,
            "timeout_count": timeout_cnt,
        },
        "performance": {
            "total_latency_sec": round(sum(latencies), 3),
            "avg_latency_sec": round(sum(latencies) / len(latencies), 4) if latencies else 0.0,
            "avg_tok_per_sec": round(sum(tok_rates) / len(tok_rates), 2) if tok_rates else 0.0,
        },
    }


def render_report_md(summary: Dict[str, Any], details: Sequence[Dict[str, Any]]) -> str:
    tot = summary["total"]
    diag = summary["diagnostics"]
    perf = summary["performance"]
    cats = summary["categories"]
    judge_info = summary.get("judge", {})
    dec = summary.get("decoding", {})

    pending_note = f" ({tot['pending']} PENDING)" if tot["pending"] > 0 else ""
    lines: List[str] = [
        f"# Golden Eval 80 Report — `{summary['run_name']}`",
        "",
        f"- **Timestamp (UTC)**: `{summary['timestamp_utc']}`",
        f"- **Eval File**: `{summary['eval_file']}`",
        f"- **Backend / Mock**: `backend={summary['backend']}`, `mock_mode={summary['mock_mode']}`",
        f"- **Model (`.snnp`)**: `{summary.get('model_snnp') or 'N/A'}`",
        f"- **Tokenizer**: `{summary.get('tokenizer') or 'N/A'}`",
        f"- **Decoding**: `temp={dec.get('temperature')}`, `top_k={dec.get('top_k')}`, `rep_penalty={dec.get('repetition_penalty')}`, `seed={dec.get('seed')}`",
        f"- **Local LLM Judge**: `enabled={judge_info.get('enabled')}`, `url={judge_info.get('url') or 'none'}`, `model={judge_info.get('model') or 'none'}`, `disable_thinking={judge_info.get('disable_thinking')}`",
        "",
        "## Headline Scorecard",
        "",
        f"- **Total Score**: **{tot['passed']}/{tot['items']}** ({tot['score_pct']:.1f}%){pending_note}",
        f"- **Graded Accuracy**: **{tot['passed']}/{tot['graded']}**"
        + (f" ({tot['graded_score_pct']:.1f}%)" if tot["graded_score_pct"] is not None else " (N/A)"),
        f"- **Loop Rate**: `{diag['loop_rate_pct']:.2f}%` ({diag['loop_count']}/{tot['items']})",
        f"- **C/C++ Contamination Rate**: `{diag['c_contamination_rate_pct']:.2f}%` overall ({diag['c_contamination_count']}/{tot['items']}), `{diag['c_contamination_rust_rate_pct']:.2f}%` on Rust ({diag['c_contamination_rust_count']}/{cats['rust']['items']})",
        f"- **Performance**: avg latency `{perf['avg_latency_sec']:.3f}s`, avg throughput `{perf['avg_tok_per_sec']:.2f} tok/s`",
        "",
        "## Category Breakdown",
        "",
        "| Category | Passed / Total | Score % | Graded | Failed | Pending |",
        "| :--- | ---: | ---: | ---: | ---: | ---: |",
    ]
    for cat in CATEGORIES:
        c = cats[cat]
        lines.append(
            f"| `{cat}` | **{c['passed']}/{c['items']}** | {c['score_pct']:.1f}% | {c['graded']} | {c['failed']} | {c['pending']} |"
        )

    failing = [r for r in details if r.get("score") == 0]
    pending = [r for r in details if r.get("judge_status") == "PENDING" or r.get("score") is None]

    lines.append("")
    lines.append(f"## Failing Items ({len(failing)})")
    lines.append("")
    if not failing:
        lines.append("None.")
    else:
        lines.append("| ID | Category | Status | Flags | Reason |")
        lines.append("| :--- | :--- | :--- | :--- | :--- |")
        for r in failing:
            flags = []
            if r.get("loop_detected"):
                flags.append("LOOP")
            if r.get("c_contamination"):
                flags.append("C_CONTAM")
            if r.get("judge_checks") is not None:
                flags.append(f"checks={r['judge_checks']}")
            flag_str = ", ".join(flags) if flags else "-"
            reason = str(r.get("reason", "")).replace("|", "\\|").replace("\n", " ")[:140]
            lines.append(
                f"| `{r['id']}` | `{r['category']}` | `{r['judge_status']}` | {flag_str} | {reason} |"
            )

    if pending:
        lines.append("")
        lines.append(f"## Pending Items ({len(pending)})")
        lines.append("")
        lines.append(
            "Run `--rejudge-only --run-name "
            f"{summary['run_name']} --judge-url http://<MAC_IP>:8080/v1` to complete LLM judging."
        )
        lines.append("")
        for r in pending:
            reason = str(r.get("reason", "")).replace("\n", " ")[:120]
            lines.append(f"- `{r['id']}` (`{r['category']}`): {reason}")

    lines.append("")
    return "\n".join(lines)


# ---------------------------------------------------------------------------
# CLI Argument Parser & Main Execution
# ---------------------------------------------------------------------------

def build_arg_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(
        description="Golden Eval 80 hybrid automated grading runner (pure stdlib, LAN-only judge guardrail)."
    )
    p.add_argument("--eval-file", type=str, default="eval/eval_80.jsonl", help="Path to Golden Eval 80 JSONL.")
    p.add_argument("--run-name", type=str, default=None, help="Run directory name under --out-dir.")
    p.add_argument("--out-dir", type=str, default="eval/results", help="Base directory for run artifacts.")

    # Model & inference runner flags
    p.add_argument("--snn-cli", type=str, default=None, help="Path to snn-cli binary.")
    p.add_argument("--model-snnp", type=str, default=None, help="Path to packed .snnp checkpoint.")
    p.add_argument("--tokenizer", type=str, default=None, help="Path to HuggingFace tokenizer.json.")
    p.add_argument(
        "--backend",
        choices=("cpu", "gpu"),
        default="cpu",
        help="Inference backend mapped to verified snn-cli flags (`--packed` vs `--packed-gpu`). Default: cpu.",
    )
    p.add_argument("--wsl-distro", type=str, default=None, help="Optional WSL2 distro name when invoking from Windows.")
    p.add_argument(
        "--prompt-format",
        choices=("auto", "chat", "raw"),
        default="auto",
        help="Prompt wrapping policy (`auto` wraps with <|bos|><|user|>...<|assistant|> if tags absent).",
    )
    p.add_argument("--temperature", type=float, default=0.0, help="Sampling temperature (default: 0.0 greedy).")
    p.add_argument("--top-k", type=int, default=40, help="Top-k sampling cutoff passed to snn-cli (default: 40).")
    p.add_argument(
        "--min-p",
        type=float,
        default=None,
        help="Accepted for compatibility; snn-cli currently uses --top-k/--temperature/--rep-penalty (warns if set).",
    )
    p.add_argument(
        "--repetition-penalty",
        "--rep-penalty",
        dest="repetition_penalty",
        type=float,
        default=1.1,
        help="Repetition penalty mapped to snn-cli `--rep-penalty` (default: 1.1).",
    )
    p.add_argument("--seed", type=int, default=42, help="Deterministic RNG seed (default: 42).")
    p.add_argument("--timeout-sec", type=int, default=60, help="Per-item inference timeout in seconds (default: 60).")
    p.add_argument("--max-tokens-override", type=int, default=None, help="Optional global override for item max_tokens.")
    p.add_argument("--rustc", type=str, default=None, help="Optional explicit path to rustc binary.")

    # Resume & mock modes
    p.add_argument(
        "--resume-eval",
        action="store_true",
        help="Resume an interrupted run, skipping IDs already inferred in details.jsonl.",
    )
    p.add_argument(
        "--mock-mode",
        choices=("none", "reference", "degraded"),
        default="none",
        help="Offline CPU test mode without loading snn-cli models (`none`|`reference`|`degraded`).",
    )

    # Local Mac Studio OpenAI-compatible LLM Judge flags
    p.add_argument(
        "--judge-url",
        type=str,
        default=None,
        help="Local/LAN OpenAI-compatible base URL (e.g. http://192.168.1.50:8080/v1). Cloud hosts are BLOCKED.",
    )
    p.add_argument("--judge-model", type=str, default="local-model", help="Judge model ID on local Mac Studio server.")
    p.add_argument("--judge-api-key", type=str, default="local-no-key", help="Optional Bearer token for local server.")
    p.add_argument("--judge-timeout", type=int, default=60, help="Per-item LLM judge HTTP timeout in seconds.")
    p.add_argument(
        "--no-llm-judge",
        action="store_true",
        help="Disable LLM judge calls; mechanical gate still runs and passing ja_quality items become PENDING.",
    )
    p.add_argument(
        "--disable-thinking",
        action="store_true",
        help="Send `chat_template_kwargs: {enable_thinking: false}` for fast lightweight judging.",
    )
    p.add_argument(
        "--reasoning-effort",
        type=str,
        default=None,
        help="Optional `reasoning_effort` field (e.g. `none` or `low`) sent to local OpenAI-compatible server.",
    )
    p.add_argument(
        "--rejudge-only",
        action="store_true",
        help="Re-grade PENDING ja_quality items from saved details.jsonl without re-running model inference.",
    )
    p.add_argument(
        "--rejudge-all",
        action="store_true",
        help="With --rejudge-only, re-grade ALL ja_quality items (not just PENDING).",
    )
    p.add_argument("--verbose", action="store_true", help="Print per-item progress to stderr.")
    return p


def _ensure_utf8_stdio() -> None:
    for stream in (sys.stdout, sys.stderr):
        if hasattr(stream, "reconfigure"):
            try:
                stream.reconfigure(encoding="utf-8")
            except Exception:
                pass


def main(argv: Optional[Sequence[str]] = None) -> int:
    _ensure_utf8_stdio()
    parser = build_arg_parser()
    args = parser.parse_args(argv)

    # STRICT NO-CLOUD-API GUARDRAIL: validate --judge-url immediately whenever provided
    judge: Optional[LocalLlmJudge] = None
    validated_judge_endpoint: Optional[str] = None
    if args.judge_url:
        try:
            validated_judge_endpoint = validate_local_judge_url(args.judge_url)
        except ValueError as exc:
            print(f"[ERROR] {exc}", file=sys.stderr)
            return 2

    if not args.no_llm_judge and args.judge_url:
        judge = LocalLlmJudge(
            judge_url=args.judge_url,
            model=args.judge_model,
            api_key=args.judge_api_key,
            timeout_sec=args.judge_timeout,
            disable_thinking=bool(args.disable_thinking),
            reasoning_effort=args.reasoning_effort,
        )

    if args.min_p is not None:
        print(
            f"[WARN] --min-p={args.min_p} noted in metadata only: `snn-cli` does not support `--min-p` "
            "(using verified `--temperature`, `--top-k`, and `--rep-penalty`).",
            file=sys.stderr,
        )

    if args.rejudge_only and not args.run_name:
        parser.error("--rejudge-only requires --run-name <name>.")
    if args.resume_eval and not args.run_name:
        parser.error("--resume-eval requires --run-name <name>.")

    run_name = args.run_name or datetime.datetime.now(datetime.timezone.utc).strftime("eval80_%Y%m%d_%H%M%S")
    run_dir = Path(args.out_dir) / run_name
    details_path = run_dir / "details.jsonl"
    summary_path = run_dir / "summary.json"
    report_path = run_dir / "report.md"

    eval_path = Path(args.eval_file)
    if not eval_path.is_file():
        print(f"[ERROR] Eval dataset not found: {eval_path}", file=sys.stderr)
        return 1
    eval_items = load_jsonl(eval_path)
    items_by_id = {str(it["id"]): it for it in eval_items}

    # -----------------------------------------------------------------------
    # Mode A: `--rejudge-only` (No model inference; re-grade saved details.jsonl)
    # -----------------------------------------------------------------------
    if args.rejudge_only:
        if not details_path.is_file():
            print(f"[ERROR] Cannot --rejudge-only: missing '{details_path}'", file=sys.stderr)
            return 1
        if judge is None:
            print(
                "[ERROR] --rejudge-only requires a valid local --judge-url without --no-llm-judge.",
                file=sys.stderr,
            )
            return 2

        saved_details = load_jsonl(details_path)
        prev_meta: Dict[str, Any] = {}
        if summary_path.is_file():
            try:
                prev_sum = json.loads(summary_path.read_text(encoding="utf-8"))
                for k in ("run_name", "eval_file", "backend", "model_snnp", "tokenizer", "mock_mode", "decoding"):
                    if k in prev_sum:
                        prev_meta[k] = prev_sum[k]
            except Exception:
                pass

        rejudged_count = 0
        updated_details: List[Dict[str, Any]] = []
        for row in saved_details:
            item_id = str(row["id"])
            cat = str(row.get("category", ""))
            should_rejudge = cat == "ja_quality" and (
                args.rejudge_all or row.get("judge_status") == "PENDING" or row.get("score") is None
            )
            if should_rejudge:
                item = items_by_id.get(item_id)
                if item is None:
                    print(f"[WARN] Item '{item_id}' not found in '{eval_path}'; keeping existing row.", file=sys.stderr)
                    updated_details.append(row)
                    continue
                if args.verbose:
                    print(f"[rejudge] {item_id} ...", file=sys.stderr, flush=True)
                graded = grade_ja_quality_item(item, str(row.get("model_output", "")), judge)
                loop_det = bool(graded.pop("loop_detected_override", False))
                loop_rsn = str(graded.pop("loop_reason_override", ""))
                row = dict(row)
                row["score"] = graded["score"]
                row["passed"] = graded["passed"]
                row["judge_status"] = graded["judge_status"]
                row["judge_checks"] = graded["judge_checks"]
                row["category_details"] = graded["category_details"]
                row["reason"] = graded["reason"]
                row["loop_detected"] = loop_det
                row["loop_reason"] = loop_rsn
                rejudged_count += 1
            updated_details.append(row)

        meta = {
            "run_name": prev_meta.get("run_name", run_name),
            "eval_file": prev_meta.get("eval_file", str(eval_path)),
            "backend": prev_meta.get("backend", args.backend),
            "model_snnp": prev_meta.get("model_snnp", args.model_snnp),
            "tokenizer": prev_meta.get("tokenizer", args.tokenizer),
            "mock_mode": prev_meta.get("mock_mode", args.mock_mode),
            "decoding": prev_meta.get(
                "decoding",
                {
                    "temperature": args.temperature,
                    "top_k": args.top_k,
                    "repetition_penalty": args.repetition_penalty,
                    "min_p_requested": args.min_p,
                    "seed": args.seed,
                    "timeout_sec": args.timeout_sec,
                },
            ),
            "judge": {
                "enabled": True,
                "url": validated_judge_endpoint,
                "model": args.judge_model,
                "disable_thinking": bool(args.disable_thinking),
                "reasoning_effort": args.reasoning_effort,
                "rejudged_items": rejudged_count,
            },
        }
        summary = aggregate_summary(meta=meta, details=updated_details)
        report_md = render_report_md(summary, updated_details)

        write_jsonl_atomic(details_path, updated_details)
        write_text_atomic(summary_path, json.dumps(summary, ensure_ascii=False, indent=2) + "\n")
        write_text_atomic(report_path, report_md)

        tot = summary["total"]
        print(
            f"[rejudge-only] Rejudged {rejudged_count} items -> "
            f"{tot['passed']}/{tot['items']} ({tot['score_pct']:.1f}%), pending={tot['pending']} | "
            f"saved to {run_dir}"
        )
        return 0

    # -----------------------------------------------------------------------
    # Mode B: Full / Resumed Evaluation
    # -----------------------------------------------------------------------
    rustc_bin = resolve_rustc(args.rustc)

    snn_cli_path: Optional[str] = None
    wsl_distro: Optional[str] = None
    if args.mock_mode == "none":
        if not args.model_snnp:
            parser.error("--model-snnp <path> is required when --mock-mode is 'none'.")
        wsl_distro = _auto_detect_wsl_distro(
            args.wsl_distro, [args.model_snnp, args.tokenizer, args.snn_cli]
        )
        snn_cli_path = resolve_snn_cli(args.snn_cli, wsl_distro)

    # Load existing inferred rows when `--resume-eval` is active
    existing_by_id: Dict[str, Dict[str, Any]] = {}
    if args.resume_eval and details_path.is_file():
        for row in load_jsonl(details_path):
            rid = str(row.get("id", ""))
            if rid and row.get("inferred", True):
                existing_by_id[rid] = row
        if args.verbose:
            print(
                f"[resume-eval] Loaded {len(existing_by_id)} already-inferred items from {details_path}",
                file=sys.stderr,
            )

    run_dir.mkdir(parents=True, exist_ok=True)
    details_out: List[Dict[str, Any]] = []

    for idx, item in enumerate(eval_items):
        item_id = str(item["id"])
        cat = str(item["category"])

        if args.resume_eval and item_id in existing_by_id:
            prev_row = existing_by_id[item_id]
            # Preserve saved model_output & timing; re-grade only if PENDING and judge is now active
            if (
                cat == "ja_quality"
                and judge is not None
                and (prev_row.get("judge_status") == "PENDING" or prev_row.get("score") is None)
            ):
                graded = grade_item(item, str(prev_row.get("model_output", "")), rustc_bin, judge)
                merged = dict(prev_row)
                merged.update(graded)
                details_out.append(merged)
            else:
                details_out.append(prev_row)
            continue

        if args.verbose:
            print(f"[{idx + 1}/{len(eval_items)}] ({cat}) {item_id} ...", file=sys.stderr, flush=True)

        if args.mock_mode != "none":
            inf = run_mock_inference(item, args.mock_mode, idx)
        else:
            assert snn_cli_path is not None and args.model_snnp is not None
            inf = run_snn_cli_inference(
                item,
                snn_cli=snn_cli_path,
                model_snnp=args.model_snnp,
                tokenizer=args.tokenizer,
                backend=args.backend,
                wsl_distro=wsl_distro,
                prompt_format=args.prompt_format,
                temperature=args.temperature,
                top_k=args.top_k,
                repetition_penalty=args.repetition_penalty,
                seed=args.seed,
                timeout_sec=args.timeout_sec,
                max_tokens_override=args.max_tokens_override,
            )

        if inf.get("inference_error"):
            graded = {
                "score": 0,
                "passed": False,
                "judge_status": "SKIPPED",
                "judge_checks": None,
                "c_contamination": False,
                "c_contamination_reasons": [],
                "loop_detected": False,
                "loop_reason": "",
                "visible_output": "",
                "category_details": {"inference_error": inf["inference_error"]},
                "reason": inf["inference_error"],
            }
        else:
            graded = grade_item(item, str(inf["model_output"]), rustc_bin, judge)

        row_record: Dict[str, Any] = {
            "id": item_id,
            "category": cat,
            "difficulty": item.get("difficulty", ""),
            "title": item.get("title", ""),
            "max_tokens": int(args.max_tokens_override or item.get("max_tokens") or 256),
            "inferred": True,
            "model_output": inf["model_output"],
            "visible_output": graded["visible_output"],
            "latency_sec": inf["latency_sec"],
            "gen_tokens_est": inf["gen_tokens_est"],
            "tok_per_sec": inf["tok_per_sec"],
            "runtime_metrics": inf["runtime_metrics"],
            "score": graded["score"],
            "passed": graded["passed"],
            "judge_status": graded["judge_status"],
            "judge_checks": graded["judge_checks"],
            "loop_detected": graded["loop_detected"],
            "loop_reason": graded["loop_reason"],
            "c_contamination": graded["c_contamination"],
            "c_contamination_reasons": graded["c_contamination_reasons"],
            "category_details": graded["category_details"],
            "reason": graded["reason"],
        }
        if "subkind" in item:
            row_record["subkind"] = item["subkind"]

        details_out.append(row_record)
        # Incremental checkpoint save so `--resume-eval` never loses progress
        write_jsonl_atomic(details_path, details_out)

    meta = {
        "run_name": run_name,
        "eval_file": str(eval_path),
        "backend": args.backend,
        "model_snnp": args.model_snnp,
        "tokenizer": args.tokenizer,
        "mock_mode": args.mock_mode,
        "decoding": {
            "temperature": args.temperature,
            "top_k": args.top_k,
            "repetition_penalty": args.repetition_penalty,
            "min_p_requested": args.min_p,
            "seed": args.seed,
            "timeout_sec": args.timeout_sec,
        },
        "judge": {
            "enabled": judge is not None,
            "url": validated_judge_endpoint if judge is not None else None,
            "model": args.judge_model if judge is not None else None,
            "disable_thinking": bool(args.disable_thinking),
            "reasoning_effort": args.reasoning_effort,
        },
    }
    summary = aggregate_summary(meta=meta, details=details_out)
    report_md = render_report_md(summary, details_out)

    write_jsonl_atomic(details_path, details_out)
    write_text_atomic(summary_path, json.dumps(summary, ensure_ascii=False, indent=2) + "\n")
    write_text_atomic(report_path, report_md)

    tot = summary["total"]
    diag = summary["diagnostics"]
    print(
        f"[eval_80] {run_name}: {tot['passed']}/{tot['items']} ({tot['score_pct']:.1f}%), "
        f"pending={tot['pending']}, loop={diag['loop_rate_pct']:.1f}%, "
        f"c_contam={diag['c_contamination_rate_pct']:.1f}% | artifacts: {run_dir}"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
