#!/usr/bin/env python3
"""
TerSpike v2 Automated Evaluation Benchmark Suite (`scripts/eval_benchmark.py`).

Pure Python 3 standard-library evaluation harness (zero external dependencies)
with 4 comprehensive suites:
  1. `rust_coding`    - 12 JA/EN Rust tasks with real `rustc` compile + hidden `#[test]` + C-syntax leak detector
  2. `math_logic`     - 16 JA/EN multi-step arithmetic & logic problems + `<|think|>...<|/think|>` compliance
  3. `ja_fluency`     - 8 natural Japanese explanation prompts (JA ratio, loop-free rate, clean EOS, non-list-drift)
  4. `distant_recall` - 9 needle-in-a-haystack distant recall tasks across ~100 / ~250 / ~450 token buckets

Supports:
  - `--mock`          : Instant deterministic dry-run exercising all 4 graders (including real `rustc`)
  - `--self-test`     : Built-in positive & negative unit tests for all 4 graders
  - `--load-packed`   : Seamless `snn-cli` execution (`--chat` persistent O(1) state or `--generate`),
                        both natively (Linux/WSL2/Windows) and from Windows via `--wsl-distro <name>`.
                        CPU-only by default (ZERO GPU VRAM unless `--packed-gpu` is explicitly passed).
"""

from __future__ import annotations

import argparse
import datetime
import json
import math
import os
import platform
import re
import shlex
import shutil
import subprocess
import sys
import tempfile
import threading
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple


DEFAULT_TASKS_PATH = Path(__file__).resolve().parent / "eval_tasks.json"
ALL_SUITE_NAMES = ("rust_coding", "math_logic", "ja_fluency", "distant_recall")

THINK_OPEN = "<|think|>"
THINK_CLOSE = "<|/think|>"
EOS_TOKEN = "<|eos|>"

STATE_RESET_RE = re.compile(r"^\[state reset \| state_o1_bytes=(\d+)\]\s*$")
GEN_HEADER_RE = re.compile(
    r"fire\s+([0-9.]+)%\s*\|\s*sparsity\s+([0-9.]+)%\s*\|\s*"
    r"w_zero\s+([0-9.]+)%\s*\|\s*eff_ops\s+([0-9.]+)%\s*\|\s*([0-9.]+)\s+tok/s"
)


# ---------------------------------------------------------------------------
# Lightweight pure-Python ByteLevel BPE token counter (stdlib only)
# ---------------------------------------------------------------------------

def _bytes_to_unicode() -> Dict[int, str]:
    bs = (
        list(range(ord("!"), ord("~") + 1))
        + list(range(ord("\xa1"), ord("\xac") + 1))
        + list(range(ord("\xae"), ord("\xff") + 1))
    )
    cs = bs[:]
    n = 0
    for b in range(256):
        if b not in bs:
            bs.append(b)
            cs.append(256 + n)
            n += 1
    return dict(zip(bs, (chr(c) for c in cs)))


class LiteBpeCounter:
    """Pure-Python ByteLevel BPE token counter reading HuggingFace `tokenizer.json`."""

    _PRETOK_RE = re.compile(
        r"'s|'t|'re|'ve|'m|'ll|'d| ?[A-Za-z]+| ?[0-9]+| ?[^\sA-Za-z0-9]+|\s+(?!\S)|\s+"
    )

    def __init__(self, tokenizer_path: Optional[Path] = None) -> None:
        self.exact = False
        self.source: Optional[str] = None
        self._merges: Dict[Tuple[str, str], int] = {}
        self._b2u: Dict[int, str] = _bytes_to_unicode()
        self._cache: Dict[str, int] = {}
        self._special_re: Optional[re.Pattern[str]] = None

        if tokenizer_path is not None and tokenizer_path.is_file():
            try:
                with tokenizer_path.open("r", encoding="utf-8") as fh:
                    data = json.load(fh)
                model = data.get("model", {})
                raw_merges = model.get("merges", [])
                merges: Dict[Tuple[str, str], int] = {}
                for idx, item in enumerate(raw_merges):
                    if isinstance(item, list) and len(item) == 2:
                        merges[(item[0], item[1])] = idx
                    elif isinstance(item, str):
                        parts = item.split(" ")
                        if len(parts) == 2:
                            merges[(parts[0], parts[1])] = idx
                added = [
                    t.get("content", "")
                    for t in data.get("added_tokens", [])
                    if isinstance(t, dict) and t.get("content")
                ]
                if added:
                    added.sort(key=len, reverse=True)
                    self._special_re = re.compile("|".join(re.escape(s) for s in added))
                self._merges = merges
                self.exact = True
                self.source = str(tokenizer_path)
            except Exception:
                self.exact = False

    def _bpe_len(self, token: str) -> int:
        cached = self._cache.get(token)
        if cached is not None:
            return cached
        word = tuple(token)
        if len(word) <= 1:
            self._cache[token] = len(word)
            return len(word)
        merges = self._merges
        while True:
            best_pair: Optional[Tuple[str, str]] = None
            best_rank = 10**9
            for i in range(len(word) - 1):
                pair = (word[i], word[i + 1])
                rank = merges.get(pair)
                if rank is not None and rank < best_rank:
                    best_rank = rank
                    best_pair = pair
            if best_pair is None:
                break
            first, second = best_pair
            new_word: List[str] = []
            i = 0
            n = len(word)
            while i < n:
                if i < n - 1 and word[i] == first and word[i + 1] == second:
                    new_word.append(first + second)
                    i += 2
                else:
                    new_word.append(word[i])
                    i += 1
            word = tuple(new_word)
            if len(word) == 1:
                break
        res = len(word)
        self._cache[token] = res
        return res

    def count_tokens(self, text: str) -> int:
        if not text:
            return 0
        if not self.exact:
            return self.estimate_tokens(text)
        total = 0
        segments = [text]
        if self._special_re is not None:
            pos = 0
            segments = []
            for m in self._special_re.finditer(text):
                if m.start() > pos:
                    segments.append(text[pos : m.start()])
                total += 1
                pos = m.end()
            if pos < len(text):
                segments.append(text[pos:])
        b2u = self._b2u
        for seg in segments:
            for chunk in self._PRETOK_RE.findall(seg):
                mapped = "".join(b2u[b] for b in chunk.encode("utf-8"))
                total += self._bpe_len(mapped)
        return total

    @staticmethod
    def estimate_tokens(text: str) -> int:
        """Calibrated fallback estimator for 16k JA/EN ByteLevel BPE."""
        if not text:
            return 0
        ja_chars = sum(1 for ch in text if _is_ja_char(ch))
        other_chars = len(text) - ja_chars
        # Empirically calibrated against v2_bpe16k.json (~0.75 tok/JA-char, ~0.31 tok/EN-char).
        return max(1, int(round(ja_chars * 0.75 + other_chars * 0.31)))


def _resolve_local_tokenizer_path(
    tokenizer_arg: Optional[str], wsl_distro: Optional[str]
) -> Optional[Path]:
    if not tokenizer_arg:
        return None
    expanded = os.path.expanduser(tokenizer_arg)
    p = Path(expanded)
    if p.is_file():
        return p
    if platform.system() == "Windows" and wsl_distro:
        wsl_tok = _normalize_wsl_path(tokenizer_arg)
        if wsl_tok.startswith("~/") or wsl_tok.startswith("/"):
            try:
                res = subprocess.run(
                    [
                        "wsl",
                        "-d",
                        wsl_distro,
                        "-e",
                        "bash",
                        "-lc",
                        f"readlink -f {_bash_path_expr(wsl_tok)}",
                    ],
                    capture_output=True,
                    text=True,
                    timeout=10,
                    check=False,
                )
                linux_path = res.stdout.strip()
                if res.returncode == 0 and linux_path.startswith("/"):
                    unc = Path(f"//wsl.localhost/{wsl_distro}{linux_path}")
                    if unc.is_file():
                        return unc
            except Exception:
                return None
    return None


# ---------------------------------------------------------------------------
# Text & Think-block utilities
# ---------------------------------------------------------------------------

def _is_ja_char(ch: str) -> bool:
    code = ord(ch)
    return (
        0x3040 <= code <= 0x309F  # Hiragana
        or 0x30A0 <= code <= 0x30FF  # Katakana
        or 0x4E00 <= code <= 0x9FFF  # CJK Unified Ideographs
        or 0x3400 <= code <= 0x4DBF  # CJK Extension A
        or 0x3000 <= code <= 0x303F  # CJK punctuation
        or 0xFF01 <= code <= 0xFF60  # Fullwidth ASCII/punctuation
    )


def strip_eos(text: str) -> str:
    return text.replace(EOS_TOKEN, "").strip()


def split_think_and_answer(raw: str) -> Tuple[Optional[str], str, bool]:
    """
    Returns (think_content_or_None, visible_answer, think_format_ok).
    `think_format_ok` requires properly paired `<|think|>...<|/think|>` with
    non-empty reasoning and non-empty final answer after `<|/think|>`.
    """
    cleaned = raw.replace(EOS_TOKEN, "")
    open_count = cleaned.count(THINK_OPEN)
    close_count = cleaned.count(THINK_CLOSE)

    if open_count == 0 and close_count == 0:
        return None, cleaned.strip(), False

    if open_count == 1 and close_count == 1:
        idx_open = cleaned.find(THINK_OPEN)
        idx_close = cleaned.find(THINK_CLOSE)
        if idx_open < idx_close:
            think_body = cleaned[idx_open + len(THINK_OPEN) : idx_close].strip()
            after = cleaned[idx_close + len(THINK_CLOSE) :].strip()
            before = cleaned[:idx_open].strip()
            visible = after if after else before
            format_ok = bool(think_body) and bool(after)
            return think_body, visible, format_ok

    # Malformed/nested tags: strip any closed spans for grading visible answer
    stripped = re.sub(
        re.escape(THINK_OPEN) + r".*?" + re.escape(THINK_CLOSE),
        "",
        cleaned,
        flags=re.DOTALL,
    )
    stripped = stripped.replace(THINK_OPEN, "").replace(THINK_CLOSE, "").strip()
    return None, stripped, False


# ---------------------------------------------------------------------------
# Suite 1 Grader: Rust Coding (`rustc` compile + hidden `#[test]` + C-leak)
# ---------------------------------------------------------------------------

C_LEAK_PATTERNS: Tuple[Tuple[str, re.Pattern[str]], ...] = (
    ("c_include", re.compile(r"(?m)^\s*#\s*include\s*[<\"][^>\"]+[>\"]")),
    ("c_printf_scanf", re.compile(r"\b(?:printf|fprintf|sprintf|scanf|sscanf)\s*\(")),
    ("c_int_main", re.compile(r"\bint\s+main\s*\(")),
    ("c_void_fn", re.compile(r"\bvoid\s+[A-Za-z_]\w*\s*\(")),
    ("cpp_cout", re.compile(r"\bstd::(?:cout|cin|cerr|endl)\b")),
    ("cpp_nullptr", re.compile(r"\bnullptr\b")),
    ("c_typedef_struct", re.compile(r"\btypedef\s+struct\b")),
    ("c_malloc_free", re.compile(r"\b(?:malloc|calloc|realloc|free)\s*\(")),
    ("py_def_leak", re.compile(r"(?m)^\s*def\s+[A-Za-z_]\w*\s*\([^)]*\)\s*(?:->\s*[^:]+)?\s*:")),
)


def detect_c_syntax_leaks(text: str) -> List[str]:
    found: List[str] = []
    for label, pat in C_LEAK_PATTERNS:
        if pat.search(text):
            found.append(label)
    return found


def _extract_brace_balanced_rust(text: str) -> str:
    """Fallback extractor for unfenced raw Rust code (`use`, `pub fn`, `fn`, `struct`, `impl`)."""
    lines = text.splitlines()
    start_pat = re.compile(
        r"^\s*(?:use\s+|pub\s+(?:fn|struct|enum|trait|type|const)\b|"
        r"(?:fn|struct|enum|trait|impl)\b|#\[)"
    )
    n = len(lines)
    i = 0
    chunks: List[str] = []
    while i < n:
        if not start_pat.match(lines[i]):
            i += 1
            continue
        # Single-line `use ...;` or attribute followed by item
        buf: List[str] = []
        depth = 0
        saw_open = False
        while i < n:
            line = lines[i]
            buf.append(line)
            if "{" in line or "}" in line:
                for ch in line:
                    if ch == "{":
                        depth += 1
                        saw_open = True
                    elif ch == "}":
                        depth -= 1
            i += 1
            stripped = line.strip()
            if not saw_open and stripped.endswith(";"):
                break
            if saw_open and depth <= 0:
                break
        chunks.append("\n".join(buf))
    return "\n\n".join(chunks).strip()


def extract_rust_code(raw_response: str) -> str:
    _, visible, _ = split_think_and_answer(raw_response)
    candidates = [visible]
    cleaned_raw = raw_response.replace(EOS_TOKEN, "")
    if cleaned_raw != visible:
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
            elif lang == "" and re.search(r"\b(?:pub\s+)?(?:fn|struct|impl)\b", body):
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


def _resolve_rustc(explicit_rustc: Optional[str]) -> str:
    if explicit_rustc:
        if _probe_rustc_ok(explicit_rustc):
            return explicit_rustc
        raise RuntimeError(f"Explicit --rustc '{explicit_rustc}' failed `--version` check")

    candidates: List[str] = []
    which_rustc = shutil.which("rustc")
    if which_rustc:
        candidates.append(which_rustc)

    cargo_rustc = Path.home() / ".cargo" / "bin" / ("rustc.exe" if platform.system() == "Windows" else "rustc")
    if cargo_rustc.is_file():
        candidates.append(str(cargo_rustc))

    toolchains_dir = Path.home() / ".rustup" / "toolchains"
    if toolchains_dir.is_dir():
        for tc in sorted(toolchains_dir.iterdir()):
            cand = tc / "bin" / "rustc"
            if cand.is_file():
                candidates.append(str(cand))

    # WSL2 interop fallback when Linux rustup has no default toolchain configured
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
        "No working rustc found (tried PATH, ~/.cargo/bin, ~/.rustup/toolchains, and WSL rustc.exe); "
        "pass --rustc <path> or configure a rustup toolchain."
    )


def _wsl_win_temp_base() -> Optional[str]:
    """Returns a Windows-drive temp directory accessible from WSL2 (for rustc.exe + MSVC link.exe)."""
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


def grade_rust_task(
    task: Dict[str, Any], raw_response: str, rustc_bin: str, compile_timeout: int = 15
) -> Dict[str, Any]:
    _, visible, think_ok = split_think_and_answer(raw_response)
    code = extract_rust_code(raw_response)
    leak_targets = code if code else visible
    leaks = detect_c_syntax_leaks(leak_targets)

    result: Dict[str, Any] = {
        "id": task["id"],
        "lang": task.get("lang", "en"),
        "topic": task.get("topic", ""),
        "code_extracted": bool(code),
        "compile_pass": False,
        "unit_test_pass": False,
        "c_syntax_leak": bool(leaks),
        "c_syntax_leak_reasons": leaks,
        "think_format_ok": think_ok,
        "compile_error": "",
        "test_error": "",
    }
    if not code:
        result["compile_error"] = "no_rust_code_extracted"
        return result

    use_wsl_win_exe = platform.system() != "Windows" and rustc_bin.lower().endswith(".exe")
    tmp_base = _wsl_win_temp_base() if use_wsl_win_exe else None
    is_exe_target = platform.system() == "Windows" or use_wsl_win_exe

    with tempfile.TemporaryDirectory(prefix="terspike_eval_rust_", dir=tmp_base) as tmpdir:
        tmp = Path(tmpdir)
        lib_src = tmp / "solution.rs"
        meta_out = tmp / "libsolution.rmeta"
        lib_src.write_text(code + "\n", encoding="utf-8")

        # 1) Compile check (`rustc --edition=2021 --crate-type lib --emit=metadata`)
        try:
            comp = subprocess.run(
                [
                    rustc_bin,
                    "--edition=2021",
                    "--crate-type",
                    "lib",
                    "--emit=metadata",
                    "-o",
                    _to_rustc_path(meta_out, use_wsl_win_exe),
                    _to_rustc_path(lib_src, use_wsl_win_exe),
                ],
                capture_output=True,
                text=True,
                timeout=compile_timeout,
                check=False,
            )
            if comp.returncode == 0:
                result["compile_pass"] = True
            else:
                result["compile_error"] = (comp.stderr or comp.stdout).strip()[:400]
        except subprocess.TimeoutExpired:
            result["compile_error"] = "rustc_compile_timeout"
            return result

        if not result["compile_pass"]:
            return result

        # 2) Hidden unit tests (`rustc --edition=2021 --test` + execute)
        test_body = task["test_code"]
        indented_tests = "\n".join("        " + ln for ln in test_body.splitlines())
        harness_src = (
            f"{code}\n\n"
            "#[cfg(test)]\n"
            "mod __eval_hidden_tests {\n"
            "    use super::*;\n"
            "    #[test]\n"
            "    fn __eval_run() {\n"
            f"{indented_tests}\n"
            "    }\n"
            "}\n"
        )
        test_rs = tmp / "solution_test.rs"
        test_bin = tmp / ("solution_test.exe" if is_exe_target else "solution_test")
        test_rs.write_text(harness_src, encoding="utf-8")

        try:
            t_comp = subprocess.run(
                [
                    rustc_bin,
                    "--edition=2021",
                    "--test",
                    "-o",
                    _to_rustc_path(test_bin, use_wsl_win_exe),
                    _to_rustc_path(test_rs, use_wsl_win_exe),
                ],
                capture_output=True,
                text=True,
                timeout=compile_timeout,
                check=False,
            )
            if t_comp.returncode != 0:
                result["test_error"] = (t_comp.stderr or t_comp.stdout).strip()[:400]
                return result
        except subprocess.TimeoutExpired:
            result["test_error"] = "rustc_test_compile_timeout"
            return result

        try:
            t_run = subprocess.run(
                [str(test_bin), "--nocapture"],
                capture_output=True,
                text=True,
                timeout=5,
                check=False,
            )
            if t_run.returncode == 0:
                result["unit_test_pass"] = True
            else:
                result["test_error"] = (t_run.stdout + "\n" + t_run.stderr).strip()[:400]
        except subprocess.TimeoutExpired:
            result["test_error"] = "unit_test_runtime_timeout"

    return result


# ---------------------------------------------------------------------------
# Suite 2 Grader: JA/EN Math & Logic CoT
# ---------------------------------------------------------------------------

_NUM_PAT = r"-?\d[\d,]*(?:\.\d+)?"
_EXPLICIT_NUM_PATTERNS = (
    re.compile(rf"####\s*({_NUM_PAT})"),
    re.compile(rf"(?:最終的な)?(?:答え|解答|回答|合計|おつり|金額|距離|年齢|結果)\s*[:：は=]\s*\$?({_NUM_PAT})"),
    re.compile(rf"(?:final\s+answer|answer|result|total|change|value\s+of\s+x)\s*(?:is|=|:)\s*\$?({_NUM_PAT})", re.IGNORECASE),
    re.compile(rf"\\boxed\{{\s*({_NUM_PAT})\s*\}}"),
    re.compile(rf"=\s*\$?({_NUM_PAT})\s*(?:円|km|歳|分|時間|個|人|m|meters?|miles?|dollars?)?\s*[。.!！]?$", re.MULTILINE | re.IGNORECASE),
)
_ANY_NUM_RE = re.compile(_NUM_PAT)


def extract_numeric_answer(visible_answer: str) -> Optional[float]:
    if not visible_answer:
        return None
    for pat in _EXPLICIT_NUM_PATTERNS:
        matches = pat.findall(visible_answer)
        if matches:
            try:
                return float(matches[-1].replace(",", ""))
            except ValueError:
                pass
    all_nums = _ANY_NUM_RE.findall(visible_answer)
    if all_nums:
        try:
            return float(all_nums[-1].replace(",", ""))
        except ValueError:
            return None
    return None


def extract_bool_answer(visible_answer: str) -> Optional[bool]:
    if not visible_answer:
        return None
    text = visible_answer.strip()
    lower = text.lower()

    # Check explicit negative phrases FIRST so "正しくない" / "not true" is never misread as True!
    neg_patterns = (
        r"いいえ",
        r"正しくない",
        r"正しくありません",
        r"誤り",
        r"間違い",
        r"偽",
        r"\bfalse\b",
        r"\bnot\s+true\b",
        r"\bincorrect\b",
        r"\bno\b",
    )
    pos_patterns = (
        r"はい",
        r"正しい",
        r"正解",
        r"真",
        r"\btrue\b",
        r"\bcorrect\b",
        r"\byes\b",
    )

    # Check first line / last line / full visible answer
    # Prefer the earliest explicit leading answer ("はい、..." / "いいえ、..." / "True" / "False")
    first_neg: Optional[int] = None
    for pat in neg_patterns:
        m = re.search(pat, lower)
        if m is not None:
            first_neg = m.start() if first_neg is None else min(first_neg, m.start())

    first_pos: Optional[int] = None
    for pat in pos_patterns:
        m = re.search(pat, lower)
        if m is not None:
            # Guard against "正しくない" matching "正しい" (already disjoint because しい vs しくない)
            # Guard against "not true" matching "true":
            if pat == r"\btrue\b" and re.search(r"\bnot\s+true\b", lower[max(0, m.start() - 6) : m.end()]):
                continue
            first_pos = m.start() if first_pos is None else min(first_pos, m.start())

    if first_neg is not None and first_pos is None:
        return False
    if first_pos is not None and first_neg is None:
        return True
    if first_neg is not None and first_pos is not None:
        return first_pos < first_neg
    return None


def grade_math_logic_task(task: Dict[str, Any], raw_response: str) -> Dict[str, Any]:
    _, visible, think_ok = split_think_and_answer(raw_response)
    answer_type = task["answer_type"]
    expected = task["expected"]
    extracted: Any = None
    correct = False

    if answer_type == "number":
        exp_val = float(str(expected).replace(",", ""))
        ext_val = extract_numeric_answer(visible)
        extracted = ext_val
        if ext_val is not None:
            correct = math.isclose(ext_val, exp_val, rel_tol=1e-6, abs_tol=1e-6)
    elif answer_type == "bool":
        exp_bool = bool(expected)
        ext_bool = extract_bool_answer(visible)
        extracted = ext_bool
        correct = ext_bool is exp_bool

    return {
        "id": task["id"],
        "lang": task.get("lang", "en"),
        "answer_type": answer_type,
        "expected": expected,
        "extracted": extracted,
        "correct": correct,
        "think_format_ok": think_ok,
    }


# ---------------------------------------------------------------------------
# Suite 3 Grader: Natural Japanese Fluency / Repetition / Non-List-Drift
# ---------------------------------------------------------------------------

WIKI_BOILERPLATE_RE = re.compile(
    r"(?:^|\n)\s*==+\s*[^=\n]+==+|参考文献|関連項目|外部リンク|脚注|出典|カテゴリ[:：]|ウィキペディア|Wikipedia"
)
LIST_LINE_RE = re.compile(
    r"^\s*(?:[-*・•●▪◆◇■□]|\d{4}年|\d+[\.\)．、]|第\d+|[①-⑳])\s*"
)


def _ngram_distinct_ratio(text: str, n: int) -> float:
    compact = re.sub(r"\s+", "", text)
    if len(compact) < n:
        return 1.0
    grams = [compact[i : i + n] for i in range(len(compact) - n + 1)]
    return len(set(grams)) / len(grams)


def _has_repetition_loop(text: str) -> Tuple[bool, str]:
    compact = re.sub(r"\s+", "", text)
    if len(compact) < 30:
        return False, ""
    # 1) Consecutive repeated chunk >= 10 chars appearing >= 3 times in a row
    if re.search(r"(.{10,80}?)\1{2,}", compact):
        return True, "consecutive_phrase_loop"
    # 2) Short chunk (4..9 chars) repeated >= 5 times consecutively
    if re.search(r"(.{4,9}?)\1{4,}", compact):
        return True, "consecutive_short_loop"
    # 3) Global n-gram collapse
    if len(compact) >= 50:
        d6 = _ngram_distinct_ratio(compact, 6)
        d4 = _ngram_distinct_ratio(compact, 4)
        if d6 < 0.65:
            return True, f"low_distinct_6gram({d6:.2f})"
        if d4 < 0.50:
            return True, f"low_distinct_4gram({d4:.2f})"
    return False, ""


def _detect_list_drift(text: str) -> Tuple[bool, str]:
    if not text.strip():
        return True, "empty_response"
    if WIKI_BOILERPLATE_RE.search(text):
        return True, "wiki_boilerplate_header"
    lines = [ln.strip() for ln in text.splitlines() if ln.strip()]
    if len(lines) >= 4:
        list_lines = sum(1 for ln in lines if LIST_LINE_RE.match(ln))
        if list_lines / len(lines) > 0.50:
            return True, f"excessive_list_lines({list_lines}/{len(lines)})"
    # Detect bare comma-enumerated encyclopedia dump with no Japanese sentence endings
    comma_count = text.count("、") + text.count("・")
    has_sentence_end = bool(re.search(r"[。！？]|です|ます|だ。|である", text))
    if comma_count >= 8 and not has_sentence_end:
        return True, "bare_enumeration_without_sentences"
    return False, ""


def grade_ja_fluency_task(
    task: Dict[str, Any], raw_response: str, stopped_on_eos: bool
) -> Dict[str, Any]:
    _, visible, think_ok = split_think_and_answer(raw_response)
    non_ws = [ch for ch in visible if not ch.isspace()]
    char_len = len(non_ws)
    ja_chars = sum(1 for ch in non_ws if _is_ja_char(ch))
    ja_ratio = (ja_chars / char_len) if char_len > 0 else 0.0

    d4 = _ngram_distinct_ratio(visible, 4)
    d6 = _ngram_distinct_ratio(visible, 6)
    has_loop, loop_reason = _has_repetition_loop(visible)
    has_list_drift, drift_reason = _detect_list_drift(visible)
    has_sentence_end = bool(re.search(r"[。！？]|です|ます", visible))

    fluency_pass = (
        char_len >= 40
        and ja_ratio >= 0.50
        and (not has_loop)
        and (not has_list_drift)
        and has_sentence_end
    )

    return {
        "id": task["id"],
        "topic": task.get("topic", ""),
        "char_len": char_len,
        "ja_char_ratio": round(ja_ratio, 4),
        "ngram_distinct_4": round(d4, 4),
        "ngram_distinct_6": round(d6, 4),
        "loop_free": not has_loop,
        "loop_reason": loop_reason,
        "stopped_on_eos": bool(stopped_on_eos),
        "non_list_drift": not has_list_drift,
        "list_drift_reason": drift_reason,
        "think_format_ok": think_ok,
        "fluency_pass": fluency_pass,
    }


# ---------------------------------------------------------------------------
# Suite 4 Grader: Anchored-Decay Distant Recall (~100 / ~250 / ~450 tok)
# ---------------------------------------------------------------------------

def build_distant_recall_prompt(task: Dict[str, Any]) -> str:
    if "prompt" in task and task["prompt"]:
        return str(task["prompt"])
    sep = "" if task.get("lang") == "ja" else " "
    return f"{task['needle']}{sep}{task['distractor']}{sep}{task['question']}"


def _contains_exact_answer(text: str, expected: str) -> bool:
    if not text or not expected:
        return False
    # For pure ASCII alphanumeric / dashed codes or numbers, enforce token boundary
    if re.fullmatch(r"[A-Za-z0-9._-]+", expected):
        pat = re.compile(
            r"(?<![A-Za-z0-9])" + re.escape(expected) + r"(?![A-Za-z0-9])",
            re.IGNORECASE,
        )
        return bool(pat.search(text))
    return expected.lower() in text.lower()


def grade_distant_recall_task(
    task: Dict[str, Any], raw_response: str, tok_counter: LiteBpeCounter
) -> Dict[str, Any]:
    _, visible, think_ok = split_think_and_answer(raw_response)
    expected_list = task["expected_answers"]
    matched_answer: Optional[str] = None
    for cand in expected_list:
        if _contains_exact_answer(visible, cand):
            matched_answer = cand
            break

    distractor_text = task.get("distractor", "")
    distractor_tokens = tok_counter.count_tokens(distractor_text)

    return {
        "id": task["id"],
        "lang": task.get("lang", "en"),
        "distance_bucket": int(task["distance_bucket"]),
        "distractor_tokens": distractor_tokens,
        "distractor_tokens_exact": tok_counter.exact,
        "expected_answers": expected_list,
        "matched_answer": matched_answer,
        "recall_pass": matched_answer is not None,
        "think_format_ok": think_ok,
    }


# ---------------------------------------------------------------------------
# Generation Backends (`MockBackend`, `SnnCliChatBackend`, `SnnCliGenerateBackend`)
# ---------------------------------------------------------------------------

@dataclass
class GenerationResult:
    raw_text: str
    stopped_on_eos: bool
    elapsed_s: float
    gen_tokens_est: int = 0
    metrics: Dict[str, Any] = field(default_factory=dict)


class BaseBackend:
    name: str = "base"

    def generate(self, task: Dict[str, Any], prompt: str) -> GenerationResult:
        raise NotImplementedError

    def close(self) -> None:
        pass


class MockBackend(BaseBackend):
    name = "mock"

    def __init__(self, tok_counter: LiteBpeCounter) -> None:
        self._tok = tok_counter

    def generate(self, task: Dict[str, Any], prompt: str) -> GenerationResult:
        t0 = time.perf_counter()
        raw = str(task.get("mock_response", ""))
        stopped = EOS_TOKEN in raw
        gen_toks = self._tok.count_tokens(strip_eos(raw))
        return GenerationResult(
            raw_text=raw,
            stopped_on_eos=stopped,
            elapsed_s=time.perf_counter() - t0,
            gen_tokens_est=gen_toks,
        )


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


def _resolve_snn_cli(explicit_cli: Optional[str], wsl_distro: Optional[str]) -> str:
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
    raise FileNotFoundError(
        "snn-cli binary not found; pass --snn-cli <path> explicitly"
    )


def _normalize_wsl_path(path_str: str) -> str:
    """Normalizes a path destined for WSL2 (handles PowerShell's `~` expansion and Windows drive paths)."""
    if path_str.startswith("~/") or path_str.startswith("/"):
        return path_str
    if platform.system() == "Windows":
        win_home = os.path.expanduser("~").replace("\\", "/").rstrip("/")
        norm = path_str.replace("\\", "/")
        if norm.lower().startswith(win_home.lower() + "/") and not Path(path_str).exists():
            # PowerShell expanded `~/...` to `C:\Users\<user>/...`; map back to WSL `$HOME/...`
            return "~/" + norm[len(win_home) + 1 :]
        m = re.match(r"^([A-Za-z]):/(.*)$", norm)
        if m:
            return f"/mnt/{m.group(1).lower()}/{m.group(2)}"
    return path_str


def _bash_path_expr(path_str: str) -> str:
    """Quotes a POSIX path for bash while allowing leading `~/` expansion."""
    norm = _normalize_wsl_path(path_str)
    if norm.startswith("~/"):
        return '"$HOME"/' + shlex.quote(norm[2:])
    return shlex.quote(norm)


def _build_snn_cli_cmd(
    snn_cli: str,
    cli_args: List[str],
    wsl_distro: Optional[str],
    packed_gpu: bool,
) -> Tuple[List[str], Dict[str, str]]:
    env = os.environ.copy()
    if wsl_distro:
        env_prefix_parts: List[str] = []
        if packed_gpu:
            env_prefix_parts.append(
                'export CUDA_PATH=/opt/cuda CUDARC_CUDA_VERSION=13040 '
                'LD_LIBRARY_PATH="/usr/lib/wsl/lib:/opt/cuda/lib64:${LD_LIBRARY_PATH:-}";'
            )
        else:
            env_prefix_parts.append('export CUDA_VISIBLE_DEVICES="";')

        quoted_args: List[str] = []
        i = 0
        while i < len(cli_args):
            arg = cli_args[i]
            quoted_args.append(shlex.quote(arg))
            if arg in ("--load-packed", "--tokenizer", "--ckpt-dir") and i + 1 < len(cli_args):
                quoted_args.append(_bash_path_expr(cli_args[i + 1]))
                i += 2
            else:
                i += 1

        bash_cmd = (
            " ".join(env_prefix_parts)
            + " exec "
            + _bash_path_expr(snn_cli)
            + " "
            + " ".join(quoted_args)
        )
        return ["wsl", "-d", wsl_distro, "-e", "bash", "-lc", bash_cmd], env

    # Native Linux / WSL2 / Windows execution
    resolved_cli = os.path.expanduser(snn_cli)
    resolved_args: List[str] = []
    i = 0
    while i < len(cli_args):
        arg = cli_args[i]
        resolved_args.append(arg)
        if arg in ("--load-packed", "--tokenizer", "--ckpt-dir") and i + 1 < len(cli_args):
            resolved_args.append(os.path.expanduser(cli_args[i + 1]))
            i += 2
        else:
            i += 1

    if packed_gpu:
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


class SnnCliChatBackend(BaseBackend):
    """Persistent `snn-cli --chat` worker that loads `.snnp` once and `/reset`s O(1) state per task."""

    def __init__(
        self,
        snn_cli: str,
        load_packed: str,
        tokenizer: Optional[str],
        wsl_distro: Optional[str],
        packed_gpu: bool,
        max_tokens: int,
        temperature: float,
        rep_penalty: float,
        top_k: int,
        seed: int,
        timeout_s: int,
        tok_counter: LiteBpeCounter,
    ) -> None:
        self.name = f"snn-cli --chat ({'gpu' if packed_gpu else 'cpu'})"
        self._max_tokens = max_tokens
        self._timeout_s = timeout_s
        self._tok = tok_counter
        self.header_line = ""

        cli_args = [
            "--chat",
            "--load-packed",
            load_packed,
            "--max-tokens",
            str(max_tokens),
            "--temperature",
            str(temperature),
            "--rep-penalty",
            str(rep_penalty),
            "--top-k",
            str(top_k),
            "--seed",
            str(seed),
            "--show-think=true",
            "--stop-on-eos=true",
        ]
        if tokenizer:
            cli_args.extend(["--tokenizer", tokenizer])
        if packed_gpu:
            cli_args.append("--packed-gpu")

        cmd, env = _build_snn_cli_cmd(snn_cli, cli_args, wsl_distro, packed_gpu)
        self._proc = subprocess.Popen(
            cmd,
            stdin=subprocess.PIPE,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            text=True,
            encoding="utf-8",
            errors="replace",
            bufsize=1,
            env=env,
        )
        # Read startup banner line (`snn-cli chat | ...`)
        banner = self._readline_with_timeout(timeout_s=max(60, timeout_s))
        if banner is None:
            err = self._drain_stderr()
            raise RuntimeError(f"snn-cli --chat exited before banner. stderr:\n{err}")
        self.header_line = banner.strip()

    def _drain_stderr(self) -> str:
        if self._proc.stderr is None:
            return ""
        try:
            return self._proc.stderr.read().strip()
        except Exception:
            return ""

    def _readline_with_timeout(self, timeout_s: float) -> Optional[str]:
        assert self._proc.stdout is not None
        out_box: List[Optional[str]] = []

        def _reader() -> None:
            try:
                line = self._proc.stdout.readline()  # type: ignore[union-attr]
                out_box.append(line if line != "" else None)
            except Exception:
                out_box.append(None)

        th = threading.Thread(target=_reader, daemon=True)
        th.start()
        th.join(timeout_s)
        if th.is_alive():
            raise TimeoutError(f"snn-cli --chat timed out after {timeout_s}s waiting for output")
        return out_box[0] if out_box else None

    def generate(self, task: Dict[str, Any], prompt: str) -> GenerationResult:
        assert self._proc.stdin is not None
        single_line_prompt = " ".join(prompt.splitlines()).strip()
        t0 = time.perf_counter()
        self._proc.stdin.write(single_line_prompt + "\n/reset\n")
        self._proc.stdin.flush()

        lines: List[str] = []
        state_bytes: Optional[int] = None
        deadline = time.perf_counter() + self._timeout_s
        while True:
            rem = max(0.5, deadline - time.perf_counter())
            line = self._readline_with_timeout(rem)
            if line is None:
                err = self._drain_stderr()
                raise RuntimeError(
                    f"snn-cli --chat terminated unexpectedly during task '{task['id']}'. stderr:\n{err}"
                )
            m_reset = STATE_RESET_RE.match(line)
            if m_reset:
                state_bytes = int(m_reset.group(1))
                break
            lines.append(line)

        elapsed = time.perf_counter() - t0
        joined = "".join(lines).rstrip("\r\n")
        if joined.startswith("Assistant> "):
            response = joined[len("Assistant> ") :]
        elif joined.startswith("Assistant>"):
            response = joined[len("Assistant>") :].lstrip(" ")
        else:
            response = joined

        gen_toks = self._tok.count_tokens(response)
        # In `--chat --stop-on-eos=true`, `<|eos|>` is consumed and breaks early before `max_tokens`.
        stopped_on_eos = (EOS_TOKEN in response) or (gen_toks < self._max_tokens)
        metrics: Dict[str, Any] = {}
        if state_bytes is not None:
            metrics["state_o1_bytes"] = state_bytes
        return GenerationResult(
            raw_text=response,
            stopped_on_eos=stopped_on_eos,
            elapsed_s=elapsed,
            gen_tokens_est=gen_toks,
            metrics=metrics,
        )

    def close(self) -> None:
        if self._proc.poll() is None:
            try:
                if self._proc.stdin is not None:
                    self._proc.stdin.write("/quit\n")
                    self._proc.stdin.flush()
                    self._proc.stdin.close()
            except Exception:
                pass
            try:
                self._proc.wait(timeout=10)
            except subprocess.TimeoutExpired:
                self._proc.kill()


class SnnCliGenerateBackend(BaseBackend):
    """Per-task `snn-cli --generate` invocation capturing `fire`, `eff_ops`, and `tok/s`."""

    def __init__(
        self,
        snn_cli: str,
        load_packed: str,
        tokenizer: Optional[str],
        wsl_distro: Optional[str],
        packed_gpu: bool,
        max_tokens: int,
        temperature: float,
        rep_penalty: float,
        top_k: int,
        seed: int,
        timeout_s: int,
        tok_counter: LiteBpeCounter,
    ) -> None:
        self.name = f"snn-cli --generate ({'gpu' if packed_gpu else 'cpu'})"
        self._snn_cli = snn_cli
        self._load_packed = load_packed
        self._tokenizer = tokenizer
        self._wsl_distro = wsl_distro
        self._packed_gpu = packed_gpu
        self._max_tokens = max_tokens
        self._temperature = temperature
        self._rep_penalty = rep_penalty
        self._top_k = top_k
        self._seed = seed
        self._timeout_s = timeout_s
        self._tok = tok_counter

    def generate(self, task: Dict[str, Any], prompt: str) -> GenerationResult:
        formatted_prompt = f"<|bos|><|user|>\n{prompt}\n<|assistant|>\n"
        cli_args = [
            "--generate",
            "--load-packed",
            self._load_packed,
            "--prompt",
            formatted_prompt,
            "--max-tokens",
            str(self._max_tokens),
            "--temperature",
            str(self._temperature),
            "--rep-penalty",
            str(self._rep_penalty),
            "--top-k",
            str(self._top_k),
            "--seed",
            str(self._seed),
            "--stop-on-eos=true",
        ]
        if self._tokenizer:
            cli_args.extend(["--tokenizer", self._tokenizer])
        if self._packed_gpu:
            cli_args.append("--packed-gpu")

        cmd, env = _build_snn_cli_cmd(
            self._snn_cli, cli_args, self._wsl_distro, self._packed_gpu
        )
        t0 = time.perf_counter()
        proc = subprocess.run(
            cmd,
            capture_output=True,
            text=True,
            encoding="utf-8",
            errors="replace",
            timeout=self._timeout_s,
            env=env,
            check=False,
        )
        elapsed = time.perf_counter() - t0
        if proc.returncode != 0:
            raise RuntimeError(
                f"snn-cli --generate failed (rc={proc.returncode}) on task '{task['id']}':\n{proc.stderr}"
            )

        stdout = proc.stdout
        metrics: Dict[str, Any] = {}
        m_hdr = GEN_HEADER_RE.search(stdout)
        if m_hdr:
            metrics = {
                "fire_pct": float(m_hdr.group(1)),
                "sparsity_pct": float(m_hdr.group(2)),
                "w_zero_pct": float(m_hdr.group(3)),
                "eff_ops_pct": float(m_hdr.group(4)),
                "tok_s": float(m_hdr.group(5)),
            }

        marker = "--- output ---\n"
        idx = stdout.find(marker)
        full_text = stdout[idx + len(marker) :].rstrip("\r\n") if idx != -1 else stdout.strip()

        # Strip echoed prompt prefix
        if full_text.startswith(formatted_prompt):
            response = full_text[len(formatted_prompt) :]
        else:
            assist_tag = "<|assistant|>\n"
            a_idx = full_text.find(assist_tag)
            response = full_text[a_idx + len(assist_tag) :] if a_idx != -1 else full_text

        gen_toks = self._tok.count_tokens(response)
        stopped_on_eos = (EOS_TOKEN in response) or (gen_toks < self._max_tokens)
        return GenerationResult(
            raw_text=response,
            stopped_on_eos=stopped_on_eos,
            elapsed_s=elapsed,
            gen_tokens_est=gen_toks,
            metrics=metrics,
        )


# ---------------------------------------------------------------------------
# Aggregation & Markdown / JSON Reporting
# ---------------------------------------------------------------------------

def _safe_rate(num: int, den: int) -> Optional[float]:
    return (num / den) if den > 0 else None


def _fmt_pct(val: Optional[float], count: Optional[Tuple[int, int]] = None) -> str:
    if val is None:
        return "N/A"
    pct = f"{val * 100.0:.1f}%"
    if count is not None:
        return f"{pct} ({count[0]}/{count[1]})"
    return pct


def aggregate_report(
    meta: Dict[str, Any], suite_results: Dict[str, List[Dict[str, Any]]]
) -> Dict[str, Any]:
    summary: Dict[str, Any] = {}

    # Suite 1: Rust Coding
    rust_rows = suite_results.get("rust_coding", [])
    rn = len(rust_rows)
    r_extracted = sum(1 for r in rust_rows if r["code_extracted"])
    r_compile = sum(1 for r in rust_rows if r["compile_pass"])
    r_tests = sum(1 for r in rust_rows if r["unit_test_pass"])
    r_leaks = sum(1 for r in rust_rows if r["c_syntax_leak"])
    summary["rust_coding"] = {
        "n": rn,
        "code_extracted": r_extracted,
        "code_extracted_rate": _safe_rate(r_extracted, rn),
        "compile_pass": r_compile,
        "compile_pass_rate": _safe_rate(r_compile, rn),
        "unit_test_pass": r_tests,
        "unit_test_pass_rate": _safe_rate(r_tests, rn),
        "c_syntax_leak": r_leaks,
        "c_syntax_leak_rate": _safe_rate(r_leaks, rn),
    }

    # Suite 2: Math & Logic CoT
    math_rows = suite_results.get("math_logic", [])
    mn = len(math_rows)
    m_ok = sum(1 for r in math_rows if r["correct"])
    m_ja = [r for r in math_rows if r["lang"] == "ja"]
    m_en = [r for r in math_rows if r["lang"] == "en"]
    m_ja_ok = sum(1 for r in m_ja if r["correct"])
    m_en_ok = sum(1 for r in m_en if r["correct"])
    m_think = sum(1 for r in math_rows if r["think_format_ok"])
    summary["math_logic"] = {
        "n": mn,
        "correct": m_ok,
        "overall_accuracy": _safe_rate(m_ok, mn),
        "ja_n": len(m_ja),
        "ja_correct": m_ja_ok,
        "ja_accuracy": _safe_rate(m_ja_ok, len(m_ja)),
        "en_n": len(m_en),
        "en_correct": m_en_ok,
        "en_accuracy": _safe_rate(m_en_ok, len(m_en)),
        "think_format_ok": m_think,
        "think_format_rate": _safe_rate(m_think, mn),
    }

    # Suite 3: Japanese Natural Fluency
    ja_rows = suite_results.get("ja_fluency", [])
    jn = len(ja_rows)
    j_ja_ratio = (
        sum(r["ja_char_ratio"] for r in ja_rows) / jn if jn > 0 else None
    )
    j_d4 = sum(r["ngram_distinct_4"] for r in ja_rows) / jn if jn > 0 else None
    j_loop_free = sum(1 for r in ja_rows if r["loop_free"])
    j_eos = sum(1 for r in ja_rows if r["stopped_on_eos"])
    j_non_list = sum(1 for r in ja_rows if r["non_list_drift"])
    j_pass = sum(1 for r in ja_rows if r["fluency_pass"])
    summary["ja_fluency"] = {
        "n": jn,
        "avg_ja_char_ratio": round(j_ja_ratio, 4) if j_ja_ratio is not None else None,
        "avg_ngram_distinct_4": round(j_d4, 4) if j_d4 is not None else None,
        "loop_free": j_loop_free,
        "loop_free_rate": _safe_rate(j_loop_free, jn),
        "clean_eos": j_eos,
        "clean_eos_rate": _safe_rate(j_eos, jn),
        "non_list_drift": j_non_list,
        "non_list_drift_rate": _safe_rate(j_non_list, jn),
        "fluency_pass": j_pass,
        "fluency_pass_rate": _safe_rate(j_pass, jn),
    }

    # Suite 4: Distant Recall
    rec_rows = suite_results.get("distant_recall", [])
    dn = len(rec_rows)
    d_ok = sum(1 for r in rec_rows if r["recall_pass"])
    buckets: Dict[str, Any] = {}
    for b in (100, 250, 450):
        b_rows = [r for r in rec_rows if r["distance_bucket"] == b]
        b_ok = sum(1 for r in b_rows if r["recall_pass"])
        avg_tok = (
            round(sum(r["distractor_tokens"] for r in b_rows) / len(b_rows), 1)
            if b_rows
            else None
        )
        buckets[str(b)] = {
            "n": len(b_rows),
            "recall_pass": b_ok,
            "recall_rate": _safe_rate(b_ok, len(b_rows)),
            "avg_distractor_tokens": avg_tok,
        }
    summary["distant_recall"] = {
        "n": dn,
        "recall_pass": d_ok,
        "overall_recall_rate": _safe_rate(d_ok, dn),
        "buckets": buckets,
    }

    return {
        "metadata": meta,
        "summary": summary,
        "results": suite_results,
    }


def render_markdown_report(report: Dict[str, Any]) -> str:
    meta = report["metadata"]
    s = report["summary"]
    r1 = s["rust_coding"]
    r2 = s["math_logic"]
    r3 = s["ja_fluency"]
    r4 = s["distant_recall"]
    b100 = r4["buckets"]["100"]
    b250 = r4["buckets"]["250"]
    b450 = r4["buckets"]["450"]

    lines: List[str] = [
        "# TerSpike v2 Automated Evaluation Benchmark Report",
        "",
        f"- **Timestamp (UTC)**: `{meta['timestamp_utc']}`",
        f"- **Backend**: `{meta['backend']}`",
        f"- **Model**: `{meta.get('model_path') or 'mock'}`",
        f"- **Tokenizer**: `{meta.get('tokenizer_path') or 'none'}` (`bpe_exact={meta.get('tokenizer_exact_bpe')}`)",
        f"- **Decoding**: `max_tokens={meta['max_tokens']}`, `temperature={meta['temperature']}`, `rep_penalty={meta['rep_penalty']}`, `top_k={meta['top_k']}`, `seed={meta['seed']}`",
        f"- **Total Tasks**: `{meta['total_tasks']}` | **Elapsed**: `{meta['total_elapsed_s']:.2f}s`",
        "",
        "## Headline Scorecard",
        "",
        "| Suite | Primary Metric | Score | Secondary Metrics |",
        "| :--- | :--- | ---: | :--- |",
        (
            f"| **1. Rust Coding (`rustc`)** | Unit Test Pass Rate | "
            f"**{_fmt_pct(r1['unit_test_pass_rate'], (r1['unit_test_pass'], r1['n']))}** | "
            f"Compile: {_fmt_pct(r1['compile_pass_rate'], (r1['compile_pass'], r1['n']))}, "
            f"Extracted: {_fmt_pct(r1['code_extracted_rate'])}, "
            f"C-Leak: {_fmt_pct(r1['c_syntax_leak_rate'], (r1['c_syntax_leak'], r1['n']))} |"
        ),
        (
            f"| **2. Math & Logic CoT (JA/EN)** | Exact Accuracy | "
            f"**{_fmt_pct(r2['overall_accuracy'], (r2['correct'], r2['n']))}** | "
            f"JA: {_fmt_pct(r2['ja_accuracy'], (r2['ja_correct'], r2['ja_n']))}, "
            f"EN: {_fmt_pct(r2['en_accuracy'], (r2['en_correct'], r2['en_n']))}, "
            f"`<\\|think\\|>` Format: {_fmt_pct(r2['think_format_rate'], (r2['think_format_ok'], r2['n']))} |"
        ),
        (
            f"| **3. Japanese Natural Fluency** | Fluency Pass Rate | "
            f"**{_fmt_pct(r3['fluency_pass_rate'], (r3['fluency_pass'], r3['n']))}** | "
            f"JA Ratio: {_fmt_pct(r3['avg_ja_char_ratio'])}, "
            f"Loop-Free: {_fmt_pct(r3['loop_free_rate'], (r3['loop_free'], r3['n']))}, "
            f"Clean EOS: {_fmt_pct(r3['clean_eos_rate'], (r3['clean_eos'], r3['n']))}, "
            f"Non-List-Drift: {_fmt_pct(r3['non_list_drift_rate'], (r3['non_list_drift'], r3['n']))} |"
        ),
        (
            f"| **4. Distant Recall (`--anchored-decay`)** | Overall Exact Recall | "
            f"**{_fmt_pct(r4['overall_recall_rate'], (r4['recall_pass'], r4['n']))}** | "
            f"~100t: {_fmt_pct(b100['recall_rate'], (b100['recall_pass'], b100['n']))}, "
            f"~250t: {_fmt_pct(b250['recall_rate'], (b250['recall_pass'], b250['n']))}, "
            f"~450t: {_fmt_pct(b450['recall_rate'], (b450['recall_pass'], b450['n']))} |"
        ),
        "",
        "## Suite 4 — Distant Recall by Distance Bucket",
        "",
        "| Distance Bucket | Avg Distractor Tokens | Exact Recall |",
        "| ---: | ---: | ---: |",
    ]
    for label, b in (("~100 tok", b100), ("~250 tok", b250), ("~450 tok", b450)):
        avg_t = f"{b['avg_distractor_tokens']:.1f}" if b["avg_distractor_tokens"] is not None else "N/A"
        lines.append(
            f"| {label} | {avg_t} | {_fmt_pct(b['recall_rate'], (b['recall_pass'], b['n']))} |"
        )

    # Compact per-task breakdown for failures / diagnostics
    failures: List[str] = []
    for row in report["results"].get("rust_coding", []):
        if not row["unit_test_pass"]:
            reason = row["compile_error"] or row["test_error"] or "failed"
            reason = reason.splitlines()[0][:120]
            failures.append(
                f"- `[rust_coding]` `{row['id']}`: compile={row['compile_pass']}, test={row['unit_test_pass']}, c_leak={row['c_syntax_leak']} ({reason})"
            )
    for row in report["results"].get("math_logic", []):
        if not row["correct"]:
            failures.append(
                f"- `[math_logic]` `{row['id']}`: expected=`{row['expected']}`, extracted=`{row['extracted']}`, think_ok={row['think_format_ok']}"
            )
    for row in report["results"].get("ja_fluency", []):
        if not row["fluency_pass"]:
            failures.append(
                f"- `[ja_fluency]` `{row['id']}`: ja_ratio={row['ja_char_ratio']:.2f}, loop_free={row['loop_free']}({row['loop_reason']}), non_list={row['non_list_drift']}({row['list_drift_reason']}), eos={row['stopped_on_eos']}"
            )
    for row in report["results"].get("distant_recall", []):
        if not row["recall_pass"]:
            failures.append(
                f"- `[distant_recall]` `{row['id']}` ({row['distance_bucket']}t): expected={row['expected_answers']}"
            )

    lines.append("")
    if failures:
        lines.append("## Task Diagnostics (Non-Passing Items)")
        lines.append("")
        lines.extend(failures)
    else:
        lines.append("## Task Diagnostics")
        lines.append("")
        lines.append("All evaluated tasks passed.")
    lines.append("")
    return "\n".join(lines)


# ---------------------------------------------------------------------------
# Built-in Self-Test (Positive + Negative Grader Verification)
# ---------------------------------------------------------------------------

def run_self_test(rustc_bin: str) -> int:
    tok = LiteBpeCounter(None)

    # 1. Rust coder: pass, compile fail, unit test fail, C-syntax leak
    sample_task = {
        "id": "st_rust",
        "lang": "en",
        "topic": "add",
        "test_code": "assert_eq!(add(2, 3), 5); assert_eq!(add(-1, 1), 0);",
    }
    r_ok = grade_rust_task(
        sample_task,
        "<|think|>simple<|/think|>\n```rust\npub fn add(a: i32, b: i32) -> i32 { a + b }\n```",
        rustc_bin,
    )
    assert r_ok["compile_pass"] and r_ok["unit_test_pass"] and not r_ok["c_syntax_leak"], r_ok

    r_raw = grade_rust_task(
        sample_task, "pub fn add(a: i32, b: i32) -> i32 {\n    a + b\n}\n", rustc_bin
    )
    assert r_raw["compile_pass"] and r_raw["unit_test_pass"], r_raw

    r_bad_logic = grade_rust_task(
        sample_task, "```rust\npub fn add(a: i32, b: i32) -> i32 { a - b }\n```", rustc_bin
    )
    assert r_bad_logic["compile_pass"] and not r_bad_logic["unit_test_pass"], r_bad_logic

    r_c_leak = grade_rust_task(
        sample_task,
        "```rust\n#include <stdio.h>\nint main() { printf(\"hi\"); return 0; }\n```",
        rustc_bin,
    )
    assert not r_c_leak["compile_pass"] and r_c_leak["c_syntax_leak"], r_c_leak

    # 2. Math & Logic: numeric + bool + negation + think format
    m_ok = grade_math_logic_task(
        {"id": "st_m1", "lang": "ja", "answer_type": "number", "expected": "1800"},
        "<|think|>2500*0.8*0.9=1800<|/think|>\n答え: 1,800円<|eos|>",
    )
    assert m_ok["correct"] and m_ok["think_format_ok"], m_ok

    m_no_think = grade_math_logic_task(
        {"id": "st_m2", "lang": "en", "answer_type": "number", "expected": "42"},
        "The answer is 99.",
    )
    assert not m_no_think["correct"] and not m_no_think["think_format_ok"], m_no_think

    m_bool_neg = grade_math_logic_task(
        {"id": "st_m3", "lang": "ja", "answer_type": "bool", "expected": False},
        "<|think|>矛盾<|/think|>\nいいえ、正しくないです。",
    )
    assert m_bool_neg["correct"] and m_bool_neg["think_format_ok"], m_bool_neg

    m_bool_en_neg = grade_math_logic_task(
        {"id": "st_m4", "lang": "en", "answer_type": "bool", "expected": False},
        "<|think|>modus tollens<|/think|>\nThat is not true.",
    )
    assert m_bool_en_neg["correct"], m_bool_en_neg

    # 3. Japanese Fluency: clean prose vs repetition loop vs Wikipedia list drift
    f_ok = grade_ja_fluency_task(
        {"id": "st_f1", "topic": "science"},
        "光合成は植物が太陽の光を利用して水と二酸化炭素から養分を作り出す仕組みであり、葉緑体の中で反応が進んで酸素も発生します。<|eos|>",
        stopped_on_eos=True,
    )
    assert f_ok["fluency_pass"] and f_ok["loop_free"] and f_ok["non_list_drift"], f_ok

    f_loop = grade_ja_fluency_task(
        {"id": "st_f2", "topic": "loop"},
        "これは自然な日本語の文章です。" * 6,
        stopped_on_eos=False,
    )
    assert not f_loop["loop_free"] and not f_loop["fluency_pass"], f_loop

    f_wiki = grade_ja_fluency_task(
        {"id": "st_f3", "topic": "wiki"},
        "== 概要 ==\n- 項目1\n- 項目2\n- 項目3\n- 項目4\n参考文献としてウィキペディアを参照。",
        stopped_on_eos=False,
    )
    assert not f_wiki["non_list_drift"] and not f_wiki["fluency_pass"], f_wiki

    # 4. Distant Recall: hit, miss, and digit-boundary guard
    rec_task = {
        "id": "st_r1",
        "lang": "en",
        "distance_bucket": 250,
        "distractor": "neutral distractor text " * 20,
        "expected_answers": ["8443"],
    }
    rec_hit = grade_distant_recall_task(rec_task, "The port is 8443.", tok)
    assert rec_hit["recall_pass"], rec_hit
    rec_boundary = grade_distant_recall_task(rec_task, "The port is 184432.", tok)
    assert not rec_boundary["recall_pass"], rec_boundary

    print("[self-test] ALL 12 grader assertions passed (including real rustc compile/test/C-leak checks).")
    return 0


# ---------------------------------------------------------------------------
# Main Runner & CLI
# ---------------------------------------------------------------------------

def build_arg_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(
        description="TerSpike v2 Automated Evaluation Benchmark Suite (4 suites, CPU-only by default)."
    )
    mode = p.add_mutually_exclusive_group(required=True)
    mode.add_argument(
        "--mock",
        action="store_true",
        help="Run instant deterministic mock dry-run verifying all 4 graders (including real rustc).",
    )
    mode.add_argument(
        "--load-packed",
        type=str,
        default=None,
        help="Path to bit-packed .snnp checkpoint (native or WSL2 path).",
    )
    mode.add_argument(
        "--self-test",
        action="store_true",
        help="Run built-in positive/negative unit tests for all 4 graders and exit.",
    )

    p.add_argument("--tokenizer", type=str, default=None, help="Path to HuggingFace tokenizer.json.")
    p.add_argument("--snn-cli", type=str, default=None, help="Path to snn-cli binary.")

    exec_mode = p.add_mutually_exclusive_group()
    exec_mode.add_argument(
        "--chat",
        action="store_true",
        help="Invoke snn-cli in persistent --chat mode with /reset between tasks (default for --load-packed).",
    )
    exec_mode.add_argument(
        "--generate",
        action="store_true",
        help="Invoke snn-cli in per-task --generate mode (captures fire/eff_ops/tok/s).",
    )

    p.add_argument(
        "--packed-gpu",
        action="store_true",
        help="Pass --packed-gpu to snn-cli (GPU inference). Omit for pure CPU inference (0 VRAM).",
    )
    p.add_argument(
        "--wsl-distro",
        type=str,
        default=None,
        help="Optional WSL2 distro name (e.g. archlinux) to invoke snn-cli from Windows.",
    )
    p.add_argument("--rustc", type=str, default=None, help="Explicit path to rustc binary.")
    p.add_argument("--tasks", type=str, default=str(DEFAULT_TASKS_PATH), help="Path to eval_tasks.json.")
    p.add_argument(
        "--suites",
        type=str,
        default=",".join(ALL_SUITE_NAMES),
        help=f"Comma-separated subset of suites to run ({','.join(ALL_SUITE_NAMES)}).",
    )
    p.add_argument("--max-tokens", type=int, default=192, help="Max tokens per response (default: 192).")
    p.add_argument("--temperature", type=float, default=0.2, help="Sampling temperature (default: 0.2).")
    p.add_argument("--rep-penalty", type=float, default=1.12, help="Repetition penalty (default: 1.12).")
    p.add_argument("--top-k", type=int, default=40, help="Top-k sampling cutoff (default: 40).")
    p.add_argument("--seed", type=int, default=42, help="Deterministic RNG seed (default: 42).")
    p.add_argument("--limit", type=int, default=None, help="Limit number of tasks per suite (for dry-runs).")
    p.add_argument("--timeout", type=int, default=300, help="Per-task generation timeout in seconds (default: 300).")
    p.add_argument("--out-json", type=str, default=None, help="Optional output path for full JSON report.")
    p.add_argument("--out-md", type=str, default=None, help="Optional output path for Markdown report.")
    p.add_argument("--verbose", action="store_true", help="Print per-task progress to stderr.")
    return p


def main(argv: Optional[Sequence[str]] = None) -> int:
    parser = build_arg_parser()
    args = parser.parse_args(argv)

    rustc_bin = _resolve_rustc(args.rustc)
    if args.self_test:
        return run_self_test(rustc_bin)

    tasks_path = Path(args.tasks)
    with tasks_path.open("r", encoding="utf-8") as fh:
        task_spec = json.load(fh)
    all_suites: Dict[str, List[Dict[str, Any]]] = task_spec["suites"]

    selected_suites = [s.strip() for s in args.suites.split(",") if s.strip()]
    for s_name in selected_suites:
        if s_name not in ALL_SUITE_NAMES:
            parser.error(f"Unknown suite '{s_name}'; choose from {', '.join(ALL_SUITE_NAMES)}")

    wsl_distro = _auto_detect_wsl_distro(
        args.wsl_distro, [args.load_packed, args.tokenizer, args.snn_cli]
    )
    local_tok_path = _resolve_local_tokenizer_path(args.tokenizer, wsl_distro)
    tok_counter = LiteBpeCounter(local_tok_path)

    backend: BaseBackend
    if args.mock:
        backend = MockBackend(tok_counter)
    else:
        assert args.load_packed is not None
        snn_cli_path = _resolve_snn_cli(args.snn_cli, wsl_distro)
        use_generate = bool(args.generate)
        if use_generate:
            backend = SnnCliGenerateBackend(
                snn_cli=snn_cli_path,
                load_packed=args.load_packed,
                tokenizer=args.tokenizer,
                wsl_distro=wsl_distro,
                packed_gpu=bool(args.packed_gpu),
                max_tokens=args.max_tokens,
                temperature=args.temperature,
                rep_penalty=args.rep_penalty,
                top_k=args.top_k,
                seed=args.seed,
                timeout_s=args.timeout,
                tok_counter=tok_counter,
            )
        else:
            backend = SnnCliChatBackend(
                snn_cli=snn_cli_path,
                load_packed=args.load_packed,
                tokenizer=args.tokenizer,
                wsl_distro=wsl_distro,
                packed_gpu=bool(args.packed_gpu),
                max_tokens=args.max_tokens,
                temperature=args.temperature,
                rep_penalty=args.rep_penalty,
                top_k=args.top_k,
                seed=args.seed,
                timeout_s=args.timeout,
                tok_counter=tok_counter,
            )

    suite_results: Dict[str, List[Dict[str, Any]]] = {k: [] for k in ALL_SUITE_NAMES}
    total_tasks = 0
    t_start = time.perf_counter()

    try:
        for suite_name in selected_suites:
            tasks = all_suites[suite_name]
            if args.limit is not None:
                tasks = tasks[: max(0, args.limit)]
            for idx, task in enumerate(tasks, 1):
                prompt = (
                    build_distant_recall_prompt(task)
                    if suite_name == "distant_recall"
                    else str(task["prompt"])
                )
                if args.verbose:
                    print(
                        f"[{suite_name} {idx}/{len(tasks)}] {task['id']} ...",
                        file=sys.stderr,
                        flush=True,
                    )
                gen = backend.generate(task, prompt)
                if suite_name == "rust_coding":
                    graded = grade_rust_task(task, gen.raw_text, rustc_bin)
                elif suite_name == "math_logic":
                    graded = grade_math_logic_task(task, gen.raw_text)
                elif suite_name == "ja_fluency":
                    graded = grade_ja_fluency_task(task, gen.raw_text, gen.stopped_on_eos)
                elif suite_name == "distant_recall":
                    graded = grade_distant_recall_task(task, gen.raw_text, tok_counter)
                else:
                    raise ValueError(f"Unhandled suite: {suite_name}")

                graded["elapsed_s"] = round(gen.elapsed_s, 3)
                graded["gen_tokens_est"] = gen.gen_tokens_est
                graded["stopped_on_eos"] = gen.stopped_on_eos
                if gen.metrics:
                    graded["runtime_metrics"] = gen.metrics
                graded["response_preview"] = gen.raw_text[:280]
                suite_results[suite_name].append(graded)
                total_tasks += 1
    finally:
        backend.close()

    total_elapsed = time.perf_counter() - t_start
    meta: Dict[str, Any] = {
        "timestamp_utc": datetime.datetime.now(datetime.timezone.utc).strftime(
            "%Y-%m-%dT%H:%M:%SZ"
        ),
        "backend": backend.name,
        "model_path": _normalize_wsl_path(args.load_packed) if (wsl_distro and args.load_packed) else args.load_packed,
        "tokenizer_path": _normalize_wsl_path(args.tokenizer) if (wsl_distro and args.tokenizer) else args.tokenizer,
        "tokenizer_exact_bpe": tok_counter.exact,
        "wsl_distro": wsl_distro,
        "packed_gpu": bool(args.packed_gpu),
        "max_tokens": args.max_tokens,
        "temperature": args.temperature,
        "rep_penalty": args.rep_penalty,
        "top_k": args.top_k,
        "seed": args.seed,
        "limit_per_suite": args.limit,
        "selected_suites": selected_suites,
        "total_tasks": total_tasks,
        "total_elapsed_s": round(total_elapsed, 3),
    }
    report = aggregate_report(meta, suite_results)
    md_text = render_markdown_report(report)

    if args.out_json:
        out_json = Path(args.out_json)
        out_json.parent.mkdir(parents=True, exist_ok=True)
        out_json.write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    if args.out_md:
        out_md = Path(args.out_md)
        out_md.parent.mkdir(parents=True, exist_ok=True)
        out_md.write_text(md_text, encoding="utf-8")

    # Ensure clean UTF-8 output on Windows consoles
    if hasattr(sys.stdout, "reconfigure"):
        try:
            sys.stdout.reconfigure(encoding="utf-8")
        except Exception:
            pass
    print(md_text)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
