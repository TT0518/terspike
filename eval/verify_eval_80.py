#!/usr/bin/env python3
"""
READ-ONLY GOLDEN EVAL 80 VERIFICATION SUITE (`eval/verify_eval_80.py`)

WARNING: `eval/eval_80.jsonl` is a READ-ONLY held-out benchmark!
NEVER include `eval/eval_80.jsonl` in any pretraining, CPT, SFT, or RFT training corpus.

Pure Python 3 stdlib + local `rustc` only (CPU-only, zero GPU, zero external APIs).
Validates:
  1. UTF-8 LF JSONL syntax, exact count = 80, unique IDs, exact category/subkind counts,
     and full schema compliance for every item.
  2. Real `rustc --edition=2021 --test` compilation + execution (10s timeout) for all 25
     `rust` items (`reference_solution + "\\n\\n" + test_harness`) in isolated temp dirs.
  3. Reference-solution self-checks for all 20 `math_logic`, 20 `harness_memory`
     (matching `crates/snn-harness/src/protocol.rs`), and 15 `ja_quality` items.
"""

from __future__ import annotations

import argparse
import json
import os
import re
import subprocess
import sys
import tempfile
from collections import Counter
from pathlib import Path

EXPECTED_TOTAL = 80
EXPECTED_CATEGORY_COUNTS = {
    "rust": 25,
    "math_logic": 20,
    "harness_memory": 20,
    "ja_quality": 15,
}
EXPECTED_IDS = (
    [f"rust_{i:02d}" for i in range(1, 26)]
    + [f"math_{i:02d}" for i in range(1, 21)]
    + [f"mem_{i:02d}" for i in range(1, 21)]
    + [f"ja_{i:02d}" for i in range(1, 16)]
)
ALLOWED_DIFFICULTIES = {"easy", "medium"}
ALLOWED_ANSWER_TYPES = {"number", "fraction", "choice"}
ALLOWED_HARNESS_SUBKINDS = {"tool_call", "distant_recall", "condition_flip"}
EXPECTED_HARNESS_SUBKIND_COUNTS = {
    "tool_call": 8,
    "distant_recall": 6,
    "condition_flip": 6,
}
ALLOWED_TOOL_COMMANDS = {"rust_check", "calc", "mem_get", "mem_put"}

C_CPP_CONTAMINATION_PATTERNS = [
    r"#include\s*<",
    r"\bstd::vector\b",
    r"\bmalloc\s*\(",
    r"\bprintf\s*\(",
    r"\bnullptr\b",
    r"\bint\s+main\s*\(\s*int\s+argc",
]


def detect_repetition_loop(text: str) -> str | None:
    """Returns a diagnostic reason if text contains an abnormal repetition loop."""
    if not text or not text.strip():
        return "empty output"
    # Check repeated non-empty lines
    lines = [ln.strip() for ln in text.splitlines() if ln.strip()]
    if len(lines) >= 4:
        counts = Counter(lines)
        most_common_line, freq = counts.most_common(1)[0]
        if freq >= 3 and len(most_common_line) >= 8:
            return f"repeated line x{freq}: {most_common_line[:40]!r}"
    # Check repeated character substrings (length 12..32 repeated >= 3 times consecutively)
    compact = re.sub(r"\s+", " ", text)
    if re.search(r"(.{10,40})\1\1", compact):
        return "consecutive 3x substring repetition loop"
    return None


def detect_mojibake(text: str) -> str | None:
    """Returns a diagnostic reason if text contains replacement chars or bad control chars."""
    if "\ufffd" in text:
        return "contains UTF-8 replacement character U+FFFD"
    for ch in text:
        code = ord(ch)
        if code < 32 and ch not in ("\n", "\t"):
            return f"contains unexpected control character U+{code:04X}"
    return None


def parse_harness_tool_call(text: str) -> tuple[str | None, str | None]:
    """Mirrors `crates/snn-harness/src/protocol.rs::extract_all_calls`."""
    open_tag = "<|call|>"
    close_tag = "</|call|>"
    open_idx = text.find(open_tag)
    if open_idx == -1:
        return None, None
    body_start = open_idx + len(open_tag)
    close_idx = text.find(close_tag, body_start)
    if close_idx == -1:
        return None, None
    body = text[body_start:close_idx].replace("\r\n", "\n")
    lines = body.split("\n")
    cmd = None
    arg_start = 0
    for idx, line in enumerate(lines):
        stripped = line.strip()
        if stripped:
            cmd = stripped.lower()
            arg_start = idx + 1
            break
    if cmd is None:
        return None, None
    arg = "\n".join(lines[arg_start:]).rstrip("\n")
    return cmd, arg


def extract_math_final_answer(text: str, extract_regex: str | None) -> str | None:
    if extract_regex:
        m = re.search(extract_regex, text)
        if m:
            return (m.group(1) if m.lastindex else m.group(0)).strip()
    m = re.search(r"最終回答\s*[:：]\s*([^\s\n。、]+)", text)
    if m:
        return m.group(1).strip()
    return None


def run_rust_item_test(item_id: str, code: str, test_harness: str, timeout_sec: int = 10) -> tuple[bool, str]:
    """Compiles and executes `code + '\\n\\n' + test_harness` via `rustc --edition=2021 --test`."""
    src = f"{code.rstrip()}\n\n{test_harness.lstrip()}\n"
    exe_name = f"{item_id}_test.exe" if os.name == "nt" else f"{item_id}_test"
    with tempfile.TemporaryDirectory(prefix=f"eval80_{item_id}_") as tmpdir:
        tmp_path = Path(tmpdir)
        rs_path = tmp_path / f"{item_id}.rs"
        bin_path = tmp_path / exe_name
        rs_path.write_text(src, encoding="utf-8", newline="\n")

        try:
            comp = subprocess.run(
                ["rustc", "--edition=2021", "--test", str(rs_path), "-o", str(bin_path)],
                capture_output=True,
                text=True,
                timeout=timeout_sec,
            )
        except subprocess.TimeoutExpired:
            return False, f"rustc compile timeout ({timeout_sec}s)"
        except FileNotFoundError:
            return False, "rustc not found in PATH"

        if comp.returncode != 0:
            err_preview = (comp.stderr or comp.stdout).strip().splitlines()[:6]
            return False, "compile failed: " + " | ".join(err_preview)

        try:
            run = subprocess.run(
                [str(bin_path)],
                capture_output=True,
                text=True,
                timeout=timeout_sec,
            )
        except subprocess.TimeoutExpired:
            return False, f"test binary execution timeout ({timeout_sec}s)"

        if run.returncode != 0:
            err_preview = (run.stdout + "\n" + run.stderr).strip().splitlines()[:6]
            return False, "test failed: " + " | ".join(err_preview)

        return True, "PASS"


def verify_dataset(eval_path: Path, timeout_sec: int = 10, verbose: bool = False) -> int:
    errors: list[str] = []

    if not eval_path.exists():
        print(f"ERROR: dataset file not found: {eval_path}", file=sys.stderr)
        return 1

    raw_bytes = eval_path.read_bytes()
    if raw_bytes.startswith(b"\xef\xbb\xbf"):
        errors.append("eval_80.jsonl must be UTF-8 without BOM")
    if b"\r" in raw_bytes:
        errors.append("eval_80.jsonl must use LF line endings (found CR byte)")

    try:
        raw_text = raw_bytes.decode("utf-8")
    except UnicodeDecodeError as exc:
        print(f"ERROR: invalid UTF-8 in {eval_path}: {exc}", file=sys.stderr)
        return 1

    lines = [ln for ln in raw_text.splitlines() if ln.strip()]
    if len(lines) != EXPECTED_TOTAL:
        errors.append(f"Expected exactly {EXPECTED_TOTAL} JSONL lines, got {len(lines)}")

    items: list[dict] = []
    for idx, line in enumerate(lines, start=1):
        try:
            obj = json.loads(line)
        except json.JSONDecodeError as exc:
            errors.append(f"Line {idx}: invalid JSON: {exc}")
            continue
        if not isinstance(obj, dict):
            errors.append(f"Line {idx}: JSON value must be an object")
            continue
        items.append(obj)

    if errors:
        for e in errors:
            print(f"[FAIL] {e}", file=sys.stderr)
        return 1

    # Global ID & category count validation
    ids = [it.get("id") for it in items]
    if len(set(ids)) != len(ids):
        dups = [k for k, v in Counter(ids).items() if v > 1]
        errors.append(f"Duplicate IDs found: {dups}")
    if set(ids) != set(EXPECTED_IDS):
        missing = sorted(set(EXPECTED_IDS) - set(ids))
        extra = sorted(set(ids) - set(EXPECTED_IDS))
        errors.append(f"ID set mismatch: missing={missing}, extra={extra}")

    cat_counts = Counter(it.get("category") for it in items)
    if dict(cat_counts) != EXPECTED_CATEGORY_COUNTS:
        errors.append(
            f"Category count mismatch: got {dict(cat_counts)}, expected {EXPECTED_CATEGORY_COUNTS}"
        )

    subkind_counts: Counter[str] = Counter()
    tool_cmd_counts: Counter[str] = Counter()

    rust_passed = 0
    rust_total = 0
    math_passed = 0
    mem_passed = 0
    ja_passed = 0

    for item in items:
        item_id = str(item.get("id", "<missing>"))
        cat = item.get("category")

        # Common required fields
        for field in ("id", "category", "difficulty", "title", "prompt", "max_tokens", "reference_solution"):
            if field not in item:
                errors.append(f"{item_id}: missing common field {field!r}")
        if item.get("difficulty") not in ALLOWED_DIFFICULTIES:
            errors.append(f"{item_id}: invalid difficulty {item.get('difficulty')!r}")
        for str_field in ("title", "prompt", "reference_solution"):
            val = item.get(str_field)
            if not isinstance(val, str) or not val.strip():
                errors.append(f"{item_id}: {str_field} must be a non-empty string")
        if not isinstance(item.get("max_tokens"), int) or item["max_tokens"] < 64:
            errors.append(f"{item_id}: max_tokens must be int >= 64")

        ref = str(item.get("reference_solution", ""))

        if cat == "rust":
            rust_total += 1
            sig = item.get("expected_signature")
            harness = item.get("test_harness")
            if not isinstance(sig, str) or not sig.strip():
                errors.append(f"{item_id}: missing/empty expected_signature")
            elif sig not in ref:
                errors.append(f"{item_id}: reference_solution does not contain expected_signature {sig!r}")
            if not isinstance(harness, str) or "#[cfg(test)]" not in harness or "#[test]" not in harness:
                errors.append(f"{item_id}: invalid test_harness (must include #[cfg(test)] and #[test])")
            for pat in C_CPP_CONTAMINATION_PATTERNS:
                if re.search(pat, ref):
                    errors.append(f"{item_id}: C/C++ syntax detected in reference_solution ({pat})")

            if isinstance(harness, str):
                ok, msg = run_rust_item_test(item_id, ref, harness, timeout_sec=timeout_sec)
                if ok:
                    rust_passed += 1
                    if verbose:
                        print(f"  [RUST PASS] {item_id}: {item.get('title')}")
                else:
                    errors.append(f"{item_id}: rustc verification failed: {msg}")

        elif cat == "math_logic":
            exp = item.get("expected_answer")
            acc = item.get("accepted_answers")
            atype = item.get("answer_type")
            eregex = item.get("extract_regex")
            if not isinstance(exp, str) or not exp.strip():
                errors.append(f"{item_id}: missing/empty expected_answer")
            if not isinstance(acc, list) or not acc or not all(isinstance(x, str) and x for x in acc):
                errors.append(f"{item_id}: accepted_answers must be a non-empty list of strings")
            elif exp not in acc:
                errors.append(f"{item_id}: expected_answer {exp!r} must be listed in accepted_answers")
            if atype not in ALLOWED_ANSWER_TYPES:
                errors.append(f"{item_id}: invalid answer_type {atype!r}")
            if eregex is not None:
                if not isinstance(eregex, str):
                    errors.append(f"{item_id}: extract_regex must be string or null")
                else:
                    try:
                        re.compile(eregex)
                    except re.error as exc:
                        errors.append(f"{item_id}: invalid extract_regex: {exc}")
            extracted = extract_math_final_answer(ref, eregex if isinstance(eregex, str) else None)
            if extracted != exp or extracted not in (acc or []):
                errors.append(
                    f"{item_id}: reference_solution extracted {extracted!r}, expected {exp!r}"
                )
            else:
                math_passed += 1

        elif cat == "harness_memory":
            subkind = item.get("subkind")
            req_tags = item.get("required_tags")
            exp_cmd = item.get("expected_command")
            must_c = item.get("must_contain")
            must_nc = item.get("must_not_contain")
            mregex = item.get("match_regex")

            item_ok = True
            if subkind not in ALLOWED_HARNESS_SUBKINDS:
                errors.append(f"{item_id}: invalid subkind {subkind!r}")
                item_ok = False
            else:
                subkind_counts[subkind] += 1

            for list_name, list_val in (
                ("required_tags", req_tags),
                ("must_contain", must_c),
                ("must_not_contain", must_nc),
            ):
                if not isinstance(list_val, list) or not all(isinstance(x, str) for x in list_val):
                    errors.append(f"{item_id}: {list_name} must be a list of strings")
                    item_ok = False

            if subkind == "tool_call":
                if exp_cmd not in ALLOWED_TOOL_COMMANDS:
                    errors.append(f"{item_id}: tool_call must have valid expected_command, got {exp_cmd!r}")
                    item_ok = False
                else:
                    tool_cmd_counts[exp_cmd] += 1
                if "<|call|>" not in (req_tags or []) or "</|call|>" not in (req_tags or []):
                    errors.append(f"{item_id}: tool_call required_tags must include <|call|> and </|call|>")
                    item_ok = False
                parsed_cmd, parsed_arg = parse_harness_tool_call(ref)
                if parsed_cmd != exp_cmd:
                    errors.append(
                        f"{item_id}: reference_solution parsed command {parsed_cmd!r}, expected {exp_cmd!r}"
                    )
                    item_ok = False
                if parsed_arg is None or not parsed_arg.strip():
                    errors.append(f"{item_id}: tool_call reference_solution has empty argument payload")
                    item_ok = False
                elif exp_cmd == "mem_put" and "|" not in parsed_arg:
                    errors.append(f"{item_id}: mem_put payload must use 'key | content' format")
                    item_ok = False
            else:
                if exp_cmd is not None:
                    errors.append(f"{item_id}: non-tool_call item must have expected_command=null")
                    item_ok = False

            for tag in req_tags or []:
                if tag not in ref:
                    errors.append(f"{item_id}: reference_solution missing required tag {tag!r}")
                    item_ok = False
            for sub in must_c or []:
                if sub not in ref:
                    errors.append(f"{item_id}: reference_solution missing must_contain {sub!r}")
                    item_ok = False
            for forb in must_nc or []:
                if forb in ref:
                    errors.append(f"{item_id}: reference_solution contains forbidden must_not_contain {forb!r}")
                    item_ok = False
            if mregex is not None:
                if not isinstance(mregex, str):
                    errors.append(f"{item_id}: match_regex must be string or null")
                    item_ok = False
                else:
                    try:
                        if not re.search(mregex, ref):
                            errors.append(f"{item_id}: reference_solution failed match_regex {mregex!r}")
                            item_ok = False
                    except re.error as exc:
                        errors.append(f"{item_id}: invalid match_regex: {exc}")
                        item_ok = False

            if item_ok:
                mem_passed += 1

        elif cat == "ja_quality":
            rubric = item.get("rubric")
            min_chars = item.get("min_chars")
            item_ok = True
            if (
                not isinstance(rubric, list)
                or len(rubric) != 3
                or not all(isinstance(r, str) and r.strip() for r in rubric)
            ):
                errors.append(f"{item_id}: rubric must be a list of exactly 3 non-empty strings")
                item_ok = False
            if not isinstance(min_chars, int) or min_chars < 20:
                errors.append(f"{item_id}: min_chars must be int >= 20")
                item_ok = False
            elif len(ref) < min_chars:
                errors.append(f"{item_id}: reference_solution length {len(ref)} < min_chars {min_chars}")
                item_ok = False
            moji = detect_mojibake(ref)
            if moji:
                errors.append(f"{item_id}: mojibake detected in reference_solution: {moji}")
                item_ok = False
            loop = detect_repetition_loop(ref)
            if loop:
                errors.append(f"{item_id}: repetition loop detected in reference_solution: {loop}")
                item_ok = False
            if item_ok:
                ja_passed += 1

        else:
            errors.append(f"{item_id}: unknown category {cat!r}")

    if dict(subkind_counts) != EXPECTED_HARNESS_SUBKIND_COUNTS:
        errors.append(
            f"harness_memory subkind count mismatch: got {dict(subkind_counts)}, "
            f"expected {EXPECTED_HARNESS_SUBKIND_COUNTS}"
        )
    if set(tool_cmd_counts.keys()) != ALLOWED_TOOL_COMMANDS:
        errors.append(
            f"tool_call must cover all 4 commands {sorted(ALLOWED_TOOL_COMMANDS)}, "
            f"got {dict(tool_cmd_counts)}"
        )

    print("=== Golden Eval 80 Verification Summary ===")
    print(f"Dataset path      : {eval_path}")
    print(f"Total items       : {len(items)}/{EXPECTED_TOTAL}")
    print(f"Category counts   : {dict(cat_counts)}")
    print(f"Harness subkinds  : {dict(subkind_counts)} (tool cmds: {dict(tool_cmd_counts)})")
    print(f"Rust rustc PASS   : {rust_passed}/{rust_total}")
    print(f"Math ref PASS     : {math_passed}/{EXPECTED_CATEGORY_COUNTS['math_logic']}")
    print(f"Harness ref PASS  : {mem_passed}/{EXPECTED_CATEGORY_COUNTS['harness_memory']}")
    print(f"JA quality PASS   : {ja_passed}/{EXPECTED_CATEGORY_COUNTS['ja_quality']}")

    if errors:
        print(f"\nFAILED with {len(errors)} error(s):", file=sys.stderr)
        for err in errors:
            print(f"  - {err}", file=sys.stderr)
        return 1

    print("OVERALL STATUS    : 80/80 SCHEMA PASS & 25/25 RUSTC PASS")
    return 0


def main() -> int:
    parser = argparse.ArgumentParser(description="Verify Golden Eval 80 dataset (eval/eval_80.jsonl).")
    parser.add_argument(
        "--eval-file",
        type=Path,
        default=Path(__file__).resolve().parent / "eval_80.jsonl",
        help="Path to eval_80.jsonl (default: eval/eval_80.jsonl)",
    )
    parser.add_argument(
        "--timeout-sec",
        type=int,
        default=10,
        help="Per-item rustc compile and test timeout in seconds (default: 10)",
    )
    parser.add_argument("--verbose", action="store_true", help="Print per-item rustc PASS lines")
    args = parser.parse_args()
    return verify_dataset(args.eval_file, timeout_sec=args.timeout_sec, verbose=args.verbose)


if __name__ == "__main__":
    raise SystemExit(main())
