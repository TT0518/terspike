#!/usr/bin/env python3
"""
Golden Eval 80 — Multi-Run Regression Comparator (`eval/compare_runs.py`).

Pure Python 3 stdlib comparator across 2+ Golden Eval 80 runs (accepting either run
directories like `eval/results/115m_cpt_sftv3` or direct `summary.json` paths).

Outputs:
  - Markdown comparison table across total score (`/80`), all 4 categories, loop rate,
    C/C++ contamination rate, avg tok/s, and avg latency with deltas vs baseline & previous run.
  - Explicit REGRESSION WARNINGS when total score drops, any category drops, loop rate rises,
    or C-contamination rate rises.
  - Per-item flip breakdown (`PASS -> FAIL` regressions vs `FAIL -> PASS` improvements) loaded
    from each run's `details.jsonl`.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys
from typing import Any, Dict, List, Optional, Sequence, Tuple


CATEGORIES: Tuple[str, ...] = ("rust", "math_logic", "harness_memory", "ja_quality")


def _ensure_utf8_stdio() -> None:
    for stream in (sys.stdout, sys.stderr):
        if hasattr(stream, "reconfigure"):
            try:
                stream.reconfigure(encoding="utf-8")
            except Exception:
                pass


def resolve_run_paths(input_path: str) -> Tuple[Path, Path, Optional[Path]]:
    """
    Resolves a run directory or `summary.json` path into
    `(run_dir, summary_json_path, optional_details_jsonl_path)`.
    """
    p = Path(input_path)
    if p.is_dir():
        summary_path = p / "summary.json"
        details_path = p / "details.jsonl"
        run_dir = p
    elif p.is_file() and p.name == "summary.json":
        summary_path = p
        run_dir = p.parent
        details_path = run_dir / "details.jsonl"
    elif p.is_file() and p.suffix == ".json":
        summary_path = p
        run_dir = p.parent
        details_path = run_dir / "details.jsonl"
    else:
        raise FileNotFoundError(f"Run path not found or not a directory/summary.json: '{input_path}'")

    if not summary_path.is_file():
        raise FileNotFoundError(f"Missing summary.json at '{summary_path}'")
    return run_dir, summary_path, (details_path if details_path.is_file() else None)


def load_run(input_path: str) -> Dict[str, Any]:
    run_dir, summary_path, details_path = resolve_run_paths(input_path)
    summary = json.loads(summary_path.read_text(encoding="utf-8"))
    details_by_id: Dict[str, Dict[str, Any]] = {}
    details_order: List[str] = []
    if details_path is not None:
        with details_path.open("r", encoding="utf-8") as fh:
            for raw in fh:
                stripped = raw.strip()
                if not stripped:
                    continue
                row = json.loads(stripped)
                rid = str(row["id"])
                details_by_id[rid] = row
                details_order.append(rid)

    run_name = str(summary.get("run_name") or run_dir.name)
    return {
        "name": run_name,
        "path": str(run_dir),
        "summary": summary,
        "details_by_id": details_by_id,
        "details_order": details_order,
    }


def _fmt_int_delta(delta: int) -> str:
    if delta > 0:
        return f"+{delta}"
    return str(delta)


def _fmt_float_delta(delta: float, unit: str = "%") -> str:
    sign = "+" if delta > 0 else ""
    return f"{sign}{delta:.2f}{unit}"


def _status_label(row: Optional[Dict[str, Any]]) -> str:
    if row is None:
        return "MISSING"
    if row.get("judge_status") == "PENDING" or row.get("score") is None:
        return "PENDING"
    return "PASS" if row.get("score") == 1 else "FAIL"


def compute_flips(
    base_run: Dict[str, Any], target_run: Dict[str, Any]
) -> Dict[str, List[Dict[str, Any]]]:
    base_map = base_run["details_by_id"]
    targ_map = target_run["details_by_id"]
    ordered_ids: List[str] = []
    seen = set()
    for rid in base_run["details_order"] + target_run["details_order"]:
        if rid not in seen:
            seen.add(rid)
            ordered_ids.append(rid)

    regressions: List[Dict[str, Any]] = []
    improvements: List[Dict[str, Any]] = []
    pending_changes: List[Dict[str, Any]] = []

    for rid in ordered_ids:
        b_row = base_map.get(rid)
        t_row = targ_map.get(rid)
        b_st = _status_label(b_row)
        t_st = _status_label(t_row)
        if b_st == t_st:
            continue
        entry = {
            "id": rid,
            "category": (t_row or b_row or {}).get("category", ""),
            "title": (t_row or b_row or {}).get("title", ""),
            "from_status": b_st,
            "to_status": t_st,
            "from_reason": str((b_row or {}).get("reason", ""))[:100],
            "to_reason": str((t_row or {}).get("reason", ""))[:100],
            "to_loop": bool((t_row or {}).get("loop_detected", False)),
            "to_c_contam": bool((t_row or {}).get("c_contamination", False)),
        }
        if b_st == "PASS" and t_st == "FAIL":
            regressions.append(entry)
        elif b_st == "FAIL" and t_st == "PASS":
            improvements.append(entry)
        else:
            pending_changes.append(entry)

    return {
        "regressions": regressions,
        "improvements": improvements,
        "pending_changes": pending_changes,
    }


def detect_pair_regressions(
    prev_run: Dict[str, Any], curr_run: Dict[str, Any], label: str
) -> List[str]:
    warnings: List[str] = []
    ps = prev_run["summary"]
    cs = curr_run["summary"]

    p_tot = int(ps["total"]["passed"])
    c_tot = int(cs["total"]["passed"])
    if c_tot < p_tot:
        warnings.append(
            f"REGRESSION WARNING [{label}]: Total score dropped {p_tot}/{ps['total']['items']} -> "
            f"{c_tot}/{cs['total']['items']} ({c_tot - p_tot:+d})."
        )

    for cat in CATEGORIES:
        p_c = int(ps["categories"][cat]["passed"])
        c_c = int(cs["categories"][cat]["passed"])
        c_n = int(cs["categories"][cat]["items"])
        if c_c < p_c:
            warnings.append(
                f"REGRESSION WARNING [{label}]: Category `{cat}` dropped {p_c}/{c_n} -> "
                f"{c_c}/{c_n} ({c_c - p_c:+d})."
            )

    p_loop = float(ps["diagnostics"]["loop_rate_pct"])
    c_loop = float(cs["diagnostics"]["loop_rate_pct"])
    if c_loop > p_loop:
        warnings.append(
            f"REGRESSION WARNING [{label}]: Loop rate increased {p_loop:.2f}% -> "
            f"{c_loop:.2f}% ({c_loop - p_loop:+.2f}%)."
        )

    p_cc = float(ps["diagnostics"]["c_contamination_rate_pct"])
    c_cc = float(cs["diagnostics"]["c_contamination_rate_pct"])
    if c_cc > p_cc:
        warnings.append(
            f"REGRESSION WARNING [{label}]: C/C++ contamination rate increased {p_cc:.2f}% -> "
            f"{c_cc:.2f}% ({c_cc - p_cc:+.2f}%)."
        )

    return warnings


def compare_runs(runs: Sequence[Dict[str, Any]]) -> Tuple[str, Dict[str, Any]]:
    if len(runs) < 2:
        raise ValueError("compare_runs requires at least 2 runs.")

    base = runs[0]
    latest = runs[-1]
    base_sum = base["summary"]

    lines: List[str] = [
        "# Golden Eval 80 — Multi-Run Regression Comparison",
        "",
        f"- **Baseline**: `{base['name']}`",
        f"- **Latest**: `{latest['name']}`",
        f"- **Runs Compared**: {len(runs)} (`" + "` -> `".join(r["name"] for r in runs) + "`)",
        "",
        "## Score & Diagnostics Comparison",
        "",
        "| Run | Total (/80) | Delta vs Base | Delta vs Prev | rust (/25) | math_logic (/20) | harness_memory (/20) | ja_quality (/15) | Loop Rate | C-Contam Rate | Avg tok/s |",
        "| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
    ]

    table_rows: List[Dict[str, Any]] = []
    for idx, run in enumerate(runs):
        s = run["summary"]
        tot = s["total"]
        cats = s["categories"]
        diag = s["diagnostics"]
        perf = s["performance"]

        tot_passed = int(tot["passed"])
        tot_items = int(tot["items"])
        tot_pend = int(tot.get("pending", 0))
        base_passed = int(base_sum["total"]["passed"])
        prev_passed = int(runs[idx - 1]["summary"]["total"]["passed"]) if idx > 0 else tot_passed

        d_base = tot_passed - base_passed
        d_prev = tot_passed - prev_passed

        pend_tag = f" ({tot_pend}P)" if tot_pend > 0 else ""
        ja_pend = int(cats["ja_quality"].get("pending", 0))
        ja_tag = f" ({ja_pend}P)" if ja_pend > 0 else ""

        def _cat_cell(cat: str, extra: str = "") -> str:
            v = int(cats[cat]["passed"])
            n = int(cats[cat]["items"])
            if idx == 0:
                return f"{v}/{n}{extra}"
            dv = v - int(base_sum["categories"][cat]["passed"])
            return f"{v}/{n}{extra} ({_fmt_int_delta(dv)})"

        loop_val = float(diag["loop_rate_pct"])
        cc_val = float(diag["c_contamination_rate_pct"])
        toks_val = float(perf["avg_tok_per_sec"])

        if idx == 0:
            loop_cell = f"{loop_val:.2f}%"
            cc_cell = f"{cc_val:.2f}%"
            toks_cell = f"{toks_val:.1f}"
            d_base_str = "-"
            d_prev_str = "-"
        else:
            d_loop = loop_val - float(base_sum["diagnostics"]["loop_rate_pct"])
            d_cc = cc_val - float(base_sum["diagnostics"]["c_contamination_rate_pct"])
            d_toks = toks_val - float(base_sum["performance"]["avg_tok_per_sec"])
            loop_cell = f"{loop_val:.2f}% ({_fmt_float_delta(d_loop)})"
            cc_cell = f"{cc_val:.2f}% ({_fmt_float_delta(d_cc)})"
            toks_cell = f"{toks_val:.1f} ({_fmt_float_delta(d_toks, '')})"
            d_base_str = _fmt_int_delta(d_base)
            d_prev_str = _fmt_int_delta(d_prev)

        lines.append(
            f"| `{run['name']}` | **{tot_passed}/{tot_items}**{pend_tag} | {d_base_str} | {d_prev_str} | "
            f"{_cat_cell('rust')} | {_cat_cell('math_logic')} | {_cat_cell('harness_memory')} | "
            f"{_cat_cell('ja_quality', ja_tag)} | {loop_cell} | {cc_cell} | {toks_cell} |"
        )
        table_rows.append(
            {
                "run_name": run["name"],
                "total_passed": tot_passed,
                "total_items": tot_items,
                "total_pending": tot_pend,
                "delta_vs_base": d_base,
                "delta_vs_prev": d_prev,
                "categories": {cat: int(cats[cat]["passed"]) for cat in CATEGORIES},
                "loop_rate_pct": loop_val,
                "c_contamination_rate_pct": cc_val,
                "avg_tok_per_sec": toks_val,
            }
        )

    # Regression warnings across consecutive pairs + baseline -> latest
    all_warnings: List[str] = []
    for idx in range(1, len(runs)):
        label = f"{runs[idx - 1]['name']} -> {runs[idx]['name']}"
        all_warnings.extend(detect_pair_regressions(runs[idx - 1], runs[idx], label))
    if len(runs) > 2:
        label = f"BASE:{base['name']} -> LATEST:{latest['name']}"
        all_warnings.extend(detect_pair_regressions(base, latest, label))

    lines.append("")
    lines.append("## Regression Warnings")
    lines.append("")
    if all_warnings:
        for w in all_warnings:
            lines.append(f"- **{w}**")
    else:
        lines.append("No regressions detected across total score, category scores, loop rate, or C-contamination rate.")

    # Per-item flip breakdown (baseline vs latest)
    flips = compute_flips(base, latest)
    regs = flips["regressions"]
    imps = flips["improvements"]
    pend_ch = flips["pending_changes"]

    lines.append("")
    lines.append(f"## Per-Item Flip Breakdown (`{base['name']}` -> `{latest['name']}`)")
    lines.append("")
    lines.append(
        f"- **PASS -> FAIL (Regressions)**: `{len(regs)}` | "
        f"**FAIL -> PASS (Improvements)**: `{len(imps)}` | "
        f"**Pending / Other Transitions**: `{len(pend_ch)}`"
    )

    if regs:
        lines.append("")
        lines.append(f"### PASS -> FAIL Regressions ({len(regs)})")
        lines.append("")
        lines.append("| ID | Category | Title | Flags | New Failure Reason |")
        lines.append("| :--- | :--- | :--- | :--- | :--- |")
        for item in regs:
            flags = []
            if item["to_loop"]:
                flags.append("LOOP")
            if item["to_c_contam"]:
                flags.append("C_CONTAM")
            f_str = ", ".join(flags) if flags else "-"
            title = str(item["title"]).replace("|", "\\|")[:50]
            reason = str(item["to_reason"]).replace("|", "\\|").replace("\n", " ")[:110]
            lines.append(f"| `{item['id']}` | `{item['category']}` | {title} | {f_str} | {reason} |")

    if imps:
        lines.append("")
        lines.append(f"### FAIL -> PASS Improvements ({len(imps)})")
        lines.append("")
        lines.append("| ID | Category | Title | Previous Failure Reason |")
        lines.append("| :--- | :--- | :--- | :--- |")
        for item in imps:
            title = str(item["title"]).replace("|", "\\|")[:50]
            reason = str(item["from_reason"]).replace("|", "\\|").replace("\n", " ")[:110]
            lines.append(f"| `{item['id']}` | `{item['category']}` | {title} | {reason} |")

    if pend_ch:
        lines.append("")
        lines.append(f"### Pending / Other Transitions ({len(pend_ch)})")
        lines.append("")
        for item in pend_ch:
            lines.append(
                f"- `{item['id']}` (`{item['category']}`): `{item['from_status']} -> {item['to_status']}`"
            )

    lines.append("")
    payload = {
        "baseline": base["name"],
        "latest": latest["name"],
        "runs": table_rows,
        "regression_warnings": all_warnings,
        "has_regressions": bool(all_warnings) or bool(regs),
        "flips_base_to_latest": flips,
    }
    return "\n".join(lines), payload


def build_arg_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(
        description="Compare 2+ Golden Eval 80 runs and report category deltas, regressions, and item flips."
    )
    p.add_argument(
        "runs",
        nargs="+",
        help="2 or more run directories (e.g. eval/results/115m_cpt_sftv3) or summary.json paths.",
    )
    p.add_argument("--out-md", type=str, default=None, help="Optional path to write Markdown report.")
    p.add_argument("--out-json", type=str, default=None, help="Optional path to write JSON diff payload.")
    p.add_argument(
        "--fail-on-regression",
        action="store_true",
        help="Exit with code 1 if any regression warning or PASS->FAIL flip is detected.",
    )
    return p


def main(argv: Optional[Sequence[str]] = None) -> int:
    _ensure_utf8_stdio()
    parser = build_arg_parser()
    args = parser.parse_args(argv)

    if len(args.runs) < 2:
        parser.error("Please provide at least 2 run directories or summary.json paths to compare.")

    loaded = [load_run(p) for p in args.runs]
    md_text, payload = compare_runs(loaded)

    if args.out_md:
        out_md = Path(args.out_md)
        out_md.parent.mkdir(parents=True, exist_ok=True)
        out_md.write_text(md_text, encoding="utf-8")
    if args.out_json:
        out_json = Path(args.out_json)
        out_json.parent.mkdir(parents=True, exist_ok=True)
        out_json.write_text(json.dumps(payload, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")

    print(md_text)
    if args.fail_on_regression and payload["has_regressions"]:
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
