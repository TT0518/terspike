#!/usr/bin/env python3
"""
Offline CPU-only End-to-End Verification Suite for Golden Eval 80 (`eval/test_eval_80_e2e.py`).

Uses a temporary directory (leaving `eval/results/` completely untouched) and an in-process
local mock OpenAI-compatible HTTP server (`127.0.0.1:<port>/v1/chat/completions`) to verify:
  1. Strict LAN-only `--judge-url` guardrail (rejects cloud hosts like `api.openai.com`).
  2. Run 1 (`--mock-mode reference`, `--no-llm-judge`): 65/65 mechanical items PASS
     (including real `rustc --edition=2021 --test` on all 25 Rust items!) + 15 `ja_quality` PENDING.
  3. `--rejudge-only` against local mock HTTP server: 15 PENDING -> GRADED -> 80/80 PASS,
     verifying `chat_template_kwargs.enable_thinking == False`.
  4. Unreachable local judge graceful fallback (never crashes; marks PENDING).
  5. Run 2 (`--mock-mode degraded`) + `--resume-eval`: preserves pre-inferred items, detects
     C-contamination, repetition loops, mechanical gate failures, and wrong math/harness items.
  6. `eval/compare_runs.py` Run 1 vs Run 2: Markdown diff table + REGRESSION WARNINGS +
     `PASS -> FAIL` item flip breakdown.
"""

from __future__ import annotations

from http.server import BaseHTTPRequestHandler, HTTPServer
import json
from pathlib import Path
import socket
import subprocess
import sys
import tempfile
import threading
from typing import Any, Dict, List


REPO_ROOT = Path(__file__).resolve().parent.parent
EVAL_DIR = REPO_ROOT / "eval"
EVAL_FILE = EVAL_DIR / "eval_80.jsonl"
RUN_SCRIPT = EVAL_DIR / "run_eval_80.py"
COMPARE_SCRIPT = EVAL_DIR / "compare_runs.py"

sys.path.insert(0, str(EVAL_DIR))
import run_eval_80  # noqa: E402


class _MockJudgeServer:
    """In-process local OpenAI-compatible `/v1/chat/completions` server bound strictly to 127.0.0.1."""

    def __init__(self) -> None:
        self.received_payloads: List[Dict[str, Any]] = []
        parent = self

        class Handler(BaseHTTPRequestHandler):
            def log_message(self, format: str, *args: Any) -> None:  # noqa: A002
                pass

            def do_POST(self) -> None:  # noqa: N802
                length = int(self.headers.get("Content-Length", "0"))
                raw = self.rfile.read(length).decode("utf-8")
                payload = json.loads(raw)
                parent.received_payloads.append(payload)

                user_msg = ""
                for msg in payload.get("messages", []):
                    if msg.get("role") == "user":
                        user_msg = str(msg.get("content", ""))

                # Deterministically fail the intentionally vague degraded ja_quality output,
                # and pass high-quality reference outputs.
                if "一般的な概要のみを述べるにとどめます" in user_msg:
                    judge_json = {
                        "checks": [1, 0, 0],
                        "passed": False,
                        "reason": "具体性・手順が不足しておりルーブリックを満たしていません。",
                    }
                else:
                    judge_json = {
                        "checks": [1, 1, 1],
                        "passed": True,
                        "reason": "3項目すべて明確かつ自然な日本語で満たしています。",
                    }

                body = json.dumps(
                    {
                        "id": "chatcmpl-local-mock",
                        "object": "chat.completion",
                        "model": payload.get("model", "mock-judge"),
                        "choices": [
                            {
                                "index": 0,
                                "message": {
                                    "role": "assistant",
                                    "content": json.dumps(judge_json, ensure_ascii=False),
                                },
                                "finish_reason": "stop",
                            }
                        ],
                    },
                    ensure_ascii=False,
                ).encode("utf-8")
                self.send_response(200)
                self.send_header("Content-Type", "application/json")
                self.send_header("Content-Length", str(len(body)))
                self.end_headers()
                self.wfile.write(body)

        self._httpd = HTTPServer(("127.0.0.1", 0), Handler)
        self.port = self._httpd.server_address[1]
        self._thread = threading.Thread(target=self._httpd.serve_forever, daemon=True)

    @property
    def base_url(self) -> str:
        return f"http://127.0.0.1:{self.port}/v1"

    def start(self) -> None:
        self._thread.start()

    def stop(self) -> None:
        self._httpd.shutdown()
        self._httpd.server_close()


def _find_unused_local_port() -> int:
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
        s.bind(("127.0.0.1", 0))
        return int(s.getsockname()[1])


def _run_py(cmd: List[str]) -> subprocess.CompletedProcess[str]:
    return subprocess.run(
        [sys.executable] + cmd,
        cwd=str(REPO_ROOT),
        capture_output=True,
        text=True,
        encoding="utf-8",
        errors="replace",
        check=False,
    )


def test_lan_only_guardrail(tmp_out: Path) -> None:
    # Allowed local/LAN URLs
    allowed_urls = [
        "http://127.0.0.1:8080/v1",
        "http://localhost:11434/v1",
        "http://[::1]:8080/v1",
        "http://mac-studio.local:8080/v1",
        "http://10.0.0.15:8080/v1",
        "http://172.16.5.20:8080/v1",
        "http://192.168.1.50:8080/v1",
    ]
    for u in allowed_urls:
        ep = run_eval_80.validate_local_judge_url(u)
        assert ep.endswith("/chat/completions"), f"Unexpected normalized endpoint: {ep}"

    # Blocked cloud/public URLs
    blocked_urls = [
        "https://api.openai.com/v1",
        "https://api.anthropic.com/v1",
        "https://generativelanguage.googleapis.com/v1beta/openai",
        "http://8.8.8.8:8080/v1",
        "http://example.com/v1",
        "ftp://127.0.0.1:8080/v1",
    ]
    for u in blocked_urls:
        try:
            run_eval_80.validate_local_judge_url(u)
            raise AssertionError(f"Expected guardrail to block '{u}', but it was allowed!")
        except ValueError:
            pass

    # CLI end-to-end rejection check for https://api.openai.com/v1
    proc = _run_py(
        [
            str(RUN_SCRIPT),
            "--eval-file",
            str(EVAL_FILE),
            "--run-name",
            "blocked_cloud",
            "--out-dir",
            str(tmp_out),
            "--mock-mode",
            "reference",
            "--judge-url",
            "https://api.openai.com/v1",
        ]
    )
    assert proc.returncode != 0, f"Expected non-zero exit for cloud URL, got 0. stdout={proc.stdout}"
    assert "SECURITY GUARDRAIL BLOCKED" in proc.stderr, proc.stderr
    print("[PASS] Test 1: LAN-only guardrail verified (all cloud/public URLs blocked).")


def main() -> int:
    if not EVAL_FILE.is_file():
        print(f"[ERROR] Missing real dataset: {EVAL_FILE}", file=sys.stderr)
        return 1

    mock_server = _MockJudgeServer()
    mock_server.start()
    try:
        with tempfile.TemporaryDirectory(prefix="eval80_e2e_") as tmpdir:
            tmp_out = Path(tmpdir)

            # 1) LAN-only URL guardrail test
            test_lan_only_guardrail(tmp_out)

            # 2) Run 1: `--mock-mode reference` + `--no-llm-judge`
            r1 = _run_py(
                [
                    str(RUN_SCRIPT),
                    "--eval-file",
                    str(EVAL_FILE),
                    "--run-name",
                    "ref_run",
                    "--out-dir",
                    str(tmp_out),
                    "--mock-mode",
                    "reference",
                    "--no-llm-judge",
                ]
            )
            assert r1.returncode == 0, f"Run 1 failed:\nSTDOUT:\n{r1.stdout}\nSTDERR:\n{r1.stderr}"
            ref_dir = tmp_out / "ref_run"
            s1 = json.loads((ref_dir / "summary.json").read_text(encoding="utf-8"))
            assert s1["total"]["items"] == 80, s1["total"]
            assert s1["total"]["passed"] == 65, f"Expected 65/65 mechanical PASS, got {s1['total']}; cats={s1['categories']}"
            assert s1["total"]["pending"] == 15, s1["total"]
            assert s1["categories"]["rust"]["passed"] == 25, s1["categories"]["rust"]
            assert s1["categories"]["math_logic"]["passed"] == 20, s1["categories"]["math_logic"]
            assert s1["categories"]["harness_memory"]["passed"] == 20, s1["categories"]["harness_memory"]
            assert s1["categories"]["ja_quality"]["pending"] == 15, s1["categories"]["ja_quality"]
            assert s1["diagnostics"]["loop_count"] == 0, s1["diagnostics"]
            assert s1["diagnostics"]["c_contamination_count"] == 0, s1["diagnostics"]
            assert (ref_dir / "report.md").is_file()
            print("[PASS] Test 2: Run 1 reference + --no-llm-judge -> 65/65 mechanical PASS (25/25 real rustc) + 15 PENDING.")

            # 3) `--rejudge-only` against local mock Mac Studio HTTP server
            mock_server.received_payloads.clear()
            r1_rejudge = _run_py(
                [
                    str(RUN_SCRIPT),
                    "--eval-file",
                    str(EVAL_FILE),
                    "--run-name",
                    "ref_run",
                    "--out-dir",
                    str(tmp_out),
                    "--rejudge-only",
                    "--judge-url",
                    mock_server.base_url,
                    "--judge-model",
                    "qwen3-32b-local",
                    "--disable-thinking",
                ]
            )
            assert r1_rejudge.returncode == 0, f"Rejudge failed:\nSTDOUT:\n{r1_rejudge.stdout}\nSTDERR:\n{r1_rejudge.stderr}"
            s1_after = json.loads((ref_dir / "summary.json").read_text(encoding="utf-8"))
            assert s1_after["total"]["passed"] == 80, s1_after["total"]
            assert s1_after["total"]["pending"] == 0, s1_after["total"]
            assert s1_after["categories"]["ja_quality"]["passed"] == 15, s1_after["categories"]["ja_quality"]
            assert len(mock_server.received_payloads) == 15, len(mock_server.received_payloads)
            assert all(
                p.get("chat_template_kwargs") == {"enable_thinking": False}
                for p in mock_server.received_payloads
            ), "Expected chat_template_kwargs.enable_thinking=False on all judge calls"
            print("[PASS] Test 3: --rejudge-only against local mock server -> 80/80 PASS (15/15 GRADED, thinking=False).")

            # 4) Unreachable local judge graceful fallback (must NOT crash)
            closed_port = _find_unused_local_port()
            r_unreach = _run_py(
                [
                    str(RUN_SCRIPT),
                    "--eval-file",
                    str(EVAL_FILE),
                    "--run-name",
                    "unreach_run",
                    "--out-dir",
                    str(tmp_out),
                    "--mock-mode",
                    "reference",
                    "--judge-url",
                    f"http://127.0.0.1:{closed_port}/v1",
                    "--judge-timeout",
                    "2",
                ]
            )
            assert r_unreach.returncode == 0, f"Unreachable judge crashed:\n{r_unreach.stderr}"
            s_unreach = json.loads((tmp_out / "unreach_run" / "summary.json").read_text(encoding="utf-8"))
            assert s_unreach["total"]["passed"] == 65 and s_unreach["total"]["pending"] == 15, s_unreach["total"]
            print("[PASS] Test 4: Unreachable local judge gracefully degraded to 15 PENDING without crashing.")

            # 5) Run 2 (`--mock-mode degraded`) + `--resume-eval`
            # Pre-seed first 20 items via degraded mock, then resume to infer remaining 60 items.
            r2_full = _run_py(
                [
                    str(RUN_SCRIPT),
                    "--eval-file",
                    str(EVAL_FILE),
                    "--run-name",
                    "deg_seed",
                    "--out-dir",
                    str(tmp_out),
                    "--mock-mode",
                    "degraded",
                    "--no-llm-judge",
                ]
            )
            assert r2_full.returncode == 0, r2_full.stderr
            seed_lines = (tmp_out / "deg_seed" / "details.jsonl").read_text(encoding="utf-8").splitlines()
            assert len(seed_lines) == 80

            deg_dir = tmp_out / "deg_run"
            deg_dir.mkdir(parents=True, exist_ok=True)
            # Mark a sentinel latency on the first 20 items to prove `--resume-eval` skips re-inference!
            partial_rows = []
            for ln in seed_lines[:20]:
                row = json.loads(ln)
                row["latency_sec"] = 9.8765
                partial_rows.append(json.dumps(row, ensure_ascii=False))
            (deg_dir / "details.jsonl").write_text("\n".join(partial_rows) + "\n", encoding="utf-8")

            r2_resumed = _run_py(
                [
                    str(RUN_SCRIPT),
                    "--eval-file",
                    str(EVAL_FILE),
                    "--run-name",
                    "deg_run",
                    "--out-dir",
                    str(tmp_out),
                    "--mock-mode",
                    "degraded",
                    "--resume-eval",
                    "--judge-url",
                    mock_server.base_url,
                    "--judge-model",
                    "qwen3-32b-local",
                    "--disable-thinking",
                ]
            )
            assert r2_resumed.returncode == 0, f"Resumed degraded run failed:\n{r2_resumed.stderr}"
            resumed_rows = [
                json.loads(ln)
                for ln in (deg_dir / "details.jsonl").read_text(encoding="utf-8").splitlines()
                if ln.strip()
            ]
            assert len(resumed_rows) == 80, len(resumed_rows)
            assert all(r["latency_sec"] == 9.8765 for r in resumed_rows[:20]), "First 20 items should be preserved by --resume-eval!"
            assert all(r["latency_sec"] != 9.8765 for r in resumed_rows[20:]), "Remaining 60 items should be freshly inferred!"

            s2 = json.loads((deg_dir / "summary.json").read_text(encoding="utf-8"))
            assert s2["total"]["pending"] == 0, s2["total"]
            assert s2["total"]["passed"] < 80, s2["total"]
            assert s2["diagnostics"]["c_contamination_count"] > 0, s2["diagnostics"]
            assert s2["diagnostics"]["loop_count"] > 0, s2["diagnostics"]
            assert s2["diagnostics"]["mech_failed_count"] > 0, s2["diagnostics"]
            print(
                f"[PASS] Test 5: Run 2 degraded + --resume-eval -> "
                f"{s2['total']['passed']}/80, c_contam={s2['diagnostics']['c_contamination_count']}, "
                f"loops={s2['diagnostics']['loop_count']}, mech_failed={s2['diagnostics']['mech_failed_count']}."
            )

            # 6) `eval/compare_runs.py` Run 1 vs Run 2
            cmp_md = tmp_out / "cmp.md"
            cmp_json = tmp_out / "cmp.json"
            r_cmp = _run_py(
                [
                    str(COMPARE_SCRIPT),
                    str(ref_dir),
                    str(deg_dir),
                    "--out-md",
                    str(cmp_md),
                    "--out-json",
                    str(cmp_json),
                ]
            )
            assert r_cmp.returncode == 0, f"compare_runs.py failed:\n{r_cmp.stderr}"
            md_out = cmp_md.read_text(encoding="utf-8")
            cmp_data = json.loads(cmp_json.read_text(encoding="utf-8"))
            assert "REGRESSION WARNING" in md_out, md_out
            assert "PASS -> FAIL Regressions" in md_out, md_out
            assert cmp_data["has_regressions"] is True, cmp_data
            assert len(cmp_data["flips_base_to_latest"]["regressions"]) == (80 - s2["total"]["passed"])
            print(
                f"[PASS] Test 6: compare_runs.py verified ({len(cmp_data['regression_warnings'])} regression warnings, "
                f"{len(cmp_data['flips_base_to_latest']['regressions'])} PASS->FAIL flips)."
            )

            # Verify --fail-on-regression returns exit code 1 when regressions exist
            r_cmp_fail = _run_py([str(COMPARE_SCRIPT), str(ref_dir), str(deg_dir), "--fail-on-regression"])
            assert r_cmp_fail.returncode == 1, f"Expected rc=1 with --fail-on-regression, got {r_cmp_fail.returncode}"

    finally:
        mock_server.stop()

    print("\nALL 6 E2E VERIFICATION TESTS PASSED (CPU-only, zero cloud calls, clean eval/results/).")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
