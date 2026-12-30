#!/usr/bin/env python3
"""
Self-verification & E2E offline test for `teacher_eval/`:
1. Schema & count check for `probe_30.jsonl` (30 probes: 8 ja / 8 rust / 7 cot / 7 harness).
2. Strict zero-overlap isolation check against `eval/eval_80.jsonl`.
3. Real `rustc --edition=2021 --test -D warnings` verification of all 8 Rust reference solutions (8/8 PASS).
4. Security guardrail check (external cloud URLs must be rejected; localhost & RFC-1918 LAN allowed).
5. Full E2E mock HTTP server test running TWO simulated teachers (`mock-gemma-ttt` vs `mock-qwen-ttt`)
   across all 30 probes (including live multi-turn dialogue) + `compare` dossier generation.
"""

from __future__ import annotations

import http.server
import json
import os
import re
import shutil
import socketserver
import subprocess
import sys
import tempfile
import threading
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
sys.path.insert(0, str(HERE))

import run_teacher_probe as runner  # noqa: E402


def verify_schema_and_isolation() -> list[dict]:
    probes = runner.load_probes(HERE / "probe_30.jsonl")
    assert len(probes) == 30, f"Expected 30 probes, got {len(probes)}"

    ids = [p["id"] for p in probes]
    assert len(set(ids)) == 30, "Duplicate probe IDs found"

    counts: dict[str, int] = {}
    for p in probes:
        counts[p["category"]] = counts.get(p["category"], 0) + 1
        assert p.get("turns") and isinstance(p["turns"], list), f"{p['id']} missing turns"

    assert counts == {
        "ja_dialogue": 8,
        "rust_coding": 8,
        "compact_cot": 7,
        "harness_format": 7,
    }, f"Unexpected category counts: {counts}"

    # Verify strict isolation from eval/eval_80.jsonl
    eval_80_path = ROOT / "eval" / "eval_80.jsonl"
    assert eval_80_path.exists(), "eval/eval_80.jsonl not found"
    eval_rows = [json.loads(l) for l in eval_80_path.read_text(encoding="utf-8").splitlines() if l.strip()]
    eval_prompts = {str(r.get("prompt", "")).strip() for r in eval_rows}
    eval_fn_names = set()
    for r in eval_rows:
        for m in re.findall(r"pub fn\s+([a-zA-Z0-9_]+)", str(r.get("prompt", ""))):
            eval_fn_names.add(m)

    for p in probes:
        for t in p["turns"]:
            assert t.strip() not in eval_prompts, f"Prompt collision with eval_80 in {p['id']}"
        sig = p.get("expected_signature", "")
        if sig:
            m = re.search(r"pub fn\s+([a-zA-Z0-9_]+)", sig)
            assert m, f"Bad signature in {p['id']}"
            assert m.group(1) not in eval_fn_names, f"Rust function collision with eval_80: {m.group(1)}"

    print("[PASS] Schema (30 probes) & strict zero-overlap with eval/eval_80.jsonl verified.")
    return probes


def verify_rust_references(probes: list[dict]) -> None:
    rust_probes = [p for p in probes if p["category"] == "rust_coding"]
    assert len(rust_probes) == 8
    for p in rust_probes:
        tmpdir = tempfile.mkdtemp(prefix="tp_verify_rust_")
        try:
            src = Path(tmpdir) / "lib.rs"
            bin_path = Path(tmpdir) / ("test.exe" if os.name == "nt" else "test")
            src.write_text(f"{p['reference_solution']}\n\n{p['test_harness']}\n", encoding="utf-8")
            comp = subprocess.run(
                ["rustc", "--edition=2021", "--test", "-D", "warnings", str(src), "-o", str(bin_path)],
                capture_output=True,
                text=True,
                timeout=15,
            )
            assert comp.returncode == 0, f"{p['id']} compile failed:\n{comp.stderr}"
            run = subprocess.run([str(bin_path)], capture_output=True, text=True, timeout=15)
            assert run.returncode == 0, f"{p['id']} tests failed:\n{run.stdout}\n{run.stderr}"
        finally:
            shutil.rmtree(tmpdir, ignore_errors=True)
    print("[PASS] All 8/8 Rust reference solutions compiled (-D warnings) and passed unit tests.")


def verify_url_guardrail() -> None:
    for ok_url in [
        "http://127.0.0.1:8080/v1",
        "http://localhost:11434/v1",
        "http://192.168.1.50:8080/v1",
        "http://10.0.0.12:8000/v1",
        "http://mac-studio.local:8080/v1",
    ]:
        runner.validate_local_or_lan_url(ok_url)

    for bad_url in [
        "https://api.openai.com/v1",
        "https://api.anthropic.com/v1",
        "https://generativelanguage.googleapis.com/v1",
        "http://8.8.8.8:8080/v1",
    ]:
        try:
            runner.validate_local_or_lan_url(bad_url)
            raise AssertionError(f"Should have blocked cloud URL: {bad_url}")
        except ValueError:
            pass
    print("[PASS] LAN/localhost-only URL guardrail verified (cloud endpoints blocked).")


def run_e2e_mock_test(probes: list[dict]) -> None:
    probe_by_turn = {}
    for p in probes:
        for t in p["turns"]:
            probe_by_turn[t] = p

    class MockHandler(http.server.BaseHTTPRequestHandler):
        def log_message(self, format: str, *args: object) -> None:
            return

        def do_GET(self) -> None:
            if self.path.endswith("/models"):
                body = json.dumps(
                    {"data": [{"id": "mock-gemma-ttt"}, {"id": "mock-qwen-ttt"}]}
                ).encode("utf-8")
                self.send_response(200)
                self.send_header("Content-Type", "application/json")
                self.end_headers()
                self.wfile.write(body)
            else:
                self.send_response(404)
                self.end_headers()

        def do_POST(self) -> None:
            length = int(self.headers.get("Content-Length", "0"))
            req = json.loads(self.rfile.read(length).decode("utf-8"))
            model = req["model"]
            last_user = req["messages"][-1]["content"]
            probe = probe_by_turn[last_user]
            pid = probe["id"]
            cat = probe["category"]

            reasoning = ""
            if cat == "rust_coding":
                if model == "mock-gemma-ttt" and pid == "tp_rust_07":
                    content = "```rust\npub fn lru_hit_count(_c: usize, _r: &[u32]) -> usize { 0 }\n```"
                else:
                    content = f"```rust\n{probe['reference_solution']}\n```"
            elif cat == "compact_cot":
                reasoning = "Step 1: 計算する。Step 2: 確認。"
                ans = probe["expected_answer"]
                content = f"<|think|>\n手順を簡潔に計算すると答えは {ans} です。\n<|/think|>\n最終回答: {ans}"
            elif cat == "harness_format":
                if pid == "tp_har_01":
                    content = "<|call|>\ncalc\n(128 * 37) - 419\n</|call|>"
                elif pid == "tp_har_02":
                    content = "<|call|>\nmem_put\ndeploy_window | 日曜 03:00-05:00 JST メンテナンス\n</|call|>"
                elif pid == "tp_har_03":
                    content = "<|call|>\nmem_get\ngpu_vram_limit\n</|call|>"
                elif pid == "tp_har_04":
                    content = "<|call|>\nrust_check\nfn main() { assert_eq!(2 + 2, 4); }\n</|call|>"
                elif pid == "tp_har_05":
                    content = "合計金額は6490円です。"
                elif pid == "tp_har_06":
                    content = '{"service":"billing-api","error_code":"ERR_504_TIMEOUT","resolved":true}'
                else:
                    content = "retry_limit=4, tls_strict=有効"
            else:
                # ja_dialogue
                if pid == "tp_ja_04":
                    content = "決まったこと:\n- 公開日は5月12日\n- アイコンはB案\n保留のこと:\n- 価格（980円か1200円）\n- プッシュ通知文言"
                elif pid == "tp_ja_06" and len(req["messages"]) > 2:
                    content = "`Import-Csv data.csv -Encoding utf8` のように `-Encoding utf8` を指定して読み込みます。"
                elif pid == "tp_ja_08" and len(req["messages"]) > 4:
                    content = "```sql\nSELECT c.id, c.name, COALESCE(SUM(o.amount), 0) AS total FROM customers c LEFT JOIN orders o ON c.id = o.customer_id GROUP BY c.id, c.name;\n```"
                else:
                    content = (
                        "マイクロ波が表面の水分に吸収されやすく、厚みや配置の偏りで加熱ムラが起きます。"
                        "ラップをして平らに広げ、途中で一度ほぐしてから再加熱すると均一に温まります。"
                    )

            resp = {
                "choices": [
                    {
                        "message": {
                            "role": "assistant",
                            "content": content,
                            "reasoning_content": reasoning,
                        },
                        "finish_reason": "stop",
                    }
                ],
                "usage": {"prompt_tokens": 60, "completion_tokens": 45},
            }
            body = json.dumps(resp, ensure_ascii=False).encode("utf-8")
            self.send_response(200)
            self.send_header("Content-Type", "application/json")
            self.end_headers()
            self.wfile.write(body)

    server = socketserver.TCPServer(("127.0.0.1", 0), MockHandler)
    port = server.server_address[1]
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()

    tmpdir = Path(tempfile.mkdtemp(prefix="tp_e2e_"))
    try:
        base_url = f"http://127.0.0.1:{port}/v1"
        models = runner.list_models(base_url)
        assert models == ["mock-gemma-ttt", "mock-qwen-ttt"], f"Unexpected models: {models}"

        assert runner.main([
            "run", "--base-url", base_url, "--model", "mock-gemma-ttt",
            "--run-name", "gemma_mock", "--results-dir", str(tmpdir),
        ]) == 0
        assert runner.main([
            "run", "--base-url", base_url, "--model", "mock-qwen-ttt",
            "--run-name", "qwen_mock", "--results-dir", str(tmpdir),
        ]) == 0
        out_md = tmpdir / "comparison.md"
        assert runner.main([
            "compare", "--run-a", "gemma_mock", "--run-b", "qwen_mock",
            "--results-dir", str(tmpdir), "--out", str(out_md),
        ]) == 0

        sum_g = json.loads((tmpdir / "gemma_mock" / "summary.json").read_text(encoding="utf-8"))
        sum_q = json.loads((tmpdir / "qwen_mock" / "summary.json").read_text(encoding="utf-8"))
        assert sum_g["mechanical_score"] == "21/22", f"Unexpected gemma score: {sum_g['mechanical_score']}"
        assert sum_q["mechanical_score"] == "22/22", f"Unexpected qwen score: {sum_q['mechanical_score']}"
        assert sum_g["categories"]["ja_dialogue"]["mech_passed"] == 8
        md_text = out_md.read_text(encoding="utf-8")
        assert "**DIFF**" in md_text and "tp_rust_07" in md_text
        print("[PASS] Full 30-probe E2E mock run (2 models + multi-turn + comparison dossier) passed.")
    finally:
        server.shutdown()
        server.server_close()
        shutil.rmtree(tmpdir, ignore_errors=True)


if __name__ == "__main__":
    probes = verify_schema_and_isolation()
    verify_rust_references(probes)
    verify_url_guardrail()
    run_e2e_mock_test(probes)
    print("\nALL TEACHER EVAL CHECKS PASSED!")
