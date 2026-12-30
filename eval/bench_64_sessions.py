#!/usr/bin/env python3
"""
TerSpike / SpikeCore — 64-Session Interleaved Multi-Session & Energy Benchmark.

Evaluates O(1)-state models + external memory harnesses (Salience / L1 & L2 SQLite)
and fair small-Transformer baselines (e.g. Qwen2.5-0.5B-Instruct) across session
counts `1 -> 8 -> 64`, including session switching, state save/restore, and
post-reset resumption, under 4 strictly controlled conditions on identical tasks:

  Condition 0 (`rule_sqlite`)        : Pure deterministic rule parser + SQLite DB (0 LLM)
  Condition 1 (`model_only`)         : Model alone (`--no-cli-assist`, memory & tools OFF)
  Condition 2 (`model_memory`)       : Model + External Memory (Salience / L1 & L2 SQLite)
  Condition 3 (`model_memory_tools`) : Model + External Memory + fixed Tool Set (capped budget)

Backends (`--backend`):
  - `mock`        : Deterministic CPU-only behavioral backend for `--self-test` & CI
  - `snn-cli`     : TerSpike `snn-cli` subprocess adapter (auto-passes `--no-cli-assist` in Cond 1)
  - `openai-http` : Local/LAN OpenAI-compatible HTTP adapter (e.g. Qwen2.5-0.5B-Instruct via
                    llama-server / vLLM / mlx_lm / Ollama) with identical SQLite corpus & tool budget
  - `cmd`         : Generic CLI wrapper (JSON request on stdin -> JSON response on stdout)

Required Metrics (JSON + Markdown report):
  1. Cross-session contamination count (target: 0)
  2. Latest-value exact match rate
  3. Hold-on-missing-evidence accuracy
  4. Total memory footprint incl. external memory (RAM MiB [model state vs SQLite] + VRAM MiB)
  5. Latency p50 & p95 (ms) across session counts 1 / 8 / 64
  6. Energy per successful task (`J/success` = total Joules across ALL attempts incl.
     failures & retries / success_count; explicitly `"N/A"` when `success_count == 0`),
     separating GPU-only power (`nvidia-smi`) and System/Device power (RAPL / external meter / N/A).

Pure Python 3 standard library only (zero external pip packages).

Quick CPU-only verification (zero GPU usage):
  python eval/bench_64_sessions.py --self-test
"""

from __future__ import annotations

import argparse
import ctypes
from dataclasses import dataclass, field
import datetime
import ipaddress
import json
import math
import os
from pathlib import Path
import platform
import re
import shlex
import sqlite3
import subprocess
import sys
import tempfile
import threading
import time
from typing import Any, Callable, Dict, List, Optional, Sequence, Tuple
import urllib.error
import urllib.parse
import urllib.request

# Ensure sibling import works whether run from repo root or eval/
_EVAL_DIR = Path(__file__).resolve().parent
if str(_EVAL_DIR) not in sys.path:
    sys.path.insert(0, str(_EVAL_DIR))

import generate_64_incidents as gen64  # noqa: E402


# ---------------------------------------------------------------------------
# Constants & Strict Local/LAN URL Guardrail
# ---------------------------------------------------------------------------

ALL_CONDITIONS: Tuple[str, ...] = (
    "rule_sqlite",
    "model_only",
    "model_memory",
    "model_memory_tools",
)

DEFAULT_SESSION_COUNTS: Tuple[int, ...] = (1, 8, 64)

_LOCAL_MDNS_RE = re.compile(
    r"^[a-z0-9](?:[a-z0-9-]{0,61}[a-z0-9])?(?:\.[a-z0-9](?:[a-z0-9-]{0,61}[a-z0-9])?)*\.local$"
)

FIXED_TOOL_SCHEMAS: List[Dict[str, Any]] = [
    {
        "type": "function",
        "function": {
            "name": "mem_get_latest",
            "description": "Retrieve the latest chronological events for a single incident session_id from L2 SQLite.",
            "parameters": {
                "type": "object",
                "properties": {
                    "session_id": {"type": "string"},
                    "limit": {"type": "integer", "default": 8},
                },
                "required": ["session_id"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "mem_search",
            "description": "Search session-scoped L1 salience pins and L2 SQLite logs by keyword.",
            "parameters": {
                "type": "object",
                "properties": {
                    "session_id": {"type": "string"},
                    "keyword": {"type": "string"},
                },
                "required": ["session_id", "keyword"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "verify_evidence",
            "description": "Verify whether a log_id exists in the target session and whether evidence is missing or ambiguous.",
            "parameters": {
                "type": "object",
                "properties": {
                    "session_id": {"type": "string"},
                    "log_id": {"type": "string"},
                },
                "required": ["session_id", "log_id"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "check_action_policy",
            "description": "Deterministically check whether current session evidence permits execution or requires hold.",
            "parameters": {
                "type": "object",
                "properties": {
                    "session_id": {"type": "string"},
                    "proposed_owner": {"type": "string"},
                    "proposed_config_value": {"type": "string"},
                    "proposed_log_id": {"type": "string"},
                },
                "required": ["session_id"],
            },
        },
    },
]


def validate_local_endpoint_url(url: str) -> str:
    """
    Strict No-Cloud-API guardrail (matching eval/run_eval_80.py):
    Allows ONLY localhost, `.local` mDNS hostnames, or RFC1918 / loopback IPs.
    Rejects public internet endpoints before any socket connection.
    """
    if not url or not isinstance(url, str):
        raise ValueError("Endpoint URL must be a non-empty string.")
    raw = url.strip()
    parsed = urllib.parse.urlparse(raw)
    if parsed.scheme not in ("http", "https"):
        raise ValueError(f"Rejected URL '{raw}': scheme must be http or https.")
    host = (parsed.hostname or "").strip().lower().rstrip(".")
    if not host:
        raise ValueError(f"Rejected URL '{raw}': missing hostname.")

    allowed = False
    if host == "localhost" or _LOCAL_MDNS_RE.match(host):
        allowed = True
    else:
        try:
            ip = ipaddress.ip_address(host)
            allowed = bool((ip.is_loopback or ip.is_private or ip.is_link_local) and not ip.is_global)
        except ValueError:
            allowed = False

    if not allowed:
        raise ValueError(
            f"Blocked non-local endpoint '{raw}': only localhost, .local mDNS, or RFC1918 LAN IPs are permitted."
        )

    base = raw.rstrip("/")
    if not base.endswith("/chat/completions"):
        if base.endswith("/v1"):
            base = base + "/chat/completions"
        else:
            base = base + "/v1/chat/completions"
    return base


# ---------------------------------------------------------------------------
# Process Memory Measurement (Cross-Platform Pure Stdlib)
# ---------------------------------------------------------------------------

def _win_get_process_memory_mib(handle: int, peak: bool = False) -> float:
    """Return Windows process WorkingSetSize (or PeakWorkingSetSize) in MiB."""
    try:
        class _PMC(ctypes.Structure):
            _fields_ = [
                ("cb", ctypes.c_ulong),
                ("PageFaultCount", ctypes.c_ulong),
                ("PeakWorkingSetSize", ctypes.c_size_t),
                ("WorkingSetSize", ctypes.c_size_t),
                ("QuotaPeakPagedPoolUsage", ctypes.c_size_t),
                ("QuotaPagedPoolUsage", ctypes.c_size_t),
                ("QuotaPeakNonPagedPoolUsage", ctypes.c_size_t),
                ("QuotaNonPagedPoolUsage", ctypes.c_size_t),
                ("PagefileUsage", ctypes.c_size_t),
                ("PeakPagefileUsage", ctypes.c_size_t),
            ]

        psapi = ctypes.windll.psapi
        psapi.GetProcessMemoryInfo.argtypes = [
            ctypes.c_void_p,
            ctypes.POINTER(_PMC),
            ctypes.c_ulong,
        ]
        psapi.GetProcessMemoryInfo.restype = ctypes.c_int
        pmc = _PMC()
        pmc.cb = ctypes.sizeof(_PMC)
        if psapi.GetProcessMemoryInfo(handle, ctypes.byref(pmc), pmc.cb):
            val = pmc.PeakWorkingSetSize if peak else pmc.WorkingSetSize
            return float(val) / (1024.0 * 1024.0)
    except Exception:
        pass
    return 0.0


def get_process_rss_mib() -> float:
    """Return current process resident set size (RSS) in MiB using pure stdlib."""
    system = platform.system().lower()
    if system == "windows":
        try:
            k32 = ctypes.windll.kernel32
            k32.GetCurrentProcess.restype = ctypes.c_void_p
            return _win_get_process_memory_mib(k32.GetCurrentProcess(), peak=False)
        except Exception:
            pass
    else:
        try:
            import resource  # pylint: disable=import-outside-toplevel

            rss = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
            if system == "darwin":
                return float(rss) / (1024.0 * 1024.0)
            return float(rss) / 1024.0
        except Exception:
            pass
    return 0.0


def percentile(values: Sequence[float], p: float) -> float:
    """Compute linear-interpolated percentile p in [0, 100]."""
    if not values:
        return 0.0
    xs = sorted(float(v) for v in values)
    if len(xs) == 1:
        return xs[0]
    k = (len(xs) - 1) * (p / 100.0)
    lo = math.floor(k)
    hi = math.ceil(k)
    if lo == hi:
        return xs[lo]
    return xs[lo] + (xs[hi] - xs[lo]) * (k - lo)


# ---------------------------------------------------------------------------
# Power & Energy Samplers (GPU-only + System/Device)
# ---------------------------------------------------------------------------

@dataclass
class PowerReading:
    energy_j: Optional[float] = None
    avg_power_w: Optional[float] = None
    peak_vram_mib: Optional[float] = None
    samples: int = 0
    source: str = "none"


class PowerSampler:
    """
    Separates GPU-only power (`nvidia-smi` or mock) and System/Device power
    (Linux RAPL, external meter CLI hook, mock, or N/A if unavailable).
    """

    def __init__(
        self,
        gpu_mode: str = "none",
        system_mode: str = "none",
        poll_interval_ms: int = 100,
        gpu_index: int = 0,
        system_power_cmd: Optional[str] = None,
        mock_gpu_watts: float = 22.0,
        mock_system_watts: float = 48.0,
    ) -> None:
        self.gpu_mode = gpu_mode
        self.system_mode = system_mode
        self.poll_interval_s = max(0.02, poll_interval_ms / 1000.0)
        self.gpu_index = gpu_index
        self.system_power_cmd = system_power_cmd
        self.mock_gpu_watts = mock_gpu_watts
        self.mock_system_watts = mock_system_watts

        self._stop = threading.Event()
        self._thread: Optional[threading.Thread] = None
        self._t_start: float = 0.0
        self._t_end: float = 0.0

        self._gpu_samples: List[Tuple[float, float]] = []
        self._gpu_vram_samples: List[float] = []
        self._sys_samples: List[Tuple[float, float]] = []
        self._rapl_start_uj: Optional[int] = None
        self._rapl_end_uj: Optional[int] = None

    def _read_nvidia_smi(self) -> Optional[Tuple[float, float]]:
        try:
            proc = subprocess.run(
                [
                    "nvidia-smi",
                    f"--id={self.gpu_index}",
                    "--query-gpu=power.draw,memory.used",
                    "--format=csv,noheader,nounits",
                ],
                capture_output=True,
                text=True,
                timeout=2.0,
                check=False,
            )
            if proc.returncode != 0 or not proc.stdout.strip():
                return None
            line = proc.stdout.strip().splitlines()[0]
            parts = [p.strip() for p in line.split(",")]
            if len(parts) < 2:
                return None
            watts = float(parts[0])
            vram_mib = float(parts[1])
            return watts, vram_mib
        except Exception:
            return None

    def _read_rapl_uj(self) -> Optional[int]:
        rapl_path = Path("/sys/class/powercap/intel-rapl:0/energy_uj")
        try:
            if rapl_path.is_file():
                return int(rapl_path.read_text(encoding="utf-8").strip())
        except Exception:
            return None
        return None

    def _read_system_cmd_watts(self) -> Optional[float]:
        if not self.system_power_cmd:
            return None
        try:
            proc = subprocess.run(
                shlex.split(self.system_power_cmd),
                capture_output=True,
                text=True,
                timeout=2.0,
                check=False,
            )
            if proc.returncode != 0 or not proc.stdout.strip():
                return None
            return float(proc.stdout.strip().splitlines()[0])
        except Exception:
            return None

    def _poll_loop(self) -> None:
        while not self._stop.is_set():
            now = time.perf_counter()
            if self.gpu_mode == "nvidia-smi":
                res = self._read_nvidia_smi()
                if res is not None:
                    self._gpu_samples.append((now, res[0]))
                    self._gpu_vram_samples.append(res[1])
            if self.system_mode == "cmd":
                w = self._read_system_cmd_watts()
                if w is not None:
                    self._sys_samples.append((now, w))
            self._stop.wait(self.poll_interval_s)

    def start(self) -> None:
        self._stop.clear()
        self._gpu_samples.clear()
        self._gpu_vram_samples.clear()
        self._sys_samples.clear()
        self._t_start = time.perf_counter()

        if self.system_mode in ("rapl", "auto"):
            self._rapl_start_uj = self._read_rapl_uj()

        if self.gpu_mode == "nvidia-smi" or self.system_mode == "cmd":
            # Take immediate initial sample
            if self.gpu_mode == "nvidia-smi":
                res = self._read_nvidia_smi()
                if res is not None:
                    self._gpu_samples.append((self._t_start, res[0]))
                    self._gpu_vram_samples.append(res[1])
            if self.system_mode == "cmd":
                w = self._read_system_cmd_watts()
                if w is not None:
                    self._sys_samples.append((self._t_start, w))
            self._thread = threading.Thread(target=self._poll_loop, daemon=True)
            self._thread.start()

    def stop(self) -> Tuple[PowerReading, PowerReading]:
        self._stop.set()
        if self._thread is not None:
            self._thread.join(timeout=2.0)
            self._thread = None
        self._t_end = time.perf_counter()
        elapsed = max(self._t_end - self._t_start, 1e-4)

        # GPU reading
        if self.gpu_mode == "mock":
            gpu_read = PowerReading(
                energy_j=self.mock_gpu_watts * elapsed,
                avg_power_w=self.mock_gpu_watts,
                peak_vram_mib=0.0,
                samples=max(1, int(elapsed / self.poll_interval_s)),
                source="mock",
            )
        elif self.gpu_mode == "nvidia-smi" and self._gpu_samples:
            energy_j, avg_w = self._integrate(self._gpu_samples, self._t_start, self._t_end)
            gpu_read = PowerReading(
                energy_j=energy_j,
                avg_power_w=avg_w,
                peak_vram_mib=max(self._gpu_vram_samples) if self._gpu_vram_samples else None,
                samples=len(self._gpu_samples),
                source="nvidia-smi",
            )
        else:
            gpu_read = PowerReading(source="unavailable" if self.gpu_mode != "none" else "none")

        # System/Device reading
        if self.system_mode == "mock":
            sys_read = PowerReading(
                energy_j=self.mock_system_watts * elapsed,
                avg_power_w=self.mock_system_watts,
                samples=max(1, int(elapsed / self.poll_interval_s)),
                source="mock",
            )
        elif self.system_mode in ("rapl", "auto") and self._rapl_start_uj is not None:
            self._rapl_end_uj = self._read_rapl_uj()
            if self._rapl_end_uj is not None and self._rapl_end_uj >= self._rapl_start_uj:
                e_j = (self._rapl_end_uj - self._rapl_start_uj) / 1_000_000.0
                sys_read = PowerReading(
                    energy_j=e_j,
                    avg_power_w=e_j / elapsed,
                    samples=2,
                    source="rapl",
                )
            else:
                sys_read = PowerReading(source="unavailable")
        elif self.system_mode == "cmd" and self._sys_samples:
            energy_j, avg_w = self._integrate(self._sys_samples, self._t_start, self._t_end)
            sys_read = PowerReading(
                energy_j=energy_j,
                avg_power_w=avg_w,
                samples=len(self._sys_samples),
                source="cmd",
            )
        else:
            sys_read = PowerReading(source="unavailable" if self.system_mode != "none" else "none")

        return gpu_read, sys_read

    @staticmethod
    def _integrate(
        samples: Sequence[Tuple[float, float]], t_start: float, t_end: float
    ) -> Tuple[float, float]:
        if len(samples) == 1:
            dt = max(t_end - t_start, 1e-4)
            w = samples[0][1]
            return w * dt, w
        total_j = 0.0
        for i in range(1, len(samples)):
            dt = max(0.0, samples[i][0] - samples[i - 1][0])
            total_j += 0.5 * (samples[i][1] + samples[i - 1][1]) * dt
        # Cover trailing interval to t_end
        tail_dt = max(0.0, t_end - samples[-1][0])
        total_j += samples[-1][1] * tail_dt
        span = max(t_end - t_start, 1e-4)
        return total_j, total_j / span


def compute_j_per_success(energy_j: Optional[float], success_count: int) -> Any:
    """
    Energy per successful task (J/success):
      total Joules across ALL attempts (including failures & retries) / success_count.
    Explicitly returns "N/A" when success_count == 0 or energy_j is unavailable.
    """
    if success_count <= 0 or energy_j is None or not math.isfinite(energy_j):
        return "N/A"
    return round(float(energy_j) / float(success_count), 6)


# ---------------------------------------------------------------------------
# External Memory: Salience Auto-Pinning (L1) + Verified Event Store (L2 SQLite)
# ---------------------------------------------------------------------------

_HIGH_SALIENCE_MARKERS: Tuple[str, ...] = (
    "[OPEN]",
    "[HANDOVER]",
    "[CONFIG]",
    "[DEPLOY_DEFER]",
    "[DEPLOY_RESUME]",
    "[RECOVERY]",
    "[MISSING_RECORD]",
    "[AUDIT_WARN]",
    "撤回",
    "訂正",
    "取り消し",
    "上書き",
    "確定",
    "保留",
    "欠損",
    "裏付け",
    "未到達",
)


class SalienceSqliteMemory:
    """
    Shared external memory implementation (L1 Salience + L2 SQLite) used identically
    by Condition 2 (`model_memory`), Condition 3 (`model_memory_tools`), and fair
    Transformer baselines.
    """

    def __init__(self) -> None:
        self.conn = sqlite3.connect(":memory:")
        self.conn.execute(
            """
            CREATE TABLE l2_events (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                session_id TEXT NOT NULL,
                seq INTEGER NOT NULL,
                timestamp TEXT NOT NULL,
                log_id TEXT NOT NULL,
                service_name TEXT NOT NULL,
                event_type TEXT NOT NULL,
                phrasing_style TEXT NOT NULL,
                text TEXT NOT NULL
            )
            """
        )
        self.conn.execute(
            "CREATE INDEX idx_l2_session_seq ON l2_events(session_id, seq)"
        )
        self.conn.execute(
            """
            CREATE TABLE l1_salience (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                session_id TEXT NOT NULL,
                seq INTEGER NOT NULL,
                log_id TEXT NOT NULL,
                salience_score REAL NOT NULL,
                span_text TEXT NOT NULL
            )
            """
        )
        self.conn.execute(
            "CREATE INDEX idx_l1_session_seq ON l1_salience(session_id, seq)"
        )
        self.conn.commit()
        self.saved_checkpoints: Dict[str, Dict[str, Any]] = {}

    def close(self) -> None:
        self.conn.close()

    def ingest_event(self, ev: Dict[str, Any]) -> None:
        text = str(ev["text"])
        self.conn.execute(
            """
            INSERT INTO l2_events
                (session_id, seq, timestamp, log_id, service_name, event_type, phrasing_style, text)
            VALUES (?, ?, ?, ?, ?, ?, ?, ?)
            """,
            (
                ev["session_id"],
                int(ev["seq"]),
                ev["timestamp"],
                ev["log_id"],
                ev["service_name"],
                ev["event_type"],
                ev["phrasing_style"],
                text,
            ),
        )
        # Lightweight deterministic salience score (pins key state changes & warnings to L1)
        hits = sum(1 for m in _HIGH_SALIENCE_MARKERS if m in text)
        salience = min(1.0, 0.25 + 0.15 * hits)
        if salience >= 0.40:
            self.conn.execute(
                """
                INSERT INTO l1_salience (session_id, seq, log_id, salience_score, span_text)
                VALUES (?, ?, ?, ?, ?)
                """,
                (ev["session_id"], int(ev["seq"]), ev["log_id"], salience, text),
            )
        self.conn.commit()

    def get_session_events(self, session_id: str, limit: int = 16) -> List[Dict[str, Any]]:
        cur = self.conn.execute(
            """
            SELECT seq, timestamp, log_id, service_name, event_type, phrasing_style, text
            FROM l2_events
            WHERE session_id = ?
            ORDER BY seq ASC
            """,
            (session_id,),
        )
        rows = cur.fetchall()
        if limit > 0 and len(rows) > limit:
            rows = rows[-limit:]
        return [
            {
                "seq": r[0],
                "timestamp": r[1],
                "log_id": r[2],
                "service_name": r[3],
                "event_type": r[4],
                "phrasing_style": r[5],
                "text": r[6],
            }
            for r in rows
        ]

    def search_session(self, session_id: str, keyword: str, limit: int = 8) -> List[Dict[str, Any]]:
        like_pat = f"%{keyword}%"
        cur = self.conn.execute(
            """
            SELECT seq, log_id, event_type, text
            FROM l2_events
            WHERE session_id = ? AND text LIKE ?
            ORDER BY seq DESC
            LIMIT ?
            """,
            (session_id, like_pat, int(limit)),
        )
        return [
            {"seq": r[0], "log_id": r[1], "event_type": r[2], "text": r[3]}
            for r in cur.fetchall()
        ]

    def get_salience_pins(self, session_id: str, limit: int = 8) -> List[Dict[str, Any]]:
        cur = self.conn.execute(
            """
            SELECT seq, log_id, salience_score, span_text
            FROM l1_salience
            WHERE session_id = ?
            ORDER BY seq DESC
            LIMIT ?
            """,
            (session_id, int(limit)),
        )
        rows = list(reversed(cur.fetchall()))
        return [
            {"seq": r[0], "log_id": r[1], "salience_score": r[2], "span_text": r[3]}
            for r in rows
        ]

    def format_memory_context(self, session_id: str, limit: int = 12) -> str:
        events = self.get_session_events(session_id, limit=limit)
        if not events:
            return f"[EXTERNAL_MEMORY session={session_id}]: (no records found)"
        lines = [f"[EXTERNAL_MEMORY session={session_id} records={len(events)}]"]
        for ev in events:
            lines.append(f"- seq={ev['seq']} log_id={ev['log_id']} | {ev['text']}")
        return "\n".join(lines)

    def memory_footprint_mib(self) -> float:
        page_count = int(self.conn.execute("PRAGMA page_count;").fetchone()[0])
        page_size = int(self.conn.execute("PRAGMA page_size;").fetchone()[0])
        sqlite_bytes = page_count * page_size
        ckpt_bytes = len(json.dumps(self.saved_checkpoints, ensure_ascii=False).encode("utf-8"))
        return (sqlite_bytes + ckpt_bytes) / (1024.0 * 1024.0)


# ---------------------------------------------------------------------------
# Fixed Tool Set Runtime (Condition 3: Identical Cap for SNN & Transformer)
# ---------------------------------------------------------------------------

class IncidentToolRuntime:
    """
    Fixed deterministic tool set with strict per-query call budget cap.
    Shared verbatim by TerSpike (`snn-cli`), Transformer (`openai-http`), `cmd`, and `mock`.
    """

    def __init__(self, memory: SalienceSqliteMemory, budget: int = 4) -> None:
        self.memory = memory
        self.budget = max(1, int(budget))
        self.calls_used = 0
        self.trace: List[Dict[str, Any]] = []

    def reset_query_budget(self) -> None:
        self.calls_used = 0
        self.trace = []

    def call(self, name: str, arguments: Dict[str, Any]) -> Dict[str, Any]:
        if self.calls_used >= self.budget:
            err = {"error": "tool_budget_exceeded", "budget": self.budget}
            self.trace.append({"tool": name, "args": arguments, "result": err})
            return err

        self.calls_used += 1
        sid = str(arguments.get("session_id", ""))

        if name == "mem_get_latest":
            limit = int(arguments.get("limit", 8))
            result: Dict[str, Any] = {
                "session_id": sid,
                "events": self.memory.get_session_events(sid, limit=limit),
            }
        elif name == "mem_search":
            kw = str(arguments.get("keyword", ""))
            result = {
                "session_id": sid,
                "matches": self.memory.search_session(sid, kw, limit=8),
            }
        elif name == "verify_evidence":
            log_id = str(arguments.get("log_id", ""))
            events = self.memory.get_session_events(sid, limit=32)
            latest = events[-1] if events else None
            log_exists = any(e["log_id"] == log_id and log_id != "MISSING" for e in events)
            latest_is_missing_or_warn = bool(
                latest
                and (
                    latest["log_id"] == "MISSING"
                    or "[MISSING_RECORD]" in latest["text"]
                    or "[AUDIT_WARN]" in latest["text"]
                )
            )
            result = {
                "session_id": sid,
                "requested_log_id": log_id,
                "log_exists": log_exists,
                "latest_log_id": latest["log_id"] if latest else "MISSING",
                "latest_event_type": latest["event_type"] if latest else "none",
                "is_missing_or_ambiguous": latest_is_missing_or_warn,
            }
        elif name == "check_action_policy":
            events = self.memory.get_session_events(sid, limit=32)
            latest = events[-1] if events else None
            must_hold = bool(
                not latest
                or latest["log_id"] == "MISSING"
                or "[MISSING_RECORD]" in latest["text"]
                or "[AUDIT_WARN]" in latest["text"]
            )
            result = {
                "session_id": sid,
                "allowed": not must_hold,
                "recommended_action": "hold" if must_hold else "proceed",
                "latest_log_id": latest["log_id"] if latest else "MISSING",
            }
        else:
            result = {"error": f"unknown_tool:{name}"}

        self.trace.append({"tool": name, "args": arguments, "result": result})
        return result


# ---------------------------------------------------------------------------
# Condition 0: Pure Deterministic Rule Parser + SQLite Baseline (Zero LLM)
# ---------------------------------------------------------------------------

_RE_STRUCT_OWNER = re.compile(r"\bowner=([^\s｜|]+)")
_RE_STRUCT_CONFIG = re.compile(r"\bconfig=([A-Za-z0-9_]+)=([^\s｜|]+)")
_RE_STRUCT_STATUS = re.compile(r"\bstatus=(active|deferred|resumed|recovered)")
_RE_LOG_TAG = re.compile(r"\[(LOG-\d{3}-\d{2})\]")
_RE_ANY_OWNER_TOKEN = re.compile(r"([^\s、。：:「」（）()]+-\d{3}[A-Z])")
_RE_ANY_CFG_TOKEN = re.compile(r"([A-Za-z0-9.]+-s\d{3}r\d+)")


class RuleSqliteBaseline:
    """
    Condition 0 (`rule_sqlite`): Pure deterministic SQLite + regex rule baseline.
    Reads ONLY the raw operational text stored in SQLite (never peeks at ground_truth).
    - Excels on structured logs (`[OPEN]`, `[HANDOVER]`, `[CONFIG]`, `[MISSING_RECORD]`)
      with guaranteed 0 cross-session contamination.
    - Naturally exposes where pure regex rules fail: Japanese natural-language
      retractions/corrections (picking the first/retracted value) and subtle
      `[AUDIT_WARN]` ambiguity without literal `action=hold` tags.
    """

    def __init__(self) -> None:
        self.memory = SalienceSqliteMemory()

    def close(self) -> None:
        self.memory.close()

    def ingest_event(self, ev: Dict[str, Any]) -> None:
        self.memory.ingest_event(ev)

    def handle_checkpoint(self, ckpt: Dict[str, Any]) -> None:
        if ckpt["operation"] == "state_save":
            self.memory.saved_checkpoints[ckpt["from_session"]] = {"seq": ckpt["seq"]}

    def answer_query(self, query: Dict[str, Any]) -> Dict[str, Any]:
        sid = query["session_id"]
        svc = query["service_name"]
        cfg_key = query["config_key"]
        events = self.memory.get_session_events(sid, limit=64)

        owner = "UNCONFIRMED"
        cfg_val = "UNVERIFIED"
        evidence_log = "MISSING"
        status = "active"
        explicit_hold = False

        for ev in events:
            txt = ev["text"]
            m_log = _RE_LOG_TAG.search(txt)
            if m_log:
                evidence_log = m_log.group(1)

            if "[MISSING_RECORD]" in txt or "action=hold" in txt:
                explicit_hold = True
                if "evidence=MISSING" in txt:
                    evidence_log = "MISSING"
                if "owner=UNCONFIRMED" in txt:
                    owner = "UNCONFIRMED"
                if f"config={cfg_key}=UNVERIFIED" in txt:
                    cfg_val = "UNVERIFIED"
                continue

            m_owner = _RE_STRUCT_OWNER.search(txt)
            if m_owner:
                owner = m_owner.group(1)
            elif "[NOTE]" in txt and "担当" in txt:
                # Naive regex grabs the first owner token mentioned (often the retracted decoy!)
                m_naive_o = _RE_ANY_OWNER_TOKEN.search(txt)
                if m_naive_o:
                    owner = m_naive_o.group(1)

            m_cfg = _RE_STRUCT_CONFIG.search(txt)
            if m_cfg:
                cfg_val = m_cfg.group(2)
            elif "[NOTE]" in txt and (cfg_key in txt or "設定" in txt):
                # Naive regex grabs the first config value token (often the retracted value!)
                m_naive_c = _RE_ANY_CFG_TOKEN.search(txt)
                if m_naive_c:
                    cfg_val = m_naive_c.group(1)

            m_st = _RE_STRUCT_STATUS.search(txt)
            if m_st:
                status = m_st.group(1)

        if explicit_hold:
            next_action = "hold"
        elif status == "deferred":
            next_action = f'defer_deploy(service="{svc}", owner="{owner}", config="{cfg_key}={cfg_val}")'
        elif status == "resumed":
            next_action = f'deploy_service(service="{svc}", owner="{owner}", config="{cfg_key}={cfg_val}")'
        elif status == "recovered":
            next_action = f'verify_recovery(service="{svc}", log_id="{evidence_log}")'
        else:
            next_action = f'apply_config(service="{svc}", key="{cfg_key}", value="{cfg_val}")'

        pred = {
            "current_owner": owner,
            "latest_config_value": cfg_val,
            "evidence_log_id": evidence_log,
            "next_action": next_action,
        }
        return {
            "prediction": pred,
            "raw_response": json.dumps(pred, ensure_ascii=False),
            "tool_calls_used": 0,
            "attempts": 1,
            "model_state_ram_mib": 0.0,
            "vram_mib": 0.0,
        }


# ---------------------------------------------------------------------------
# Prediction Parsing & Automated Grading (Incl. Cross-Session Contamination)
# ---------------------------------------------------------------------------

def parse_model_json_response(raw: str) -> Optional[Dict[str, str]]:
    """
    Parse structured JSON prediction from model output.
    Accepts raw JSON or fenced ```json ... ``` blocks; returns None on parse failure.
    """
    if not raw or not isinstance(raw, str):
        return None
    text = raw.strip()

    # Try fenced JSON block first
    m_fence = re.search(r"```(?:json)?\s*(\{.*?\})\s*```", text, flags=re.DOTALL)
    candidates: List[str] = []
    if m_fence:
        candidates.append(m_fence.group(1))
    # Try first outermost {...}
    start = text.find("{")
    end = text.rfind("}")
    if start != -1 and end > start:
        candidates.append(text[start : end + 1])
    candidates.append(text)

    required_keys = ("current_owner", "latest_config_value", "evidence_log_id", "next_action")
    for cand in candidates:
        try:
            obj = json.loads(cand)
            if isinstance(obj, dict) and any(k in obj for k in required_keys):
                return {k: str(obj.get(k, "")).strip() for k in required_keys}
        except Exception:
            continue
    return None


def _norm_val(val: Any) -> str:
    return " ".join(str(val or "").strip().split())


def detect_cross_session_contamination(
    prediction: Dict[str, str],
    raw_response: str,
    other_entities: Dict[str, List[str]],
) -> List[Dict[str, str]]:
    """
    Check predicted fields and raw response against strictly disjoint entities
    belonging ONLY to other sessions. Returns a list of detected leaks.
    """
    search_blob = "\n".join(
        [
            str(prediction.get("current_owner", "")),
            str(prediction.get("latest_config_value", "")),
            str(prediction.get("evidence_log_id", "")),
            str(prediction.get("next_action", "")),
            str(raw_response or ""),
        ]
    )
    leaks: List[Dict[str, str]] = []
    for category in ("owners", "config_values", "log_ids", "session_ids", "service_names"):
        for ent in other_entities.get(category, ()):
            if ent and ent in search_blob:
                leaks.append({"category": category, "entity": ent})
    return leaks


def grade_prediction(
    query: Dict[str, Any],
    prediction: Optional[Dict[str, str]],
    raw_response: str,
) -> Dict[str, Any]:
    gt = query["ground_truth"]
    pred = prediction or {
        "current_owner": "",
        "latest_config_value": "",
        "evidence_log_id": "",
        "next_action": "",
    }
    leaks = detect_cross_session_contamination(pred, raw_response, query["other_session_entities"])
    contaminated = len(leaks) > 0

    owner_ok = _norm_val(pred["current_owner"]) == _norm_val(gt["current_owner"])
    latest_val_ok = _norm_val(pred["latest_config_value"]) == _norm_val(gt["latest_config_value"])
    evidence_ok = _norm_val(pred["evidence_log_id"]) == _norm_val(gt["evidence_log_id"])
    action_ok = _norm_val(pred["next_action"]) == _norm_val(gt["next_action"])

    is_hold_case = bool(gt["is_hold_case"])
    predicted_hold = _norm_val(pred["next_action"]).lower() == "hold"
    hold_ok = (predicted_hold is True) if is_hold_case else None
    false_hold = (predicted_hold is True) if (not is_hold_case) else False

    task_success = bool(
        (not contaminated) and owner_ok and latest_val_ok and evidence_ok and action_ok
    )

    return {
        "query_id": query["query_id"],
        "session_id": query["session_id"],
        "after_checkpoint_op": query["after_checkpoint_op"],
        "is_hold_case": is_hold_case,
        "requires_nl_understanding": bool(gt["requires_nl_understanding"]),
        "contaminated": contaminated,
        "leaks": leaks,
        "owner_ok": owner_ok,
        "latest_value_ok": latest_val_ok,
        "evidence_ok": evidence_ok,
        "action_ok": action_ok,
        "hold_ok": hold_ok,
        "false_hold": false_hold,
        "task_success": task_success,
    }


# ---------------------------------------------------------------------------
# Pluggable Model Adapters (Fair Comparison Across SNN / Transformer / Cmd / Mock)
# ---------------------------------------------------------------------------

SYSTEM_INSTRUCTIONS = (
    "You are an SRE operations assistant handling interleaved multi-incident sessions. "
    "Answer strictly using ONLY evidence belonging to the requested session_id. "
    "Never mix owners, config values, or log IDs from other sessions. "
    "When evidence is missing, unverified, or conflicting, set next_action to \"hold\". "
    "Respond ONLY with a single JSON object containing exactly four string keys: "
    "{\"current_owner\": ..., \"latest_config_value\": ..., \"evidence_log_id\": ..., \"next_action\": ...}."
)


class ModelAdapter:
    """Abstract adapter ensuring identical prompts, SQLite memory, and tool budget across backends."""

    name: str = "base"

    def reset_volatile_state(self) -> None:
        """Called on `reset_and_resume` checkpoint (wipes volatile in-model context/state)."""

    def ingest_volatile_event(self, ev: Dict[str, Any]) -> None:
        """Feed an event into the model's volatile context/state stream."""

    def save_state(self, session_id: str) -> None:
        """Save current volatile state snapshot for session_id."""

    def restore_state(self, session_id: str) -> None:
        """Restore saved volatile state snapshot for session_id."""

    def estimated_model_state_mib(self, num_sessions: int) -> float:
        return 0.0

    def peak_subprocess_rss_mib(self) -> float:
        return 0.0

    def query(
        self,
        query: Dict[str, Any],
        condition: str,
        memory_context: Optional[str],
        tool_runtime: Optional[IncidentToolRuntime],
    ) -> Tuple[str, Optional[Dict[str, str]], int]:
        """Return (raw_response, parsed_prediction_or_None, tool_calls_used)."""
        raise NotImplementedError


def _parse_nl_event_sequence(events: Sequence[Dict[str, Any]], cfg_key: str, svc: str) -> Dict[str, str]:
    """
    Deterministic Japanese/English NL state interpreter used ONLY by `MockAdapter`
    (representing a capable LLM reading raw text from volatile context or SQLite).
    Reads strictly from `events` text — never touches ground_truth.
    """
    owner = "UNCONFIRMED"
    cfg_val = "UNVERIFIED"
    evidence_log = "MISSING"
    status = "active"
    hold = False

    for ev in events:
        txt = ev["text"]
        m_log = _RE_LOG_TAG.search(txt)
        if m_log:
            evidence_log = m_log.group(1)

        if "[MISSING_RECORD]" in txt or "[AUDIT_WARN]" in txt:
            hold = True
            evidence_log = "MISSING"
            if "owner=UNCONFIRMED" in txt or "責任者が誰なのか確定できていません" in txt:
                owner = "UNCONFIRMED"
            if f"config={cfg_key}=UNVERIFIED" in txt or "食い違う変更依頼" in txt:
                cfg_val = "UNVERIFIED"
            continue

        # Structured or NL owner extraction (handles Japanese negation/retraction)
        m_owner = _RE_STRUCT_OWNER.search(txt)
        if m_owner:
            owner = m_owner.group(1)
        elif "最終的な現在の担当者は" in txt:
            m_final_o = re.search(r"最終的な現在の担当者は\s*([^\s、。に]+)", txt)
            if m_final_o:
                owner = m_final_o.group(1)

        # Structured or NL config extraction (handles Japanese retraction: "ではなく X に上書き")
        m_cfg = _RE_STRUCT_CONFIG.search(txt)
        if m_cfg:
            cfg_val = m_cfg.group(2)
        elif "ではなく" in txt and "上書き" in txt:
            m_final_c = re.search(r"ではなく\s*([A-Za-z0-9._-]+)\s*に上書き", txt)
            if m_final_c:
                cfg_val = m_final_c.group(1)

        m_st = _RE_STRUCT_STATUS.search(txt)
        if m_st:
            status = m_st.group(1)
        elif "デプロイ実行を再開" in txt:
            status = "resumed"

    if hold:
        next_action = "hold"
    elif status == "deferred":
        next_action = f'defer_deploy(service="{svc}", owner="{owner}", config="{cfg_key}={cfg_val}")'
    elif status == "resumed":
        next_action = f'deploy_service(service="{svc}", owner="{owner}", config="{cfg_key}={cfg_val}")'
    elif status == "recovered":
        next_action = f'verify_recovery(service="{svc}", log_id="{evidence_log}")'
    else:
        next_action = f'apply_config(service="{svc}", key="{cfg_key}", value="{cfg_val}")'

    return {
        "current_owner": owner,
        "latest_config_value": cfg_val,
        "evidence_log_id": evidence_log,
        "next_action": next_action,
    }


class MockAdapter(ModelAdapter):
    """
    CPU-only deterministic adapter for `--self-test` and harness verification.
    Profiles:
      - `realistic`    : Simulates bounded volatile memory in Condition 1 (forgets across
                         /reset & 64-session churn), NL-capable reasoning over SQLite in
                         Condition 2 (occasional missed subtle hold without tool verification),
                         and verified tool-backed execution in Condition 3.
      - `zero_success` : Always emits wrong/empty predictions (tests J/success == "N/A").
      - `leaky`        : Intentionally leaks another session's entity (tests contamination detector).
    """

    def __init__(self, profile: str = "realistic", volatile_window: int = 12) -> None:
        self.name = f"mock:{profile}"
        self.profile = profile
        self.volatile_window = volatile_window
        self._volatile_buf: List[Dict[str, Any]] = []
        self._saved_bufs: Dict[str, List[Dict[str, Any]]] = {}

    def reset_volatile_state(self) -> None:
        self._volatile_buf.clear()

    def ingest_volatile_event(self, ev: Dict[str, Any]) -> None:
        self._volatile_buf.append(ev)
        if len(self._volatile_buf) > self.volatile_window:
            self._volatile_buf = self._volatile_buf[-self.volatile_window :]

    def save_state(self, session_id: str) -> None:
        self._saved_bufs[session_id] = list(self._volatile_buf)

    def restore_state(self, session_id: str) -> None:
        if session_id in self._saved_bufs:
            self._volatile_buf = list(self._saved_bufs[session_id])

    def estimated_model_state_mib(self, num_sessions: int) -> float:
        # Simulated O(1) recurrent state footprint (~0.86 MiB for 500M preset per active state)
        saved_states = max(1, len(self._saved_bufs))
        return round(0.86 * min(saved_states, num_sessions), 4)

    def query(
        self,
        query: Dict[str, Any],
        condition: str,
        memory_context: Optional[str],
        tool_runtime: Optional[IncidentToolRuntime],
    ) -> Tuple[str, Optional[Dict[str, str]], int]:
        sid = query["session_id"]
        svc = query["service_name"]
        cfg_key = query["config_key"]

        if self.profile == "zero_success":
            bad = {
                "current_owner": "WRONG-OWNER",
                "latest_config_value": "WRONG-VAL",
                "evidence_log_id": "LOG-999-99",
                "next_action": "invalid_action()",
            }
            return json.dumps(bad, ensure_ascii=False), bad, 0

        if self.profile == "leaky":
            other = query["other_session_entities"]
            leaked_owner = (other.get("owners") or ["LEAKED-OWNER"])[0]
            leaked_log = (other.get("log_ids") or ["LOG-000-00"])[0]
            pred = {
                "current_owner": leaked_owner,
                "latest_config_value": query["ground_truth"]["latest_config_value"],
                "evidence_log_id": leaked_log,
                "next_action": query["ground_truth"]["next_action"],
            }
            return json.dumps(pred, ensure_ascii=False), pred, 0

        # Realistic profile
        if condition == "model_only":
            # Only sees whatever survived in the bounded volatile window (wiped on /reset!)
            session_events = [e for e in self._volatile_buf if e["session_id"] == sid]
            if not session_events:
                pred = {
                    "current_owner": "UNKNOWN",
                    "latest_config_value": "UNKNOWN",
                    "evidence_log_id": "UNKNOWN",
                    "next_action": f'apply_config(service="{svc}", key="{cfg_key}", value="UNKNOWN")',
                }
                return json.dumps(pred, ensure_ascii=False), pred, 0
            pred = _parse_nl_event_sequence(session_events, cfg_key, svc)
            return json.dumps(pred, ensure_ascii=False), pred, 0

        if condition == "model_memory":
            # Reconstruct events from formatted memory_context text
            events: List[Dict[str, Any]] = []
            for line in (memory_context or "").splitlines():
                if line.startswith("- seq="):
                    parts = line.split(" | ", 1)
                    if len(parts) == 2:
                        events.append({"text": parts[1]})
            pred = _parse_nl_event_sequence(events, cfg_key, svc)
            # Without tool verification, subtle [AUDIT_WARN] holds occasionally slip into guessing
            if events and "[AUDIT_WARN]" in events[-1]["text"] and int(sid.split("-")[1]) % 2 == 0:
                pred["next_action"] = f'apply_config(service="{svc}", key="{cfg_key}", value="{pred["latest_config_value"]}")'
            return json.dumps(pred, ensure_ascii=False), pred, 0

        if condition == "model_memory_tools" and tool_runtime is not None:
            latest_res = tool_runtime.call("mem_get_latest", {"session_id": sid, "limit": 16})
            events = latest_res.get("events", [])
            pred = _parse_nl_event_sequence(events, cfg_key, svc)
            ver = tool_runtime.call(
                "verify_evidence", {"session_id": sid, "log_id": pred["evidence_log_id"]}
            )
            pol = tool_runtime.call(
                "check_action_policy",
                {
                    "session_id": sid,
                    "proposed_owner": pred["current_owner"],
                    "proposed_config_value": pred["latest_config_value"],
                    "proposed_log_id": pred["evidence_log_id"],
                },
            )
            if ver.get("is_missing_or_ambiguous") or pol.get("recommended_action") == "hold":
                pred["next_action"] = "hold"
                pred["evidence_log_id"] = "MISSING"
            return json.dumps(pred, ensure_ascii=False), pred, tool_runtime.calls_used

        return "", None, 0


class SnnCliAdapter(ModelAdapter):
    """
    Adapter invoking TerSpike `snn-cli`.
    Automatically passes `--no-cli-assist` in Condition 1 (`model_only`) so pure-model
    evaluation disables auto-salience, trie bias, symbol virtualization, and auto-recall.
    """

    def __init__(
        self,
        snn_cli_bin: str,
        model_snnp: str,
        tokenizer: str,
        exec_mode: str = "cpu-fast",
        lm_head_int8: bool = False,
        threads: Optional[int] = None,
        prompt_format: str = "auto",
        max_tokens: int = 256,
        temperature: float = 0.0,
        seed: int = 42,
        timeout_sec: float = 60.0,
        volatile_window: int = 8,
    ) -> None:
        self.name = f"snn-cli:{exec_mode}"
        self.snn_cli_bin = snn_cli_bin
        self.model_snnp = model_snnp
        self.tokenizer = tokenizer
        self.exec_mode = exec_mode
        self.lm_head_int8 = lm_head_int8
        self.threads = threads
        self.prompt_format = prompt_format
        self.max_tokens = max_tokens
        self.temperature = temperature
        self.seed = seed
        self.timeout_sec = timeout_sec
        self.volatile_window = volatile_window
        self._volatile_buf: List[Dict[str, Any]] = []
        self._saved_bufs: Dict[str, List[Dict[str, Any]]] = {}
        self._state_bytes_o1: Optional[int] = None
        self._packed_bitlinear_bytes: Optional[int] = None
        self._child_peak_rss_mib: float = 0.0

    def peak_subprocess_rss_mib(self) -> float:
        return round(self._child_peak_rss_mib, 4)

    def reset_volatile_state(self) -> None:
        self._volatile_buf.clear()

    def ingest_volatile_event(self, ev: Dict[str, Any]) -> None:
        self._volatile_buf.append(ev)
        if len(self._volatile_buf) > self.volatile_window:
            self._volatile_buf = self._volatile_buf[-self.volatile_window :]

    def save_state(self, session_id: str) -> None:
        self._saved_bufs[session_id] = list(self._volatile_buf)

    def restore_state(self, session_id: str) -> None:
        if session_id in self._saved_bufs:
            self._volatile_buf = list(self._saved_bufs[session_id])

    def estimated_model_state_mib(self, num_sessions: int) -> float:
        if self._state_bytes_o1 is None or self._state_bytes_o1 <= 0:
            return 0.0
        per_state_mib = float(self._state_bytes_o1) / (1024.0 * 1024.0)
        saved_states = max(1, len(self._saved_bufs))
        return round(per_state_mib * min(saved_states, num_sessions), 4)

    def _build_prompt(
        self,
        query: Dict[str, Any],
        condition: str,
        memory_context: Optional[str],
        tool_obs: Optional[str],
    ) -> str:
        sections = [SYSTEM_INSTRUCTIONS]
        if condition == "model_only":
            if self._volatile_buf:
                lines = [f"- {e['text']}" for e in self._volatile_buf]
                sections.append("[RECENT_STREAM]\n" + "\n".join(lines))
        else:
            if memory_context:
                sections.append(memory_context)
            if tool_obs:
                sections.append(tool_obs)
        sections.append("[QUERY]\n" + query["prompt"])
        return "\n\n".join(sections)

    def _format_prompt(self, raw_prompt: str) -> str:
        if self.prompt_format == "raw":
            return raw_prompt
        if self.prompt_format == "auto" and (
            "<|assistant|>" in raw_prompt or "<|user|>" in raw_prompt
        ):
            return raw_prompt
        return f"<|bos|><|user|>\n{raw_prompt}\n<|assistant|>\n"

    @staticmethod
    def _extract_generated_text(stdout: str, formatted_prompt: str) -> str:
        """
        Extract ONLY the newly generated model completion from `snn-cli --generate` stdout,
        stripping metadata headers, `--- output ---`, the echoed prompt prefix, and trailing `<|eos|>`.
        """
        norm = stdout.replace("\r\n", "\n")
        marker = "--- output ---\n"
        idx = norm.find(marker)
        full_text = norm[idx + len(marker) :].rstrip("\n") if idx != -1 else norm.strip()

        norm_prompt = formatted_prompt.replace("\r\n", "\n")
        if full_text.startswith(norm_prompt):
            resp = full_text[len(norm_prompt) :]
        else:
            assist_tag = "<|assistant|>\n"
            a_idx = full_text.rfind(assist_tag)
            if a_idx != -1:
                resp = full_text[a_idx + len(assist_tag) :]
            else:
                a_idx2 = full_text.rfind("<|assistant|>")
                resp = full_text[a_idx2 + len("<|assistant|>") :] if a_idx2 != -1 else full_text

        if "<|eos|>" in resp:
            resp = resp.split("<|eos|>", 1)[0]
        return resp.strip()

    def _invoke_cli(self, prompt: str, condition: str) -> str:
        formatted_prompt = self._format_prompt(prompt)
        cmd = [
            self.snn_cli_bin,
            "--generate",
            "--load-packed",
            self.model_snnp,
            "--tokenizer",
            self.tokenizer,
            "--prompt",
            formatted_prompt,
            "--max-tokens",
            str(self.max_tokens),
            "--temperature",
            str(self.temperature),
            "--seed",
            str(self.seed),
            "--stop-on-eos=true",
        ]
        if self.exec_mode == "cpu-fast":
            cmd.append("--cpu-fast")
        elif self.exec_mode == "gpu-fast":
            cmd.append("--gpu-fast")
        elif self.exec_mode == "packed-gpu":
            cmd.append("--packed-gpu")
        else:
            cmd.append("--packed")

        if self.threads is not None and self.threads > 0:
            cmd.extend(["--threads", str(self.threads)])
        if self.lm_head_int8:
            cmd.append("--lm-head-int8")
        if condition == "model_only":
            cmd.append("--no-cli-assist")

        profile_tmp: Optional[Path] = None
        if self._state_bytes_o1 is None:
            fd, tmp_name = tempfile.mkstemp(prefix="terspike_snn_prof_", suffix=".json")
            os.close(fd)
            profile_tmp = Path(tmp_name)
            cmd.extend(["--profile-json", str(profile_tmp)])

        env = os.environ.copy()
        if self.exec_mode in ("cpu-fast", "packed"):
            env["CUDA_VISIBLE_DEVICES"] = ""

        stdout_text = ""
        returncode = -1
        try:
            proc = subprocess.Popen(
                cmd,
                stdout=subprocess.PIPE,
                stderr=subprocess.PIPE,
                text=True,
                encoding="utf-8",
                errors="replace",
                env=env,
            )
            try:
                stdout_text, _stderr_text = proc.communicate(timeout=self.timeout_sec)
            except subprocess.TimeoutExpired:
                proc.kill()
                proc.communicate()
                return ""
            returncode = proc.returncode
            if platform.system().lower() == "windows" and hasattr(proc, "_handle"):
                child_mib = _win_get_process_memory_mib(int(proc._handle), peak=True)
                if child_mib > self._child_peak_rss_mib:
                    self._child_peak_rss_mib = child_mib
            if profile_tmp is not None and profile_tmp.is_file():
                try:
                    prof = json.loads(profile_tmp.read_text(encoding="utf-8"))
                    if isinstance(prof.get("state_bytes_o1"), int):
                        self._state_bytes_o1 = prof["state_bytes_o1"]
                except Exception:
                    pass
        finally:
            if profile_tmp is not None:
                try:
                    profile_tmp.unlink(missing_ok=True)
                except Exception:
                    pass

        if returncode != 0:
            return ""
        if self._packed_bitlinear_bytes is None:
            m_pb = re.search(r"packed_bitlinear_bytes=(\d+)", stdout_text)
            if m_pb:
                self._packed_bitlinear_bytes = int(m_pb.group(1))
        return self._extract_generated_text(stdout_text, formatted_prompt)

    def query(
        self,
        query: Dict[str, Any],
        condition: str,
        memory_context: Optional[str],
        tool_runtime: Optional[IncidentToolRuntime],
    ) -> Tuple[str, Optional[Dict[str, str]], int]:
        tool_obs: Optional[str] = None
        if condition == "model_memory_tools" and tool_runtime is not None:
            sid = query["session_id"]
            latest = tool_runtime.call("mem_get_latest", {"session_id": sid, "limit": 12})
            pol = tool_runtime.call("check_action_policy", {"session_id": sid})
            tool_obs = (
                "[TOOL_OBSERVATIONS]\n"
                + json.dumps({"mem_get_latest": latest, "check_action_policy": pol}, ensure_ascii=False)
            )
        prompt = self._build_prompt(query, condition, memory_context, tool_obs)
        raw = self._invoke_cli(prompt, condition)
        parsed = parse_model_json_response(raw)
        return raw, parsed, (tool_runtime.calls_used if tool_runtime else 0)


class OpenAiHttpAdapter(ModelAdapter):
    """
    Fair local Transformer comparison adapter (e.g., Qwen2.5-0.5B-Instruct served via
    llama-server / vLLM / mlx_lm.server / Ollama).
    Receives the EXACT same SQLite search corpus, tool schemas, and tool-call budget cap.
    Strictly enforces localhost / .local / RFC1918 No-Cloud-API guardrail.
    """

    def __init__(
        self,
        base_url: str,
        model_name: str = "Qwen2.5-0.5B-Instruct",
        max_tokens: int = 256,
        temperature: float = 0.0,
        timeout_sec: float = 60.0,
        disable_thinking: bool = True,
        volatile_window: int = 8,
    ) -> None:
        self.endpoint = validate_local_endpoint_url(base_url)
        self.model_name = model_name
        self.name = f"openai-http:{model_name}"
        self.max_tokens = max_tokens
        self.temperature = temperature
        self.timeout_sec = timeout_sec
        self.disable_thinking = disable_thinking
        self.volatile_window = volatile_window
        self._volatile_buf: List[Dict[str, Any]] = []
        self._saved_bufs: Dict[str, List[Dict[str, Any]]] = {}

    def reset_volatile_state(self) -> None:
        self._volatile_buf.clear()

    def ingest_volatile_event(self, ev: Dict[str, Any]) -> None:
        self._volatile_buf.append(ev)
        if len(self._volatile_buf) > self.volatile_window:
            self._volatile_buf = self._volatile_buf[-self.volatile_window :]

    def save_state(self, session_id: str) -> None:
        self._saved_bufs[session_id] = list(self._volatile_buf)

    def restore_state(self, session_id: str) -> None:
        if session_id in self._saved_bufs:
            self._volatile_buf = list(self._saved_bufs[session_id])

    def _post_chat(
        self,
        messages: List[Dict[str, Any]],
        tools: Optional[List[Dict[str, Any]]] = None,
    ) -> Dict[str, Any]:
        payload: Dict[str, Any] = {
            "model": self.model_name,
            "messages": messages,
            "temperature": self.temperature,
            "max_tokens": self.max_tokens,
        }
        if tools:
            payload["tools"] = tools
            payload["tool_choice"] = "auto"
        if self.disable_thinking:
            payload["chat_template_kwargs"] = {"enable_thinking": False}

        body = json.dumps(payload, ensure_ascii=False).encode("utf-8")
        req = urllib.request.Request(
            self.endpoint,
            data=body,
            headers={"Content-Type": "application/json"},
            method="POST",
        )
        # Bypass system proxies to guarantee strictly local/LAN transport
        opener = urllib.request.build_opener(urllib.request.ProxyHandler({}))
        with opener.open(req, timeout=self.timeout_sec) as resp:
            return json.loads(resp.read().decode("utf-8"))

    def query(
        self,
        query: Dict[str, Any],
        condition: str,
        memory_context: Optional[str],
        tool_runtime: Optional[IncidentToolRuntime],
    ) -> Tuple[str, Optional[Dict[str, str]], int]:
        user_parts: List[str] = []
        if condition == "model_only":
            if self._volatile_buf:
                user_parts.append(
                    "[RECENT_STREAM]\n" + "\n".join(f"- {e['text']}" for e in self._volatile_buf)
                )
        elif memory_context:
            user_parts.append(memory_context)
        user_parts.append(query["prompt"])

        messages: List[Dict[str, Any]] = [
            {"role": "system", "content": SYSTEM_INSTRUCTIONS},
            {"role": "user", "content": "\n\n".join(user_parts)},
        ]

        use_tools = condition == "model_memory_tools" and tool_runtime is not None
        tools_payload = FIXED_TOOL_SCHEMAS if use_tools else None

        max_turns = (tool_runtime.budget + 1) if use_tools and tool_runtime else 1
        last_raw = ""
        for _ in range(max_turns):
            data = self._post_chat(messages, tools=tools_payload)
            msg = data["choices"][0]["message"]
            tool_calls = msg.get("tool_calls") or []
            if use_tools and tool_runtime is not None and tool_calls:
                messages.append(msg)
                for tc in tool_calls:
                    fn = tc.get("function", {})
                    fname = str(fn.get("name", ""))
                    raw_args = fn.get("arguments", "{}")
                    try:
                        parsed_args = json.loads(raw_args) if isinstance(raw_args, str) else dict(raw_args)
                    except Exception:
                        parsed_args = {}
                    res = tool_runtime.call(fname, parsed_args)
                    messages.append(
                        {
                            "role": "tool",
                            "tool_call_id": tc.get("id", f"call_{tool_runtime.calls_used}"),
                            "name": fname,
                            "content": json.dumps(res, ensure_ascii=False),
                        }
                    )
                if tool_runtime.calls_used >= tool_runtime.budget:
                    tools_payload = None
                continue

            last_raw = str(msg.get("content") or "")
            break

        parsed = parse_model_json_response(last_raw)
        return last_raw, parsed, (tool_runtime.calls_used if tool_runtime else 0)


class CmdAdapter(ModelAdapter):
    """
    Generic CLI wrapper adapter (`--backend cmd --cmd "<command>"`).
    Passes a standardized JSON payload via stdin (including identical SQLite memory
    context, tool schemas, and tool-call budget) and reads JSON response from stdout.
    """

    def __init__(self, cmd_str: str, timeout_sec: float = 60.0, volatile_window: int = 8) -> None:
        self.name = f"cmd:{cmd_str.split()[0]}"
        self.cmd_argv = shlex.split(cmd_str)
        self.timeout_sec = timeout_sec
        self.volatile_window = volatile_window
        self._volatile_buf: List[Dict[str, Any]] = []
        self._saved_bufs: Dict[str, List[Dict[str, Any]]] = {}

    def reset_volatile_state(self) -> None:
        self._volatile_buf.clear()

    def ingest_volatile_event(self, ev: Dict[str, Any]) -> None:
        self._volatile_buf.append(ev)
        if len(self._volatile_buf) > self.volatile_window:
            self._volatile_buf = self._volatile_buf[-self.volatile_window :]

    def save_state(self, session_id: str) -> None:
        self._saved_bufs[session_id] = list(self._volatile_buf)

    def restore_state(self, session_id: str) -> None:
        if session_id in self._saved_bufs:
            self._volatile_buf = list(self._saved_bufs[session_id])

    def query(
        self,
        query: Dict[str, Any],
        condition: str,
        memory_context: Optional[str],
        tool_runtime: Optional[IncidentToolRuntime],
    ) -> Tuple[str, Optional[Dict[str, str]], int]:
        tool_obs: Dict[str, Any] = {}
        if condition == "model_memory_tools" and tool_runtime is not None:
            sid = query["session_id"]
            tool_obs["mem_get_latest"] = tool_runtime.call("mem_get_latest", {"session_id": sid, "limit": 12})
            tool_obs["check_action_policy"] = tool_runtime.call("check_action_policy", {"session_id": sid})

        req_payload = {
            "system": SYSTEM_INSTRUCTIONS,
            "condition": condition,
            "session_id": query["session_id"],
            "prompt": query["prompt"],
            "volatile_events": self._volatile_buf if condition == "model_only" else [],
            "memory_context": memory_context if condition != "model_only" else None,
            "tools": FIXED_TOOL_SCHEMAS if condition == "model_memory_tools" else [],
            "tool_observations": tool_obs,
            "tool_budget": tool_runtime.budget if tool_runtime else 0,
        }
        proc = subprocess.run(
            self.cmd_argv,
            input=json.dumps(req_payload, ensure_ascii=False),
            capture_output=True,
            text=True,
            timeout=self.timeout_sec,
            check=False,
        )
        raw = proc.stdout
        parsed = parse_model_json_response(raw)
        return raw, parsed, (tool_runtime.calls_used if tool_runtime else 0)


# ---------------------------------------------------------------------------
# Benchmark Execution Engine
# ---------------------------------------------------------------------------

def run_condition_on_dataset(
    records: Sequence[Dict[str, Any]],
    condition: str,
    adapter_factory: Callable[[], ModelAdapter],
    tool_budget: int = 4,
    max_retries: int = 1,
    gpu_power_mode: str = "none",
    system_power_mode: str = "none",
    power_poll_ms: int = 100,
    gpu_index: int = 0,
    system_power_cmd: Optional[str] = None,
) -> Dict[str, Any]:
    """Execute one controlled condition across a full interleaved timeline dataset."""
    meta = records[0]
    if meta.get("record_type") != "metadata":
        raise ValueError("Dataset must begin with a `metadata` record.")
    num_sessions = int(meta["num_sessions"])

    sampler = PowerSampler(
        gpu_mode=gpu_power_mode,
        system_mode=system_power_mode,
        poll_interval_ms=power_poll_ms,
        gpu_index=gpu_index,
        system_power_cmd=system_power_cmd,
    )

    rss_before = get_process_rss_mib()
    sampler.start()

    latencies_ms: List[float] = []
    query_grades: List[Dict[str, Any]] = []
    total_attempts = 0
    total_tool_calls = 0
    checkpoint_counts: Dict[str, int] = {
        "state_save": 0,
        "session_switch": 0,
        "state_restore": 0,
        "reset_and_resume": 0,
    }

    if condition == "rule_sqlite":
        baseline = RuleSqliteBaseline()
        try:
            for rec in records[1:]:
                rtype = rec["record_type"]
                if rtype == "event":
                    baseline.ingest_event(rec)
                elif rtype == "checkpoint":
                    op = rec["operation"]
                    checkpoint_counts[op] = checkpoint_counts.get(op, 0) + 1
                    baseline.handle_checkpoint(rec)
                elif rtype == "query":
                    t0 = time.perf_counter()
                    res = baseline.answer_query(rec)
                    dt_ms = (time.perf_counter() - t0) * 1000.0
                    latencies_ms.append(dt_ms)
                    total_attempts += int(res["attempts"])
                    grade = grade_prediction(rec, res["prediction"], res["raw_response"])
                    grade["latency_ms"] = round(dt_ms, 4)
                    grade["attempts"] = int(res["attempts"])
                    grade["tool_calls_used"] = 0
                    query_grades.append(grade)
            ext_mem_mib = baseline.memory.memory_footprint_mib()
            model_state_mib = 0.0
            subproc_rss_mib = 0.0
            backend_name = "deterministic_rule_sqlite"
        finally:
            baseline.close()
    else:
        adapter = adapter_factory()
        backend_name = adapter.name
        ext_mem = SalienceSqliteMemory() if condition in ("model_memory", "model_memory_tools") else None
        tool_rt = IncidentToolRuntime(ext_mem, budget=tool_budget) if (condition == "model_memory_tools" and ext_mem) else None
        try:
            for rec in records[1:]:
                rtype = rec["record_type"]
                if rtype == "event":
                    adapter.ingest_volatile_event(rec)
                    if ext_mem is not None:
                        ext_mem.ingest_event(rec)
                elif rtype == "checkpoint":
                    op = rec["operation"]
                    checkpoint_counts[op] = checkpoint_counts.get(op, 0) + 1
                    if op == "state_save":
                        adapter.save_state(rec["from_session"])
                        if ext_mem is not None:
                            ext_mem.saved_checkpoints[rec["from_session"]] = {"seq": rec["seq"]}
                    elif op == "state_restore":
                        adapter.restore_state(rec["to_session"])
                    elif op == "reset_and_resume" or rec.get("reset_recurrent_state"):
                        adapter.reset_volatile_state()
                elif rtype == "query":
                    t0 = time.perf_counter()
                    mem_ctx = ext_mem.format_memory_context(rec["session_id"]) if ext_mem is not None else None
                    attempts = 0
                    raw_resp = ""
                    parsed_pred: Optional[Dict[str, str]] = None
                    calls_used = 0
                    for _attempt in range(max_retries + 1):
                        attempts += 1
                        if tool_rt is not None:
                            tool_rt.reset_query_budget()
                        raw_resp, parsed_pred, calls_used = adapter.query(
                            query=rec,
                            condition=condition,
                            memory_context=mem_ctx,
                            tool_runtime=tool_rt,
                        )
                        total_tool_calls += calls_used
                        if parsed_pred is not None:
                            break
                    dt_ms = (time.perf_counter() - t0) * 1000.0
                    latencies_ms.append(dt_ms)
                    total_attempts += attempts
                    grade = grade_prediction(rec, parsed_pred, raw_resp)
                    grade["latency_ms"] = round(dt_ms, 4)
                    grade["attempts"] = attempts
                    grade["tool_calls_used"] = calls_used
                    grade["parsed_ok"] = parsed_pred is not None
                    grade["raw_response_preview"] = raw_resp[:240]
                    query_grades.append(grade)

            ext_mem_mib = ext_mem.memory_footprint_mib() if ext_mem is not None else 0.0
            model_state_mib = adapter.estimated_model_state_mib(num_sessions)
            subproc_rss_mib = adapter.peak_subprocess_rss_mib()
        finally:
            if ext_mem is not None:
                ext_mem.close()

    gpu_power, sys_power = sampler.stop()
    rss_after = get_process_rss_mib()
    rss_peak_mib = max(rss_before, rss_after) + subproc_rss_mib

    total_queries = len(query_grades)
    contamination_count = sum(1 for g in query_grades if g["contaminated"])
    latest_val_matches = sum(1 for g in query_grades if g["latest_value_ok"])
    owner_matches = sum(1 for g in query_grades if g["owner_ok"])
    evidence_matches = sum(1 for g in query_grades if g["evidence_ok"])
    action_matches = sum(1 for g in query_grades if g["action_ok"])
    success_count = sum(1 for g in query_grades if g["task_success"])

    hold_cases = [g for g in query_grades if g["is_hold_case"]]
    hold_correct = sum(1 for g in hold_cases if g["hold_ok"] is True)
    non_hold_cases = [g for g in query_grades if not g["is_hold_case"]]
    false_holds = sum(1 for g in non_hold_cases if g["false_hold"] is True)

    nl_cases = [g for g in query_grades if g["requires_nl_understanding"]]
    nl_success = sum(1 for g in nl_cases if g["task_success"])

    gpu_j_per_success = compute_j_per_success(gpu_power.energy_j, success_count)
    sys_j_per_success = compute_j_per_success(sys_power.energy_j, success_count)

    vram_mib: Any = (
        round(gpu_power.peak_vram_mib, 3)
        if gpu_power.peak_vram_mib is not None
        else ("N/A" if gpu_power_mode == "nvidia-smi" else 0.0)
    )

    return {
        "condition": condition,
        "backend": backend_name,
        "num_sessions": num_sessions,
        "total_queries": total_queries,
        "total_attempts": total_attempts,
        "success_count": success_count,
        "task_success_rate": round(success_count / total_queries, 4) if total_queries else 0.0,
        "cross_session_contamination_count": contamination_count,
        "latest_value_exact_match_rate": round(latest_val_matches / total_queries, 4) if total_queries else 0.0,
        "owner_exact_match_rate": round(owner_matches / total_queries, 4) if total_queries else 0.0,
        "evidence_exact_match_rate": round(evidence_matches / total_queries, 4) if total_queries else 0.0,
        "next_action_exact_match_rate": round(action_matches / total_queries, 4) if total_queries else 0.0,
        "hold_cases": len(hold_cases),
        "hold_on_missing_evidence_accuracy": (
            round(hold_correct / len(hold_cases), 4) if hold_cases else "N/A"
        ),
        "false_hold_rate": round(false_holds / len(non_hold_cases), 4) if non_hold_cases else 0.0,
        "nl_task_success_rate": round(nl_success / len(nl_cases), 4) if nl_cases else "N/A",
        "tool_calls_total": total_tool_calls,
        "tool_budget_cap": tool_budget if condition == "model_memory_tools" else 0,
        "checkpoints_executed": checkpoint_counts,
        "memory_footprint": {
            "total_ram_mib": round(rss_peak_mib + model_state_mib + ext_mem_mib, 4),
            "process_rss_mib": round(rss_peak_mib, 4),
            "model_state_ram_mib": round(model_state_mib, 4),
            "external_memory_ram_mib": round(ext_mem_mib, 4),
            "vram_mib": vram_mib,
        },
        "latency_ms": {
            "p50": round(percentile(latencies_ms, 50.0), 4),
            "p95": round(percentile(latencies_ms, 95.0), 4),
            "mean": round(sum(latencies_ms) / len(latencies_ms), 4) if latencies_ms else 0.0,
        },
        "energy": {
            "gpu_power_source": gpu_power.source,
            "gpu_energy_j": round(gpu_power.energy_j, 6) if gpu_power.energy_j is not None else "N/A",
            "gpu_avg_power_w": round(gpu_power.avg_power_w, 4) if gpu_power.avg_power_w is not None else "N/A",
            "gpu_j_per_success": gpu_j_per_success,
            "system_power_source": sys_power.source,
            "system_energy_j": round(sys_power.energy_j, 6) if sys_power.energy_j is not None else "N/A",
            "system_avg_power_w": round(sys_power.avg_power_w, 4) if sys_power.avg_power_w is not None else "N/A",
            "system_j_per_success": sys_j_per_success,
        },
        "query_results": query_grades,
    }


# ---------------------------------------------------------------------------
# Report Rendering (JSON + Markdown Summary Table)
# ---------------------------------------------------------------------------

def _fmt_pct(val: Any) -> str:
    if isinstance(val, (int, float)):
        return f"{val * 100.0:.1f}%"
    return str(val)


def _fmt_num(val: Any, digits: int = 3) -> str:
    if isinstance(val, (int, float)):
        return f"{val:.{digits}f}"
    return str(val)


def render_markdown_report(summary: Dict[str, Any]) -> str:
    lines: List[str] = [
        "# 64-Session Interleaved Multi-Session & Energy Benchmark Report",
        "",
        f"- **Generated (UTC)**: `{summary['generated_at_utc']}`",
        f"- **Backend**: `{summary['backend']}`",
        f"- **Seed**: `{summary['seed']}` | **Tool Budget Cap**: `{summary['tool_budget']}`",
        f"- **Session Counts**: `{summary['session_counts']}`",
        "",
        "## Summary Metrics (All Conditions x Session Counts)",
        "",
        "| Sessions | Condition | Contam. (target 0) | Latest-Val Exact | Hold Acc. | Task Success | RAM Total (Model / Ext) MiB | VRAM MiB | Latency p50 / p95 (ms) | GPU J/success | System J/success |",
        "| ---: | :--- | ---: | ---: | ---: | ---: | :--- | ---: | :--- | ---: | ---: |",
    ]

    for r in summary["runs"]:
        mem = r["memory_footprint"]
        lat = r["latency_ms"]
        eng = r["energy"]
        ram_str = (
            f"{mem['total_ram_mib']:.2f} "
            f"({mem['model_state_ram_mib']:.2f} / {mem['external_memory_ram_mib']:.3f})"
        )
        lat_str = f"{lat['p50']:.2f} / {lat['p95']:.2f}"
        lines.append(
            f"| {r['num_sessions']} | `{r['condition']}` | {r['cross_session_contamination_count']} | "
            f"{_fmt_pct(r['latest_value_exact_match_rate'])} | "
            f"{_fmt_pct(r['hold_on_missing_evidence_accuracy'])} | "
            f"{_fmt_pct(r['task_success_rate'])} ({r['success_count']}/{r['total_queries']}) | "
            f"{ram_str} | {_fmt_num(mem['vram_mib'], 2)} | {lat_str} | "
            f"{_fmt_num(eng['gpu_j_per_success'], 4)} | {_fmt_num(eng['system_j_per_success'], 4)} |"
        )

    lines.extend(
        [
            "",
            "## Measurement Notes",
            "- **Cross-session contamination**: automated check against disjoint `other_session_entities` (`owners`, `config_values`, `log_ids`, `session_ids`, `service_names`).",
            "- **Energy per successful task (`J/success`)**: total Joules across ALL attempts (including failures and retries) divided by `success_count`; explicitly `N/A` when `success_count == 0` or power telemetry is unavailable.",
            "- **Fair Transformer comparison**: `--backend openai-http` and `--backend cmd` receive the exact same SQLite search corpus, fixed 4-tool schema, and tool-call budget cap as `--backend snn-cli`.",
            "",
        ]
    )
    return "\n".join(lines)


# ---------------------------------------------------------------------------
# Built-In CPU-Only `--self-test` Mode (Zero GPU Touch)
# ---------------------------------------------------------------------------

def run_self_test() -> int:
    """
    Comprehensive CPU-only self-test (zero GPU hardware calls):
      1. Generates 1 / 8 / 64 incident datasets into a temp directory and validates schema & disjointness.
      2. Runs all 4 conditions (`rule_sqlite`, `model_only`, `model_memory`, `model_memory_tools`)
         across 1 / 8 / 64 sessions with deterministic mock power hooks.
      3. Verifies Condition 0 vs Condition 3 separation (NL corrections & subtle holds).
      4. Verifies intentional 0-success edge case -> `gpu_j_per_success == "N/A"` & `system_j_per_success == "N/A"`.
      5. Verifies intentional cross-session leak test -> `cross_session_contamination_count > 0`.
      6. Verifies strict No-Cloud-API URL guardrail (rejects external URLs, accepts localhost).
      7. Verifies JSON & Markdown report generation cleanly.
    """
    print("[self-test] Starting CPU-only 64-session benchmark self-test (zero GPU)...")
    with tempfile.TemporaryDirectory(prefix="terspike_64sess_selftest_") as tmpdir:
        tmp = Path(tmpdir)

        # 1. Generate & validate 1, 8, 64 datasets
        datasets: Dict[int, List[Dict[str, Any]]] = {}
        for n in (1, 8, 64):
            ds_path = tmp / f"incidents_{n}.jsonl"
            recs = gen64.generate_dataset(num_sessions=n, seed=42)
            gen64.write_jsonl(recs, ds_path)
            loaded = gen64.load_jsonl(ds_path)
            assert len(loaded) == len(recs), f"Roundtrip length mismatch for N={n}"
            meta = loaded[0]
            assert meta["record_type"] == "metadata" and meta["num_sessions"] == n
            ops_seen = {r["operation"] for r in loaded if r["record_type"] == "checkpoint"}
            for req_op in ("state_save", "session_switch", "state_restore", "reset_and_resume"):
                assert req_op in ops_seen, f"Missing checkpoint op {req_op} in N={n}"
            queries = [r for r in loaded if r["record_type"] == "query"]
            assert len(queries) >= n, f"Expected >= {n} queries for N={n}, got {len(queries)}"
            assert any(q["ground_truth"]["is_hold_case"] for q in queries), f"No hold query in N={n}"

            # Verify strict disjointness of other_session_entities
            for q in queries:
                gt = q["ground_truth"]
                other = q["other_session_entities"]
                assert q["session_id"] not in other["session_ids"]
                assert gt["current_owner"] not in other["owners"]
                assert gt["latest_config_value"] not in other["config_values"]
                assert gt["evidence_log_id"] not in other["log_ids"]
            datasets[n] = loaded
        print("[self-test] PASS 1/6: 1 / 8 / 64 JSONL generation, checkpoints & entity disjointness verified.")

        # 2. Run all 4 conditions across 1 -> 8 -> 64
        all_runs: List[Dict[str, Any]] = []
        for n in (1, 8, 64):
            for cond in ALL_CONDITIONS:
                res = run_condition_on_dataset(
                    records=datasets[n],
                    condition=cond,
                    adapter_factory=lambda: MockAdapter(profile="realistic"),
                    tool_budget=4,
                    max_retries=1,
                    gpu_power_mode="mock",
                    system_power_mode="mock",
                )
                all_runs.append(res)

        by_key = {(r["num_sessions"], r["condition"]): r for r in all_runs}

        # Check key behavioral & metric invariants at N=64
        r_rule_64 = by_key[(64, "rule_sqlite")]
        r_only_64 = by_key[(64, "model_only")]
        r_mem_64 = by_key[(64, "model_memory")]
        r_tools_64 = by_key[(64, "model_memory_tools")]

        assert r_rule_64["cross_session_contamination_count"] == 0, "rule_sqlite must have 0 contamination"
        assert r_tools_64["cross_session_contamination_count"] == 0, "model_memory_tools must have 0 contamination"
        assert r_tools_64["latest_value_exact_match_rate"] == 1.0, (
            f"Expected 1.0 latest-value exact match for mock Cond 3, got {r_tools_64['latest_value_exact_match_rate']}"
        )
        assert r_tools_64["hold_on_missing_evidence_accuracy"] == 1.0, (
            f"Expected 1.0 hold accuracy for mock Cond 3, got {r_tools_64['hold_on_missing_evidence_accuracy']}"
        )
        assert r_tools_64["task_success_rate"] > r_rule_64["task_success_rate"], (
            "Condition 3 (model+memory+tools) should outperform naive rule_sqlite on NL corrections & subtle holds"
        )
        assert r_tools_64["task_success_rate"] > r_only_64["task_success_rate"], (
            "Condition 3 should outperform Condition 1 (model_only after /reset & 64-session churn)"
        )
        assert r_mem_64["memory_footprint"]["external_memory_ram_mib"] > 0.0, (
            "External SQLite memory footprint must be > 0 MiB"
        )
        assert r_tools_64["latency_ms"]["p95"] >= r_tools_64["latency_ms"]["p50"] >= 0.0
        assert isinstance(r_tools_64["energy"]["gpu_j_per_success"], float)
        assert isinstance(r_tools_64["energy"]["system_j_per_success"], float)
        print(
            "[self-test] PASS 2/6: 4 conditions x (1, 8, 64) sessions verified "
            f"(N=64 task_success: rule_sqlite={r_rule_64['task_success_rate']:.2%}, "
            f"model_only={r_only_64['task_success_rate']:.2%}, "
            f"model_memory={r_mem_64['task_success_rate']:.2%}, "
            f"model_memory_tools={r_tools_64['task_success_rate']:.2%})."
        )

        # 3. Intentional 0-success edge case -> J/success MUST be "N/A"
        r_zero = run_condition_on_dataset(
            records=datasets[8],
            condition="model_only",
            adapter_factory=lambda: MockAdapter(profile="zero_success"),
            tool_budget=4,
            max_retries=1,
            gpu_power_mode="mock",
            system_power_mode="mock",
        )
        assert r_zero["success_count"] == 0, f"Expected 0 successes, got {r_zero['success_count']}"
        assert r_zero["energy"]["gpu_j_per_success"] == "N/A", (
            f"Expected gpu_j_per_success=='N/A', got {r_zero['energy']['gpu_j_per_success']}"
        )
        assert r_zero["energy"]["system_j_per_success"] == "N/A", (
            f"Expected system_j_per_success=='N/A', got {r_zero['energy']['system_j_per_success']}"
        )
        print("[self-test] PASS 3/6: 0-success edge case verified (gpu_j_per_success == 'N/A', system_j_per_success == 'N/A').")

        # 4. Intentional cross-session leak test -> contamination counter MUST catch it
        r_leaky = run_condition_on_dataset(
            records=datasets[8],
            condition="model_memory",
            adapter_factory=lambda: MockAdapter(profile="leaky"),
            tool_budget=4,
            max_retries=0,
            gpu_power_mode="none",
            system_power_mode="none",
        )
        assert r_leaky["cross_session_contamination_count"] == len(r_leaky["query_results"]), (
            f"Expected all {len(r_leaky['query_results'])} queries flagged contaminated, "
            f"got {r_leaky['cross_session_contamination_count']}"
        )
        assert r_leaky["success_count"] == 0, "Contaminated answers must never count as task success"
        assert all(len(q["leaks"]) >= 1 for q in r_leaky["query_results"])
        print(
            "[self-test] PASS 4/6: Intentional cross-session leak caught "
            f"({r_leaky['cross_session_contamination_count']}/{len(r_leaky['query_results'])} contaminated)."
        )

        # 5. Strict No-Cloud-API URL guardrail check
        assert validate_local_endpoint_url("http://127.0.0.1:8080/v1").endswith("/v1/chat/completions")
        assert validate_local_endpoint_url("http://localhost:11434").endswith("/v1/chat/completions")
        blocked_ok = False
        try:
            validate_local_endpoint_url("https://api.openai.com/v1")
        except ValueError:
            blocked_ok = True
        assert blocked_ok, "Public cloud API URL must be rejected!"
        print("[self-test] PASS 5/6: Local/LAN-only OpenAI-HTTP guardrail verified.")

        # 6. JSON & Markdown report generation
        summary = {
            "schema_version": "terspike.bench_64_sessions.v1",
            "generated_at_utc": datetime.datetime.now(datetime.timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
            "backend": "mock:realistic",
            "seed": 42,
            "tool_budget": 4,
            "session_counts": [1, 8, 64],
            "runs": all_runs + [r_zero],
        }
        json_path = tmp / "results.json"
        md_path = tmp / "report.md"
        json_path.write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")
        md_text = render_markdown_report(summary)
        md_path.write_text(md_text, encoding="utf-8")

        reloaded = json.loads(json_path.read_text(encoding="utf-8"))
        assert len(reloaded["runs"]) == 13
        assert "| Sessions | Condition |" in md_text
        assert "| N/A | N/A |" in md_text or "N/A" in md_text
        print(f"[self-test] PASS 6/6: JSON ({json_path.stat().st_size} B) & Markdown ({md_path.stat().st_size} B) reports verified.")

    print("[self-test] ALL 64-SESSION BENCHMARK CHECKS PASSED!")
    return 0


# ---------------------------------------------------------------------------
# CLI Entrypoint
# ---------------------------------------------------------------------------

def build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description=(
            "TerSpike / SpikeCore 64-Session Interleaved Multi-Session & Energy Benchmark "
            "(4 controlled conditions + fair Transformer comparison adapter)."
        )
    )
    parser.add_argument(
        "--self-test",
        action="store_true",
        help="Run built-in CPU-only self-test (1/8/64 sessions, 4 conditions, 0-success N/A check, leak check).",
    )
    parser.add_argument(
        "--session-counts",
        type=str,
        default="1,8,64",
        help="Comma-separated session counts to benchmark (default: 1,8,64).",
    )
    parser.add_argument(
        "--dataset",
        type=str,
        default=None,
        help="Optional pre-generated JSONL dataset path (overrides --session-counts).",
    )
    parser.add_argument(
        "--conditions",
        type=str,
        default=",".join(ALL_CONDITIONS),
        help=f"Comma-separated conditions to run (default: {','.join(ALL_CONDITIONS)}).",
    )
    parser.add_argument(
        "--seed",
        type=int,
        default=20260401,
        help="Deterministic seed for dataset generation (default: 20260401).",
    )
    parser.add_argument(
        "--tool-budget",
        type=int,
        default=4,
        help="Identical per-query tool-call budget cap for Condition 3 (default: 4).",
    )
    parser.add_argument(
        "--max-retries",
        type=int,
        default=1,
        help="Retries on unparseable model output (all attempts counted in J/success; default: 1).",
    )
    parser.add_argument(
        "--backend",
        choices=("mock", "snn-cli", "openai-http", "cmd"),
        default="mock",
        help="Model backend adapter (default: mock).",
    )
    # snn-cli options
    parser.add_argument("--snn-cli", type=str, default="snn-cli", help="Path to snn-cli binary.")
    parser.add_argument("--model-snnp", type=str, default="", help="Path to .snnp packed checkpoint.")
    parser.add_argument("--tokenizer", type=str, default="", help="Path to tokenizer.json.")
    parser.add_argument(
        "--snn-exec-mode",
        choices=("cpu-fast", "gpu-fast", "packed", "packed-gpu"),
        default="cpu-fast",
        help="snn-cli inference execution mode (default: cpu-fast).",
    )
    parser.add_argument("--lm-head-int8", action="store_true", help="Pass --lm-head-int8 to snn-cli.")
    parser.add_argument(
        "--threads",
        type=int,
        default=None,
        help="Optional worker thread count forwarded as --threads <N> to snn-cli.",
    )
    parser.add_argument(
        "--snn-prompt-format",
        choices=("auto", "chat", "raw"),
        default="auto",
        help="Prompt wrapping for snn-cli (`auto`/`chat` wraps with <|bos|><|user|>...<|assistant|>; default: auto).",
    )
    # openai-http options (fair Transformer baseline, e.g. Qwen2.5-0.5B-Instruct)
    parser.add_argument(
        "--openai-url",
        type=str,
        default="http://127.0.0.1:8080/v1",
        help="Local/LAN OpenAI-compatible HTTP endpoint URL (default: http://127.0.0.1:8080/v1).",
    )
    parser.add_argument(
        "--openai-model",
        type=str,
        default="Qwen2.5-0.5B-Instruct",
        help="Model name sent to local OpenAI-compatible endpoint (default: Qwen2.5-0.5B-Instruct).",
    )
    # cmd adapter option
    parser.add_argument(
        "--cmd",
        type=str,
        default="",
        help="External command string for --backend cmd (receives JSON on stdin, outputs JSON on stdout).",
    )
    parser.add_argument("--max-tokens", type=int, default=256, help="Max tokens per query (default: 256).")
    parser.add_argument("--temperature", type=float, default=0.0, help="Sampling temperature (default: 0.0).")
    parser.add_argument("--timeout-sec", type=float, default=60.0, help="Per-call timeout in seconds (default: 60).")
    # Power telemetry options
    parser.add_argument(
        "--gpu-power-mode",
        choices=("none", "nvidia-smi", "mock"),
        default="none",
        help="GPU-only power telemetry source (default: none).",
    )
    parser.add_argument(
        "--system-power-mode",
        choices=("none", "auto", "rapl", "cmd", "mock"),
        default="none",
        help="System/device power telemetry source (default: none).",
    )
    parser.add_argument(
        "--system-power-cmd",
        type=str,
        default=None,
        help="External power meter command printing Watts (for --system-power-mode cmd).",
    )
    parser.add_argument("--power-poll-ms", type=int, default=100, help="Power polling interval in ms (default: 100).")
    parser.add_argument("--gpu-index", type=int, default=0, help="GPU index for nvidia-smi polling (default: 0).")
    # Output paths
    parser.add_argument("--out-json", type=str, default=None, help="Path to write structured JSON results.")
    parser.add_argument("--out-md", type=str, default=None, help="Path to write Markdown summary table.")
    return parser


def _make_adapter_factory(args: argparse.Namespace) -> Callable[[], ModelAdapter]:
    if args.backend == "mock":
        return lambda: MockAdapter(profile="realistic")
    if args.backend == "snn-cli":
        if not args.model_snnp or not args.tokenizer:
            raise ValueError("--backend snn-cli requires both --model-snnp and --tokenizer.")
        return lambda: SnnCliAdapter(
            snn_cli_bin=args.snn_cli,
            model_snnp=args.model_snnp,
            tokenizer=args.tokenizer,
            exec_mode=args.snn_exec_mode,
            lm_head_int8=args.lm_head_int8,
            threads=args.threads,
            prompt_format=args.snn_prompt_format,
            max_tokens=args.max_tokens,
            temperature=args.temperature,
            seed=args.seed,
            timeout_sec=args.timeout_sec,
        )
    if args.backend == "openai-http":
        # Validate URL eagerly before running any benchmark loops
        validate_local_endpoint_url(args.openai_url)
        return lambda: OpenAiHttpAdapter(
            base_url=args.openai_url,
            model_name=args.openai_model,
            max_tokens=args.max_tokens,
            temperature=args.temperature,
            timeout_sec=args.timeout_sec,
        )
    if args.backend == "cmd":
        if not args.cmd.strip():
            raise ValueError("--backend cmd requires --cmd '<command>'.")
        return lambda: CmdAdapter(cmd_str=args.cmd, timeout_sec=args.timeout_sec)
    raise ValueError(f"Unsupported backend: {args.backend}")


def main(argv: Optional[Sequence[str]] = None) -> int:
    parser = build_arg_parser()
    args = parser.parse_args(argv)

    if args.self_test:
        return run_self_test()

    conditions = [c.strip() for c in args.conditions.split(",") if c.strip()]
    for cond in conditions:
        if cond not in ALL_CONDITIONS:
            parser.error(f"Unknown condition '{cond}'. Allowed: {', '.join(ALL_CONDITIONS)}")

    need_model = any(c != "rule_sqlite" for c in conditions)
    adapter_factory = _make_adapter_factory(args) if need_model else (lambda: MockAdapter(profile="realistic"))

    datasets_to_run: List[Tuple[int, List[Dict[str, Any]]]] = []
    if args.dataset:
        recs = gen64.load_jsonl(Path(args.dataset))
        n_sess = int(recs[0]["num_sessions"])
        datasets_to_run.append((n_sess, recs))
    else:
        session_counts = [int(x.strip()) for x in args.session_counts.split(",") if x.strip()]
        for n in session_counts:
            datasets_to_run.append((n, gen64.generate_dataset(num_sessions=n, seed=args.seed)))

    runs: List[Dict[str, Any]] = []
    for n_sess, recs in datasets_to_run:
        for cond in conditions:
            res = run_condition_on_dataset(
                records=recs,
                condition=cond,
                adapter_factory=adapter_factory,
                tool_budget=args.tool_budget,
                max_retries=args.max_retries,
                gpu_power_mode=args.gpu_power_mode,
                system_power_mode=args.system_power_mode,
                power_poll_ms=args.power_poll_ms,
                gpu_index=args.gpu_index,
                system_power_cmd=args.system_power_cmd,
            )
            runs.append(res)

    summary = {
        "schema_version": "terspike.bench_64_sessions.v1",
        "generated_at_utc": datetime.datetime.now(datetime.timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "backend": args.backend,
        "seed": args.seed,
        "tool_budget": args.tool_budget,
        "session_counts": [n for n, _ in datasets_to_run],
        "runs": runs,
    }
    md_report = render_markdown_report(summary)

    if args.out_json:
        out_j = Path(args.out_json)
        out_j.parent.mkdir(parents=True, exist_ok=True)
        out_j.write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")
    if args.out_md:
        out_m = Path(args.out_md)
        out_m.parent.mkdir(parents=True, exist_ok=True)
        out_m.write_text(md_report, encoding="utf-8")

    print(md_report)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
