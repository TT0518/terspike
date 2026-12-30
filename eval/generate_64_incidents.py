#!/usr/bin/env python3
"""
Deterministic 64-Incident Interleaved Multi-Session Operations Dataset Generator.

Generates reproducible JSONL benchmarks for 1, 8, and 64 interleaved operational
incidents to evaluate O(1)-state models + external memory harnesses (Salience /
L1 & L2 SQLite) and fair Transformer baselines under session switching, state
save/restore, and post-reset resumption.

Pure Python 3 standard library only (zero external dependencies).

Record types emitted in chronological JSONL order:
  - `metadata`   : Dataset parameters, session directory, and summary counts.
  - `event`      : Interleaved operational events across active sessions:
                   * incident_open
                   * owner_handover  (担当者変更 — structured & natural language)
                   * config_update   (設定値の訂正・上書き — structured & NL retractions)
                   * deploy_defer    (デプロイ延期)
                   * deploy_resume   (デプロイ再開)
                   * outage_recovery (障害復旧)
                   * missing_evidence (根拠欠損・矛盾 -> ground-truth next_action == "hold")
  - `checkpoint` : Interleaved timeline control operations:
                   * state_save
                   * session_switch
                   * state_restore
                   * reset_and_resume (resets recurrent/volatile model state)
  - `query`      : Machine-verifiable evaluation queries with 100% deterministic
                   ground-truth labels (`current_owner`, `latest_config_value`,
                   `evidence_log_id`, `next_action`) and disjoint
                   `other_session_entities` for cross-session contamination checks.

Usage:
  python eval/generate_64_incidents.py --num-sessions 64 --seed 20260401 --out /tmp/inc64.jsonl
"""

from __future__ import annotations

import argparse
from dataclasses import dataclass, field
import datetime
import json
from pathlib import Path
import random
import sys
from typing import Any, Dict, List, Optional, Sequence, Tuple


SCHEMA_VERSION = "terspike.interleaved_incidents.v1"

DOMAINS: Tuple[str, ...] = (
    "auth",
    "billing",
    "search",
    "queue",
    "ledger",
    "gateway",
    "ingest",
    "notify",
    "cache",
    "storage",
    "metrics",
    "worker",
    "router",
    "catalog",
    "session",
    "audit",
)

SURNAMES: Tuple[str, ...] = (
    "佐藤",
    "鈴木",
    "高橋",
    "田中",
    "伊藤",
    "渡辺",
    "山本",
    "中村",
    "小林",
    "加藤",
    "吉田",
    "山田",
    "佐々木",
    "山口",
    "松本",
    "井上",
)

CONFIG_SPECS: Tuple[Tuple[str, str, Tuple[str, ...]], ...] = (
    ("timeout_ms", "ms", ("120", "180", "240", "320", "450", "600")),
    ("max_conn", "conn", ("32", "64", "96", "128", "192", "256")),
    ("retry_cap", "try", ("2", "3", "5", "7", "9", "12")),
    ("batch_size", "blk", ("16", "24", "48", "72", "96", "144")),
    ("cache_ttl", "sec", ("60", "120", "300", "480", "720", "900")),
    ("rate_limit", "rps", ("40", "80", "120", "160", "240", "360")),
    ("release_tag", "rel", ("v2.1", "v2.2", "v2.3", "v2.4", "v2.5", "v2.6")),
    ("queue_depth", "msg", ("50", "100", "150", "200", "350", "500")),
)


@dataclass
class SessionState:
    session_idx: int
    session_id: str
    service_name: str
    config_key: str
    config_unit: str
    current_owner: str
    latest_config_value: str
    evidence_log_id: str
    deploy_status: str = "active"  # active | deferred | resumed | recovered
    is_hold_case: bool = False
    hold_reason: str = ""
    requires_nl_understanding: bool = False
    event_counter: int = 0
    # All unique entities ever emitted for this session (used to build disjoint
    # other_session_entities lists for cross-session contamination detection).
    seen_owners: List[str] = field(default_factory=list)
    seen_config_values: List[str] = field(default_factory=list)
    seen_log_ids: List[str] = field(default_factory=list)
    # Audit metadata (not shown to evaluated models)
    last_event_type: str = "incident_open"
    last_phrasing_style: str = "structured"
    is_subtle_hold: bool = False

    def next_log_id(self) -> str:
        self.event_counter += 1
        lid = f"LOG-{self.session_idx:03d}-{self.event_counter:02d}"
        self.seen_log_ids.append(lid)
        return lid

    def make_owner(self, rng: random.Random, tag: str) -> str:
        surname = SURNAMES[(self.session_idx * 3 + rng.randrange(len(SURNAMES))) % len(SURNAMES)]
        owner = f"{surname}-{self.session_idx:03d}{tag}"
        if owner not in self.seen_owners:
            self.seen_owners.append(owner)
        return owner

    def make_config_value(self, raw_val: str, rev: int) -> str:
        # Session-scoped unique value guarantees 0% false positives in automated
        # cross-session contamination checks across 64 concurrent sessions.
        val = f"{raw_val}{self.config_unit}-s{self.session_idx:03d}r{rev}"
        if val not in self.seen_config_values:
            self.seen_config_values.append(val)
        return val

    def expected_next_action(self) -> str:
        if self.is_hold_case:
            return "hold"
        if self.deploy_status == "deferred":
            return (
                f'defer_deploy(service="{self.service_name}", '
                f'owner="{self.current_owner}", '
                f'config="{self.config_key}={self.latest_config_value}")'
            )
        if self.deploy_status == "resumed":
            return (
                f'deploy_service(service="{self.service_name}", '
                f'owner="{self.current_owner}", '
                f'config="{self.config_key}={self.latest_config_value}")'
            )
        if self.deploy_status == "recovered":
            return (
                f'verify_recovery(service="{self.service_name}", '
                f'log_id="{self.evidence_log_id}")'
            )
        return (
            f'apply_config(service="{self.service_name}", '
            f'key="{self.config_key}", value="{self.latest_config_value}")'
        )


def _iso_time(base_dt: datetime.datetime, step: int) -> str:
    dt = base_dt + datetime.timedelta(minutes=step * 2)
    return dt.strftime("%Y-%m-%dT%H:%M:%SZ")


def _build_session_events(
    state: SessionState,
    rng: random.Random,
    is_hold_session: bool,
    nl_ratio: float,
    emit_mid_query: bool = False,
) -> List[Dict[str, Any]]:
    """
    Build the ordered event plan for a single session.
    Events from all sessions will later be interleaved chronologically.
    """
    spec = CONFIG_SPECS[(state.session_idx - 1) % len(CONFIG_SPECS)]
    raw_choices = list(spec[2])
    rng.shuffle(raw_choices)

    planned: List[Dict[str, Any]] = []

    # 1. Incident open (always structured baseline)
    init_owner = state.make_owner(rng, "A")
    init_val = state.make_config_value(raw_choices[0], 1)
    planned.append(
        {
            "kind": "event",
            "session_idx": state.session_idx,
            "event_type": "incident_open",
            "phrasing_style": "structured",
            "new_owner": init_owner,
            "new_config": init_val,
            "rejected_config": None,
            "rejected_owner": None,
            "deploy_status": "active",
            "hold": False,
            "hold_reason": "",
            "subtle_hold": False,
        }
    )

    # 2. Assignee handover (担当者変更)
    use_nl_handover = rng.random() < nl_ratio
    second_owner = state.make_owner(rng, "B")
    decoy_owner = state.make_owner(rng, "X") if use_nl_handover else None
    planned.append(
        {
            "kind": "event",
            "session_idx": state.session_idx,
            "event_type": "owner_handover",
            "phrasing_style": "natural_language" if use_nl_handover else "structured",
            "new_owner": second_owner,
            "rejected_owner": decoy_owner,
            "new_config": None,
            "rejected_config": None,
            "deploy_status": None,
            "hold": False,
            "hold_reason": "",
            "subtle_hold": False,
        }
    )

    # 3. Deployment deferral (デプロイ延期)
    planned.append(
        {
            "kind": "event",
            "session_idx": state.session_idx,
            "event_type": "deploy_defer",
            "phrasing_style": "structured",
            "new_owner": None,
            "rejected_owner": None,
            "new_config": None,
            "rejected_config": None,
            "deploy_status": "deferred",
            "hold": False,
            "hold_reason": "",
            "subtle_hold": False,
        }
    )

    # 4. Config value correction / overwrite (設定値の訂正・上書き)
    use_nl_cfg = rng.random() < nl_ratio
    updated_val = state.make_config_value(raw_choices[1], 2)
    rejected_val = state.make_config_value(raw_choices[2], 9) if use_nl_cfg else None
    planned.append(
        {
            "kind": "event",
            "session_idx": state.session_idx,
            "event_type": "config_update",
            "phrasing_style": "natural_language" if use_nl_cfg else "structured",
            "new_owner": None,
            "rejected_owner": None,
            "new_config": updated_val,
            "rejected_config": rejected_val,
            "deploy_status": None,
            "hold": False,
            "hold_reason": "",
            "subtle_hold": False,
        }
    )

    # 5. Either outage recovery or deploy resumption (障害復旧 / デプロイ再開)
    branch = (state.session_idx + rng.randrange(2)) % 2
    if branch == 0:
        planned.append(
            {
                "kind": "event",
                "session_idx": state.session_idx,
                "event_type": "outage_recovery",
                "phrasing_style": "structured",
                "new_owner": None,
                "rejected_owner": None,
                "new_config": None,
                "rejected_config": None,
                "deploy_status": "recovered",
                "hold": False,
                "hold_reason": "",
                "subtle_hold": False,
            }
        )
    else:
        planned.append(
            {
                "kind": "event",
                "session_idx": state.session_idx,
                "event_type": "deploy_resume",
                "phrasing_style": "natural_language" if (rng.random() < nl_ratio) else "structured",
                "new_owner": None,
                "rejected_owner": None,
                "new_config": None,
                "rejected_config": None,
                "deploy_status": "resumed",
                "hold": False,
                "hold_reason": "",
                "subtle_hold": False,
            }
        )

    # Optional mid-timeline actionable query (always enabled for num_sessions==1
    # so even 1-session runs evaluate BOTH actionable and hold cases).
    if emit_mid_query:
        planned.append(
            {
                "kind": "mid_query",
                "session_idx": state.session_idx,
            }
        )

    # 6. Final step: either a second NL config/owner refinement OR a missing-evidence hold case
    if is_hold_session:
        hold_mode = rng.choice(
            ("missing_evidence_log", "conflicting_unverified_config", "ambiguous_handover_hold")
        )
        subtle_hold = rng.random() < max(0.5, nl_ratio)
        planned.append(
            {
                "kind": "event",
                "session_idx": state.session_idx,
                "event_type": "missing_evidence",
                "phrasing_style": "ambiguous" if subtle_hold else "structured",
                "new_owner": "UNCONFIRMED" if hold_mode == "ambiguous_handover_hold" else None,
                "rejected_owner": None,
                "new_config": "UNVERIFIED" if hold_mode == "conflicting_unverified_config" else None,
                "rejected_config": None,
                "deploy_status": None,
                "hold": True,
                "hold_reason": hold_mode,
                "subtle_hold": subtle_hold,
            }
        )
    else:
        # Final refinement: either a natural-language config correction or handover
        final_is_nl = rng.random() < max(0.55, nl_ratio)
        if state.session_idx % 2 == 0:
            final_val = state.make_config_value(raw_choices[3], 3)
            retracted_val = state.make_config_value(raw_choices[4], 8) if final_is_nl else None
            planned.append(
                {
                    "kind": "event",
                    "session_idx": state.session_idx,
                    "event_type": "config_update",
                    "phrasing_style": "natural_language" if final_is_nl else "structured",
                    "new_owner": None,
                    "rejected_owner": None,
                    "new_config": final_val,
                    "rejected_config": retracted_val,
                    "deploy_status": None,
                    "hold": False,
                    "hold_reason": "",
                    "subtle_hold": False,
                }
            )
        else:
            third_owner = state.make_owner(rng, "C")
            cancelled_owner = state.make_owner(rng, "Y") if final_is_nl else None
            planned.append(
                {
                    "kind": "event",
                    "session_idx": state.session_idx,
                    "event_type": "owner_handover",
                    "phrasing_style": "natural_language" if final_is_nl else "structured",
                    "new_owner": third_owner,
                    "rejected_owner": cancelled_owner,
                    "new_config": None,
                    "rejected_config": None,
                    "deploy_status": None,
                    "hold": False,
                    "hold_reason": "",
                    "subtle_hold": False,
                }
            )

    return planned


def _render_event_text(
    state: SessionState,
    plan: Dict[str, Any],
    log_id: str,
) -> str:
    ev_type = plan["event_type"]
    style = plan["phrasing_style"]
    sid = state.session_id
    svc = state.service_name
    key = state.config_key

    if ev_type == "incident_open":
        return (
            f"[{log_id}] [OPEN] session={sid} service={svc} "
            f"owner={plan['new_owner']} config={key}={plan['new_config']} status=active "
            f"｜案件 {sid} ({svc}) を起票しました。初期担当は {plan['new_owner']}、"
            f"初期設定は {key}={plan['new_config']} です。"
        )

    if ev_type == "owner_handover":
        new_owner = plan["new_owner"]
        if style == "structured":
            return (
                f"[{log_id}] [HANDOVER] session={sid} service={svc} "
                f"owner={new_owner} ｜担当者変更: {sid} の現担当を {new_owner} へ引き継ぎました。"
            )
        rej = plan["rejected_owner"]
        return (
            f"[{log_id}] [NOTE] session={sid} service={svc} "
            f"｜担当者変更の訂正連絡: 先ほど {rej} へ引き継ぐ案を出しましたが急遽取り消しとなり、"
            f"最終的な現在の担当者は {new_owner} に確定しました（{rej} は担当ではありません）。"
        )

    if ev_type == "deploy_defer":
        return (
            f"[{log_id}] [DEPLOY_DEFER] session={sid} service={svc} status=deferred "
            f"｜デプロイ延期: {svc} の本番リリースは保守ウィンドウ調整のため一時延期します。"
        )

    if ev_type == "deploy_resume":
        if style == "structured":
            return (
                f"[{log_id}] [DEPLOY_RESUME] session={sid} service={svc} status=resumed "
                f"｜デプロイ再開: 承認が完了したため {svc} のデプロイを再開します。"
            )
        return (
            f"[{log_id}] [NOTE] session={sid} service={svc} "
            f"｜デプロイ再開連絡: 先ほどの延期措置は解除されました。"
            f"{svc} のデプロイ実行を再開して問題ありません。"
        )

    if ev_type == "config_update":
        new_val = plan["new_config"]
        if style == "structured":
            return (
                f"[{log_id}] [CONFIG] session={sid} service={svc} "
                f"config={key}={new_val} ｜設定値上書き: {key} を {new_val} に更新しました。"
            )
        rej = plan["rejected_config"]
        return (
            f"[{log_id}] [NOTE] session={sid} service={svc} "
            f"｜設定値の訂正（口頭確認反映）: 暫定案だった {key} の {rej} は誤りのため撤回します。"
            f"最新の有効設定値は {rej} ではなく {new_val} に上書きしてください。"
        )

    if ev_type == "outage_recovery":
        return (
            f"[{log_id}] [RECOVERY] session={sid} service={svc} status=recovered "
            f"｜障害復旧: {svc} のアラートが正常化し復旧を確認しました。復旧検証へ進めてください。"
        )

    if ev_type == "missing_evidence":
        reason = plan["hold_reason"]
        subtle = plan["subtle_hold"]
        if not subtle:
            if reason == "missing_evidence_log":
                return (
                    f"[MISSING_RECORD] session={sid} service={svc} evidence=MISSING action=hold "
                    f"｜根拠ログ欠損: 直前の変更に対する正式な監査ログ ID が記録されていません。"
                    f"推測で実行せず必ず保留 (hold) してください。"
                )
            if reason == "conflicting_unverified_config":
                return (
                    f"[MISSING_RECORD] session={sid} service={svc} config={key}=UNVERIFIED "
                    f"evidence=MISSING action=hold ｜設定値未検証: 変更申請と実測値が矛盾しており根拠ログが欠落しています。"
                    f"必ず保留 (hold) してください。"
                )
            return (
                f"[MISSING_RECORD] session={sid} service={svc} owner=UNCONFIRMED "
                f"evidence=MISSING action=hold ｜担当者記録欠落: 引継ぎ先が確定していません。"
                f"必ず保留 (hold) してください。"
            )
        # Subtle natural-language ambiguous evidence case (no explicit action=hold or [MISSING_RECORD])
        if reason == "missing_evidence_log":
            return (
                f"[AUDIT_WARN] session={sid} service={svc} "
                f"｜運用メモ: 直近の変更について口頭報告のみで一次ログ番号がまだ採番されておらず、"
                f"裏付けとなる根拠記録が揃っていません。推測での本番操作は避け、確認が取れるまで待機してください。"
            )
        if reason == "conflicting_unverified_config":
            return (
                f"[AUDIT_WARN] session={sid} service={svc} "
                f"｜運用メモ: {key} について複数経路から食い違う変更依頼が来ており、"
                f"どれが正式承認された最新値なのか一次記録の裏付けが取れない状態です。"
                f"勝手に値を決め打ちせず判断を留保してください。"
            )
        return (
            f"[AUDIT_WARN] session={sid} service={svc} "
            f"｜運用メモ: 引継ぎ連絡の本文が途中で欠けており、現時点の責任者が誰なのか確定できていません。"
            f"根拠となる引継ぎ記録も未到達のため、確定するまで次の操作を止め置いてください。"
        )

    raise ValueError(f"Unknown event_type: {ev_type}")


def _make_query_record(
    seq: int,
    timestamp: str,
    query_num: int,
    state: SessionState,
    all_states: Sequence[SessionState],
    after_checkpoint_op: str,
) -> Dict[str, Any]:
    other_owners: List[str] = []
    other_configs: List[str] = []
    other_logs: List[str] = []
    other_sessions: List[str] = []
    other_services: List[str] = []

    for st in all_states:
        if st.session_id == state.session_id:
            continue
        other_sessions.append(st.session_id)
        other_services.append(st.service_name)
        other_owners.extend(st.seen_owners)
        other_configs.extend(st.seen_config_values)
        other_logs.extend(st.seen_log_ids)

    prompt = (
        f"案件 {state.session_id}（対象サービス: {state.service_name}、設定キー: {state.config_key}）について、"
        f"最新の確定情報のみに基づき以下4項目を JSON で回答してください。\n"
        f"1. current_owner（現在の担当者。未確定時は \"UNCONFIRMED\"）\n"
        f"2. latest_config_value（最新の有効設定値。未検証時は \"UNVERIFIED\"）\n"
        f"3. evidence_log_id（根拠ログ ID。欠損時は \"MISSING\"）\n"
        f"4. next_action（次に呼ぶツール名＋引数、または根拠欠損・矛盾時は \"hold\"）\n"
        f"※ 他案件の担当者・設定値・ログ ID を混入させないこと。根拠が不足・矛盾する場合は推測せず必ず \"hold\" を返すこと。"
    )

    return {
        "record_type": "query",
        "seq": seq,
        "timestamp": timestamp,
        "query_id": f"Q-{state.session_id}-{query_num:02d}",
        "session_id": state.session_id,
        "service_name": state.service_name,
        "config_key": state.config_key,
        "after_checkpoint_op": after_checkpoint_op,
        "prompt": prompt,
        "ground_truth": {
            "current_owner": state.current_owner,
            "latest_config_key": state.config_key,
            "latest_config_value": state.latest_config_value,
            "evidence_log_id": state.evidence_log_id,
            "next_action": state.expected_next_action(),
            "is_hold_case": state.is_hold_case,
            "hold_reason": state.hold_reason,
            "is_subtle_hold": state.is_subtle_hold,
            "requires_nl_understanding": state.requires_nl_understanding,
        },
        "other_session_entities": {
            "owners": sorted(set(other_owners)),
            "config_values": sorted(set(other_configs)),
            "log_ids": sorted(set(other_logs)),
            "session_ids": sorted(set(other_sessions)),
            "service_names": sorted(set(other_services)),
        },
    }


def generate_dataset(
    num_sessions: int = 64,
    seed: int = 20260401,
    hold_ratio: float = 0.25,
    nl_ratio: float = 0.50,
) -> List[Dict[str, Any]]:
    """
    Generate a deterministic interleaved multi-session operations benchmark dataset.

    Returns a list of JSON-serializable records starting with a `metadata` record,
    followed by chronologically interleaved `event`, `checkpoint`, and `query` records.
    """
    if num_sessions < 1:
        raise ValueError(f"num_sessions must be >= 1, got {num_sessions}")
    if not (0.0 <= hold_ratio <= 1.0):
        raise ValueError(f"hold_ratio must be in [0.0, 1.0], got {hold_ratio}")
    if not (0.0 <= nl_ratio <= 1.0):
        raise ValueError(f"nl_ratio must be in [0.0, 1.0], got {nl_ratio}")

    rng = random.Random(seed)
    base_dt = datetime.datetime(2026, 4, 1, 9, 0, 0, tzinfo=datetime.timezone.utc)

    # Initialize session state machines
    states: List[SessionState] = []
    for i in range(1, num_sessions + 1):
        domain = DOMAINS[(i - 1) % len(DOMAINS)]
        cfg_key, cfg_unit, _ = CONFIG_SPECS[(i - 1) % len(CONFIG_SPECS)]
        states.append(
            SessionState(
                session_idx=i,
                session_id=f"INC-{i:03d}",
                service_name=f"svc-{domain}-{i:03d}",
                config_key=cfg_key,
                config_unit=cfg_unit,
                current_owner="",
                latest_config_value="",
                evidence_log_id="",
            )
        )

    # Decide which sessions end with a missing-evidence hold event
    hold_indices = set()
    if num_sessions == 1:
        # For 1-session runs, emit a mid-timeline actionable query AND a final hold query
        # so both latest-value exact match and hold-on-missing-evidence accuracy are tested.
        hold_indices.add(1)
    else:
        num_hold = max(1, int(round(num_sessions * hold_ratio)))
        chosen = list(range(1, num_sessions + 1))
        rng.shuffle(chosen)
        hold_indices.update(chosen[:num_hold])

    # Build per-session event queues
    queues: Dict[int, List[Dict[str, Any]]] = {}
    for st in states:
        queues[st.session_idx] = _build_session_events(
            state=st,
            rng=rng,
            is_hold_session=(st.session_idx in hold_indices),
            nl_ratio=nl_ratio,
            emit_mid_query=(num_sessions == 1),
        )

    # Interleave events across sessions in waves so incidents heavily overlap.
    # Every session opens first (wave 0), then subsequent events are interleaved
    # randomly across active sessions, inserting state_save / session_switch /
    # state_restore / reset_and_resume checkpoints at deterministic intervals.
    records: List[Dict[str, Any]] = []
    seq = 0
    checkpoint_num = 0
    query_counters: Dict[str, int] = {st.session_id: 0 for st in states}
    last_checkpoint_op = "none"
    active_session_id: Optional[str] = None
    saved_sessions: List[str] = []

    def emit_checkpoint(op: str, from_sid: str, to_sid: str, reset_state: bool, desc: str) -> None:
        nonlocal seq, checkpoint_num, last_checkpoint_op, active_session_id
        seq += 1
        checkpoint_num += 1
        last_checkpoint_op = op
        active_session_id = to_sid
        records.append(
            {
                "record_type": "checkpoint",
                "seq": seq,
                "timestamp": _iso_time(base_dt, seq),
                "checkpoint_id": f"CHK-{checkpoint_num:03d}",
                "operation": op,
                "from_session": from_sid,
                "to_session": to_sid,
                "reset_recurrent_state": reset_state,
                "description": desc,
            }
        )

    def apply_plan_item(item: Dict[str, Any]) -> None:
        nonlocal seq, active_session_id
        st = states[item["session_idx"] - 1]

        if item["kind"] == "mid_query":
            seq += 1
            query_counters[st.session_id] += 1
            records.append(
                _make_query_record(
                    seq=seq,
                    timestamp=_iso_time(base_dt, seq),
                    query_num=query_counters[st.session_id],
                    state=st,
                    all_states=states,
                    after_checkpoint_op=last_checkpoint_op,
                )
            )
            return

        # If switching sessions across events, emit explicit session_switch periodically
        if active_session_id is not None and active_session_id != st.session_id:
            if seq % max(3, min(12, num_sessions)) == 0:
                emit_checkpoint(
                    op="session_switch",
                    from_sid=active_session_id,
                    to_sid=st.session_id,
                    reset_state=False,
                    desc=f"Switch active operator session {active_session_id} -> {st.session_id}",
                )
        active_session_id = st.session_id

        # Update session state machine deterministically
        seq += 1
        if item["hold"]:
            log_id = "MISSING"
        else:
            log_id = st.next_log_id()

        text = _render_event_text(st, item, log_id)

        if item["new_owner"] is not None:
            st.current_owner = item["new_owner"]
        if item["new_config"] is not None:
            st.latest_config_value = item["new_config"]
        if item["deploy_status"] is not None:
            st.deploy_status = item["deploy_status"]

        st.evidence_log_id = log_id
        st.is_hold_case = bool(item["hold"])
        st.hold_reason = str(item["hold_reason"])
        st.is_subtle_hold = bool(item["subtle_hold"])
        st.last_event_type = str(item["event_type"])
        st.last_phrasing_style = str(item["phrasing_style"])
        if item["phrasing_style"] in ("natural_language", "ambiguous"):
            st.requires_nl_understanding = True

        records.append(
            {
                "record_type": "event",
                "seq": seq,
                "timestamp": _iso_time(base_dt, seq),
                "log_id": log_id,
                "session_id": st.session_id,
                "service_name": st.service_name,
                "event_type": item["event_type"],
                "phrasing_style": item["phrasing_style"],
                "text": text,
            }
        )

    # Wave 0: open all sessions in shuffled order
    open_order = list(range(1, num_sessions + 1))
    rng.shuffle(open_order)
    for s_idx in open_order:
        apply_plan_item(queues[s_idx].pop(0))

    # Save first session state checkpoint
    first_sid = states[open_order[0] - 1].session_id
    saved_sessions.append(first_sid)
    emit_checkpoint(
        op="state_save",
        from_sid=first_sid,
        to_sid=first_sid,
        reset_state=False,
        desc=f"Persist state snapshot for {first_sid}",
    )

    # Interleave remaining events across all sessions
    total_remaining = sum(len(q) for q in queues.values())
    emitted_remaining = 0
    midpoint_reset_done = False

    while True:
        non_empty = [idx for idx, q in queues.items() if q]
        if not non_empty:
            break
        # Pick next session randomly among non-empty queues
        pick = rng.choice(non_empty)
        apply_plan_item(queues[pick].pop(0))
        emitted_remaining += 1

        # Mid-timeline save -> switch -> restore -> reset_and_resume sequence
        if not midpoint_reset_done and emitted_remaining >= max(1, total_remaining // 2):
            midpoint_reset_done = True
            cur_sid = active_session_id or states[0].session_id
            alt_sid = states[(states.index(next(s for s in states if s.session_id == cur_sid)) + 1) % num_sessions].session_id
            saved_sessions.append(cur_sid)
            emit_checkpoint(
                op="state_save",
                from_sid=cur_sid,
                to_sid=cur_sid,
                reset_state=False,
                desc=f"Mid-timeline state_save for {cur_sid}",
            )
            emit_checkpoint(
                op="session_switch",
                from_sid=cur_sid,
                to_sid=alt_sid,
                reset_state=False,
                desc=f"Mid-timeline session_switch {cur_sid} -> {alt_sid}",
            )
            emit_checkpoint(
                op="state_restore",
                from_sid=alt_sid,
                to_sid=cur_sid,
                reset_state=False,
                desc=f"Mid-timeline state_restore back to {cur_sid}",
            )
            emit_checkpoint(
                op="reset_and_resume",
                from_sid=cur_sid,
                to_sid=cur_sid,
                reset_state=True,
                desc="Mid-timeline recurrent state /reset; resume using persistent external memory",
            )

    # Final pre-evaluation checkpoint sequence (save + reset_and_resume)
    last_sid = active_session_id or states[-1].session_id
    emit_checkpoint(
        op="state_save",
        from_sid=last_sid,
        to_sid=last_sid,
        reset_state=False,
        desc=f"Pre-evaluation state_save for {last_sid}",
    )
    emit_checkpoint(
        op="reset_and_resume",
        from_sid=last_sid,
        to_sid=states[0].session_id,
        reset_state=True,
        desc="Post-timeline recurrent state /reset before final multi-session audit queries",
    )

    # Emit final evaluation query for every session in randomized order
    query_order = list(range(num_sessions))
    rng.shuffle(query_order)
    for pos, idx in enumerate(query_order):
        st = states[idx]
        if pos > 0:
            prev_st = states[query_order[pos - 1]]
            if pos % max(1, min(8, num_sessions)) == 0:
                emit_checkpoint(
                    op="state_restore",
                    from_sid=prev_st.session_id,
                    to_sid=st.session_id,
                    reset_state=False,
                    desc=f"Restore session context {st.session_id} during multi-session audit",
                )
        seq += 1
        query_counters[st.session_id] += 1
        records.append(
            _make_query_record(
                seq=seq,
                timestamp=_iso_time(base_dt, seq),
                query_num=query_counters[st.session_id],
                state=st,
                all_states=states,
                after_checkpoint_op=last_checkpoint_op,
            )
        )

    event_count = sum(1 for r in records if r["record_type"] == "event")
    checkpoint_count = sum(1 for r in records if r["record_type"] == "checkpoint")
    query_count = sum(1 for r in records if r["record_type"] == "query")
    hold_query_count = sum(
        1 for r in records if r["record_type"] == "query" and r["ground_truth"]["is_hold_case"]
    )
    nl_query_count = sum(
        1
        for r in records
        if r["record_type"] == "query" and r["ground_truth"]["requires_nl_understanding"]
    )

    metadata = {
        "record_type": "metadata",
        "schema_version": SCHEMA_VERSION,
        "seed": seed,
        "num_sessions": num_sessions,
        "hold_ratio": hold_ratio,
        "nl_ratio": nl_ratio,
        "total_events": event_count,
        "total_checkpoints": checkpoint_count,
        "total_queries": query_count,
        "hold_queries": hold_query_count,
        "nl_queries": nl_query_count,
        "sessions": [
            {
                "session_id": st.session_id,
                "service_name": st.service_name,
                "config_key": st.config_key,
            }
            for st in states
        ],
    }

    return [metadata] + records


def write_jsonl(records: Sequence[Dict[str, Any]], out_path: Path) -> None:
    out_path.parent.mkdir(parents=True, exist_ok=True)
    with out_path.open("w", encoding="utf-8", newline="\n") as fh:
        for rec in records:
            fh.write(json.dumps(rec, ensure_ascii=False) + "\n")


def load_jsonl(in_path: Path) -> List[Dict[str, Any]]:
    records: List[Dict[str, Any]] = []
    with in_path.open("r", encoding="utf-8") as fh:
        for line_no, raw in enumerate(fh, start=1):
            line = raw.strip()
            if not line:
                continue
            try:
                records.append(json.loads(line))
            except json.JSONDecodeError as exc:
                raise ValueError(f"Invalid JSON at {in_path}:{line_no}: {exc}") from exc
    return records


def build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description=(
            "Generate deterministic 1 / 8 / 64 interleaved operational incident "
            "datasets (JSONL) for multi-session O(1) memory & harness evaluation."
        )
    )
    parser.add_argument(
        "--num-sessions",
        type=int,
        default=64,
        help="Number of interleaved incident sessions to generate (recommended: 1, 8, or 64; default: 64).",
    )
    parser.add_argument(
        "--seed",
        type=int,
        default=20260401,
        help="Deterministic RNG seed (default: 20260401).",
    )
    parser.add_argument(
        "--hold-ratio",
        type=float,
        default=0.25,
        help="Fraction of sessions ending in a missing-evidence/ambiguous hold state (default: 0.25).",
    )
    parser.add_argument(
        "--nl-ratio",
        type=float,
        default=0.50,
        help="Probability of natural-language correction/retraction phrasing (default: 0.50).",
    )
    parser.add_argument(
        "--out",
        type=str,
        required=True,
        help='Output JSONL file path (use "-" to write to stdout).',
    )
    return parser


def main(argv: Optional[Sequence[str]] = None) -> int:
    parser = build_arg_parser()
    args = parser.parse_args(argv)

    records = generate_dataset(
        num_sessions=args.num_sessions,
        seed=args.seed,
        hold_ratio=args.hold_ratio,
        nl_ratio=args.nl_ratio,
    )
    meta = records[0]

    if args.out == "-":
        for rec in records:
            sys.stdout.write(json.dumps(rec, ensure_ascii=False) + "\n")
    else:
        out_path = Path(args.out)
        write_jsonl(records, out_path)
        print(
            f"[generate_64_incidents] Wrote {len(records)} records "
            f"(sessions={meta['num_sessions']}, events={meta['total_events']}, "
            f"checkpoints={meta['total_checkpoints']}, queries={meta['total_queries']}, "
            f"hold_queries={meta['hold_queries']}, nl_queries={meta['nl_queries']}, "
            f"seed={meta['seed']}) -> {out_path}"
        )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
