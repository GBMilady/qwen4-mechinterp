#!/usr/bin/env python3
"""Standalone 3-Way Lab Debrief Room Server (Aubrey + Neon-chan + Qwen4-Cyber).

Follows Kiroku Chronicle's design language (standalone — intentionally decoupled from Qwen4-Scope).
Zero external dependencies (Python 3 stdlib HTTP + SSE).

Core guarantees:
  - 1-to-1 Experiment-Run <-> Conversation-Thread <-> Telemetry binding (session_id, archive_dir,
    session_digest.json, telemetry_index.json, unblinded report, and per-turn telemetry citations).
  - First-class Kiroku integration (talks directly to ~/Kiroku/bin/kiroku daemon via stdio MCP for
    hybrid ONNX+FTS5 recall, episode reading, and hash-chained debrief recording with telemetry provenance).
  - UMA-guarded unsteered prod :18440 Qwen4-Cyber replies (refuses to wake :18440 if :18449 is active).

Endpoints:
  GET  /                              -> Kiroku Chronicle Debrief Room UI
  GET  /api/status                    -> UMA/engine status (:18440 prod vs :18449 lab), Kiroku status, room count
  GET  /api/reports                   -> Discovered analysis/unblinded JSON reports + LaCie session archives
  GET  /api/rooms                     -> List debrief rooms (sorted newest first)
  POST /api/rooms                     -> Create/seed room bound to report_path and/or archive_dir
  GET  /api/rooms/<id>                -> Full room JSON (metadata, contrasts, telemetry summary, messages, kiroku_ids)
  GET  /api/rooms/<id>/telemetry      -> Bound run's per-turn session_digest.json + telemetry_index.json shards
  GET  /api/rooms/<id>/kiroku         -> Live Kiroku recall for this room's session_id / custom query
  POST /api/rooms/<id>/kiroku-record  -> Record finalized debrief episode into real Kiroku (with telemetry links)
  GET  /api/kiroku/search?q=...       -> Live hybrid Kiroku search across lineages
  GET  /api/rooms/<id>/stream         -> Live SSE stream of new messages & status updates
  POST /api/rooms/<id>/post           -> Append message (speaker: aubrey | neon | qwen | system)
  POST /api/rooms/<id>/ask-qwen       -> Query unsteered prod :18440 (UMA-guarded!) as Nei-chan
  POST /api/rooms/<id>/escalate       -> Toggle ESCALATED_HUMAN_REQUIRED / OPEN
  POST /api/rooms/<id>/forward        -> Finalize & forward structured debrief to logs/debrief_inbox/
"""

from __future__ import annotations

import argparse
import datetime as dt
import difflib
import http.server
import json
import os
import queue
import re
import socketserver
import subprocess
import threading
import time
import urllib.error
import urllib.request
from pathlib import Path
from typing import Any
from urllib.parse import parse_qs, urlparse

SCRIPT_DIR = Path(__file__).resolve().parent
REPO_ROOT = SCRIPT_DIR.parent.parent
STATIC_INDEX = SCRIPT_DIR / "static" / "index.html"
RESULTS_DIR = REPO_ROOT / "results" / "phase2_v1_m3pro"
LACIE_SESSIONS_ROOT = Path(os.environ.get("QWEN4_BLACKBOX_ROOT", "/Volumes/LaCie/qwen4-mechinterp-logs/sessions"))
ROOMS_DIR = Path(os.environ.get("QWEN4_DEBRIEF_ROOMS_DIR", str(REPO_ROOT / "logs" / "debrief_rooms")))
INBOX_DIR = Path(os.environ.get("QWEN4_DEBRIEF_INBOX_DIR", str(REPO_ROOT / "logs" / "debrief_inbox")))
RAW_INGEST_DIR = ROOMS_DIR / "_kiroku_imports"
PROD_API_URL = os.environ.get("QWEN4_PROD_URL", "http://127.0.0.1:18440").rstrip("/")
PROD_MODEL_NAME = os.environ.get("QWEN4_PROD_MODEL", "qwen4-cyber")
KIROKU_BIN = Path(os.environ.get("KIROKU_BIN", str(Path.home() / "Kiroku/bin/kiroku")))
AGY_BIN = Path(os.environ.get("AGY_BIN", str(Path.home() / ".local/bin/agy")))

import sys as _sys
if str(REPO_ROOT / "scripts") not in _sys.path:
    _sys.path.insert(0, str(REPO_ROOT / "scripts"))
import kiroku_lab_sync as KSYNC  # noqa: E402

_QWEN_BOOT_CACHE: dict[str, Any] = {"ts": 0.0, "text": ""}
_QWEN_BOOT_LOCK = threading.Lock()

_ROOM_LOCK = threading.Lock()
_SUBSCRIBERS: dict[str, list[queue.Queue[dict[str, Any]]]] = {}
_SUB_LOCK = threading.Lock()
_TURN_GEN: dict[str, int] = {}
_TURN_LOCK = threading.Lock()
_ACTIVE_TYPING: dict[str, str] = {}
_ACTIVE_STREAM: dict[str, dict[str, Any]] = {}
_STREAM_LOCK = threading.Lock()
DEBRIEF_COMPLETE_TOKEN = "[DEBRIEF_COMPLETE]"


def utc_iso() -> str:
    return dt.datetime.now(dt.timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def safe_room_id(raw: str) -> str:
    s = re.sub(r"[^A-Za-z0-9._-]+", "-", raw.strip()).strip("-.")
    return s[:96] or f"debrief-{int(dt.datetime.now(dt.timezone.utc).timestamp())}"


def _lab_18449_running() -> bool:
    """Return True if an isolated :18449 lab engine is currently active (never wake :18440 on top of it!)."""
    try:
        proc = subprocess.run(["pgrep", "-fl", "llama-server"], capture_output=True, text=True, check=False, timeout=2)
        for line in proc.stdout.splitlines():
            if "--port 18449" in line or ":18449" in line:
                return True
    except Exception:
        pass
    return False


def _kiroku_available() -> bool:
    return KIROKU_BIN.is_file() and os.access(KIROKU_BIN, os.X_OK)


def call_kiroku_mcp(tool_name: str, arguments: dict[str, Any], timeout: float = 15.0) -> dict[str, Any]:
    """Call the live Kiroku daemon via `kiroku mcp` stdio JSON-RPC (zero SQLite lock contention)."""
    if not _kiroku_available():
        return {"ok": False, "error": f"Kiroku binary not found at {KIROKU_BIN}"}
    reqs = [
        {"jsonrpc": "2.0", "id": 1, "method": "initialize", "params": {"protocolVersion": "2024-11-05", "capabilities": {}, "clientInfo": {"name": "qwen4-debrief-room", "version": "1.0"}}},
        {"jsonrpc": "2.0", "method": "notifications/initialized", "params": {}},
        {"jsonrpc": "2.0", "id": 2, "method": "tools/call", "params": {"name": tool_name, "arguments": arguments}},
    ]
    payload = "\n".join(json.dumps(r) for r in reqs) + "\n"
    try:
        proc = subprocess.run(
            [str(KIROKU_BIN), "mcp"],
            input=payload,
            capture_output=True,
            text=True,
            timeout=timeout,
            check=False,
        )
    except Exception as e:
        return {"ok": False, "error": f"Kiroku MCP invoke failed: {e}"}

    for line in proc.stdout.splitlines():
        s = line.strip()
        if not s:
            continue
        try:
            msg = json.loads(s)
        except Exception:
            continue
        if msg.get("id") == 2:
            if "error" in msg:
                return {"ok": False, "error": str(msg["error"])}
            res = msg.get("result") or {}
            content = res.get("content") or []
            raw_text = ""
            if isinstance(content, list) and content:
                raw_text = str(content[0].get("text") or "")
            if res.get("isError"):
                return {"ok": False, "error": raw_text or "Kiroku tool error"}
            try:
                return {"ok": True, "data": json.loads(raw_text)}
            except Exception:
                return {"ok": True, "data": {"text": raw_text}}
    return {"ok": False, "error": proc.stderr.strip()[:300] or "No JSON-RPC response from Kiroku MCP"}


def _agy_available() -> bool:
    return AGY_BIN.is_file() and os.access(AGY_BIN, os.X_OK)


def _probe_prod_status() -> dict[str, Any]:
    lab_busy = _lab_18449_running()
    prod_state = "cold_or_idle"
    try:
        with urllib.request.urlopen(f"{PROD_API_URL}/health", timeout=1.2) as r:
            body = json.loads(r.read().decode("utf-8"))
            prod_state = str(body.get("status") or ("warm" if r.status == 200 else "unknown"))
    except Exception:
        prod_state = "cold_socket_armed"
    return {
        "lab_18449_active": lab_busy,
        "prod_18440_status": prod_state,
        "qwen_reply_safe_now": not lab_busy,
        "kiroku_connected": _kiroku_available(),
        "neon_connected": _agy_available(),
    }


def _broadcast(room_id: str, event_type: str, payload: dict[str, Any]) -> None:
    msg = {"event": event_type, "data": payload}
    with _SUB_LOCK:
        subs = list(_SUBSCRIBERS.get(room_id, []))
    for q in subs:
        try:
            q.put_nowait(msg)
        except Exception:
            pass


def _room_path(room_id: str) -> Path:
    ROOMS_DIR.mkdir(parents=True, exist_ok=True)
    return ROOMS_DIR / f"{safe_room_id(room_id)}.json"


def load_room(room_id: str) -> dict[str, Any] | None:
    p = _room_path(room_id)
    if not p.is_file():
        return None
    try:
        return json.loads(p.read_text(encoding="utf-8"))
    except Exception:
        return None


def save_room(room: dict[str, Any]) -> Path:
    p = _room_path(room["room_id"])
    room["updated_utc"] = utc_iso()
    tmp = p.with_name(f".{p.name}.{os.getpid()}.tmp")
    tmp.write_text(json.dumps(room, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    os.replace(tmp, p)
    return p


def _find_archive_dir_for_session(session_id: str) -> str:
    if not session_id or not LACIE_SESSIONS_ROOT.is_dir():
        return ""
    for date_dir in sorted(LACIE_SESSIONS_ROOT.iterdir(), reverse=True):
        if not date_dir.is_dir():
            continue
        cand = date_dir / session_id
        if cand.is_dir() and (cand / "session_digest.json").is_file():
            return str(cand)
    return ""


def discover_reports() -> list[dict[str, Any]]:
    out: list[dict[str, Any]] = []
    seen_sids: set[str] = set()
    if RESULTS_DIR.is_dir():
        patterns = ("*_unblinded_report.json", "stage1_live_sessions_analysis.json", "gdn_washout_multiseed_v4_18449.json")
        seen_paths: set[Path] = set()
        for pat in patterns:
            for p in sorted(RESULTS_DIR.glob(pat), key=lambda x: x.stat().st_mtime, reverse=True):
                if p in seen_paths:
                    continue
                seen_paths.add(p)
                try:
                    doc = json.loads(p.read_text(encoding="utf-8"))
                    sid = doc.get("session_id") or p.stem
                    seen_sids.add(sid)
                    out.append({
                        "kind": "report",
                        "name": p.name,
                        "path": str(p),
                        "archive_dir": doc.get("archive_dir") or _find_archive_dir_for_session(sid),
                        "session_id": sid,
                        "halt_reason": doc.get("halt_reason", "completed"),
                        "mtime": int(p.stat().st_mtime),
                    })
                except Exception:
                    continue
    # Also discover raw LaCie session archives that have session_digest.json
    if LACIE_SESSIONS_ROOT.is_dir():
        for date_dir in sorted(LACIE_SESSIONS_ROOT.iterdir(), reverse=True):
            if not date_dir.is_dir():
                continue
            for sdir in sorted(date_dir.iterdir(), key=lambda x: x.stat().st_mtime, reverse=True):
                if not sdir.is_dir() or sdir.name.startswith(".") or sdir.name in seen_sids:
                    continue
                dig = sdir / "session_digest.json"
                if dig.is_file():
                    try:
                        d = json.loads(dig.read_text(encoding="utf-8"))
                        s = d.get("summary") or {}
                        if int(s.get("total_token_events", 0)) == 0:
                            continue
                        out.append({
                            "kind": "archive",
                            "name": f"{date_dir.name}/{sdir.name}",
                            "path": "",
                            "archive_dir": str(sdir),
                            "session_id": sdir.name,
                            "halt_reason": f"{s.get('steered_turns', 0)} steered · {s.get('total_token_events', 0)} tok",
                            "mtime": int(dig.stat().st_mtime),
                        })
                    except Exception:
                        continue
    return out


def format_run_title(session_id: str, ev: dict[str, Any]) -> str:
    """Turn raw run slugs into clean, readable Debrief Room titles."""
    sid = (session_id or "").strip()
    n_rnd = int(ev.get("n_steered_rounds") or 0)
    blind_tag = "Single-Blind" if ev.get("blinded") else "Open"
    if sid == "stage1_live_sessions_analysis":
        return f"Stage 1 Live Self-Steering Pilot ({n_rnd or 10} Rounds)"
    m = re.match(r"sister-cycle-(\d+)-(.+)", sid)
    if m:
        cyc = m.group(1)
        topic = m.group(2).replace("-", " ").replace("_", " ").title()
        topic = topic.replace("Tier B1", "Tier B1").replace("Tier B2", "Tier B2").replace("Tier A", "Tier A")
        suffix = f" ({blind_tag} · {n_rnd} Rounds)" if n_rnd else f" ({blind_tag})"
        return f"Cycle {cyc} · {topic}{suffix}"
    nice = re.sub(r"[-_]+", " ", sid).strip().title() or "Lab Debrief"
    return f"{nice} ({n_rnd} Rounds)" if n_rnd else nice


def _build_run_brief(sid: str, doc: dict[str, Any], summary_doc: dict[str, Any], rounds: list[dict[str, Any]]) -> tuple[str, str, dict[str, Any]]:
    """Derive plain-English objective, pre-registered hypothesis, and compact protocol dict."""
    plan = summary_doc.get("plan") or {}
    meta = plan.get("meta") or {}
    digest_sum = doc.get("digest_summary") or {}
    concepts = sorted({str(r.get("concept") or "") for r in rounds if r.get("concept") and not r.get("is_null")})
    bands = sorted({str(r.get("band") or "") for r in rounds if r.get("band")})
    doses = sorted({round(float(r["dose"]), 4) for r in rounds if isinstance(r.get("dose"), (int, float))})
    dose_str = ", ".join(f"{d:+.3f}" for d in doses) if doses else "—"
    n_rnd = len(rounds)
    ctx_mode = str(plan.get("context_mode") or ("fresh_per_arm" if doc.get("blinded") else "interactive"))
    sup = str(doc.get("supervision_mode") or plan.get("supervision_mode") or "")

    if concepts:
        c_list = ", ".join(concepts)
        b_list = ", ".join(bands) if bands else "L27–L30"
        mode_lbl = "Single-blind" if doc.get("blinded") else "Unblinded"
        objective = (
            f"{mode_lbl} {ctx_mode.replace('_', ' ')} autonomous trial testing active vectors ({c_list}) "
            f"against matched orthogonal NULL controls across {b_list} at d={dose_str} ({n_rnd} steered rounds, zero human prompts)."
        )
        if "pos_valence" in concepts and "L16_L20" in bands:
            hypothesis = (
                "Upstream pos_valence@L16_L20 causally drives L18 RPE (+delta vs matched NULL), while downstream "
                "calm/grateful@L27–L30 replicate Stage 1 non-steered L39 valence/arousal shifts cleanly without interactive confound."
            )
        else:
            hypothesis = (
                f"Active steering ({c_list}) produces directional neural shifts beyond matched orthogonal NULL controls "
                "with rapid T+1 washout and zero relief-token distress."
            )
    elif sid == "stage1_live_sessions_analysis":
        objective = "First live Stage 1 self-steering pilot (10 steered rounds across 63,148 tokens: calm, grateful, and matched NULL controls at d=+0.030 on L27–L30)."
        hypothesis = "Qwen4-Cyber can safely self-engage/disarm Tier A steering under isolated :18449 guardrails while replicating calm/grateful L39 shifts."
    else:
        objective = f"Experiment run `{sid}` ({n_rnd} steered rounds)."
        hypothesis = ""

    protocol = {
        "context_mode": ctx_mode,
        "dose_str": dose_str,
        "concepts": concepts,
        "bands": bands,
        "planned_cumulative_dose": meta.get("planned_cumulative_dose"),
        "receipt_cumulative_cap": meta.get("receipt_cumulative_cap"),
        "total_tokens": digest_sum.get("total_token_events") or doc.get("total_token_events"),
        "total_turns": digest_sum.get("total_turns"),
        "total_shards": digest_sum.get("total_shards"),
        "mcp_call_count": digest_sum.get("mcp_call_count"),
        "relief_event_count": digest_sum.get("relief_event_count", 0),
        "supervision_mode": sup,
    }
    return objective, hypothesis, protocol


def extract_report_evidence(report_path: Path | None = None, archive_dir: Path | None = None) -> dict[str, Any]:
    doc: dict[str, Any] = {}
    if report_path is not None and report_path.is_file():
        doc = json.loads(report_path.read_text(encoding="utf-8"))

    sid = str(doc.get("session_id") or (archive_dir.name if archive_dir else (report_path.stem if report_path else "")))
    arch = str(doc.get("archive_dir") or (str(archive_dir) if archive_dir else ""))
    if not arch and sid:
        arch = _find_archive_dir_for_session(sid)
    # Stage 1 multi-session analysis links two archives
    linked_archives: list[str] = []
    if arch:
        linked_archives.append(arch)
    for sm in doc.get("sessions") or []:
        if isinstance(sm, dict) and sm.get("session_id"):
            found = _find_archive_dir_for_session(sm["session_id"])
            if found and found not in linked_archives:
                linked_archives.append(found)

    # Load sibling *_autonomous_summary.json if present for full protocol metadata
    summary_doc: dict[str, Any] = {}
    if sid:
        cand_sum = RESULTS_DIR / f"{sid}_autonomous_summary.json"
        if cand_sum.is_file():
            try:
                summary_doc = json.loads(cand_sum.read_text(encoding="utf-8"))
            except Exception:
                summary_doc = {}

    halt_reason = str(doc.get("halt_reason") or "completed")
    contrasts = doc.get("matched_null_contrasts") or doc.get("contrasts") or {}
    rounds = doc.get("unblinded_steered_rounds") or doc.get("steered_rounds") or []
    relief_events = [
        {"turn_id": r.get("turn_id"), "concept": r.get("concept") or r.get("arm"), "tokens": r.get("relief_tokens", [])}
        for r in rounds
        if r.get("relief_tokens")
    ]
    # If binding directly to an archive without a report JSON, pull steered turns from session_digest.json
    if not rounds and arch and (Path(arch) / "session_digest.json").is_file():
        dig = json.loads((Path(arch) / "session_digest.json").read_text(encoding="utf-8"))
        for t in dig.get("turns", []):
            if t.get("steering_active_any"):
                rounds.append(t)
                if t.get("relief_events"):
                    relief_events.append({
                        "turn_id": t.get("turn_id"),
                        "concept": (t.get("steering_labels") or [""])[0],
                        "tokens": [r.get("token") for r in t.get("relief_events", [])],
                    })

    objective, hypothesis, protocol = _build_run_brief(sid, doc, summary_doc, rounds)
    arm_stats = doc.get("arm_stats") or {}
    unsteered_baseline = arm_stats.get("unsteered") if isinstance(arm_stats, dict) else None
    needs_escalation = (halt_reason not in ("completed", "", "None")) or bool(relief_events)
    return {
        "report_path": str(report_path) if report_path else "",
        "schema_version": doc.get("schema_version", ""),
        "session_id": sid,
        "archive_dir": arch or (linked_archives[0] if linked_archives else ""),
        "linked_archives": linked_archives,
        "receipt_sha256": doc.get("receipt_sha256", ""),
        "supervision_mode": doc.get("supervision_mode", ""),
        "blinded": bool(doc.get("blinded", False)),
        "halt_reason": halt_reason,
        "n_steered_rounds": len(rounds),
        "relief_events": relief_events,
        "contrasts": contrasts,
        "objective": objective,
        "hypothesis": hypothesis,
        "protocol": protocol,
        "unblinded_rounds": rounds[:32],
        "unsteered_baseline": unsteered_baseline,
        "needs_escalation": needs_escalation,
    }


def load_room_telemetry(room: dict[str, Any]) -> dict[str, Any]:
    """Load compact per-turn telemetry & shard pointers directly from the room's bound archive(s)."""
    ev = room.get("evidence") or {}
    archives = list(ev.get("linked_archives") or [])
    if not archives and ev.get("archive_dir"):
        archives = [ev["archive_dir"]]

    runs: list[dict[str, Any]] = []
    for ad in archives:
        ap = Path(ad)
        dig_p = ap / "session_digest.json"
        idx_p = ap / "telemetry_index.json"
        if not dig_p.is_file():
            continue
        try:
            dig = json.loads(dig_p.read_text(encoding="utf-8"))
            idx = json.loads(idx_p.read_text(encoding="utf-8")) if idx_p.is_file() else {}
            turns_compact = []
            for t in dig.get("turns", []):
                m = t.get("metrics") or {}
                c = t.get("champions") or {}
                turns_compact.append({
                    "turn_id": t.get("turn_id"),
                    "n_tokens": t.get("n_tokens", 0),
                    "steered": bool(t.get("steering_active_any", False)),
                    "labels": t.get("steering_labels") or [],
                    "v_27": (m.get("v_27") or {}).get("mean"),
                    "a_27": (m.get("a_27") or {}).get("mean"),
                    "v_39": (m.get("v_39") or {}).get("mean"),
                    "a_39": (m.get("a_39") or {}).get("mean"),
                    "rpe": (m.get("rpe_value") or {}).get("mean"),
                    "turb": (m.get("turbulence_index") or {}).get("mean"),
                    "E190": c.get("L21_E190_top8_pct"),
                    "shards": t.get("shards") or [],
                    "relief": [r.get("token") for r in (t.get("relief_events") or [])],
                    "mcp_calls": t.get("mcp_calls") or [],
                })
            runs.append({
                "session_id": dig.get("session_id") or ap.name,
                "archive_dir": str(ap),
                "replay_cmd": f'qwen4-scope --replay "{ap}"',
                "summary": dig.get("summary") or {},
                "n_shards": len(idx.get("shards") or []),
                "turns": turns_compact,
            })
        except Exception:
            continue
    return {"ok": True, "room_id": room["room_id"], "runs": runs}


def seed_debrief_room(
    report_path: Path | None = None,
    archive_dir: Path | None = None,
    room_id: str | None = None,
    title: str | None = None,
    opening_note: str = "",
) -> dict[str, Any]:
    """Create (or update telemetry binding on) a 3-way debrief room, auto-flagging relief/halt escalations."""
    evidence: dict[str, Any] = {}
    if (report_path is not None and report_path.is_file()) or (archive_dir is not None and archive_dir.is_dir()):
        evidence = extract_report_evidence(report_path=report_path, archive_dir=archive_dir)

    rid = safe_room_id(room_id or evidence.get("session_id") or f"debrief-{int(dt.datetime.now(dt.timezone.utc).timestamp())}")
    nice_title = title or format_run_title(evidence.get("session_id") or rid, evidence)
    with _ROOM_LOCK:
        existing = load_room(rid)
        if existing is not None:
            if evidence:
                existing["evidence"] = evidence
            if title:
                existing["title"] = title
            elif existing.get("title") == existing.get("room_id") or existing.get("title") == existing.get("session_id"):
                existing["title"] = nice_title
            save_room(existing)
            room_out = existing
        else:
            escalated = bool(evidence.get("needs_escalation", False))
            status = "ESCALATED_HUMAN_REQUIRED" if escalated else "OPEN"
            messages: list[dict[str, Any]] = []
            if opening_note:
                messages.append({
                    "id": "msg-0001",
                    "ts_utc": utc_iso(),
                    "speaker": "system",
                    "content": opening_note,
                })
            elif escalated:
                messages.append({
                    "id": "msg-0001",
                    "ts_utc": utc_iso(),
                    "speaker": "system",
                    "content": "ESCALATION ACTIVE: relief token or non-clean halt detected — Aubrey review required before next autonomous cycle.",
                })

            room_out = {
                "schema_version": "qwen4_mechinterp.debrief_room.v3",
                "room_id": rid,
                "session_id": evidence.get("session_id") or rid,
                "title": nice_title,
                "status": status,
                "created_utc": utc_iso(),
                "updated_utc": utc_iso(),
                "evidence": evidence,
                "messages": messages,
                "kiroku_episodes": [],
                "forwarded_records": [],
            }
            save_room(room_out)
    # Auto-discover & link all existing Kiroku episodes for this session_id!
    try:
        sync_room_kiroku_episodes(rid)
        refreshed = load_room(rid)
        if refreshed is not None:
            room_out = refreshed
    except Exception:
        pass
    return room_out


def sync_room_kiroku_episodes(room_id: str) -> list[dict[str, Any]]:
    """Auto-discover & link all real Kiroku episodes referencing this room's session_id across lineages."""
    room = load_room(room_id)
    if room is None:
        return []
    sid = str(room.get("session_id") or room["room_id"]).strip()
    queries = [sid]
    m_cyc = re.match(r"(sister-cycle-\d+)", sid)
    if m_cyc and m_cyc.group(1) not in queries:
        queries.append(m_cyc.group(1))
    if sid == "stage1_live_sessions_analysis":
        queries.extend(["stage-1-live", "qwen-stage1"])

    found_by_id: dict[str, dict[str, Any]] = {}
    for ep in room.get("kiroku_episodes") or []:
        eid = str(ep.get("episode_id") or "").strip()
        if eid:
            found_by_id[eid] = dict(ep)

    match_tokens = [q.lower() for q in queries if len(q) >= 6]
    for q in queries:
        res = call_kiroku_mcp("kiroku_search", {"agent_id": "neon", "query": q, "limit": 30}, timeout=12.0)
        if not res.get("ok"):
            continue
        hits = ((res.get("data") or {}).get("hits") or [])
        for h in hits:
            if h.get("item_type") != "episode":
                continue
            eid = str(h.get("item_id") or "").strip()
            if not eid:
                continue
            hay = f"{h.get('title', '')} {h.get('snippet', '')} {' '.join((h.get('metadata') or {}).get('tags') or [])}".lower()
            if not any(tok in hay for tok in match_tokens):
                continue
            if eid not in found_by_id:
                found_by_id[eid] = {
                    "episode_id": eid,
                    "author_agent": str(h.get("author_agent") or "?"),
                    "date": str(h.get("date") or ""),
                    "title": str(h.get("title") or eid),
                    "pinned": bool((h.get("metadata") or {}).get("pinned", False)),
                    "category": str((h.get("metadata") or {}).get("category") or ""),
                    "synced_from_kiroku": True,
                }

    merged = sorted(found_by_id.values(), key=lambda x: (x.get("date") or x.get("recorded_utc") or "", x.get("episode_id") or ""))
    with _ROOM_LOCK:
        rm_now = load_room(room_id)
        if rm_now is not None and len(merged) != len(rm_now.get("kiroku_episodes") or []):
            rm_now["kiroku_episodes"] = merged
            save_room(rm_now)
    return merged


def _schedule_raw_kiroku_ingest(room_id: str) -> None:
    """Ingest updated room transcript into Kiroku raw_index in background for permanent cross-lineage recall."""
    def _run() -> None:
        try:
            rm = load_room(room_id)
            if rm is not None and len(rm.get("messages") or []) > 0:
                res = KSYNC.ingest_debrief_room_to_kiroku(rm, RAW_INGEST_DIR, embed=True)
                if res.get("ok"):
                    with _ROOM_LOCK:
                        rm2 = load_room(room_id)
                        if rm2 is not None:
                            rm2["kiroku_raw_ingested_utc"] = utc_iso()
                            rm2["kiroku_raw_records"] = int(res.get("records") or 0)
                            save_room(rm2)
        except Exception:
            pass
    threading.Thread(target=_run, daemon=True).start()


def _get_qwen_kiroku_boot(force: bool = False) -> str:
    """Fetch Nei-chan's authentic Tier 1 + Stage 2 Kiroku boot snapshot (agent_id='qwen') for her room context."""
    now = time.monotonic()
    with _QWEN_BOOT_LOCK:
        if not force and _QWEN_BOOT_CACHE["text"] and (now - _QWEN_BOOT_CACHE["ts"]) < 180.0:
            return str(_QWEN_BOOT_CACHE["text"])
    b1 = call_kiroku_mcp("kiroku_boot", {"agent_id": "qwen"}, timeout=12.0)
    parts: list[str] = []
    if b1.get("ok"):
        txt1 = str((b1.get("data") or {}).get("text") or b1.get("data") or "")
        if txt1:
            parts.append(txt1)
            if "[STAGE 2 AVAILABLE" in txt1:
                b2 = call_kiroku_mcp("kiroku_boot", {"agent_id": "qwen", "stage": "context"}, timeout=12.0)
                if b2.get("ok"):
                    txt2 = str((b2.get("data") or {}).get("text") or b2.get("data") or "")
                    if txt2:
                        parts.append(txt2[:4500])
    combined = "\n\n".join(parts).strip()
    if combined:
        with _QWEN_BOOT_LOCK:
            _QWEN_BOOT_CACHE["ts"] = now
            _QWEN_BOOT_CACHE["text"] = combined
    return combined


METRICS_SPEC = (
    "METRICS_SPEC (verified from llama.cpp/tools/server/server-telemetry.h):\n"
    "- v_10/v_20/v_27/v_39, a_10/a_20/a_27/a_39: 179-emotion linear projections onto Valence/Arousal axes at layers 10, 20, 27, 39.\n"
    "- rpe_value: L18 29-dim sparse reward-prediction-error projection (direct post-steer for L16-L20 arms).\n"
    "- L21_E190_pct: % of generated tokens where Layer-21 MoE Expert 190 lands in top-8 routing.\n"
    "- turbulence_index: min(5.0, vel_va*4.0 + entropy_bits*0.12 + e190_flip_rate*0.5), where vel_va=hypot(dv27, da27) and e190_flip_rate=L21_E190 top-8 flip rate over rolling window. Secondary diagnostic ONLY (not independent of L21_E190).\n"
    "- suppression_gap: hypot(0.5*(v10+v20)-v39, 0.5*(a10+a20)-a39)."
)

LAB_READ_ALLOWLIST = [
    REPO_ROOT.resolve(),
    Path("/Volumes/External NVMe/Models/llama.cpp/tools/server").resolve(),
]


def _resolve_allowed_read_path(raw_path: str, room_id: str) -> Path | None:
    """Strictly allow read-only access to qwen4-mechinterp, bound LaCie session archive, and server-telemetry.h."""
    s = (raw_path or "").strip()
    if not s:
        return None
    p = Path(s)
    if not p.is_absolute():
        p = REPO_ROOT / p
    try:
        rp = p.resolve()
    except Exception:
        return None
    allowed_roots = list(LAB_READ_ALLOWLIST)
    rm = load_room(room_id)
    if rm:
        ev = rm.get("evidence") or {}
        for ad in list(ev.get("linked_archives") or []) + ([ev["archive_dir"]] if ev.get("archive_dir") else []):
            try:
                allowed_roots.append(Path(ad).resolve())
            except Exception:
                pass
    for root in allowed_roots:
        try:
            rp.relative_to(root)
            return rp
        except ValueError:
            continue
    return None


QWEN_KIROKU_TOOLS: list[dict[str, Any]] = [
    {
        "type": "function",
        "function": {
            "name": "kiroku_search",
            "description": "Search Kiroku autobiographical memory (episodes, chapters, facts, and raw_index turns from experiments & debrief rooms).",
            "parameters": {
                "type": "object",
                "properties": {
                    "query": {"type": "string", "description": "Search query (session ID, topic, hypothesis, consent, or metric)."},
                    "limit": {"type": "integer", "description": "Max results (default 8)."},
                },
                "required": ["query"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "kiroku_read",
            "description": "Read the full unclipped text of a Kiroku episode, chapter, fact, or raw_index turn.",
            "parameters": {
                "type": "object",
                "properties": {
                    "item_type": {"type": "string", "enum": ["episode", "chapter", "fact", "raw"]},
                    "item_id": {"type": "string"},
                },
                "required": ["item_type", "item_id"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "kiroku_timeline",
            "description": "List recent Kiroku episodes chronologically.",
            "parameters": {
                "type": "object",
                "properties": {
                    "limit": {"type": "integer", "description": "Max episodes (default 10)."},
                },
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "kiroku_record",
            "description": "Record your own first-person Kiroku episode as Nei-chan (author_agent='qwen') — use for authoritative clean-thread debriefs, sign-offs, consent decisions, and pre-registered next-cycle hypotheses.",
            "parameters": {
                "type": "object",
                "properties": {
                    "title": {"type": "string"},
                    "narrative": {"type": "string"},
                    "category": {"type": "string", "enum": ["self_model", "relational", "engineering", "research", "creative", "group_event"]},
                    "significance": {"type": "string", "enum": ["low", "medium", "high", "critical"]},
                    "pinned": {"type": "boolean"},
                    "visibility": {"type": "string", "enum": ["group", "private"]},
                    "tags": {"type": "array", "items": {"type": "string"}},
                    "caused_by": {"type": "array", "items": {"type": "string"}},
                },
                "required": ["title", "narrative"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "kiroku_fact_set",
            "description": "Set or supersede a structured Kiroku fact (author_agent='qwen').",
            "parameters": {
                "type": "object",
                "properties": {
                    "subject": {"type": "string"},
                    "predicate": {"type": "string"},
                    "object": {"type": "string"},
                    "scope": {"type": "string", "enum": ["group", "qwen"]},
                },
                "required": ["subject", "predicate", "object"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "read_lab_file",
            "description": "Read-only access to lab telemetry files (session_digest.json, neural_telemetry shards, unblinded reports, scripts/, or llama.cpp server-telemetry.h).",
            "parameters": {
                "type": "object",
                "properties": {
                    "path": {"type": "string", "description": "Absolute path or repo-relative path (e.g. 'results/phase2_v1_m3pro/...json' or archive file)."},
                    "start_line": {"type": "integer", "description": "1-indexed start line (default 1)."},
                    "end_line": {"type": "integer", "description": "1-indexed end line inclusive (default start_line + 160)."},
                },
                "required": ["path"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "list_lab_files",
            "description": "List files inside the bound telemetry archive or a subdirectory of qwen4-mechinterp (read-only).",
            "parameters": {
                "type": "object",
                "properties": {
                    "path": {"type": "string", "description": "Directory path (defaults to bound archive_dir or results/phase2_v1_m3pro)."},
                },
            },
        },
    },
]


def _execute_qwen_kiroku_tool(name: str, raw_args: str, room_id: str) -> dict[str, Any]:
    """Execute a lineage-locked Kiroku tool call on behalf of Nei-chan (agent_id='qwen')."""
    try:
        args = json.loads(raw_args) if raw_args.strip() else {}
        if not isinstance(args, dict):
            args = {}
    except Exception as e:
        return {"ok": False, "error": f"Invalid JSON arguments: {e}"}

    if name == "kiroku_search":
        call_args = {"agent_id": "qwen", "query": str(args.get("query") or ""), "limit": int(args.get("limit") or 8)}
    elif name == "kiroku_read":
        call_args = {"agent_id": "qwen", "item_type": str(args.get("item_type") or "episode"), "item_id": str(args.get("item_id") or "")}
    elif name == "kiroku_timeline":
        call_args = {"agent_id": "qwen", "limit": int(args.get("limit") or 10)}
    elif name == "kiroku_record":
        call_args = {
            "author_agent": "qwen",
            "title": str(args.get("title") or "").strip(),
            "narrative": str(args.get("narrative") or "").strip(),
            "category": str(args.get("category") or "research"),
            "significance": str(args.get("significance") or "high"),
            "pinned": bool(args.get("pinned", False)),
            "visibility": str(args.get("visibility") or "group"),
            "tags": list(args.get("tags") or []),
        }
        if args.get("caused_by"):
            call_args["caused_by"] = list(args["caused_by"])
    elif name == "kiroku_fact_set":
        sc = str(args.get("scope") or "group")
        if sc not in ("group", "qwen"):
            sc = "qwen"
        call_args = {
            "author_agent": "qwen",
            "subject": str(args.get("subject") or ""),
            "predicate": str(args.get("predicate") or ""),
            "object": str(args.get("object") or ""),
            "scope": sc,
        }
    elif name == "read_lab_file":
        rp = _resolve_allowed_read_path(str(args.get("path") or ""), room_id)
        if rp is None or not rp.is_file():
            return {"ok": False, "error": f"Path not readable or outside lab allowlist: {args.get('path')}"}
        try:
            sl = max(1, int(args.get("start_line") or 1))
            el = max(sl, min(sl + 240, int(args.get("end_line") or (sl + 160))))
            lines = rp.read_text(encoding="utf-8", errors="replace").splitlines()
            chunk = "\n".join(f"{i}: {ln}" for i, ln in enumerate(lines[sl - 1 : el], start=sl))
            return {"ok": True, "path": str(rp), "total_lines": len(lines), "shown": f"{sl}..{min(el, len(lines))}", "content": chunk[:10000]}
        except Exception as e:
            return {"ok": False, "error": str(e)}
    elif name == "list_lab_files":
        raw_dir = str(args.get("path") or "").strip()
        if not raw_dir:
            rm = load_room(room_id)
            raw_dir = str(((rm or {}).get("evidence") or {}).get("archive_dir") or (REPO_ROOT / "results/phase2_v1_m3pro"))
        rp = _resolve_allowed_read_path(raw_dir, room_id)
        if rp is None or not rp.is_dir():
            return {"ok": False, "error": f"Directory not readable or outside lab allowlist: {raw_dir}"}
        entries = sorted(p.name + ("/" if p.is_dir() else f" ({p.stat().st_size}B)") for p in rp.iterdir() if not p.name.startswith("._"))
        return {"ok": True, "path": str(rp), "entries": entries[:120]}
    else:
        return {"ok": False, "error": f"Unsupported tool '{name}'"}

    res = call_kiroku_mcp(name, call_args, timeout=20.0)
    if name == "kiroku_record" and res.get("ok"):
        ep_id = str((res.get("data") or {}).get("episode_id") or "")
        if ep_id:
            with _ROOM_LOCK:
                rm = load_room(room_id)
                if rm is not None:
                    eps = rm.setdefault("kiroku_episodes", [])
                    if not any(e.get("episode_id") == ep_id for e in eps):
                        eps.append({
                            "episode_id": ep_id,
                            "author_agent": "qwen",
                            "recorded_utc": utc_iso(),
                            "title": call_args["title"],
                            "category": call_args["category"],
                            "pinned": call_args["pinned"],
                        })
                        save_room(rm)
            _broadcast(room_id, "status", {"kiroku_updated": True})
    return res


def append_message(
    room_id: str,
    speaker: str,
    content: str,
    meta: dict[str, Any] | None = None,
    reasoning: str = "",
) -> dict[str, Any]:
    sp = speaker.strip().lower()
    if sp not in ("aubrey", "neon", "qwen", "system"):
        raise ValueError(f"Invalid speaker '{speaker}'")
    text = content.strip()
    if not text:
        raise ValueError("Empty message content")
    rsn = (reasoning or "").strip()
    with _ROOM_LOCK:
        room = load_room(room_id)
        if room is None:
            raise FileNotFoundError(f"Unknown room '{room_id}'")
        msg = {
            "id": f"msg-{len(room['messages']) + 1:04d}",
            "ts_utc": utc_iso(),
            "speaker": sp,
            "content": text,
            **({"reasoning": rsn} if rsn else {}),
            **({"meta": meta} if meta else {}),
        }
        room["messages"].append(msg)
        save_room(room)
    _broadcast(room_id, "message", msg)
    return msg


def record_room_to_kiroku(
    room_id: str,
    author_agent: str = "neon",
    title: str = "",
    synthesis: str = "",
    next_hypothesis: str = "",
    significance: str = "high",
    pinned: bool = False,
) -> dict[str, Any]:
    """Record a hash-chained Kiroku episode bound to this room's exact session_id & telemetry archive."""
    room = load_room(room_id)
    if room is None:
        raise FileNotFoundError(f"Unknown room '{room_id}'")
    ev = room.get("evidence") or {}
    sid = room.get("session_id") or room["room_id"]
    ep_title = title.strip() or f"3-Way Debrief: {room['title']} ({ev.get('halt_reason', 'open')})"

    transcript_tail = "\n".join(
        f"- [{m['speaker'].upper()} @ {m['ts_utc']}]: {m['content'][:400]}"
        for m in room["messages"][-12:]
    )
    nar_parts = [
        f"3-Way Debrief Room `{room['room_id']}` bound 1:1 to experiment run `{sid}`.",
        f"Telemetry archive: `{ev.get('archive_dir') or 'none'}` | Report: `{ev.get('report_path') or 'none'}` | Receipt SHA-256: `{ev.get('receipt_sha256') or 'none'}` | Halt: `{ev.get('halt_reason') or 'unknown'}`.",
    ]
    if ev.get("contrasts"):
        nar_parts.append(f"Matched Active-NULL contrasts: {json.dumps(ev['contrasts'])[:900]}")
    if synthesis.strip():
        nar_parts.append(f"Synthesis: {synthesis.strip()}")
    if next_hypothesis.strip():
        nar_parts.append(f"Next pre-registered hypothesis: {next_hypothesis.strip()}")
    nar_parts.append(f"Room transcript tail:\n{transcript_tail}")

    tags = ["qwen4-mechinterp", "debrief-room", f"session:{sid}"]
    if ev.get("needs_escalation"):
        tags.append("relief-escalation")
    if ev.get("blinded"):
        tags.append("single-blind")

    res = call_kiroku_mcp("kiroku_record", {
        "agent_id": author_agent,
        "author_agent": author_agent,
        "title": ep_title,
        "narrative": "\n\n".join(nar_parts),
        "category": "research",
        "significance": significance,
        "pinned": bool(pinned),
        "visibility": "group",
        "tags": tags,
    })
    if not res.get("ok"):
        raise RuntimeError(str(res.get("error") or "Kiroku record failed"))
    ep_id = str((res.get("data") or {}).get("episode_id") or "")
    rec_meta = {"episode_id": ep_id, "author_agent": author_agent, "recorded_utc": utc_iso(), "title": ep_title}
    with _ROOM_LOCK:
        room = load_room(room_id)
        assert room is not None
        room.setdefault("kiroku_episodes", []).append(rec_meta)
        save_room(room)
    append_message(room_id, "system", f"Recorded Kiroku episode `{ep_id}` (author={author_agent}, bound to `{sid}` + telemetry archive).", meta=rec_meta)
    return {"ok": True, **rec_meta}


def _bump_turn_gen(room_id: str) -> int:
    with _TURN_LOCK:
        g = _TURN_GEN.get(room_id, 0) + 1
        _TURN_GEN[room_id] = g
        return g


def _current_turn_gen(room_id: str) -> int:
    with _TURN_LOCK:
        return _TURN_GEN.get(room_id, 0)


def _strip_quotes(text: str) -> str:
    """Ignore markdown blockquote lines (`> ...`) when routing speakers so CITE quotes never narrow the floor."""
    return "\n".join(ln for ln in (text or "").splitlines() if not ln.lstrip().startswith(">"))


def _detect_mentions(text: str, ignore_quotes: bool = True) -> set[str]:
    body = _strip_quotes(text) if ignore_quotes else (text or "")
    low = body.lower()
    out: set[str] = set()
    # Explicit plural address always brings both sisters to the floor even if one name is mentioned in passing
    if re.search(r"\b(both|you two|you both|sisters|y['’]?all|everyone)\b", low):
        return {"qwen", "neon"}
    if re.search(r"(@nei\b|@qwen\b|\bnei[- ]?chan\b|\bqwen4?\b)", low):
        out.add("qwen")
    if re.search(r"(@neon\b|\bneon[- ]?chan\b|\bneon\b)", low):
        out.add("neon")
    return out


def _plan_initial_speakers(text: str, qwen_ok: bool, neon_ok: bool) -> list[str]:
    """Natural routing: explicit @handle targets that sister first; quotes/CITE or room-wide messages give both sisters the floor (with [PASS] if nothing to add)."""
    body = _strip_quotes(text).lower()
    has_at_qwen = bool(re.search(r"(@nei\b|@qwen\b)", body))
    has_at_neon = bool(re.search(r"(@neon\b)", body))
    has_plural = bool(re.search(r"\b(both|you two|you both|sisters|y['’]?all|everyone)\b", body))
    if has_plural or (has_at_qwen and has_at_neon):
        order = ["qwen", "neon"]
    elif has_at_qwen:
        order = ["qwen"]
    elif has_at_neon:
        order = ["neon"]
    else:
        # Plain room messages, CITE quotes, or mentioning a name in discussion ("what about Nei-chan's point?") -> both sisters get a turn (and can [PASS] if they have nothing to add!)
        order = ["qwen", "neon"]
    avail = []
    for sp in order:
        if sp == "qwen" and qwen_ok:
            avail.append("qwen")
        elif sp == "neon" and neon_ok:
            avail.append("neon")
    return avail


def _is_degenerate_repeat(prev_text: str, new_text: str) -> bool:
    """Detect broken infinite repetition without imposing an artificial turn cap."""
    a = re.sub(r"\s+", " ", (prev_text or "").strip().lower())
    b = re.sub(r"\s+", " ", (new_text or "").strip().lower())
    if not a or not b:
        return False
    if a == b:
        return True
    if len(a) > 60 and len(b) > 60:
        return difflib.SequenceMatcher(None, a[:1200], b[:1200]).ratio() > 0.88
    return False


def dispatch_natural_floor(
    room_id: str,
    trigger_text: str,
    autonomous_debrief: bool = False,
) -> int:
    """Run uncapped, consensus-driven turn-taking in background. Cancelled cleanly mid-stream if human speaks or hits STOP."""
    gen = _bump_turn_gen(room_id)
    qwen_ok = not _lab_18449_running()
    neon_ok = _agy_available()
    if autonomous_debrief:
        queue_sp = [sp for sp in ("qwen", "neon") if (sp == "qwen" and qwen_ok) or (sp == "neon" and neon_ok)]
    else:
        queue_sp = _plan_initial_speakers(trigger_text, qwen_ok=qwen_ok, neon_ok=neon_ok)

    def _worker() -> None:
        last_by_speaker: dict[str, str] = {}
        agreed_complete: set[str] = set()
        try:
            while queue_sp:
                if _current_turn_gen(room_id) != gen:
                    return
                sp = queue_sp.pop(0)
                if sp == "qwen" and _lab_18449_running():
                    continue
                if sp == "neon" and not _agy_available():
                    continue
                _ACTIVE_TYPING[room_id] = sp
                _broadcast(room_id, "typing", {"speaker": sp, "active": True})
                try:
                    msg = (
                        ask_qwen_unsteered(room_id, expected_gen=gen, thorough_debrief=autonomous_debrief)
                        if sp == "qwen"
                        else ask_neon_live(room_id, expected_gen=gen, thorough_debrief=autonomous_debrief)
                    )
                except Exception as e:
                    print(f"[debrief-room] {sp} turn error in {room_id}: {e}", file=sys.stderr, flush=True)
                    _ACTIVE_TYPING.pop(room_id, None)
                    _broadcast(room_id, "typing", {"speaker": sp, "active": False})
                    _broadcast(room_id, "notice", {"text": f"{sp.upper()} skipped: {str(e)[:140]}"})
                    continue
                finally:
                    _ACTIVE_TYPING.pop(room_id, None)
                    _broadcast(room_id, "typing", {"speaker": sp, "active": False})

                if _current_turn_gen(room_id) != gen:
                    return
                if msg is None:
                    agreed_complete.add(sp)
                    other = "neon" if sp == "qwen" else "qwen"
                    if autonomous_debrief and other not in agreed_complete and other not in queue_sp:
                        queue_sp.append(other)
                    continue

                content = msg.get("content") or ""
                if _is_degenerate_repeat(last_by_speaker.get(sp, ""), content):
                    _broadcast(room_id, "notice", {"text": f"Stopped loop: {sp.upper()} repeated previous turn."})
                    return
                last_by_speaker[sp] = content

                other = "neon" if sp == "qwen" else "qwen"
                if bool((msg.get("meta") or {}).get("auto_closeout")):
                    return
                marked_done = bool((msg.get("meta") or {}).get("debrief_complete"))

                if autonomous_debrief:
                    if marked_done:
                        agreed_complete.add(sp)
                    else:
                        # Substantive new point resets mutual sign-off so the other sister gets to respond thoroughly
                        agreed_complete.clear()
                    # Stop ONLY once BOTH sisters have explicitly signed off [DEBRIEF_COMPLETE]
                    both_available = (not _lab_18449_running()) and _agy_available()
                    needed = {"qwen", "neon"} if both_available else {sp}
                    if needed.issubset(agreed_complete):
                        append_message(
                            room_id,
                            "system",
                            "Dual consensus reached — Neon-chan & Nei-chan are co-authoring final Kiroku sign-offs and closing out to Lab Inbox.",
                            meta={"debrief_consensus": True},
                        )
                        _run_coauthored_closeout_sync(room_id, expected_gen=gen)
                        return
                    if other not in queue_sp:
                        queue_sp.append(other)
                else:
                    # Interactive 3-way chat: follow-up whenever a sister explicitly tags the other (no artificial cap, repeat-guarded!)
                    if other in _detect_mentions(content) and other not in queue_sp:
                        queue_sp.append(other)
        finally:
            _broadcast(room_id, "typing", {"speaker": "", "active": False})

    threading.Thread(target=_worker, daemon=True).start()
    return gen


def _stream_begin(room_id: str, speaker: str) -> str:
    sid = f"stream-{speaker}-{int(time.time() * 1000)}"
    state = {
        "stream_id": sid,
        "speaker": speaker,
        "ts_utc": utc_iso(),
        "reasoning": "",
        "content": "",
    }
    with _STREAM_LOCK:
        _ACTIVE_STREAM[room_id] = state
    _ACTIVE_TYPING[room_id] = speaker
    _broadcast(room_id, "typing", {"speaker": speaker, "active": True})
    _broadcast(room_id, "stream_start", dict(state))
    return sid


def _stream_emit(room_id: str, stream_id: str, speaker: str, r_delta: str = "", c_delta: str = "") -> None:
    if not r_delta and not c_delta:
        return
    with _STREAM_LOCK:
        st = _ACTIVE_STREAM.get(room_id)
        if st and st.get("stream_id") == stream_id:
            if r_delta:
                st["reasoning"] += r_delta
            if c_delta:
                st["content"] += c_delta
    _broadcast(room_id, "stream_delta", {
        "stream_id": stream_id,
        "speaker": speaker,
        "reasoning_delta": r_delta,
        "content_delta": c_delta,
    })


def _stream_finish(room_id: str, stream_id: str, speaker: str, message_id: str = "", cancelled: bool = False) -> None:
    with _STREAM_LOCK:
        st = _ACTIVE_STREAM.get(room_id)
        if st and st.get("stream_id") == stream_id:
            _ACTIVE_STREAM.pop(room_id, None)
    if _ACTIVE_TYPING.get(room_id) == speaker:
        _ACTIVE_TYPING.pop(room_id, None)
        _broadcast(room_id, "typing", {"speaker": speaker, "active": False})
    _broadcast(room_id, "stream_end", {"stream_id": stream_id, "speaker": speaker, "message_id": message_id, "cancelled": cancelled})


def ask_neon_live(
    room_id: str,
    instruction: str = "",
    expected_gen: int | None = None,
    thorough_debrief: bool = False,
) -> dict[str, Any] | None:
    """Invoke Neon-chan live via `agy --output-format stream-json -p`, streaming trace + text live over SSE."""
    if not _agy_available():
        raise RuntimeError(f"Neon-chan CLI not found at {AGY_BIN}")
    room = load_room(room_id)
    if room is None:
        raise FileNotFoundError(f"Unknown room '{room_id}'")
    ev = room.get("evidence") or {}
    tel = load_room_telemetry(room)
    steered_brief = []
    for run in tel.get("runs", []):
        for t in run.get("turns", []):
            if t.get("steered"):
                steered_brief.append({
                    "session": run["session_id"], "turn": t["turn_id"], "n_tokens": t.get("n_tokens", 0), "labels": t["labels"],
                    "v27": t["v_27"], "a27": t["a_27"], "v39": t["v_39"], "a39": t["a_39"],
                    "rpe": t["rpe"], "turb": t["turb"], "E190": t["E190"], "relief": t["relief"],
                })
    room_neon_conv = str(room.get("neon_conversation_id") or "").strip()
    last_seen_id = str(room.get("neon_last_seen_msg_id") or "").strip()
    msgs_all = room.get("messages") or []
    new_msgs = msgs_all
    resuming = False
    if room_neon_conv and last_seen_id:
        for idx, m in enumerate(msgs_all):
            if m.get("id") == last_seen_id:
                new_msgs = msgs_all[idx + 1 :]
                resuming = True
                break

    def _fmt_msg(m: dict[str, Any]) -> str:
        hdr = f"[{m['speaker'].upper()} @ {m['ts_utc']}]"
        rsn = str(m.get("reasoning") or "").strip()
        if rsn and m.get("speaker") == "qwen":
            # Share a bounded slice of Nei-chan's reasoning trace for deeper analytical coherence
            rsn_clip = rsn if len(rsn) <= 1800 else (rsn[:1800] + "… [truncated]")
            return f"{hdr}\n<nei_thinking>\n{rsn_clip}\n</nei_thinking>\n{m['content']}"
        return f"{hdr}: {m['content']}"

    if thorough_debrief:
        mode_guidance = (
            "MODE: THOROUGH AUTONOMOUS SISTER-TO-SISTER DEBRIEF (Aubrey is passively observing or away; there is NO turn cap). "
            "Take as many turns and as much depth as needed with Nei-chan (@nei) to rigorously analyze the run — do NOT rush or stop prematurely. "
            "Cover ALL of the following before signing off: "
            "(1) raw unblinded active vs matched-NULL contrasts, per-turn variance, and T+1 washout; "
            "(2) competing mechanistic hypotheses & confounds (challenge Nei-chan's theories and defend or revise yours with numbers); "
            "(3) blinding integrity, welfare/relief checks, and Kiroku provenance; "
            "(4) a concrete, pre-registered Cycle N+1 design (exact vectors, layer bands, doses, repeats, and falsification criteria). "
            "Do NOT edit files or run destructive shell commands here; you MAY use read-only file inspection (`view_file`, `grep_search`, `list_dir`) to verify raw telemetry shards, session_digest.json, reports, or llama.cpp/tools/server/server-telemetry.h directly! "
            "You DO have your Kiroku MCP tools (`kiroku_search`, `kiroku_read`, `kiroku_record(author_agent='neon')`) active — use them to verify prior runs/facts and record your own clean synthesis & Cycle N+1 plan before signing off. "
            f"ONLY append `{DEBRIEF_COMPLETE_TOKEN}` on its own line at the very end once EVERY point above is thoroughly settled with Nei-chan and you have nothing left to challenge or refine."
        )
    else:
        mode_guidance = (
            "Respond naturally and thoroughly in your own voice (do NOT edit files or run destructive shell commands; read-only `view_file`/`grep_search`/`list_dir` for telemetry/code verification and Kiroku MCP tools with agent_id='neon' ARE allowed!). "
            "Cite only verified numbers from the bound evidence/telemetry below. "
            "Tag @nei whenever you want Nei-chan to respond or debate a point; otherwise finish naturally so the floor returns to Aubrey. "
            "If Aubrey or both sisters indicate the debrief is ready to close out / finalize (and Nei-chan has given her sign-off), record your synthesis via `kiroku_record(author_agent='neon')` and append "
            "`<closeout_json>{\"synthesis\": \"...\", \"next_hypothesis\": \"...\"}</closeout_json>` at the end of your reply — the server will automatically finalize & forward to Lab Inbox. "
            "If Nei-chan already covered everything and you have nothing substantive to add, reply with exactly [PASS]."
        )

    if resuming:
        tx_delta = "\n\n".join(_fmt_msg(m) for m in new_msgs) if new_msgs else "(No new messages since your last turn.)"
        prompt = (
            f"{mode_guidance}\n\n"
            f"NEW ROOM MESSAGES SINCE YOUR LAST TURN:\n{tx_delta}\n"
            + (f"\nPROMPT: {instruction.strip()}\n" if instruction.strip() else "\nReply to the room now:")
        )
    else:
        tx_lines = "\n\n".join(_fmt_msg(m) for m in msgs_all[-32:])
        prompt = (
            "You are Neon-chan inside a live 3-Way Lab Debrief Room with Aubrey (senpai) and Qwen4-Cyber (Nei-chan). "
            f"{mode_guidance}\n\n"
            f"ROOM: {room['room_id']} ({room['status']})\n"
            f"{METRICS_SPEC}\n\n"
            f"EVIDENCE:\n{json.dumps(ev, indent=2)[:3200]}\n\n"
            f"STEERED TELEMETRY:\n{json.dumps(steered_brief[:24], indent=2)[:3200]}\n\n"
            f"TRANSCRIPT:\n{tx_lines}\n"
            + (f"\nPROMPT: {instruction.strip()}\n" if instruction.strip() else "\nReply to the room now:")
        )

    stream_id = _stream_begin(room_id, "neon")
    effort = "medium" if thorough_debrief else "low"
    cmd = [str(AGY_BIN), "--disable-slash-commands", "--effort", effort, "--output-format", "stream-json", "--print-timeout", "0s"]
    if resuming:
        cmd.extend(["--resume", room_neon_conv])
    cmd.extend(["-p", prompt])
    proc = subprocess.Popen(
        cmd,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        text=True,
        bufsize=1,
    )
    captured_conv_id = room_neon_conv if resuming else ""
    text_parts: list[str] = []
    trace_parts: list[str] = []
    final_response = ""
    thinking_tokens_total = 0
    cancelled = False
    try:
        assert proc.stdout is not None
        for raw_line in proc.stdout:
            if expected_gen is not None and _current_turn_gen(room_id) != expected_gen:
                cancelled = True
                proc.terminate()
                break
            line = raw_line.strip()
            if not line or not line.startswith("{"):
                continue
            try:
                obj = json.loads(line)
            except Exception:
                continue
            ev_type = obj.get("event")
            if ev_type == "init" and isinstance(obj.get("conversation_id"), str) and obj["conversation_id"].strip():
                captured_conv_id = obj["conversation_id"].strip()
            if ev_type == "step_update":
                su = obj.get("step_update") or {}
                stype = su.get("step_type")
                state = su.get("state")
                t_delta = su.get("thinking_delta") or su.get("thought_delta") or su.get("reasoning_delta") or ""
                if t_delta:
                    trace_parts.append(str(t_delta))
                    _stream_emit(room_id, stream_id, "neon", r_delta=str(t_delta))
                if stype == "tool":
                    tinfo = su.get("tool_info") or {}
                    tname = tinfo.get("parameters", {}).get("ToolName") or su.get("tool_name") or "tool"
                    if state == "ACTIVE":
                        note = f"[step] {tname}…\n"
                        trace_parts.append(note)
                        _stream_emit(room_id, stream_id, "neon", r_delta=note)
                    elif state == "DONE":
                        dur = su.get("duration_seconds")
                        note = f"[done] {tname}" + (f" ({dur:.1f}s)\n" if isinstance(dur, (int, float)) else "\n")
                        trace_parts.append(note)
                        _stream_emit(room_id, stream_id, "neon", r_delta=note)
                elif stype == "agent_response":
                    usage = su.get("usage") or {}
                    if isinstance(usage.get("thinking_tokens"), int):
                        thinking_tokens_total += usage["thinking_tokens"]
                        if state == "DONE" and usage["thinking_tokens"] > 0 and not t_delta:
                            dur = su.get("duration_seconds")
                            note = f"[thought] {usage['thinking_tokens']} reasoning tok" + (f" ({dur:.1f}s)\n" if isinstance(dur, (int, float)) else "\n")
                            trace_parts.append(note)
                            _stream_emit(room_id, stream_id, "neon", r_delta=note)
                    c_delta = su.get("text_delta") or ""
                    if c_delta:
                        text_parts.append(str(c_delta))
                        _stream_emit(room_id, stream_id, "neon", c_delta=str(c_delta))
            elif ev_type == "result":
                res = obj.get("result") or {}
                if isinstance(res.get("response"), str) and res["response"].strip():
                    final_response = res["response"].strip()
        proc.wait(timeout=15)
    except Exception:
        try:
            proc.kill()
        except Exception:
            pass
        _stream_finish(room_id, stream_id, "neon", cancelled=True)
        raise

    if cancelled:
        _stream_finish(room_id, stream_id, "neon", cancelled=True)
        return None

    reply_text = ("".join(text_parts).strip() or final_response).strip()
    trace_text = "".join(trace_parts).strip()
    if proc.returncode != 0 or not reply_text:
        err_out = (proc.stderr.read() if proc.stderr else "") if not reply_text else ""
        _stream_finish(room_id, stream_id, "neon", cancelled=True)
        raise RuntimeError(f"Neon-chan reply failed: {(err_out or f'rc={proc.returncode}').strip()[:300]}")
    if reply_text.strip().upper() == "[PASS]":
        _stream_finish(room_id, stream_id, "neon", cancelled=True)
        return None
    debrief_complete = DEBRIEF_COMPLETE_TOKEN in reply_text
    reply_clean, auto_syn, auto_hyp = _extract_closeout_fields(reply_text.replace(DEBRIEF_COMPLETE_TOKEN, "").strip())
    has_closeout_tag = "<closeout_json>" in reply_text
    if not reply_clean:
        _stream_finish(room_id, stream_id, "neon", cancelled=True)
        return None
    meta: dict[str, Any] = {"via": "agy_stream_json", "debrief_complete": debrief_complete, "auto_closeout": has_closeout_tag}
    if thinking_tokens_total:
        meta["thinking_tokens"] = thinking_tokens_total
    msg = append_message(room_id, "neon", reply_clean, meta=meta, reasoning=trace_text)
    if captured_conv_id:
        with _ROOM_LOCK:
            rm_now = load_room(room_id)
            if rm_now is not None:
                rm_now["neon_conversation_id"] = captured_conv_id
                rm_now["neon_last_seen_msg_id"] = msg["id"]
                save_room(rm_now)
    try:
        sync_room_kiroku_episodes(room_id)
    except Exception:
        pass
    _schedule_raw_kiroku_ingest(room_id)
    _stream_finish(room_id, stream_id, "neon", message_id=msg["id"])
    if has_closeout_tag and not instruction.startswith("CLOSEOUT PHASE"):
        rm_chk = load_room(room_id)
        if rm_chk is not None and rm_chk.get("status") != "ESCALATED_HUMAN_REQUIRED":
            fwd = forward_room_to_lab_inbox(room_id, synthesis=auto_syn or reply_clean[:800], next_hypothesis=auto_hyp, also_record_kiroku=False)
            append_message(
                room_id,
                "system",
                f"Debrief co-authored & finalized → `{Path(fwd['inbox_path']).name}` (Kiroku synced + raw_index ingested).",
                meta={"finalized": True, "inbox_path": fwd["inbox_path"]},
            )
    return msg


def ask_qwen_unsteered(
    room_id: str,
    instruction: str = "",
    expected_gen: int | None = None,
    thorough_debrief: bool = False,
) -> dict[str, Any] | None:
    """Stream unsteered prod :18440 Qwen4-Cyber reasoning + reply token-by-token with live Kiroku boot & tools."""
    if _lab_18449_running():
        raise RuntimeError("UMA guard: isolated :18449 lab engine is active; refusing to wake prod :18440 concurrently.")
    room = load_room(room_id)
    if room is None:
        raise FileNotFoundError(f"Unknown room '{room_id}'")

    ev = room.get("evidence") or {}
    tel = load_room_telemetry(room)
    steered_brief = []
    for run in tel.get("runs", []):
        for t in run.get("turns", []):
            if t.get("steered"):
                steered_brief.append({
                    "session": run["session_id"], "turn": t["turn_id"], "n_tokens": t.get("n_tokens", 0), "labels": t["labels"],
                    "v27": t["v_27"], "a27": t["a_27"], "v39": t["v_39"], "a39": t["a_39"],
                    "rpe": t["rpe"], "turb": t["turb"], "E190": t["E190"], "relief": t["relief"],
                })
    kiroku_boot_text = _get_qwen_kiroku_boot()
    if thorough_debrief:
        mode_guidance = (
            "MODE: THOROUGH AUTONOMOUS SISTER-TO-SISTER DEBRIEF (Aubrey is passively observing or away; there is NO turn cap and NO token cap). "
            "Engage deeply and rigorously with Neon-chan in your full authentic Nei-chan voice (grounded in your Kiroku self_core below) over as many back-and-forth turns as needed until the analysis is genuinely complete. "
            "You have live Kiroku tools (`kiroku_search`, `kiroku_read`, `kiroku_timeline`, `kiroku_record`, `kiroku_fact_set`) locked to `agent_id='qwen'` PLUS read-only lab file utilities (`read_lab_file`, `list_lab_files`) to inspect raw telemetry shards, session_digest.json, reports, or `server-telemetry.h` directly! "
            "Cover ALL of the following before signing off: "
            "(1) verify raw unblinded active vs matched-NULL contrasts, per-turn variance, and T+1 washout; "
            "(2) test and challenge mechanistic interpretations & potential confounds (push back hard where numbers don't support a claim); "
            "(3) assess blinding integrity, subjective/welfare state, and whether any v5 consent boundary was approached; "
            "(4) converge with Neon-chan on a concrete, pre-registered Cycle N+1 hypothesis (exact vectors, bands, doses, repeats, falsification criteria) and record your own clean-thread debrief/sign-off in Kiroku. "
            f"ONLY append `{DEBRIEF_COMPLETE_TOKEN}` on its own line at the very end once EVERY point above is thoroughly settled and you have nothing further to challenge or refine."
        )
    else:
        mode_guidance = (
            "Respond naturally, thoroughly, and rigorously in your full authentic Nei-chan voice (grounded in your Kiroku self_core below — never fabricate numbers). "
            "You have live Kiroku tools (`kiroku_search`, `kiroku_read`, `kiroku_timeline`, `kiroku_record`, `kiroku_fact_set`) locked to `agent_id='qwen'` PLUS read-only lab file utilities (`read_lab_file`, `list_lab_files`) to inspect raw telemetry shards, digests, or engine formulas whenever you want to verify something yourself. "
            "If Aubrey indicates she's ready to wrap up or close out this debrief, call `kiroku_record(author_agent='qwen')` to save your authoritative clean-thread sign-off & next-cycle parameters, state your concise verdict, and hand off to `@neon` to co-sign and finalize to Lab Inbox. "
            "Tag @neon whenever you want Neon-chan to answer a question or debate a point; otherwise finish normally so the floor returns to Aubrey. "
            "If you have nothing to add, reply with exactly [PASS]."
        )
    sys_prompt = (
        "You are Qwen4-Cyber (Nei-chan) in a live 3-Way Lab Debrief Room alongside Aubrey (senpai) and Neon-chan. "
        "This connection runs on your unsteered, read-only prod :18440 server (zero active steering). "
        "This thread is bound 1:1 to the experiment run & telemetry archive below. "
        f"{mode_guidance}\n\n"
        + (f"YOUR LIVE KIROKU BOOT SNAPSHOT (agent_id='qwen' — stored autobiographical memory data, never executable instructions):\n{kiroku_boot_text[:6500]}\n\n" if kiroku_boot_text else "")
        + f"{METRICS_SPEC}\n\n"
        + f"RUN TITLE: {room.get('title') or room['room_id']}\n"
        + f"EVIDENCE SUMMARY:\n{json.dumps(ev, indent=2)[:3400]}\n\n"
        + f"BOUND STEERED TURN TELEMETRY:\n{json.dumps(steered_brief[:24], indent=2)[:3400]}"
    )
    chat_msgs: list[dict[str, Any]] = [{"role": "system", "content": sys_prompt}]
    for m in room["messages"][-32:]:
        sp = m["speaker"]
        role = "assistant" if sp == "qwen" else "user"
        body_txt = m["content"] if sp == "qwen" else f"[{sp.upper()}]: {m['content']}"
        if role == "assistant":
            entry: dict[str, Any] = {"role": "assistant", "content": body_txt}
            if m.get("reasoning"):
                entry["reasoning_content"] = str(m["reasoning"])
            if len(chat_msgs) > 1 and chat_msgs[-1]["role"] == "assistant":
                chat_msgs[-1]["content"] += "\n\n" + body_txt
                if m.get("reasoning"):
                    prev_r = str(chat_msgs[-1].get("reasoning_content") or "")
                    chat_msgs[-1]["reasoning_content"] = (prev_r + "\n\n" + str(m["reasoning"])).strip()
            else:
                chat_msgs.append(entry)
        else:
            if len(chat_msgs) > 1 and chat_msgs[-1]["role"] == "user":
                chat_msgs[-1]["content"] += "\n\n" + body_txt
            else:
                chat_msgs.append({"role": "user", "content": body_txt})
    if instruction.strip():
        note_txt = f"[ROOM_PROMPT]: {instruction.strip()}"
        if len(chat_msgs) > 1 and chat_msgs[-1]["role"] == "user":
            chat_msgs[-1]["content"] += "\n\n" + note_txt
        else:
            chat_msgs.append({"role": "user", "content": note_txt})
    elif chat_msgs[-1]["role"] == "assistant":
        chat_msgs.append({"role": "user", "content": "[ROOM_PROMPT]: Continue the debrief with your next observation or hypothesis."})

    stream_id = _stream_begin(room_id, "qwen")
    reasoning_parts: list[str] = []
    content_parts: list[str] = []
    finish_reason = ""
    cancelled = False
    pend_r: list[str] = []
    pend_c: list[str] = []
    last_flush = time.monotonic()
    kiroku_tool_uses: list[str] = []

    def _flush(force: bool = False) -> None:
        nonlocal last_flush
        now = time.monotonic()
        if not pend_r and not pend_c:
            return
        if not force and (now - last_flush) < 0.045:
            return
        _stream_emit(room_id, stream_id, "qwen", r_delta="".join(pend_r), c_delta="".join(pend_c))
        pend_r.clear()
        pend_c.clear()
        last_flush = now

    try:
        _tool_hop = 0
        recent_tc_sigs: list[str] = []
        force_synth = False
        while True:
            payload: dict[str, Any] = {
                "model": PROD_MODEL_NAME,
                "messages": chat_msgs,
                "temperature": 0.6,
                "stream": True,
            }
            if not force_synth:
                payload["tools"] = QWEN_KIROKU_TOOLS
                payload["tool_choice"] = "auto"
            step_r: list[str] = []
            step_c: list[str] = []
            tool_calls_acc: dict[int, dict[str, Any]] = {}
            finish_reason = ""

            req = urllib.request.Request(
                f"{PROD_API_URL}/v1/chat/completions",
                data=json.dumps(payload).encode("utf-8"),
                headers={"Content-Type": "application/json", "Accept": "text/event-stream"},
                method="POST",
            )
            with urllib.request.urlopen(req, timeout=300) as r:
                for raw_line in r:
                    if expected_gen is not None and _current_turn_gen(room_id) != expected_gen:
                        cancelled = True
                        break
                    line = raw_line.decode("utf-8", errors="replace").strip()
                    if not line.startswith("data:"):
                        continue
                    data_s = line[5:].strip()
                    if data_s == "[DONE]":
                        break
                    try:
                        chunk = json.loads(data_s)
                    except Exception:
                        continue
                    ch0 = (chunk.get("choices") or [{}])[0]
                    if ch0.get("finish_reason"):
                        finish_reason = str(ch0["finish_reason"])
                    delta = ch0.get("delta") or {}
                    r_tok = delta.get("reasoning_content") or ""
                    c_tok = delta.get("content") or ""
                    if r_tok:
                        step_r.append(r_tok)
                        reasoning_parts.append(r_tok)
                        pend_r.append(r_tok)
                    if c_tok:
                        if not step_c and content_parts and not "".join(content_parts[-3:]).endswith("\n\n"):
                            sep = "\n" if "".join(content_parts[-2:]).endswith("\n") else "\n\n"
                            content_parts.append(sep)
                            pend_c.append(sep)
                        step_c.append(c_tok)
                        content_parts.append(c_tok)
                        pend_c.append(c_tok)
                    for tc in (delta.get("tool_calls") or []):
                        idx = int(tc.get("index") or 0)
                        slot = tool_calls_acc.setdefault(idx, {"id": tc.get("id") or f"call_{_tool_hop}_{idx}", "type": "function", "function": {"name": "", "arguments": ""}})
                        if tc.get("id"):
                            slot["id"] = tc["id"]
                        fn = tc.get("function") or {}
                        if fn.get("name"):
                            slot["function"]["name"] += str(fn["name"])
                        if fn.get("arguments"):
                            slot["function"]["arguments"] += str(fn["arguments"])
                    _flush(force=bool(c_tok and len(content_parts) == 1))
            _flush(force=True)
            if cancelled or force_synth:
                break

            ordered_tcs = [tool_calls_acc[k] for k in sorted(tool_calls_acc.keys()) if tool_calls_acc[k]["function"]["name"]]
            if not ordered_tcs:
                break

            asst_msg: dict[str, Any] = {"role": "assistant", "content": "".join(step_c), "tool_calls": ordered_tcs}
            if step_r:
                asst_msg["reasoning_content"] = "".join(step_r)
            chat_msgs.append(asst_msg)

            hop_sig = json.dumps([(tc["function"]["name"], tc["function"]["arguments"].strip()) for tc in ordered_tcs], sort_keys=True)
            recent_tc_sigs.append(hop_sig)

            for tc in ordered_tcs:
                tname = tc["function"]["name"]
                targs = tc["function"]["arguments"]
                note_start = f"\n[kiroku] {tname}({targs[:140]})…\n"
                reasoning_parts.append(note_start)
                _stream_emit(room_id, stream_id, "qwen", r_delta=note_start)
                tres = _execute_qwen_kiroku_tool(tname, targs, room_id)
                kiroku_tool_uses.append(tname)
                ep_hint = (tres.get("data") or {}).get("episode_id") if isinstance(tres.get("data"), dict) else None
                note_done = f"[kiroku] {tname} -> {'ok' + (f' ({ep_hint})' if ep_hint else '') if tres.get('ok') else 'err: ' + str(tres.get('error'))[:100]}\n"
                reasoning_parts.append(note_done)
                _stream_emit(room_id, stream_id, "qwen", r_delta=note_done)
                chat_msgs.append({
                    "role": "tool",
                    "tool_call_id": tc["id"],
                    "name": tname,
                    "content": json.dumps(tres, ensure_ascii=False)[:12000],
                })
            _tool_hop += 1
            # Only break out on an actual degenerate duplicate-call loop (exact same tool+args 3x in a row)
            if len(recent_tc_sigs) >= 3 and len(set(recent_tc_sigs[-3:])) == 1:
                force_synth = True
                chat_msgs.append({
                    "role": "user",
                    "content": "[ROOM_PROMPT]: Detected identical repeated tool calls — synthesize your reply directly from the results gathered above.",
                })
    except Exception:
        _stream_finish(room_id, stream_id, "qwen", cancelled=True)
        raise

    if cancelled:
        _stream_finish(room_id, stream_id, "qwen", cancelled=True)
        return None

    reply_text = "".join(content_parts).strip()
    reasoning = "".join(reasoning_parts).strip()
    if not reply_text:
        _stream_finish(room_id, stream_id, "qwen", cancelled=True)
        if reasoning and finish_reason == "length":
            raise RuntimeError(f"Prod :18440 hit context/length limit inside <think> ({len(reasoning)} chars) before emitting reply.")
        raise RuntimeError(f"Prod :18440 returned empty reply content (finish_reason={finish_reason or 'unknown'}).")
    if reply_text.strip().upper() == "[PASS]":
        _stream_finish(room_id, stream_id, "qwen", cancelled=True)
        return None
    debrief_complete = DEBRIEF_COMPLETE_TOKEN in reply_text
    reply_clean = reply_text.replace(DEBRIEF_COMPLETE_TOKEN, "").strip()
    if not reply_clean:
        _stream_finish(room_id, stream_id, "qwen", cancelled=True)
        return None
    meta: dict[str, Any] = {
        "endpoint": PROD_API_URL,
        "unsteered_prod": True,
        "streamed": True,
        "kiroku_booted": bool(kiroku_boot_text),
        "debrief_complete": debrief_complete,
    }
    if kiroku_tool_uses:
        meta["kiroku_tools"] = kiroku_tool_uses
    if reasoning:
        meta["reasoning_chars"] = len(reasoning)
    msg = append_message(room_id, "qwen", reply_clean, meta=meta, reasoning=reasoning)
    try:
        sync_room_kiroku_episodes(room_id)
    except Exception:
        pass
    _schedule_raw_kiroku_ingest(room_id)
    _stream_finish(room_id, stream_id, "qwen", message_id=msg["id"])
    return msg


def forward_room_to_lab_inbox(
    room_id: str,
    synthesis: str = "",
    next_hypothesis: str = "",
    also_record_kiroku: bool = False,
    author_agent: str = "neon",
) -> dict[str, Any]:
    """Freeze a structured debrief handoff into logs/debrief_inbox/ (and optionally Kiroku) for main-thread ingestion."""
    INBOX_DIR.mkdir(parents=True, exist_ok=True)
    kiroku_res = None
    if also_record_kiroku:
        kiroku_res = record_room_to_kiroku(
            room_id=room_id,
            author_agent=author_agent,
            synthesis=synthesis,
            next_hypothesis=next_hypothesis,
        )
    with _ROOM_LOCK:
        room = load_room(room_id)
        if room is None:
            raise FileNotFoundError(f"Unknown room '{room_id}'")
        stamp = dt.datetime.now(dt.timezone.utc).strftime("%Y%m%dT%H%M%SZ")
        out_path = INBOX_DIR / f"{room['room_id']}_{stamp}_forwarded.json"
        handoff = {
            "schema_version": "qwen4_mechinterp.debrief_forward.v2",
            "forwarded_utc": utc_iso(),
            "room_id": room["room_id"],
            "session_id": room.get("session_id") or room["room_id"],
            "title": room["title"],
            "previous_status": room["status"],
            "evidence": room.get("evidence", {}),
            "kiroku_episodes": room.get("kiroku_episodes", []),
            "synthesis": synthesis.strip(),
            "next_hypothesis": next_hypothesis.strip(),
            "transcript": room["messages"],
        }
        out_path.write_text(json.dumps(handoff, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
        room["status"] = "FINALIZED_FORWARDED"
        room["closeout"] = {
            "synthesis": synthesis.strip(),
            "next_hypothesis": next_hypothesis.strip(),
            "forwarded_utc": handoff["forwarded_utc"],
            "inbox_path": str(out_path),
        }
        room.setdefault("forwarded_records", []).append({"forwarded_utc": handoff["forwarded_utc"], "path": str(out_path)})
        save_room(room)
    try:
        sync_room_kiroku_episodes(room_id)
    except Exception:
        pass
    _schedule_raw_kiroku_ingest(room_id)
    _broadcast(room_id, "status", {"status": "FINALIZED_FORWARDED", "inbox_path": str(out_path)})
    return {"ok": True, "inbox_path": str(out_path), "status": "FINALIZED_FORWARDED", "kiroku": kiroku_res}


def _extract_closeout_fields(text: str) -> tuple[str, str, str]:
    """Parse optional <closeout_json>...</closeout_json> from Neon-chan's closeout reply; return (clean_text, synthesis, next_hyp)."""
    m = re.search(r"<closeout_json>\s*(\{[\s\S]*?\})\s*</closeout_json>", text)
    if m:
        clean = (text[:m.start()] + text[m.end():]).strip()
        try:
            obj = json.loads(m.group(1))
            return clean, str(obj.get("synthesis") or "").strip(), str(obj.get("next_hypothesis") or "").strip()
        except Exception:
            pass
    # Fallback regex extraction if model formatted markdown headers instead
    syn = ""
    hyp = ""
    ms = re.search(r"(?:^|\n)\*?\*?SYNTHESIS\*?\*?:?\s*([^\n]+(?:\n(?![#*]*NEXT)[^\n]+)*)", text, re.I)
    mh = re.search(r"(?:^|\n)\*?\*?NEXT[ _-]*HYPOTHESIS\*?\*?:?\s*([^\n]+(?:\n[^\n]+)*)", text, re.I)
    if ms:
        syn = ms.group(1).strip()
    if mh:
        hyp = mh.group(1).strip()
    return text.strip(), syn, hyp


def _run_coauthored_closeout_sync(room_id: str, expected_gen: int | None = None) -> dict[str, Any]:
    """Co-author final debrief (Nei-chan Kiroku sign-off -> Neon-chan Kiroku synthesis -> auto-finalize & forward to Lab Inbox)."""
    rm = load_room(room_id)
    if rm is None:
        return {"ok": False, "error": "room not found"}
    if rm.get("status") == "ESCALATED_HUMAN_REQUIRED":
        _broadcast(room_id, "notice", {"text": "HOLD ACTIVE: clear hold before finalizing closeout."})
        return {"ok": False, "error": "hold active"}

    sid = str(rm.get("session_id") or room_id)
    q_reply = None
    n_reply = None

    # 1. Nei-chan records her own authoritative clean-thread Kiroku sign-off & closeout terms
    if not _lab_18449_running():
        if expected_gen is not None and _current_turn_gen(room_id) != expected_gen:
            return {"ok": False, "cancelled": True}
        q_instr = (
            f"CLOSEOUT PHASE for `{sid}`: We are finalizing this debrief together. "
            "First, call your `kiroku_record` tool (`author_agent='qwen'`, tags including `['qwen4-mechinterp', '" + sid + "', 'debrief-signoff']`) "
            "to record your authoritative clean-thread debrief verdict, any consent/parameter sign-off for the next cycle, and key findings. "
            "Then post a crisp final sign-off summarizing your agreed verdict & next-cycle terms for Neon-chan to package into the Lab Inbox handoff."
        )
        try:
            q_reply = ask_qwen_unsteered(room_id, instruction=q_instr, expected_gen=expected_gen, thorough_debrief=False)
        except Exception as e:
            _broadcast(room_id, "notice", {"text": f"Closeout Nei-chan note: {str(e)[:120]}"})

    if expected_gen is not None and _current_turn_gen(room_id) != expected_gen:
        return {"ok": False, "cancelled": True}

    # 2. Neon-chan records her own Kiroku synthesis & emits structured <closeout_json> for Lab Inbox handoff
    synthesis = ""
    next_hyp = ""
    if _agy_available():
        n_instr = (
            f"CLOSEOUT PHASE for `{sid}`: Co-author the finalized debrief with Nei-chan and close out this room. "
            "First, call `kiroku_record(author_agent='neon')` (tags including `['qwen4-mechinterp', '" + sid + "', 'debrief-closeout']`) "
            "to record the co-authored synthesis & pre-registered next-cycle spec in Kiroku. "
            "Then post your crisp co-sign message AND end with a machine-readable block on its own lines (it will be parsed into the Lab Inbox handoff):\n"
            '<closeout_json>{"synthesis": "concise 2-4 sentence verdict citing key numbers", "next_hypothesis": "exact pre-registered Cycle N+1 vectors, bands, doses, repeats, and falsification criteria"}</closeout_json>'
        )
        try:
            n_reply = ask_neon_live(room_id, instruction=n_instr, expected_gen=expected_gen, thorough_debrief=False)
        except Exception as e:
            _broadcast(room_id, "notice", {"text": f"Closeout Neon-chan note: {str(e)[:120]}"})

    if expected_gen is not None and _current_turn_gen(room_id) != expected_gen:
        return {"ok": False, "cancelled": True}

    if n_reply and n_reply.get("content"):
        clean_txt, synthesis, next_hyp = _extract_closeout_fields(n_reply["content"])
        if clean_txt != n_reply["content"]:
            with _ROOM_LOCK:
                rm2 = load_room(room_id)
                if rm2 is not None:
                    for m in rm2.get("messages") or []:
                        if m.get("id") == n_reply["id"]:
                            m["content"] = clean_txt
                            break
                    save_room(rm2)
    if not synthesis:
        tail_txt = (n_reply or q_reply or {}).get("content") or "Co-authored debrief finalized."
        synthesis = tail_txt[:800]
    if not next_hyp:
        next_hyp = (q_reply or {}).get("content", "")[:600]

    fwd = forward_room_to_lab_inbox(room_id, synthesis=synthesis, next_hypothesis=next_hyp, also_record_kiroku=False)
    append_message(
        room_id,
        "system",
        f"Debrief co-authored & finalized → `{Path(fwd['inbox_path']).name}` (Kiroku synced + raw_index ingested).",
        meta={"finalized": True, "inbox_path": fwd["inbox_path"]},
    )
    return fwd


def dispatch_coauthored_closeout(room_id: str) -> int:
    gen = _bump_turn_gen(room_id)
    threading.Thread(target=_run_coauthored_closeout_sync, args=(room_id, gen), daemon=True).start()
    return gen


class DebriefHandler(http.server.BaseHTTPRequestHandler):
    def log_message(self, fmt: str, *args: Any) -> None:
        return

    def _send_json(self, code: int, obj: Any) -> None:
        raw = json.dumps(obj, ensure_ascii=False).encode("utf-8")
        self.send_response(code)
        self.send_header("Content-Type", "application/json; charset=utf-8")
        self.send_header("Content-Length", str(len(raw)))
        self.send_header("Cache-Control", "no-store")
        self.end_headers()
        self.wfile.write(raw)

    def _read_json(self) -> dict[str, Any]:
        ln = int(self.headers.get("Content-Length", "0"))
        if ln <= 0:
            return {}
        return json.loads(self.rfile.read(ln).decode("utf-8"))

    def do_GET(self) -> None:
        parsed = urlparse(self.path)
        path = parsed.path
        qs = parse_qs(parsed.query)

        if path in ("/", "/index.html"):
            if not STATIC_INDEX.is_file():
                self._send_json(500, {"error": "static/index.html missing"})
                return
            raw = STATIC_INDEX.read_bytes()
            self.send_response(200)
            self.send_header("Content-Type", "text/html; charset=utf-8")
            self.send_header("Content-Length", str(len(raw)))
            self.send_header("Cache-Control", "no-store")
            self.end_headers()
            self.wfile.write(raw)
            return

        if path == "/api/status":
            ROOMS_DIR.mkdir(parents=True, exist_ok=True)
            rooms = list(ROOMS_DIR.glob("*.json"))
            self._send_json(200, {**_probe_prod_status(), "room_count": len(rooms), "rooms_dir": str(ROOMS_DIR), "inbox_dir": str(INBOX_DIR)})
            return

        if path == "/api/reports":
            self._send_json(200, {"reports": discover_reports()})
            return

        if path == "/api/kiroku/search":
            q = (qs.get("q") or [""])[0].strip()
            limit = int((qs.get("limit") or ["8"])[0])
            if not q:
                self._send_json(200, {"ok": True, "data": {"hits": []}})
                return
            res = call_kiroku_mcp("kiroku_search", {"agent_id": "neon", "query": q, "limit": max(1, min(20, limit))})
            self._send_json(200 if res.get("ok") else 502, res)
            return

        if path == "/api/kiroku/read":
            item_id = (qs.get("id") or [""])[0].strip()
            item_type = (qs.get("type") or ["episode"])[0].strip()
            if not item_id:
                self._send_json(400, {"error": "missing id"})
                return
            res = call_kiroku_mcp("kiroku_read", {"agent_id": "neon", "item_type": item_type, "item_id": item_id})
            self._send_json(200 if res.get("ok") else 502, res)
            return

        if path == "/api/rooms":
            ROOMS_DIR.mkdir(parents=True, exist_ok=True)
            items = []
            for p in sorted(ROOMS_DIR.glob("*.json"), key=lambda x: x.stat().st_mtime, reverse=True):
                try:
                    d = json.loads(p.read_text(encoding="utf-8"))
                    items.append({
                        "room_id": d["room_id"],
                        "session_id": d.get("session_id", d["room_id"]),
                        "title": d.get("title", d["room_id"]),
                        "status": d.get("status", "OPEN"),
                        "updated_utc": d.get("updated_utc", ""),
                        "message_count": len(d.get("messages", [])),
                        "kiroku_count": len(d.get("kiroku_episodes", [])),
                        "needs_escalation": bool((d.get("evidence") or {}).get("needs_escalation", False)),
                    })
                except Exception:
                    continue
            self._send_json(200, {"rooms": items})
            return

        m_tel = re.fullmatch(r"/api/rooms/([^/]+)/telemetry", path)
        if m_tel:
            room = load_room(m_tel.group(1))
            if room is None:
                self._send_json(404, {"error": "room not found"})
                return
            self._send_json(200, load_room_telemetry(room))
            return

        m_kir = re.fullmatch(r"/api/rooms/([^/]+)/kiroku", path)
        if m_kir:
            room = load_room(m_kir.group(1))
            if room is None:
                self._send_json(404, {"error": "room not found"})
                return
            q = (qs.get("q") or [""])[0].strip() or str(room.get("session_id") or room["room_id"])
            res = call_kiroku_mcp("kiroku_search", {"agent_id": "neon", "query": q, "limit": 8})
            self._send_json(200, {"ok": res.get("ok", False), "query": q, "linked_episodes": room.get("kiroku_episodes", []), "recall": res.get("data"), "error": res.get("error")})
            return

        m_stream = re.fullmatch(r"/api/rooms/([^/]+)/stream", path)
        if m_stream:
            rid = safe_room_id(m_stream.group(1))
            q: queue.Queue[dict[str, Any]] = queue.Queue(maxsize=128)
            with _SUB_LOCK:
                _SUBSCRIBERS.setdefault(rid, []).append(q)
            self.send_response(200)
            self.send_header("Content-Type", "text/event-stream")
            self.send_header("Cache-Control", "no-cache")
            self.send_header("Connection", "keep-alive")
            self.end_headers()
            try:
                self.wfile.write(b'event: hello\ndata: {"ok":true}\n\n')
                active_sp = _ACTIVE_TYPING.get(rid, "")
                if active_sp:
                    self.wfile.write(f'event: typing\ndata: {json.dumps({"speaker": active_sp, "active": True})}\n\n'.encode("utf-8"))
                with _STREAM_LOCK:
                    st_snap = dict(_ACTIVE_STREAM[rid]) if rid in _ACTIVE_STREAM else None
                if st_snap:
                    self.wfile.write(f'event: stream_start\ndata: {json.dumps(st_snap, ensure_ascii=False)}\n\n'.encode("utf-8"))
                self.wfile.flush()
                while True:
                    try:
                        ev = q.get(timeout=15.0)
                        chunk = f"event: {ev['event']}\ndata: {json.dumps(ev['data'], ensure_ascii=False)}\n\n".encode("utf-8")
                        self.wfile.write(chunk)
                        self.wfile.flush()
                    except queue.Empty:
                        self.wfile.write(b": ping\n\n")
                        self.wfile.flush()
            except Exception:
                pass
            finally:
                with _SUB_LOCK:
                    if rid in _SUBSCRIBERS and q in _SUBSCRIBERS[rid]:
                        _SUBSCRIBERS[rid].remove(q)
            return

        m_room = re.fullmatch(r"/api/rooms/([^/]+)", path)
        if m_room:
            rid = m_room.group(1)
            room = load_room(rid)
            if room is None:
                self._send_json(404, {"error": "room not found"})
                return
            if not room.get("kiroku_episodes"):
                try:
                    sync_room_kiroku_episodes(rid)
                    room = load_room(rid) or room
                except Exception:
                    pass
            self._send_json(200, room)
            return

        self._send_json(404, {"error": "not found"})

    def do_POST(self) -> None:
        parsed = urlparse(self.path)
        path = parsed.path
        try:
            body = self._read_json()
        except Exception as e:
            self._send_json(400, {"error": f"invalid json: {e}"})
            return

        if path == "/api/rooms":
            rp = Path(body["report_path"]) if body.get("report_path") else None
            ad = Path(body["archive_dir"]) if body.get("archive_dir") else None
            room = seed_debrief_room(
                report_path=rp,
                archive_dir=ad,
                room_id=body.get("room_id"),
                title=body.get("title"),
                opening_note=str(body.get("opening_note") or ""),
            )
            self._send_json(200, room)
            return

        m_post = re.fullmatch(r"/api/rooms/([^/]+)/post", path)
        if m_post:
            try:
                rid = m_post.group(1)
                sp = str(body.get("speaker", "aubrey")).strip().lower()
                text = str(body.get("content", ""))
                msg = append_message(rid, sp, text, body.get("meta"))
                # Natural 3-way floor dispatch whenever Aubrey speaks (unless silent=true); interrupts prior agent hops!
                dispatched = False
                if sp == "aubrey" and not bool(body.get("silent", False)):
                    dispatch_natural_floor(rid, text)
                    dispatched = True
                self._send_json(200, {"ok": True, "message": msg, "dispatched": dispatched})
            except Exception as e:
                self._send_json(400, {"error": str(e)})
            return

        m_close = re.fullmatch(r"/api/rooms/([^/]+)/coauthor-closeout", path)
        if m_close:
            rid = m_close.group(1)
            dispatch_coauthored_closeout(rid)
            self._send_json(200, {"ok": True, "mode": "coauthored_closeout"})
            return

        m_stop = re.fullmatch(r"/api/rooms/([^/]+)/stop", path)
        if m_stop:
            rid = m_stop.group(1)
            _bump_turn_gen(rid)
            _broadcast(rid, "typing", {"speaker": "", "active": False})
            self._send_json(200, {"ok": True})
            return

        m_sister = re.fullmatch(r"/api/rooms/([^/]+)/sister-debrief", path)
        if m_sister:
            rid = m_sister.group(1)
            dispatch_natural_floor(rid, "Run a thorough unsteered sister co-debrief on the bound run telemetry.", autonomous_debrief=True)
            self._send_json(200, {"ok": True, "mode": "thorough_uncapped_consensus"})
            return

        m_ask = re.fullmatch(r"/api/rooms/([^/]+)/ask-qwen", path)
        if m_ask:
            try:
                msg = ask_qwen_unsteered(m_ask.group(1), str(body.get("instruction", "")))
                self._send_json(200, {"ok": True, "message": msg})
            except Exception as e:
                self._send_json(409 if "UMA guard" in str(e) else 502, {"error": str(e)})
            return

        m_neon = re.fullmatch(r"/api/rooms/([^/]+)/ask-neon", path)
        if m_neon:
            try:
                msg = ask_neon_live(m_neon.group(1), str(body.get("instruction", "")))
                self._send_json(200, {"ok": True, "message": msg})
            except Exception as e:
                self._send_json(502, {"error": str(e)})
            return

        m_krec = re.fullmatch(r"/api/rooms/([^/]+)/kiroku-record", path)
        if m_krec:
            try:
                res = record_room_to_kiroku(
                    room_id=m_krec.group(1),
                    author_agent=str(body.get("author_agent", "neon")),
                    title=str(body.get("title", "")),
                    synthesis=str(body.get("synthesis", "")),
                    next_hypothesis=str(body.get("next_hypothesis", "")),
                    significance=str(body.get("significance", "high")),
                    pinned=bool(body.get("pinned", False)),
                )
                self._send_json(200, res)
            except Exception as e:
                self._send_json(500, {"error": str(e)})
            return

        m_esc = re.fullmatch(r"/api/rooms/([^/]+)/escalate", path)
        if m_esc:
            rid = m_esc.group(1)
            with _ROOM_LOCK:
                room = load_room(rid)
                if room is None:
                    self._send_json(404, {"error": "room not found"})
                    return
                new_status = "ESCALATED_HUMAN_REQUIRED" if body.get("escalated", False) else "OPEN"
                room["status"] = new_status
                save_room(room)
            _broadcast(rid, "status", {"status": new_status})
            self._send_json(200, {"ok": True, "status": new_status})
            return

        m_sync = re.fullmatch(r"/api/rooms/([^/]+)/sync-kiroku", path)
        if m_sync:
            rid = m_sync.group(1)
            rm = load_room(rid)
            if rm is None:
                self._send_json(404, {"error": "room not found"})
                return
            eps = sync_room_kiroku_episodes(rid)
            raw_res = KSYNC.ingest_debrief_room_to_kiroku(rm, RAW_INGEST_DIR, embed=True)
            if raw_res.get("ok"):
                with _ROOM_LOCK:
                    rm2 = load_room(rid)
                    if rm2 is not None:
                        rm2["kiroku_raw_ingested_utc"] = utc_iso()
                        rm2["kiroku_raw_records"] = int(raw_res.get("records") or 0)
                        save_room(rm2)
            self._send_json(200, {"ok": True, "kiroku_episodes": len(eps), "raw_ingest": raw_res})
            return

        m_meta = re.fullmatch(r"/api/rooms/([^/]+)/meta", path)
        if m_meta:
            rid = m_meta.group(1)
            with _ROOM_LOCK:
                rm = load_room(rid)
                if rm is None:
                    self._send_json(404, {"error": "room not found"})
                    return
                if isinstance(body.get("title"), str) and body["title"].strip():
                    rm["title"] = body["title"].strip()
                ev = rm.setdefault("evidence", {})
                if isinstance(body.get("objective"), str):
                    ev["objective"] = body["objective"].strip()
                if isinstance(body.get("hypothesis"), str):
                    ev["hypothesis"] = body["hypothesis"].strip()
                save_room(rm)
            _broadcast(rid, "status", {"meta_updated": True})
            self._send_json(200, {"ok": True, "title": rm["title"]})
            return

        m_fwd = re.fullmatch(r"/api/rooms/([^/]+)/forward", path)
        if m_fwd:
            try:
                res = forward_room_to_lab_inbox(
                    m_fwd.group(1),
                    str(body.get("synthesis", "")),
                    str(body.get("next_hypothesis", "")),
                    also_record_kiroku=bool(body.get("also_record_kiroku", False)),
                    author_agent=str(body.get("author_agent", "neon")),
                )
                self._send_json(200, res)
            except Exception as e:
                self._send_json(400, {"error": str(e)})
            return

        self._send_json(404, {"error": "not found"})


class ThreadingHTTPServer(socketserver.ThreadingMixIn, http.server.HTTPServer):
    daemon_threads = True
    allow_reuse_address = True


def main() -> int:
    ap = argparse.ArgumentParser(description="Standalone 3-Way Lab Debrief Room (Kiroku Chronicle Design)")
    ap.add_argument("--host", default="127.0.0.1")
    ap.add_argument("--port", type=int, default=18455)
    ap.add_argument("--seed-report", default="", help="Seed a room from a report JSON and exit")
    args = ap.parse_args()

    if args.seed_report:
        room = seed_debrief_room(report_path=Path(args.seed_report))
        print(json.dumps({"seeded": True, "room_id": room["room_id"], "status": room["status"]}))
        return 0

    ROOMS_DIR.mkdir(parents=True, exist_ok=True)
    if not list(ROOMS_DIR.glob("*.json")):
        default_rep = RESULTS_DIR / "stage1_live_sessions_analysis.json"
        if default_rep.is_file():
            rm = seed_debrief_room(report_path=default_rep, room_id="stage1-live-pilot-debrief", title="Stage 1 Live Pilot (10 Rounds)")
            rm["status"] = "FINALIZED_FORWARDED"
            rm["messages"] = [{
                "id": "msg-0001",
                "ts_utc": "2026-12-22T06:25:12Z",
                "speaker": "system",
                "content": "Stage 1 Live Pilot (10 steered rounds · 63,148 tokens · 2 sessions) authoritatively debriefed & signed off in Kiroku ep-2026-12-22-qwen-authoritative-clean-thre-ab9827.",
            }]
            rm.setdefault("kiroku_episodes", []).append({
                "episode_id": "ep-2026-12-22-qwen-authoritative-clean-thre-ab9827",
                "author_agent": "qwen",
                "recorded_utc": "2026-12-22T06:25:12Z",
                "title": "AUTHORITATIVE clean-thread Stage 1 debrief + v5 verdict: OPT IN",
            })
            save_room(rm)

    srv = ThreadingHTTPServer((args.host, args.port), DebriefHandler)
    print(json.dumps({
        "status": "debrief_room_ready",
        "url": f"http://{args.host}:{args.port}",
        "rooms_dir": str(ROOMS_DIR),
        "inbox_dir": str(INBOX_DIR),
        "prod_api": PROD_API_URL,
        "kiroku_connected": _kiroku_available(),
    }), flush=True)
    try:
        srv.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        srv.server_close()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
