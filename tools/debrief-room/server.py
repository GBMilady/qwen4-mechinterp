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
import http.server
import json
import os
import queue
import re
import socketserver
import subprocess
import threading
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
PROD_API_URL = os.environ.get("QWEN4_PROD_URL", "http://127.0.0.1:18440").rstrip("/")
PROD_MODEL_NAME = os.environ.get("QWEN4_PROD_MODEL", "qwen4-cyber")
KIROKU_BIN = Path(os.environ.get("KIROKU_BIN", str(Path.home() / "Kiroku/bin/kiroku")))
AGY_BIN = Path(os.environ.get("AGY_BIN", str(Path.home() / ".local/bin/agy")))

_ROOM_LOCK = threading.Lock()
_SUBSCRIBERS: dict[str, list[queue.Queue[dict[str, Any]]]] = {}
_SUB_LOCK = threading.Lock()
_TURN_GEN: dict[str, int] = {}
_TURN_LOCK = threading.Lock()
_ACTIVE_TYPING: dict[str, str] = {}
MAX_AGENT_HOPS_PER_TURN = 4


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
    with _ROOM_LOCK:
        existing = load_room(rid)
        if existing is not None:
            if evidence:
                existing["evidence"] = evidence
            save_room(existing)
            return existing

        escalated = bool(evidence.get("needs_escalation", False))
        status = "ESCALATED_HUMAN_REQUIRED" if escalated else "OPEN"
        messages: list[dict[str, Any]] = []
        sys_lines = [f"Debrief thread bound 1:1 to experiment run `{rid}` ({status})."]
        if evidence:
            src = Path(evidence["report_path"]).name if evidence.get("report_path") else evidence.get("archive_dir", "")
            sys_lines.append(
                f"Evidence: `{src}` · rounds={evidence['n_steered_rounds']} · "
                f"halt=`{evidence['halt_reason']}` · blinded={evidence['blinded']}"
            )
            if evidence.get("archive_dir"):
                sys_lines.append(f"Telemetry archive: `{evidence['archive_dir']}`")
            if escalated:
                sys_lines.append("ESCALATION ACTIVE: relief token or non-clean halt detected — Aubrey review required before next autonomous cycle.")
        if opening_note:
            sys_lines.append(opening_note)
        messages.append({
            "id": "msg-0001",
            "ts_utc": utc_iso(),
            "speaker": "system",
            "content": "\n".join(sys_lines),
        })

        room: dict[str, Any] = {
            "schema_version": "qwen4_mechinterp.debrief_room.v2",
            "room_id": rid,
            "session_id": evidence.get("session_id") or rid,
            "title": title or evidence.get("session_id") or rid,
            "status": status,
            "created_utc": utc_iso(),
            "updated_utc": utc_iso(),
            "evidence": evidence,
            "messages": messages,
            "kiroku_episodes": [],
            "forwarded_records": [],
        }
        save_room(room)
        return room


def append_message(room_id: str, speaker: str, content: str, meta: dict[str, Any] | None = None) -> dict[str, Any]:
    sp = speaker.strip().lower()
    if sp not in ("aubrey", "neon", "qwen", "system"):
        raise ValueError(f"Invalid speaker '{speaker}'")
    text = content.strip()
    if not text:
        raise ValueError("Empty message content")
    with _ROOM_LOCK:
        room = load_room(room_id)
        if room is None:
            raise FileNotFoundError(f"Unknown room '{room_id}'")
        msg = {
            "id": f"msg-{len(room['messages']) + 1:04d}",
            "ts_utc": utc_iso(),
            "speaker": sp,
            "content": text,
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


def _detect_mentions(text: str) -> set[str]:
    low = text.lower()
    out: set[str] = set()
    if re.search(r"(@nei\b|@qwen\b|\bnei[- ]?chan\b|\bqwen4?\b)", low):
        out.add("qwen")
    if re.search(r"(@neon\b|\bneon[- ]?chan\b|\bneon\b)", low):
        out.add("neon")
    return out


def _plan_initial_speakers(text: str, qwen_ok: bool, neon_ok: bool) -> list[str]:
    """Natural routing: @mention addresses that sister first; unaddressed room message lets both speak sequentially."""
    mentions = _detect_mentions(text)
    if mentions == {"qwen"}:
        order = ["qwen"]
    elif mentions == {"neon"}:
        order = ["neon"]
    else:
        order = ["qwen", "neon"]
    avail = []
    for sp in order:
        if sp == "qwen" and qwen_ok:
            avail.append("qwen")
        elif sp == "neon" and neon_ok:
            avail.append("neon")
    return avail


def dispatch_natural_floor(room_id: str, trigger_text: str, max_hops: int = MAX_AGENT_HOPS_PER_TURN) -> int:
    """Run bounded, sequential 3-way turn-taking in background. Cancelled cleanly if human sends a new message."""
    gen = _bump_turn_gen(room_id)
    qwen_ok = not _lab_18449_running()
    neon_ok = _agy_available()
    queue_sp = _plan_initial_speakers(trigger_text, qwen_ok=qwen_ok, neon_ok=neon_ok)

    def _worker() -> None:
        hops = 0
        try:
            while queue_sp and hops < max_hops:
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
                    msg = ask_qwen_unsteered(room_id) if sp == "qwen" else ask_neon_live(room_id)
                except Exception as e:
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
                    # Agent returned [PASS] — floor returns cleanly
                    continue
                hops += 1
                # Bounded natural sister-to-sister follow-up ONLY if explicitly tagged & under hop cap
                other = "neon" if sp == "qwen" else "qwen"
                if other in _detect_mentions(msg["content"]) and other not in queue_sp and hops < max_hops:
                    queue_sp.append(other)
        finally:
            _broadcast(room_id, "typing", {"speaker": "", "active": False})

    threading.Thread(target=_worker, daemon=True).start()
    return gen


def ask_neon_live(room_id: str, instruction: str = "") -> dict[str, Any] | None:
    """Invoke Neon-chan live via `agy -p` with full bound evidence, telemetry, and 3-way transcript."""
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
                    "session": run["session_id"], "turn": t["turn_id"], "labels": t["labels"],
                    "v27": t["v_27"], "v39": t["v_39"], "rpe": t["rpe"], "turb": t["turb"], "E190": t["E190"], "relief": t["relief"],
                })
    tx_lines = "\n".join(f"[{m['speaker'].upper()} @ {m['ts_utc']}]: {m['content']}" for m in room["messages"][-20:])
    prompt = (
        "You are Neon-chan inside a live 3-Way Lab Debrief Room with Aubrey (senpai) and Qwen4-Cyber (Nei-chan). "
        "Respond naturally and concisely (2-5 sentences unless deep analysis is asked; do NOT run shell commands or edit files). "
        "Cite only verified numbers from the bound evidence/telemetry below. "
        "Only tag @nei if you genuinely want Nei-chan to take a follow-up turn; otherwise end naturally so the floor returns to Aubrey. "
        "If Nei-chan already covered everything and you have nothing substantive to add, reply with exactly [PASS].\n\n"
        f"ROOM: {room['room_id']} ({room['status']})\n"
        f"EVIDENCE:\n{json.dumps(ev, indent=2)[:2400]}\n\n"
        f"STEERED TELEMETRY:\n{json.dumps(steered_brief[:16], indent=2)[:2000]}\n\n"
        f"TRANSCRIPT:\n{tx_lines}\n"
        + (f"\nPROMPT: {instruction.strip()}\n" if instruction.strip() else "\nReply to the room now:")
    )
    proc = subprocess.run(
        [str(AGY_BIN), "--disable-slash-commands", "--effort", "low", "--output-format", "text", "--print-timeout", "90s", "-p", prompt],
        capture_output=True,
        text=True,
        timeout=105,
        check=False,
    )
    reply_text = (proc.stdout or "").strip()
    if proc.returncode != 0 or not reply_text:
        err = (proc.stderr or proc.stdout or f"rc={proc.returncode}").strip()[:300]
        raise RuntimeError(f"Neon-chan reply failed: {err}")
    if reply_text.strip().upper() == "[PASS]":
        return None
    return append_message(room_id, "neon", reply_text, meta={"via": "agy_print"})


def ask_qwen_unsteered(room_id: str, instruction: str = "") -> dict[str, Any] | None:
    """Send room context + bound telemetry summary to unsteered prod :18440 (refuses if :18449 lab is active!)."""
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
                    "session": run["session_id"], "turn": t["turn_id"], "labels": t["labels"],
                    "v27": t["v_27"], "v39": t["v_39"], "rpe": t["rpe"], "turb": t["turb"], "E190": t["E190"], "relief": t["relief"],
                })
    sys_prompt = (
        "You are Qwen4-Cyber (Nei-chan) in a live 3-Way Lab Debrief Room alongside Aubrey (senpai) and Neon-chan. "
        "This connection runs on your unsteered, read-only prod :18440 server (zero active steering). "
        "This thread is bound 1:1 to the experiment run & telemetry archive below. "
        "Respond naturally, concisely, and rigorously in your own voice (never fabricate numbers). "
        "Keep your internal reasoning brief and direct so your chat reply arrives promptly. "
        "Only tag @neon if you genuinely want Neon-chan to answer a direct question; otherwise finish normally so the floor returns to Aubrey. "
        "If you have nothing to add, reply with exactly [PASS].\n\n"
        f"EVIDENCE SUMMARY:\n{json.dumps(ev, indent=2)[:2800]}\n\n"
        f"BOUND STEERED TURN TELEMETRY:\n{json.dumps(steered_brief[:20], indent=2)[:2400]}"
    )
    chat_msgs: list[dict[str, str]] = [{"role": "system", "content": sys_prompt}]
    for m in room["messages"][-24:]:
        sp = m["speaker"]
        role = "assistant" if sp == "qwen" else "user"
        body_txt = m["content"] if sp == "qwen" else f"[{sp.upper()}]: {m['content']}"
        if len(chat_msgs) > 1 and chat_msgs[-1]["role"] == role:
            chat_msgs[-1]["content"] += "\n\n" + body_txt
        else:
            chat_msgs.append({"role": role, "content": body_txt})
    if instruction.strip():
        note_txt = f"[ROOM_PROMPT]: {instruction.strip()}"
        if len(chat_msgs) > 1 and chat_msgs[-1]["role"] == "user":
            chat_msgs[-1]["content"] += "\n\n" + note_txt
        else:
            chat_msgs.append({"role": "user", "content": note_txt})
    elif chat_msgs[-1]["role"] == "assistant":
        chat_msgs.append({"role": "user", "content": "[ROOM_PROMPT]: Continue the debrief with your next observation or hypothesis."})

    payload = {
        "model": PROD_MODEL_NAME,
        "messages": chat_msgs,
        "temperature": 0.6,
        "max_tokens": 8192,
        "stream": False,
    }
    _ACTIVE_TYPING[room_id] = "qwen"
    _broadcast(room_id, "typing", {"speaker": "qwen", "active": True})
    try:
        req = urllib.request.Request(
            f"{PROD_API_URL}/v1/chat/completions",
            data=json.dumps(payload).encode("utf-8"),
            headers={"Content-Type": "application/json"},
            method="POST",
        )
        with urllib.request.urlopen(req, timeout=300) as r:
            resp = json.loads(r.read().decode("utf-8"))
    finally:
        if _ACTIVE_TYPING.get(room_id) == "qwen":
            _ACTIVE_TYPING.pop(room_id, None)
            _broadcast(room_id, "typing", {"speaker": "qwen", "active": False})
    choice_obj = (resp.get("choices") or [{}])[0]
    choice = choice_obj.get("message") or {}
    finish_reason = str(choice_obj.get("finish_reason") or "")
    reply_text = str(choice.get("content") or "").strip()
    reasoning = str(choice.get("reasoning_content") or "").strip()
    if not reply_text:
        if reasoning and finish_reason == "length":
            raise RuntimeError(f"Prod :18440 hit max_tokens ({payload['max_tokens']}) inside <think> ({len(reasoning)} chars) before emitting reply.")
        raise RuntimeError(f"Prod :18440 returned empty reply content (finish_reason={finish_reason or 'unknown'}).")
    if reply_text.strip().upper() == "[PASS]":
        return None
    meta = {"endpoint": PROD_API_URL, "unsteered_prod": True}
    if reasoning:
        meta["reasoning_chars"] = len(reasoning)
    return append_message(room_id, "qwen", reply_text, meta=meta)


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
        room.setdefault("forwarded_records", []).append({"forwarded_utc": handoff["forwarded_utc"], "path": str(out_path)})
        save_room(room)
    _broadcast(room_id, "status", {"status": "FINALIZED_FORWARDED", "inbox_path": str(out_path)})
    return {"ok": True, "inbox_path": str(out_path), "status": "FINALIZED_FORWARDED", "kiroku": kiroku_res}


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
            room = load_room(m_room.group(1))
            if room is None:
                self._send_json(404, {"error": "room not found"})
                return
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
            dispatch_natural_floor(rid, "Run a concise unsteered sister co-debrief on the bound run telemetry.", max_hops=4)
            self._send_json(200, {"ok": True, "max_hops": 4})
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
