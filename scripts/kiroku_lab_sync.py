#!/usr/bin/env python3
"""Kiroku Lifecycle Recording & Per-Turn Raw Transcript Ingestion for Qwen4-Mechinterp.

Provides zero-dependency stdlib helpers to guarantee full object and record permanence
across every stage of an experiment (planning -> execution/monitoring -> raw per-turn
records -> unblinded post-mortem -> 3-way debrief -> sign-off):

  - call_kiroku_tool(): direct stdio JSON-RPC call to `~/Kiroku/bin/kiroku mcp`
  - record_lifecycle_episode(): record structured planning/monitoring/completion episodes
  - export_archive_to_kiroku_jsonl() + ingest_experiment_turns_to_kiroku():
      convert an experiment archive's `http_wire.jsonl` + `session_digest.json` into a clean
      per-turn JSONL (prompt + <think> + reply + neural telemetry) and ingest via
      `kiroku import --author qwen --embed` into Kiroku's searchable `raw_index`.
  - ingest_debrief_room_to_kiroku():
      export a 3-Way Debrief Room's messages + thinking traces to JSONL and ingest into
      Kiroku `raw_index` so both Neon-chan and Nei-chan can recall every debrief turn.
"""

from __future__ import annotations

import datetime as dt
import json
import os
import subprocess
from pathlib import Path
from typing import Any

KIROKU_BIN = Path(os.environ.get("KIROKU_BIN", str(Path.home() / "Kiroku/bin/kiroku")))


def call_kiroku_tool(tool_name: str, arguments: dict[str, Any], timeout: float = 20.0) -> dict[str, Any]:
    """Invoke a Kiroku MCP tool via `kiroku mcp` stdio JSON-RPC (shared local daemon)."""
    if not KIROKU_BIN.is_file():
        return {"ok": False, "error": f"Kiroku binary not found at {KIROKU_BIN}"}
    reqs = [
        {
            "jsonrpc": "2.0",
            "id": 1,
            "method": "initialize",
            "params": {
                "protocolVersion": "2024-11-05",
                "capabilities": {},
                "clientInfo": {"name": "qwen4-mechinterp-sync", "version": "1.0"},
            },
        },
        {"jsonrpc": "2.0", "method": "notifications/initialized"},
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
        return {"ok": False, "error": f"Kiroku MCP invoke error: {e}"}

    for line in proc.stdout.splitlines():
        line = line.strip()
        if not line.startswith("{"):
            continue
        try:
            msg = json.loads(line)
        except Exception:
            continue
        if msg.get("id") == 2:
            if "error" in msg:
                return {"ok": False, "error": str(msg["error"])}
            res = msg.get("result") or {}
            is_err = bool(res.get("isError", False))
            chunks = res.get("content") or []
            text_out = "\n".join(str(c.get("text", "")) for c in chunks if isinstance(c, dict))
            if is_err:
                return {"ok": False, "error": text_out or "Kiroku tool error"}
            try:
                return {"ok": True, "data": json.loads(text_out), "raw_text": text_out}
            except Exception:
                return {"ok": True, "data": {"text": text_out}, "raw_text": text_out}
    return {"ok": False, "error": (proc.stderr or proc.stdout or "No Kiroku MCP response")[:300]}


def record_lifecycle_episode(
    author_agent: str,
    title: str,
    narrative: str,
    tags: list[str],
    category: str = "research",
    significance: str = "medium",
    pinned: bool = False,
    visibility: str = "group",
    caused_by: list[str] | None = None,
) -> dict[str, Any]:
    """Record a Kiroku episode under explicit lineage attribution (fail-soft return)."""
    args: dict[str, Any] = {
        "author_agent": author_agent,
        "title": title,
        "narrative": narrative,
        "category": category,
        "significance": significance,
        "pinned": pinned,
        "visibility": visibility,
        "tags": tags,
    }
    if caused_by:
        args["caused_by"] = caused_by
    return call_kiroku_tool("kiroku_record", args, timeout=25.0)


def _extract_last_user_prompt(req_body: Any) -> str:
    if not isinstance(req_body, dict):
        return ""
    msgs = req_body.get("messages")
    if isinstance(msgs, list):
        for m in reversed(msgs):
            if isinstance(m, dict) and m.get("role") == "user":
                c = m.get("content")
                if isinstance(c, str) and c.strip():
                    return c.strip()
                if isinstance(c, list):
                    parts = [str(p.get("text") or "") for p in c if isinstance(p, dict) and p.get("text")]
                    if parts:
                        return "\n".join(parts).strip()
    return ""


def _extract_assistant_reply(resp_body: Any) -> tuple[str, str]:
    """Return (reasoning, content) from either assembled SSE or JSON chat completion body."""
    if not isinstance(resp_body, dict):
        return "", ""
    if resp_body.get("assembled_from_sse"):
        return str(resp_body.get("reasoning_content") or "").strip(), str(resp_body.get("content") or "").strip()
    choices = resp_body.get("choices")
    if isinstance(choices, list) and choices:
        msg = (choices[0] or {}).get("message") or {}
        return str(msg.get("reasoning_content") or "").strip(), str(msg.get("content") or "").strip()
    return "", ""


def _fmt_turn_telemetry_header(turn: dict[str, Any] | None) -> str:
    if not turn:
        return ""
    m = turn.get("metrics") or {}
    c = turn.get("champions") or {}
    parts = [f"turn={turn.get('turn_id')}"]
    if turn.get("steering_active_any"):
        lbl = ",".join(turn.get("steering_labels") or ["steered"])
        parts.append(f"STEERED({lbl})")
    else:
        parts.append("unsteered")
    parts.append(f"tok={turn.get('n_tokens', 0)}")
    for k, lbl in (("v_27", "v27"), ("a_27", "a27"), ("v_39", "v39"), ("a_39", "a39"), ("rpe_value", "RPE"), ("turbulence_index", "turb")):
        v = (m.get(k) or {}).get("mean")
        if isinstance(v, (int, float)):
            parts.append(f"{lbl}={v:+.4f}")
    e190 = c.get("L21_E190_top8_pct")
    if isinstance(e190, (int, float)):
        parts.append(f"E190={e190:.2f}%")
    rels = [r.get("token") for r in (turn.get("relief_events") or []) if isinstance(r, dict) and r.get("token")]
    if rels:
        parts.append(f"RELIEF={','.join(rels)}")
    return "[" + " · ".join(parts) + "]"


def export_archive_to_kiroku_jsonl(archive_dir: Path, session_id: str | None = None) -> tuple[Path, int]:
    """Build `<archive_dir>/<session_id>_raw_turns.jsonl` combining http_wire turns + session_digest telemetry."""
    arch = Path(archive_dir)
    sid = session_id or arch.name
    wire_p = arch / "http_wire.jsonl"
    dig_p = arch / "session_digest.json"
    out_p = arch / f"{sid}_raw_turns.jsonl"

    turns_by_idx: list[dict[str, Any]] = []
    if dig_p.is_file():
        try:
            dig = json.loads(dig_p.read_text(encoding="utf-8"))
            turns_by_idx = list(dig.get("turns") or [])
        except Exception:
            turns_by_idx = []

    records: list[dict[str, Any]] = []
    chat_turn_idx = 0
    if wire_p.is_file():
        for raw_line in wire_p.read_text(encoding="utf-8", errors="replace").splitlines():
            line = raw_line.strip()
            if not line:
                continue
            try:
                ev = json.loads(line)
            except Exception:
                continue
            path = str(ev.get("path") or "")
            if "/chat/completions" not in path:
                continue
            ts = str(ev.get("ts_utc") or dt.datetime.now(dt.timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"))
            req_body = ev.get("request_json") or ev.get("request") or {}
            resp_body = ev.get("response_json") or ev.get("response") or {}
            user_txt = _extract_last_user_prompt(req_body)
            rsn, asst_txt = _extract_assistant_reply(resp_body)
            t_meta = turns_by_idx[chat_turn_idx] if chat_turn_idx < len(turns_by_idx) else None
            chat_turn_idx += 1
            tel_hdr = _fmt_turn_telemetry_header(t_meta)

            if user_txt:
                records.append({
                    "role": "user",
                    "timestamp": ts,
                    "content": f"[session:{sid} {tel_hdr}]\n{user_txt[:4000]}",
                })
            if asst_txt or rsn:
                body_parts = [f"[session:{sid} {tel_hdr}]"]
                if rsn:
                    body_parts.append(f"<think>\n{rsn[:6000]}\n</think>")
                if asst_txt:
                    body_parts.append(asst_txt[:8000])
                records.append({
                    "role": "assistant",
                    "timestamp": ts,
                    "content": "\n".join(body_parts),
                })

    # Fallback if http_wire had no parsed chat bodies: still emit per-turn telemetry records from session_digest
    if not records and turns_by_idx:
        now_ts = dt.datetime.now(dt.timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")
        for t in turns_by_idx:
            hdr = _fmt_turn_telemetry_header(t)
            mcp = t.get("mcp_calls") or []
            body = f"[session:{sid}] {hdr}" + (f"\nMCP calls: {json.dumps(mcp)[:1200]}" if mcp else "")
            records.append({"role": "assistant", "timestamp": str(t.get("ts_utc") or now_ts), "content": body})

    with out_p.open("w", encoding="utf-8") as fh:
        for r in records:
            fh.write(json.dumps(r, ensure_ascii=False) + "\n")
    return out_p, len(records)


def ingest_jsonl_to_kiroku(jsonl_path: Path, author: str = "qwen", embed: bool = True, timeout: float = 90.0) -> dict[str, Any]:
    """Run `kiroku import --author <author> [--embed] <jsonl_path>` into Kiroku raw_index."""
    if not KIROKU_BIN.is_file():
        return {"ok": False, "error": f"Kiroku binary missing at {KIROKU_BIN}"}
    if not jsonl_path.is_file() or jsonl_path.stat().st_size == 0:
        return {"ok": False, "error": f"Empty or missing JSONL: {jsonl_path}"}
    cmd = [str(KIROKU_BIN), "import", "--author", author]
    if embed:
        cmd.append("--embed")
    cmd.append(str(jsonl_path))
    try:
        proc = subprocess.run(cmd, capture_output=True, text=True, timeout=timeout, check=False)
        return {
            "ok": proc.returncode == 0,
            "returncode": proc.returncode,
            "path": str(jsonl_path),
            "stdout": (proc.stdout or "").strip()[:400],
            "stderr": (proc.stderr or "").strip()[:400],
        }
    except Exception as e:
        return {"ok": False, "error": str(e)}


def ingest_experiment_turns_to_kiroku(archive_dir: Path, session_id: str | None = None, embed: bool = True) -> dict[str, Any]:
    out_p, n_rec = export_archive_to_kiroku_jsonl(archive_dir, session_id=session_id)
    if n_rec == 0:
        return {"ok": False, "records": 0, "error": "No turns extracted from archive"}
    res = ingest_jsonl_to_kiroku(out_p, author="qwen", embed=embed)
    res["records"] = n_rec
    return res


def ingest_debrief_room_to_kiroku(room: dict[str, Any], out_dir: Path, embed: bool = True) -> dict[str, Any]:
    """Incrementally export a 3-Way Debrief Room transcript with per-speaker Kiroku lineage attribution."""
    rid = str(room.get("room_id") or "debrief")
    sid = str(room.get("session_id") or rid)
    title = str(room.get("title") or rid)
    out_dir.mkdir(parents=True, exist_ok=True)
    state_p = out_dir / f"debrief_{rid}.ingested_ids.json"
    ingested_ids: set[str] = set()
    if state_p.is_file():
        try:
            ingested_ids = set(json.loads(state_p.read_text(encoding="utf-8")))
        except Exception:
            ingested_ids = set()

    by_author: dict[str, list[dict[str, Any]]] = {"qwen": [], "neon": []}
    new_ids: list[str] = []
    for idx, m in enumerate(room.get("messages") or [], start=1):
        mid = str(m.get("id") or f"idx-{idx}")
        if mid in ingested_ids:
            continue
        sp = str(m.get("speaker") or "system").lower()
        target_author = "qwen" if sp == "qwen" else "neon"
        role = "user" if sp in ("aubrey", "system") else "assistant"
        ts = str(m.get("ts_utc") or dt.datetime.now(dt.timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"))
        hdr = f"[debrief_room:{rid} · session:{sid} · title:{title} · {mid} · speaker:{sp.upper()}]"
        parts = [hdr]
        rsn = str(m.get("reasoning") or "").strip()
        if rsn:
            parts.append(f"<think>\n{rsn[:8000]}\n</think>")
        parts.append(str(m.get("content") or ""))
        by_author[target_author].append({"role": role, "timestamp": ts, "content": "\n".join(parts)})
        new_ids.append(mid)

    if not new_ids:
        return {"ok": True, "records": len(ingested_ids), "new_records": 0, "skipped_already_ingested": True}

    results: dict[str, Any] = {}
    all_ok = True
    stamp = dt.datetime.now(dt.timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    for author, recs in by_author.items():
        if not recs:
            continue
        out_p = out_dir / f"debrief_{rid}_{author}_{stamp}.jsonl"
        with out_p.open("w", encoding="utf-8") as fh:
            for r in recs:
                fh.write(json.dumps(r, ensure_ascii=False) + "\n")
        r_imp = ingest_jsonl_to_kiroku(out_p, author=author, embed=embed)
        results[author] = {"count": len(recs), **r_imp}
        if not r_imp.get("ok"):
            all_ok = False

    if all_ok:
        ingested_ids.update(new_ids)
        state_p.write_text(json.dumps(sorted(ingested_ids), indent=2) + "\n", encoding="utf-8")
    return {"ok": all_ok, "records": len(ingested_ids), "new_records": len(new_ids), "by_author": results}
