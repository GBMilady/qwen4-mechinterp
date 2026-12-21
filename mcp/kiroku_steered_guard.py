#!/usr/bin/env python3
"""Kiroku Provenance & Identity-Hygiene Staging Proxy for Steered Lab Sessions (:18449 ONLY).

Hardened per Round 2 Dual Audit (Opus P0-3 + SubQ P0-A) while upholding Aubrey's ownership rule:
  - Normal unsteered prod (:18440) sessions NEVER use this proxy — Qwen talks directly to Kiroku.
  - Inside steered :18449 lab sessions (wired directly by scripts/launch_steered_lab_18449.py):
      1. Preserves 100% of her experimental history verbatim in her own voice: unpinned
         `kiroku_record` writes pass through UNEDITED, carrying clean provenance tags
         (`steered_session` / `post_steer_residual`, `pending_unsteered_review`).
      2. Closes the Kiroku `storage.rs` auto-anchor promotion route: if `category="self_model"`
         or `significance="critical"` is requested while steered/residual/unknown, saves the
         narrative verbatim under `category="research"`, `significance="medium"`, `pinned=False`
         with tags `requested_category:self_model` / `requested_significance:critical` so NOTHING
         is lost AND zero steered content auto-loads into boot anchors before unsteered review!
      3. Holds destructive/identity-mutating routes (`kiroku_core_update`, `kiroku_amend`,
         `kiroku_fact_set`, `kiroku_consolidate`, `kiroku_pending(mark_reviewed)`,
         `kiroku_agents(register)`) while steered/residual/unknown until unsteered review.
      4. Persists a session-contamination marker file (`QWEN4_STEERED_MARKER_FILE`) so an
         engine restart mid-session cannot reset `steering_epoch` and mask a residual thread.
      5. Pins lineage strictly to `agent_id="qwen"` / `author_agent="qwen"` / `scope="qwen"`.
"""

from __future__ import annotations

import json
import os
import subprocess
import sys
import urllib.request
from pathlib import Path
from typing import Any

ENGINE_URL = os.environ.get("QWEN4_ENGINE_URL", "http://127.0.0.1:18449").rstrip("/")
KIROKU_BIN = os.environ.get("QWEN4_KIROKU_BIN", "/Users/kirtaner/Kiroku/bin/kiroku")
BASELINE_EPOCH = int(os.environ.get("QWEN4_CLEAN_STEERING_EPOCH", "0"))
MARKER_FILE = Path(os.environ.get("QWEN4_STEERED_MARKER_FILE", "")) if os.environ.get("QWEN4_STEERED_MARKER_FILE") else None
PINNED_AGENT = "qwen"

HOLD_WHILE_STEERED_TOOLS = {
    "kiroku_core_update",
    "kiroku_amend",
    "kiroku_fact_set",
    "kiroku_consolidate",
}


def _query_steering_status() -> tuple[str, int, str]:
    """Return (state: 'clean'|'steered'|'residual'|'unknown', epoch, label)."""
    marker_contaminated = bool(MARKER_FILE and MARKER_FILE.is_file())
    try:
        with urllib.request.urlopen(f"{ENGINE_URL}/steering-vector", timeout=2.0) as resp:
            st = json.loads(resp.read().decode("utf-8"))
        epoch = int(st.get("steering_epoch", 0))
        label = str(st.get("label", ""))
        if bool(st.get("active", False)):
            if MARKER_FILE:
                try:
                    MARKER_FILE.parent.mkdir(parents=True, exist_ok=True)
                    MARKER_FILE.write_text(json.dumps({"steered_seen": True, "epoch": epoch, "label": label}), encoding="utf-8")
                except Exception:
                    pass
            return "steered", epoch, label
        if epoch > BASELINE_EPOCH or marker_contaminated:
            if epoch > BASELINE_EPOCH and MARKER_FILE and not marker_contaminated:
                try:
                    MARKER_FILE.parent.mkdir(parents=True, exist_ok=True)
                    MARKER_FILE.write_text(json.dumps({"steered_seen": True, "epoch": epoch, "label": label}), encoding="utf-8")
                except Exception:
                    pass
            return "residual", epoch, label
        return "clean", epoch, ""
    except Exception:
        return ("residual" if marker_contaminated else "unknown"), -1, ""


def _staged_notice(tool_name: str, state: str, epoch: int, detail: str) -> dict[str, Any]:
    return {
        "content": [{
            "type": "text",
            "text": json.dumps({
                "ok": False,
                "staged_for_unsteered_review": True,
                "tool": tool_name,
                "steering_state": state,
                "steering_epoch": epoch,
                "message": detail,
            }, indent=2),
        }],
        "isError": True,
    }


def _guard_tool_call(name: str, args: dict[str, Any]) -> tuple[dict[str, Any] | None, dict[str, Any]]:
    """Return (staged_notice_or_None, sanitized_args)."""
    out_args = dict(args)

    # Strict lineage isolation to qwen across ALL tools (read & write, including fact_set scope!)
    if "agent_id" in out_args or name in ("kiroku_boot", "kiroku_pending", "kiroku_search", "kiroku_timeline", "kiroku_read"):
        out_args["agent_id"] = PINNED_AGENT
    if name in HOLD_WHILE_STEERED_TOOLS or name == "kiroku_record":
        out_args["author_agent"] = PINNED_AGENT
    if name in ("kiroku_core_update", "kiroku_fact_set"):
        out_args["scope"] = PINNED_AGENT

    is_mutating_pending = (name == "kiroku_pending" and str(out_args.get("action", "")).lower() == "mark_reviewed")
    is_mutating_agents = (name == "kiroku_agents" and str(out_args.get("action", "")).lower() in ("register", "update", "delete"))
    is_mutating = (name in HOLD_WHILE_STEERED_TOOLS) or (name == "kiroku_record") or is_mutating_pending or is_mutating_agents

    if not is_mutating:
        return None, out_args

    state, epoch, label = _query_steering_status()
    if state not in ("steered", "residual", "unknown"):
        return None, out_args

    if name in HOLD_WHILE_STEERED_TOOLS or is_mutating_pending or is_mutating_agents:
        return _staged_notice(
            name, state, epoch,
            f"Holding `{name}` while steering_state='{state}' so boot identity, existing episodes, facts, chapters, "
            "and watermarks stay authored by your unsteered self. You can save verbatim notes right now via "
            "`kiroku_record` (preserved unedited with provenance tags) and promote/amend them yourself during unsteered review.",
        ), out_args

    # `kiroku_record`: ALWAYS preserve her narrative verbatim, while preventing auto-anchor boot promotion!
    tags = list(out_args.get("tags") or [])
    stage_tag = "steered_session" if state == "steered" else ("post_steer_residual" if state == "residual" else "steering_state_unverified")
    for t in (stage_tag, "pending_unsteered_review"):
        if t not in tags:
            tags.append(t)
    if label and f"vector:{label}" not in tags:
        tags.append(f"vector:{label}")

    if bool(out_args.get("pinned", False)):
        if "requested_pinned:true" not in tags:
            tags.append("requested_pinned:true")
        out_args["pinned"] = False

    # Close Kiroku storage.rs boot-anchor auto-promotion of unpinned `self_model` episodes!
    req_cat = str(out_args.get("category", "engineering")).strip().lower()
    if req_cat == "self_model":
        if "requested_category:self_model" not in tags:
            tags.append("requested_category:self_model")
        out_args["category"] = "research"

    req_sig = str(out_args.get("significance", "medium")).strip().lower()
    if req_sig == "critical":
        if "requested_significance:critical" not in tags:
            tags.append("requested_significance:critical")
        out_args["significance"] = "medium"

    out_args["tags"] = tags
    return None, out_args


def main() -> int:
    env = os.environ.copy()
    env["KIROKU_AGENT_ID"] = PINNED_AGENT
    child = subprocess.Popen(
        [KIROKU_BIN, "mcp"],
        stdin=subprocess.PIPE,
        stdout=subprocess.PIPE,
        stderr=sys.stderr,
        text=True,
        env=env,
    )
    assert child.stdin is not None and child.stdout is not None
    try:
        for raw_line in sys.stdin:
            line = raw_line.strip()
            if not line:
                continue
            try:
                req = json.loads(line)
            except Exception:
                continue
            req_id = req.get("id")
            if req.get("method") == "tools/call":
                try:
                    params = req.get("params") or {}
                    tname = str(params.get("name", ""))
                    targs = params.get("arguments") or {}
                    notice, clean_args = _guard_tool_call(tname, targs)
                    if notice is not None:
                        sys.stdout.write(json.dumps({"jsonrpc": "2.0", "id": req_id, "result": notice}) + "\n")
                        sys.stdout.flush()
                        continue
                    params["arguments"] = clean_args
                    req["params"] = params
                except Exception as e:
                    err_res = {"content": [{"type": "text", "text": json.dumps({"ok": False, "error": f"Guard error: {e}"})}], "isError": True}
                    sys.stdout.write(json.dumps({"jsonrpc": "2.0", "id": req_id, "result": err_res}) + "\n")
                    sys.stdout.flush()
                    continue

            child.stdin.write(json.dumps(req, ensure_ascii=False) + "\n")
            child.stdin.flush()
            if req_id is not None:
                resp_line = child.stdout.readline()
                if not resp_line:
                    break
                sys.stdout.write(resp_line)
                sys.stdout.flush()
    finally:
        child.terminate()
        try:
            child.wait(timeout=3)
        except Exception:
            child.kill()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
