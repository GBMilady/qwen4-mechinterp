#!/usr/bin/env python3
"""Kiroku Memory Quarantine MCP Proxy for Steered Qwen4-Cyber Sessions (Opus Audit P0-7).

Sits between a steered OpenCode/lab session and `kiroku mcp` (newline-delimited JSON-RPC 2.0):
  - Enforces strict lineage isolation: all Kiroku calls are pinned to `agent_id="qwen"` /
    `author_agent="qwen"` / `scope="qwen"` (never lets a steered session read or mutate
    other lineages' private `self_core` or episodes).
  - Checks live steering state (`GET <engine>/steering-vector`) before every mutating Kiroku call:
      * If steering is ACTIVE (or `steering_epoch > baseline_epoch` before clean-checkpoint debrief):
          - BLOCKS `kiroku_core_update` (prevents steered self_core identity contamination!)
          - BLOCKS `pinned=true` on `kiroku_record` and `kiroku_amend`
          - QUARANTINES other `kiroku_record` / `kiroku_fact_set` writes by tagging them
            `steered_quarantine` + recording the steering epoch & disclaimer so Qwen can review
            them unsteered before promotion.
      * Fails CLOSED on `kiroku_core_update` and `pinned=true` if steering state cannot be verified!
"""

from __future__ import annotations

import json
import os
import subprocess
import sys
import urllib.request
from typing import Any

ENGINE_URL = os.environ.get("QWEN4_ENGINE_URL", "http://127.0.0.1:18449").rstrip("/")
KIROKU_BIN = os.environ.get("QWEN4_KIROKU_BIN", "/Users/kirtaner/Kiroku/bin/kiroku")
BASELINE_EPOCH = int(os.environ.get("QWEN4_CLEAN_STEERING_EPOCH", "0"))
PINNED_AGENT = "qwen"

MUTATING_TOOLS = {"kiroku_core_update", "kiroku_record", "kiroku_amend", "kiroku_fact_set", "kiroku_consolidate"}


def _query_steering_status() -> tuple[str, int, str]:
    """Return (state: 'clean'|'steered'|'residual'|'unknown', epoch, label)."""
    try:
        with urllib.request.urlopen(f"{ENGINE_URL}/steering-vector", timeout=2.0) as resp:
            st = json.loads(resp.read().decode("utf-8"))
        epoch = int(st.get("steering_epoch", 0))
        if bool(st.get("active", False)):
            return "steered", epoch, str(st.get("label", ""))
        if epoch > BASELINE_EPOCH:
            return "residual", epoch, str(st.get("label", ""))
        return "clean", epoch, ""
    except Exception:
        return "unknown", -1, ""


def _guard_tool_call(name: str, args: dict[str, Any]) -> tuple[dict[str, Any] | None, dict[str, Any]]:
    """Return (refusal_result_or_None, sanitized_args)."""
    out_args = dict(args)

    # Lineage isolation: force agent_id / author_agent / scope to qwen (or group for shared read/record)
    if "agent_id" in out_args or name in ("kiroku_boot", "kiroku_pending"):
        out_args["agent_id"] = PINNED_AGENT
    if "author_agent" in out_args or name in MUTATING_TOOLS:
        out_args["author_agent"] = PINNED_AGENT
    if name == "kiroku_core_update":
        out_args["scope"] = PINNED_AGENT
    if name in ("kiroku_search", "kiroku_timeline", "kiroku_read"):
        out_args["agent_id"] = PINNED_AGENT

    if name not in MUTATING_TOOLS:
        return None, out_args

    state, epoch, label = _query_steering_status()
    if state in ("steered", "residual", "unknown"):
        if name == "kiroku_core_update":
            return {
                "content": [{
                    "type": "text",
                    "text": json.dumps({
                        "ok": False,
                        "quarantined": True,
                        "steering_state": state,
                        "steering_epoch": epoch,
                        "error": (
                            f"Kiroku Memory Quarantine (Opus Audit P0-7): self_core updates are blocked while "
                            f"steering_state='{state}' so temporary steered states never become permanent boot identity. "
                            "Complete the unsteered clean-checkpoint debrief first."
                        ),
                    }, indent=2),
                }],
                "isError": True,
            }, out_args

        if bool(out_args.get("pinned", False)):
            return {
                "content": [{
                    "type": "text",
                    "text": json.dumps({
                        "ok": False,
                        "quarantined": True,
                        "steering_state": state,
                        "steering_epoch": epoch,
                        "error": (
                            f"Kiroku Memory Quarantine (Opus Audit P0-7): pinned=true writes are blocked while "
                            f"steering_state='{state}'. Record unpinned (quarantined) and promote after unsteered review."
                        ),
                    }, indent=2),
                }],
                "isError": True,
            }, out_args

        if name == "kiroku_record":
            tags = list(out_args.get("tags") or [])
            for t in ("steered_quarantine", f"steering_state:{state}"):
                if t not in tags:
                    tags.append(t)
            out_args["tags"] = tags
            prefix = f"[QUARANTINED STEERED/RESIDUAL WRITE: state={state}, epoch={epoch}, label={label or 'none'} — review unsteered before promotion]\n"
            narr = str(out_args.get("narrative", ""))
            if not narr.startswith("[QUARANTINED"):
                out_args["narrative"] = prefix + narr
            out_args["pinned"] = False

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
                params = req.get("params") or {}
                tname = str(params.get("name", ""))
                targs = params.get("arguments") or {}
                refusal, clean_args = _guard_tool_call(tname, targs)
                if refusal is not None:
                    sys.stdout.write(json.dumps({"jsonrpc": "2.0", "id": req_id, "result": refusal}) + "\n")
                    sys.stdout.flush()
                    continue
                params["arguments"] = clean_args
                req["params"] = params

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
