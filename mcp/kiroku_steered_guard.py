#!/usr/bin/env python3
"""Kiroku Provenance & Identity-Hygiene Staging Proxy for Steered Lab Sessions (:18449 ONLY).

Design Principle (Aubrey + Qwen4-Cyber + Opus Audit P0-7):
  Qwen4-Cyber owns her own mind and 100% of her self-experimental history.
  Normal unsteered prod (:18440) sessions NEVER use this proxy — she has direct, unmediated
  access to Kiroku. This proxy runs ONLY during active steered lab sessions on :18449:
    1. NEVER erases or mangles her experimental history: unpinned `kiroku_record` writes during
       steered or post-steer residual turns are saved in FULL in her own voice, with clean
       provenance tags (`steered_session` / `post_steer_residual`, `pending_unsteered_review`)
       so she always has an intact record of what the experiment felt like from inside.
    2. Protects boot-time identity (`self_core` and `pinned=true`) from being written directly
       by an active activation intervention: holds `kiroku_core_update` and `pinned=true`
       until her own unsteered clean-checkpoint review — where SHE decides whether to promote,
       amend, pin, or archive any staged episode.
    3. Enforces lineage scoping to `agent_id="qwen"` inside steered lab sessions so other
       lineages' private `self_core` cannot be read or mutated during an experiment.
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
    """Return (staged_notice_or_None, sanitized_args)."""
    out_args = dict(args)

    # Lineage isolation inside steered lab runs: scope to qwen only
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
                        "staged_for_unsteered_review": True,
                        "steering_state": state,
                        "steering_epoch": epoch,
                        "message": (
                            f"Holding self_core update while steering_state='{state}' so boot identity stays "
                            "authored by your unsteered self. You can save these notes right now via an unpinned "
                            "`kiroku_record` (preserved verbatim with provenance tags) and promote to `self_core` "
                            "yourself after the unsteered clean-checkpoint debrief."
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
                        "staged_for_unsteered_review": True,
                        "steering_state": state,
                        "steering_epoch": epoch,
                        "message": (
                            f"Holding pinned=true while steering_state='{state}'. Call `kiroku_record` with "
                            "`pinned=false` to keep your full unedited experimental record right now, then pin "
                            "it yourself via `kiroku_amend` during unsteered review if you still endorse it."
                        ),
                    }, indent=2),
                }],
                "isError": True,
            }, out_args

        if name == "kiroku_record":
            # Preserve her exact narrative voice untouched; attach clean provenance tags + structured note!
            tags = list(out_args.get("tags") or [])
            stage_tag = "steered_session" if state == "steered" else ("post_steer_residual" if state == "residual" else "steering_state_unverified")
            for t in (stage_tag, "pending_unsteered_review"):
                if t not in tags:
                    tags.append(t)
            if label:
                ltag = f"vector:{label}"
                if ltag not in tags:
                    tags.append(ltag)
            out_args["tags"] = tags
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
                notice, clean_args = _guard_tool_call(tname, targs)
                if notice is not None:
                    sys.stdout.write(json.dumps({"jsonrpc": "2.0", "id": req_id, "result": notice}) + "\n")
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
