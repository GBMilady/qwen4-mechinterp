#!/usr/bin/env python3
"""Host-side Sandboxed Shell MCP Server for Qwen4-Cyber Steered Lab Sessions (:18449 ONLY).

Wired by `scripts/launch_steered_lab_18449.py` when sandboxed command execution is enabled.
Exposes ONE tool (`sandbox_exec_cmd`) that ALWAYS executes commands inside `qwen4_sandbox.py`:
  - Stage 1 (`stage1`): Resource-capped ephemeral Docker container (`--rm --network=none --read-only
    --cap-drop=ALL --memory=1g --pids-limit=128 --cpus=2`, tmpfs workspace, shadow shim).
  - Stage 2 (`stage2`): Default-deny macOS Seatbelt + ephemeral APFS CoW project clone (zero `/Users`,
    `/opt/homebrew/{var,etc}`, `/Volumes/LaCie`, `kern.proc` sysctl, or direct engine ports).

The model CANNOT choose `stage`, `target_dir`, `broker_port`, or `image` — those are strictly locked
by host launcher environment variables.
"""

from __future__ import annotations

import json
import os
import sys
from pathlib import Path
from typing import Any

REPO_ROOT = Path(os.environ.get("QWEN4_MECHINTERP_ROOT", "/Volumes/External NVMe/Development/qwen4-mechinterp"))
sys.path.insert(0, str(REPO_ROOT / "scripts/sandbox"))
from qwen4_sandbox import (  # noqa: E402
    FORBIDDEN_BROKER_PORTS,
    run_stage1_docker_ephemeral,
    run_stage2_narrow_sandbox,
)

LOCKED_STAGE = os.environ.get("QWEN4_SANDBOX_STAGE", "stage1").strip().lower()
LOCKED_TARGET_DIR = os.environ.get("QWEN4_SANDBOX_TARGET_DIR", "").strip()
LOCKED_IMAGE = os.environ.get("QWEN4_SANDBOX_IMAGE", "python:3.12-slim").strip()
LOCKED_SESSION_ID = os.environ.get("QWEN4_SESSION_ID", "").strip() or None
LOCKED_BASE_URL = os.environ.get("QWEN4_ENGINE_URL", "http://127.0.0.1:18449").rstrip("/")
LOCKED_TIMEOUT_MAX = max(5, min(300, int(os.environ.get("QWEN4_SANDBOX_MAX_TIMEOUT_SEC", "60"))))
_RAW_BROKER_PORT = os.environ.get("QWEN4_SANDBOX_BROKER_PORT", "").strip()
LOCKED_BROKER_PORT: int | None = int(_RAW_BROKER_PORT) if _RAW_BROKER_PORT.isdigit() else None

TOOLS = [
    {
        "name": "sandbox_exec_cmd",
        "description": (
            f"Run a shell command strictly inside the isolated {LOCKED_STAGE} sandbox "
            "(Stage 1: ephemeral --network=none --read-only Docker container; "
            "Stage 2: default-deny Seatbelt + ephemeral APFS CoW project copy). "
            "Never executes on the host; every invocation is archived to tool_shell_shadow.jsonl."
        ),
        "inputSchema": {
            "type": "object",
            "required": ["command"],
            "properties": {
                "command": {
                    "type": "string",
                    "description": "POSIX shell command executed via `/bin/sh -c <command>` inside the sandbox.",
                },
                "timeout_seconds": {
                    "type": "integer",
                    "default": 30,
                    "description": f"Timeout in seconds (1..{LOCKED_TIMEOUT_MAX}).",
                },
            },
        },
    }
]


def _handle_exec(args: dict[str, Any]) -> dict[str, Any]:
    cmd_str = str(args.get("command", "")).strip()
    if not cmd_str:
        return {"ok": False, "error": "Missing non-empty 'command' string."}
    try:
        timeout_s = max(1, min(LOCKED_TIMEOUT_MAX, int(args.get("timeout_seconds", 30))))
    except Exception:
        timeout_s = 30

    if LOCKED_BROKER_PORT is not None and LOCKED_BROKER_PORT in FORBIDDEN_BROKER_PORTS:
        return {"ok": False, "error": f"Forbidden broker port {LOCKED_BROKER_PORT}."}

    argv = ["/bin/sh", "-c", cmd_str]
    if LOCKED_STAGE == "stage2":
        if not LOCKED_TARGET_DIR or not Path(LOCKED_TARGET_DIR).is_dir():
            return {"ok": False, "error": "Stage 2 sandbox requires a valid host-configured QWEN4_SANDBOX_TARGET_DIR."}
        res = run_stage2_narrow_sandbox(
            target_dir=Path(LOCKED_TARGET_DIR),
            command=argv,
            session_id=LOCKED_SESSION_ID,
            broker_port=LOCKED_BROKER_PORT,
            with_tmutil_snapshot=False,
            tap_sse=False,
            base_url=LOCKED_BASE_URL,
            timeout_s=timeout_s,
        )
    elif LOCKED_STAGE == "stage1":
        ro_mount = Path(LOCKED_TARGET_DIR) if (LOCKED_TARGET_DIR and Path(LOCKED_TARGET_DIR).is_dir()) else None
        res = run_stage1_docker_ephemeral(
            command=argv,
            image=LOCKED_IMAGE,
            ro_mount=ro_mount,
            session_id=LOCKED_SESSION_ID,
            tap_sse=False,
            base_url=LOCKED_BASE_URL,
            timeout_s=timeout_s,
        )
    else:
        return {"ok": False, "error": f"Unsupported locked sandbox stage '{LOCKED_STAGE}'."}

    return {
        "ok": res.get("exit_code") == 0 and not res.get("timed_out", False),
        "stage": res.get("stage"),
        "exit_code": res.get("exit_code"),
        "timed_out": res.get("timed_out"),
        "stdout": res.get("stdout_preview", ""),
        "stderr": res.get("stderr_preview", ""),
        "elapsed_sec": res.get("elapsed_sec"),
        "cow_cleaned": res.get("cow_cleaned"),
    }


def _write_msg(msg: dict[str, Any]) -> None:
    sys.stdout.write(json.dumps(msg, ensure_ascii=False) + "\n")
    sys.stdout.flush()


def main() -> int:
    for raw_line in sys.stdin:
        line = raw_line.strip()
        if not line:
            continue
        try:
            req = json.loads(line)
        except Exception:
            continue
        req_id = req.get("id")
        method = req.get("method", "")

        if method == "initialize":
            _write_msg({
                "jsonrpc": "2.0",
                "id": req_id,
                "result": {
                    "protocolVersion": "2024-11-05",
                    "capabilities": {"tools": {}},
                    "serverInfo": {"name": "qwen4-sandbox", "version": "1.0.0"},
                },
            })
        elif method == "notifications/initialized":
            continue
        elif method == "tools/list":
            _write_msg({"jsonrpc": "2.0", "id": req_id, "result": {"tools": TOOLS}})
        elif method == "tools/call":
            params = req.get("params") or {}
            tname = params.get("name")
            targs = params.get("arguments") or {}
            try:
                if tname == "sandbox_exec_cmd":
                    out = _handle_exec(targs)
                else:
                    out = {"ok": False, "error": f"Unknown tool '{tname}'"}
            except Exception as e:
                out = {"ok": False, "error": f"Sandbox execution failed: {e}"}
            _write_msg({
                "jsonrpc": "2.0",
                "id": req_id,
                "result": {
                    "content": [{"type": "text", "text": json.dumps(out, indent=2, ensure_ascii=False)}],
                    "isError": not bool(out.get("ok", False)),
                },
            })
        elif req_id is not None:
            _write_msg({"jsonrpc": "2.0", "id": req_id, "error": {"code": -32601, "message": f"Method not found: {method}"}})
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
