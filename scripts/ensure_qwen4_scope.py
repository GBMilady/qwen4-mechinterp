#!/usr/bin/env python3
"""Auto-spawn helper: ensures the native Rust Qwen4-Scope UI is running whenever an experiment starts."""

from __future__ import annotations

import os
import subprocess
import sys
from pathlib import Path

REPO_ROOT = Path("/Volumes/External NVMe/Development/qwen4-mechinterp")
SCOPE_BIN = REPO_ROOT / "tools/qwen4-scope/target/release/qwen4-scope"


def is_scope_running() -> bool:
    try:
        res = subprocess.run(["pgrep", "-x", "qwen4-scope"], stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
        return res.returncode == 0
    except Exception:
        return False


def ensure_qwen4_scope(upstream: str = "127.0.0.1:18449", web_port: int | None = 18499) -> bool:
    """Spawn native Qwen4-Scope desktop app in the background if not already running.

    Returns True if spawned or already running, False if binary is missing or disabled via QWEN4_SCOPE_NO_UI=1.
    """
    if os.environ.get("QWEN4_SCOPE_NO_UI", "0") == "1":
        return False
    if is_scope_running():
        return True
    if not SCOPE_BIN.exists():
        print(f"[qwen4-scope] binary not found at {SCOPE_BIN}; skipping auto-spawn.", file=sys.stderr)
        return False

    cmd = [
        str(SCOPE_BIN),
        "--upstream", upstream,
        "--atlas", str(REPO_ROOT / "results/phase1_v1_m3pro/phase1_dynamic_atlas.json"),
        "--gguf-dir", str(REPO_ROOT / "results/phase1_v1_m3pro/steering_ggufs"),
        "--audit", str(REPO_ROOT / "logs/qwen4_scope_audit.jsonl"),
    ]
    if web_port is not None:
        cmd.extend(["--web-port", str(web_port)])

    log_dir = REPO_ROOT / "logs"
    log_dir.mkdir(parents=True, exist_ok=True)
    log_file = (log_dir / "qwen4_scope_ui.log").open("ab")
    subprocess.Popen(
        cmd,
        stdout=log_file,
        stderr=log_file,
        start_new_session=True,
    )
    print(f"[qwen4-scope] Auto-spawned native neural oscilloscope (upstream={upstream})", file=sys.stderr)
    return True


if __name__ == "__main__":
    up = sys.argv[1] if len(sys.argv) > 1 else "127.0.0.1:18449"
    ensure_qwen4_scope(upstream=up)
