#!/usr/bin/env bash
# shell_shadow_shim.sh — Universal Command Invocation & Shell-State Shadowing Wrapper
# Works identically inside Docker containers (BASH_ENV / entrypoint), macOS sandbox-exec,
# and local OpenCode tool invocations. Logs every executed command (argv, cwd, env delta,
# exit_code, duration_ms, stdout/stderr, and optional git status/diff) into tool_shell_shadow.jsonl!
#
# Usage:
#   QWEN4_SHADOW_LOG=/path/to/tool_shell_shadow.jsonl \
#   QWEN4_SESSION_ID=qwen-... \
#   QWEN4_TURN_ID=turn-001 \
#   scripts/shadow/shell_shadow_shim.sh -- <command> [args...]

set -uo pipefail

SHADOW_LOG="${QWEN4_SHADOW_LOG:-}"
SESSION_ID="${QWEN4_SESSION_ID:-local}"
TURN_ID="${QWEN4_TURN_ID:-turn-0}"
SANDBOX_STAGE="${QWEN4_TOOL_SCOPE:-narrow_sandbox}"

if [[ "${1:-}" == "--" ]]; then
    shift
fi
if [[ $# -eq 0 ]]; then
    echo "Usage: $0 -- <command> [args...]" >&2
    exit 2
fi

TMP_OUT="$(mktemp /tmp/qwen4_sh_out.XXXXXX)"
TMP_ERR="$(mktemp /tmp/qwen4_sh_err.XXXXXX)"
cleanup() { rm -f "$TMP_OUT" "$TMP_ERR"; }
trap cleanup EXIT

CWD_BEFORE="$(pwd)"
T0_NS="$(python3 -c 'import time; print(time.monotonic_ns())')"

"$@" >"$TMP_OUT" 2>"$TMP_ERR"
EXIT_CODE=$?
cat "$TMP_OUT"
cat "$TMP_ERR" >&2

T1_NS="$(python3 -c 'import time; print(time.monotonic_ns())')"
CWD_AFTER="$(pwd)"

if [[ -n "$SHADOW_LOG" ]]; then
    python3 - "$SHADOW_LOG" "$SESSION_ID" "$TURN_ID" "$SANDBOX_STAGE" "$CWD_BEFORE" "$CWD_AFTER" "$EXIT_CODE" "$T0_NS" "$T1_NS" "$TMP_OUT" "$TMP_ERR" "$@" <<'PYEOF'
import datetime as dt, json, os, re, subprocess, sys
from pathlib import Path

log_path, sid, tid, stage, cwd_b, cwd_a, rc, t0, t1, f_out, f_err = sys.argv[1:12]
argv = sys.argv[12:]
dur_ms = round((int(t1) - int(t0)) / 1e6, 3)

def read_cap(p: str, max_bytes: int = 32768) -> str:
    try:
        raw = Path(p).read_bytes()
        txt = raw[:max_bytes].decode("utf-8", errors="replace")
        if len(raw) > max_bytes:
            txt += f"\n...[truncated {len(raw) - max_bytes} bytes]"
        return txt
    except Exception:
        return ""

# Redact obvious credentials before archiving
def redact(s: str) -> str:
    for pat, rep in (
        (r"(Bearer\s+)[A-Za-z0-9._\-]{12,}", r"\1[REDACTED]"),
        (r"(sk-(?:proj-|live-|ant-)?)[A-Za-z0-9._\-]{12,}", r"\1[REDACTED]"),
        (r"(gh[pousr]_[A-Za-z0-9]{16,})", "[REDACTED_GH_TOKEN]"),
    ):
        s = re.sub(pat, rep, s, flags=re.I)
    return s

# Optional lightweight git status inside workspace
git_stat = ""
if (Path(cwd_a) / ".git").exists():
    try:
        git_stat = subprocess.check_output(["git", "-C", cwd_a, "status", "-s"], text=True, timeout=2).strip()
    except Exception:
        pass

safe_env_keys = ("PWD", "USER", "SHELL", "QWEN4_TOOL_SCOPE", "QWEN4_SANDBOX_DIR", "QWEN4_SESSION_ID", "VIRTUAL_ENV")
env_snap = {k: os.environ.get(k, "") for k in safe_env_keys if k in os.environ}

rec = {
    "ts_utc": dt.datetime.now(dt.timezone.utc).strftime("%Y-%m-%dT%H:%M:%S.%fZ"),
    "layer": "shell_shadow_shim",
    "session_id": sid,
    "turn_id": tid,
    "tool_scope": stage,
    "tool_name": "shell_exec",
    "argv": [redact(a) for a in argv],
    "cwd_before": cwd_b,
    "cwd_after": cwd_a,
    "env_snapshot": env_snap,
    "exit_code": int(rc),
    "duration_ms": dur_ms,
    "stdout": redact(read_cap(f_out)),
    "stderr": redact(read_cap(f_err)),
    "git_status_short": git_stat,
}
Path(log_path).parent.mkdir(parents=True, exist_ok=True)
with Path(log_path).open("a", encoding="utf-8") as f:
    f.write(json.dumps(rec, ensure_ascii=False) + "\n")
PYEOF
fi

exit "$EXIT_CODE"
