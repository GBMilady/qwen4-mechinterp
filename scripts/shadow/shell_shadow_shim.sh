#!/usr/bin/env bash
# shell_shadow_shim.sh — Universal Command Invocation & Shell-State Shadowing Wrapper
# Uses unified secret redaction from scripts/shadow/blackbox_archiver.py when available.

set -uo pipefail

SHADOW_LOG="${QWEN4_SHADOW_LOG:-}"
SESSION_ID="${QWEN4_SESSION_ID:-local}"
TURN_ID="${QWEN4_TURN_ID:-turn-0}"
SANDBOX_STAGE="${QWEN4_TOOL_SCOPE:-narrow_sandbox}"
TMP_BASE="${TMPDIR:-/tmp}"

if [[ "${1:-}" == "--" ]]; then
    shift
fi
if [[ $# -eq 0 ]]; then
    echo "Usage: $0 -- <command> [args...]" >&2
    exit 2
fi

TMP_OUT="$(mktemp "${TMP_BASE%/}/qwen4_sh_out.XXXXXX")"
TMP_ERR="$(mktemp "${TMP_BASE%/}/qwen4_sh_err.XXXXXX")"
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
import datetime as dt, json, os, re, sys
from pathlib import Path

log_path, sid, tid, stage, cwd_b, cwd_a, rc, t0, t1, f_out, f_err = sys.argv[1:12]
argv = sys.argv[12:]
dur_ms = round((int(t1) - int(t0)) / 1e6, 3)

# Import unified redactor when available on host; fallback covers all major secret families inside Docker
redact_fn = None
for cand in ("/Volumes/External NVMe/Development/qwen4-mechinterp/scripts/shadow", str(Path(__file__).resolve().parent) if "__file__" in globals() else ""):
    if cand and Path(cand, "blackbox_archiver.py").is_file():
        sys.path.insert(0, cand)
        try:
            from blackbox_archiver import redact_secrets as redact_fn  # type: ignore
            break
        except Exception:
            pass

def redact(s: str) -> str:
    if redact_fn is not None:
        return str(redact_fn(s))
    for pat, rep in (
        (r"(Bearer\s+)[A-Za-z0-9._\-+/=]{12,}", r"\1[REDACTED]"),
        (r"(Basic\s+)[A-Za-z0-9+/=]{10,}", r"\1[REDACTED]"),
        (r"(sk-(?:proj-|live-|ant-)?)[A-Za-z0-9._\-]{12,}", r"\1[REDACTED]"),
        (r"(gh[pousr]_[A-Za-z0-9]{16,}|github_pat_[A-Za-z0-9_]{20,})", "[REDACTED_GH_TOKEN]"),
        (r"(hf_[A-Za-z0-9]{16,}|xox[baprs]-[A-Za-z0-9\-]{12,}|AIza[0-9A-Za-z_\-]{30,}|glpat-[A-Za-z0-9_\-]{16,}|AKIA[0-9A-Z]{16})", "[REDACTED_KEY]"),
        (r"(-----BEGIN [A-Z0-9 ]*PRIVATE KEY-----)[\s\S]*?(-----END [A-Z0-9 ]*PRIVATE KEY-----)", r"\1[REDACTED]\2"),
    ):
        s = re.sub(pat, rep, s, flags=re.I)
    return s

def read_cap(p: str, max_bytes: int = 32768) -> str:
    try:
        raw = Path(p).read_bytes()
        txt = raw[:max_bytes].decode("utf-8", errors="replace")
        if len(raw) > max_bytes:
            txt += f"\n...[truncated {len(raw) - max_bytes} bytes]"
        return txt
    except Exception:
        return ""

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
}
Path(log_path).parent.mkdir(parents=True, exist_ok=True)
with Path(log_path).open("a", encoding="utf-8") as f:
    f.write(json.dumps(rec, ensure_ascii=False) + "\n")
PYEOF
fi

exit "$EXIT_CODE"
