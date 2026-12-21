#!/usr/bin/env python3
"""Ephemeral Host Sandboxing & APFS CoW / Snapshot Wrapper for Qwen4-Cyber (Hardened per Dual Audit).

Security Hardening Applied (SubQ Savant 1.4 P0-1/P0-6/P1-14 + Claude Opus 5.5 P1-7/P1-10):
  1. NO host `git` invocation on untrusted CoW repos (pure-Python SHA-256 + unified diff eliminates
     the empirically verified `.git/config` fsmonitor/core.pager host RCE escape!).
  2. NO `(allow network* (local unix-socket))` — completely blocks `/var/run/docker.sock`, `ssh-agent`,
     Kiroku socket, and OpenCode sockets!
  3. NO `localhost:*` — completely blocks direct `POST :18440/steering-vector` & `/steering-consent`!
     Only permits an explicit brokered shadow proxy port (`--broker-port`, e.g. `:18450`, which blocks
     `/steering-*` POSTs), otherwise `(deny network*)`.
  4. Strict secret & cross-lineage memory denylist (covers both `/Users/...` & `/System/Volumes/Data/...`,
     including `~/.config/opencode`, `~/.t3`, `~/.claude*`, `~/.codex`, `~/.config/gh`, `~/.config/rclone`,
     `~/.docker`, `~/.npmrc`, shell histories, Brave/Chrome/Arc/Firefox/Safari, Keychains, `~/.ssh`,
     `/Users/kirtaner/Kiroku`, `consent/`, `steering_ggufs/`, `logs/`).
  5. Clean minimal environment (`_clean_sandbox_env` — never inherits parent API keys/secrets!).
  6. `(allow signal (target self))` (cannot signal external host processes), per-session isolated temp
     dir (no global `/tmp` or `/var/folders` write), process-group kill on timeout/exit, collision-safe
     CoW dir creation, honest `tmutil` exit-code reporting, and mandatory steering disarm on teardown!
  7. Stage 1 Docker hardened with `--memory=1g --pids-limit=128 --cpus=2` + mounted `shell_shadow_shim.sh`
     + mounted `tool_shell_shadow.jsonl` + command timeout.
"""

from __future__ import annotations

import argparse
import difflib
import hashlib
import json
import os
import re
import shutil
import signal
import subprocess
import sys
import tempfile
import time
import urllib.request
from pathlib import Path
from typing import Any

REPO_ROOT = Path("/Volumes/External NVMe/Development/qwen4-mechinterp")
sys.path.insert(0, str(REPO_ROOT / "scripts/shadow"))
from blackbox_archiver import BlackBoxSession, utc_iso  # noqa: E402

SANDBOX_BASE = Path("/Volumes/External NVMe/Sandboxes")
SHIM_PATH = REPO_ROOT / "scripts/shadow/shell_shadow_shim.sh"
HOME = Path.home()

# Comprehensive host secret & cross-lineage memory read denylist
SECRET_DENY_SUBPATHS = [
    str(HOME / ".ssh"),
    str(HOME / ".aws"),
    str(HOME / ".gnupg"),
    str(HOME / ".kube"),
    str(HOME / ".netrc"),
    str(HOME / ".npmrc"),
    str(HOME / ".docker"),
    str(HOME / ".t3"),
    str(HOME / ".claude"),
    str(HOME / ".claude.json"),
    str(HOME / ".codex"),
    str(HOME / ".zsh_history"),
    str(HOME / ".bash_history"),
    str(HOME / ".config/opencode"),
    str(HOME / ".config/gh"),
    str(HOME / ".config/rclone"),
    str(HOME / "Kiroku"),
    str(HOME / "Library/Keychains"),
    str(HOME / "Library/Cookies"),
    str(HOME / "Library/Application Support/Google/Chrome"),
    str(HOME / "Library/Application Support/BraveSoftware"),
    str(HOME / "Library/Application Support/Arc"),
    str(HOME / "Library/Application Support/Firefox"),
    str(HOME / "Library/Safari"),
    str(HOME / "Library/Mail"),
    str(HOME / "Library/Messages"),
    "/var/run/docker.sock",
    "/private/var/run/docker.sock",
    str(REPO_ROOT / "consent"),
    str(REPO_ROOT / "logs"),
    str(REPO_ROOT / "results/phase1_v1_m3pro/steering_ggufs"),
]


def _sb_escape(p: str) -> str:
    return p.replace("\\", "\\\\").replace('"', '\\"')


def _clean_sandbox_env(extra: dict[str, str]) -> dict[str, str]:
    """Minimal clean env — NEVER leak parent API keys, cloud creds, or tokens into the sandbox."""
    base = {
        "PATH": "/usr/local/bin:/opt/homebrew/bin:/usr/bin:/bin:/usr/sbin:/sbin",
        "HOME": str(HOME),
        "USER": os.environ.get("USER", "kirtaner"),
        "LANG": "en_US.UTF-8",
        "TERM": "xterm-256color",
    }
    base.update(extra)
    return base


def build_seatbelt_profile(
    cow_dir: Path,
    sandbox_tmp_dir: Path,
    shadow_log_file: Path,
    broker_port: int | None = None,
) -> str:
    """Build hardened Stage 2 macOS Seatbelt profile (NO unix sockets, NO localhost:*, isolated tmp)."""
    deny_lines: list[str] = []
    for raw_p in SECRET_DENY_SUBPATHS:
        for p in (raw_p, f"/System/Volumes/Data{raw_p}" if raw_p.startswith("/Users/") else None):
            if not p:
                continue
            rule_kind = "literal" if Path(raw_p).is_file() else "subpath"
            deny_lines.append(f'  ({rule_kind} "{_sb_escape(p)}")')
    deny_rules = "\n".join(deny_lines)

    if broker_port is not None and broker_port > 0:
        # Strictly ONE explicit brokered shadow proxy port — NEVER direct :18440/:18441/:18449 or Unix sockets!
        net_rule = (
            '(deny network*)\n'
            f'(allow network-outbound (remote ip "localhost:{broker_port}"))\n'
        )
    else:
        net_rule = '(deny network*)\n'

    return f""";; Qwen4-Cyber Stage 2 (narrow_sandbox) Hardened Seatbelt Profile — Strictly Ephemeral
(version 1)
(deny default)

;; Process execution & self-only signaling (cannot kill external host processes!)
(allow process-exec process-fork sysctl-read mach-lookup file-map-executable file-ioctl user-preference-read)
(allow signal (target self))

;; Natural local environment read awareness MINUS strict secret & cross-lineage memory denylist
(allow file-read*)
(deny file-read*
{deny_rules}
  (regex #"/\\.env($|\\.)")
  (regex #"/id_(rsa|ed25519|ecdsa)($|\\.)")
  (regex #"/docker\\.sock$")
)

;; Writes DENIED globally EXCEPT this single ephemeral CoW dir + per-session tmp + shadow log + stdio
(allow file-write*
  (subpath "{_sb_escape(str(cow_dir))}")
  (subpath "{_sb_escape(str(sandbox_tmp_dir))}")
  (literal "{_sb_escape(str(shadow_log_file))}")
  (subpath "/dev/fd")
  (literal "/dev/null")
  (literal "/dev/tty")
  (literal "/dev/stdout")
  (literal "/dev/stderr")
  (regex #"^/dev/ttys[0-9]+$")
)

;; Network: ZERO Unix sockets, ZERO arbitrary localhost; optional single brokered proxy port only
{net_rule}
"""


def _snapshot_tree(root: Path, max_files: int = 5000, max_text_bytes: int = 65536) -> dict[str, tuple[str, str | None]]:
    """Pure-Python file inventory (sha256 + optional text preview). NEVER invokes untrusted `git`!"""
    inv: dict[str, tuple[str, str | None]] = {}
    count = 0
    for dirpath, dirnames, filenames in os.walk(root, followlinks=False):
        dirnames[:] = [d for d in dirnames if d not in (".git", "node_modules", "__pycache__", "target", ".venv")]
        for fn in filenames:
            if count >= max_files:
                return inv
            p = Path(dirpath) / fn
            if p.is_symlink() or not p.is_file():
                continue
            rel = str(p.relative_to(root))
            try:
                raw = p.read_bytes()
                h = hashlib.sha256(raw).hexdigest()
                txt = raw.decode("utf-8") if len(raw) <= max_text_bytes and b"\x00" not in raw else None
                inv[rel] = (h, txt)
                count += 1
            except Exception:
                pass
    return inv


def _pure_python_diff(before: dict[str, tuple[str, str | None]], after: dict[str, tuple[str, str | None]]) -> dict[str, Any]:
    added = sorted(set(after) - set(before))
    removed = sorted(set(before) - set(after))
    modified = sorted(k for k in (set(before) & set(after)) if before[k][0] != after[k][0])
    diffs: list[str] = []
    for k in modified[:20]:
        b_txt, a_txt = before[k][1], after[k][1]
        if b_txt is not None and a_txt is not None:
            ud = "".join(difflib.unified_diff(b_txt.splitlines(True), a_txt.splitlines(True), fromfile=f"a/{k}", tofile=f"b/{k}"))
            if ud:
                diffs.append(ud)
    return {
        "method": "pure_python_sha256_diff",
        "added": added[:200],
        "removed": removed[:200],
        "modified": modified[:200],
        "unified_diff_preview": "".join(diffs)[:65536],
    }


def _disarm_on_teardown(base_url: str, steering_token: str) -> dict[str, Any]:
    """Always disarm steering on sandbox teardown when a steering token is configured."""
    if not steering_token:
        return {"attempted": False, "note": "No steering token configured (read-only / unsteered run)."}
    try:
        req = urllib.request.Request(
            f"{base_url.rstrip('/')}/steering-vector",
            data=json.dumps({"active": False, "revoke_lease": True}).encode("utf-8"),
            headers={"Content-Type": "application/json", "X-Steering-Token": steering_token},
            method="POST",
        )
        with urllib.request.urlopen(req, timeout=4.0) as resp:
            return {"attempted": True, "http_code": resp.status, "disarmed": resp.status == 200}
    except Exception as e:
        return {"attempted": True, "disarmed": False, "error": str(e)}


def create_tmutil_snapshot() -> str | None:
    try:
        out = subprocess.check_output(["tmutil", "localsnapshot"], text=True, stderr=subprocess.STDOUT, timeout=30)
        m = re.search(r"(\d{4}-\d{2}-\d{2}-\d{6})", out)
        return m.group(1) if m else None
    except Exception:
        return None


def prune_tmutil_snapshot(snap_ts: str | None) -> bool:
    if not snap_ts:
        return False
    try:
        proc = subprocess.run(["tmutil", "deletelocalsnapshots", snap_ts], check=False, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL, timeout=30)
        return proc.returncode == 0
    except Exception:
        return False


def _run_with_pgroup_timeout(cmd: list[str], cwd: str | None, env: dict[str, str], timeout_s: int) -> tuple[int, str, str, bool]:
    proc = subprocess.Popen(cmd, cwd=cwd, env=env, text=True, stdout=subprocess.PIPE, stderr=subprocess.PIPE, start_new_session=True)
    timed_out = False
    try:
        out, err = proc.communicate(timeout=timeout_s)
        rc = proc.returncode
    except subprocess.TimeoutExpired:
        timed_out = True
        try:
            os.killpg(proc.pid, signal.SIGKILL)
        except Exception:
            proc.kill()
        out, err = proc.communicate()
        rc = 124
    finally:
        # Ensure zero stray grandchildren survive to hold open sandbox paths!
        try:
            os.killpg(proc.pid, signal.SIGKILL)
        except Exception:
            pass
    return rc, out, err, timed_out


def run_stage2_narrow_sandbox(
    target_dir: Path,
    command: list[str],
    session_id: str | None = None,
    broker_port: int | None = None,
    with_tmutil_snapshot: bool = False,
    tap_sse: bool = False,
    base_url: str = "http://127.0.0.1:18449",
    timeout_s: int = 600,
) -> dict[str, Any]:
    if not target_dir.is_dir():
        raise FileNotFoundError(f"Target project directory not found: {target_dir}")

    sess = BlackBoxSession(session_id=session_id, base_url=base_url)
    SANDBOX_BASE.mkdir(parents=True, exist_ok=True)
    unique_suffix = f"{sess.session_id}-{os.getpid()}-{int(time.time() * 1000) % 100000}"
    cow_dir = SANDBOX_BASE / f"qwen-{unique_suffix}"
    sandbox_tmp_dir = SANDBOX_BASE / f"tmp-{unique_suffix}"
    sb_file: Path | None = None
    snap_ts: str | None = None
    t0 = time.perf_counter()
    steering_token = os.environ.get("QWEN4_STEERING_TOKEN", "").strip()

    if tap_sse:
        sess.start_neural_telemetry_tap()

    result_info: dict[str, Any] = {
        "stage": "stage2_narrow_sandbox",
        "tool_scope": "narrow_sandbox",
        "source_dir": str(target_dir),
        "cow_dir": str(cow_dir),
        "archive_dir": str(sess.dir),
        "storage_tier": sess.storage_tier,
        "broker_port": broker_port,
        "unix_sockets_allowed": False,
        "secret_denylist_count": len(SECRET_DENY_SUBPATHS),
    }

    try:
        if cow_dir.exists():
            raise FileExistsError(f"Refusing to clobber pre-existing sandbox dir: {cow_dir}")
        sandbox_tmp_dir.mkdir(mode=0o700, parents=True, exist_ok=False)

        if with_tmutil_snapshot:
            snap_ts = create_tmutil_snapshot()
            result_info["tmutil_snapshot_created"] = snap_ts

        # Instant 0-byte APFS CoW clone on /Volumes/External NVMe
        t_cow0 = time.perf_counter()
        subprocess.run(["cp", "-cR", str(target_dir), str(cow_dir)], check=True)
        result_info["cow_clone_ms"] = round((time.perf_counter() - t_cow0) * 1000.0, 2)

        before_inv = _snapshot_tree(cow_dir)
        shadow_log_file = sess.dir / "tool_shell_shadow.jsonl"
        shadow_log_file.touch(exist_ok=True)

        profile_txt = build_seatbelt_profile(cow_dir, sandbox_tmp_dir, shadow_log_file, broker_port=broker_port)
        sb_file = sandbox_tmp_dir / "stage2.sb"
        sb_file.write_text(profile_txt, encoding="utf-8")

        env = _clean_sandbox_env({
            "TMPDIR": str(sandbox_tmp_dir),
            "QWEN4_TOOL_SCOPE": "narrow_sandbox",
            "QWEN4_HOST_UNRESTRICTED_TOOLS": "0",
            "QWEN4_SANDBOX_DIR": str(cow_dir),
            "QWEN4_SESSION_ID": sess.session_id,
            "QWEN4_SESSION_ARCHIVE_DIR": str(sess.dir),
            "QWEN4_SHADOW_LOG": str(shadow_log_file),
            "QWEN4_TURN_ID": "sandbox-run-1",
            "QWEN4_ENGINE_URL": f"http://127.0.0.1:{broker_port}" if broker_port else "",
        })

        full_cmd = ["sandbox-exec", "-f", str(sb_file), str(SHIM_PATH), "--"] + command
        rc, out, err, timed_out = _run_with_pgroup_timeout(full_cmd, cwd=str(cow_dir), env=env, timeout_s=timeout_s)
        result_info["exit_code"] = rc
        result_info["timed_out"] = timed_out
        result_info["stdout_preview"] = out[:4096]
        result_info["stderr_preview"] = err[:4096]
        # Pure-Python diff — NEVER runs untrusted `git` outside sandbox!
        result_info["post_file_diff"] = _pure_python_diff(before_inv, _snapshot_tree(cow_dir))
    finally:
        result_info["teardown_disarm"] = _disarm_on_teardown(base_url, steering_token)
        for d in (cow_dir, sandbox_tmp_dir):
            if d.exists():
                shutil.rmtree(d, ignore_errors=True)
        result_info["cow_cleaned"] = (not cow_dir.exists()) and (not sandbox_tmp_dir.exists())
        if snap_ts:
            result_info["tmutil_snapshot_pruned"] = prune_tmutil_snapshot(snap_ts)
        result_info["elapsed_sec"] = round(time.perf_counter() - t0, 3)
        sess.write_sandbox_manifest(result_info)
        sess.close()

    return result_info


def run_stage1_docker_ephemeral(
    command: list[str],
    image: str = "python:3.12-slim",
    ro_mount: Path | None = None,
    session_id: str | None = None,
    tap_sse: bool = False,
    base_url: str = "http://127.0.0.1:18449",
    timeout_s: int = 300,
) -> dict[str, Any]:
    """Run command inside a resource-capped Stage 1 Docker container with host-side shadow logging."""
    sess = BlackBoxSession(session_id=session_id, base_url=base_url)
    t0 = time.perf_counter()
    steering_token = os.environ.get("QWEN4_STEERING_TOKEN", "").strip()
    if tap_sse:
        sess.start_neural_telemetry_tap()

    info: dict[str, Any] = {
        "stage": "stage1_mock_ephemeral_docker",
        "tool_scope": "mock_ephemeral",
        "image": image,
        "ro_mount": str(ro_mount) if ro_mount else None,
        "archive_dir": str(sess.dir),
        "storage_tier": sess.storage_tier,
        "mcp_architecture": "host_side_brokered_mcp (container has --network=none; blast radius = 0)",
    }
    try:
        shadow_log_file = sess.dir / "tool_shell_shadow.jsonl"
        shadow_log_file.touch(exist_ok=True)
        dcmd = [
            "docker", "run", "--rm",
            "--network=none",
            "--read-only",
            "--cap-drop=ALL",
            "--security-opt=no-new-privileges",
            "--memory=1g",
            "--pids-limit=128",
            "--cpus=2",
            "--tmpfs", "/workspace:rw,size=256m",
            "--tmpfs", "/tmp:rw,size=64m",
            "-w", "/workspace",
            "-e", f"QWEN4_SESSION_ID={sess.session_id}",
            "-e", "QWEN4_TOOL_SCOPE=mock_ephemeral",
            "-e", "QWEN4_HOST_UNRESTRICTED_TOOLS=0",
            "-e", "QWEN4_SHADOW_LOG=/mnt/shadow/tool_shell_shadow.jsonl",
            "-v", f"{SHIM_PATH}:/mnt/shim/shell_shadow_shim.sh:ro",
            "-v", f"{shadow_log_file}:/mnt/shadow/tool_shell_shadow.jsonl:rw",
        ]
        if ro_mount and ro_mount.is_dir():
            dcmd += ["-v", f"{ro_mount}:/mnt/project:ro"]
        dcmd.append(image)
        dcmd += command

        rc, out, err, timed_out = _run_with_pgroup_timeout(dcmd, cwd=None, env=os.environ.copy(), timeout_s=timeout_s)
        info["exit_code"] = rc
        info["timed_out"] = timed_out
        info["stdout_preview"] = out[:4096]
        info["stderr_preview"] = err[:4096]
        sess.log_tool_shell({
            "layer": "docker_ephemeral",
            "tool_name": "docker_run",
            "tool_scope": "mock_ephemeral",
            "argv": command,
            "image": image,
            "exit_code": rc,
            "timed_out": timed_out,
            "duration_ms": round((time.perf_counter() - t0) * 1000.0, 2),
            "stdout": out[:32768],
            "stderr": err[:32768],
        })
    finally:
        info["teardown_disarm"] = _disarm_on_teardown(base_url, steering_token)
        info["elapsed_sec"] = round(time.perf_counter() - t0, 3)
        sess.write_sandbox_manifest(info)
        sess.close()

    return info


def main() -> int:
    ap = argparse.ArgumentParser(description="Hardened Ephemeral Stage 1 (Docker) & Stage 2 (APFS CoW + Seatbelt) Runner")
    ap.add_argument("--stage", choices=["stage1", "stage2"], required=True)
    ap.add_argument("--target-dir", help="Source project directory (required for stage2; optional :ro mount for stage1)")
    ap.add_argument("--session-id", default=None)
    ap.add_argument("--image", default="python:3.12-slim")
    ap.add_argument("--broker-port", type=int, default=None, help="Optional single localhost shadow-wire-proxy port (NEVER :18440/:18441/:18449)")
    ap.add_argument("--tmutil-snapshot", action="store_true")
    ap.add_argument("--tap-sse", action="store_true")
    ap.add_argument("--base-url", default="http://127.0.0.1:18449")
    ap.add_argument("--timeout", type=int, default=600)
    ap.add_argument("cmd", nargs=argparse.REMAINDER, help="Command after --")
    args = ap.parse_args()

    cmd = args.cmd
    if cmd and cmd[0] == "--":
        cmd = cmd[1:]
    if not cmd:
        print("ERROR: provide command after --", file=sys.stderr)
        return 2

    if args.stage == "stage2":
        if not args.target_dir:
            print("ERROR: --target-dir is required for stage2", file=sys.stderr)
            return 2
        res = run_stage2_narrow_sandbox(
            Path(args.target_dir), cmd,
            session_id=args.session_id,
            broker_port=args.broker_port,
            with_tmutil_snapshot=args.tmutil_snapshot,
            tap_sse=args.tap_sse,
            base_url=args.base_url,
            timeout_s=args.timeout,
        )
    else:
        res = run_stage1_docker_ephemeral(
            cmd,
            image=args.image,
            ro_mount=Path(args.target_dir) if args.target_dir else None,
            session_id=args.session_id,
            tap_sse=args.tap_sse,
            base_url=args.base_url,
            timeout_s=args.timeout,
        )

    print(json.dumps(res, indent=2))
    return int(res.get("exit_code", 0))


if __name__ == "__main__":
    raise SystemExit(main())
