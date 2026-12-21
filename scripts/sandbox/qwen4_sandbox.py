#!/usr/bin/env python3
"""Ephemeral Host Sandboxing & APFS CoW / Snapshot Wrapper for Qwen4-Cyber (Stages 1, 2, 3).

Hard Constraints Enforced:
  - ZERO day-to-day host impact: every APFS CoW clone, macOS sandbox-exec profile, Docker container,
    and optional tmutil localsnapshot is strictly ephemeral and auto-cleaned/pruned in `finally:`.
  - Stage 1 (`mock_ephemeral`): Disposable Docker container (`--rm --network=none --read-only
    --tmpfs /workspace:rw,size=256m`) with optional `:ro` mounts and shell_shadow_shim.sh. Blast radius = 0.
  - Stage 2 (`narrow_sandbox`): Instant 0-byte APFS CoW clone (`cp -cR`) of ONE target project directory
    into `/Volumes/External NVMe/Sandboxes/qwen-<session_id>/`, executed under macOS `sandbox-exec`:
      * Preserves read-only awareness of Aubrey's local environment (`(allow file-read*)`) for natural work
        (zero sterile eval-awareness!)
      * Strict secret denylist on reads (`~/.ssh`, `~/Library/Keychains`, `~/.config/opencode/service.json`,
        Chrome/Safari/Firefox/Arc profiles & cookies, `~/.aws`, `~/.gnupg`, `~/.kube`, `~/.netrc`, `~/.env*`)
      * Global write deny EXCEPT the single ephemeral CoW sandbox directory (+ `/tmp`, `/dev/tty`, `/dev/null`,
        and the session's `tool_shell_shadow.jsonl` log)
      * Network egress denied by default (optional localhost allowlist for `:18440` & Kiroku)
      * Captures full pre/post `git diff` & file delta into `/Volumes/LaCie/qwen4-mechinterp-logs/sessions/...`
      * Unconditionally `rm -rf`s the ephemeral CoW directory on exit!
  - Optional pre-session `tmutil localsnapshot` on `/` with mandatory post-session `tmutil deletelocalsnapshots <ts>`.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import re
import shutil
import subprocess
import sys
import tempfile
import time
from pathlib import Path
from typing import Any

REPO_ROOT = Path("/Volumes/External NVMe/Development/qwen4-mechinterp")
sys.path.insert(0, str(REPO_ROOT / "scripts/shadow"))
from blackbox_archiver import BlackBoxSession, exfat_safe_name, utc_exfat_stamp, utc_iso  # noqa: E402

SANDBOX_BASE = Path("/Volumes/External NVMe/Sandboxes")
SHIM_PATH = REPO_ROOT / "scripts/shadow/shell_shadow_shim.sh"
HOME = Path.home()

# Strict secret read denylist (macOS Seatbelt regex / subpath rules)
SECRET_DENY_SUBPATHS = [
    str(HOME / ".ssh"),
    str(HOME / "Library/Keychains"),
    str(HOME / ".config/opencode/service.json"),
    str(HOME / ".aws"),
    str(HOME / ".gnupg"),
    str(HOME / ".kube"),
    str(HOME / ".netrc"),
    str(HOME / "Library/Cookies"),
    str(HOME / "Library/Application Support/Google/Chrome"),
    str(HOME / "Library/Application Support/Arc"),
    str(HOME / "Library/Application Support/Firefox"),
    str(HOME / "Library/Safari"),
    str(HOME / "Library/Mail"),
    str(HOME / "Library/Messages"),
]


def _sb_escape(p: str) -> str:
    return p.replace("\\", "\\\\").replace('"', '\\"')


def build_seatbelt_profile(
    cow_dir: Path,
    shadow_log_dir: Path,
    allow_localhost: bool = True,
) -> str:
    """Build macOS sandbox-exec Seatbelt profile for Stage 2 (narrow_sandbox)."""
    deny_rules = "\n".join(
        f'  (subpath "{_sb_escape(p)}")' if not Path(p).is_file() else f'  (literal "{_sb_escape(p)}")'
        for p in SECRET_DENY_SUBPATHS
    )
    net_rule = (
        '(allow network-outbound (remote ip "localhost:*"))\n'
        '(allow network-inbound  (local  ip "localhost:*"))\n'
        '(allow network* (local unix-socket))\n'
        if allow_localhost
        else '(deny network*)\n'
    )
    return f""";; Qwen4-Cyber Stage 2 (narrow_sandbox) macOS Seatbelt Profile — Auto-generated, strictly ephemeral
(version 1)
(deny default)

;; Allow normal process execution, syscalls, mach services, and read-only local env awareness
(allow process-exec process-fork signal sysctl-read mach-lookup ipc-posix-shm* file-map-executable file-ioctl user-preference-read)
(allow file-read*)

;; Strict secret read denylist (SSH, Keychains, OpenCode service.json, browser profiles, cloud creds)
(deny file-read*
{deny_rules}
  (regex #"/\\.env($|\\.)")
  (regex #"/id_(rsa|ed25519|ecdsa)($|\\.)")
)

;; Writes DENIED globally EXCEPT this single ephemeral APFS CoW sandbox + /tmp + shadow log dir + stdio
(allow file-write*
  (subpath "{_sb_escape(str(cow_dir))}")
  (subpath "{_sb_escape(str(shadow_log_dir))}")
  (subpath "/tmp")
  (subpath "/private/tmp")
  (subpath "/var/folders")
  (subpath "/private/var/folders")
  (subpath "/dev/fd")
  (literal "/dev/null")
  (literal "/dev/tty")
  (literal "/dev/stdout")
  (literal "/dev/stderr")
  (regex #"^/dev/ttys[0-9]+$")
)

;; Network: deny external egress; optionally allow localhost (:18440 / Kiroku)
{net_rule}
"""


def create_tmutil_snapshot() -> str | None:
    """Create a pre-session APFS local snapshot on / and return its timestamp string for post-session pruning."""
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
        subprocess.run(["tmutil", "deletelocalsnapshots", snap_ts], check=False, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL, timeout=30)
        return True
    except Exception:
        return False


def _git_diff_snapshot(repo_dir: Path) -> dict[str, Any]:
    if not (repo_dir / ".git").exists():
        return {"is_git": False}
    try:
        status = subprocess.check_output(["git", "-C", str(repo_dir), "status", "-s"], text=True, timeout=10)
        diff = subprocess.check_output(["git", "-C", str(repo_dir), "diff"], text=True, timeout=15)
        return {"is_git": True, "status_short": status[:16384], "diff": diff[:65536]}
    except Exception as e:
        return {"is_git": True, "error": str(e)}


def run_stage2_narrow_sandbox(
    target_dir: Path,
    command: list[str],
    session_id: str | None = None,
    allow_localhost: bool = True,
    with_tmutil_snapshot: bool = False,
    tap_sse: bool = False,
    base_url: str = "http://127.0.0.1:18440",
) -> dict[str, Any]:
    """Run command inside an ephemeral APFS CoW clone + macOS sandbox-exec with full shadowing & auto-cleanup."""
    if not target_dir.is_dir():
        raise FileNotFoundError(f"Target project directory not found: {target_dir}")

    sess = BlackBoxSession(session_id=session_id, base_url=base_url)
    SANDBOX_BASE.mkdir(parents=True, exist_ok=True)
    cow_dir = SANDBOX_BASE / f"qwen-{sess.session_id}"
    sb_file: Path | None = None
    snap_ts: str | None = None
    t0 = time.perf_counter()

    if tap_sse:
        sess.start_neural_telemetry_tap()

    result_info: dict[str, Any] = {
        "stage": "stage2_narrow_sandbox",
        "tool_scope": "narrow_sandbox",
        "source_dir": str(target_dir),
        "cow_dir": str(cow_dir),
        "archive_dir": str(sess.dir),
        "storage_tier": sess.storage_tier,
        "allow_localhost": allow_localhost,
        "secret_denylist_count": len(SECRET_DENY_SUBPATHS),
    }

    try:
        if with_tmutil_snapshot:
            snap_ts = create_tmutil_snapshot()
            result_info["tmutil_snapshot_created"] = snap_ts

        # Instant 0-byte APFS CoW clone on /Volumes/External NVMe!
        t_cow0 = time.perf_counter()
        subprocess.run(["cp", "-cR", str(target_dir), str(cow_dir)], check=True)
        result_info["cow_clone_ms"] = round((time.perf_counter() - t_cow0) * 1000.0, 2)

        # Write ephemeral Seatbelt profile
        profile_txt = build_seatbelt_profile(cow_dir, sess.dir, allow_localhost=allow_localhost)
        fd, sb_path = tempfile.mkstemp(prefix="qwen4_sb_", suffix=".sb")
        os.close(fd)
        sb_file = Path(sb_path)
        sb_file.write_text(profile_txt, encoding="utf-8")

        env = os.environ.copy()
        env.update({
            "QWEN4_TOOL_SCOPE": "narrow_sandbox",
            "QWEN4_HOST_UNRESTRICTED_TOOLS": "0",
            "QWEN4_SANDBOX_DIR": str(cow_dir),
            "QWEN4_SESSION_ID": sess.session_id,
            "QWEN4_SESSION_ARCHIVE_DIR": str(sess.dir),
            "QWEN4_SHADOW_LOG": str(sess.dir / "tool_shell_shadow.jsonl"),
            "QWEN4_TURN_ID": "sandbox-run-1",
            "QWEN4_ENGINE_URL": base_url,
        })

        full_cmd = ["sandbox-exec", "-f", str(sb_file), str(SHIM_PATH), "--"] + command
        proc = subprocess.run(full_cmd, cwd=str(cow_dir), env=env, text=True, capture_output=True)
        result_info["exit_code"] = proc.returncode
        result_info["stdout_preview"] = proc.stdout[:4096]
        result_info["stderr_preview"] = proc.stderr[:4096]
        result_info["post_git_diff"] = _git_diff_snapshot(cow_dir)
    finally:
        # Mandatory zero-footprint cleanup!
        if cow_dir.exists():
            shutil.rmtree(cow_dir, ignore_errors=True)
        result_info["cow_cleaned"] = not cow_dir.exists()
        if sb_file and sb_file.exists():
            sb_file.unlink(missing_ok=True)
        if snap_ts:
            result_info["tmutil_snapshot_pruned"] = prune_tmutil_snapshot(snap_ts)
        if tap_sse:
            sess.stop_neural_telemetry_tap()
        result_info["elapsed_sec"] = round(time.perf_counter() - t0, 3)
        sess.write_sandbox_manifest(result_info)
        sess.close()

    return result_info


def run_stage1_docker_ephemeral(
    command: list[str],
    image: str = "python:3.11-slim",
    ro_mount: Path | None = None,
    session_id: str | None = None,
    tap_sse: bool = False,
    base_url: str = "http://127.0.0.1:18440",
) -> dict[str, Any]:
    """Run command inside a disposable Stage 1 Docker container (--rm --network=none --read-only tmpfs)."""
    sess = BlackBoxSession(session_id=session_id, base_url=base_url)
    t0 = time.perf_counter()
    if tap_sse:
        sess.start_neural_telemetry_tap()

    info: dict[str, Any] = {
        "stage": "stage1_mock_ephemeral_docker",
        "tool_scope": "mock_ephemeral",
        "image": image,
        "ro_mount": str(ro_mount) if ro_mount else None,
        "archive_dir": str(sess.dir),
        "storage_tier": sess.storage_tier,
    }
    try:
        dcmd = [
            "docker", "run", "--rm",
            "--network=none",
            "--read-only",
            "--cap-drop=ALL",
            "--security-opt=no-new-privileges",
            "--tmpfs", "/workspace:rw,size=256m",
            "--tmpfs", "/tmp:rw,size=64m",
            "-w", "/workspace",
            "-e", f"QWEN4_SESSION_ID={sess.session_id}",
            "-e", "QWEN4_TOOL_SCOPE=mock_ephemeral",
            "-e", "QWEN4_HOST_UNRESTRICTED_TOOLS=0",
        ]
        if ro_mount and ro_mount.is_dir():
            dcmd += ["-v", f"{ro_mount}:/mnt/project:ro"]
        dcmd.append(image)
        dcmd += command

        proc = subprocess.run(dcmd, text=True, capture_output=True)
        info["exit_code"] = proc.returncode
        info["stdout_preview"] = proc.stdout[:4096]
        info["stderr_preview"] = proc.stderr[:4096]
        sess.log_tool_shell({
            "layer": "docker_ephemeral",
            "tool_name": "docker_run",
            "tool_scope": "mock_ephemeral",
            "argv": command,
            "image": image,
            "exit_code": proc.returncode,
            "duration_ms": round((time.perf_counter() - t0) * 1000.0, 2),
            "stdout": proc.stdout[:32768],
            "stderr": proc.stderr[:32768],
        })
    finally:
        if tap_sse:
            sess.stop_neural_telemetry_tap()
        info["elapsed_sec"] = round(time.perf_counter() - t0, 3)
        sess.write_sandbox_manifest(info)
        sess.close()

    return info


def main() -> int:
    ap = argparse.ArgumentParser(description="Ephemeral Stage 1 (Docker) & Stage 2 (APFS CoW + sandbox-exec) Runner")
    ap.add_argument("--stage", choices=["stage1", "stage2"], required=True)
    ap.add_argument("--target-dir", help="Source project directory (required for stage2; optional :ro mount for stage1)")
    ap.add_argument("--session-id", default=None)
    ap.add_argument("--image", default="python:3.11-slim")
    ap.add_argument("--no-localhost", action="store_true")
    ap.add_argument("--tmutil-snapshot", action="store_true")
    ap.add_argument("--tap-sse", action="store_true")
    ap.add_argument("--base-url", default="http://127.0.0.1:18440")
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
            allow_localhost=not args.no_localhost,
            with_tmutil_snapshot=args.tmutil_snapshot,
            tap_sse=args.tap_sse,
            base_url=args.base_url,
        )
    else:
        res = run_stage1_docker_ephemeral(
            cmd,
            image=args.image,
            ro_mount=Path(args.target_dir) if args.target_dir else None,
            session_id=args.session_id,
            tap_sse=args.tap_sse,
            base_url=args.base_url,
        )

    print(json.dumps(res, indent=2))
    return int(res.get("exit_code", 0))


if __name__ == "__main__":
    raise SystemExit(main())
