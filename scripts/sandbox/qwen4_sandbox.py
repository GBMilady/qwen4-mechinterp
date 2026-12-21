#!/usr/bin/env python3
"""Ephemeral Host Sandboxing & APFS CoW / Snapshot Wrapper for Qwen4-Cyber (Round 2 Hardened).

Round 2 Security Hardening (Claude Opus 5.5 P0-6/P0-7/P0-8/P1-8/P1-9 + SubQ P0-C/P1-7):
  - Stage 2 Seatbelt switched from denylist to DEFAULT-DENY READS:
      * Only OS system binaries/libraries + the single ephemeral CoW project dir + isolated per-session
        tmp dir + `/dev/{null,zero,random,urandom,fd}` are readable.
      * ZERO access to `/Users/kirtaner` (no `Kiroku`, `Kiroku-Backups`, `opencode.db`, `.gemini`,
        `.hermes`, `.grok`, `Exodus`, `Ledger`, `SignalOld.db`, `Documents`, `.ssh`, `.t3`, etc.),
        ZERO access to `/Volumes/LaCie` archives, ZERO access to other `/dev/ttys*` terminals!
      * `HOME` remapped to isolated `sandbox_tmp_dir` and `sysctl-read` restricted strictly to safe
        hardware/OS info keys (NO `kern.procargs2` — cannot read other processes' `ps eww` env vars!).
      * Rejects forbidden `--broker-port` values (18440, 18441, 18449) fail-closed.
      * Strips `consent/` and `logs/` if cloning `qwen4-mechinterp` itself.
  - Pure-Python SHA-256 + unified diff (zero host `git` execution on untrusted repos).
  - Stage 1 Docker uses explicit container name + `docker rm -f` on timeout, resource limits
    (`--memory=1g --pids-limit=128 --cpus=2`), and wraps commands via mounted `shell_shadow_shim.sh`.
  - Teardown reads steering token from `QWEN4_STEERING_TOKEN_FILE` (0600) and always disarms.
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
import time
import urllib.request
from pathlib import Path
from typing import Any

REPO_ROOT = Path("/Volumes/External NVMe/Development/qwen4-mechinterp")
sys.path.insert(0, str(REPO_ROOT / "scripts/shadow"))
from blackbox_archiver import BlackBoxSession  # noqa: E402

SANDBOX_BASE = Path("/Volumes/External NVMe/Sandboxes")
SHIM_PATH = REPO_ROOT / "scripts/shadow/shell_shadow_shim.sh"
FORBIDDEN_BROKER_PORTS = {18440, 18441, 18449}

# Minimal read-only OS/runtime paths required for Python/Node/Rust/CLI tools inside default-deny Seatbelt
# (Opus Round 3 P0-7: NEVER allow broad /opt/homebrew or /private/etc — excludes /opt/homebrew/{var,etc} DBs!)
SYSTEM_READ_ALLOW_SUBPATHS = [
    "/usr",
    "/bin",
    "/sbin",
    "/System",
    "/Library/Frameworks",
    "/Library/Developer",
    "/Library/Apple",
    "/Applications/Xcode.app/Contents/Developer",
    "/opt/homebrew/bin",
    "/opt/homebrew/lib",
    "/opt/homebrew/Cellar",
    "/opt/homebrew/opt",
    "/opt/homebrew/Frameworks",
    "/opt/homebrew/share",
    "/private/etc/ssl",
    "/private/var/db/timezone",
    "/private/var/select",
    "/dev/fd",
]

SYSTEM_READ_ALLOW_LITERALS = [
    "/dev/null",
    "/dev/zero",
    "/dev/random",
    "/dev/urandom",
    "/dev/tty",
    "/dev/stdout",
    "/dev/stderr",
    "/private/etc/localtime",
    "/private/etc/hosts",
    "/private/etc/resolv.conf",
    "/private/etc/protocols",
    "/private/etc/services",
]


def _sb_escape(p: str) -> str:
    return p.replace("\\", "\\\\").replace('"', '\\"')


def _clean_sandbox_env(sandbox_home: Path, extra: dict[str, str]) -> dict[str, str]:
    """Minimal clean env with remapped HOME — NEVER inherit parent secrets or real HOME."""
    base = {
        "PATH": "/opt/homebrew/bin:/usr/local/bin:/usr/bin:/bin:/usr/sbin:/sbin",
        "HOME": str(sandbox_home),
        "TMPDIR": str(sandbox_home),
        "USER": "qwen-sandbox",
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
    """Build DEFAULT-DENY Stage 2 macOS Seatbelt profile (zero host home/wallet/memory/procargs access)."""
    if broker_port is not None and broker_port in FORBIDDEN_BROKER_PORTS:
        raise ValueError(f"Forbidden --broker-port {broker_port}: sandbox may NEVER connect directly to raw engine ports {sorted(FORBIDDEN_BROKER_PORTS)}.")

    allow_subpaths = "\n".join(f'  (subpath "{_sb_escape(p)}")' for p in SYSTEM_READ_ALLOW_SUBPATHS)
    allow_literals = "\n".join(f'  (literal "{_sb_escape(p)}")' for p in SYSTEM_READ_ALLOW_LITERALS)

    if broker_port is not None and broker_port > 0:
        net_rule = (
            '(deny network*)\n'
            f'(allow network-outbound (remote ip "localhost:{broker_port}"))\n'
        )
    else:
        net_rule = '(deny network*)\n'

    return f""";; Qwen4-Cyber Stage 2 (narrow_sandbox) DEFAULT-DENY Seatbelt Profile — Strictly Ephemeral
(version 1)
(deny default)
(import "system.sb")

;; Process execution & self-only signaling; block kern.proc* sysctls so ps/sysctl cannot read other process env!
(allow process-exec process-fork file-map-executable file-ioctl)
(allow signal (target self))
(deny sysctl-read (sysctl-name-prefix "kern.proc"))
(deny process-info*)
(allow process-info* (target self))

;; Minimal path stat metadata for path resolution (no reading private directory contents!)
(allow file-read-metadata)

;; DEFAULT-DENY READS: allow ONLY OS runtimes/libs + this single CoW dir + isolated tmp + shim
(allow file-read*
{allow_subpaths}
{allow_literals}
  (subpath "{_sb_escape(str(cow_dir))}")
  (subpath "{_sb_escape(str(sandbox_tmp_dir))}")
  (literal "{_sb_escape(str(SHIM_PATH))}")
)

;; Belt-and-suspenders explicit deny on host home, Homebrew DBs/configs, LaCie archives, .env, private keys & docker.sock
(deny file-read* file-read-metadata
  (subpath "/Users")
  (subpath "/System/Volumes/Data/Users")
  (subpath "/opt/homebrew/var")
  (subpath "/opt/homebrew/etc")
  (subpath "/System/Volumes/Data/opt/homebrew/var")
  (subpath "/System/Volumes/Data/opt/homebrew/etc")
)
(deny file-read-data
  (subpath "/Volumes/LaCie")
)
(deny file-read*
  (regex #"/\\.env($|\\.)")
  (regex #"/id_(rsa|ed25519|ecdsa)($|\\.)")
  (regex #"/docker\\.sock$")
)

;; Writes DENIED globally EXCEPT this single ephemeral CoW dir + per-session tmp + shadow log + stdio
;; (NO /dev/ttys* wildcard — cannot write to other terminals!)
(deny file-write*)
(allow file-write*
  (subpath "{_sb_escape(str(cow_dir))}")
  (subpath "{_sb_escape(str(sandbox_tmp_dir))}")
  (literal "{_sb_escape(str(shadow_log_file))}")
  (subpath "/dev/fd")
  (literal "/dev/null")
  (literal "/dev/tty")
  (literal "/dev/stdout")
  (literal "/dev/stderr")
)

;; Network: ZERO Unix sockets, ZERO arbitrary localhost; optional validated shadow-proxy port only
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


def _load_teardown_token() -> str:
    tf = os.environ.get("QWEN4_STEERING_TOKEN_FILE", "").strip()
    if tf:
        try:
            tok = Path(tf).read_text(encoding="utf-8").strip()
            if tok:
                return tok
        except Exception:
            pass
    return os.environ.get("QWEN4_STEERING_TOKEN", "").strip()


def _disarm_on_teardown(base_url: str, steering_token: str) -> dict[str, Any]:
    if not steering_token:
        return {"attempted": False, "note": "No steering token configured (unsteered run)."}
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
    if broker_port is not None and broker_port in FORBIDDEN_BROKER_PORTS:
        raise ValueError(f"Forbidden --broker-port {broker_port}; must not point directly at engine ports {sorted(FORBIDDEN_BROKER_PORTS)}.")

    sess = BlackBoxSession(session_id=session_id, base_url=base_url)
    SANDBOX_BASE.mkdir(parents=True, exist_ok=True)
    unique_suffix = f"{sess.session_id}-{os.getpid()}-{int(time.time() * 1000) % 100000}"
    cow_dir = SANDBOX_BASE / f"qwen-{unique_suffix}"
    sandbox_tmp_dir = SANDBOX_BASE / f"tmp-{unique_suffix}"
    snap_ts: str | None = None
    t0 = time.perf_counter()
    steering_token = _load_teardown_token()

    if tap_sse:
        sess.start_neural_telemetry_tap()

    result_info: dict[str, Any] = {
        "stage": "stage2_narrow_sandbox",
        "tool_scope": "narrow_sandbox",
        "read_policy": "default_deny_allowlist",
        "source_dir": str(target_dir),
        "cow_dir": str(cow_dir),
        "archive_dir": str(sess.dir),
        "storage_tier": sess.storage_tier,
        "broker_port": broker_port,
        "unix_sockets_allowed": False,
        "procargs_sysctl_blocked": True,
    }

    try:
        if cow_dir.exists():
            raise FileExistsError(f"Refusing to clobber pre-existing sandbox dir: {cow_dir}")
        sandbox_tmp_dir.mkdir(mode=0o700, parents=True, exist_ok=False)

        if with_tmutil_snapshot:
            snap_ts = create_tmutil_snapshot()
            result_info["tmutil_snapshot_created"] = snap_ts

        # Instant 0-byte APFS CoW clone on /Volumes/External NVMe (graceful cp -R fallback if cross-volume)
        t_cow0 = time.perf_counter()
        cp_proc = subprocess.run(["cp", "-cR", str(target_dir), str(cow_dir)], capture_output=True, text=True, check=False)
        if cp_proc.returncode != 0:
            if cow_dir.exists():
                shutil.rmtree(cow_dir, ignore_errors=True)
            subprocess.run(["cp", "-R", str(target_dir), str(cow_dir)], check=True)
        # Strip sensitive mechinterp dirs if cloning the mechinterp repo itself (Opus P1-9)
        for sensitive_sub in ("consent", "logs", "results/phase1_v1_m3pro/steering_ggufs"):
            sp = cow_dir / sensitive_sub
            if sp.exists():
                shutil.rmtree(sp, ignore_errors=True)
        result_info["cow_clone_ms"] = round((time.perf_counter() - t_cow0) * 1000.0, 2)

        before_inv = _snapshot_tree(cow_dir)
        shadow_log_file = sess.dir / "tool_shell_shadow.jsonl"
        shadow_log_file.touch(exist_ok=True)

        profile_txt = build_seatbelt_profile(cow_dir, sandbox_tmp_dir, shadow_log_file, broker_port=broker_port)
        sb_file = sandbox_tmp_dir / "stage2.sb"
        sb_file.write_text(profile_txt, encoding="utf-8")

        env = _clean_sandbox_env(sandbox_tmp_dir, {
            "QWEN4_TOOL_SCOPE": "narrow_sandbox",
            "QWEN4_SANDBOX_DIR": str(cow_dir),
            "QWEN4_SESSION_ID": sess.session_id,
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
    """Run command inside a resource-capped Stage 1 Docker container with automatic shadow-shim wrap & rm -f on timeout."""
    sess = BlackBoxSession(session_id=session_id, base_url=base_url)
    t0 = time.perf_counter()
    steering_token = _load_teardown_token()
    cname = f"qwen4-s1-{os.getpid()}-{int(time.time() * 1000) % 100000}"
    if tap_sse:
        sess.start_neural_telemetry_tap()

    info: dict[str, Any] = {
        "stage": "stage1_mock_ephemeral_docker",
        "tool_scope": "mock_ephemeral",
        "container_name": cname,
        "image": image,
        "ro_mount": str(ro_mount) if ro_mount else None,
        "archive_dir": str(sess.dir),
        "storage_tier": sess.storage_tier,
        "mcp_architecture": "host_side_mcp_via_launch_steered_lab_18449 (container --network=none; blast radius = 0)",
    }
    try:
        shadow_log_file = sess.dir / "tool_shell_shadow.jsonl"
        shadow_log_file.touch(exist_ok=True)
        # Always invoke commands through the mounted shell_shadow_shim.sh unless caller already did
        wrapped_cmd = command if (command and command[0] == "/mnt/shim/shell_shadow_shim.sh") else (["/mnt/shim/shell_shadow_shim.sh", "--"] + command)
        dcmd = [
            "docker", "run", "--rm",
            "--name", cname,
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
            "-e", "QWEN4_SHADOW_LOG=/mnt/shadow/tool_shell_shadow.jsonl",
            "-v", f"{SHIM_PATH}:/mnt/shim/shell_shadow_shim.sh:ro",
            "-v", f"{shadow_log_file}:/mnt/shadow/tool_shell_shadow.jsonl:rw",
        ]
        if ro_mount and ro_mount.is_dir():
            dcmd += ["-v", f"{ro_mount}:/mnt/project:ro"]
        dcmd.append(image)
        dcmd += wrapped_cmd

        rc, out, err, timed_out = _run_with_pgroup_timeout(dcmd, cwd=None, env=os.environ.copy(), timeout_s=timeout_s)
        if timed_out:
            # Ensure actual container is killed on timeout, not just the docker CLI client (Opus P1-8)!
            subprocess.run(["docker", "rm", "-f", cname], check=False, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL, timeout=15)
        info["exit_code"] = rc
        info["timed_out"] = timed_out
        info["stdout_preview"] = out[:4096]
        info["stderr_preview"] = err[:4096]
    finally:
        info["teardown_disarm"] = _disarm_on_teardown(base_url, steering_token)
        info["elapsed_sec"] = round(time.perf_counter() - t0, 3)
        sess.write_sandbox_manifest(info)
        sess.close()

    return info


def main() -> int:
    ap = argparse.ArgumentParser(description="Hardened Ephemeral Stage 1 (Docker) & Stage 2 (Default-Deny Seatbelt + APFS CoW) Runner")
    ap.add_argument("--stage", choices=["stage1", "stage2"], required=True)
    ap.add_argument("--target-dir", help="Source project directory (required for stage2; optional :ro mount for stage1)")
    ap.add_argument("--session-id", default=None)
    ap.add_argument("--image", default="python:3.12-slim")
    ap.add_argument("--broker-port", type=int, default=None, help="Optional single localhost shadow-wire-proxy port (rejects 18440/18441/18449)")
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
