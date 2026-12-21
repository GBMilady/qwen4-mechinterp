#!/usr/bin/env python3
"""Turnkey Host-Orchestrated Steered Lab Launcher for Isolated Single-Slot :18449 (Round 2 Opus P0-5/SubQ P0-B).

Wires every required safety boundary together and refuses to boot if any prerequisite is missing:
  1. Verifies consent_receipt_v4.json has `opt_in: true` & `agent_id: "qwen"` (refuses DRAFT receipts!).
  2. Enforces fail-closed `pgrep -x llama-server` single-UMA exclusivity (zero conflict with prod :18441).
  3. Generates 0600 `LLAMA_STEERING_TOKEN_FILE` (never puts steering token in env!) + 0600
     `QWEN4_LAUNCHER_ATTEST_FILE` attesting `tool_scope`, `session_id`, and `kiroku_guard_enabled=true`.
  4. Boots isolated single-slot (-np 1) Patch 0074f `llama-server` on 127.0.0.1:18449 with pinned
     `LLAMA_STEERING_RECEIPT_SHA256`, `LLAMA_STEERING_DIR`, and `LLAMA_STEERING_TOKEN_FILE`.
  5. Starts hardened `shadow_wire_proxy.py` on 127.0.0.1:18450 -> :18449 (normalized route allowlist,
     authenticated /shadow/{status,stream} for Qwen4-Scope, exFAT LaCie archival).
  6. Generates an ephemeral lab-only `opencode.lab.jsonc` running BOTH `qwen4-self` MCP AND
     `kiroku_steered_guard.py` on the HOST side (outside Stage 1/2 sandboxes!) so:
       - Sandboxed tools can never steal steering tokens or break `disarm`/`step_down`
       - Raw unguarded Kiroku is NEVER exposed during a steered lab session
       - All model completions flow through `:18450` (normalized proxy + shadow wire capture)
  7. On exit (`finally:`): unconditionally disarms/revokes :18449, terminates proxy & :18449,
     deletes 0600 token/attestation/temp config files, leaving 0 stray processes.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import secrets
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
LLAMA_BIN = Path("/Volumes/External NVMe/Models/llama.cpp/build/bin/llama-server")
MODEL_PATH = Path("/Volumes/External NVMe/Models/Qwen4-35B-A3B-Cyber-Q4_K_M.gguf")
BASIS_PATH = REPO_ROOT / "results/phase1_v1_m3pro/telemetry_basis.bin"
STEER_DIR = REPO_ROOT / "results/phase1_v1_m3pro/steering_ggufs"
RECEIPT_V4 = REPO_ROOT / "consent/phase2_qwen_consent_receipt_v4.json"
MCP_OPTION_B = REPO_ROOT / "mcp/qwen4_option_b_mcp.py"
MCP_KIROKU_GUARD = REPO_ROOT / "mcp/kiroku_steered_guard.py"
SHADOW_PROXY = REPO_ROOT / "scripts/shadow/shadow_wire_proxy.py"


def _assert_no_running_llama_server() -> None:
    proc = subprocess.run(["pgrep", "-x", "llama-server"], capture_output=True, text=True, check=False)
    if proc.returncode == 0 and proc.stdout.strip():
        pids = proc.stdout.strip().replace("\n", ", ")
        raise RuntimeError(f"Fail-closed UMA guard: llama-server already running (PIDs: {pids}). Sleep prod cleanly first!")


def validate_receipt_v4(receipt_path: Path, allow_draft: bool = False) -> tuple[dict[str, Any], str]:
    if not receipt_path.is_file():
        raise FileNotFoundError(f"Consent receipt missing: {receipt_path}")
    raw = receipt_path.read_bytes()
    sha = hashlib.sha256(raw).hexdigest()
    doc = json.loads(raw.decode("utf-8"))
    if doc.get("agent_id") != "qwen":
        raise ValueError("Consent receipt must have agent_id == 'qwen'.")
    if not allow_draft and not bool(doc.get("opt_in", False)):
        raise PermissionError(
            f"Refusing to launch steered lab session: {receipt_path.name} has opt_in=false ({doc.get('status')}). "
            "Obtain Qwen4-Cyber's unsteered consent first!"
        )
    return doc, sha


def build_lab_opencode_config(
    proxy_port: int,
    engine_port: int,
    token_file: Path,
    attest_file: Path,
    marker_file: Path,
    session_archive_dir: str,
    tool_scope: str,
    human_present: bool,
    calibration_open: bool,
    allow_tier_b: bool,
) -> dict[str, Any]:
    """Generate ephemeral host-side OpenCode lab config (host MCP + Kiroku provenance guard + :18450 wire proxy)."""
    return {
        "$schema": "https://opencode.ai/config.json",
        "provider": {
            "qwen4-lab": {
                "npm": "@ai-sdk/openai-compatible",
                "name": "Qwen4-Cyber Isolated Lab (:18450 -> :18449)",
                "options": {
                    "baseURL": f"http://127.0.0.1:{proxy_port}/v1",
                    "apiKey": "local-lab-proxy",
                },
                "models": {
                    "qwen4-cyber-lab": {
                        "name": "Qwen4-35B-A3B-Cyber (Isolated Lab -np 1)",
                        "limit": {"context": 32768, "output": 8192},
                    }
                },
            }
        },
        "mcp": {
            "servers": {
                "qwen4-self": {
                    "type": "local",
                    "command": ["python3", str(MCP_OPTION_B)],
                    "environment": {
                        "QWEN4_ENGINE_URL": f"http://127.0.0.1:{engine_port}",
                        "QWEN4_STEERING_TOKEN_FILE": str(token_file),
                        "QWEN4_LAUNCHER_ATTEST_FILE": str(attest_file),
                        "QWEN4_SESSION_ARCHIVE_DIR": session_archive_dir,
                        "QWEN4_TOOL_SCOPE": tool_scope,
                        "QWEN4_HOST_UNRESTRICTED_TOOLS": "0",
                        "QWEN4_HUMAN_PRESENT": "1" if human_present else "0",
                        "QWEN4_CALIBRATION_OPEN": "1" if calibration_open else "0",
                        "QWEN4_ALLOW_TIER_B": "1" if allow_tier_b else "0",
                    },
                },
                "kiroku": {
                    "type": "local",
                    "command": ["python3", str(MCP_KIROKU_GUARD)],
                    "environment": {
                        "QWEN4_ENGINE_URL": f"http://127.0.0.1:{engine_port}",
                        "QWEN4_STEERED_MARKER_FILE": str(marker_file),
                        "QWEN4_CLEAN_STEERING_EPOCH": "0",
                    },
                },
            }
        },
    }


def _write_secret_file(path: Path, text: str) -> None:
    fd = os.open(str(path), os.O_WRONLY | os.O_CREAT | os.O_TRUNC, 0o600)
    with os.fdopen(fd, "w", encoding="utf-8") as f:
        f.write(text)


def main() -> int:
    ap = argparse.ArgumentParser(description="Turnkey Isolated Single-Slot :18449 Steered Lab Launcher")
    ap.add_argument("--stage", choices=["stage1", "stage2"], default="stage1")
    ap.add_argument("--receipt", default=str(RECEIPT_V4))
    ap.add_argument("--session-id", default=None)
    ap.add_argument("--engine-port", type=int, default=18449)
    ap.add_argument("--proxy-port", type=int, default=18450)
    ap.add_argument("--human-present", action="store_true")
    ap.add_argument("--calibration-open", action="store_true")
    ap.add_argument("--allow-tier-b", action="store_true")
    ap.add_argument("--dry-run-config", action="store_true", help="Validate wiring & print generated lab config without booting llama-server")
    args = ap.parse_args()

    tool_scope = "mock_ephemeral" if args.stage == "stage1" else "narrow_sandbox"
    receipt_path = Path(args.receipt)
    doc, rcpt_sha = validate_receipt_v4(receipt_path, allow_draft=args.dry_run_config)

    for req_bin in (LLAMA_BIN, MCP_OPTION_B, MCP_KIROKU_GUARD, SHADOW_PROXY, BASIS_PATH):
        if not req_bin.exists():
            raise FileNotFoundError(f"Required lab component missing: {req_bin}")

    session_id = args.session_id or f"lab-{args.stage}-{int(time.time())}"
    runtime_dir = Path(tempfile.mkdtemp(prefix="qwen4_lab_runtime_"))
    os.chmod(runtime_dir, 0o700)
    token_file = runtime_dir / "steering.token"
    attest_file = runtime_dir / "launcher_attest.json"
    marker_file = runtime_dir / "steered_marker.json"
    oc_cfg_file = runtime_dir / "opencode.lab.jsonc"

    steer_token = secrets.token_hex(32)
    _write_secret_file(token_file, steer_token + "\n")
    _write_secret_file(attest_file, json.dumps({
        "attested_by": "launch_steered_lab_18449",
        "session_id": session_id,
        "stage": args.stage,
        "tool_scope": tool_scope,
        "receipt_sha256": rcpt_sha,
        "kiroku_guard_enabled": True,
        "pid": os.getpid(),
    }, indent=2) + "\n")

    cfg = build_lab_opencode_config(
        proxy_port=args.proxy_port,
        engine_port=args.engine_port,
        token_file=token_file,
        attest_file=attest_file,
        marker_file=marker_file,
        session_archive_dir="",
        tool_scope=tool_scope,
        human_present=args.human_present,
        calibration_open=args.calibration_open,
        allow_tier_b=args.allow_tier_b,
    )
    _write_secret_file(oc_cfg_file, json.dumps(cfg, indent=2) + "\n")

    if args.dry_run_config:
        print(json.dumps({
            "dry_run": True,
            "receipt_opt_in": bool(doc.get("opt_in", False)),
            "receipt_sha256": rcpt_sha,
            "tool_scope": tool_scope,
            "token_file_mode": oct(token_file.stat().st_mode & 0o777),
            "opencode_lab_config": cfg,
        }, indent=2))
        shutil.rmtree(runtime_dir, ignore_errors=True)
        return 0

    _assert_no_running_llama_server()

    srv_proc: subprocess.Popen[str] | None = None
    prx_proc: subprocess.Popen[str] | None = None
    srv_log = (REPO_ROOT / "logs" / f"{session_id}_engine.log").open("w", encoding="utf-8")
    try:
        # 1) Boot isolated single-slot Patch 0074f engine on :18449 (token via 0600 FILE, NOT env!)
        eng_env = os.environ.copy()
        eng_env.pop("LLAMA_STEERING_TOKEN", None)
        eng_env.update({
            "LLAMA_TELEMETRY_BASIS": str(BASIS_PATH),
            "LLAMA_STEERING_ENABLE": "1",
            "LLAMA_STEERING_TOKEN_FILE": str(token_file),
            "LLAMA_STEERING_DIR": str(STEER_DIR),
            "LLAMA_STEERING_CONSENT_FILE": str(receipt_path),
            "LLAMA_STEERING_RECEIPT_SHA256": rcpt_sha,
            "LLAMA_STEERING_AUDIT_LOG": str(REPO_ROOT / "logs" / f"{session_id}_engine_audit.jsonl"),
        })
        srv_proc = subprocess.Popen(
            [
                str(LLAMA_BIN),
                "-m", str(MODEL_PATH),
                "--host", "127.0.0.1",
                "--port", str(args.engine_port),
                "-c", "16384",
                "-np", "1",
                "-ngl", "99",
                "-fa", "on",
                "--no-warmup",
            ],
            env=eng_env,
            stdout=srv_log,
            stderr=subprocess.STDOUT,
            text=True,
        )
        for _ in range(240):
            if srv_proc.poll() is not None:
                raise RuntimeError(f"Lab llama-server exited early rc={srv_proc.returncode}")
            try:
                with urllib.request.urlopen(f"http://127.0.0.1:{args.engine_port}/health", timeout=2.0) as r:
                    if r.status == 200:
                        break
            except Exception:
                pass
            time.sleep(0.5)
        else:
            raise RuntimeError("Lab llama-server failed to become ready in 120s")

        # 2) Boot hardened normalized shadow wire proxy on :18450 -> :18449
        prx_proc = subprocess.Popen(
            [
                sys.executable, str(SHADOW_PROXY),
                "--listen-port", str(args.proxy_port),
                "--upstream", f"http://127.0.0.1:{args.engine_port}",
                "--session-id", session_id,
            ],
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            text=True,
        )
        assert prx_proc.stdout is not None
        banner = json.loads(prx_proc.stdout.readline().strip())
        archive_dir = banner["archive_dir"]

        # Rewrite opencode.lab.jsonc with exact session archive_dir
        cfg["mcp"]["servers"]["qwen4-self"]["environment"]["QWEN4_SESSION_ARCHIVE_DIR"] = archive_dir
        _write_secret_file(oc_cfg_file, json.dumps(cfg, indent=2) + "\n")

        print(json.dumps({
            "status": "lab_ready",
            "session_id": session_id,
            "stage": args.stage,
            "tool_scope": tool_scope,
            "engine_url": f"http://127.0.0.1:{args.engine_port}",
            "proxy_url": f"http://127.0.0.1:{args.proxy_port}",
            "archive_dir": archive_dir,
            "opencode_lab_config_path": str(oc_cfg_file),
            "receipt_sha256": rcpt_sha,
            "note": "Press Ctrl-C to cleanly disarm, archive, and shut down the isolated lab session.",
        }, indent=2), flush=True)

        def _on_sig(_s: int, _f: Any) -> None:
            raise KeyboardInterrupt()
        signal.signal(signal.SIGTERM, _on_sig)
        while True:
            time.sleep(1.0)
            if srv_proc.poll() is not None or prx_proc.poll() is not None:
                break
    except KeyboardInterrupt:
        pass
    finally:
        # Unconditional disarm + shutdown + zero-footprint cleanup
        try:
            req = urllib.request.Request(
                f"http://127.0.0.1:{args.engine_port}/steering-vector",
                data=json.dumps({"active": False, "revoke_lease": True}).encode("utf-8"),
                headers={"Content-Type": "application/json", "X-Steering-Token": steer_token},
                method="POST",
            )
            urllib.request.urlopen(req, timeout=3.0).close()
        except Exception:
            pass
        for p in (prx_proc, srv_proc):
            if p is not None and p.poll() is None:
                p.terminate()
                try:
                    p.wait(timeout=10)
                except Exception:
                    p.kill()
        srv_log.close()
        shutil.rmtree(runtime_dir, ignore_errors=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
