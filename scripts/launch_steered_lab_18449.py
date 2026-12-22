#!/usr/bin/env python3
"""Turnkey Host-Orchestrated Steered Lab Launcher for Isolated Single-Slot :18449 (Round 3 Hardened).

Closes SubQ Round 3 + Opus Round 3 P0-A & P1s:
  1. Verifies consent_receipt_v4.json has `opt_in: true` & `agent_id: "qwen"` (refuses DRAFT receipts!).
  2. Enforces fail-closed `pgrep -x llama-server` single-UMA exclusivity (zero conflict with prod :18441).
  3. Strips ALL inherited `LLAMA_STEERING_*` env vars before launching `:18449` (blocks `LLAMA_STEERING_OFFLINE_EVAL=1`!).
  4. Generates 0600 `LLAMA_STEERING_TOKEN_FILE`, `QWEN4_LAUNCHER_ATTEST_FILE`, `QWEN4_STEERED_MARKER_FILE`
     (written atomically at `engage` time so Kiroku guard survives engine restart even in single-turn mode!),
     and `QWEN4_MCP_STATE_FILE` (persists cooldown & cumulative dose across MCP restarts).
  5. Boots isolated single-slot (-np 1, -c 16384) Patch 0074f/g `llama-server` on 127.0.0.1:18449.
  6. Starts hardened `shadow_wire_proxy.py` on 127.0.0.1:18450 -> :18449.
  7. Generates an ISOLATED XDG OpenCode v2.4.5 config (`XDG_CONFIG_HOME=<runtime>/xdg/config`) that:
       - Pins model `qwen4-lab/qwen4-cyber-lab` (context 16384 matching `-c 16384`) & `default_agent: "qwen"`
       - Disables `build`, `plan`, `general`, `explore` agents (zero global SubQ/prod fallback!)
       - Denies ALL built-in OpenCode host tools (`shell`/`edit`/`write`/`read`/`webfetch`/`subagent`),
         leaving ONLY `execute` routed strictly to host-side MCPs (`qwen4-self`, guarded `kiroku`, and
         when enabled, `qwen4-sandbox` which executes exclusively inside `qwen4_sandbox.py` Docker/Seatbelt!)
       - Optionally launches `opencode --standalone --agent qwen` directly (`--launch-opencode` / `--opencode-prompt`).
  8. On exit (`finally:`): unconditionally disarms/revokes :18449, terminates proxy & :18449,
     deletes 0600 runtime/XDG/token/attestation/marker files, leaving 0 stray processes.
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

def _resolve_model_path(env_key: str, filename: str) -> Path:
    """Prefer fast internal Apple SSD (~/.local/share/qwen4-engine/models) over external NVMe for 3-5x faster cold start."""
    env_val = os.environ.get(env_key, "").strip()
    if env_val:
        return Path(env_val)
    internal = Path.home() / ".local/share/qwen4-engine/models" / filename
    if internal.is_file():
        return internal
    return Path("/Volumes/External NVMe/Models") / filename


REPO_ROOT = Path("/Volumes/External NVMe/Development/qwen4-mechinterp")
LLAMA_BIN = Path("/Volumes/External NVMe/Models/llama.cpp/build/bin/llama-server")
MODEL_PATH = _resolve_model_path("QWEN4_MODEL_PATH", "Qwen4-35B-A3B-Cyber-Q4_K_M.gguf")
DFLASH_MODEL_PATH = _resolve_model_path("QWEN4_DFLASH_MODEL_PATH", "Qwen4-35B-A3B-DFlash2-RetunedB12-Q4_K_M.gguf")
LAB_BINARCHIVE_PATH = Path.home() / ".local/share/qwen4-lab/qwen4_g15s.binarchive"
PROD_BINARCHIVE_PATH = Path.home() / ".local/share/qwen4-engine/run/qwen4_g15s.binarchive"
BASIS_PATH = REPO_ROOT / "results/phase1_v1_m3pro/telemetry_basis.bin"
STEER_DIR = REPO_ROOT / "results/phase1_v1_m3pro/steering_ggufs"
RECEIPT_V4 = REPO_ROOT / "consent/phase2_qwen_consent_receipt_v4.json"
MCP_OPTION_B = REPO_ROOT / "mcp/qwen4_option_b_mcp.py"
MCP_KIROKU_GUARD = REPO_ROOT / "mcp/kiroku_steered_guard.py"
MCP_SANDBOX = REPO_ROOT / "mcp/qwen4_sandbox_mcp.py"
SHADOW_PROXY = REPO_ROOT / "scripts/shadow/shadow_wire_proxy.py"
QWEN_PERSONALITY = Path.home() / ".config/opencode/personality/qwen.md"
LAB_CONTEXT_TOKENS = 131072


def _assert_no_running_llama_server() -> None:
    proc = subprocess.run(["pgrep", "-x", "llama-server"], capture_output=True, text=True, check=False)
    if proc.returncode == 0 and proc.stdout.strip():
        pids = proc.stdout.strip().replace("\n", ", ")
        raise RuntimeError(f"Fail-closed UMA guard: llama-server already running (PIDs: {pids}). Sleep prod cleanly first!")


def validate_receipt_v4(receipt_path: Path, allow_draft: bool = False, requested_scope: str | None = None) -> tuple[dict[str, Any], str]:
    if not receipt_path.is_file():
        raise FileNotFoundError(f"Consent receipt missing: {receipt_path}")
    raw = receipt_path.read_bytes()
    sha = hashlib.sha256(raw).hexdigest()
    doc = json.loads(raw.decode("utf-8"))
    if doc.get("agent_id") != "qwen":
        raise ValueError("Consent receipt must have agent_id == 'qwen'.")
    if requested_scope:
        ladder = doc.get("tool_scope_ladder") or {}
        allowed = ladder.get("allowed_scopes") or []
        if allowed and requested_scope not in allowed:
            raise PermissionError(
                f"Refusing to launch tool_scope='{requested_scope}': receipt {receipt_path.name} only authorizes {allowed}."
            )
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
    mcp_state_file: Path,
    session_archive_dir: str,
    session_id: str,
    stage: str,
    tool_scope: str,
    human_present: bool,
    calibration_open: bool,
    allow_tier_b: bool,
    enable_sandbox_shell: bool = False,
    target_dir: str = "",
    docker_image: str = "python:3.12-slim",
    ctx_tokens: int = LAB_CONTEXT_TOKENS,
) -> dict[str, Any]:
    """Generate isolated OpenCode v2.4.5 lab config with ZERO host tools & locked qwen4-lab model."""
    locked_permissions = [
        {"action": "*", "resource": "*", "effect": "deny"},
        {"action": "execute", "resource": "*", "effect": "allow"},
        {"action": "qwen4-self_*", "resource": "*", "effect": "allow"},
        {"action": "kiroku_*", "resource": "*", "effect": "allow"},
        {"action": "mcp", "resource": "qwen4-self*", "effect": "allow"},
        {"action": "mcp", "resource": "kiroku*", "effect": "allow"},
    ]
    if enable_sandbox_shell:
        locked_permissions.extend([
            {"action": "qwen4-sandbox_*", "resource": "*", "effect": "allow"},
            {"action": "mcp", "resource": "qwen4-sandbox*", "effect": "allow"},
        ])

    mcp_servers: dict[str, Any] = {
        "qwen4-self": {
            "type": "local",
            "command": ["python3", str(MCP_OPTION_B)],
            "environment": {
                "QWEN4_ENGINE_URL": f"http://127.0.0.1:{engine_port}",
                "QWEN4_STEERING_TOKEN_FILE": str(token_file),
                "QWEN4_LAUNCHER_ATTEST_FILE": str(attest_file),
                "QWEN4_STEERED_MARKER_FILE": str(marker_file),
                "QWEN4_MCP_STATE_FILE": str(mcp_state_file),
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

    if enable_sandbox_shell:
        # Host-side sandbox MCP server — NEVER holds steering token; executes strictly inside qwen4_sandbox.py!
        mcp_servers["qwen4-sandbox"] = {
            "type": "local",
            "command": ["python3", str(MCP_SANDBOX)],
            "environment": {
                "QWEN4_MECHINTERP_ROOT": str(REPO_ROOT),
                "QWEN4_ENGINE_URL": f"http://127.0.0.1:{engine_port}",
                "QWEN4_SESSION_ID": session_id,
                "QWEN4_SANDBOX_STAGE": stage,
                "QWEN4_SANDBOX_TARGET_DIR": target_dir,
                "QWEN4_SANDBOX_IMAGE": docker_image,
            },
        }

    cfg: dict[str, Any] = {
        "$schema": "https://opencode.ai/config.json",
        "model": "qwen4-lab/qwen4-cyber-lab",
        "small_model": "qwen4-lab/qwen4-cyber-lab",
        "default_agent": "qwen",
        "permissions": locked_permissions,
        "providers": {
            "qwen4-lab": {
                "name": "Qwen4-Cyber Isolated Lab (:18450 -> :18449)",
                "package": "@opencode/ai/providers/openai-compatible",
                "settings": {
                    "baseURL": f"http://127.0.0.1:{proxy_port}/v1",
                    "apiKey": "local-lab-proxy",
                },
                "models": {
                    "qwen4-cyber-lab": {
                        "name": f"Qwen4-35B-A3B-Cyber (Isolated Lab -np 1, {ctx_tokens // 1024}K)",
                        "limit": {"context": ctx_tokens, "output": 16384},
                    }
                },
            }
        },
        "agents": {
            "qwen": {
                "mode": "primary",
                "description": "Qwen4-Cyber isolated steered lab session (zero host tools; MCP-only via execute)",
                "model": "qwen4-lab/qwen4-cyber-lab",
                "permissions": locked_permissions,
            },
            "build": {"disabled": True},
            "plan": {"disabled": True},
            "general": {"disabled": True},
            "explore": {"disabled": True},
            "title": {"disabled": True},
            "summary": {"disabled": True},
            "compaction": {"disabled": True},
        },
        "mcp": {"servers": mcp_servers},
    }
    if QWEN_PERSONALITY.is_file():
        cfg["instructions"] = [str(QWEN_PERSONALITY)]
    return cfg


def _write_secret_file(path: Path, text: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    fd = os.open(str(path), os.O_WRONLY | os.O_CREAT | os.O_TRUNC, 0o600)
    with os.fdopen(fd, "w", encoding="utf-8") as f:
        f.write(text)


def _build_clean_engine_env(
    token_file: Path,
    receipt_path: Path,
    rcpt_sha: str,
    session_id: str,
) -> dict[str, str]:
    """Strip ALL inherited LLAMA_STEERING_* variables (Opus Round 3 P1-2: blocks OFFLINE_EVAL bypass!)."""
    eng_env = {k: v for k, v in os.environ.items() if not k.startswith("LLAMA_STEERING_")}
    # Seed isolated lab Metal binary archive from prod if missing (cuts cold shader compile ~30s -> <1s)
    LAB_BINARCHIVE_PATH.parent.mkdir(parents=True, exist_ok=True)
    if not LAB_BINARCHIVE_PATH.is_file() and PROD_BINARCHIVE_PATH.is_file():
        shutil.copy2(PROD_BINARCHIVE_PATH, LAB_BINARCHIVE_PATH)
        prod_sig = PROD_BINARCHIVE_PATH.with_suffix(".binarchive.sig")
        if prod_sig.is_file():
            shutil.copy2(prod_sig, LAB_BINARCHIVE_PATH.with_suffix(".binarchive.sig"))
    eng_env.update({
        # Full M3 Pro hyperopt parity with prod qwen4-serve (Patches 0001..0080)
        "GGML_METAL_SPIN_MS": "20",
        "GGML_METAL_KEEPALIVE_MS": "500",
        "GGML_METAL_N_CB": "2",
        "GGML_METAL_BINARCHIVE_PATH": str(LAB_BINARCHIVE_PATH),
        "GGML_METAL_BITPLANE_LMHEAD": "1",
        "GGML_METAL_BITPLANE_MARGIN": "0.0",
        "LLAMA_MMAP_PREFAULT_THREADS": "6",
        "LLAMA_DFLASH_DUAL_SCHED": "1",
        "LLAMA_MULTI_SLOT_GRAPH": "1",
        "LLAMA_DFLASH_INJECT_SLOTS": "1",
        "LLAMA_DFLASH2_BLOCK_SIZE": "12",
        "LLAMA_DFLASH2_TAU": "0.15",
        "LLAMA_DFLASH2_ADAPTIVE": "0",
        "LLAMA_DFLASH2_BYPASS": "1",
        "LLAMA_PLE_CACHE": "1",
        "LLAMA_QSA_COMPACT_IDX": "1",
        "LLAMA_QSA_IDX_TYPE": "q4_0",
        "LLAMA_SERVER_IDLE_THINK_COMPACT": "1",
        # Mechinterp telemetry + Round 3 hardened steering
        "LLAMA_TELEMETRY_BASIS": str(BASIS_PATH),
        "LLAMA_STEERING_ENABLE": "1",
        "LLAMA_STEERING_TOKEN_FILE": str(token_file),
        "LLAMA_STEERING_DIR": str(STEER_DIR),
        "LLAMA_STEERING_CONSENT_FILE": str(receipt_path),
        "LLAMA_STEERING_RECEIPT_SHA256": rcpt_sha,
        "LLAMA_STEERING_AUDIT_LOG": str(REPO_ROOT / "logs" / f"{session_id}_engine_audit.jsonl"),
    })
    return eng_env


def _build_isolated_opencode_env(xdg_root: Path) -> dict[str, str]:
    """Build isolated XDG environment: strip ALL OPENCODE_*, LLAMA_STEERING_*, and steering token vars (Opus R4 P1)."""
    env = {
        k: v for k, v in os.environ.items()
        if not k.startswith(("LLAMA_STEERING_", "QWEN4_STEERING_TOKEN", "OPENCODE_"))
    }
    env["XDG_CONFIG_HOME"] = str(xdg_root / "config")
    env["XDG_DATA_HOME"] = str(xdg_root / "data")
    env["XDG_STATE_HOME"] = str(xdg_root / "state")
    env["XDG_CACHE_HOME"] = str(xdg_root / "cache")
    return env


def main() -> int:
    ap = argparse.ArgumentParser(description="Turnkey Isolated Single-Slot :18449 Steered Lab Launcher")
    ap.add_argument("--stage", choices=["stage1", "stage2"], default="stage1")
    ap.add_argument("--receipt", default=str(RECEIPT_V4))
    ap.add_argument("--session-id", default=None)
    ap.add_argument("--engine-port", type=int, default=18449)
    ap.add_argument("--proxy-port", type=int, default=18450)
    ap.add_argument("--ctx", type=int, default=LAB_CONTEXT_TOKENS, help="Context window tokens for -np 1 lab engine (default: 131072)")
    ap.add_argument("--kv-type", default="q4_0", choices=["q4_0", "q8_0"], help="KV cache quantization type (default: q4_0 matching prod)")
    ap.add_argument("--no-dflash", action="store_true", help="Disable DFlash2 speculative decoding (fallback to raw AR)")
    ap.add_argument("--draft-max", type=int, default=11, help="DFlash2 --spec-draft-n-max (default: 11, B=12)")
    ap.add_argument("--enable-sandbox-shell", action="store_true", help="Mount qwen4-sandbox MCP (runs strictly in Docker stage1 or Seatbelt stage2)")
    ap.add_argument("--target-dir", default="", help="Project directory for Stage 2 APFS CoW Seatbelt (or Stage 1 :ro mount)")
    ap.add_argument("--docker-image", default="python:3.12-slim")
    ap.add_argument("--human-present", action="store_true")
    ap.add_argument("--calibration-open", action="store_true")
    ap.add_argument("--allow-tier-b", action="store_true")
    ap.add_argument("--launch-opencode", action="store_true", help="Launch interactive `opencode --standalone --agent qwen` directly")
    ap.add_argument("--opencode-prompt", default=None, help="Run a single `opencode run --standalone --archived --agent qwen <prompt>` turn and exit")
    ap.add_argument("--dry-run-config", action="store_true", help="Validate wiring & print generated lab config without booting llama-server")
    args = ap.parse_args()

    tool_scope = "mock_ephemeral" if args.stage == "stage1" else "narrow_sandbox"
    if args.stage == "stage2" and args.enable_sandbox_shell and (not args.target_dir or not Path(args.target_dir).is_dir()):
        raise ValueError("Stage 2 with --enable-sandbox-shell requires a valid --target-dir directory.")

    receipt_path = Path(args.receipt)
    doc, rcpt_sha = validate_receipt_v4(receipt_path, allow_draft=args.dry_run_config, requested_scope=tool_scope)

    for req_bin in (LLAMA_BIN, MCP_OPTION_B, MCP_KIROKU_GUARD, MCP_SANDBOX, SHADOW_PROXY, BASIS_PATH):
        if not req_bin.exists():
            raise FileNotFoundError(f"Required lab component missing: {req_bin}")

    session_id = args.session_id or f"lab-{args.stage}-{int(time.time())}"
    runtime_dir = Path(tempfile.mkdtemp(prefix="qwen4_lab_runtime_"))
    os.chmod(runtime_dir, 0o700)
    token_file = runtime_dir / "steering.token"
    attest_file = runtime_dir / "launcher_attest.json"
    marker_file = runtime_dir / "steered_marker.json"
    mcp_state_file = runtime_dir / "mcp_session_state.json"
    xdg_root = runtime_dir / "xdg"
    empty_cwd = runtime_dir / "empty_cwd"
    empty_cwd.mkdir(mode=0o700, parents=True, exist_ok=True)
    for sub in ("config/opencode", "data", "state", "cache"):
        (xdg_root / sub).mkdir(parents=True, exist_ok=True)
    oc_cfg_file = xdg_root / "config/opencode/opencode.jsonc"

    steer_token = secrets.token_hex(32)
    _write_secret_file(token_file, steer_token + "\n")
    _write_secret_file(attest_file, json.dumps({
        "attested_by": "launch_steered_lab_18449",
        "session_id": session_id,
        "stage": args.stage,
        "tool_scope": tool_scope,
        "sandbox_shell_enabled": bool(args.enable_sandbox_shell),
        "host_tools_denied": True,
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
        mcp_state_file=mcp_state_file,
        session_archive_dir="",
        session_id=session_id,
        stage=args.stage,
        tool_scope=tool_scope,
        human_present=args.human_present,
        calibration_open=args.calibration_open,
        allow_tier_b=args.allow_tier_b,
        enable_sandbox_shell=args.enable_sandbox_shell,
        target_dir=args.target_dir,
        docker_image=args.docker_image,
        ctx_tokens=args.ctx,
    )
    _write_secret_file(oc_cfg_file, json.dumps(cfg, indent=2) + "\n")

    if args.dry_run_config:
        print(json.dumps({
            "dry_run": True,
            "receipt_opt_in": bool(doc.get("opt_in", False)),
            "receipt_sha256": rcpt_sha,
            "tool_scope": tool_scope,
            "host_tools_denied": True,
            "sandbox_shell_enabled": bool(args.enable_sandbox_shell),
            "token_file_mode": oct(token_file.stat().st_mode & 0o777),
            "engine_env_keys_stripped": "all inherited LLAMA_STEERING_*",
            "opencode_lab_config": cfg,
        }, indent=2))
        shutil.rmtree(runtime_dir, ignore_errors=True)
        return 0

    _assert_no_running_llama_server()

    srv_proc: subprocess.Popen[str] | None = None
    prx_proc: subprocess.Popen[str] | None = None
    (REPO_ROOT / "logs").mkdir(parents=True, exist_ok=True)
    srv_log = (REPO_ROOT / "logs" / f"{session_id}_engine.log").open("w", encoding="utf-8")
    try:
        # 1) Boot isolated single-slot Patch 0074g+0080 engine on :18449 (inherited LLAMA_STEERING_* stripped!)
        eng_env = _build_clean_engine_env(token_file, receipt_path, rcpt_sha, session_id)
        engine_cmd = [
            str(LLAMA_BIN),
            "-m", str(MODEL_PATH),
            "--host", "127.0.0.1",
            "--port", str(args.engine_port),
            "-t", "6",
            "-c", str(args.ctx),
            "-b", "2048",
            "-ub", "512",
            "-np", "1",
            "-ngl", "99",
            "-fa", "on",
            "-ctk", args.kv_type,
            "-ctv", args.kv_type,
            "--ctx-checkpoints", "4",
            "--no-reasoning-preserve",
            "--no-warmup",
        ]
        if not args.no_dflash and DFLASH_MODEL_PATH.is_file():
            engine_cmd.extend([
                "-md", str(DFLASH_MODEL_PATH),
                "--spec-draft-n-max", str(args.draft_max),
                "--spec-draft-n-min", "0",
                "--spec-draft-p-min", "0",
            ])
        srv_proc = subprocess.Popen(
            engine_cmd,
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

        # Rewrite opencode.jsonc with exact session archive_dir
        cfg["mcp"]["servers"]["qwen4-self"]["environment"]["QWEN4_SESSION_ARCHIVE_DIR"] = archive_dir
        _write_secret_file(oc_cfg_file, json.dumps(cfg, indent=2) + "\n")

        oc_env = _build_isolated_opencode_env(xdg_root)
        standalone_cmd_preview = (
            f"cd {empty_cwd} && env -u OPENCODE_CONFIG -u OPENCODE_CONFIG_CONTENT -u OPENCODE_CONFIG_DIR "
            f"XDG_CONFIG_HOME={xdg_root / 'config'} XDG_DATA_HOME={xdg_root / 'data'} "
            f"XDG_STATE_HOME={xdg_root / 'state'} XDG_CACHE_HOME={xdg_root / 'cache'} "
            "opencode --standalone"
        )
        print(json.dumps({
            "status": "lab_ready",
            "session_id": session_id,
            "stage": args.stage,
            "tool_scope": tool_scope,
            "host_tools_denied": True,
            "sandbox_shell_enabled": bool(args.enable_sandbox_shell),
            "engine_url": f"http://127.0.0.1:{args.engine_port}",
            "proxy_url": f"http://127.0.0.1:{args.proxy_port}",
            "archive_dir": archive_dir,
            "opencode_lab_config_path": str(oc_cfg_file),
            "opencode_empty_cwd": str(empty_cwd),
            "opencode_launch_cmd": standalone_cmd_preview,
            "receipt_sha256": rcpt_sha,
            "note": "Press Ctrl-C (or exit OpenCode) to cleanly disarm, archive, and shut down the isolated lab session.",
        }, indent=2), flush=True)

        if args.opencode_prompt is not None:
            subprocess.run(
                ["opencode", "run", "--standalone", "--archived", "--agent", "qwen", args.opencode_prompt],
                cwd=str(empty_cwd),
                env=oc_env,
                check=False,
            )
        elif args.launch_opencode:
            subprocess.run(
                ["opencode", "--standalone"],
                cwd=str(empty_cwd),
                env=oc_env,
                check=False,
            )
        else:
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
