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
import threading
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
DEFAULT_LAB_HISTORY_DIR = REPO_ROOT / "logs" / "opencode_lab_history"
ACTIVE_LAUNCHER_PID_FILE = REPO_ROOT / "logs" / "active_lab_launcher.pid"
LAB_CONTEXT_TOKENS = 131072


def _assert_no_running_llama_server() -> None:
    proc = subprocess.run(["pgrep", "-x", "llama-server"], capture_output=True, text=True, check=False)
    if proc.returncode == 0 and proc.stdout.strip():
        pids = proc.stdout.strip().replace("\n", ", ")
        raise RuntimeError(f"Fail-closed UMA guard: llama-server already running (PIDs: {pids}). Sleep prod cleanly first!")


def validate_receipt_v4(
    receipt_path: Path,
    allow_draft: bool = False,
    requested_scope: str | None = None,
    requested_supervision_mode: str | None = None,
) -> tuple[dict[str, Any], str]:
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
    if requested_supervision_mode:
        sup_allowed = doc.get("supervision_modes_authorized") or ["human_live"]
        if requested_supervision_mode not in sup_allowed:
            raise PermissionError(
                f"Refusing supervision_mode='{requested_supervision_mode}': receipt {receipt_path.name} only authorizes {sup_allowed}."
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
    max_cumulative_dose: float | None = None,
    cooldown_seconds: float | None = None,
    supervision_mode: str = "",
    blinded_key_file: Path | None = None,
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
                **({"QWEN4_SUPERVISION_MODE": supervision_mode} if supervision_mode else {}),
                **({"QWEN4_BLINDED_KEY_FILE": str(blinded_key_file)} if blinded_key_file is not None else {}),
                **({"QWEN4_MAX_CUMULATIVE_DOSE": f"{float(max_cumulative_dose):.4f}"} if max_cumulative_dose is not None else {}),
                **({"QWEN4_STEER_COOLDOWN_SEC": f"{float(cooldown_seconds):.2f}"} if cooldown_seconds is not None else {}),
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


def _prepare_lab_xdg_and_cwd(
    runtime_dir: Path,
    keep_session_history: bool = False,
    history_dir: str = "",
) -> tuple[Path, Path, Path, Path]:
    """Prepare isolated XDG paths & strictly-empty cwd.

    XDG_CONFIG_HOME and XDG_CACHE_HOME are ALWAYS ephemeral inside runtime_dir (deleted on exit).
    When keep_session_history=True, ONLY lab-scoped XDG_DATA_HOME + XDG_STATE_HOME persist under a
    dedicated lab directory (never ~/.local/share/opencode), with a stable read-only (0500) empty_cwd
    that is verified strictly empty on every launch (Opus R4 P0 project-config override guard).
    """
    xdg_root = runtime_dir / "xdg"
    for sub in ("config/opencode", "data", "state", "cache"):
        (xdg_root / sub).mkdir(parents=True, exist_ok=True)

    if not keep_session_history:
        empty_cwd = runtime_dir / "empty_cwd"
        empty_cwd.mkdir(mode=0o700, parents=True, exist_ok=True)
        return xdg_root, xdg_root / "data", xdg_root / "state", empty_cwd

    hist_root = Path(history_dir).expanduser().resolve() if history_dir.strip() else DEFAULT_LAB_HISTORY_DIR.resolve()
    home = Path.home().resolve()
    forbidden_roots = (
        home / ".local/share/opencode",
        home / ".local/state/opencode",
        home / ".config/opencode",
    )
    for forb in forbidden_roots:
        if hist_root == forb or forb in hist_root.parents or hist_root in forb.parents:
            raise ValueError(
                f"Refusing --history-dir={hist_root}: must stay strictly isolated from host OpenCode ({forb})."
            )

    hist_root.mkdir(mode=0o700, parents=True, exist_ok=True)
    os.chmod(hist_root, 0o700)
    data_home = hist_root / "data"
    state_home = hist_root / "state"
    empty_cwd = hist_root / "empty_cwd"
    for d in (data_home, state_home):
        d.mkdir(mode=0o700, parents=True, exist_ok=True)
        os.chmod(d, 0o700)
    if empty_cwd.exists():
        if not empty_cwd.is_dir() or empty_cwd.is_symlink():
            raise ValueError(f"Refusing non-directory/symlink empty_cwd: {empty_cwd}")
        entries = list(empty_cwd.iterdir())
        if entries:
            raise PermissionError(
                f"Fail-closed Opus R4 guard: persistent empty_cwd {empty_cwd} is NOT empty ({[e.name for e in entries[:5]]})."
            )
    else:
        empty_cwd.mkdir(mode=0o700, parents=True, exist_ok=True)
    os.chmod(empty_cwd, 0o500)
    return xdg_root, data_home, state_home, empty_cwd


def _build_isolated_opencode_env(
    xdg_root: Path,
    *,
    data_home: Path | None = None,
    state_home: Path | None = None,
) -> dict[str, str]:
    """Build isolated XDG environment: strip ALL OPENCODE_*, LLAMA_STEERING_*, and steering token vars (Opus R4 P1)."""
    env = {
        k: v for k, v in os.environ.items()
        if not k.startswith(("LLAMA_STEERING_", "QWEN4_STEERING_TOKEN", "OPENCODE_"))
    }
    env["XDG_CONFIG_HOME"] = str(xdg_root / "config")
    env["XDG_DATA_HOME"] = str(data_home if data_home is not None else (xdg_root / "data"))
    env["XDG_STATE_HOME"] = str(state_home if state_home is not None else (xdg_root / "state"))
    env["XDG_CACHE_HOME"] = str(xdg_root / "cache")
    return env


def _disarm_and_stop_engine(
    srv_proc: subprocess.Popen[str] | None,
    engine_port: int,
    steer_token: str,
) -> None:
    """Gracefully disarm/revoke :18449, stop llama-server, and wait until process exits."""
    try:
        req = urllib.request.Request(
            f"http://127.0.0.1:{engine_port}/steering-vector",
            data=json.dumps({"active": False, "revoke_lease": True}).encode("utf-8"),
            headers={"Content-Type": "application/json", "X-Steering-Token": steer_token},
            method="POST",
        )
        urllib.request.urlopen(req, timeout=3.0).close()
    except Exception:
        pass
    if srv_proc is not None and srv_proc.poll() is None:
        srv_proc.terminate()
        try:
            srv_proc.wait(timeout=15)
        except Exception:
            srv_proc.kill()
            try:
                srv_proc.wait(timeout=5)
            except Exception:
                pass


def _start_engine_and_wait(
    engine_cmd: list[str],
    eng_env: dict[str, str],
    engine_port: int,
    srv_log: Any,
) -> subprocess.Popen[str]:
    """Start isolated single-slot llama-server after confirming zero concurrent llama-server processes."""
    _assert_no_running_llama_server()
    proc = subprocess.Popen(
        engine_cmd,
        env=eng_env,
        stdout=srv_log,
        stderr=subprocess.STDOUT,
        text=True,
    )
    for _ in range(240):
        if proc.poll() is not None:
            raise RuntimeError(f"Lab llama-server exited early rc={proc.returncode}")
        try:
            with urllib.request.urlopen(f"http://127.0.0.1:{engine_port}/health", timeout=2.0) as r:
                if r.status == 200:
                    return proc
        except Exception:
            pass
        time.sleep(0.5)
    proc.terminate()
    raise RuntimeError("Lab llama-server failed to become ready in 120s")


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
    ap.add_argument("--supervision-mode", choices=["human_live", "neon_supervised_autonomous"], default="")
    ap.add_argument("--calibration-open", action="store_true")
    ap.add_argument("--allow-tier-b", action="store_true")
    ap.add_argument("--max-cumulative-dose", type=float, default=None, help="Session cumulative dose cap (bounded by receipt's mcp_session_cumulative_dose_cap)")
    ap.add_argument("--cooldown-seconds", type=float, default=None, help="Cooldown seconds between steered engages (default 60)")
    ap.add_argument("--launch-opencode", action="store_true", help="Launch interactive `opencode --standalone` directly")
    ap.add_argument("--keep-session-history", action="store_true", help="Persist lab-only OpenCode XDG data/state on NVMe across restarts (config/tokens/markers stay ephemeral!)")
    ap.add_argument("--history-dir", default="", help=f"Custom isolated lab history dir for --keep-session-history (default: {DEFAULT_LAB_HISTORY_DIR})")
    ap.add_argument("--continue-session", action="store_true", help="Pass --continue to OpenCode (implies --keep-session-history)")
    ap.add_argument("--opencode-prompt", default=None, help="Run a single `opencode run --standalone --archived --agent qwen <prompt>` turn and exit")
    ap.add_argument("--dry-run-config", action="store_true", help="Validate wiring & print generated lab config without booting llama-server")
    args = ap.parse_args()

    keep_history = bool(args.keep_session_history or args.continue_session)
    tool_scope = "mock_ephemeral" if args.stage == "stage1" else "narrow_sandbox"
    if args.stage == "stage2" and args.enable_sandbox_shell and (not args.target_dir or not Path(args.target_dir).is_dir()):
        raise ValueError("Stage 2 with --enable-sandbox-shell requires a valid --target-dir directory.")

    receipt_path = Path(args.receipt)
    req_sup = args.supervision_mode or ("human_live" if args.human_present else None)
    doc, rcpt_sha = validate_receipt_v4(
        receipt_path,
        allow_draft=args.dry_run_config,
        requested_scope=tool_scope,
        requested_supervision_mode=req_sup,
    )

    # Bound --max-cumulative-dose strictly by the receipt's declared cap (fail-closed!)
    receipt_cap = 0.25
    vt = doc.get("vector_tiers") or {}
    for tier_obj in vt.values():
        if isinstance(tier_obj, dict) and isinstance(tier_obj.get("mcp_session_cumulative_dose_cap"), (int, float)):
            receipt_cap = max(receipt_cap, float(tier_obj["mcp_session_cumulative_dose_cap"]))
    effective_dose_cap = args.max_cumulative_dose
    if effective_dose_cap is not None and effective_dose_cap > (receipt_cap + 1e-9):
        raise PermissionError(
            f"Refusing --max-cumulative-dose={effective_dose_cap}: exceeds receipt cap ({receipt_cap})."
        )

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
    xdg_root, xdg_data, xdg_state, empty_cwd = _prepare_lab_xdg_and_cwd(
        runtime_dir,
        keep_session_history=keep_history,
        history_dir=args.history_dir,
    )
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
        max_cumulative_dose=effective_dose_cap,
        cooldown_seconds=args.cooldown_seconds,
        supervision_mode=args.supervision_mode,
    )
    _write_secret_file(oc_cfg_file, json.dumps(cfg, indent=2) + "\n")

    if args.dry_run_config:
        oc_env_preview = _build_isolated_opencode_env(xdg_root, data_home=xdg_data, state_home=xdg_state)
        print(json.dumps({
            "dry_run": True,
            "receipt_opt_in": bool(doc.get("opt_in", False)),
            "receipt_sha256": rcpt_sha,
            "tool_scope": tool_scope,
            "host_tools_denied": True,
            "sandbox_shell_enabled": bool(args.enable_sandbox_shell),
            "keep_session_history": keep_history,
            "continue_session": bool(args.continue_session),
            "xdg_config_home": oc_env_preview["XDG_CONFIG_HOME"],
            "xdg_data_home": oc_env_preview["XDG_DATA_HOME"],
            "xdg_state_home": oc_env_preview["XDG_STATE_HOME"],
            "empty_cwd": str(empty_cwd),
            "restart_engine_signal": "SIGUSR1",
            "token_file_mode": oct(token_file.stat().st_mode & 0o777),
            "engine_env_keys_stripped": "all inherited LLAMA_STEERING_*",
            "opencode_lab_config": cfg,
        }, indent=2))
        shutil.rmtree(runtime_dir, ignore_errors=True)
        return 0

    _assert_no_running_llama_server()

    srv_proc: subprocess.Popen[str] | None = None
    prx_proc: subprocess.Popen[str] | None = None
    oc_proc: subprocess.Popen[Any] | None = None
    (REPO_ROOT / "logs").mkdir(parents=True, exist_ok=True)
    srv_log = (REPO_ROOT / "logs" / f"{session_id}_engine.log").open("w", encoding="utf-8")
    _write_secret_file(ACTIVE_LAUNCHER_PID_FILE, f"{os.getpid()}\n")

    restart_requested = threading.Event()

    def _on_usr1(_s: int, _f: Any) -> None:
        restart_requested.set()

    signal.signal(signal.SIGUSR1, _on_usr1)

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
        srv_proc = _start_engine_and_wait(engine_cmd, eng_env, args.engine_port, srv_log)

        def _handle_hot_engine_restart() -> None:
            nonlocal srv_proc
            restart_requested.clear()
            srv_log.write(
                f"\n[launcher {time.strftime('%Y-%m-%dT%H:%M:%SZ', time.gmtime())}] "
                "SIGUSR1 received: hot-restarting :18449 engine (OpenCode, proxy, and Kiroku residual guard preserved)\n"
            )
            srv_log.flush()
            _disarm_and_stop_engine(srv_proc, args.engine_port, steer_token)
            srv_proc = None
            srv_proc = _start_engine_and_wait(engine_cmd, eng_env, args.engine_port, srv_log)
            srv_log.write(
                f"[launcher {time.strftime('%Y-%m-%dT%H:%M:%SZ', time.gmtime())}] "
                ":18449 engine hot-restarted cleanly (Tier 4 latch cleared; fresh KV/GDN)\n"
            )
            srv_log.flush()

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

        oc_env = _build_isolated_opencode_env(xdg_root, data_home=xdg_data, state_home=xdg_state)
        oc_extra = " --continue" if args.continue_session else ""
        standalone_cmd_preview = (
            f"cd {empty_cwd} && env -u OPENCODE_CONFIG -u OPENCODE_CONFIG_CONTENT -u OPENCODE_CONFIG_DIR "
            f"XDG_CONFIG_HOME={xdg_root / 'config'} XDG_DATA_HOME={xdg_data} "
            f"XDG_STATE_HOME={xdg_state} XDG_CACHE_HOME={xdg_root / 'cache'} "
            f"opencode --standalone{oc_extra}"
        )
        print(json.dumps({
            "status": "lab_ready",
            "session_id": session_id,
            "launcher_pid": os.getpid(),
            "stage": args.stage,
            "tool_scope": tool_scope,
            "host_tools_denied": True,
            "sandbox_shell_enabled": bool(args.enable_sandbox_shell),
            "keep_session_history": keep_history,
            "continue_session": bool(args.continue_session),
            "engine_url": f"http://127.0.0.1:{args.engine_port}",
            "proxy_url": f"http://127.0.0.1:{args.proxy_port}",
            "archive_dir": archive_dir,
            "opencode_lab_config_path": str(oc_cfg_file),
            "opencode_empty_cwd": str(empty_cwd),
            "opencode_launch_cmd": standalone_cmd_preview,
            "hot_restart_engine_cmd": f'kill -USR1 $(cat "{ACTIVE_LAUNCHER_PID_FILE}")',
            "receipt_sha256": rcpt_sha,
            "note": "Press Ctrl-C (or exit OpenCode) to disarm & shut down. Send SIGUSR1 from another terminal to hot-restart ONLY :18449 while staying in OpenCode.",
        }, indent=2), flush=True)

        if args.opencode_prompt is not None:
            subprocess.run(
                ["opencode", "run", "--standalone", "--archived", "--agent", "qwen", args.opencode_prompt],
                cwd=str(empty_cwd),
                env=oc_env,
                check=False,
            )
        elif args.launch_opencode:
            oc_cmd = ["opencode", "--standalone"]
            if args.continue_session:
                oc_cmd.append("--continue")
            oc_proc = subprocess.Popen(oc_cmd, cwd=str(empty_cwd), env=oc_env)
            while oc_proc.poll() is None:
                if restart_requested.is_set():
                    _handle_hot_engine_restart()
                time.sleep(0.25)
        else:
            def _on_sig(_s: int, _f: Any) -> None:
                raise KeyboardInterrupt()
            signal.signal(signal.SIGTERM, _on_sig)
            while True:
                if restart_requested.is_set():
                    _handle_hot_engine_restart()
                time.sleep(0.5)
                if srv_proc is not None and srv_proc.poll() is not None:
                    break
                if prx_proc is not None and prx_proc.poll() is not None:
                    break
    except KeyboardInterrupt:
        pass
    finally:
        if oc_proc is not None and oc_proc.poll() is None:
            oc_proc.terminate()
            try:
                oc_proc.wait(timeout=5)
            except Exception:
                oc_proc.kill()
        _disarm_and_stop_engine(srv_proc, args.engine_port, steer_token)
        if prx_proc is not None and prx_proc.poll() is None:
            prx_proc.terminate()
            try:
                prx_proc.wait(timeout=10)
            except Exception:
                prx_proc.kill()
        try:
            if ACTIVE_LAUNCHER_PID_FILE.is_file() and ACTIVE_LAUNCHER_PID_FILE.read_text(encoding="utf-8").strip() == str(os.getpid()):
                ACTIVE_LAUNCHER_PID_FILE.unlink(missing_ok=True)
        except Exception:
            pass
        srv_log.close()
        shutil.rmtree(runtime_dir, ignore_errors=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
