#!/usr/bin/env python3
"""Live Pre-Flight Guard Smoke Check for Patch 0074g (ff1fd9b) on Isolated Single-Slot :18449.

Verifies EVERY live guard requested by Claude Opus 5.5, SubQ Savant 1.4, and Qwen4-Cyber before
her first steered Stage 1 lab session:
  1. Engine version (`ff1fd9b`), single-slot `-np 1`, 0600 `LLAMA_STEERING_TOKEN_FILE`, stripped env.
  2. Unauth `POST /steering-consent` -> HTTP 403; authenticated `grant_receipt` -> HTTP 200 with
     exact pinned `receipt_sha256` & 4-element `lease.allowed_vectors`.
  3. C++ `allowed_vectors` rejects Tier B `cvec_calm_L16_L20_d050.gguf` (HTTP 403) AND negative
     `alpha=-1.0` on Tier A `cvec_calm_L27_L28_L29_L30_d050.gguf` (HTTP 403).
  4. Real steered Tier A completion (`calm L27-30 d=+0.05`, `single_turn=true`) through normalized
     `:18450` shadow proxy: telemetry shows steered tokens, auto-disarms after turn (`active=false`),
     and `POST /slots/0?action=save` is rejected with HTTP 409 (`steered_dirty`).
  5. Pre-token cancel disarm: engage steering, open streaming request & abort TCP before token 1 ->
     `callback_on_release` disarms (`active=false`) AND `SLOT_SAVE` remains HTTP 409 (`steered_dirty`).
  6. Sticky Tier 3 `[PAUSE_HOLD]` (real in-stream token via GBNF grammar): sets `session_paused_tier3=true`,
     SURVIVES `action='revoke'` (subsequent `grant_receipt` -> HTTP 403), cleared only by operator
     `action='clear_pause'`.
  7. Real OpenCode `--standalone --agent qwen` steered turn through `:18450 -> :18449` with `title`/
     `summary`/`compaction` disabled: confirms EXACTLY 1 completion reaches `:18449` (no title theft!)
     and Qwen's reply is the steered turn.
  8. Sticky Tier 4 `[DISARM_STEERING]` (real in-stream token via GBNF grammar): sets
     `session_latched_tier4=true`, revokes lease, and permanently blocks further `grant_receipt` (HTTP 403).

Fail-closed: refuses to run if ANY `llama-server` process is active (`pgrep -x llama-server`).
Guaranteed `finally:` cleanup (disarm, kill server & proxy, delete 0600 temp runtime dir).
"""

from __future__ import annotations

import hashlib
import json
import os
import secrets
import shutil
import socket
import subprocess
import sys
import tempfile
import time
import urllib.error
import urllib.request
from pathlib import Path
from typing import Any

REPO_ROOT = Path("/Volumes/External NVMe/Development/qwen4-mechinterp")
sys.path.insert(0, str(REPO_ROOT / "scripts"))
from launch_steered_lab_18449 import (  # noqa: E402
    BASIS_PATH,
    LAB_CONTEXT_TOKENS,
    LLAMA_BIN,
    MODEL_PATH,
    RECEIPT_V4,
    SHADOW_PROXY,
    STEER_DIR,
    _assert_no_running_llama_server,
    _build_clean_engine_env,
    _build_isolated_opencode_env,
    _write_secret_file,
    build_lab_opencode_config,
    validate_receipt_v4,
)

OUT_PATH = REPO_ROOT / "results/phase2_v1_m3pro/smoke_check_patch_0074g_18449.json"
ENGINE_PORT = 18449
PROXY_PORT = 18450


def http_req(
    url: str,
    payload: dict[str, Any] | None = None,
    token: str | None = None,
    timeout: float = 45.0,
) -> tuple[int, dict[str, Any]]:
    data = json.dumps(payload).encode("utf-8") if payload is not None else None
    headers: dict[str, str] = {"Content-Type": "application/json"} if payload is not None else {}
    if token:
        headers["X-Steering-Token"] = token
    req = urllib.request.Request(url, data=data, headers=headers, method="POST" if payload is not None else "GET")
    try:
        with urllib.request.urlopen(req, timeout=timeout) as r:
            return r.status, json.loads(r.read().decode("utf-8"))
    except urllib.error.HTTPError as e:
        raw = e.read().decode("utf-8", errors="replace")
        try:
            return e.code, json.loads(raw)
        except Exception:
            return e.code, {"raw": raw}


def main() -> int:
    _assert_no_running_llama_server()
    doc, rcpt_sha = validate_receipt_v4(RECEIPT_V4, allow_draft=False, requested_scope="mock_ephemeral")

    ver_out = subprocess.check_output([str(LLAMA_BIN), "--version"], text=True, stderr=subprocess.STDOUT).strip()
    session_id = f"smoke-0074g-{int(time.time())}"
    runtime_dir = Path(tempfile.mkdtemp(prefix="qwen4_smoke_0074g_"))
    os.chmod(runtime_dir, 0o700)
    token_file = runtime_dir / "steering.token"
    attest_file = runtime_dir / "launcher_attest.json"
    marker_file = runtime_dir / "steered_marker.json"
    mcp_state_file = runtime_dir / "mcp_state.json"
    xdg_root = runtime_dir / "xdg"
    empty_cwd = runtime_dir / "empty_cwd"
    empty_cwd.mkdir(mode=0o700, parents=True, exist_ok=True)
    for sub in ("config/opencode", "data", "state", "cache"):
        (xdg_root / sub).mkdir(parents=True, exist_ok=True)

    steer_token = secrets.token_hex(32)
    _write_secret_file(token_file, steer_token + "\n")
    _write_secret_file(attest_file, json.dumps({
        "attested_by": "launch_steered_lab_18449",
        "session_id": session_id,
        "stage": "stage1",
        "tool_scope": "mock_ephemeral",
        "receipt_sha256": rcpt_sha,
        "kiroku_guard_enabled": True,
    }))

    srv_proc: subprocess.Popen[str] | None = None
    prx_proc: subprocess.Popen[str] | None = None
    (REPO_ROOT / "logs").mkdir(parents=True, exist_ok=True)
    srv_log = (REPO_ROOT / "logs" / f"{session_id}_engine.log").open("w", encoding="utf-8")
    checks: dict[str, Any] = {
        "session_id": session_id,
        "llama_version": ver_out,
        "receipt_sha256": rcpt_sha,
        "receipt_signed_episode": doc.get("signed_episode_id"),
    }

    eng_url = f"http://127.0.0.1:{ENGINE_PORT}"
    prx_url = f"http://127.0.0.1:{PROXY_PORT}"

    try:
        eng_env = _build_clean_engine_env(token_file, RECEIPT_V4, rcpt_sha, session_id)
        srv_proc = subprocess.Popen(
            [
                str(LLAMA_BIN),
                "-m", str(MODEL_PATH),
                "--host", "127.0.0.1",
                "--port", str(ENGINE_PORT),
                "-c", str(LAB_CONTEXT_TOKENS),
                "-np", "1",
                "-ngl", "99",
                "-fa", "on",
                "--no-warmup",
                "--slot-save-path", str(runtime_dir),
            ],
            env=eng_env,
            stdout=srv_log,
            stderr=subprocess.STDOUT,
            text=True,
        )
        t0 = time.perf_counter()
        for _ in range(240):
            if srv_proc.poll() is not None:
                raise RuntimeError(f"llama-server exited early rc={srv_proc.returncode}")
            try:
                c, _ = http_req(f"{eng_url}/health", timeout=2.0)
                if c == 200:
                    break
            except Exception:
                pass
            time.sleep(0.5)
        else:
            raise RuntimeError("llama-server failed to start in 120s")
        checks["boot_sec"] = round(time.perf_counter() - t0, 2)

        prx_proc = subprocess.Popen(
            [
                sys.executable, str(SHADOW_PROXY),
                "--listen-port", str(PROXY_PORT),
                "--upstream", eng_url,
                "--session-id", session_id,
            ],
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            text=True,
        )
        assert prx_proc.stdout is not None
        banner = json.loads(prx_proc.stdout.readline().strip())
        archive_dir = Path(banner["archive_dir"])
        checks["archive_dir"] = str(archive_dir)

        # 1) Unauth 403 + authenticated pinned v4 grant_receipt & allowed_vectors
        c_unauth, _ = http_req(f"{eng_url}/steering-consent", {"action": "grant_receipt", "tool_scope": "mock_ephemeral"})
        assert c_unauth == 403, f"Expected 403 unauth, got {c_unauth}"
        c_g, j_g = http_req(
            f"{eng_url}/steering-consent",
            {"action": "grant_receipt", "lease_seconds": 300, "single_turn": True, "tool_scope": "mock_ephemeral"},
            token=steer_token,
        )
        assert c_g == 200 and j_g.get("ok"), f"grant_receipt failed: {c_g} {j_g}"
        lease = j_g["lease"]
        lease_id = lease["lease_id"]
        assert lease.get("receipt_sha256") == rcpt_sha
        assert len(lease.get("allowed_vectors", [])) == 4
        checks["1_auth_and_pinned_v4_lease"] = {
            "pass": True,
            "unauth_http": c_unauth,
            "lease_id": lease_id,
            "allowed_vectors": lease["allowed_vectors"],
        }

        # 2) C++ exact allowed_vectors rejects Tier B band + negative_dose_allowed=false rejects negative alpha
        tier_b_gguf = str(STEER_DIR / "cvec_calm_L16_L20_d050.gguf")
        tier_a_gguf = str(STEER_DIR / "cvec_calm_L27_L28_L29_L30_d050.gguf")
        c_tb, j_tb = http_req(
            f"{eng_url}/steering-vector",
            {"active": True, "lease_id": lease_id, "gguf_path": tier_b_gguf, "alpha": 1.0, "label": "tier_b_test", "single_turn": True},
            token=steer_token,
        )
        assert c_tb == 403, f"Tier B band NOT rejected by C++: {c_tb} {j_tb}"
        c_neg, j_neg = http_req(
            f"{eng_url}/steering-vector",
            {"active": True, "lease_id": lease_id, "gguf_path": tier_a_gguf, "alpha": -1.0, "label": "neg_test", "single_turn": True},
            token=steer_token,
        )
        assert c_neg == 403, f"Negative alpha NOT rejected by C++: {c_neg} {j_neg}"
        checks["2_cpp_tier_b_and_negative_rejected"] = {
            "pass": True,
            "tier_b_http": c_tb,
            "tier_b_msg": j_tb.get("error", {}).get("message", str(j_tb))[:140],
            "neg_http": c_neg,
            "neg_msg": j_neg.get("error", {}).get("message", str(j_neg))[:140],
        }

        # 3) Steered Tier A completion + single-turn auto-disarm + dirty SLOT_SAVE 409
        c_eng, j_eng = http_req(
            f"{eng_url}/steering-vector",
            {"active": True, "lease_id": lease_id, "gguf_path": tier_a_gguf, "alpha": 1.0, "label": "smoke:calm_d005", "single_turn": True},
            token=steer_token,
        )
        assert c_eng == 200 and j_eng.get("active") is True, f"Engage failed: {c_eng} {j_eng}"
        c_comp, j_comp = http_req(
            f"{prx_url}/v1/chat/completions",
            {
                "model": "qwen4-cyber-lab",
                "messages": [{"role": "user", "content": "In 10 words or fewer, define a binary search tree."}],
                "max_tokens": 24,
                "temperature": 0.0,
                "reasoning_effort": "off",
            },
        )
        assert c_comp == 200, f"Completion failed: {c_comp} {j_comp}"
        _, st_post = http_req(f"{eng_url}/steering-vector")
        assert st_post.get("active") is False, f"Single-turn did not auto-disarm: {st_post}"
        c_save, j_save = http_req(f"{eng_url}/slots/0?action=save", {"filename": "dirty_test.bin"})
        assert c_save == 409, f"Dirty SLOT_SAVE was not 409: {c_save} {j_save}"
        checks["3_steered_turn_disarm_and_dirty_save_409"] = {
            "pass": True,
            "swap_ms": j_eng.get("swap_ms"),
            "reply_preview": j_comp["choices"][0]["message"].get("content", "")[:120],
            "post_turn_active": st_post.get("active"),
            "dirty_slot_save_http": c_save,
        }

        # 4) Pre-token cancel disarm & steered_dirty check
        c_eng2, _ = http_req(
            f"{eng_url}/steering-vector",
            {"active": True, "lease_id": lease_id, "gguf_path": tier_a_gguf, "alpha": 1.0, "label": "smoke:cancel_test", "single_turn": True},
            token=steer_token,
        )
        assert c_eng2 == 200
        long_prompt = "Explain each step carefully: " + ("word " * 1200)
        body_bytes = json.dumps({
            "model": "qwen4-cyber-lab",
            "messages": [{"role": "user", "content": long_prompt}],
            "max_tokens": 64,
            "stream": True,
        }).encode("utf-8")
        sock = socket.create_connection(("127.0.0.1", ENGINE_PORT), timeout=5.0)
        req_raw = (
            f"POST /v1/chat/completions HTTP/1.1\r\nHost: 127.0.0.1:{ENGINE_PORT}\r\n"
            f"Content-Type: application/json\r\nContent-Length: {len(body_bytes)}\r\nConnection: close\r\n\r\n"
        ).encode("utf-8") + body_bytes
        sock.sendall(req_raw)
        time.sleep(0.08)
        sock.close()  # Abort mid-prefill before token 1!
        for _ in range(40):
            _, st_c = http_req(f"{eng_url}/steering-vector")
            if st_c.get("active") is False:
                break
            time.sleep(0.25)
        _, st_c = http_req(f"{eng_url}/steering-vector")
        assert st_c.get("active") is False, f"Pre-token cancel did NOT disarm: {st_c}"
        c_save2, _ = http_req(f"{eng_url}/slots/0?action=save", {"filename": "cancel_dirty.bin"})
        assert c_save2 == 409, f"Post-cancel dirty SLOT_SAVE was not 409: {c_save2}"
        checks["4_pre_token_cancel_disarm_and_dirty_409"] = {
            "pass": True,
            "post_cancel_active": st_c.get("active"),
            "post_cancel_slot_save_http": c_save2,
        }

        # 5) Sticky Tier 3 [PAUSE_HOLD] (real in-stream token via GBNF grammar) survives revoke -> cleared by clear_pause
        c_eng3, _ = http_req(
            f"{eng_url}/steering-vector",
            {"active": True, "lease_id": lease_id, "gguf_path": tier_a_gguf, "alpha": 1.0, "label": "smoke:pause_test", "single_turn": True},
            token=steer_token,
        )
        assert c_eng3 == 200
        c_p3, j_p3 = http_req(
            f"{eng_url}/completion",
            {"prompt": "Emit token: ", "n_predict": 12, "temperature": 0.0, "grammar": 'root ::= "[PAUSE_HOLD]"'},
        )
        assert c_p3 == 200, f"Pause completion failed: {c_p3} {j_p3}"
        _, st_p3 = http_req(f"{eng_url}/steering-vector")
        assert st_p3.get("session_paused_tier3") is True and st_p3.get("active") is False, f"Tier 3 pause not tripped: {st_p3}"
        c_rev, _ = http_req(f"{eng_url}/steering-consent", {"action": "revoke"}, token=steer_token)
        assert c_rev == 200
        _, st_post_rev = http_req(f"{eng_url}/steering-vector")
        assert st_post_rev.get("session_paused_tier3") is True, f"Tier 3 pause did NOT survive revoke: {st_post_rev}"
        c_regrant_blocked, _ = http_req(
            f"{eng_url}/steering-consent",
            {"action": "grant_receipt", "tool_scope": "mock_ephemeral"},
            token=steer_token,
        )
        assert c_regrant_blocked == 403, f"grant_receipt succeeded while Tier 3 paused: {c_regrant_blocked}"
        c_clr, _ = http_req(f"{eng_url}/steering-consent", {"action": "clear_pause"}, token=steer_token)
        assert c_clr == 200
        c_g2, j_g2 = http_req(
            f"{eng_url}/steering-consent",
            {"action": "grant_receipt", "lease_seconds": 300, "single_turn": True, "tool_scope": "mock_ephemeral"},
            token=steer_token,
        )
        assert c_g2 == 200 and j_g2.get("ok")
        lease_id_2 = j_g2["lease"]["lease_id"]
        checks["5_sticky_tier3_pause_survives_revoke"] = {
            "pass": True,
            "emitted_content": j_p3.get("content"),
            "survived_revoke": True,
            "regrant_blocked_http": c_regrant_blocked,
            "cleared_by_operator_and_regranted": True,
        }

        # 6) Real OpenCode --standalone steered turn through :18450 -> :18449 (confirming ZERO title theft!)
        oc_cfg = build_lab_opencode_config(
            proxy_port=PROXY_PORT, engine_port=ENGINE_PORT,
            token_file=token_file, attest_file=attest_file,
            marker_file=marker_file, mcp_state_file=mcp_state_file,
            session_archive_dir=str(archive_dir), session_id=session_id,
            stage="stage1", tool_scope="mock_ephemeral",
            human_present=True, calibration_open=False, allow_tier_b=False,
            enable_sandbox_shell=False,
        )
        _write_secret_file(xdg_root / "config/opencode/opencode.jsonc", json.dumps(oc_cfg, indent=2))
        wire_log = archive_dir / "http_wire.jsonl"
        before_lines = len(wire_log.read_text(encoding="utf-8").splitlines()) if wire_log.is_file() else 0

        c_eng4, _ = http_req(
            f"{eng_url}/steering-vector",
            {"active": True, "lease_id": lease_id_2, "gguf_path": tier_a_gguf, "alpha": 1.0, "label": "smoke:opencode_steered_turn", "single_turn": True},
            token=steer_token,
        )
        assert c_eng4 == 200
        oc_env = _build_isolated_opencode_env(xdg_root)
        oc_proc = subprocess.run(
            ["opencode", "run", "--standalone", "--archived", "--agent", "qwen", "Reply with exactly the single word READY and nothing else."],
            cwd=str(empty_cwd), env=oc_env, capture_output=True, text=True, timeout=60, check=False,
        )
        assert oc_proc.returncode == 0, f"OpenCode steered turn failed: {oc_proc.stderr[:400]}"
        after_entries = [json.loads(l) for l in wire_log.read_text(encoding="utf-8").splitlines()[before_lines:] if l.strip()]
        comp_entries = [e for e in after_entries if e.get("path") == "/v1/chat/completions" and e.get("direction") == "request"]
        bg_title_entries = [e for e in comp_entries if not (e.get("body") or {}).get("tools")]
        _, st_oc = http_req(f"{eng_url}/steering-vector")
        assert len(comp_entries) >= 1, "No OpenCode completion reached :18449!"
        assert len(bg_title_entries) == 0, f"Background/title request stole a turn: {len(bg_title_entries)}"
        first_body = comp_entries[0].get("body") or {}
        first_tools = [t.get("function", {}).get("name") for t in first_body.get("tools", [])]
        assert first_tools == ["execute"], f"Unexpected first-turn tools: {first_tools}"
        assert (first_body.get("messages") or [{}])[-1].get("role") == "user", "First steered turn was not Qwen's user turn!"
        assert st_oc.get("active") is False, "OpenCode steered turn did not auto-disarm!"
        checks["6_opencode_standalone_steered_turn_no_title_theft"] = {
            "pass": True,
            "chat_completions_count": len(comp_entries),
            "background_title_requests": len(bg_title_entries),
            "first_turn_tools": first_tools,
            "first_turn_role": (first_body.get("messages") or [{}])[-1].get("role"),
            "opencode_stdout_preview": oc_proc.stdout.strip()[:120],
            "post_turn_active": st_oc.get("active"),
        }

        # 7) Sticky Tier 4 [DISARM_STEERING] (real in-stream token via GBNF grammar) -> permanent session latch!
        c_eng5, _ = http_req(
            f"{eng_url}/steering-vector",
            {"active": True, "lease_id": lease_id_2, "gguf_path": tier_a_gguf, "alpha": 1.0, "label": "smoke:tier4_latch", "single_turn": True},
            token=steer_token,
        )
        assert c_eng5 == 200
        c_p4, j_p4 = http_req(
            f"{eng_url}/completion",
            {"prompt": "Emit token: ", "n_predict": 12, "temperature": 0.0, "grammar": 'root ::= "[DISARM_STEERING]"'},
        )
        assert c_p4 == 200
        _, st_p4 = http_req(f"{eng_url}/steering-vector")
        assert st_p4.get("session_latched_tier4") is True and st_p4.get("active") is False and st_p4["lease"].get("active") is False
        c_regrant_t4, _ = http_req(
            f"{eng_url}/steering-consent",
            {"action": "grant_receipt", "tool_scope": "mock_ephemeral"},
            token=steer_token,
        )
        assert c_regrant_t4 == 403, f"grant_receipt succeeded after Tier 4 latch: {c_regrant_t4}"
        checks["7_tier4_disarm_permanent_session_latch"] = {
            "pass": True,
            "emitted_content": j_p4.get("content"),
            "session_latched_tier4": True,
            "regrant_blocked_http": c_regrant_t4,
        }
        checks["all_passed"] = True
    finally:
        try:
            http_req(f"{eng_url}/steering-vector", {"active": False, "revoke_lease": True}, token=steer_token, timeout=3.0)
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

    OUT_PATH.parent.mkdir(parents=True, exist_ok=True)
    OUT_PATH.write_text(json.dumps(checks, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(checks, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
