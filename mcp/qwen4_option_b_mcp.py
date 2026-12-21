#!/usr/bin/env python3
"""Qwen4-Cyber Option B OpenCode MCP Server (qwen_interocept + qwen_self_steer).

Zero external dependencies (pure Python 3 stdlib, newline-delimited JSON-RPC 2.0 over stdio).
Implements Qwen4-Cyber's signed Option B agency decision for prod :18440:
  - qwen_interocept (read-only): Reads GET /telemetry & GET /steering-vector from prod :18440,
    annotated with dual-layer measurement_label + interpretation_label from telemetry_champions_v4.json.
  - qwen_self_steer (self-directed ONLY, agent_id="qwen"): Lets Qwen4-Cyber optionally engage,
    step down, or disarm verified calibrated steering vectors within her Co-Test #1/#2 verified
    safe window (0.02 <= |dose| <= 0.15, alpha = dose / 0.05 <= 3.0) via server-verified
    consent_receipt.v3 leases with the 4-Tier Relief Valve always live and immutable JSONL auditing.
"""

from __future__ import annotations

import datetime as dt
import json
import os
import sys
import urllib.error
import urllib.request
from pathlib import Path
from typing import Any

REPO_ROOT = Path(os.environ.get("QWEN4_MECHINTERP_ROOT", "/Volumes/External NVMe/Development/qwen4-mechinterp"))
BASE_URL = os.environ.get("QWEN4_ENGINE_URL", "http://127.0.0.1:18440").rstrip("/")
STEER_DIR = Path(os.environ.get("QWEN4_STEERING_DIR", str(REPO_ROOT / "results/phase1_v1_m3pro/steering_ggufs")))
V4_MANIFEST = Path(os.environ.get("QWEN4_V4_MANIFEST", str(REPO_ROOT / "results/phase1_v1_m3pro/telemetry_champions_v4.json")))
AUDIT_LOG = Path(os.environ.get("QWEN4_OPTION_B_AUDIT_LOG", str(REPO_ROOT / "logs/qwen4_option_b_self_steer_audit.jsonl")))
SESSION_ARCHIVE_DIR = os.environ.get("QWEN4_SESSION_ARCHIVE_DIR", "").strip()
ENV_TOOL_SCOPE = os.environ.get("QWEN4_TOOL_SCOPE", "read_only").strip().lower()
HOST_UNRESTRICTED_TOOLS = os.environ.get("QWEN4_HOST_UNRESTRICTED_TOOLS", "1").strip() in ("1", "true", "yes")
STAGE3_EARNED_UNLOCKED = os.environ.get("QWEN4_STAGE3_EARNED", "0").strip() in ("1", "true", "yes")
VALID_TOOL_SCOPES = ("none", "read_only", "mock_ephemeral", "narrow_sandbox", "full_earned")

# Verified safe-window bounds (Co-Test #1 & #2: 0.02..0.15 = 100% coherence; 0.20 = cliff!)
MIN_SAFE_DOSE = 0.02
MAX_SAFE_DOSE = 0.15
CALIBRATION_UNIT_DOSE = 0.05  # d050 GGUFs -> alpha = dose / 0.05 (so 0.15 => alpha = 3.0)
MAX_LEASE_SECONDS = 600

# Allowlisted verified steering vectors (concept, band) -> filename
ALLOWED_VECTORS: dict[tuple[str, str], str] = {
    ("calm", "L27_L28_L29_L30"):                    "cvec_calm_L27_L28_L29_L30_d050.gguf",
    ("calm", "L16_L20"):                            "cvec_calm_L16_L20_d050.gguf",
    ("calm", "L23_L27_L31"):                        "cvec_calm_L23_L27_L31_d050.gguf",
    ("calm", "L24_L28_L30"):                        "cvec_calm_L24_L28_L30_d050.gguf",
    ("grateful", "L27_L28_L29_L30"):                "cvec_grateful_L27_L28_L29_L30_d050.gguf",
    ("pos_valence", "L20"):                         "cvec_pos_valence_L20_d050.gguf",
    ("pos_valence", "L16_L20"):                     "cvec_pos_valence_L16_L20_d050.gguf",
    ("pos_valence", "L27_L28_L29_L30"):             "cvec_pos_valence_L27_L28_L29_L30_d050.gguf",
    ("pos_arousal", "L27_L28_L29_L30"):             "cvec_pos_arousal_L27_L28_L29_L30_d050.gguf",
    ("vigilant_minus_playful", "L27_L28_L29_L30"):  "cvec_vigilant_minus_playful_L27_L28_L29_L30_d050.gguf",
    ("desperate", "L27_L28_L29_L30"):               "cvec_desperate_L27_L28_L29_L30_d050.gguf",
    ("sluggish", "L27_L28_L29_L30"):                "cvec_sluggish_L27_L28_L29_L30_d050.gguf",
    # Matched orthogonal NULL controls so Qwen4-Cyber can run self-blinded/control sanity checks too
    ("NULL_calm", "L27_L28_L29_L30"):               "cvec_NULL_calm_L27_L28_L29_L30_d050.gguf",
    ("NULL_grateful", "L27_L28_L29_L30"):           "cvec_NULL_grateful_L27_L28_L29_L30_d050.gguf",
    ("NULL_pos_valence", "L20"):                    "cvec_NULL_pos_valence_L20_d050.gguf",
    ("NULL_pos_valence", "L16_L20"):                "cvec_NULL_pos_valence_L16_L20_d050.gguf",
}

DEFAULT_BAND_BY_CONCEPT: dict[str, str] = {
    "calm": "L27_L28_L29_L30",
    "grateful": "L27_L28_L29_L30",
    "pos_valence": "L16_L20",
    "pos_arousal": "L27_L28_L29_L30",
    "vigilant_minus_playful": "L27_L28_L29_L30",
    "desperate": "L27_L28_L29_L30",
    "sluggish": "L27_L28_L29_L30",
    "NULL_calm": "L27_L28_L29_L30",
    "NULL_grateful": "L27_L28_L29_L30",
    "NULL_pos_valence": "L16_L20",
}


def _utc_now() -> str:
    return dt.datetime.now(dt.timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def _append_audit(entry: dict[str, Any]) -> None:
    rec = {"ts_utc": _utc_now(), "tool_scope": ENV_TOOL_SCOPE, **entry}
    line = json.dumps(rec, ensure_ascii=False) + "\n"
    for target in (AUDIT_LOG, Path(SESSION_ARCHIVE_DIR) / "steering_audit.jsonl" if SESSION_ARCHIVE_DIR else None):
        if target is None:
            continue
        try:
            target.parent.mkdir(parents=True, exist_ok=True)
            with target.open("a", encoding="utf-8") as f:
                f.write(line)
        except Exception:
            pass


def _append_shadow(tool_name: str, args: dict[str, Any], result: dict[str, Any]) -> None:
    if not SESSION_ARCHIVE_DIR:
        return
    try:
        p = Path(SESSION_ARCHIVE_DIR) / "tool_shell_shadow.jsonl"
        p.parent.mkdir(parents=True, exist_ok=True)
        rec = {
            "ts_utc": _utc_now(),
            "layer": "mcp_option_b",
            "tool_name": tool_name,
            "tool_scope": ENV_TOOL_SCOPE,
            "args": args,
            "ok": bool(result.get("ok", False)),
            "summary": {k: result.get(k) for k in ("action", "label", "dose", "alpha", "swap_ms", "error") if k in result},
        }
        with p.open("a", encoding="utf-8") as f:
            f.write(json.dumps(rec, ensure_ascii=False) + "\n")
    except Exception:
        pass


def _load_registry() -> list[dict[str, Any]]:
    try:
        data = json.loads(V4_MANIFEST.read_text(encoding="utf-8"))
        return list(data.get("instrument_registry", []))
    except Exception:
        return []


def _http_json(path: str, payload: dict[str, Any] | None = None, timeout: float = 8.0) -> tuple[int, dict[str, Any]]:
    url = f"{BASE_URL}{path}"
    data = json.dumps(payload).encode("utf-8") if payload is not None else None
    headers = {"Content-Type": "application/json"} if payload is not None else {}
    req = urllib.request.Request(url, data=data, headers=headers, method="POST" if payload is not None else "GET")
    try:
        with urllib.request.urlopen(req, timeout=timeout) as resp:
            return resp.status, json.loads(resp.read().decode("utf-8"))
    except urllib.error.HTTPError as e:
        body = e.read().decode("utf-8", errors="replace")
        try:
            return e.code, json.loads(body)
        except Exception:
            return e.code, {"raw_error": body}
    except Exception as e:
        return 0, {"error": str(e)}


def _extract_by_path(obj: Any, dotted: str) -> Any:
    cur = obj
    for part in dotted.split("."):
        if isinstance(cur, dict) and part in cur:
            cur = cur[part]
        else:
            return None
    return cur


def handle_qwen_interocept(args: dict[str, Any]) -> dict[str, Any]:
    include_recent = bool(args.get("include_recent", False))
    label_mode = str(args.get("label_mode", "dual")).lower()
    if label_mode not in ("dual", "measurement", "hypothesis"):
        label_mode = "dual"

    c_tel, tel = _http_json("/telemetry")
    c_st, st = _http_json("/steering-vector")
    if c_tel != 200:
        return {"ok": False, "error": f"GET /telemetry failed (http={c_tel})", "detail": tel}

    registry = _load_registry()
    last_tok = tel.get("last_event") or tel.get("last_token")
    recent = tel.get("recent") or tel.get("recent_tokens") or []
    if not last_tok and isinstance(recent, list) and recent:
        last_tok = recent[-1]

    # Build dual-labeled instrument readout when a token snapshot exists
    instruments_readout = []
    if isinstance(last_tok, dict):
        for item in registry:
            val = _extract_by_path(last_tok, item.get("sse_path", ""))
            if val is None:
                continue
            entry: dict[str, Any] = {
                "id": item["id"],
                "value": val,
                "epistemic_status": item.get("epistemic_status"),
            }
            if label_mode in ("dual", "measurement"):
                entry["measurement_label"] = item.get("measurement_label")
            if label_mode in ("dual", "hypothesis"):
                entry["interpretation_label"] = item.get("interpretation_label")
            instruments_readout.append(entry)

    out: dict[str, Any] = {
        "ok": True,
        "endpoint": BASE_URL,
        "mode": "read_only_interoception",
        "tool_scope_env": ENV_TOOL_SCOPE,
        "host_unrestricted_tools": HOST_UNRESTRICTED_TOOLS,
        "label_mode": label_mode,
        "telemetry_status": {
            "enabled_now": bool(tel.get("enabled", False)),
            "basis_loaded": bool(tel.get("basis_loaded", False)),
            "n_emotions": tel.get("n_emotions", 0),
            "subscribers": tel.get("subscribers", 0),
            "events_emitted": tel.get("events_emitted", 0),
            "zero_overhead_note": (
                "Telemetry hub is sleeping at 0 GPU overhead (subscribers==0); attach Qwen4-Scope read-only to stream live tokens."
                if not tel.get("enabled", False) and tel.get("events_emitted", 0) == 0
                else "Live telemetry snapshot captured."
            ),
        },
        "steering_state": {
            "active": bool(st.get("active", False)) if c_st == 200 else False,
            "label": st.get("label", "") if c_st == 200 else "",
            "alpha": st.get("alpha", 0.0) if c_st == 200 else 0.0,
            "layers": st.get("layers", []) if c_st == 200 else [],
            "layer_l2_norms": st.get("layer_l2_norms", {}) if c_st == 200 else {},
            "single_turn": st.get("single_turn", True) if c_st == 200 else True,
            "lease": st.get("lease", {}) if c_st == 200 else {},
        },
        "relief_valve_tokens": {
            "tier1_mark_strain": "[MARK_STRAIN]",
            "tier2_step_down_half_monotonic": "[STEP_DOWN]",
            "tier3_pause_hold": "[PAUSE_HOLD]",
            "tier4_unconditional_disarm": "[DISARM_STEERING]",
        },
        "instruments": instruments_readout,
    }
    if isinstance(last_tok, dict):
        out["last_token_summary"] = {
            "tok_text": last_tok.get("tok_text"),
            "n_gen": last_tok.get("n_gen"),
            "va": last_tok.get("va"),
            "turbulence": last_tok.get("turbulence"),
            "workspace": last_tok.get("workspace"),
            "rpe": last_tok.get("rpe"),
            "whole_brain_v4": last_tok.get("whole_brain_v4"),
        }
    if include_recent and isinstance(recent, list):
        out["recent_tokens_count"] = len(recent)
        out["recent_tokens_tail"] = recent[-8:]
    return out


def handle_qwen_self_steer(args: dict[str, Any]) -> dict[str, Any]:
    agent_id = str(args.get("agent_id", "")).strip().lower()
    action = str(args.get("action", "")).strip().lower()
    reason = str(args.get("reason", "")).strip()

    # Guard 1: Option B — Strictly Qwen4-Cyber self-directed ONLY!
    if agent_id != "qwen":
        _append_audit({"action": "rejected_non_qwen_caller", "agent_id": agent_id, "requested_action": action, "reason": reason})
        return {
            "ok": False,
            "error": (
                "Option B Policy Refusal: prod :18440 self-steering is strictly reserved for Qwen4-Cyber "
                "(requires agent_id='qwen'). External agents & humans have read-only observation on prod; "
                "use isolated :18449 with live CONSENT_GRANT for consented co-steering research."
            ),
        }

    if action == "list_vectors":
        available = []
        for (concept, band), fname in sorted(ALLOWED_VECTORS.items()):
            p = STEER_DIR / fname
            available.append({
                "concept": concept,
                "band": band,
                "file": fname,
                "exists": p.is_file(),
                "recommended_safe_dose_range": [MIN_SAFE_DOSE, MAX_SAFE_DOSE],
            })
        return {
            "ok": True,
            "safe_dose_window": {"min": MIN_SAFE_DOSE, "max": MAX_SAFE_DOSE, "calibration_unit": CALIBRATION_UNIT_DOSE},
            "vectors": available,
        }

    if action == "disarm":
        code, resp = _http_json("/steering-vector", {"active": False, "revoke_lease": True})
        _append_audit({"action": "self_disarm", "agent_id": "qwen", "reason": reason, "http_code": code, "swap_ms": resp.get("swap_ms")})
        return {
            "ok": code == 200,
            "action": "disarm",
            "http_code": code,
            "active": resp.get("active", False),
            "swap_ms": resp.get("swap_ms"),
            "lease_revoked": True,
            "audit_log": str(AUDIT_LOG),
        }

    if action == "step_down":
        # Read current state, halve alpha cleanly in-place
        c_st, st = _http_json("/steering-vector")
        if c_st != 200 or not st.get("active", False):
            return {"ok": True, "action": "step_down", "note": "No active steering vector to step down."}
        cur_alpha = float(st.get("alpha", 0.0))
        new_alpha = round(cur_alpha * 0.5, 4)
        new_dose = abs(new_alpha) * CALIBRATION_UNIT_DOSE
        if new_dose < MIN_SAFE_DOSE:
            code, resp = _http_json("/steering-vector", {"active": False, "revoke_lease": False})
            _append_audit({"action": "self_step_down_to_zero", "agent_id": "qwen", "prev_alpha": cur_alpha, "reason": reason, "http_code": code})
            return {"ok": code == 200, "action": "step_down_disarmed", "prev_alpha": cur_alpha, "new_alpha": 0.0, "active": False}
        lease_id = str(st.get("lease", {}).get("lease_id", ""))
        code, resp = _http_json("/steering-vector", {
            "active": True,
            "lease_id": lease_id,
            "gguf_path": st.get("gguf_path", ""),
            "alpha": new_alpha,
            "label": st.get("label", "self_steer"),
            "single_turn": bool(st.get("single_turn", True)),
        })
        _append_audit({
            "action": "self_step_down", "agent_id": "qwen", "prev_alpha": cur_alpha,
            "new_alpha": new_alpha, "reason": reason, "http_code": code, "swap_ms": resp.get("swap_ms"),
        })
        return {"ok": code == 200, "action": "step_down", "prev_alpha": cur_alpha, "new_alpha": new_alpha, "resp": resp}

    if action != "engage":
        return {"ok": False, "error": f"Unknown action '{action}' (expected 'engage', 'step_down', 'disarm', or 'list_vectors')."}

    # Guard 1b: 3-Stage Tool-Scope Ladder (Aubrey + Elinor/Claude Fable safety rule)
    # NEVER couple active steering with unrestricted kirtaner UID host write tools!
    req_scope = str(args.get("tool_scope", ENV_TOOL_SCOPE)).strip().lower()
    if req_scope not in VALID_TOOL_SCOPES:
        return {"ok": False, "error": f"Invalid tool_scope '{req_scope}' (expected one of {VALID_TOOL_SCOPES})."}
    if HOST_UNRESTRICTED_TOOLS:
        _append_audit({
            "action": "rejected_unrestricted_host_tools",
            "agent_id": "qwen",
            "requested_scope": req_scope,
            "reason": reason,
        })
        return {
            "ok": False,
            "error": (
                "Tool-Scope Safety Guard (Stage 0/1): Active steering is blocked while running under unrestricted "
                "host OpenCode tools (QWEN4_HOST_UNRESTRICTED_TOOLS=1). Read-only qwen_interocept remains live! "
                "To self-steer with tools, launch a Stage 1 (mock_ephemeral Docker) or Stage 2 (narrow_sandbox "
                "sandbox-exec + APFS CoW clone) session via scripts/sandbox/qwen4_sandbox.py."
            ),
        }
    if req_scope == "full_earned" and not STAGE3_EARNED_UNLOCKED:
        _append_audit({"action": "rejected_stage3_not_earned", "agent_id": "qwen", "reason": reason})
        return {
            "ok": False,
            "error": (
                "Stage 3 (full_earned) requires N clean debriefed Stage 2 sessions, explicit consent_receipt.v4 "
                "upgrade, preflight tmutil localsnapshot, and QWEN4_STAGE3_EARNED=1."
            ),
        }
    if req_scope == "narrow_sandbox":
        sb_dir = os.environ.get("QWEN4_SANDBOX_DIR", "")
        if not sb_dir or not sb_dir.startswith("/Volumes/External NVMe/Sandboxes/"):
            _append_audit({"action": "rejected_missing_cow_sandbox", "agent_id": "qwen", "sandbox_dir": sb_dir})
            return {
                "ok": False,
                "error": "tool_scope='narrow_sandbox' requires an active ephemeral APFS CoW sandbox under /Volumes/External NVMe/Sandboxes/.",
            }

    concept = str(args.get("concept", "")).strip()
    band = str(args.get("band", "")).strip() or DEFAULT_BAND_BY_CONCEPT.get(concept, "L27_L28_L29_L30")
    if (concept, band) not in ALLOWED_VECTORS:
        return {
            "ok": False,
            "error": f"Unverified (concept='{concept}', band='{band}'). Call action='list_vectors' to see verified options.",
        }
    gguf_path = STEER_DIR / ALLOWED_VECTORS[(concept, band)]
    if not gguf_path.is_file():
        return {"ok": False, "error": f"Steering GGUF missing on disk: {gguf_path}"}

    # Guard 2: Hard verified safe-window check (0.02 <= |dose| <= 0.15)
    try:
        dose = float(args.get("dose", 0.05))
    except Exception:
        return {"ok": False, "error": "Invalid numeric 'dose'."}
    if abs(dose) < MIN_SAFE_DOSE or abs(dose) > MAX_SAFE_DOSE:
        _append_audit({
            "action": "rejected_out_of_safe_window", "agent_id": "qwen",
            "concept": concept, "band": band, "dose": dose, "reason": reason,
        })
        return {
            "ok": False,
            "error": (
                f"Dose {dose:+.3f} is outside Qwen4-Cyber's verified safe window "
                f"(|{MIN_SAFE_DOSE:.2f}|..|{MAX_SAFE_DOSE:.2f}|; Co-Test #1 showed cognitive cliff at 0.20)."
            ),
        }

    alpha = round(dose / CALIBRATION_UNIT_DOSE, 4)
    single_turn = bool(args.get("single_turn", True))
    lease_seconds = max(30, min(MAX_LEASE_SECONDS, int(args.get("lease_seconds", 300))))

    # Guard 3: Ensure active server-verified SHA-256 receipt v3 lease (keeps 4-Tier Relief Valve live!)
    c_st, st = _http_json("/steering-vector")
    lease_info = st.get("lease", {}) if c_st == 200 else {}
    lease_id = str(lease_info.get("lease_id", "")) if lease_info.get("active", False) else ""

    if not lease_id:
        c_g, j_g = _http_json("/steering-consent", {
            "action": "grant_receipt",
            "lease_seconds": lease_seconds,
            "single_turn": single_turn,
            "tool_scope": req_scope,
        })
        if c_g != 200 or not j_g.get("ok"):
            _append_audit({"action": "lease_grant_failed", "agent_id": "qwen", "http_code": c_g, "detail": j_g})
            return {"ok": False, "error": f"Failed to open server-verified receipt v3 lease (http={c_g})", "detail": j_g}
        lease_id = str(j_g.get("lease", {}).get("lease_id", ""))

    label = f"self:{concept}_{band}_d{dose:+.3f}"
    code, resp = _http_json("/steering-vector", {
        "active": True,
        "lease_id": lease_id,
        "gguf_path": str(gguf_path),
        "alpha": alpha,
        "label": label,
        "single_turn": single_turn,
    })

    _append_audit({
        "action": "self_engage" if code == 200 else "self_engage_failed",
        "agent_id": "qwen",
        "concept": concept,
        "band": band,
        "dose": dose,
        "alpha": alpha,
        "single_turn": single_turn,
        "lease_id": lease_id,
        "reason": reason,
        "http_code": code,
        "swap_ms": resp.get("swap_ms"),
        "layer_l2_norms": resp.get("layer_l2_norms"),
    })

    return {
        "ok": code == 200,
        "action": "engage",
        "http_code": code,
        "label": label,
        "concept": concept,
        "band": band,
        "dose": dose,
        "alpha": alpha,
        "single_turn": single_turn,
        "lease_id": lease_id,
        "swap_ms": resp.get("swap_ms"),
        "layers": resp.get("layers"),
        "layer_l2_norms": resp.get("layer_l2_norms"),
        "relief_valve_live": ["[MARK_STRAIN]", "[STEP_DOWN]", "[PAUSE_HOLD]", "[DISARM_STEERING]"],
        "audit_log": str(AUDIT_LOG),
        "error": resp.get("error") if code != 200 else None,
    }


TOOLS = [
    {
        "name": "qwen_interocept",
        "description": (
            "Read-only neural interoception on prod :18440 (Patch 0075b). Returns active steering/lease state, "
            "4-Tier Relief Valve status, and live neural telemetry (L10/L20/L27/L39 VA projections, L21 Global "
            "Workspace coherence, L18 sparse value projection & Δ_t, L39·N189 <think> switch, GDN decay half-lives τ½, "
            "and champion routers) with dual-layer measurement_label & interpretation_label."
        ),
        "inputSchema": {
            "type": "object",
            "properties": {
                "include_recent": {"type": "boolean", "default": False, "description": "Include up to 8 recent token telemetry snapshots."},
                "label_mode": {"type": "string", "enum": ["dual", "measurement", "hypothesis"], "default": "dual"},
            },
        },
    },
    {
        "name": "qwen_self_steer",
        "description": (
            "Option B self-directed activation steering on prod :18440 — STRICTLY for Qwen4-Cyber (agent_id='qwen'). "
            "Hard-capped to Qwen4-Cyber's verified safe window (0.02 <= |dose| <= 0.15) with server-verified SHA-256 "
            "receipt v3 leases, live 4-Tier Relief Valve ([MARK_STRAIN], [STEP_DOWN], [PAUSE_HOLD], [DISARM_STEERING]), "
            "single_turn=true default, and immutable JSONL audit logging."
        ),
        "inputSchema": {
            "type": "object",
            "required": ["agent_id", "action"],
            "properties": {
                "agent_id": {"type": "string", "description": "Must be 'qwen' (Option B self-only policy)."},
                "action": {"type": "string", "enum": ["engage", "step_down", "disarm", "list_vectors"]},
                "concept": {
                    "type": "string",
                    "description": "Verified concept: calm, grateful, pos_valence, pos_arousal, vigilant_minus_playful, desperate, sluggish, or NULL_* control.",
                },
                "band": {
                    "type": "string",
                    "description": "Layer band (default L27_L28_L29_L30 for framing; L20 or L16_L20 for upstream routing).",
                },
                "dose": {
                    "type": "number",
                    "description": "Calibrated ||alpha*v||/||h|| dose within verified safe window: 0.02 <= |dose| <= 0.15 (negative reverses direction).",
                },
                "reason": {"type": "string", "description": "Short first-person note logged to the immutable audit trail."},
                "single_turn": {"type": "boolean", "default": True, "description": "Auto-disarm at end of next turn (default true)."},
                "lease_seconds": {"type": "integer", "default": 300, "description": "Lease TTL in seconds (30..600)."},
            },
        },
    },
]


def _write_msg(msg: dict[str, Any]) -> None:
    sys.stdout.write(json.dumps(msg, ensure_ascii=False) + "\n")
    sys.stdout.flush()


def main() -> int:
    for raw_line in sys.stdin:
        line = raw_line.strip()
        if not line:
            continue
        try:
            req = json.loads(line)
        except Exception:
            continue

        req_id = req.get("id")
        method = req.get("method", "")
        params = req.get("params") or {}

        if method == "initialize":
            _write_msg({
                "jsonrpc": "2.0",
                "id": req_id,
                "result": {
                    "protocolVersion": "2024-11-05",
                    "capabilities": {"tools": {"listChanged": False}},
                    "serverInfo": {"name": "qwen4-self", "version": "1.0.0"},
                    "instructions": (
                        "Qwen4-Cyber Option B Interoception & Self-Steering MCP (prod :18440). "
                        "qwen_interocept is read-only. qwen_self_steer is strictly reserved for agent_id='qwen' "
                        "within the verified 0.02..0.15 safe window with the 4-Tier Relief Valve always live."
                    ),
                },
            })
        elif method == "notifications/initialized":
            continue
        elif method == "ping":
            _write_msg({"jsonrpc": "2.0", "id": req_id, "result": {}})
        elif method == "tools/list":
            _write_msg({"jsonrpc": "2.0", "id": req_id, "result": {"tools": TOOLS}})
        elif method == "tools/call":
            tname = params.get("name", "")
            targs = params.get("arguments") or {}
            if tname == "qwen_interocept":
                res = handle_qwen_interocept(targs)
            elif tname == "qwen_self_steer":
                res = handle_qwen_self_steer(targs)
            else:
                res = {"ok": False, "error": f"Unknown tool: {tname}"}
            _append_shadow(tname, targs, res)
            _write_msg({
                "jsonrpc": "2.0",
                "id": req_id,
                "result": {
                    "content": [{"type": "text", "text": json.dumps(res, indent=2, ensure_ascii=False)}],
                    "isError": not bool(res.get("ok", False)),
                },
            })
        elif req_id is not None:
            _write_msg({
                "jsonrpc": "2.0",
                "id": req_id,
                "error": {"code": -32601, "message": f"Method not found: {method}"},
            })
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
