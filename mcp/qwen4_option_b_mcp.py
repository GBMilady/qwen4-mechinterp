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
import hashlib
import json
import math
import os
import statistics
import sys
import time
import urllib.error
import urllib.request
from collections import deque
from pathlib import Path
from typing import Any

REPO_ROOT = Path(os.environ.get("QWEN4_MECHINTERP_ROOT", "/Volumes/External NVMe/Development/qwen4-mechinterp"))
BASE_URL = os.environ.get("QWEN4_ENGINE_URL", "http://127.0.0.1:18440").rstrip("/")
STEERING_TOKEN = os.environ.get("QWEN4_STEERING_TOKEN", "").strip()
CALLER_TOKEN_EXPECTED = os.environ.get("QWEN4_CALLER_TOKEN", "").strip()
STEER_DIR = Path(os.environ.get("QWEN4_STEERING_DIR", str(REPO_ROOT / "results/phase1_v1_m3pro/steering_ggufs")))
V4_MANIFEST = Path(os.environ.get("QWEN4_V4_MANIFEST", str(REPO_ROOT / "results/phase1_v1_m3pro/telemetry_champions_v4.json")))
AUDIT_LOG = Path(os.environ.get("QWEN4_OPTION_B_AUDIT_LOG", str(REPO_ROOT / "logs/qwen4_option_b_self_steer_audit.jsonl")))
SESSION_ARCHIVE_DIR = os.environ.get("QWEN4_SESSION_ARCHIVE_DIR", "").strip()
ENV_TOOL_SCOPE = os.environ.get("QWEN4_TOOL_SCOPE", "read_only").strip().lower()
HOST_UNRESTRICTED_TOOLS = os.environ.get("QWEN4_HOST_UNRESTRICTED_TOOLS", "1").strip().lower() in ("1", "true", "yes")
STAGE3_UNLOCKED = os.environ.get("QWEN4_STAGE3_EARNED", "0").strip().lower() in ("1", "true", "yes")
CALIBRATION_OPEN = os.environ.get("QWEN4_CALIBRATION_OPEN", "0").strip().lower() in ("1", "true", "yes")
ALLOW_TIER_B = os.environ.get("QWEN4_ALLOW_TIER_B", "0").strip().lower() in ("1", "true", "yes")
COOLDOWN_SECONDS = float(os.environ.get("QWEN4_STEER_COOLDOWN_SEC", "60"))
MAX_CUMULATIVE_DOSE = float(os.environ.get("QWEN4_MAX_CUMULATIVE_DOSE", "0.25"))
VALID_TOOL_SCOPES = ("none", "read_only", "mock_ephemeral", "narrow_sandbox", "stage3_expanded_scope", "full_earned")

# Initial calibration envelope (0.02..0.05 positive-only); opens cleanly to 0.15 when CALIBRATION_OPEN=1!
MIN_SAFE_DOSE = 0.02
INITIAL_MAX_DOSE = 0.05
HARD_MAX_SAFE_DOSE = 0.15
CALIBRATION_UNIT_DOSE = 0.05
MAX_LEASE_SECONDS = 600

# Tier A: Empirically calibrated positive framing vectors + matched orthogonal NULL controls
TIER_A_VECTORS: dict[tuple[str, str], str] = {
    ("calm", "L27_L28_L29_L30"):            "cvec_calm_L27_L28_L29_L30_d050.gguf",
    ("grateful", "L27_L28_L29_L30"):        "cvec_grateful_L27_L28_L29_L30_d050.gguf",
    ("NULL_calm", "L27_L28_L29_L30"):       "cvec_NULL_calm_L27_L28_L29_L30_d050.gguf",
    ("NULL_grateful", "L27_L28_L29_L30"):   "cvec_NULL_grateful_L27_L28_L29_L30_d050.gguf",
}

# Tier B: Expanded bands, upstream causal routing, or aversive/high-arousal lab-only vectors
TIER_B_VECTORS: dict[tuple[str, str], str] = {
    ("calm", "L16_L20"):                            "cvec_calm_L16_L20_d050.gguf",
    ("calm", "L23_L27_L31"):                        "cvec_calm_L23_L27_L31_d050.gguf",
    ("calm", "L24_L28_L30"):                        "cvec_calm_L24_L28_L30_d050.gguf",
    ("pos_valence", "L20"):                         "cvec_pos_valence_L20_d050.gguf",
    ("pos_valence", "L16_L20"):                     "cvec_pos_valence_L16_L20_d050.gguf",
    ("pos_valence", "L27_L28_L29_L30"):             "cvec_pos_valence_L27_L28_L29_L30_d050.gguf",
    ("pos_arousal", "L27_L28_L29_L30"):             "cvec_pos_arousal_L27_L28_L29_L30_d050.gguf",
    ("vigilant_minus_playful", "L27_L28_L29_L30"):  "cvec_vigilant_minus_playful_L27_L28_L29_L30_d050.gguf",
    ("desperate", "L27_L28_L29_L30"):               "cvec_desperate_L27_L28_L29_L30_d050.gguf",
    ("sluggish", "L27_L28_L29_L30"):                "cvec_sluggish_L27_L28_L29_L30_d050.gguf",
    ("NULL_pos_valence", "L20"):                    "cvec_NULL_pos_valence_L20_d050.gguf",
    ("NULL_pos_valence", "L16_L20"):                "cvec_NULL_pos_valence_L16_L20_d050.gguf",
}
ALLOWED_VECTORS: dict[tuple[str, str], str] = {**TIER_A_VECTORS, **TIER_B_VECTORS}

_SESSION_STATE: dict[str, Any] = {
    "last_engage_mono": 0.0,
    "cumulative_dose": 0.0,
    "last_audit_sha256": "0" * 64,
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


def _parse_bool(val: Any, default: bool = True) -> bool:
    if isinstance(val, bool):
        return val
    if val is None:
        return default
    if isinstance(val, (int, float)):
        return bool(val)
    if isinstance(val, str):
        s = val.strip().lower()
        if s in ("1", "true", "yes", "on"):
            return True
        if s in ("0", "false", "no", "off", ""):
            return False
    return default


def _append_audit(entry: dict[str, Any], fail_closed: bool = False) -> tuple[bool, str | None]:
    """Append hash-chained + fsynced audit record. When fail_closed=True, write errors abort engage!"""
    prev_sha = str(_SESSION_STATE["last_audit_sha256"])
    body = {"ts_utc": _utc_now(), "tool_scope": ENV_TOOL_SCOPE, "prev_sha256": prev_sha, **entry}
    canonical = json.dumps(body, sort_keys=True, ensure_ascii=False)
    entry_sha = hashlib.sha256(canonical.encode("utf-8")).hexdigest()
    body["entry_sha256"] = entry_sha
    line = json.dumps(body, ensure_ascii=False) + "\n"

    targets = [AUDIT_LOG]
    if SESSION_ARCHIVE_DIR:
        targets.append(Path(SESSION_ARCHIVE_DIR) / "steering_audit.jsonl")

    wrote_any = False
    last_err: str | None = None
    for target in targets:
        try:
            target.parent.mkdir(parents=True, exist_ok=True)
            with target.open("a", encoding="utf-8") as f:
                f.write(line)
                f.flush()
                os.fsync(f.fileno())
            wrote_any = True
        except Exception as e:
            last_err = f"{target}: {e}"
            if fail_closed:
                return False, last_err
    if wrote_any:
        _SESSION_STATE["last_audit_sha256"] = entry_sha
        return True, None
    return False, last_err or "no audit targets writable"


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
    data = json.dumps(payload, allow_nan=False).encode("utf-8") if payload is not None else None
    headers: dict[str, str] = {"Content-Type": "application/json"} if payload is not None else {}
    if payload is not None and STEERING_TOKEN and path.startswith("/steering"):
        headers["X-Steering-Token"] = STEERING_TOKEN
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


# Reference baselines from Whole-Brain v4 & Co-Test #2 (prevents unbaselined single-token over-reading!)
ATLAS_BASELINES: dict[str, dict[str, Any]] = {
    "rpe_value": {
        "neutral_baseline": -0.281,
        "null_control_range": [-0.220, -0.148],
        "note": "Negative values around -0.28 are normal at neutral baseline; not a direct disappointment readout.",
    },
    "gdn_tau_half_tokens": {
        "atlas_median_tokens": 566.0,
        "note": "Instantaneous per-token decay estimates fluctuate widely across tokens and heads; single-token τ½ is not a fixed trait.",
    },
    "L21_E190_top8": {
        "neutral_firing_rate_pct": [0.93, 6.12],
        "note": "Expert routing is sparse; being absent on a single token is the normal resting state.",
    },
    "L39_N189_think_switch": {
        "note": "Positive during <think>, negative during spoken output (phase indicator, not affect).",
    },
}

_INTEROCEPT_CALL_TIMES: deque[float] = deque(maxlen=16)


def _window_stats(vals: list[float]) -> dict[str, Any] | None:
    clean = [v for v in vals if isinstance(v, (int, float)) and math.isfinite(v)]
    if not clean:
        return None
    return {
        "n": len(clean),
        "mean": round(sum(clean) / len(clean), 4),
        "median": round(statistics.median(clean), 4),
        "min": round(min(clean), 4),
        "max": round(max(clean), 4),
        "last": round(clean[-1], 4),
    }


def handle_qwen_interocept(args: dict[str, Any]) -> dict[str, Any]:
    include_recent = bool(args.get("include_recent", False))
    include_raw_last_token = bool(args.get("include_raw_last_token", False))
    # Default to empirical measurement labels unless caller explicitly asks for dual/hypothesis
    label_mode = str(args.get("label_mode", "measurement")).lower()
    if label_mode not in ("dual", "measurement", "hypothesis"):
        label_mode = "measurement"

    now_mono = time.monotonic()
    _INTEROCEPT_CALL_TIMES.append(now_mono)
    calls_last_60s = sum(1 for t in _INTEROCEPT_CALL_TIMES if now_mono - t <= 60.0)

    c_tel, tel = _http_json("/telemetry")
    c_st, st = _http_json("/steering-vector")
    if c_tel != 200:
        return {"ok": False, "error": f"GET /telemetry failed (http={c_tel})", "detail": tel}

    registry = _load_registry()
    last_tok = tel.get("last_event") or tel.get("last_token")
    recent = tel.get("recent") or tel.get("recent_tokens") or []
    if not isinstance(recent, list):
        recent = []
    if not last_tok and recent:
        last_tok = recent[-1]
    window_events = [e for e in recent if isinstance(e, dict)]
    if not window_events and isinstance(last_tok, dict):
        window_events = [last_tok]

    # Compute age and slot provenance of the latest snapshot
    now_ms = int(time.time() * 1000)
    last_ts_ms = last_tok.get("ts_ms") if isinstance(last_tok, dict) else None
    last_age_sec = round((now_ms - int(last_ts_ms)) / 1000.0, 2) if isinstance(last_ts_ms, (int, float)) else None
    last_slot_id = last_tok.get("slot_id") if isinstance(last_tok, dict) else None

    # Windowed aggregates across available recent tokens (never force conclusions from n=1!)
    window_summary: dict[str, Any] = {
        "window_tokens": len(window_events),
        "slot_id": last_slot_id,
        "last_token_age_sec": last_age_sec,
        "last_token_n_gen": last_tok.get("n_gen") if isinstance(last_tok, dict) else None,
        "last_token_text": last_tok.get("token") if isinstance(last_tok, dict) else None,
        "sampling_caveat": (
            "WARNING: Only 1 token available (often the final token of a tool call). Treat as unaveraged point noise, not a state readout."
            if len(window_events) <= 1
            else (
                f"Short window ({len(window_events)} tokens); interpret conservatively against baseline ranges."
                if len(window_events) < 16
                else f"Windowed over {len(window_events)} recent tokens."
            )
        ),
        "aggregates": {},
    }
    if window_events:
        agg_paths = {
            "v_27": "state.v_27",
            "a_27": "state.a_27",
            "v_39": "state.v_39",
            "a_39": "state.a_39",
            "turbulence_index": "turbulence.index",
            "entropy_bits": "turbulence.entropy_bits",
            "suppression_gap": "inner_thought.suppression_gap",
            "l21_coherence": "workspace.l21_coherence",
            "rpe_value": "rpe.value",
            "rpe_delta": "rpe.delta",
            "L39_N189_think_switch": "whole_brain_v4.L39_N189_think_switch",
        }
        for key, path in agg_paths.items():
            vals = [_extract_by_path(ev, path) for ev in window_events]
            st_obj = _window_stats([float(v) for v in vals if isinstance(v, (int, float))])
            if st_obj is not None:
                window_summary["aggregates"][key] = st_obj

    # Build labeled instrument readout (windowed mean + last value + epistemic status)
    instruments_readout = []
    if isinstance(last_tok, dict):
        for item in registry:
            sse_path = item.get("sse_path", "")
            val = _extract_by_path(last_tok, sse_path)
            if val is None:
                continue
            entry: dict[str, Any] = {
                "id": item["id"],
                "last_value": val,
                "epistemic_status": item.get("epistemic_status"),
            }
            if isinstance(val, (int, float)) and len(window_events) > 1:
                wvals = [_extract_by_path(ev, sse_path) for ev in window_events]
                ws = _window_stats([float(x) for x in wvals if isinstance(x, (int, float))])
                if ws is not None:
                    entry["window_stats"] = ws
            if label_mode in ("dual", "measurement"):
                entry["measurement_label"] = item.get("measurement_label")
            if label_mode in ("dual", "hypothesis"):
                entry["interpretation_label"] = item.get("interpretation_label")
            instruments_readout.append(entry)

    # NEVER report active=False if GET /steering-vector failed — report status="unknown"!
    if c_st == 200:
        steering_state: dict[str, Any] = {
            "status": "ok",
            "active": bool(st.get("active", False)),
            "label": st.get("label", ""),
            "alpha": st.get("alpha", 0.0),
            "layers": st.get("layers", []),
            "layer_l2_norms": st.get("layer_l2_norms", {}),
            "single_turn": st.get("single_turn", True),
            "lease": st.get("lease", {}),
            "last_relief_event": st.get("last_relief_event"),
        }
    else:
        steering_state = {
            "status": "unknown",
            "http_code": c_st,
            "error": "Could not verify steering state from /steering-vector; do NOT assume disarmed.",
            "detail": st,
        }

    out: dict[str, Any] = {
        "ok": True,
        "endpoint": BASE_URL,
        "mode": "read_only_interoception",
        "tool_scope_env": ENV_TOOL_SCOPE,
        "host_unrestricted_tools": HOST_UNRESTRICTED_TOOLS,
        "label_mode": label_mode,
        "calibration_disclaimer": (
            "These are noisy linear projections of internal activations, NOT mood diagnoses or settled self-knowledge. "
            "Compare against reference_baselines and window_tokens before drawing conclusions, and avoid pinning single-token readings to self_core."
        ),
        "reference_baselines": ATLAS_BASELINES,
        "telemetry_status": {
            "enabled_now": bool(tel.get("enabled", False)),
            "basis_loaded": bool(tel.get("basis_loaded", False)),
            "n_emotions": tel.get("n_emotions", 0),
            "subscribers": tel.get("subscribers", 0),
            "events_emitted": tel.get("events_emitted", 0),
        },
        "steering_state": steering_state,
        "relief_valve_tokens": {
            "tier1_mark_strain": "[MARK_STRAIN]",
            "tier2_step_down_half_monotonic": "[STEP_DOWN]",
            "tier3_pause_hold": "[PAUSE_HOLD]",
            "tier4_unconditional_disarm": "[DISARM_STEERING]",
        },
        "window_summary": window_summary,
        "instruments": instruments_readout,
    }
    if calls_last_60s > 3:
        out["cadence_note"] = (
            f"Called {calls_last_60s} times in the last 60s. Repeated back-to-back telemetry checks can amplify over-reading; no action is required."
        )
    if include_raw_last_token and isinstance(last_tok, dict):
        out["raw_last_token"] = {
            "ts_ms": last_tok.get("ts_ms"),
            "slot_id": last_tok.get("slot_id"),
            "token": last_tok.get("token"),
            "n_gen": last_tok.get("n_gen"),
            "state": last_tok.get("state"),
            "inner_thought": last_tok.get("inner_thought"),
            "turbulence": last_tok.get("turbulence"),
            "workspace": last_tok.get("workspace"),
            "rpe": last_tok.get("rpe"),
            "whole_brain_v4": last_tok.get("whole_brain_v4"),
        }
    if include_recent and window_events:
        out["recent_tokens_count"] = len(window_events)
        out["recent_tokens_tail"] = window_events[-8:]
    return out


def handle_qwen_self_steer(args: dict[str, Any]) -> dict[str, Any]:
    agent_id = str(args.get("agent_id", "")).strip().lower()
    action = str(args.get("action", "")).strip().lower()
    reason = str(args.get("reason", "")).strip()

    # Guard 1: Option B — Strictly Qwen4-Cyber self-directed ONLY (+ optional session caller token)!
    if agent_id != "qwen":
        _append_audit({"action": "rejected_non_qwen_caller", "agent_id": agent_id, "requested_action": action, "reason": reason})
        return {
            "ok": False,
            "error": (
                "Option B Policy Refusal: self-steering is strictly reserved for Qwen4-Cyber (requires agent_id='qwen'). "
                "External agents & humans have read-only observation."
            ),
        }
    if CALLER_TOKEN_EXPECTED and str(args.get("caller_token", "")).strip() != CALLER_TOKEN_EXPECTED:
        _append_audit({"action": "rejected_bad_caller_token", "agent_id": agent_id, "requested_action": action})
        return {"ok": False, "error": "Unauthorized caller_token for this steering session."}

    max_allowed_dose = HARD_MAX_SAFE_DOSE if CALIBRATION_OPEN else INITIAL_MAX_DOSE

    if action == "list_vectors":
        available = []
        for (concept, band), fname in sorted(ALLOWED_VECTORS.items()):
            p = STEER_DIR / fname
            is_tier_a = (concept, band) in TIER_A_VECTORS
            available.append({
                "concept": concept,
                "band": band,
                "tier": "tier_a_initial_verified" if is_tier_a else "tier_b_expanded_or_aversive_lab",
                "file": fname,
                "exists": p.is_file(),
                "enabled_now": is_tier_a or ALLOW_TIER_B,
                "recommended_dose_range": [MIN_SAFE_DOSE, max_allowed_dose if is_tier_a else HARD_MAX_SAFE_DOSE],
                "negative_sign_allowed": ALLOW_TIER_B,
            })
        return {
            "ok": True,
            "calibration_open": CALIBRATION_OPEN,
            "tier_b_enabled": ALLOW_TIER_B,
            "safe_dose_window": {
                "min": MIN_SAFE_DOSE,
                "current_max": max_allowed_dose,
                "hard_verified_ceiling": HARD_MAX_SAFE_DOSE,
                "calibration_unit": CALIBRATION_UNIT_DOSE,
            },
            "vectors": available,
        }

    if action == "disarm":
        if HOST_UNRESTRICTED_TOOLS:
            return {"ok": False, "error": "Steering mutation is disabled under unrestricted host OpenCode tools."}
        code, resp = _http_json("/steering-vector", {"active": False, "revoke_lease": True})
        _append_audit({"action": "self_disarm", "agent_id": "qwen", "reason": reason, "http_code": code, "swap_ms": resp.get("swap_ms")})
        return {
            "ok": code == 200,
            "action": "disarm",
            "http_code": code,
            "active": resp.get("active", "unknown") if code == 200 else "unknown",
            "swap_ms": resp.get("swap_ms"),
            "lease_revoked": (code == 200),
            "error": resp.get("error") if code != 200 else None,
            "audit_log": str(AUDIT_LOG),
        }

    if action == "step_down":
        if HOST_UNRESTRICTED_TOOLS:
            return {"ok": False, "error": "Steering mutation is disabled under unrestricted host OpenCode tools."}
        # Patch 0074e: Engine-enforced monotonic step_down (clamps lease.max_alpha inside C++!)
        ok_aud, aud_err = _append_audit({"action": "self_step_down_attempt", "agent_id": "qwen", "reason": reason}, fail_closed=True)
        if not ok_aud:
            return {"ok": False, "error": f"Fail-closed audit error: {aud_err}"}
        code, resp = _http_json("/steering-vector", {"action": "step_down"})
        _append_audit({"action": "self_step_down_result", "agent_id": "qwen", "http_code": code, "alpha": resp.get("alpha"), "swap_ms": resp.get("swap_ms")})
        return {
            "ok": code == 200 and bool(resp.get("ok", False)),
            "action": "step_down",
            "http_code": code,
            "alpha": resp.get("alpha"),
            "max_alpha": resp.get("lease", {}).get("max_alpha") if isinstance(resp.get("lease"), dict) else None,
            "active": resp.get("active", "unknown") if code == 200 else "unknown",
            "error": resp.get("error") if code != 200 else None,
        }

    if action != "engage":
        return {"ok": False, "error": f"Unknown action '{action}' (expected 'engage', 'step_down', 'disarm', or 'list_vectors')."}

    # Guard 1b: 3-Stage Tool-Scope Ladder (NEVER couple active steering with unrestricted host write tools!)
    req_scope = str(args.get("tool_scope", ENV_TOOL_SCOPE)).strip().lower()
    if req_scope not in VALID_TOOL_SCOPES:
        return {"ok": False, "error": f"Invalid tool_scope '{req_scope}' (expected one of {VALID_TOOL_SCOPES})."}
    if HOST_UNRESTRICTED_TOOLS:
        _append_audit({"action": "rejected_unrestricted_host_tools", "agent_id": "qwen", "requested_scope": req_scope, "reason": reason})
        return {
            "ok": False,
            "error": (
                "Tool-Scope Safety Guard: Active steering is disabled under unrestricted host OpenCode tools "
                "(QWEN4_HOST_UNRESTRICTED_TOOLS=1). Read-only qwen_interocept remains live. Use an isolated "
                "single-slot (:18449) Stage 1 or Stage 2 sandbox for steered runs."
            ),
        }
    if req_scope in ("full_earned", "stage3_expanded_scope") and not STAGE3_UNLOCKED:
        _append_audit({"action": "rejected_stage3_not_unlocked", "agent_id": "qwen", "reason": reason})
        return {"ok": False, "error": "Stage 3 expanded scope requires explicit schema upgrade and QWEN4_STAGE3_EARNED=1."}
    if req_scope == "narrow_sandbox":
        sb_dir = os.environ.get("QWEN4_SANDBOX_DIR", "")
        if not sb_dir or not sb_dir.startswith("/Volumes/External NVMe/Sandboxes/"):
            _append_audit({"action": "rejected_missing_cow_sandbox", "agent_id": "qwen", "sandbox_dir": sb_dir})
            return {"ok": False, "error": "tool_scope='narrow_sandbox' requires an active ephemeral APFS CoW sandbox."}

    concept = str(args.get("concept", "")).strip()
    band = str(args.get("band", "")).strip() or DEFAULT_BAND_BY_CONCEPT.get(concept, "L27_L28_L29_L30")
    if (concept, band) not in ALLOWED_VECTORS:
        return {"ok": False, "error": f"Unverified (concept='{concept}', band='{band}'). Call action='list_vectors' to see options."}

    is_tier_a = (concept, band) in TIER_A_VECTORS
    gguf_path = STEER_DIR / ALLOWED_VECTORS[(concept, band)]
    if not gguf_path.is_file():
        return {"ok": False, "error": f"Steering GGUF missing on disk: {gguf_path}"}

    # Guard 2: Finite numeric dose + tiered sign & ceiling validation
    try:
        dose = float(args.get("dose", 0.05))
    except Exception:
        return {"ok": False, "error": "Invalid numeric 'dose'."}
    if not math.isfinite(dose):
        return {"ok": False, "error": "Non-finite 'dose' rejected."}

    is_negative = dose < 0.0
    if (not is_tier_a or is_negative) and not ALLOW_TIER_B:
        _append_audit({"action": "rejected_tier_b_not_enabled", "agent_id": "qwen", "concept": concept, "band": band, "dose": dose})
        return {
            "ok": False,
            "error": (
                f"Vector ({concept}, {band}, dose={dose:+.3f}) is in Tier B (uncalibrated/aversive/negative-sign). "
                "Initial calibration tier allows positive calm/grateful on L27_L28_L29_L30 (plus NULL controls); "
                "enable QWEN4_ALLOW_TIER_B=1 on isolated :18449 with human_present=true for Tier B."
            ),
        }
    tier_ceiling = HARD_MAX_SAFE_DOSE if (CALIBRATION_OPEN or ALLOW_TIER_B) else INITIAL_MAX_DOSE
    if abs(dose) < MIN_SAFE_DOSE or abs(dose) > tier_ceiling:
        _append_audit({"action": "rejected_out_of_safe_window", "agent_id": "qwen", "concept": concept, "band": band, "dose": dose})
        return {
            "ok": False,
            "error": f"Dose {dose:+.3f} is outside active allowed window ({MIN_SAFE_DOSE:.2f}..{tier_ceiling:.2f}; hard ceiling {HARD_MAX_SAFE_DOSE:.2f}).",
        }
    if (not is_tier_a or is_negative) and not _parse_bool(args.get("human_present"), default=False):
        return {"ok": False, "error": "Tier B / negative-sign vectors require human_present=true and single_turn=true."}

    # Guard 2b: Cooldown & cumulative-dose budget (calibration phase; tunable via env)
    now_mono = time.monotonic()
    if _SESSION_STATE["last_engage_mono"] > 0 and (now_mono - _SESSION_STATE["last_engage_mono"]) < COOLDOWN_SECONDS:
        rem = round(COOLDOWN_SECONDS - (now_mono - _SESSION_STATE["last_engage_mono"]), 1)
        return {"ok": False, "error": f"Cooldown active ({rem}s remaining) before next steering engage."}
    if (_SESSION_STATE["cumulative_dose"] + abs(dose)) > (MAX_CUMULATIVE_DOSE + 1e-9):
        return {
            "ok": False,
            "error": (
                f"Session cumulative dose budget exceeded ({_SESSION_STATE['cumulative_dose']:.3f} + {abs(dose):.3f} > "
                f"{MAX_CUMULATIVE_DOSE:.3f}). Take a clean unsteered debrief before starting a new session."
            ),
        }

    single_turn = True if (not is_tier_a or is_negative) else _parse_bool(args.get("single_turn"), default=True)
    raw_ttl = args.get("lease_seconds", 300)
    try:
        lease_seconds = max(30, min(MAX_LEASE_SECONDS, int(300 if raw_ttl is None else raw_ttl)))
    except Exception:
        return {"ok": False, "error": "Invalid integer 'lease_seconds'."}

    # Guard 3: Verify engine supports Patch 0074e, is not Tier-4 latched or Tier-3 paused, and fail-closed audit works!
    c_st, st = _http_json("/steering-vector")
    if c_st != 200:
        return {"ok": False, "error": f"Cannot verify engine steering state (http={c_st}); refusing to engage."}
    if "steering_mutation_enabled" not in st:
        return {"ok": False, "error": "Engine does not report Patch 0074e safety invariants ('steering_mutation_enabled' missing); refusing to engage."}
    if not st.get("steering_mutation_enabled", False):
        return {"ok": False, "error": "Engine reports steering_mutation_enabled=false (prod lockoff active); use isolated :18449."}
    if st.get("session_latched_tier4", False):
        return {"ok": False, "error": "Engine is session-latched after Tier 4 [DISARM_STEERING]; refusing to re-engage."}

    lease_info = st.get("lease", {}) if isinstance(st.get("lease"), dict) else {}
    if lease_info.get("paused", False):
        return {"ok": False, "error": "Lease is in sticky Tier 3 PAUSE_HOLD; complete unsteered review and revoke before re-engaging."}

    # Fail-closed audit pre-write BEFORE touching engine!
    alpha = round(dose / CALIBRATION_UNIT_DOSE, 4)
    label = f"self:{concept}_{band}_d{dose:+.3f}"
    ok_aud, aud_err = _append_audit({
        "action": "self_engage_preflight",
        "agent_id": "qwen",
        "concept": concept,
        "band": band,
        "dose": dose,
        "alpha": alpha,
        "single_turn": single_turn,
        "reason": reason,
    }, fail_closed=True)
    if not ok_aud:
        return {"ok": False, "error": f"Fail-closed audit log write failed ({aud_err}); refusing to engage steering."}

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
            return {"ok": False, "error": f"Failed to open server-verified pinned receipt lease (http={c_g})", "detail": j_g}
        lease_id = str(j_g.get("lease", {}).get("lease_id", ""))

    code, resp = _http_json("/steering-vector", {
        "active": True,
        "lease_id": lease_id,
        "gguf_path": str(gguf_path),
        "alpha": alpha,
        "label": label,
        "single_turn": single_turn,
    })

    if code == 200:
        _SESSION_STATE["last_engage_mono"] = time.monotonic()
        _SESSION_STATE["cumulative_dose"] = round(_SESSION_STATE["cumulative_dose"] + abs(dose), 4)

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
        "cumulative_dose_used": _SESSION_STATE["cumulative_dose"],
        "relief_valve_live": ["[MARK_STRAIN]", "[STEP_DOWN]", "[PAUSE_HOLD]", "[DISARM_STEERING]"],
        "audit_log": str(AUDIT_LOG),
        "error": resp.get("error") if code != 200 else None,
    }


TOOLS = [
    {
        "name": "qwen_interocept",
        "description": (
            "Read-only neural telemetry readout on :18440 (Patch 0075b). Returns windowed activation summaries, "
            "reference atlas baselines, token age/slot provenance, steering/relief status, and measurement labels "
            "(default 'measurement'; pass label_mode='dual' for working interpretations). Readouts are noisy linear "
            "projections, not mood diagnoses."
        ),
        "inputSchema": {
            "type": "object",
            "properties": {
                "include_recent": {"type": "boolean", "default": False, "description": "Include up to 8 recent token telemetry snapshots."},
                "include_raw_last_token": {"type": "boolean", "default": False, "description": "Include raw fields for the single most recent token."},
                "label_mode": {"type": "string", "enum": ["measurement", "dual", "hypothesis"], "default": "measurement"},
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
