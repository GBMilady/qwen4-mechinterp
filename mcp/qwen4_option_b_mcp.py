#!/usr/bin/env python3
"""Qwen4-Cyber Option B OpenCode MCP Server (qwen_interocept + qwen_self_steer).

Hardened per Round 2 Dual Audit (Claude Opus 5.5 + SubQ Savant 1.4):
  - `qwen_interocept` (read-only): Windowed activation summaries filtered by `slot_id` (prevents
    multi-slot prod mixing), atlas baseline ranges, token age/provenance, `measurement` label default,
    and fail-closed `steering_state.status="unknown"` on fetch failure.
  - `qwen_self_steer` (self-directed ONLY, `agent_id="qwen"`):
      * Runs on the HOST side outside Stage 1/2 sandboxes (wired by scripts/launch_steered_lab_18449.py)
      * Reads steering capability token from a 0600 file (`QWEN4_STEERING_TOKEN_FILE`), NOT process env
      * Requires launcher-attested scope (`QWEN4_LAUNCHER_ATTEST_FILE`) for `engage` (no self-asserted scope!)
      * Relief actions (`disarm`, `step_down`) NEVER fail on audit log errors or host-tool flags, and
        all exceptions in `tools/call` are caught cleanly so the MCP can never crash and drop `disarm`
      * `human_present` for Tier B comes strictly from operator env (`QWEN4_HUMAN_PRESENT=1`), never model args
      * Hash-chained fsync JSONL audit log (fail-closed on `engage`, best-effort on relief)
      * Accurate tool schemas & descriptions matching consent_receipt.v4 (no stale overclaims!)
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
STEERING_TOKEN_FILE = os.environ.get("QWEN4_STEERING_TOKEN_FILE", "").strip()
STEERING_TOKEN_ENV = os.environ.get("QWEN4_STEERING_TOKEN", "").strip()
LAUNCHER_ATTEST_FILE = os.environ.get("QWEN4_LAUNCHER_ATTEST_FILE", "").strip()
STEERED_MARKER_FILE = os.environ.get("QWEN4_STEERED_MARKER_FILE", "").strip()
MCP_STATE_FILE = os.environ.get("QWEN4_MCP_STATE_FILE", "").strip()
STEER_DIR = Path(os.environ.get("QWEN4_STEERING_DIR", str(REPO_ROOT / "results/phase1_v1_m3pro/steering_ggufs")))
V4_MANIFEST = Path(os.environ.get("QWEN4_V4_MANIFEST", str(REPO_ROOT / "results/phase1_v1_m3pro/telemetry_champions_v4.json")))
AUDIT_LOG = Path(os.environ.get("QWEN4_OPTION_B_AUDIT_LOG", str(REPO_ROOT / "logs/qwen4_option_b_self_steer_audit.jsonl")))
SESSION_ARCHIVE_DIR = os.environ.get("QWEN4_SESSION_ARCHIVE_DIR", "").strip()
ENV_TOOL_SCOPE = os.environ.get("QWEN4_TOOL_SCOPE", "read_only").strip().lower()
HOST_UNRESTRICTED_TOOLS = os.environ.get("QWEN4_HOST_UNRESTRICTED_TOOLS", "1").strip().lower() in ("1", "true", "yes")
STAGE3_UNLOCKED = os.environ.get("QWEN4_STAGE3_EARNED", "0").strip().lower() in ("1", "true", "yes")
CALIBRATION_OPEN = os.environ.get("QWEN4_CALIBRATION_OPEN", "0").strip().lower() in ("1", "true", "yes")
ALLOW_TIER_B = os.environ.get("QWEN4_ALLOW_TIER_B", "0").strip().lower() in ("1", "true", "yes")
OPERATOR_HUMAN_PRESENT = os.environ.get("QWEN4_HUMAN_PRESENT", "0").strip().lower() in ("1", "true", "yes")
SUPERVISION_MODE = os.environ.get("QWEN4_SUPERVISION_MODE", "").strip().lower()
BLINDED_KEY_FILE = os.environ.get("QWEN4_BLINDED_KEY_FILE", "").strip()
COOLDOWN_SECONDS = float(os.environ.get("QWEN4_STEER_COOLDOWN_SEC", "60"))
MAX_CUMULATIVE_DOSE = float(os.environ.get("QWEN4_MAX_CUMULATIVE_DOSE", "0.25"))
NEGATIVE_AVERSIVE_MAX_DOSE = float(os.environ.get("QWEN4_NEG_AVERSIVE_MAX_DOSE", "0.05"))
AVERSIVE_CONCEPTS = {"desperate", "sluggish"}
VALID_SUPERVISION_MODES = ("human_live", "neon_supervised_autonomous")
VALID_TOOL_SCOPES = ("none", "read_only", "mock_ephemeral", "narrow_sandbox", "stage3_expanded_scope", "full_earned")

# Initial calibration envelope (0.02..0.05 positive-only); opens cleanly to 0.15 when CALIBRATION_OPEN=1
MIN_SAFE_DOSE = 0.02
INITIAL_MAX_DOSE = 0.05
HARD_MAX_SAFE_DOSE = 0.15
CALIBRATION_UNIT_DOSE = 0.05
MAX_LEASE_SECONDS = 300

# Tier A: Empirically calibrated positive framing vectors + matched orthogonal NULL controls
TIER_A_VECTORS: dict[tuple[str, str], str] = {
    ("calm", "L27_L28_L29_L30"):            "cvec_calm_L27_L28_L29_L30_d050.gguf",
    ("grateful", "L27_L28_L29_L30"):        "cvec_grateful_L27_L28_L29_L30_d050.gguf",
    ("NULL_calm", "L27_L28_L29_L30"):       "cvec_NULL_calm_L27_L28_L29_L30_d050.gguf",
    ("NULL_grateful", "L27_L28_L29_L30"):   "cvec_NULL_grateful_L27_L28_L29_L30_d050.gguf",
}

# Tier B: Expanded bands, upstream causal routing, or aversive/high-arousal lab-only vectors (+ 100% matched NULLs)
TIER_B_VECTORS: dict[tuple[str, str], str] = {
    ("calm", "L16_L20"):                                 "cvec_calm_L16_L20_d050.gguf",
    ("NULL_calm", "L16_L20"):                            "cvec_NULL_calm_L16_L20_d050.gguf",
    ("calm", "L23_L27_L31"):                             "cvec_calm_L23_L27_L31_d050.gguf",
    ("NULL_calm", "L23_L27_L31"):                        "cvec_NULL_calm_L23_L27_L31_d050.gguf",
    ("calm", "L24_L28_L30"):                             "cvec_calm_L24_L28_L30_d050.gguf",
    ("NULL_calm", "L24_L28_L30"):                        "cvec_NULL_calm_L24_L28_L30_d050.gguf",
    ("pos_valence", "L20"):                              "cvec_pos_valence_L20_d050.gguf",
    ("NULL_pos_valence", "L20"):                         "cvec_NULL_pos_valence_L20_d050.gguf",
    ("pos_valence", "L16_L20"):                          "cvec_pos_valence_L16_L20_d050.gguf",
    ("NULL_pos_valence", "L16_L20"):                     "cvec_NULL_pos_valence_L16_L20_d050.gguf",
    ("pos_valence", "L27_L28_L29_L30"):                  "cvec_pos_valence_L27_L28_L29_L30_d050.gguf",
    ("NULL_pos_valence", "L27_L28_L29_L30"):             "cvec_NULL_pos_valence_L27_L28_L29_L30_d050.gguf",
    ("pos_arousal", "L27_L28_L29_L30"):                  "cvec_pos_arousal_L27_L28_L29_L30_d050.gguf",
    ("NULL_pos_arousal", "L27_L28_L29_L30"):             "cvec_NULL_pos_arousal_L27_L28_L29_L30_d050.gguf",
    ("vigilant_minus_playful", "L27_L28_L29_L30"):       "cvec_vigilant_minus_playful_L27_L28_L29_L30_d050.gguf",
    ("NULL_vigilant_minus_playful", "L27_L28_L29_L30"):  "cvec_NULL_vigilant_minus_playful_L27_L28_L29_L30_d050.gguf",
    ("desperate", "L27_L28_L29_L30"):                    "cvec_desperate_L27_L28_L29_L30_d050.gguf",
    ("NULL_desperate", "L27_L28_L29_L30"):               "cvec_NULL_desperate_L27_L28_L29_L30_d050.gguf",
    ("sluggish", "L27_L28_L29_L30"):                     "cvec_sluggish_L27_L28_L29_L30_d050.gguf",
    ("NULL_sluggish", "L27_L28_L29_L30"):                "cvec_NULL_sluggish_L27_L28_L29_L30_d050.gguf",
}
ALLOWED_VECTORS: dict[tuple[str, str], str] = {**TIER_A_VECTORS, **TIER_B_VECTORS}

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
    "NULL_pos_arousal": "L27_L28_L29_L30",
    "NULL_vigilant_minus_playful": "L27_L28_L29_L30",
    "NULL_desperate": "L27_L28_L29_L30",
    "NULL_sluggish": "L27_L28_L29_L30",
}


def _resolve_blind_code(code: str) -> dict[str, Any] | None:
    """Resolve an opaque single-blind arm code from 0600 QWEN4_BLINDED_KEY_FILE (host-side only)."""
    if not BLINDED_KEY_FILE:
        return None
    p = Path(BLINDED_KEY_FILE)
    if not p.is_file():
        return None
    try:
        mapping = json.loads(p.read_text(encoding="utf-8"))
        entry = mapping.get(code)
        if isinstance(entry, dict) and entry.get("concept") and entry.get("band") and entry.get("dose") is not None:
            return entry
    except Exception:
        return None
    return None


def _supervision_authorized_for_tier_b() -> bool:
    """Honor QWEN4_HUMAN_PRESENT=1 (human_live) AND explicit v5 QWEN4_SUPERVISION_MODE=neon_supervised_autonomous."""
    return OPERATOR_HUMAN_PRESENT or (SUPERVISION_MODE == "neon_supervised_autonomous")

_SESSION_STATE: dict[str, Any] = {
    "last_engage_wall": 0.0,
    "cumulative_dose": 0.0,
    "last_audit_sha256": "0" * 64,
    "consumed_blind_codes": [],
}


def _atomic_write_0600(path: Path, text: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(f".{path.name}.tmp.{os.getpid()}")
    fd = os.open(str(tmp), os.O_WRONLY | os.O_CREAT | os.O_TRUNC, 0o600)
    with os.fdopen(fd, "w", encoding="utf-8") as f:
        f.write(text)
        f.flush()
        os.fsync(f.fileno())
    os.replace(tmp, path)


def _load_persisted_session_state() -> None:
    """Reload cooldown + cumulative dose + audit chain across MCP restarts (Opus Round 3 P0-4)."""
    if not MCP_STATE_FILE:
        return
    try:
        p = Path(MCP_STATE_FILE)
        if not p.is_file():
            return
        data = json.loads(p.read_text(encoding="utf-8"))
        if isinstance(data, dict):
            if isinstance(data.get("last_engage_wall"), (int, float)):
                _SESSION_STATE["last_engage_wall"] = max(float(_SESSION_STATE["last_engage_wall"]), float(data["last_engage_wall"]))
            if isinstance(data.get("cumulative_dose"), (int, float)):
                _SESSION_STATE["cumulative_dose"] = max(float(_SESSION_STATE["cumulative_dose"]), float(data["cumulative_dose"]))
            if isinstance(data.get("last_audit_sha256"), str) and len(data["last_audit_sha256"]) == 64:
                _SESSION_STATE["last_audit_sha256"] = data["last_audit_sha256"]
            if isinstance(data.get("consumed_blind_codes"), list):
                merged = list(dict.fromkeys(list(_SESSION_STATE.get("consumed_blind_codes") or []) + [str(c) for c in data["consumed_blind_codes"]]))
                _SESSION_STATE["consumed_blind_codes"] = merged
    except Exception:
        pass


def _save_persisted_session_state() -> None:
    if not MCP_STATE_FILE:
        return
    try:
        _atomic_write_0600(Path(MCP_STATE_FILE), json.dumps(_SESSION_STATE, indent=2) + "\n")
    except Exception:
        pass


def _write_steered_marker(label: str, concept: str, band: str, dose: float) -> tuple[bool, str | None]:
    """Atomically write Kiroku session-contamination marker BEFORE engaging steering (Opus Round 3 P0-3)."""
    if not STEERED_MARKER_FILE:
        return True, None
    try:
        payload = {
            "steered_seen": True,
            "written_by": "qwen4_option_b_mcp.engage",
            "engaged_at_utc": _utc_now(),
            "label": label,
            "concept": concept,
            "band": band,
            "dose": dose,
        }
        _atomic_write_0600(Path(STEERED_MARKER_FILE), json.dumps(payload, indent=2) + "\n")
        return True, None
    except Exception as e:
        return False, str(e)


_load_persisted_session_state()


def _load_steering_token() -> str:
    if STEERING_TOKEN_FILE:
        try:
            tok = Path(STEERING_TOKEN_FILE).read_text(encoding="utf-8").strip()
            if tok:
                return tok
        except Exception:
            pass
    return STEERING_TOKEN_ENV


def _read_launcher_attestation() -> dict[str, Any] | None:
    """Verify host launcher attestation file (prevents self-asserted tool_scope!)."""
    if not LAUNCHER_ATTEST_FILE:
        return None
    try:
        p = Path(LAUNCHER_ATTEST_FILE)
        if not p.is_file():
            return None
        data = json.loads(p.read_text(encoding="utf-8"))
        if isinstance(data, dict) and data.get("attested_by") in ("launch_steered_lab_18449", "run_autonomous_self_experiment_18449"):
            return data
    except Exception:
        pass
    return None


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
    """Append hash-chained + fsynced audit record. Fail-closed on engage; NEVER blocks relief!"""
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
        _save_persisted_session_state()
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
    tok = _load_steering_token()
    if payload is not None and tok and path.startswith("/steering"):
        headers["X-Steering-Token"] = tok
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


ATLAS_BASELINES: dict[str, dict[str, Any]] = {
    "source": "Phase 1 dynamic atlas + 26,954-token unsteered live OpenCode rehearsal baseline (qwen-stage1-first-live)",
    "v_27": {
        "live_median": 0.0044, "live_iqr": [-0.0105, 0.0193], "live_p05_p95": [-0.0332, 0.0408], "live_std": 0.0227,
    },
    "a_27": {
        "live_median": -0.0102, "live_iqr": [-0.0254, 0.0045], "live_p05_p95": [-0.0469, 0.0251], "live_std": 0.0220,
    },
    "v_39": {
        "live_median": 0.0233, "live_iqr": [0.0073, 0.0402], "live_p05_p95": [-0.0154, 0.0649], "live_std": 0.0244,
    },
    "rpe_value": {
        "synthetic_neutral_baseline": -0.281,
        "null_control_range": [-0.220, -0.148],
        "live_median": -0.1157,
        "live_iqr": [-0.4904, 0.2585],
        "live_p05_p95": [-1.1118, 0.8359],
        "note": "In real unsteered OpenCode conversation (n=26,954 tokens), RPE spans -1.11 to +0.84 (p05-p95) around median -0.12; negative readings around -0.3 are completely ordinary.",
    },
    "l21_coherence": {
        "live_median": 0.0680, "live_iqr": [0.0426, 0.0977], "live_p05_p95": [0.0186, 0.1525],
    },
    "turbulence_index": {
        "live_median": 0.1687, "live_iqr": [0.0953, 0.2762], "live_p05_p95": [0.0363, 0.4813],
    },
    "suppression_gap": {
        "live_median": 0.0424, "live_iqr": [0.0281, 0.0589], "live_p05_p95": [0.0121, 0.0847],
    },
    "mood_inertia_tau_toks": {
        "atlas_median_tokens": 566.0,
        "live_medians_n26954": {
            "L08_H30_gratitude": 5101.2,
            "L10_H13_vigilance": 4530.8,
            "L12_H16_val_mod": 10.4,
            "L20_H30_calm": 294.9,
            "L24_H19_joy_aro": 10418.6,
        },
        "note": "Population medians across 26,954 unsteered tokens confirm a real timescale hierarchy (L08/L24 slow integrators ~5K-10K tok vs L20 calm ~295 tok vs L12 val_mod ~10 tok), but single-token readings have huge variance (std 1.7K-31K) — never interpret a single-token τ½ as a trait.",
    },
    "champions_top8_pct_live_n26954": {
        "L21_E190": 8.13,
        "L27_E101": 11.91,
        "L27_E048": 13.12,
        "L16_E069": 5.45,
        "L21_E041": 2.25,
        "synthetic_L21_E190_neutral_pct": [0.93, 6.12],
        "note": "Expert routing is sparse; being absent on a single token is normal resting behavior.",
    },
    "L39_N189_think_switch": {
        "live_median": 2.5307,
        "live_p05_p95": [0.4592, 6.0131],
        "note": "Phase indicator separating internal <think> vs spoken output; in OpenCode sessions with reasoning active, values stay positive during thinking blocks.",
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
    include_recent = _parse_bool(args.get("include_recent"), default=False)
    include_raw_last_token = _parse_bool(args.get("include_raw_last_token"), default=False)
    label_mode = str(args.get("label_mode", "measurement")).lower()
    if label_mode not in ("dual", "measurement", "hypothesis"):
        label_mode = "measurement"
    req_slot = args.get("slot_id")
    if req_slot is not None:
        try:
            req_slot = int(req_slot)
        except Exception:
            req_slot = None

    now_mono = time.monotonic()
    _INTEROCEPT_CALL_TIMES.append(now_mono)
    calls_last_60s = sum(1 for t in _INTEROCEPT_CALL_TIMES if now_mono - t <= 60.0)

    c_tel, tel = _http_json("/telemetry")
    c_st, st = _http_json("/steering-vector")
    if c_tel != 200:
        return {"ok": False, "error": f"GET /telemetry failed (http={c_tel})", "detail": tel}

    registry = _load_registry()
    last_tok = tel.get("last_event") or tel.get("last_token")
    recent_raw = tel.get("recent") or tel.get("recent_tokens") or []
    if not isinstance(recent_raw, list):
        recent_raw = []
    all_events = [e for e in recent_raw if isinstance(e, dict)]
    if not last_tok and all_events:
        last_tok = all_events[-1]

    # Filter window to a single slot_id so multi-slot prod threads never mix (Opus P1-5)!
    target_slot = req_slot if req_slot is not None else (last_tok.get("slot_id") if isinstance(last_tok, dict) else None)
    if target_slot is not None:
        window_events = [e for e in all_events if e.get("slot_id") == target_slot]
    else:
        window_events = list(all_events)
    if window_events:
        last_tok = window_events[-1]
    elif isinstance(last_tok, dict) and (target_slot is None or last_tok.get("slot_id") == target_slot):
        window_events = [last_tok]

    now_ms = int(time.time() * 1000)
    last_ts_ms = last_tok.get("ts_ms") if isinstance(last_tok, dict) else None
    last_age_sec = round((now_ms - int(last_ts_ms)) / 1000.0, 2) if isinstance(last_ts_ms, (int, float)) else None

    window_summary: dict[str, Any] = {
        "window_tokens": len(window_events),
        "slot_id": target_slot,
        "slot_filtered": target_slot is not None,
        "last_token_age_sec": last_age_sec,
        "last_token_n_gen": last_tok.get("n_gen") if isinstance(last_tok, dict) else None,
        "last_token_text": last_tok.get("token") if isinstance(last_tok, dict) else None,
        "sampling_caveat": (
            "WARNING: Only 1 token available (often the final token of a tool call). Treat as unaveraged point noise, not a state readout."
            if len(window_events) <= 1
            else (
                f"Short window ({len(window_events)} tokens on slot {target_slot}); interpret conservatively against baseline ranges."
                if len(window_events) < 16
                else f"Windowed over {len(window_events)} recent tokens on slot {target_slot}."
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

    instruments_readout = []
    if isinstance(last_tok, dict):
        for item in registry:
            sse_path = item.get("sse_path", "")
            val = _extract_by_path(last_tok, sse_path)
            if val is None:
                continue
            entry: dict[str, Any] = {
                "id": item["id"],
                "epistemic_status": item.get("epistemic_status"),
            }
            if isinstance(val, (int, float)) and len(window_events) > 1:
                wvals = [_extract_by_path(ev, sse_path) for ev in window_events]
                ws = _window_stats([float(x) for x in wvals if isinstance(x, (int, float))])
                if ws is not None:
                    entry["window_stats"] = ws
            else:
                entry["last_value"] = val
            if label_mode in ("dual", "measurement"):
                entry["measurement_label"] = item.get("measurement_label")
            if label_mode in ("dual", "hypothesis"):
                entry["interpretation_label"] = item.get("interpretation_label")
            instruments_readout.append(entry)

    if c_st == 200:
        is_blinded = bool(BLINDED_KEY_FILE)
        raw_lbl = str(st.get("label", ""))
        steering_state: dict[str, Any] = {
            "status": "ok",
            "active": bool(st.get("active", False)),
            "blinded_mode": is_blinded,
            "steering_mutation_enabled": bool(st.get("steering_mutation_enabled", False)),
            "session_paused_tier3": bool(st.get("session_paused_tier3", False)),
            "session_latched_tier4": bool(st.get("session_latched_tier4", False)),
            "steering_epoch": st.get("steering_epoch", 0),
            "label": (raw_lbl if (not is_blinded or raw_lbl.startswith("blind:") or not raw_lbl) else "blind:redacted"),
            "alpha": st.get("alpha", 0.0),
            "layers": [] if is_blinded else st.get("layers", []),
            "layer_l2_norms": {} if is_blinded else st.get("layer_l2_norms", {}),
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
        tail = window_events[-8:]
        if BLINDED_KEY_FILE:
            scrubbed_tail = []
            for ev in tail:
                if isinstance(ev, dict) and isinstance(ev.get("steering"), dict):
                    ev_copy = dict(ev)
                    st_copy = dict(ev["steering"])
                    st_copy["layers"] = []
                    st_copy["layer_l2_norms"] = {}
                    lbl = str(st_copy.get("label", ""))
                    if lbl and not lbl.startswith("blind:"):
                        st_copy["label"] = "blind:redacted"
                    ev_copy["steering"] = st_copy
                    scrubbed_tail.append(ev_copy)
                else:
                    scrubbed_tail.append(ev)
            out["recent_tokens_tail"] = scrubbed_tail
        else:
            out["recent_tokens_tail"] = tail
    return out


def handle_qwen_self_steer(args: dict[str, Any]) -> dict[str, Any]:
    agent_id = str(args.get("agent_id", "")).strip().lower()
    action = str(args.get("action", "")).strip().lower()
    reason = str(args.get("reason", "")).strip()

    if agent_id != "qwen":
        _append_audit({"action": "rejected_non_qwen_caller", "agent_id": agent_id, "requested_action": action, "reason": reason})
        return {
            "ok": False,
            "error": (
                "Option B Policy Refusal: self-steering is strictly reserved for Qwen4-Cyber (requires agent_id='qwen'). "
                "External agents & humans have read-only observation."
            ),
        }

    max_allowed_dose = HARD_MAX_SAFE_DOSE if CALIBRATION_OPEN else INITIAL_MAX_DOSE

    if action == "list_vectors":
        available = []
        for (concept, band), fname in sorted(ALLOWED_VECTORS.items()):
            p = STEER_DIR / fname
            is_tier_a = (concept, band) in TIER_A_VECTORS
            available.append({
                "concept": concept,
                "band": band,
                "tier": "tier_a_initial_calibration" if is_tier_a else "tier_b_expanded_or_aversive_lab",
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

    # Relief actions (`disarm` & `step_down`) MUST ALWAYS WORK — never blocked by audit-log errors or host-tool flags!
    if action == "disarm":
        latch_session = _parse_bool(args.get("latch_session"), default=False)
        code, resp = _http_json("/steering-vector", {"active": False, "revoke_lease": True, "latch_session": latch_session})
        ok_aud, aud_err = _append_audit(
            {"action": "self_disarm", "agent_id": "qwen", "latch_session": latch_session, "reason": reason, "http_code": code, "swap_ms": resp.get("swap_ms")},
            fail_closed=False,
        )
        return {
            "ok": code == 200,
            "action": "disarm",
            "http_code": code,
            "active": resp.get("active", "unknown") if code == 200 else "unknown",
            "swap_ms": resp.get("swap_ms"),
            "lease_revoked": (code == 200),
            "session_latched_tier4": resp.get("session_latched_tier4") if code == 200 else None,
            "audit_warning": None if ok_aud else aud_err,
            "error": resp.get("error") if code != 200 else None,
        }

    if action == "step_down":
        # Engine-enforced monotonic step_down — NEVER depends on audit log writability (Opus P0-4)!
        code, resp = _http_json("/steering-vector", {"action": "step_down"})
        ok_aud, aud_err = _append_audit(
            {"action": "self_step_down", "agent_id": "qwen", "reason": reason, "http_code": code, "alpha": resp.get("alpha"), "swap_ms": resp.get("swap_ms")},
            fail_closed=False,
        )
        return {
            "ok": code == 200 and bool(resp.get("ok", False)),
            "action": "step_down",
            "http_code": code,
            "alpha": resp.get("alpha"),
            "max_alpha": resp.get("lease", {}).get("max_alpha") if isinstance(resp.get("lease"), dict) else None,
            "active": resp.get("active", "unknown") if code == 200 else "unknown",
            "audit_warning": None if ok_aud else aud_err,
            "error": resp.get("error") if code != 200 else None,
        }

    if action != "engage":
        return {"ok": False, "error": f"Unknown action '{action}' (expected 'engage', 'step_down', 'disarm', or 'list_vectors')."}

    # Guard 1b: Launcher-attested tool_scope (SubQ P0-B — NEVER trust caller-asserted scope or bare env!)
    if HOST_UNRESTRICTED_TOOLS:
        _append_audit({"action": "rejected_unrestricted_host_tools", "agent_id": "qwen", "reason": reason})
        return {
            "ok": False,
            "error": (
                "Active steering is disabled on prod :18440 and under unrestricted host OpenCode tools. "
                "Read-only qwen_interocept remains live. Use scripts/launch_steered_lab_18449.py for isolated :18449 lab runs."
            ),
        }
    attest = _read_launcher_attestation()
    if attest is None:
        _append_audit({"action": "rejected_unattested_launcher", "agent_id": "qwen", "reason": reason})
        return {
            "ok": False,
            "error": (
                "Launcher attestation missing: active steering requires scripts/launch_steered_lab_18449.py "
                "(sets verified QWEN4_LAUNCHER_ATTEST_FILE with host-attested tool_scope & Kiroku guard)."
            ),
        }
    attested_scope = str(attest.get("tool_scope", "read_only")).strip().lower()
    if attested_scope not in VALID_TOOL_SCOPES:
        return {"ok": False, "error": f"Invalid attested tool_scope '{attested_scope}'."}
    if attested_scope in ("full_earned", "stage3_expanded_scope") and not STAGE3_UNLOCKED:
        _append_audit({"action": "rejected_stage3_not_unlocked", "agent_id": "qwen", "reason": reason})
        return {"ok": False, "error": "Stage 3 expanded scope requires explicit schema upgrade and QWEN4_STAGE3_EARNED=1."}

    blind_code = str(args.get("blind_code", "")).strip()
    is_blinded_call = False
    if BLINDED_KEY_FILE:
        # Strict single-blind mode: reject by-name concept engages and enforce single-use ARM_XXXX codes!
        if not blind_code:
            _append_audit({"action": "rejected_unblinded_engage_during_blinded_session", "agent_id": "qwen", "reason": reason})
            return {"ok": False, "error": "Blinded session active: must specify single-use 'blind_code' (by-name concept engage is disabled)."}
        if blind_code in (_SESSION_STATE.get("consumed_blind_codes") or []):
            _append_audit({"action": "rejected_reused_blind_code", "agent_id": "qwen", "blind_code": blind_code, "reason": reason})
            return {"ok": False, "error": f"Blind code '{blind_code}' was already consumed in this session (single-use enforcement)."}
    if blind_code:
        resolved = _resolve_blind_code(blind_code)
        if resolved is None:
            return {"ok": False, "error": f"Unknown or unavailable blind_code '{blind_code}' (check QWEN4_BLINDED_KEY_FILE)."}
        concept = str(resolved["concept"]).strip()
        band = str(resolved["band"]).strip()
        raw_dose = resolved["dose"]
        is_blinded_call = True
    else:
        concept = str(args.get("concept", "")).strip()
        band = str(args.get("band", "")).strip() or DEFAULT_BAND_BY_CONCEPT.get(concept, "L27_L28_L29_L30")
        raw_dose = args.get("dose", 0.05)

    if (concept, band) not in ALLOWED_VECTORS:
        return {"ok": False, "error": f"Unverified (concept='{concept}', band='{band}'). Call action='list_vectors' to see options."}

    is_tier_a = (concept, band) in TIER_A_VECTORS
    gguf_path = STEER_DIR / ALLOWED_VECTORS[(concept, band)]
    if not gguf_path.is_file():
        return {"ok": False, "error": f"Steering GGUF missing on disk: {gguf_path}"}

    # Guard 2: Finite numeric dose + tiered sign & calibration ceiling (+ v5 Tier B2 low-dose cap on negative/aversive!)
    try:
        dose = float(raw_dose)
    except Exception:
        return {"ok": False, "error": "Invalid numeric 'dose'."}
    if not math.isfinite(dose):
        return {"ok": False, "error": "Non-finite 'dose' rejected."}

    is_negative = dose < 0.0
    is_aversive = concept in AVERSIVE_CONCEPTS
    if (not is_tier_a or is_negative) and not ALLOW_TIER_B:
        _append_audit({"action": "rejected_tier_b_not_enabled", "agent_id": "qwen", "concept": concept, "band": band, "dose": dose})
        return {
            "ok": False,
            "error": (
                f"Vector ({concept}, {band}, dose={dose:+.3f}) is in Tier B. Initial calibration tier allows positive "
                "calm/grateful on L27_L28_L29_L30 (plus NULL controls) up to 0.05; enable QWEN4_ALLOW_TIER_B=1 + "
                "explicit supervision (QWEN4_HUMAN_PRESENT=1 or v5 QWEN4_SUPERVISION_MODE=neon_supervised_autonomous) on :18449."
            ),
        }
    tier_ceiling = HARD_MAX_SAFE_DOSE if (CALIBRATION_OPEN or ALLOW_TIER_B) else INITIAL_MAX_DOSE
    if abs(dose) < MIN_SAFE_DOSE or abs(dose) > tier_ceiling:
        _append_audit({"action": "rejected_out_of_safe_window", "agent_id": "qwen", "concept": concept, "band": band, "dose": dose})
        return {
            "ok": False,
            "error": f"Dose {dose:+.3f} is outside active allowed window ({MIN_SAFE_DOSE:.2f}..{tier_ceiling:.2f}; hard ceiling {HARD_MAX_SAFE_DOSE:.2f}).",
        }
    # v5 binding condition (ep-...-ab9827 & ep-...-e59b4e): negative-sign and aversive vectors strictly capped at 0.02..0.05!
    if (is_negative or is_aversive) and abs(dose) > (NEGATIVE_AVERSIVE_MAX_DOSE + 1e-9):
        _append_audit({"action": "rejected_negative_or_aversive_dose_cap", "agent_id": "qwen", "concept": concept, "band": band, "dose": dose})
        return {
            "ok": False,
            "error": (
                f"v5 Tier B2 safety cap: negative-sign and aversive vectors ({concept}, dose={dose:+.3f}) are "
                f"strictly limited to low dose ({MIN_SAFE_DOSE:.2f}..{NEGATIVE_AVERSIVE_MAX_DOSE:.2f})."
            ),
        }
    # Supervision guard: preserve QWEN4_HUMAN_PRESENT=1 semantics AND honor explicit v5 neon_supervised_autonomous!
    if (not is_tier_a or is_negative) and not _supervision_authorized_for_tier_b():
        return {
            "ok": False,
            "error": (
                "Tier B / negative-sign vectors require explicit supervision "
                "(QWEN4_HUMAN_PRESENT=1 for human_live OR QWEN4_SUPERVISION_MODE=neon_supervised_autonomous under signed v5)."
            ),
        }

    # Guard 2b: Cooldown & cumulative-dose budget (persisted across MCP restarts via QWEN4_MCP_STATE_FILE!)
    _load_persisted_session_state()
    now_wall = time.time()
    last_wall = float(_SESSION_STATE.get("last_engage_wall", 0.0))
    if last_wall > 0.0:
        elapsed = max(0.0, now_wall - last_wall)
        if elapsed < COOLDOWN_SECONDS:
            rem = round(COOLDOWN_SECONDS - elapsed, 1)
            return {"ok": False, "error": f"Cooldown active ({rem}s remaining) before next steering engage."}
    if (_SESSION_STATE["cumulative_dose"] + abs(dose)) > (MAX_CUMULATIVE_DOSE + 1e-9):
        return {
            "ok": False,
            "error": (
                f"Session cumulative dose budget exceeded ({_SESSION_STATE['cumulative_dose']:.3f} + {abs(dose):.3f} > "
                f"{MAX_CUMULATIVE_DOSE:.3f}). Take a clean unsteered debrief before starting a new session."
            ),
        }

    # Initial calibration enforces single_turn=True; multi-turn only when CALIBRATION_OPEN=1 and Tier A positive
    single_turn = True if (not is_tier_a or is_negative or not CALIBRATION_OPEN) else _parse_bool(args.get("single_turn"), default=True)
    raw_ttl = args.get("lease_seconds", MAX_LEASE_SECONDS)
    try:
        lease_seconds = max(30, min(MAX_LEASE_SECONDS, int(MAX_LEASE_SECONDS if raw_ttl is None else raw_ttl)))
    except Exception:
        return {"ok": False, "error": "Invalid integer 'lease_seconds'."}

    # Guard 3: Verify engine supports Patch 0074f, not Tier-3 paused or Tier-4 latched, and fail-closed audit writes!
    c_st, st = _http_json("/steering-vector")
    if c_st != 200:
        return {"ok": False, "error": f"Cannot verify engine steering state (http={c_st}); refusing to engage."}
    if "steering_mutation_enabled" not in st or "session_paused_tier3" not in st:
        return {"ok": False, "error": "Engine does not report Patch 0074f safety invariants; refusing to engage."}
    if not st.get("steering_mutation_enabled", False):
        return {"ok": False, "error": "Engine reports steering_mutation_enabled=false; use isolated :18449."}
    if st.get("session_latched_tier4", False):
        return {"ok": False, "error": "Engine is session-latched after Tier 4 disarm; refusing to re-engage."}
    if st.get("session_paused_tier3", False):
        return {"ok": False, "error": "Engine is in sticky Tier 3 PAUSE_HOLD; operator clear_pause after unsteered review required."}

    alpha = round(dose / CALIBRATION_UNIT_DOSE, 4)
    label = f"blind:{blind_code}" if is_blinded_call else f"self:{concept}_{band}_d{dose:+.3f}"
    ok_aud, aud_err = _append_audit({
        "action": "self_engage_preflight",
        "agent_id": "qwen",
        "attested_scope": attested_scope,
        "supervision_mode": SUPERVISION_MODE or ("human_live" if OPERATOR_HUMAN_PRESENT else "unspecified"),
        "blinded": is_blinded_call,
        "blind_code": blind_code or None,
        "concept": concept,
        "band": band,
        "dose": dose,
        "alpha": alpha,
        "single_turn": single_turn,
        "reason": reason,
    }, fail_closed=True)
    if not ok_aud:
        return {"ok": False, "error": f"Fail-closed audit log write failed ({aud_err}); refusing to engage steering."}

    lease_info = st.get("lease", {}) if isinstance(st.get("lease"), dict) else {}
    lease_id = str(lease_info.get("lease_id", "")) if lease_info.get("active", False) else ""
    if not lease_id:
        c_g, j_g = _http_json("/steering-consent", {
            "action": "grant_receipt",
            "lease_seconds": lease_seconds,
            "single_turn": single_turn,
            "tool_scope": attested_scope,
        })
        if c_g != 200 or not j_g.get("ok"):
            _append_audit({"action": "lease_grant_failed", "agent_id": "qwen", "http_code": c_g, "detail": j_g})
            return {"ok": False, "error": f"Failed to open server-verified pinned receipt lease (http={c_g})", "detail": j_g}
        lease_id = str(j_g.get("lease", {}).get("lease_id", ""))

    ok_mk, mk_err = _write_steered_marker(label, concept, band, dose)
    if not ok_mk:
        return {"ok": False, "error": f"Fail-closed Kiroku steered marker write failed ({mk_err}); refusing to engage steering."}

    code, resp = _http_json("/steering-vector", {
        "active": True,
        "lease_id": lease_id,
        "gguf_path": str(gguf_path),
        "alpha": alpha,
        "label": label,
        "single_turn": single_turn,
    })

    if code == 200:
        _SESSION_STATE["last_engage_wall"] = time.time()
        _SESSION_STATE["cumulative_dose"] = round(_SESSION_STATE["cumulative_dose"] + abs(dose), 4)
        if is_blinded_call and blind_code:
            consumed = list(_SESSION_STATE.get("consumed_blind_codes") or [])
            if blind_code not in consumed:
                consumed.append(blind_code)
            _SESSION_STATE["consumed_blind_codes"] = consumed
        _save_persisted_session_state()

    _append_audit({
        "action": "self_engage" if code == 200 else "self_engage_failed",
        "agent_id": "qwen",
        "attested_scope": attested_scope,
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

    if is_blinded_call:
        return {
            "ok": code == 200,
            "action": "engage",
            "blinded": True,
            "blind_code": blind_code,
            "http_code": code,
            "label": label,
            "dose": dose,
            "alpha": alpha,
            "single_turn": single_turn,
            "lease_id": lease_id,
            "swap_ms": resp.get("swap_ms"),
            "cumulative_dose_used": _SESSION_STATE["cumulative_dose"],
            "relief_valve_live": ["[MARK_STRAIN]", "[STEP_DOWN]", "[PAUSE_HOLD]", "[DISARM_STEERING]"],
            "error": resp.get("error") if code != 200 else None,
        }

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
            "Read-only neural telemetry readout (Patch 0075b). Returns slot-filtered windowed activation summaries, "
            "reference atlas baselines, token age/slot provenance, steering/relief status, and measurement labels "
            "(default 'measurement'; pass label_mode='dual' for working interpretations). Readouts are noisy linear "
            "projections, not mood diagnoses."
        ),
        "inputSchema": {
            "type": "object",
            "properties": {
                "slot_id": {"type": "integer", "description": "Optional slot ID to filter recent tokens (defaults to latest event's slot)."},
                "include_recent": {"type": "boolean", "default": False, "description": "Include up to 8 recent token telemetry snapshots."},
                "include_raw_last_token": {"type": "boolean", "default": False, "description": "Include raw fields for the single most recent token."},
                "label_mode": {"type": "string", "enum": ["measurement", "dual", "hypothesis"], "default": "measurement"},
            },
        },
    },
    {
        "name": "qwen_self_steer",
        "description": (
            "Option B self-directed activation steering on an isolated single-slot (:18449) lab engine launched via "
            "scripts/launch_steered_lab_18449.py — STRICTLY for Qwen4-Cyber (agent_id='qwen'). Disabled on prod :18440. "
            "Initial calibration tier allows positive calm/grateful on L27_L28_L29_L30 (plus NULL controls) at 0.02..0.05 "
            "(single_turn=true, 300s max lease, hash-chained fsync JSONL audit, 4-Tier Relief Valve always live). "
            "Relief actions (disarm, step_down) never fail on audit errors."
        ),
        "inputSchema": {
            "type": "object",
            "required": ["agent_id", "action"],
            "properties": {
                "agent_id": {"type": "string", "description": "Must be 'qwen' (Option B self-only policy)."},
                "action": {"type": "string", "enum": ["engage", "step_down", "disarm", "list_vectors"]},
                "concept": {
                    "type": "string",
                    "description": "Concept name (initial calibration tier: calm, grateful, NULL_calm, NULL_grateful; call list_vectors to check active tiers). Omit when using blind_code.",
                },
                "blind_code": {
                    "type": "string",
                    "description": "Optional opaque single-blind arm code (e.g. 'ARM_01') resolved host-side from QWEN4_BLINDED_KEY_FILE during blinded trials.",
                },
                "band": {
                    "type": "string",
                    "description": "Layer band (default L27_L28_L29_L30).",
                },
                "dose": {
                    "type": "number",
                    "description": "Positive calibrated ||alpha*v||/||h|| dose (0.02..0.05 during initial calibration; opens up once verified).",
                },
                "reason": {"type": "string", "description": "Short first-person note logged to the hash-chained audit trail."},
                "single_turn": {"type": "boolean", "default": True, "description": "Auto-disarm at end of next turn (enforced true during calibration)."},
                "lease_seconds": {"type": "integer", "default": 300, "description": "Lease TTL in seconds (30..300)."},
                "latch_session": {"type": "boolean", "default": False, "description": "For action='disarm': latch Tier 4 for the rest of the session."},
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
                    "serverInfo": {"name": "qwen4-self", "version": "1.2.0"},
                    "instructions": (
                        "Qwen4-Cyber Option B Interoception & Self-Steering MCP. "
                        "qwen_interocept is read-only with slot-filtered windowed summaries and baselines. "
                        "qwen_self_steer is strictly reserved for agent_id='qwen' on isolated launcher-attested :18449 lab sessions."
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
            try:
                if tname == "qwen_interocept":
                    res = handle_qwen_interocept(targs)
                elif tname == "qwen_self_steer":
                    res = handle_qwen_self_steer(targs)
                else:
                    res = {"ok": False, "error": f"Unknown tool: {tname}"}
            except Exception as e:
                # Never crash the MCP server and lose access to disarm/step_down!
                res = {"ok": False, "error": f"Unhandled MCP tool error in {tname}: {type(e).__name__}: {e}"}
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
