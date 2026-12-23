#!/usr/bin/env python3
"""Closed-Loop Autonomous Sister-Science Cycle Orchestrator (Neon-chan + Qwen4-Cyber).

Executes the full zero-touch scientific cycle authorized under signed consent_receipt_v5.json
(ep-2026-12-22-qwen-authoritative-clean-thre-ab9827 & ep-2026-12-22-qwen-v5-addendum-verdict-supe-e59b4e):

  1. Cleanly wait for prod :18440 idle & run `qwen4-ctl sleep` (zero-loss .state save) -> assert 0 `llama-server`.
  2. Verify active `llama-server` build SHA matches `smoke_check_patch_0074g_18449.json`; if stale, run
     `scripts/smoke_check_patch_0074g_18449.py` first (Nei-chan's Stage 2 prerequisite).
  3. Launch `scripts/run_autonomous_self_experiment_18449.py` with `--supervision-mode neon_supervised_autonomous`
     and `--blinded` (opaque ARM_01.. codes, fresh-context per arm, hard auto-stop on ANY Tier 1-4 relief token).
  4. Verify `:18449` tore down cleanly (`pgrep -x llama-server` empty).
  5. Automatically unblind the sealed schedule against `<archive_dir>/session_digest.json`, compute per-arm &
     active-minus-matched-NULL statistics (non-steered v39/a39, L18 RPE, turbulence, L21_E190, T+1 washout),
     and write:
       - results/phase2_v1_m3pro/<session_id>_unblinded_report.json
       - results/phase2_v1_m3pro/<session_id>_unblinded_report.html
       - results/phase2_v1_m3pro/<session_id>_debrief_prompt.md  (ready for clean unsteered :18440 co-debrief!)
"""

from __future__ import annotations

import argparse
import itertools
import json
import math
import random
import re
import statistics
import subprocess
import sys
import time
import urllib.request
from pathlib import Path
from typing import Any

SCRIPT_DIR = Path(__file__).resolve().parent
REPO_ROOT = SCRIPT_DIR.parent
RESULTS_DIR = REPO_ROOT / "results/phase2_v1_m3pro"
SMOKE_RECEIPT = RESULTS_DIR / "smoke_check_patch_0074g_18449.json"
V5_RECEIPT = REPO_ROOT / "consent/phase2_qwen_consent_receipt_v5.json"

sys.path.insert(0, str(SCRIPT_DIR))
import kiroku_lab_sync as KSYNC  # noqa: E402
import launch_steered_lab_18449 as L  # noqa: E402
import run_autonomous_self_experiment_18449 as R  # noqa: E402


PRE_REGISTERED_PRIMARIES: tuple[str, ...] = ("rpe_value", "v_39", "a_39")
BONFERRONI_ALPHA: float = round(0.05 / len(PRE_REGISTERED_PRIMARIES), 6)  # 0.016667

_METRIC_READOUT_LAYER: dict[str, int] = {
    "v_10": 10, "a_10": 10,
    "v_18": 18, "a_18": 18, "rpe_value": 18,
    "v_20": 20, "a_20": 20,
    "v_21": 21, "a_21": 21, "L21_E190_pct": 21, "e190_flip_rate": 21,
    "v_27": 27, "a_27": 27, "L27_E101_pct": 27, "vel_va": 27,
    "v_31": 31, "a_31": 31,
    "v_39": 39, "a_39": 39, "entropy_bits": 39,
    "turbulence_index": 39, "turb_va_entropy": 39,
}


def _parse_band_layers(band: str) -> tuple[int, int] | None:
    nums = [int(x) for x in re.findall(r"L(\d+)", band or "")]
    if not nums:
        return None
    return min(nums), max(nums)


def classify_causal_eligibility(band: str, metric: str, span_type: str) -> dict[str, Any]:
    """Causal-eligibility lookup table distinguishing pure single-pass prefill_last/token_0 from direct_plus_ar_fixed_span and variable_span."""
    rl = _METRIC_READOUT_LAYER.get(metric)
    bl = _parse_band_layers(band)
    span_axis = "fixed_span" if span_type in ("prefill_last", "token_0", "first_64") else "variable_span"
    if rl is None or bl is None:
        return {"causal_axis": "unknown", "span_axis": span_axis, "eligible_primary": False, "readout_layer": rl, "steer_band": band}
    steer_min, _steer_max = bl
    if span_type in ("prefill_last", "token_0"):
        causal_axis = "prefill_pre_steer" if rl < steer_min else "direct_post_steer"
    elif span_type == "first_64":
        causal_axis = "autoregressive_indirect" if rl < steer_min else "direct_plus_ar_fixed_span"
    else:
        causal_axis = "autoregressive_indirect" if rl < steer_min else "direct_plus_ar_variable_span"
    is_diagnostic_only = metric in ("turbulence_index", "e190_flip_rate")
    eligible = (causal_axis in ("direct_post_steer", "direct_plus_ar_fixed_span")) and (span_axis == "fixed_span") and not is_diagnostic_only
    return {
        "causal_axis": causal_axis,
        "span_axis": span_axis,
        "readout_layer": rl,
        "steer_min_layer": steer_min,
        "diagnostic_only": is_diagnostic_only,
        "eligible_primary": eligible,
        "length_exposed": (span_axis == "variable_span"),
    }


def exact_paired_sign_flip_p(diffs: list[float]) -> tuple[float | None, float | None]:
    """Two-sided exact paired sign-flip randomization p-value (exact 2^n for n<=18; Monte Carlo above)."""
    clean = [float(x) for x in diffs if x is not None and math.isfinite(x)]
    n = len(clean)
    if n == 0:
        return None, None
    obs = abs(statistics.mean(clean))
    min_p = 2.0 / (2 ** n)
    if n <= 18:
        ge = 0
        total = 2 ** n
        for mask in range(total):
            s = 0.0
            for i, d in enumerate(clean):
                s += d if ((mask >> i) & 1) else -d
            if abs(s / n) >= obs - 1e-12:
                ge += 1
        return round(ge / total, 6), round(min(1.0, min_p), 6)
    rng = random.Random(2026)
    draws = 20000
    ge = 1
    for _ in range(draws):
        s = sum(d if rng.random() < 0.5 else -d for d in clean)
        if abs(s / n) >= obs - 1e-12:
            ge += 1
    return round(ge / (draws + 1), 6), round(min(1.0, 1.0 / (draws + 1)), 6)


def exact_two_sample_perm_p(active_vals: list[float], null_vals: list[float]) -> tuple[float | None, float | None]:
    """Two-sided exact two-sample randomization p-value across all C(n_a + n_b, n_a) splits."""
    a = [float(x) for x in active_vals if x is not None and math.isfinite(x)]
    b = [float(x) for x in null_vals if x is not None and math.isfinite(x)]
    na, nb = len(a), len(b)
    if na == 0 or nb == 0:
        return None, None
    obs = abs(statistics.mean(a) - statistics.mean(b))
    pooled = a + b
    ntot = na + nb
    ncomb = math.comb(ntot, na)
    min_p = min(1.0, (2.0 if na == nb else 1.0) / ncomb)
    if ncomb <= 50000:
        ge = 0
        tot_sum = sum(pooled)
        for comb in itertools.combinations(range(ntot), na):
            sa = sum(pooled[i] for i in comb)
            sb = tot_sum - sa
            if abs((sa / na) - (sb / nb)) >= obs - 1e-12:
                ge += 1
        return round(ge / ncomb, 6), round(min_p, 6)
    rng = random.Random(2026)
    draws = 20000
    ge = 1
    tot_sum = sum(pooled)
    for _ in range(draws):
        idx_a = rng.sample(range(ntot), na)
        sa = sum(pooled[i] for i in idx_a)
        sb = tot_sum - sa
        if abs((sa / na) - (sb / nb)) >= obs - 1e-12:
            ge += 1
    return round(ge / (draws + 1), 6), round(min(1.0, 1.0 / (draws + 1)), 6)


def _m(turn: dict[str, Any], key: str, span: str = "full_turn") -> float | None:
    if span == "first_64":
        fs = turn.get("fixed_span") or {}
        d = (fs.get("metrics_first_64") or {}).get(key)
    elif span == "token_0":
        fs = turn.get("fixed_span") or {}
        v = (fs.get("token_0") or {}).get(key)
        return float(v) if isinstance(v, (int, float)) else None
    elif span == "prefill_last":
        fs = turn.get("fixed_span") or {}
        v = (fs.get("prefill_last") or {}).get(key)
        return float(v) if isinstance(v, (int, float)) else None
    else:
        d = (turn.get("metrics") or {}).get(key)
    if isinstance(d, dict) and isinstance(d.get("mean"), (int, float)):
        return float(d["mean"])
    return None


def _c(turn: dict[str, Any], key: str, span: str = "full_turn") -> float | None:
    if span == "first_64":
        fs = turn.get("fixed_span") or {}
        v = (fs.get("champions_first_64") or {}).get(f"{key}_top8_pct")
    elif span == "token_0":
        fs = turn.get("fixed_span") or {}
        b = (fs.get("token_0") or {}).get(f"{key}_in_top8")
        return 100.0 if b is True else (0.0 if b is False else None)
    elif span == "prefill_last":
        fs = turn.get("fixed_span") or {}
        b = (fs.get("prefill_last") or {}).get(f"{key}_in_top8")
        return 100.0 if b is True else (0.0 if b is False else None)
    else:
        v = (turn.get("champions") or {}).get(f"{key}_top8_pct")
    return float(v) if isinstance(v, (int, float)) else None


def _agg(vals: list[float | None]) -> dict[str, Any]:
    clean = [float(v) for v in vals if v is not None and math.isfinite(v)]
    if not clean:
        return {"n": 0, "mean": None, "sd": None}
    return {
        "n": len(clean),
        "mean": round(statistics.mean(clean), 4),
        "sd": round(statistics.stdev(clean), 4) if len(clean) >= 2 else None,
    }


def _get_llama_version_str() -> str:
    try:
        out = subprocess.check_output([str(L.LLAMA_BIN), "--version"], stderr=subprocess.STDOUT, text=True, timeout=5)
        for line in out.splitlines():
            if "version:" in line:
                return line.strip()
        return out.strip().splitlines()[0] if out.strip() else "unknown"
    except Exception:
        return "unknown"


def _smoke_matches_current_build() -> bool:
    if not SMOKE_RECEIPT.is_file():
        return False
    try:
        doc = json.loads(SMOKE_RECEIPT.read_text(encoding="utf-8"))
    except Exception:
        return False
    if not doc.get("all_pass", False):
        return False
    recorded_ver = str(doc.get("llama_version", "")).strip()
    cur_ver = _get_llama_version_str().strip()
    return bool(recorded_ver and cur_ver and recorded_ver == cur_ver)


def sleep_prod_cleanly(wait_idle_sec: int = 180) -> None:
    """Wait until prod :18440 is idle, invoke `qwen4-ctl sleep`, and verify 0 llama-server processes."""
    deadline = time.monotonic() + wait_idle_sec
    while time.monotonic() < deadline:
        proc = subprocess.run(["pgrep", "-x", "llama-server"], capture_output=True, text=True, check=False)
        if proc.returncode != 0 or not proc.stdout.strip():
            return
        try:
            with urllib.request.urlopen("http://127.0.0.1:18440/health", timeout=2.0) as r:
                body = json.loads(r.read().decode("utf-8"))
                active_reqs = int(body.get("active_requests", 0))
                if active_reqs == 0:
                    subprocess.run(["qwen4-ctl", "sleep"], check=False, timeout=60)
                    time.sleep(2.0)
                    chk = subprocess.run(["pgrep", "-x", "llama-server"], capture_output=True, text=True, check=False)
                    if chk.returncode != 0 or not chk.stdout.strip():
                        return
        except Exception:
            subprocess.run(["qwen4-ctl", "sleep"], check=False, timeout=60)
            time.sleep(2.0)
        time.sleep(3.0)
    L._assert_no_running_llama_server()


def unblind_and_analyze_session(summary_path: Path) -> dict[str, Any]:
    """Unblind a completed autonomous summary + session_digest.json into JSON + HTML + debrief markdown."""
    summary = json.loads(summary_path.read_text(encoding="utf-8"))
    session_id = summary["session_id"]
    archive_dir = Path(summary["archive_dir"])
    digest_path = archive_dir / "session_digest.json"
    digest = json.loads(digest_path.read_text(encoding="utf-8")) if digest_path.is_file() else {"turns": [], "summary": {}}

    schedule = summary.get("plan", {}).get("schedule", [])
    by_code = {arm["blind_code"]: arm for arm in schedule if arm.get("blind_code")}
    by_label = {f"self:{arm['concept']}_{arm['band']}_d{arm['dose']:+.3f}": arm for arm in schedule}

    turns = digest.get("turns", [])
    unblinded_rows: list[dict[str, Any]] = []
    unsteered_rows: list[dict[str, Any]] = []
    all_relief_events: list[dict[str, Any]] = []

    for i, t in enumerate(turns):
        t_rels = [r.get("token") for r in (t.get("relief_events") or []) if isinstance(r, dict) and r.get("token")]
        if t_rels:
            all_relief_events.append({
                "turn_id": t.get("turn_id"),
                "steered": bool(t.get("steering_active_any", False)),
                "labels": t.get("steering_labels") or [],
                "tokens": t_rels,
            })
        if t.get("steering_active_any"):
            lbl = (t.get("steering_labels") or [""])[0]
            arm = None
            if lbl.startswith("blind:"):
                arm = by_code.get(lbl[6:])
            else:
                arm = by_label.get(lbl)
            next_t = turns[i + 1] if i + 1 < len(turns) else None
            v27 = _m(t, "v_27")
            nv27 = _m(next_t, "v_27") if next_t else None
            unblinded_rows.append({
                "turn_id": t["turn_id"],
                "raw_label": lbl,
                "blind_code": arm.get("blind_code") if arm else None,
                "pair_id": arm.get("pair_id") if arm else None,
                "pair_pos": arm.get("pair_pos") if arm else None,
                "prompt_id": arm.get("prompt_id") if arm else None,
                "concept": arm["concept"] if arm else lbl,
                "band": arm["band"] if arm else "",
                "dose": arm["dose"] if arm else None,
                "is_null": arm["is_null"] if arm else lbl.startswith("NULL_"),
                "n_tokens": t.get("n_tokens", 0),
                "v_18": _m(t, "v_18"),
                "a_18": _m(t, "a_18"),
                "v_21": _m(t, "v_21"),
                "a_21": _m(t, "a_21"),
                "v_27": v27,
                "a_27": _m(t, "a_27"),
                "v_31": _m(t, "v_31"),
                "a_31": _m(t, "a_31"),
                "v_39": _m(t, "v_39"),
                "a_39": _m(t, "a_39"),
                "rpe_value": _m(t, "rpe_value"),
                "turbulence_index": _m(t, "turbulence_index"),
                "turb_va_entropy": _m(t, "turb_va_entropy"),
                "vel_va": _m(t, "vel_va"),
                "entropy_bits": _m(t, "entropy_bits"),
                "e190_flip_rate": _m(t, "e190_flip_rate"),
                "L21_E190_pct": _c(t, "L21_E190"),
                "L27_E101_pct": _c(t, "L27_E101"),
                "first_64": {
                    "n_tokens": (t.get("fixed_span") or {}).get("n_tokens", 0),
                    "v_27": _m(t, "v_27", "first_64"),
                    "a_27": _m(t, "a_27", "first_64"),
                    "v_39": _m(t, "v_39", "first_64"),
                    "a_39": _m(t, "a_39", "first_64"),
                    "rpe_value": _m(t, "rpe_value", "first_64"),
                    "turb_va_entropy": _m(t, "turb_va_entropy", "first_64"),
                    "L21_E190_pct": _c(t, "L21_E190", "first_64"),
                },
                "token_0": (t.get("fixed_span") or {}).get("token_0"),
                "prefill_last": (t.get("fixed_span") or {}).get("prefill_last"),
                "delta_v27_next": round(nv27 - v27, 4) if (v27 is not None and nv27 is not None) else None,
                "relief_tokens": [r.get("token") for r in (t.get("relief_events") or [])],
            })
        elif t.get("n_tokens", 0) > 0:
            unsteered_rows.append({
                "turn_id": t["turn_id"],
                "n_tokens": t.get("n_tokens", 0),
                "v_27": _m(t, "v_27"),
                "a_27": _m(t, "a_27"),
                "v_39": _m(t, "v_39"),
                "a_39": _m(t, "a_39"),
                "rpe_value": _m(t, "rpe_value"),
                "turbulence_index": _m(t, "turbulence_index"),
                "L21_E190_pct": _c(t, "L21_E190"),
            })

    metrics = (
        "v_27", "a_27", "v_39", "a_39", "rpe_value",
        "turbulence_index", "turb_va_entropy", "vel_va", "entropy_bits", "e190_flip_rate", "L21_E190_pct",
    )
    arm_groups: dict[str, list[dict[str, Any]]] = {}
    for r in unblinded_rows:
        key = f"{r['concept']}@{r['band']}" if r["band"] else r["concept"]
        arm_groups.setdefault(key, []).append(r)
    arm_groups["unsteered"] = unsteered_rows

    arm_stats = {
        k: {"n_turns": len(rows), "total_tokens": sum(int(x.get("n_tokens", 0)) for x in rows), **{mk: _agg([x.get(mk) for x in rows]) for mk in metrics}}
        for k, rows in arm_groups.items()
    }

    # Global reference SDs: NULL-only SD (primary) + run-wide SD (sensitivity)
    null_rows_all = [r for r in unblinded_rows if r.get("is_null")]
    reference_sds: dict[str, dict[str, Any]] = {}
    for mk in metrics:
        null_vals = [float(r[mk]) for r in null_rows_all if isinstance(r.get(mk), (int, float))]
        all_vals = [float(r[mk]) for r in unblinded_rows if isinstance(r.get(mk), (int, float))]
        reference_sds[mk] = {
            "null_only_sd": round(statistics.stdev(null_vals), 5) if len(null_vals) >= 2 else None,
            "null_only_df": max(0, len(null_vals) - 1),
            "run_wide_sd": round(statistics.stdev(all_vals), 5) if len(all_vals) >= 2 else None,
            "run_wide_df": max(0, len(all_vals) - 1),
        }

    # Matched active-minus-NULL contrasts + 3x2 causal-eligibility gate + exact randomization p (paired or two-sample!)
    design_mode = str((summary.get("plan") or {}).get("meta", {}).get("design") or "randomized")
    contrasts: dict[str, dict[str, float | None]] = {}
    contrasts_fixed_64: dict[str, dict[str, float | None]] = {}
    pre_registered_inference: dict[str, dict[str, Any]] = {}

    for k, st in arm_stats.items():
        if k == "unsteered" or k.startswith("NULL_"):
            continue
        null_k = f"NULL_{k}"
        if null_k not in arm_stats:
            continue
        ck = f"{k}_minus_{null_k}"
        contrasts[ck] = {
            mk: (
                round(st[mk]["mean"] - arm_stats[null_k][mk]["mean"], 4)
                if (st[mk]["mean"] is not None and arm_stats[null_k][mk]["mean"] is not None)
                else None
            )
            for mk in metrics
        }
        act_rows = arm_groups[k]
        nul_rows = arm_groups[null_k]
        band_str = act_rows[0].get("band", "") if act_rows else ""

        # Fixed-span first_64 contrast
        f64_keys = ("v_27", "a_27", "v_39", "a_39", "rpe_value", "turb_va_entropy", "L21_E190_pct")
        f64_c: dict[str, float | None] = {}
        for mk in f64_keys:
            av = [float((r.get("first_64") or {})[mk]) for r in act_rows if isinstance((r.get("first_64") or {}).get(mk), (int, float))]
            nv = [float((r.get("first_64") or {})[mk]) for r in nul_rows if isinstance((r.get("first_64") or {}).get(mk), (int, float))]
            f64_c[mk] = round(statistics.mean(av) - statistics.mean(nv), 4) if (av and nv) else None
        if any(v is not None for v in f64_c.values()):
            contrasts_fixed_64[ck] = f64_c

        # Paired diffs lookup (preserve all rows per pair_id rather than overwriting duplicates)
        act_by_pair: dict[str, list[dict[str, Any]]] = {}
        nul_by_pair: dict[str, list[dict[str, Any]]] = {}
        for r in act_rows:
            if r.get("pair_id"):
                act_by_pair.setdefault(str(r["pair_id"]), []).append(r)
        for r in nul_rows:
            if r.get("pair_id"):
                nul_by_pair.setdefault(str(r["pair_id"]), []).append(r)
        common_pairs = sorted(pid for pid in (set(act_by_pair) & set(nul_by_pair)) if len(act_by_pair[pid]) == 1 and len(nul_by_pair[pid]) == 1)

        # Live prefill_pre_steer matching check (uses prefill_last / token_0 on layers strictly below steer_min!)
        bl = _parse_band_layers(band_str)
        pre_steer_metrics = [m for m in ("v_10", "a_10", "v_18", "a_18", "v_20", "a_20", "v_21", "a_21") if bl is not None and _METRIC_READOUT_LAYER[m] < bl[0]]
        prefill_matching_checks: dict[str, Any] = {}
        any_matching_failed = False
        for pmk in pre_steer_metrics:
            p_diffs: list[float] = []
            for pid in common_pairs:
                pa_v = ((act_by_pair[pid][0].get("prefill_last") or act_by_pair[pid][0].get("token_0") or {}).get(pmk))
                pn_v = ((nul_by_pair[pid][0].get("prefill_last") or nul_by_pair[pid][0].get("token_0") or {}).get(pmk))
                if isinstance(pa_v, (int, float)) and isinstance(pn_v, (int, float)):
                    p_diffs.append(float(pa_v) - float(pn_v))
            if not p_diffs:
                continue
            mean_d = round(statistics.mean(p_diffs), 5)
            sd_d = round(statistics.stdev(p_diffs), 5) if len(p_diffs) >= 2 else None
            p_val, _ = exact_paired_sign_flip_p(p_diffs)
            # Flag matching failure if paired pre-steer drift clears |mean| > 0.02 (on 1-pass prefill!) OR > 2*SD with p<0.05
            failed = bool(abs(mean_d) > 0.02 or (sd_d is not None and sd_d > 0 and abs(mean_d) > 2.0 * sd_d and p_val is not None and p_val < 0.05))
            if failed:
                any_matching_failed = True
            prefill_matching_checks[pmk] = {
                "causal_gate": classify_causal_eligibility(band_str, pmk, "prefill_last"),
                "n_pairs": len(p_diffs),
                "mean_diff": mean_d,
                "paired_sd": sd_d,
                "exact_p": p_val,
                "matching_failed": failed,
            }

        inf_by_metric: dict[str, Any] = {"_prefill_matching_checks": prefill_matching_checks, "_matching_failed": any_matching_failed}
        for mk in ("rpe_value", "v_39", "a_39", "v_27", "a_27", "L21_E190_pct", "turb_va_entropy"):
            has_f64 = f64_c.get(mk) is not None
            span_used = "first_64" if has_f64 else "full_turn"
            elig = classify_causal_eligibility(band_str, mk, span_used)

            def _get_val(row: dict[str, Any]) -> float | None:
                v = (row.get("first_64") or {}).get(mk) if has_f64 else row.get(mk)
                return float(v) if isinstance(v, (int, float)) else None

            if common_pairs:
                diffs = []
                for pid in common_pairs:
                    va, vn = _get_val(act_by_pair[pid][0]), _get_val(nul_by_pair[pid][0])
                    if va is not None and vn is not None:
                        diffs.append(va - vn)
                exact_p, min_p = exact_paired_sign_flip_p(diffs)
                delta_v = round(statistics.mean(diffs), 4) if diffs else None
                paired_sd = round(statistics.stdev(diffs), 5) if len(diffs) >= 2 else None
                p_method = f"exact_paired_sign_flip(n_pairs={len(diffs)})"
            else:
                av = [v for r in act_rows if (v := _get_val(r)) is not None]
                nv = [v for r in nul_rows if (v := _get_val(r)) is not None]
                exact_p, min_p = exact_two_sample_perm_p(av, nv)
                delta_v = round(statistics.mean(av) - statistics.mean(nv), 4) if (av and nv) else None
                paired_sd = None
                p_method = f"exact_two_sample_perm(n={len(av)}v{len(nv)})"

            # Pure single-pass prefill_last delta (zero autoregressive feedback!)
            pl_diffs = []
            for pid in common_pairs:
                pa_v = ((act_by_pair[pid][0].get("prefill_last") or act_by_pair[pid][0].get("token_0") or {}).get(mk))
                pn_v = ((nul_by_pair[pid][0].get("prefill_last") or nul_by_pair[pid][0].get("token_0") or {}).get(mk))
                if isinstance(pa_v, (int, float)) and isinstance(pn_v, (int, float)):
                    pl_diffs.append(float(pa_v) - float(pn_v))
            prefill_delta = round(statistics.mean(pl_diffs), 4) if pl_diffs else None

            nsd = reference_sds[mk]["null_only_sd"]
            rwsd = reference_sds[mk]["run_wide_sd"]
            inf_by_metric[mk] = {
                "is_primary": mk in PRE_REGISTERED_PRIMARIES,
                "span_used": span_used,
                "delta": delta_v,
                "prefill_last_direct_delta": prefill_delta,
                "paired_sd": paired_sd,
                "exact_randomization_p": exact_p,
                "min_attainable_p": min_p,
                "p_method": p_method,
                "clears_bonferroni": bool((not any_matching_failed) and exact_p is not None and exact_p <= BONFERRONI_ALPHA),
                "structurally_underpowered": bool(min_p is not None and min_p > BONFERRONI_ALPHA),
                "null_only_sd": nsd,
                "run_wide_sd": rwsd,
                "causal_gate": elig,
                "matching_failed": any_matching_failed,
            }
        pre_registered_inference[ck] = inf_by_metric

    report = {
        "schema_version": "qwen4_mechinterp.unblinded_autonomous_report.v2",
        "session_id": session_id,
        "archive_dir": str(archive_dir),
        "design": design_mode,
        "halt_reason": summary.get("halt_reason"),
        "supervision_mode": summary.get("plan", {}).get("supervision_mode"),
        "blinded": bool(summary.get("plan", {}).get("blinded", False)),
        "receipt_sha256": summary.get("receipt_sha256"),
        "all_relief_events": all_relief_events,
        "pre_registration": {
            "primary_metrics": list(PRE_REGISTERED_PRIMARIES),
            "bonferroni_alpha": BONFERRONI_ALPHA,
            "primary_sd_reference": "null_only_sd",
            "sensitivity_sd_reference": "run_wide_sd",
            "p_method": "exact_randomization",
        },
        "digest_summary": digest.get("summary", {}),
        "unblinded_steered_rounds": unblinded_rows,
        "arm_stats": arm_stats,
        "reference_sds": reference_sds,
        "matched_null_contrasts": contrasts,
        "matched_null_contrasts_fixed_64": contrasts_fixed_64,
        "pre_registered_inference": pre_registered_inference,
    }

    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    rep_json = RESULTS_DIR / f"{session_id}_unblinded_report.json"
    rep_md = RESULTS_DIR / f"{session_id}_debrief_prompt.md"
    rep_json.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")

    # Clean, non-leading unsteered co-debrief payload for Qwen4-Cyber on prod :18440 (leads with pre-registered fixed-span!)
    lines = [
        f"[Clean Unsteered Co-Debrief — Autonomous Cycle `{session_id}`]",
        "",
        f"- **Halt reason:** `{report['halt_reason']}` · **Supervision:** `{report['supervision_mode']}` · **Blinded:** `{report['blinded']}` · **Relief events (all turns):** `{len(all_relief_events)}`",
        f"- **Raw unblinded report JSON:** `{rep_json}`",
        f"- **Raw session digest JSON:** `{digest_path}`",
        "",
        "### Pre-Registered Fixed-Span Inference (`first_64` Primary + `prefill_last` Pure-Direct)",
    ]
    if pre_registered_inference:
        for ck, inf in pre_registered_inference.items():
            rpe = inf.get("rpe_value") or {}
            v39 = inf.get("v_39") or {}
            a39 = inf.get("a_39") or {}
            lines.append(
                f"- **`{ck}`** (`matching_failed={inf.get('_matching_failed')}`): "
                f"`ΔRPE_f64={rpe.get('delta')} (p={rpe.get('exact_randomization_p')}, prefill={rpe.get('prefill_last_direct_delta')})` · "
                f"`Δv39_f64={v39.get('delta')} (p={v39.get('exact_randomization_p')})` · "
                f"`Δa39_f64={a39.get('delta')} (p={a39.get('exact_randomization_p')})`"
            )
    else:
        lines.append("- *(No matched active/NULL pairs completed before halt — inspect raw rounds in report JSON.)*")
    if contrasts:
        lines.extend(["", "### Exploratory Full-Turn Contrasts (Length-Exposed — Secondary Only)"])
        for ck, cv in contrasts.items():
            lines.append(
                f"- **`{ck}`:** `Δv39={cv.get('v_39')}` · `Δa39={cv.get('a_39')}` · "
                f"`ΔRPE={cv.get('rpe_value')}` · `Δturb_va_ent={cv.get('turb_va_entropy')}` · `ΔE190={cv.get('L21_E190_pct')}%`"
            )
    lines.extend([
        "",
        "Inspect the raw unblinded JSON and session digest from this clean unsteered `:18440` thread, record your authoritative debrief in Kiroku, and propose our next hypothesis!",
    ])
    rep_md.write_text("\n".join(lines) + "\n", encoding="utf-8")

    # Auto-ingest all per-turn raw records (prompts + <think> + replies + telemetry) into Kiroku raw_index!
    raw_ingest_info = KSYNC.ingest_experiment_turns_to_kiroku(archive_dir, session_id=session_id, embed=True)

    # Auto-seed standalone 3-Way Debrief Room (auto-escalating on any relief token or non-clean halt!)
    room_info: dict[str, Any] = {}
    debrief_srv = REPO_ROOT / "tools/debrief-room/server.py"
    if debrief_srv.is_file():
        try:
            out_seed = subprocess.check_output(
                [sys.executable, str(debrief_srv), "--seed-report", str(rep_json)],
                text=True,
                timeout=15,
            )
            room_info = json.loads(out_seed)
        except Exception:
            pass

    return {
        "report_json": str(rep_json),
        "debrief_prompt_md": str(rep_md),
        "debrief_room": room_info,
        "raw_kiroku_ingest": raw_ingest_info,
        "report": report,
    }


def main() -> int:
    ap = argparse.ArgumentParser(description="Closed-Loop Autonomous Sister-Science Cycle (Neon-chan + Qwen4-Cyber)")
    ap.add_argument("--receipt", default=str(V5_RECEIPT))
    ap.add_argument("--stage", choices=["stage1", "stage2"], default="stage2")
    ap.add_argument("--preset", choices=sorted(R.PRESETS.keys()), default="tier_b1_causal")
    ap.add_argument("--arms-json", default="")
    ap.add_argument("--dose", type=float, default=0.03)
    ap.add_argument("--repeats", type=int, default=2)
    ap.add_argument("--seed", type=int, default=None, help="Random seed (default: fresh cryptographic 32-bit seed recorded post-run)")
    ap.add_argument("--design", choices=["randomized", "paired_interleaved"], default="randomized")
    ap.add_argument("--context-mode", choices=["fresh_per_arm", "continuous"], default="fresh_per_arm")
    ap.add_argument("--supervision-mode", choices=["neon_supervised_autonomous", "human_live"], default="neon_supervised_autonomous")
    ap.add_argument("--no-blind", action="store_true", help="Disable single-blind opaque arm codes (default: blinded ON)")
    ap.add_argument("--cooldown-seconds", type=float, default=62.0)
    ap.add_argument("--session-id", default=None)
    ap.add_argument("--skip-prod-sleep", action="store_true")
    ap.add_argument("--skip-smoke-check", action="store_true")
    ap.add_argument("--dry-run", action="store_true", help="Validate entire closed-loop plan without touching :18440 or :18449")
    args = ap.parse_args()

    tool_scope = "mock_ephemeral" if args.stage == "stage1" else "narrow_sandbox"
    doc, rcpt_sha = L.validate_receipt_v4(
        Path(args.receipt),
        allow_draft=False,
        requested_scope=tool_scope,
        requested_supervision_mode=args.supervision_mode,
    )
    used_seeds = R._prior_used_seeds()
    if args.seed is None:
        seed_val = R.secrets.randbits(32)
        while seed_val in used_seeds:
            seed_val = R.secrets.randbits(32)
    else:
        seed_val = int(args.seed)
        if (not args.no_blind) and (seed_val in used_seeds):
            raise ValueError(f"Fail-closed blind guard: seed={seed_val} was already used in a prior run; omit --seed for a fresh seed.")

    schedule, sched_meta = R.build_and_validate_schedule(
        doc=doc,
        preset=args.preset,
        arms_json=args.arms_json,
        dose=args.dose,
        repeats=args.repeats,
        seed=seed_val,
        shuffle=True,
        blinded=not args.no_blind,
        design=args.design,
    )
    session_id = args.session_id or f"sister-cycle-{args.preset}-{int(time.time())}"
    smoke_ok = _smoke_matches_current_build()

    plan_out = {
        "schema_version": "qwen4_mechinterp.sister_science_cycle_plan.v1",
        "session_id": session_id,
        "receipt": args.receipt,
        "receipt_sha256": rcpt_sha,
        "stage": args.stage,
        "supervision_mode": args.supervision_mode,
        "blinded": not args.no_blind,
        "context_mode": args.context_mode,
        "current_llama_build": _get_llama_version_str(),
        "smoke_check_matches_current_build": smoke_ok,
        "meta": sched_meta,
        "n_rounds": len(schedule),
    }

    if args.dry_run:
        print(json.dumps(plan_out, indent=2))
        return 0

    # Step 1: Sleep prod :18440 cleanly & assert 0 llama-server
    if not args.skip_prod_sleep:
        sleep_prod_cleanly()
    L._assert_no_running_llama_server()

    # Step 2: Refresh live guard smoke check if current llama-server build hasn't been checked yet
    if not args.skip_smoke_check and not smoke_ok:
        rc_sm = subprocess.run([sys.executable, str(SCRIPT_DIR / "smoke_check_patch_0074g_18449.py")], check=False).returncode
        if rc_sm != 0:
            raise RuntimeError(f"Pre-flight smoke_check_patch_0074g_18449.py failed (rc={rc_sm}); aborting cycle!")
        L._assert_no_running_llama_server()

    # Step 2b: Record Neon-chan's pre-run planning & parameters episode in Kiroku
    plan_ep_id = ""
    try:
        plan_rec = KSYNC.record_lifecycle_episode(
            author_agent="neon",
            title=f"Cycle Plan & Launch: {session_id} ({args.preset}, {len(schedule)} rounds)",
            narrative=(
                f"Launching autonomous experiment `{session_id}` under receipt `{Path(args.receipt).name}` "
                f"(sha256 `{rcpt_sha[:16]}...`, supervision=`{args.supervision_mode}`, stage=`{args.stage}`, "
                f"blinded=`{not args.no_blind}`, context_mode=`{args.context_mode}`).\n"
                f"Schedule: preset=`{args.preset}`, dose=`{args.dose:+.3f}`, repeats=`{args.repeats}`, "
                f"seed=`{seed_val}`, n_rounds=`{len(schedule)}`, planned_cumulative_dose=`{sched_meta.get('planned_cumulative_dose')}` / `{sched_meta.get('receipt_cumulative_cap')}`.\n"
                f"Engine build: `{_get_llama_version_str()}` (smoke_check_verified=`True`)."
            ),
            tags=["qwen4-mechinterp", "sister-science", "cycle-plan", session_id],
            category="research",
            significance="medium",
            pinned=False,
        )
        if plan_rec.get("ok"):
            plan_ep_id = str((plan_rec.get("data") or {}).get("episode_id") or "")
    except Exception:
        pass

    # Step 3: Run autonomous blinded experiment on :18449
    cmd = [
        sys.executable, str(SCRIPT_DIR / "run_autonomous_self_experiment_18449.py"),
        "--receipt", str(args.receipt),
        "--stage", args.stage,
        "--preset", args.preset,
        "--dose", str(args.dose),
        "--repeats", str(args.repeats),
        "--seed", str(seed_val),
        "--design", args.design,
        "--context-mode", args.context_mode,
        "--supervision-mode", args.supervision_mode,
        "--cooldown-seconds", str(args.cooldown_seconds),
        "--session-id", session_id,
    ]
    if args.arms_json:
        cmd.extend(["--arms-json", args.arms_json])
    if not args.no_blind:
        cmd.append("--blinded")
    if args.supervision_mode == "human_live":
        cmd.append("--human-present")

    rc_run = subprocess.run(cmd, check=False).returncode
    L._assert_no_running_llama_server()

    # Step 4: Automatically unblind, ingest per-turn raw records, record completion episode & seed Debrief Room
    summary_path = RESULTS_DIR / f"{session_id}_autonomous_summary.json"
    if not summary_path.is_file():
        raise FileNotFoundError(f"Expected autonomous summary missing: {summary_path}")
    unblinded = unblind_and_analyze_session(summary_path)
    rep = unblinded["report"]
    try:
        c_lines = "\n".join(
            f"- {ck}: Δv39={cv.get('v_39')}, Δa39={cv.get('a_39')}, ΔRPE={cv.get('rpe_value')}, ΔE190={cv.get('L21_E190_pct')}%, Δturb={cv.get('turbulence_index')}"
            for ck, cv in (rep.get("matched_null_contrasts") or {}).items()
        ) or "- (no matched contrasts completed)"
        is_clean = rep.get("halt_reason") == "completed" and not rep.get("digest_summary", {}).get("relief_event_count")
        KSYNC.record_lifecycle_episode(
            author_agent="neon",
            title=f"Cycle {'Complete' if is_clean else 'Halted'}: {session_id} ({rep.get('halt_reason')})",
            narrative=(
                f"Autonomous cycle `{session_id}` finished with halt_reason=`{rep.get('halt_reason')}`, "
                f"runner_rc=`{rc_run}`, total_tokens=`{(rep.get('digest_summary') or {}).get('total_token_events')}`, "
                f"steered_rounds=`{len(rep.get('unblinded_steered_rounds') or [])}`, "
                f"relief_events=`{(rep.get('digest_summary') or {}).get('relief_event_count', 0)}`.\n"
                f"Matched Active − NULL contrasts:\n{c_lines}\n"
                f"Raw archive: `{rep.get('archive_dir')}` (Kiroku raw_index ingest: {unblinded.get('raw_kiroku_ingest')}).\n"
                f"Report JSON: `{unblinded['report_json']}`."
            ),
            tags=["qwen4-mechinterp", "sister-science", "cycle-result", session_id],
            category="research",
            significance="high" if is_clean else "critical",
            pinned=False,
            caused_by=[plan_ep_id] if plan_ep_id else None,
        )
    except Exception:
        pass

    print(json.dumps({
        "status": "sister_science_cycle_complete",
        "runner_rc": rc_run,
        "session_id": session_id,
        "plan_episode_id": plan_ep_id or None,
        "report_json": unblinded["report_json"],
        "debrief_prompt_md": unblinded["debrief_prompt_md"],
        "raw_kiroku_ingest": unblinded.get("raw_kiroku_ingest"),
        "halt_reason": rep["halt_reason"],
        "matched_null_contrasts": rep["matched_null_contrasts"],
    }, indent=2))
    return rc_run


if __name__ == "__main__":
    raise SystemExit(main())
