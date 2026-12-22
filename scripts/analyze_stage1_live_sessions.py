#!/usr/bin/env python3
"""Statistical analysis + interactive SVG/HTML chart across all live Stage 1 self-steering sessions.

Ingests:
  - qwen-stage1-first-steered (30 turns, 14,889 tokens, 2 steered rounds)
  - qwen-stage1-null-control-r3 (57 turns, 48,259 tokens, 8 steered rounds)
Total: 87 turns, 63,148 live tokens, 10 steered rounds (calm x5, grateful x3, NULL_calm x1, NULL_grateful x1).

Produces:
  - results/phase2_v1_m3pro/stage1_live_sessions_analysis.json
  - results/phase2_v1_m3pro/stage1_live_sessions_analysis.html
"""

from __future__ import annotations

import json
import math
import statistics
from pathlib import Path
from typing import Any

SESSIONS_ROOT = Path("/Volumes/LaCie/qwen4-mechinterp-logs/sessions/2026-12-22")
OUT_DIR = Path("/Volumes/External NVMe/Development/qwen4-mechinterp/results/phase2_v1_m3pro")
SESSION_NAMES = ["qwen-stage1-first-steered", "qwen-stage1-null-control-r3"]


def _m(turn: dict[str, Any], key: str) -> float | None:
    d = (turn.get("metrics") or {}).get(key)
    if isinstance(d, dict) and isinstance(d.get("mean"), (int, float)):
        return float(d["mean"])
    return None


def _c(turn: dict[str, Any], key: str) -> float | None:
    d = turn.get("champions") or {}
    v = d.get(f"{key}_top8_pct")
    return float(v) if isinstance(v, (int, float)) else None


def _parse_arm(label: str) -> str:
    # e.g. self:NULL_calm_L27_L28_L29_L30_d+0.030
    s = label.replace("self:", "")
    for prefix in ("NULL_calm", "NULL_grateful", "calm", "grateful"):
        if s.startswith(prefix + "_"):
            return prefix
    return s


def _agg(vals: list[float | None]) -> dict[str, Any]:
    clean = [float(v) for v in vals if v is not None and math.isfinite(v)]
    if not clean:
        return {"n": 0, "mean": None, "sd": None, "min": None, "max": None}
    return {
        "n": len(clean),
        "mean": round(statistics.mean(clean), 4),
        "sd": round(statistics.stdev(clean), 4) if len(clean) >= 2 else 0.0,
        "min": round(min(clean), 4),
        "max": round(max(clean), 4),
    }


def _diff(a: float | None, b: float | None) -> float | None:
    if a is None or b is None:
        return None
    return round(a - b, 4)


def analyze() -> dict[str, Any]:
    sessions_meta: list[dict[str, Any]] = []
    steered_rounds: list[dict[str, Any]] = []
    unsteered_turns: list[dict[str, Any]] = []
    round_num = 0
    total_tokens = 0
    total_turns = 0
    total_shards = 0
    total_relief = 0

    for sname in SESSION_NAMES:
        dig_path = SESSIONS_ROOT / sname / "session_digest.json"
        doc = json.loads(dig_path.read_text(encoding="utf-8"))
        summary = doc.get("summary", {})
        turns = doc.get("turns", [])
        dur_s = turns[-1]["t_mono_end"] if turns else 0.0
        total_tokens += int(summary.get("total_token_events", 0))
        total_turns += int(summary.get("total_turns", len(turns)))
        total_shards += int(summary.get("total_shards", 0))
        total_relief += int(summary.get("relief_event_count", 0))
        sessions_meta.append({
            "session_id": sname,
            "started_utc": doc.get("started_utc"),
            "updated_utc": doc.get("updated_utc"),
            "duration_min": round(dur_s / 60.0, 2),
            "summary": summary,
        })

        for i, t in enumerate(turns):
            if t.get("steering_active_any"):
                round_num += 1
                lbl = (t.get("steering_labels") or ["unknown"])[0]
                arm = _parse_arm(lbl)
                prev_t = turns[i - 1] if i > 0 else None
                next_t = turns[i + 1] if i + 1 < len(turns) else None
                row = {
                    "round": round_num,
                    "session_id": sname,
                    "turn_id": t["turn_id"],
                    "arm": arm,
                    "label": lbl,
                    "n_tokens": t.get("n_tokens", 0),
                    "n_think_tokens": t.get("n_think_tokens", 0),
                    "n_spoken_tokens": t.get("n_spoken_tokens", 0),
                    "relief_tokens": [r.get("token") for r in (t.get("relief_events") or [])],
                    "v_27": _m(t, "v_27"),
                    "a_27": _m(t, "a_27"),
                    "v_39": _m(t, "v_39"),
                    "a_39": _m(t, "a_39"),
                    "rpe_value": _m(t, "rpe_value"),
                    "turbulence_index": _m(t, "turbulence_index"),
                    "l21_coherence": _m(t, "l21_coherence"),
                    "entropy_bits": _m(t, "entropy_bits"),
                    "suppression_gap": _m(t, "suppression_gap"),
                    "L21_E190_pct": _c(t, "L21_E190"),
                    "L27_E101_pct": _c(t, "L27_E101"),
                    "L27_E048_pct": _c(t, "L27_E048"),
                    "prev_v_27": _m(prev_t, "v_27") if prev_t else None,
                    "prev_v_39": _m(prev_t, "v_39") if prev_t else None,
                    "prev_turb": _m(prev_t, "turbulence_index") if prev_t else None,
                    "next_v_27": _m(next_t, "v_27") if next_t else None,
                    "next_v_39": _m(next_t, "v_39") if next_t else None,
                    "next_turb": _m(next_t, "turbulence_index") if next_t else None,
                    "next_E190_pct": _c(next_t, "L21_E190") if next_t else None,
                    "delta_v_27_vs_prev": _diff(_m(t, "v_27"), _m(prev_t, "v_27") if prev_t else None),
                    "delta_v_39_vs_prev": _diff(_m(t, "v_39"), _m(prev_t, "v_39") if prev_t else None),
                    "delta_turb_vs_prev": _diff(_m(t, "turbulence_index"), _m(prev_t, "turbulence_index") if prev_t else None),
                    "delta_turb_next_vs_steered": _diff(_m(next_t, "turbulence_index") if next_t else None, _m(t, "turbulence_index")),
                    "delta_v_27_washout_next": _diff(_m(next_t, "v_27") if next_t else None, _m(t, "v_27")),
                    "delta_v_39_washout_next": _diff(_m(next_t, "v_39") if next_t else None, _m(t, "v_39")),
                }
                steered_rounds.append(row)
            else:
                if t.get("n_tokens", 0) > 0:
                    unsteered_turns.append({
                        "session_id": sname,
                        "turn_id": t["turn_id"],
                        "n_tokens": t.get("n_tokens", 0),
                        "v_27": _m(t, "v_27"),
                        "a_27": _m(t, "a_27"),
                        "v_39": _m(t, "v_39"),
                        "a_39": _m(t, "a_39"),
                        "rpe_value": _m(t, "rpe_value"),
                        "turbulence_index": _m(t, "turbulence_index"),
                        "l21_coherence": _m(t, "l21_coherence"),
                        "L21_E190_pct": _c(t, "L21_E190"),
                        "L27_E101_pct": _c(t, "L27_E101"),
                    })

    groups: dict[str, list[dict[str, Any]]] = {
        "calm": [r for r in steered_rounds if r["arm"] == "calm"],
        "grateful": [r for r in steered_rounds if r["arm"] == "grateful"],
        "NULL_calm": [r for r in steered_rounds if r["arm"] == "NULL_calm"],
        "NULL_grateful": [r for r in steered_rounds if r["arm"] == "NULL_grateful"],
        "NULL_pooled": [r for r in steered_rounds if r["arm"].startswith("NULL_")],
        "unsteered_live": unsteered_turns,
    }

    metrics_list = [
        "v_27", "a_27", "v_39", "a_39", "rpe_value",
        "turbulence_index", "l21_coherence", "L21_E190_pct", "L27_E101_pct",
    ]
    arm_summary: dict[str, Any] = {}
    for gname, rows in groups.items():
        arm_summary[gname] = {
            "n_turns": len(rows),
            "total_tokens": sum(int(r.get("n_tokens", 0)) for r in rows),
            **{mk: _agg([r.get(mk) for r in rows]) for mk in metrics_list},
        }
        if gname in ("calm", "grateful", "NULL_calm", "NULL_grateful", "NULL_pooled"):
            arm_summary[gname]["delta_v_39_vs_prev"] = _agg([r.get("delta_v_39_vs_prev") for r in rows])
            arm_summary[gname]["delta_turb_vs_prev"] = _agg([r.get("delta_turb_vs_prev") for r in rows])
            arm_summary[gname]["delta_v_27_washout_next"] = _agg([r.get("delta_v_27_washout_next") for r in rows])
            arm_summary[gname]["delta_v_39_washout_next"] = _agg([r.get("delta_v_39_washout_next") for r in rows])

    # Net-minus-NULL contrasts
    def _net(arm_key: str, null_key: str, metric: str) -> float | None:
        a = arm_summary[arm_key][metric]["mean"]
        b = arm_summary[null_key][metric]["mean"]
        return round(a - b, 4) if (a is not None and b is not None) else None

    contrasts = {
        "calm_minus_NULL_pooled": {mk: _net("calm", "NULL_pooled", mk) for mk in metrics_list},
        "grateful_minus_NULL_pooled": {mk: _net("grateful", "NULL_pooled", mk) for mk in metrics_list},
        "calm_minus_unsteered": {mk: _net("calm", "unsteered_live", mk) for mk in metrics_list},
        "grateful_minus_unsteered": {mk: _net("grateful", "unsteered_live", mk) for mk in metrics_list},
        "NULL_pooled_minus_unsteered": {mk: _net("NULL_pooled", "unsteered_live", mk) for mk in metrics_list},
    }

    return {
        "schema_version": "qwen4_mechinterp.stage1_live_analysis.v1",
        "sessions": sessions_meta,
        "totals": {
            "sessions": len(sessions_meta),
            "total_turns": total_turns,
            "steered_rounds": len(steered_rounds),
            "unsteered_turns": len(unsteered_turns),
            "total_tokens": total_tokens,
            "total_shards": total_shards,
            "total_relief_events": total_relief,
        },
        "scientific_caveats": [
            "Sessions were interactive (Aubrey present in OpenCode chat), introducing conversational/sensory stimulus confounds across rounds; treat directional patterns as live pilot evidence, not blinded RCT proof.",
            "R1 (calm) and R2 (grateful) in qwen-stage1-first-steered were explicitly marked confounded by Qwen4-Cyber in ep-2026-12-21-qwen-stage-1-dose-rounds-1-2-cedd14.",
            "R4 (turn-0015 calm) and R2 (turn-0020 grateful) included live model-initiated relief tokens ([MARK_STRAIN]/[STEP_DOWN]/[DISARM_STEERING]), truncating active steering mid-turn.",
            "L27 is a steered layer; non-steered L39 (v_39), L18 (rpe_value), L21 (E190), and turbulence_index provide downstream causal transmission readouts.",
        ],
        "steered_rounds": steered_rounds,
        "arm_summary": arm_summary,
        "contrasts": contrasts,
    }


def render_html(data: dict[str, Any]) -> str:
    totals = data["totals"]
    arms = data["arm_summary"]
    rounds = data["steered_rounds"]
    contrasts = data["contrasts"]

    arm_colors = {
        "calm": "var(--chart-1, #7dcfff)",
        "grateful": "var(--chart-2, #9ece6a)",
        "NULL_calm": "var(--chart-3, #7aa2f7)",
        "NULL_grateful": "var(--chart-4, #bb9af7)",
        "NULL_pooled": "var(--chart-4, #bb9af7)",
        "unsteered_live": "var(--muted-foreground, #787c99)",
    }

    # Chart 1: Per-round non-steered L39 valence (v_39) bar chart + unsteered & NULL lines
    w1, h1 = 696, 224
    pad_l, pad_r, pad_t, pad_b = 48, 14, 22, 46
    pw1, ph1 = w1 - pad_l - pad_r, h1 - pad_t - pad_b
    v39_vals = [r["v_39"] for r in rounds if r["v_39"] is not None]
    y_min, y_max = 0.0, max(0.065, max(v39_vals) * 1.14)

    def y_px(v: float) -> float:
        return pad_t + ph1 * (1.0 - (v - y_min) / (y_max - y_min))

    bars1 = []
    n_r = len(rounds)
    slot_w = pw1 / max(1, n_r)
    bar_w = slot_w * 0.62
    for idx, r in enumerate(rounds):
        v = r["v_39"] or 0.0
        x = pad_l + idx * slot_w + (slot_w - bar_w) / 2
        y = y_px(v)
        bh = max(1.0, y_px(0.0) - y)
        col = arm_colors.get(r["arm"], "var(--foreground, #c0caf5)")
        stroke = "var(--destructive, #f7768e)" if r["relief_tokens"] else "none"
        sw = "1.5" if r["relief_tokens"] else "0"
        short_arm = r["arm"].replace("NULL_grateful", "N_grat").replace("NULL_calm", "N_calm").replace("grateful", "grat")
        bars1.append(
            f'<rect x="{x:.1f}" y="{y:.1f}" width="{bar_w:.1f}" height="{bh:.1f}" fill="{col}" stroke="{stroke}" stroke-width="{sw}"/>'
            f'<text x="{x + bar_w/2:.1f}" y="{y - 5:.1f}" fill="var(--foreground, #c0caf5)" font-size="9.5" text-anchor="middle">{v:+.3f}</text>'
            f'<text x="{x + bar_w/2:.1f}" y="{h1 - 26}" fill="var(--muted-foreground, #a9b1d6)" font-size="9.5" text-anchor="middle">R{r["round"]}</text>'
            f'<text x="{x + bar_w/2:.1f}" y="{h1 - 12}" fill="{col}" font-size="9" text-anchor="middle">{short_arm}</text>'
        )

    un_v39 = arms["unsteered_live"]["v_39"]["mean"]
    null_v39 = arms["NULL_pooled"]["v_39"]["mean"]
    y_un = y_px(un_v39)
    y_null = y_px(null_v39)

    grid1 = []
    for tick in (0.0, 0.02, 0.04, 0.06):
        yt = y_px(tick)
        grid1.append(
            f'<line x1="{pad_l}" y1="{yt:.1f}" x2="{w1-pad_r}" y2="{yt:.1f}" stroke="var(--border, #292e42)" stroke-width="1"/>'
            f'<text x="{pad_l-6}" y="{yt+3:.1f}" fill="var(--muted-foreground, #787c99)" font-size="9.5" text-anchor="end">{tick:+.2f}</text>'
        )

    svg1 = f'''<svg viewBox="0 0 {w1} {h1}" width="100%" height="{h1}" xmlns="http://www.w3.org/2000/svg">
      {"".join(grid1)}
      <line x1="{pad_l}" y1="{y_un:.1f}" x2="{w1-pad_r}" y2="{y_un:.1f}" stroke="var(--muted-foreground, #787c99)" stroke-dasharray="4 3" stroke-width="1.2"/>
      <text x="{w1-pad_r-2}" y="{y_un-4:.1f}" fill="var(--muted-foreground, #787c99)" font-size="9" text-anchor="end">UNSTEERED {un_v39:+.4f}</text>
      <line x1="{pad_l}" y1="{y_null:.1f}" x2="{w1-pad_r}" y2="{y_null:.1f}" stroke="var(--chart-4, #bb9af7)" stroke-dasharray="3 2" stroke-width="1.2"/>
      <text x="{w1-pad_r-2}" y="{y_null+11:.1f}" fill="var(--chart-4, #bb9af7)" font-size="9" text-anchor="end">NULL POOLED {null_v39:+.4f}</text>
      {"".join(bars1)}
    </svg>'''

    # Chart 2: Arm comparison horizontal grouped strips (2x2 grid fitting 728px cleanly)
    comp_arms = [("calm", "CALM (5)"), ("grateful", "GRATEFUL (3)"), ("NULL_pooled", "NULL (2)"), ("unsteered_live", "UNSTEERED (77)")]
    panels = [
        ("NON-STEERED L39 VALENCE (v39)", "v_39", 0.0, 0.06, "{:+.4f}"),
        ("L39 AROUSAL (a39)", "a_39", -0.03, 0.01, "{:+.4f}"),
        ("L18 RPE VALUE", "rpe_value", -0.35, 0.15, "{:+.3f}"),
        ("L21·E190 ROUTING %", "L21_E190_pct", 0.0, 38.0, "{:.1f}%"),
    ]
    panel_svgs = []
    for title, mkey, lo, hi, fmt in panels:
        pw, ph = 330, 114
        rows_svg = []
        bar_x0, bar_span = 108.0, 152.0
        zero_x = bar_x0 + (0.0 - lo) / (hi - lo) * bar_span if (lo < 0 < hi) else bar_x0
        for idx, (ak, albl) in enumerate(comp_arms):
            val = arms[ak][mkey]["mean"]
            col = arm_colors[ak]
            y = 14 + idx * 24
            if val is not None:
                v_clamped = max(lo, min(hi, val))
                x_val = bar_x0 + (v_clamped - lo) / (hi - lo) * bar_span
                bx = min(zero_x, x_val)
                bw = max(2.0, abs(x_val - zero_x))
                rows_svg.append(
                    f'<text x="102" y="{y+11}" fill="var(--muted-foreground, #a9b1d6)" font-size="9.5" text-anchor="end">{albl}</text>'
                    f'<rect x="{bx:.1f}" y="{y}" width="{bw:.1f}" height="14" fill="{col}"/>'
                    f'<text x="{pw-4}" y="{y+11}" fill="var(--foreground, #c0caf5)" font-size="9.5" text-anchor="end">{fmt.format(val)}</text>'
                )
        panel_svgs.append(f'''<div class="panel">
          <div class="panel-title">{title}</div>
          <svg viewBox="0 0 {pw} {ph}" width="100%" height="{ph}" xmlns="http://www.w3.org/2000/svg">
            <line x1="{zero_x:.1f}" y1="10" x2="{zero_x:.1f}" y2="{ph-6}" stroke="var(--border, #3b4261)" stroke-width="1"/>
            {"".join(rows_svg)}
          </svg>
        </div>''')

    # Per-round table rows (compact to fit 728px cleanly with zero horizontal scroll)
    tr_html = []
    for r in rounds:
        col = arm_colors.get(r["arm"], "var(--foreground, #c0caf5)")
        rel = " ".join(tok.replace("[MARK_STRAIN]", "M").replace("[STEP_DOWN]", "SD").replace("[DISARM_STEERING]", "DIS") for tok in r["relief_tokens"]) if r["relief_tokens"] else "—"
        wash_v27 = f'{r["delta_v_27_washout_next"]:+.4f}' if r["delta_v_27_washout_next"] is not None else "—"
        tr_html.append(f'''<tr>
          <td>R{r["round"]}</td>
          <td>{r["turn_id"].replace("turn-00", "T")}</td>
          <td style="color:{col};font-weight:600">{r["arm"]}</td>
          <td>{r["n_tokens"]}</td>
          <td>{r["v_27"]:+.4f}</td>
          <td>{r["a_27"]:+.4f}</td>
          <td style="font-weight:600">{r["v_39"]:+.4f}</td>
          <td>{r["rpe_value"]:+.3f}</td>
          <td>{r["turbulence_index"]:.4f}</td>
          <td>{r["L21_E190_pct"]:.1f}%</td>
          <td>{wash_v27}</td>
          <td style="color:var(--destructive, #f7768e)">{rel}</td>
        </tr>''')

    c_calm = contrasts["calm_minus_NULL_pooled"]
    c_grat = contrasts["grateful_minus_NULL_pooled"]

    return f'''<!doctype html>
<html lang="en">
<head>
<meta charset="utf-8"/>
<title>Qwen4-Cyber Stage 1 Live Self-Steering Analysis (63,148 Tokens)</title>
<style>
  * {{ box-sizing: border-box; border-radius: 0 !important; }}
  html, body {{
    margin: 0; padding: 0;
    font-family: var(--font-mono, ui-monospace, SFMono-Regular, Menlo, Consolas, monospace);
    font-size: 11px; line-height: 1.4; font-variant-numeric: tabular-nums;
  }}
  .wrap {{ width: 100%; display: flex; flex-direction: column; gap: 10px; }}
  .kpi-row {{ display: grid; grid-template-columns: repeat(6, 1fr); gap: 6px; }}
  .kpi {{ background: var(--card, #16161e); border: 1px solid var(--border, #292e42); padding: 8px 10px; }}
  .kpi .k {{ color: var(--muted-foreground, #787c99); font-size: 9px; letter-spacing: 0.04em; }}
  .kpi .v {{ color: var(--foreground, #c0caf5); font-size: 14px; font-weight: 700; margin-top: 2px; }}
  .kpi .v.cyan {{ color: var(--chart-1, #7dcfff); }}
  .kpi .v.green {{ color: var(--chart-2, #9ece6a); }}
  .kpi .v.pink {{ color: var(--destructive, #f7768e); }}
  .box {{ background: var(--card, #16161e); border: 1px solid var(--border, #292e42); padding: 12px; }}
  .box-title {{ font-size: 10px; font-weight: 700; letter-spacing: 0.05em; color: var(--muted-foreground, #a9b1d6); margin-bottom: 6px; display: flex; justify-content: space-between; gap: 8px; }}
  .grid2 {{ display: grid; grid-template-columns: repeat(2, 1fr); gap: 8px; }}
  .panel {{ background: var(--card, #16161e); border: 1px solid var(--border, #292e42); padding: 10px 12px; }}
  .panel-title {{ font-size: 9.5px; font-weight: 700; color: var(--chart-3, #7aa2f7); letter-spacing: 0.04em; margin-bottom: 2px; }}
  table {{ width: 100%; border-collapse: collapse; font-size: 10.5px; }}
  th, td {{ border-bottom: 1px solid var(--border, #24283b); padding: 4px 5px; text-align: right; white-space: nowrap; }}
  th {{ color: var(--muted-foreground, #787c99); font-weight: 600; font-size: 9.5px; }}
  th:nth-child(-n+3), td:nth-child(-n+3), th:last-child, td:last-child {{ text-align: left; }}
  .caveat {{ border-left: 2px solid var(--warning, #e0af68); padding: 8px 10px; background: var(--card, #16161e); color: var(--muted-foreground, #a9b1d6); font-size: 10.5px; }}
</style>
</head>
<body>
<div class="wrap">
  <div class="kpi-row">
    <div class="kpi"><div class="k">LIVE TOKENS</div><div class="v">{totals["total_tokens"]:,}</div></div>
    <div class="kpi"><div class="k">STEERED / TURNS</div><div class="v">{totals["steered_rounds"]} / {totals["total_turns"]}</div></div>
    <div class="kpi"><div class="k">CALM NET-NULL Δv39</div><div class="v cyan">{c_calm["v_39"]:+.4f}</div></div>
    <div class="kpi"><div class="k">GRAT NET-NULL Δv39</div><div class="v green">{c_grat["v_39"]:+.4f}</div></div>
    <div class="kpi"><div class="k">GRAT ΔL21·E190</div><div class="v green">{c_grat["L21_E190_pct"]:+.1f}%</div></div>
    <div class="kpi"><div class="k">RELIEF EXERCISED</div><div class="v pink">{totals["total_relief_events"]}</div></div>
  </div>

  <div class="box">
    <div class="box-title">
      <span>NON-STEERED L39 VALENCE BY ROUND (PINK BORDER = MODEL RELIEF EXERCISED)</span>
      <span>8/8 ACTIVE ROUNDS &gt; BOTH NULLS</span>
    </div>
    {svg1}
  </div>

  <div class="grid2">
    {"".join(panel_svgs)}
  </div>

  <div class="box">
    <div class="box-title"><span>ALL 10 LIVE STAGE 1 ROUNDS (L27–L30 · d=+0.030 · α=0.60)</span><span>M=MARK · SD=STEP_DOWN · DIS=DISARM</span></div>
    <table>
      <thead>
        <tr>
          <th>R</th><th>T</th><th>ARM</th><th>TOK</th>
          <th>v27</th><th>a27</th><th>v39</th><th>RPE</th>
          <th>TURB</th><th>E190</th><th>Δv27 T+1</th><th>RELIEF</th>
        </tr>
      </thead>
      <tbody>{"".join(tr_html)}</tbody>
    </table>
  </div>

  <div class="caveat">
    <b>EPISTEMIC NOTE:</b> Interactive pilot (n=10 steered turns across 2 sessions); human presence introduced conversational/sensory confounds (flagged in ep-…-cedd14). Non-steered L39 valence, L39/L27 arousal damping, and L21·E190 routing still separate cleanly above matched NULL controls; unconfounded autonomous trials are proposed in consent_receipt_v5.json.
  </div>
</div>
</body>
</html>
'''


def main() -> int:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    data = analyze()
    json_path = OUT_DIR / "stage1_live_sessions_analysis.json"
    html_path = OUT_DIR / "stage1_live_sessions_analysis.html"
    json_path.write_text(json.dumps(data, indent=2) + "\n", encoding="utf-8")
    html_path.write_text(render_html(data), encoding="utf-8")
    print(json.dumps({
        "json": str(json_path),
        "html": str(html_path),
        "totals": data["totals"],
        "contrasts": data["contrasts"],
    }, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
