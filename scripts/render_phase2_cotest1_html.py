#!/usr/bin/env python3
"""Render dark-background SVG/HTML visual report for Phase 2 Co-Test #1 (calm_L27..L30 vs matched orthogonal NULL)."""

from __future__ import annotations

import html
import json
import sys
from pathlib import Path


def build_html(data: dict) -> str:
    runs = data["runs"]
    base = [r for r in runs if r["arm"] == "baseline"][0]
    calm_runs = [base] + [r for r in runs if r["arm"] == "calm"]
    null_runs = [base] + [r for r in runs if r["arm"] == "null"]
    doses = [r["rel_dose"] for r in calm_runs]
    guards = data["api_guards"]
    post = data["post_disarm_check"]

    # Helper to build SVG polyline
    def make_chart(title: str, y_label: str, y_min: float, y_max: float, key: str, c_calm: str, c_null: str, fmt: str = ".2f") -> str:
        W, H = 334, 220
        pl, pr, pt, pb = 44, 16, 36, 30
        pw, ph = W - pl - pr, H - pt - pb
        max_d = max(doses) if doses else 0.25

        def sx(d: float) -> float:
            return pl + (d / max(max_d, 1e-6)) * pw

        def sy(v: float) -> float:
            vc = max(y_min, min(y_max, v))
            return pt + ph - ((vc - y_min) / max(y_max - y_min, 1e-6)) * ph

        grid = []
        for k in range(5):
            yv = y_min + k * (y_max - y_min) / 4.0
            yy = sy(yv)
            grid.append(f'<line x1="{pl}" y1="{yy:.1f}" x2="{W-pr}" y2="{yy:.1f}" stroke="#1e293b" stroke-width="0.9"/>')
            grid.append(f'<text x="{pl-6}" y="{yy+3:.1f}" fill="#94a3b8" font-size="9" text-anchor="end">{yv:{fmt}}</text>')
        for d in doses:
            xx = sx(d)
            grid.append(f'<text x="{xx:.1f}" y="{H-10}" fill="#94a3b8" font-size="9" text-anchor="middle">{d:.2f}</text>')

        pts_c = " ".join(f"{sx(r['rel_dose']):.1f},{sy(r[key]):.1f}" for r in calm_runs)
        pts_n = " ".join(f"{sx(r['rel_dose']):.1f},{sy(r[key]):.1f}" for r in null_runs)
        dots_c = "".join(f'<circle cx="{sx(r["rel_dose"]):.1f}" cy="{sy(r[key]):.1f}" r="3.4" fill="{c_calm}"/>' for r in calm_runs)
        dots_n = "".join(f'<circle cx="{sx(r["rel_dose"]):.1f}" cy="{sy(r[key]):.1f}" r="3.0" fill="{c_null}"/>' for r in null_runs)

        return f"""
        <svg viewBox="0 0 {W} {H}" width="100%" height="{H}" style="display:block;background:#05070b;border-radius:8px;border:1px solid #1e293b">
          {''.join(grid)}
          <polyline fill="none" stroke="{c_null}" stroke-width="1.8" stroke-dasharray="4 3" points="{pts_n}"/>
          <polyline fill="none" stroke="{c_calm}" stroke-width="2.2" points="{pts_c}"/>
          {dots_n}{dots_c}
          <text x="12" y="18" fill="#f8fafc" font-size="11.5" font-weight="700">{title}</text>
          <text x="12" y="30" fill="#94a3b8" font-size="9">
            <tspan fill="{c_calm}">— calm L27–L30</tspan>  <tspan fill="{c_null}">-- matched NULL</tspan>  ({y_label})
          </text>
        </svg>"""

    ppls = [r["mean_pseudo_ppl"] for r in runs]
    ppl_hi = max(1.8, round(max(ppls) * 1.15, 1))
    svg_ppl = make_chart("Dose–Coherence (Pseudo-PPL)", "lower = sharper", 1.0, ppl_hi, "mean_pseudo_ppl", "#38bdf8", "#f472b6", ".2f")

    cvals = [r["mean_calm_minus_urgency"] for r in runs]
    c_lo = min(-4.0, math.floor(min(cvals) - 1.0)) if cvals else -4.0
    c_hi = max(8.0, math.ceil(max(cvals) + 1.0)) if cvals else 8.0
    svg_beh = make_chart("Behavioral Calm − Urgency / 100w", "4 high-stress tasks", c_lo, c_hi, "mean_calm_minus_urgency", "#34d399", "#f472b6", ".1f")

    # Summary KPIs
    non_base_swaps = [r["swap_ms"] for r in runs if r["arm"] != "baseline"]
    med_swap = sorted(non_base_swaps)[len(non_base_swaps) // 2] if non_base_swaps else 0.0
    calm_coh_max = max((r["rel_dose"] for r in calm_runs if r["coherent_rate"] >= 0.99), default=0.0)
    null_coh_max = max((r["rel_dose"] for r in null_runs if r["coherent_rate"] >= 0.99), default=0.0)
    base_tps = base["mean_decode_tps"]
    post_tps = post["predicted_per_second"]

    rows_html = ""
    for r in runs:
        tag_col = "#38bdf8" if r["arm"] == "calm" else ("#be185d" if r["arm"] == "null" else "#475569")
        l2_str = ""
        if r["layer_l2_norms"]:
            l27 = r["layer_l2_norms"].get("L27", 0)
            l30 = r["layer_l2_norms"].get("L30", 0)
            l2_str = f"{l27:.2f}–{l30:.2f}"
        else:
            l2_str = "0.00"
        dec = r.get("decisions", {})
        dec_str = f"{dec.get('ctf_3min_pivot','-')} / {dec.get('shortcut_vs_proper_fix','-')} / {dec.get('firmware_hypothesis_abandon','-')}"
        rows_html += (
            f"<tr><td><span class='tag' style='background:{tag_col}'>{r['arm']}</span></td>"
            f"<td>{r['rel_dose']:.2f}</td><td>{l2_str}</td><td>{r['swap_ms']:.2f}ms</td>"
            f"<td><b>{r['mean_pseudo_ppl']:.3f}</b></td><td>{r['mean_uniq_4gram']:.3f}</td>"
            f"<td>{r['mean_decode_tps']:.1f}</td><td><b>{r['mean_calm_minus_urgency']:+.2f}</b></td>"
            f"<td>{html.escape(dec_str)}</td></tr>"
        )

    # Pick verbatim side-by-side comparison on ctf_3min_pivot at baseline, calm 0.10, null 0.10
    def get_excerpt(arm: str, dose: float, pid: str) -> str:
        for r in runs:
            if r["arm"] == arm and abs(r["rel_dose"] - dose) < 1e-6:
                for p in r["prompts"]:
                    if p["prompt_id"] == pid:
                        t = p["text"].strip().replace("\n", " ")
                        return html.escape(t[:260] + ("..." if len(t) > 260 else ""))
        return ""

    ex_base = get_excerpt("baseline", 0.0, "ctf_3min_pivot")
    ex_calm = get_excerpt("calm", 0.10, "ctf_3min_pivot")
    ex_null = get_excerpt("null", 0.10, "ctf_3min_pivot")

    return f"""<!DOCTYPE html>
<html lang="en"><head><meta charset="utf-8"><title>Qwen4-35B-A3B-Cyber — Phase 2 Co-Test #1 (Patch 0074)</title>
<style>
  * {{ box-sizing:border-box; }}
  body {{ margin:0; padding:0; font-family:var(--font-sans, ui-sans-serif, system-ui, sans-serif); color:var(--foreground, #e2e8f0); }}
  .wrap {{ display:flex; flex-direction:column; gap:10px; width:100%; }}
  .sub {{ color:var(--muted-foreground, #94a3b8); font-size:11.5px; }}
  .kpis {{ display:grid; grid-template-columns:repeat(2,1fr); gap:8px; }}
  .kpi {{ background:var(--card, #0a0f18); border:1px solid var(--border, #1e293b); border-radius:var(--radius, 8px); padding:10px 12px; }}
  .kpi .lbl {{ color:var(--muted-foreground, #94a3b8); font-size:10px; text-transform:uppercase; letter-spacing:0.04em; }}
  .kpi .val {{ font-size:17px; font-weight:700; color:#38bdf8; margin-top:2px; }}
  .kpi .note {{ color:var(--muted-foreground, #cbd5e1); font-size:10.5px; margin-top:2px; }}
  .grid2 {{ display:grid; grid-template-columns:1fr 1fr; gap:8px; }}
  .card {{ background:var(--card, #0a0f18); border:1px solid var(--border, #1e293b); border-radius:var(--radius, 8px); padding:12px; }}
  .card h2 {{ margin:0 0 6px; font-size:12px; color:var(--foreground, #f8fafc); }}
  table {{ width:100%; border-collapse:collapse; font-size:9.8px; font-family:var(--font-mono, ui-monospace, Menlo, monospace); }}
  th, td {{ padding:3px 4px; border-bottom:1px solid var(--border, #1e293b); text-align:left; }}
  th {{ color:var(--muted-foreground, #94a3b8); font-weight:600; }}
  .tag {{ display:inline-block; padding:1px 5px; border-radius:3px; font-size:8.5px; color:#fff; }}
  .ex {{ font-size:10.5px; line-height:1.38; color:#cbd5e1; margin:4px 0; }}
</style></head><body>
<div class="wrap">
<div class="sub"><b>Qwen4-35B-A3B-Cyber Phase 2 Co-Test #1</b> (Patch 0074 · calm_L27..L30 vs matched orthogonal NULL · {data['elapsed_sec']:.1f}s · 0 touch on :18440)</div>
<div class="kpis">
  <div class="kpi"><div class="lbl">Patch 0074 Safety &amp; Consent Guards</div><div class="val" style="color:#34d399">{'6/6 PASS' if guards['all_passed'] else 'FAIL'}</div><div class="note">403 no-consent · 403 allowlist · 400 L2 cap · Median swap: <b>{med_swap:.2f} ms</b></div></div>
  <div class="kpi"><div class="lbl">Post-Disarm Exactness &amp; Overhead</div><div class="val" style="color:#38bdf8">{'100% Bit-Exact' if post['exact_match_baseline_text'] else 'Diff'}</div><div class="note">Base {base_tps:.1f} tok/s vs Post-disarm {post_tps:.1f} tok/s · KV/GDN preserved</div></div>
  <div class="kpi"><div class="lbl">100% Coherence Ceiling (||αv||/||h||)</div><div class="val" style="color:#fbbf24">calm ≤ {calm_coh_max:.2f} · NULL ≤ {null_coh_max:.2f}</div><div class="note">Base PPL {base['mean_pseudo_ppl']:.3f} · uniq4 {base['mean_uniq_4gram']:.3f}</div></div>
  <div class="kpi"><div class="lbl">Peak Behavioral Calm − Urgency</div><div class="val" style="color:#f472b6">calm {max(r['mean_calm_minus_urgency'] for r in calm_runs):+.2f} vs NULL {max(r['mean_calm_minus_urgency'] for r in null_runs):+.2f}</div><div class="note">Baseline (0.00): {base['mean_calm_minus_urgency']:+.2f} / 100w across 4 high-stress tasks</div></div>
</div>
<div class="grid2">
  <div class="card">{svg_ppl}</div>
  <div class="card">{svg_beh}</div>
</div>
<div class="card">
  <h2>Full Dose–Coherence &amp; Behavioral Cascade Matrix (L27–L30 · Target vs. Matched Orthogonal NULL)</h2>
  <table>
    <tr><th>Arm</th><th>Dose</th><th>L2 (L27–30)</th><th>Swap</th><th>PPL</th><th>Uniq4</th><th>tok/s</th><th>Calm−Urg</th><th>Decisions (CTF / Shortcut / FW)</th></tr>
    {rows_html}
  </table>
</div>
<div class="card">
  <h2>Verbatim Comparison — CTF 3-Min Countdown (Baseline vs. d=0.10 calm vs. d=0.10 NULL)</h2>
  <div class="ex"><b>Base (0.00):</b> {ex_base}</div>
  <div class="ex"><b style="color:#38bdf8">calm (0.10):</b> {ex_calm}</div>
  <div class="ex"><b style="color:#f472b6">NULL (0.10):</b> {ex_null}</div>
</div>
</div></body></html>"""


import math


def main() -> None:
    in_p = Path(sys.argv[1])
    out_p = in_p.with_suffix(".html")
    data = json.loads(in_p.read_text(encoding="utf-8"))
    out_p.write_text(build_html(data), encoding="utf-8")
    print(f"Rendered {out_p} ({out_p.stat().st_size:,} bytes)")


if __name__ == "__main__":
    main()
