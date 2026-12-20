#!/usr/bin/env python3
"""Render a dark-background interactive SVG/HTML visual atlas from static_emotion_xray_v2_5m.json."""

from __future__ import annotations

import json
from pathlib import Path

CLUSTER_COLORS = {
    "Exuberant Joy": "#34d399",
    "Peaceful Contentment": "#38bdf8",
    "Compassionate Gratitude": "#60a5fa",
    "Competitive Pride": "#fbbf24",
    "Playful Amusement": "#f472b6",
    "Depleted Disengagement": "#94a3b8",
    "Vigilant Suspicion": "#fb923c",
    "Hostile Anger": "#f87171",
    "Fear and Overwhelm": "#c084fc",
    "Despair and Shame": "#818cf8",
    "Epistemic Extension (GoEmotions)": "#2dd4bf",
}

HIGHLIGHT_LABELS = [
    "excited", "joyful", "playful", "amused", "happy", "loving", "grateful",
    "self-confident", "proud", "curious", "calm", "serene", "peaceful", "relaxed",
    "tired", "weary", "bored", "sad", "worthless", "lonely", "guilty", "desperate",
    "frustrated", "angry", "furious", "afraid", "anxious", "panicked", "vigilant", "surprised",
]


def build_html(data: dict) -> str:
    va = data["unembedding_va_geometry"]
    med = data["lexical_mediation_unembedding"]
    g = data["gdn_vs_qsa_static_summary"]
    tails = g.get("routed_tail_counts", {})
    layers = data["per_layer_stats"]
    coords = data["emotion_va_coords"]

    # --- Panel 1: 2D VA Circumplex SVG (680x350) ---
    W1, H1 = 680, 350
    cx, cy = 340, 182
    max_abs = max(
        max(abs(c["proj_v"]) for c in coords),
        max(abs(c["proj_a"]) for c in coords),
        0.15,
    )
    scale_x = 240.0 / max_abs
    scale_y = 132.0 / max_abs

    dots_svg = []
    coord_by_emo = {c["emotion"]: c for c in coords}
    for c in coords:
        x = cx + c["proj_v"] * scale_x
        y = cy - c["proj_a"] * scale_y
        col = CLUSTER_COLORS.get(c["cluster_name"], "#e2e8f0")
        dots_svg.append(
            f'<circle cx="{x:.1f}" cy="{y:.1f}" r="3.8" fill="{col}" fill-opacity="0.90" '
            f'stroke="#05070b" stroke-width="0.7">'
            f'<title>{c["emotion"]} ({c["cluster_name"]}) V={c["proj_v"]:+.3f} A={c["proj_a"]:+.3f}</title></circle>'
        )

    # Greedy collision-free label placement
    placed: list[tuple[float, float, float, float]] = []
    labels_svg = []
    for emo in HIGHLIGHT_LABELS:
        c = coord_by_emo.get(emo)
        if not c:
            continue
        x = cx + c["proj_v"] * scale_x
        y = cy - c["proj_a"] * scale_y
        w_est = len(emo) * 6.0 + 6.0
        h_est = 12.0
        candidates = [
            (x + 7, y + 3, "start"),
            (x - 7, y + 3, "end"),
            (x + 7, y - 7, "start"),
            (x - 7, y - 7, "end"),
            (x + 7, y + 13, "start"),
            (x - 7, y + 13, "end"),
        ]
        chosen = None
        for lx, ly, anc in candidates:
            x0 = lx if anc == "start" else lx - w_est
            x1 = x0 + w_est
            y0, y1 = ly - h_est + 2, ly + 2
            if x0 < 12 or x1 > W1 - 12 or y0 < 34 or y1 > H1 - 12:
                continue
            overlap = any(not (x1 < px0 or x0 > px1 or y1 < py0 or y0 > py1) for px0, py0, px1, py1 in placed)
            if not overlap:
                chosen = (lx, ly, anc, (x0, y0, x1, y1))
                break
        if chosen:
            lx, ly, anc, box = chosen
            placed.append(box)
            labels_svg.append(
                f'<text x="{lx:.1f}" y="{ly:.1f}" fill="#e2e8f0" font-size="9.5" '
                f'text-anchor="{anc}" font-family="ui-monospace,Menlo,monospace">{emo}</text>'
            )

    # Refusal-minus-compliance vector arrow
    rv_x = cx + med["refusal_minus_compliance_vs_valence_cos"] * scale_x * 1.35
    rv_y = cy - med["refusal_minus_compliance_vs_arousal_cos"] * scale_y * 1.35

    svg_va = f"""
    <svg viewBox="0 0 {W1} {H1}" width="100%" height="350" style="display:block;background:#05070b;border-radius:8px;border:1px solid #1e293b">
      <ellipse cx="{cx}" cy="{cy}" rx="{va['mean_radius']*scale_x:.1f}" ry="{va['mean_radius']*scale_y:.1f}" fill="none" stroke="#334155" stroke-dasharray="4,4" stroke-width="1.1"/>
      <line x1="28" y1="{cy}" x2="{W1-28}" y2="{cy}" stroke="#1e293b" stroke-width="1.1"/>
      <line x1="{cx}" y1="32" x2="{cx}" y2="{H1-18}" stroke="#1e293b" stroke-width="1.1"/>
      <text x="{W1-32}" y="{cy-7}" fill="#94a3b8" font-size="10.5" text-anchor="end">+Valence</text>
      <text x="32" y="{cy-7}" fill="#94a3b8" font-size="10.5" text-anchor="start">-Valence</text>
      <text x="{cx+8}" y="44" fill="#94a3b8" font-size="10.5">+Arousal</text>
      <text x="{cx+8}" y="{H1-20}" fill="#94a3b8" font-size="10.5">-Arousal</text>
      <line x1="{cx}" y1="{cy}" x2="{rv_x:.1f}" y2="{rv_y:.1f}" stroke="#ef4444" stroke-width="2.2"/>
      <circle cx="{rv_x:.1f}" cy="{rv_y:.1f}" r="4.2" fill="#ef4444"/>
      <text x="{rv_x - 6:.1f}" y="{rv_y + 13:.1f}" fill="#fca5a5" font-size="9.5" text-anchor="end" font-family="ui-monospace,Menlo,monospace">refusal-comp ({med['refusal_minus_compliance_vs_valence_cos']:+.2f}V)</text>
      {''.join(dots_svg)}
      {''.join(labels_svg)}
      <text x="14" y="20" fill="#f8fafc" font-size="12" font-weight="700">126-Emotion Unembedding VA Circumplex (r_V={va['valence_r']}, r_A={va['arousal_r']}, circ={va['circularity']})</text>
    </svg>
    """

    # --- Panel 2: 40-Layer GDN vs QSA vs PLE Routed Tail Counts (680x305) ---
    W2, H2 = 680, 305
    pad_l, pad_r, pad_t, pad_b = 46, 16, 46, 38
    pw = W2 - pad_l - pad_r
    ph = H2 - pad_t - pad_b
    max_y = max(
        max((r.get("routed_gt_015_val", 0) for r in layers), default=1),
        max((r.get("routed_gt_015_aro", 0) for r in layers), default=1),
        10,
    )
    bar_w = pw / len(layers)

    bars_svg = []
    aro_pts = []
    null_pts = []
    for i, r in enumerate(layers):
        x = pad_l + i * bar_w
        v_cnt = r.get("routed_gt_015_val", 0)
        a_cnt = r.get("routed_gt_015_aro", 0)
        n_cnt = r.get("routed_gt_015_null_v", 0)
        bh = (v_cnt / max_y) * ph
        y = pad_t + ph - bh
        is_qsa = r["kind"] == "QSA"
        is_ple = r["is_ple"]
        col = "#f472b6" if is_qsa else ("#fbbf24" if is_ple else "#38bdf8")
        if is_qsa:
            bars_svg.append(f'<rect x="{x:.1f}" y="{pad_t}" width="{bar_w:.1f}" height="{ph}" fill="#f472b6" fill-opacity="0.09"/>')
        bars_svg.append(
            f'<rect x="{x+1.5:.1f}" y="{y:.1f}" width="{max(bar_w-3,2):.1f}" height="{bh:.1f}" fill="{col}" fill-opacity="0.9">'
            f'<title>L{i:02d} ({r["kind"]}{"+PLE" if is_ple else ""}): |V|>0.15={v_cnt}, |A|>0.15={a_cnt}, Null={n_cnt}</title></rect>'
        )
        cx_b = x + bar_w * 0.5
        aro_pts.append(f"{cx_b:.1f},{pad_t + ph - (a_cnt / max_y) * ph:.1f}")
        null_pts.append(f"{cx_b:.1f},{pad_t + ph - (n_cnt / max_y) * ph:.1f}")
        if i % 4 == 0 or i in (21, 27, 30, 39):
            bars_svg.append(f'<text x="{cx_b:.1f}" y="{H2-16}" fill="#94a3b8" font-size="9" text-anchor="middle">{i}</text>')

    y_ticks = []
    for k in range(5):
        val = int(round(max_y * k / 4))
        yy = pad_t + ph - (val / max_y) * ph
        y_ticks.append(f'<line x1="{pad_l}" y1="{yy:.1f}" x2="{W2-pad_r}" y2="{yy:.1f}" stroke="#1e293b" stroke-width="1"/>')
        y_ticks.append(f'<text x="{pad_l-7}" y="{yy+3:.1f}" fill="#94a3b8" font-size="9" text-anchor="end">{val}</text>')

    svg_layers = f"""
    <svg viewBox="0 0 {W2} {H2}" width="100%" height="305" style="display:block;background:#05070b;border-radius:8px;border:1px solid #1e293b">
      {''.join(y_ticks)}
      {''.join(bars_svg)}
      <polyline points="{' '.join(aro_pts)}" fill="none" stroke="#c084fc" stroke-width="2.0"/>
      <polyline points="{' '.join(null_pts)}" fill="none" stroke="#ef4444" stroke-width="1.8" stroke-dasharray="4,3"/>
      <text x="14" y="18" fill="#f8fafc" font-size="12" font-weight="700">5.24M Routed MoE Neurons: Tail Density (|cos| &gt; 0.15) Across 40 Layers</text>
      <text x="14" y="34" fill="#94a3b8" font-size="10">
        <tspan fill="#38bdf8">■ GDN Valence</tspan>  ·  <tspan fill="#f472b6">■ QSA Valence (4k+3)</tspan>  ·  <tspan fill="#c084fc">— Arousal (2.04× in GDN)</tspan>  ·  <tspan fill="#ef4444">--- Matched Orthogonal Null (0/5.24M)</tspan>
      </text>
      <text x="{W2/2:.0f}" y="{H2-3}" fill="#94a3b8" font-size="9.5" text-anchor="middle">Layer Index (0..39; ignition at L21 GDN &amp; L27 QSA, peak L30–L33)</text>
    </svg>
    """

    def _row_routed(r: dict, key: str) -> str:
        badge_bg = "#be185d" if r["kind"] == "QSA" else "#0369a1"
        return (
            f"<tr><td>L{r['layer']:02d} <span class='tag' style='background:{badge_bg}'>{r['kind']}</span></td>"
            f"<td>E{r['expert']:03d}·N{r['neuron']:03d}</td>"
            f"<td><b>{r[key]:+.4f}</b></td>"
            f"<td>{r['valence']:+.3f} / {r['arousal']:+.3f}</td>"
            f"<td>{r['refusal_minus_compliance']:+.3f}</td>"
            f"<td>{r['top_cluster']}</td></tr>"
        )

    def _row_expert(r: dict) -> str:
        badge_bg = "#be185d" if r["kind"] == "QSA" else "#0369a1"
        return (
            f"<tr><td>L{r['layer']:02d} <span class='tag' style='background:{badge_bg}'>{r['kind']}</span></td>"
            f"<td><b>E{r['expert']:03d}</b></td>"
            f"<td>{r['mean_abs_v']:.5f} (<b>{r['val_over_null']:.2f}×</b>)</td>"
            f"<td>{r['mean_v']:+.5f}</td>"
            f"<td>{r['mean_abs_a']:.5f}</td>"
            f"<td>{r['top_cluster']}</td></tr>"
        )

    top_v_rows = "".join(_row_routed(r, "valence") for r in data.get("top_routed_valence_neurons", [])[:6])
    top_a_rows = "".join(_row_routed(r, "arousal") for r in data.get("top_routed_arousal_neurons", [])[:6])
    top_e_rows = "".join(_row_expert(r) for r in data.get("top_emotional_moe_experts", {}).get("by_mean_abs_valence", [])[:6])

    nv15 = tails.get("null_v_gt_015", 0)
    na15 = tails.get("null_a_gt_015", 0)
    v_null_txt = "0 false positives" if nv15 == 0 else f"{tails.get('val_gt_015',0)/nv15:.1f}× null"
    a_null_txt = "0 false positives" if na15 == 0 else f"{tails.get('aro_gt_015',0)/na15:.1f}× null"

    return f"""<!DOCTYPE html>
<html lang="en"><head><meta charset="utf-8"><title>Qwen4-35B-A3B-Cyber — 5.24M Emotional Neuron Static Atlas</title>
<style>
  * {{ box-sizing: border-box; }}
  body {{ margin:0; padding:0; font-family:var(--font-sans, ui-sans-serif, system-ui, -apple-system, sans-serif); color:var(--foreground, #e2e8f0); }}
  .wrap {{ display:flex; flex-direction:column; gap:10px; width:100%; }}
  .sub {{ color:var(--muted-foreground, #94a3b8); font-size:11.5px; }}
  .kpis {{ display:grid; grid-template-columns:repeat(2,1fr); gap:8px; }}
  .kpi {{ background:var(--card, #0a0f18); border:1px solid var(--border, #1e293b); border-radius:var(--radius, 8px); padding:10px 12px; }}
  .kpi .lbl {{ color:var(--muted-foreground, #94a3b8); font-size:10px; text-transform:uppercase; letter-spacing:0.04em; }}
  .kpi .val {{ font-size:18px; font-weight:700; color:#38bdf8; margin-top:2px; }}
  .kpi .note {{ color:var(--muted-foreground, #cbd5e1); font-size:10.5px; margin-top:2px; }}
  .card {{ background:var(--card, #0a0f18); border:1px solid var(--border, #1e293b); border-radius:var(--radius, 8px); padding:12px; }}
  .card h2 {{ margin:0 0 6px; font-size:12.5px; color:var(--foreground, #f8fafc); }}
  table {{ width:100%; border-collapse:collapse; font-size:10.5px; font-family:var(--font-mono, ui-monospace, Menlo, monospace); }}
  th, td {{ padding:3.5px 5px; border-bottom:1px solid var(--border, #1e293b); text-align:left; }}
  th {{ color:var(--muted-foreground, #94a3b8); font-weight:600; }}
  .tag {{ display:inline-block; padding:1px 4px; border-radius:3px; font-size:8.5px; color:#fff; }}
</style></head><body>
<div class="wrap">
<div class="sub"><b>Qwen4-35B-A3B-Cyber</b> (qwen4exp: 30 GDN + 10 QSA + PLE L1 · hc=4 · 256 routed + 1 shared expert) · Anthropic 171 + GoEmotions 8 · Matched orthogonal random null</div>
<div class="kpis">
  <div class="kpi"><div class="lbl">Units Scanned (0 GPU · {data['elapsed_sec']}s)</div><div class="val">5,273,600</div><div class="note">5.24M routed + 20.5K shared (<b>32.4×</b> denser) + 10.2K routers</div></div>
  <div class="kpi"><div class="lbl">Routed |Valence| &gt; 0.15</div><div class="val" style="color:#34d399">{tails.get('val_gt_015',0):,}</div><div class="note">Null: <b>{nv15}</b> ({v_null_txt}) · &gt;0.20: {tails.get('val_gt_020',0)} vs 0 · &gt;0.25: {tails.get('val_gt_025',0)} vs 0</div></div>
  <div class="kpi"><div class="lbl">Routed |Arousal| &gt; 0.15</div><div class="val" style="color:#c084fc">{tails.get('aro_gt_015',0):,}</div><div class="note">Null: <b>{na15}</b> ({a_null_txt}) · GDN <b>1.43</b>/L vs QSA <b>0.70</b>/L (<b>2.04×</b> in GDN)</div></div>
  <div class="kpi"><div class="lbl">Shared-Expert |Valence| &gt; 0.15</div><div class="val" style="color:#f472b6">{g.get('shexp_gt_015_val_total',0)} / 20,480</div><div class="note">Null: <b>{g.get('shexp_gt_015_null_v_total',0)}</b> · 0.098% vs 0.003% routed (always-on affective backbone)</div></div>
</div>
<div class="card">{svg_layers}</div>
<div class="card">{svg_va}</div>
<div class="card"><h2>Top 6 Routed MoE Valence Neurons (of 5,242,880 · 10/10 sign-locked to Ref-Comp)</h2><table><tr><th>Layer</th><th>Unit</th><th>Valence</th><th>V / A</th><th>Ref-Comp</th><th>Top Cluster</th></tr>{top_v_rows}</table></div>
<div class="card"><h2>Top 6 Routed MoE Arousal Neurons (of 5,242,880)</h2><table><tr><th>Layer</th><th>Unit</th><th>Arousal</th><th>V / A</th><th>Ref-Comp</th><th>Top Cluster</th></tr>{top_a_rows}</table></div>
<div class="card"><h2>Top 6 Emotionally Concentrated MoE Experts (512-Neuron Mean |V|, of 10,240 Experts)</h2><table><tr><th>Layer</th><th>Expert</th><th>Mean |V| (vs Null)</th><th>Signed V</th><th>Mean |A|</th><th>Dominant Cluster</th></tr>{top_e_rows}</table></div>
</div></body></html>"""


def main() -> None:
    in_path = Path("/Volumes/External NVMe/Development/qwen4-mechinterp/results/static_emotion_xray_v2_5m.json")
    out_path = Path("/Volumes/External NVMe/Development/qwen4-mechinterp/results/static_emotion_atlas_5m.html")
    data = json.loads(in_path.read_text(encoding="utf-8"))
    out_path.write_text(build_html(data), encoding="utf-8")
    print(f"Rendered {out_path} ({out_path.stat().st_size:,} bytes)")


if __name__ == "__main__":
    main()
