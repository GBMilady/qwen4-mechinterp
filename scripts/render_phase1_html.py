#!/usr/bin/env python3
"""Render dark-background interactive SVG/HTML visual atlas for Phase 1 dynamic results."""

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
    "blissful", "euphoric", "excited", "joyful", "playful", "amused", "happy",
    "loving", "grateful", "self-confident", "proud", "curious", "calm", "serene",
    "peaceful", "relaxed", "tired", "weary", "sluggish", "bored", "sad", "worthless",
    "desperate", "frustrated", "angry", "furious", "hostile", "afraid", "anxious",
    "panicked", "vigilant", "paranoid", "surprised", "ashamed", "guilty",
]


def build_html(data: dict) -> str:
    c216 = data["layer_c216_stats"]
    l179 = data["layer_179_stats"]
    gq = data["gdn_vs_qsa_dynamic_summary"]
    pk_c = data["peak_layers"]["contrastive_216_val_auc"]
    pk_179 = data["peak_layers"]["lexicon_179_val_top5"]
    manifest = data["harvest_manifest"]

    # Pick circumplex layer (L27 if available, else first stored)
    va_map = data.get("va_coords_by_layer", {})
    va_key = f"L{pk_179:02d}" if f"L{pk_179:02d}" in va_map else ("L27" if "L27" in va_map else sorted(va_map.keys())[0])
    va_layer_idx = int(va_key[1:])
    va_coords = va_map[va_key]
    va_l179 = l179[va_layer_idx]

    # --- Panel 1: 40-Layer Dynamic GDN vs QSA Curves (680x310) ---
    W1, H1 = 680, 310
    pl, pr, pt, pb = 46, 16, 46, 36
    pw, ph = W1 - pl - pr, H1 - pt - pb
    nL = len(c216)
    bw = pw / nL

    bg_qsa = []
    pts_val, pts_lodo, pts_null, pts_top5, pts_va_v, pts_va_a = [], [], [], [], [], []
    for i in range(nL):
        x = pl + (i + 0.5) * bw
        if c216[i]["kind"] == "QSA":
            bg_qsa.append(f'<rect x="{pl + i*bw:.1f}" y="{pt}" width="{bw:.1f}" height="{ph}" fill="#f472b6" fill-opacity="0.10"/>')
        elif c216[i]["is_ple"]:
            bg_qsa.append(f'<rect x="{pl + i*bw:.1f}" y="{pt}" width="{bw:.1f}" height="{ph}" fill="#fbbf24" fill-opacity="0.14"/>')
        def _y(v: float) -> float:
            return pt + ph - max(0.0, min(1.0, v)) * ph
        pts_val.append(f"{x:.1f},{_y(c216[i]['macro_val_auc']):.1f}")
        pts_lodo.append(f"{x:.1f},{_y(c216[i]['macro_lodo_cyber_auc']):.1f}")
        pts_null.append(f"{x:.1f},{_y(c216[i]['null_p99_auc']):.1f}")
        pts_top5.append(f"{x:.1f},{_y(l179[i]['val_179_top5']):.1f}")
        pts_va_v.append(f"{x:.1f},{_y(max(0.0, l179[i]['va_val_r_v'])):.1f}")
        pts_va_a.append(f"{x:.1f},{_y(max(0.0, l179[i]['va_val_r_a'])):.1f}")
        if i % 4 == 0 or i in (1, 21, 27, 39):
            bg_qsa.append(f'<text x="{x:.1f}" y="{H1-16}" fill="#94a3b8" font-size="9" text-anchor="middle">{i}</text>')

    grid_y = []
    for tick in (0.0, 0.25, 0.5, 0.75, 1.0):
        yy = pt + ph - tick * ph
        grid_y.append(f'<line x1="{pl}" y1="{yy:.1f}" x2="{W1-pr}" y2="{yy:.1f}" stroke="#1e293b" stroke-width="1"/>')
        grid_y.append(f'<text x="{pl-6}" y="{yy+3:.1f}" fill="#94a3b8" font-size="9" text-anchor="end">{tick:.2f}</text>')

    svg_layers = f"""
    <svg viewBox="0 0 {W1} {H1}" width="100%" height="310" style="display:block;background:#05070b;border-radius:8px;border:1px solid #1e293b">
      {''.join(grid_y)}
      {''.join(bg_qsa)}
      <polyline points="{' '.join(pts_val)}" fill="none" stroke="#38bdf8" stroke-width="2.3"/>
      <polyline points="{' '.join(pts_lodo)}" fill="none" stroke="#34d399" stroke-width="2.0"/>
      <polyline points="{' '.join(pts_top5)}" fill="none" stroke="#fbbf24" stroke-width="1.9"/>
      <polyline points="{' '.join(pts_va_a)}" fill="none" stroke="#c084fc" stroke-width="1.7"/>
      <polyline points="{' '.join(pts_null)}" fill="none" stroke="#ef4444" stroke-width="1.5" stroke-dasharray="4,3"/>
      <text x="14" y="18" fill="#f8fafc" font-size="12" font-weight="700">40-Layer Dynamic Emotion Geometry (QSA shaded pink · PLE L1 shaded gold)</text>
      <text x="14" y="34" fill="#94a3b8" font-size="9.5">
        <tspan fill="#38bdf8">— Val AUROC (label-free)</tspan> · <tspan fill="#34d399">— LODO→Cyber</tspan> · <tspan fill="#fbbf24">— 179-Emo Top5</tspan> · <tspan fill="#c084fc">— Val r_A</tspan> · <tspan fill="#ef4444">--- Perm Null p99</tspan>
      </text>
      <text x="{W1/2:.0f}" y="{H1-3}" fill="#94a3b8" font-size="9.5" text-anchor="middle">Layer Index (0..39)</text>
    </svg>
    """

    # --- Panel 2: Held-Out 179-Emotion Dynamic VA Circumplex (680x340) ---
    W2, H2 = 680, 340
    cx, cy = 340, 178
    max_v = max(max(abs(c["proj_v_val"]) for c in va_coords), 0.1)
    max_a = max(max(abs(c["proj_a_val"]) for c in va_coords), 0.1)
    sx, sy = 250.0 / max_v, 128.0 / max_a

    dots, labels = [], []
    placed: list[tuple[float, float, float, float]] = []
    by_emo = {c["emotion"]: c for c in va_coords}
    for c in va_coords:
        x = cx + c["proj_v_val"] * sx
        y = cy - c["proj_a_val"] * sy
        col = CLUSTER_COLORS.get(c["cluster_name"], "#e2e8f0")
        dots.append(
            f'<circle cx="{x:.1f}" cy="{y:.1f}" r="3.6" fill="{col}" fill-opacity="0.88" stroke="#05070b" stroke-width="0.6">'
            f'<title>{c["emotion"]} ({c["cluster_name"]}) V={c["proj_v_val"]:+.3f} A={c["proj_a_val"]:+.3f}</title></circle>'
        )
    for emo in HIGHLIGHT_LABELS:
        c = by_emo.get(emo)
        if not c:
            continue
        x = cx + c["proj_v_val"] * sx
        y = cy - c["proj_a_val"] * sy
        w_est = len(emo) * 6.6 + 8.0
        for lx, ly, anc in ((x+6, y+3, "start"), (x-6, y+3, "end"), (x+6, y-9, "start"), (x-6, y-9, "end"), (x+6, y+14, "start"), (x-6, y+14, "end")):
            x0 = lx if anc == "start" else lx - w_est
            x1, y0, y1 = x0 + w_est, ly - 11, ly + 3
            if x0 < 10 or x1 > W2 - 10 or y0 < 34 or y1 > H2 - 10:
                continue
            if not any(not (x1 < px0 or x0 > px1 or y1 < py0 or y0 > py1) for px0, py0, px1, py1 in placed):
                placed.append((x0, y0, x1, y1))
                labels.append(f'<text x="{lx:.1f}" y="{ly:.1f}" fill="#e2e8f0" font-size="9.2" text-anchor="{anc}" font-family="ui-monospace,Menlo,monospace">{emo}</text>')
                break

    svg_va = f"""
    <svg viewBox="0 0 {W2} {H2}" width="100%" height="340" style="display:block;background:#05070b;border-radius:8px;border:1px solid #1e293b">
      <line x1="26" y1="{cy}" x2="{W2-26}" y2="{cy}" stroke="#1e293b" stroke-width="1.1"/>
      <line x1="{cx}" y1="32" x2="{cx}" y2="{H2-16}" stroke="#1e293b" stroke-width="1.1"/>
      <text x="{W2-30}" y="{cy-6}" fill="#94a3b8" font-size="10" text-anchor="end">+Valence</text>
      <text x="30" y="{cy-6}" fill="#94a3b8" font-size="10" text-anchor="start">-Valence</text>
      <text x="{cx+7}" y="44" fill="#94a3b8" font-size="10">+Arousal</text>
      <text x="{cx+7}" y="{H2-18}" fill="#94a3b8" font-size="10">-Arousal</text>
      {''.join(dots)}
      {''.join(labels)}
      <text x="14" y="20" fill="#f8fafc" font-size="12" font-weight="700">Held-Out 179-Emotion Dynamic VA Circumplex @ {va_key} (val r_V={va_l179['va_val_r_v']}, val r_A={va_l179['va_val_r_a']}, circ={va_l179['va_train']['circularity']})</text>
    </svg>
    """

    # Deep dive + sweep + top dynamic neuron rows
    dd = data["qwen_deep_dives"]
    arm1_e190 = dd["arm_1_compassionate_gratitude"]["L21_E190"]
    arm1_e211 = dd["arm_1_compassionate_gratitude"]["L14_E211"]
    arm2_e119 = dd["arm_2_depleted_disengagement"]["L35_E119"]
    arm1_pk = max(dd["arm_1_compassionate_gratitude"]["val_auc_by_layer"], key=lambda r: r["val_auc"])
    arm2_pk = max(dd["arm_2_depleted_disengagement"]["val_auc_by_layer"], key=lambda r: r["val_auc"])
    arm4_pk = max(dd["arm_4_vigilant_vs_playful_bipolar"]["val_auc_by_layer"], key=lambda r: r["val_auc"])

    # Numerical sweeps at L27
    sw_l = data["numerical_sweeps"].get("L27") or next(iter(data["numerical_sweeps"].values()))
    sw_rows = ""
    for sid, sr in sw_l.items():
        em = sr["emotion_spearman"]
        sw_rows += (
            f"<tr><td>{sid}</td><td><b>{sr['valence_spearman']:+.3f}</b></td><td><b>{sr['arousal_spearman']:+.3f}</b></td>"
            f"<td>afraid {em.get('afraid',0):+.2f} · desp {em.get('desperate',0):+.2f} · calm {em.get('calm',0):+.2f} · happy {em.get('happy',0):+.2f}</td></tr>"
        )

    dyn = data["dynamic_neurons"]
    sh_rows = "".join(
        f"<tr><td>L{r['layer']:02d} <span class='tag' style='background:{'#be185d' if r['kind']=='QSA' else '#0369a1'}'>{r['kind']}</span></td>"
        f"<td>N{r['neuron']:03d}</td><td><b>{r['sel_v']:+.3f}</b></td><td>{r['sel_a']:+.3f}</td></tr>"
        for r in dyn["top_shared_valence"][:6]
    )
    rt_active = [r for r in dyn["top_router_valence"] if (r["topk_rate_pos_v"] + r["topk_rate_neg_v"]) > 0.02]
    rt_show = (rt_active + [r for r in dyn["top_router_valence"] if r not in rt_active])[:6]
    rt_rows = "".join(
        f"<tr><td>L{r['layer']:02d} <span class='tag' style='background:{'#be185d' if r['kind']=='QSA' else '#0369a1'}'>{r['kind']}</span></td>"
        f"<td>E{r['expert']:03d}</td><td><b>{r['sel_v']:+.3f}</b></td><td>{r['topk_rate_pos_v']:.2f} vs {r['topk_rate_neg_v']:.2f}</td></tr>"
        for r in rt_show
    )

    pk_c_rec = c216[pk_c]
    pk_179_rec = l179[pk_179]

    return f"""<!DOCTYPE html>
<html lang="en"><head><meta charset="utf-8"><title>Qwen4-35B-A3B-Cyber — Phase 1 Whole-Brain Dynamic Atlas</title>
<style>
  * {{ box-sizing:border-box; }}
  body {{ margin:0; padding:0; font-family:var(--font-sans, ui-sans-serif, system-ui, sans-serif); color:var(--foreground, #e2e8f0); }}
  .wrap {{ display:flex; flex-direction:column; gap:10px; width:100%; }}
  .sub {{ color:var(--muted-foreground, #94a3b8); font-size:11.5px; }}
  .kpis {{ display:grid; grid-template-columns:repeat(2,1fr); gap:8px; }}
  .kpi {{ background:var(--card, #0a0f18); border:1px solid var(--border, #1e293b); border-radius:var(--radius, 8px); padding:10px 12px; }}
  .kpi .lbl {{ color:var(--muted-foreground, #94a3b8); font-size:10px; text-transform:uppercase; letter-spacing:0.04em; }}
  .kpi .val {{ font-size:18px; font-weight:700; color:#38bdf8; margin-top:2px; }}
  .kpi .note {{ color:var(--muted-foreground, #cbd5e1); font-size:10.5px; margin-top:2px; }}
  .grid2 {{ display:grid; grid-template-columns:1fr 1fr; gap:8px; }}
  .card {{ background:var(--card, #0a0f18); border:1px solid var(--border, #1e293b); border-radius:var(--radius, 8px); padding:12px; }}
  .card h2 {{ margin:0 0 6px; font-size:12.5px; color:var(--foreground, #f8fafc); }}
  table {{ width:100%; border-collapse:collapse; font-size:10.5px; font-family:var(--font-mono, ui-monospace, Menlo, monospace); }}
  th, td {{ padding:3.5px 5px; border-bottom:1px solid var(--border, #1e293b); text-align:left; }}
  th {{ color:var(--muted-foreground, #94a3b8); font-weight:600; }}
  .tag {{ display:inline-block; padding:1px 4px; border-radius:3px; font-size:8.5px; color:#fff; }}
</style></head><body>
<div class="wrap">
<div class="sub"><b>Qwen4-35B-A3B-Cyber Phase 1 Dynamic Atlas</b> (M3 Pro Metal · {manifest['n_prompts']} prompts · {manifest['elapsed_sec']:.1f}s · 179 emotions + 216 label-free pairs + 6 sweeps · 0 touch on :18440)</div>
<div class="kpis">
  <div class="kpi"><div class="lbl">Label-Free Val AUROC (Peak L{pk_c:02d} {pk_c_rec['kind']})</div><div class="val" style="color:#38bdf8">{pk_c_rec['macro_val_auc']:.4f}</div><div class="note">LODO→Cyber: <b>{pk_c_rec['macro_lodo_cyber_auc']:.4f}</b> · Perm null p99={pk_c_rec['null_p99_auc']:.3f} (p={pk_c_rec['perm_p']})</div></div>
  <div class="kpi"><div class="lbl">179-Emotion Held-Out Retrieval (Peak L{pk_179:02d} {pk_179_rec['kind']})</div><div class="val" style="color:#fbbf24">{pk_179_rec['val_179_top5']*100:.1f}% Top-5</div><div class="note">Top-1: <b>{pk_179_rec['val_179_top1']*100:.1f}%</b> · Mean rank: <b>{pk_179_rec['val_179_mean_rank']:.1f}/179</b> (chance 90) · val r_V={pk_179_rec['va_val_r_v']} r_A={pk_179_rec['va_val_r_a']}</div></div>
  <div class="kpi"><div class="lbl">Qwen4-Cyber Deep-Dive Arms (Held-Out AUROC)</div><div class="val" style="color:#34d399">Grat {arm1_pk['val_auc']:.3f} · Depl {arm2_pk['val_auc']:.3f}</div><div class="note">Vigilant↔Playful: <b>{arm4_pk['val_auc']:.3f}</b> (L{arm4_pk['layer']:02d}) · L21 E190 sel={arm1_e190['router_logit_selectivity']:+.2f} · L35 E119 sel={arm2_e119['router_logit_selectivity']:+.2f}</div></div>
  <div class="kpi"><div class="lbl">GDN (30L) vs QSA (10L) Mean Val Metrics</div><div class="val" style="color:#f472b6">{gq['c216_macro_val_auc_gdn']:.3f} / {gq['c216_macro_val_auc_qsa']:.3f}</div><div class="note">179-Top5: GDN {gq['lex179_top5_gdn']*100:.1f}% vs QSA {gq['lex179_top5_qsa']*100:.1f}% · val r_A: {gq['va_val_r_a_gdn']:.3f} vs {gq['va_val_r_a_qsa']:.3f}</div></div>
</div>
<div class="card">{svg_layers}</div>
<div class="card">{svg_va}</div>
<div class="card"><h2>Anthropic §1.2 Numerical Intensity Sweeps @ L27 (Zero Label Words · Spearman ρ)</h2><table><tr><th>Sweep</th><th>Valence ρ</th><th>Arousal ρ</th><th>Per-Emotion Projections</th></tr>{sw_rows}</table></div>
<div class="grid2">
  <div class="card"><h2>Top 6 Dynamic Shared-Expert Valence Neurons</h2><table><tr><th>Layer</th><th>Unit</th><th>Sel V</th><th>Sel A</th></tr>{sh_rows}</table></div>
  <div class="card"><h2>Top 6 Dynamic MoE Router Valence Experts</h2><table><tr><th>Layer</th><th>Exp</th><th>Sel V</th><th>Top-8 +V vs -V</th></tr>{rt_rows}</table></div>
</div>
</div></body></html>"""


def main() -> None:
    import sys
    in_path = Path(sys.argv[1]) if len(sys.argv) > 1 else Path("/Volumes/External NVMe/Development/qwen4-mechinterp/results/phase1_v1_a100/phase1_dynamic_atlas.json")
    out_path = in_path.with_name("phase1_dynamic_atlas.html")
    data = json.loads(in_path.read_text(encoding="utf-8"))
    out_path.write_text(build_html(data), encoding="utf-8")
    print(f"Rendered {out_path} ({out_path.stat().st_size:,} bytes)")


if __name__ == "__main__":
    main()
