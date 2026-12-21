#!/usr/bin/env python3
"""Render unified dark-BG SVG/HTML Whole-Brain Verified Baseline Atlas (Weights + 5-Level Dynamic + Global Workspace + Sparse Dopamine RPE + Suppressed Inner Thoughts)."""

from __future__ import annotations

import html
import json
import sys
from pathlib import Path

QSA = {3, 7, 11, 15, 19, 23, 27, 31, 35, 39}


def build_html(w_atlas: dict, dyn_cat: dict, gw_rpe: dict) -> str:
    # Panel 1: 40-Layer Static-vs-Dynamic Correlation + Global Workspace HC Coherence & Turnover
    sd_layers = dyn_cat["layer_local_static_vs_dynamic_summary"]["per_layer"]
    gw_layers = gw_rpe["global_workspace"]["per_layer"]
    rpe_layers = gw_rpe["sparse_reward_dopamine_rpe"]["per_layer"]
    fdr = dyn_cat["fdr_significant_counts"]
    wt_tail = w_atlas["tail_counts_vs_layer_local_null"]
    best_rpe = gw_rpe["sparse_reward_dopamine_rpe"]["best_layer"]
    supp = gw_rpe["suppressed_inner_thoughts"]
    gw_sum = gw_rpe["global_workspace"]["gdn_vs_qsa_summary"]
    sd_sum = dyn_cat["layer_local_static_vs_dynamic_summary"]

    def make_40layer_svg() -> str:
        W, H = 680, 250
        pl, pr, pt, pb = 44, 16, 42, 30
        pw, ph = W - pl - pr, H - pt - pb
        bw = pw / 40.0
        bg = []
        pts_rt, pts_shg, pts_hc, pts_rpe = [], [], [], []
        for i in range(40):
            x = pl + (i + 0.5) * bw
            if i in QSA:
                bg.append(f'<rect x="{pl+i*bw:.1f}" y="{pt}" width="{bw:.1f}" height="{ph}" fill="#f472b6" fill-opacity="0.11"/>')
            elif i == 1:
                bg.append(f'<rect x="{pl+i*bw:.1f}" y="{pt}" width="{bw:.1f}" height="{ph}" fill="#fbbf24" fill-opacity="0.13"/>')

            def sy(v: float) -> float:
                vc = max(-0.2, min(1.0, v))
                return pt + ph - ((vc + 0.2) / 1.2) * ph

            pts_rt.append(f"{x:.1f},{sy(sd_layers[i]['router_v_r_key']):.1f}")
            pts_shg.append(f"{x:.1f},{sy(sd_layers[i]['shexp_v_r_read_gate']):.1f}")
            pts_hc.append(f"{x:.1f},{sy(gw_layers[i]['hc_interstream_coherence']):.1f}")
            pts_rpe.append(f"{x:.1f},{sy(rpe_layers[i]['val_r_sparse']):.1f}")

        grid = []
        for yv in (0.0, 0.25, 0.5, 0.75, 1.0):
            yy = pt + ph - ((yv + 0.2) / 1.2) * ph
            grid.append(f'<line x1="{pl}" y1="{yy:.1f}" x2="{W-pr}" y2="{yy:.1f}" stroke="#1e293b" stroke-width="0.8"/>')
            grid.append(f'<text x="{pl-6}" y="{yy+3:.1f}" fill="#94a3b8" font-size="9" text-anchor="end">{yv:.2f}</text>')
        for i in (0, 3, 7, 10, 15, 20, 21, 27, 30, 35, 39):
            xx = pl + (i + 0.5) * bw
            grid.append(f'<text x="{xx:.1f}" y="{H-10}" fill="#94a3b8" font-size="8.5" text-anchor="middle">{i}</text>')

        return f"""<svg viewBox="0 0 {W} {H}" width="100%" height="{H}" style="display:block;background:#05070b;border-radius:8px;border:1px solid #1e293b">
          {''.join(bg)}{''.join(grid)}
          <polyline fill="none" stroke="#38bdf8" stroke-width="2.0" points="{' '.join(pts_rt)}"/>
          <polyline fill="none" stroke="#34d399" stroke-width="1.8" points="{' '.join(pts_shg)}"/>
          <polyline fill="none" stroke="#a78bfa" stroke-width="1.8" stroke-dasharray="4 3" points="{' '.join(pts_hc)}"/>
          <polyline fill="none" stroke="#fbbf24" stroke-width="2.0" points="{' '.join(pts_rpe)}"/>
          <text x="12" y="18" fill="#f8fafc" font-size="11.5" font-weight="700">40-Layer Weight-to-Activation Grounding, Global Workspace &amp; Sparse Dopamine Value (QSA shaded pink)</text>
          <text x="12" y="32" fill="#94a3b8" font-size="9">
            <tspan fill="#38bdf8">— Router Static↔Dyn r</tspan>  <tspan fill="#34d399">— Shared Read-Gate↔Dyn r</tspan>  <tspan fill="#fbbf24">— Sparse Value/RPE val r</tspan>  <tspan fill="#a78bfa">-- HC C0..C3 Coherence</tspan>
          </text>
        </svg>"""

    # Panel 2: Global Workspace PR (2048-d) & Cross-Layer Turnover (GDN vs QSA)
    def make_gw_svg() -> str:
        W, H = 680, 195
        pl, pr, pt, pb = 44, 44, 38, 28
        pw, ph = W - pl - pr, H - pt - pb
        bw = pw / 40.0
        max_pr = max(r["pr_2048"] for r in gw_layers) * 1.12
        max_to = max(max(r["workspace_turnover"] for r in gw_layers), 0.1) * 1.15
        bg, pts_pr, pts_to = [], [], []
        for i in range(40):
            x = pl + (i + 0.5) * bw
            if i in QSA:
                bg.append(f'<rect x="{pl+i*bw:.1f}" y="{pt}" width="{bw:.1f}" height="{ph}" fill="#f472b6" fill-opacity="0.11"/>')
            y_pr = pt + ph - (gw_layers[i]["pr_2048"] / max(max_pr, 1e-6)) * ph
            y_to = pt + ph - (gw_layers[i]["workspace_turnover"] / max(max_to, 1e-6)) * ph
            pts_pr.append(f"{x:.1f},{y_pr:.1f}")
            pts_to.append(f"{x:.1f},{y_to:.1f}")
        grid = []
        for k in range(4):
            yv = k * max_pr / 3.0
            yy = pt + ph - (k / 3.0) * ph
            grid.append(f'<line x1="{pl}" y1="{yy:.1f}" x2="{W-pr}" y2="{yy:.1f}" stroke="#1e293b" stroke-width="0.8"/>')
            grid.append(f'<text x="{pl-6}" y="{yy+3:.1f}" fill="#38bdf8" font-size="8.5" text-anchor="end">{yv:.0f}</text>')
            tv = k * max_to / 3.0
            grid.append(f'<text x="{W-pr+5}" y="{yy+3:.1f}" fill="#fb923c" font-size="8.5" text-anchor="start">{tv:.2f}</text>')
        for i in (0, 3, 7, 10, 15, 20, 27, 30, 35, 39):
            xx = pl + (i + 0.5) * bw
            grid.append(f'<text x="{xx:.1f}" y="{H-8}" fill="#94a3b8" font-size="8.5" text-anchor="middle">{i}</text>')
        return f"""<svg viewBox="0 0 {W} {H}" width="100%" height="{H}" style="display:block;background:#05070b;border-radius:8px;border:1px solid #1e293b">
          {''.join(bg)}{''.join(grid)}
          <polyline fill="none" stroke="#38bdf8" stroke-width="2.0" points="{' '.join(pts_pr)}"/>
          <polyline fill="none" stroke="#fb923c" stroke-width="1.8" points="{' '.join(pts_to)}"/>
          <text x="12" y="17" fill="#f8fafc" font-size="11.5" font-weight="700">Global Workspace Effective Dimensionality (PR) &amp; Broadcast Turnover Across Depth</text>
          <text x="12" y="30" fill="#94a3b8" font-size="9">
            <tspan fill="#38bdf8">— Participation Ratio PR (left: GDN {gw_sum['mean_pr_2048_gdn']} vs QSA {gw_sum['mean_pr_2048_qsa']})</tspan>  <tspan fill="#fb923c">— Turnover 1−cos (right: GDN {gw_sum['mean_turnover_gdn']} vs QSA {gw_sum['mean_turnover_qsa']})</tspan>
          </text>
        </svg>"""

    # Top-10 cluster signature router + shared table
    cl_rows = ""
    sh_cl = dyn_cat["level2_shared_expert"]["top_by_cluster"]
    rt_cl = dyn_cat["level3_moe_routers"]["top_active_by_cluster"]
    ro_cl = dyn_cat["level4_routed_moe_neurons"]["top_by_cluster"]
    for cname in sh_cl:
        sh0 = sh_cl[cname][0] if sh_cl[cname] else None
        rt0 = rt_cl[cname][0] if rt_cl[cname] else None
        ro0 = ro_cl[cname][0] if ro_cl[cname] else None
        s_sh = f"L{sh0['layer']:02d} N{sh0['neuron']:03d} ({sh0['selectivity']:+.2f})" if sh0 else "—"
        s_rt = f"L{rt0['layer']:02d} E{rt0['expert']:03d} ({rt0['selectivity']:+.2f}, {rt0['enrichment_ratio']:.1f}x)" if rt0 else "—"
        s_ro = f"L{ro0['layer']:02d} E{ro0['expert']:03d} N{ro0['neuron']:03d} ({ro0['selectivity']:+.2f})" if ro0 else "—"
        cl_rows += f"<tr><td>{html.escape(cname)}</td><td>{s_sh}</td><td>{s_rt}</td><td>{s_ro}</td></tr>"

    # Suppressed emotions & homeostatic dampeners
    sup_rows = "".join(
        f"<tr><td>{html.escape(r['emotion'])}</td><td>{r['internal_mag_L10_L20']:.2f}</td><td>{r['surface_mag_L39']:.2f}</td><td><b>{r['internal_minus_surface']:+.2f}</b></td><td>{r['suppression_ratio']:.1f}x</td></tr>"
        for r in supp["most_suppressed_emotions_L10_L20_to_L39"][:7]
    )
    dmp_rows = "".join(
        f"<tr><td>L{r['layer']:02d} {r['kind']} N{r['neuron']:03d}</td><td>{r['dynamic_sel_v']:+.2f}</td><td>{r['static_read_up_v']:+.3f}</td><td><b>{r['static_write_v']:+.3f}</b></td></tr>"
        for r in supp["top_homeostatic_dampener_neurons"][:7]
    )

    rw_t = wt_tail["routed_moe_write"]
    sh_t = wt_tail["shared_expert"]

    return f"""<!DOCTYPE html>
<html lang="en"><head><meta charset="utf-8"><title>Qwen4-35B-A3B-Cyber — Exhaustive Whole-Brain Verified Baseline Atlas</title>
<style>
  * {{ box-sizing:border-box; }}
  body {{ margin:0; padding:0; font-family:var(--font-sans, ui-sans-serif, system-ui, sans-serif); color:var(--foreground, #e2e8f0); }}
  .wrap {{ display:flex; flex-direction:column; gap:10px; width:100%; }}
  .sub {{ color:var(--muted-foreground, #94a3b8); font-size:11.5px; }}
  .kpis {{ display:grid; grid-template-columns:repeat(2,1fr); gap:8px; }}
  .kpi {{ background:var(--card, #0a0f18); border:1px solid var(--border, #1e293b); border-radius:var(--radius, 8px); padding:10px 12px; }}
  .kpi .lbl {{ color:var(--muted-foreground, #94a3b8); font-size:10px; text-transform:uppercase; letter-spacing:0.04em; }}
  .kpi .val {{ font-size:17px; font-weight:700; color:#38bdf8; margin-top:2px; }}
  .kpi .note {{ color:var(--muted-foreground, #cbd5e1); font-size:10.3px; margin-top:2px; }}
  .grid2 {{ display:grid; grid-template-columns:1fr 1fr; gap:8px; }}
  .card {{ background:var(--card, #0a0f18); border:1px solid var(--border, #1e293b); border-radius:var(--radius, 8px); padding:11px 12px; }}
  .card h2 {{ margin:0 0 6px; font-size:12px; color:var(--foreground, #f8fafc); }}
  table {{ width:100%; border-collapse:collapse; font-size:9.8px; font-family:var(--font-mono, ui-monospace, Menlo, monospace); }}
  th, td {{ padding:3px 4px; border-bottom:1px solid var(--border, #1e293b); text-align:left; }}
  th {{ color:var(--muted-foreground, #94a3b8); font-weight:600; }}
</style></head><body>
<div class="wrap">
<div class="sub"><b>Qwen4-35B-A3B-Cyber — Verified Whole-Brain Weight, 5-Level Dynamic, Global Workspace &amp; Sparse Dopamine Baseline</b> (0 GPU · FDR q&lt;0.01 · Layer-Local Native Frames)</div>
<div class="kpis">
  <div class="kpi"><div class="lbl">Native Layer-Local 5.27M Weight Atlas (vs. 0-Null)</div><div class="val" style="color:#38bdf8">{rw_t['val_gt_015']:,} V · {rw_t['aro_gt_015']:,} A Routed (&gt;0.15)</div><div class="note">Layer-local null &gt;0.15: <b>{rw_t['null_v_gt_015']} V / {rw_t['null_a_gt_015']} A</b> · Shared write/gate/up &gt;0.15: <b>{sh_t['write_val_gt_015']}/{sh_t['read_gate_val_gt_015']}/{sh_t['read_up_val_gt_015']}</b></div></div>
  <div class="kpi"><div class="lbl">5-Level Dynamic FDR q&lt;0.01 Catalog (1,074 Lexicon)</div><div class="val" style="color:#34d399">{fdr['level2_shexp_fdr_v']:,} Sh · {fdr['level3_router_fdr_v']:,} Rt · {fdr['level4_routed_fdr_v']:,} MoE</div><div class="note">HC Coords: <b>{fdr['level1_hc_fdr_v']:,} V / {fdr['level1_hc_fdr_a']:,} A</b> · GDN Gates: <b>{fdr['level5_gdn_beta_fdr_v']} βV / {fdr['level5_gdn_alpha_fdr_a']} αA</b></div></div>
  <div class="kpi"><div class="lbl">Sparse Reward / Dopamine Value Subsystem (2602.00986)</div><div class="val" style="color:#fbbf24">L{best_rpe['layer']:02d} ({best_rpe['kind']}): {best_rpe['n_sparse_neurons']}/2048 ({best_rpe['sparsity_pct']}%)</div><div class="note">Held-out val r=<b>{best_rpe['val_r_sparse']}</b> (dense {best_rpe['val_r_dense']}) · Zero-shot c216 r=<b>{best_rpe['c216_zs_r_sparse']}</b></div></div>
  <div class="kpi"><div class="lbl">Static Weight ↔ Dynamic Firing Grounding (40L Mean r)</div><div class="val" style="color:#f472b6">Router r={sd_sum['mean_r_router_key_v']:+.3f} · Gate r={sd_sum['mean_r_shexp_read_gate_v']:+.3f}</div><div class="note">Suppressed Inner-Thought Dampeners: <b>{supp['summary']['n_active_dampener_neurons']}</b> · Amplifiers: <b>{supp['summary']['n_active_amplifier_neurons']}</b> · Silent: <b>{supp['summary']['n_silent_internal_neurons']}</b></div></div>
</div>
<div class="card">{make_40layer_svg()}</div>
<div class="card">{make_gw_svg()}</div>
<div class="card">
  <h2>All 10 Anthropic Emotion Clusters — Top FDR-Verified Dynamic Champions Across Shared FFN, Active MoE Routers &amp; Routed MoE Neurons</h2>
  <table><tr><th>Emotion Cluster</th><th>Top Shared FFN</th><th>Top Active MoE Router</th><th>Top Routed MoE Neuron</th></tr>{cl_rows}</table>
</div>
<div class="grid2">
  <div class="card"><h2>Most Suppressed Inner Emotions (L10/L20 → L39)</h2><table><tr><th>Emotion</th><th>Int</th><th>Surf</th><th>Gap</th><th>Ratio</th></tr>{sup_rows}</table></div>
  <div class="card"><h2>Top Homeostatic Dampeners (Read ↔ −Write)</h2><table><tr><th>Unit</th><th>Dyn V</th><th>Read Up</th><th>Write</th></tr>{dmp_rows}</table></div>
</div>
</div></body></html>"""


def main() -> None:
    base = Path("/Volumes/External NVMe/Development/qwen4-mechinterp/results/phase1_v1_m3pro")
    w = json.loads((base / "layer_local_weight_atlas_5m.json").read_text(encoding="utf-8"))
    d = json.loads((base / "exhaustive_whole_brain_catalog.json").read_text(encoding="utf-8"))
    g = json.loads((base / "global_workspace_and_rpe_atlas.json").read_text(encoding="utf-8"))
    out_p = base / "exhaustive_whole_brain_atlas.html"
    out_p.write_text(build_html(w, d, g), encoding="utf-8")
    print(f"Rendered {out_p} ({out_p.stat().st_size:,} bytes)")


if __name__ == "__main__":
    main()
