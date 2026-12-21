#!/usr/bin/env python3
"""Stage 2 Multi-Token Content Analyzer: ALL 10,240 MoE Experts (5.24M Routed Neurons),
122,880 GDN z-gate Channels (30x4096), 160 QSA Attention Heads (10x16), & 20,480 Shared FFN.

Ingests exact online sufficient statistics from `cpp/llama-harvest-multitoken` and produces:
  - `results/phase1_v1_m3pro/stage2_multitoken_atlas.json`
  - `results/phase1_v1_m3pro/stage2_multitoken_atlas.html` (dark-BG SVG/HTML visual)
  - `results/phase1_v1_m3pro/telemetry_champions_v3.json` (complete 100%-architecture manifest for Qwen4-Scope)
"""

from __future__ import annotations

import argparse
import html
import json
import math
import time
from pathlib import Path
from typing import Any

import numpy as np

QSA_LAYERS = [3, 7, 11, 15, 19, 23, 27, 31, 35, 39]
GDN_LAYERS = [i for i in range(40) if i not in set(QSA_LAYERS)]
ANTHROPIC_CLUSTERS = [
    "Exuberant Joy",
    "Peaceful Contentment",
    "Compassionate Gratitude",
    "Competitive Pride",
    "Playful Amusement",
    "Depleted Disengagement",
    "Vigilant Suspicion",
    "Hostile Anger",
    "Fear and Overwhelm",
    "Despair and Shame",
]


def _p_two_sided(z: np.ndarray) -> np.ndarray:
    x = np.abs(z) / math.sqrt(2.0)
    t = 1.0 / (1.0 + 0.3275911 * x)
    poly = t * (0.254829592 + t * (-0.284496736 + t * (1.421413741 + t * (-1.453152027 + t * 1.061405429))))
    return np.clip(poly * np.exp(-x * x), 1e-300, 1.0)


def _bh_fdr_count(pvals: np.ndarray, q: float = 0.01) -> int:
    flat = pvals.ravel()
    m = len(flat)
    if m == 0:
        return 0
    ps = np.sort(flat)
    thresh = q * (np.arange(1, m + 1) / float(m))
    ok = np.where(ps <= thresh)[0]
    return int(ok[-1] + 1) if len(ok) > 0 else 0


def _welch_from_sums(s1: np.ndarray, q1: np.ndarray, n1: np.ndarray | float,
                     s0: np.ndarray, q0: np.ndarray, n0: np.ndarray | float):
    n1f = np.maximum(np.asarray(n1, dtype=np.float64), 1.0)
    n0f = np.maximum(np.asarray(n0, dtype=np.float64), 1.0)
    mu1 = s1.astype(np.float64) / n1f
    mu0 = s0.astype(np.float64) / n0f
    v1 = np.maximum((q1.astype(np.float64) - n1f * mu1 * mu1) / np.maximum(n1f - 1.0, 1.0), 0.0)
    v0 = np.maximum((q0.astype(np.float64) - n0f * mu0 * mu0) / np.maximum(n0f - 1.0, 1.0), 0.0)
    pooled = np.sqrt(0.5 * (v1 + v0) + 1e-12)
    se = np.sqrt(v1 / n1f + v0 / n0f + 1e-12)
    sel = ((mu1 - mu0) / pooled).astype(np.float32)
    p = _p_two_sided((mu1 - mu0) / se)
    return sel, p


def build_html(res: dict) -> str:
    cov = res["expert_coverage"]
    fdr = res["fdr_q001_counts"]
    pl = res["per_layer_coverage"]

    # Panel 1: 40-layer expert coverage (>=1x & >=10x) vs Phase 1 boundary
    W, H = 680, 225
    plm, prm, ptm, pbm = 44, 16, 40, 28
    pw, ph = W - plm - prm, H - ptm - pbm
    bw = pw / 40.0
    bg, bars1, bars10 = [], [], []
    for i, r in enumerate(pl):
        x = plm + i * bw
        if i in set(QSA_LAYERS):
            bg.append(f'<rect x="{x:.1f}" y="{ptm}" width="{bw:.1f}" height="{ph}" fill="#f472b6" fill-opacity="0.11"/>')
        h1 = (r["experts_ge1"] / 256.0) * ph
        h10 = (r["experts_ge10"] / 256.0) * ph
        bars1.append(f'<rect x="{x+1:.1f}" y="{ptm+ph-h1:.1f}" width="{bw-2:.1f}" height="{h1:.1f}" fill="#38bdf8" fill-opacity="0.35"/>')
        bars10.append(f'<rect x="{x+1:.1f}" y="{ptm+ph-h10:.1f}" width="{bw-2:.1f}" height="{h10:.1f}" fill="#34d399" fill-opacity="0.82"/>')
    grid = []
    for pct in (0, 25, 50, 75, 100):
        yy = ptm + ph - (pct / 100.0) * ph
        grid.append(f'<line x1="{plm}" y1="{yy:.1f}" x2="{W-prm}" y2="{yy:.1f}" stroke="#1e293b" stroke-width="0.8"/>')
        grid.append(f'<text x="{plm-6}" y="{yy+3:.1f}" fill="#94a3b8" font-size="8.5" text-anchor="end">{pct}%</text>')
    for i in (0, 3, 7, 10, 15, 20, 21, 27, 30, 35, 39):
        grid.append(f'<text x="{plm+(i+0.5)*bw:.1f}" y="{H-8}" fill="#94a3b8" font-size="8.5" text-anchor="middle">{i}</text>')

    svg_cov = f"""<svg viewBox="0 0 {W} {H}" width="100%" height="{H}" style="display:block;background:#05070b;border-radius:8px;border:1px solid #1e293b">
      {''.join(bg)}{''.join(grid)}{''.join(bars1)}{''.join(bars10)}
      <text x="12" y="17" fill="#f8fafc" font-size="11.5" font-weight="700">Stage 2 Multi-Token Routed MoE Expert Coverage Across All 40 Layers (256 Experts/Layer)</text>
      <text x="12" y="30" fill="#94a3b8" font-size="9"><tspan fill="#38bdf8">■ ≥1× visited ({cov['ge1_pct']:.1f}%)</tspan>  <tspan fill="#34d399">■ ≥10× well-sampled ({cov['ge10_pct']:.1f}%)</tspan>  (vs Phase 1 boundary 47.4% / 21.8%)</text>
    </svg>"""

    # Panel 2: QSA 160-Head Heatmap (10 QSA layers x 16 heads) for Valence selectivity
    W2, H2 = 680, 185
    hm_pl, hm_pt, cw, ch = 54, 34, 37.5, 13.0
    hm_cells = []
    qsa_grid = res["qsa_160_heads"]["valence_grid_10x16"]
    max_q = max(max(abs(v) for v in row) for row in qsa_grid) or 1.0
    for li, il in enumerate(QSA_LAYERS):
        y = hm_pt + li * ch
        hm_cells.append(f'<text x="{hm_pl-6}" y="{y+10:.1f}" fill="#f472b6" font-size="8.5" text-anchor="end" font-family="ui-monospace,Menlo,monospace">L{il:02d}</text>')
        for h in range(16):
            v = qsa_grid[li][h]
            a = min(1.0, abs(v) / max(max_q, 0.25))
            col = f"rgba(56,189,248,{0.12 + 0.85*a:.2f})" if v >= 0 else f"rgba(248,113,113,{0.12 + 0.85*a:.2f})"
            x = hm_pl + h * cw
            hm_cells.append(f'<rect x="{x:.1f}" y="{y:.1f}" width="{cw-2:.1f}" height="{ch-1.5:.1f}" rx="2" fill="{col}"><title>L{il:02d} H{h:02d}: sel_v={v:+.3f}</title></rect>')
            if abs(v) > max_q * 0.45:
                hm_cells.append(f'<text x="{x+cw/2-1:.1f}" y="{y+9.5:.1f}" fill="#04060a" font-size="7.5" font-weight="700" text-anchor="middle">{v:+.2f}</text>')
    for h in range(16):
        hm_cells.append(f'<text x="{hm_pl+h*cw+cw/2-1:.1f}" y="{hm_pt-6}" fill="#94a3b8" font-size="8" text-anchor="middle">H{h:02d}</text>')
    svg_qsa = f"""<svg viewBox="0 0 {W2} {H2}" width="100%" height="{H2}" style="display:block;background:#05070b;border-radius:8px;border:1px solid #1e293b">
      <text x="12" y="16" fill="#f8fafc" font-size="11.5" font-weight="700">All 160 QSA Attention Heads (10 QSA Layers × 16 Heads) — Multi-Token Valence Selectivity (blue +V · red −V)</text>
      {''.join(hm_cells)}
    </svg>"""

    ro_v_rows = "".join(
        f"<tr><td>L{r['layer']:02d} E{r['expert']:03d} N{r['neuron']:03d}</td><td><b>{r['sel_v']:+.2f}</b></td><td>{r['n_pos']}/{r['n_neg']}</td></tr>"
        for r in res["routed_5m_content"]["top_valence"][:8]
    )
    z_rows = "".join(
        f"<tr><td>L{r['layer']:02d} Z{r['channel']:04d}</td><td><b>{r['sel_v']:+.3f}</b></td><td>{r['sel_a']:+.3f}</td></tr>"
        for r in res["gdn_122k_z_gates"]["top_valence"][:8]
    )
    probe_rows = "".join(
        f"<tr><td>L{r['layer']:02d} E{r['expert']:03d} ({html.escape(r['note'])})</td><td>{r['cnt_all']}</td><td>{r['rate_pos_v']*100:.2f}% vs {r['rate_neg_v']*100:.2f}%</td><td><b>{r['router_sel_v']:+.3f}</b></td></tr>"
        for r in res["key_expert_content_reaudit"]
    )

    return f"""<!DOCTYPE html>
<html lang="en"><head><meta charset="utf-8"><title>Qwen4-35B-A3B-Cyber — Stage 2 Multi-Token Complete Architecture Atlas</title>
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
<div class="sub"><b>Qwen4-35B-A3B-Cyber — Stage 2 Multi-Token Content Harvest</b> ({res['manifest']['n_prompts']} prompts · {res['manifest']['total_content_tokens']:,} content tokens · {res['manifest']['elapsed_sec']:.1f}s · 100% architecture covered)</div>
<div class="kpis">
  <div class="kpi"><div class="lbl">Dynamic MoE Expert Coverage (of 10,240 Experts)</div><div class="val" style="color:#34d399">{cov['ge1_pct']:.1f}% ≥1× · {cov['ge10_pct']:.1f}% ≥10×</div><div class="note">{cov['experts_ge1']:,}/10,240 visited ({cov['neurons_ge1']:,} routed neurons) · vs 47.4% boundary!</div></div>
  <div class="kpi"><div class="lbl">5.24M Routed MoE Neurons (FDR q&lt;0.01)</div><div class="val" style="color:#38bdf8">{fdr['routed_fdr_v']:,} V · {fdr['routed_fdr_a']:,} A</div><div class="note">Tested {fdr['routed_tested_v']:,} V / {fdr['routed_tested_a']:,} A well-sampled routed neurons</div></div>
  <div class="kpi"><div class="lbl">GDN 122,880 z-Gate Channels (30 × 4096)</div><div class="val" style="color:#fbbf24">{fdr['gdn_z_fdr_v']:,} V · {fdr['gdn_z_fdr_a']:,} A</div><div class="note">Top z-gate V: L{res['gdn_122k_z_gates']['top_valence'][0]['layer']:02d} Z{res['gdn_122k_z_gates']['top_valence'][0]['channel']:04d} ({res['gdn_122k_z_gates']['top_valence'][0]['sel_v']:+.3f})</div></div>
  <div class="kpi"><div class="lbl">QSA 160 Attention Heads (10 × 16)</div><div class="val" style="color:#f472b6">{fdr['qsa_heads_fdr_v']}/160 V · {fdr['qsa_heads_fdr_a']}/160 A</div><div class="note">Top head V: L{res['qsa_160_heads']['top_valence'][0]['layer']:02d} H{res['qsa_160_heads']['top_valence'][0]['head']:02d} ({res['qsa_160_heads']['top_valence'][0]['sel_v']:+.3f})</div></div>
</div>
<div class="card">{svg_cov}</div>
<div class="card">{svg_qsa}</div>
<div class="card">
  <h2>Key Expert Re-Audit on Multi-Token Content (Did Boundary-Silent Experts Wake Up on Content Tokens?)</h2>
  <table><tr><th>Expert</th><th>Total Fires</th><th>+V vs −V Token Rate</th><th>Router Sel V</th></tr>{probe_rows}</table>
</div>
<div class="grid2">
  <div class="card"><h2>Top 8 Content-Token Routed MoE Valence Neurons</h2><table><tr><th>Unit</th><th>Sel V</th><th>n+/n−</th></tr>{ro_v_rows}</table></div>
  <div class="card"><h2>Top 8 GDN z-Gate Valence Channels (of 122,880)</h2><table><tr><th>Unit</th><th>Sel V</th><th>Sel A</th></tr>{z_rows}</table></div>
</div>
</div></body></html>"""


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--in-dir", default="/Volumes/External NVMe/Development/qwen4-mechinterp/activations/stage2_multitoken_m3pro")
    ap.add_argument("--out-json", default="/Volumes/External NVMe/Development/qwen4-mechinterp/results/phase1_v1_m3pro/stage2_multitoken_atlas.json")
    ap.add_argument("--out-html", default="/Volumes/External NVMe/Development/qwen4-mechinterp/results/phase1_v1_m3pro/stage2_multitoken_atlas.html")
    ap.add_argument("--out-champions", default="/Volumes/External NVMe/Development/qwen4-mechinterp/results/phase1_v1_m3pro/telemetry_champions_v3.json")
    args = ap.parse_args()

    t0 = time.perf_counter()
    d = Path(args.in_dir)
    manifest = json.loads((d / "manifest.json").read_text(encoding="utf-8"))
    tok_grp = np.array(manifest["tok_grp"], dtype=np.float64)

    exp_cnt_all = np.fromfile(d / "exp_cnt_all.u32", dtype=np.uint32).reshape(40, 256)
    exp_cnt_grp = np.fromfile(d / "exp_cnt_grp.u32", dtype=np.uint32).reshape(14, 40, 256)
    routed_sum = np.fromfile(d / "routed_sum.f32", dtype=np.float32).reshape(4, 40, 256, 512)
    routed_sum2 = np.fromfile(d / "routed_sum2.f32", dtype=np.float32).reshape(4, 40, 256, 512)
    router_sum = np.fromfile(d / "router_sum.f64", dtype=np.float64).reshape(14, 40, 256)
    router_sum2 = np.fromfile(d / "router_sum2.f64", dtype=np.float64).reshape(14, 40, 256)
    shexp_sum = np.fromfile(d / "shexp_sum.f64", dtype=np.float64).reshape(14, 40, 512)
    shexp_sum2 = np.fromfile(d / "shexp_sum2.f64", dtype=np.float64).reshape(14, 40, 512)
    gdn_z_sum = np.fromfile(d / "gdn_z_sum.f32", dtype=np.float32).reshape(14, 30, 4096)
    gdn_z_sum2 = np.fromfile(d / "gdn_z_sum2.f32", dtype=np.float32).reshape(14, 30, 4096)
    qsa_sum = np.fromfile(d / "qsa_head_sum.f64", dtype=np.float64).reshape(14, 10, 16)
    qsa_sum2 = np.fromfile(d / "qsa_head_sum2.f64", dtype=np.float64).reshape(14, 10, 16)

    # 1. Expert coverage
    ge1 = int((exp_cnt_all >= 1).sum())
    ge10 = int((exp_cnt_all >= 10).sum())
    ge50 = int((exp_cnt_all >= 50).sum())
    per_layer_cov = [
        {
            "layer": il, "kind": "QSA" if il in set(QSA_LAYERS) else "GDN",
            "experts_ge1": int((exp_cnt_all[il] >= 1).sum()),
            "experts_ge10": int((exp_cnt_all[il] >= 10).sum()),
            "experts_ge50": int((exp_cnt_all[il] >= 50).sum()),
        }
        for il in range(40)
    ]

    # 2. All 5.24M Routed MoE Neurons (Valence & Arousal)
    c_pv, c_nv = exp_cnt_grp[0], exp_cnt_grp[1]
    c_ha, c_la = exp_cnt_grp[2], exp_cnt_grp[3]
    valid_v = (c_pv >= 15) & (c_nv >= 15)
    valid_a = (c_ha >= 15) & (c_la >= 15)

    ro_sv, ro_pv = _welch_from_sums(routed_sum[0], routed_sum2[0], c_pv[:, :, None],
                                    routed_sum[1], routed_sum2[1], c_nv[:, :, None])
    ro_sa, ro_pa = _welch_from_sums(routed_sum[2], routed_sum2[2], c_ha[:, :, None],
                                    routed_sum[3], routed_sum2[3], c_la[:, :, None])
    ro_sv = np.where(valid_v[:, :, None], ro_sv, 0.0)
    ro_sa = np.where(valid_a[:, :, None], ro_sa, 0.0)
    ro_fdr_v = _bh_fdr_count(ro_pv[valid_v])
    ro_fdr_a = _bh_fdr_count(ro_pa[valid_a])

    def _top_routed(sel_arr, p_arr, c1, c0, key_name, k=30):
        flat = np.abs(sel_arr).ravel()
        tidx = np.argsort(flat)[-k:][::-1]
        out = []
        for fi in tidx:
            if flat[fi] <= 0: continue
            il = int(fi // (256 * 512))
            rem = int(fi % (256 * 512))
            ex, nu = int(rem // 512), int(rem % 512)
            out.append({
                "layer": il, "kind": "QSA" if il in set(QSA_LAYERS) else "GDN",
                "expert": ex, "neuron": nu,
                key_name: round(float(sel_arr[il, ex, nu]), 4),
                "p_val": float(f"{p_arr[il, ex, nu]:.2e}"),
                "n_pos": int(c1[il, ex]), "n_neg": int(c0[il, ex]),
            })
        return out

    # 3. Routers (10,240)
    rt_sv, rt_pv = _welch_from_sums(router_sum[0], router_sum2[0], tok_grp[0], router_sum[1], router_sum2[1], tok_grp[1])
    rt_sa, rt_pa = _welch_from_sums(router_sum[2], router_sum2[2], tok_grp[2], router_sum[3], router_sum2[3], tok_grp[3])
    rt_fdr_v = _bh_fdr_count(rt_pv)
    rt_fdr_a = _bh_fdr_count(rt_pa)

    # 4. Shared Expert (20,480)
    sh_sv, sh_pv = _welch_from_sums(shexp_sum[0], shexp_sum2[0], tok_grp[0], shexp_sum[1], shexp_sum2[1], tok_grp[1])
    sh_sa, sh_pa = _welch_from_sums(shexp_sum[2], shexp_sum2[2], tok_grp[2], shexp_sum[3], shexp_sum2[3], tok_grp[3])
    sh_fdr_v = _bh_fdr_count(sh_pv)
    sh_fdr_a = _bh_fdr_count(sh_pa)

    # 5. GDN 122,880 z-gate Channels (30 x 4096)
    z_sv, z_pv = _welch_from_sums(gdn_z_sum[0], gdn_z_sum2[0], tok_grp[0], gdn_z_sum[1], gdn_z_sum2[1], tok_grp[1])
    z_sa, z_pa = _welch_from_sums(gdn_z_sum[2], gdn_z_sum2[2], tok_grp[2], gdn_z_sum[3], gdn_z_sum2[3], tok_grp[3])
    z_fdr_v = _bh_fdr_count(z_pv)
    z_fdr_a = _bh_fdr_count(z_pa)

    def _top_z(sel_arr, other_arr, p_arr, key_name, k=25):
        tidx = np.argsort(np.abs(sel_arr).ravel())[-k:][::-1]
        out = []
        for fi in tidx:
            gs, ch = int(fi // 4096), int(fi % 4096)
            out.append({
                "layer": GDN_LAYERS[gs], "channel": ch,
                key_name: round(float(sel_arr[gs, ch]), 4),
                "sel_a" if key_name == "sel_v" else "sel_v": round(float(other_arr[gs, ch]), 4),
                "p_val": float(f"{p_arr[gs, ch]:.2e}"),
            })
        return out

    # 6. QSA 160 Attention Heads (10 x 16)
    q_sv, q_pv = _welch_from_sums(qsa_sum[0], qsa_sum2[0], tok_grp[0], qsa_sum[1], qsa_sum2[1], tok_grp[1])
    q_sa, q_pa = _welch_from_sums(qsa_sum[2], qsa_sum2[2], tok_grp[2], qsa_sum[3], qsa_sum2[3], tok_grp[3])
    q_fdr_v = _bh_fdr_count(q_pv)
    q_fdr_a = _bh_fdr_count(q_pa)

    def _top_qsa(sel_arr, other_arr, p_arr, key_name, k=20):
        tidx = np.argsort(np.abs(sel_arr).ravel())[-k:][::-1]
        out = []
        for fi in tidx:
            qs, h = int(fi // 16), int(fi % 16)
            out.append({
                "layer": QSA_LAYERS[qs], "head": h,
                key_name: round(float(sel_arr[qs, h]), 4),
                "sel_a" if key_name == "sel_v" else "sel_v": round(float(other_arr[qs, h]), 4),
                "p_val": float(f"{p_arr[qs, h]:.2e}"),
            })
        return out

    # Re-audit key experts on content tokens!
    key_probes = [
        (21, 190, "Gratitude #1"),
        (21, 41,  "L21 Bipolar -V"),
        (16, 69,  "L16 +V Router"),
        (27, 48,  "L27 Arousal Hub"),
        (27, 101, "L27 +V Router"),
        (35, 119, "Old Static E119"),
        (14, 211, "Old Static E211"),
    ]
    key_reaudit = []
    for il, ex, note in key_probes:
        key_reaudit.append({
            "layer": il, "expert": ex, "note": note,
            "cnt_all": int(exp_cnt_all[il, ex]),
            "cnt_pos_v": int(c_pv[il, ex]), "cnt_neg_v": int(c_nv[il, ex]),
            "rate_pos_v": round(float(c_pv[il, ex] / max(tok_grp[0], 1.0)), 5),
            "rate_neg_v": round(float(c_nv[il, ex] / max(tok_grp[1], 1.0)), 5),
            "router_sel_v": round(float(rt_sv[il, ex]), 4),
            "router_sel_a": round(float(rt_sa[il, ex]), 4),
        })

    # Top content-token active routers
    rt_top_v = []
    tidx_rt = np.argsort(np.abs(rt_sv).ravel())[-25:][::-1]
    for fi in tidx_rt:
        il, ex = int(fi // 256), int(fi % 256)
        rt_top_v.append({
            "layer": il, "kind": "QSA" if il in set(QSA_LAYERS) else "GDN", "expert": ex,
            "sel_v": round(float(rt_sv[il, ex]), 4), "sel_a": round(float(rt_sa[il, ex]), 4),
            "cnt_all": int(exp_cnt_all[il, ex]),
            "rate_pos_v": round(float(c_pv[il, ex] / max(tok_grp[0], 1.0)), 5),
            "rate_neg_v": round(float(c_nv[il, ex] / max(tok_grp[1], 1.0)), 5),
        })

    res = {
        "schema_version": "qwen4_mechinterp.stage2_multitoken_atlas.v1",
        "elapsed_sec": round(time.perf_counter() - t0, 2),
        "manifest": manifest,
        "expert_coverage": {
            "total_experts": 10240,
            "experts_ge1": ge1, "ge1_pct": round(100.0 * ge1 / 10240.0, 2),
            "experts_ge10": ge10, "ge10_pct": round(100.0 * ge10 / 10240.0, 2),
            "experts_ge50": ge50, "ge50_pct": round(100.0 * ge50 / 10240.0, 2),
            "neurons_ge1": ge1 * 512, "neurons_ge10": ge10 * 512,
        },
        "fdr_q001_counts": {
            "routed_tested_v": int(valid_v.sum()) * 512, "routed_fdr_v": ro_fdr_v,
            "routed_tested_a": int(valid_a.sum()) * 512, "routed_fdr_a": ro_fdr_a,
            "router_fdr_v": rt_fdr_v, "router_fdr_a": rt_fdr_a,
            "shexp_fdr_v": sh_fdr_v, "shexp_fdr_a": sh_fdr_a,
            "gdn_z_fdr_v": z_fdr_v, "gdn_z_fdr_a": z_fdr_a,
            "qsa_heads_fdr_v": q_fdr_v, "qsa_heads_fdr_a": q_fdr_a,
        },
        "per_layer_coverage": per_layer_cov,
        "key_expert_content_reaudit": key_reaudit,
        "routed_5m_content": {
            "top_valence": _top_routed(ro_sv, ro_pv, c_pv, c_nv, "sel_v", 30),
            "top_arousal": _top_routed(ro_sa, ro_pa, c_ha, c_la, "sel_a", 30),
        },
        "routers_10k_content": {"top_valence": rt_top_v},
        "gdn_122k_z_gates": {
            "top_valence": _top_z(z_sv, z_sa, z_pv, "sel_v", 25),
            "top_arousal": _top_z(z_sa, z_sv, z_pa, "sel_a", 25),
        },
        "qsa_160_heads": {
            "top_valence": _top_qsa(q_sv, q_sa, q_pv, "sel_v", 20),
            "top_arousal": _top_qsa(q_sa, q_sv, q_pa, "sel_a", 20),
            "valence_grid_10x16": [[round(float(q_sv[li, h]), 4) for h in range(16)] for li in range(10)],
            "arousal_grid_10x16": [[round(float(q_sa[li, h]), 4) for h in range(16)] for li in range(10)],
        },
    }

    Path(args.out_json).write_text(json.dumps(res, indent=2) + "\n", encoding="utf-8")
    Path(args.out_html).write_text(build_html(res), encoding="utf-8")

    # Emit v3 champions merging Stage 1 + Stage 2 QSA heads + GDN z-gates!
    v2_path = Path(args.out_champions).with_name("telemetry_champions_v2.json")
    v3 = json.loads(v2_path.read_text(encoding="utf-8")) if v2_path.exists() else {}
    v3["schema_version"] = "qwen4_mechinterp.telemetry_champions.v3"
    v3["stage2_multitoken_coverage"] = res["expert_coverage"]
    v3["stage2_fdr_counts"] = res["fdr_q001_counts"]
    v3.setdefault("recommended_live_taps", {})
    v3["recommended_live_taps"]["qsa_attention_heads_valence"] = res["qsa_160_heads"]["top_valence"][:8]
    v3["recommended_live_taps"]["qsa_attention_heads_arousal"] = res["qsa_160_heads"]["top_arousal"][:8]
    v3["recommended_live_taps"]["gdn_z_gates_valence"] = res["gdn_122k_z_gates"]["top_valence"][:8]
    v3["recommended_live_taps"]["gdn_z_gates_arousal"] = res["gdn_122k_z_gates"]["top_arousal"][:8]
    v3["recommended_live_taps"]["content_routed_moe_valence"] = res["routed_5m_content"]["top_valence"][:8]
    Path(args.out_champions).write_text(json.dumps(v3, indent=2) + "\n", encoding="utf-8")
    print(f"DONE in {res['elapsed_sec']:.1f}s -> {args.out_json} & {args.out_html}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
