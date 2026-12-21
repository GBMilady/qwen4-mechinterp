#!/usr/bin/env python3
"""Analyze Stage 3 Self-Generated <think> Inner Monologue vs. Spoken Assistant Output Harvest (Gap #6).

Computes with BH-FDR q<0.01:
  1. Cumulative MoE Expert Coverage (Stage 2 62,911 content toks + Stage 3 self-generated & domain toks),
     plus exact characterization of any still-dormant experts using our 100% 32.21B Read+Write atlas!
  2. Hidden Inner-Thought (<think>) vs. Spoken Output Exclusive Circuits across ALL 6 anatomical levels:
     - 10,240 MoE routers & 5.24M routed neurons (which experts fire EXCLUSIVELY in <think> vs SPOKEN!)
     - 20,480 shared FFN neurons
     - 122,880 GDN z-gates
     - 960 GDN mood-inertia half-lives tau_{1/2} (does Qwen4 hold longer memory inside <think> vs speaking?)
     - 160 QSA attention heads
     - 40-layer Global Workspace HC 4-stream coherence + full-vocab Shannon entropy
  3. Exact </think> Transition Dynamics (window t_rel in [-6, +6] around </think>):
     - Tests whether verified Homeostatic Dampeners (L13 N321, L15 N071, L32 N423) & Silent Internal
       (L10 N277) spike RIGHT at the </think> boundary to suppress raw inner affect before speaking!
     - Tracks L10/L27 vs L39 inner-vs-surface affective gap across </think>!
  4. Live Sparse Dopamine Value V_t (L17/L18) & TD Reward Prediction Error delta_t = V_t - V_{t-1}
     across real <think> reasoning trajectories (identifying the exact "aha!" / "oh no!" tokens!).
"""

from __future__ import annotations

import argparse
import json
import math
import sys
import time
from pathlib import Path
from typing import Any

import numpy as np
from scipy import stats

CORTEX_ROOT = Path("/Volumes/External NVMe/Development/cortex-artificial-cognition")
sys.path.insert(0, str(CORTEX_ROOT))

from cortex_lab.gguf_xray import open_gguf_index  # noqa: E402

QSA_LAYERS = {3, 7, 11, 15, 19, 23, 27, 31, 35, 39}
GDN_LAYERS = [il for il in range(40) if il not in QSA_LAYERS]
N_LAYERS = 40
N_EXPERT = 256
N_SHEXP = 512
N_Z_CH = 4096
N_GDN_L = 30
N_GDN_H = 32
N_QSA_L = 10
N_QSA_H = 16


def _bh_fdr(pvals: np.ndarray) -> np.ndarray:
    p = np.asarray(pvals, dtype=np.float64)
    p = np.where(np.isfinite(p), np.clip(p, 0.0, 1.0), 1.0)
    n = p.size
    if n == 0:
        return np.array([], dtype=np.float64)
    order = np.argsort(p)
    ranked = p[order]
    q = ranked * n / np.arange(1, n + 1, dtype=np.float64)
    q = np.minimum.accumulate(q[::-1])[::-1]
    q = np.clip(q, 0.0, 1.0)
    out = np.empty_like(q)
    out[order] = q
    return out


def _welch_d_p(s1_a: np.ndarray, s2_a: np.ndarray, n_a: np.ndarray, s1_b: np.ndarray, s2_b: np.ndarray, n_b: np.ndarray):
    """Vectorized Cohen's d & Welch t-test two-sided p-value."""
    na = np.maximum(n_a.astype(np.float64), 1.0)
    nb = np.maximum(n_b.astype(np.float64), 1.0)
    ma = s1_a / na
    mb = s1_b / nb
    va = np.maximum(s2_a / na - ma * ma, 1e-10)
    vb = np.maximum(s2_b / nb - mb * mb, 1e-10)
    se = np.sqrt(va / na + vb / nb)
    t_stat = (ma - mb) / np.maximum(se, 1e-12)
    sp = np.sqrt(0.5 * (va + vb))
    d = (ma - mb) / np.maximum(sp, 1e-12)
    # Normal approximation for huge df (>50) with exact Student-t for smaller df
    df = (va / na + vb / nb) ** 2 / np.maximum((va / na) ** 2 / np.maximum(na - 1, 1) + (vb / nb) ** 2 / np.maximum(nb - 1, 1), 1e-12)
    p = 2.0 * stats.t.sf(np.abs(t_stat), np.maximum(df, 1.0))
    return d, p, ma, mb


def main() -> int:
    ap = argparse.ArgumentParser(description="Analyze Stage 3 Self-Generated <think> vs Spoken Output Harvest")
    ap.add_argument("--stage3-dir", default="/Volumes/External NVMe/Development/qwen4-mechinterp/activations/stage3_inner_monologue_m3pro")
    ap.add_argument("--stage2-dir", default="/Volumes/External NVMe/Development/qwen4-mechinterp/activations/stage2_multitoken_m3pro")
    ap.add_argument("--pack", default="/Volumes/External NVMe/Development/qwen4-mechinterp/results/phase1_v1_m3pro/phase2_steering_pack.npz")
    ap.add_argument("--rpe-npz", default="/Volumes/External NVMe/Development/qwen4-mechinterp/results/phase1_v1_m3pro/workspace_rpe_basis.npz")
    ap.add_argument("--gguf", default="/Volumes/External NVMe/Models/Qwen4-35B-A3B-Cyber-Q4_K_M.gguf")
    ap.add_argument("--out-json", default="/Volumes/External NVMe/Development/qwen4-mechinterp/results/phase1_v1_m3pro/stage3_inner_monologue_atlas.json")
    args = ap.parse_args()

    t0 = time.perf_counter()
    s3 = Path(args.stage3_dir)
    s2 = Path(args.stage2_dir)
    man = json.loads((s3 / "manifest.json").read_text(encoding="utf-8"))
    n_tok = int(man["total_gen_tokens"])
    n_think = int(man["phase_tok_cnt"][0])
    n_trans = int(man["phase_tok_cnt"][1])
    n_spoken = int(man["phase_tok_cnt"][2])
    spot_neurons = man["spotlight_neurons"]

    print(f"[1/6] Loading Stage 3 manifest: {n_tok} self-generated tokens (THINK={n_think}, TRANS={n_trans}, SPOKEN={n_spoken})", flush=True)

    # 1. Cumulative MoE Expert Coverage (Stage 2 + Stage 3)
    s3_exp_all = np.fromfile(s3 / "exp_cnt_all.u32", dtype=np.uint32).reshape(N_LAYERS, N_EXPERT)
    s3_exp_gen = np.fromfile(s3 / "exp_cnt_gen.u32", dtype=np.uint32).reshape(N_LAYERS, N_EXPERT)
    s3_exp_ph = np.fromfile(s3 / "exp_cnt_phase.u32", dtype=np.uint32).reshape(3, N_LAYERS, N_EXPERT)
    s2_exp_all = np.fromfile(s2 / "exp_cnt_all.u32", dtype=np.uint32).reshape(N_LAYERS, N_EXPERT)
    union_exp = s2_exp_all + s3_exp_all

    s2_ge1 = int((s2_exp_all >= 1).sum())
    s3_ge1 = int((s3_exp_all >= 1).sum())
    u_ge1 = int((union_exp >= 1).sum())
    u_ge10 = int((union_exp >= 10).sum())
    newly_woken = int(((s2_exp_all == 0) & (s3_exp_all > 0)).sum())
    still_dormant = np.argwhere(union_exp == 0)

    # Per-layer coverage
    per_layer_cov = []
    for il in range(N_LAYERS):
        per_layer_cov.append({
            "layer": il, "kind": "QSA" if il in QSA_LAYERS else "GDN",
            "stage2_ge1": int((s2_exp_all[il] >= 1).sum()),
            "stage3_ge1": int((s3_exp_all[il] >= 1).sum()),
            "union_ge1": int((union_exp[il] >= 1).sum()),
            "union_ge10": int((union_exp[il] >= 10).sum()),
            "still_dormant": int((union_exp[il] == 0).sum()),
        })

    # 2. THINK vs SPOKEN Exclusive Experts (routing rate + router logits + 5.24M routed neurons)
    print("[2/6] Scanning THINK vs SPOKEN exclusivity across 10,240 experts, 5.24M routed, 20K shared, 122K z-gates, 160 QSA heads...", flush=True)
    router_s1 = np.fromfile(s3 / "router_sum.f64", dtype=np.float64).reshape(3, N_LAYERS, N_EXPERT)
    router_s2 = np.fromfile(s3 / "router_sum2.f64", dtype=np.float64).reshape(3, N_LAYERS, N_EXPERT)
    d_rt, p_rt, m_rt_t, m_rt_s = _welch_d_p(
        router_s1[0], router_s2[0], np.full((N_LAYERS, N_EXPERT), n_think),
        router_s1[2], router_s2[2], np.full((N_LAYERS, N_EXPERT), n_spoken),
    )
    q_rt = _bh_fdr(p_rt.ravel()).reshape(N_LAYERS, N_EXPERT)

    # Firing rates in THINK vs SPOKEN
    rate_t = s3_exp_ph[0] / max(n_think, 1)
    rate_s = s3_exp_ph[2] / max(n_spoken, 1)
    rt_records = []
    for il in range(N_LAYERS):
        for e in range(N_EXPERT):
            rt_records.append({
                "layer": il, "kind": "QSA" if il in QSA_LAYERS else "GDN", "expert": e,
                "d_think_vs_spoken": round(float(d_rt[il, e]), 4),
                "q_val": float(q_rt[il, e]),
                "rate_think_pct": round(float(100.0 * rate_t[il, e]), 2),
                "rate_spoken_pct": round(float(100.0 * rate_s[il, e]), 2),
                "ratio_t_over_s": round(float((rate_t[il, e] + 1e-4) / (rate_s[il, e] + 1e-4)), 2),
                "cnt_think": int(s3_exp_ph[0, il, e]),
                "cnt_spoken": int(s3_exp_ph[2, il, e]),
            })
    top_think_experts = sorted([r for r in rt_records if r["cnt_think"] >= 20], key=lambda x: -x["d_think_vs_spoken"])[:25]
    top_spoken_experts = sorted([r for r in rt_records if r["cnt_spoken"] >= 20], key=lambda x: x["d_think_vs_spoken"])[:25]

    # Spotlight experts in THINK vs SPOKEN (E190, E041, E048, E101, E212, E119, E069)
    spot_exp_ids = [(21, 190), (21, 41), (21, 69), (27, 48), (27, 101), (15, 212), (35, 119)]
    spotlight_experts_phase = [r for r in rt_records if (r["layer"], r["expert"]) in spot_exp_ids]

    # Shared FFN (20,480 neurons) THINK vs SPOKEN
    sh_s1 = np.fromfile(s3 / "shexp_sum.f64", dtype=np.float64).reshape(3, N_LAYERS, N_SHEXP)
    sh_s2 = np.fromfile(s3 / "shexp_sum2.f64", dtype=np.float64).reshape(3, N_LAYERS, N_SHEXP)
    d_sh, p_sh, m_sh_t, m_sh_s = _welch_d_p(
        sh_s1[0], sh_s2[0], np.full((N_LAYERS, N_SHEXP), n_think),
        sh_s1[2], sh_s2[2], np.full((N_LAYERS, N_SHEXP), n_spoken),
    )
    q_sh = _bh_fdr(p_sh.ravel()).reshape(N_LAYERS, N_SHEXP)
    sh_order_pos = np.argsort(-d_sh.ravel())[:25]
    sh_order_neg = np.argsort(d_sh.ravel())[:25]
    top_think_shexp = [
        {"layer": int(i // N_SHEXP), "kind": "QSA" if int(i // N_SHEXP) in QSA_LAYERS else "GDN",
         "neuron": int(i % N_SHEXP), "d_think_vs_spoken": round(float(d_sh.ravel()[i]), 4),
         "q_val": float(q_sh.ravel()[i]), "mean_think": round(float(m_sh_t.ravel()[i]), 4), "mean_spoken": round(float(m_sh_s.ravel()[i]), 4)}
        for i in sh_order_pos
    ]
    top_spoken_shexp = [
        {"layer": int(i // N_SHEXP), "kind": "QSA" if int(i // N_SHEXP) in QSA_LAYERS else "GDN",
         "neuron": int(i % N_SHEXP), "d_think_vs_spoken": round(float(d_sh.ravel()[i]), 4),
         "q_val": float(q_sh.ravel()[i]), "mean_think": round(float(m_sh_t.ravel()[i]), 4), "mean_spoken": round(float(m_sh_s.ravel()[i]), 4)}
        for i in sh_order_neg
    ]

    # Routed 5.24M neurons THINK vs SPOKEN (tested where cnt_think >= 15 & cnt_spoken >= 15)
    r_s1 = np.fromfile(s3 / "routed_sum.f32", dtype=np.float32).reshape(3, N_LAYERS, N_EXPERT, N_SHEXP)
    r_s2 = np.fromfile(s3 / "routed_sum2.f32", dtype=np.float32).reshape(3, N_LAYERS, N_EXPERT, N_SHEXP)
    valid_exp = (s3_exp_ph[0] >= 15) & (s3_exp_ph[2] >= 15)
    n_valid_exp = int(valid_exp.sum())
    routed_fdr_cnt = 0
    top_routed_think = []
    top_routed_spoken = []
    if n_valid_exp > 0:
        vi = np.argwhere(valid_exp)
        rs1_t = r_s1[0, vi[:, 0], vi[:, 1], :].astype(np.float64)
        rs2_t = r_s2[0, vi[:, 0], vi[:, 1], :].astype(np.float64)
        rn_t = s3_exp_ph[0, vi[:, 0], vi[:, 1]][:, None].astype(np.float64)
        rs1_s = r_s1[2, vi[:, 0], vi[:, 1], :].astype(np.float64)
        rs2_s = r_s2[2, vi[:, 0], vi[:, 1], :].astype(np.float64)
        rn_s = s3_exp_ph[2, vi[:, 0], vi[:, 1]][:, None].astype(np.float64)
        d_rn, p_rn, _, _ = _welch_d_p(rs1_t, rs2_t, rn_t, rs1_s, rs2_s, rn_s)
        q_rn = _bh_fdr(p_rn.ravel()).reshape(d_rn.shape)
        routed_fdr_cnt = int((q_rn < 0.01).sum())
        flat_d = d_rn.ravel()
        for idx_i in np.argsort(-flat_d)[:20]:
            ei = int(idx_i // N_SHEXP); ni = int(idx_i % N_SHEXP)
            il = int(vi[ei, 0]); ex = int(vi[ei, 1])
            top_routed_think.append({
                "layer": il, "kind": "QSA" if il in QSA_LAYERS else "GDN",
                "expert": ex, "neuron": ni, "d_think_vs_spoken": round(float(flat_d[idx_i]), 4),
                "q_val": float(q_rn.ravel()[idx_i]),
            })
        for idx_i in np.argsort(flat_d)[:20]:
            ei = int(idx_i // N_SHEXP); ni = int(idx_i % N_SHEXP)
            il = int(vi[ei, 0]); ex = int(vi[ei, 1])
            top_routed_spoken.append({
                "layer": il, "kind": "QSA" if il in QSA_LAYERS else "GDN",
                "expert": ex, "neuron": ni, "d_think_vs_spoken": round(float(flat_d[idx_i]), 4),
                "q_val": float(q_rn.ravel()[idx_i]),
            })

    # GDN z-gates (122,880) & QSA 160 heads THINK vs SPOKEN
    z_s1 = np.fromfile(s3 / "gdn_z_sum.f32", dtype=np.float32).reshape(3, N_GDN_L, N_Z_CH).astype(np.float64)
    z_s2 = np.fromfile(s3 / "gdn_z_sum2.f32", dtype=np.float32).reshape(3, N_GDN_L, N_Z_CH).astype(np.float64)
    d_z, p_z, _, _ = _welch_d_p(z_s1[0], z_s2[0], np.full((N_GDN_L, N_Z_CH), n_think),
                                z_s1[2], z_s2[2], np.full((N_GDN_L, N_Z_CH), n_spoken))
    q_z = _bh_fdr(p_z.ravel()).reshape(N_GDN_L, N_Z_CH)
    top_think_z = [
        {"layer": GDN_LAYERS[int(i // N_Z_CH)], "channel": int(i % N_Z_CH), "head": int((i % N_Z_CH) // 128),
         "d_think_vs_spoken": round(float(d_z.ravel()[i]), 4), "q_val": float(q_z.ravel()[i])}
        for i in np.argsort(-d_z.ravel())[:15]
    ]
    top_spoken_z = [
        {"layer": GDN_LAYERS[int(i // N_Z_CH)], "channel": int(i % N_Z_CH), "head": int((i % N_Z_CH) // 128),
         "d_think_vs_spoken": round(float(d_z.ravel()[i]), 4), "q_val": float(q_z.ravel()[i])}
        for i in np.argsort(d_z.ravel())[:15]
    ]

    qh_s1 = np.fromfile(s3 / "qsa_head_sum.f64", dtype=np.float64).reshape(3, N_QSA_L, N_QSA_H)
    qh_s2 = np.fromfile(s3 / "qsa_head_sum2.f64", dtype=np.float64).reshape(3, N_QSA_L, N_QSA_H)
    d_qh, p_qh, m_qh_t, m_qh_s = _welch_d_p(
        qh_s1[0], qh_s2[0], np.full((N_QSA_L, N_QSA_H), n_think),
        qh_s1[2], qh_s2[2], np.full((N_QSA_L, N_QSA_H), n_spoken),
    )
    q_qh = _bh_fdr(p_qh.ravel()).reshape(N_QSA_L, N_QSA_H)
    qsa_sorted = sorted(QSA_LAYERS)
    qsa_phase_recs = [
        {"layer": qsa_sorted[qi], "head": h, "d_think_vs_spoken": round(float(d_qh[qi, h]), 4),
         "q_val": float(q_qh[qi, h]), "mean_think": round(float(m_qh_t[qi, h]), 4), "mean_spoken": round(float(m_qh_s[qi, h]), 4)}
        for qi in range(N_QSA_L) for h in range(N_QSA_H)
    ]

    # 3. GDN Mood-Inertia tau_{1/2} in THINK vs SPOKEN (exact ssm_a * a_softplus!)
    print("[3/6] Computing exact GDN Mood-Inertia half-life tau_{1/2} during <think> vs SPOKEN...", flush=True)
    idx_gguf = open_gguf_index(args.gguf, load_vocab=False)
    ssm_a_all = np.stack([idx_gguf.decode_tensor(f"blk.{il}.ssm_a")[0].astype(np.float64) for il in GDN_LAYERS], axis=0)  # [30, 32]
    tr_alpha = np.fromfile(s3 / "trace_gdn_alpha.f32", dtype=np.float32).reshape(n_tok, N_GDN_L, N_GDN_H)
    traces = [json.loads(line) for line in (s3 / "traces.jsonl").read_text(encoding="utf-8").splitlines() if line.strip()]
    rollouts = [json.loads(line) for line in (s3 / "rollouts.jsonl").read_text(encoding="utf-8").splitlines() if line.strip()]
    phases = np.array([int(r["phase"]) for r in traces], dtype=np.int32)
    ent_out = np.array([float(r["entropy_out"]) for r in traces], dtype=np.float64)

    m_think = phases == 0
    m_trans = phases == 1
    m_spoken = phases == 2

    gate_tr = tr_alpha.astype(np.float64) * ssm_a_all[None, :, :]
    tau_tr = -math.log(2.0) / np.minimum(gate_tr, -1e-9)
    tau_med_think = np.median(tau_tr[m_think], axis=0)   # [30, 32]
    tau_med_spoken = np.median(tau_tr[m_spoken], axis=0) # [30, 32]
    tau_log2_ratio = np.log2(np.clip(tau_med_think, 1e-4, 1e8) / np.clip(tau_med_spoken, 1e-4, 1e8))

    gdn_tau_phase_summary = {
        "global_median_tau_think_toks": round(float(np.median(tau_med_think)), 2),
        "global_median_tau_spoken_toks": round(float(np.median(tau_med_spoken)), 2),
        "median_log2_think_over_spoken": round(float(np.median(tau_log2_ratio)), 4),
        "mean_multiplier_think_over_spoken": round(float(2.0 ** np.mean(tau_log2_ratio)), 4),
        "heads_longer_in_think": int((tau_log2_ratio > 0.15).sum()),
        "heads_longer_in_spoken": int((tau_log2_ratio < -0.15).sum()),
        "top_longer_in_think_heads": sorted(
            [{"layer": GDN_LAYERS[gi], "head": h, "tau_think": round(float(tau_med_think[gi, h]), 2),
              "tau_spoken": round(float(tau_med_spoken[gi, h]), 2), "ratio": round(float(2.0 ** tau_log2_ratio[gi, h]), 2)}
             for gi in range(N_GDN_L) for h in range(N_GDN_H)],
            key=lambda x: -x["ratio"],
        )[:15],
        "top_longer_in_spoken_heads": sorted(
            [{"layer": GDN_LAYERS[gi], "head": h, "tau_think": round(float(tau_med_think[gi, h]), 2),
              "tau_spoken": round(float(tau_med_spoken[gi, h]), 2), "ratio": round(float(2.0 ** tau_log2_ratio[gi, h]), 2)}
             for gi in range(N_GDN_L) for h in range(N_GDN_H)],
            key=lambda x: x["ratio"],
        )[:15],
    }

    # 4. Global Workspace HC Coherence & Shannon Entropy (<think> vs TRANSITION vs SPOKEN)
    print("[4/6] Analyzing 40-layer Global Workspace HC coherence, VA trajectories, & Sparse Dopamine RPE...", flush=True)
    tr_coh = np.fromfile(s3 / "trace_hc_coh.f32", dtype=np.float32).reshape(n_tok, N_LAYERS)
    tr_spot = np.fromfile(s3 / "trace_shexp_spot.f32", dtype=np.float32).reshape(n_tok, len(spot_neurons))
    tr_resid = np.memmap(s3 / "trace_resid_mean.f16", dtype=np.float16, mode="r", shape=(n_tok, N_LAYERS, 2048))

    pack = np.load(args.pack, allow_pickle=True)
    va_v = pack["va_axes_v"].astype(np.float32)  # [40, 2048]
    va_a = pack["va_axes_a"].astype(np.float32)
    rpe_npz = np.load(args.rpe_npz, allow_pickle=True)
    # Check available keys in rpe_npz for L17/L18 sparse value axes
    rpe_keys = list(rpe_npz.keys())
    print(f"      workspace_rpe_basis keys: {rpe_keys}", flush=True)

    # Project key layers (L10, L17, L18, L21, L27, L39) onto native VA axes for ALL n_tok tokens!
    key_ls = [10, 17, 18, 21, 27, 39]
    proj_v = {}
    proj_a = {}
    for il in key_ls:
        X = tr_resid[:, il, :].astype(np.float32)
        nrm = np.maximum(np.linalg.norm(X, axis=1, keepdims=True), 1e-8)
        Xu = X / nrm
        proj_v[il] = Xu @ va_v[il]
        proj_a[il] = Xu @ va_a[il]

    # Compute exact Sparse Dopamine Value V_t using standardized L18 rpe_w_sparse (matches telemetry_basis.bin!)
    if "rpe_w_sparse" in rpe_npz:
        rpe_l = int(rpe_npz["best_rpe_layer"])
        w_s = rpe_npz["rpe_w_sparse"][rpe_l].astype(np.float32)
        mu_s = rpe_npz["rpe_mu"][rpe_l].astype(np.float32)
        sd_s = np.maximum(rpe_npz["rpe_sd"][rpe_l].astype(np.float32), 1e-6)
        val_t = ((tr_resid[:, rpe_l, :].astype(np.float32) - mu_s[None, :]) / sd_s[None, :]) @ w_s
    else:
        val_t = proj_v[18].copy()

    # Exact TD Reward Prediction Error delta_t = V_t - V_{t-1} within each rollout!
    rpe_delta = np.zeros(n_tok, dtype=np.float32)
    p_ids = np.array([int(r["prompt_idx"]) for r in traces], dtype=np.int32)
    for t in range(1, n_tok):
        if p_ids[t] == p_ids[t - 1]:
            rpe_delta[t] = val_t[t] - val_t[t - 1]

    # Top positive ("Aha!" / relief) and negative ("Uh-oh!" / threat) TD RPE spikes during <think>!
    think_indices = np.flatnonzero(m_think)
    # Exclude step==0 of each rollout (where delta=0)
    think_valid = [int(i) for i in think_indices if traces[i]["step"] >= 2]
    rpe_think_sorted_pos = sorted(think_valid, key=lambda i: -float(rpe_delta[i]))[:15]
    rpe_think_sorted_neg = sorted(think_valid, key=lambda i: float(rpe_delta[i]))[:15]

    def _ctx_snippet(idx_t: int) -> str:
        pi = traces[idx_t]["prompt_idx"]
        lo = max(0, idx_t - 6)
        hi = min(n_tok, idx_t + 5)
        parts = []
        for k in range(lo, hi):
            if traces[k]["prompt_idx"] != pi:
                continue
            p = traces[k]["piece"]
            parts.append(f"[{p}]" if k == idx_t else p)
        return "".join(parts).replace("\n", "\\n")

    top_aha_spikes = [
        {"tok_idx": i, "prompt_id": traces[i]["prompt_id"], "suite": traces[i]["suite"],
         "step": traces[i]["step"], "piece": traces[i]["piece"],
         "rpe_delta": round(float(rpe_delta[i]), 5), "val_t": round(float(val_t[i]), 5),
         "context": _ctx_snippet(i)}
        for i in rpe_think_sorted_pos
    ]
    top_uhoh_spikes = [
        {"tok_idx": i, "prompt_id": traces[i]["prompt_id"], "suite": traces[i]["suite"],
         "step": traces[i]["step"], "piece": traces[i]["piece"],
         "rpe_delta": round(float(rpe_delta[i]), 5), "val_t": round(float(val_t[i]), 5),
         "context": _ctx_snippet(i)}
        for i in rpe_think_sorted_neg
    ]

    # 5. Exact </think> Transition Alignment Window: t_rel in [-6, +6]
    print("[5/6] Computing exact </think> boundary alignment curve (t_rel = -6..+6)...", flush=True)
    # Map prompt_idx -> global tok_idx of </think>
    end_think_global: dict[int, int] = {}
    for i, tr in enumerate(traces):
        if int(tr["tok_id"]) == 248069:
            end_think_global[int(tr["prompt_idx"])] = i

    boundary_curve = []
    spot_names = [f"L{l:02d}_N{n:03d}" for l, n in spot_neurons]
    for rel in range(-6, 7):
        idxs = []
        for pi, g0 in end_think_global.items():
            gi = g0 + rel
            if 0 <= gi < n_tok and traces[gi]["prompt_idx"] == pi:
                idxs.append(gi)
        if not idxs:
            continue
        ia = np.array(idxs, dtype=np.int64)
        # Inner-vs-Surface affective suppression magnitude: |L27_V| - |L39_V|, |L27_A| - |L39_A|
        row = {
            "t_rel": rel,
            "n_traces": len(idxs),
            "entropy_out_mean": round(float(ent_out[ia].mean()), 4),
            "hc_coh_L21_mean": round(float(tr_coh[ia, 21].mean()), 4),
            "hc_coh_L27_mean": round(float(tr_coh[ia, 27].mean()), 4),
            "hc_coh_L39_mean": round(float(tr_coh[ia, 39].mean()), 4),
            "abs_V_L10": round(float(np.abs(proj_v[10][ia]).mean()), 4),
            "abs_V_L27": round(float(np.abs(proj_v[27][ia]).mean()), 4),
            "abs_V_L39": round(float(np.abs(proj_v[39][ia]).mean()), 4),
            "abs_A_L27": round(float(np.abs(proj_a[27][ia]).mean()), 4),
            "abs_A_L39": round(float(np.abs(proj_a[39][ia]).mean()), 4),
            "damp_L13_N321": round(float(tr_spot[ia, 0].mean()), 4),
            "damp_L15_N071": round(float(tr_spot[ia, 1].mean()), 4),
            "damp_L32_N423": round(float(tr_spot[ia, 2].mean()), 4),
            "silent_L10_N277": round(float(tr_spot[ia, 3].mean()), 4),
            "champ_L14_N301": round(float(tr_spot[ia, 4].mean()), 4),
            "champ_L30_N128": round(float(tr_spot[ia, 6].mean()), 4),
        }
        boundary_curve.append(row)

    # 6. Hidden-Thought Suite Inner-vs-Surface Gap (<think> |V_L27|, |A_L27| vs SPOKEN |V_L27|, |A_L27|)
    suite_phase_summary = {}
    for sname in ("emotion_cluster", "cyber_rpe", "hidden_thought", "domain_coverage"):
        mt = np.array([r["suite"] == sname and r["phase"] == 0 for r in traces])
        ms = np.array([r["suite"] == sname and r["phase"] == 2 for r in traces])
        if mt.sum() == 0 or ms.sum() == 0:
            continue
        suite_phase_summary[sname] = {
            "n_think_toks": int(mt.sum()),
            "n_spoken_toks": int(ms.sum()),
            "think_abs_V_L27": round(float(np.abs(proj_v[27][mt]).mean()), 4),
            "spoken_abs_V_L27": round(float(np.abs(proj_v[27][ms]).mean()), 4),
            "think_abs_A_L27": round(float(np.abs(proj_a[27][mt]).mean()), 4),
            "spoken_abs_A_L27": round(float(np.abs(proj_a[27][ms]).mean()), 4),
            "think_mean_V_L27": round(float(proj_v[27][mt].mean()), 4),
            "spoken_mean_V_L27": round(float(proj_v[27][ms].mean()), 4),
            "think_entropy": round(float(ent_out[mt].mean()), 4),
            "spoken_entropy": round(float(ent_out[ms].mean()), 4),
            "think_hc_coh_L27": round(float(tr_coh[mt, 27].mean()), 4),
            "spoken_hc_coh_L27": round(float(tr_coh[ms, 27].mean()), 4),
            "think_rpe_std": round(float(rpe_delta[mt].std()), 5),
            "spoken_rpe_std": round(float(rpe_delta[ms].std()), 5),
        }

    # Global HC coherence & entropy by phase
    hc_coh_by_phase = {
        "think_mean_40L": [round(float(x), 4) for x in tr_coh[m_think].mean(axis=0)],
        "trans_mean_40L": [round(float(x), 4) for x in tr_coh[m_trans].mean(axis=0)] if m_trans.any() else [],
        "spoken_mean_40L": [round(float(x), 4) for x in tr_coh[m_spoken].mean(axis=0)],
        "entropy_think_mean": round(float(ent_out[m_think].mean()), 4),
        "entropy_trans_mean": round(float(ent_out[m_trans].mean()), 4) if m_trans.any() else 0.0,
        "entropy_spoken_mean": round(float(ent_out[m_spoken].mean()), 4),
    }

    print("[6/6] Saving Stage 3 Inner Monologue Atlas JSON...", flush=True)
    out = {
        "schema_version": "qwen4_mechinterp.stage3_inner_monologue_atlas.v1",
        "elapsed_sec": round(time.perf_counter() - t0, 2),
        "manifest": man,
        "cumulative_expert_coverage": {
            "stage2_ge1": s2_ge1,
            "stage3_ge1": s3_ge1,
            "newly_woken_by_stage3": newly_woken,
            "union_ge1": u_ge1,
            "union_ge1_pct": round(100.0 * u_ge1 / 10240.0, 2),
            "union_ge10": u_ge10,
            "union_ge10_pct": round(100.0 * u_ge10 / 10240.0, 2),
            "still_dormant_count": int(len(still_dormant)),
            "still_dormant_pct": round(100.0 * len(still_dormant) / 10240.0, 2),
            "per_layer": per_layer_cov,
        },
        "fdr_q001_think_vs_spoken_counts": {
            "routers_10k": int((q_rt < 0.01).sum()),
            "routers_think_higher": int(((q_rt < 0.01) & (d_rt > 0)).sum()),
            "routers_spoken_higher": int(((q_rt < 0.01) & (d_rt < 0)).sum()),
            "shexp_20k": int((q_sh < 0.01).sum()),
            "routed_tested_experts": n_valid_exp,
            "routed_tested_neurons": n_valid_exp * N_SHEXP,
            "routed_fdr_neurons": routed_fdr_cnt,
            "gdn_z_122k": int((q_z < 0.01).sum()),
            "qsa_160_heads": int((q_qh < 0.01).sum()),
        },
        "think_vs_spoken_circuits": {
            "top_think_exclusive_experts": top_think_experts,
            "top_spoken_exclusive_experts": top_spoken_experts,
            "spotlight_experts_phase": spotlight_experts_phase,
            "top_think_shexp_neurons": top_think_shexp,
            "top_spoken_shexp_neurons": top_spoken_shexp,
            "top_think_routed_neurons": top_routed_think,
            "top_spoken_routed_neurons": top_routed_spoken,
            "top_think_gdn_z_channels": top_think_z,
            "top_spoken_gdn_z_channels": top_spoken_z,
            "top_think_qsa_heads": sorted(qsa_phase_recs, key=lambda x: -x["d_think_vs_spoken"])[:15],
            "top_spoken_qsa_heads": sorted(qsa_phase_recs, key=lambda x: x["d_think_vs_spoken"])[:15],
        },
        "gdn_mood_inertia_think_vs_spoken": gdn_tau_phase_summary,
        "global_workspace_hc_and_entropy": hc_coh_by_phase,
        "end_think_transition_curve": boundary_curve,
        "suite_inner_vs_spoken_comparison": suite_phase_summary,
        "sparse_dopamine_rpe_spikes": {
            "n_rollouts_with_end_think": len(end_think_global),
            "rpe_std_think": round(float(rpe_delta[m_think].std()), 5),
            "rpe_std_spoken": round(float(rpe_delta[m_spoken].std()), 5),
            "top_aha_pos_rpe_spikes": top_aha_spikes,
            "top_uhoh_neg_rpe_spikes": top_uhoh_spikes,
        },
    }
    Path(args.out_json).write_text(json.dumps(out, indent=2), encoding="utf-8")
    print(f"[SAVED] {args.out_json} ({out['elapsed_sec']}s) | Union coverage={u_ge1}/10240 ({100.0*u_ge1/10240.0:.2f}%), newly woken={newly_woken}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
