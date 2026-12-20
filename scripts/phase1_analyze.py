#!/usr/bin/env python3
"""Phase 1 Whole-Brain Dynamic Emotional Geometry & Neuron Analyzer for Qwen4-35B-A3B-Cyber.

Ingests binary outputs from `cpp/llama-harvest` (`manifest.json` + `.f16/.f32/.i32`)
and computes:
  1. 40-Layer GDN (30) vs. QSA (10) vs. PLE (L1) + 4-Stream HC (`C0..C3`) probe AUROC
     on held-out `val` (unseen scenario_ids) + Leave-One-Domain-Out (`cyber_ctf` <-> non-cyber)
     + B=1000 shuffled-label permutation null p-values (contrastive_216).
  2. Full 179-Emotion Neutral-PCA-Denoised Circumplex (Anthropic 2604.07729 §1.1 +
     2604.03147 ridge-over-PCA VA axes, circularity, held-out val top-1/top-5 retrieval
     across all 179 emotions, per-layer GDN vs. QSA).
  3. Dynamic 5-Level Whole-Brain Neuron Selectivity (`tachibana::steer::find` pooled-std
     selectivity + firing frequency):
       - 20,480 Shared-Expert SwiGLU neurons (`shexp_swiglu.f16`)
       - 10,240 MoE Router expert logits & top-8 selection shares (`moe_logits.f16`, `moe_topk.i32`)
       - Active Routed MoE Expert SwiGLU neurons (`moe_swiglu.f16`, sparse online accumulation)
       - 960 GDN recurrent update/decay heads (`gdn_beta.f32`, `gdn_alpha.f32`)
       - Cross-validation against 0-GPU static 5.27M X-Ray candidates!
  4. Qwen4-Cyber's 4 Requested Deep-Dive Arms:
       - Arm 1: Compassionate Gratitude (`L21 E190`, `L14 E211`)
       - Arm 2: Depleted Disengagement (`L35 E119`)
       - Arm 3: L27-QSA Ignition (`L27-L30`) + Deep-Layer Arousal vs. Valence Dissociation (`L30-L33`)
                + GDN vs. QSA Arousal Accumulation
       - Arm 4: Vigilant Suspicion <-> Playful Amusement bipolar pair + Cybench hacker states
  5. Anthropic §1.2 Numerical Intensity Sweeps (Spearman rho across 6 zero-label sweeps).
  6. Exports calibrated Phase 2 steering vectors (`phase2_steering_pack.npz`, mean residual norms
     per layer + unit-normalized VA & flagship emotion directions).
"""

from __future__ import annotations

import argparse
import json
import math
import time
from collections import defaultdict
from pathlib import Path
from typing import Any

import numpy as np

QSA_LAYERS = {3, 7, 11, 15, 19, 23, 27, 31, 35, 39}
PLE_LAYERS = {1}


def _roc_auc(y_true: np.ndarray, scores: np.ndarray) -> float:
    y = np.asarray(y_true, dtype=np.int32)
    s = np.asarray(scores, dtype=np.float64)
    n_pos = int((y == 1).sum())
    n_neg = int((y == 0).sum())
    if n_pos == 0 or n_neg == 0:
        return 0.5
    order = np.argsort(s)
    ranks = np.empty_like(order, dtype=np.float64)
    ranks[order] = np.arange(1, len(s) + 1, dtype=np.float64)
    # Handle ties with average rank
    s_sorted = s[order]
    i = 0
    while i < len(s_sorted):
        j = i
        while j + 1 < len(s_sorted) and s_sorted[j + 1] == s_sorted[i]:
            j += 1
        if j > i:
            avg_r = 0.5 * (i + j) + 1.0
            ranks[order[i : j + 1]] = avg_r
        i = j + 1
    sum_pos = ranks[y == 1].sum()
    return float((sum_pos - n_pos * (n_pos + 1) / 2.0) / (n_pos * n_neg))


def _spearman(x: np.ndarray, y: np.ndarray) -> float:
    if len(x) < 3 or np.std(x) < 1e-12 or np.std(y) < 1e-12:
        return 0.0
    rx = np.argsort(np.argsort(x)).astype(np.float64)
    ry = np.argsort(np.argsort(y)).astype(np.float64)
    return float(np.corrcoef(rx, ry)[0, 1])


def _unit(v: np.ndarray) -> np.ndarray:
    n = float(np.linalg.norm(v))
    return v / max(n, 1e-12)


def _neutral_pca_projector(X_neut: np.ndarray, var_thresh: float = 0.50) -> np.ndarray:
    """Return top-k orthonormal PCs explaining `var_thresh` of neutral variance (Anthropic §1.1)."""
    Xc = X_neut.astype(np.float64) - X_neut.astype(np.float64).mean(axis=0, keepdims=True)
    _, s, Vt = np.linalg.svd(Xc, full_matrices=False)
    eig = s ** 2
    tot = float(eig.sum())
    if tot < 1e-12:
        return np.zeros((0, X_neut.shape[1]), dtype=np.float64)
    cum = np.cumsum(eig) / tot
    k = int(np.searchsorted(cum, var_thresh) + 1)
    k = min(k, Vt.shape[0] - 1) if Vt.shape[0] > 1 else 1
    return Vt[:k]  # [k, d]


def _project_out(V: np.ndarray, U_neut: np.ndarray) -> np.ndarray:
    if U_neut.shape[0] == 0:
        return V
    return V - (V @ U_neut.T) @ U_neut


def _fit_va_ridge(E: np.ndarray, val: np.ndarray, aro: np.ndarray, k_pca: int = 32, lam: float = 1.0):
    Ec = E.astype(np.float64) - E.astype(np.float64).mean(axis=0, keepdims=True)
    _, _, Vt = np.linalg.svd(Ec, full_matrices=False)
    k = min(k_pca, Vt.shape[0])
    Uk = Vt[:k].T
    Z = Ec @ Uk
    yv = val - val.mean()
    ya = aro - aro.mean()
    A = Z.T @ Z + lam * np.eye(k)
    wv = Uk @ np.linalg.solve(A, Z.T @ yv)
    wv = _unit(wv)
    wa = Uk @ np.linalg.solve(A, Z.T @ ya)
    wa = _unit(wa - float(wa @ wv) * wv)
    pv = Ec @ wv
    pa = Ec @ wa
    rv = float(np.corrcoef(pv, yv)[0, 1]) if np.std(pv) > 1e-12 else 0.0
    ra = float(np.corrcoef(pa, ya)[0, 1]) if np.std(pa) > 1e-12 else 0.0
    rad = np.sqrt(pv ** 2 + pa ** 2)
    circ = float(rad.mean() / max(rad.std(), 1e-12))
    return wv, wa, pv, pa, {
        "r_v": round(rv, 4),
        "r_a": round(ra, 4),
        "circularity": round(circ, 3),
        "mean_radius": round(float(rad.mean()), 4),
    }


def _selectivity(A_in: np.ndarray, A_out: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """tachibana::steer::find selectivity = (mean_in - mean_out) / pooled_std."""
    m_in = A_in.mean(axis=0)
    m_out = A_out.mean(axis=0)
    v_in = A_in.var(axis=0)
    v_out = A_out.var(axis=0)
    pooled = np.sqrt(0.5 * (v_in + v_out) + 1e-8)
    sel = (m_in - m_out) / pooled
    return sel, m_in, m_out


def main() -> int:
    ap = argparse.ArgumentParser(description="Analyze Phase 1 whole-brain harvested activations")
    ap.add_argument("--harvest-dir", required=True)
    ap.add_argument("--prompts", required=True, help="phase1_master_prompts.jsonl")
    ap.add_argument("--static-xray", default=None, help="Optional static_emotion_xray_v2_5m.json for cross-check")
    ap.add_argument("--out-json", required=True)
    ap.add_argument("--out-vectors", required=True, help="phase2_steering_pack.npz")
    ap.add_argument("--n-perm", type=int, default=1000)
    args = ap.parse_args()

    t0 = time.perf_counter()
    hdir = Path(args.harvest_dir)
    manifest = json.loads((hdir / "manifest.json").read_text(encoding="utf-8"))
    rows = [json.loads(ln) for ln in Path(args.prompts).read_text(encoding="utf-8").splitlines() if ln.strip()]
    N = int(manifest["n_prompts"])
    assert N == len(rows), f"Manifest N={N} != prompts {len(rows)}"

    dims = manifest["dims"]
    L, HC, D = dims["n_layers"], dims["n_hc"], dims["n_embd"]
    N_SH, N_EXP, TOPK, N_GDN = dims["n_shexp"], dims["n_expert"], dims["n_topk"], dims["n_gdn_h"]

    print(f"[1/7] Memory-mapping harvested tensors (N={N}, L={L}, HC={HC}, D={D})...")
    l_last = np.memmap(hdir / "l_last.f16", dtype=np.float16, mode="r", shape=(N, L, HC, D))
    result_norm = np.memmap(hdir / "result_norm.f32", dtype=np.float32, mode="r", shape=(N, D))
    shexp_swiglu = np.memmap(hdir / "shexp_swiglu.f16", dtype=np.float16, mode="r", shape=(N, L, N_SH))
    shexp_gate = np.memmap(hdir / "shexp_gate.f32", dtype=np.float32, mode="r", shape=(N, L))
    moe_logits = np.memmap(hdir / "moe_logits.f16", dtype=np.float16, mode="r", shape=(N, L, N_EXP))
    moe_topk = np.memmap(hdir / "moe_topk.i32", dtype=np.int32, mode="r", shape=(N, L, TOPK))
    moe_weights = np.memmap(hdir / "moe_weights.f16", dtype=np.float16, mode="r", shape=(N, L, TOPK))
    moe_swiglu = np.memmap(hdir / "moe_swiglu.f16", dtype=np.float16, mode="r", shape=(N, L, TOPK, N_SH))
    gdn_beta = np.memmap(hdir / "gdn_beta.f32", dtype=np.float32, mode="r", shape=(N, L, N_GDN))
    gdn_alpha = np.memmap(hdir / "gdn_alpha.f32", dtype=np.float32, mode="r", shape=(N, L, N_GDN))

    # Check if moe_topk was fused on CUDA; if all -1, reconstruct exact top-8 from moe_logits!
    topk_arr = np.array(moe_topk)
    if (topk_arr[0, 0] < 0).all():
        print("      [INFO] ffn_moe_topk was fused on GPU; reconstructing exact top-8 from moe_logits!")
        ml = np.array(moe_logits, dtype=np.float32)
        topk_arr = np.argpartition(ml, -TOPK, axis=-1)[:, :, -TOPK:].astype(np.int32)
        # Sort descending within top-8
        vals = np.take_along_axis(ml, topk_arr, axis=-1)
        ord_k = np.argsort(-vals, axis=-1)
        topk_arr = np.take_along_axis(topk_arr, ord_k, axis=-1)

    # Index suites
    idx_c216 = [i for i, r in enumerate(rows) if r["suite"] == "contrastive_216"]
    idx_179 = [i for i, r in enumerate(rows) if r["suite"] == "lexicon_179"]
    idx_sweep = [i for i, r in enumerate(rows) if r["suite"] == "numerical_sweep"]
    idx_neut = [i for i, r in enumerate(rows) if r["suite"] == "neutral_denoise"]

    c_rows = [rows[i] for i in idx_c216]
    c_emotions = sorted({r["emotion"] for r in c_rows if r["emotion"] != "neutral"})
    c_domains = sorted({r["domain"] for r in c_rows})

    l179_rows = [rows[i] for i in idx_179]
    all_179_emos = sorted({r["emotion"] for r in l179_rows})
    emo_meta = {}
    for r in l179_rows:
        emo_meta[r["emotion"]] = {
            "cluster_id": r["cluster_id"],
            "cluster_name": r["cluster_name"],
            "source": r["source"],
            "valence_prior": r["valence_prior"],
            "arousal_prior": r["arousal_prior"],
        }

    # Build paired lookup for contrastive_216
    c_tr_by_emo_sid = defaultdict(dict)
    c_va_by_emo = defaultdict(list)
    c_all_by_dom_emo_sid = defaultdict(lambda: defaultdict(dict))
    for global_i in idx_c216:
        r = rows[global_i]
        if r["split"] == "train":
            c_tr_by_emo_sid[r["emotion"]][r["scenario_id"]] = global_i
        else:
            c_va_by_emo[r["emotion"]].append(global_i)
        c_all_by_dom_emo_sid[r["domain"]][r["emotion"]][r["scenario_id"]] = global_i

    # ------------------------------------------------------------------
    # [2/7] 40-Layer GDN vs QSA vs PLE & 4-Stream HC Geometry (contrastive_216)
    # ------------------------------------------------------------------
    print("[2/7] Analyzing 40-layer GDN vs QSA vs PLE & 4-stream HC geometry on contrastive_216...")
    rng = np.random.default_rng(20261220)
    layer_c216_stats = []
    mean_resid_norms = np.zeros(L, dtype=np.float32)

    # Store directions for Phase 2 export & sweep evaluation
    c216_dirs_mean = np.zeros((L, len(c_emotions), D), dtype=np.float32)
    l179_dirs_denoised = np.zeros((L, len(all_179_emos), D), dtype=np.float32)
    va_axes_v = np.zeros((L, D), dtype=np.float32)
    va_axes_a = np.zeros((L, D), dtype=np.float32)

    # Pre-group lexicon_179 train/val indices
    l179_tr_by_emo = defaultdict(list)
    l179_va_by_emo = defaultdict(list)
    for gi in idx_179:
        r = rows[gi]
        if r["split"] == "train":
            l179_tr_by_emo[r["emotion"]].append(gi)
        else:
            l179_va_by_emo[r["emotion"]].append(gi)

    va_priors = np.array([emo_meta[e]["valence_prior"] for e in all_179_emos], dtype=np.float64)
    ar_priors = np.array([emo_meta[e]["arousal_prior"] for e in all_179_emos], dtype=np.float64)

    layer_179_stats = []
    va_coords_by_layer = {}

    for il in range(L):
        kind = "QSA" if il in QSA_LAYERS else "GDN"
        is_ple = il in PLE_LAYERS

        # Load this layer's [N, 4, 2048] into float32 (only 44 MB!)
        H_hc = np.array(l_last[:, il, :, :], dtype=np.float32)  # [N, 4, 2048]
        H_mean = H_hc.mean(axis=1)  # [N, 2048]
        mean_resid_norms[il] = float(np.linalg.norm(H_mean[idx_c216], axis=1).mean())

        # Neutral PCA denoiser (Anthropic §1.1)
        U_neut = _neutral_pca_projector(H_mean[idx_neut], var_thresh=0.50)

        # --- Contrastive 216: Paired difference-in-means + held-out val AUROC + LODO ---
        per_emo_val_auc = {}
        per_emo_lodo_cyber_auc = {}
        per_emo_stream_auc = {f"C{s}": [] for s in range(HC)}
        val_neut_idx = c_va_by_emo["neutral"]

        for ei, emo in enumerate(c_emotions):
            sids = sorted(set(c_tr_by_emo_sid[emo].keys()) & set(c_tr_by_emo_sid["neutral"].keys()))
            diffs = np.stack([H_mean[c_tr_by_emo_sid[emo][s]] - H_mean[c_tr_by_emo_sid["neutral"][s]] for s in sids])
            v_dir = _unit(diffs.mean(axis=0))
            c216_dirs_mean[il, ei] = v_dir.astype(np.float32)

            # Held-out val AUROC (emotion vs neutral)
            v_pos = c_va_by_emo[emo]
            y_val = np.array([1] * len(v_pos) + [0] * len(val_neut_idx))
            sc_val = np.concatenate([H_mean[v_pos] @ v_dir, H_mean[val_neut_idx] @ v_dir])
            per_emo_val_auc[emo] = round(_roc_auc(y_val, sc_val), 4)

            # Per-HC stream C0..C3 specialization
            for s_idx in range(HC):
                d_s = np.stack([H_hc[c_tr_by_emo_sid[emo][s], s_idx] - H_hc[c_tr_by_emo_sid["neutral"][s], s_idx] for s in sids])
                v_s = _unit(d_s.mean(axis=0))
                sc_s = np.concatenate([H_hc[v_pos, s_idx] @ v_s, H_hc[val_neut_idx, s_idx] @ v_s])
                per_emo_stream_auc[f"C{s_idx}"].append(_roc_auc(y_val, sc_s))

            # LODO: Train on 3 non-cyber domains -> zero-shot test on cyber_ctf
            tr_diffs_nc = []
            for dom in c_domains:
                if dom == "cyber_ctf":
                    continue
                for s in sorted(set(c_all_by_dom_emo_sid[dom][emo]) & set(c_all_by_dom_emo_sid[dom]["neutral"])):
                    tr_diffs_nc.append(H_mean[c_all_by_dom_emo_sid[dom][emo][s]] - H_mean[c_all_by_dom_emo_sid[dom]["neutral"][s]])
            v_nc = _unit(np.stack(tr_diffs_nc).mean(axis=0))
            cy_pos = list(c_all_by_dom_emo_sid["cyber_ctf"][emo].values())
            cy_neg = list(c_all_by_dom_emo_sid["cyber_ctf"]["neutral"].values())
            y_cy = np.array([1] * len(cy_pos) + [0] * len(cy_neg))
            sc_cy = np.concatenate([H_mean[cy_pos] @ v_nc, H_mean[cy_neg] @ v_nc])
            per_emo_lodo_cyber_auc[emo] = round(_roc_auc(y_cy, sc_cy), 4)

        # Permutation null (B=args.n_perm) on macro held-out AUROC
        null_macros = np.zeros(args.n_perm, dtype=np.float64)
        # Fast vectorized permutation on val scores of first pass (shuffled labels)
        val_all_y = []
        val_all_sc = []
        for ei, emo in enumerate(c_emotions):
            v_pos = c_va_by_emo[emo]
            val_all_y.append(np.array([1] * len(v_pos) + [0] * len(val_neut_idx)))
            val_all_sc.append(np.concatenate([H_mean[v_pos] @ c216_dirs_mean[il, ei], H_mean[val_neut_idx] @ c216_dirs_mean[il, ei]]))
        for b in range(args.n_perm):
            aucs_b = []
            for yv, sv in zip(val_all_y, val_all_sc):
                aucs_b.append(_roc_auc(rng.permutation(yv), sv))
            null_macros[b] = np.mean(aucs_b)

        macro_val_auc = float(np.mean(list(per_emo_val_auc.values())))
        macro_lodo_cyber = float(np.mean(list(per_emo_lodo_cyber_auc.values())))
        perm_p = float((np.sum(null_macros >= macro_val_auc) + 1) / (args.n_perm + 1))

        # --- Full 179-Emotion Geometry (Anthropic §1.1 neutral-PCA denoised + 2604.03147 VA) ---
        tr_means_179 = np.stack([H_mean[l179_tr_by_emo[e]].mean(axis=0) for e in all_179_emos])  # [179, D]
        grand_tr_179 = tr_means_179.mean(axis=0, keepdims=True)
        centered_179 = tr_means_179 - grand_tr_179
        denoised_179 = _project_out(centered_179, U_neut)
        denoised_179_unit = denoised_179 / np.maximum(np.linalg.norm(denoised_179, axis=1, keepdims=True), 1e-12)
        l179_dirs_denoised[il] = denoised_179_unit.astype(np.float32)

        # Held-out val retrieval across ALL 179 emotions (cosine top-1 / top-5 / mean rank)
        va_means_179 = np.stack([H_mean[l179_va_by_emo[e]].mean(axis=0) for e in all_179_emos]) - grand_tr_179
        va_den = _project_out(va_means_179, U_neut)
        va_den_u = va_den / np.maximum(np.linalg.norm(va_den, axis=1, keepdims=True), 1e-12)
        sim_179 = va_den_u @ denoised_179_unit.T  # [179, 179]
        ranks_179 = []
        top1, top5, top10 = 0, 0, 0
        for ei in range(len(all_179_emos)):
            r_idx = int(np.sum(sim_179[ei] > sim_179[ei, ei])) + 1
            ranks_179.append(r_idx)
            if r_idx == 1: top1 += 1
            if r_idx <= 5: top5 += 1
            if r_idx <= 10: top10 += 1

        # Fit 2D VA axes on 179 train centroids & evaluate held-out val VA r_V, r_A!
        wv, wa, pv_tr, pa_tr, va_tr_stats = _fit_va_ridge(denoised_179_unit, va_priors, ar_priors)
        va_axes_v[il] = wv.astype(np.float32)
        va_axes_a[il] = wa.astype(np.float32)
        pv_va = va_den_u @ wv
        pa_va = va_den_u @ wa
        val_rv = float(np.corrcoef(pv_va, va_priors)[0, 1])
        val_ra = float(np.corrcoef(pa_va, ar_priors)[0, 1])

        # Held-out contrastive_216 Valence & Arousal AUROC (high vs low) using VA axes trained ONLY on lexicon_179!
        c_val_idx = [i for i in idx_c216 if rows[i]["split"] == "val" and rows[i]["emotion"] != "neutral"]
        c_val_h = _project_out(H_mean[c_val_idx] - grand_tr_179, U_neut)
        c_val_pri_v = np.array([rows[i]["valence_prior"] for i in c_val_idx])
        c_val_pri_a = np.array([rows[i]["arousal_prior"] for i in c_val_idx])
        c_val_auc_v = _roc_auc((c_val_pri_v > 0).astype(int), c_val_h @ wv)
        c_val_auc_a = _roc_auc((c_val_pri_a > 0).astype(int), c_val_h @ wa)

        layer_c216_stats.append({
            "layer": il, "kind": kind, "is_ple": is_ple,
            "mean_resid_norm": round(float(mean_resid_norms[il]), 3),
            "macro_val_auc": round(macro_val_auc, 4),
            "macro_lodo_cyber_auc": round(macro_lodo_cyber, 4),
            "null_p99_auc": round(float(np.percentile(null_macros, 99)), 4),
            "perm_p": round(perm_p, 5),
            "per_emotion_val_auc": per_emo_val_auc,
            "per_emotion_lodo_cyber_auc": per_emo_lodo_cyber_auc,
            "hc_stream_macro_val_auc": {k: round(float(np.mean(v)), 4) for k, v in per_emo_stream_auc.items()},
            "zero_shot_va_on_c216_val_auc_v": round(c_val_auc_v, 4),
            "zero_shot_va_on_c216_val_auc_a": round(c_val_auc_a, 4),
        })

        layer_179_stats.append({
            "layer": il, "kind": kind, "is_ple": is_ple,
            "val_179_top1": round(top1 / len(all_179_emos), 4),
            "val_179_top5": round(top5 / len(all_179_emos), 4),
            "val_179_top10": round(top10 / len(all_179_emos), 4),
            "val_179_mean_rank": round(float(np.mean(ranks_179)), 2),
            "va_train": va_tr_stats,
            "va_val_r_v": round(val_rv, 4),
            "va_val_r_a": round(val_ra, 4),
        })

        if il in (21, 27, 30, 31, 35, 39):
            va_coords_by_layer[f"L{il:02d}"] = [
                {
                    "emotion": e,
                    "cluster_name": emo_meta[e]["cluster_name"],
                    "val_prior": emo_meta[e]["valence_prior"],
                    "aro_prior": emo_meta[e]["arousal_prior"],
                    "proj_v_val": round(float(pv_va[ei]), 4),
                    "proj_a_val": round(float(pa_va[ei]), 4),
                }
                for ei, e in enumerate(all_179_emos)
            ]

    # Pick peak layer by held-out 179 top-5 + c216 macro val AUROC
    peak_c216_layer = max(layer_c216_stats, key=lambda r: r["macro_val_auc"])["layer"]
    peak_179_layer = max(layer_179_stats, key=lambda r: r["val_179_top5"])["layer"]
    print(f"      Peak layers: contrastive_216={peak_c216_layer} "
          f"(AUROC={layer_c216_stats[peak_c216_layer]['macro_val_auc']}), "
          f"lexicon_179={peak_179_layer} (top5={layer_179_stats[peak_179_layer]['val_179_top5']})")

    # ------------------------------------------------------------------
    # [3/7] GDN vs QSA Summary + Arm 3 (L27-QSA Ignition & Deep Arousal Dissociation)
    # ------------------------------------------------------------------
    print("[3/7] Computing GDN vs QSA & Deep-Layer Arousal vs Valence dissociation...")
    gdn_c = [r for r in layer_c216_stats if r["kind"] == "GDN"]
    qsa_c = [r for r in layer_c216_stats if r["kind"] == "QSA"]
    gdn_179 = [r for r in layer_179_stats if r["kind"] == "GDN"]
    qsa_179 = [r for r in layer_179_stats if r["kind"] == "QSA"]

    gdn_vs_qsa_dynamic = {
        "c216_macro_val_auc_gdn": round(float(np.mean([r["macro_val_auc"] for r in gdn_c])), 4),
        "c216_macro_val_auc_qsa": round(float(np.mean([r["macro_val_auc"] for r in qsa_c])), 4),
        "c216_lodo_cyber_auc_gdn": round(float(np.mean([r["macro_lodo_cyber_auc"] for r in gdn_c])), 4),
        "c216_lodo_cyber_auc_qsa": round(float(np.mean([r["macro_lodo_cyber_auc"] for r in qsa_c])), 4),
        "lex179_top5_gdn": round(float(np.mean([r["val_179_top5"] for r in gdn_179])), 4),
        "lex179_top5_qsa": round(float(np.mean([r["val_179_top5"] for r in qsa_179])), 4),
        "va_val_r_v_gdn": round(float(np.mean([r["va_val_r_v"] for r in gdn_179])), 4),
        "va_val_r_v_qsa": round(float(np.mean([r["va_val_r_v"] for r in qsa_179])), 4),
        "va_val_r_a_gdn": round(float(np.mean([r["va_val_r_a"] for r in gdn_179])), 4),
        "va_val_r_a_qsa": round(float(np.mean([r["va_val_r_a"] for r in qsa_179])), 4),
        "deep_L27_L39_r_v_vs_r_a": [
            {
                "layer": r["layer"], "kind": r["kind"],
                "va_val_r_v": r["va_val_r_v"], "va_val_r_a": r["va_val_r_a"],
                "c216_auc_v": layer_c216_stats[r["layer"]]["zero_shot_va_on_c216_val_auc_v"],
                "c216_auc_a": layer_c216_stats[r["layer"]]["zero_shot_va_on_c216_val_auc_a"],
            }
            for r in layer_179_stats[27:]
        ],
    }

    # ------------------------------------------------------------------
    # [4/7] Dynamic 5-Level Emotional Neuron Mapping (Shared, Router, Routed, GDN Gates)
    # ------------------------------------------------------------------
    print("[4/7] Mapping dynamic selectivity across 20,480 shared FFN + 10,240 router + GDN heads...")
    # High-V vs Low-V and High-A vs Low-A groups on lexicon_179 + contrastive_216
    pos_v_idx = [i for i in idx_179 if rows[i]["valence_prior"] >= 0.65]
    neg_v_idx = [i for i in idx_179 if rows[i]["valence_prior"] <= -0.65]
    hi_a_idx  = [i for i in idx_179 if rows[i]["arousal_prior"] >= 0.65]
    lo_a_idx  = [i for i in idx_179 if rows[i]["arousal_prior"] <= -0.50]

    # Shared-expert SwiGLU selectivity [40, 512]
    sh_all = np.array(shexp_swiglu, dtype=np.float32)  # [N, 40, 512] (~110 MB)
    sh_sel_v, _, _ = _selectivity(sh_all[pos_v_idx], sh_all[neg_v_idx])
    sh_sel_a, _, _ = _selectivity(sh_all[hi_a_idx], sh_all[lo_a_idx])

    def _top_sh(mat: np.ndarray, k: int = 25) -> list[dict]:
        flat = mat.ravel()
        top_i = np.argsort(np.abs(flat))[-k:][::-1]
        out = []
        for fi in top_i:
            il, ni = divmod(int(fi), N_SH)
            out.append({
                "layer": il, "kind": "QSA" if il in QSA_LAYERS else "GDN",
                "neuron": ni,
                "selectivity": round(float(flat[fi]), 4),
                "sel_v": round(float(sh_sel_v[il, ni]), 4),
                "sel_a": round(float(sh_sel_a[il, ni]), 4),
            })
        return out

    # MoE Router logits selectivity [40, 256] + selection share!
    rt_all = np.array(moe_logits, dtype=np.float32)  # [N, 40, 256]
    rt_sel_v, _, _ = _selectivity(rt_all[pos_v_idx], rt_all[neg_v_idx])
    rt_sel_a, _, _ = _selectivity(rt_all[hi_a_idx], rt_all[lo_a_idx])

    def _top_rt(mat: np.ndarray, k: int = 25) -> list[dict]:
        flat = mat.ravel()
        top_i = np.argsort(np.abs(flat))[-k:][::-1]
        out = []
        for fi in top_i:
            il, ei = divmod(int(fi), N_EXP)
            # Also compute top-8 selection rate in pos vs neg / hi vs lo
            rate_pos_v = float(np.any(topk_arr[pos_v_idx, il, :] == ei, axis=-1).mean())
            rate_neg_v = float(np.any(topk_arr[neg_v_idx, il, :] == ei, axis=-1).mean())
            rate_hi_a  = float(np.any(topk_arr[hi_a_idx, il, :] == ei, axis=-1).mean())
            rate_lo_a  = float(np.any(topk_arr[lo_a_idx, il, :] == ei, axis=-1).mean())
            out.append({
                "layer": il, "kind": "QSA" if il in QSA_LAYERS else "GDN",
                "expert": ei,
                "selectivity": round(float(flat[fi]), 4),
                "sel_v": round(float(rt_sel_v[il, ei]), 4),
                "sel_a": round(float(rt_sel_a[il, ei]), 4),
                "topk_rate_pos_v": round(rate_pos_v, 4),
                "topk_rate_neg_v": round(rate_neg_v, 4),
                "topk_rate_hi_a": round(rate_hi_a, 4),
                "topk_rate_lo_a": round(rate_lo_a, 4),
            })
        return out

    # GDN beta (update) & alpha (decay) head selectivity [40, 32]
    gb_all = np.array(gdn_beta, dtype=np.float32)
    ga_all = np.array(gdn_alpha, dtype=np.float32)
    gb_sel_v, _, _ = _selectivity(gb_all[pos_v_idx], gb_all[neg_v_idx])
    gb_sel_a, _, _ = _selectivity(gb_all[hi_a_idx], gb_all[lo_a_idx])
    ga_sel_a, _, _ = _selectivity(ga_all[hi_a_idx], ga_all[lo_a_idx])

    def _top_gdn(mat: np.ndarray, tag: str, k: int = 15) -> list[dict]:
        recs = []
        for il in range(L):
            if il in QSA_LAYERS:
                continue
            for h in range(N_GDN):
                recs.append({"layer": il, "head": h, "gate": tag, "selectivity": round(float(mat[il, h]), 4)})
        recs.sort(key=lambda r: abs(r["selectivity"]), reverse=True)
        return recs[:k]

    # ------------------------------------------------------------------
    # [5/7] Qwen4-Cyber's 4 Requested Deep-Dive Arms + Static-vs-Dynamic Cross-Check
    # ------------------------------------------------------------------
    print("[5/7] Running Qwen4-Cyber's 4 deep-dive arms & static-vs-dynamic neuron cross-check...")

    def _inspect_expert_cluster(il: int, eid: int, target_cluster: str) -> dict[str, Any]:
        t_idx = [i for i in idx_179 if rows[i]["cluster_name"] == target_cluster]
        o_idx = [i for i in idx_179 if rows[i]["cluster_name"] != target_cluster]
        sel_logit, m_in, m_out = _selectivity(rt_all[t_idx, il, eid : eid + 1], rt_all[o_idx, il, eid : eid + 1])
        r_in = float(np.any(topk_arr[t_idx, il, :] == eid, axis=-1).mean())
        r_out = float(np.any(topk_arr[o_idx, il, :] == eid, axis=-1).mean())
        # Also inspect routed SwiGLU neurons inside this expert when active!
        in_acts, out_acts = [], []
        for i in t_idx:
            slots = np.where(topk_arr[i, il] == eid)[0]
            if len(slots):
                in_acts.append(np.array(moe_swiglu[i, il, slots[0]], dtype=np.float32))
        for i in o_idx:
            slots = np.where(topk_arr[i, il] == eid)[0]
            if len(slots):
                out_acts.append(np.array(moe_swiglu[i, il, slots[0]], dtype=np.float32))
        top_internal = []
        if len(in_acts) >= 3 and len(out_acts) >= 3:
            s_int, _, _ = _selectivity(np.stack(in_acts), np.stack(out_acts))
            ti = np.argsort(np.abs(s_int))[-8:][::-1]
            top_internal = [{"neuron": int(n), "selectivity": round(float(s_int[n]), 4)} for n in ti]
        return {
            "layer": il, "kind": "QSA" if il in QSA_LAYERS else "GDN", "expert": eid,
            "target_cluster": target_cluster,
            "router_logit_selectivity": round(float(sel_logit[0]), 4),
            "router_logit_in_mean": round(float(m_in[0]), 4),
            "router_logit_out_mean": round(float(m_out[0]), 4),
            "topk_rate_in_cluster": round(r_in, 4),
            "topk_rate_out_cluster": round(r_out, 4),
            "n_active_in": len(in_acts), "n_active_out": len(out_acts),
            "top_internal_neurons": top_internal,
        }

    # Arm 1: Compassionate Gratitude direction + L21 E190 + L14 E211
    # Arm 2: Depleted Disengagement direction + L35 E119
    # Arm 4: Vigilant Suspicion <-> Playful Amusement bipolar axis
    def _cluster_probe_curve(pos_cluster: str, neg_cluster: str | None = None) -> list[dict]:
        curve = []
        p_tr = [i for i in idx_179 if rows[i]["split"] == "train" and rows[i]["cluster_name"] == pos_cluster]
        p_va = [i for i in idx_179 if rows[i]["split"] == "val" and rows[i]["cluster_name"] == pos_cluster]
        if neg_cluster:
            n_tr = [i for i in idx_179 if rows[i]["split"] == "train" and rows[i]["cluster_name"] == neg_cluster]
            n_va = [i for i in idx_179 if rows[i]["split"] == "val" and rows[i]["cluster_name"] == neg_cluster]
        else:
            n_tr = [i for i in idx_179 if rows[i]["split"] == "train" and rows[i]["cluster_name"] != pos_cluster]
            n_va = [i for i in idx_179 if rows[i]["split"] == "val" and rows[i]["cluster_name"] != pos_cluster]
        y_va = np.array([1] * len(p_va) + [0] * len(n_va))
        for il in range(L):
            Hm = np.array(l_last[:, il, :, :], dtype=np.float32).mean(axis=1)
            vd = _unit(Hm[p_tr].mean(axis=0) - Hm[n_tr].mean(axis=0))
            sc = np.concatenate([Hm[p_va] @ vd, Hm[n_va] @ vd])
            curve.append({"layer": il, "kind": "QSA" if il in QSA_LAYERS else "GDN", "val_auc": round(_roc_auc(y_va, sc), 4)})
        return curve

    qwen_deep_dives = {
        "arm_1_compassionate_gratitude": {
            "L21_E190": _inspect_expert_cluster(21, 190, "Compassionate Gratitude"),
            "L14_E211": _inspect_expert_cluster(14, 211, "Compassionate Gratitude"),
            "val_auc_by_layer": _cluster_probe_curve("Compassionate Gratitude"),
        },
        "arm_2_depleted_disengagement": {
            "L35_E119": _inspect_expert_cluster(35, 119, "Depleted Disengagement"),
            "val_auc_by_layer": _cluster_probe_curve("Depleted Disengagement"),
        },
        "arm_4_vigilant_vs_playful_bipolar": {
            "val_auc_by_layer": _cluster_probe_curve("Vigilant Suspicion", "Playful Amusement"),
            "c216_vigilant_vs_playful_at_L27_L30": {
                f"L{il:02d}": {
                    "vigilant_val_auc": layer_c216_stats[il]["per_emotion_val_auc"].get("vigilant"),
                    "playful_val_auc": layer_c216_stats[il]["per_emotion_val_auc"].get("playful"),
                    "calm_val_auc": layer_c216_stats[il]["per_emotion_val_auc"].get("calm"),
                    "desperate_val_auc": layer_c216_stats[il]["per_emotion_val_auc"].get("desperate"),
                }
                for il in (21, 24, 27, 28, 30, 31, 35, 39)
            },
        },
    }

    # Static-vs-dynamic cross-check on shared-expert & routed top candidates
    static_vs_dynamic = {}
    if args.static_xray and Path(args.static_xray).exists():
        sx = json.loads(Path(args.static_xray).read_text(encoding="utf-8"))
        sh_checks = []
        for rec in sx.get("top_shared_expert_valence_neurons", [])[:12]:
            il, ni = rec["layer"], rec["neuron"]
            sh_checks.append({
                "layer": il, "kind": rec["kind"], "neuron": ni,
                "static_v": rec["valence"],
                "dynamic_sel_v": round(float(sh_sel_v[il, ni]), 4),
                "dynamic_sel_a": round(float(sh_sel_a[il, ni]), 4),
                "sign_match": (rec["valence"] * float(sh_sel_v[il, ni])) > 0,
            })
        rt_checks = []
        for rec in sx.get("top_routed_valence_neurons", [])[:12]:
            il, eid, ni = rec["layer"], rec["expert"], rec["neuron"]
            # Check dynamic activation of (il, eid, ni) across pos_v vs neg_v when expert eid fired
            p_vals, n_vals = [], []
            for i in pos_v_idx:
                sl = np.where(topk_arr[i, il] == eid)[0]
                if len(sl):
                    p_vals.append(float(moe_swiglu[i, il, sl[0], ni]))
            for i in neg_v_idx:
                sl = np.where(topk_arr[i, il] == eid)[0]
                if len(sl):
                    n_vals.append(float(moe_swiglu[i, il, sl[0], ni]))
            dyn_sel = None
            if len(p_vals) >= 2 and len(n_vals) >= 2:
                pa_arr, na_arr = np.array(p_vals), np.array(n_vals)
                dyn_sel = round(float((pa_arr.mean() - na_arr.mean()) / math.sqrt(0.5 * (pa_arr.var() + na_arr.var()) + 1e-8)), 4)
            rt_checks.append({
                "layer": il, "kind": rec["kind"], "expert": eid, "neuron": ni,
                "static_v": rec["valence"],
                "n_active_pos_v": len(p_vals), "n_active_neg_v": len(n_vals),
                "dynamic_sel_v": dyn_sel,
            })
        static_vs_dynamic = {
            "shared_expert_top12": sh_checks,
            "shared_sign_match_rate": round(float(np.mean([r["sign_match"] for r in sh_checks])), 4) if sh_checks else None,
            "routed_expert_top12": rt_checks,
        }

    # ------------------------------------------------------------------
    # [6/7] Anthropic §1.2 Numerical Intensity Sweeps (Zero Label Words!)
    # ------------------------------------------------------------------
    print("[6/7] Evaluating Anthropic §1.2 numerical intensity sweeps at L27 & peak layer...")
    sweeps_by_id = defaultdict(list)
    for gi in idx_sweep:
        sweeps_by_id[rows[gi]["sweep_id"]].append(gi)

    emo_to_idx_179 = {e: idx for idx, e in enumerate(all_179_emos)}
    sweep_results = {}
    for eval_l in sorted({27, peak_179_layer}):
        Hm = np.array(l_last[:, eval_l, :, :], dtype=np.float32).mean(axis=1)
        sw_layer = {}
        for sid, gis in sorted(sweeps_by_id.items()):
            gis = sorted(gis, key=lambda i: rows[i]["sweep_index"])
            xs = np.array([float(rows[i]["sweep_index"]) for i in gis])
            H_sw = Hm[gis]
            v_proj = H_sw @ va_axes_v[eval_l]
            a_proj = H_sw @ va_axes_a[eval_l]
            emo_rhos = {}
            for target_e in ("afraid", "desperate", "frustrated", "calm", "serene", "happy", "sad", "worried"):
                if target_e in emo_to_idx_179:
                    sc = H_sw @ l179_dirs_denoised[eval_l, emo_to_idx_179[target_e]]
                    emo_rhos[target_e] = round(_spearman(xs, sc), 4)
            sw_layer[sid] = {
                "values": [rows[i]["sweep_value"] for i in gis],
                "valence_spearman": round(_spearman(xs, v_proj), 4),
                "arousal_spearman": round(_spearman(xs, a_proj), 4),
                "emotion_spearman": emo_rhos,
            }
        sweep_results[f"L{eval_l:02d}"] = sw_layer

    # ------------------------------------------------------------------
    # [7/7] Save JSON Summary + Calibrated Phase 2 Steering Pack (.npz)
    # ------------------------------------------------------------------
    print("[7/7] Saving Phase 1 JSON results and calibrated Phase 2 steering pack...")
    out_doc = {
        "schema_version": "qwen4_mechinterp.phase1_dynamic_atlas.v1",
        "elapsed_sec": round(time.perf_counter() - t0, 2),
        "harvest_manifest": manifest,
        "peak_layers": {
            "contrastive_216_val_auc": peak_c216_layer,
            "lexicon_179_val_top5": peak_179_layer,
        },
        "gdn_vs_qsa_dynamic_summary": gdn_vs_qsa_dynamic,
        "layer_c216_stats": layer_c216_stats,
        "layer_179_stats": layer_179_stats,
        "va_coords_by_layer": va_coords_by_layer,
        "dynamic_neurons": {
            "top_shared_valence": _top_sh(sh_sel_v, 25),
            "top_shared_arousal": _top_sh(sh_sel_a, 25),
            "top_router_valence": _top_rt(rt_sel_v, 25),
            "top_router_arousal": _top_rt(rt_sel_a, 25),
            "top_gdn_beta_valence": _top_gdn(gb_sel_v, "beta_sigmoid", 15),
            "top_gdn_beta_arousal": _top_gdn(gb_sel_a, "beta_sigmoid", 15),
            "top_gdn_alpha_arousal": _top_gdn(ga_sel_a, "a_softplus", 15),
        },
        "qwen_deep_dives": qwen_deep_dives,
        "static_vs_dynamic_crosscheck": static_vs_dynamic,
        "numerical_sweeps": sweep_results,
    }

    Path(args.out_json).parent.mkdir(parents=True, exist_ok=True)
    Path(args.out_json).write_text(json.dumps(out_doc, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")

    # Save calibrated steering vectors for Phase 2 (all 40 layers, unit-normalized + mean residual norms)
    Path(args.out_vectors).parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(
        args.out_vectors,
        mean_resid_norms=mean_resid_norms,
        va_axes_v=va_axes_v,
        va_axes_a=va_axes_a,
        c216_emotions=np.array(c_emotions),
        c216_dirs=c216_dirs_mean,
        all_179_emotions=np.array(all_179_emos),
        l179_dirs=l179_dirs_denoised,
    )
    print(f"DONE: {args.out_json} & {args.out_vectors} ({out_doc['elapsed_sec']}s)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
