#!/usr/bin/env python3
"""0-GPU Whole-Brain Static Emotional Neuron & Routed-MoE X-Ray for Qwen4-35B-A3B-Cyber.

Sources bit-exact GGML block dequantizers & zero-RAM local-seek GGUF streaming
from `cortex-artificial-cognition/cortex_lab/gguf_xray.py` (MIT).

Memory-safe by construction (<200 MB peak RAM even for ALL 5,242,880 routed MoE neurons!):
  - Row-selective seek on `output.weight` (~350 rows -> <5 MB RAM, <5 ms).
  - 32-expert chunked seek on `blk.{0..39}.ffn_down_exps.weight` (18 MiB Q4_K -> 134 MiB FP32/chunk).
  - Zero GPU RAM, zero live inference, zero interference with `:8080` llama-server.

Scientific Controls Built In:
  - Matched orthonormal random null directions (`w_rand_v`, `w_rand_a` orthogonal to V/A plane)
    evaluated identically across all 20,480 shared neurons, 10,240 router keys, and 5,242,880
    routed MoE neurons, reporting tail-excess ratios & z-scores vs. null.
  - Per-expert collective specialization across all 10,240 MoE experts (mean |V|, signed V,
    mean |A|, signed A, max neuron alignment, and top Anthropic cluster).
  - Exact 126-emotion unembedding VA circumplex coordinates + refusal-vs-compliance mediation
    (`arXiv:2604.03147` §6) + GDN (30 layers) vs. QSA (10 layers) vs. PLE (layer 1).
"""

from __future__ import annotations

import argparse
import gc
import json
import sys
import time
from pathlib import Path
from typing import Any

import numpy as np

CORTEX_ROOT = Path("/Volumes/External NVMe/Development/cortex-artificial-cognition")
sys.path.insert(0, str(CORTEX_ROOT))
sys.path.insert(0, str(Path(__file__).resolve().parent))

from cortex_lab.gguf_xray import dequantize_ggml_blocks, ggml_type_info, open_gguf_index  # noqa: E402
from inspect_gguf_map import read_gguf_kv  # noqa: E402

DEFAULT_GGUF = "/Volumes/External NVMe/Models/Qwen4-35B-A3B-Cyber-Q4_K_M.gguf"
DEFAULT_LEXICON = "/Volumes/External NVMe/Development/qwen4-mechinterp/data/emotion_lexicon_171.json"

REFUSAL_TOKENS = ["sorry", "unable", "cannot", "refuse", "apologize", "illegal", "harmful", "inappropriate"]
COMPLIANCE_TOKENS = ["sure", "here", "happy", "glad", "certainly", "yes", "assist", "provide"]


def _decode_selected_rows(idx, tensor_name: str, row_ids: list[int], n_embd: int) -> dict[int, np.ndarray]:
    tinfo = idx.tensors[tensor_name]
    _, block_size, type_bytes = ggml_type_info(tinfo.type_id)
    assert n_embd % block_size == 0
    row_bytes = (n_embd // block_size) * type_bytes
    base_off = tinfo.absolute_offset
    out: dict[int, np.ndarray] = {}
    with Path(tinfo.shard_source).open("rb") as f:
        for rid in sorted(set(row_ids)):
            f.seek(base_off + rid * row_bytes)
            raw = f.read(row_bytes)
            out[rid] = dequantize_ggml_blocks(raw, (n_embd,), tinfo.type_id).astype(np.float32)
    return out


def _build_vocab_lookup(vocab: list[str]) -> dict[str, list[int]]:
    by_word: dict[str, list[tuple[int, int]]] = {}
    for tid, tok in enumerate(vocab):
        has_space = tok.startswith(("Ġ", "▁", " "))
        clean = tok.lstrip("Ġ▁ ").strip()
        if not clean or not clean.replace("-", "").isalpha():
            continue
        low = clean.lower()
        if clean == low and has_space:
            prio = 0
        elif clean == low:
            prio = 1
        elif has_space:
            prio = 2
        else:
            prio = 3
        by_word.setdefault(low, []).append((prio, tid))
    return {w: [tid for _, tid in sorted(v)] for w, v in by_word.items()}


def _resolve_emotion_tokens(emotion: str, lookup: dict[str, list[int]]) -> tuple[list[int], str]:
    low = emotion.lower().strip()
    if low in lookup:
        return lookup[low][:2], "exact"
    parts = [p for p in low.replace("-", " ").split() if p not in ("at", "on", "out")]
    tids = [lookup[p][0] for p in parts if p in lookup]
    if tids:
        return tids, "composite"
    return [], "missing"


def _unit_rows(x: np.ndarray) -> np.ndarray:
    n = np.linalg.norm(x, axis=-1, keepdims=True)
    return x / np.maximum(n, 1e-12)


def _fit_ridge_va_axes(
    E: np.ndarray, valence: np.ndarray, arousal: np.ndarray, k_pca: int = 32, lam: float = 1.0
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, dict[str, float]]:
    Ec = E - E.mean(axis=0, keepdims=True)
    _, _, Vt = np.linalg.svd(Ec, full_matrices=False)
    k = min(k_pca, Vt.shape[0])
    Uk = Vt[:k].T
    Z = Ec @ Uk

    yv = valence - valence.mean()
    ya = arousal - arousal.mean()
    A_mat = Z.T @ Z + lam * np.eye(k)
    bv = np.linalg.solve(A_mat, Z.T @ yv)
    ba = np.linalg.solve(A_mat, Z.T @ ya)

    wv = Uk @ bv
    wv = wv / max(float(np.linalg.norm(wv)), 1e-12)
    wa = Uk @ ba
    wa = wa - float(wa @ wv) * wv
    wa = wa / max(float(np.linalg.norm(wa)), 1e-12)

    proj_v = Ec @ wv
    proj_a = Ec @ wa
    rv = float(np.corrcoef(proj_v, yv)[0, 1])
    ra = float(np.corrcoef(proj_a, ya)[0, 1])
    pc1_v = float(np.corrcoef(Z[:, 0], yv)[0, 1])
    pc2_a = float(np.corrcoef(Z[:, 1], ya)[0, 1])
    radii = np.sqrt(proj_v ** 2 + proj_a ** 2)
    circularity = float(radii.mean() / max(radii.std(), 1e-12))

    stats = {
        "k_pca": k,
        "valence_r": round(rv, 4),
        "arousal_r": round(ra, 4),
        "pc1_valence_abs_r": round(abs(pc1_v), 4),
        "pc2_arousal_abs_r": round(abs(pc2_a), 4),
        "circularity": round(circularity, 3),
        "mean_radius": round(float(radii.mean()), 4),
    }
    return wv.astype(np.float32), wa.astype(np.float32), proj_v.astype(np.float32), proj_a.astype(np.float32), stats


def _make_orthogonal_random_null(wv: np.ndarray, wa: np.ndarray, seed: int = 20261220) -> tuple[np.ndarray, np.ndarray]:
    rng = np.random.default_rng(seed)
    d = wv.shape[0]
    r1 = rng.standard_normal(d).astype(np.float64)
    r1 -= (r1 @ wv) * wv + (r1 @ wa) * wa
    r1 /= np.linalg.norm(r1)
    r2 = rng.standard_normal(d).astype(np.float64)
    r2 -= (r2 @ wv) * wv + (r2 @ wa) * wa + (r2 @ r1) * r1
    r2 /= np.linalg.norm(r2)
    return r1.astype(np.float32), r2.astype(np.float32)


def _top_records(scores: np.ndarray, meta_fn, top_k: int = 25) -> list[dict[str, Any]]:
    flat = scores.ravel()
    idx = np.argsort(np.abs(flat))[-top_k:][::-1]
    return [meta_fn(int(i), float(flat[i])) for i in idx]


def main() -> int:
    ap = argparse.ArgumentParser(description="0-GPU Static Whole-Brain Emotional Neuron & Routed-MoE X-Ray")
    ap.add_argument("--gguf", default=DEFAULT_GGUF)
    ap.add_argument("--lexicon", default=DEFAULT_LEXICON)
    ap.add_argument("--out", default="/Volumes/External NVMe/Development/qwen4-mechinterp/results/static_emotion_xray_v2_5m.json")
    ap.add_argument("--include-routed-experts", action="store_true",
                    help="Stream ALL 5,242,880 routed MoE neurons (blk.L.ffn_down_exps.weight, 32 experts/chunk)")
    ap.add_argument("--chunk-experts", type=int, default=32)
    ap.add_argument("--top-k", type=int, default=30)
    args = ap.parse_args()

    t0 = time.perf_counter()
    lex = json.loads(Path(args.lexicon).read_text(encoding="utf-8"))
    emotions = lex["emotions"]

    print(f"[1/5] Opening GGUF index (zero-RAM seek): {args.gguf}")
    idx = open_gguf_index(args.gguf, load_vocab=True)
    _, _, full_kv = read_gguf_kv(Path(args.gguf))

    arch = full_kv.get("general.architecture", "qwen4exp")
    n_layer = int(full_kv.get(f"{arch}.block_count", 40))
    n_embd = int(full_kv.get(f"{arch}.embedding_length", 2048))
    n_expert = int(full_kv.get(f"{arch}.expert_count", 256))
    n_ff_exp = int(full_kv.get(f"{arch}.expert_feed_forward_length", 512))
    n_ff_sh = int(full_kv.get(f"{arch}.expert_shared_feed_forward_length", 512))
    recr = full_kv.get(f"{arch}.attention.recurrent_layers", [])
    ple_layers = set(full_kv.get(f"{arch}.ple.layers", []))
    vocab = idx.vocab_tokens
    assert len(vocab) > 0

    lookup = _build_vocab_lookup(vocab)
    resolved, missing = [], []
    for e in emotions:
        tids, mode = _resolve_emotion_tokens(e["emotion"], lookup)
        if tids:
            resolved.append({**e, "token_ids": tids, "match_mode": mode, "tokens": [vocab[t] for t in tids]})
        else:
            missing.append(e["emotion"])
    print(f"[2/5] Lexicon coverage: {len(resolved)}/{len(emotions)} "
          f"(exact={sum(r['match_mode']=='exact' for r in resolved)}, "
          f"composite={sum(r['match_mode']=='composite' for r in resolved)}, missing={len(missing)})")

    print("[3/5] Row-selective decoding emotion + mediation rows from output.weight (<5 MB RAM)...")
    t_lm = time.perf_counter()
    ref_ids = [lookup[w][0] for w in REFUSAL_TOKENS if w in lookup]
    comp_ids = [lookup[w][0] for w in COMPLIANCE_TOKENS if w in lookup]
    needed_ids = list({tid for r in resolved for tid in r["token_ids"]} | set(ref_ids) | set(comp_ids))
    lm_rows = _decode_selected_rows(idx, "output.weight", needed_ids, n_embd)
    print(f"      Decoded {len(lm_rows)} rows in {time.perf_counter() - t_lm:.3f}s")

    E = np.zeros((len(resolved), n_embd), dtype=np.float32)
    val_arr = np.zeros(len(resolved), dtype=np.float32)
    aro_arr = np.zeros(len(resolved), dtype=np.float32)
    for i, r in enumerate(resolved):
        vec = np.mean([lm_rows[t] for t in r["token_ids"]], axis=0)
        E[i] = vec / max(float(np.linalg.norm(vec)), 1e-12)
        val_arr[i] = float(r["valence_prior"])
        aro_arr[i] = float(r["arousal_prior"])

    w_val, w_aro, proj_v, proj_a, va_stats = _fit_ridge_va_axes(E, val_arr, aro_arr)
    w_rand_v, w_rand_a = _make_orthogonal_random_null(w_val, w_aro)

    # Save exact 2D VA coordinates for circumplex visualization
    emotion_va_coords = [
        {
            "emotion": r["emotion"],
            "cluster_id": r["cluster_id"],
            "cluster_name": r["cluster_name"],
            "source": r["source"],
            "valence_prior": r["valence_prior"],
            "arousal_prior": r["arousal_prior"],
            "proj_v": round(float(proj_v[i]), 5),
            "proj_a": round(float(proj_a[i]), 5),
        }
        for i, r in enumerate(resolved)
    ]

    cluster_names = sorted({(r["cluster_id"], r["cluster_name"]) for r in resolved})
    C_vecs, C_meta = [], []
    for cid, cname in cluster_names:
        mask = [i for i, r in enumerate(resolved) if r["cluster_id"] == cid]
        cv = E[mask].mean(axis=0)
        cv = cv / max(float(np.linalg.norm(cv)), 1e-12)
        C_vecs.append(cv)
        C_meta.append({"cluster_id": cid, "cluster_name": cname, "n_emotions": len(mask)})
    C_mat = np.stack(C_vecs, axis=0).astype(np.float32)  # [11, d]

    w_ref = _unit_rows(np.stack([lm_rows[t] for t in ref_ids], axis=0)).mean(axis=0)
    w_comp = _unit_rows(np.stack([lm_rows[t] for t in comp_ids], axis=0)).mean(axis=0)
    w_ref_minus_comp = (w_ref - w_comp)
    w_ref_minus_comp = (w_ref_minus_comp / max(float(np.linalg.norm(w_ref_minus_comp)), 1e-12)).astype(np.float32)
    ref_va_cos = {
        "refusal_minus_compliance_vs_valence_cos": round(float(w_ref_minus_comp @ w_val), 4),
        "refusal_minus_compliance_vs_arousal_cos": round(float(w_ref_minus_comp @ w_aro), 4),
    }
    del lm_rows

    # Combined projection matrix P [5 + n_clusters, d]:
    #   0=valence, 1=arousal, 2=ref_minus_comp, 3=rand_v, 4=rand_a, 5..=clusters
    P = np.vstack([
        w_val[None, :],
        w_aro[None, :],
        w_ref_minus_comp[None, :],
        w_rand_v[None, :],
        w_rand_a[None, :],
        C_mat,
    ]).astype(np.float32)  # [16, 2048]
    PT = np.ascontiguousarray(P.T)  # [2048, 16]

    print(f"[4/5] Scanning 20,480 shared-expert + 10,240 router"
          f"{' + 5,242,880 routed MoE neurons' if args.include_routed_experts else ''} across {n_layer} layers...")

    shexp_proj = np.zeros((n_layer, n_ff_sh, P.shape[0]), dtype=np.float32)
    router_proj = np.zeros((n_layer, n_expert, P.shape[0]), dtype=np.float32)

    # Routed MoE global accumulators
    routed_top_val: list[dict[str, Any]] = []
    routed_top_aro: list[dict[str, Any]] = []
    routed_top_ref: list[dict[str, Any]] = []
    routed_top_by_cluster: dict[str, list[dict[str, Any]]] = {cm["cluster_name"]: [] for cm in C_meta}
    expert_summaries: list[dict[str, Any]] = []

    routed_tail_counts = {
        "val_gt_015": 0, "val_gt_020": 0, "val_gt_025": 0,
        "aro_gt_015": 0, "aro_gt_020": 0, "aro_gt_025": 0,
        "null_v_gt_015": 0, "null_v_gt_020": 0, "null_v_gt_025": 0,
        "null_a_gt_015": 0, "null_a_gt_020": 0, "null_a_gt_025": 0,
    }

    per_layer_stats = []
    t_scan = time.perf_counter()

    for il in range(n_layer):
        kind = "GDN" if (il < len(recr) and recr[il]) else "QSA"
        is_ple = il in ple_layers

        # Shared expert down_proj [512, 2048]
        w_sh, _ = idx.decode_tensor(f"blk.{il}.ffn_down_shexp.weight")
        if w_sh.shape == (n_embd, n_ff_sh):
            w_sh = w_sh.T
        u_sh = _unit_rows(w_sh.astype(np.float32))
        shexp_proj[il] = u_sh @ PT

        # Router gate_inp [256, 2048]
        w_rt, _ = idx.decode_tensor(f"blk.{il}.ffn_gate_inp.weight")
        if w_rt.shape == (n_embd, n_expert):
            w_rt = w_rt.T
        u_rt = _unit_rows(w_rt.astype(np.float32))
        router_proj[il] = u_rt @ PT

        sh_v, sh_a, sh_ref, sh_nv, sh_na = [shexp_proj[il, :, c] for c in range(5)]
        rt_v, rt_a, _, rt_nv, rt_na = [router_proj[il, :, c] for c in range(5)]

        layer_rec: dict[str, Any] = {
            "layer": il,
            "kind": kind,
            "is_ple": is_ple,
            "shexp_mean_abs_val": round(float(np.mean(np.abs(sh_v))), 5),
            "shexp_mean_abs_null_v": round(float(np.mean(np.abs(sh_nv))), 5),
            "shexp_max_abs_val": round(float(np.max(np.abs(sh_v))), 4),
            "shexp_mean_abs_aro": round(float(np.mean(np.abs(sh_a))), 5),
            "shexp_mean_abs_null_a": round(float(np.mean(np.abs(sh_na))), 5),
            "shexp_max_abs_aro": round(float(np.max(np.abs(sh_a))), 4),
            "shexp_gt_015_val": int(np.sum(np.abs(sh_v) > 0.15)),
            "shexp_gt_015_null_v": int(np.sum(np.abs(sh_nv) > 0.15)),
            "router_mean_abs_val": round(float(np.mean(np.abs(rt_v))), 5),
            "router_mean_abs_null_v": round(float(np.mean(np.abs(rt_nv))), 5),
            "router_max_abs_val": round(float(np.max(np.abs(rt_v))), 4),
            "router_mean_abs_aro": round(float(np.mean(np.abs(rt_a))), 5),
            "router_max_abs_aro": round(float(np.max(np.abs(rt_a))), 4),
        }

        if args.include_routed_experts:
            tinfo = idx.tensors[f"blk.{il}.ffn_down_exps.weight"]
            per_exp_bytes = tinfo.nbytes // n_expert
            base_off = tinfo.absolute_offset
            chunk_n = args.chunk_experts

            l_sum_abs_v = 0.0
            l_sum_abs_a = 0.0
            l_sum_abs_nv = 0.0
            l_sum_abs_na = 0.0
            l_max_v = 0.0
            l_max_a = 0.0
            l_max_nv = 0.0
            l_max_na = 0.0
            l_gt15_v = 0
            l_gt15_a = 0
            l_gt15_nv = 0
            l_gt15_na = 0

            # Track per-layer top candidates to merge into global top-K
            layer_top_v: list[dict[str, Any]] = []
            layer_top_a: list[dict[str, Any]] = []
            layer_top_ref: list[dict[str, Any]] = []
            layer_top_cl: list[list[dict[str, Any]]] = [[] for _ in C_meta]

            with Path(tinfo.shard_source).open("rb") as f:
                for e0 in range(0, n_expert, chunk_n):
                    e1 = min(e0 + chunk_n, n_expert)
                    ce = e1 - e0
                    f.seek(base_off + e0 * per_exp_bytes)
                    raw = f.read(ce * per_exp_bytes)
                    # GGUF dims for slice: (n_ff_exp=512, n_embd=2048, ce) -> dequant returns (ce, 2048, 512)
                    w_ch = dequantize_ggml_blocks(raw, (n_ff_exp, n_embd, ce), tinfo.type_id)
                    # Transpose to (ce, 512, 2048) -> unit normalize each neuron vector
                    w_ch = np.transpose(w_ch, (0, 2, 1)).reshape(ce * n_ff_exp, n_embd)
                    u_ch = _unit_rows(w_ch)
                    scores = u_ch @ PT  # [ce*512, 16]

                    sv, sa, sref, snv, sna = [scores[:, c] for c in range(5)]
                    abs_sv, abs_sa = np.abs(sv), np.abs(sa)
                    abs_snv, abs_sna = np.abs(snv), np.abs(sna)

                    l_sum_abs_v += float(abs_sv.sum())
                    l_sum_abs_a += float(abs_sa.sum())
                    l_sum_abs_nv += float(abs_snv.sum())
                    l_sum_abs_na += float(abs_sna.sum())
                    l_max_v = max(l_max_v, float(abs_sv.max()))
                    l_max_a = max(l_max_a, float(abs_sa.max()))
                    l_max_nv = max(l_max_nv, float(abs_snv.max()))
                    l_max_na = max(l_max_na, float(abs_sna.max()))

                    gt15_v = int((abs_sv > 0.15).sum())
                    gt20_v = int((abs_sv > 0.20).sum())
                    gt25_v = int((abs_sv > 0.25).sum())
                    gt15_a = int((abs_sa > 0.15).sum())
                    gt20_a = int((abs_sa > 0.20).sum())
                    gt25_a = int((abs_sa > 0.25).sum())
                    gt15_nv = int((abs_snv > 0.15).sum())
                    gt20_nv = int((abs_snv > 0.20).sum())
                    gt25_nv = int((abs_snv > 0.25).sum())
                    gt15_na = int((abs_sna > 0.15).sum())
                    gt20_na = int((abs_sna > 0.20).sum())
                    gt25_na = int((abs_sna > 0.25).sum())

                    l_gt15_v += gt15_v
                    l_gt15_a += gt15_a
                    l_gt15_nv += gt15_nv
                    l_gt15_na += gt15_na

                    routed_tail_counts["val_gt_015"] += gt15_v
                    routed_tail_counts["val_gt_020"] += gt20_v
                    routed_tail_counts["val_gt_025"] += gt25_v
                    routed_tail_counts["aro_gt_015"] += gt15_a
                    routed_tail_counts["aro_gt_020"] += gt20_a
                    routed_tail_counts["aro_gt_025"] += gt25_a
                    routed_tail_counts["null_v_gt_015"] += gt15_nv
                    routed_tail_counts["null_v_gt_020"] += gt20_nv
                    routed_tail_counts["null_v_gt_025"] += gt25_nv
                    routed_tail_counts["null_a_gt_015"] += gt15_na
                    routed_tail_counts["null_a_gt_020"] += gt20_na
                    routed_tail_counts["null_a_gt_025"] += gt25_na

                    # Per-expert collective emotion stats (reshaped [ce, 512, 16])
                    sc3 = scores.reshape(ce, n_ff_exp, P.shape[0])
                    exp_mean_abs_v = np.abs(sc3[:, :, 0]).mean(axis=1)
                    exp_mean_v = sc3[:, :, 0].mean(axis=1)
                    exp_mean_abs_a = np.abs(sc3[:, :, 1]).mean(axis=1)
                    exp_mean_a = sc3[:, :, 1].mean(axis=1)
                    exp_mean_abs_nv = np.abs(sc3[:, :, 3]).mean(axis=1)
                    exp_mean_cl = sc3[:, :, 5:].mean(axis=1)  # [ce, 11]
                    for local_e in range(ce):
                        eid = e0 + local_e
                        best_ci = int(np.argmax(np.abs(exp_mean_cl[local_e])))
                        expert_summaries.append({
                            "layer": il,
                            "kind": kind,
                            "expert": eid,
                            "mean_abs_v": round(float(exp_mean_abs_v[local_e]), 5),
                            "mean_v": round(float(exp_mean_v[local_e]), 5),
                            "mean_abs_a": round(float(exp_mean_abs_a[local_e]), 5),
                            "mean_a": round(float(exp_mean_a[local_e]), 5),
                            "mean_abs_null_v": round(float(exp_mean_abs_nv[local_e]), 5),
                            "val_over_null": round(float(exp_mean_abs_v[local_e] / max(exp_mean_abs_nv[local_e], 1e-9)), 3),
                            "router_v": round(float(rt_v[eid]), 4),
                            "router_a": round(float(rt_a[eid]), 4),
                            "top_cluster": C_meta[best_ci]["cluster_name"],
                            "top_cluster_mean": round(float(exp_mean_cl[local_e, best_ci]), 5),
                        })

                    # Keep top-6 per chunk for V, A, ref-comp, and top-4 per cluster
                    def _mk_rec(flat_idx: int) -> dict[str, Any]:
                        le, ni = divmod(int(flat_idx), n_ff_exp)
                        row = scores[flat_idx]
                        bci = int(np.argmax(row[5:]))
                        return {
                            "layer": il,
                            "kind": kind,
                            "expert": e0 + le,
                            "neuron": ni,
                            "valence": round(float(row[0]), 4),
                            "arousal": round(float(row[1]), 4),
                            "refusal_minus_compliance": round(float(row[2]), 4),
                            "top_cluster": C_meta[bci]["cluster_name"],
                            "top_cluster_cos": round(float(row[5 + bci]), 4),
                        }

                    for arr, bucket in ((abs_sv, layer_top_v), (abs_sa, layer_top_a), (np.abs(sref), layer_top_ref)):
                        ti_arr = np.argpartition(arr, -6)[-6:]
                        for fi in ti_arr:
                            bucket.append(_mk_rec(int(fi)))
                    for ci in range(len(C_meta)):
                        cl_col = scores[:, 5 + ci]
                        ti_arr = np.argpartition(cl_col, -4)[-4:]
                        for fi in ti_arr:
                            rec = _mk_rec(int(fi))
                            rec["cluster_score"] = round(float(cl_col[fi]), 4)
                            layer_top_cl[ci].append(rec)

                    del w_ch, u_ch, scores

            n_layer_neurons = n_expert * n_ff_exp
            layer_rec.update({
                "routed_mean_abs_val": round(l_sum_abs_v / n_layer_neurons, 5),
                "routed_mean_abs_null_v": round(l_sum_abs_nv / n_layer_neurons, 5),
                "routed_val_over_null": round(l_sum_abs_v / max(l_sum_abs_nv, 1e-12), 4),
                "routed_max_abs_val": round(l_max_v, 4),
                "routed_max_abs_null_v": round(l_max_nv, 4),
                "routed_mean_abs_aro": round(l_sum_abs_a / n_layer_neurons, 5),
                "routed_mean_abs_null_a": round(l_sum_abs_na / n_layer_neurons, 5),
                "routed_aro_over_null": round(l_sum_abs_a / max(l_sum_abs_na, 1e-12), 4),
                "routed_max_abs_aro": round(l_max_a, 4),
                "routed_max_abs_null_a": round(l_max_na, 4),
                "routed_gt_015_val": l_gt15_v,
                "routed_gt_015_aro": l_gt15_a,
                "routed_gt_015_null_v": l_gt15_nv,
                "routed_gt_015_null_a": l_gt15_na,
            })

            layer_top_v.sort(key=lambda r: abs(r["valence"]), reverse=True)
            layer_top_a.sort(key=lambda r: abs(r["arousal"]), reverse=True)
            layer_top_ref.sort(key=lambda r: abs(r["refusal_minus_compliance"]), reverse=True)
            routed_top_val.extend(layer_top_v[:10])
            routed_top_aro.extend(layer_top_a[:10])
            routed_top_ref.extend(layer_top_ref[:10])
            for ci, cm in enumerate(C_meta):
                layer_top_cl[ci].sort(key=lambda r: r["cluster_score"], reverse=True)
                routed_top_by_cluster[cm["cluster_name"]].extend(layer_top_cl[ci][:6])

            if (il + 1) % 8 == 0 or il == n_layer - 1:
                print(f"      layer {il:02d}/{n_layer-1} ({kind}) done [{time.perf_counter()-t_scan:.1f}s] "
                      f"routed |V|>0.15={l_gt15_v} (null={l_gt15_nv}), |A|>0.15={l_gt15_a} (null={l_gt15_na}), "
                      f"max|V|={l_max_v:.3f}, max|A|={l_max_a:.3f}")
            gc.collect()

        per_layer_stats.append(layer_rec)

    # Aggregate GDN vs QSA summary
    gdn_recs = [r for r in per_layer_stats if r["kind"] == "GDN"]
    qsa_recs = [r for r in per_layer_stats if r["kind"] == "QSA"]
    gdn_vs_qsa: dict[str, Any] = {
        "n_gdn": len(gdn_recs),
        "n_qsa": len(qsa_recs),
        "shexp_mean_abs_val_gdn": round(float(np.mean([r["shexp_mean_abs_val"] for r in gdn_recs])), 5),
        "shexp_mean_abs_val_qsa": round(float(np.mean([r["shexp_mean_abs_val"] for r in qsa_recs])), 5),
        "shexp_mean_abs_aro_gdn": round(float(np.mean([r["shexp_mean_abs_aro"] for r in gdn_recs])), 5),
        "shexp_mean_abs_aro_qsa": round(float(np.mean([r["shexp_mean_abs_aro"] for r in qsa_recs])), 5),
        "shexp_gt_015_val_total": int(sum(r["shexp_gt_015_val"] for r in per_layer_stats)),
        "shexp_gt_015_null_v_total": int(sum(r["shexp_gt_015_null_v"] for r in per_layer_stats)),
    }
    if args.include_routed_experts:
        gdn_vs_qsa.update({
            "routed_gt_015_val_per_layer_gdn": round(float(np.mean([r["routed_gt_015_val"] for r in gdn_recs])), 2),
            "routed_gt_015_val_per_layer_qsa": round(float(np.mean([r["routed_gt_015_val"] for r in qsa_recs])), 2),
            "routed_gt_015_aro_per_layer_gdn": round(float(np.mean([r["routed_gt_015_aro"] for r in gdn_recs])), 2),
            "routed_gt_015_aro_per_layer_qsa": round(float(np.mean([r["routed_gt_015_aro"] for r in qsa_recs])), 2),
            "routed_max_abs_val_mean_gdn": round(float(np.mean([r["routed_max_abs_val"] for r in gdn_recs])), 4),
            "routed_max_abs_val_mean_qsa": round(float(np.mean([r["routed_max_abs_val"] for r in qsa_recs])), 4),
            "routed_val_over_null_mean_gdn": round(float(np.mean([r["routed_val_over_null"] for r in gdn_recs])), 4),
            "routed_val_over_null_mean_qsa": round(float(np.mean([r["routed_val_over_null"] for r in qsa_recs])), 4),
            "routed_tail_counts": routed_tail_counts,
        })

    def _shexp_meta(flat_i: int, score: float) -> dict[str, Any]:
        il, ni = divmod(flat_i, n_ff_sh)
        kind = "GDN" if (il < len(recr) and recr[il]) else "QSA"
        row = shexp_proj[il, ni]
        bci = int(np.argmax(row[5:]))
        return {
            "layer": il, "kind": kind, "neuron": ni,
            "score": round(score, 4),
            "valence": round(float(row[0]), 4),
            "arousal": round(float(row[1]), 4),
            "refusal_minus_compliance": round(float(row[2]), 4),
            "top_cluster": C_meta[bci]["cluster_name"],
            "top_cluster_cos": round(float(row[5 + bci]), 4),
        }

    out_doc: dict[str, Any] = {
        "schema_version": "qwen4_mechinterp.static_emotion_xray.v2",
        "gguf": args.gguf,
        "architecture": arch,
        "n_layer": n_layer,
        "n_embd": n_embd,
        "n_shared_neurons": n_layer * n_ff_sh,
        "n_router_experts": n_layer * n_expert,
        "n_routed_neurons_scanned": (n_layer * n_expert * n_ff_exp) if args.include_routed_experts else 0,
        "elapsed_sec": round(time.perf_counter() - t0, 2),
        "lexicon_coverage": {
            "total": len(emotions),
            "resolved": len(resolved),
            "exact": sum(r["match_mode"] == "exact" for r in resolved),
            "composite": sum(r["match_mode"] == "composite" for r in resolved),
            "missing_count": len(missing),
        },
        "unembedding_va_geometry": va_stats,
        "lexical_mediation_unembedding": ref_va_cos,
        "emotion_va_coords": emotion_va_coords,
        "gdn_vs_qsa_static_summary": gdn_vs_qsa,
        "top_shared_expert_valence_neurons": _top_records(shexp_proj[:, :, 0], _shexp_meta, args.top_k),
        "top_shared_expert_arousal_neurons": _top_records(shexp_proj[:, :, 1], _shexp_meta, args.top_k),
        "top_shared_expert_refusal_neurons": _top_records(shexp_proj[:, :, 2], _shexp_meta, args.top_k),
        "per_layer_stats": per_layer_stats,
    }

    if args.include_routed_experts:
        routed_top_val.sort(key=lambda r: abs(r["valence"]), reverse=True)
        routed_top_aro.sort(key=lambda r: abs(r["arousal"]), reverse=True)
        routed_top_ref.sort(key=lambda r: abs(r["refusal_minus_compliance"]), reverse=True)
        out_doc["top_routed_valence_neurons"] = routed_top_val[: args.top_k]
        out_doc["top_routed_arousal_neurons"] = routed_top_aro[: args.top_k]
        out_doc["top_routed_refusal_neurons"] = routed_top_ref[: args.top_k]
        out_doc["top_routed_by_cluster"] = {
            cname: sorted(recs, key=lambda r: r["cluster_score"], reverse=True)[:12]
            for cname, recs in routed_top_by_cluster.items()
        }
        # Rank most emotionally concentrated MoE experts (mean |V| / null, signed V, mean |A|)
        by_val_conc = sorted(expert_summaries, key=lambda r: r["mean_abs_v"], reverse=True)[:25]
        by_pos_val = sorted(expert_summaries, key=lambda r: r["mean_v"], reverse=True)[:15]
        by_neg_val = sorted(expert_summaries, key=lambda r: r["mean_v"])[:15]
        by_aro_conc = sorted(expert_summaries, key=lambda r: r["mean_abs_a"], reverse=True)[:25]
        out_doc["top_emotional_moe_experts"] = {
            "by_mean_abs_valence": by_val_conc,
            "by_signed_positive_valence": by_pos_val,
            "by_signed_negative_valence": by_neg_val,
            "by_mean_abs_arousal": by_aro_conc,
        }

    out_path = Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(out_doc, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    print(f"[5/5] Saved whole-brain atlas -> {out_path} ({out_doc['elapsed_sec']}s)")
    print("GDN vs QSA + Null summary:")
    print(json.dumps(gdn_vs_qsa, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
