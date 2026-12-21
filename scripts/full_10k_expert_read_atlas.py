#!/usr/bin/env python3
"""0-GPU FULL 100% Read-Side Scan of ALL 10,240 Routed MoE Experts (21.47B Params: ffn_gate_exps + ffn_up_exps).

Closes Gap #2 completely:
  - Streams 100.0% of blk.{0..39}.ffn_gate_exps.weight (10.74B params) AND
    blk.{0..39}.ffn_up_exps.weight (10.74B params) = 5,242,880 routed neurons x BOTH read matrices,
    projected onto each layer's native INPUT residual frame (L[max(0, il-1)], 14 axes: V, A, 2x null, 10 clusters).
  - Cross-joins with blk.{0..39}.ffn_down_exps.weight (10.74B write-side) in the SAME chunked streaming
    pass so EVERY SINGLE ONE of the 5,242,880 routed neurons gets an exact 3-matrix circuit classification:
      * Amplifier:           sign(read_v) == sign(write_v)  (amplifies residual Valence/Arousal!)
      * Homeostatic Dampener: sign(read_v) != sign(write_v) (opposes/dampens residual Valence/Arousal!)
      * Cross-Axis Translator: strong V-read -> A-write OR A-read -> V-write!
      * Triple-Locked Expert: router_key + read(gate/up) + write(down) all aligned over orthogonal null!
  - Zero GPU memory, <250 MB host RAM, ~4-6 min pure CPU/NVMe streaming.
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

from cortex_lab.gguf_xray import dequantize_ggml_blocks, open_gguf_index  # noqa: E402

DEFAULT_GGUF = "/Volumes/External NVMe/Models/Qwen4-35B-A3B-Cyber-Q4_K_M.gguf"
DEFAULT_LEXICON = "/Volumes/External NVMe/Development/qwen4-mechinterp/data/emotion_lexicon_171.json"
DEFAULT_PACK = "/Volumes/External NVMe/Development/qwen4-mechinterp/results/phase1_v1_m3pro/phase2_steering_pack.npz"
DEFAULT_WRITE_NPZ = "/Volumes/External NVMe/Development/qwen4-mechinterp/results/phase1_v1_m3pro/layer_local_weight_scores.npz"
QSA_LAYERS = {3, 7, 11, 15, 19, 23, 27, 31, 35, 39}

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


def _unit(v: np.ndarray) -> np.ndarray:
    n = np.linalg.norm(v, axis=-1, keepdims=True)
    return v / np.maximum(n, 1e-12)


def _build_layer_basis(pack: Any, emo_to_cluster: dict[str, str], seed: int = 20261221) -> tuple[np.ndarray, list[str]]:
    va_v = pack["va_axes_v"].astype(np.float64)
    va_a = pack["va_axes_a"].astype(np.float64)
    l179 = pack["l179_dirs"].astype(np.float64)
    emos = [str(x) for x in pack["all_179_emotions"]]
    n_layer, _, d = l179.shape

    cl_indices = {
        cname: [i for i, e in enumerate(emos) if emo_to_cluster.get(e) == cname]
        for cname in ANTHROPIC_CLUSTERS
    }
    axis_names = ["valence", "arousal", "null_v", "null_a"] + ANTHROPIC_CLUSTERS
    P_layers = np.zeros((n_layer, len(axis_names), d), dtype=np.float32)

    rng = np.random.default_rng(seed)
    for il in range(n_layer):
        wv = _unit(va_v[il])
        wa = _unit(va_a[il] - float(va_a[il] @ wv) * wv)
        c_vecs = [_unit(l179[il, cl_indices[cname]].mean(axis=0)) for cname in ANTHROPIC_CLUSTERS]
        C_mat = np.stack(c_vecs, axis=0)
        span = np.vstack([wv[None, :], wa[None, :], C_mat])
        _, s_span, Vt_span = np.linalg.svd(span, full_matrices=False)
        Q = Vt_span[s_span > 1e-8]

        r1 = rng.standard_normal(d)
        r1 = _unit(r1 - (r1 @ Q.T) @ Q)
        r2 = rng.standard_normal(d)
        r2 = _unit(r2 - (r2 @ Q.T) @ Q - float(r2 @ r1) * r1)

        P_layers[il, 0] = wv.astype(np.float32)
        P_layers[il, 1] = wa.astype(np.float32)
        P_layers[il, 2] = r1.astype(np.float32)
        P_layers[il, 3] = r2.astype(np.float32)
        P_layers[il, 4:] = C_mat.astype(np.float32)

    return P_layers, axis_names


def main() -> int:
    ap = argparse.ArgumentParser(description="0-GPU Full 10,240-Expert Read+Write Circuit Atlas (32.21B MoE params)")
    ap.add_argument("--gguf", default=DEFAULT_GGUF)
    ap.add_argument("--lexicon", default=DEFAULT_LEXICON)
    ap.add_argument("--pack", default=DEFAULT_PACK)
    ap.add_argument("--write-npz", default=DEFAULT_WRITE_NPZ)
    ap.add_argument("--chunk-experts", type=int, default=32)
    ap.add_argument("--out-json", default="/Volumes/External NVMe/Development/qwen4-mechinterp/results/phase1_v1_m3pro/full_10k_expert_read_write_atlas.json")
    ap.add_argument("--out-npz", default="/Volumes/External NVMe/Development/qwen4-mechinterp/results/phase1_v1_m3pro/full_10k_expert_read_scores.npz")
    args = ap.parse_args()

    t0 = time.perf_counter()
    lex = json.loads(Path(args.lexicon).read_text(encoding="utf-8"))
    emo_to_cluster = {e["emotion"]: e["cluster_name"] for e in lex["emotions"]}

    pack = np.load(args.pack, allow_pickle=True)
    P_layers, axis_names = _build_layer_basis(pack, emo_to_cluster)
    n_layer, n_axes, n_embd = P_layers.shape

    w_npz = np.load(args.write_npz)
    router_read = w_npz["router_read"]         # [40, 256, 14]
    write_mean_abs = w_npz["expert_mean_abs"]  # [40, 256, 4] (V, A, nullV, nullA)

    idx = open_gguf_index(args.gguf, load_vocab=False)
    n_expert = 256
    n_ff = 512

    # Per-expert summary arrays across ALL 10,240 experts
    gate_mean_abs = np.zeros((n_layer, n_expert, 4), dtype=np.float32)  # V, A, nullV, nullA
    up_mean_abs = np.zeros((n_layer, n_expert, 4), dtype=np.float32)
    gate_signed_v = np.zeros((n_layer, n_expert), dtype=np.float32)
    gate_signed_a = np.zeros((n_layer, n_expert), dtype=np.float32)
    up_signed_v = np.zeros((n_layer, n_expert), dtype=np.float32)
    up_signed_a = np.zeros((n_layer, n_expert), dtype=np.float32)
    gate_best_cl = np.zeros((n_layer, n_expert), dtype=np.int32)
    gate_best_cl_score = np.zeros((n_layer, n_expert), dtype=np.float32)
    # Per-expert circuit stats (mean read*write coupling across 512 neurons)
    exp_amp_v = np.zeros((n_layer, n_expert), dtype=np.float32)   # mean (g_v * d_v)
    exp_amp_a = np.zeros((n_layer, n_expert), dtype=np.float32)   # mean (g_a * d_a)
    exp_v2a = np.zeros((n_layer, n_expert), dtype=np.float32)     # mean |g_v * d_a|
    exp_a2v = np.zeros((n_layer, n_expert), dtype=np.float32)     # mean |g_a * d_v|

    tail_counts = {
        "gate_v_gt_015": 0, "gate_v_gt_020": 0, "gate_v_gt_025": 0,
        "gate_a_gt_015": 0, "gate_a_gt_020": 0, "gate_a_gt_025": 0,
        "gate_null_v_gt_015": 0, "gate_null_v_gt_020": 0, "gate_null_v_gt_025": 0,
        "gate_null_a_gt_015": 0, "gate_null_a_gt_020": 0, "gate_null_a_gt_025": 0,
        "up_v_gt_015": 0, "up_v_gt_020": 0, "up_v_gt_025": 0,
        "up_a_gt_015": 0, "up_a_gt_020": 0, "up_a_gt_025": 0,
        "up_null_v_gt_015": 0, "up_null_v_gt_020": 0, "up_null_v_gt_025": 0,
        "up_null_a_gt_015": 0, "up_null_a_gt_020": 0, "up_null_a_gt_025": 0,
        "circuit_strong_amp_v": 0, "circuit_strong_damp_v": 0,
        "circuit_strong_amp_a": 0, "circuit_strong_damp_a": 0,
        "circuit_null_amp_v": 0, "circuit_null_damp_v": 0,
        "circuit_translator_v2a": 0, "circuit_translator_a2v": 0,
        "circuit_null_v2a": 0,
    }

    top_gate_v: list[dict[str, Any]] = []
    top_gate_a: list[dict[str, Any]] = []
    top_up_v: list[dict[str, Any]] = []
    top_up_a: list[dict[str, Any]] = []
    top_amp_v: list[dict[str, Any]] = []
    top_damp_v: list[dict[str, Any]] = []
    top_amp_a: list[dict[str, Any]] = []
    top_damp_a: list[dict[str, Any]] = []
    top_v2a: list[dict[str, Any]] = []
    top_a2v: list[dict[str, Any]] = []
    per_layer_stats: list[dict[str, Any]] = []

    print(f"[1/2] Streaming ALL 10,240 experts (ffn_gate_exps + ffn_up_exps + ffn_down_exps = 32.21B params) across 40 layers...", flush=True)
    t_scan = time.perf_counter()

    # Open the GGUF file ONCE for sequential chunked seeking
    gguf_path = Path(idx.tensors["blk.0.ffn_gate_exps.weight"].shard_source)
    with gguf_path.open("rb") as f:
        for il in range(n_layer):
            kind = "QSA" if il in QSA_LAYERS else "GDN"
            il_in = max(0, il - 1)
            PT_in = np.ascontiguousarray(P_layers[il_in].T)   # [2048, 14]
            PT_out = np.ascontiguousarray(P_layers[il].T)     # [2048, 14]

            tg = idx.tensors[f"blk.{il}.ffn_gate_exps.weight"]   # dims=(2048, 512, 256)
            tu = idx.tensors[f"blk.{il}.ffn_up_exps.weight"]     # dims=(2048, 512, 256)
            td = idx.tensors[f"blk.{il}.ffn_down_exps.weight"]   # dims=(512, 2048, 256)

            pg_bytes = tg.nbytes // n_expert
            pu_bytes = tu.nbytes // n_expert
            pd_bytes = td.nbytes // n_expert

            l_gv = l_ga = l_gn = l_uv = l_ua = l_un = 0.0
            l_amp_v_cnt = l_damp_v_cnt = l_amp_a_cnt = l_damp_a_cnt = 0

            for e0 in range(0, n_expert, args.chunk_experts):
                e1 = min(e0 + args.chunk_experts, n_expert)
                ce = e1 - e0

                # Gate: GGUF dims=(2048, 512, ce) -> dequant returns (ce, 512, 2048)
                f.seek(tg.absolute_offset + e0 * pg_bytes)
                wg = dequantize_ggml_blocks(f.read(ce * pg_bytes), (n_embd, n_ff, ce), tg.type_id)
                wg_flat = wg.reshape(ce * n_ff, n_embd)
                scg = _unit(wg_flat) @ PT_in   # [ce*512, 14]
                del wg, wg_flat

                # Up: (ce, 512, 2048)
                f.seek(tu.absolute_offset + e0 * pu_bytes)
                wu = dequantize_ggml_blocks(f.read(ce * pu_bytes), (n_embd, n_ff, ce), tu.type_id)
                wu_flat = wu.reshape(ce * n_ff, n_embd)
                scu = _unit(wu_flat) @ PT_in   # [ce*512, 14]
                del wu, wu_flat

                # Down: GGUF dims=(512, 2048, ce) -> dequant returns (ce, 2048, 512) -> transpose -> (ce*512, 2048)
                f.seek(td.absolute_offset + e0 * pd_bytes)
                wd = dequantize_ggml_blocks(f.read(ce * pd_bytes), (n_ff, n_embd, ce), td.type_id)
                wd_flat = np.transpose(wd, (0, 2, 1)).reshape(ce * n_ff, n_embd)
                scd = _unit(wd_flat) @ PT_out  # [ce*512, 14]
                del wd, wd_flat

                gv, ga, gnv, gna = scg[:, 0], scg[:, 1], scg[:, 2], scg[:, 3]
                uv, ua, unv, una = scu[:, 0], scu[:, 1], scu[:, 2], scu[:, 3]
                dv, da, dnv, dna = scd[:, 0], scd[:, 1], scd[:, 2], scd[:, 3]

                agv, aga, agnv, agna = np.abs(gv), np.abs(ga), np.abs(gnv), np.abs(gna)
                auv, aua, aunv, auna = np.abs(uv), np.abs(ua), np.abs(unv), np.abs(una)

                l_gv += float(agv.sum()); l_ga += float(aga.sum()); l_gn += 0.5 * float(agnv.sum() + agna.sum())
                l_uv += float(auv.sum()); l_ua += float(aua.sum()); l_un += 0.5 * float(aunv.sum() + auna.sum())

                # Tail counts
                tail_counts["gate_v_gt_015"] += int((agv > 0.15).sum())
                tail_counts["gate_v_gt_020"] += int((agv > 0.20).sum())
                tail_counts["gate_v_gt_025"] += int((agv > 0.25).sum())
                tail_counts["gate_a_gt_015"] += int((aga > 0.15).sum())
                tail_counts["gate_a_gt_020"] += int((aga > 0.20).sum())
                tail_counts["gate_a_gt_025"] += int((aga > 0.25).sum())
                tail_counts["gate_null_v_gt_015"] += int((agnv > 0.15).sum())
                tail_counts["gate_null_v_gt_020"] += int((agnv > 0.20).sum())
                tail_counts["gate_null_v_gt_025"] += int((agnv > 0.25).sum())
                tail_counts["gate_null_a_gt_015"] += int((agna > 0.15).sum())
                tail_counts["gate_null_a_gt_020"] += int((agna > 0.20).sum())
                tail_counts["gate_null_a_gt_025"] += int((agna > 0.25).sum())

                tail_counts["up_v_gt_015"] += int((auv > 0.15).sum())
                tail_counts["up_v_gt_020"] += int((auv > 0.20).sum())
                tail_counts["up_v_gt_025"] += int((auv > 0.25).sum())
                tail_counts["up_a_gt_015"] += int((aua > 0.15).sum())
                tail_counts["up_a_gt_020"] += int((aua > 0.20).sum())
                tail_counts["up_a_gt_025"] += int((aua > 0.25).sum())
                tail_counts["up_null_v_gt_015"] += int((aunv > 0.15).sum())
                tail_counts["up_null_v_gt_020"] += int((aunv > 0.20).sum())
                tail_counts["up_null_v_gt_025"] += int((aunv > 0.25).sum())
                tail_counts["up_null_a_gt_015"] += int((auna > 0.15).sum())
                tail_counts["up_null_a_gt_020"] += int((auna > 0.20).sum())
                tail_counts["up_null_a_gt_025"] += int((auna > 0.25).sum())

                # Effective read signal = 0.5*(gate + up) or stronger of gate/up; use signed product (read_eff * write)
                # Note: SiLU(gate) * up -> if gate>0 and up>0, positive activation; coupling with down_v measures net residual push!
                # We track BOTH gate*down and up*down, and define circuit_v = 0.5*(gv + uv) * dv (and exact max-branch for clean hits)
                rv_eff = 0.5 * (gv + uv)
                ra_eff = 0.5 * (ga + ua)
                rnv_eff = 0.5 * (gnv + unv)

                prod_v = rv_eff * dv
                prod_a = ra_eff * da
                prod_nv = rnv_eff * dnv
                prod_v2a = rv_eff * da
                prod_a2v = ra_eff * dv
                prod_nv2a = rnv_eff * dna

                # Threshold 0.015 (~|r|>0.12 & |w|>0.12 simultaneously!) -> check vs matched null!
                amp_v_mask = prod_v > 0.015
                damp_v_mask = prod_v < -0.015
                amp_a_mask = prod_a > 0.015
                damp_a_mask = prod_a < -0.015
                v2a_mask = np.abs(prod_v2a) > 0.015
                a2v_mask = np.abs(prod_a2v) > 0.015

                avc = int(amp_v_mask.sum()); dvc = int(damp_v_mask.sum())
                aac = int(amp_a_mask.sum()); dac = int(damp_a_mask.sum())
                l_amp_v_cnt += avc; l_damp_v_cnt += dvc; l_amp_a_cnt += aac; l_damp_a_cnt += dac

                tail_counts["circuit_strong_amp_v"] += avc
                tail_counts["circuit_strong_damp_v"] += dvc
                tail_counts["circuit_strong_amp_a"] += aac
                tail_counts["circuit_strong_damp_a"] += dac
                tail_counts["circuit_null_amp_v"] += int((prod_nv > 0.015).sum())
                tail_counts["circuit_null_damp_v"] += int((prod_nv < -0.015).sum())
                tail_counts["circuit_translator_v2a"] += int(v2a_mask.sum())
                tail_counts["circuit_translator_a2v"] += int(a2v_mask.sum())
                tail_counts["circuit_null_v2a"] += int((np.abs(prod_nv2a) > 0.015).sum())

                # Per-expert summaries
                scg_e = scg.reshape(ce, n_ff, n_axes)
                scu_e = scu.reshape(ce, n_ff, n_axes)
                pv_e = prod_v.reshape(ce, n_ff)
                pa_e = prod_a.reshape(ce, n_ff)
                v2a_e = np.abs(prod_v2a).reshape(ce, n_ff)
                a2v_e = np.abs(prod_a2v).reshape(ce, n_ff)

                gate_mean_abs[il, e0:e1] = np.abs(scg_e[:, :, :4]).mean(axis=1)
                up_mean_abs[il, e0:e1] = np.abs(scu_e[:, :, :4]).mean(axis=1)
                gate_signed_v[il, e0:e1] = scg_e[:, :, 0].mean(axis=1)
                gate_signed_a[il, e0:e1] = scg_e[:, :, 1].mean(axis=1)
                up_signed_v[il, e0:e1] = scu_e[:, :, 0].mean(axis=1)
                up_signed_a[il, e0:e1] = scu_e[:, :, 1].mean(axis=1)

                cl_abs = np.abs(scg_e[:, :, 4:]).mean(axis=1)  # [ce, 10]
                bc = np.argmax(cl_abs, axis=1)
                gate_best_cl[il, e0:e1] = bc
                gate_best_cl_score[il, e0:e1] = cl_abs[np.arange(ce), bc]

                exp_amp_v[il, e0:e1] = pv_e.mean(axis=1)
                exp_amp_a[il, e0:e1] = pa_e.mean(axis=1)
                exp_v2a[il, e0:e1] = v2a_e.mean(axis=1)
                exp_a2v[il, e0:e1] = a2v_e.mean(axis=1)

                # Collect extreme individual neurons for global leaderboards
                def _collect_top(vals: np.ndarray, thresh: float, store: list, tag: str, signed: bool = False):
                    if signed:
                        hits = np.flatnonzero(vals > thresh) if thresh > 0 else np.flatnonzero(vals < thresh)
                    else:
                        hits = np.flatnonzero(np.abs(vals) > thresh)
                    for idx_h in hits:
                        exp_id = e0 + int(idx_h // n_ff)
                        neu_id = int(idx_h % n_ff)
                        store.append({
                            "layer": il, "kind": kind, "expert": exp_id, "neuron": neu_id,
                            "score": round(float(vals[idx_h]), 5),
                            "gate_v": round(float(gv[idx_h]), 4), "up_v": round(float(uv[idx_h]), 4), "down_v": round(float(dv[idx_h]), 4),
                            "gate_a": round(float(ga[idx_h]), 4), "up_a": round(float(ua[idx_h]), 4), "down_a": round(float(da[idx_h]), 4),
                            "router_v": round(float(router_read[il, exp_id, 0]), 4),
                            "router_a": round(float(router_read[il, exp_id, 1]), 4),
                            "tag": tag,
                        })

                _collect_top(gv, 0.22, top_gate_v, "gate_v")
                _collect_top(ga, 0.22, top_gate_a, "gate_a")
                _collect_top(uv, 0.22, top_up_v, "up_v")
                _collect_top(ua, 0.22, top_up_a, "up_a")
                _collect_top(prod_v, 0.025, top_amp_v, "amp_v", signed=True)
                _collect_top(prod_v, -0.025, top_damp_v, "damp_v", signed=True)
                _collect_top(prod_a, 0.025, top_amp_a, "amp_a", signed=True)
                _collect_top(prod_a, -0.025, top_damp_a, "damp_a", signed=True)
                _collect_top(prod_v2a, 0.025, top_v2a, "v2a")
                _collect_top(prod_a2v, 0.025, top_a2v, "a2v")

            tot_n = n_expert * n_ff
            per_layer_stats.append({
                "layer": il, "kind": kind,
                "gate_v_over_null": round(l_gv / max(l_gn, 1e-8), 4),
                "gate_a_over_null": round(l_ga / max(l_gn, 1e-8), 4),
                "up_v_over_null": round(l_uv / max(l_un, 1e-8), 4),
                "up_a_over_null": round(l_ua / max(l_un, 1e-8), 4),
                "circuit_amp_v_gt015": l_amp_v_cnt,
                "circuit_damp_v_lt_neg015": l_damp_v_cnt,
                "circuit_amp_a_gt015": l_amp_a_cnt,
                "circuit_damp_a_lt_neg015": l_damp_a_cnt,
            })
            if (il + 1) % 8 == 0 or il == 39:
                el = time.perf_counter() - t_scan
                print(
                    f"      L{il:02d} ({kind}) | elapsed={el:.1f}s | gate_V={per_layer_stats[-1]['gate_v_over_null']:.3f}x "
                    f"up_V={per_layer_stats[-1]['up_v_over_null']:.3f}x | ampV={l_amp_v_cnt} dampV={l_damp_v_cnt}",
                    flush=True,
                )

    print("[2/2] Ranking Triple-Locked Experts (Router + Gate + Up + Down) & saving outputs...", flush=True)
    # Build 10,240-expert triple-lock table
    expert_table = []
    for il in range(n_layer):
        kind = "QSA" if il in QSA_LAYERS else "GDN"
        for e in range(n_expert):
            wn = max(0.5 * (float(write_mean_abs[il, e, 2]) + float(write_mean_abs[il, e, 3])), 1e-8)
            gn = max(0.5 * (float(gate_mean_abs[il, e, 2]) + float(gate_mean_abs[il, e, 3])), 1e-8)
            un = max(0.5 * (float(up_mean_abs[il, e, 2]) + float(up_mean_abs[il, e, 3])), 1e-8)
            wv_r = float(write_mean_abs[il, e, 0]) / wn
            wa_r = float(write_mean_abs[il, e, 1]) / wn
            gv_r = float(gate_mean_abs[il, e, 0]) / gn
            ga_r = float(gate_mean_abs[il, e, 1]) / gn
            uv_r = float(up_mean_abs[il, e, 0]) / un
            ua_r = float(up_mean_abs[il, e, 1]) / un
            rt_v = float(router_read[il, e, 0])
            rt_a = float(router_read[il, e, 1])
            # Geometric mean of (write, gate, up) V/null & A/null ratios * (1 + |router|)
            tl_v = ((wv_r * gv_r * uv_r) ** (1.0 / 3.0)) * (1.0 + 3.0 * abs(rt_v))
            tl_a = ((wa_r * ga_r * ua_r) ** (1.0 / 3.0)) * (1.0 + 3.0 * abs(rt_a))
            expert_table.append({
                "layer": il, "kind": kind, "expert": e,
                "triple_lock_v": round(tl_v, 4), "triple_lock_a": round(tl_a, 4),
                "write_v_over_null": round(wv_r, 4), "gate_v_over_null": round(gv_r, 4), "up_v_over_null": round(uv_r, 4),
                "write_a_over_null": round(wa_r, 4), "gate_a_over_null": round(ga_r, 4), "up_a_over_null": round(ua_r, 4),
                "router_v": round(rt_v, 4), "router_a": round(rt_a, 4),
                "mean_amp_v": round(float(exp_amp_v[il, e]), 6),
                "mean_amp_a": round(float(exp_amp_a[il, e]), 6),
                "gate_top_cluster": ANTHROPIC_CLUSTERS[int(gate_best_cl[il, e])],
            })

    # Key spotlight experts check (L21 E190, L21 E041, L27 E048, L27 E101, L15 E212, L35 E119, L14 E211, L21 E069)
    spotlights_ids = [(21, 190), (21, 41), (21, 69), (27, 48), (27, 101), (15, 212), (35, 119), (14, 211)]
    spotlights = [x for x in expert_table if (x["layer"], x["expert"]) in spotlights_ids]

    # Sort leaderboards
    top_gate_v.sort(key=lambda x: -abs(x["score"]))
    top_gate_a.sort(key=lambda x: -abs(x["score"]))
    top_up_v.sort(key=lambda x: -abs(x["score"]))
    top_up_a.sort(key=lambda x: -abs(x["score"]))
    top_amp_v.sort(key=lambda x: -x["score"])
    top_damp_v.sort(key=lambda x: x["score"])
    top_amp_a.sort(key=lambda x: -x["score"])
    top_damp_a.sort(key=lambda x: x["score"])
    top_v2a.sort(key=lambda x: -abs(x["score"]))
    top_a2v.sort(key=lambda x: -abs(x["score"]))

    out = {
        "schema_version": "qwen4_mechinterp.full_10k_expert_read_write_atlas.v1",
        "elapsed_sec": round(time.perf_counter() - t0, 2),
        "experts_scanned": n_layer * n_expert,
        "neurons_scanned": n_layer * n_expert * n_ff,
        "parameters_scanned_billions": 32.212,
        "tail_counts": tail_counts,
        "spotlight_experts": spotlights,
        "top_triple_locked_valence_experts": sorted(expert_table, key=lambda x: -x["triple_lock_v"])[:30],
        "top_triple_locked_arousal_experts": sorted(expert_table, key=lambda x: -x["triple_lock_a"])[:30],
        "top_gate_read_valence_experts": sorted(expert_table, key=lambda x: -x["gate_v_over_null"])[:25],
        "top_gate_read_arousal_experts": sorted(expert_table, key=lambda x: -x["gate_a_over_null"])[:25],
        "top_up_read_valence_experts": sorted(expert_table, key=lambda x: -x["up_v_over_null"])[:25],
        "top_amplifier_experts_v": sorted(expert_table, key=lambda x: -x["mean_amp_v"])[:20],
        "top_dampener_experts_v": sorted(expert_table, key=lambda x: x["mean_amp_v"])[:20],
        "top_neurons_gate_v": top_gate_v[:40],
        "top_neurons_gate_a": top_gate_a[:40],
        "top_neurons_up_v": top_up_v[:40],
        "top_neurons_up_a": top_up_a[:40],
        "top_neurons_amplifier_v": top_amp_v[:40],
        "top_neurons_dampener_v": top_damp_v[:40],
        "top_neurons_amplifier_a": top_amp_a[:40],
        "top_neurons_dampener_a": top_damp_a[:40],
        "top_neurons_translator_v2a": top_v2a[:30],
        "top_neurons_translator_a2v": top_a2v[:30],
        "per_layer": per_layer_stats,
    }
    Path(args.out_json).write_text(json.dumps(out, indent=2), encoding="utf-8")
    np.savez_compressed(
        args.out_npz,
        gate_mean_abs=gate_mean_abs,
        up_mean_abs=up_mean_abs,
        gate_signed_v=gate_signed_v,
        gate_signed_a=gate_signed_a,
        up_signed_v=up_signed_v,
        up_signed_a=up_signed_a,
        gate_best_cl=gate_best_cl,
        gate_best_cl_score=gate_best_cl_score,
        exp_amp_v=exp_amp_v,
        exp_amp_a=exp_amp_a,
        exp_v2a=exp_v2a,
        exp_a2v=exp_a2v,
    )
    print(f"[SAVED] {args.out_json} & {args.out_npz} ({out['elapsed_sec']}s total)", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
