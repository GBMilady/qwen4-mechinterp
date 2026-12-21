#!/usr/bin/env python3
"""0-GPU True Layer-Local 5.27M Weight Atlas (Write + Read Sides) for Qwen4-35B-A3B-Cyber.

Closes Gap 1 & Gap 2 of our Phase 1 audit with ZERO GPU RAM (<200 MB host RAM, ~95s):
  - Instead of projecting early/mid layers through L39's unembedding matrix (`output.weight`,
    which misses 53 multi-token emotions and distorts rotated early/mid residual frames),
    we project EVERY layer `il = 0..39` onto its OWN native Phase 1 dynamic residual frame
    from `phase2_steering_pack.npz`:
      * Write-side weights (`ffn_down_shexp`, `ffn_down_exps`) -> projected into layer `il` residual frame.
      * Read-side weights (`ffn_gate_inp`, `ffn_gate_shexp`, `ffn_up_shexp`, `ffn_gate_inp_shexp`,
        plus targeted `ffn_gate_exps`/`ffn_up_exps` on top emotional experts) -> projected into
        layer `max(0, il - 1)` input residual frame!
  - 14 projection axes per layer:
      [0] Valence (`va_axes_v[il]`)
      [1] Arousal (`va_axes_a[il]`)
      [2] Matched layer-local orthogonal random null V (`rand_v[il]` ⊥ all 12 emotion axes)
      [3] Matched layer-local orthogonal random null A (`rand_a[il]` ⊥ all 12 emotion axes + rand_v)
      [4..13] All 10 Anthropic Table 12 emotion cluster centroids in layer `il`'s native basis.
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
from inspect_gguf_map import read_gguf_kv  # noqa: E402

DEFAULT_GGUF = "/Volumes/External NVMe/Models/Qwen4-35B-A3B-Cyber-Q4_K_M.gguf"
DEFAULT_LEXICON = "/Volumes/External NVMe/Development/qwen4-mechinterp/data/emotion_lexicon_171.json"
DEFAULT_PACK = "/Volumes/External NVMe/Development/qwen4-mechinterp/results/phase1_v1_m3pro/phase2_steering_pack.npz"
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


def _build_layer_basis(
    pack: Any,
    emo_to_cluster: dict[str, str],
    seed: int = 20261221,
) -> tuple[np.ndarray, list[str]]:
    """Return P_layers [40, 14, 2048] float32 unit projection matrices (one per layer)."""
    va_v = pack["va_axes_v"].astype(np.float64)        # [40, 2048]
    va_a = pack["va_axes_a"].astype(np.float64)        # [40, 2048]
    l179 = pack["l179_dirs"].astype(np.float64)        # [40, 179, 2048]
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
        c_vecs = []
        for cname in ANTHROPIC_CLUSTERS:
            idxs = cl_indices[cname]
            c_vecs.append(_unit(l179[il, idxs].mean(axis=0)))
        C_mat = np.stack(c_vecs, axis=0)  # [10, 2048]

        # Build orthonormal basis of span(wv, wa, C_mat) so random nulls are strictly orthogonal to ALL 12 axes!
        span = np.vstack([wv[None, :], wa[None, :], C_mat])
        U_span, s_span, Vt_span = np.linalg.svd(span, full_matrices=False)
        keep = s_span > 1e-8
        Q = Vt_span[keep]  # [r, 2048] orthonormal rows

        r1 = rng.standard_normal(d)
        r1 = r1 - (r1 @ Q.T) @ Q
        r1 = _unit(r1)
        r2 = rng.standard_normal(d)
        r2 = r2 - (r2 @ Q.T) @ Q - float(r2 @ r1) * r1
        r2 = _unit(r2)

        P_layers[il, 0] = wv.astype(np.float32)
        P_layers[il, 1] = wa.astype(np.float32)
        P_layers[il, 2] = r1.astype(np.float32)
        P_layers[il, 3] = r2.astype(np.float32)
        P_layers[il, 4:] = C_mat.astype(np.float32)

    return P_layers, axis_names


def _decode_single_expert_2d(idx, tensor_name: str, expert_id: int, n_expert: int, d0: int, d1: int) -> np.ndarray:
    """Seek-read and dequantize ONE expert slice from a 3D (d0, d1, n_expert) tensor -> (d1, d0) float32."""
    tinfo = idx.tensors[tensor_name]
    per_exp_bytes = tinfo.nbytes // n_expert
    with Path(tinfo.shard_source).open("rb") as f:
        f.seek(tinfo.absolute_offset + expert_id * per_exp_bytes)
        raw = f.read(per_exp_bytes)
    arr = dequantize_ggml_blocks(raw, (d0, d1, 1), tinfo.type_id)[0]  # (d1, d0)
    return arr.astype(np.float32)


def main() -> int:
    ap = argparse.ArgumentParser(description="0-GPU True Layer-Local 5.27M Weight Atlas (Write + Read)")
    ap.add_argument("--gguf", default=DEFAULT_GGUF)
    ap.add_argument("--lexicon", default=DEFAULT_LEXICON)
    ap.add_argument("--pack", default=DEFAULT_PACK)
    ap.add_argument("--out-json", default="/Volumes/External NVMe/Development/qwen4-mechinterp/results/phase1_v1_m3pro/layer_local_weight_atlas_5m.json")
    ap.add_argument("--out-npz", default="/Volumes/External NVMe/Development/qwen4-mechinterp/results/phase1_v1_m3pro/layer_local_weight_scores.npz")
    ap.add_argument("--chunk-experts", type=int, default=32)
    args = ap.parse_args()

    t0 = time.perf_counter()
    lex = json.loads(Path(args.lexicon).read_text(encoding="utf-8"))
    emo_to_cluster = {e["emotion"]: e["cluster_name"] for e in lex["emotions"]}

    print("[1/4] Building per-layer native 14-axis residual bases (Valence, Arousal, 2x Null, 10 Clusters)...", flush=True)
    pack = np.load(args.pack, allow_pickle=True)
    P_layers, axis_names = _build_layer_basis(pack, emo_to_cluster)
    n_layer, n_axes, n_embd = P_layers.shape

    print(f"[2/4] Opening GGUF index (0-GPU local seek): {args.gguf}", flush=True)
    idx = open_gguf_index(args.gguf, load_vocab=False)
    _, _, full_kv = read_gguf_kv(Path(args.gguf))
    arch = full_kv.get("general.architecture", "qwen4exp")
    n_ff_sh = int(full_kv.get(f"{arch}.expert_shared_feed_forward_length", 512))
    n_ff_exp = int(full_kv.get(f"{arch}.expert_feed_forward_length", 512))
    n_expert = int(full_kv.get(f"{arch}.expert_count", 256))
    recr = full_kv.get(f"{arch}.recurrent_layers", [])
    ple_layers = set(full_kv.get(f"{arch}.ple.layers", [1]))

    # Arrays saved to npz for exact static-vs-dynamic correlation in Stage 1B
    shexp_write = np.zeros((n_layer, n_ff_sh, n_axes), dtype=np.float32)
    shexp_read_gate = np.zeros((n_layer, n_ff_sh, n_axes), dtype=np.float32)
    shexp_read_up = np.zeros((n_layer, n_ff_sh, n_axes), dtype=np.float32)
    shexp_sig_gate = np.zeros((n_layer, n_axes), dtype=np.float32)
    router_read = np.zeros((n_layer, n_expert, n_axes), dtype=np.float32)
    expert_mean_abs = np.zeros((n_layer, n_expert, 4), dtype=np.float32)  # mean|V|, mean|A|, mean|nullV|, mean|nullA|
    expert_signed_v = np.zeros((n_layer, n_expert), dtype=np.float32)
    expert_signed_a = np.zeros((n_layer, n_expert), dtype=np.float32)
    expert_best_cl = np.zeros((n_layer, n_expert), dtype=np.int32)
    expert_best_cl_score = np.zeros((n_layer, n_expert), dtype=np.float32)

    routed_tail = {
        "val_gt_015": 0, "val_gt_020": 0, "val_gt_025": 0,
        "aro_gt_015": 0, "aro_gt_020": 0, "aro_gt_025": 0,
        "null_v_gt_015": 0, "null_v_gt_020": 0, "null_v_gt_025": 0,
        "null_a_gt_015": 0, "null_a_gt_020": 0, "null_a_gt_025": 0,
    }
    routed_top_v: list[dict[str, Any]] = []
    routed_top_a: list[dict[str, Any]] = []
    routed_top_cl: dict[str, list[dict[str, Any]]] = {c: [] for c in ANTHROPIC_CLUSTERS}
    per_layer_stats: list[dict[str, Any]] = []

    print(f"[3/4] Streaming all 5,273,600+ write & read weights across {n_layer} layers in native residual frames...", flush=True)
    t_scan = time.perf_counter()
    for il in range(n_layer):
        kind = "QSA" if il in QSA_LAYERS else "GDN"
        is_ple = il in ple_layers
        il_in = max(0, il - 1)
        PT_out = np.ascontiguousarray(P_layers[il].T)     # [2048, 14] write-side native frame
        PT_in = np.ascontiguousarray(P_layers[il_in].T)   # [2048, 14] read-side native input frame

        # Shared expert WRITE (ffn_down_shexp: [512, 2048])
        w_sh_d, _ = idx.decode_tensor(f"blk.{il}.ffn_down_shexp.weight")
        if w_sh_d.shape == (n_embd, n_ff_sh):
            w_sh_d = w_sh_d.T
        shexp_write[il] = _unit(w_sh_d.astype(np.float32)) @ PT_out

        # Shared expert READ (ffn_gate_shexp & ffn_up_shexp: [512, 2048] after decode)
        w_sh_g, _ = idx.decode_tensor(f"blk.{il}.ffn_gate_shexp.weight")
        if w_sh_g.shape == (n_embd, n_ff_sh):
            w_sh_g = w_sh_g.T
        shexp_read_gate[il] = _unit(w_sh_g.astype(np.float32)) @ PT_in

        w_sh_u, _ = idx.decode_tensor(f"blk.{il}.ffn_up_shexp.weight")
        if w_sh_u.shape == (n_embd, n_ff_sh):
            w_sh_u = w_sh_u.T
        shexp_read_up[il] = _unit(w_sh_u.astype(np.float32)) @ PT_in

        # Shared expert sigmoid gate [2048]
        w_sig, _ = idx.decode_tensor(f"blk.{il}.ffn_gate_inp_shexp.weight")
        shexp_sig_gate[il] = (_unit(w_sig.astype(np.float32).reshape(1, -1)) @ PT_in)[0]

        # MoE Router READ keys (ffn_gate_inp: [256, 2048])
        w_rt, _ = idx.decode_tensor(f"blk.{il}.ffn_gate_inp.weight")
        if w_rt.shape == (n_embd, n_expert):
            w_rt = w_rt.T
        router_read[il] = _unit(w_rt.astype(np.float32)) @ PT_in

        # Routed MoE WRITE (5,242,880 neurons streamed 32 experts/chunk)
        tinfo = idx.tensors[f"blk.{il}.ffn_down_exps.weight"]
        per_exp_bytes = tinfo.nbytes // n_expert
        base_off = tinfo.absolute_offset
        chunk_n = args.chunk_experts

        l_sum_v = l_sum_a = l_sum_nv = l_sum_na = 0.0
        l_max_v = l_max_a = l_max_nv = l_max_na = 0.0
        l_gt15_v = l_gt15_a = l_gt15_nv = l_gt15_na = 0

        with Path(tinfo.shard_source).open("rb") as f:
            for e0 in range(0, n_expert, chunk_n):
                e1 = min(e0 + chunk_n, n_expert)
                ce = e1 - e0
                f.seek(base_off + e0 * per_exp_bytes)
                raw = f.read(ce * per_exp_bytes)
                w_ch = dequantize_ggml_blocks(raw, (n_ff_exp, n_embd, ce), tinfo.type_id)
                w_ch = np.transpose(w_ch, (0, 2, 1)).reshape(ce * n_ff_exp, n_embd)
                sc = _unit(w_ch) @ PT_out  # [ce*512, 14]

                sv, sa, snv, sna = sc[:, 0], sc[:, 1], sc[:, 2], sc[:, 3]
                asv, asa, asnv, asna = np.abs(sv), np.abs(sa), np.abs(snv), np.abs(sna)

                l_sum_v += float(asv.sum())
                l_sum_a += float(asa.sum())
                l_sum_nv += float(asnv.sum())
                l_sum_na += float(asna.sum())
                l_max_v = max(l_max_v, float(asv.max()))
                l_max_a = max(l_max_a, float(asa.max()))
                l_max_nv = max(l_max_nv, float(asnv.max()))
                l_max_na = max(l_max_na, float(asna.max()))

                g15v = int((asv > 0.15).sum())
                g15a = int((asa > 0.15).sum())
                g15nv = int((asnv > 0.15).sum())
                g15na = int((asna > 0.15).sum())
                l_gt15_v += g15v; l_gt15_a += g15a; l_gt15_nv += g15nv; l_gt15_na += g15na

                routed_tail["val_gt_015"] += g15v
                routed_tail["val_gt_020"] += int((asv > 0.20).sum())
                routed_tail["val_gt_025"] += int((asv > 0.25).sum())
                routed_tail["aro_gt_015"] += g15a
                routed_tail["aro_gt_020"] += int((asa > 0.20).sum())
                routed_tail["aro_gt_025"] += int((asa > 0.25).sum())
                routed_tail["null_v_gt_015"] += g15nv
                routed_tail["null_v_gt_020"] += int((asnv > 0.20).sum())
                routed_tail["null_v_gt_025"] += int((asnv > 0.25).sum())
                routed_tail["null_a_gt_015"] += g15na
                routed_tail["null_a_gt_020"] += int((asna > 0.20).sum())
                routed_tail["null_a_gt_025"] += int((asna > 0.25).sum())

                # Expert collective stats
                sc3 = sc.reshape(ce, n_ff_exp, n_axes)
                expert_mean_abs[il, e0:e1, 0] = np.mean(np.abs(sc3[:, :, 0]), axis=1)
                expert_mean_abs[il, e0:e1, 1] = np.mean(np.abs(sc3[:, :, 1]), axis=1)
                expert_mean_abs[il, e0:e1, 2] = np.mean(np.abs(sc3[:, :, 2]), axis=1)
                expert_mean_abs[il, e0:e1, 3] = np.mean(np.abs(sc3[:, :, 3]), axis=1)
                expert_signed_v[il, e0:e1] = np.mean(sc3[:, :, 0], axis=1)
                expert_signed_a[il, e0:e1] = np.mean(sc3[:, :, 1], axis=1)
                cl_means = np.mean(np.abs(sc3[:, :, 4:]), axis=1)  # [ce, 10]
                bc = np.argmax(cl_means, axis=1)
                expert_best_cl[il, e0:e1] = bc
                expert_best_cl_score[il, e0:e1] = cl_means[np.arange(ce), bc]

                # Harvest high-alignment individual routed neurons (>0.19)
                for idx_local in np.where(asv > 0.19)[0]:
                    ex = e0 + int(idx_local // n_ff_exp)
                    nu = int(idx_local % n_ff_exp)
                    routed_top_v.append({"layer": il, "kind": kind, "expert": ex, "neuron": nu,
                                         "val_cos": round(float(sv[idx_local]), 4),
                                         "aro_cos": round(float(sa[idx_local]), 4),
                                         "router_val": round(float(router_read[il, ex, 0]), 4)})
                for idx_local in np.where(asa > 0.19)[0]:
                    ex = e0 + int(idx_local // n_ff_exp)
                    nu = int(idx_local % n_ff_exp)
                    routed_top_a.append({"layer": il, "kind": kind, "expert": ex, "neuron": nu,
                                         "aro_cos": round(float(sa[idx_local]), 4),
                                         "val_cos": round(float(sv[idx_local]), 4),
                                         "router_aro": round(float(router_read[il, ex, 1]), 4)})
                for ci, cname in enumerate(ANTHROPIC_CLUSTERS):
                    cs = sc[:, 4 + ci]
                    ac = np.abs(cs)
                    for idx_local in np.where(ac > 0.21)[0]:
                        ex = e0 + int(idx_local // n_ff_exp)
                        nu = int(idx_local % n_ff_exp)
                        routed_top_cl[cname].append({"layer": il, "kind": kind, "expert": ex, "neuron": nu,
                                                     "cluster_cos": round(float(cs[idx_local]), 4),
                                                     "val_cos": round(float(sv[idx_local]), 4),
                                                     "aro_cos": round(float(sa[idx_local]), 4)})
                del w_ch, sc, sc3

        n_routed_l = n_expert * n_ff_exp
        sh_v, sh_a, sh_nv, sh_na = [shexp_write[il, :, c] for c in range(4)]
        sh_gv, sh_uv = shexp_read_gate[il, :, 0], shexp_read_up[il, :, 0]
        rt_v, rt_a, rt_nv, rt_na = [router_read[il, :, c] for c in range(4)]

        per_layer_stats.append({
            "layer": il, "kind": kind, "is_ple": is_ple,
            "shexp_write_gt015_v": int((np.abs(sh_v) > 0.15).sum()),
            "shexp_write_gt015_null_v": int((np.abs(sh_nv) > 0.15).sum()),
            "shexp_write_max_v": round(float(np.abs(sh_v).max()), 4),
            "shexp_write_max_a": round(float(np.abs(sh_a).max()), 4),
            "shexp_read_gate_gt015_v": int((np.abs(sh_gv) > 0.15).sum()),
            "shexp_read_up_gt015_v": int((np.abs(sh_uv) > 0.15).sum()),
            "shexp_sig_gate_v": round(float(shexp_sig_gate[il, 0]), 4),
            "shexp_sig_gate_a": round(float(shexp_sig_gate[il, 1]), 4),
            "router_read_gt015_v": int((np.abs(rt_v) > 0.15).sum()),
            "router_read_gt015_null_v": int((np.abs(rt_nv) > 0.15).sum()),
            "router_read_max_v": round(float(np.abs(rt_v).max()), 4),
            "router_read_max_a": round(float(np.abs(rt_a).max()), 4),
            "routed_write_gt015_v": l_gt15_v,
            "routed_write_gt015_null_v": l_gt15_nv,
            "routed_write_gt015_a": l_gt15_a,
            "routed_write_gt015_null_a": l_gt15_na,
            "routed_write_max_v": round(l_max_v, 4),
            "routed_write_max_a": round(l_max_a, 4),
            "routed_val_over_null": round(l_sum_v / max(l_sum_nv, 1e-12), 4),
            "routed_aro_over_null": round(l_sum_a / max(l_sum_na, 1e-12), 4),
        })
        if (il + 1) % 8 == 0 or il == n_layer - 1:
            print(f"      L{il:02d} ({kind}) done ({time.perf_counter()-t_scan:.1f}s) | "
                  f"shexp_w>0.15 V={per_layer_stats[-1]['shexp_write_gt015_v']} (null {per_layer_stats[-1]['shexp_write_gt015_null_v']}) | "
                  f"routed_w>0.15 V={l_gt15_v} (null {l_gt15_nv}) A={l_gt15_a} (null {l_gt15_na})", flush=True)
        gc.collect()

    # Sort & cap global lists
    routed_top_v.sort(key=lambda r: abs(r["val_cos"]), reverse=True)
    routed_top_a.sort(key=lambda r: abs(r["aro_cos"]), reverse=True)
    for cname in ANTHROPIC_CLUSTERS:
        routed_top_cl[cname].sort(key=lambda r: abs(r["cluster_cos"]), reverse=True)
        routed_top_cl[cname] = routed_top_cl[cname][:20]

    # Top shared-expert neurons (write + read amplifier vs dampener classification!)
    def top_shared_table(axis_idx: int, top_k: int = 30) -> list[dict[str, Any]]:
        w_sc = shexp_write[:, :, axis_idx]
        g_sc = shexp_read_gate[:, :, axis_idx]
        u_sc = shexp_read_up[:, :, axis_idx]
        flat = np.abs(w_sc).ravel()
        top_idx = np.argsort(flat)[-top_k:][::-1]
        out = []
        for fi in top_idx:
            il, nu = int(fi // n_ff_sh), int(fi % n_ff_sh)
            kind = "QSA" if il in QSA_LAYERS else "GDN"
            wv, gv, uv = float(w_sc[il, nu]), float(g_sc[il, nu]), float(u_sc[il, nu])
            read_prod = gv * uv
            role = "amplifier" if (wv * uv > 0) else "dampener"
            out.append({
                "layer": il, "kind": kind, "neuron": nu,
                "write_cos": round(wv, 4),
                "read_gate_cos": round(gv, 4),
                "read_up_cos": round(uv, 4),
                "role_up_x_down": role,
                "read_gate_x_up": round(read_prod, 5),
            })
        return out

    # Top MoE experts by collective native-frame mean|V| over null AND by router key alignment
    exp_list = []
    for il in range(n_layer):
        kind = "QSA" if il in QSA_LAYERS else "GDN"
        for ex in range(n_expert):
            mv = float(expert_mean_abs[il, ex, 0])
            ma = float(expert_mean_abs[il, ex, 1])
            mnv = float(expert_mean_abs[il, ex, 2])
            mna = float(expert_mean_abs[il, ex, 3])
            exp_list.append({
                "layer": il, "kind": kind, "expert": ex,
                "mean_abs_v": round(mv, 5), "null_mean_abs_v": round(mnv, 5),
                "v_over_null": round(mv / max(mnv, 1e-12), 4),
                "signed_v": round(float(expert_signed_v[il, ex]), 5),
                "mean_abs_a": round(ma, 5), "a_over_null": round(ma / max(mna, 1e-12), 4),
                "router_v": round(float(router_read[il, ex, 0]), 4),
                "router_a": round(float(router_read[il, ex, 1]), 4),
                "top_cluster": ANTHROPIC_CLUSTERS[int(expert_best_cl[il, ex])],
                "top_cluster_mean_abs": round(float(expert_best_cl_score[il, ex]), 5),
            })
    by_exp_abs_v = sorted(exp_list, key=lambda r: r["mean_abs_v"], reverse=True)[:30]
    by_exp_router_v = sorted(exp_list, key=lambda r: abs(r["router_v"]), reverse=True)[:30]
    by_exp_router_a = sorted(exp_list, key=lambda r: abs(r["router_a"]), reverse=True)[:30]

    # Targeted READ-side (W_gate_exps + W_up_exps) audit on top 24 emotional MoE experts + key Phase 1 experts
    print("[4/4] Running targeted READ-side (W_gate_exps / W_up_exps) audit on top 25 routed MoE experts...", flush=True)
    probe_experts: list[tuple[int, int]] = [(21, 190), (16, 69), (21, 41), (35, 119), (14, 211)]
    for r in by_exp_abs_v[:12] + by_exp_router_v[:12]:
        pair = (r["layer"], r["expert"])
        if pair not in probe_experts:
            probe_experts.append(pair)
    probe_experts = probe_experts[:25]

    routed_read_audit = []
    for il, ex in probe_experts:
        il_in = max(0, il - 1)
        PT_in = np.ascontiguousarray(P_layers[il_in].T)
        wg = _decode_single_expert_2d(idx, f"blk.{il}.ffn_gate_exps.weight", ex, n_expert, n_embd, n_ff_exp)
        wu = _decode_single_expert_2d(idx, f"blk.{il}.ffn_up_exps.weight", ex, n_expert, n_embd, n_ff_exp)
        sg = _unit(wg) @ PT_in
        su = _unit(wu) @ PT_in
        kind = "QSA" if il in QSA_LAYERS else "GDN"
        routed_read_audit.append({
            "layer": il, "kind": kind, "expert": ex,
            "router_v": round(float(router_read[il, ex, 0]), 4),
            "router_a": round(float(router_read[il, ex, 1]), 4),
            "write_mean_abs_v": round(float(expert_mean_abs[il, ex, 0]), 5),
            "write_v_over_null": round(float(expert_mean_abs[il, ex, 0] / max(expert_mean_abs[il, ex, 2], 1e-12)), 4),
            "read_gate_mean_abs_v": round(float(np.mean(np.abs(sg[:, 0]))), 5),
            "read_gate_max_abs_v": round(float(np.max(np.abs(sg[:, 0]))), 4),
            "read_gate_over_null_v": round(float(np.mean(np.abs(sg[:, 0])) / max(np.mean(np.abs(sg[:, 2])), 1e-12)), 4),
            "read_up_mean_abs_v": round(float(np.mean(np.abs(su[:, 0]))), 5),
            "read_up_max_abs_v": round(float(np.max(np.abs(su[:, 0]))), 4),
            "read_up_over_null_v": round(float(np.mean(np.abs(su[:, 0])) / max(np.mean(np.abs(su[:, 2])), 1e-12)), 4),
        })

    # Summary totals
    shexp_tail = {
        "write_val_gt_015": int((np.abs(shexp_write[:, :, 0]) > 0.15).sum()),
        "write_null_v_gt_015": int((np.abs(shexp_write[:, :, 2]) > 0.15).sum()),
        "write_aro_gt_015": int((np.abs(shexp_write[:, :, 1]) > 0.15).sum()),
        "write_null_a_gt_015": int((np.abs(shexp_write[:, :, 3]) > 0.15).sum()),
        "read_gate_val_gt_015": int((np.abs(shexp_read_gate[:, :, 0]) > 0.15).sum()),
        "read_gate_null_v_gt_015": int((np.abs(shexp_read_gate[:, :, 2]) > 0.15).sum()),
        "read_up_val_gt_015": int((np.abs(shexp_read_up[:, :, 0]) > 0.15).sum()),
        "read_up_null_v_gt_015": int((np.abs(shexp_read_up[:, :, 2]) > 0.15).sum()),
    }
    router_tail = {
        "val_gt_015": int((np.abs(router_read[:, :, 0]) > 0.15).sum()),
        "null_v_gt_015": int((np.abs(router_read[:, :, 2]) > 0.15).sum()),
        "aro_gt_015": int((np.abs(router_read[:, :, 1]) > 0.15).sum()),
        "null_a_gt_015": int((np.abs(router_read[:, :, 3]) > 0.15).sum()),
    }

    out = {
        "schema_version": "qwen4_mechinterp.layer_local_weight_atlas_5m.v1",
        "elapsed_sec": round(time.perf_counter() - t0, 2),
        "axes": axis_names,
        "units_scanned": {
            "shexp_write": n_layer * n_ff_sh,
            "shexp_read_gate": n_layer * n_ff_sh,
            "shexp_read_up": n_layer * n_ff_sh,
            "shexp_sig_gates": n_layer,
            "router_keys": n_layer * n_expert,
            "routed_moe_write": n_layer * n_expert * n_ff_exp,
            "routed_moe_read_audited_experts": len(routed_read_audit),
        },
        "tail_counts_vs_layer_local_null": {
            "shared_expert": shexp_tail,
            "router_keys": router_tail,
            "routed_moe_write": routed_tail,
        },
        "per_layer_stats": per_layer_stats,
        "top_shared_write_valence": top_shared_table(0, 30),
        "top_shared_write_arousal": top_shared_table(1, 30),
        "top_shared_write_by_cluster": {cname: top_shared_table(4 + ci, 10) for ci, cname in enumerate(ANTHROPIC_CLUSTERS)},
        "top_routed_write_valence": routed_top_v[:40],
        "top_routed_write_arousal": routed_top_a[:40],
        "top_routed_write_by_cluster": routed_top_cl,
        "top_experts_by_native_mean_abs_v": by_exp_abs_v,
        "top_experts_by_native_router_v": by_exp_router_v,
        "top_experts_by_native_router_a": by_exp_router_a,
        "routed_read_side_audit": routed_read_audit,
    }

    out_j = Path(args.out_json)
    out_j.parent.mkdir(parents=True, exist_ok=True)
    out_j.write_text(json.dumps(out, indent=2) + "\n", encoding="utf-8")

    np.savez_compressed(
        args.out_npz,
        axis_names=np.array(axis_names),
        shexp_write=shexp_write,
        shexp_read_gate=shexp_read_gate,
        shexp_read_up=shexp_read_up,
        shexp_sig_gate=shexp_sig_gate,
        router_read=router_read,
        expert_mean_abs=expert_mean_abs,
        expert_signed_v=expert_signed_v,
        expert_signed_a=expert_signed_a,
    )
    print(f"DONE in {out['elapsed_sec']:.1f}s -> {out_j} & {args.out_npz}", flush=True)
    print("TAIL SUMMARY:", json.dumps(out["tail_counts_vs_layer_local_null"], indent=2), flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
