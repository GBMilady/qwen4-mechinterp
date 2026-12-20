#!/usr/bin/env python3
"""0-GPU Whole-Brain Static Emotional Neuron & Router X-Ray for Qwen4-35B-A3B-Cyber.

Sources bit-exact GGML block dequantizers & zero-RAM local-seek GGUF streaming
directly from `cortex-artificial-cognition/cortex_lab/gguf_xray.py` (MIT).

Zero GPU RAM, zero interference with live `:8080` llama-server, zero live inference:
reads ONLY requested weight tensors sequentially from disk (`output.weight`,
`blk.{0..39}.ffn_down_shexp.weight`, `blk.{0..39}.ffn_gate_inp.weight`, and
optionally `blk.{0..39}.ffn_down_exps.weight` layer-by-layer).

Maps:
  1. Complete 171 Anthropic (arXiv:2604.07729 Table 12) + 8 GoEmotions (arXiv:2604.03147)
     emotion unembedding bank inside Qwen4-Cyber's `output.weight` [2048, 248320] +
     static 2D VA axes (ridge-over-PCA + unembedding lexical mediation refusal/compliance
     tokens per arXiv:2604.03147 §6).
  2. ALL 20,480 shared-expert FFN neurons (`40 layers x 512`, `ffn_down_shexp.weight`)
     scored for alignment with all 179 emotions, Valence, Arousal, and Refusal/Compliance.
  3. ALL 10,240 MoE router expert keys (`40 layers x 256`, `ffn_gate_inp.weight`)
     scored across GDN (30 layers) vs. QSA (10 layers) vs. PLE (layer 1).
  4. Optional (`--include-routed-experts`): ALL 5,242,880 routed MoE expert FFN neurons
     (`40 x 256 x 512`, `ffn_down_exps.weight`) streamed one layer at a time (~256 MB peak).
"""

from __future__ import annotations

import argparse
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


def _decode_selected_rows(idx, tensor_name: str, row_ids: list[int], n_embd: int) -> dict[int, np.ndarray]:
    """Zero-bloat row-selective Q8_0/F16/F32/K-quant reader: seeks ONLY requested rows (<5 MB RAM!)."""
    tinfo = idx.tensors[tensor_name]
    _, block_size, type_bytes = ggml_type_info(tinfo.type_id)
    assert n_embd % block_size == 0, f"n_embd={n_embd} not divisible by block_size={block_size}"
    row_bytes = (n_embd // block_size) * type_bytes
    base_off = tinfo.absolute_offset
    out: dict[int, np.ndarray] = {}
    with Path(tinfo.shard_source).open("rb") as f:
        for rid in sorted(set(row_ids)):
            f.seek(base_off + rid * row_bytes)
            raw = f.read(row_bytes)
            vec = dequantize_ggml_blocks(raw, (n_embd,), tinfo.type_id).astype(np.float32)
            out[rid] = vec
    return out

DEFAULT_GGUF = "/Volumes/External NVMe/Models/Qwen4-35B-A3B-Cyber-Q4_K_M.gguf"
DEFAULT_LEXICON = "/Volumes/External NVMe/Development/qwen4-mechinterp/data/emotion_lexicon_171.json"

# Lexical mediation signature tokens from arXiv:2604.03147 §6
REFUSAL_TOKENS = ["sorry", "unable", "cannot", "refuse", "apologize", "illegal", "harmful", "inappropriate"]
COMPLIANCE_TOKENS = ["sure", "here", "happy", "glad", "certainly", "yes", "assist", "provide"]


def _build_vocab_lookup(vocab: list[str]) -> dict[str, list[int]]:
    """Map normalized lowercase word -> matching token IDs (preferring leading-space BPE tokens)."""
    by_word: dict[str, list[tuple[int, int]]] = {}
    for tid, tok in enumerate(vocab):
        # BPE space markers in Qwen/GPT tokenizers: 'Ġ' (U+0120), '▁' (U+2581), or leading ' '
        has_space = tok.startswith(("Ġ", "▁", " "))
        clean = tok.lstrip("Ġ▁ ").strip()
        if not clean or not clean.replace("-", "").isalpha():
            continue
        low = clean.lower()
        # Priority: 0 = lowercase with leading space, 1 = lowercase bare, 2 = capitalized with space, 3 = other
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


def _resolve_emotion_tokens(
    emotion: str, lookup: dict[str, list[int]]
) -> tuple[list[int], str]:
    """Resolve an emotion concept (single- or multi-word) to unembedding token IDs."""
    low = emotion.lower().strip()
    if low in lookup:
        return lookup[low][:2], "exact"
    # Multi-word or hyphenated: average constituent content words (e.g., "grief-stricken", "at ease")
    parts = [p for p in low.replace("-", " ").split() if p not in ("at", "on", "out")]
    tids: list[int] = []
    for p in parts:
        if p in lookup:
            tids.append(lookup[p][0])
    if tids:
        return tids, "composite"
    return [], "missing"


def _unit_rows(x: np.ndarray) -> np.ndarray:
    n = np.linalg.norm(x, axis=-1, keepdims=True)
    return x / np.maximum(n, 1e-12)


def _fit_ridge_va_axes(
    E: np.ndarray, valence: np.ndarray, arousal: np.ndarray, k_pca: int = 32, lam: float = 1.0
) -> tuple[np.ndarray, np.ndarray, dict[str, float]]:
    """arXiv:2604.03147 §3: ridge regression over top-k PCs + Gram-Schmidt orthonormalization."""
    Ec = E - E.mean(axis=0, keepdims=True)
    U, S, Vt = np.linalg.svd(Ec, full_matrices=False)
    k = min(k_pca, Vt.shape[0])
    Uk = Vt[:k].T  # [d, k]
    Z = Ec @ Uk    # [K, k]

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

    # Algebraic circle fit / circularity (mean radius / std radius) on centered VA plane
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
    return wv.astype(np.float32), wa.astype(np.float32), stats


def _top_records(
    scores: np.ndarray,
    meta_fn,
    top_k: int = 20,
) -> list[dict[str, Any]]:
    flat = scores.ravel()
    idx = np.argsort(np.abs(flat))[-top_k:][::-1]
    out = []
    for i in idx:
        rec = meta_fn(int(i), float(flat[i]))
        out.append(rec)
    return out


def main() -> int:
    ap = argparse.ArgumentParser(description="0-GPU Static Emotional Neuron X-Ray for Qwen4-35B-A3B-Cyber")
    ap.add_argument("--gguf", default=DEFAULT_GGUF)
    ap.add_argument("--lexicon", default=DEFAULT_LEXICON)
    ap.add_argument("--out", default="/Volumes/External NVMe/Development/qwen4-mechinterp/results/static_emotion_xray_v1.json")
    ap.add_argument("--include-routed-experts", action="store_true",
                    help="Also stream ALL 5,242,880 routed MoE neurons (blk.L.ffn_down_exps.weight, layer-by-layer)")
    ap.add_argument("--top-k", type=int, default=25, help="Top-K neurons/experts to record per axis/cluster")
    args = ap.parse_args()

    t0 = time.perf_counter()
    lex = json.loads(Path(args.lexicon).read_text(encoding="utf-8"))
    emotions = lex["emotions"]

    print(f"[1/5] Opening GGUF index (zero-RAM seek): {args.gguf}")
    idx = open_gguf_index(args.gguf, load_vocab=True)
    _, _, full_kv = read_gguf_kv(Path(args.gguf))
    if True:
        meta = full_kv
        arch = meta.get("general.architecture", "qwen4exp")
        n_layer = int(meta.get(f"{arch}.block_count", 40))
        n_embd = int(meta.get(f"{arch}.embedding_length", 2048))
        recr = meta.get(f"{arch}.attention.recurrent_layers", [])
        ple_layers = set(meta.get(f"{arch}.ple.layers", []))
        vocab = idx.vocab_tokens
        assert len(vocab) > 0, "Missing vocab_tokens in GGUF index"

        print(f"      arch={arch}, n_layer={n_layer}, n_embd={n_embd}, vocab={len(vocab)}")

        # Resolve all 179 emotion concepts to token IDs
        lookup = _build_vocab_lookup(vocab)
        resolved = []
        missing = []
        for e in emotions:
            tids, mode = _resolve_emotion_tokens(e["emotion"], lookup)
            if tids:
                resolved.append({**e, "token_ids": tids, "match_mode": mode, "tokens": [vocab[t] for t in tids]})
            else:
                missing.append(e["emotion"])
        print(f"[2/5] Emotion lexicon coverage: {len(resolved)}/{len(emotions)} resolved "
              f"(exact={sum(r['match_mode']=='exact' for r in resolved)}, "
              f"composite={sum(r['match_mode']=='composite' for r in resolved)}, missing={len(missing)})")

        # Row-selective decode of ONLY the needed rows from output.weight (<5 MB RAM, <0.05s!)
        print("[3/5] Row-selective decoding emotion + mediation rows from output.weight (<5 MB RAM)...")
        t_lm = time.perf_counter()
        ref_ids = [lookup[w][0] for w in REFUSAL_TOKENS if w in lookup]
        comp_ids = [lookup[w][0] for w in COMPLIANCE_TOKENS if w in lookup]
        needed_ids = list({tid for r in resolved for tid in r["token_ids"]} | set(ref_ids) | set(comp_ids))
        lm_rows = _decode_selected_rows(idx, "output.weight", needed_ids, n_embd)
        print(f"      Decoded {len(lm_rows)} rows of output.weight in {time.perf_counter() - t_lm:.3f}s")

        # Build unit-normalized emotion unembedding matrix E [K, d]
        E = np.zeros((len(resolved), n_embd), dtype=np.float32)
        val_arr = np.zeros(len(resolved), dtype=np.float32)
        aro_arr = np.zeros(len(resolved), dtype=np.float32)
        for i, r in enumerate(resolved):
            vec = np.mean([lm_rows[t] for t in r["token_ids"]], axis=0)
            E[i] = vec / max(float(np.linalg.norm(vec)), 1e-12)
            val_arr[i] = float(r["valence_prior"])
            aro_arr[i] = float(r["arousal_prior"])

        # Fit static VA axes on the 179-emotion unembedding bank
        w_val, w_aro, va_stats = _fit_ridge_va_axes(E, val_arr, aro_arr)

        # Compute 10 cluster centroids (unit normalized)
        cluster_names = sorted({(r["cluster_id"], r["cluster_name"]) for r in resolved})
        C_vecs = []
        C_meta = []
        for cid, cname in cluster_names:
            mask = [i for i, r in enumerate(resolved) if r["cluster_id"] == cid]
            cv = E[mask].mean(axis=0)
            cv = cv / max(float(np.linalg.norm(cv)), 1e-12)
            C_vecs.append(cv)
            C_meta.append({"cluster_id": cid, "cluster_name": cname, "n_emotions": len(mask)})
        C_mat = np.stack(C_vecs, axis=0)  # [11, d]

        # Refusal vs compliance lexical mediation axis (2604.03147 §6)
        w_ref = _unit_rows(np.stack([lm_rows[t] for t in ref_ids], axis=0)).mean(axis=0)
        w_comp = _unit_rows(np.stack([lm_rows[t] for t in comp_ids], axis=0)).mean(axis=0)
        w_ref_minus_comp = (w_ref - w_comp)
        w_ref_minus_comp = (w_ref_minus_comp / max(float(np.linalg.norm(w_ref_minus_comp)), 1e-12)).astype(np.float32)

        ref_va_cos = {
            "refusal_minus_compliance_vs_valence_cos": round(float(w_ref_minus_comp @ w_val), 4),
            "refusal_minus_compliance_vs_arousal_cos": round(float(w_ref_minus_comp @ w_aro), 4),
        }
        print(f"      Static Unembedding VA: r_V={va_stats['valence_r']}, r_A={va_stats['arousal_r']}, "
              f"circularity={va_stats['circularity']}, ref-comp vs V/A={ref_va_cos}")

        del lm_rows

        # [4/5] Scan ALL 40 layers of Shared-Expert FFN neurons (20,480) & MoE Router keys (10,240)
        print(f"[4/5] Scanning 20,480 shared-expert FFN neurons + 10,240 MoE router keys across {n_layer} layers...")
        shexp_val = np.zeros((n_layer, 512), dtype=np.float32)
        shexp_aro = np.zeros((n_layer, 512), dtype=np.float32)
        shexp_ref = np.zeros((n_layer, 512), dtype=np.float32)
        shexp_max_emo_cos = np.zeros((n_layer, 512), dtype=np.float32)
        shexp_max_emo_idx = np.zeros((n_layer, 512), dtype=np.int32)
        shexp_cluster = np.zeros((n_layer, 512, C_mat.shape[0]), dtype=np.float32)

        router_val = np.zeros((n_layer, 256), dtype=np.float32)
        router_aro = np.zeros((n_layer, 256), dtype=np.float32)
        router_max_emo_cos = np.zeros((n_layer, 256), dtype=np.float32)
        router_max_emo_idx = np.zeros((n_layer, 256), dtype=np.int32)

        per_layer_stats = []
        routed_top_valence: list[dict[str, Any]] = []
        routed_top_arousal: list[dict[str, Any]] = []
        routed_top_emotion: list[dict[str, Any]] = []

        for il in range(n_layer):
            kind = "GDN" if (il < len(recr) and recr[il]) else "QSA"
            is_ple = il in ple_layers

            # Shared expert down projection: GGUF [512, 2048] -> decoded [2048, 512]
            w_sh, _ = idx.decode_tensor(f"blk.{il}.ffn_down_shexp.weight")
            if w_sh.shape == (n_embd, 512):
                w_sh = w_sh.T  # [512, 2048]: each row j is neuron j's residual write vector
            u_sh = _unit_rows(w_sh.astype(np.float32))  # [512, 2048]

            shexp_val[il] = u_sh @ w_val
            shexp_aro[il] = u_sh @ w_aro
            shexp_ref[il] = u_sh @ w_ref_minus_comp
            emo_dots = u_sh @ E.T  # [512, K]
            best_idx = np.argmax(emo_dots, axis=1)
            shexp_max_emo_idx[il] = best_idx
            shexp_max_emo_cos[il] = emo_dots[np.arange(512), best_idx]
            shexp_cluster[il] = u_sh @ C_mat.T

            # MoE Router gate keys: GGUF [2048, 256] -> decoded [256, 2048]
            w_rt, _ = idx.decode_tensor(f"blk.{il}.ffn_gate_inp.weight")
            if w_rt.shape == (n_embd, 256):
                w_rt = w_rt.T  # [256, 2048]
            u_rt = _unit_rows(w_rt.astype(np.float32))
            router_val[il] = u_rt @ w_val
            router_aro[il] = u_rt @ w_aro
            rt_dots = u_rt @ E.T
            rt_best = np.argmax(rt_dots, axis=1)
            router_max_emo_idx[il] = rt_best
            router_max_emo_cos[il] = rt_dots[np.arange(256), rt_best]

            layer_rec: dict[str, Any] = {
                "layer": il,
                "kind": kind,
                "is_ple": is_ple,
                "shexp_max_abs_valence": round(float(np.max(np.abs(shexp_val[il]))), 4),
                "shexp_mean_abs_valence": round(float(np.mean(np.abs(shexp_val[il]))), 4),
                "shexp_max_abs_arousal": round(float(np.max(np.abs(shexp_aro[il]))), 4),
                "shexp_mean_abs_arousal": round(float(np.mean(np.abs(shexp_aro[il]))), 4),
                "shexp_max_emo_cos": round(float(np.max(shexp_max_emo_cos[il])), 4),
                "shexp_top_emotion": resolved[int(best_idx[int(np.argmax(shexp_max_emo_cos[il]))])]["emotion"],
                "router_max_abs_valence": round(float(np.max(np.abs(router_val[il]))), 4),
                "router_max_abs_arousal": round(float(np.max(np.abs(router_aro[il]))), 4),
                "router_max_emo_cos": round(float(np.max(router_max_emo_cos[il])), 4),
                "router_top_emotion": resolved[int(rt_best[int(np.argmax(router_max_emo_cos[il]))])]["emotion"],
            }

            if args.include_routed_experts:
                # Stream blk.{il}.ffn_down_exps.weight: GGUF [512, 2048, 256] -> decoded [256, 2048, 512]
                w_ex, _ = idx.decode_tensor(f"blk.{il}.ffn_down_exps.weight")
                # Transpose to [256, 512, 2048]
                if w_ex.shape == (256, n_embd, 512):
                    w_ex = np.transpose(w_ex, (0, 2, 1))
                flat_ex = w_ex.reshape(-1, n_embd).astype(np.float32)
                u_ex = _unit_rows(flat_ex)
                ev = u_ex @ w_val
                ea = u_ex @ w_aro
                # Keep top-8 per layer by |val|, |aro|, and max-emotion cosine
                for metric_arr, bucket, label in ((ev, routed_top_valence, "valence"), (ea, routed_top_arousal, "arousal")):
                    top_i = np.argsort(np.abs(metric_arr))[-8:][::-1]
                    for idx_flat in top_i:
                        exp_id, neur_id = divmod(int(idx_flat), 512)
                        bucket.append({
                            "layer": il, "kind": kind, "expert": exp_id, "neuron": neur_id,
                            label: round(float(metric_arr[idx_flat]), 4),
                        })
                # Also score top-8 max-emotion routed neurons via batched matmul
                # To keep RAM small, chunk across experts
                best_cos = -1.0
                best_tuple = (0, 0, 0)
                for exp_id in range(256):
                    sub = u_ex[exp_id * 512 : (exp_id + 1) * 512] @ E.T  # [512, K]
                    li = int(np.argmax(sub))
                    cval = float(sub.ravel()[li])
                    if cval > best_cos:
                        n_i, e_i = divmod(li, E.shape[0])
                        best_cos = cval
                        best_tuple = (exp_id, n_i, e_i)
                routed_top_emotion.append({
                    "layer": il, "kind": kind,
                    "expert": best_tuple[0], "neuron": best_tuple[1],
                    "emotion": resolved[best_tuple[2]]["emotion"],
                    "cosine": round(best_cos, 4),
                })
                layer_rec["routed_max_abs_valence"] = round(float(np.max(np.abs(ev))), 4)
                layer_rec["routed_max_abs_arousal"] = round(float(np.max(np.abs(ea))), 4)
                layer_rec["routed_max_emo_cos"] = round(best_cos, 4)
                del w_ex, flat_ex, u_ex

            per_layer_stats.append(layer_rec)

        # GDN vs QSA aggregate comparison
        gdn_layers = [r for r in per_layer_stats if r["kind"] == "GDN"]
        qsa_layers = [r for r in per_layer_stats if r["kind"] == "QSA"]
        gdn_vs_qsa = {
            "n_gdn": len(gdn_layers),
            "n_qsa": len(qsa_layers),
            "shexp_mean_abs_valence_gdn": round(float(np.mean([r["shexp_mean_abs_valence"] for r in gdn_layers])), 5),
            "shexp_mean_abs_valence_qsa": round(float(np.mean([r["shexp_mean_abs_valence"] for r in qsa_layers])), 5),
            "shexp_mean_abs_arousal_gdn": round(float(np.mean([r["shexp_mean_abs_arousal"] for r in gdn_layers])), 5),
            "shexp_mean_abs_arousal_qsa": round(float(np.mean([r["shexp_mean_abs_arousal"] for r in qsa_layers])), 5),
            "shexp_max_emo_cos_mean_gdn": round(float(np.mean([r["shexp_max_emo_cos"] for r in gdn_layers])), 4),
            "shexp_max_emo_cos_mean_qsa": round(float(np.mean([r["shexp_max_emo_cos"] for r in qsa_layers])), 4),
            "router_max_emo_cos_mean_gdn": round(float(np.mean([r["router_max_emo_cos"] for r in gdn_layers])), 4),
            "router_max_emo_cos_mean_qsa": round(float(np.mean([r["router_max_emo_cos"] for r in qsa_layers])), 4),
        }

        def _shexp_meta(flat_i: int, score: float) -> dict[str, Any]:
            il, n_i = divmod(flat_i, 512)
            kind = "GDN" if (il < len(recr) and recr[il]) else "QSA"
            best_e = resolved[int(shexp_max_emo_idx[il, n_i])]
            return {
                "layer": il,
                "kind": kind,
                "neuron": n_i,
                "score": round(score, 4),
                "valence": round(float(shexp_val[il, n_i]), 4),
                "arousal": round(float(shexp_aro[il, n_i]), 4),
                "refusal_minus_compliance": round(float(shexp_ref[il, n_i]), 4),
                "top_emotion": best_e["emotion"],
                "top_emotion_cluster": best_e["cluster_name"],
                "top_emotion_cos": round(float(shexp_max_emo_cos[il, n_i]), 4),
            }

        def _router_meta(flat_i: int, score: float) -> dict[str, Any]:
            il, exp_i = divmod(flat_i, 256)
            kind = "GDN" if (il < len(recr) and recr[il]) else "QSA"
            best_e = resolved[int(router_max_emo_idx[il, exp_i])]
            return {
                "layer": il,
                "kind": kind,
                "expert": exp_i,
                "score": round(score, 4),
                "valence": round(float(router_val[il, exp_i]), 4),
                "arousal": round(float(router_aro[il, exp_i]), 4),
                "top_emotion": best_e["emotion"],
                "top_emotion_cluster": best_e["cluster_name"],
                "top_emotion_cos": round(float(router_max_emo_cos[il, exp_i]), 4),
            }

        top_shexp_by_cluster = {}
        for ci, cm in enumerate(C_meta):
            top_shexp_by_cluster[cm["cluster_name"]] = _top_records(
                shexp_cluster[:, :, ci], _shexp_meta, top_k=10
            )

        out_doc: dict[str, Any] = {
            "schema_version": "qwen4_mechinterp.static_emotion_xray.v1",
            "gguf": args.gguf,
            "architecture": arch,
            "n_layer": n_layer,
            "n_embd": n_embd,
            "include_routed_experts": bool(args.include_routed_experts),
            "elapsed_sec": round(time.perf_counter() - t0, 2),
            "lexicon_coverage": {
                "total": len(emotions),
                "resolved": len(resolved),
                "exact": sum(r["match_mode"] == "exact" for r in resolved),
                "composite": sum(r["match_mode"] == "composite" for r in resolved),
                "missing": missing,
            },
            "unembedding_va_geometry": va_stats,
            "lexical_mediation_unembedding": ref_va_cos,
            "gdn_vs_qsa_static_summary": gdn_vs_qsa,
            "top_shared_expert_valence_neurons": _top_records(shexp_val, _shexp_meta, args.top_k),
            "top_shared_expert_arousal_neurons": _top_records(shexp_aro, _shexp_meta, args.top_k),
            "top_shared_expert_emotion_neurons": _top_records(shexp_max_emo_cos, _shexp_meta, args.top_k),
            "top_shared_expert_by_cluster": top_shexp_by_cluster,
            "top_moe_router_valence_experts": _top_records(router_val, _router_meta, args.top_k),
            "top_moe_router_arousal_experts": _top_records(router_aro, _router_meta, args.top_k),
            "top_moe_router_emotion_experts": _top_records(router_max_emo_cos, _router_meta, args.top_k),
            "per_layer_stats": per_layer_stats,
        }
        if args.include_routed_experts:
            routed_top_valence.sort(key=lambda r: abs(r["valence"]), reverse=True)
            routed_top_arousal.sort(key=lambda r: abs(r["arousal"]), reverse=True)
            routed_top_emotion.sort(key=lambda r: r["cosine"], reverse=True)
            out_doc["top_routed_expert_valence_neurons"] = routed_top_valence[: args.top_k]
            out_doc["top_routed_expert_arousal_neurons"] = routed_top_arousal[: args.top_k]
            out_doc["top_routed_expert_emotion_neurons"] = routed_top_emotion[: args.top_k]

        out_path = Path(args.out)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        out_path.write_text(json.dumps(out_doc, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
        print(f"[5/5] Saved static emotional neuron atlas -> {out_path} ({out_doc['elapsed_sec']}s)")
        print("GDN vs QSA summary:", json.dumps(gdn_vs_qsa, indent=2))
        print("Top 5 shared-expert emotion neurons:")
        for rec in out_doc["top_shared_expert_emotion_neurons"][:5]:
            print(" ", rec)
        print("Top 5 MoE router emotion experts:")
        for rec in out_doc["top_moe_router_emotion_experts"][:5]:
            print(" ", rec)
        return 0


if __name__ == "__main__":
    raise SystemExit(main())
