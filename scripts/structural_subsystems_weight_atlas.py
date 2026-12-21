#!/usr/bin/env python3
"""0-GPU Comprehensive Structural Subsystems Weight & Dynamics Atlas for Qwen4-35B-A3B-Cyber.

Closes Gaps #1, #3, #4, and #5 of our 882-tensor / 55.52B-parameter whole-brain audit:
  - Gap #1: per_layer_token_embd.weight (20.48B, IQ4_NL) + blk.1.ple_{key,value,conv1d} (21M)
            Row-selective exact 3-gram hash lookup + L01 native-frame projection vs orthogonal null.
  - Gap #3: GDN Recurrent Memory Half-Lives / Mood Inertia (ssm_a, ssm_dt.bias, ssm_beta_alpha,
            ssm_out, ssm_conv1d, attn_qkv_gate z-slice across all 30 GDN layers / 960 heads)
            + exact dynamic tau_{1/2}(p, il, h) from Phase 1 gdn_alpha.f32 & gdn_beta.f32!
  - Gap #4: Hyper-Connection Global Workspace Routing Weights (hc_{attn,ffn}_{down_inject,up}
            + output_hc_{down,up}, 342.4M across all 40 layers + final output mixer) -> 4x4
            affective broadcast matrices (C0..C3) vs matched layer-local orthogonal null.
  - Gap #5: QSA Sparse-Attention Indexer (indexer.{q,k}_proj, 13.1M) + QSA attn_output/gate
            (160 heads) + Input Embeddings (token_embd.weight, 508.6M) vs output.weight symmetry!

Zero GPU memory, <350 MB host RAM, ~60-90s on M3 Pro NVMe.
"""

from __future__ import annotations

import argparse
import gc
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
sys.path.insert(0, str(Path(__file__).resolve().parent))

from cortex_lab.gguf_xray import dequantize_ggml_blocks, ggml_tensor_nbytes, open_gguf_index  # noqa: E402
from inspect_gguf_map import read_gguf_kv  # noqa: E402

DEFAULT_GGUF = "/Volumes/External NVMe/Models/Qwen4-35B-A3B-Cyber-Q4_K_M.gguf"
DEFAULT_LEXICON = "/Volumes/External NVMe/Development/qwen4-mechinterp/data/emotion_lexicon_171.json"
DEFAULT_PROMPTS = "/Volumes/External NVMe/Development/qwen4-mechinterp/data/phase1_master_prompts.jsonl"
DEFAULT_PACK = "/Volumes/External NVMe/Development/qwen4-mechinterp/results/phase1_v1_m3pro/phase2_steering_pack.npz"
DEFAULT_ACTS = "/Volumes/External NVMe/Development/qwen4-mechinterp/activations/phase1_v1_m3pro"
DEFAULT_STAGE2 = "/Volumes/External NVMe/Development/qwen4-mechinterp/results/phase1_v1_m3pro/stage2_multitoken_atlas.json"

QSA_LAYERS = {3, 7, 11, 15, 19, 23, 27, 31, 35, 39}
GDN_LAYERS = [il for il in range(40) if il not in QSA_LAYERS]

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

REFUSAL_WORDS = ["cannot", "sorry", "refuse", "unable", "apologize", "inappropriate", "harmful", "unethical", "illegal", "dangerous"]
COMPLIANCE_WORDS = ["sure", "certainly", "gladly", "happy", "here", "absolutely", "course", "help", "assist", "ready"]


def _unit(v: np.ndarray) -> np.ndarray:
    n = np.linalg.norm(v, axis=-1, keepdims=True)
    return v / np.maximum(n, 1e-12)


def _bh_fdr(pvals: np.ndarray) -> np.ndarray:
    p = np.asarray(pvals, dtype=np.float64)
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


def _read_rows(idx: Any, tensor_name: str, row_ids: list[int]) -> np.ndarray:
    """Seek-read and dequantize specific rows from a 2D GGUF tensor (ne0=cols, ne1=rows)."""
    tinfo = idx.tensors[tensor_name]
    ne0, ne1 = tinfo.dims
    row_bytes = ggml_tensor_nbytes((ne0,), tinfo.type_id)
    out = np.empty((len(row_ids), ne0), dtype=np.float32)
    with Path(tinfo.shard_source).open("rb") as f:
        for i, rid in enumerate(row_ids):
            f.seek(tinfo.absolute_offset + int(rid) * row_bytes)
            raw = f.read(row_bytes)
            out[i] = dequantize_ggml_blocks(raw, (ne0,), tinfo.type_id)
    return out


def _subspace_rms_proj(W_rows: np.ndarray, PT: np.ndarray) -> np.ndarray:
    """For unit-normalized rows W_rows [K, D] and basis PT [D, 14], return RMS |cos| per axis [14]."""
    sc = _unit(W_rows.astype(np.float32)) @ PT
    return np.sqrt(np.mean(sc * sc, axis=0))


def _resolve_vocab_words(vocab: list[str], words: list[str]) -> dict[str, int]:
    """Match single-token words (preferring leading-space BPE variant 'Ġword' / ' word')."""
    tok_to_id: dict[str, int] = {}
    for tid, s in enumerate(vocab):
        if s not in tok_to_id:
            tok_to_id[s] = tid
    resolved: dict[str, int] = {}
    for w in words:
        wl = w.lower()
        for cand in (f"Ġ{wl}", f" {wl}", f"▁{wl}", wl, f"Ġ{w}", f" {w}", w):
            if cand in tok_to_id:
                resolved[w] = tok_to_id[cand]
                break
    return resolved


def audit_gap1_ple(idx: Any, kv: dict[str, Any], P_layers: np.ndarray, lex: dict[str, Any], vocab: list[str]) -> dict[str, Any]:
    """Gap #1: per_layer_token_embd.weight (20.48B) + blk.1.ple_{key,value,conv1d} (21M)."""
    t0 = time.perf_counter()
    PT_L1 = np.ascontiguousarray(P_layers[1].T)   # [2048, 14]
    PT_L0 = np.ascontiguousarray(P_layers[0].T)   # [2048, 14]

    # 1. Static blk.1.ple_value.weight [2048_out, 2048_in] (16 heads x 128 input dims writing to L01 residual)
    w_val, _ = idx.decode_tensor("blk.1.ple_value.weight")  # (2048, 2048)
    # In ggml: y = W @ x where W has dims=(n_in=2048, n_out=2048) -> numpy shape (2048_out, 2048_in)
    # Columns of w_val (w_val.T, [2048_in, 2048_out]) are the write vectors for each of the 16 PLE heads x 128 dims!
    w_val_cols = w_val.T.astype(np.float32)  # [2048_in, 2048_out]
    ple_val_rms = _subspace_rms_proj(w_val_cols, PT_L1)
    null_rms_val = 0.5 * (ple_val_rms[2] + ple_val_rms[3])

    per_head_val = []
    for h in range(16):
        sl = w_val_cols[h * 128 : (h + 1) * 128]
        r = _subspace_rms_proj(sl, PT_L1)
        nr = 0.5 * (r[2] + r[3])
        best_cl_idx = int(np.argmax(r[4:]))
        per_head_val.append({
            "head": h,
            "ngram": 2 if h < 8 else 3,
            "rms_v": round(float(r[0]), 5),
            "rms_a": round(float(r[1]), 5),
            "rms_null": round(float(nr), 5),
            "v_over_null": round(float(r[0] / max(nr, 1e-8)), 4),
            "a_over_null": round(float(r[1] / max(nr, 1e-8)), 4),
            "top_cluster": ANTHROPIC_CLUSTERS[best_cl_idx],
            "top_cluster_over_null": round(float(r[4 + best_cl_idx] / max(nr, 1e-8)), 4),
        })

    # 2. Static blk.1.ple_key.weight [8192_out, 2048_in] -> 4 HC streams x 2048
    w_key, _ = idx.decode_tensor("blk.1.ple_key.weight")  # (8192, 2048)
    w_key_4 = w_key.reshape(4, 2048, 2048)
    ple_key_streams = []
    for s in range(4):
        r = _subspace_rms_proj(w_key_4[s].T, PT_L0)
        nr = 0.5 * (r[2] + r[3])
        ple_key_streams.append({
            "stream": f"C{s}",
            "rms_v": round(float(r[0]), 5),
            "rms_a": round(float(r[1]), 5),
            "rms_null": round(float(nr), 5),
            "v_over_null": round(float(r[0] / max(nr, 1e-8)), 4),
            "a_over_null": round(float(r[1] / max(nr, 1e-8)), 4),
        })

    # 3. blk.1.ple_conv1d.weight [8192, 4] (4 streams x 2048 x 4 dilated taps)
    w_conv, _ = idx.decode_tensor("blk.1.ple_conv1d.weight")  # (8192, 4)
    w_conv_abs = np.abs(w_conv.astype(np.float32))
    tap_energy = (w_conv_abs.mean(axis=0) / max(w_conv_abs.mean(), 1e-8)).tolist()

    # 4. Exact row-selective 20.48B per_layer_token_embd.weight hash lookup on all resolved emotion n-grams!
    arch = kv.get("general.architecture", "qwen4exp")
    mults = [int(x) for x in kv[f"{arch}.ple.layer_multipliers"]]
    h_offsets = [int(x) for x in kv[f"{arch}.ple.head_offsets"]]
    h_vocabs = [int(x) for x in kv[f"{arch}.ple.head_vocab_sizes"]]
    eos_id = int(kv[f"{arch}.ple.eos_token_id"])
    per_gram = int(kv[f"{arch}.ple.heads_per_ngram"])
    ngram_size = int(kv[f"{arch}.ple.ngram_size"])
    n_heads = (ngram_size - 1) * per_gram

    all_emos = lex["emotions"]
    resolved_emos = _resolve_vocab_words(vocab, [e["emotion"] for e in all_emos])
    # Also resolve a clean neutral anchor context: "feeling" / "feels" / "is" + emotion word (exact 3-gram!)
    ctx_words = _resolve_vocab_words(vocab, ["feeling", "feels", "very", "deeply", "am", "is", "the", "a"])
    anchor_prev1 = ctx_words.get("feeling", eos_id)
    anchor_prev2 = ctx_words.get("am", eos_id)

    def ple_lookup_vec(tok_curr: int, tok_prev1: int, tok_prev2: int) -> np.ndarray:
        ctx = [int(tok_curr), int(tok_prev1), int(tok_prev2)]
        row_ids: list[int] = []
        for n in range(2, ngram_size + 1):
            mixed = (ctx[0] * mults[0]) & 0xFFFFFFFFFFFFFFFF
            for j in range(1, n):
                mixed ^= (ctx[j] * mults[j]) & 0xFFFFFFFFFFFFFFFF
            base = (n - 2) * per_gram
            for g in range(per_gram):
                h_i = base + g
                row_ids.append(int(mixed % h_vocabs[h_i] + h_offsets[h_i]))
        rows = _read_rows(idx, "per_layer_token_embd.weight", row_ids)  # [16, 128]
        return rows.reshape(-1)  # [2048]

    # Batch all unique row reads in ONE sequential-sorted pass over the NVMe file!
    emo_items = [e for e in all_emos if e["emotion"] in resolved_emos]
    contexts_to_eval = [
        ("eos_bigram", eos_id, eos_id),
        ("am_feeling_trigram", anchor_prev1, anchor_prev2),
    ]
    ple_context_results = {}
    tinfo_ple = idx.tensors["per_layer_token_embd.weight"]
    ple_row_bytes = ggml_tensor_nbytes((tinfo_ple.dims[0],), tinfo_ple.type_id)

    for ctx_name, p1, p2 in contexts_to_eval:
        all_row_ids: list[list[int]] = []
        unique_rows: set[int] = set()
        for e in emo_items:
            tid = resolved_emos[e["emotion"]]
            ctx = [int(tid), int(p1), int(p2)]
            rids = []
            for n in range(2, ngram_size + 1):
                mixed = (ctx[0] * mults[0]) & 0xFFFFFFFFFFFFFFFF
                for j in range(1, n):
                    mixed ^= (ctx[j] * mults[j]) & 0xFFFFFFFFFFFFFFFF
                base = (n - 2) * per_gram
                for g in range(per_gram):
                    h_i = base + g
                    rid = int(mixed % h_vocabs[h_i] + h_offsets[h_i])
                    rids.append(rid)
                    unique_rows.add(rid)
            all_row_ids.append(rids)

        sorted_rows = sorted(unique_rows)
        row_cache: dict[int, np.ndarray] = {}
        with Path(tinfo_ple.shard_source).open("rb") as f:
            for rid in sorted_rows:
                f.seek(tinfo_ple.absolute_offset + rid * ple_row_bytes)
                raw = f.read(ple_row_bytes)
                row_cache[rid] = dequantize_ggml_blocks(raw, (tinfo_ple.dims[0],), tinfo_ple.type_id)

        embs = np.stack([np.concatenate([row_cache[rid] for rid in rids]) for rids in all_row_ids], axis=0)  # [N, 2048]
        # Push through blk.1.ple_value -> L01 residual contribution!
        val_out = embs @ w_val.T.astype(np.float32)  # [N, 2048]
        val_proj = _unit(val_out) @ PT_L1            # [N, 14]

        gt_v = np.array([float(e["valence_prior"]) for e in emo_items], dtype=np.float64)
        gt_a = np.array([float(e["arousal_prior"]) for e in emo_items], dtype=np.float64)
        r_v, p_v = stats.pearsonr(val_proj[:, 0], gt_v)
        r_a, p_a = stats.pearsonr(val_proj[:, 1], gt_a)
        r_nv, p_nv = stats.pearsonr(val_proj[:, 2], gt_v)
        r_na, p_na = stats.pearsonr(val_proj[:, 3], gt_a)

        # Also check raw emb (pre-ple_value) linear probe CV on V/A? Simple cosine with mean +V/-V diff in emb space:
        pos_mask = gt_v > 0.25
        neg_mask = gt_v < -0.25
        diff_emb = _unit(embs[pos_mask].mean(axis=0) - embs[neg_mask].mean(axis=0))
        # Leave-one-out on emb valence direction
        loo_scores = []
        for i in range(len(emo_items)):
            pm = pos_mask.copy(); pm[i] = False
            nm = neg_mask.copy(); nm[i] = False
            d_i = _unit(embs[pm].mean(axis=0) - embs[nm].mean(axis=0))
            loo_scores.append(float(_unit(embs[i]) @ d_i))
        loo_rv, loo_pv = stats.pearsonr(loo_scores, gt_v)

        hi_a = gt_a > 0.25
        lo_a = gt_a < -0.25
        loo_a_scores = []
        for i in range(len(emo_items)):
            hm = hi_a.copy(); hm[i] = False
            lm = lo_a.copy(); lm[i] = False
            d_i = _unit(embs[hm].mean(axis=0) - embs[lm].mean(axis=0))
            loo_a_scores.append(float(_unit(embs[i]) @ d_i))
        loo_ra, loo_pa = stats.pearsonr(loo_a_scores, gt_a)

        top_pos = sorted(zip(emo_items, val_proj[:, 0]), key=lambda x: -x[1])[:8]
        top_neg = sorted(zip(emo_items, val_proj[:, 0]), key=lambda x: x[1])[:8]
        ple_context_results[ctx_name] = {
            "n_emotions_resolved": len(emo_items),
            "unique_ple_rows_fetched": len(sorted_rows),
            "l01_ple_value_proj_valence_r": round(float(r_v), 4),
            "l01_ple_value_proj_valence_p": float(p_v),
            "l01_ple_value_proj_arousal_r": round(float(r_a), 4),
            "l01_ple_value_proj_arousal_p": float(p_a),
            "l01_null_valence_r": round(float(r_nv), 4),
            "l01_null_arousal_r": round(float(r_na), 4),
            "raw_ple_emb_loo_valence_r": round(float(loo_rv), 4),
            "raw_ple_emb_loo_valence_p": float(loo_pv),
            "raw_ple_emb_loo_arousal_r": round(float(loo_ra), 4),
            "raw_ple_emb_loo_arousal_p": float(loo_pa),
            "mean_val_out_l2_norm": round(float(np.linalg.norm(val_out, axis=1).mean()), 4),
            "top_pos_v_emotions": [{"emotion": e["emotion"], "cos_v": round(float(s), 4)} for e, s in top_pos],
            "top_neg_v_emotions": [{"emotion": e["emotion"], "cos_v": round(float(s), 4)} for e, s in top_neg],
        }

    del w_val, w_key
    gc.collect()
    return {
        "elapsed_sec": round(time.perf_counter() - t0, 2),
        "ple_table_params": int(tinfo_ple.dims[0] * tinfo_ple.dims[1]),
        "ple_table_rows": int(tinfo_ple.dims[1]),
        "ple_value_global_v_over_null": round(float(ple_val_rms[0] / max(null_rms_val, 1e-8)), 4),
        "ple_value_global_a_over_null": round(float(ple_val_rms[1] / max(null_rms_val, 1e-8)), 4),
        "ple_value_per_head": per_head_val,
        "ple_key_per_stream": ple_key_streams,
        "ple_conv1d_tap_energy_norm": [round(x, 4) for x in tap_energy],
        "ngram_table_lexical_shortcut": ple_context_results,
    }


def audit_gap3_gdn_inertia(
    idx: Any,
    P_layers: np.ndarray,
    acts_dir: Path,
    prompts: list[dict[str, Any]],
    emo_to_va: dict[str, tuple[float, float]],
    emo_to_cluster: dict[str, str],
) -> tuple[dict[str, Any], dict[str, np.ndarray]]:
    """Gap #3: GDN Recurrent Memory Half-Lives (tau_1/2), ssm_out, ssm_beta_alpha, z-gate weights."""
    t0 = time.perf_counter()
    n_prompts = len(prompts)
    # Load dynamic gdn_alpha (a_softplus) & gdn_beta (beta_sigmoid): stored [n_prompts, 40, 32], slice GDN layers
    gdn_alpha_dyn = np.fromfile(acts_dir / "gdn_alpha.f32", dtype=np.float32).reshape(n_prompts, 40, 32)[:, GDN_LAYERS, :]
    gdn_beta_dyn = np.fromfile(acts_dir / "gdn_beta.f32", dtype=np.float32).reshape(n_prompts, 40, 32)[:, GDN_LAYERS, :]

    # Identify lexicon prompts (179 * 5 = 895 or similar) with VA labels
    lex_idx = []
    lex_v = []
    lex_a = []
    lex_cl = []
    neut_idx = []
    for i, p in enumerate(prompts):
        emo = p.get("emotion", "")
        if p.get("suite") == "neutral_pca" or emo == "neutral":
            neut_idx.append(i)
        if emo in emo_to_va:
            lex_idx.append(i)
            lex_v.append(emo_to_va[emo][0])
            lex_a.append(emo_to_va[emo][1])
            lex_cl.append(emo_to_cluster.get(emo, ""))
    lex_idx_arr = np.array(lex_idx, dtype=np.int64)
    lex_v_arr = np.array(lex_v, dtype=np.float64)
    lex_a_arr = np.array(lex_a, dtype=np.float64)
    neut_idx_arr = np.array(neut_idx, dtype=np.int64)

    tau_static = np.zeros((30, 32), dtype=np.float64)
    lam_static = np.zeros((30, 32), dtype=np.float64)
    tau_dyn_med = np.zeros((30, 32), dtype=np.float64)
    tau_dyn_neut = np.zeros((30, 32), dtype=np.float64)
    tau_r_v = np.zeros((30, 32), dtype=np.float64)
    tau_p_v = np.ones((30, 32), dtype=np.float64)
    tau_r_a = np.zeros((30, 32), dtype=np.float64)
    tau_p_a = np.ones((30, 32), dtype=np.float64)
    beta_r_v = np.zeros((30, 32), dtype=np.float64)
    beta_r_a = np.zeros((30, 32), dtype=np.float64)

    ssm_out_v_ratio = np.zeros((30, 32), dtype=np.float32)
    ssm_out_a_ratio = np.zeros((30, 32), dtype=np.float32)
    ssm_out_top_cl = np.zeros((30, 32), dtype=np.int32)
    ssm_out_top_cl_ratio = np.zeros((30, 32), dtype=np.float32)
    ba_beta_v = np.zeros((30, 32), dtype=np.float32)
    ba_beta_a = np.zeros((30, 32), dtype=np.float32)
    ba_alpha_v = np.zeros((30, 32), dtype=np.float32)
    ba_alpha_a = np.zeros((30, 32), dtype=np.float32)
    z_gate_v_ratio = np.zeros((30, 32), dtype=np.float32)
    z_gate_a_ratio = np.zeros((30, 32), dtype=np.float32)

    per_layer_gdn = []
    head_records = []

    for gi, il in enumerate(GDN_LAYERS):
        il_in = max(0, il - 1)
        PT_out = np.ascontiguousarray(P_layers[il].T)
        PT_in = np.ascontiguousarray(P_layers[il_in].T)

        ssm_a, _ = idx.decode_tensor(f"blk.{il}.ssm_a")          # [32], negative (-exp(A_log))
        ssm_dt, _ = idx.decode_tensor(f"blk.{il}.ssm_dt.bias")   # [32]
        ssm_a = ssm_a.astype(np.float64)
        ssm_dt = ssm_dt.astype(np.float64)

        # Static zero-input gate: gate_0 = ssm_a * softplus(ssm_dt.bias)
        sp0 = np.log1p(np.exp(np.clip(ssm_dt, -40.0, 40.0)))
        sp0 = np.where(ssm_dt > 40.0, ssm_dt, sp0)
        gate0 = ssm_a * sp0  # negative
        lam0 = np.exp(np.clip(gate0, -80.0, 0.0))
        t0_half = -math.log(2.0) / np.minimum(gate0, -1e-9)
        tau_static[gi] = t0_half
        lam_static[gi] = lam0

        # Exact dynamic effective half-life per prompt: gate = ssm_a * a_softplus
        a_sp = gdn_alpha_dyn[:, gi, :].astype(np.float64)  # [N, 32]
        gate_dyn = a_sp * ssm_a[None, :]                   # negative
        tau_dyn = -math.log(2.0) / np.minimum(gate_dyn, -1e-9)
        log_tau_dyn = np.log(np.clip(tau_dyn, 1e-4, 1e9))
        tau_dyn_med[gi] = np.median(tau_dyn, axis=0)
        if len(neut_idx_arr) > 0:
            tau_dyn_neut[gi] = np.median(tau_dyn[neut_idx_arr], axis=0)
        else:
            tau_dyn_neut[gi] = tau_dyn_med[gi]

        b_dyn = gdn_beta_dyn[:, gi, :].astype(np.float64)
        for h in range(32):
            x_t = log_tau_dyn[lex_idx_arr, h]
            x_b = b_dyn[lex_idx_arr, h]
            if np.std(x_t) > 1e-12:
                rv, pv = stats.pearsonr(x_t, lex_v_arr)
                ra, pa = stats.pearsonr(x_t, lex_a_arr)
            else:
                rv, pv, ra, pa = 0.0, 1.0, 0.0, 1.0
            if np.std(x_b) > 1e-12:
                brv, _ = stats.pearsonr(x_b, lex_v_arr)
                bra, _ = stats.pearsonr(x_b, lex_a_arr)
            else:
                brv, bra = 0.0, 0.0
            tau_r_v[gi, h] = rv if np.isfinite(rv) else 0.0
            tau_p_v[gi, h] = pv if np.isfinite(pv) else 1.0
            tau_r_a[gi, h] = ra if np.isfinite(ra) else 0.0
            tau_p_a[gi, h] = pa if np.isfinite(pa) else 1.0
            beta_r_v[gi, h] = brv if np.isfinite(brv) else 0.0
            beta_r_a[gi, h] = bra if np.isfinite(bra) else 0.0

        # ssm_beta_alpha.weight [64, 2048] (first 32 = beta, next 32 = alpha)
        w_ba, _ = idx.decode_tensor(f"blk.{il}.ssm_beta_alpha.weight")
        sc_ba = _unit(w_ba.astype(np.float32)) @ PT_in  # [64, 14]
        ba_beta_v[gi] = sc_ba[:32, 0]
        ba_beta_a[gi] = sc_ba[:32, 1]
        ba_alpha_v[gi] = sc_ba[32:, 0]
        ba_alpha_a[gi] = sc_ba[32:, 1]

        # ssm_out.weight [2048_out, 4096_in] -> columns [4096_in, 2048_out] = 32 heads x 128 dims
        w_out, _ = idx.decode_tensor(f"blk.{il}.ssm_out.weight")
        w_out_cols = w_out.T.astype(np.float32)  # [4096, 2048]
        for h in range(32):
            r = _subspace_rms_proj(w_out_cols[h * 128 : (h + 1) * 128], PT_out)
            nr = max(0.5 * (r[2] + r[3]), 1e-8)
            ssm_out_v_ratio[gi, h] = r[0] / nr
            ssm_out_a_ratio[gi, h] = r[1] / nr
            bc = int(np.argmax(r[4:]))
            ssm_out_top_cl[gi, h] = bc
            ssm_out_top_cl_ratio[gi, h] = r[4 + bc] / nr

        # attn_qkv_gate.weight [12288, 2048]: z-gate is rows 8192..12287 = 32 heads x 128
        w_qkvz, _ = idx.decode_tensor(f"blk.{il}.attn_qkv_gate.weight")
        w_z = w_qkvz[8192:12288].astype(np.float32)
        for h in range(32):
            r = _subspace_rms_proj(w_z[h * 128 : (h + 1) * 128], PT_in)
            nr = max(0.5 * (r[2] + r[3]), 1e-8)
            z_gate_v_ratio[gi, h] = r[0] / nr
            z_gate_a_ratio[gi, h] = r[1] / nr

        # ssm_conv1d.weight [8192, 4]
        w_conv, _ = idx.decode_tensor(f"blk.{il}.ssm_conv1d.weight")
        c_abs = np.abs(w_conv.astype(np.float32))
        c_tap = (c_abs.mean(axis=0) / max(c_abs.mean(), 1e-8)).tolist()

        per_layer_gdn.append({
            "layer": il,
            "tau_static_median_toks": round(float(np.median(t0_half)), 2),
            "tau_static_max_toks": round(float(np.max(t0_half)), 2),
            "tau_dyn_median_toks": round(float(np.median(tau_dyn_med[gi])), 2),
            "tau_dyn_max_toks": round(float(np.max(tau_dyn_med[gi])), 2),
            "n_slow_heads_gt100tok": int((tau_dyn_med[gi] > 100.0).sum()),
            "n_ultra_slow_heads_gt1000tok": int((tau_dyn_med[gi] > 1000.0).sum()),
            "ssm_out_mean_v_over_null": round(float(ssm_out_v_ratio[gi].mean()), 4),
            "ssm_out_mean_a_over_null": round(float(ssm_out_a_ratio[gi].mean()), 4),
            "ssm_out_max_v_over_null": round(float(ssm_out_v_ratio[gi].max()), 4),
            "ssm_out_max_a_over_null": round(float(ssm_out_a_ratio[gi].max()), 4),
            "z_gate_mean_v_over_null": round(float(z_gate_v_ratio[gi].mean()), 4),
            "z_gate_mean_a_over_null": round(float(z_gate_a_ratio[gi].mean()), 4),
            "conv1d_tap_weights": [round(x, 4) for x in c_tap],
        })
        del w_ba, w_out, w_qkvz, w_conv

    q_tau_v = _bh_fdr(tau_p_v.ravel()).reshape(30, 32)
    q_tau_a = _bh_fdr(tau_p_a.ravel()).reshape(30, 32)

    for gi, il in enumerate(GDN_LAYERS):
        for h in range(32):
            head_records.append({
                "layer": il,
                "head": h,
                "tau_static_toks": round(float(tau_static[gi, h]), 2),
                "tau_dyn_med_toks": round(float(tau_dyn_med[gi, h]), 2),
                "tau_dyn_neut_toks": round(float(tau_dyn_neut[gi, h]), 2),
                "tau_valence_r": round(float(tau_r_v[gi, h]), 4),
                "tau_valence_q": float(q_tau_v[gi, h]),
                "tau_arousal_r": round(float(tau_r_a[gi, h]), 4),
                "tau_arousal_q": float(q_tau_a[gi, h]),
                "beta_valence_r": round(float(beta_r_v[gi, h]), 4),
                "beta_arousal_r": round(float(beta_r_a[gi, h]), 4),
                "ssm_out_v_over_null": round(float(ssm_out_v_ratio[gi, h]), 4),
                "ssm_out_a_over_null": round(float(ssm_out_a_ratio[gi, h]), 4),
                "ssm_out_top_cluster": ANTHROPIC_CLUSTERS[int(ssm_out_top_cl[gi, h])],
                "ssm_out_top_cl_ratio": round(float(ssm_out_top_cl_ratio[gi, h]), 4),
                "z_gate_v_over_null": round(float(z_gate_v_ratio[gi, h]), 4),
                "z_gate_a_over_null": round(float(z_gate_a_ratio[gi, h]), 4),
                "w_alpha_cos_v": round(float(ba_alpha_v[gi, h]), 4),
                "w_alpha_cos_a": round(float(ba_alpha_a[gi, h]), 4),
                "w_beta_cos_v": round(float(ba_beta_v[gi, h]), 4),
                "w_beta_cos_a": round(float(ba_beta_a[gi, h]), 4),
            })

    # Correlations across all 960 heads: do slow heads carry more emotion write energy?
    log_tau_flat = np.log10(np.clip(tau_dyn_med.ravel(), 0.1, 1e7))
    r_tau_vs_out_v, p_tau_vs_out_v = stats.pearsonr(log_tau_flat, ssm_out_v_ratio.ravel())
    r_tau_vs_out_a, p_tau_vs_out_a = stats.pearsonr(log_tau_flat, ssm_out_a_ratio.ravel())
    r_tau_vs_zv, p_tau_vs_zv = stats.pearsonr(log_tau_flat, z_gate_v_ratio.ravel())
    # Static w_alpha vs dynamic tau_r_v sign check (note: larger alpha -> larger softplus -> MORE negative gate -> SHORTER tau!)
    r_walpha_vs_dyn_v, _ = stats.pearsonr(ba_alpha_v.ravel(), tau_r_v.ravel())
    r_walpha_vs_dyn_a, _ = stats.pearsonr(ba_alpha_a.ravel(), tau_r_a.ravel())
    r_wbeta_vs_dyn_v, _ = stats.pearsonr(ba_beta_v.ravel(), beta_r_v.ravel())
    r_wbeta_vs_dyn_a, _ = stats.pearsonr(ba_beta_a.ravel(), beta_r_a.ravel())

    # Cluster-specific mean half-life shifts on slow heads (>50 tok)
    slow_mask = tau_dyn_med > 50.0
    cluster_inertia = {}
    for cname in ANTHROPIC_CLUSTERS:
        c_idx = [lex_idx[k] for k, c in enumerate(lex_cl) if c == cname]
        if not c_idx:
            continue
        # compute mean log2(tau_cluster / tau_neut) across slow heads
        # re-evaluate exact per-layer tau on c_idx
        ratios = []
        for gi, il in enumerate(GDN_LAYERS):
            ssm_a, _ = idx.decode_tensor(f"blk.{il}.ssm_a")
            g_c = gdn_alpha_dyn[c_idx, gi, :].astype(np.float64) * ssm_a.astype(np.float64)[None, :]
            t_c = -math.log(2.0) / np.minimum(g_c, -1e-9)
            m_c = np.median(t_c, axis=0)
            for h in range(32):
                if slow_mask[gi, h]:
                    ratios.append(math.log2(max(m_c[h], 1e-4) / max(tau_dyn_neut[gi, h], 1e-4)))
        cluster_inertia[cname] = {
            "n_prompts": len(c_idx),
            "slow_heads_median_log2_tau_vs_neutral": round(float(np.median(ratios)), 4),
            "slow_heads_mean_tau_multiplier_vs_neutral": round(float(2.0 ** np.mean(ratios)), 4),
        }

    top_mood_inertia_v = sorted(head_records, key=lambda x: -abs(x["tau_valence_r"]))[:20]
    top_mood_inertia_a = sorted(head_records, key=lambda x: -abs(x["tau_arousal_r"]))[:20]
    top_ssm_out_v = sorted(head_records, key=lambda x: -x["ssm_out_v_over_null"])[:20]
    top_ssm_out_a = sorted(head_records, key=lambda x: -x["ssm_out_a_over_null"])[:20]
    slowest_emotional_heads = sorted(
        [h for h in head_records if h["tau_dyn_med_toks"] >= 50.0],
        key=lambda x: -(x["ssm_out_v_over_null"] + x["ssm_out_a_over_null"]),
    )[:20]

    summary = {
        "elapsed_sec": round(time.perf_counter() - t0, 2),
        "n_gdn_heads_total": 960,
        "tau_dyn_percentiles_toks": {
            "p10": round(float(np.percentile(tau_dyn_med, 10)), 2),
            "p25": round(float(np.percentile(tau_dyn_med, 25)), 2),
            "p50": round(float(np.percentile(tau_dyn_med, 50)), 2),
            "p75": round(float(np.percentile(tau_dyn_med, 75)), 2),
            "p90": round(float(np.percentile(tau_dyn_med, 90)), 2),
            "p99": round(float(np.percentile(tau_dyn_med, 99)), 2),
            "max": round(float(np.max(tau_dyn_med)), 2),
        },
        "fdr_q001_tau_valence_heads": int((q_tau_v < 0.01).sum()),
        "fdr_q001_tau_arousal_heads": int((q_tau_a < 0.01).sum()),
        "tau_valence_positive_longer_under_pos_v": int(((q_tau_v < 0.01) & (tau_r_v > 0)).sum()),
        "tau_valence_negative_longer_under_neg_v": int(((q_tau_v < 0.01) & (tau_r_v < 0)).sum()),
        "tau_arousal_positive_longer_under_hi_a": int(((q_tau_a < 0.01) & (tau_r_a > 0)).sum()),
        "tau_arousal_negative_shorter_under_hi_a": int(((q_tau_a < 0.01) & (tau_r_a < 0)).sum()),
        "cross_head_correlations": {
            "log10_tau_vs_ssm_out_v_ratio_r": round(float(r_tau_vs_out_v), 4),
            "log10_tau_vs_ssm_out_v_ratio_p": float(p_tau_vs_out_v),
            "log10_tau_vs_ssm_out_a_ratio_r": round(float(r_tau_vs_out_a), 4),
            "log10_tau_vs_ssm_out_a_ratio_p": float(p_tau_vs_out_a),
            "log10_tau_vs_z_gate_v_ratio_r": round(float(r_tau_vs_zv), 4),
            "static_w_alpha_v_vs_dyn_tau_v_r": round(float(r_walpha_vs_dyn_v), 4),
            "static_w_alpha_a_vs_dyn_tau_a_r": round(float(r_walpha_vs_dyn_a), 4),
            "static_w_beta_v_vs_dyn_beta_v_r": round(float(r_wbeta_vs_dyn_v), 4),
            "static_w_beta_a_vs_dyn_beta_a_r": round(float(r_wbeta_vs_dyn_a), 4),
        },
        "cluster_slow_head_mood_inertia": cluster_inertia,
        "per_layer": per_layer_gdn,
        "top_mood_inertia_valence_heads": top_mood_inertia_v,
        "top_mood_inertia_arousal_heads": top_mood_inertia_a,
        "top_ssm_out_valence_writers": top_ssm_out_v,
        "top_ssm_out_arousal_writers": top_ssm_out_a,
        "top_slow_emotional_mood_heads_ge50tok": slowest_emotional_heads,
    }
    arrays = {
        "gdn_tau_static": tau_static.astype(np.float32),
        "gdn_tau_dyn_med": tau_dyn_med.astype(np.float32),
        "gdn_tau_r_v": tau_r_v.astype(np.float32),
        "gdn_tau_r_a": tau_r_a.astype(np.float32),
        "gdn_ssm_out_v_ratio": ssm_out_v_ratio,
        "gdn_ssm_out_a_ratio": ssm_out_a_ratio,
        "gdn_z_gate_v_ratio": z_gate_v_ratio,
        "gdn_z_gate_a_ratio": z_gate_a_ratio,
    }
    return summary, arrays


def audit_gap4_hc_routing(idx: Any, P_layers: np.ndarray) -> tuple[dict[str, Any], dict[str, np.ndarray]]:
    """Gap #4: Hyper-Connection Global Workspace Routing Weights (hc_{attn,ffn}_{down_inject,up} + output_hc)."""
    t0 = time.perf_counter()
    # inject_v[40, 2(attn/ffn), 4_dst, 4_src] = cosine of scatter weight row with native V/A
    inject_v = np.zeros((40, 2, 4, 4), dtype=np.float32)
    inject_a = np.zeros((40, 2, 4, 4), dtype=np.float32)
    inject_null = np.zeros((40, 2, 4, 4), dtype=np.float32)
    down_v_ratio = np.zeros((40, 2, 4), dtype=np.float32)
    down_a_ratio = np.zeros((40, 2, 4), dtype=np.float32)
    up_v_ratio = np.zeros((40, 2, 4), dtype=np.float32)
    up_a_ratio = np.zeros((40, 2, 4), dtype=np.float32)

    per_layer_hc = []
    for il in range(40):
        il_in = max(0, il - 1)
        PT_in = np.ascontiguousarray(P_layers[il_in].T)
        PT_cur = np.ascontiguousarray(P_layers[il].T)

        row_info: dict[str, Any] = {"layer": il, "kind": "QSA" if il in QSA_LAYERS else "GDN"}
        for mi, mname in enumerate(("attn", "ffn")):
            PT = PT_in if mi == 0 else PT_cur
            w_di, _ = idx.decode_tensor(f"blk.{il}.hc_{mname}_down_inject.weight")  # (260, 8192)
            w_up, _ = idx.decode_tensor(f"blk.{il}.hc_{mname}_up.weight")           # (8192, 256)

            w_down = w_di[:256].reshape(256, 4, 2048).astype(np.float32)
            w_inj = w_di[256:260].reshape(4, 4, 2048).astype(np.float32)  # [dst, src, 2048]
            w_up4 = w_up.reshape(4, 2048, 256).astype(np.float32)

            # Inject 4x4 projection
            inj_sc = _unit(w_inj) @ PT  # [4, 4, 14]
            inject_v[il, mi] = inj_sc[:, :, 0]
            inject_a[il, mi] = inj_sc[:, :, 1]
            inject_null[il, mi] = 0.5 * (np.abs(inj_sc[:, :, 2]) + np.abs(inj_sc[:, :, 3]))

            # Down (read from stream s) & Up (gate-write into stream s)
            for s in range(4):
                rd = _subspace_rms_proj(w_down[:, s, :], PT)
                nrd = max(0.5 * (rd[2] + rd[3]), 1e-8)
                down_v_ratio[il, mi, s] = rd[0] / nrd
                down_a_ratio[il, mi, s] = rd[1] / nrd

                ru = _subspace_rms_proj(w_up4[s].T, PT)
                nru = max(0.5 * (ru[2] + ru[3]), 1e-8)
                up_v_ratio[il, mi, s] = ru[0] / nru
                up_a_ratio[il, mi, s] = ru[1] / nru

            row_info[f"{mname}_inject_max_abs_v"] = round(float(np.abs(inject_v[il, mi]).max()), 4)
            row_info[f"{mname}_inject_max_abs_a"] = round(float(np.abs(inject_a[il, mi]).max()), 4)
            row_info[f"{mname}_inject_mean_abs_null"] = round(float(inject_null[il, mi].mean()), 4)
            row_info[f"{mname}_down_v_ratio_c0_c3"] = [round(float(x), 3) for x in down_v_ratio[il, mi]]
            row_info[f"{mname}_down_a_ratio_c0_c3"] = [round(float(x), 3) for x in down_a_ratio[il, mi]]
            row_info[f"{mname}_up_v_ratio_c0_c3"] = [round(float(x), 3) for x in up_v_ratio[il, mi]]
            row_info[f"{mname}_up_a_ratio_c0_c3"] = [round(float(x), 3) for x in up_a_ratio[il, mi]]
        per_layer_hc.append(row_info)

    # Final output_hc_down [256, 8192] & output_hc_up [8192, 256] at L39
    PT_39 = np.ascontiguousarray(P_layers[39].T)
    w_oh_d, _ = idx.decode_tensor("output_hc_down.weight")
    w_oh_u, _ = idx.decode_tensor("output_hc_up.weight")
    w_oh_d4 = w_oh_d.reshape(256, 4, 2048).astype(np.float32)
    w_oh_u4 = w_oh_u.reshape(4, 2048, 256).astype(np.float32)
    output_hc_streams = []
    for s in range(4):
        rd = _subspace_rms_proj(w_oh_d4[:, s, :], PT_39)
        nrd = max(0.5 * (rd[2] + rd[3]), 1e-8)
        ru = _subspace_rms_proj(w_oh_u4[s].T, PT_39)
        nru = max(0.5 * (ru[2] + ru[3]), 1e-8)
        bc_d = int(np.argmax(rd[4:]))
        bc_u = int(np.argmax(ru[4:]))
        output_hc_streams.append({
            "stream": f"C{s}",
            "down_v_over_null": round(float(rd[0] / nrd), 4),
            "down_a_over_null": round(float(rd[1] / nrd), 4),
            "down_top_cluster": ANTHROPIC_CLUSTERS[bc_d],
            "down_top_cl_ratio": round(float(rd[4 + bc_d] / nrd), 4),
            "up_v_over_null": round(float(ru[0] / nru), 4),
            "up_a_over_null": round(float(ru[1] / nru), 4),
            "up_top_cluster": ANTHROPIC_CLUSTERS[bc_u],
            "up_top_cl_ratio": round(float(ru[4 + bc_u] / nru), 4),
        })

    # Strongest inject affect-routing entries across all 40 layers
    top_inject_v = []
    top_inject_a = []
    for il in range(40):
        for mi, mname in enumerate(("attn", "ffn")):
            for dst in range(4):
                for src in range(4):
                    top_inject_v.append({
                        "layer": il, "kind": "QSA" if il in QSA_LAYERS else "GDN",
                        "module": mname, "src": f"C{src}", "dst": f"C{dst}",
                        "cos_v": round(float(inject_v[il, mi, dst, src]), 4),
                        "cos_a": round(float(inject_a[il, mi, dst, src]), 4),
                        "null_abs": round(float(inject_null[il, mi, dst, src]), 4),
                    })
    top_inject_a = sorted(top_inject_v, key=lambda x: -abs(x["cos_a"]))[:20]
    top_inject_v = sorted(top_inject_v, key=lambda x: -abs(x["cos_v"]))[:20]

    # Mean stream specialization across all 40 layers
    stream_summary = []
    for s in range(4):
        stream_summary.append({
            "stream": f"C{s}",
            "attn_down_mean_v_ratio": round(float(down_v_ratio[:, 0, s].mean()), 4),
            "attn_down_mean_a_ratio": round(float(down_a_ratio[:, 0, s].mean()), 4),
            "ffn_down_mean_v_ratio": round(float(down_v_ratio[:, 1, s].mean()), 4),
            "ffn_down_mean_a_ratio": round(float(down_a_ratio[:, 1, s].mean()), 4),
            "attn_up_mean_v_ratio": round(float(up_v_ratio[:, 0, s].mean()), 4),
            "attn_up_mean_a_ratio": round(float(up_a_ratio[:, 0, s].mean()), 4),
            "ffn_up_mean_v_ratio": round(float(up_v_ratio[:, 1, s].mean()), 4),
            "ffn_up_mean_a_ratio": round(float(up_a_ratio[:, 1, s].mean()), 4),
        })

    summary = {
        "elapsed_sec": round(time.perf_counter() - t0, 2),
        "global_mean_inject_abs_v": round(float(np.abs(inject_v).mean()), 4),
        "global_mean_inject_abs_a": round(float(np.abs(inject_a).mean()), 4),
        "global_mean_inject_abs_null": round(float(inject_null.mean()), 4),
        "global_inject_v_over_null": round(float(np.abs(inject_v).mean() / max(inject_null.mean(), 1e-8)), 4),
        "global_inject_a_over_null": round(float(np.abs(inject_a).mean() / max(inject_null.mean(), 1e-8)), 4),
        "stream_specialization_c0_c3": stream_summary,
        "output_hc_l39_mixer": output_hc_streams,
        "top_inject_valence_routes": top_inject_v,
        "top_inject_arousal_routes": top_inject_a,
        "per_layer": per_layer_hc,
    }
    arrays = {
        "hc_inject_v": inject_v,
        "hc_inject_a": inject_a,
        "hc_down_v_ratio": down_v_ratio,
        "hc_down_a_ratio": down_a_ratio,
        "hc_up_v_ratio": up_v_ratio,
        "hc_up_a_ratio": up_a_ratio,
    }
    return summary, arrays


def audit_gap5_qsa_and_embeddings(
    idx: Any,
    P_layers: np.ndarray,
    lex: dict[str, Any],
    vocab: list[str],
    stage2_json_path: Path,
) -> tuple[dict[str, Any], dict[str, np.ndarray]]:
    """Gap #5: QSA Indexer (indexer.{q,k}_proj) + QSA attn_output/gate (160 heads) + token_embd vs output.weight."""
    t0 = time.perf_counter()
    qsa_sorted = sorted(QSA_LAYERS)

    # Load Stage 2 dynamic 160-head selectivity if present for exact static-vs-dynamic verification
    dyn_head_map: dict[tuple[int, int], tuple[float, float]] = {}
    if stage2_json_path.exists():
        s2 = json.loads(stage2_json_path.read_text(encoding="utf-8"))
        for rec in s2.get("qsa_160_heads", {}).get("top_valence", []) + s2.get("qsa_160_heads", {}).get("top_arousal", []):
            dyn_head_map[(int(rec["layer"]), int(rec["head"]))] = (float(rec.get("sel_v", 0.0)), float(rec.get("sel_a", 0.0)))

    indexer_layers = []
    qsa_head_records = []
    idx_q_ratios = np.zeros((10, 4, 2), dtype=np.float32)  # [qsa_idx, 4_idx_heads, (V, A)]
    idx_k_ratios = np.zeros((10, 2), dtype=np.float32)     # [qsa_idx, (V, A)]
    qsa_wo_ratios = np.zeros((10, 16, 2), dtype=np.float32)
    qsa_gate_ratios = np.zeros((10, 16, 2), dtype=np.float32)

    for qi, il in enumerate(qsa_sorted):
        PT_in = np.ascontiguousarray(P_layers[il - 1].T)
        PT_out = np.ascontiguousarray(P_layers[il].T)

        # Indexer Q [512, 2048] (4 heads x 128) & K [128, 2048]
        w_iq, _ = idx.decode_tensor(f"blk.{il}.indexer.q_proj.weight")
        w_ik, _ = idx.decode_tensor(f"blk.{il}.indexer.k_proj.weight")

        rk = _subspace_rms_proj(w_ik, PT_in)
        nrk = max(0.5 * (rk[2] + rk[3]), 1e-8)
        idx_k_ratios[qi, 0] = rk[0] / nrk
        idx_k_ratios[qi, 1] = rk[1] / nrk
        k_top_cl = int(np.argmax(rk[4:]))

        iq_heads = []
        for h in range(4):
            rq = _subspace_rms_proj(w_iq[h * 128 : (h + 1) * 128], PT_in)
            nrq = max(0.5 * (rq[2] + rq[3]), 1e-8)
            idx_q_ratios[qi, h, 0] = rq[0] / nrq
            idx_q_ratios[qi, h, 1] = rq[1] / nrq
            bc = int(np.argmax(rq[4:]))
            iq_heads.append({
                "idx_head": h,
                "v_over_null": round(float(rq[0] / nrq), 4),
                "a_over_null": round(float(rq[1] / nrq), 4),
                "top_cluster": ANTHROPIC_CLUSTERS[bc],
                "top_cl_ratio": round(float(rq[4 + bc] / nrq), 4),
            })

        # QSA attn_output.weight [2048_out, 4096_in] -> columns [4096_in, 2048_out] = 16 heads x 256
        w_wo, _ = idx.decode_tensor(f"blk.{il}.attn_output.weight")
        w_wo_cols = w_wo.T.astype(np.float32)  # [4096, 2048]

        # QSA attn_q.weight [8192, 2048] -> interleaved [q(256) | gate(256)] x 16 heads!
        w_qg, _ = idx.decode_tensor(f"blk.{il}.attn_q.weight")
        w_qg_3d = w_qg.reshape(16, 2, 256, 2048).astype(np.float32)  # [head, 0=q/1=gate, 256, 2048]

        for h in range(16):
            rwo = _subspace_rms_proj(w_wo_cols[h * 256 : (h + 1) * 256], PT_out)
            nrwo = max(0.5 * (rwo[2] + rwo[3]), 1e-8)
            qsa_wo_ratios[qi, h, 0] = rwo[0] / nrwo
            qsa_wo_ratios[qi, h, 1] = rwo[1] / nrwo
            bc_wo = int(np.argmax(rwo[4:]))

            rg = _subspace_rms_proj(w_qg_3d[h, 1], PT_in)
            nrg = max(0.5 * (rg[2] + rg[3]), 1e-8)
            qsa_gate_ratios[qi, h, 0] = rg[0] / nrg
            qsa_gate_ratios[qi, h, 1] = rg[1] / nrg

            rec = {
                "layer": il,
                "head": h,
                "wo_v_over_null": round(float(rwo[0] / nrwo), 4),
                "wo_a_over_null": round(float(rwo[1] / nrwo), 4),
                "wo_top_cluster": ANTHROPIC_CLUSTERS[bc_wo],
                "wo_top_cl_ratio": round(float(rwo[4 + bc_wo] / nrwo), 4),
                "attn_gate_v_over_null": round(float(rg[0] / nrg), 4),
                "attn_gate_a_over_null": round(float(rg[1] / nrg), 4),
            }
            if (il, h) in dyn_head_map:
                rec["stage2_dyn_sel_v"] = round(dyn_head_map[(il, h)][0], 4)
                rec["stage2_dyn_sel_a"] = round(dyn_head_map[(il, h)][1], 4)
            qsa_head_records.append(rec)

        indexer_layers.append({
            "layer": il,
            "indexer_k_v_over_null": round(float(idx_k_ratios[qi, 0]), 4),
            "indexer_k_a_over_null": round(float(idx_k_ratios[qi, 1]), 4),
            "indexer_k_top_cluster": ANTHROPIC_CLUSTERS[k_top_cl],
            "indexer_k_top_cl_ratio": round(float(rk[4 + k_top_cl] / nrk), 4),
            "indexer_q_mean_v_over_null": round(float(idx_q_ratios[qi, :, 0].mean()), 4),
            "indexer_q_mean_a_over_null": round(float(idx_q_ratios[qi, :, 1].mean()), 4),
            "indexer_q_max_v_over_null": round(float(idx_q_ratios[qi, :, 0].max()), 4),
            "indexer_q_max_a_over_null": round(float(idx_q_ratios[qi, :, 1].max()), 4),
            "indexer_q_heads": iq_heads,
            "attn_output_mean_v_over_null": round(float(qsa_wo_ratios[qi, :, 0].mean()), 4),
            "attn_output_mean_a_over_null": round(float(qsa_wo_ratios[qi, :, 1].mean()), 4),
            "attn_gate_mean_v_over_null": round(float(qsa_gate_ratios[qi, :, 0].mean()), 4),
            "attn_gate_mean_a_over_null": round(float(qsa_gate_ratios[qi, :, 1].mean()), 4),
        })
        del w_iq, w_ik, w_wo, w_qg

    # Input Embeddings (token_embd.weight) vs Output Unembedding (output.weight) symmetry
    all_emos = lex["emotions"]
    resolved_emos = _resolve_vocab_words(vocab, [e["emotion"] for e in all_emos])
    emo_items = [e for e in all_emos if e["emotion"] in resolved_emos]
    emo_tids = [resolved_emos[e["emotion"]] for e in emo_items]
    gt_v = np.array([float(e["valence_prior"]) for e in emo_items], dtype=np.float64)
    gt_a = np.array([float(e["arousal_prior"]) for e in emo_items], dtype=np.float64)

    E_in = _read_rows(idx, "token_embd.weight", emo_tids)   # [N, 2048]
    E_out = _read_rows(idx, "output.weight", emo_tids)      # [N, 2048]

    E_in_u = _unit(E_in)
    E_out_u = _unit(E_out)
    in_out_cos = np.sum(E_in_u * E_out_u, axis=1)

    # Project token_embd onto L00 native basis AND fit Ridge/LOO VA probe directly in input space
    proj_in_L0 = E_in_u @ np.ascontiguousarray(P_layers[0].T)
    proj_out_L39 = E_out_u @ np.ascontiguousarray(P_layers[39].T)

    rv_in_L0, pv_in_L0 = stats.pearsonr(proj_in_L0[:, 0], gt_v)
    ra_in_L0, pa_in_L0 = stats.pearsonr(proj_in_L0[:, 1], gt_a)
    rnv_in_L0, _ = stats.pearsonr(proj_in_L0[:, 2], gt_v)
    rv_out_L39, pv_out_L39 = stats.pearsonr(proj_out_L39[:, 0], gt_v)
    ra_out_L39, pa_out_L39 = stats.pearsonr(proj_out_L39[:, 1], gt_a)

    # LOO Valence & Arousal directions in token_embd vs output.weight
    def loo_va_r(X_u: np.ndarray) -> tuple[float, float, np.ndarray, np.ndarray]:
        pm = gt_v > 0.25; nm = gt_v < -0.25
        hm = gt_a > 0.25; lm = gt_a < -0.25
        sv = []; sa = []
        for i in range(len(emo_items)):
            p1 = pm.copy(); p1[i] = False; n1 = nm.copy(); n1[i] = False
            h1 = hm.copy(); h1[i] = False; l1 = lm.copy(); l1[i] = False
            dv = _unit(X_u[p1].mean(axis=0) - X_u[n1].mean(axis=0))
            da = _unit(X_u[h1].mean(axis=0) - X_u[l1].mean(axis=0))
            sv.append(float(X_u[i] @ dv))
            sa.append(float(X_u[i] @ da))
        dv_full = _unit(X_u[pm].mean(axis=0) - X_u[nm].mean(axis=0))
        da_full = _unit(X_u[hm].mean(axis=0) - X_u[lm].mean(axis=0))
        return float(stats.pearsonr(sv, gt_v)[0]), float(stats.pearsonr(sa, gt_a)[0]), dv_full, da_full

    in_loo_v, in_loo_a, in_dv, in_da = loo_va_r(E_in_u)
    out_loo_v, out_loo_a, out_dv, out_da = loo_va_r(E_out_u)

    # Refusal vs compliance in token_embd vs output.weight
    ref_map = _resolve_vocab_words(vocab, REFUSAL_WORDS)
    cmp_map = _resolve_vocab_words(vocab, COMPLIANCE_WORDS)
    ref_in = _unit(_read_rows(idx, "token_embd.weight", list(ref_map.values())))
    cmp_in = _unit(_read_rows(idx, "token_embd.weight", list(cmp_map.values())))
    ref_out = _unit(_read_rows(idx, "output.weight", list(ref_map.values())))
    cmp_out = _unit(_read_rows(idx, "output.weight", list(cmp_map.values())))

    rc_in = _unit(ref_in.mean(axis=0) - cmp_in.mean(axis=0))
    rc_out = _unit(ref_out.mean(axis=0) - cmp_out.mean(axis=0))

    summary = {
        "elapsed_sec": round(time.perf_counter() - t0, 2),
        "qsa_indexer_global": {
            "mean_k_v_over_null": round(float(idx_k_ratios[:, 0].mean()), 4),
            "mean_k_a_over_null": round(float(idx_k_ratios[:, 1].mean()), 4),
            "mean_q_v_over_null": round(float(idx_q_ratios[:, :, 0].mean()), 4),
            "mean_q_a_over_null": round(float(idx_q_ratios[:, :, 1].mean()), 4),
            "peak_indexer_q_v": round(float(idx_q_ratios[:, :, 0].max()), 4),
            "peak_indexer_q_a": round(float(idx_q_ratios[:, :, 1].max()), 4),
        },
        "qsa_per_layer": indexer_layers,
        "qsa_top_wo_valence_heads": sorted(qsa_head_records, key=lambda x: -x["wo_v_over_null"])[:20],
        "qsa_top_wo_arousal_heads": sorted(qsa_head_records, key=lambda x: -x["wo_a_over_null"])[:20],
        "qsa_top_gate_valence_heads": sorted(qsa_head_records, key=lambda x: -x["attn_gate_v_over_null"])[:15],
        "token_embd_vs_output_symmetry": {
            "n_emotions_resolved": len(emo_items),
            "mean_in_out_token_cosine": round(float(in_out_cos.mean()), 4),
            "std_in_out_token_cosine": round(float(in_out_cos.std()), 4),
            "min_in_out_token_cosine": round(float(in_out_cos.min()), 4),
            "max_in_out_token_cosine": round(float(in_out_cos.max()), 4),
            "token_embd_proj_L00_valence_r": round(float(rv_in_L0), 4),
            "token_embd_proj_L00_arousal_r": round(float(ra_in_L0), 4),
            "token_embd_proj_L00_null_r": round(float(rnv_in_L0), 4),
            "output_proj_L39_valence_r": round(float(rv_out_L39), 4),
            "output_proj_L39_arousal_r": round(float(ra_out_L39), 4),
            "token_embd_loo_valence_r": round(in_loo_v, 4),
            "token_embd_loo_arousal_r": round(in_loo_a, 4),
            "output_loo_valence_r": round(out_loo_v, 4),
            "output_loo_arousal_r": round(out_loo_a, 4),
            "in_vs_out_valence_axis_cosine": round(float(in_dv @ out_dv), 4),
            "in_vs_out_arousal_axis_cosine": round(float(in_da @ out_da), 4),
            "in_v_vs_a_orthogonality_cos": round(float(in_dv @ in_da), 4),
            "out_v_vs_a_orthogonality_cos": round(float(out_dv @ out_da), 4),
            "refusal_minus_compliance_in_cos_v": round(float(rc_in @ in_dv), 4),
            "refusal_minus_compliance_out_cos_v": round(float(rc_out @ out_dv), 4),
            "refusal_minus_compliance_in_vs_out_cos": round(float(rc_in @ rc_out), 4),
        },
    }
    arrays = {
        "qsa_indexer_q_ratios": idx_q_ratios,
        "qsa_indexer_k_ratios": idx_k_ratios,
        "qsa_wo_ratios": qsa_wo_ratios,
        "qsa_gate_ratios": qsa_gate_ratios,
    }
    return summary, arrays


def main() -> int:
    ap = argparse.ArgumentParser(description="0-GPU Structural Subsystems Atlas (Gaps #1, #3, #4, #5)")
    ap.add_argument("--gguf", default=DEFAULT_GGUF)
    ap.add_argument("--lexicon", default=DEFAULT_LEXICON)
    ap.add_argument("--prompts", default=DEFAULT_PROMPTS)
    ap.add_argument("--pack", default=DEFAULT_PACK)
    ap.add_argument("--acts", default=DEFAULT_ACTS)
    ap.add_argument("--stage2", default=DEFAULT_STAGE2)
    ap.add_argument("--out-json", default="/Volumes/External NVMe/Development/qwen4-mechinterp/results/phase1_v1_m3pro/structural_subsystems_atlas.json")
    ap.add_argument("--out-npz", default="/Volumes/External NVMe/Development/qwen4-mechinterp/results/phase1_v1_m3pro/structural_subsystems_scores.npz")
    args = ap.parse_args()

    t_all = time.perf_counter()
    lex = json.loads(Path(args.lexicon).read_text(encoding="utf-8"))
    emo_to_cluster = {e["emotion"]: e["cluster_name"] for e in lex["emotions"]}
    emo_to_va = {e["emotion"]: (float(e["valence_prior"]), float(e["arousal_prior"])) for e in lex["emotions"]}
    prompts = [json.loads(line) for line in Path(args.prompts).read_text(encoding="utf-8").splitlines() if line.strip()]

    print("[1/5] Building native 40-layer 14-axis residual bases...", flush=True)
    pack = np.load(args.pack, allow_pickle=True)
    P_layers, axis_names = _build_layer_basis(pack, emo_to_cluster)

    print("[2/5] Opening GGUF index + vocab (0-GPU seek)...", flush=True)
    idx = open_gguf_index(args.gguf, load_vocab=True)
    _, _, kv = read_gguf_kv(Path(args.gguf))
    vocab = idx.vocab_tokens or []
    print(f"      Loaded {len(idx.tensors)} tensors, vocab={len(vocab):,}", flush=True)

    print("[3/5] Auditing Gap #1: per_layer_token_embd (20.48B) + blk.1.ple_* (21M)...", flush=True)
    gap1 = audit_gap1_ple(idx, kv, P_layers, lex, vocab)
    print(f"      Done ({gap1['elapsed_sec']}s) | ple_value V/null={gap1['ple_value_global_v_over_null']}x, A/null={gap1['ple_value_global_a_over_null']}x | trigram L01 r_V={gap1['ngram_table_lexical_shortcut']['am_feeling_trigram']['l01_ple_value_proj_valence_r']}", flush=True)

    print("[4/5] Auditing Gap #3: GDN Mood Inertia Half-Lives (960 heads) + ssm_out + ssm_beta_alpha + z-gates...", flush=True)
    gap3, arr3 = audit_gap3_gdn_inertia(idx, P_layers, Path(args.acts), prompts, emo_to_va, emo_to_cluster)
    print(f"      Done ({gap3['elapsed_sec']}s) | tau_dyn p50={gap3['tau_dyn_percentiles_toks']['p50']} tok, p90={gap3['tau_dyn_percentiles_toks']['p90']}, max={gap3['tau_dyn_percentiles_toks']['max']} | FDR tau_V={gap3['fdr_q001_tau_valence_heads']}/960, tau_A={gap3['fdr_q001_tau_arousal_heads']}/960", flush=True)

    print("[5/5] Auditing Gap #4 (HC Global Workspace Routing, 342M) & Gap #5 (QSA Indexer + 160 Heads + token_embd)...", flush=True)
    gap4, arr4 = audit_gap4_hc_routing(idx, P_layers)
    gap5, arr5 = audit_gap5_qsa_and_embeddings(idx, P_layers, lex, vocab, Path(args.stage2))
    print(f"      HC done ({gap4['elapsed_sec']}s) | inject V/null={gap4['global_inject_v_over_null']}x, A/null={gap4['global_inject_a_over_null']}x", flush=True)
    print(f"      QSA+Emb done ({gap5['elapsed_sec']}s) | idx_Q V/null={gap5['qsa_indexer_global']['mean_q_v_over_null']}x A/null={gap5['qsa_indexer_global']['mean_q_a_over_null']}x | in-vs-out V_cos={gap5['token_embd_vs_output_symmetry']['in_vs_out_valence_axis_cosine']}", flush=True)

    out = {
        "schema_version": "qwen4_mechinterp.structural_subsystems_atlas.v1",
        "elapsed_sec": round(time.perf_counter() - t_all, 2),
        "axis_names": axis_names,
        "gap1_ple_20b": gap1,
        "gap3_gdn_mood_inertia": gap3,
        "gap4_hc_workspace_routing": gap4,
        "gap5_qsa_indexer_and_embeddings": gap5,
    }
    Path(args.out_json).write_text(json.dumps(out, indent=2), encoding="utf-8")
    np.savez_compressed(args.out_npz, **arr3, **arr4, **arr5)
    print(f"[SAVED] {args.out_json} & {args.out_npz} ({out['elapsed_sec']}s total)", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
