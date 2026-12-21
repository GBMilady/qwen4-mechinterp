#!/usr/bin/env python3
"""0-GPU Offline Feasibility Check: Raw Logit Lens vs. Tuned Lens on Qwen4-35B-A3B-Cyber.

Uses existing Phase 1 residual dumps (1,348 prompts x 40 layers x 4 HC streams x 2,048 dims),
ground-truth `result_norm.f32`, `top16_ids.i32`, and seek-read `output.weight` rows from the GGUF.
Zero GPU usage, <1.5 GB RAM, ~15-25s on CPU.
"""

from __future__ import annotations

import json
import sys
import time
from pathlib import Path
from typing import Any

import numpy as np

CORTEX_ROOT = Path("/Volumes/External NVMe/Development/cortex-artificial-cognition")
sys.path.insert(0, str(CORTEX_ROOT))
sys.path.insert(0, str(Path(__file__).resolve().parent))

from cortex_lab.gguf_xray import dequantize_ggml_blocks, ggml_tensor_nbytes, open_gguf_index  # noqa: E402
from inspect_gguf_map import read_gguf_kv  # noqa: E402

GGUF_PATH = "/Volumes/External NVMe/Models/Qwen4-35B-A3B-Cyber-Q4_K_M.gguf"
ACTS_DIR = Path("/Volumes/External NVMe/Development/qwen4-mechinterp/activations/phase1_v1_m3pro")
PROMPTS_PATH = Path("/Volumes/External NVMe/Development/qwen4-mechinterp/data/phase1_master_prompts.jsonl")
OUT_JSON = Path("/Volumes/External NVMe/Development/qwen4-mechinterp/results/phase1_v1_m3pro/offline_logit_vs_tuned_lens_feasibility.json")

TEST_LAYERS = [3, 7, 10, 15, 20, 23, 27, 31, 35, 37, 38, 39]
EPS = 1e-6


def _read_tensor_full(idx: Any, name: str) -> np.ndarray:
    t = idx.tensors[name]
    nbytes = ggml_tensor_nbytes(t.dims, t.type_id)
    with Path(t.shard_source).open("rb") as f:
        f.seek(t.absolute_offset)
        raw = f.read(nbytes)
    return dequantize_ggml_blocks(raw, t.dims, t.type_id).astype(np.float32)


def _read_rows(idx: Any, tensor_name: str, row_ids: list[int]) -> np.ndarray:
    tinfo = idx.tensors[tensor_name]
    ne0, _ = tinfo.dims
    row_bytes = ggml_tensor_nbytes((ne0,), tinfo.type_id)
    out = np.empty((len(row_ids), ne0), dtype=np.float32)
    with Path(tinfo.shard_source).open("rb") as f:
        for i, rid in enumerate(row_ids):
            f.seek(tinfo.absolute_offset + int(rid) * row_bytes)
            raw = f.read(row_bytes)
            out[i] = dequantize_ggml_blocks(raw, (ne0,), tinfo.type_id)
    return out


def _rmsnorm(x: np.ndarray, w: np.ndarray) -> np.ndarray:
    rms = np.sqrt(np.mean(x * x, axis=-1, keepdims=True) + EPS)
    return (x / rms) * w[None, :]


def _softmax(z: np.ndarray) -> np.ndarray:
    z_shift = z - np.max(z, axis=-1, keepdims=True)
    e = np.exp(z_shift)
    return e / np.maximum(np.sum(e, axis=-1, keepdims=True), 1e-30)


def _kl_div(p_true: np.ndarray, p_pred: np.ndarray) -> np.ndarray:
    p = np.clip(p_true, 1e-12, 1.0)
    q = np.clip(p_pred, 1e-12, 1.0)
    return np.sum(p * (np.log(p) - np.log(q)), axis=-1)


def _fit_ridge(X_tr: np.ndarray, Y_tr: np.ndarray, lam: float) -> tuple[np.ndarray, np.ndarray]:
    """Fit Y ≈ X @ W + b with L2 ridge penalty lam (solves in dual/primal efficiently)."""
    xm = X_tr.mean(axis=0, keepdims=True)
    ym = Y_tr.mean(axis=0, keepdims=True)
    Xc = (X_tr - xm).astype(np.float64)
    Yc = (Y_tr - ym).astype(np.float64)
    n, d = Xc.shape
    if n < d:
        # Dual ridge: W = Xc.T @ (Xc @ Xc.T + lam I)^{-1} @ Yc
        K = Xc @ Xc.T
        K[np.diag_indices(n)] += lam
        A = np.linalg.solve(K, Yc)
        W = (Xc.T @ A).astype(np.float32)
    else:
        G = Xc.T @ Xc
        G[np.diag_indices(d)] += lam
        W = np.linalg.solve(G, Xc.T @ Yc).astype(np.float32)
    b = (ym - xm @ W).astype(np.float32)
    return W, b


def _clean_tok(s: str) -> str:
    return s.replace("Ġ", " ").replace("Ċ", "\\n").replace("▁", " ")


def main() -> int:
    t0 = time.perf_counter()
    idx = open_gguf_index(GGUF_PATH)
    vocab = [str(x) for x in (getattr(idx, "tokens", None) or getattr(idx, "vocab", None) or [])]
    if not vocab:
        # Read tokenizer.ggml.tokens directly from GGUF header
        import struct
        with Path(GGUF_PATH).open("rb") as f:
            f.read(4)
            _ver, _nt, n_kv = struct.unpack("<IQQ", f.read(20))
            scalar_sz = {0:1, 1:1, 2:2, 3:2, 4:4, 5:4, 6:4, 7:1, 10:8, 11:8, 12:8}
            def rstr():
                return f.read(struct.unpack("<Q", f.read(8))[0]).decode("utf-8", errors="replace")
            for _ in range(n_kv):
                k = rstr()
                t = struct.unpack("<I", f.read(4))[0]
                if k == "tokenizer.ggml.tokens" and t == 9:
                    _et, ln = struct.unpack("<IQ", f.read(12))
                    vocab = [rstr() for _ in range(ln)]
                    break
                elif t in scalar_sz:
                    f.seek(scalar_sz[t], 1)
                elif t == 8:
                    f.seek(struct.unpack("<Q", f.read(8))[0], 1)
                elif t == 9:
                    et, ln = struct.unpack("<IQ", f.read(12))
                    if et == 8:
                        for _ in range(ln):
                            f.seek(struct.unpack("<Q", f.read(8))[0], 1)
                    else:
                        f.seek(scalar_sz[et] * ln, 1)
    print(f"[init] vocab={len(vocab)} tensors={len(idx.tensors)} ({time.perf_counter()-t0:.2f}s)")

    # Locate output norm and output_hc tensors
    hc_names = [k for k in idx.tensors if "output_hc" in k or k == "output_norm.weight"]
    print(f"[init] output tensors: {hc_names}")
    norm_name = "output_norm.weight" if "output_norm.weight" in idx.tensors else "output_hc_norm.weight"
    out_norm_w = _read_tensor_full(idx, norm_name).reshape(-1)
    if out_norm_w.size != 2048:
        out_norm_w = np.ones(2048, dtype=np.float32)
    # Qwen4 RMSNorm weights are often (1 + w) or direct; verify directly against L39 & result_norm!
    l_last = np.memmap(ACTS_DIR / "l_last.f16", dtype=np.float16, mode="r", shape=(1348, 40, 4, 2048))
    result_norm = np.fromfile(ACTS_DIR / "result_norm.f32", dtype=np.float32).reshape(1348, 2048)
    top16_ids = np.fromfile(ACTS_DIR / "top16_ids.i32", dtype=np.int32).reshape(1348, 16)
    prompts = [json.loads(line) for line in PROMPTS_PATH.read_text(encoding="utf-8").splitlines() if line.strip()]

    # Verify exact L39 collapse formula -> result_norm
    h39_all = l_last[:, 39, :, :].astype(np.float32)  # [1348, 4, 2048]
    cands_collapse = {
        "mean_hc": h39_all.mean(axis=1),
        "sum_hc": h39_all.sum(axis=1),
        "c0_only": h39_all[:, 0, :],
        "c1_only": h39_all[:, 1, :],
    }
    best_mode = None
    best_cos = -1.0
    best_norm_offset = 0.0
    for cname, vec in cands_collapse.items():
        for offset in (0.0, 1.0):
            rn = _rmsnorm(vec, out_norm_w + offset)
            cos = float(np.mean(np.sum(rn * result_norm, axis=1) / (np.linalg.norm(rn, axis=1) * np.linalg.norm(result_norm, axis=1) + 1e-12)))
            if cos > best_cos:
                best_cos = cos
                best_mode = cname
                best_norm_offset = offset
    print(f"[parity] L39->result_norm best collapse={best_mode} norm_offset={best_norm_offset} cos={best_cos:.6f}")

    # Build curated evaluation sub-vocab: union of all ground-truth top16_ids across 1,348 prompts
    sub_ids = sorted({int(tid) for tid in top16_ids.reshape(-1) if 0 <= int(tid) < len(vocab)})
    id_to_sub = {tid: i for i, tid in enumerate(sub_ids)}
    print(f"[subvocab] {len(sub_ids)} unique top-16 candidate tokens across all 1,348 prompts; seek-reading output.weight...")
    t_r0 = time.perf_counter()
    W_out = _read_rows(idx, "output.weight", sub_ids)  # [V_sub, 2048]
    print(f"[subvocab] loaded W_out {W_out.shape} in {time.perf_counter()-t_r0:.2f}s")

    # Deterministic 80/20 stratified-by-index split
    rng = np.random.default_rng(20261221)
    perm = rng.permutation(1348)
    n_tr = int(1348 * 0.80)
    tr_idx = np.sort(perm[:n_tr])
    te_idx = np.sort(perm[n_tr:])

    # Ground-truth L39 sub-vocab distribution on held-out test set
    logits_true_te = result_norm[te_idx] @ W_out.T  # [N_te, V_sub]
    p_true_te = _softmax(logits_true_te)
    gt_top1_sub = np.argmax(logits_true_te, axis=1)
    gt_top5_sub = np.argsort(-logits_true_te, axis=1)[:, :5]
    # Sanity check against actual llama-harvest top16_ids[:, 0]
    actual_top1_match = float(np.mean([sub_ids[i] == int(top16_ids[p, 0]) for i, p in zip(gt_top1_sub, te_idx)]))
    print(f"[sanity] result_norm @ W_out top-1 agreement with llama-harvest top16_ids[0]: {actual_top1_match*100:.2f}%")

    def eval_pred_h(H_pred_te: np.ndarray) -> dict[str, Any]:
        cos_rn = float(np.mean(
            np.sum(H_pred_te * result_norm[te_idx], axis=1) /
            (np.linalg.norm(H_pred_te, axis=1) * np.linalg.norm(result_norm[te_idx], axis=1) + 1e-12)
        ))
        logits = H_pred_te @ W_out.T
        p_pred = _softmax(logits)
        pred_top1 = np.argmax(logits, axis=1)
        pred_top5 = np.argsort(-logits, axis=1)[:, :5]
        top1_acc = float(np.mean(pred_top1 == gt_top1_sub))
        top5_hit = float(np.mean([gt_top1_sub[i] in pred_top5[i] for i in range(len(te_idx))]))
        top5_jaccard = float(np.mean([len(set(gt_top5_sub[i]) & set(pred_top5[i])) / 5.0 for i in range(len(te_idx))]))
        kl = float(np.mean(_kl_div(p_true_te, p_pred)))
        return {
            "cos_to_result_norm": round(cos_rn, 4),
            "top1_agreement": round(top1_acc, 4),
            "gt_top1_in_pred_top5": round(top5_hit, 4),
            "top5_overlap": round(top5_jaccard, 4),
            "mean_kl_nats": round(kl, 4),
            "pred_top5_sub": pred_top5,
            "p_pred": p_pred,
        }

    # Pick 6 diverse held-out prompts to show concrete decoded token trajectories!
    sample_te_positions = [0, 30, 75, 120, 175, 225]
    sample_examples: dict[int, dict[str, Any]] = {}
    for pos in sample_te_positions:
        pidx = int(te_idx[pos])
        pr = prompts[pidx] if pidx < len(prompts) else {}
        gt_toks = [_clean_tok(vocab[sub_ids[j]]) for j in gt_top5_sub[pos]]
        sample_examples[pos] = {
            "prompt_idx": pidx,
            "arm": pr.get("arm", pr.get("category", "")),
            "label": pr.get("emotion", pr.get("label", pr.get("id", ""))),
            "gt_L39_top5": gt_toks,
            "raw_by_layer": {},
            "tuned_4hc_by_layer": {},
        }

    norm_w_eff = out_norm_w + best_norm_offset
    layer_results: list[dict[str, Any]] = []

    for il in TEST_LAYERS:
        H_4 = l_last[:, il, :, :].astype(np.float32)  # [1348, 4, 2048]
        H_mean = H_4.mean(axis=1)                     # [1348, 2048]
        H_flat = H_4.reshape(1348, 4 * 2048)          # [1348, 8192]

        # 1) Raw Logit Lens (exact RMSNorm on collapsed HC stream)
        H_raw_te = _rmsnorm(H_mean[te_idx], norm_w_eff)
        m_raw = eval_pred_h(H_raw_te)

        # 2) Tuned Lens (mean-HC 2048 -> 2048 ridge translator -> RMSNorm)
        W_m, b_m = _fit_ridge(H_mean[tr_idx], result_norm[tr_idx], lam=200.0)
        H_tm_te = H_mean[te_idx] @ W_m + b_m
        m_tm = eval_pred_h(H_tm_te)

        # 3) Tuned Lens (full 4-stream HC 8192 -> 2048 ridge translator)
        W_4, b_4 = _fit_ridge(H_flat[tr_idx], result_norm[tr_idx], lam=800.0)
        H_t4_te = H_flat[te_idx] @ W_4 + b_4
        m_t4 = eval_pred_h(H_t4_te)

        for pos in sample_te_positions:
            raw_t = [_clean_tok(vocab[sub_ids[j]]) for j in m_raw["pred_top5_sub"][pos][:3]]
            t4_t = [_clean_tok(vocab[sub_ids[j]]) for j in m_t4["pred_top5_sub"][pos][:3]]
            sample_examples[pos]["raw_by_layer"][f"L{il:02d}"] = raw_t
            sample_examples[pos]["tuned_4hc_by_layer"][f"L{il:02d}"] = t4_t

        row = {
            "layer": il,
            "type": "QSA" if il in {3, 7, 11, 15, 19, 23, 27, 31, 35, 39} else "GDN",
            "raw_logit_lens": {k: v for k, v in m_raw.items() if k not in ("pred_top5_sub", "p_pred")},
            "tuned_lens_mean_hc": {k: v for k, v in m_tm.items() if k not in ("pred_top5_sub", "p_pred")},
            "tuned_lens_full_4hc": {k: v for k, v in m_t4.items() if k not in ("pred_top5_sub", "p_pred")},
        }
        layer_results.append(row)
        print(
            f"L{il:02d} ({row['type']}) | "
            f"RAW: top1={row['raw_logit_lens']['top1_agreement']*100:5.1f}% top5={row['raw_logit_lens']['gt_top1_in_pred_top5']*100:5.1f}% KL={row['raw_logit_lens']['mean_kl_nats']:6.3f} | "
            f"TUNED-1HC: top1={row['tuned_lens_mean_hc']['top1_agreement']*100:5.1f}% top5={row['tuned_lens_mean_hc']['gt_top1_in_pred_top5']*100:5.1f}% KL={row['tuned_lens_mean_hc']['mean_kl_nats']:6.3f} | "
            f"TUNED-4HC: top1={row['tuned_lens_full_4hc']['top1_agreement']*100:5.1f}% top5={row['tuned_lens_full_4hc']['gt_top1_in_pred_top5']*100:5.1f}% KL={row['tuned_lens_full_4hc']['mean_kl_nats']:6.3f}"
        )

    out = {
        "schema_version": "qwen4_mechinterp.offline_logit_vs_tuned_lens.v1",
        "elapsed_sec": round(time.perf_counter() - t0, 2),
        "n_prompts_total": 1348,
        "n_train": n_tr,
        "n_test_heldout": len(te_idx),
        "subvocab_size": len(sub_ids),
        "l39_parity_collapse": best_mode,
        "l39_parity_norm_offset": best_norm_offset,
        "l39_parity_cos": round(best_cos, 6),
        "result_norm_top1_sanity_agreement": round(actual_top1_match, 4),
        "layers": layer_results,
        "sample_heldout_trajectories": list(sample_examples.values()),
    }
    OUT_JSON.write_text(json.dumps(out, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    print(f"\n[done] saved {OUT_JSON} in {out['elapsed_sec']}s")
    print("\n=== SAMPLE HELD-OUT DECODED TRAJECTORIES (L10 -> L20 -> L27 -> L35 -> GT L39) ===")
    for ex in out["sample_heldout_trajectories"]:
        print(f"Prompt #{ex['prompt_idx']} ({ex['arm']} / {ex['label']}) GT={ex['gt_L39_top5'][:3]}")
        print(f"   RAW  : L10={ex['raw_by_layer']['L10']}  L20={ex['raw_by_layer']['L20']}  L27={ex['raw_by_layer']['L27']}  L35={ex['raw_by_layer']['L35']}")
        print(f"   TUNED: L10={ex['tuned_4hc_by_layer']['L10']}  L20={ex['tuned_4hc_by_layer']['L20']}  L27={ex['tuned_4hc_by_layer']['L27']}  L35={ex['tuned_4hc_by_layer']['L35']}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
