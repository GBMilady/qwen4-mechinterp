#!/usr/bin/env python3
"""Export compact binary basis file (`telemetry_basis.bin`) for llama-server live neural telemetry.

Produces a self-describing ~3 MB binary file (magic "QW4T" v1) loaded directly in C++
by llama-server (zero Python runtime dependency) containing:
  - 179 emotion names + valence/arousal priors
  - L10 (early peak) & L27 (late hub) VA axes, 179 unit emotion directions,
    grand_tr_179 centering mean, and §1.1 neutral-PCA denoising projector U_neut
  - Empirical Phase 1 mean & std for all 9 verified champion neurons/experts/gates
    so live telemetry emits both raw activations and standardized z-scores.
"""

from __future__ import annotations

import argparse
import json
import struct
from collections import defaultdict
from pathlib import Path

import numpy as np

MAGIC = b"QW4T"
VERSION = 1
NAME_STRIDE = 32
LAYER_EARLY = 10
LAYER_LATE = 27
N_CHAMPIONS = 9


def _neutral_pca_projector(X_neut: np.ndarray, var_thresh: float = 0.50) -> np.ndarray:
    Xc = X_neut.astype(np.float64) - X_neut.astype(np.float64).mean(axis=0, keepdims=True)
    _, s, Vt = np.linalg.svd(Xc, full_matrices=False)
    eig = s ** 2
    tot = float(eig.sum())
    if tot < 1e-12:
        return np.zeros((0, X_neut.shape[1]), dtype=np.float32)
    cum = np.cumsum(eig) / tot
    k = int(np.searchsorted(cum, var_thresh) + 1)
    k = min(k, Vt.shape[0] - 1) if Vt.shape[0] > 1 else 1
    return Vt[:k].astype(np.float32)


def main() -> int:
    ap = argparse.ArgumentParser(description="Export Qwen4-Scope binary telemetry basis")
    ap.add_argument(
        "--pack",
        default="results/phase1_v1_m3pro/phase2_steering_pack.npz",
        help="Path to phase2_steering_pack.npz",
    )
    ap.add_argument(
        "--atlas",
        default="results/phase1_v1_m3pro/phase1_dynamic_atlas.json",
        help="Path to phase1_dynamic_atlas.json",
    )
    ap.add_argument(
        "--harvest-dir",
        default="activations/phase1_v1_m3pro",
        help="Optional Phase 1 harvested activation dir for exact centering mean, U_neut, and champion z-stats",
    )
    ap.add_argument(
        "--prompts",
        default="data/phase1_master_prompts.jsonl",
        help="Phase 1 master prompts JSONL (used with --harvest-dir)",
    )
    ap.add_argument(
        "--out",
        default="results/phase1_v1_m3pro/telemetry_basis.bin",
        help="Output binary basis path",
    )
    args = ap.parse_args()

    pack = np.load(args.pack, allow_pickle=True)
    va_axes_v = np.asarray(pack["va_axes_v"], dtype=np.float32)        # [40, 2048]
    va_axes_a = np.asarray(pack["va_axes_a"], dtype=np.float32)        # [40, 2048]
    l179_dirs = np.asarray(pack["l179_dirs"], dtype=np.float32)        # [40, 179, 2048]
    mean_resid_norms = np.asarray(pack["mean_resid_norms"], dtype=np.float32)  # [40]
    all_179_emotions = [str(e) for e in pack["all_179_emotions"]]

    n_layers, n_emotions, n_embd = l179_dirs.shape
    assert len(all_179_emotions) == n_emotions
    assert va_axes_v.shape == (n_layers, n_embd)
    assert va_axes_a.shape == (n_layers, n_embd)

    # Extract valence/arousal priors from atlas
    atlas = json.loads(Path(args.atlas).read_text(encoding="utf-8"))
    va_prior_map: dict[str, tuple[float, float]] = {}
    for row in atlas.get("va_coords_by_layer", {}).get("L27", []):
        va_prior_map[row["emotion"]] = (
            float(row.get("valence_prior", 0.0)),
            float(row.get("arousal_prior", 0.0)),
        )
    emotion_va_priors = np.zeros((n_emotions, 2), dtype=np.float32)
    for i, emo in enumerate(all_179_emotions):
        v_p, a_p = va_prior_map.get(emo, (0.0, 0.0))
        emotion_va_priors[i, 0] = v_p
        emotion_va_priors[i, 1] = a_p

    # Default zero centering / empty neutral projector / unit champion stats
    mean_early = np.zeros((n_embd,), dtype=np.float32)
    mean_late = np.zeros((n_embd,), dtype=np.float32)
    u_neut_early = np.zeros((0, n_embd), dtype=np.float32)
    u_neut_late = np.zeros((0, n_embd), dtype=np.float32)
    champion_stats = np.tile(np.array([[0.0, 1.0]], dtype=np.float32), (N_CHAMPIONS, 1))

    hdir = Path(args.harvest_dir)
    ppath = Path(args.prompts)
    if (hdir / "l_last.f16").exists() and (hdir / "manifest.json").exists() and ppath.exists():
        manifest = json.loads((hdir / "manifest.json").read_text(encoding="utf-8"))
        rows = [json.loads(ln) for ln in ppath.read_text(encoding="utf-8").splitlines() if ln.strip()]
        N = int(manifest["n_prompts"])
        dims = manifest["dims"]
        L, HC, D = dims["n_layers"], dims["n_hc"], dims["n_embd"]
        assert D == n_embd and N == len(rows)

        idx_179 = [i for i, r in enumerate(rows) if r["suite"] == "lexicon_179"]
        idx_neut = [i for i, r in enumerate(rows) if r["suite"] == "neutral_denoise"]
        l179_tr_by_emo: dict[str, list[int]] = defaultdict(list)
        l179_va_by_emo: dict[str, list[int]] = defaultdict(list)
        for gi in idx_179:
            r = rows[gi]
            if r["split"] == "train":
                l179_tr_by_emo[r["emotion"]].append(gi)
            else:
                l179_va_by_emo[r["emotion"]].append(gi)

        l_last = np.memmap(hdir / "l_last.f16", dtype=np.float16, mode="r", shape=(N, L, HC, D))
        for tag, il in [("early", LAYER_EARLY), ("late", LAYER_LATE)]:
            H_mean = np.array(l_last[:, il, :, :], dtype=np.float32).mean(axis=1)  # [N, D]
            tr_means = np.stack([H_mean[l179_tr_by_emo[e]].mean(axis=0) for e in all_179_emotions])
            grand = tr_means.mean(axis=0).astype(np.float32)
            u_neut = _neutral_pca_projector(H_mean[idx_neut], var_thresh=0.50)
            if tag == "early":
                mean_early = grand
                u_neut_early = u_neut
            else:
                mean_late = grand
                u_neut_late = u_neut

                # Self-verify exact L27 atlas coordinate parity on held-out val emotions
                va_means = np.stack([H_mean[l179_va_by_emo[e]].mean(axis=0) for e in all_179_emotions]) - grand
                va_den = va_means - (va_means @ u_neut.T) @ u_neut
                va_den_u = va_den / np.maximum(np.linalg.norm(va_den, axis=1, keepdims=True), 1e-12)
                pv = va_den_u @ va_axes_v[LAYER_LATE]
                pa = va_den_u @ va_axes_a[LAYER_LATE]
                atlas_l27 = {r["emotion"]: (r["proj_v_val"], r["proj_a_val"]) for r in atlas["va_coords_by_layer"]["L27"]}
                max_err = max(
                    max(abs(float(pv[i]) - atlas_l27[e][0]), abs(float(pa[i]) - atlas_l27[e][1]))
                    for i, e in enumerate(all_179_emotions)
                    if e in atlas_l27
                )
                print(f"[verify] L27 held-out VA projection max_abs_err vs atlas = {max_err:.6f} (k_neut={u_neut.shape[0]})")

        # Champion neuron/expert/gate empirical mean & std across all N Phase 1 prompts
        moe_logits = np.memmap(hdir / "moe_logits.f16", dtype=np.float16, mode="r", shape=(N, L, dims["n_expert"]))
        shexp_swiglu = np.memmap(hdir / "shexp_swiglu.f16", dtype=np.float16, mode="r", shape=(N, L, dims["n_shexp"]))
        gdn_beta = np.memmap(hdir / "gdn_beta.f32", dtype=np.float32, mode="r", shape=(N, L, dims["n_gdn_h"]))
        gdn_alpha = np.memmap(hdir / "gdn_alpha.f32", dtype=np.float32, mode="r", shape=(N, L, dims["n_gdn_h"]))

        champs_raw = [
            ("L21_E190", np.asarray(moe_logits[:, 21, 190], dtype=np.float32)),
            ("L16_E069", np.asarray(moe_logits[:, 16, 69], dtype=np.float32)),
            ("L21_E041", np.asarray(moe_logits[:, 21, 41], dtype=np.float32)),
            ("L14_N403", np.asarray(shexp_swiglu[:, 14, 403], dtype=np.float32)),
            ("L14_N490", np.asarray(shexp_swiglu[:, 14, 490], dtype=np.float32)),
            ("L15_N071", np.asarray(shexp_swiglu[:, 15, 71], dtype=np.float32)),
            ("L30_N128", np.asarray(shexp_swiglu[:, 30, 128], dtype=np.float32)),
            ("L28_H26_beta", np.asarray(gdn_beta[:, 28, 26], dtype=np.float32)),
            ("L14_H09_alpha", np.asarray(gdn_alpha[:, 14, 9], dtype=np.float32)),
        ]
        for idx_c, (cname, arr) in enumerate(champs_raw):
            mu = float(arr.mean())
            sd = float(max(arr.std(), 1e-5))
            champion_stats[idx_c, 0] = mu
            champion_stats[idx_c, 1] = sd
            print(f"[champ {idx_c}] {cname:14s}: mean={mu:+.4f}, std={sd:.4f}, min={arr.min():+.3f}, max={arr.max():+.3f}")

    # Pack fixed-stride emotion names
    names_buf = bytearray(n_emotions * NAME_STRIDE)
    for i, emo in enumerate(all_179_emotions):
        enc = emo.encode("ascii")[: NAME_STRIDE - 1]
        off = i * NAME_STRIDE
        names_buf[off : off + len(enc)] = enc

    out_path = Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    header = struct.pack(
        "<4s9I2f4I",
        MAGIC,
        VERSION,
        n_embd,
        n_emotions,
        LAYER_EARLY,
        LAYER_LATE,
        int(u_neut_early.shape[0]),
        int(u_neut_late.shape[0]),
        NAME_STRIDE,
        N_CHAMPIONS,
        float(mean_resid_norms[LAYER_EARLY]),
        float(mean_resid_norms[LAYER_LATE]),
        0,
        0,
        0,
        0,
    )
    assert len(header) == 64

    with out_path.open("wb") as f:
        f.write(header)
        f.write(names_buf)
        f.write(emotion_va_priors.astype("<f4").tobytes())
        # Early (L10) block
        f.write(va_axes_v[LAYER_EARLY].astype("<f4").tobytes())
        f.write(va_axes_a[LAYER_EARLY].astype("<f4").tobytes())
        f.write(mean_early.astype("<f4").tobytes())
        f.write(u_neut_early.astype("<f4").tobytes())
        f.write(l179_dirs[LAYER_EARLY].astype("<f4").tobytes())
        # Late (L27) block
        f.write(va_axes_v[LAYER_LATE].astype("<f4").tobytes())
        f.write(va_axes_a[LAYER_LATE].astype("<f4").tobytes())
        f.write(mean_late.astype("<f4").tobytes())
        f.write(u_neut_late.astype("<f4").tobytes())
        f.write(l179_dirs[LAYER_LATE].astype("<f4").tobytes())
        # Champion z-score stats
        f.write(champion_stats.astype("<f4").tobytes())

    size_kb = out_path.stat().st_size / 1024.0
    print(
        f"[ok] Wrote {out_path} ({size_kb:.1f} KiB) | n_embd={n_embd} n_emo={n_emotions} "
        f"k_neut=({u_neut_early.shape[0]},{u_neut_late.shape[0]}) champs={N_CHAMPIONS}"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
