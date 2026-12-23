#!/usr/bin/env python3
"""Export compact binary basis file (`telemetry_basis.bin` v2) for llama-server live neural telemetry.

Produces a self-describing ~6.0 MB binary file (magic "QW4T" v2) loaded directly in C++
by llama-server (zero Python runtime dependency) containing:
  - 179 emotion names + valence/arousal priors
  - 4 full projection layers:
      * L10 (Early Internal)
      * L20 (Deep Internal — Unspoken Inner-Thought)
      * L27 (Late Affective Hub)
      * L39 (Pre-Unembedding Surface Output)
    Each with VA axes, 179 unit emotion directions, grand_tr_179 centering mean,
    and §1.1 neutral-PCA denoising projector U_neut.
  - 15 verified Phase 1/Whole-Brain FDR champion z-score stats (mean, std):
      0..8  : Original 9 champions (L21_E190, L16_E069, L21_E041, L14_N403, L14_N490,
              L15_N071, L30_N128, L28_H26_beta, L14_H09_alpha)
      9..11 : Expanded MoE router champions (L27_E048 arousal hub, L27_E101 29x +V, L15_E212 pure -V)
      12..14: Unspoken Inner-Thought circuitry (L13_N321 dampener, L32_N423 dampener, L10_N277 silent internal)
  - Sparse Dopamine / Value RPE predictor (arXiv:2602.00986) at L18 (29 sparse coordinates:
    idx, weight, mu, sd) for exact live Value V_t and Dopamine RPE delta_t = V_t - V_{t-1}.
"""

from __future__ import annotations

import argparse
import json
import struct
from collections import defaultdict
from pathlib import Path

import numpy as np

MAGIC = b"QW4T"
VERSION = 3
NAME_STRIDE = 32
PROJ_LAYERS = (10, 20, 27, 39)  # early, internal, hub, surface (full 179-emotion + VA)
EXTRA_VA_LAYERS = (18, 21, 31)  # Patch 0087 native mid-layer VA taps (VA-only, no 179-emo matrix)
ALL_VA_LAYERS = PROJ_LAYERS + EXTRA_VA_LAYERS
N_CHAMPIONS = 15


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
    ap = argparse.ArgumentParser(description="Export Qwen4-Scope v2 binary telemetry basis")
    ap.add_argument(
        "--pack",
        default="results/phase1_v1_m3pro/phase2_steering_pack.npz",
        help="Path to phase2_steering_pack.npz",
    )
    ap.add_argument(
        "--rpe-basis",
        default="results/phase1_v1_m3pro/workspace_rpe_basis.npz",
        help="Path to workspace_rpe_basis.npz (sparse Dopamine/Value RPE weights)",
    )
    ap.add_argument(
        "--atlas",
        default="results/phase1_v1_m3pro/phase1_dynamic_atlas.json",
        help="Path to phase1_dynamic_atlas.json",
    )
    ap.add_argument(
        "--harvest-dir",
        default="activations/phase1_v1_m3pro",
        help="Phase 1 harvested activation dir for exact centering mean, U_neut, and champion z-stats",
    )
    ap.add_argument(
        "--prompts",
        default="data/phase1_master_prompts.jsonl",
        help="Phase 1 master prompts JSONL",
    )
    ap.add_argument(
        "--out",
        default="results/phase1_v1_m3pro/telemetry_basis.bin",
        help="Output binary basis path",
    )
    args = ap.parse_args()

    pack = np.load(args.pack, allow_pickle=True)
    va_axes_v = np.asarray(pack["va_axes_v"], dtype=np.float32)              # [40, 2048]
    va_axes_a = np.asarray(pack["va_axes_a"], dtype=np.float32)              # [40, 2048]
    l179_dirs = np.asarray(pack["l179_dirs"], dtype=np.float32)              # [40, 179, 2048]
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

    # Load Sparse Dopamine / Value RPE weights (arXiv:2602.00986)
    rpe_layer = 18
    rpe_indices = np.zeros((0,), dtype=np.uint32)
    rpe_weights = np.zeros((0,), dtype=np.float32)
    rpe_mu_sparse = np.zeros((0,), dtype=np.float32)
    rpe_sd_sparse = np.ones((0,), dtype=np.float32)
    rpe_path = Path(args.rpe_basis)
    if rpe_path.exists():
        rpe_npz = np.load(rpe_path, allow_pickle=True)
        rpe_layer = int(rpe_npz["best_rpe_layer"])
        w_s = np.asarray(rpe_npz["rpe_w_sparse"][rpe_layer], dtype=np.float32)
        mu_s = np.asarray(rpe_npz["rpe_mu"][rpe_layer], dtype=np.float32)
        sd_s = np.maximum(np.asarray(rpe_npz["rpe_sd"][rpe_layer], dtype=np.float32), 1e-6)
        nz = np.where(np.abs(w_s) > 1e-6)[0]
        # Order by descending |weight| for inspection clarity
        nz = nz[np.argsort(-np.abs(w_s[nz]))]
        rpe_indices = nz.astype(np.uint32)
        rpe_weights = w_s[nz].astype(np.float32)
        rpe_mu_sparse = mu_s[nz].astype(np.float32)
        rpe_sd_sparse = sd_s[nz].astype(np.float32)
        print(
            f"[rpe] Loaded sparse Value/Dopamine RPE at L{rpe_layer}: nnz={len(nz)}/{n_embd} "
            f"({100.0 * len(nz) / n_embd:.2f}%), top5 dims={nz[:5].tolist()}"
        )

    means_by_layer = {il: np.zeros((n_embd,), dtype=np.float32) for il in ALL_VA_LAYERS}
    uneut_by_layer = {il: np.zeros((0, n_embd), dtype=np.float32) for il in ALL_VA_LAYERS}
    champion_stats = np.tile(np.array([[0.0, 1.0]], dtype=np.float32), (N_CHAMPIONS, 1))

    hdir = Path(args.harvest_dir)
    ppath = Path(args.prompts)
    missing = [str(p) for p in (hdir / "l_last.f16", hdir / "manifest.json", ppath) if not p.exists()]
    if missing:
        raise FileNotFoundError(f"Fail-closed basis export: required harvest inputs missing (refusing to emit zero means): {missing}")
    if True:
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
        for il in ALL_VA_LAYERS:
            H_mean = np.array(l_last[:, il, :, :], dtype=np.float32).mean(axis=1)  # [N, D]
            tr_means = np.stack([H_mean[l179_tr_by_emo[e]].mean(axis=0) for e in all_179_emotions])
            grand = tr_means.mean(axis=0).astype(np.float32)
            u_neut = _neutral_pca_projector(H_mean[idx_neut], var_thresh=0.50)
            means_by_layer[il] = grand
            uneut_by_layer[il] = u_neut

            if il == 27:
                va_means = np.stack([H_mean[l179_va_by_emo[e]].mean(axis=0) for e in all_179_emotions]) - grand
                va_den = va_means - (va_means @ u_neut.T) @ u_neut
                va_den_u = va_den / np.maximum(np.linalg.norm(va_den, axis=1, keepdims=True), 1e-12)
                pv = va_den_u @ va_axes_v[27]
                pa = va_den_u @ va_axes_a[27]
                atlas_l27 = {r["emotion"]: (r["proj_v_val"], r["proj_a_val"]) for r in atlas["va_coords_by_layer"]["L27"]}
                max_err = max(
                    max(abs(float(pv[i]) - atlas_l27[e][0]), abs(float(pa[i]) - atlas_l27[e][1]))
                    for i, e in enumerate(all_179_emotions)
                    if e in atlas_l27
                )
                print(f"[verify] L27 held-out VA projection max_abs_err vs atlas = {max_err:.6f} (k_neut={u_neut.shape[0]})")
                if max_err > 1e-3:
                    raise RuntimeError(f"Fail-closed basis export: L27 atlas max_abs_err={max_err:.6f} exceeds 1e-3")
            else:
                print(f"[proj]   L{il:02d} grand_mean & U_neut ready (k_neut={u_neut.shape[0]}, resid_norm={mean_resid_norms[il]:.2f})")

        # Empirical mean & std across all N Phase 1 prompts for all 15 champions
        moe_logits = np.memmap(hdir / "moe_logits.f16", dtype=np.float16, mode="r", shape=(N, L, dims["n_expert"]))
        shexp_swiglu = np.memmap(hdir / "shexp_swiglu.f16", dtype=np.float16, mode="r", shape=(N, L, dims["n_shexp"]))
        gdn_beta = np.memmap(hdir / "gdn_beta.f32", dtype=np.float32, mode="r", shape=(N, L, dims["n_gdn_h"]))
        gdn_alpha = np.memmap(hdir / "gdn_alpha.f32", dtype=np.float32, mode="r", shape=(N, L, dims["n_gdn_h"]))

        champs_raw = [
            # 0..8: Original 9 champions
            ("L21_E190",      np.asarray(moe_logits[:, 21, 190], dtype=np.float32)),
            ("L16_E069",      np.asarray(moe_logits[:, 16,  69], dtype=np.float32)),
            ("L21_E041",      np.asarray(moe_logits[:, 21,  41], dtype=np.float32)),
            ("L14_N403",      np.asarray(shexp_swiglu[:, 14, 403], dtype=np.float32)),
            ("L14_N490",      np.asarray(shexp_swiglu[:, 14, 490], dtype=np.float32)),
            ("L15_N071",      np.asarray(shexp_swiglu[:, 15,  71], dtype=np.float32)),
            ("L30_N128",      np.asarray(shexp_swiglu[:, 30, 128], dtype=np.float32)),
            ("L28_H26_beta",  np.asarray(gdn_beta[:, 28, 26], dtype=np.float32)),
            ("L14_H09_alpha", np.asarray(gdn_alpha[:, 14,  9], dtype=np.float32)),
            # 9..11: New FDR MoE router champions (telemetry_champions_v2.json)
            ("L27_E048",      np.asarray(moe_logits[:, 27,  48], dtype=np.float32)),
            ("L27_E101",      np.asarray(moe_logits[:, 27, 101], dtype=np.float32)),
            ("L15_E212",      np.asarray(moe_logits[:, 15, 212], dtype=np.float32)),
            # 12..14: Unspoken Inner-Thought homeostatic dampeners & silent internal neuron
            ("L13_N321",      np.asarray(shexp_swiglu[:, 13, 321], dtype=np.float32)),
            ("L32_N423",      np.asarray(shexp_swiglu[:, 32, 423], dtype=np.float32)),
            ("L10_N277",      np.asarray(shexp_swiglu[:, 10, 277], dtype=np.float32)),
        ]
        assert len(champs_raw) == N_CHAMPIONS
        for idx_c, (cname, arr) in enumerate(champs_raw):
            mu = float(arr.mean())
            sd = float(max(arr.std(), 1e-5))
            champion_stats[idx_c, 0] = mu
            champion_stats[idx_c, 1] = sd
            print(f"[champ {idx_c:2d}] {cname:14s}: mean={mu:+.4f}, std={sd:.4f}, min={arr.min():+.3f}, max={arr.max():+.3f}")

    # Pack fixed-stride emotion names
    names_buf = bytearray(n_emotions * NAME_STRIDE)
    for i, emo in enumerate(all_179_emotions):
        enc = emo.encode("ascii")[: NAME_STRIDE - 1]
        off = i * NAME_STRIDE
        names_buf[off : off + len(enc)] = enc

    # Header (64 bytes, version=3; backwards-compatible header with appended extra VA layers L18/L21/L31):
    # magic[4], version, n_embd, n_emotions, layer_l10, layer_l27, k_neut_l10, k_neut_l27,
    # name_stride, n_champions, resid_norm_l10, resid_norm_l27,
    # v2 extension fields in former reserved[4]:
    #   rpe_layer, rpe_nnz, k_neut_l20, k_neut_l39
    out_path = Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    header = struct.pack(
        "<4s9I2f4I",
        MAGIC,
        VERSION,
        n_embd,
        n_emotions,
        10,
        27,
        int(uneut_by_layer[10].shape[0]),
        int(uneut_by_layer[27].shape[0]),
        NAME_STRIDE,
        N_CHAMPIONS,
        float(mean_resid_norms[10]),
        float(mean_resid_norms[27]),
        int(rpe_layer),
        int(len(rpe_indices)),
        int(uneut_by_layer[20].shape[0]),
        int(uneut_by_layer[39].shape[0]),
    )
    assert len(header) == 64

    def write_layer_block(f, il: int) -> None:
        f.write(va_axes_v[il].astype("<f4").tobytes())
        f.write(va_axes_a[il].astype("<f4").tobytes())
        f.write(means_by_layer[il].astype("<f4").tobytes())
        f.write(uneut_by_layer[il].astype("<f4").tobytes())
        f.write(l179_dirs[il].astype("<f4").tobytes())

    with out_path.open("wb") as f:
        f.write(header)
        f.write(names_buf)
        f.write(emotion_va_priors.astype("<f4").tobytes())
        # v1-ordered core blocks: L10, L27
        write_layer_block(f, 10)
        write_layer_block(f, 27)
        # Champion z-score stats [15, 2]
        f.write(champion_stats.astype("<f4").tobytes())
        # v2 extension blocks: L20 (Deep Internal), L39 (Surface Output), + L18 Sparse RPE
        write_layer_block(f, 20)
        write_layer_block(f, 39)
        f.write(struct.pack("<2f", float(mean_resid_norms[20]), float(mean_resid_norms[39])))
        f.write(rpe_indices.astype("<u4").tobytes())
        f.write(rpe_weights.astype("<f4").tobytes())
        f.write(rpe_mu_sparse.astype("<f4").tobytes())
        f.write(rpe_sd_sparse.astype("<f4").tobytes())
        # v3 extension (Patch 0087): native mid-layer VA taps for L18, L21, L31
        f.write(struct.pack("<I", len(EXTRA_VA_LAYERS)))
        for il in EXTRA_VA_LAYERS:
            u_n = uneut_by_layer[il]
            f.write(struct.pack("<IIf", int(il), int(u_n.shape[0]), float(mean_resid_norms[il])))
            f.write(va_axes_v[il].astype("<f4").tobytes())
            f.write(va_axes_a[il].astype("<f4").tobytes())
            f.write(means_by_layer[il].astype("<f4").tobytes())
            f.write(u_n.astype("<f4").tobytes())

    size_kb = out_path.stat().st_size / 1024.0
    print(
        f"[ok] Wrote {out_path} v{VERSION} ({size_kb:.1f} KiB) | n_embd={n_embd} n_emo={n_emotions} "
        f"k_neut=(L10:{uneut_by_layer[10].shape[0]}, L18:{uneut_by_layer[18].shape[0]}, L20:{uneut_by_layer[20].shape[0]}, "
        f"L21:{uneut_by_layer[21].shape[0]}, L27:{uneut_by_layer[27].shape[0]}, L31:{uneut_by_layer[31].shape[0]}, L39:{uneut_by_layer[39].shape[0]}) "
        f"champs={N_CHAMPIONS} rpe=L{rpe_layer}({len(rpe_indices)} dims) extra_va={list(EXTRA_VA_LAYERS)}"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
