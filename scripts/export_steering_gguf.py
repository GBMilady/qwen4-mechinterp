#!/usr/bin/env python3
"""Phase 2 Calibrated GGUF v3 Control-Vector & Norm-Matched Null Exporter.

Sourced from `cortex-artificial-cognition/cortex_lab/scale35b.py` (`write_control_vector_gguf`, MIT).
Ingests `phase2_steering_pack.npz` (produced by `scripts/phase1_analyze.py`) and exports:
  1. Target steering GGUF v3 control vectors (`direction.{1..39}` in F32) scaled cleanly
     by each layer's empirical residual norm (`alpha_rel * mean_resid_norm[il]`) so steering
     doses are dimensionless relative perturbations `||Δh_l|| / ||h_l||` (e.g., 2%, 5%, 10%).
  2. Matched random orthogonal null GGUF v3 control vectors with IDENTICAL per-layer L2 norm
     and exact orthogonality to the Valence-Arousal plane + target direction (mandatory skeptical
     control per arXiv:2611.10123 / 2610.30361).
  3. Supports surgical layer masks for architectural ablation:
       - `l27_hub`   : [27, 28, 29, 30] (Qwen4-Cyber's L27-QSA ignition cluster)
       - `qsa_only`  : [23, 27, 31]     (QSA sparse-attention layers only)
       - `gdn_only`  : [24, 28, 30]     (GDN recurrent layers only)
       - `custom`    : any comma-separated 0-based layer indices (note: stock llama.cpp cvec
                       skips layer 0; layers 1..39 are valid).
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any

import numpy as np

CORTEX_ROOT = Path("/Volumes/External NVMe/Development/cortex-artificial-cognition")
sys.path.insert(0, str(CORTEX_ROOT))

from cortex_lab.scale35b import write_control_vector_gguf  # noqa: E402

LAYER_PRESETS: dict[str, list[int]] = {
    "l27_hub":  [27, 28, 29, 30],
    "qsa_only": [23, 27, 31],
    "gdn_only": [24, 28, 30],
    "deep_va":  [27, 30, 31, 32],
}

DEFAULT_DOSE_LADDER = [0.02, 0.05, 0.10, 0.15]


def _unit(v: np.ndarray) -> np.ndarray:
    v64 = np.asarray(v, dtype=np.float64)
    return (v64 / max(float(np.linalg.norm(v64)), 1e-12)).astype(np.float32)


def _orthogonal_random_unit(avoid: list[np.ndarray], seed: int) -> np.ndarray:
    rng = np.random.default_rng(seed)
    d = avoid[0].shape[0]
    r = rng.standard_normal(d).astype(np.float64)
    # Gram-Schmidt against all avoided directions (V, A, target)
    basis: list[np.ndarray] = []
    for a in avoid:
        u = np.asarray(a, dtype=np.float64)
        for b in basis:
            u = u - float(u @ b) * b
        n = float(np.linalg.norm(u))
        if n > 1e-10:
            basis.append(u / n)
    for b in basis:
        r = r - float(r @ b) * b
    return (r / max(float(np.linalg.norm(r)), 1e-12)).astype(np.float32)


def _select_direction(pack: Any, concept: str, layer: int) -> np.ndarray:
    c = concept.strip().lower()
    if c == "valence" or c == "+valence":
        return _unit(pack["va_axes_v"][layer])
    if c == "-valence":
        return -_unit(pack["va_axes_v"][layer])
    if c == "arousal" or c == "+arousal":
        return _unit(pack["va_axes_a"][layer])
    if c == "-arousal":
        return -_unit(pack["va_axes_a"][layer])
    if c == "vigilant_minus_playful":
        emos = [str(x) for x in pack["all_179_emotions"]]
        vi = emos.index("vigilant")
        pi = emos.index("playful")
        return _unit(pack["l179_dirs"][layer, vi] - pack["l179_dirs"][layer, pi])

    # Search 179-emotion bank first, then contrastive_216 bank
    emos_179 = [str(x) for x in pack["all_179_emotions"]]
    if c in emos_179:
        return _unit(pack["l179_dirs"][layer, emos_179.index(c)])
    emos_c216 = [str(x) for x in pack["c216_emotions"]]
    if c in emos_c216:
        return _unit(pack["c216_dirs"][layer, emos_c216.index(c)])
    raise ValueError(f"Unknown concept `{concept}`. Available: valence, arousal, vigilant_minus_playful, or any of 179 emotions.")


def export_pair(
    pack_path: Path,
    *,
    concept: str,
    layers: list[int],
    rel_dose: float,
    out_dir: Path,
    seed: int = 20261220,
) -> dict[str, Any]:
    pack = np.load(pack_path)
    mean_norms = pack["mean_resid_norms"]
    n_layers = int(mean_norms.shape[0])
    for il in layers:
        if il < 1 or il >= n_layers:
            raise ValueError(f"Layer {il} invalid for llama.cpp cvec (must be in 1..{n_layers - 1})")

    target_vecs: dict[int, np.ndarray] = {}
    null_vecs: dict[int, np.ndarray] = {}
    per_layer_meta: list[dict[str, Any]] = []

    for il in layers:
        u_t = _select_direction(pack, concept, il)
        u_null = _orthogonal_random_unit(
            [pack["va_axes_v"][il], pack["va_axes_a"][il], u_t],
            seed=seed + il * 997,
        )
        mag = float(rel_dose * mean_norms[il])
        target_vecs[il] = (u_t * mag).astype(np.float32)
        null_vecs[il] = (u_null * mag).astype(np.float32)
        per_layer_meta.append({
            "layer": il,
            "mean_resid_norm": round(float(mean_norms[il]), 4),
            "target_l2_norm": round(float(np.linalg.norm(target_vecs[il])), 4),
            "null_l2_norm": round(float(np.linalg.norm(null_vecs[il])), 4),
            "target_null_cos": round(float(u_t @ u_null), 6),
        })

    out_dir.mkdir(parents=True, exist_ok=True)
    safe_name = concept.replace(" ", "_").replace("+", "pos_").replace("-", "neg_")
    layer_tag = "_".join(f"L{il}" for il in layers)
    dose_tag = f"d{int(round(rel_dose * 1000)):03d}"

    target_gguf = out_dir / f"cvec_{safe_name}_{layer_tag}_{dose_tag}.gguf"
    null_gguf = out_dir / f"cvec_NULL_{safe_name}_{layer_tag}_{dose_tag}.gguf"

    # write_control_vector_gguf expects 0-based layer keys and writes direction.{1..N}
    write_control_vector_gguf(target_gguf, target_vecs, total_layers=n_layers, model_hint="qwen4exp")
    write_control_vector_gguf(null_gguf, null_vecs, total_layers=n_layers, model_hint="qwen4exp")

    receipt = {
        "schema_version": "qwen4_mechinterp.steering_export.v1",
        "concept": concept,
        "layers_0based": layers,
        "relative_dose": rel_dose,
        "target_gguf": str(target_gguf),
        "null_gguf": str(null_gguf),
        "target_bytes": target_gguf.stat().st_size,
        "null_bytes": null_gguf.stat().st_size,
        "per_layer": per_layer_meta,
    }
    (out_dir / f"cvec_{safe_name}_{layer_tag}_{dose_tag}.json").write_text(
        json.dumps(receipt, indent=2) + "\n", encoding="utf-8"
    )
    return receipt


def main() -> int:
    ap = argparse.ArgumentParser(description="Export calibrated Phase 2 GGUF v3 control vectors + matched orthogonal nulls")
    ap.add_argument("--pack", required=True, help="Path to phase2_steering_pack.npz")
    ap.add_argument("--concept", required=True, help="Emotion name, valence, arousal, or vigilant_minus_playful")
    ap.add_argument("--preset", choices=sorted(LAYER_PRESETS.keys()), default="l27_hub")
    ap.add_argument("--layers", default=None, help="Optional comma-separated 0-based layers overriding --preset")
    ap.add_argument("--dose", type=float, default=0.05, help="Relative perturbation ||Δh_l|| / ||h_l||")
    ap.add_argument("--out-dir", required=True)
    args = ap.parse_args()

    layers = [int(x) for x in args.layers.split(",")] if args.layers else LAYER_PRESETS[args.preset]
    receipt = export_pair(
        Path(args.pack),
        concept=args.concept,
        layers=layers,
        rel_dose=args.dose,
        out_dir=Path(args.out_dir),
    )
    print(json.dumps(receipt, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
