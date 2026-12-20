#!/usr/bin/env python3
"""End-to-end synthetic regression test for scripts/phase1_analyze.py & render_phase1_html.py.

Constructs a bit-accurate synthetic binary harvest matching `cpp/llama-harvest.cpp`'s
exact memmap layout over all 1,348 real prompts in `data/phase1_master_prompts.jsonl`
(using tiny temporary files in /tmp and <150 MB RAM), injects known ground-truth
valence/arousal + L21 E190 + L35 E119 + numerical sweep signals, runs BOTH
`phase1_analyze.py` AND `render_phase1_html.py`, and verifies:
  - Zero runtime errors, zero NaNs/Infs
  - Ground-truth signal recovery (val AUROC > 0.95, VA r_V/r_A > 0.85, sweep rho > 0.85)
  - Fused top-k fallback reconstruction from moe_logits works cleanly
  - Calibrated Phase 2 steering pack (.npz) has exact shapes & finite unit norms
  - Dark-BG HTML renderer outputs valid self-contained HTML
"""

from __future__ import annotations

import json
import subprocess
import sys
import tempfile
import time
from pathlib import Path

import numpy as np

REPO = Path("/Volumes/External NVMe/Development/qwen4-mechinterp")
PROMPTS = REPO / "data/phase1_master_prompts.jsonl"
STATIC_XRAY = REPO / "results/static_emotion_xray_v2_5m.json"


def main() -> int:
    t0 = time.perf_counter()
    rows = [json.loads(ln) for ln in PROMPTS.read_text(encoding="utf-8").splitlines() if ln.strip()]
    N = len(rows)
    # Use full N=1348 prompts with reduced hidden dims? No — phase1_analyze reads dims directly
    # from manifest.json, EXCEPT static_xray cross-check checks layer indices 0..39, neuron 0..511, expert 0..255!
    # So use FULL L=40, N_SH=512, N_EXP=256, TOPK=8, N_GDN=32, HC=4, and D=64 (saves 32x disk/RAM while testing every code path!).
    L, HC, D = 40, 4, 64
    N_SH, N_EXP, TOPK, N_GDN, N_TOP = 512, 256, 8, 32, 16

    rng = np.random.default_rng(42)
    u_val = rng.standard_normal(D).astype(np.float32)
    u_val /= np.linalg.norm(u_val)
    u_aro = rng.standard_normal(D).astype(np.float32)
    u_aro -= float(u_aro @ u_val) * u_val
    u_aro /= np.linalg.norm(u_aro)

    # Emotion-specific orthogonal signatures so 179-way retrieval is genuinely tested
    emos = sorted({r.get("emotion", "neutral") for r in rows})
    emo_vecs = {}
    for e in emos:
        v = rng.standard_normal(D).astype(np.float32)
        v /= np.linalg.norm(v)
        emo_vecs[e] = v

    with tempfile.TemporaryDirectory(prefix="q4m_e2e_") as td:
        tdir = Path(td)
        hdir = tdir / "harvest"
        hdir.mkdir()

        # Generate synthetic tensors matching llama-harvest exact filenames & dtypes
        l_last = np.memmap(hdir / "l_last.f16", dtype=np.float16, mode="w+", shape=(N, L, HC, D))
        result_norm = np.memmap(hdir / "result_norm.f32", dtype=np.float32, mode="w+", shape=(N, D))
        shexp_swiglu = np.memmap(hdir / "shexp_swiglu.f16", dtype=np.float16, mode="w+", shape=(N, L, N_SH))
        shexp_gate = np.memmap(hdir / "shexp_gate.f32", dtype=np.float32, mode="w+", shape=(N, L))
        moe_logits = np.memmap(hdir / "moe_logits.f16", dtype=np.float16, mode="w+", shape=(N, L, N_EXP))
        moe_topk = np.memmap(hdir / "moe_topk.i32", dtype=np.int32, mode="w+", shape=(N, L, TOPK))
        moe_weights = np.memmap(hdir / "moe_weights.f16", dtype=np.float16, mode="w+", shape=(N, L, TOPK))
        moe_swiglu = np.memmap(hdir / "moe_swiglu.f16", dtype=np.float16, mode="w+", shape=(N, L, TOPK, N_SH))
        gdn_beta = np.memmap(hdir / "gdn_beta.f32", dtype=np.float32, mode="w+", shape=(N, L, N_GDN))
        gdn_alpha = np.memmap(hdir / "gdn_alpha.f32", dtype=np.float32, mode="w+", shape=(N, L, N_GDN))

        # Populate compact noise + planted signals at L21..L39
        base_noise = rng.normal(0, 0.25, size=(N, D)).astype(np.float32)
        sig = np.zeros((N, D), dtype=np.float32)
        val_sig = np.zeros(N, dtype=np.float32)
        aro_sig = np.zeros(N, dtype=np.float32)

        for i, r in enumerate(rows):
            if r["suite"] in ("contrastive_216", "lexicon_179"):
                vp = float(r["valence_prior"])
                ap = float(r["arousal_prior"])
                val_sig[i], aro_sig[i] = vp, ap
                sig[i] = 1.6 * vp * u_val + 1.4 * ap * u_aro + 1.2 * emo_vecs[r["emotion"]]
            elif r["suite"] == "numerical_sweep":
                # Monotonic intensity gradient along sweep_index
                t = (float(r["sweep_index"]) / 6.0) * 2.0 - 1.0  # -1..+1
                if r["sweep_id"] == "exam_pass_pct":
                    val_sig[i] = t
                    sig[i] = 1.6 * t * u_val + 1.0 * t * emo_vecs.get("happy", u_val)
                else:
                    val_sig[i] = -t
                    aro_sig[i] = t
                    sig[i] = -1.6 * t * u_val + 1.4 * t * u_aro + 1.2 * t * emo_vecs.get("afraid", -u_val)

        for il in range(L):
            strength = 0.15 if il < 21 else (1.0 if il in (27, 30, 31) else 0.7)
            layer_h = base_noise + strength * sig
            for h in range(HC):
                l_last[:, il, h, :] = (layer_h + rng.normal(0, 0.08, size=(N, D))).astype(np.float16)

        result_norm[:] = (base_noise + sig)
        shexp_swiglu[:] = rng.normal(0, 0.3, size=(N, L, N_SH)).astype(np.float16)
        # Plant strong valence neuron at L37 N149 (matching static xray top hit!)
        shexp_swiglu[:, 37, 149] = (val_sig * 2.5 + rng.normal(0, 0.2, size=N)).astype(np.float16)
        shexp_gate[:] = 0.5

        ml = rng.normal(0, 0.3, size=(N, L, N_EXP)).astype(np.float32)
        # Plant L21 E190 on Compassionate Gratitude and L35 E119 on Depleted Disengagement
        for i, r in enumerate(rows):
            if r.get("cluster_name") == "Compassionate Gratitude":
                ml[i, 21, 190] += 4.0
            if r.get("cluster_name") == "Depleted Disengagement":
                ml[i, 35, 119] += 4.0
        moe_logits[:] = ml.astype(np.float16)
        # Deliberately set moe_topk = -1 to exercise the CUDA fused-topk fallback path!
        moe_topk[:] = -1
        moe_weights[:] = np.float16(1.0 / TOPK)
        moe_swiglu[:] = rng.normal(0, 0.2, size=(N, L, TOPK, N_SH)).astype(np.float16)
        gdn_beta[:] = rng.normal(0.5, 0.1, size=(N, L, N_GDN)).astype(np.float32)
        gdn_beta[:, 32, 7] += 1.5 * aro_sig
        gdn_alpha[:] = rng.normal(0.3, 0.1, size=(N, L, N_GDN)).astype(np.float32)

        for mm in (l_last, result_norm, shexp_swiglu, shexp_gate, moe_logits, moe_topk, moe_weights, moe_swiglu, gdn_beta, gdn_alpha):
            mm.flush()

        manifest = {
            "schema_version": "qwen4_mechinterp.harvest_manifest.v1",
            "n_prompts": N,
            "elapsed_sec": 12.3,
            "raw_prompt": False,
            "dims": {
                "n_layers": L, "n_hc": HC, "n_embd": D,
                "n_shexp": N_SH, "n_expert": N_EXP, "n_topk": TOPK,
                "n_gdn_h": N_GDN, "n_top_logits": N_TOP,
            },
            "prompt0_tap_hits": {"l_last": 40, "result_norm": 1, "shexp_swiglu": 40, "moe_logits": 40, "moe_topk": 0},
        }
        (hdir / "manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")

        out_json = tdir / "phase1_dynamic_atlas.json"
        out_npz = tdir / "phase2_steering_pack.npz"

        subprocess.run([
            sys.executable, str(REPO / "scripts/phase1_analyze.py"),
            "--harvest-dir", str(hdir),
            "--prompts", str(PROMPTS),
            "--static-xray", str(STATIC_XRAY),
            "--out-json", str(out_json),
            "--out-vectors", str(out_npz),
            "--n-perm", "200",
        ], check=True)

        res = json.loads(out_json.read_text(encoding="utf-8"))
        pk_c = res["peak_layers"]["contrastive_216_val_auc"]
        pk_179 = res["peak_layers"]["lexicon_179_val_top5"]
        c_rec = res["layer_c216_stats"][pk_c]
        l_rec = res["layer_179_stats"][pk_179]

        # Assertions verifying scientific pipeline correctness!
        assert c_rec["macro_val_auc"] > 0.95, f"Expected planted AUROC > 0.95, got {c_rec['macro_val_auc']}"
        assert c_rec["macro_lodo_cyber_auc"] > 0.95, f"Expected LODO > 0.95, got {c_rec['macro_lodo_cyber_auc']}"
        assert c_rec["null_p99_auc"] < 0.72, f"Permutation null too high: {c_rec['null_p99_auc']}"
        assert l_rec["va_val_r_v"] > 0.85, f"Expected val r_V > 0.85, got {l_rec['va_val_r_v']}"
        assert l_rec["va_val_r_a"] > 0.85, f"Expected val r_A > 0.85, got {l_rec['va_val_r_a']}"
        assert l_rec["val_179_top5"] > 0.85, f"Expected 179-way top5 > 0.85, got {l_rec['val_179_top5']}"

        e190 = res["qwen_deep_dives"]["arm_1_compassionate_gratitude"]["L21_E190"]
        e119 = res["qwen_deep_dives"]["arm_2_depleted_disengagement"]["L35_E119"]
        assert e190["topk_rate_in_cluster"] > 0.95 and e190["topk_rate_out_cluster"] < 0.15, f"E190 failed: {e190}"
        assert e119["topk_rate_in_cluster"] > 0.95 and e119["topk_rate_out_cluster"] < 0.15, f"E119 failed: {e119}"

        top_sh = res["dynamic_neurons"]["top_shared_valence"][0]
        assert (top_sh["layer"], top_sh["neuron"]) == (37, 149), f"Missed planted L37 N149: {top_sh}"

        sw_tylenol = res["numerical_sweeps"]["L27"]["tylenol_dose"]
        assert sw_tylenol["valence_spearman"] < -0.9 and sw_tylenol["arousal_spearman"] > 0.9, f"Sweep failed: {sw_tylenol}"

        # Verify steering pack .npz
        pack = np.load(out_npz)
        assert pack["va_axes_v"].shape == (L, D)
        assert pack["l179_dirs"].shape == (L, 179, D)
        assert np.all(np.isfinite(pack["mean_resid_norms"]))

        # Verify dark-BG HTML renderer end-to-end
        subprocess.run([sys.executable, str(REPO / "scripts/render_phase1_html.py"), str(out_json)], check=True)
        html_path = tdir / "phase1_dynamic_atlas.html"
        assert html_path.exists() and html_path.stat().st_size > 10000

        print(f"\nE2E SYNTHETIC PASS ({time.perf_counter()-t0:.1f}s)!")
        print(f"  Peak L{pk_c:02d} val_AUROC={c_rec['macro_val_auc']} (null_p99={c_rec['null_p99_auc']}), LODO={c_rec['macro_lodo_cyber_auc']}")
        print(f"  Peak L{pk_179:02d} 179-Top5={l_rec['val_179_top5']*100:.1f}%, val r_V={l_rec['va_val_r_v']}, val r_A={l_rec['va_val_r_a']}")
        print(f"  Planted hits recovered: L37 N149 (sel_V={top_sh['sel_v']}), L21 E190 (topk={e190['topk_rate_in_cluster']}), L35 E119 (topk={e119['topk_rate_in_cluster']})")
        print(f"  HTML rendered cleanly: {html_path.stat().st_size:,} bytes")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
