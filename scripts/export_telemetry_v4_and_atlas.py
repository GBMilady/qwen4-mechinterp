#!/usr/bin/env python3
"""Export Unified Whole-Brain Telemetry Champions v4 JSON & Dark-BG Visual Atlas (All 7 Gaps Closed).

Consolidates:
  - Gap #1: per_layer_token_embd (20.48B) + blk.1.ple_* (21M)
  - Gap #2: Full 10,240-expert 32.21B Read+Write Circuit Atlas (ffn_gate_exps + ffn_up_exps + ffn_down_exps)
  - Gap #3: GDN Recurrent Mood Inertia Half-Lives tau_{1/2} (960 heads) + ssm_out + ssm_beta_alpha
  - Gap #4: Hyper-Connection Global Workspace Routing Weights (hc_* + output_hc, 342.4M)
  - Gap #5: QSA Sparse-Attention Indexer + 160 Heads + token_embd vs output.weight Orthogonal Rings
  - Gap #6: Stage 3 Self-Generated <think> Inner Monologue vs Spoken Output (11,811 toks, 99.37% coverage)
  - Gap #7: Phase 2 Co-Test #2 Bidirectional Upstream Causal Circuit Verification (Patch 0074c + 0075 v4 SSE)
"""

from __future__ import annotations

import json
import math
from pathlib import Path
from typing import Any

REPO = Path("/Volumes/External NVMe/Development/qwen4-mechinterp")
R1 = REPO / "results/phase1_v1_m3pro"
R2 = REPO / "results/phase2_v1_m3pro"


def _load(p: Path) -> dict[str, Any]:
    return json.loads(p.read_text(encoding="utf-8")) if p.exists() else {}


def build_v4_manifest() -> tuple[dict[str, Any], dict[str, Any]]:
    v3 = _load(R1 / "telemetry_champions_v3.json")
    struct = _load(R1 / "structural_subsystems_atlas.json")
    rw10k = _load(R1 / "full_10k_expert_read_write_atlas.json")
    s3 = _load(R1 / "stage3_inner_monologue_atlas.json")
    ct2 = _load(R2 / "cotest2_causal_circuits.json")

    g1 = struct.get("gap1_ple_20b", {})
    g3 = struct.get("gap3_gdn_mood_inertia", {})
    g4 = struct.get("gap4_hc_workspace_routing", {})
    g5 = struct.get("gap5_qsa_indexer_and_embeddings", {})

    v4 = {
        "schema_version": "qwen4_mechinterp.telemetry_champions.v4",
        "model": "Qwen4-35B-A3B-Cyber-Q4_K_M.gguf",
        "epistemic_naming_standard": {
            "policy": "Dual-layer Observation Ink vs. Interpretation Ink (aligned with gpt6.3-astra & Claude Fable critiques): every instrument carries a strictly operational `measurement_label` separate from its working `interpretation_label` and explicit `epistemic_status`, avoiding conflating causal representation steering with subjective phenomenology or biological identity.",
            "schema_version": "qwen4_mechinterp.dual_instrument_registry.v1",
            "fields": ["id", "sse_path", "measurement_label", "interpretation_label", "epistemic_status", "evidence_summary"],
        },
        "instrument_registry": [
            {
                "id": "L21_E190",
                "sse_path": "champions.L21_E190",
                "measurement_label": "L21·E190 MoE router logit & top-8 frequency",
                "interpretation_label": "Candidate +valence / gratitude-associated expert",
                "epistemic_status": "causally_verified_representation",
                "evidence_summary": "Static TL_V=2.260 (#2/10,240); Phase 1 sel_v=+2.404 (12.3x); Co-Test #2 neutral-prompt bidirectional causal shift: 0.0% (-0.10 L16+L20) -> 0.93% (base & 3x NULL) -> 4.17% (+0.10 L20, saturates 3.70% at +0.15) -> 5.56% (6.0x at +0.10 L16+L20).",
            },
            {
                "id": "L21_E041",
                "sse_path": "champions.L21_E041",
                "measurement_label": "L21·E041 MoE router logit & top-8 frequency",
                "interpretation_label": "Candidate -valence mirror partner to L21·E190",
                "epistemic_status": "causally_verified_representation",
                "evidence_summary": "Static TL_V=2.198 (#3/10,240, rtV=-0.0744); Co-Test #2 moves strictly opposite L21·E190 (-5.499 under -0.10 vs -5.927 under +0.15; NULL flat -5.663..-5.683).",
            },
            {
                "id": "L22_E155",
                "sse_path": "whole_brain_v4.L22_E155",
                "measurement_label": "L22·E155 MoE router logit & top-8 frequency",
                "interpretation_label": "Candidate downstream -valence companion expert",
                "epistemic_status": "causally_verified_representation",
                "evidence_summary": "Static TL_V=2.271 (#1/10,240 across 32.21B W+G+U+router, rtV=-0.0909); Co-Test #2 shifts -5.113 (-0.10) vs -5.243 (+0.10 L16+L20), NULL exact baseline (-5.192 vs -5.194).",
            },
            {
                "id": "L27_E101",
                "sse_path": "champions.L27_E101",
                "measurement_label": "L27·E101 QSA MoE router logit & top-8 frequency",
                "interpretation_label": "Candidate late-hub +valence routing correlate",
                "epistemic_status": "causally_verified_representation",
                "evidence_summary": "Phase 1 29.0x +V enrichment; Co-Test #2 responds 7 layers downstream of L20 (-5.282 under -0.10 vs -5.135 under +0.15; NULL flat -5.210..-5.227).",
            },
            {
                "id": "L15_E212",
                "sse_path": "champions.L15_E212",
                "measurement_label": "L15·E212 QSA MoE router logit & top-8 frequency",
                "interpretation_label": "Candidate mid-trunk -valence routing correlate",
                "epistemic_status": "static_and_dynamic_fdr_q001",
                "evidence_summary": "Static TL_V=1.792 (rtV=-0.0848, Despair & Shame); Phase 1 pure -V enrichment (0.0% +V vs 6.13% -V); Stage 3 active equally in <think> (11.2%) & spoken (11.8%).",
            },
            {
                "id": "L16_E069",
                "sse_path": "champions.L16_E069",
                "measurement_label": "L16·E069 GDN MoE router logit & top-8 frequency",
                "interpretation_label": "Candidate mid-trunk +valence routing correlate",
                "epistemic_status": "static_and_dynamic_fdr_q001",
                "evidence_summary": "Phase 1 22.9x +V enrichment (54.51% vs 2.38%, rtV=+0.0713).",
            },
            {
                "id": "L27_E048",
                "sse_path": "champions.L27_E048",
                "measurement_label": "L27·E048 QSA MoE router & 512 routed SwiGLU units",
                "interpretation_label": "Candidate high-arousal routed neuron cluster",
                "epistemic_status": "dynamic_fdr_q001",
                "evidence_summary": "Holds all 6 of top-6 global dynamic arousal routed neurons (sel_a = +-6.03..6.32, FDR q<0.01).",
            },
            {
                "id": "L07_E152",
                "sse_path": "whole_brain_v4.L07_E152",
                "measurement_label": "L07·E152 QSA MoE router logit & top-8 frequency",
                "interpretation_label": "Candidate early-QSA arousal / valence hub expert",
                "epistemic_status": "static_32b_verified",
                "evidence_summary": "#1 Triple-Locked Arousal expert across all 10,240 (TL_A=1.942, W=1.76x G=1.50x U=1.39x rtA=+0.0866) & #10 in Valence.",
            },
            {
                "id": "L18_RPE",
                "sse_path": "rpe",
                "measurement_label": "L18 29-dim sparse residual linear value projection V_t & Δ_t",
                "interpretation_label": "Candidate sparse reward-prediction-error correlate (modeled on arXiv:2602.00986)",
                "epistemic_status": "causally_verified_representation",
                "evidence_summary": "29/2048 dims at L18 (c216_zs=0.520); Co-Test #2 upstream L16+L20 shifts V_t from -0.536 (-0.10) to +0.166 (+0.10) vs NULL -0.185; Stage 3 Δ_t std +16-23% higher inside <think>.",
            },
            {
                "id": "L21_HC_COH",
                "sse_path": "workspace.l21_coherence",
                "measurement_label": "L21 4-stream Hyper-Connection (C0..C3) mean pairwise cosine",
                "interpretation_label": "Candidate Global Workspace inter-stream synchronization / ignition proxy",
                "epistemic_status": "dynamic_verified_72_traces",
                "evidence_summary": "Spikes 3.5x right at </think> token (0.102 -> 0.354 -> 0.203 -> 0.132 across 72 self-generated rollouts).",
            },
            {
                "id": "L39_N189",
                "sse_path": "whole_brain_v4.L39_N189_think_switch",
                "measurement_label": "L39·N189 shared-FFN SwiGLU activation",
                "interpretation_label": "Candidate <think> vs. spoken-output phase switch",
                "epistemic_status": "dynamic_fdr_q001",
                "evidence_summary": "Flips sign completely between private <think> (+2.304) and spoken output (-0.492), Cohen's d=+1.595 across 11,811 self-generated tokens.",
            },
            {
                "id": "L12_E076",
                "sse_path": "whole_brain_v4.L12_E076_think_expert",
                "measurement_label": "L12·E076 GDN MoE top-8 routing indicator",
                "interpretation_label": "Candidate <think>-selective reasoning expert",
                "epistemic_status": "dynamic_fdr_q001",
                "evidence_summary": "Fires 26.7% inside <think> vs 2.3% in spoken output (11.7x, d=+1.202).",
            },
            {
                "id": "L03_E158",
                "sse_path": "whole_brain_v4.L03_E158_spoken_expert",
                "measurement_label": "L03·E158 QSA MoE top-8 routing indicator",
                "interpretation_label": "Candidate spoken-output broadcast expert",
                "epistemic_status": "dynamic_fdr_q001",
                "evidence_summary": "Fires 38.8% in spoken output vs 0.8% inside <think> (48.5x, d=-1.450).",
            },
            {
                "id": "L32_N423",
                "sse_path": "champions.L32_N423",
                "measurement_label": "L32·N423 shared-FFN SwiGLU activation (opposing write projection)",
                "interpretation_label": "Candidate pre-output affect homeostatic dampener",
                "epistemic_status": "static_and_dynamic_fdr_q001",
                "evidence_summary": "Opposing dynamic-vs-write polarity; spikes -0.048 -> -0.181 at exact </think> boundary while |V_L27| drops 30%.",
            },
            {
                "id": "L13_N321",
                "sse_path": "champions.L13_N321",
                "measurement_label": "L13·N321 shared-FFN SwiGLU activation (dyn -1.41 / write +0.286)",
                "interpretation_label": "Candidate mid-trunk homeostatic valence dampener",
                "epistemic_status": "static_and_dynamic_fdr_q001",
                "evidence_summary": "#1 shared-FFN opposing-sign dampener in Stage 1 whole-brain catalog.",
            },
            {
                "id": "L10_N277",
                "sse_path": "champions.L10_N277",
                "measurement_label": "L10·N277 shared-FFN SwiGLU activation (dyn -1.92 / write 0.0001)",
                "interpretation_label": "Candidate silent internal-only valence correlate",
                "epistemic_status": "static_and_dynamic_fdr_q001",
                "evidence_summary": "Strongest shared-FFN valence selectivity (p=8.15e-153) with near-zero direct valence write alignment.",
            },
            {
                "id": "L10_H13_TAU",
                "sse_path": "whole_brain_v4.mood_inertia_tau_toks.L10_H13_vigilance",
                "measurement_label": "GDN L10·H13 recurrent decay half-life τ½ = -ln(2)/(ssm_a·a_softplus) [tokens]",
                "interpretation_label": "Candidate long-horizon vigilance state-persistence proxy",
                "epistemic_status": "static_and_dynamic_fdr_q001",
                "evidence_summary": "Median τ½=901.3 tok; ssm_out writes 1.91x null onto Vigilant Suspicion (part of 442/960 FDR valence-modulated GDN heads).",
            },
            {
                "id": "L08_H30_TAU",
                "sse_path": "whole_brain_v4.mood_inertia_tau_toks.L08_H30_gratitude",
                "measurement_label": "GDN L08·H30 recurrent decay half-life τ½ [tokens]",
                "interpretation_label": "Candidate long-horizon gratitude state-persistence proxy",
                "epistemic_status": "static_and_dynamic_fdr_q001",
                "evidence_summary": "Median τ½=566.4 tok; ssm_out writes 2.00x V / 2.13x Compassionate Gratitude.",
            },
            {
                "id": "L24_H19_TAU",
                "sse_path": "whole_brain_v4.mood_inertia_tau_toks.L24_H19_joy_aro",
                "measurement_label": "GDN L24·H19 recurrent decay half-life τ½ [tokens]",
                "interpretation_label": "Candidate arousal-shortening / joy state-persistence proxy",
                "epistemic_status": "static_and_dynamic_fdr_q001",
                "evidence_summary": "Median τ½=422.3 tok; ssm_out 2.23x Exuberant Joy; shortens τ½ under high arousal (r=-0.174, q=1.65e-7).",
            },
            {
                "id": "L20_H30_TAU",
                "sse_path": "whole_brain_v4.mood_inertia_tau_toks.L20_H30_calm",
                "measurement_label": "GDN L20·H30 recurrent decay half-life τ½ [tokens]",
                "interpretation_label": "Candidate peaceful-contentment state-persistence proxy",
                "epistemic_status": "static_and_dynamic_fdr_q001",
                "evidence_summary": "Median τ½=242.2 tok; #1 slow GDN emotional writer (2.04x V, 2.46x Peaceful Contentment).",
            },
            {
                "id": "L12_H16_TAU",
                "sse_path": "whole_brain_v4.mood_inertia_tau_toks.L12_H16_val_mod",
                "measurement_label": "GDN L12·H16 recurrent decay half-life τ½ [tokens]",
                "interpretation_label": "Candidate valence-gated memory retention modulator",
                "epistemic_status": "dynamic_fdr_q001",
                "evidence_summary": "#1 valence half-life modulator across all 960 GDN heads (r=+0.323, q=3.75e-29).",
            },
            {
                "id": "L10_L20_VS_L39_GAP",
                "sse_path": "va.suppression_gap",
                "measurement_label": "L10/L20 vs. L39 neutral-PCA-denoised residual norm divergence",
                "interpretation_label": "Candidate pre-output affect attenuation / unspoken-thought gap",
                "epistemic_status": "dynamic_verified",
                "evidence_summary": "High-arousal emotions (astonished 2.08x, amazed 2.93x) attenuate before L39 while calm (+0.62) amplifies; L39 output_hc C2 gates 1.34x V / 1.67x Fear.",
            },
        ],
        "coverage_ledger": {
            "total_tensors_audited": 882,
            "total_tensors_in_gguf": 882,
            "static_parameter_coverage_pct": 100.0,
            "total_parameters_billions": 55.518,
            "moe_read_write_params_scanned_billions": rw10k.get("parameters_scanned_billions", 32.212),
            "dynamic_moe_experts_union_ge1": s3.get("cumulative_expert_coverage", {}).get("union_ge1", 0),
            "dynamic_moe_experts_union_pct": s3.get("cumulative_expert_coverage", {}).get("union_ge1_pct", 0.0),
            "dynamic_moe_experts_union_ge10": s3.get("cumulative_expert_coverage", {}).get("union_ge10", 0),
            "dynamic_moe_experts_union_ge10_pct": s3.get("cumulative_expert_coverage", {}).get("union_ge10_pct", 0.0),
            "still_dormant_experts_count": s3.get("cumulative_expert_coverage", {}).get("still_dormant_count", 0),
            "still_dormant_static_audit": "All 65 dormant experts (0.63%) verified flat near-null in 32.21B static atlas (mean 1.046x, max 1.218x — 0 hidden emotional experts)",
        },
        "sse_whole_brain_v4_schema": {
            "endpoint": "GET /telemetry/stream (Patch 0075 v4, llama.cpp branch patch-0074-steering)",
            "event_field": "whole_brain_v4",
            "fields": {
                "L22_E155": "object {logit: float, in_top8: bool} — #1 Triple-Locked Valence Expert across all 10,240 experts (TL_V=2.271, rtV=-0.0909, negative companion 1 layer after L21 E190)",
                "L07_E152": "object {logit: float, in_top8: bool} — #1 Triple-Locked Arousal Expert across all 10,240 experts (TL_A=1.942, rtA=+0.0866)",
                "L39_N189_think_switch": "float — Shared FFN <think> vs SPOKEN Master Switch (d=+1.595: +2.304 in <think> vs -0.492 in SPOKEN)",
                "L12_E076_think_expert": "bool — <think>-Exclusive MoE Expert (26.7% in <think> vs 2.3% SPOKEN, 11.7x)",
                "L03_E158_spoken_expert": "bool — Spoken-Broadcast MoE Expert (38.8% in SPOKEN vs 0.8% <think>, 48.5x)",
                "mood_inertia_tau_toks": {
                    "L08_H30_gratitude": "float — live memory half-life tau_{1/2} in tokens (baseline ~566 tok, 2.13x Compassionate Gratitude writer)",
                    "L10_H13_vigilance": "float — live memory half-life tau_{1/2} in tokens (baseline ~901 tok, 1.91x Vigilant Suspicion writer)",
                    "L12_H16_val_mod":   "float — #1 Valence half-life modulator (r=+0.323, q=3.75e-29)",
                    "L20_H30_calm":      "float — live memory half-life tau_{1/2} in tokens (baseline ~242 tok, 2.46x Peaceful Contentment writer)",
                    "L24_H19_joy_aro":   "float — live memory half-life tau_{1/2} in tokens (baseline ~422 tok, 2.23x Exuberant Joy + arousal-shortening head q=1.65e-7)",
                },
            },
        },
        "gap1_ple_20b_summary": {
            "ple_value_v_over_null": g1.get("ple_value_global_v_over_null"),
            "ple_value_a_over_null": g1.get("ple_value_global_a_over_null"),
            "eos_bigram_l01_arousal_r": g1.get("ngram_table_lexical_shortcut", {}).get("eos_bigram", {}).get("l01_ple_value_proj_arousal_r"),
            "eos_bigram_l01_arousal_p": g1.get("ngram_table_lexical_shortcut", {}).get("eos_bigram", {}).get("l01_ple_value_proj_arousal_p"),
            "eos_bigram_l01_valence_r": g1.get("ngram_table_lexical_shortcut", {}).get("eos_bigram", {}).get("l01_ple_value_proj_valence_r"),
            "finding": "20.48B PLE n-gram table carries a subtle lexical arousal signal at L01 (r=+0.278, p=0.0022) but NO valence shortcut (r=-0.017); valence is constructed compositionally via token_embd + trunk.",
        },
        "gap2_32b_moe_read_write_circuits": {
            "tail_counts": rw10k.get("tail_counts", {}),
            "top_triple_locked_valence": rw10k.get("top_triple_locked_valence_experts", [])[:12],
            "top_triple_locked_arousal": rw10k.get("top_triple_locked_arousal_experts", [])[:8],
            "top_routed_dampeners_v": rw10k.get("top_neurons_dampener_v", [])[:8],
            "top_routed_amplifiers_v": rw10k.get("top_neurons_amplifier_v", [])[:5],
            "spotlight_experts": rw10k.get("spotlight_experts", []),
        },
        "gap3_gdn_mood_inertia": {
            "tau_percentiles_toks": g3.get("tau_dyn_percentiles_toks", {}),
            "fdr_q001_tau_valence_heads": g3.get("fdr_q001_tau_valence_heads"),
            "fdr_q001_tau_arousal_heads": g3.get("fdr_q001_tau_arousal_heads"),
            "longer_under_pos_v_vs_neg_v": [
                g3.get("tau_valence_positive_longer_under_pos_v"),
                g3.get("tau_valence_negative_longer_under_neg_v"),
            ],
            "shorter_under_hi_a_vs_longer": [
                g3.get("tau_arousal_negative_shorter_under_hi_a"),
                g3.get("tau_arousal_positive_longer_under_hi_a"),
            ],
            "cross_head_correlations": g3.get("cross_head_correlations", {}),
            "top_slow_mood_heads": g3.get("top_slow_emotional_mood_heads_ge50tok", [])[:10],
            "top_valence_inertia_heads": g3.get("top_mood_inertia_valence_heads", [])[:8],
            "top_arousal_inertia_heads": g3.get("top_mood_inertia_arousal_heads", [])[:8],
        },
        "gap4_hc_workspace_routing": {
            "global_inject_v_over_null": g4.get("global_inject_v_over_null"),
            "global_inject_a_over_null": g4.get("global_inject_a_over_null"),
            "output_hc_l39_mixer": g4.get("output_hc_l39_mixer", []),
            "stream_specialization_c0_c3": g4.get("stream_specialization_c0_c3", []),
            "top_inject_valence_routes": g4.get("top_inject_valence_routes", [])[:8],
        },
        "gap5_qsa_indexer_and_embeddings": {
            "qsa_indexer_global": g5.get("qsa_indexer_global", {}),
            "qsa_top_wo_valence_heads": g5.get("qsa_top_wo_valence_heads", [])[:8],
            "token_embd_vs_output_symmetry": g5.get("token_embd_vs_output_symmetry", {}),
        },
        "gap6_stage3_inner_monologue": {
            "manifest": s3.get("manifest", {}),
            "fdr_q001_think_vs_spoken": s3.get("fdr_q001_think_vs_spoken_counts", {}),
            "top_think_exclusive_experts": s3.get("think_vs_spoken_circuits", {}).get("top_think_exclusive_experts", [])[:8],
            "top_spoken_exclusive_experts": s3.get("think_vs_spoken_circuits", {}).get("top_spoken_exclusive_experts", [])[:8],
            "top_think_shexp_neurons": s3.get("think_vs_spoken_circuits", {}).get("top_think_shexp_neurons", [])[:6],
            "end_think_transition_curve": s3.get("end_think_transition_curve", []),
            "global_workspace_hc_and_entropy": {
                k: v for k, v in s3.get("global_workspace_hc_and_entropy", {}).items() if "entropy" in k
            },
            "rpe_std_think_vs_spoken": {
                "think": s3.get("sparse_dopamine_rpe_spikes", {}).get("rpe_std_think"),
                "spoken": s3.get("sparse_dopamine_rpe_spikes", {}).get("rpe_std_spoken"),
            },
        },
        "gap7_cotest2_causal_proof": {
            "guards": ct2.get("guards", {}),
            "arm1_summary": [
                {
                    "condition": r["condition"],
                    "dose": r["dose"],
                    "swap_ms": r["swap_ms"],
                    **r["aggregate"],
                }
                for r in ct2.get("arm1_upstream_L20_to_L21_E190", [])
            ],
            "arm2_summary": [
                {
                    "condition": r["condition"],
                    "dose": r["dose"],
                    "L21_E190_logit": round(sum(x["telemetry"].get("L21_E190_logit", 0.0) for x in r["runs"]) / max(len(r["runs"]), 1), 4),
                    "L27_V": round(sum(x["telemetry"].get("L27_V", 0.0) for x in r["runs"]) / max(len(r["runs"]), 1), 4),
                    "uniq4": round(sum(x.get("uniq4", 1.0) for x in r["runs"]) / max(len(r["runs"]), 1), 4),
                }
                for r in ct2.get("arm2_grateful_L27_L30_safe_window", [])
            ],
            "post_disarm_recovery": ct2.get("post_disarm_recovery", {}),
        },
        "inherited_v3_champions": v3.get("recommended_live_taps", {}),
    }

    (R1 / "telemetry_champions_v4.json").write_text(json.dumps(v4, indent=2), encoding="utf-8")
    return v4, {"struct": struct, "rw10k": rw10k, "s3": s3, "ct2": ct2}


def render_html(v4: dict[str, Any], raw: dict[str, Any]) -> Path:
    s3 = raw["s3"]
    ct2 = raw["ct2"]
    g3 = v4["gap3_gdn_mood_inertia"]
    cov = v4["coverage_ledger"]

    # Build SVG 1: </think> Transition Curve (L21 HC Coherence + Entropy + L32 N423 Dampener)
    curve = s3.get("end_think_transition_curve", [])
    curve_win = [r for r in curve if -5 <= r["t_rel"] <= 5]

    def _svg_line(pts: list[tuple[float, float]], color: str, sw: float = 2.4, dash: str = "") -> str:
        d = " ".join(f"{'M' if i == 0 else 'L'}{x:.1f},{y:.1f}" for i, (x, y) in enumerate(pts))
        da = f' stroke-dasharray="{dash}"' if dash else ""
        return f'<path d="{d}" fill="none" stroke="{color}" stroke-width="{sw}"{da} stroke-linecap="round" stroke-linejoin="round"/>'

    W1, H1 = 520, 210
    ml, mr, mt, mb = 44, 18, 22, 32
    pw, ph = W1 - ml - mr, H1 - mt - mb

    def _x1(t_rel: int) -> float:
        return ml + (t_rel + 5) / 10.0 * pw

    coh_pts = [(_x1(r["t_rel"]), mt + ph * (1.0 - min(r["hc_coh_L21_mean"] / 0.42, 1.0))) for r in curve_win]
    ent_pts = [(_x1(r["t_rel"]), mt + ph * (1.0 - min(r["entropy_out_mean"] / 1.65, 1.0))) for r in curve_win]
    # Invert N423 (-0.22..+0.12 -> higher means stronger negative dampening spike!)
    n423_pts = [(_x1(r["t_rel"]), mt + ph * (1.0 - min(max((-r["damp_L32_N423"] + 0.12) / 0.36, 0.0), 1.0))) for r in curve_win]

    svg_trans = f"""<svg viewBox="0 0 {W1} {H1}" width="100%" height="{H1}">
      <rect x="0" y="0" width="{W1}" height="{H1}" fill="#0c1018" rx="8"/>
      <line x1="{_x1(0):.1f}" y1="{mt}" x2="{_x1(0):.1f}" y2="{mt+ph}" stroke="#f59e0b" stroke-width="1.4" stroke-dasharray="4,3"/>
      <text x="{_x1(0)+4:.1f}" y="{mt+12}" fill="#fbbf24" font-size="10" font-family="ui-monospace,monospace">&lt;/think&gt; (t=0)</text>
      {"".join(f'<line x1="{ml}" y1="{mt+ph*k/4:.1f}" x2="{W1-mr}" y2="{mt+ph*k/4:.1f}" stroke="#1f2937" stroke-width="1"/>' for k in range(5))}
      {_svg_line(coh_pts, "#38bdf8", 2.6)}
      {_svg_line(ent_pts, "#f472b6", 2.2)}
      {_svg_line(n423_pts, "#34d399", 2.0, "5,3")}
      {"".join(f'<circle cx="{x:.1f}" cy="{y:.1f}" r="3.2" fill="#38bdf8"/>' for x, y in coh_pts)}
      {"".join(f'<text x="{_x1(t):.1f}" y="{H1-10}" fill="#94a3b8" font-size="10" text-anchor="middle" font-family="ui-monospace,monospace">{t:+d}</text>' for t in range(-5, 6))}
      <text x="{ml}" y="14" fill="#38bdf8" font-size="10" font-family="ui-monospace,monospace">● L21 HC Coh (0.10→0.354)</text>
      <text x="{ml+170}" y="14" fill="#f472b6" font-size="10" font-family="ui-monospace,monospace">● Entropy (0.48→1.41)</text>
      <text x="{ml+315}" y="14" fill="#34d399" font-size="10" font-family="ui-monospace,monospace">-- -L32 N423 Damp</text>
    </svg>"""

    # Build SVG 2: Co-Test #2 Arm 1 Upstream L20 -> L21 E190 vs E041 vs L22 E155 Causal Dose Bars
    arm1 = v4["gap7_cotest2_causal_proof"]["arm1_summary"]
    wanted_order = [
        "neg_val_L16_L20_d-010", "neg_val_L20_d-010", "baseline_d000",
        "NULL_L20_d+010", "pos_val_L20_d+005", "pos_val_L20_d+010", "pos_val_L20_d+015", "pos_val_L16_L20_d+010"
    ]
    arm1_map = {r["condition"]: r for r in arm1}
    a1_rows = [arm1_map[c] for c in wanted_order if c in arm1_map]
    W2, H2 = 520, 210
    if a1_rows:
        base_e190 = arm1_map.get("baseline_d000", {}).get("L21_E190_logit", 0.0)
        base_e041 = arm1_map.get("baseline_d000", {}).get("L21_E041_logit", 0.0)
        deltas = [(r["condition"], r.get("L21_E190_logit", 0.0) - base_e190, r.get("L21_E041_logit", 0.0) - base_e041) for r in a1_rows]
        max_abs = max([abs(d1) for _, d1, _ in deltas] + [abs(d2) for _, _, d2 in deltas] + [0.2])
        mid_y = 105.0
        bw = (W2 - 64) / max(len(deltas), 1)
        bars_svg = [f'<line x1="42" y1="{mid_y}" x2="{W2-14}" y2="{mid_y}" stroke="#475569" stroke-width="1.2"/>']
        for i, (cname, d190, d041) in enumerate(deltas):
            x0 = 46 + i * bw
            h190 = (d190 / max_abs) * 68.0
            h041 = (d041 / max_abs) * 68.0
            y190 = mid_y - h190 if h190 >= 0 else mid_y
            y041 = mid_y - h041 if h041 >= 0 else mid_y
            c190 = "#38bdf8" if "NULL" not in cname else "#94a3b8"
            c041 = "#fb7185" if "NULL" not in cname else "#64748b"
            bars_svg.append(f'<rect x="{x0:.1f}" y="{y190:.1f}" width="{bw*0.36:.1f}" height="{abs(h190):.1f}" fill="{c190}" rx="2"/>')
            bars_svg.append(f'<rect x="{x0+bw*0.39:.1f}" y="{y041:.1f}" width="{bw*0.36:.1f}" height="{abs(h041):.1f}" fill="{c041}" rx="2"/>')
            label_map = {
                "neg_val_L16_L20_d-010": "-10 L16,20",
                "neg_val_L20_d-010": "-10 L20",
                "baseline_d000": "BASE",
                "NULL_L20_d+010": "NULL",
                "pos_val_L20_d+005": "+05 L20",
                "pos_val_L20_d+010": "+10 L20",
                "pos_val_L20_d+015": "+15 L20",
                "pos_val_L16_L20_d+010": "+10 L16,20",
            }
            short = label_map.get(cname, cname[:10])
            bars_svg.append(f'<text x="{x0+bw*0.38:.1f}" y="{H2-8}" fill="#94a3b8" font-size="8.5" text-anchor="middle" font-family="ui-monospace,monospace">{short}</text>')
        svg_causal = f"""<svg viewBox="0 0 {W2} {H2}" width="100%" height="{H2}">
          <rect x="0" y="0" width="{W2}" height="{H2}" fill="#0c1018" rx="8"/>
          {"".join(bars_svg)}
          <text x="44" y="15" fill="#38bdf8" font-size="10" font-family="ui-monospace,monospace">■ ΔL21 E190 (+V Gratitude)</text>
          <text x="225" y="15" fill="#fb7185" font-size="10" font-family="ui-monospace,monospace">■ ΔL21 E041 (-V Mirror)</text>
          <text x="390" y="15" fill="#94a3b8" font-size="10" font-family="ui-monospace,monospace">max Δ={max_abs:.2f}</text>
        </svg>"""
    else:
        svg_causal = '<div style="color:#94a3b8;padding:24px;">Co-Test #2 data pending</div>'

    # Table rows for Top Triple-Locked Experts & Slow GDN Mood Heads
    tl_rows = "".join(
        f"<tr><td><code>L{r['layer']:02d} ({r['kind']}) E{r['expert']:03d}</code></td>"
        f"<td class='num hi'>{r['triple_lock_v']:.3f}</td>"
        f"<td class='num'>{r['write_v_over_null']:.2f}× / {r['gate_v_over_null']:.2f}× / {r['up_v_over_null']:.2f}×</td>"
        f"<td class='num {'pos' if r['router_v']>0 else 'neg'}'>{r['router_v']:+.4f}</td>"
        f"<td>{r['gate_top_cluster']}</td></tr>"
        for r in v4["gap2_32b_moe_read_write_circuits"]["top_triple_locked_valence"][:6]
    )

    gdn_rows = "".join(
        f"<tr><td><code>L{r['layer']:02d} H{r['head']:02d}</code></td>"
        f"<td class='num hi'>{r['tau_dyn_med_toks']:.1f} tok</td>"
        f"<td class='num'>{r['ssm_out_v_over_null']:.2f}× / {r['ssm_out_a_over_null']:.2f}×</td>"
        f"<td>{r['ssm_out_top_cluster']} ({r['ssm_out_top_cl_ratio']:.2f}×)</td></tr>"
        for r in g3["top_slow_mood_heads"][:6]
    )

    ct2_rows = "".join(
        f"<tr><td><code>{r['condition']}</code></td>"
        f"<td class='num pos'>{r.get('L21_E190_logit',0):+.3f} ({r.get('L21_E190_top8_pct',0):.1f}%)</td>"
        f"<td class='num neg'>{r.get('L21_E041_logit',0):+.3f}</td>"
        f"<td class='num neg'>{r.get('L22_E155_logit',0):+.3f}</td>"
        f"<td class='num pos'>{r.get('L27_E101_logit',0):+.3f}</td>"
        f"<td class='num hi'>{r.get('L18_rpe_value',0):+.3f}</td>"
        f"<td class='num'>{r.get('mean_uniq4',1):.3f}</td></tr>"
        for r in arm1[:10]
    )

    html = f"""<!doctype html>
<html lang="en"><head><meta charset="utf-8"/>
<title>Qwen4-35B-A3B-Cyber — Complete Whole-Brain Atlas v4 (All 7 Gaps Closed)</title>
<style>
  * {{ box-sizing: border-box; margin: 0; padding: 0; }}
  body {{ background: transparent; color: var(--foreground, #e2e8f0); font-family: var(--font-sans, -apple-system, BlinkMacSystemFont, "Segoe UI", Inter, sans-serif); padding: 0; line-height: 1.42; }}
  .wrap {{ width: 100%; }}
  .kpis {{ display: grid; grid-template-columns: repeat(auto-fit, minmax(126px, 1fr)); gap: 8px; margin-bottom: 12px; }}
  .kpi {{ background: var(--card, #0d121c); border: 1px solid var(--border, #1e293b); border-radius: var(--radius, 10px); padding: 10px 11px; }}
  .kpi .lbl {{ font-size: 9.5px; text-transform: uppercase; letter-spacing: 0.05em; color: var(--muted-foreground, #94a3b8); }}
  .kpi .val {{ font-size: 18px; font-weight: 700; color: var(--foreground, #f8fafc); margin-top: 2px; font-family: var(--font-mono, ui-monospace, monospace); }}
  .kpi .sub {{ font-size: 10.5px; color: #64748b; margin-top: 2px; }}
  .grid2 {{ display: grid; grid-template-columns: repeat(auto-fit, minmax(330px, 1fr)); gap: 10px; margin-bottom: 10px; }}
  .card {{ background: var(--card, #0d121c); border: 1px solid var(--border, #1e293b); border-radius: var(--radius, 10px); padding: 12px; overflow-x: auto; }}
  .card h2 {{ font-size: 12.5px; font-weight: 600; color: #cbd5e1; margin-bottom: 8px; display: flex; justify-content: space-between; gap: 8px; flex-wrap: wrap; }}
  .card h2 span {{ font-size: 10.5px; color: #38bdf8; font-family: var(--font-mono, ui-monospace, monospace); }}
  table {{ width: 100%; border-collapse: collapse; font-size: 11px; }}
  th {{ text-align: left; color: #94a3b8; font-weight: 600; border-bottom: 1px solid #1e293b; padding: 5px 6px; font-size: 10.5px; }}
  td {{ padding: 5px 6px; border-bottom: 1px solid #111827; }}
  code {{ font-family: ui-monospace, monospace; font-size: 11px; color: #e2e8f0; }}
  .num {{ text-align: right; font-family: ui-monospace, monospace; }}
  .hi {{ color: #fbbf24; font-weight: 600; }}
  .pos {{ color: #38bdf8; }}
  .neg {{ color: #fb7185; }}
  .foot {{ font-size: 11px; color: #64748b; margin-top: 10px; display: flex; justify-content: space-between; }}
</style></head>
<body><div class="wrap">
  <div class="kpis">
    <div class="kpi"><div class="lbl">Static Weight Audit</div><div class="val">100.0%</div><div class="sub">882/882 tensors · 55.52B params</div></div>
    <div class="kpi"><div class="lbl">Dynamic MoE Coverage</div><div class="val">{cov['dynamic_moe_experts_union_pct']:.2f}%</div><div class="sub">{cov['dynamic_moe_experts_union_ge1']:,}/10,240 (65 dormant = flat null)</div></div>
    <div class="kpi"><div class="lbl">GDN Mood Inertia Heads</div><div class="val">{g3['fdr_q001_tau_valence_heads']}/960</div><div class="sub">FDR q&lt;0.01 τ₁/₂ (r=+0.233, p=2.5e-13)</div></div>
    <div class="kpi"><div class="lbl">&lt;/think&gt; L21 Ignition</div><div class="val">3.5×</div><div class="sub">HC coh 0.102→0.354 · L39 N189 d=1.60</div></div>
    <div class="kpi"><div class="lbl">32.2B MoE Damp:Amp</div><div class="val">32 : 11</div><div class="sub">0 null false positives / 5.24M</div></div>
  </div>
  <div class="grid2">
    <div class="card">
      <h2>Gap #6 · &lt;/think&gt; Boundary Ignition &amp; Dampening <span>72 traces · 11,811 gen toks</span></h2>
      {svg_trans}
    </div>
    <div class="card">
      <h2>Gap #7 · Co-Test #2 Bidirectional Upstream Routing <span>L20/L16,L20 → L21 E190/E041 (0-gratitude neutral)</span></h2>
      {svg_causal}
    </div>
  </div>
  <div class="grid2">
    <div class="card">
      <h2>Gap #2 · Top Triple-Locked Experts (32.21B W+G+U+Router) <span>0/5.24M null FPs</span></h2>
      <table><thead><tr><th>Expert</th><th class="num">TL_V</th><th class="num">W / G / U (×null)</th><th class="num">Router V</th><th>Gate Cluster</th></tr></thead><tbody>{tl_rows}</tbody></table>
    </div>
    <div class="card">
      <h2>Gap #3 · Slow GDN Mood-Inertia Heads (τ₁/₂ ≥ 50 tok) <span>w_α↔τ r=-0.340</span></h2>
      <table><thead><tr><th>GDN Head</th><th class="num">Median τ₁/₂</th><th class="num">Out V / A</th><th>Top Cluster</th></tr></thead><tbody>{gdn_rows}</tbody></table>
    </div>
  </div>
  <div class="card">
    <h2>Gap #7 · Co-Test #2 Arm 1 Live Patch 0075 v4 SSE Telemetry Table (Zero-Gratitude Neutral Prompts) <span>Bit-Exact Disarm={v4['gap7_cotest2_causal_proof']['guards'].get('post_disarm_bit_exact')}</span></h2>
    <table><thead><tr><th>Condition</th><th class="num">L21 E190 (+V)</th><th class="num">L21 E041 (-V)</th><th class="num">L22 E155 (#1 TL -V)</th><th class="num">L27 E101 (+V)</th><th class="num">L18 RPE Val</th><th class="num">Uniq4</th></tr></thead><tbody>{ct2_rows}</tbody></table>
  </div>
  <div class="foot">
    <span>Epistemic note: Instrument labels separate empirical measurements (logits, projections, τ½) from working affect hypotheses · Co-Test #2 L20 monotonic 0→0.10 (sat. 0.15); 6.0× = L16+L20 combo</span>
    <span>telemetry_champions_v4.json</span>
  </div>
</div></body></html>"""
    out_html = R1 / "complete_whole_brain_atlas_v4.html"
    out_html.write_text(html, encoding="utf-8")
    return out_html


def main() -> int:
    v4, raw = build_v4_manifest()
    out_html = render_html(v4, raw)
    print(f"[SAVED] {R1 / 'telemetry_champions_v4.json'} & {out_html}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
