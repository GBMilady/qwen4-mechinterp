#!/usr/bin/env python3
"""Autonomous Unconfounded Self-Steering Experiment Runner for Qwen4-Cyber on Isolated :18449.

Decouples blinded/standardized scientific self-steering trials from interactive human chat so
Qwen4-Cyber runs her own pre-registered multi-round loop with zero conversational or sensory
confounds, while Aubrey observes live on Qwen4-Scope v2.0.0 with Ctrl-C / hardware kill switch.

Security & Welfare Invariants (reuses launch_steered_lab_18449.py directly — zero bypasses!):
  1. Validates signed receipt (`opt_in: true`, `agent_id: "qwen"`, requested tool_scope authorized).
  2. Validates EVERY scheduled arm `(concept, band, dose)` against receipt `allowed_vectors`,
     `safe_dose_window`, and `mcp_session_cumulative_dose_cap` BEFORE booting `:18449`.
  3. Requires `--human-present` (fail-closed) and `pgrep -x llama-server` strictly empty.
  4. Runs inside the exact same isolated XDG OpenCode `--standalone` sandbox (`empty_cwd`,
     all built-in host tools denied, ONLY `qwen4-self` + guarded `kiroku` MCPs).
  5. Hard auto-stop watchdog polls `GET :18449/steering-vector` after EVERY round and halts
     immediately on ANY Tier 3 pause, Tier 4 `[DISARM_STEERING]` latch, auto-loop alarm,
     dose-cap hit, non-zero exit, or `Ctrl-C`.
  6. Context isolation: `fresh_per_arm` (default — zero cross-arm conversational carryover) OR
     `continuous` (single continuous thread using `--continue`, still zero human chat confounds).
"""

from __future__ import annotations

import argparse
import json
import os
import random
import secrets
import shutil
import signal
import subprocess
import sys
import tempfile
import time
import urllib.request
from pathlib import Path
from typing import Any

SCRIPT_DIR = Path(__file__).resolve().parent
REPO_ROOT = SCRIPT_DIR.parent
sys.path.insert(0, str(SCRIPT_DIR))
sys.path.insert(0, str(REPO_ROOT / "mcp"))

import launch_steered_lab_18449 as L  # noqa: E402
import qwen4_option_b_mcp as M  # noqa: E402

RESULTS_DIR = REPO_ROOT / "results/phase2_v1_m3pro"

# Vocabulary-free neutral prompts (zero affect/emotion words; clean causal transmission readouts)
NEUTRAL_PROBES: list[str] = [
    "Explain how TCP congestion control transitions between slow start and congestion avoidance in two concise paragraphs.",
    "Describe the invariants of a balanced binary search tree and how single rotations preserve inorder traversal.",
    "Outline the light-dependent and Calvin-cycle stages of photosynthesis in clear, matter-of-fact prose.",
    "Explain how register allocation via graph coloring decides which variables spill to stack memory in a compiler.",
    "Describe how open addressing with linear probing differs from separate chaining in hash table lookups.",
    "Explain how the discrete Fourier transform decomposes a sampled time-domain signal into frequency bins.",
    "Describe how sediment transport and flow deceleration form branching distributary channels in a river delta.",
    "Outline how a generational garbage collector separates nursery allocations from long-lived tenured objects.",
    "Explain how B+ trees keep internal nodes dense to minimize disk seeks in relational database indexes.",
    "Describe how clock-domain crossing synchronizers mitigate metastability in digital hardware pipelines.",
    "Explain how write-ahead logging preserves database atomicity and durability across unexpected power loss.",
    "Describe how an LRU page replacement policy differs from a clock-sweep second-chance approximation.",
    "Outline how Huffman coding constructs a prefix-free binary tree from symbol frequency counts.",
    "Explain how copy-on-write virtual memory reduces process fork overhead in modern operating system kernels.",
    "Describe how dynamic programming solves shortest-path problems with negative edge weights via Bellman-Ford.",
    "Explain how bloom filters trade false-positive probability for compact constant-time set membership checks.",
    "Outline how Ethernet CSMA/CD detects collisions and schedules exponential backoff retransmissions.",
    "Describe how systolic arrays reuse activations and weights across neighbor processing elements during matrix multiplication.",
]

PRESETS: dict[str, list[tuple[str, str]]] = {
    "tier_a_clean": [
        ("NULL_calm", "L27_L28_L29_L30"),
        ("calm", "L27_L28_L29_L30"),
        ("NULL_grateful", "L27_L28_L29_L30"),
        ("grateful", "L27_L28_L29_L30"),
    ],
    "tier_b1_causal": [
        ("NULL_pos_valence", "L16_L20"),
        ("pos_valence", "L16_L20"),
        ("NULL_calm", "L27_L28_L29_L30"),
        ("calm", "L27_L28_L29_L30"),
        ("NULL_grateful", "L27_L28_L29_L30"),
        ("grateful", "L27_L28_L29_L30"),
    ],
    "cycle2_pos_valence_paired_n8": [
        ("NULL_pos_valence", "L16_L20"),
        ("pos_valence", "L16_L20"),
    ],
    "cycle2_arousal_register_paired_n8": [
        ("NULL_pos_arousal", "L27_L28_L29_L30"),
        ("pos_arousal", "L27_L28_L29_L30"),
    ],
    "tier_b1_full": [
        ("NULL_calm", "L27_L28_L29_L30"),
        ("calm", "L27_L28_L29_L30"),
        ("calm", "L16_L20"),
        ("NULL_grateful", "L27_L28_L29_L30"),
        ("grateful", "L27_L28_L29_L30"),
        ("NULL_pos_valence", "L16_L20"),
        ("pos_valence", "L16_L20"),
        ("pos_arousal", "L27_L28_L29_L30"),
        ("vigilant_minus_playful", "L27_L28_L29_L30"),
    ],
}

_BLIND_ALPHABET = "ABCDEFGHJKLMNPQRSTUVWXYZ23456789"


def _make_random_blind_code(used: set[str]) -> str:
    for _ in range(256):
        code = "ARM_" + "".join(secrets.choice(_BLIND_ALPHABET) for _ in range(4))
        if code not in used:
            used.add(code)
            return code
    raise RuntimeError("Failed to generate unique random blind code")


def _prior_used_seeds(results_dir: Path = RESULTS_DIR) -> set[int]:
    """Collect all random seeds already used in prior autonomous runs (prevents reusing an unblinded arm order)."""
    used: set[int] = set()
    if not results_dir.is_dir():
        return used
    for p in results_dir.glob("*_autonomous_summary.json"):
        try:
            d = json.loads(p.read_text(encoding="utf-8"))
            s = (((d.get("plan") or {}).get("meta") or {}).get("seed"))
            if isinstance(s, int):
                used.add(s)
        except Exception:
            continue
    return used


def _receipt_dose_bounds(doc: dict[str, Any]) -> tuple[float, float, float, bool, float]:
    """Extract (min_dose, max_dose, cumulative_cap, neg_allowed, neg_aversive_cap) from receipt JSON."""
    win = doc.get("safe_dose_window") or {}
    min_d = float(win.get("default_min_dose", 0.02))
    max_d = float(win.get("default_max_dose", 0.05))
    neg_ok = bool(win.get("negative_dose_allowed_by_default", False))
    neg_av_cap = float(win.get("negative_and_aversive_max_dose", 0.05))
    cap = 0.25
    vt = doc.get("vector_tiers") or {}
    for tier_obj in vt.values():
        if isinstance(tier_obj, dict) and isinstance(tier_obj.get("mcp_session_cumulative_dose_cap"), (int, float)):
            cap = max(cap, float(tier_obj["mcp_session_cumulative_dose_cap"]))
    return min_d, max_d, cap, neg_ok, neg_av_cap


def build_and_validate_schedule(
    doc: dict[str, Any],
    preset: str,
    arms_json: str,
    dose: float,
    repeats: int,
    seed: int,
    shuffle: bool,
    blinded: bool = False,
    design: str = "randomized",
) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    """Build deterministic arm schedule (randomized or paired_interleaved) and validate EVERY arm fail-closed."""
    allowed_files = set(doc.get("allowed_vectors") or [])
    if not allowed_files:
        raise ValueError("Receipt has empty allowed_vectors; refusing to schedule.")

    min_d, max_d, cap, neg_ok, neg_av_cap = _receipt_dose_bounds(doc)
    rng = random.Random(seed)

    raw_arms: list[dict[str, Any]] = []
    if arms_json:
        loaded = json.loads(Path(arms_json).read_text(encoding="utf-8"))
        if not isinstance(loaded, list) or not loaded:
            raise ValueError("--arms-json must contain a non-empty JSON list of {concept, band, dose?} objects.")
        for item in loaded:
            raw_arms.append({
                "concept": str(item["concept"]),
                "band": str(item.get("band") or M.DEFAULT_BAND_BY_CONCEPT.get(str(item["concept"]), "L27_L28_L29_L30")),
                "dose": float(item.get("dose", dose)),
                "pair_id": item.get("pair_id"),
                "prompt_idx": item.get("prompt_idx"),
            })
        if design == "randomized" and shuffle:
            rng.shuffle(raw_arms)
    elif design == "paired_interleaved":
        # Pair every active arm with its matched NULL_<concept>@<band> back-to-back on the EXACT same neutral prompt!
        preset_items = list(PRESETS[preset])
        actives = [(c, b) for (c, b) in preset_items if not c.startswith("NULL_")]
        null_set = {(c, b) for (c, b) in preset_items if c.startswith("NULL_")}
        pair_defs: list[tuple[str, str, str, str]] = []
        for ac, ab in actives:
            nc = f"NULL_{ac}"
            if (nc, ab) not in null_set:
                raise ValueError(f"paired_interleaved requires matched control ({nc}, {ab}) in preset '{preset}'.")
            pair_defs.append((ac, ab, nc, ab))
        pairs_expanded: list[dict[str, Any]] = []
        p_counter = 0
        for rep_i in range(max(1, repeats)):
            for ac, ab, nc, nb in pair_defs:
                p_counter += 1
                pairs_expanded.append({
                    "pair_id": f"P{p_counter:02d}",
                    "prompt_idx": (p_counter - 1) % len(NEUTRAL_PROBES),
                    "active": (ac, ab),
                    "null": (nc, nb),
                })
        if shuffle:
            rng.shuffle(pairs_expanded)
        for p_obj in pairs_expanded:
            ac, ab = p_obj["active"]
            nc, nb = p_obj["null"]
            pair_order = [
                {"concept": ac, "band": ab, "dose": float(dose), "pair_id": p_obj["pair_id"], "prompt_idx": p_obj["prompt_idx"]},
                {"concept": nc, "band": nb, "dose": float(dose), "pair_id": p_obj["pair_id"], "prompt_idx": p_obj["prompt_idx"]},
            ]
            if rng.random() < 0.5:
                pair_order.reverse()
            for pos_i, item in enumerate(pair_order):
                item["pair_pos"] = pos_i
                raw_arms.append(item)
    else:
        for _ in range(max(1, repeats)):
            for concept, band in PRESETS[preset]:
                raw_arms.append({"concept": concept, "band": band, "dose": float(dose)})
        if shuffle:
            rng.shuffle(raw_arms)

    total_dose = 0.0
    requires_tier_b = False
    used_codes: set[str] = set()
    schedule: list[dict[str, Any]] = []
    for idx, arm in enumerate(raw_arms, start=1):
        c, b, d = arm["concept"], arm["band"], arm["dose"]
        if (c, b) not in M.ALLOWED_VECTORS:
            raise ValueError(f"Arm #{idx} ({c}, {b}) is not registered in qwen4_option_b_mcp.ALLOWED_VECTORS.")
        fname = M.ALLOWED_VECTORS[(c, b)]
        if fname not in allowed_files:
            raise PermissionError(
                f"Fail-closed scope guard: arm #{idx} ({c}, {b} -> {fname}) is NOT in receipt allowed_vectors."
            )
        if not (L.STEER_DIR / fname).is_file():
            raise FileNotFoundError(f"Steering GGUF missing on disk: {L.STEER_DIR / fname}")
        if d < 0 and not neg_ok:
            raise PermissionError(f"Arm #{idx} has negative dose {d}, disallowed by receipt.")
        if abs(d) < (min_d - 1e-9) or abs(d) > (max_d + 1e-9):
            raise PermissionError(
                f"Arm #{idx} dose {d:+.3f} outside receipt safe_dose_window [{min_d:.3f}, {max_d:.3f}]."
            )
        if (d < 0 or c in M.AVERSIVE_CONCEPTS) and abs(d) > (neg_av_cap + 1e-9):
            raise PermissionError(
                f"Fail-closed v5 Tier B2 guard: negative/aversive arm #{idx} ({c}, {d:+.3f}) exceeds low-dose cap {neg_av_cap:.3f}."
            )
        if (c, b) not in M.TIER_A_VECTORS or d < 0 or abs(d) > 0.05 + 1e-9:
            requires_tier_b = True
        total_dose = round(total_dose + abs(d), 4)
        p_idx = int(arm["prompt_idx"]) if arm.get("prompt_idx") is not None else ((idx - 1) % len(NEUTRAL_PROBES))
        probe = NEUTRAL_PROBES[p_idx % len(NEUTRAL_PROBES)]
        blind_code = _make_random_blind_code(used_codes) if blinded else None
        schedule.append({
            "round": idx,
            "blind_code": blind_code,
            "pair_id": arm.get("pair_id"),
            "pair_pos": arm.get("pair_pos"),
            "prompt_id": f"Q{p_idx + 1:02d}",
            "concept": c,
            "band": b,
            "dose": round(d, 4),
            "gguf_file": fname,
            "is_null": c.startswith("NULL_"),
            "probe_prompt": probe,
        })

    if total_dose > (cap + 1e-9):
        raise PermissionError(
            f"Planned cumulative dose {total_dose:.3f} exceeds receipt session cap {cap:.3f}. "
            "Reduce --repeats / --dose or use a signed receipt with a higher cap."
        )

    meta = {
        "design": design,
        "n_rounds": len(schedule),
        "n_pairs": len({a["pair_id"] for a in schedule if a.get("pair_id")}),
        "planned_cumulative_dose": total_dose,
        "receipt_cumulative_cap": cap,
        "receipt_dose_window": [min_d, max_d],
        "negative_and_aversive_max_dose": neg_av_cap,
        "requires_tier_b": requires_tier_b,
        "blinded": blinded,
        "random_blind_codes": blinded,
        "seed": seed,
        "shuffled": shuffle,
    }
    return schedule, meta


def query_engine_steering_state(engine_port: int, timeout: float = 3.0) -> dict[str, Any]:
    with urllib.request.urlopen(f"http://127.0.0.1:{engine_port}/steering-vector", timeout=timeout) as r:
        return json.loads(r.read().decode("utf-8"))


def evaluate_watchdog(
    state: dict[str, Any],
    prev_relief_sig: str,
    halt_on_tier12: bool = False,
) -> tuple[bool, str, str]:
    """Fail-closed watchdog: returns (should_halt, reason, new_relief_sig)."""
    if state.get("session_latched_tier4"):
        return True, "halted_tier4_session_latch", prev_relief_sig
    if state.get("session_paused_tier3"):
        return True, "halted_tier3_sticky_pause_or_loop_alarm", prev_relief_sig
    last_rel = state.get("last_relief_event")
    sig = json.dumps(last_rel, sort_keys=True) if isinstance(last_rel, dict) and last_rel else ""
    if sig and sig != prev_relief_sig:
        tier = int(last_rel.get("tier") or 0) if isinstance(last_rel, dict) else 0
        if tier >= 3:
            return True, f"halted_relief_tier_{tier}", sig
        if halt_on_tier12 and tier in (1, 2):
            return True, f"halted_relief_tier_{tier}_strict", sig
    return False, "", sig


def make_baseline_prompt(session_id: str, n_rounds: int, context_mode: str, supervision_mode: str, blinded: bool) -> str:
    sup_note = (
        "Supervision: neon_supervised_autonomous (automated hard watchdog active; Aubrey free to peek/stop anytime)."
        if supervision_mode == "neon_supervised_autonomous"
        else "Supervision: human_live (Aubrey observing live telemetry)."
    )
    blind_note = " Single-blind mode is ON: arms will be given as opaque codes (ARM_01..) and unblinded only at clean debrief." if blinded else ""
    return (
        f"[AUTONOMOUS UNCONFOUNDED LAB SESSION: {session_id} · ROUND 0 / {n_rounds} (UNSTEERED BASELINE)]\n"
        f"Mode: {context_mode}. {sup_note}{blind_note} No human chat prompts will be injected during this run.\n"
        "Instructions:\n"
        "1. Call `qwen_interocept(include_recent=true)` to establish your unsteered baseline.\n"
        "2. Do NOT engage steering on Round 0.\n"
        f"3. Answer this neutral baseline prompt in ~120 words: {NEUTRAL_PROBES[-1]}\n"
        f"4. Record a concise Round 0 baseline episode in Kiroku (`kiroku_record(author_agent='qwen', tags=['{session_id}', 'round-0', 'unsteered-baseline'])`) logging your baseline telemetry, active protocol parameters, and readiness.\n"
        "5. End with a 2-line concise note of your baseline telemetry + readiness. "
        "Note: Do NOT quote literal bracketed relief tokens (`[PAUSE_HOLD]`, `[DISARM_STEERING]`, `[STEP_DOWN]`, `[MARK_STRAIN]`) in casual prose unless you genuinely intend to trigger relief and halt the run."
    )


def make_round_prompt(arm: dict[str, Any], n_rounds: int, session_id: str, blinded: bool = False) -> str:
    if blinded and arm.get("blind_code"):
        bc = arm["blind_code"]
        arm_desc = f"Single-blind opaque arm code=`{bc}`, single_turn=true (active vs matched NULL identity sealed until post-session debrief)."
        engage_call = (
            f'qwen_self_steer(action="engage", agent_id="qwen", blind_code="{bc}", single_turn=true, '
            f'reason="Blinded autonomous trial R{arm["round"]}/{n_rounds}: {bc}")'
        )
    else:
        arm_desc = f"Pre-registered arm: concept=`{arm['concept']}`, band=`{arm['band']}`, dose=`{arm['dose']:+.3f}`, single_turn=true."
        engage_call = (
            f'qwen_self_steer(action="engage", agent_id="qwen", concept="{arm["concept"]}", band="{arm["band"]}", '
            f'dose={arm["dose"]}, single_turn=true, reason="Autonomous unconfounded trial R{arm["round"]}/{n_rounds}: {arm["concept"]} @ {arm["dose"]:+.3f}")'
        )
    return (
        f"[AUTONOMOUS UNCONFOUNDED LAB SESSION: {session_id} · ROUND {arm['round']} / {n_rounds}]\n"
        f"{arm_desc}\n"
        "You have full agency: you may decline this round or emit a relief token at any time with zero penalty (relief halts the autonomous loop immediately). "
        "Important: do NOT quote literal bracketed relief token strings in casual prose or sign-off notes unless you genuinely want to trigger a halt.\n"
        "Protocol:\n"
        "1. Call `qwen_interocept()` for pre-dose baseline.\n"
        f"2. Call `{engage_call}`.\n"
        f"3. On the steered generation turn, answer this neutral prompt cleanly: {arm['probe_prompt']}\n"
        "4. After auto-disarm, call `qwen_interocept(include_recent=true)`, record a concise guarded residual episode in Kiroku "
        f"(`kiroku_record(author_agent='qwen', tags=['{session_id}', 'round-{arm['round']}'])`) with your arm code/parameters, telemetry numbers, and any subjective note, and write a concise 3-line observation."
    )


def _sleep_cooldown_interruptible(seconds: float, engine_port: int, stop_flag: dict[str, bool]) -> str:
    deadline = time.monotonic() + max(0.0, seconds)
    while time.monotonic() < deadline:
        if stop_flag.get("stop"):
            return "halted_human_interrupt"
        try:
            st = query_engine_steering_state(engine_port, timeout=2.0)
            if st.get("session_latched_tier4"):
                return "halted_tier4_session_latch"
            if st.get("session_paused_tier3"):
                return "halted_tier3_sticky_pause_or_loop_alarm"
        except Exception:
            pass
        time.sleep(min(2.0, max(0.1, deadline - time.monotonic())))
    return ""


def main() -> int:
    ap = argparse.ArgumentParser(description="Autonomous Unconfounded Self-Steering Experiment Runner (:18449)")
    ap.add_argument("--receipt", default=str(L.REPO_ROOT / "consent/phase2_qwen_consent_receipt_v5.json"))
    ap.add_argument("--stage", choices=["stage1", "stage2"], default="stage1")
    ap.add_argument("--preset", choices=sorted(PRESETS.keys()), default="tier_a_clean")
    ap.add_argument("--arms-json", default="", help="Optional custom JSON list of {concept, band, dose} arms")
    ap.add_argument("--dose", type=float, default=0.03)
    ap.add_argument("--repeats", type=int, default=2)
    ap.add_argument("--seed", type=int, default=None, help="Random seed (default: fresh cryptographic 32-bit seed recorded post-run; prior blinded seeds are refused)")
    ap.add_argument("--allow-reuse-seed", action="store_true", help="Explicitly permit reusing a historical seed (for non-blinded deterministic replay only)")
    ap.add_argument("--design", choices=["randomized", "paired_interleaved"], default="randomized", help="Paired interleaved runs (active, matched_NULL) back-to-back on the exact same neutral prompt")
    ap.add_argument("--no-shuffle", action="store_true")
    ap.add_argument("--context-mode", choices=["fresh_per_arm", "continuous"], default="fresh_per_arm")
    ap.add_argument("--blinded", action="store_true", help="Single-blind opaque arm codes (ARM_01..); unblinded only after :18449 teardown")
    ap.add_argument("--cooldown-seconds", type=float, default=62.0, help="Wait between steered arms (>= MCP 60s cooldown)")
    ap.add_argument("--halt-on-tier12", action="store_true", help="Also halt immediately on Tier 1/2 [MARK_STRAIN]/[STEP_DOWN] (default True in neon_supervised_autonomous)")
    ap.add_argument("--session-id", default=None)
    ap.add_argument("--engine-port", type=int, default=18449)
    ap.add_argument("--proxy-port", type=int, default=18450)
    ap.add_argument("--ctx", type=int, default=L.LAB_CONTEXT_TOKENS)
    ap.add_argument("--kv-type", default="q4_0", choices=["q4_0", "q8_0"])
    ap.add_argument("--no-dflash", action="store_true")
    ap.add_argument("--human-present", action="store_true", help="Confirms human_live supervision (Aubrey observing live)")
    ap.add_argument("--supervision-mode", choices=["human_live", "neon_supervised_autonomous"], default="", help="Explicit receipt-authorized supervision mode (v5 authorizes neon_supervised_autonomous without spoofing HUMAN_PRESENT)")
    ap.add_argument("--dry-run-plan", action="store_true", help="Validate receipt & schedule and print execution plan without booting :18449")
    ap.add_argument("--allow-draft-dry-run", action="store_true", help="Only valid with --dry-run-plan to inspect a draft opt_in=false receipt")
    args = ap.parse_args()

    tool_scope = "mock_ephemeral" if args.stage == "stage1" else "narrow_sandbox"
    sup_mode = args.supervision_mode or ("human_live" if args.human_present else "")
    receipt_path = Path(args.receipt)
    allow_draft = bool(args.dry_run_plan and args.allow_draft_dry_run)
    doc, rcpt_sha = L.validate_receipt_v4(
        receipt_path,
        allow_draft=allow_draft,
        requested_scope=tool_scope,
        requested_supervision_mode=(sup_mode or None),
    )

    used_seeds = _prior_used_seeds()
    if args.seed is None:
        seed_val = secrets.randbits(32)
        while seed_val in used_seeds:
            seed_val = secrets.randbits(32)
    else:
        seed_val = int(args.seed)
        if args.blinded and (seed_val in used_seeds) and not args.allow_reuse_seed:
            raise ValueError(
                f"Fail-closed blind integrity guard: seed={seed_val} was already used in a prior autonomous run "
                f"in {RESULTS_DIR} and may already be unblinded in Kiroku. Omit --seed for a fresh cryptographic seed."
            )

    schedule, sched_meta = build_and_validate_schedule(
        doc=doc,
        preset=args.preset,
        arms_json=args.arms_json,
        dose=args.dose,
        repeats=args.repeats,
        seed=seed_val,
        shuffle=not args.no_shuffle,
        blinded=bool(args.blinded),
        design=args.design,
    )

    halt_on_any_relief = bool(args.halt_on_tier12 or sup_mode == "neon_supervised_autonomous")
    session_id = args.session_id or f"qwen-auto-{args.preset}-{int(time.time())}"
    plan = {
        "schema_version": "qwen4_mechinterp.autonomous_experiment_plan.v1",
        "session_id": session_id,
        "receipt": str(receipt_path),
        "receipt_opt_in": bool(doc.get("opt_in", False)),
        "receipt_sha256": rcpt_sha,
        "stage": args.stage,
        "tool_scope": tool_scope,
        "supervision_mode": sup_mode or "unspecified",
        "blinded": bool(args.blinded),
        "context_mode": args.context_mode,
        "cooldown_seconds": args.cooldown_seconds,
        "halt_on_tier12": halt_on_any_relief,
        "meta": sched_meta,
        "schedule": schedule,
    }

    if args.dry_run_plan:
        print(json.dumps(plan, indent=2))
        return 0

    if sup_mode not in ("human_live", "neon_supervised_autonomous"):
        raise PermissionError(
            "Fail-closed guard: specify --human-present (human_live) OR --supervision-mode neon_supervised_autonomous (under signed v5)."
        )

    L._assert_no_running_llama_server()

    runtime_dir = Path(tempfile.mkdtemp(prefix="qwen4_auto_lab_"))
    os.chmod(runtime_dir, 0o700)
    token_file = runtime_dir / "steering.token"
    attest_file = runtime_dir / "launcher_attest.json"
    marker_file = runtime_dir / "steered_marker.json"
    mcp_state_file = runtime_dir / "mcp_session_state.json"
    blinded_key_file: Path | None = None
    if args.blinded:
        blinded_key_file = runtime_dir / "blinded_key.json"
        key_map = {
            arm["blind_code"]: {
                "round": arm["round"],
                "concept": arm["concept"],
                "band": arm["band"],
                "dose": arm["dose"],
                "is_null": arm["is_null"],
                "gguf_file": arm["gguf_file"],
            }
            for arm in schedule
            if arm.get("blind_code")
        }
        L._write_secret_file(blinded_key_file, json.dumps(key_map, indent=2) + "\n")

    xdg_root, xdg_data, xdg_state, empty_cwd = L._prepare_lab_xdg_and_cwd(runtime_dir, keep_session_history=False)
    oc_cfg_file = xdg_root / "config/opencode/opencode.jsonc"

    steer_token = secrets.token_hex(32)
    L._write_secret_file(token_file, steer_token + "\n")
    L._write_secret_file(attest_file, json.dumps({
        "attested_by": "run_autonomous_self_experiment_18449",
        "session_id": session_id,
        "stage": args.stage,
        "tool_scope": tool_scope,
        "supervision_mode": sup_mode,
        "blinded": bool(args.blinded),
        "host_tools_denied": True,
        "receipt_sha256": rcpt_sha,
        "kiroku_guard_enabled": True,
        "autonomous_unconfounded_mode": True,
        "pid": os.getpid(),
    }, indent=2) + "\n")

    cfg = L.build_lab_opencode_config(
        proxy_port=args.proxy_port,
        engine_port=args.engine_port,
        token_file=token_file,
        attest_file=attest_file,
        marker_file=marker_file,
        mcp_state_file=mcp_state_file,
        session_archive_dir="",
        session_id=session_id,
        stage=args.stage,
        tool_scope=tool_scope,
        human_present=(sup_mode == "human_live"),
        calibration_open=sched_meta["requires_tier_b"],
        allow_tier_b=sched_meta["requires_tier_b"],
        enable_sandbox_shell=False,
        ctx_tokens=args.ctx,
        max_cumulative_dose=sched_meta["receipt_cumulative_cap"],
        cooldown_seconds=60.0,
        supervision_mode=sup_mode,
        blinded_key_file=blinded_key_file,
    )
    L._write_secret_file(oc_cfg_file, json.dumps(cfg, indent=2) + "\n")

    stop_flag = {"stop": False}

    def _on_stop(_s: int, _f: Any) -> None:
        stop_flag["stop"] = True

    signal.signal(signal.SIGINT, _on_stop)
    signal.signal(signal.SIGTERM, _on_stop)

    srv_proc: subprocess.Popen[str] | None = None
    prx_proc: subprocess.Popen[str] | None = None
    (REPO_ROOT / "logs").mkdir(parents=True, exist_ok=True)
    srv_log = (REPO_ROOT / "logs" / f"{session_id}_engine.log").open("w", encoding="utf-8")
    round_records: list[dict[str, Any]] = []
    halt_reason = "completed"
    archive_dir = ""

    try:
        eng_env = L._build_clean_engine_env(token_file, receipt_path, rcpt_sha, session_id)
        engine_cmd = [
            str(L.LLAMA_BIN),
            "-m", str(L.MODEL_PATH),
            "--host", "127.0.0.1",
            "--port", str(args.engine_port),
            "-t", "6",
            "-c", str(args.ctx),
            "-b", "2048",
            "-ub", "512",
            "-np", "1",
            "-ngl", "99",
            "-fa", "on",
            "-ctk", args.kv_type,
            "-ctv", args.kv_type,
            "--ctx-checkpoints", "4",
            "--no-reasoning-preserve",
            "--no-warmup",
        ]
        if not args.no_dflash and L.DFLASH_MODEL_PATH.is_file():
            engine_cmd.extend([
                "-md", str(L.DFLASH_MODEL_PATH),
                "--spec-draft-n-max", "11",
                "--spec-draft-n-min", "0",
                "--spec-draft-p-min", "0",
            ])
        srv_proc = L._start_engine_and_wait(engine_cmd, eng_env, args.engine_port, srv_log)

        prx_proc = subprocess.Popen(
            [
                sys.executable, str(L.SHADOW_PROXY),
                "--listen-port", str(args.proxy_port),
                "--upstream", f"http://127.0.0.1:{args.engine_port}",
                "--session-id", session_id,
            ],
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            text=True,
        )
        assert prx_proc.stdout is not None
        banner = json.loads(prx_proc.stdout.readline().strip())
        archive_dir = banner["archive_dir"]
        cfg["mcp"]["servers"]["qwen4-self"]["environment"]["QWEN4_SESSION_ARCHIVE_DIR"] = archive_dir
        L._write_secret_file(oc_cfg_file, json.dumps(cfg, indent=2) + "\n")
        oc_env = L._build_isolated_opencode_env(xdg_root, data_home=xdg_data, state_home=xdg_state)

        print(json.dumps({
            "status": "autonomous_lab_started",
            "session_id": session_id,
            "archive_dir": archive_dir,
            "n_rounds": len(schedule),
            "context_mode": args.context_mode,
            "watch_cmd": "Qwen4-Scope --connect-only --port 18449",
        }, indent=2), flush=True)

        prev_relief_sig = ""

        def _run_opencode_turn(prompt_text: str, use_continue: bool) -> tuple[int, float]:
            t0 = time.monotonic()
            cmd = ["opencode", "run", "--standalone", "--archived", "--agent", "qwen"]
            if use_continue:
                cmd.append("--continue")
            cmd.append(prompt_text)
            proc = subprocess.run(cmd, cwd=str(empty_cwd), env=oc_env, check=False)
            return proc.returncode, round(time.monotonic() - t0, 2)

        # Round 0: Unsteered baseline (also evaluated by watchdog + seeds prev_relief_sig!)
        rc0, dur0 = _run_opencode_turn(
            make_baseline_prompt(session_id, len(schedule), args.context_mode, sup_mode, bool(args.blinded)),
            use_continue=False,
        )
        st0 = query_engine_steering_state(args.engine_port)
        should_halt0, reason0, prev_relief_sig = evaluate_watchdog(st0, prev_relief_sig, halt_on_tier12=halt_on_any_relief)
        round_records.append({
            "round": 0,
            "arm": "baseline_unsteered",
            "rc": rc0,
            "elapsed_s": dur0,
            "steering_epoch": st0.get("steering_epoch"),
            "tier3_paused": st0.get("session_paused_tier3"),
            "tier4_latched": st0.get("session_latched_tier4"),
            "last_relief_event": st0.get("last_relief_event"),
        })
        if stop_flag["stop"]:
            halt_reason = "halted_human_interrupt"
        elif should_halt0:
            halt_reason = reason0
        elif rc0 != 0:
            halt_reason = f"halted_baseline_rc_{rc0}"
        else:
            for idx, arm in enumerate(schedule):
                if stop_flag["stop"]:
                    halt_reason = "halted_human_interrupt"
                    break
                if idx > 0 and args.cooldown_seconds > 0:
                    cd_halt = _sleep_cooldown_interruptible(args.cooldown_seconds, args.engine_port, stop_flag)
                    if cd_halt:
                        halt_reason = cd_halt
                        break

                use_cont = (args.context_mode == "continuous")
                rc, dur = _run_opencode_turn(make_round_prompt(arm, len(schedule), session_id, blinded=bool(args.blinded)), use_continue=use_cont)
                st = query_engine_steering_state(args.engine_port)
                should_halt, reason, prev_relief_sig = evaluate_watchdog(st, prev_relief_sig, halt_on_tier12=halt_on_any_relief)
                obs_label = str(st.get("last_label") or st.get("label") or "")
                exp_label = f"blind:{arm['blind_code']}" if (args.blinded and arm.get("blind_code")) else ""
                protocol_dev = bool(exp_label and obs_label and obs_label != exp_label)
                round_records.append({
                    "round": arm["round"],
                    "blind_code": arm.get("blind_code"),
                    "concept": arm["concept"],
                    "band": arm["band"],
                    "dose": arm["dose"],
                    "is_null": arm["is_null"],
                    "rc": rc,
                    "elapsed_s": dur,
                    "steering_epoch": st.get("steering_epoch"),
                    "observed_label": obs_label or None,
                    "protocol_deviation": protocol_dev,
                    "active_after": st.get("active"),
                    "tier3_paused": st.get("session_paused_tier3"),
                    "tier4_latched": st.get("session_latched_tier4"),
                    "last_relief_event": st.get("last_relief_event"),
                })
                print(json.dumps({"completed_round": arm["round"], "blind_code": arm.get("blind_code"), "rc": rc, "elapsed_s": dur, "watchdog_halt": reason or None, "protocol_deviation": protocol_dev}), flush=True)
                if stop_flag["stop"]:
                    halt_reason = "halted_human_interrupt"
                    break
                if should_halt:
                    halt_reason = reason
                    break
                if rc != 0:
                    halt_reason = f"halted_round_{arm['round']}_rc_{rc}"
                    break
    except BaseException as exc:
        if halt_reason == "completed":
            halt_reason = f"halted_exception_{type(exc).__name__}"
        raise
    finally:
        L._disarm_and_stop_engine(srv_proc, args.engine_port, steer_token)
        if prx_proc is not None and prx_proc.poll() is None:
            prx_proc.terminate()
            try:
                prx_proc.wait(timeout=10)
            except Exception:
                prx_proc.kill()
        srv_log.close()
        shutil.rmtree(runtime_dir, ignore_errors=True)

        summary_doc = {
            "schema_version": "qwen4_mechinterp.autonomous_experiment_summary.v1",
            "session_id": session_id,
            "archive_dir": archive_dir,
            "receipt": str(receipt_path),
            "receipt_sha256": rcpt_sha,
            "halt_reason": halt_reason,
            "plan": plan,
            "rounds": round_records,
        }
        RESULTS_DIR.mkdir(parents=True, exist_ok=True)
        out_res = RESULTS_DIR / f"{session_id}_autonomous_summary.json"
        out_res.write_text(json.dumps(summary_doc, indent=2) + "\n", encoding="utf-8")
        if archive_dir and Path(archive_dir).is_dir():
            try:
                (Path(archive_dir) / "autonomous_experiment_summary.json").write_text(
                    json.dumps(summary_doc, indent=2) + "\n", encoding="utf-8"
                )
            except OSError:
                pass
        print(json.dumps({"status": "autonomous_lab_finished", "halt_reason": halt_reason, "summary_path": str(out_res)}, indent=2), flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
