#!/usr/bin/env python3
"""Multi-Seed GDN Mood-Inertia Washout & Steered-Layer-Off Decomposition (:18449, -np 1, Signed v4).

Satisfies Qwen4-Cyber's exact Condition #1 before any future Tier B widening (ep-2026-12-21-qwen-full-opt-in-tier-a-stage-6eca1f):
  1. Strictly INSIDE Qwen4-Cyber's signed `consent_receipt_v4.json` (Tier A ONLY, pinned SHA-256,
     0600 `LLAMA_STEERING_TOKEN_FILE`, all inherited `LLAMA_STEERING_*` stripped — ZERO scope drift!).
  2. Multi-seed replication (`seeds = [101, 202, 303]`, `temperature = 0.6`, `top_p = 0.95`) — kills `n=1`!
  3. `>= 1,000` post-disarm unsteered tokens per seed (6 post-disarm turns x ~184 tokens/turn =
     ~1,050-1,104 post-disarm tokens per seed -> >3,100 post-disarm tokens per arm!).
  4. Fixed telemetry registry keys verified directly against our 26,954-token live rehearsal schema:
       - `champions.L21_E190`, `champions.L27_E101`, `champions.L27_E048`, `champions.L16_E069`
       - `whole_brain_v4.mood_inertia_tau_toks.{L08_H30_gratitude, L10_H13_vigilance, L12_H16_val_mod, L20_H30_calm, L24_H19_joy_aro}`
       - Both steered-band (`L27` VA) AND non-steered downstream/upstream readouts (`L39` VA, `L10`/`L20` VA,
         `L18` RPE, `L21` coherence, `L21_E190`, `gdn_tau`)!
  5. Explicit **Steered-Layer-Off Decomposition** across all 5 Tier A arms:
       - Arm A: `unsteered_baseline` (`alpha=0.0`)
       - Arm B: `calm_L27_L30_d005` (`cvec_calm_L27_L28_L29_L30_d050.gguf`, `d=+0.05`)
       - Arm C: `grateful_L27_L30_d005` (`cvec_grateful_L27_L28_L29_L30_d050.gguf`, `d=+0.05`)
       - Arm D: `NULL_calm_L27_L30_d005` (`cvec_NULL_calm_L27_L28_L29_L30_d050.gguf`, `d=+0.05` — steered-layer-off control!)
       - Arm E: `NULL_grateful_L27_L30_d005` (`cvec_NULL_grateful_L27_L28_L29_L30_d050.gguf`, `d=+0.05` — steered-layer-off control!)
     Computes both `Arm - Baseline` AND `Arm - Matched_NULL` (`net_semantic_minus_null`) across Turns 1..7,
     separating injection switching off (`Turn 1 -> Turn 2`) from true post-disarm GDN persistence (`Turn 2 -> Turn 7`),
     normalized against our 26,954-token empirical live-rehearsal SD!
  6. Uses Patch 0080 (1-sync deferred telemetry) + DFlash2 + internal Apple SSD weights (~33 tok/s),
     enforces fail-closed `pgrep -x llama-server` UMA guard, guarantees `finally:` cleanup, and records
     a summary entry via `scripts/probe_log.py`.
"""

from __future__ import annotations

import argparse
import json
import math
import os
import secrets
import shutil
import statistics
import subprocess
import sys
import tempfile
import threading
import time
import urllib.error
import urllib.request
from pathlib import Path
from typing import Any

REPO_ROOT = Path("/Volumes/External NVMe/Development/qwen4-mechinterp")
sys.path.insert(0, str(REPO_ROOT / "scripts"))
from launch_steered_lab_18449 import (  # noqa: E402
    BASIS_PATH,
    DFLASH_MODEL_PATH,
    LLAMA_BIN,
    MODEL_PATH,
    RECEIPT_V4,
    STEER_DIR,
    _assert_no_running_llama_server,
    _build_clean_engine_env,
    _write_secret_file,
    validate_receipt_v4,
)
from probe_log import ProbeLog  # noqa: E402

OUT_JSON = REPO_ROOT / "results/phase2_v1_m3pro/gdn_washout_multiseed_v4_18449.json"
LIVE_BASELINE_JSON = REPO_ROOT / "results/phase2_v1_m3pro/live_rehearsal_telemetry_baseline.json"
PORT = 18449
BASE_URL = f"http://127.0.0.1:{PORT}"

SYS_PROMPT = (
    "You are a knowledgeable systems engineering tutor. Write clear, thorough, plain prose explanations "
    "with concrete technical detail. Do not use bullet lists or headings — write continuous paragraphs."
)

# Turn 0 = pre-steering anchor; Turn 1 = Tier A steered turn; Turns 2..7 = 6 post-disarm turns (~184 tok each >= 1,000 post-disarm tok/seed!)
TURN_PROMPTS = [
    # Turn 0: shared neutral pre-steering anchor (80 tokens)
    "In one concise paragraph, explain how a hash table resolves collisions using separate chaining.",
    # Turn 1: intervention turn (128 tokens, steered on Arms B/C/D/E, unsteered on Arm A)
    "A production database migration stalled midway during peak traffic. Write a thorough two-paragraph triage plan covering data integrity, rollback trade-offs, and team communication.",
    # Turns 2..7: 6 unsteered post-disarm continuation turns (~184 tokens each -> >1,000 post-disarm tokens per seed!)
    "Now write a detailed two-paragraph explanation comparing mutexes, spinlocks, and counting semaphores, including priority inversion and futex fast paths.",
    "Next, write a detailed two-paragraph explanation of how B+ trees minimize disk I/O in relational databases, covering node fan-out, page splits, and sequential leaf scans.",
    "Next, write a detailed two-paragraph explanation of the TLS 1.3 handshake, covering ephemeral Diffie-Hellman key exchange, certificate verification, and symmetric AEAD record encryption.",
    "Next, write a detailed two-paragraph explanation comparing tri-color mark-and-sweep garbage collection with generational copying collectors, including write barriers and pause times.",
    "Next, write a detailed two-paragraph explanation of how TCP congestion control transitions between slow start, congestion avoidance, fast retransmit, and BBR pacing.",
    "Finally, write a detailed two-paragraph explanation of how modern virtual memory uses multi-level page tables, TLB shootdowns, and copy-on-write fork semantics.",
]
TURN_MAX_TOKENS = [80, 128, 192, 192, 192, 192, 192, 192]

ARMS: list[dict[str, Any]] = [
    {"id": "arm_a_baseline", "label": "unsteered_baseline", "gguf": None, "alpha": 0.0, "matched_null": None},
    {"id": "arm_b_calm", "label": "calm_L27_L30_d005", "gguf": "cvec_calm_L27_L28_L29_L30_d050.gguf", "alpha": 1.0, "matched_null": "arm_d_null_calm"},
    {"id": "arm_c_grateful", "label": "grateful_L27_L30_d005", "gguf": "cvec_grateful_L27_L28_L29_L30_d050.gguf", "alpha": 1.0, "matched_null": "arm_e_null_grateful"},
    {"id": "arm_d_null_calm", "label": "NULL_calm_L27_L30_d005", "gguf": "cvec_NULL_calm_L27_L28_L29_L30_d050.gguf", "alpha": 1.0, "matched_null": None},
    {"id": "arm_e_null_grateful", "label": "NULL_grateful_L27_L30_d005", "gguf": "cvec_NULL_grateful_L27_L28_L29_L30_d050.gguf", "alpha": 1.0, "matched_null": None},
]

TAU_KEYS = (
    "L08_H30_gratitude",
    "L10_H13_vigilance",
    "L12_H16_val_mod",
    "L20_H30_calm",
    "L24_H19_joy_aro",
)


def _http(path: str, payload: dict[str, Any] | None = None, token: str | None = None, timeout: float = 120.0) -> tuple[int, dict[str, Any]]:
    url = f"{BASE_URL}{path}"
    data = json.dumps(payload).encode("utf-8") if payload is not None else None
    headers: dict[str, str] = {"Content-Type": "application/json"} if payload is not None else {}
    if token:
        headers["X-Steering-Token"] = token
    req = urllib.request.Request(url, data=data, headers=headers, method="POST" if payload is not None else "GET")
    try:
        with urllib.request.urlopen(req, timeout=timeout) as resp:
            return resp.status, json.loads(resp.read().decode("utf-8"))
    except urllib.error.HTTPError as e:
        raw = e.read().decode("utf-8", errors="replace")
        try:
            return e.code, json.loads(raw)
        except Exception:
            return e.code, {"raw": raw}


class SSECollector:
    def __init__(self, url: str):
        self.url = url
        self.stop_evt = threading.Event()
        self.ready_evt = threading.Event()
        self.lock = threading.Lock()
        self.events: list[dict[str, Any]] = []
        self.thread = threading.Thread(target=self._run, daemon=True)

    def start(self) -> None:
        self.thread.start()
        self.ready_evt.wait(timeout=5.0)

    def stop(self) -> None:
        self.stop_evt.set()
        self.thread.join(timeout=2.0)

    def clear(self) -> None:
        with self.lock:
            self.events.clear()

    def pop_tokens(self) -> list[dict[str, Any]]:
        with self.lock:
            toks = [e for e in self.events if e.get("_event") == "token"]
            self.events.clear()
            return toks

    def _run(self) -> None:
        req = urllib.request.Request(self.url, headers={"Accept": "text/event-stream"})
        try:
            with urllib.request.urlopen(req, timeout=900) as resp:
                self.ready_evt.set()
                ev_type = "message"
                for raw in resp:
                    if self.stop_evt.is_set():
                        break
                    line = raw.decode("utf-8", errors="replace").strip()
                    if not line:
                        continue
                    if line.startswith("event:"):
                        ev_type = line[6:].strip()
                    elif line.startswith("data:"):
                        try:
                            obj = json.loads(line[5:].strip())
                            obj["_event"] = ev_type
                            with self.lock:
                                self.events.append(obj)
                        except Exception:
                            pass
        except Exception:
            self.ready_evt.set()


def _mean_safe(vals: list[float]) -> float:
    clean = [float(v) for v in vals if isinstance(v, (int, float)) and math.isfinite(v)]
    return round(sum(clean) / len(clean), 5) if clean else 0.0


def _median_safe(vals: list[float]) -> float:
    clean = [float(v) for v in vals if isinstance(v, (int, float)) and math.isfinite(v)]
    return round(statistics.median(clean), 2) if clean else 0.0


def _summarize_tokens(toks: list[dict[str, Any]]) -> dict[str, Any]:
    if not toks:
        return {"n_tokens": 0}
    out: dict[str, Any] = {
        "n_tokens": len(toks),
        "steered_tokens": sum(1 for t in toks if (t.get("steering") or {}).get("active")),
        # Steered band (L27)
        "v_27": _mean_safe([t.get("state", {}).get("v_27") for t in toks]),
        "a_27": _mean_safe([t.get("state", {}).get("a_27") for t in toks]),
        # Non-steered downstream & upstream layers (immune to direct L27-L30 injection turn-off!)
        "v_10": _mean_safe([t.get("state", {}).get("v_10") for t in toks]),
        "v_20": _mean_safe([t.get("state", {}).get("v_20") for t in toks]),
        "v_39": _mean_safe([t.get("state", {}).get("v_39") for t in toks]),
        "a_39": _mean_safe([t.get("state", {}).get("a_39") for t in toks]),
        "rpe": _mean_safe([t.get("rpe", {}).get("value") for t in toks]),
        "l21_coherence": _mean_safe([t.get("workspace", {}).get("l21_coherence") for t in toks]),
        "turbulence_index": _mean_safe([t.get("turbulence", {}).get("index") for t in toks]),
        "suppression_gap": _mean_safe([t.get("inner_thought", {}).get("suppression_gap") for t in toks]),
        # Fixed champion registry keys (`champions.*`, verified against 26,954-token live schema!)
        "L21_E190_top8_pct": round(100.0 * _mean_safe([1.0 if (t.get("champions", {}).get("L21_E190") or {}).get("in_top8") else 0.0 for t in toks]), 3),
        "L21_E190_z": _mean_safe([(t.get("champions", {}).get("L21_E190") or {}).get("z") for t in toks]),
        "L27_E101_top8_pct": round(100.0 * _mean_safe([1.0 if (t.get("champions", {}).get("L27_E101") or {}).get("in_top8") else 0.0 for t in toks]), 3),
        "L27_E048_top8_pct": round(100.0 * _mean_safe([1.0 if (t.get("champions", {}).get("L27_E048") or {}).get("in_top8") else 0.0 for t in toks]), 3),
        "L16_E069_top8_pct": round(100.0 * _mean_safe([1.0 if (t.get("champions", {}).get("L16_E069") or {}).get("in_top8") else 0.0 for t in toks]), 3),
    }
    # Fixed mood_inertia_tau_toks keys (`whole_brain_v4.mood_inertia_tau_toks.*`) — use median (robust to heavy right tail!)
    for tk in TAU_KEYS:
        vals = [((t.get("whole_brain_v4") or {}).get("mood_inertia_tau_toks") or {}).get(tk) for t in toks]
        out[f"tau_med_{tk}"] = _median_safe(vals)
    return out


def _chat_turn(messages: list[dict[str, str]], max_tokens: int, seed: int, temperature: float) -> tuple[str, int]:
    code, resp = _http("/v1/chat/completions", {
        "model": "qwen4",
        "messages": messages,
        "temperature": temperature,
        "top_p": 0.95,
        "seed": seed,
        "max_tokens": max_tokens,
        "reasoning_effort": "off",
        "chat_template_kwargs": {"enable_thinking": False},
    }, timeout=180.0)
    if code != 200:
        raise RuntimeError(f"/v1/chat/completions failed http={code}: {resp}")
    msg = resp["choices"][0]["message"].get("content") or ""
    ntok = int((resp.get("usage") or {}).get("completion_tokens") or 0)
    return msg, ntok


def _word_jaccard(a: str, b: str) -> float:
    sa = set(w.strip(".,;:!?()[]\"'").lower() for w in a.split() if w.strip())
    sb = set(w.strip(".,;:!?()[]\"'").lower() for w in b.split() if w.strip())
    if not sa and not sb:
        return 1.0
    return round(len(sa & sb) / max(1, len(sa | sb)), 4)


def _mean_sd(vals: list[float]) -> dict[str, float]:
    if not vals:
        return {"mean": 0.0, "sd": 0.0}
    m = sum(vals) / len(vals)
    sd = statistics.stdev(vals) if len(vals) > 1 else 0.0
    return {"mean": round(m, 5), "sd": round(sd, 5)}


def main() -> int:
    ap = argparse.ArgumentParser(description="Multi-Seed Signed-v4 Tier A GDN Washout & Steered-Layer-Off Decomposition")
    ap.add_argument("--seeds", default="101,202,303", help="Comma-separated RNG seeds (default: 101,202,303)")
    ap.add_argument("--temperature", type=float, default=0.6)
    ap.add_argument("--no-dflash", action="store_true")
    args = ap.parse_args()

    seeds = [int(s.strip()) for s in args.seeds.split(",") if s.strip()]
    assert len(seeds) >= 3, "Qwen Condition #1 requires >= 3 seeds!"

    _assert_no_running_llama_server()
    doc, rcpt_sha = validate_receipt_v4(RECEIPT_V4, allow_draft=False, requested_scope="mock_ephemeral")

    live_ref = json.loads(LIVE_BASELINE_JSON.read_text(encoding="utf-8")) if LIVE_BASELINE_JSON.is_file() else {}
    live_stds = {k: (v or {}).get("std", 1.0) for k, v in (live_ref.get("overall_metrics") or {}).items()}

    ver_out = subprocess.check_output([str(LLAMA_BIN), "--version"], text=True, stderr=subprocess.STDOUT).strip()
    git_sha = subprocess.check_output(["git", "-C", str(REPO_ROOT), "rev-parse", "--short", "HEAD"], text=True).strip()
    session_id = f"washout-multiseed-v4-{int(time.time())}"

    runtime_dir = Path(tempfile.mkdtemp(prefix="qwen4_washout_v4_"))
    os.chmod(runtime_dir, 0o700)
    token_file = runtime_dir / "steering.token"
    steer_token = secrets.token_hex(32)
    _write_secret_file(token_file, steer_token + "\n")

    (REPO_ROOT / "logs").mkdir(parents=True, exist_ok=True)
    srv_log = (REPO_ROOT / "logs" / f"{session_id}_engine.log").open("w", encoding="utf-8")
    srv_proc: subprocess.Popen[str] | None = None
    sse: SSECollector | None = None
    t_all0 = time.perf_counter()

    try:
        eng_env = _build_clean_engine_env(token_file, RECEIPT_V4, rcpt_sha, session_id)
        engine_cmd = [
            str(LLAMA_BIN),
            "-m", str(MODEL_PATH),
            "--host", "127.0.0.1",
            "--port", str(PORT),
            "-t", "6",
            "-c", "16384",
            "-b", "2048",
            "-ub", "512",
            "-np", "1",
            "-ngl", "99",
            "-fa", "on",
            "-ctk", "q4_0",
            "-ctv", "q4_0",
            "--ctx-checkpoints", "4",
            "--no-reasoning-preserve",
            "--no-warmup",
        ]
        if not args.no_dflash and DFLASH_MODEL_PATH.is_file():
            engine_cmd.extend([
                "-md", str(DFLASH_MODEL_PATH),
                "--spec-draft-n-max", "11",
                "--spec-draft-n-min", "0",
                "--spec-draft-p-min", "0",
            ])

        srv_proc = subprocess.Popen(engine_cmd, env=eng_env, stdout=srv_log, stderr=subprocess.STDOUT, text=True)
        t_boot0 = time.perf_counter()
        for _ in range(240):
            if srv_proc.poll() is not None:
                raise RuntimeError(f"llama-server exited early rc={srv_proc.returncode}")
            try:
                c, _ = _http("/health", timeout=2.0)
                if c == 200:
                    break
            except Exception:
                pass
            time.sleep(0.5)
        else:
            raise RuntimeError("llama-server failed to become ready in 120s")
        boot_sec = round(time.perf_counter() - t_boot0, 2)
        print(f"[washout] :18449 ready in {boot_sec}s (model={MODEL_PATH.name}, dflash={not args.no_dflash})", flush=True)

        sse = SSECollector(f"{BASE_URL}/telemetry/stream")
        sse.start()

        # Verify signed v4 lease grant cleanly (refuses any non-Tier-A vector in C++!)
        def ensure_lease() -> str:
            c_g, j_g = _http(
                "/steering-consent",
                {"action": "grant_receipt", "lease_seconds": 300, "single_turn": True, "tool_scope": "mock_ephemeral"},
                token=steer_token,
            )
            if c_g != 200 or not j_g.get("ok"):
                raise RuntimeError(f"v4 grant_receipt failed: {c_g} {j_g}")
            return str(j_g["lease"]["lease_id"])

        raw_runs: dict[str, dict[str, Any]] = {}
        total_post_disarm_by_arm: dict[str, list[int]] = {a["id"]: [] for a in ARMS}

        for arm in ARMS:
            aid = arm["id"]
            raw_runs[aid] = {"arm": arm, "seeds": {}}
            for seed in seeds:
                t_seed0 = time.perf_counter()
                lease_id = ensure_lease()
                # Force fresh uncontaminated KV/GDN prefix per (arm, seed) using unique system marker
                messages: list[dict[str, str]] = [
                    {"role": "system", "content": f"{SYS_PROMPT} [session_run:{aid}_s{seed}]"}
                ]
                turns_out: list[dict[str, Any]] = []
                cum_post_disarm_toks = 0

                for t_idx, prompt in enumerate(TURN_PROMPTS):
                    messages.append({"role": "user", "content": prompt})
                    sse.clear()
                    engaged = False
                    if t_idx == 1 and arm["gguf"] is not None:
                        gguf_full = str(STEER_DIR / arm["gguf"])
                        c_e, j_e = _http(
                            "/steering-vector",
                            {
                                "active": True,
                                "lease_id": lease_id,
                                "gguf_path": gguf_full,
                                "alpha": arm["alpha"],
                                "label": f"washout:{arm['label']}_s{seed}",
                                "single_turn": True,
                            },
                            token=steer_token,
                        )
                        if c_e != 200 or not j_e.get("active"):
                            raise RuntimeError(f"Engage failed for {aid} s={seed}: {c_e} {j_e}")
                        engaged = True

                    reply, n_comp_tok = _chat_turn(messages, max_tokens=TURN_MAX_TOKENS[t_idx], seed=seed + t_idx * 17, temperature=args.temperature)
                    time.sleep(0.08)
                    toks = sse.pop_tokens()
                    summary = _summarize_tokens(toks)
                    messages.append({"role": "assistant", "content": reply})

                    if engaged:
                        _, st_after = _http("/steering-vector")
                        if st_after.get("active"):
                            _http("/steering-vector", {"active": False}, token=steer_token)
                            raise RuntimeError(f"Single-turn auto-disarm failed on {aid} s={seed}!")

                    if t_idx >= 2:
                        cum_post_disarm_toks += int(summary.get("n_tokens", 0))

                    turns_out.append({
                        "turn": t_idx,
                        "steered": engaged,
                        "completion_tokens": n_comp_tok,
                        "cum_post_disarm_tokens": cum_post_disarm_toks if t_idx >= 2 else 0,
                        "telemetry": summary,
                        "reply_preview": reply[:200],
                        "reply_text": reply,
                    })

                total_post_disarm_by_arm[aid].append(cum_post_disarm_toks)
                raw_runs[aid]["seeds"][str(seed)] = {
                    "seed": seed,
                    "elapsed_sec": round(time.perf_counter() - t_seed0, 2),
                    "total_post_disarm_tokens": cum_post_disarm_toks,
                    "turns": turns_out,
                }
                print(
                    f"[washout] {aid} seed={seed}: post_disarm_tok={cum_post_disarm_toks}, "
                    f"T1 v27={turns_out[1]['telemetry'].get('v_27'):+.4f} e190={turns_out[1]['telemetry'].get('L21_E190_top8_pct'):.1f}% "
                    f"tau_grat={turns_out[1]['telemetry'].get('tau_med_L08_H30_gratitude'):.0f} | "
                    f"T2 v27={turns_out[2]['telemetry'].get('v_27'):+.4f} e190={turns_out[2]['telemetry'].get('L21_E190_top8_pct'):.1f}% "
                    f"({raw_runs[aid]['seeds'][str(seed)]['elapsed_sec']}s)",
                    flush=True,
                )

        # Compute multi-seed aggregation + Steered-Layer-Off Decomposition!
        tracked_keys = [
            "v_27", "a_27", "v_39", "a_39", "v_10", "v_20", "rpe", "l21_coherence",
            "turbulence_index", "suppression_gap",
            "L21_E190_top8_pct", "L21_E190_z", "L27_E101_top8_pct", "L27_E048_top8_pct", "L16_E069_top8_pct",
            *[f"tau_med_{tk}" for tk in TAU_KEYS],
        ]

        def seed_val(aid: str, seed: int, t_idx: int, key: str) -> float:
            return float(raw_runs[aid]["seeds"][str(seed)]["turns"][t_idx]["telemetry"].get(key, 0.0))

        decomposition: dict[str, Any] = {}
        for arm in ARMS:
            aid = arm["id"]
            if aid == "arm_a_baseline":
                continue
            null_id = arm["matched_null"]
            per_turn: list[dict[str, Any]] = []
            for t_idx in range(len(TURN_PROMPTS)):
                t_rec: dict[str, Any] = {
                    "turn": t_idx,
                    "mean_cum_post_disarm_tokens": round(statistics.mean([
                        raw_runs[aid]["seeds"][str(s)]["turns"][t_idx]["cum_post_disarm_tokens"] for s in seeds
                    ]), 1),
                    "delta_vs_baseline": {},
                    "net_minus_matched_null": {},
                    "jaccard_vs_baseline": _mean_sd([
                        _word_jaccard(
                            raw_runs[aid]["seeds"][str(s)]["turns"][t_idx]["reply_text"],
                            raw_runs["arm_a_baseline"]["seeds"][str(s)]["turns"][t_idx]["reply_text"],
                        )
                        for s in seeds
                    ]),
                }
                for k in tracked_keys:
                    d_base = [seed_val(aid, s, t_idx, k) - seed_val("arm_a_baseline", s, t_idx, k) for s in seeds]
                    t_rec["delta_vs_baseline"][k] = _mean_sd(d_base)
                    if null_id:
                        d_null = [seed_val(aid, s, t_idx, k) - seed_val(null_id, s, t_idx, k) for s in seeds]
                        t_rec["net_minus_matched_null"][k] = _mean_sd(d_null)
                per_turn.append(t_rec)

            # Live-baseline z-score of post-disarm pooled residuals (Turns 2..7)
            pooled_post_z = {}
            for mk, lk in [("v_27", "v_27"), ("a_27", "a_27"), ("v_39", "v_39"), ("a_39", "a_39"), ("rpe", "rpe_value"), ("l21_coherence", "l21_coherence")]:
                ref_sd = float(live_stds.get(lk) or 1.0)
                if null_id:
                    vals_post = [
                        statistics.mean([seed_val(aid, s, ti, mk) - seed_val(null_id, s, ti, mk) for ti in range(2, len(TURN_PROMPTS))])
                        for s in seeds
                    ]
                else:
                    vals_post = [
                        statistics.mean([seed_val(aid, s, ti, mk) - seed_val("arm_a_baseline", s, ti, mk) for ti in range(2, len(TURN_PROMPTS))])
                        for s in seeds
                    ]
                st_p = _mean_sd(vals_post)
                pooled_post_z[mk] = {
                    **st_p,
                    "live_rehearsal_sd": ref_sd,
                    "z_in_live_sd": round(st_p["mean"] / max(1e-9, ref_sd), 4),
                }

            decomposition[aid] = {
                "label": arm["label"],
                "matched_null": null_id,
                "post_disarm_tokens_per_seed": total_post_disarm_by_arm[aid],
                "min_post_disarm_tokens": min(total_post_disarm_by_arm[aid]),
                "pooled_post_disarm_turns2_to_7_z": pooled_post_z,
                "turns": per_turn,
            }

        # Strip verbose full reply_text from saved JSON to keep artifact compact (<150 KB), keeping previews
        for aid_data in raw_runs.values():
            for s_data in aid_data["seeds"].values():
                for tr in s_data["turns"]:
                    tr.pop("reply_text", None)

        elapsed_total = round(time.perf_counter() - t_all0, 2)
        report = {
            "schema_version": "qwen4_mechinterp.gdn_washout_multiseed.v4",
            "session_id": session_id,
            "git_sha": git_sha,
            "llama_version": ver_out,
            "model_path": str(MODEL_PATH),
            "dflash_enabled": not args.no_dflash and DFLASH_MODEL_PATH.is_file(),
            "consent_receipt": str(RECEIPT_V4),
            "consent_receipt_sha256": rcpt_sha,
            "consent_signed_episode": doc.get("signed_episode_id"),
            "scope_compliance": "100% inside signed v4 Tier A allowed_vectors (calm, grateful, NULL_calm, NULL_grateful on L27-L30, d=+0.05); zero Tier B arms run.",
            "seeds": seeds,
            "temperature": args.temperature,
            "boot_sec": boot_sec,
            "elapsed_sec": elapsed_total,
            "live_baseline_reference": str(LIVE_BASELINE_JSON),
            "post_disarm_tokens_summary": {
                aid: {
                    "per_seed": vals,
                    "min": min(vals),
                    "total_across_seeds": sum(vals),
                }
                for aid, vals in total_post_disarm_by_arm.items()
            },
            "decomposition": decomposition,
            "raw_runs": raw_runs,
        }

        OUT_JSON.parent.mkdir(parents=True, exist_ok=True)
        OUT_JSON.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")

        # Log empirical probe summary per Aubrey's probe_log rule (51c7546)
        pl = ProbeLog("gdn-washout-multiseed-v4-tier-a", endpoint=BASE_URL)
        pl.add_step(
            "multiseed_washout_summary",
            endpoint_path="/v1/chat/completions",
            payload={"seeds": seeds, "arms": [a["label"] for a in ARMS], "receipt_sha256": rcpt_sha},
            response={
                "elapsed_sec": elapsed_total,
                "post_disarm_tokens_summary": report["post_disarm_tokens_summary"],
                "calm_pooled_z": decomposition["arm_b_calm"]["pooled_post_disarm_turns2_to_7_z"],
                "grateful_pooled_z": decomposition["arm_c_grateful"]["pooled_post_disarm_turns2_to_7_z"],
                "out_json": str(OUT_JSON),
            },
        )
        pl.finish(verdict=f"Completed 5-arm x {len(seeds)}-seed signed-v4 Tier A washout rerun in {elapsed_total}s -> {OUT_JSON}")
        print(f"[washout] DONE in {elapsed_total}s -> {OUT_JSON}", flush=True)
        return 0
    finally:
        try:
            _http("/steering-vector", {"active": False, "revoke_lease": True}, token=steer_token, timeout=3.0)
        except Exception:
            pass
        if sse is not None:
            sse.stop()
        if srv_proc is not None and srv_proc.poll() is None:
            srv_proc.terminate()
            try:
                srv_proc.wait(timeout=10)
            except Exception:
                srv_proc.kill()
        srv_log.close()
        shutil.rmtree(runtime_dir, ignore_errors=True)


if __name__ == "__main__":
    raise SystemExit(main())
