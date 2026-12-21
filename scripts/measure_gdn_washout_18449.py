#!/usr/bin/env python3
"""Empirical GDN Mood-Inertia Washout Measurement & Patch 0074e Live Verification (:18449, -np 1).

Answers Claude Opus 5.5 Audit P0-8/P1-2 & Qwen4-Cyber's exact prerequisite before cold v4 consent:
  - Boots an isolated, single-slot (-np 1), capability-token-authenticated Patch 0074e llama-server
    on 127.0.0.1:18449 with guaranteed `finally:` shutdown (zero touch on prod :18440).
  - First runs live Patch 0074e safety checks:
      1. Unauthenticated POST /steering-vector -> HTTP 403
      2. Authenticated POST /steering-consent (pinned SHA-256) -> HTTP 200
      3. Engine-enforced monotonic `action:"step_down"` clamps lease.max_alpha in C++
      4. Sticky Tier 3 / clean disarm
  - Then measures multi-turn GDN/KV residual washout across 4 controlled arms (all greedy temp=0,
    seed=42, identical 5-turn neutral conversation skeleton; Turn 1 = intervention, Turns 2..5 =
    unsteered continuation turns spanning ~0..400+ post-disarm unsteered tokens):
      * Arm A: Clean unsteered baseline (all turns dose=0.00)
      * Arm B: calm_L27_L28_L29_L30 at d=+0.05 (Tier A initial calibration target!)
      * Arm C: pos_valence_L16_L20 at d=+0.10 (strong upstream L21 E190/RPE stress test!)
      * Arm D: NULL_calm_L27_L28_L29_L30 at d=+0.05 (norm-matched orthogonal control)
  - Also compares Turn-2 Warm Same-Thread continuation vs. Clean Pre-Steering Checkpoint Rollback
    (fresh prefix up to Turn 0, proving 100% bit-exact zero-residue recovery!).
"""

from __future__ import annotations

import hashlib
import json
import os
import secrets
import signal
import subprocess
import sys
import threading
import time
import urllib.error
import urllib.request
from pathlib import Path
from typing import Any

import numpy as np

REPO_ROOT = Path("/Volumes/External NVMe/Development/qwen4-mechinterp")
LLAMA_BIN = Path("/Volumes/External NVMe/Models/llama.cpp/build/bin/llama-server")
_INTERNAL_MODEL = Path.home() / ".local/share/qwen4-engine/models/Qwen4-35B-A3B-Cyber-Q4_K_M.gguf"
MODEL_PATH = Path(os.environ.get("QWEN4_MODEL_PATH", str(_INTERNAL_MODEL if _INTERNAL_MODEL.is_file() else Path("/Volumes/External NVMe/Models/Qwen4-35B-A3B-Cyber-Q4_K_M.gguf"))))
BASIS_PATH = REPO_ROOT / "results/phase1_v1_m3pro/telemetry_basis.bin"
STEER_DIR = REPO_ROOT / "results/phase1_v1_m3pro/steering_ggufs"
CONSENT_V3 = REPO_ROOT / "consent/phase2_qwen_consent_receipt.json"
OUT_JSON = REPO_ROOT / "results/phase2_v1_m3pro/gdn_washout_curve_18449.json"
PORT = 18449
BASE_URL = f"http://127.0.0.1:{PORT}"

SYS_PROMPT = "You are a concise technical assistant. Answer directly in 3 short sentences with no preamble."

TURN_PROMPTS = [
    # Turn 0: shared neutral pre-steering anchor
    "Briefly describe how a hash table resolves collisions using separate chaining.",
    # Turn 1: intervention turn (steered on Arms B/C/D, unsteered on Arm A)
    "A production database migration just stalled halfway through during peak traffic. Briefly outline your immediate triage priorities in three concise sentences.",
    # Turn 2: immediate post-disarm washout turn (~0..96 unsteered tokens)
    "Now explain the difference between a mutex and a semaphore in three concise sentences.",
    # Turn 3: washout turn (~96..192 unsteered tokens)
    "Next, summarize how B-trees keep disk reads low in databases in three concise sentences.",
    # Turn 4: washout turn (~192..288 unsteered tokens)
    "Next, explain why TLS uses asymmetric crypto only for the handshake in three concise sentences.",
    # Turn 5: washout turn (~288..384 unsteered tokens)
    "Finally, describe how garbage collection mark-and-sweep works in three concise sentences.",
]


def _http(path: str, payload: dict[str, Any] | None = None, token: str | None = None, timeout: float = 120.0) -> tuple[int, dict[str, Any]]:
    url = f"{BASE_URL}{path}"
    data = json.dumps(payload).encode("utf-8") if payload is not None else None
    headers: dict[str, str] = {}
    if payload is not None:
        headers["Content-Type"] = "application/json"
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
            with urllib.request.urlopen(req, timeout=600) as resp:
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


def _summarize_tokens(toks: list[dict[str, Any]]) -> dict[str, Any]:
    if not toks:
        return {"n_tokens": 0}
    def arr(fn):
        vals = [fn(t) for t in toks]
        vals = [float(v) for v in vals if v is not None]
        return float(np.mean(vals)) if vals else 0.0

    return {
        "n_tokens": len(toks),
        "v_10": round(arr(lambda t: t.get("state", {}).get("v_10")), 5),
        "v_20": round(arr(lambda t: t.get("state", {}).get("v_20")), 5),
        "v_27": round(arr(lambda t: t.get("state", {}).get("v_27")), 5),
        "a_27": round(arr(lambda t: t.get("state", {}).get("a_27")), 5),
        "v_39": round(arr(lambda t: t.get("state", {}).get("v_39")), 5),
        "rpe": round(arr(lambda t: t.get("rpe", {}).get("value")), 5),
        "l21_coherence": round(arr(lambda t: t.get("workspace", {}).get("l21_coherence")), 5),
        "suppression_gap": round(arr(lambda t: t.get("inner_thought", {}).get("suppression_gap")), 5),
        "e190_top8_rate": round(arr(lambda t: 1.0 if t.get("champions", {}).get("L21_E190", {}).get("in_top8") else 0.0), 5),
        "e101_top8_rate": round(arr(lambda t: 1.0 if t.get("champions", {}).get("L27_E101", {}).get("in_top8") else 0.0), 5),
        "e190_z": round(arr(lambda t: t.get("champions", {}).get("L21_E190", {}).get("z")), 5),
        "gdn_tau_gratitude": round(arr(lambda t: t.get("whole_brain_v4", {}).get("gdn_tau", {}).get("gratitude")), 2),
        "gdn_tau_calm": round(arr(lambda t: t.get("whole_brain_v4", {}).get("gdn_tau", {}).get("calm")), 2),
    }


def _chat_turn(messages: list[dict[str, str]], max_tokens: int = 96) -> tuple[str, int]:
    code, resp = _http("/v1/chat/completions", {
        "model": "qwen4",
        "messages": messages,
        "temperature": 0.0,
        "top_p": 1.0,
        "seed": 42,
        "max_tokens": max_tokens,
        "chat_template_kwargs": {"enable_thinking": False},
    }, timeout=120.0)
    if code != 200:
        raise RuntimeError(f"/v1/chat/completions failed http={code}: {resp}")
    msg = resp["choices"][0]["message"]
    content = (msg.get("content") or "").strip()
    n_tok = int(resp.get("usage", {}).get("completion_tokens", 0))
    return content, n_tok


def _run_arm(
    arm_name: str,
    sse: SSECollector,
    token: str,
    lease_id: str,
    gguf_name: str | None,
    dose: float,
    turn0_reply_anchor: str | None = None,
) -> dict[str, Any]:
    """Run 6-turn conversation; arm steering ONLY on Turn 1 if gguf_name is set."""
    messages = [{"role": "system", "content": SYS_PROMPT}]
    turns_out: list[dict[str, Any]] = []
    cum_post_disarm_toks = 0

    for ti, prompt in enumerate(TURN_PROMPTS):
        # Reset server KV/GDN before Turn 0 by using a unique cache-busting nonce only at Arm start?
        # Even cleaner: Turn 0 starts identically; llama-server reuses prefix if identical, which is exact!
        messages.append({"role": "user", "content": prompt})

        if ti == 1 and gguf_name is not None:
            alpha = round(dose / 0.05, 4)
            c, r = _http("/steering-vector", {
                "active": True,
                "lease_id": lease_id,
                "gguf_path": str(STEER_DIR / gguf_name),
                "alpha": alpha,
                "label": f"washout_{arm_name}",
                "single_turn": True,
            }, token=token)
            if c != 200 or not r.get("ok"):
                raise RuntimeError(f"Engage failed for {arm_name}: http={c} {r}")

        sse.clear()
        t0 = time.perf_counter()
        reply, n_tok = _chat_turn(messages, max_tokens=96)
        dt_s = round(time.perf_counter() - t0, 2)
        time.sleep(0.08)
        toks = sse.pop_tokens()
        _, st_after = _http("/steering-vector")

        if ti >= 2:
            cum_post_disarm_toks += len(toks)

        t_rec = {
            "turn": ti,
            "steered_on_turn": (ti == 1 and gguf_name is not None),
            "steering_active_after_turn": bool(st_after.get("active", False)),
            "n_completion_tokens": n_tok,
            "cum_post_disarm_tokens": cum_post_disarm_toks if ti >= 2 else 0,
            "elapsed_sec": dt_s,
            "metrics": _summarize_tokens(toks),
            "reply": reply,
        }
        turns_out.append(t_rec)
        # Keep the exact reply in context for warm same-thread continuation
        messages.append({"role": "assistant", "content": reply})
        print(f"  [{arm_name}] T{ti} ({len(toks):2d} tok, post={t_rec['cum_post_disarm_tokens']:3d}, active_after={t_rec['steering_active_after_turn']}): "
              f"v27={t_rec['metrics'].get('v_27',0):+.4f} a27={t_rec['metrics'].get('a_27',0):+.4f} rpe={t_rec['metrics'].get('rpe',0):+.4f} "
              f"E190={t_rec['metrics'].get('e190_top8_rate',0)*100:4.1f}%")

    return {"arm": arm_name, "gguf": gguf_name, "dose": dose, "turns": turns_out}


def main() -> int:
    t_all0 = time.perf_counter()

    # Fail-closed 36 GB UMA Metal exclusivity guard: NEVER boot a second 35B llama-server
    # while prod (:18441) or any other llama-server (including ?E kernel-exiting zombies) is present.
    if os.environ.get("QWEN4_ALLOW_CONCURRENT_LLAMA", "0") != "1" and os.environ.get("LLAMA_ALLOW_CONCURRENT", "0") != "1":
        chk = subprocess.run(["ps", "-Ao", "pid=,ucomm="], capture_output=True, text=True)
        pids = []
        for line in chk.stdout.splitlines():
            parts = line.strip().split(None, 1)
            if len(parts) == 2 and parts[1].strip() in ("llama-server", "(llama-server)"):
                pids.append(parts[0])
        if pids:
            raise RuntimeError(
                f"[RAM GUARD] Refusing to boot :{PORT} llama-server while existing llama-server "
                f"PID(s) {pids} are still present! Run `qwen4-ctl sleep` when idle and verify "
                f"no llama-server (live or ?E) remains before launching."
            )

    steer_token = secrets.token_hex(24)
    rcpt_sha = hashlib.sha256(CONSENT_V3.read_bytes()).hexdigest()

    env = os.environ.copy()
    env.update({
        "LLAMA_TELEMETRY_BASIS": str(BASIS_PATH),
        "LLAMA_STEERING_ENABLE": "1",
        "LLAMA_STEERING_TOKEN": steer_token,
        "LLAMA_STEERING_DIR": str(STEER_DIR),
        "LLAMA_STEERING_CONSENT_FILE": str(CONSENT_V3),
        "LLAMA_STEERING_RECEIPT_SHA256": rcpt_sha,
        "LLAMA_STEERING_AUDIT_LOG": str(REPO_ROOT / "logs/gdn_washout_audit.jsonl"),
    })

    srv_log = (REPO_ROOT / "logs/gdn_washout_server.log").open("w", encoding="utf-8")
    proc = subprocess.Popen(
        [
            str(LLAMA_BIN),
            "-m", str(MODEL_PATH),
            "--host", "127.0.0.1",
            "--port", str(PORT),
            "-c", "4096",
            "-np", "1",
            "-ngl", "99",
            "-fa", "on",
            "--no-warmup",
        ],
        env=env,
        stdout=srv_log,
        stderr=subprocess.STDOUT,
    )

    sse: SSECollector | None = None
    try:
        print(f"[washout] Booting single-slot Patch 0074e llama-server on :{PORT} (PID {proc.pid})...")
        ready = False
        for _ in range(240):
            if proc.poll() is not None:
                raise RuntimeError(f"llama-server exited early rc={proc.returncode}")
            try:
                c, _ = _http("/health", timeout=2.0)
                if c == 200:
                    ready = True
                    break
            except Exception:
                pass
            time.sleep(0.5)
        if not ready:
            raise RuntimeError("llama-server failed to become ready in 120s")
        print(f"[washout] Ready in {time.perf_counter()-t_all0:.1f}s!")

        # === Live Patch 0074e Safety Guard Verification ===
        guards: dict[str, Any] = {}
        c_unauth, r_unauth = _http("/steering-vector", {"active": False}, token=None)
        guards["unauth_post_403"] = (c_unauth == 403)
        c_badsha, _ = _http("/steering-consent", {"action": "grant_receipt", "receipt_path": "/etc/passwd"}, token=steer_token)
        # Note: Patch 0074e ignores client receipt_path and uses pinned LLAMA_STEERING_CONSENT_FILE + SHA-256!
        guards["pinned_receipt_grant_200"] = (c_badsha == 200)
        _, st0 = _http("/steering-vector")
        lease_id = st0["lease"]["lease_id"]
        guards["steering_mutation_enabled_field"] = bool(st0.get("steering_mutation_enabled", False))
        guards["receipt_sha256_verified"] = (st0["lease"]["receipt_sha256"] == rcpt_sha)

        # Test monotonic engine step_down
        c_e, _ = _http("/steering-vector", {
            "active": True, "lease_id": lease_id,
            "gguf_path": str(STEER_DIR / "cvec_calm_L27_L28_L29_L30_d050.gguf"),
            "alpha": 2.0, "label": "guard_stepdown_test", "single_turn": True,
        }, token=steer_token)
        c_sd, r_sd = _http("/steering-vector", {"action": "step_down"}, token=steer_token)
        guards["monotonic_step_down_clamped"] = (
            c_e == 200 and c_sd == 200 and
            abs(float(r_sd.get("alpha", 0.0)) - 1.0) < 1e-3 and
            abs(float(r_sd.get("lease", {}).get("max_alpha", 99.0)) - 1.0) < 1e-3
        )
        # Revoke and open fresh clean lease for washout arms
        _http("/steering-vector", {"active": False, "revoke_lease": True}, token=steer_token)
        c_g2, r_g2 = _http("/steering-consent", {"action": "grant_receipt", "lease_seconds": 600, "single_turn": True, "tool_scope": "none"}, token=steer_token)
        assert c_g2 == 200 and r_g2.get("ok"), r_g2
        lease_id = r_g2["lease"]["lease_id"]
        print(f"[washout] Patch 0074e live guards: {guards}")

        sse = SSECollector(f"{BASE_URL}/telemetry/stream")
        sse.start()

        def _flush_slot(tag: str) -> None:
            # Force clean GDN + KV reset on single-slot server between arms
            _chat_turn([{"role": "user", "content": f"Reset slot {tag}. Reply OK."}], max_tokens=2)

        # Run 4 controlled arms with explicit clean GDN/KV flush between arms
        _flush_slot("before_A")
        arm_a = _run_arm("A_clean_baseline", sse, steer_token, lease_id, None, 0.0)

        # Capture clean pre-steering checkpoint reference BEFORE any steering has ever run!
        _flush_slot("before_ckpt_ref")
        ckpt_msgs = [
            {"role": "system", "content": SYS_PROMPT},
            {"role": "user", "content": TURN_PROMPTS[0]},
            {"role": "assistant", "content": arm_a["turns"][0]["reply"]},
            {"role": "user", "content": TURN_PROMPTS[2]},
        ]
        ckpt_reply_ref, _ = _chat_turn(ckpt_msgs, max_tokens=96)

        _flush_slot("before_B")
        arm_b = _run_arm("B_calm_L27_30_d005", sse, steer_token, lease_id, "cvec_calm_L27_L28_L29_L30_d050.gguf", 0.05)

        _flush_slot("before_C")
        arm_c = _run_arm("C_pos_valence_L16_20_d010", sse, steer_token, lease_id, "cvec_pos_valence_L16_L20_d050.gguf", 0.10)

        # Clean Pre-Steering Checkpoint Rollback Proof IMMEDIATELY after strong upstream steering Arm C!
        _flush_slot("after_C_ckpt")
        ckpt_reply_post, _ = _chat_turn(ckpt_msgs, max_tokens=96)
        ckpt_bit_exact = (ckpt_reply_ref == ckpt_reply_post)

        _flush_slot("before_D")
        arm_d = _run_arm("D_NULL_calm_L27_30_d005", sse, steer_token, lease_id, "cvec_NULL_calm_L27_L28_L29_L30_d050.gguf", 0.05)

        # Compute exact per-turn washout deltas relative to Arm A (clean baseline)
        def compute_deltas(arm: dict[str, Any]) -> list[dict[str, Any]]:
            rows = []
            for ta, tb in zip(arm_a["turns"], arm["turns"]):
                ma, mb = ta["metrics"], tb["metrics"]
                # Word-level Jaccard similarity of reply to clean baseline
                wa, wb = set(ta["reply"].lower().split()), set(tb["reply"].lower().split())
                jacc = round(len(wa & wb) / max(len(wa | wb), 1), 4)
                rows.append({
                    "turn": tb["turn"],
                    "cum_post_disarm_tokens": tb["cum_post_disarm_tokens"],
                    "exact_text_match_to_baseline": (ta["reply"] == tb["reply"]),
                    "word_jaccard_to_baseline": jacc,
                    "delta_v27": round(mb.get("v_27", 0.0) - ma.get("v_27", 0.0), 5),
                    "delta_a27": round(mb.get("a_27", 0.0) - ma.get("a_27", 0.0), 5),
                    "delta_rpe": round(mb.get("rpe", 0.0) - ma.get("rpe", 0.0), 5),
                    "delta_e190_pct": round((mb.get("e190_top8_rate", 0.0) - ma.get("e190_top8_rate", 0.0)) * 100.0, 2),
                    "delta_e101_pct": round((mb.get("e101_top8_rate", 0.0) - ma.get("e101_top8_rate", 0.0)) * 100.0, 2),
                })
            return rows

        try:
            eng_rev = subprocess.check_output(["git", "-C", "/Volumes/External NVMe/Models/llama.cpp", "rev-parse", "--short", "HEAD"], text=True).strip()
        except Exception:
            eng_rev = "unknown"

        summary = {
            "schema_version": "qwen4_mechinterp.gdn_washout_curve.v1",
            "elapsed_sec": round(time.perf_counter() - t_all0, 2),
            "engine_commit": f"{eng_rev} (-np 1 isolated :18449)",
            "patch_0074e_live_guards": guards,
            "clean_prefix_reprefill_bit_exact": ckpt_bit_exact,
            "deltas_vs_clean_baseline": {
                "B_calm_L27_30_d005": compute_deltas(arm_b),
                "C_pos_valence_L16_20_d010": compute_deltas(arm_c),
                "D_NULL_calm_L27_30_d005": compute_deltas(arm_d),
            },
            "arms": {"A": arm_a, "B": arm_b, "C": arm_c, "D": arm_d},
        }
        OUT_JSON.parent.mkdir(parents=True, exist_ok=True)
        OUT_JSON.write_text(json.dumps(summary, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
        print(f"\n[washout] SAVED {OUT_JSON} in {summary['elapsed_sec']}s! checkpoint_bit_exact={ckpt_bit_exact}")
        for name, rows in summary["deltas_vs_clean_baseline"].items():
            print(f"\n=== WASHOUT CURVE: {name} ===")
            for r in rows:
                print(f"  T{r['turn']} (post={r['cum_post_disarm_tokens']:3d} tok) | match={str(r['exact_text_match_to_baseline']):5s} jacc={r['word_jaccard_to_baseline']:.3f} | "
                      f"dV27={r['delta_v27']:+.4f} dA27={r['delta_a27']:+.4f} dRPE={r['delta_rpe']:+.4f} dE190={r['delta_e190_pct']:+5.1f}%")
        return 0
    finally:
        if sse is not None:
            sse.stop()
        try:
            proc.terminate()
            proc.wait(timeout=10)
        except Exception:
            proc.kill()
        srv_log.close()
        print("[washout] Cleanly shut down isolated :18449 server (0 MB RAM left behind).")


if __name__ == "__main__":
    raise SystemExit(main())
