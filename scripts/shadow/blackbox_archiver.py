#!/usr/bin/env python3
"""exFAT-Safe Black-Box Session Archiver, Sharded Telemetry & Compact Session Digest for Qwen4-Cyber.

Upgraded per Stage 1 Rehearsal Postmortem (Aubrey + Qwen4-Cyber `ep-2026-12-21-qwen-stage-1-first-live-round-82d485`):
  - Sharded raw telemetry: rotates `neural_telemetry_0001.jsonl`, `neural_telemetry_0002.jsonl`, ... every
    `QWEN4_TELEMETRY_SHARD_TOKENS` tokens (default 2,000 tokens ≈ 6-7 MB/shard) indexed by `telemetry_index.json`
    so multi-hour sessions never produce un-ingestable 100+ MB single files.
  - Auto-updated compact `session_digest.json` (<30 KB): O(1)-RAM streaming per-turn stats (v_27, a_27, v_39,
    a_39, RPE, L21 coherence, turbulence, entropy, suppression_gap, L21_E190/L27_E101/L27_E048 firing rates,
    <think> vs spoken token split, steering state, relief events, MCP calls, decoded response preview) flushed
    atomically at every turn boundary and on close().
  - PID-checked `active_session.json`: suppressed automatically when `QWEN4_TEST_MODE=1`, records `pid` +
    `session_id`, removes pointer cleanly on close()/atexit if owned by this process, and provides
    `read_active_session()` which validates liveness via `os.kill(pid, 0)` and ignores stale/dead PIDs.
  - Preserves all Round 2 security invariants: strict exFAT safety (zero ':', no symlinks), mid-session LaCie
    unplug resilience (NVMe spool fallback), unified secret redaction (preserving bare `"token"` telemetry keys),
    and 0600 `shadow_token` on NVMe only.
"""

from __future__ import annotations

import atexit
import datetime as dt
import json
import math
import os
import re
import secrets
import shutil
import threading
import time
import urllib.request
from pathlib import Path
from typing import Any, Iterator

LACIE_ROOT = Path(os.environ.get("QWEN4_BLACKBOX_ROOT", "/Volumes/LaCie/qwen4-mechinterp-logs/sessions"))
SPOOL_ROOT = Path(os.environ.get("QWEN4_SPOOL_ROOT", "/Volumes/External NVMe/Development/qwen4-mechinterp/logs/spool"))
ACTIVE_POINTER_NVME = Path(os.environ.get("QWEN4_ACTIVE_SESSION_FILE", "/Volumes/External NVMe/Development/qwen4-mechinterp/logs/active_session.json"))
ACTIVE_POINTER_LACIE = Path("/Volumes/LaCie/qwen4-mechinterp-logs/active_session.json")
DEFAULT_SHARD_MAX_TOKENS = max(100, int(os.environ.get("QWEN4_TELEMETRY_SHARD_TOKENS", "2000")))

_SECRET_PATTERNS = [
    (re.compile(r"(Bearer\s+)[A-Za-z0-9._\-+/=]{12,}", re.I), r"\1[REDACTED]"),
    (re.compile(r"(Basic\s+)[A-Za-z0-9+/=]{10,}", re.I), r"\1[REDACTED]"),
    (re.compile(r"(sk-(?:proj-|live-|ant-)?)[A-Za-z0-9._\-]{12,}"), r"\1[REDACTED]"),
    (re.compile(r"(gh[pousr]_[A-Za-z0-9]{16,})"), "[REDACTED_GH_TOKEN]"),
    (re.compile(r"(github_pat_[A-Za-z0-9_]{20,})"), "[REDACTED_GH_PAT]"),
    (re.compile(r"(hf_[A-Za-z0-9]{16,})"), "[REDACTED_HF_TOKEN]"),
    (re.compile(r"(xox[baprs]-[A-Za-z0-9\-]{12,})"), "[REDACTED_SLACK_TOKEN]"),
    (re.compile(r"(AIza[0-9A-Za-z_\-]{30,})"), "[REDACTED_GOOGLE_KEY]"),
    (re.compile(r"(glpat-[A-Za-z0-9_\-]{16,})"), "[REDACTED_GITLAB_TOKEN]"),
    (re.compile(r"(AKIA[0-9A-Z]{16})"), "[REDACTED_AWS_KEY]"),
    (re.compile(r"(aws_secret_access_key\s*[:=]\s*)[A-Za-z0-9/+=]{20,}", re.I), r"\1[REDACTED]"),
    (re.compile(r"(password\s*=\s*)[^\s&\"']{6,}", re.I), r"\1[REDACTED]"),
    (re.compile(r'("(?:api[_-]?key|apikey|access[_-]?token|auth[_-]?token|refresh[_-]?token|authorization|secret|password)"\s*:\s*")[^"]{6,}(")', re.I), r"\1[REDACTED]\2"),
    (re.compile(r"(-----BEGIN [A-Z0-9 ]*PRIVATE KEY-----)[\s\S]*?(-----END [A-Z0-9 ]*PRIVATE KEY-----)"), r"\1[REDACTED]\2"),
]

# Explicit secret dict-key names (intentionally excludes bare "token" used by telemetry & relief events!)
_SECRET_KEY_SUBSTRINGS = (
    "password", "passwd", "secret", "private_key", "privatekey",
    "api_key", "apikey", "authorization", "cookie",
    "access_token", "auth_token", "refresh_token", "bearer_token", "shadow_token", "steering_token",
)


def exfat_safe_name(raw: str) -> str:
    """Sanitize any string into a strictly exFAT-safe filename component."""
    s = raw.replace(":", "-")
    s = re.sub(r'[\\/*?"<>|\x00-\x1f]', "_", s)
    return s.strip(" .") or "session"


def utc_iso() -> str:
    return dt.datetime.now(dt.timezone.utc).strftime("%Y-%m-%dT%H:%M:%S.%fZ")


def utc_exfat_stamp() -> str:
    return dt.datetime.now(dt.timezone.utc).strftime("%Y-%m-%dT%H-%M-%SZ")


def redact_secrets(obj: Any) -> Any:
    if isinstance(obj, str):
        s = obj
        for pat, rep in _SECRET_PATTERNS:
            s = pat.sub(rep, s)
        return s
    if isinstance(obj, list):
        return [redact_secrets(x) for x in obj]
    if isinstance(obj, dict):
        out = {}
        for k, v in obj.items():
            kl = str(k).lower().replace("-", "_")
            if any(w in kl for w in _SECRET_KEY_SUBSTRINGS) and isinstance(v, str) and len(v) > 6:
                out[k] = "[REDACTED]"
            else:
                out[k] = redact_secrets(v)
        return out
    return obj


def lacie_available() -> bool:
    vol = Path("/Volumes/LaCie")
    return vol.is_dir() and os.access(vol, os.W_OK)


def _pid_alive(pid: Any) -> bool:
    if not isinstance(pid, int) or pid <= 0:
        return False
    try:
        os.kill(pid, 0)
        return True
    except ProcessLookupError:
        return False
    except PermissionError:
        return True
    except Exception:
        return False


def read_active_session(pointer_path: Path = ACTIVE_POINTER_NVME, prune_stale: bool = False) -> dict[str, Any] | None:
    """Read active_session.json and verify owning PID is still alive (ignores stale/crashed pointers!)."""
    if not pointer_path.is_file():
        return None
    try:
        ptr = json.loads(pointer_path.read_text(encoding="utf-8"))
    except Exception:
        return None
    if ptr.get("status") != "active" or not _pid_alive(ptr.get("pid")):
        if prune_stale:
            try:
                pointer_path.unlink(missing_ok=True)
            except Exception:
                pass
        return None
    return ptr


def _extract_dotted(obj: Any, dotted: str) -> Any:
    cur = obj
    for part in dotted.split("."):
        if isinstance(cur, dict) and part in cur:
            cur = cur[part]
        else:
            return None
    return cur


class _RunningStat:
    __slots__ = ("n", "total", "mn", "mx", "last")

    def __init__(self) -> None:
        self.n = 0
        self.total = 0.0
        self.mn = float("inf")
        self.mx = float("-inf")
        self.last = 0.0

    def add(self, val: Any) -> None:
        if not isinstance(val, (int, float)) or not math.isfinite(val):
            return
        fv = float(val)
        self.n += 1
        self.total += fv
        if fv < self.mn:
            self.mn = fv
        if fv > self.mx:
            self.mx = fv
        self.last = fv

    def to_dict(self) -> dict[str, Any] | None:
        if self.n == 0:
            return None
        return {
            "n": self.n,
            "mean": round(self.total / self.n, 4),
            "min": round(self.mn, 4),
            "max": round(self.mx, 4),
            "last": round(self.last, 4),
        }


FIXED_SPAN_K = 64

_DIGEST_METRIC_PATHS: dict[str, str] = {
    "v_10": "state.v_10",
    "a_10": "state.a_10",
    "v_18": "state.v_18",
    "a_18": "state.a_18",
    "v_20": "state.v_20",
    "a_20": "state.a_20",
    "v_21": "state.v_21",
    "a_21": "state.a_21",
    "v_27": "state.v_27",
    "a_27": "state.a_27",
    "v_31": "state.v_31",
    "a_31": "state.a_31",
    "v_39": "state.v_39",
    "a_39": "state.a_39",
    "rpe_value": "rpe.value",
    "rpe_delta": "rpe.delta",
    "l21_coherence": "workspace.l21_coherence",
    "turbulence_index": "turbulence.index",
    "turb_va_entropy": "turbulence.turb_va_entropy",
    "vel_va": "turbulence.vel_va",
    "entropy_bits": "turbulence.entropy_bits",
    "e190_flip_rate": "turbulence.e190_flip_rate",
    "suppression_gap": "inner_thought.suppression_gap",
    "tau_L08_gratitude": "whole_brain_v4.mood_inertia_tau_toks.L08_H30_gratitude",
    "tau_L10_vigilance": "whole_brain_v4.mood_inertia_tau_toks.L10_H13_vigilance",
    "tau_L12_val_mod": "whole_brain_v4.mood_inertia_tau_toks.L12_H16_val_mod",
    "tau_L20_calm": "whole_brain_v4.mood_inertia_tau_toks.L20_H30_calm",
    "tau_L24_joy_aro": "whole_brain_v4.mood_inertia_tau_toks.L24_H19_joy_aro",
}


def _snapshot_single_event(data: dict[str, Any]) -> dict[str, Any]:
    snap: dict[str, Any] = {}
    for k, path in _DIGEST_METRIC_PATHS.items():
        v = _extract_dotted(data, path)
        if isinstance(v, (int, float)) and math.isfinite(v):
            snap[k] = round(float(v), 4)
    if "turb_va_entropy" not in snap and "vel_va" in snap and "entropy_bits" in snap:
        snap["turb_va_entropy"] = round(min(5.0, snap["vel_va"] * 4.0 + snap["entropy_bits"] * 0.12), 4)
    champs = data.get("champions")
    if isinstance(champs, dict):
        for ck in ("L21_E190", "L27_E101", "L27_E048"):
            ce = champs.get(ck)
            if isinstance(ce, dict):
                snap[f"{ck}_in_top8"] = bool(ce.get("in_top8"))
    return snap


class _TurnAccumulator:
    """O(1)-RAM per-turn telemetry + steering + fixed-span + behavioral summary accumulator."""

    def __init__(self, turn_id: str, t_mono: float) -> None:
        self.turn_id = turn_id
        self.t_mono_start = round(t_mono, 4)
        self.t_mono_end = round(t_mono, 4)
        self.elapsed_ms: float | None = None
        self.http_status: int | None = None
        self.aborted = False
        self.n_tokens = 0
        self.n_think_tokens = 0
        self.n_spoken_tokens = 0
        self.steering_active_any = False
        self.steering_labels: list[str] = []
        self.max_alpha = 0.0
        self.shards: list[str] = []
        self.stats: dict[str, _RunningStat] = {k: _RunningStat() for k in _DIGEST_METRIC_PATHS}
        self.champ_hits: dict[str, int] = {"L21_E190": 0, "L27_E101": 0, "L27_E048": 0}
        # Fixed-span readouts (kill autoregressive length confound!)
        self.prefill_last: dict[str, Any] | None = None
        self.token_0: dict[str, Any] | None = None
        self.n_fixed_64 = 0
        self.stats_first_64: dict[str, _RunningStat] = {k: _RunningStat() for k in _DIGEST_METRIC_PATHS}
        self.champ_hits_first_64: dict[str, int] = {"L21_E190": 0, "L27_E101": 0, "L27_E048": 0}
        self.relief_events: list[dict[str, Any]] = []
        self.mcp_calls: list[dict[str, Any]] = []
        self.response_chars = 0
        self.reasoning_chars = 0
        self.tool_call_names: list[str] = []
        self.response_preview = ""

    def add_token(self, data: dict[str, Any], shard_name: str, t_mono: float) -> None:
        self.t_mono_end = round(t_mono, 4)
        if shard_name not in self.shards:
            self.shards.append(shard_name)

        # Capture pure single-forward-pass prefill_last snapshot if engine emits it (n_gen == 0)
        if data.get("phase") == "prefill_last" or data.get("n_gen") == 0:
            self.prefill_last = _snapshot_single_event(data)
            return

        self.n_tokens += 1
        in_fixed = self.n_tokens <= FIXED_SPAN_K
        if in_fixed:
            self.n_fixed_64 += 1
        if self.n_tokens == 1:
            self.token_0 = _snapshot_single_event(data)

        vel_v = _extract_dotted(data, "turbulence.vel_va")
        ent_v = _extract_dotted(data, "turbulence.entropy_bits")
        for k, path in _DIGEST_METRIC_PATHS.items():
            val = _extract_dotted(data, path)
            if val is None and k == "turb_va_entropy" and isinstance(vel_v, (int, float)) and isinstance(ent_v, (int, float)):
                val = min(5.0, float(vel_v) * 4.0 + float(ent_v) * 0.12)
            self.stats[k].add(val)
            if in_fixed:
                self.stats_first_64[k].add(val)

        sw = _extract_dotted(data, "whole_brain_v4.L39_N189_think_switch")
        if isinstance(sw, (int, float)) and math.isfinite(sw):
            if sw > 0:
                self.n_think_tokens += 1
            else:
                self.n_spoken_tokens += 1
        champs = data.get("champions")
        if isinstance(champs, dict):
            for ck in self.champ_hits:
                ce = champs.get(ck)
                if isinstance(ce, dict) and ce.get("in_top8"):
                    self.champ_hits[ck] += 1
                    if in_fixed:
                        self.champ_hits_first_64[ck] += 1
        st = data.get("steering")
        if isinstance(st, dict) and st.get("active"):
            self.steering_active_any = True
            lbl = str(st.get("label") or "")
            if lbl and lbl not in self.steering_labels:
                self.steering_labels.append(lbl)
            alp = st.get("alpha")
            if isinstance(alp, (int, float)) and abs(float(alp)) > self.max_alpha:
                self.max_alpha = round(abs(float(alp)), 4)

    def to_dict(self) -> dict[str, Any]:
        metrics = {}
        for k, rs in self.stats.items():
            d = rs.to_dict()
            if d is not None:
                metrics[k] = d
        champ_pct = {
            f"{k}_top8_pct": round(100.0 * v / self.n_tokens, 2) if self.n_tokens > 0 else 0.0
            for k, v in self.champ_hits.items()
        }
        metrics_f64 = {}
        for k, rs in self.stats_first_64.items():
            d = rs.to_dict()
            if d is not None:
                metrics_f64[k] = d
        champ_f64 = {
            f"{k}_top8_pct": round(100.0 * v / self.n_fixed_64, 2) if self.n_fixed_64 > 0 else 0.0
            for k, v in self.champ_hits_first_64.items()
        }
        return {
            "turn_id": self.turn_id,
            "t_mono_start": self.t_mono_start,
            "t_mono_end": self.t_mono_end,
            "elapsed_ms": self.elapsed_ms,
            "http_status": self.http_status,
            "aborted": self.aborted,
            "n_tokens": self.n_tokens,
            "n_think_tokens": self.n_think_tokens,
            "n_spoken_tokens": self.n_spoken_tokens,
            "steering_active_any": self.steering_active_any,
            "steering_labels": self.steering_labels,
            "max_alpha": self.max_alpha,
            "shards": self.shards,
            "metrics": metrics,
            "champions": champ_pct,
            "fixed_span": {
                "k": FIXED_SPAN_K,
                "n_tokens": self.n_fixed_64,
                "prefill_last": self.prefill_last,
                "token_0": self.token_0,
                "metrics_first_64": metrics_f64,
                "champions_first_64": champ_f64,
            },
            "relief_events": self.relief_events,
            "mcp_calls": self.mcp_calls,
            "response_chars": self.response_chars,
            "reasoning_chars": self.reasoning_chars,
            "tool_call_names": self.tool_call_names,
            "response_preview": self.response_preview,
        }


def iter_telemetry_events(archive_dir: Path) -> Iterator[dict[str, Any]]:
    """Iterate all telemetry JSONL records across sharded (`telemetry_index.json` / `neural_telemetry_*.jsonl`) or legacy single-file archives."""
    idx_path = archive_dir / "telemetry_index.json"
    shard_paths: list[Path] = []
    if idx_path.is_file():
        try:
            idx = json.loads(idx_path.read_text(encoding="utf-8"))
            for s in idx.get("shards", []):
                sp = archive_dir / str(s.get("file", ""))
                if sp.is_file():
                    shard_paths.append(sp)
        except Exception:
            pass
    if not shard_paths:
        shard_paths = sorted(archive_dir.glob("neural_telemetry_*.jsonl"))
    if not shard_paths:
        legacy = archive_dir / "neural_telemetry.jsonl"
        if legacy.is_file():
            shard_paths = [legacy]
    for sp in shard_paths:
        with sp.open("r", encoding="utf-8") as f:
            for line in f:
                s = line.strip()
                if not s:
                    continue
                try:
                    yield json.loads(s)
                except Exception:
                    continue


class BlackBoxSession:
    """Manages one complete exFAT-safe session directory with sharded telemetry + compact session digest."""

    def __init__(
        self,
        session_id: str | None = None,
        base_url: str = "http://127.0.0.1:18440",
        shard_max_tokens: int | None = None,
        publish_active_pointer: bool | None = None,
    ):
        self.date_dir = dt.datetime.now(dt.timezone.utc).strftime("%Y-%m-%d")
        raw_sid = session_id or f"qwen-{utc_exfat_stamp()}"
        self.session_id = exfat_safe_name(raw_sid)
        self.base_url = base_url.rstrip("/")
        self.t0_mono = time.monotonic()
        self.shadow_token = secrets.token_hex(24)
        self.shard_max_tokens = max(50, shard_max_tokens if shard_max_tokens is not None else DEFAULT_SHARD_MAX_TOKENS)

        is_test_mode = os.environ.get("QWEN4_TEST_MODE", "0").strip().lower() in ("1", "true", "yes")
        self._publish_pointer_enabled = (not is_test_mode) if publish_active_pointer is None else bool(publish_active_pointer)
        self._owner_pid = os.getpid()
        self._closed = False

        if lacie_available():
            self.storage_tier = "lacie_exfat"
            self.dir = LACIE_ROOT / self.date_dir / self.session_id
        else:
            self.storage_tier = "local_nvme_spool"
            self.dir = SPOOL_ROOT / self.date_dir / self.session_id

        self.dir.mkdir(parents=True, exist_ok=True)
        self._lock = threading.Lock()
        self._sse_stop = threading.Event()
        self._sse_thread: threading.Thread | None = None

        # Sharded telemetry state
        self._shard_idx = 1
        self._shard_meta: list[dict[str, Any]] = []
        self._total_tel_events = 0
        self._total_tel_tokens = 0
        self._open_new_shard_locked(1, t_mono=0.0)

        # Streaming per-turn digest state
        self._turns: list[_TurnAccumulator] = []
        self._current_turn: _TurnAccumulator | None = None
        self._current_turn_id = "turn-0000"
        self._unassigned_relief: list[dict[str, Any]] = []
        self._unassigned_mcp_calls: list[dict[str, Any]] = []
        self._tool_shadow_offset = 0

        for fname in ("http_wire.jsonl", "steering_audit.jsonl", "tool_shell_shadow.jsonl"):
            p = self.dir / fname
            if not p.exists():
                p.touch()

        self.started_utc = utc_iso()
        self.shadow_proxy_url: str | None = None
        self._subscribers: list[Any] = []
        self._sub_lock = threading.Lock()
        self._write_index_and_digest_locked()
        if self._publish_pointer_enabled:
            self._publish_active_pointer(status="active")
            atexit.register(self._atexit_cleanup)

    def _atexit_cleanup(self) -> None:
        if not self._closed:
            try:
                self.close()
            except Exception:
                pass

    def _current_shard_name(self) -> str:
        return f"neural_telemetry_{self._shard_idx:04d}.jsonl"

    def _open_new_shard_locked(self, idx: int, t_mono: float) -> None:
        self._shard_idx = idx
        fname = self._current_shard_name()
        try:
            (self.dir / fname).touch(exist_ok=True)
        except OSError:
            self._fallback_to_spool_locked()
            (self.dir / fname).touch(exist_ok=True)
        self._shard_meta.append({
            "index": idx,
            "file": fname,
            "n_events": 0,
            "n_tokens": 0,
            "t_mono_start": round(t_mono, 4),
            "t_mono_end": round(t_mono, 4),
            "turn_ids": [],
            "steering_seen": False,
        })

    def _atomic_write_json_locked(self, fname: str, data: dict[str, Any]) -> None:
        raw = json.dumps(data, indent=2, ensure_ascii=False) + "\n"
        for _ in range(2):
            try:
                dst = self.dir / fname
                tmp = self.dir / f".{fname}.{os.getpid()}.tmp"
                tmp.write_text(raw, encoding="utf-8")
                os.replace(tmp, dst)
                return
            except OSError:
                self._fallback_to_spool_locked()

    def _sync_tool_shadow_locked(self) -> None:
        """Incrementally ingest in-process and out-of-process MCP/sandbox records from tool_shell_shadow.jsonl."""
        p = self.dir / "tool_shell_shadow.jsonl"
        if not p.is_file():
            return
        try:
            st_size = p.stat().st_size
            if st_size < self._tool_shadow_offset:
                self._tool_shadow_offset = 0
            if st_size <= self._tool_shadow_offset:
                return
            with p.open("rb") as f:
                f.seek(self._tool_shadow_offset)
                chunk = f.read()
        except OSError:
            return
        if not chunk:
            return
        last_nl = chunk.rfind(b"\n")
        if last_nl < 0:
            return
        complete = chunk[: last_nl + 1]
        self._tool_shadow_offset += len(complete)
        for raw_line in complete.splitlines():
            s = raw_line.decode("utf-8", errors="replace").strip()
            if not s:
                continue
            try:
                rec = json.loads(s)
            except Exception:
                continue
            if not isinstance(rec, dict):
                continue
            entry: dict[str, Any] = {
                "ts_utc": rec.get("ts_utc"),
                "tool": rec.get("tool_name") or rec.get("cmd") or rec.get("layer"),
                "ok": rec.get("ok"),
            }
            args = rec.get("args")
            if isinstance(args, dict):
                if args.get("action"):
                    entry["action"] = args["action"]
                if args.get("concept"):
                    entry["concept"] = args["concept"]
                if args.get("dose") is not None:
                    entry["dose"] = args["dose"]
            if self._current_turn is not None:
                self._current_turn.mcp_calls.append(entry)
            else:
                self._unassigned_mcp_calls.append(entry)

    def _write_index_and_digest_locked(self) -> None:
        self._sync_tool_shadow_locked()
        index_doc = {
            "schema_version": "qwen4_mechinterp.telemetry_index.v1",
            "session_id": self.session_id,
            "storage_tier": self.storage_tier,
            "updated_utc": utc_iso(),
            "shard_max_tokens": self.shard_max_tokens,
            "total_events": self._total_tel_events,
            "total_token_events": self._total_tel_tokens,
            "shards": self._shard_meta,
        }
        self._atomic_write_json_locked("telemetry_index.json", index_doc)

        steered_turns = sum(1 for t in self._turns if t.steering_active_any)
        relief_count = len(self._unassigned_relief) + sum(len(t.relief_events) for t in self._turns)
        mcp_count = len(self._unassigned_mcp_calls) + sum(len(t.mcp_calls) for t in self._turns)
        digest_doc = {
            "schema_version": "qwen4_mechinterp.session_digest.v1",
            "session_id": self.session_id,
            "storage_tier": self.storage_tier,
            "started_utc": self.started_utc,
            "updated_utc": utc_iso(),
            "summary": {
                "total_turns": len(self._turns),
                "steered_turns": steered_turns,
                "unsteered_turns": len(self._turns) - steered_turns,
                "total_token_events": self._total_tel_tokens,
                "total_shards": len(self._shard_meta),
                "relief_event_count": relief_count,
                "mcp_call_count": mcp_count,
            },
            "unassigned_relief_events": self._unassigned_relief[-20:],
            "unassigned_mcp_calls": self._unassigned_mcp_calls[-50:],
            "turns": [t.to_dict() for t in self._turns],
        }
        self._atomic_write_json_locked("session_digest.json", digest_doc)

    def on_turn_start(self, turn_id: str) -> None:
        with self._lock:
            self._sync_tool_shadow_locked()
            t_mono = time.monotonic() - self.t0_mono
            self._current_turn_id = turn_id
            acc = _TurnAccumulator(turn_id, t_mono)
            self._turns.append(acc)
            self._current_turn = acc

    def on_turn_end(
        self,
        turn_id: str,
        http_status: int,
        elapsed_ms: float,
        aborted: bool = False,
        response_text: str = "",
        reasoning_text: str = "",
        tool_call_names: list[str] | None = None,
    ) -> None:
        with self._lock:
            target = self._current_turn if (self._current_turn and self._current_turn.turn_id == turn_id) else None
            if target is None:
                for t in reversed(self._turns):
                    if t.turn_id == turn_id:
                        target = t
                        break
            if target is not None:
                target.http_status = http_status
                target.elapsed_ms = round(elapsed_ms, 2)
                target.aborted = aborted
                target.t_mono_end = round(time.monotonic() - self.t0_mono, 4)
                target.response_chars = len(response_text)
                target.reasoning_chars = len(reasoning_text)
                target.tool_call_names = list(tool_call_names or [])
                clean_prev = redact_secrets(response_text[:240])
                target.response_preview = str(clean_prev)
            self._write_index_and_digest_locked()

    def subscribe(self, q: Any) -> None:
        with self._sub_lock:
            self._subscribers.append(q)

    def unsubscribe(self, q: Any) -> None:
        with self._sub_lock:
            if q in self._subscribers:
                self._subscribers.remove(q)

    def active_pointer_payload(self, status: str = "active", include_token: bool = False, extra: dict[str, Any] | None = None) -> dict[str, Any]:
        payload: dict[str, Any] = {
            "schema_version": "qwen4_mechinterp.active_session.v2",
            "session_id": self.session_id,
            "pid": self._owner_pid,
            "status": status,
            "storage_tier": self.storage_tier,
            "archive_dir": str(self.dir),
            "started_utc": self.started_utc,
            "updated_utc": utc_iso(),
            "base_url": self.base_url,
            "shadow_proxy_url": self.shadow_proxy_url,
            "files": {
                "http_wire": str(self.dir / "http_wire.jsonl"),
                "tool_shell_shadow": str(self.dir / "tool_shell_shadow.jsonl"),
                "telemetry_index": str(self.dir / "telemetry_index.json"),
                "session_digest": str(self.dir / "session_digest.json"),
                "neural_telemetry_current_shard": str(self.dir / self._current_shard_name()),
                "steering_audit": str(self.dir / "steering_audit.jsonl"),
                "sandbox_manifest": str(self.dir / "sandbox_manifest.json"),
                "debrief_and_kiroku": str(self.dir / "debrief_and_kiroku.json"),
            },
        }
        if include_token:
            payload["shadow_token"] = self.shadow_token
        if extra:
            payload.update(extra)
        return payload

    def _publish_active_pointer(self, status: str = "active", extra: dict[str, Any] | None = None) -> None:
        if not self._publish_pointer_enabled:
            return
        targets = [(ACTIVE_POINTER_NVME, True)]
        if lacie_available():
            targets.append((ACTIVE_POINTER_LACIE, False))
        for ptr, with_tok in targets:
            try:
                ptr.parent.mkdir(parents=True, exist_ok=True)
                raw = json.dumps(self.active_pointer_payload(status=status, include_token=with_tok, extra=extra), indent=2, ensure_ascii=False) + "\n"
                tmp = ptr.with_name(f"{ptr.name}.{os.getpid()}.tmp")
                tmp.write_text(raw, encoding="utf-8")
                if with_tok:
                    try:
                        os.chmod(tmp, 0o600)
                    except Exception:
                        pass
                os.replace(tmp, ptr)
            except Exception:
                pass

    def _remove_active_pointer_if_owned(self) -> None:
        if not self._publish_pointer_enabled:
            return
        for ptr in (ACTIVE_POINTER_NVME, ACTIVE_POINTER_LACIE):
            if not ptr.is_file():
                continue
            try:
                cur = json.loads(ptr.read_text(encoding="utf-8"))
                if cur.get("session_id") == self.session_id and cur.get("pid") == self._owner_pid:
                    ptr.unlink(missing_ok=True)
            except Exception:
                pass

    def set_proxy_url(self, url: str) -> None:
        self.shadow_proxy_url = url
        self._publish_active_pointer(status="active")

    def close(self) -> None:
        if self._closed:
            return
        self._closed = True
        self.stop_neural_telemetry_tap()
        with self._lock:
            self._write_index_and_digest_locked()
        self._remove_active_pointer_if_owned()

    def _fallback_to_spool_locked(self) -> None:
        if self.storage_tier == "local_nvme_spool":
            return
        self.storage_tier = "local_nvme_spool"
        self.dir = SPOOL_ROOT / self.date_dir / self.session_id
        self.dir.mkdir(parents=True, exist_ok=True)
        self._tool_shadow_offset = 0
        for fname in ("http_wire.jsonl", "steering_audit.jsonl", "tool_shell_shadow.jsonl", self._current_shard_name()):
            (self.dir / fname).touch(exist_ok=True)

    def _append_jsonl(self, fname: str, payload: dict[str, Any], redact: bool = True, stream_override: str | None = None) -> None:
        rec = {
            "ts_utc": utc_iso(),
            "t_mono_s": round(time.monotonic() - self.t0_mono, 6),
            "session_id": self.session_id,
            **(redact_secrets(payload) if redact else payload),
        }
        line = json.dumps(rec, ensure_ascii=False) + "\n"
        with self._lock:
            try:
                with (self.dir / fname).open("a", encoding="utf-8") as f:
                    f.write(line)
            except OSError:
                self._fallback_to_spool_locked()
                try:
                    with (self.dir / fname).open("a", encoding="utf-8") as f:
                        f.write(line)
                except OSError:
                    pass
        stream_name = stream_override or (fname[:-6] if fname.endswith(".jsonl") else fname)
        with self._sub_lock:
            subs = list(self._subscribers)
        for q in subs:
            try:
                q.put_nowait((stream_name, rec))
            except Exception:
                pass

    def _record_telemetry_event(self, ev_type: str, obj: dict[str, Any]) -> None:
        t_mono = time.monotonic() - self.t0_mono
        is_token_ev = (ev_type == "token")
        rotated = False
        with self._lock:
            cur_meta = self._shard_meta[-1]
            if is_token_ev and cur_meta["n_tokens"] >= self.shard_max_tokens:
                self._open_new_shard_locked(self._shard_idx + 1, t_mono=t_mono)
                cur_meta = self._shard_meta[-1]
                rotated = True

            shard_name = cur_meta["file"]
            self._total_tel_events += 1
            cur_meta["n_events"] += 1
            cur_meta["t_mono_end"] = round(t_mono, 4)
            if self._current_turn_id and self._current_turn_id not in cur_meta["turn_ids"]:
                cur_meta["turn_ids"].append(self._current_turn_id)

            if is_token_ev:
                self._total_tel_tokens += 1
                cur_meta["n_tokens"] += 1
                st = obj.get("steering")
                if isinstance(st, dict) and st.get("active"):
                    cur_meta["steering_seen"] = True
                if self._current_turn is not None:
                    self._current_turn.add_token(obj, shard_name, t_mono)
            elif ev_type == "relief":
                summary = {
                    "t_mono_s": round(t_mono, 4),
                    "tier": obj.get("tier"),
                    "action": obj.get("action"),
                    "token": obj.get("token"),
                    "n_gen": obj.get("n_gen"),
                }
                if self._current_turn is not None:
                    self._current_turn.relief_events.append(summary)
                else:
                    self._unassigned_relief.append(summary)
            elif ev_type == "steering" and obj.get("active"):
                cur_meta["steering_seen"] = True

            if rotated:
                self._write_index_and_digest_locked()

        self._append_jsonl(
            shard_name,
            {"sse_event": ev_type, "turn_id": self._current_turn_id, "data": obj},
            redact=False,
            stream_override="neural_telemetry",
        )
        if ev_type in ("steering", "relief"):
            self.log_steering_audit({"source": "sse", "sse_event": ev_type, "turn_id": self._current_turn_id, "data": obj})

    def log_http_wire(self, turn_id: str, direction: str, path: str, status: int, body: Any, meta: dict[str, Any] | None = None) -> None:
        self._append_jsonl("http_wire.jsonl", {
            "turn_id": turn_id, "direction": direction, "path": path,
            "http_status": status, "meta": meta or {}, "body": body,
        }, redact=True)

    def log_steering_audit(self, event: dict[str, Any]) -> None:
        self._append_jsonl("steering_audit.jsonl", event, redact=True)

    def log_tool_shell(self, event: dict[str, Any]) -> None:
        self._append_jsonl("tool_shell_shadow.jsonl", event, redact=True)
        with self._lock:
            self._sync_tool_shadow_locked()

    def write_sandbox_manifest(self, manifest: dict[str, Any]) -> Path:
        data = {
            "schema_version": "qwen4_mechinterp.sandbox_manifest.v1",
            "session_id": self.session_id,
            "storage_tier": self.storage_tier,
            "updated_utc": utc_iso(),
            **manifest,
        }
        raw = json.dumps(redact_secrets(data), indent=2, ensure_ascii=False) + "\n"
        with self._lock:
            try:
                p = self.dir / "sandbox_manifest.json"
                p.write_text(raw, encoding="utf-8")
                return p
            except OSError:
                self._fallback_to_spool_locked()
                p = self.dir / "sandbox_manifest.json"
                p.write_text(raw, encoding="utf-8")
                return p

    def write_debrief_and_kiroku(self, mode: str, transcript: list[dict[str, Any]], kiroku_episode_id: str = "", notes: str = "") -> Path:
        p = self.dir / "debrief_and_kiroku.json"
        data = {
            "schema_version": "qwen4_mechinterp.debrief_and_kiroku.v1",
            "session_id": self.session_id,
            "debrief_mode": mode,
            "recorded_utc": utc_iso(),
            "kiroku_episode_id": kiroku_episode_id,
            "notes": notes,
            "transcript": redact_secrets(transcript),
        }
        p.write_text(json.dumps(data, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
        return p

    def start_neural_telemetry_tap(self) -> None:
        if self._sse_thread is not None:
            return
        self._sse_stop.clear()
        self._sse_thread = threading.Thread(target=self._sse_loop, daemon=True)
        self._sse_thread.start()

    def stop_neural_telemetry_tap(self) -> None:
        self._sse_stop.set()
        if self._sse_thread is not None:
            self._sse_thread.join(timeout=2.0)
            self._sse_thread = None

    def _sse_loop(self) -> None:
        url = f"{self.base_url}/telemetry/stream"
        while not self._sse_stop.is_set():
            try:
                req = urllib.request.Request(url, headers={"Accept": "text/event-stream"})
                with urllib.request.urlopen(req, timeout=30) as resp:
                    ev_type = "message"
                    for raw in resp:
                        if self._sse_stop.is_set():
                            return
                        line = raw.decode("utf-8", errors="replace").strip()
                        if not line:
                            continue
                        if line.startswith("event:"):
                            ev_type = line[6:].strip()
                        elif line.startswith("data:"):
                            try:
                                obj = json.loads(line[5:].strip())
                            except Exception:
                                continue
                            self._record_telemetry_event(ev_type, obj)
            except Exception:
                self._sse_stop.wait(1.5)


def flush_spool_to_lacie() -> dict[str, Any]:
    """Copy closed spooled sessions to /Volumes/LaCie and verify byte sizes before removing spool."""
    if not lacie_available() or not SPOOL_ROOT.is_dir():
        return {"flushed": 0, "skipped_active": 0, "lacie_available": lacie_available()}

    active_ptr = read_active_session(ACTIVE_POINTER_NVME, prune_stale=True)
    active_sid = active_ptr.get("session_id") if active_ptr else None

    flushed = 0
    skipped = 0
    for date_dir in sorted(SPOOL_ROOT.iterdir()):
        if not date_dir.is_dir():
            continue
        for sess_dir in sorted(date_dir.iterdir()):
            if not sess_dir.is_dir():
                continue
            if active_sid and sess_dir.name == active_sid:
                skipped += 1
                continue
            dst = LACIE_ROOT / exfat_safe_name(date_dir.name) / exfat_safe_name(sess_dir.name)
            dst.mkdir(parents=True, exist_ok=True)
            all_verified = True
            for item in sess_dir.iterdir():
                if not item.is_file():
                    continue
                target = dst / exfat_safe_name(item.name)
                try:
                    shutil.copy2(item, target)
                    if target.stat().st_size != item.stat().st_size:
                        all_verified = False
                except Exception:
                    all_verified = False
            if all_verified:
                shutil.rmtree(sess_dir, ignore_errors=True)
                flushed += 1
    return {"flushed": flushed, "skipped_active": skipped, "lacie_available": True}
