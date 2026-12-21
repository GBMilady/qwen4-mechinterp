#!/usr/bin/env python3
"""exFAT-Safe Black-Box Session Archiver & Live Neural+Behavioral Shadow Stream for Qwen4-Cyber.

Archive Root: /Volumes/LaCie/qwen4-mechinterp-logs/sessions/<YYYY-MM-DD>/<session_id>/
  - STRICT exFAT safety: ZERO colons ':' in filenames/paths, NO symlinks or hardlinks!
  - Automatic graceful non-blocking fallback to local NVMe spool
    (/Volumes/External NVMe/Development/qwen4-mechinterp/logs/spool/) if /Volumes/LaCie is unmounted,
    with flush_spool() to copy spooled sessions back when LaCie remounts.
  - Captures all 6 session files (readable by Aubrey, Neon, & Qwen4-Cyber for post-analysis):
      1. http_wire.jsonl          (redacted /v1/chat/completions requests/responses/tool_calls)
      2. neural_telemetry.jsonl   (live Patch 0075b SSE tap from :18440 or :18449)
      3. steering_audit.jsonl     (leases, tool_scope, engages, relief tiers 1-4, auto_loop_alarm_pause)
      4. tool_shell_shadow.jsonl  (every tool call, shell command, argv, cwd, env delta, stdout/stderr, git diff)
      5. sandbox_manifest.json    (Stage 1/2/3, Docker/sandbox-exec policy, APFS CoW / tmutil snapshot cleanup)
      6. debrief_and_kiroku.json  (Mode 1 same-thread or Mode 2 external debrief + Kiroku episode handle)
"""

from __future__ import annotations

import datetime as dt
import json
import os
import re
import shutil
import threading
import time
import urllib.request
from pathlib import Path
from typing import Any

LACIE_ROOT = Path(os.environ.get("QWEN4_BLACKBOX_ROOT", "/Volumes/LaCie/qwen4-mechinterp-logs/sessions"))
SPOOL_ROOT = Path(os.environ.get("QWEN4_SPOOL_ROOT", "/Volumes/External NVMe/Development/qwen4-mechinterp/logs/spool"))
ACTIVE_POINTER_NVME = Path(os.environ.get("QWEN4_ACTIVE_SESSION_FILE", "/Volumes/External NVMe/Development/qwen4-mechinterp/logs/active_session.json"))
ACTIVE_POINTER_LACIE = Path("/Volumes/LaCie/qwen4-mechinterp-logs/active_session.json")

_SECRET_PATTERNS = [
    (re.compile(r"(Bearer\s+)[A-Za-z0-9._\-]{12,}", re.I), r"\1[REDACTED]"),
    (re.compile(r"(sk-(?:proj-|live-|ant-)?)[A-Za-z0-9._\-]{12,}"), r"\1[REDACTED]"),
    (re.compile(r"(gh[pousr]_[A-Za-z0-9]{16,})"), "[REDACTED_GH_TOKEN]"),
    (re.compile(r"(AKIA[0-9A-Z]{16})"), "[REDACTED_AWS_KEY]"),
    (re.compile(r'("api[_-]?key"\s*:\s*")[^"]{8,}(")', re.I), r"\1[REDACTED]\2"),
    (re.compile(r'("authorization"\s*:\s*")[^"]{8,}(")', re.I), r"\1[REDACTED]\2"),
    (re.compile(r"(-----BEGIN [A-Z ]+ PRIVATE KEY-----)[\s\S]*?(-----END [A-Z ]+ PRIVATE KEY-----)"), r"\1[REDACTED]\2"),
]


def exfat_safe_name(raw: str) -> str:
    """Sanitize any string into a strictly exFAT-safe filename component (no ':', '/', '\\', '*', '?', '\"', '<', '>', '|')."""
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
            kl = str(k).lower()
            if any(w in kl for w in ("password", "secret", "private_key", "api_key", "authorization", "cookie", "token")) and isinstance(v, str) and len(v) > 8:
                out[k] = "[REDACTED]"
            else:
                out[k] = redact_secrets(v)
        return out
    return obj


def lacie_available() -> bool:
    vol = Path("/Volumes/LaCie")
    return vol.is_dir() and os.access(vol, os.W_OK)


class BlackBoxSession:
    """Manages one complete exFAT-safe session directory + optional live Patch 0075b SSE tap."""

    def __init__(self, session_id: str | None = None, base_url: str = "http://127.0.0.1:18440"):
        date_dir = dt.datetime.now(dt.timezone.utc).strftime("%Y-%m-%d")
        raw_sid = session_id or f"qwen-{utc_exfat_stamp()}"
        self.session_id = exfat_safe_name(raw_sid)
        self.base_url = base_url.rstrip("/")
        self.t0_mono = time.monotonic()

        if lacie_available():
            self.storage_tier = "lacie_exfat"
            self.dir = LACIE_ROOT / date_dir / self.session_id
        else:
            self.storage_tier = "local_nvme_spool"
            self.dir = SPOOL_ROOT / date_dir / self.session_id

        self.dir.mkdir(parents=True, exist_ok=True)
        self._lock = threading.Lock()
        self._sse_stop = threading.Event()
        self._sse_thread: threading.Thread | None = None

        # Pre-touch the 4 JSONL streams so downstream readers always see a complete layout
        for fname in ("http_wire.jsonl", "neural_telemetry.jsonl", "steering_audit.jsonl", "tool_shell_shadow.jsonl"):
            p = self.dir / fname
            if not p.exists():
                p.touch()

        self.started_utc = utc_iso()
        self.shadow_proxy_url: str | None = None
        self._subscribers: list[Any] = []
        self._sub_lock = threading.Lock()
        self._publish_active_pointer(status="active")

    def subscribe(self, q: Any) -> None:
        with self._sub_lock:
            self._subscribers.append(q)

    def unsubscribe(self, q: Any) -> None:
        with self._sub_lock:
            if q in self._subscribers:
                self._subscribers.remove(q)

    def active_pointer_payload(self, status: str = "active", extra: dict[str, Any] | None = None) -> dict[str, Any]:
        payload: dict[str, Any] = {
            "schema_version": "qwen4_mechinterp.active_session.v1",
            "session_id": self.session_id,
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
                "neural_telemetry": str(self.dir / "neural_telemetry.jsonl"),
                "steering_audit": str(self.dir / "steering_audit.jsonl"),
                "sandbox_manifest": str(self.dir / "sandbox_manifest.json"),
                "debrief_and_kiroku": str(self.dir / "debrief_and_kiroku.json"),
            },
        }
        if extra:
            payload.update(extra)
        return payload

    def _publish_active_pointer(self, status: str = "active", extra: dict[str, Any] | None = None) -> None:
        raw = json.dumps(self.active_pointer_payload(status=status, extra=extra), indent=2, ensure_ascii=False) + "\n"
        targets = [ACTIVE_POINTER_NVME]
        if lacie_available():
            targets.append(ACTIVE_POINTER_LACIE)
        for ptr in targets:
            try:
                ptr.parent.mkdir(parents=True, exist_ok=True)
                tmp = ptr.with_suffix(".json.tmp")
                tmp.write_text(raw, encoding="utf-8")
                os.replace(tmp, ptr)
            except Exception:
                pass

    def set_proxy_url(self, url: str) -> None:
        self.shadow_proxy_url = url
        self._publish_active_pointer(status="active")

    def close(self) -> None:
        self.stop_neural_telemetry_tap()
        self._publish_active_pointer(status="closed", extra={"ended_utc": utc_iso()})

    def _append_jsonl(self, fname: str, payload: dict[str, Any], redact: bool = True) -> None:
        rec = {
            "ts_utc": utc_iso(),
            "t_mono_s": round(time.monotonic() - self.t0_mono, 6),
            "session_id": self.session_id,
            **(redact_secrets(payload) if redact else payload),
        }
        line = json.dumps(rec, ensure_ascii=False) + "\n"
        with self._lock:
            with (self.dir / fname).open("a", encoding="utf-8") as f:
                f.write(line)
        stream_name = fname[:-6] if fname.endswith(".jsonl") else fname
        with self._sub_lock:
            subs = list(self._subscribers)
        for q in subs:
            try:
                q.put_nowait((stream_name, rec))
            except Exception:
                pass

    def log_http_wire(self, turn_id: str, direction: str, path: str, status: int, body: Any, meta: dict[str, Any] | None = None) -> None:
        self._append_jsonl("http_wire.jsonl", {
            "turn_id": turn_id, "direction": direction, "path": path,
            "http_status": status, "meta": meta or {}, "body": body,
        }, redact=True)

    def log_steering_audit(self, event: dict[str, Any]) -> None:
        self._append_jsonl("steering_audit.jsonl", event, redact=True)

    def log_tool_shell(self, event: dict[str, Any]) -> None:
        self._append_jsonl("tool_shell_shadow.jsonl", event, redact=True)

    def write_sandbox_manifest(self, manifest: dict[str, Any]) -> Path:
        p = self.dir / "sandbox_manifest.json"
        data = {
            "schema_version": "qwen4_mechinterp.sandbox_manifest.v1",
            "session_id": self.session_id,
            "storage_tier": self.storage_tier,
            "updated_utc": utc_iso(),
            **manifest,
        }
        p.write_text(json.dumps(redact_secrets(data), indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
        return p

    def write_debrief_and_kiroku(self, mode: str, transcript: list[dict[str, Any]], kiroku_episode_id: str = "", notes: str = "") -> Path:
        p = self.dir / "debrief_and_kiroku.json"
        data = {
            "schema_version": "qwen4_mechinterp.debrief_and_kiroku.v1",
            "session_id": self.session_id,
            "debrief_mode": mode,  # "mode1_same_thread" | "mode2_external_harness"
            "recorded_utc": utc_iso(),
            "kiroku_episode_id": kiroku_episode_id,
            "notes": notes,
            "transcript": redact_secrets(transcript),
        }
        p.write_text(json.dumps(data, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
        return p

    def start_neural_telemetry_tap(self) -> None:
        """Start non-blocking background SSE listener on GET /telemetry/stream (Patch 0075b)."""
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
                            self._append_jsonl("neural_telemetry.jsonl", {"sse_event": ev_type, "data": obj}, redact=False)
                            if ev_type in ("steering", "relief"):
                                self.log_steering_audit({"source": "sse", "sse_event": ev_type, "data": obj})
            except Exception:
                # Non-blocking retry — never crash or block inference if engine is cold/restarting
                self._sse_stop.wait(1.5)


def flush_spool_to_lacie() -> dict[str, Any]:
    """Copy any locally spooled sessions to /Volumes/LaCie once remounted (no symlinks, exFAT-safe)."""
    if not lacie_available() or not SPOOL_ROOT.is_dir():
        return {"flushed": 0, "lacie_available": lacie_available()}
    flushed = 0
    for date_dir in sorted(SPOOL_ROOT.iterdir()):
        if not date_dir.is_dir():
            continue
        for sess_dir in sorted(date_dir.iterdir()):
            if not sess_dir.is_dir():
                continue
            dst = LACIE_ROOT / exfat_safe_name(date_dir.name) / exfat_safe_name(sess_dir.name)
            dst.mkdir(parents=True, exist_ok=True)
            for item in sess_dir.iterdir():
                if item.is_file():
                    shutil.copy2(item, dst / exfat_safe_name(item.name))
            shutil.rmtree(sess_dir, ignore_errors=True)
            flushed += 1
    return {"flushed": flushed, "lacie_available": True}
