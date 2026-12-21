#!/usr/bin/env python3
"""exFAT-Safe Black-Box Session Archiver & Live Neural+Behavioral Shadow Stream for Qwen4-Cyber.

Hardened per SubQ Savant 1.4 & Claude Opus 5.5 Audits:
  - STRICT exFAT safety: ZERO colons ':' in filenames/paths, NO symlinks or hardlinks.
  - Mid-session LaCie unplug resilience: _append_jsonl transparently falls back to local NVMe spool
    without crashing or killing an in-flight HTTP request.
  - Unified secret redaction covering OpenAI/Anthropic/GitHub/HuggingFace/Slack/Google/GitLab/AWS/
    Basic Auth/PEM/plain PRIVATE KEY — while preserving non-secret telemetry keys like "token"
    (so relief tokens such as [DISARM_STEERING] are NEVER accidentally redacted!).
  - Race-free active_session.json: per-PID atomic temp file + ownership check on close() + 0600 perms
    on NVMe carrying per-session shadow_token for authenticated /shadow/{status,stream} access.
  - Safe flush_spool_to_lacie(): skips active sessions and verifies file sizes before removing spool.
"""

from __future__ import annotations

import datetime as dt
import json
import os
import re
import secrets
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


class BlackBoxSession:
    """Manages one complete exFAT-safe session directory + optional live Patch 0075b SSE tap."""

    def __init__(self, session_id: str | None = None, base_url: str = "http://127.0.0.1:18440"):
        self.date_dir = dt.datetime.now(dt.timezone.utc).strftime("%Y-%m-%d")
        raw_sid = session_id or f"qwen-{utc_exfat_stamp()}"
        self.session_id = exfat_safe_name(raw_sid)
        self.base_url = base_url.rstrip("/")
        self.t0_mono = time.monotonic()
        self.shadow_token = secrets.token_hex(24)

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

    def active_pointer_payload(self, status: str = "active", include_token: bool = False, extra: dict[str, Any] | None = None) -> dict[str, Any]:
        payload: dict[str, Any] = {
            "schema_version": "qwen4_mechinterp.active_session.v1",
            "session_id": self.session_id,
            "pid": os.getpid(),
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
        if include_token:
            payload["shadow_token"] = self.shadow_token
        if extra:
            payload.update(extra)
        return payload

    def _publish_active_pointer(self, status: str = "active", extra: dict[str, Any] | None = None) -> None:
        # On close(), NEVER clobber a newer concurrent session's pointer!
        if status == "closed" and ACTIVE_POINTER_NVME.is_file():
            try:
                cur = json.loads(ACTIVE_POINTER_NVME.read_text(encoding="utf-8"))
                if cur.get("session_id") != self.session_id:
                    return
            except Exception:
                pass

        # Write 0600 NVMe pointer (includes shadow_token for Qwen4-Scope); omit token on exFAT mirror!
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

    def set_proxy_url(self, url: str) -> None:
        self.shadow_proxy_url = url
        self._publish_active_pointer(status="active")

    def close(self) -> None:
        self.stop_neural_telemetry_tap()
        self._publish_active_pointer(status="closed", extra={"ended_utc": utc_iso()})

    def _fallback_to_spool_locked(self) -> None:
        if self.storage_tier == "local_nvme_spool":
            return
        self.storage_tier = "local_nvme_spool"
        self.dir = SPOOL_ROOT / self.date_dir / self.session_id
        self.dir.mkdir(parents=True, exist_ok=True)
        for fname in ("http_wire.jsonl", "neural_telemetry.jsonl", "steering_audit.jsonl", "tool_shell_shadow.jsonl"):
            (self.dir / fname).touch(exist_ok=True)

    def _append_jsonl(self, fname: str, payload: dict[str, Any], redact: bool = True) -> None:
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
                # Mid-session LaCie unplug resilience: seamlessly spill to NVMe spool without killing traffic!
                self._fallback_to_spool_locked()
                try:
                    with (self.dir / fname).open("a", encoding="utf-8") as f:
                        f.write(line)
                except OSError:
                    pass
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
                            self._append_jsonl("neural_telemetry.jsonl", {"sse_event": ev_type, "data": obj}, redact=False)
                            if ev_type in ("steering", "relief"):
                                self.log_steering_audit({"source": "sse", "sse_event": ev_type, "data": obj})
            except Exception:
                self._sse_stop.wait(1.5)


def flush_spool_to_lacie() -> dict[str, Any]:
    """Copy closed spooled sessions to /Volumes/LaCie and verify byte sizes before removing spool."""
    if not lacie_available() or not SPOOL_ROOT.is_dir():
        return {"flushed": 0, "skipped_active": 0, "lacie_available": lacie_available()}

    active_sid = None
    if ACTIVE_POINTER_NVME.is_file():
        try:
            ptr = json.loads(ACTIVE_POINTER_NVME.read_text(encoding="utf-8"))
            if ptr.get("status") == "active":
                active_sid = ptr.get("session_id")
        except Exception:
            pass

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
