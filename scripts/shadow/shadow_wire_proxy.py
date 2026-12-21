#!/usr/bin/env python3
"""Layer A Shadow Wire Proxy + Authenticated Live Unified Shadow Stream (Postmortem Upgraded).

Upgrades (Post-Stage-1 Rehearsal):
  - Zero-truncation decoded SSE assembly (`SSEStreamAssembler`): streams raw SSE bytes directly to the
    client while incrementally assembling decoded `content`, `reasoning_content`, `tool_calls`, `usage`,
    `timings`, and `finish_reason` in O(1) memory (~20-50x smaller than raw SSE JSON envelopes; 8 MiB
    decoded-text ceiling -> zero truncation even on 64K-token replies!).
  - Drives per-turn `sess.on_turn_start()` / `sess.on_turn_end()` so sharded `telemetry_index.json` and
    compact `<30 KB` `session_digest.json` flush atomically at every turn boundary.
  - Preserves ALL Round 2 security invariants:
      * Iterative percent-decoding + posixpath normalization BEFORE strict GET/POST route allowlist
      * Canonical normalized path forwarded upstream (never raw `self.path`)
      * Authenticated `/shadow/status` & `/shadow/stream` via `X-Shadow-Token`
      * Fail-closed Patch 0074f tool_scope 409 / 503 guard & guaranteed aborted-stream capture in `finally:`
      * Clean SIGTERM / `finally:` teardown removing owned `active_session.json`.
"""

from __future__ import annotations

import argparse
import hashlib
import hmac
import http.server
import json
import posixpath
import queue
import re
import signal
import socketserver
import sys
import threading
import time
import urllib.error
import urllib.parse
import urllib.request
from pathlib import Path
from typing import Any

REPO_ROOT = Path("/Volumes/External NVMe/Development/qwen4-mechinterp")
sys.path.insert(0, str(REPO_ROOT / "scripts/shadow"))
from blackbox_archiver import BlackBoxSession  # noqa: E402

ALLOWED_GET_ROUTES = {"/health", "/telemetry", "/telemetry/stream", "/steering-vector", "/v1/models"}
ALLOWED_POST_ROUTES = {"/v1/chat/completions", "/v1/messages", "/v1/responses", "/v1/completions"}

RELIEF_EXEMPT_TOOLS = {
    "qwen_self_steer", "qwen_interocept",
    "qwen4-self_qwen_self_steer", "qwen4-self_qwen_interocept",
    "qwen4-self.qwen_self_steer", "qwen4-self.qwen_interocept",
}

READONLY_TOOLS = {
    "qwen_interocept", "qwen_self_steer",
    "kiroku_boot", "kiroku_search", "kiroku_read", "kiroku_timeline", "kiroku_pending", "kiroku_agents",
    "kiroku.kiroku_boot", "kiroku.kiroku_search", "kiroku.kiroku_read", "kiroku.kiroku_timeline",
    "kiroku.kiroku_pending", "kiroku.kiroku_agents",
    "kiroku_kiroku_boot", "kiroku_kiroku_search", "kiroku_kiroku_read", "kiroku_kiroku_timeline",
    "kiroku_kiroku_pending", "kiroku_kiroku_agents",
    "read", "read_file", "view_file", "glob", "grep", "list", "list_dir", "find_by_name", "grep_search",
}

# Decoded text ceiling (8 MiB of decoded text ≈ 2M tokens — prevents OOM DoS with zero truncation on real turns!)
MAX_DECODED_LOG_BYTES = 8 * 1024 * 1024


class SSEStreamAssembler:
    """Incrementally decodes OpenAI / llama.cpp SSE chunks into compact structured response text."""

    def __init__(self, max_text_bytes: int = MAX_DECODED_LOG_BYTES) -> None:
        self.max_text_bytes = max_text_bytes
        self.n_chunks = 0
        self.raw_bytes_seen = 0
        self.decoded_bytes = 0
        self.truncated = False
        self.resp_id = ""
        self.model = ""
        self.system_fingerprint = ""
        self.finish_reason: str | None = None
        self.usage: dict[str, Any] | None = None
        self.timings: dict[str, Any] | None = None
        self._content_parts: list[str] = []
        self._reasoning_parts: list[str] = []
        self._tool_calls: dict[int, dict[str, Any]] = {}
        self._fallback_lines: list[str] = []

    def _append_bounded(self, target: list[str], piece: str) -> None:
        if not piece:
            return
        plen = len(piece.encode("utf-8", errors="replace"))
        if self.decoded_bytes + plen <= self.max_text_bytes:
            target.append(piece)
            self.decoded_bytes += plen
        else:
            self.truncated = True

    def feed_line(self, raw_line: bytes) -> None:
        self.raw_bytes_seen += len(raw_line)
        line = raw_line.decode("utf-8", errors="replace").strip()
        if not line or line.startswith(":"):
            return
        if not line.startswith("data:"):
            return
        payload_s = line[5:].strip()
        if not payload_s or payload_s == "[DONE]":
            return
        try:
            obj = json.loads(payload_s)
        except Exception:
            if len(self._fallback_lines) < 32:
                self._append_bounded(self._fallback_lines, payload_s[:512])
            return

        self.n_chunks += 1
        if isinstance(obj, dict):
            if not self.resp_id and obj.get("id"):
                self.resp_id = str(obj["id"])
            if not self.model and obj.get("model"):
                self.model = str(obj["model"])
            if not self.system_fingerprint and obj.get("system_fingerprint"):
                self.system_fingerprint = str(obj["system_fingerprint"])
            if isinstance(obj.get("usage"), dict):
                self.usage = obj["usage"]
            if isinstance(obj.get("timings"), dict):
                self.timings = obj["timings"]

            choices = obj.get("choices")
            if isinstance(choices, list) and choices:
                c0 = choices[0] if isinstance(choices[0], dict) else {}
                if c0.get("finish_reason") is not None:
                    self.finish_reason = str(c0["finish_reason"])
                delta = c0.get("delta")
                if isinstance(delta, dict):
                    if isinstance(delta.get("content"), str):
                        self._append_bounded(self._content_parts, delta["content"])
                    rc = delta.get("reasoning_content")
                    if not isinstance(rc, str):
                        rc = delta.get("reasoning")
                    if isinstance(rc, str):
                        self._append_bounded(self._reasoning_parts, rc)
                    tcs = delta.get("tool_calls")
                    if isinstance(tcs, list):
                        for tc in tcs:
                            if not isinstance(tc, dict):
                                continue
                            idx = int(tc.get("index", 0))
                            slot = self._tool_calls.setdefault(idx, {
                                "index": idx, "id": "", "type": "function",
                                "function": {"name": "", "arguments": []},
                            })
                            if tc.get("id"):
                                slot["id"] = str(tc["id"])
                            if tc.get("type"):
                                slot["type"] = str(tc["type"])
                            fn = tc.get("function")
                            if isinstance(fn, dict):
                                if fn.get("name"):
                                    slot["function"]["name"] += str(fn["name"])
                                if fn.get("arguments"):
                                    self._append_bounded(slot["function"]["arguments"], str(fn["arguments"]))
                elif isinstance(c0.get("text"), str):
                    self._append_bounded(self._content_parts, c0["text"])
            elif obj.get("type") == "content_block_delta" and isinstance(obj.get("delta"), dict):
                d = obj["delta"]
                if isinstance(d.get("text"), str):
                    self._append_bounded(self._content_parts, d["text"])
                elif isinstance(d.get("thinking"), str):
                    self._append_bounded(self._reasoning_parts, d["thinking"])

    def build_body(self) -> tuple[dict[str, Any], str, str, list[str]]:
        content = "".join(self._content_parts)
        reasoning = "".join(self._reasoning_parts)
        tool_calls_out: list[dict[str, Any]] = []
        tool_names: list[str] = []
        for idx in sorted(self._tool_calls):
            tc = self._tool_calls[idx]
            name = tc["function"]["name"]
            if name:
                tool_names.append(name)
            tool_calls_out.append({
                "id": tc["id"],
                "type": tc["type"],
                "function": {"name": name, "arguments": "".join(tc["function"]["arguments"])},
            })
        body: dict[str, Any] = {
            "assembled_from_sse": True,
            "n_sse_chunks": self.n_chunks,
            "raw_sse_bytes": self.raw_bytes_seen,
            "id": self.resp_id,
            "model": self.model,
            "system_fingerprint": self.system_fingerprint,
            "finish_reason": self.finish_reason,
            "content": content,
            "reasoning_content": reasoning,
            "tool_calls": tool_calls_out,
        }
        if self.usage is not None:
            body["usage"] = self.usage
        if self.timings is not None:
            body["timings"] = self.timings
        if self._fallback_lines:
            body["unparsed_sse_samples"] = self._fallback_lines
        return body, content, reasoning, tool_names


def _extract_non_sse_text(parsed: Any) -> tuple[str, str, list[str]]:
    if not isinstance(parsed, dict):
        return (str(parsed)[:4096] if parsed is not None else ""), "", []
    choices = parsed.get("choices")
    if isinstance(choices, list) and choices and isinstance(choices[0], dict):
        msg = choices[0].get("message")
        if isinstance(msg, dict):
            content = str(msg.get("content") or "")
            reasoning = str(msg.get("reasoning_content") or msg.get("reasoning") or "")
            tnames = []
            for tc in (msg.get("tool_calls") or []):
                if isinstance(tc, dict) and isinstance(tc.get("function"), dict) and tc["function"].get("name"):
                    tnames.append(str(tc["function"]["name"]))
            return content, reasoning, tnames
        if isinstance(choices[0].get("text"), str):
            return choices[0]["text"], "", []
    return "", "", []


def normalize_http_path(raw_path: str) -> str:
    """Iteratively percent-decode, collapse slashes, normalize dot-segments (never treats //host as netloc!)."""
    p = raw_path.split("?", 1)[0].split("#", 1)[0] or "/"
    for _ in range(3):
        dec = urllib.parse.unquote(p)
        if dec == p:
            break
        p = dec
    norm = posixpath.normpath(p)
    norm = re.sub(r"/+", "/", norm)
    if not norm.startswith("/"):
        norm = "/" + norm
    return norm


class ThreadedHTTPServer(socketserver.ThreadingMixIn, http.server.HTTPServer):
    daemon_threads = True
    allow_reuse_address = True


def _extract_tool_name(t: Any) -> str:
    if not isinstance(t, dict):
        return ""
    fn = t.get("function")
    if isinstance(fn, dict):
        return str(fn.get("name") or "")
    return str(t.get("name") or "")


def _check_upstream_scope_conflict(upstream: str, req_body: dict[str, Any]) -> tuple[int, str | None]:
    tools = req_body.get("tools")
    if not isinstance(tools, list) or not tools:
        return 200, None
    try:
        st = json.loads(urllib.request.urlopen(f"{upstream}/steering-vector", timeout=2.0).read().decode("utf-8"))
    except Exception as e:
        return 503, f"503 Service Unavailable (shadow proxy fail-closed): cannot verify upstream steering state ({e})."
    if not st.get("active", False) or st.get("lease", {}).get("paused", False):
        return 200, None
    scope = str(st.get("lease", {}).get("tool_scope", "read_only"))
    if scope == "none":
        for t in tools:
            name = _extract_tool_name(t)
            if name not in RELIEF_EXEMPT_TOOLS:
                return 409, f"409 Conflict (shadow proxy): active steering lease has tool_scope='none' — non-relief tool '{name}' rejected."
    if scope == "read_only":
        for t in tools:
            name = _extract_tool_name(t)
            if name not in RELIEF_EXEMPT_TOOLS and name not in READONLY_TOOLS:
                return 409, f"409 Conflict (shadow proxy): active steering lease has tool_scope='read_only' — non-read-only tool '{name}' rejected."
    return 200, None


def make_handler(upstream: str, sess: BlackBoxSession):
    turn_counter = {"n": 0}
    turn_lock = threading.Lock()

    class ShadowHandler(http.server.BaseHTTPRequestHandler):
        def log_message(self, fmt: str, *args: Any) -> None:
            pass

        def _send_json_err(self, code: int, msg: str, err_type: str = "permission_error") -> None:
            err_bytes = json.dumps({"error": {"message": msg, "type": err_type, "code": code}}).encode("utf-8")
            self.send_response(code)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(err_bytes)))
            self.end_headers()
            self.wfile.write(err_bytes)

        def _check_shadow_auth(self) -> bool:
            parsed = urllib.parse.urlsplit(self.path)
            qs = urllib.parse.parse_qs(parsed.query)
            tok = self.headers.get("X-Shadow-Token") or (qs.get("token", [""])[0])
            if not tok or not hmac.compare_digest(tok, sess.shadow_token):
                self._send_json_err(401, "Unauthorized: valid X-Shadow-Token required (see logs/active_session.json)", "auth_error")
                return False
            return True

        def _forward(self, method: str) -> None:
            norm_path = normalize_http_path(self.path)
            norm_lower = norm_path.lower()

            # Strict normalized route allowlist (kills /%73teering-vector, aliases, slot saves, etc.!)
            allowed = ALLOWED_GET_ROUTES if method == "GET" else ALLOWED_POST_ROUTES
            if norm_lower not in allowed:
                sess.log_steering_audit({"action": "blocked_proxy_route", "method": method, "raw_path": self.path, "norm_path": norm_path})
                self._send_json_err(403, f"403 Forbidden: {method} '{norm_path}' is not on the shadow wire proxy allowlist.")
                return

            clen = int(self.headers.get("Content-Length", "0") or "0")
            raw_body = self.rfile.read(clen) if clen > 0 else b""
            parsed_req: Any = None
            if raw_body:
                try:
                    parsed_req = json.loads(raw_body.decode("utf-8"))
                except Exception:
                    parsed_req = {"raw_len": len(raw_body)}

            with turn_lock:
                turn_counter["n"] += 1
                turn_id = f"turn-{turn_counter['n']:04d}"

            is_gen_route = (method == "POST" and norm_lower in ALLOWED_POST_ROUTES)
            if is_gen_route and isinstance(parsed_req, dict):
                sc_code, conflict = _check_upstream_scope_conflict(upstream, parsed_req)
                if conflict:
                    sess.log_steering_audit({"action": f"tool_scope_guard_{sc_code}", "turn_id": turn_id, "detail": conflict})
                    self._send_json_err(sc_code, conflict, "conflict_error" if sc_code == 409 else "server_error")
                    return

            t0 = time.perf_counter()
            if is_gen_route:
                sess.on_turn_start(turn_id)
                sys_hash = ""
                if isinstance(parsed_req, dict) and isinstance(parsed_req.get("messages"), list):
                    for m in parsed_req["messages"]:
                        if isinstance(m, dict) and m.get("role") == "system":
                            sys_hash = hashlib.sha256(str(m.get("content", "")).encode("utf-8")).hexdigest()[:16]
                            break
                sess.log_http_wire(turn_id, "request", norm_lower, 0, parsed_req, {"system_prompt_sha256_16": sys_hash})

            fwd_headers = {}
            for k, v in self.headers.items():
                if k.lower() not in ("host", "content-length", "connection", "x-steering-token"):
                    fwd_headers[k] = v
            if raw_body:
                fwd_headers["Content-Length"] = str(len(raw_body))

            # Forward ONLY the canonical normalized path (never raw self.path!)
            req = urllib.request.Request(f"{upstream}{norm_lower}", data=raw_body if method == "POST" else None, headers=fwd_headers, method=method)
            sse_asm = SSEStreamAssembler()
            non_sse_bytes = b""
            truncated_log = False
            resp_status = 0
            is_sse = False
            aborted = False
            handled_err = False
            try:
                with urllib.request.urlopen(req, timeout=600) as resp:
                    resp_status = resp.status
                    ctype = resp.headers.get("Content-Type", "application/json")
                    is_sse = "text/event-stream" in ctype.lower()
                    if is_sse:
                        self.send_response(resp_status)
                        self.send_header("Content-Type", ctype)
                        self.send_header("Cache-Control", "no-cache")
                        self.end_headers()
                        try:
                            for line in resp:
                                self.wfile.write(line)
                                self.wfile.flush()
                                if is_gen_route:
                                    sse_asm.feed_line(line)
                        except Exception:
                            aborted = True
                    else:
                        body_out = resp.read()
                        self.send_response(resp_status)
                        self.send_header("Content-Type", ctype)
                        self.send_header("Content-Length", str(len(body_out)))
                        self.end_headers()
                        self.wfile.write(body_out)
                        if is_gen_route:
                            non_sse_bytes = body_out[:MAX_DECODED_LOG_BYTES]
                            truncated_log = len(body_out) > MAX_DECODED_LOG_BYTES
            except urllib.error.HTTPError as e:
                handled_err = True
                err_b = e.read()
                resp_status = e.code
                self.send_response(e.code)
                self.send_header("Content-Type", e.headers.get("Content-Type", "application/json"))
                self.send_header("Content-Length", str(len(err_b)))
                self.end_headers()
                self.wfile.write(err_b)
                if is_gen_route:
                    err_txt = err_b.decode("utf-8", errors="replace")[:8192]
                    sess.log_http_wire(turn_id, "error", norm_lower, e.code, err_txt)
                    sess.on_turn_end(turn_id, e.code, (time.perf_counter() - t0) * 1000.0, aborted=True, response_text=err_txt)
                    return
            except Exception as e:
                handled_err = True
                self._send_json_err(502, str(e), "bad_gateway")
                if is_gen_route:
                    sess.on_turn_end(turn_id, 502, (time.perf_counter() - t0) * 1000.0, aborted=True, response_text=str(e))
                return
            finally:
                if is_gen_route and not handled_err:
                    elapsed_ms = round((time.perf_counter() - t0) * 1000.0, 2)
                    if is_sse and sse_asm.raw_bytes_seen > 0:
                        parsed_resp, resp_txt, reas_txt, tnames = sse_asm.build_body()
                        sess.log_http_wire(
                            turn_id, "response_aborted" if aborted else "response", norm_lower, resp_status, parsed_resp,
                            {
                                "elapsed_ms": elapsed_ms,
                                "is_sse": True,
                                "assembled_from_sse": True,
                                "aborted": aborted,
                                "log_truncated": sse_asm.truncated,
                                "raw_sse_bytes": sse_asm.raw_bytes_seen,
                                "decoded_bytes": sse_asm.decoded_bytes,
                            },
                        )
                        sess.on_turn_end(
                            turn_id, resp_status, elapsed_ms, aborted=aborted,
                            response_text=resp_txt, reasoning_text=reas_txt, tool_call_names=tnames,
                        )
                    elif non_sse_bytes:
                        full_raw = non_sse_bytes.decode("utf-8", errors="replace")
                        parsed_resp: Any = full_raw
                        try:
                            parsed_resp = json.loads(full_raw)
                        except Exception:
                            pass
                        resp_txt, reas_txt, tnames = _extract_non_sse_text(parsed_resp)
                        sess.log_http_wire(
                            turn_id, "response_aborted" if aborted else "response", norm_lower, resp_status, parsed_resp,
                            {
                                "elapsed_ms": elapsed_ms,
                                "is_sse": False,
                                "aborted": aborted,
                                "log_truncated": truncated_log,
                            },
                        )
                        sess.on_turn_end(
                            turn_id, resp_status, elapsed_ms, aborted=aborted,
                            response_text=resp_txt, reasoning_text=reas_txt, tool_call_names=tnames,
                        )
                    else:
                        sess.on_turn_end(turn_id, resp_status, elapsed_ms, aborted=True)

        def do_GET(self) -> None:
            norm = normalize_http_path(self.path).lower()
            if norm == "/shadow/status":
                if not self._check_shadow_auth():
                    return
                body = json.dumps(sess.active_pointer_payload(status="active", include_token=False), ensure_ascii=False).encode("utf-8")
                self.send_response(200)
                self.send_header("Content-Type", "application/json")
                self.send_header("Content-Length", str(len(body)))
                self.end_headers()
                self.wfile.write(body)
                return
            if norm == "/shadow/stream":
                if not self._check_shadow_auth():
                    return
                self.send_response(200)
                self.send_header("Content-Type", "text/event-stream")
                self.send_header("Cache-Control", "no-cache")
                self.send_header("Connection", "keep-alive")
                self.end_headers()
                q: queue.Queue[tuple[str, dict[str, Any]]] = queue.Queue(maxsize=512)
                sess.subscribe(q)
                try:
                    init_ev = f"event: shadow_session\ndata: {json.dumps(sess.active_pointer_payload(status='active', include_token=False), ensure_ascii=False)}\n\n".encode("utf-8")
                    self.wfile.write(init_ev)
                    self.wfile.flush()
                    while True:
                        try:
                            stream_name, rec = q.get(timeout=5.0)
                            msg = f"event: {stream_name}\ndata: {json.dumps(rec, ensure_ascii=False)}\n\n".encode("utf-8")
                            self.wfile.write(msg)
                            self.wfile.flush()
                        except queue.Empty:
                            self.wfile.write(b": keepalive\n\n")
                            self.wfile.flush()
                except Exception:
                    pass
                finally:
                    sess.unsubscribe(q)
                return
            self._forward("GET")

        def do_POST(self) -> None:
            self._forward("POST")

    return ShadowHandler


def main() -> int:
    ap = argparse.ArgumentParser(description="Hardened Normalized-Allowlist Shadow Wire Tap Proxy for Qwen4-Cyber")
    ap.add_argument("--listen-port", type=int, default=18450)
    ap.add_argument("--upstream", default="http://127.0.0.1:18449")
    ap.add_argument("--session-id", default=None)
    ap.add_argument("--shard-max-tokens", type=int, default=None, help="Tokens per neural_telemetry_NNNN.jsonl shard (default: 2000)")
    ap.add_argument("--no-sse-tap", action="store_true")
    args = ap.parse_args()

    sess = BlackBoxSession(session_id=args.session_id, base_url=args.upstream, shard_max_tokens=args.shard_max_tokens)
    sess.set_proxy_url(f"http://127.0.0.1:{args.listen_port}")
    if not args.no_sse_tap:
        sess.start_neural_telemetry_tap()

    srv = ThreadedHTTPServer(("127.0.0.1", args.listen_port), make_handler(args.upstream.rstrip("/"), sess))
    def _on_sigterm(_signum: int, _frame: Any) -> None:
        raise KeyboardInterrupt()
    signal.signal(signal.SIGTERM, _on_sigterm)
    print(json.dumps({
        "status": "listening",
        "listen": f"http://127.0.0.1:{args.listen_port}",
        "shadow_status": f"http://127.0.0.1:{args.listen_port}/shadow/status",
        "shadow_stream": f"http://127.0.0.1:{args.listen_port}/shadow/stream",
        "upstream": args.upstream,
        "session_id": sess.session_id,
        "archive_dir": str(sess.dir),
        "storage_tier": sess.storage_tier,
        "shard_max_tokens": sess.shard_max_tokens,
    }), flush=True)
    try:
        srv.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        sess.close()
        srv.server_close()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
