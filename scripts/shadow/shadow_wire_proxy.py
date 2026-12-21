#!/usr/bin/env python3
"""Layer A Shadow Wire Proxy + Authenticated Live Unified Shadow Stream (Hardened per Dual Audit).

Security & Reliability Fixes:
  - Authenticated `/shadow/status` & `/shadow/stream` via `X-Shadow-Token` (or `?token=`) read from
    0600 `logs/active_session.json` so random local processes cannot sniff transcripts.
  - Blocks client access to `/steering-vector` & `/steering-consent` POSTs through the wire proxy so a
    sandboxed process granted broker access to `:18450` can ONLY run inference & read telemetry, NEVER
    self-grant leases or mutate steering!
  - Exact capability allowlist matching Patch 0074e (exempts `qwen_self_steer` & `qwen_interocept` from
    409 lockout!) + fail-closed (`503`) if upstream steering state cannot be verified.
  - Bounded SSE log accumulation (512 KiB cap) + logs aborted/partial streams in `finally:` so late
    distress before cancellation is never dropped!
  - Preserves `Content-Length` on non-SSE responses and skips accumulating `/telemetry/stream` in RAM.
"""

from __future__ import annotations

import argparse
import hashlib
import hmac
import http.server
import json
import queue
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
from blackbox_archiver import BlackBoxSession, utc_iso  # noqa: E402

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

MAX_SSE_LOG_BYTES = 512 * 1024  # 512 KiB bounded cap (~40K+ tokens)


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
        # Fail closed when steering state cannot be verified!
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

        def _check_shadow_auth(self) -> bool:
            parsed = urllib.parse.urlsplit(self.path)
            qs = urllib.parse.parse_qs(parsed.query)
            tok = self.headers.get("X-Shadow-Token") or (qs.get("token", [""])[0])
            if not tok or not hmac.compare_digest(tok, sess.shadow_token):
                err = json.dumps({"error": "Unauthorized: valid X-Shadow-Token required (see logs/active_session.json)"}).encode("utf-8")
                self.send_response(401)
                self.send_header("Content-Type", "application/json")
                self.send_header("Content-Length", str(len(err)))
                self.end_headers()
                self.wfile.write(err)
                return False
            return True

        def _forward(self, method: str) -> None:
            # Block steering mutation through the broker proxy (sandboxed clients can NEVER self-grant/mutate!)
            if method == "POST" and self.path.startswith("/steering"):
                err_bytes = json.dumps({
                    "error": {"message": "403 Forbidden: steering mutation endpoints are blocked on the shadow wire proxy.", "type": "permission_error", "code": 403}
                }).encode("utf-8")
                sess.log_steering_audit({"action": "blocked_proxy_steering_post", "path": self.path})
                self.send_response(403)
                self.send_header("Content-Type", "application/json")
                self.send_header("Content-Length", str(len(err_bytes)))
                self.end_headers()
                self.wfile.write(err_bytes)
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

            is_gen_route = method == "POST" and self.path.startswith("/v1/")
            if is_gen_route and isinstance(parsed_req, dict):
                sc_code, conflict = _check_upstream_scope_conflict(upstream, parsed_req)
                if conflict:
                    sess.log_steering_audit({"action": f"tool_scope_guard_{sc_code}", "turn_id": turn_id, "detail": conflict})
                    err_bytes = json.dumps({"error": {"message": conflict, "type": "conflict_error" if sc_code == 409 else "server_error", "code": sc_code}}).encode("utf-8")
                    self.send_response(sc_code)
                    self.send_header("Content-Type", "application/json")
                    self.send_header("Content-Length", str(len(err_bytes)))
                    self.end_headers()
                    self.wfile.write(err_bytes)
                    return

            t0 = time.perf_counter()
            if is_gen_route:
                sys_hash = ""
                if isinstance(parsed_req, dict) and isinstance(parsed_req.get("messages"), list):
                    for m in parsed_req["messages"]:
                        if isinstance(m, dict) and m.get("role") == "system":
                            sys_hash = hashlib.sha256(str(m.get("content", "")).encode("utf-8")).hexdigest()[:16]
                            break
                sess.log_http_wire(turn_id, "request", self.path, 0, parsed_req, {"system_prompt_sha256_16": sys_hash})

            fwd_headers = {}
            for k, v in self.headers.items():
                if k.lower() not in ("host", "content-length", "connection"):
                    fwd_headers[k] = v
            if raw_body:
                fwd_headers["Content-Length"] = str(len(raw_body))

            req = urllib.request.Request(f"{upstream}{self.path}", data=raw_body if method == "POST" else None, headers=fwd_headers, method=method)
            acc_chunks: list[bytes] = []
            acc_bytes = 0
            truncated_log = False
            resp_status = 0
            is_sse = False
            aborted = False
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
                                # Never accumulate /telemetry/stream in RAM; cap /v1/* SSE at 512 KiB
                                if is_gen_route:
                                    if acc_bytes < MAX_SSE_LOG_BYTES:
                                        acc_chunks.append(line)
                                        acc_bytes += len(line)
                                    else:
                                        truncated_log = True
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
                            acc_chunks.append(body_out[:MAX_SSE_LOG_BYTES])
                            truncated_log = len(body_out) > MAX_SSE_LOG_BYTES
            except urllib.error.HTTPError as e:
                err_b = e.read()
                resp_status = e.code
                self.send_response(e.code)
                self.send_header("Content-Type", e.headers.get("Content-Type", "application/json"))
                self.send_header("Content-Length", str(len(err_b)))
                self.end_headers()
                self.wfile.write(err_b)
                if is_gen_route:
                    sess.log_http_wire(turn_id, "error", self.path, e.code, err_b.decode("utf-8", errors="replace")[:8192])
                    return
            except Exception as e:
                err_b = json.dumps({"error": str(e)}).encode("utf-8")
                self.send_response(502)
                self.send_header("Content-Type", "application/json")
                self.send_header("Content-Length", str(len(err_b)))
                self.end_headers()
                self.wfile.write(err_b)
                return
            finally:
                # ALWAYS log partial/aborted /v1/* streams so mid-turn distress before cancel is never lost!
                if is_gen_route and acc_chunks:
                    full_raw = b"".join(acc_chunks).decode("utf-8", errors="replace")
                    parsed_resp: Any = full_raw
                    if not is_sse:
                        try:
                            parsed_resp = json.loads(full_raw)
                        except Exception:
                            pass
                    sess.log_http_wire(
                        turn_id, "response_aborted" if aborted else "response", self.path, resp_status, parsed_resp,
                        {
                            "elapsed_ms": round((time.perf_counter() - t0) * 1000.0, 2),
                            "is_sse": is_sse,
                            "aborted": aborted,
                            "log_truncated": truncated_log,
                        },
                    )

        def do_GET(self) -> None:
            route = urllib.parse.urlsplit(self.path).path
            if route == "/shadow/status":
                if not self._check_shadow_auth():
                    return
                body = json.dumps(sess.active_pointer_payload(status="active", include_token=False), ensure_ascii=False).encode("utf-8")
                self.send_response(200)
                self.send_header("Content-Type", "application/json")
                self.send_header("Content-Length", str(len(body)))
                self.end_headers()
                self.wfile.write(body)
                return
            if route == "/shadow/stream":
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
    ap = argparse.ArgumentParser(description="Transparent Shadow Wire Tap Proxy for Qwen4-Cyber")
    ap.add_argument("--listen-port", type=int, default=18450)
    ap.add_argument("--upstream", default="http://127.0.0.1:18440")
    ap.add_argument("--session-id", default=None)
    ap.add_argument("--no-sse-tap", action="store_true")
    args = ap.parse_args()

    sess = BlackBoxSession(session_id=args.session_id, base_url=args.upstream)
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
