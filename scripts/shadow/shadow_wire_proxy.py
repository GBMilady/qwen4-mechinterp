#!/usr/bin/env python3
"""Layer A Shadow Wire Proxy + Live Unified Shadow Stream Joiner.

Zero-touch transparent HTTP wire tap between a sandboxed OpenCode / client and `:18440` (or `:18449`):
  - Forwards all `/v1/*`, `/telemetry*`, `/steering-*`, `/health` requests transparently.
  - Redacts all credentials/API keys and logs full `/v1/chat/completions` requests & streamed SSE
    responses (`<think>`, spoken content, `tool_calls`, timings, active steering state) into
    `<session_archive>/http_wire.jsonl`.
  - Simultaneously subscribes to `GET /telemetry/stream` -> `<session_archive>/neural_telemetry.jsonl`
    so neural telemetry + HTTP wire + shell-state shadow streams share exact synchronized UTC/monotonic
    timestamps and `turn_id`!
  - Enforces a belt-and-suspenders `tool_scope` 409 Conflict check at the proxy layer too!
"""

from __future__ import annotations

import argparse
import hashlib
import http.server
import json
import queue
import signal
import socketserver
import sys
import threading
import time
import urllib.error
import urllib.request
from pathlib import Path
from typing import Any

REPO_ROOT = Path("/Volumes/External NVMe/Development/qwen4-mechinterp")
sys.path.insert(0, str(REPO_ROOT / "scripts/shadow"))
from blackbox_archiver import BlackBoxSession, utc_iso  # noqa: E402

READONLY_PREFIXES = (
    "qwen_interocept", "kiroku_boot", "kiroku_search", "kiroku_read",
    "kiroku_timeline", "kiroku_pending", "kiroku_agents",
    "read_", "list_", "get_", "search_", "grep", "glob", "find_", "view_",
)


class ThreadedHTTPServer(socketserver.ThreadingMixIn, http.server.HTTPServer):
    daemon_threads = True
    allow_reuse_address = True


def _check_upstream_scope_conflict(upstream: str, req_body: dict[str, Any]) -> str | None:
    tools = req_body.get("tools")
    if not isinstance(tools, list) or not tools:
        return None
    try:
        st = json.loads(urllib.request.urlopen(f"{upstream}/steering-vector", timeout=2).read().decode("utf-8"))
    except Exception:
        return None
    if not st.get("active", False) or st.get("lease", {}).get("paused", False):
        return None
    scope = str(st.get("lease", {}).get("tool_scope", "read_only"))
    if scope == "none":
        return "409 Conflict (shadow proxy): active steering lease has tool_scope='none' — tools rejected."
    if scope == "read_only":
        for t in tools:
            fn = t.get("function", {}) if isinstance(t, dict) else {}
            name = str(fn.get("name") or (t.get("name") if isinstance(t, dict) else ""))
            if not any(name.startswith(p) for p in READONLY_PREFIXES):
                return f"409 Conflict (shadow proxy): active steering lease has tool_scope='read_only' — non-read-only tool '{name}' rejected."
    return None


def make_handler(upstream: str, sess: BlackBoxSession):
    turn_counter = {"n": 0}
    turn_lock = threading.Lock()

    class ShadowHandler(http.server.BaseHTTPRequestHandler):
        def log_message(self, fmt: str, *args: Any) -> None:
            pass

        def _forward(self, method: str) -> None:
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

            # Belt-and-suspenders proxy tool_scope 409 check on completions
            if method == "POST" and self.path.startswith("/v1/") and isinstance(parsed_req, dict):
                conflict = _check_upstream_scope_conflict(upstream, parsed_req)
                if conflict:
                    sess.log_steering_audit({"action": "tool_scope_conflict_409", "turn_id": turn_id, "detail": conflict})
                    err_bytes = json.dumps({"error": {"message": conflict, "type": "conflict_error", "code": 409}}).encode("utf-8")
                    self.send_response(409)
                    self.send_header("Content-Type", "application/json")
                    self.send_header("Content-Length", str(len(err_bytes)))
                    self.end_headers()
                    self.wfile.write(err_bytes)
                    return

            t0 = time.perf_counter()
            if method == "POST" and self.path.startswith("/v1/"):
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
            try:
                with urllib.request.urlopen(req, timeout=600) as resp:
                    status = resp.status
                    ctype = resp.headers.get("Content-Type", "application/json")
                    self.send_response(status)
                    self.send_header("Content-Type", ctype)
                    self.end_headers()

                    is_sse = "text/event-stream" in ctype.lower()
                    acc_chunks: list[bytes] = []
                    if is_sse:
                        for line in resp:
                            self.wfile.write(line)
                            self.wfile.flush()
                            acc_chunks.append(line)
                    else:
                        body_out = resp.read()
                        self.wfile.write(body_out)
                        acc_chunks.append(body_out)

                    if method == "POST" and self.path.startswith("/v1/"):
                        full_raw = b"".join(acc_chunks).decode("utf-8", errors="replace")
                        parsed_resp: Any = full_raw[:65536]
                        if not is_sse:
                            try:
                                parsed_resp = json.loads(full_raw)
                            except Exception:
                                pass
                        sess.log_http_wire(
                            turn_id, "response", self.path, status, parsed_resp,
                            {"elapsed_ms": round((time.perf_counter() - t0) * 1000.0, 2), "is_sse": is_sse},
                        )
            except urllib.error.HTTPError as e:
                err_b = e.read()
                self.send_response(e.code)
                self.send_header("Content-Type", e.headers.get("Content-Type", "application/json"))
                self.send_header("Content-Length", str(len(err_b)))
                self.end_headers()
                self.wfile.write(err_b)
                if method == "POST" and self.path.startswith("/v1/"):
                    sess.log_http_wire(turn_id, "error", self.path, e.code, err_b.decode("utf-8", errors="replace")[:4096])
            except Exception as e:
                err_b = json.dumps({"error": str(e)}).encode("utf-8")
                self.send_response(502)
                self.send_header("Content-Type", "application/json")
                self.send_header("Content-Length", str(len(err_b)))
                self.end_headers()
                self.wfile.write(err_b)

        def do_GET(self) -> None:
            if self.path == "/shadow/status":
                body = json.dumps(sess.active_pointer_payload(status="active"), ensure_ascii=False).encode("utf-8")
                self.send_response(200)
                self.send_header("Content-Type", "application/json")
                self.send_header("Content-Length", str(len(body)))
                self.end_headers()
                self.wfile.write(body)
                return
            if self.path == "/shadow/stream":
                self.send_response(200)
                self.send_header("Content-Type", "text/event-stream")
                self.send_header("Cache-Control", "no-cache")
                self.send_header("Connection", "keep-alive")
                self.end_headers()
                q: queue.Queue[tuple[str, dict[str, Any]]] = queue.Queue(maxsize=512)
                sess.subscribe(q)
                try:
                    init_ev = f"event: shadow_session\ndata: {json.dumps(sess.active_pointer_payload(status='active'), ensure_ascii=False)}\n\n".encode("utf-8")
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
