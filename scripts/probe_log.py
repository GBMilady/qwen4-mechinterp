#!/usr/bin/env python3
"""Self-documenting mechinterp probe logger for ad-hoc API probes.

Every probe (forced-decoding memorization tests, logit probes, association
checks, etc.) appends one JSONL record per request to
logs/probes/<UTC-date>.jsonl, so empirical data about the model survives
even when the engine log doesn't capture request bodies.

Usage as a library (from other probe scripts):

    from probe_log import ProbeLog
    pl = ProbeLog("memorization-kirtaner")   # study name
    pl.add_step("frame", prompt=FRAME, n_probs=250)
    ...
    pl.finish(verdict="Aubrey Cottle is memorized; Kirtaner is a faint trace")

Usage standalone: pipe a completion response through it.

    curl -s ... | probe_log.py --study my-study --step-name my-step

Records: timestamp, study, step, endpoint, request payload, response payload
(truncated at 64 KB), and an optional verdict. One file per UTC day.
"""

import json
import sys
import time
import urllib.request
from datetime import datetime, timezone
from pathlib import Path

REPO = Path(__file__).resolve().parent.parent
PROBE_DIR = REPO / "logs" / "probes"
MAX_RESPONSE_BYTES = 64 * 1024


class ProbeLog:
    def __init__(self, study: str, endpoint: str = "http://127.0.0.1:18440"):
        self.study = study
        self.endpoint = endpoint
        self.started = datetime.now(timezone.utc).isoformat()
        self.records = []

    def add_step(self, name: str, endpoint_path: str = "/completion",
                 payload: dict | None = None, response: dict | None = None):
        rec = {
            "ts": datetime.now(timezone.utc).isoformat(),
            "study": self.study,
            "step": name,
            "endpoint": self.endpoint + endpoint_path,
            "request": payload,
            "response": response,
        }
        self.records.append(rec)
        return rec

    def finish(self, verdict: str = "", notes: str = ""):
        PROBE_DIR.mkdir(parents=True, exist_ok=True)
        path = PROBE_DIR / f"{datetime.now(timezone.utc).strftime('%Y-%m-%d')}.jsonl"
        with path.open("a") as f:
            for rec in self.records:
                f.write(json.dumps(rec, ensure_ascii=False) + "\n")
            f.write(json.dumps({
                "ts": datetime.now(timezone.utc).isoformat(),
                "study": self.study,
                "step": "__summary__",
                "started": self.started,
                "verdict": verdict,
                "notes": notes,
                "n_steps": len(self.records),
            }, ensure_ascii=False) + "\n")
        return path


def _truncate(obj):
    s = json.dumps(obj, ensure_ascii=False)
    if len(s) > MAX_RESPONSE_BYTES:
        return {"_truncated": True, "head": s[:MAX_RESPONSE_BYTES]}
    return obj


def main():
    import argparse
    ap = argparse.ArgumentParser(description="Append a probe record to logs/probes/")
    ap.add_argument("--study", required=True)
    ap.add_argument("--step", required=True)
    ap.add_argument("--endpoint", default="http://127.0.0.1:18440/completion")
    ap.add_argument("--request", help="JSON request payload (or '-' for stdin)")
    ap.add_argument("--response", help="JSON response payload (or '-' for stdin)")
    args = ap.parse_args()

    def load(x):
        if x is None:
            return None
        if x == "-":
            x = sys.stdin.read()
        return _truncate(json.loads(x))

    pl = ProbeLog(args.study, args.endpoint)
    pl.add_step(args.step, payload=load(args.request), response=load(args.response))
    path = pl.finish(verdict="(standalone record; no verdict)")
    print(f"logged -> {path}")


if __name__ == "__main__":
    main()
