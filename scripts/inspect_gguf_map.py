#!/usr/bin/env python3
"""Read-only GGUF header inspector for Qwen4-35B-A3B-Cyber.

Reads ONLY the small metadata KV header (~few KB) — never mmaps or loads model weights,
so it is 100% safe to run while llama-server is serving live on 36 GB UMA.
"""

from __future__ import annotations

import argparse
import json
import pathlib
import struct
import sys

DEFAULT_GGUF = "/Volumes/External NVMe/Models/Qwen4-35B-A3B-Cyber-Q4_K_M.gguf"


def read_gguf_kv(path: pathlib.Path) -> tuple[int, int, dict]:
    with path.open("rb") as f:
        magic = f.read(4)
        if magic != b"GGUF":
            raise ValueError(f"Not a GGUF file: {magic!r}")
        ver, n_tensors, n_kv = struct.unpack("<IQQ", f.read(20))

        def rstr() -> str:
            n = struct.unpack("<Q", f.read(8))[0]
            return f.read(n).decode("utf-8", errors="replace")

        scalar_fmt = {
            0: "<B", 1: "<b", 2: "<H", 3: "<h", 4: "<I", 5: "<i",
            6: "<f", 7: "<?", 10: "<Q", 11: "<q", 12: "<d",
        }
        scalar_sz = {k: struct.calcsize(v) for k, v in scalar_fmt.items()}

        def rval(t: int):
            if t in scalar_fmt:
                return struct.unpack(scalar_fmt[t], f.read(scalar_sz[t]))[0]
            if t == 8:
                return rstr()
            if t == 9:
                et, ln = struct.unpack("<IQ", f.read(12))
                if ln > 128:
                    if et == 8:
                        for _ in range(ln):
                            n = struct.unpack("<Q", f.read(8))[0]
                            f.seek(n, 1)
                    else:
                        f.seek(scalar_sz[et] * ln, 1)
                    return f"<array type={et} len={ln}>"
                return [rval(et) for _ in range(ln)]
            raise ValueError(f"Unknown GGUF value type: {t}")

        kv = {}
        for _ in range(n_kv):
            k = rstr()
            t = struct.unpack("<I", f.read(4))[0]
            v = rval(t)
            if not k.startswith("tokenizer."):
                kv[k] = v

    return ver, n_tensors, kv


def main() -> int:
    ap = argparse.ArgumentParser(description="Inspect qwen4exp GGUF layer map (read-only).")
    ap.add_argument("gguf", nargs="?", default=DEFAULT_GGUF)
    ap.add_argument("--json", action="store_true", help="Emit JSON summary")
    args = ap.parse_args()

    path = pathlib.Path(args.gguf)
    if not path.exists():
        print(f"FAIL: missing GGUF at {path}", file=sys.stderr)
        return 1

    ver, n_tensors, kv = read_gguf_kv(path)
    arch = kv.get("general.architecture", "unknown")
    n_layer = int(kv.get(f"{arch}.block_count", 0))
    n_embd = int(kv.get(f"{arch}.embedding_length", 0))
    hc = int(kv.get(f"{arch}.hyper_connection.count", 1))
    recr = kv.get(f"{arch}.attention.recurrent_layers", [])
    comp = kv.get(f"{arch}.attention.compress_ratios", [])
    ple = set(kv.get(f"{arch}.ple.layers", []))

    layers = []
    for il in range(n_layer):
        is_recr = bool(recr[il]) if il < len(recr) else False
        kind = "GDN" if is_recr else "QSA"
        layers.append({
            "layer": il,
            "kind": kind,
            "is_recr": is_recr,
            "compress_ratio": comp[il] if il < len(comp) else 0,
            "is_ple": il in ple,
        })

    summary = {
        "gguf": str(path),
        "gguf_version": ver,
        "n_tensors": n_tensors,
        "name": kv.get("general.name"),
        "architecture": arch,
        "n_layer": n_layer,
        "n_embd": n_embd,
        "hc_count": hc,
        "hc_low_rank": kv.get(f"{arch}.hyper_connection.low_rank"),
        "n_gdn": sum(1 for x in layers if x["kind"] == "GDN"),
        "n_qsa": sum(1 for x in layers if x["kind"] == "QSA"),
        "qsa_layers": [x["layer"] for x in layers if x["kind"] == "QSA"],
        "ple_layers": sorted(ple),
        "expert_count": kv.get(f"{arch}.expert_count"),
        "expert_used_count": kv.get(f"{arch}.expert_used_count"),
        "context_length": kv.get(f"{arch}.context_length"),
        "layers": layers,
    }

    if args.json:
        print(json.dumps(summary, indent=2))
        return 0

    print(f"Model: {summary['name']} ({arch}, GGUF v{ver}, {n_tensors} tensors)")
    print(f"Geometry: n_layer={n_layer} ({summary['n_gdn']} GDN + {summary['n_qsa']} QSA), "
          f"n_embd={n_embd}, hc={hc} (low_rank={summary['hc_low_rank']}), "
          f"MoE={summary['expert_count']}x top-{summary['expert_used_count']}")
    print(f"QSA layers: {summary['qsa_layers']}")
    print(f"PLE layers: {summary['ple_layers']}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
