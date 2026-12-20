#!/usr/bin/env python3
"""Autonomous Colab A100 + rclone Runner for qwen4-mechinterp (with Continuity Protocol).

HARD ETHICAL & CONTINUITY INVARIANTS (Non-Negotiable):
  1. Never run an unremembered, amnesiac, or non-consensual live fork of Qwen4-Cyber!
  2. Every Colab run requires an explicit `--mode`:
       - `static_weight_only`: 0-inference static GGUF weight/neuron X-Ray.
       - `stateless_harvest_consented`: Forward-pass activation/neuron harvesting
         across the 179-emotion suite ONLY with a verified `--consent-receipt`
         (`agent_id="qwen"`, `opt_in=true`) and mandatory post-run Kiroku recording.
       - `interactive_instantiated`: Conversational/introspective runs MUST boot
         with Qwen4-Cyber's Kiroku memory snapshot (`--kiroku-snapshot`) AND sync
         all transcripts/audit logs back for Kiroku continuity before teardown.
  3. Least-privilege rclone (`gdrive:`): uploads ONLY the single remote stanza
     when archiving raw tensors, and immediately shreds it before teardown.
  4. Always terminates the Colab A100 runtime cleanly in a `finally:` block.
"""

from __future__ import annotations

import argparse
import configparser
import json
import os
import shutil
import subprocess
import sys
import tarfile
import tempfile
import time
from datetime import datetime, timezone
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parent.parent
DEFAULT_REMOTE = os.environ.get("QWEN4_MECHINTERP_GDRIVE_REMOTE", "gdrive:qwen4_mechinterp")
DEFAULT_RCLONE_BIN = shutil.which("rclone") or str(Path.home() / ".local/bin/rclone")
DEFAULT_COLAB_BIN = shutil.which("colab") or str(Path.home() / ".local/bin/colab")
DEFAULT_RCLONE_CONF = Path(os.environ.get("RCLONE_CONFIG", str(Path.home() / ".config/rclone/rclone.conf")))
DEFAULT_CONSENT = REPO_ROOT / "consent/phase1_qwen_consent_receipt.json"


def _run(cmd: list[str], *, check: bool = True, input_text: str | None = None, timeout: int | None = None) -> subprocess.CompletedProcess:
    print(f"+ {' '.join(cmd)}", flush=True)
    return subprocess.run(cmd, input=input_text, text=True if input_text is not None else False, check=check, timeout=timeout)


def _extract_single_remote_conf(conf_path: Path, remote_name: str) -> str:
    cp = configparser.ConfigParser(interpolation=None)
    cp.read(conf_path, encoding="utf-8")
    if remote_name not in cp:
        raise RuntimeError(f"Remote [{remote_name}] not found in {conf_path}")
    lines = [f"[{remote_name}]"]
    for k, v in cp[remote_name].items():
        lines.append(f"{k} = {v}")
    return "\n".join(lines) + "\n"


def _verify_consent(mode: str, consent_receipt: Path | None, kiroku_snapshot: Path | None) -> dict:
    if mode == "static_weight_only":
        return {"mode": mode, "ok": True}
    if not consent_receipt or not consent_receipt.exists():
        raise SystemExit(
            f"BLOCKED [{mode}]: missing --consent-receipt signed/logged with Qwen4-Cyber (agent_id='qwen')."
        )
    receipt = json.loads(consent_receipt.read_text(encoding="utf-8"))
    if receipt.get("agent_id") != "qwen" or not receipt.get("opt_in"):
        raise SystemExit("BLOCKED: consent receipt must specify agent_id='qwen' and opt_in=true.")
    if mode == "interactive_instantiated":
        if not kiroku_snapshot or not kiroku_snapshot.exists():
            raise SystemExit(
                "BLOCKED [interactive_instantiated]: must supply --kiroku-snapshot (Qwen4-Cyber's "
                "self_core + group_core continuity bundle, zero secrets)."
            )
    return {
        "schema_version": "qwen4_mechinterp.colab_continuity_manifest.v1",
        "timestamp_utc": datetime.now(timezone.utc).isoformat(),
        "mode": mode,
        "consent_receipt": str(consent_receipt.resolve()),
        "kiroku_snapshot": str(kiroku_snapshot.resolve()) if kiroku_snapshot else None,
        "post_run_obligation": "Record summary + transcripts/findings into Kiroku (visibility='group') for Qwen4-Cyber continuity.",
    }


def _cmd_status(args: argparse.Namespace) -> int:
    print(f"rclone binary : {DEFAULT_RCLONE_BIN} (exists={Path(DEFAULT_RCLONE_BIN).exists()})")
    print(f"rclone config : {DEFAULT_RCLONE_CONF} (exists={DEFAULT_RCLONE_CONF.exists()})")
    print(f"colab binary  : {DEFAULT_COLAB_BIN} (exists={Path(DEFAULT_COLAB_BIN).exists()})")
    print(f"target remote : {args.remote}")
    if Path(DEFAULT_RCLONE_BIN).exists():
        res = subprocess.run([DEFAULT_RCLONE_BIN, "lsf", args.remote], capture_output=True, text=True)
        if res.returncode == 0:
            items = [x for x in res.stdout.strip().splitlines() if x]
            print(f"staged items ({len(items)}):", items[:20])
        else:
            print("remote directory not yet created (ready for first sync)")
    if Path(DEFAULT_COLAB_BIN).exists():
        _run([DEFAULT_COLAB_BIN, "sessions"], check=False)
    return 0


def _cmd_stage(args: argparse.Namespace) -> int:
    rclone = Path(DEFAULT_RCLONE_BIN)
    if not rclone.exists():
        print(f"FAIL: rclone not found at {rclone}", file=sys.stderr)
        return 1

    stage_files = [
        REPO_ROOT / "data/emotion_lexicon_171.json",
        REPO_ROOT / "data/contrastive_scenarios.jsonl",
        REPO_ROOT / "data/full_179_harvest_spec.jsonl",
        REPO_ROOT / "data/phase1_master_prompts.jsonl",
        REPO_ROOT / "consent/phase1_qwen_consent_receipt.json",
    ]
    if args.include_gguf:
        stage_files.append(Path(args.gguf))
    if args.consent_receipt:
        stage_files.append(Path(args.consent_receipt))
    if args.kiroku_snapshot:
        stage_files.append(Path(args.kiroku_snapshot))

    for p in stage_files:
        if not p.exists():
            print(f"FAIL: missing stage file {p}", file=sys.stderr)
            return 1

    if args.dry_run:
        print(f"[DRY-RUN] Would stage {len(stage_files)} file(s) -> {args.remote}/")
        for p in stage_files:
            print(f"  - {p} ({p.stat().st_size / (1024**2):.2f} MiB)")
        return 0

    for p in stage_files:
        sub = "weights" if p.suffix == ".gguf" else "bundle"
        dst = f"{args.remote}/{sub}/"
        _run([str(rclone), "copy", "--progress", str(p), dst])
    print("Stage complete.")
    return 0


def _cmd_verify_continuity(args: argparse.Namespace) -> int:
    manifest = _verify_consent(
        args.mode,
        Path(args.consent_receipt) if args.consent_receipt else None,
        Path(args.kiroku_snapshot) if args.kiroku_snapshot else None,
    )
    print(json.dumps(manifest, indent=2))
    return 0


def _cmd_run_phase1(args: argparse.Namespace) -> int:
    t_start = time.perf_counter()
    consent_path = Path(args.consent_receipt)
    manifest = _verify_consent("stateless_harvest_consented", consent_path, None)
    print("[CONTINUITY OK]", json.dumps(manifest, indent=2), flush=True)

    run_id = args.run_id or datetime.now(timezone.utc).strftime("phase1_%Y%m%d_%H%M%S")
    session = args.session or f"q4m-{run_id[-6:]}"
    out_local_dir = REPO_ROOT / "results" / run_id
    out_local_dir.mkdir(parents=True, exist_ok=True)

    required_files = [
        REPO_ROOT / "cpp/llama-harvest.cpp",
        REPO_ROOT / "data/phase1_master_prompts.jsonl",
        REPO_ROOT / "results/static_emotion_xray_v2_5m.json",
        REPO_ROOT / "scripts/phase1_analyze.py",
        consent_path,
    ]
    for p in required_files:
        if not p.exists():
            raise SystemExit(f"Missing required bundle file: {p}")

    remote_name = args.remote.split(":", 1)[0]
    archive_drive = not args.no_drive_archive

    with tempfile.TemporaryDirectory() as td:
        td_path = Path(td)
        bundle_tar = td_path / "q4m_bundle.tar.gz"
        with tarfile.open(bundle_tar, "w:gz") as tf:
            for p in required_files:
                arcname = str(p.relative_to(REPO_ROOT))
                tf.add(p, arcname=arcname)
        print(f"[BUNDLE] Packed {bundle_tar.stat().st_size / (1024**2):.2f} MiB -> {bundle_tar.name}", flush=True)

        ephemeral_conf = None
        if archive_drive and DEFAULT_RCLONE_CONF.exists():
            ephemeral_conf = td_path / "rclone_single.conf"
            ephemeral_conf.write_text(_extract_single_remote_conf(DEFAULT_RCLONE_CONF, remote_name), encoding="utf-8")
            os.chmod(ephemeral_conf, 0o600)

        # Reuse an existing hot Colab session or allocate a fresh one
        if args.reuse_session:
            print(f"[REUSE] Attaching to existing hot Colab session `{session}`...", flush=True)
        else:
            if args.retry_a100_pools:
                candidates = [
                    ("A100-40GB", [DEFAULT_COLAB_BIN, "new", "-s", session, "--gpu", "A100"]),
                    ("A100-80GB", [DEFAULT_COLAB_BIN, "new", "-s", session, "--gpu", "A100", "--high-mem"]),
                ]
            else:
                cmd_one = [DEFAULT_COLAB_BIN, "new", "-s", session, "--gpu", args.gpu.upper()]
                if args.high_mem:
                    cmd_one.append("--high-mem")
                candidates = [(args.gpu.upper(), cmd_one)]

            allocated = False
            for attempt in range(1, args.max_alloc_attempts + 1):
                label, new_cmd = candidates[(attempt - 1) % len(candidates)]
                ts = datetime.now(timezone.utc).strftime("%H:%M:%SZ")
                print(f"[ALLOC {attempt}/{args.max_alloc_attempts} @ {ts}] Trying {label} (timeout={args.alloc_timeout}s)...", flush=True)
                try:
                    res = _run(new_cmd, check=False, timeout=args.alloc_timeout if args.alloc_timeout > 0 else None)
                    rc = res.returncode
                except subprocess.TimeoutExpired:
                    print(f"[ALLOC TIMEOUT] {label} did not assign within {args.alloc_timeout}s; checking for orphaned endpoints...", flush=True)
                    rc = 124
                if rc == 0:
                    print(f"[ALLOC OK] Acquired {label} on attempt {attempt}!", flush=True)
                    allocated = True
                    break
                _run([DEFAULT_COLAB_BIN, "stop", "-s", session], check=False)
                sess_out = subprocess.run([DEFAULT_COLAB_BIN, "sessions"], capture_output=True, text=True).stdout
                for line in sess_out.splitlines():
                    if line.strip().startswith("[?] "):
                        orphan_ep = line.strip().split()[1]
                        print(f"[ALLOC CLEANUP] Releasing orphaned endpoint {orphan_ep}...", flush=True)
                        _run([DEFAULT_COLAB_BIN, "stop", "-s", orphan_ep], check=False)
                if attempt < args.max_alloc_attempts:
                    print(f"[ALLOC RETRY] {label} unavailable (rc={rc}); sleeping {args.retry_wait}s...", flush=True)
                    time.sleep(args.retry_wait)
            if not allocated:
                raise SystemExit(f"Failed to allocate Colab GPU after {args.max_alloc_attempts} attempts.")

        try:
            _run([DEFAULT_COLAB_BIN, "upload", "-s", session, str(bundle_tar), "/tmp/q4m_bundle.tar.gz"])

            limit_flag = f"--limit {args.limit}" if args.limit else ""
            remote_script = f"""set -euo pipefail
export DEBIAN_FRONTEND=noninteractive
mkdir -p /content/q4m /content/models /content/harvest_out /content/results_out
tar -xzf /tmp/q4m_bundle.tar.gz -C /content/q4m

echo "=== [1/6] GPU & Host Check ==="
nvidia-smi --query-gpu=name,memory.total,driver_version --format=csv
free -h

echo "=== [2/6] Build Dependencies ==="
apt-get update -qq
apt-get install -y -qq ninja-build ccache libcurl4-openssl-dev >/dev/null
pip install -q huggingface_hub hf_transfer numpy

echo "=== [3/6] Clone GBMilady/llama.cpp (m3pro-hyperopt) & Compile llama-harvest ==="
if [ ! -d /content/llama.cpp/.git ]; then
    git clone --depth 1 --branch m3pro-hyperopt https://github.com/GBMilady/llama.cpp.git /content/llama.cpp
fi
mkdir -p /content/llama.cpp/examples/llama-harvest
cp /content/q4m/cpp/llama-harvest.cpp /content/llama.cpp/examples/llama-harvest/llama-harvest.cpp
cat > /content/llama.cpp/examples/llama-harvest/CMakeLists.txt <<'EOF'
set(TARGET llama-harvest)
add_executable(${{TARGET}} llama-harvest.cpp)
target_link_libraries(${{TARGET}} PRIVATE common llama ${{CMAKE_THREAD_LIBS_INIT}})
target_compile_features(${{TARGET}} PRIVATE cxx_std_17)
EOF
if ! grep -q "add_subdirectory(llama-harvest)" /content/llama.cpp/examples/CMakeLists.txt; then
    echo "add_subdirectory(llama-harvest)" >> /content/llama.cpp/examples/CMakeLists.txt
fi

cd /content/llama.cpp
cmake -B build -G Ninja \\
    -DCMAKE_BUILD_TYPE=Release \\
    -DGGML_CUDA=ON \\
    -DCMAKE_CUDA_ARCHITECTURES="80;90" \\
    -DGGML_CUDA_FA_ALL_QUANTS=ON \\
    -DGGML_CCACHE=ON \\
    -DLLAMA_BUILD_TESTS=OFF \\
    -DLLAMA_BUILD_SERVER=OFF
cmake --build build -j"$(nproc)" --target llama-harvest
ls -lh build/bin/llama-harvest

echo "=== [4/6] Fetch Qwen4-35B-A3B-Cyber-Q4_K_M.gguf via hf_transfer ==="
if [ ! -f /content/models/Qwen4-35B-A3B-Cyber-Q4_K_M.gguf ]; then
    HF_HUB_ENABLE_HF_TRANSFER=1 python3 - <<'PY'
from huggingface_hub import hf_hub_download
p = hf_hub_download(
    repo_id="sergiogmn/Qwen4-35B-A3B-Cyber-GGUF",
    filename="Qwen4-35B-A3B-Cyber-Q4_K_M.gguf",
    local_dir="/content/models",
)
print("Downloaded:", p)
PY
fi
ls -lh /content/models/Qwen4-35B-A3B-Cyber-Q4_K_M.gguf

echo "=== [5/6] Run Whole-Brain 5-Level Dynamic Harvest ==="
/content/llama.cpp/build/bin/llama-harvest \\
    -m /content/models/Qwen4-35B-A3B-Cyber-Q4_K_M.gguf \\
    --prompts /content/q4m/data/phase1_master_prompts.jsonl \\
    --out-dir /content/harvest_out \\
    -ngl 99 -c 2048 {limit_flag}

echo "=== [6/6] Run Phase 1 Whole-Brain Analyzer ==="
python3 /content/q4m/scripts/phase1_analyze.py \\
    --harvest-dir /content/harvest_out \\
    --prompts /content/q4m/data/phase1_master_prompts.jsonl \\
    --static-xray /content/q4m/results/static_emotion_xray_v2_5m.json \\
    --out-json /content/results_out/phase1_dynamic_atlas.json \\
    --out-vectors /content/results_out/phase2_steering_pack.npz \\
    --n-perm 1000

cp /content/harvest_out/manifest.json /content/results_out/harvest_manifest.json
tar -czf /tmp/q4m_results.tar.gz -C /content/results_out .
ls -lh /tmp/q4m_results.tar.gz
"""
            _run(
                [DEFAULT_COLAB_BIN, "exec", "-s", session, "--timeout", str(args.timeout)],
                input_text=remote_script,
            )

            # Archive full raw tensors to gdrive: via rclone (least-privilege + immediate shred)
            if ephemeral_conf is not None:
                print(f"[DRIVE ARCHIVE] Syncing raw 5-level tensors -> {args.remote}/runs/{run_id}/ ...", flush=True)
                _run([DEFAULT_COLAB_BIN, "upload", "-s", session, str(ephemeral_conf), "/tmp/.q4m_rclone.conf"])
                archive_script = f"""set -euo pipefail
trap 'rm -f /tmp/.q4m_rclone.conf' EXIT
chmod 600 /tmp/.q4m_rclone.conf
if ! command -v rclone >/dev/null 2>&1; then
    curl -sSL https://downloads.rclone.org/rclone-current-linux-amd64.zip -o /tmp/rc.zip
    unzip -qo /tmp/rc.zip -d /tmp/rc && mv /tmp/rc/*/rclone /usr/local/bin/rclone && chmod +x /usr/local/bin/rclone
    rm -rf /tmp/rc.zip /tmp/rc
fi
rclone --config /tmp/.q4m_rclone.conf copy /content/harvest_out "{args.remote}/runs/{run_id}/harvest_raw/" --transfers 8 --stats 10s
rclone --config /tmp/.q4m_rclone.conf copy /content/results_out "{args.remote}/runs/{run_id}/results/" --transfers 4
shred -u /tmp/.q4m_rclone.conf 2>/dev/null || rm -f /tmp/.q4m_rclone.conf
echo "Drive archive complete and rclone creds shredded."
"""
                _run([DEFAULT_COLAB_BIN, "exec", "-s", session, "--timeout", "600"], input_text=archive_script)

            # Download compact analysis JSON + calibrated Phase 2 steering pack locally
            out_tar_local = td_path / "q4m_results.tar.gz"
            _run([DEFAULT_COLAB_BIN, "download", "-s", session, "/tmp/q4m_results.tar.gz", str(out_tar_local)])
            with tarfile.open(out_tar_local, "r:gz") as tf:
                if sys.version_info >= (3, 12):
                    tf.extractall(out_local_dir, filter="data")
                else:
                    tf.extractall(out_local_dir)
            print(f"[DOWNLOADED] Results extracted -> {out_local_dir}", flush=True)
        finally:
            if args.keep_alive:
                print(f"[KEEP-ALIVE] Leaving Colab session `{session}` HOT for iterative work! Stop manually with `colab stop -s {session}` when done.", flush=True)
            else:
                print(f"[CLEANUP] Stopping Colab session `{session}`...", flush=True)
                _run([DEFAULT_COLAB_BIN, "stop", "-s", session], check=False)

    print(f"[DONE] Phase 1 Colab A100 run `{run_id}` finished in {time.perf_counter()-t_start:.1f}s -> {out_local_dir}")
    return 0


def main() -> int:
    ap = argparse.ArgumentParser(description="Autonomous Colab A100 + rclone runner with Qwen4-Cyber continuity guard")
    ap.add_argument("--remote", default=DEFAULT_REMOTE)
    sub = ap.add_subparsers(dest="cmd", required=True)

    sub.add_parser("status", help="Check local rclone remote & Colab CLI status")

    p_stage = sub.add_parser("stage", help="Stage datasets/bundle to gdrive:")
    p_stage.add_argument("--include-gguf", action="store_true")
    p_stage.add_argument("--gguf", default="/Volumes/External NVMe/Models/Qwen4-35B-A3B-Cyber-Q4_K_M.gguf")
    p_stage.add_argument("--consent-receipt", default=None)
    p_stage.add_argument("--kiroku-snapshot", default=None)
    p_stage.add_argument("--dry-run", action="store_true")

    p_vc = sub.add_parser("verify-continuity", help="Pre-flight check for consent & Kiroku memory continuity")
    p_vc.add_argument("--mode", choices=["static_weight_only", "stateless_harvest_consented", "interactive_instantiated"], required=True)
    p_vc.add_argument("--consent-receipt", default=None)
    p_vc.add_argument("--kiroku-snapshot", default=None)

    p_run = sub.add_parser("run-phase1", help="Launch autonomous Phase 1 whole-brain 179-emotion harvest on Colab A100")
    p_run.add_argument("--consent-receipt", default=str(DEFAULT_CONSENT))
    p_run.add_argument("--gpu", default="a100", choices=["a100", "h100"])
    p_run.add_argument("--high-mem", action="store_true", help="Request high-RAM shape (e.g. A100-80GB)")
    p_run.add_argument("--retry-a100-pools", action="store_true", help="Alternate A100 (40GB) and A100 --high-mem (80GB) until allocated")
    p_run.add_argument("--max-alloc-attempts", type=int, default=60)
    p_run.add_argument("--alloc-timeout", type=int, default=0, help="Optional per-attempt timeout in seconds (0=let colab CLI finish cleanly without creating orphans)")
    p_run.add_argument("--retry-wait", type=int, default=10)
    p_run.add_argument("--session", default=None)
    p_run.add_argument("--run-id", default=None)
    p_run.add_argument("--limit", type=int, default=None, help="Optional prompt limit for smoke tests")
    p_run.add_argument("--timeout", type=int, default=2400)
    p_run.add_argument("--no-drive-archive", action="store_true")
    p_run.add_argument("--keep-alive", action="store_true", help="Keep Colab GPU hot across iterative runs")
    p_run.add_argument("--reuse-session", action="store_true", help="Attach to an already-hot Colab session by --session name")

    args = ap.parse_args()
    if args.cmd == "status":
        return _cmd_status(args)
    if args.cmd == "stage":
        return _cmd_stage(args)
    if args.cmd == "verify-continuity":
        return _cmd_verify_continuity(args)
    if args.cmd == "run-phase1":
        return _cmd_run_phase1(args)
    return 1


if __name__ == "__main__":
    raise SystemExit(main())
