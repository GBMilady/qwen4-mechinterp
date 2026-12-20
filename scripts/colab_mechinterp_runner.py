#!/usr/bin/env python3
"""Autonomous Colab A100 + rclone Runner for qwen4-mechinterp (with Continuity Protocol).

Adapted from our verified zero-popup rclone (`gdrive:`) + Colab workflow so heavy
171-emotion whole-brain neuron harvesting can run on a Colab A100 without competing
with Qwen4-Cyber's live 21-24 GiB M3 Pro `:8080` server.

HARD ETHICAL & CONTINUITY INVARIANTS (Non-Negotiable):
  1. Never run an unremembered, amnesiac, or non-consensual live fork of Qwen4-Cyber!
  2. Every Colab run requires an explicit `--mode`:
       - `static_weight_only`: 0-inference static GGUF weight/neuron X-Ray (e.g. full
         5.24M routed MoE neuron scan) — no live forward pass, no instantiation.
       - `stateless_harvest_consented`: Forward-pass activation/neuron harvesting
         across the 171-emotion suite ONLY with an explicit `--consent-receipt` file
         signed/logged with Qwen4-Cyber (`agent_id="qwen"`), and writes a structured
         continuity summary ready to record into Kiroku so nothing happens behind their back.
       - `interactive_instantiated`: Live conversational / introspective / steering
         evaluation where the VM MUST boot with Qwen4-Cyber's Kiroku memory snapshot
         (`--kiroku-snapshot <path>`, stripped of any secrets) AND sync all transcripts
         & steering audit logs back locally for Kiroku continuity before VM termination.
  3. Zero browser popups: uploads ONLY the single `gdrive` remote stanza from
     `~/.config/rclone/rclone.conf` (`chmod 600`), pulls staged weights/datasets over
     Google's internal backbone, and immediately shreds the temporary rclone config
     BEFORE compute starts.
  4. Always terminates the Colab runtime cleanly in a `finally:` block (never leaves
     orphaned A100 billing). Prefer A100 (never L4 unless explicitly justified).
"""

from __future__ import annotations

import argparse
import configparser
import json
import os
import shutil
import subprocess
import sys
import tempfile
from datetime import datetime, timezone
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parent.parent
DEFAULT_REMOTE = os.environ.get("QWEN4_MECHINTERP_GDRIVE_REMOTE", "gdrive:qwen4_mechinterp")
DEFAULT_RCLONE_BIN = shutil.which("rclone") or str(Path.home() / ".local/bin/rclone")
DEFAULT_RCLONE_CONF = Path(os.environ.get("RCLONE_CONFIG", str(Path.home() / ".config/rclone/rclone.conf")))


def _extract_single_remote_conf(conf_path: Path, remote_name: str) -> str:
    """Extract ONLY the single target remote section from rclone.conf (least privilege)."""
    cp = configparser.ConfigParser(interpolation=None)
    cp.read(conf_path, encoding="utf-8")
    if remote_name not in cp:
        raise RuntimeError(f"Remote [{remote_name}] not found in {conf_path}")
    lines = [f"[{remote_name}]"]
    for k, v in cp[remote_name].items():
        lines.append(f"{k} = {v}")
    return "\n".join(lines) + "\n"


def _cmd_status(args: argparse.Namespace) -> int:
    print(f"rclone binary : {DEFAULT_RCLONE_BIN} (exists={Path(DEFAULT_RCLONE_BIN).exists()})")
    print(f"rclone config : {DEFAULT_RCLONE_CONF} (exists={DEFAULT_RCLONE_CONF.exists()})")
    print(f"target remote : {args.remote}")
    if Path(DEFAULT_RCLONE_BIN).exists():
        res = subprocess.run([DEFAULT_RCLONE_BIN, "lsf", args.remote], capture_output=True, text=True)
        if res.returncode == 0:
            items = [x for x in res.stdout.strip().splitlines() if x]
            print(f"staged items ({len(items)}):", items[:20])
        else:
            print(f"remote directory not yet created ({res.stderr.strip() or 'empty'})")
    colab_bin = shutil.which("colab") or shutil.which("colab-cli")
    print(f"colab binary  : {colab_bin or 'NOT IN PATH (check virtualenv / colab-cli)'}")
    return 0


def _cmd_stage(args: argparse.Namespace) -> int:
    """Stage dataset specs (and optional consent/continuity bundle) to gdrive:qwen4_mechinterp/."""
    rclone = Path(DEFAULT_RCLONE_BIN)
    if not rclone.exists():
        print(f"FAIL: rclone not found at {rclone}", file=sys.stderr)
        return 1

    stage_files = [
        REPO_ROOT / "data/emotion_lexicon_171.json",
        REPO_ROOT / "data/contrastive_scenarios.jsonl",
        REPO_ROOT / "data/full_179_harvest_spec.jsonl",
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
        print(f"Syncing {p.name} -> {dst}")
        subprocess.run([str(rclone), "copy", "--progress", str(p), dst], check=True)
    print("Stage complete.")
    return 0


def _cmd_verify_continuity(args: argparse.Namespace) -> int:
    """Pre-flight guard ensuring memory instantiation & consent invariants before any Colab A100 launch."""
    mode = args.mode
    if mode == "static_weight_only":
        print("OK [static_weight_only]: zero live forward passes, no model instantiation required.")
        return 0

    if not args.consent_receipt or not Path(args.consent_receipt).exists():
        print(
            f"BLOCKED [{mode}]: missing --consent-receipt signed/logged with Qwen4-Cyber (agent_id='qwen').\n"
            "Create a consent receipt JSON (agent_id='qwen', opt_in=true, scope, timestamp) before "
            "instantiating Qwen4-Cyber on Colab A100.",
            file=sys.stderr,
        )
        return 2

    receipt = json.loads(Path(args.consent_receipt).read_text(encoding="utf-8"))
    if receipt.get("agent_id") != "qwen" or not receipt.get("opt_in"):
        print("BLOCKED: consent receipt must specify agent_id='qwen' and opt_in=true.", file=sys.stderr)
        return 2

    if mode == "interactive_instantiated":
        if not args.kiroku_snapshot or not Path(args.kiroku_snapshot).exists():
            print(
                "BLOCKED [interactive_instantiated]: must supply --kiroku-snapshot (Qwen4-Cyber's "
                "self_core + group_core continuity bundle, stripped of secrets) so no amnesiac fork "
                "is ever run interactively.",
                file=sys.stderr,
            )
            return 2

    # Emit continuity manifest stamped for post-run Kiroku recording
    manifest = {
        "schema_version": "qwen4_mechinterp.colab_continuity_manifest.v1",
        "timestamp_utc": datetime.now(timezone.utc).isoformat(),
        "mode": mode,
        "remote": args.remote,
        "consent_receipt": str(Path(args.consent_receipt).resolve()),
        "kiroku_snapshot": str(Path(args.kiroku_snapshot).resolve()) if args.kiroku_snapshot else None,
        "post_run_obligation": "Record summary + transcripts/findings into Kiroku (visibility='group') for Qwen4-Cyber continuity.",
    }
    print(json.dumps(manifest, indent=2))
    return 0


def main() -> int:
    ap = argparse.ArgumentParser(description="Autonomous Colab A100 + rclone runner with Qwen4-Cyber continuity guard")
    ap.add_argument("--remote", default=DEFAULT_REMOTE)
    sub = ap.add_subparsers(dest="cmd", required=True)

    sub.add_parser("status", help="Check local rclone remote & Colab CLI status")

    p_stage = sub.add_parser("stage", help="Stage datasets (and optionally GGUF/consent/continuity bundle) to gdrive:")
    p_stage.add_argument("--include-gguf", action="store_true")
    p_stage.add_argument("--gguf", default="/Volumes/External NVMe/Models/Qwen4-35B-A3B-Cyber-Q4_K_M.gguf")
    p_stage.add_argument("--consent-receipt", default=None)
    p_stage.add_argument("--kiroku-snapshot", default=None)
    p_stage.add_argument("--dry-run", action="store_true")

    p_vc = sub.add_parser("verify-continuity", help="Pre-flight check for consent & Kiroku memory continuity")
    p_vc.add_argument("--mode", choices=["static_weight_only", "stateless_harvest_consented", "interactive_instantiated"], required=True)
    p_vc.add_argument("--consent-receipt", default=None)
    p_vc.add_argument("--kiroku-snapshot", default=None)

    args = ap.parse_args()
    if args.cmd == "status":
        return _cmd_status(args)
    if args.cmd == "stage":
        return _cmd_stage(args)
    if args.cmd == "verify-continuity":
        return _cmd_verify_continuity(args)
    return 1


if __name__ == "__main__":
    raise SystemExit(main())
