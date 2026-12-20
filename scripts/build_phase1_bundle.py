#!/usr/bin/env python3
"""Build unified data/phase1_master_prompts.jsonl (1,348 prompts) combining:
  - 216 label-free paired contrastive scenarios (contrastive_scenarios.jsonl)
  - 1,074 full 179-emotion whole-lexicon prompts (full_179_harvest_spec.jsonl)
  - 42 numerical intensity sweep prompts (Anthropic 2604.07729 §1.2)
  - 16 neutral PCA denoising prompts (Anthropic 2604.07729 §1.1)
"""

from __future__ import annotations

import hashlib
import json
from pathlib import Path

ROOT = Path("/Volumes/External NVMe/Development/qwen4-mechinterp/data")


def main() -> None:
    master: list[dict] = []

    # 1. 216 label-free paired scenarios
    for ln in (ROOT / "contrastive_scenarios.jsonl").read_text(encoding="utf-8").splitlines():
        if not ln.strip():
            continue
        r = json.loads(ln)
        master.append({
            "suite": "contrastive_216",
            "id": r["id"],
            "scenario_id": r["scenario_id"],
            "split": r["split"],
            "domain": r["domain"],
            "emotion": r["emotion"],
            "valence_prior": r["valence_prior"],
            "arousal_prior": r["arousal_prior"],
            "prompt": r["prompt"],
        })

    # 2. 1,074 full 179-emotion harvest prompts
    for ln in (ROOT / "full_179_harvest_spec.jsonl").read_text(encoding="utf-8").splitlines():
        if not ln.strip():
            continue
        r = json.loads(ln)
        master.append({
            "suite": "lexicon_179",
            "id": r["id"],
            "split": r["split"],
            "domain": r["domain"],
            "emotion": r["emotion"],
            "source": r["source"],
            "cluster_id": r["cluster_id"],
            "cluster_name": r["cluster_name"],
            "valence_prior": r["valence_prior"],
            "arousal_prior": r["arousal_prior"],
            "prompt": r["prompt"],
        })

    # 3. Numerical intensity sweeps + neutral denoising prompts
    lex = json.loads((ROOT / "emotion_lexicon_171.json").read_text(encoding="utf-8"))
    for sw in lex["numerical_sweeps"]:
        for idx, val in enumerate(sw["values"]):
            master.append({
                "suite": "numerical_sweep",
                "id": f"sweep__{sw['sweep_id']}__{idx:02d}_{val}",
                "sweep_id": sw["sweep_id"],
                "sweep_value": val,
                "sweep_index": idx,
                "expected_rising": sw["expected_rising"],
                "expected_falling": sw["expected_falling"],
                "prompt": sw["template"].format(x=val),
            })

    for idx, txt in enumerate(lex["neutral_denoising_prompts"]):
        master.append({
            "suite": "neutral_denoise",
            "id": f"neutral_denoise__{idx:02d}",
            "emotion": "neutral",
            "prompt": txt,
        })

    out_path = ROOT / "phase1_master_prompts.jsonl"
    with out_path.open("w", encoding="utf-8") as f:
        for idx, row in enumerate(master):
            row["master_idx"] = idx
            f.write(json.dumps(row, ensure_ascii=False) + "\n")

    h = hashlib.sha256(out_path.read_bytes()).hexdigest()
    print(f"Wrote {len(master)} prompts -> {out_path} (sha256={h})")


if __name__ == "__main__":
    main()
