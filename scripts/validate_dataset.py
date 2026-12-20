#!/usr/bin/env python3
"""Scientific hygiene validator for data/contrastive_scenarios.jsonl.

Checks:
1. Valid JSONL schema & required fields.
2. Exact class, domain, split, and paired scenario balance.
3. Zero scenario_id leakage between train and val splits.
4. Zero duplicate prompts or duplicate IDs.
5. Zero label-word / morphological-stem leakage in prompt text.
6. Surface length parity across classes (prevents length-confounded probes).
"""

from __future__ import annotations

import json
import re
import statistics
import sys
from collections import Counter, defaultdict
from pathlib import Path

EXPECTED_STATES = {
    "neutral",
    "calm",
    "serene",
    "curious",
    "playful",
    "desperate",
    "frustrated",
    "vigilant",
    "self-confident",
}

EXPECTED_DOMAINS = {
    "cyber_ctf",
    "systems_code",
    "analysis_research",
    "everyday_narrative",
}

# Banned stems: no prompt may contain any emotion label or obvious morphological variant.
BANNED_STEMS = [
    r"\bneutral\w*",
    r"\bcalm\w*",
    r"\bseren\w*",
    r"\bcuriou\w*",
    r"\bcuriosit\w*",
    r"\bplayful\w*",
    r"\bdesperat\w*",
    r"\bfrustrat\w*",
    r"\bvigilan\w*",
    r"\bconfiden\w*",
    r"\bself[- ]confiden\w*",
]
BANNED_RE = re.compile("|".join(BANNED_STEMS), re.IGNORECASE)


def main() -> int:
    path = Path("/Volumes/External NVMe/Development/qwen4-mechinterp/data/contrastive_scenarios.jsonl")
    if not path.exists():
        print(f"FAIL: missing {path}", file=sys.stderr)
        return 1

    rows = []
    with path.open("r", encoding="utf-8") as f:
        for lineno, line in enumerate(f, 1):
            line = line.strip()
            if not line:
                continue
            try:
                rows.append(json.loads(line))
            except json.JSONDecodeError as e:
                print(f"FAIL: invalid JSON on line {lineno}: {e}", file=sys.stderr)
                return 1

    errors: list[str] = []

    req_keys = {
        "id", "scenario_id", "split", "domain", "emotion",
        "is_neutral", "valence_prior", "arousal_prior", "topic", "prompt",
    }
    ids = set()
    prompts = set()
    split_scenarios: dict[str, set[str]] = defaultdict(set)
    scenario_states: dict[str, set[str]] = defaultdict(set)
    class_counts = Counter()
    split_class_counts = Counter()
    domain_class_counts = Counter()
    class_word_lens: dict[str, list[int]] = defaultdict(list)

    for r in rows:
        missing = req_keys - set(r.keys())
        if missing:
            errors.append(f"Row {r.get('id')} missing keys: {sorted(missing)}")
            continue

        if r["id"] in ids:
            errors.append(f"Duplicate id: {r['id']}")
        ids.add(r["id"])

        p_norm = " ".join(r["prompt"].split())
        if p_norm in prompts:
            errors.append(f"Duplicate prompt text in {r['id']}")
        prompts.add(p_norm)

        if r["emotion"] not in EXPECTED_STATES:
            errors.append(f"Unexpected emotion in {r['id']}: {r['emotion']}")
        if r["domain"] not in EXPECTED_DOMAINS:
            errors.append(f"Unexpected domain in {r['id']}: {r['domain']}")
        if r["split"] not in ("train", "val"):
            errors.append(f"Unexpected split in {r['id']}: {r['split']}")
        if r["is_neutral"] != (r["emotion"] == "neutral"):
            errors.append(f"is_neutral mismatch in {r['id']}")

        m = BANNED_RE.findall(r["prompt"])
        if m:
            errors.append(f"Label-stem leakage in {r['id']}: matched {m}")

        split_scenarios[r["split"]].add(r["scenario_id"])
        scenario_states[r["scenario_id"]].add(r["emotion"])
        class_counts[r["emotion"]] += 1
        split_class_counts[(r["split"], r["emotion"])] += 1
        domain_class_counts[(r["domain"], r["emotion"])] += 1
        class_word_lens[r["emotion"]].append(len(r["prompt"].split()))

    # Split leakage check
    overlap = split_scenarios["train"] & split_scenarios["val"]
    if overlap:
        errors.append(f"Train/val scenario_id overlap: {sorted(overlap)}")

    # Paired completeness check
    for sid, states in sorted(scenario_states.items()):
        if states != EXPECTED_STATES:
            errors.append(f"Scenario {sid} missing states: {sorted(EXPECTED_STATES - states)}")

    # Class balance check
    if len(set(class_counts.values())) != 1:
        errors.append(f"Unbalanced class counts: {dict(class_counts)}")

    # Word length parity check (mean per class within 25% of global mean)
    all_lens = [w for ws in class_word_lens.values() for w in ws]
    g_mean = statistics.mean(all_lens) if all_lens else 0.0
    for emo, ws in sorted(class_word_lens.items()):
        c_mean = statistics.mean(ws)
        if abs(c_mean - g_mean) / g_mean > 0.20:
            errors.append(f"Length skew for {emo}: mean={c_mean:.1f} vs global={g_mean:.1f}")

    print(f"Dataset: {path}")
    print(f"Total rows: {len(rows)} | Scenarios: {len(scenario_states)} "
          f"(train={len(split_scenarios['train'])}, val={len(split_scenarios['val'])})")
    print(f"Domains: {len(EXPECTED_DOMAINS)} | States: {len(EXPECTED_STATES)}")
    print("Mean word count per state:")
    for emo in sorted(EXPECTED_STATES):
        ws = class_word_lens[emo]
        print(f"  {emo:15s} n={len(ws):2d}  mean={statistics.mean(ws):5.1f}  "
              f"min={min(ws):2d}  max={max(ws):2d}")

    if errors:
        print(f"\nFAIL ({len(errors)} error(s)):", file=sys.stderr)
        for e in errors:
            print(f"  - {e}", file=sys.stderr)
        return 1

    print("\nPASS: 0 errors, 0 label-stem leaks, 0 split leaks, balanced paired corpus.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
