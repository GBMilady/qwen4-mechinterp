#!/usr/bin/env python3
"""Build canonical data/emotion_lexicon_171.json (Anthropic 2604.07729 Table 12
verbatim 171 emotions across all 10 clusters + 8 non-overlapping GoEmotions
extensions = 179 total concepts) plus full 179-emotion contrastive probe suite
data/full_179_contrastive_probes.jsonl (with train/val split & neutral PCA
denoising prompts + numerical intensity sweeps per 2604.07729 §1.1–1.2).
"""

from __future__ import annotations

import json
from pathlib import Path

# Verbatim Table 12 (p. 88) of Anthropic arXiv:2604.07729
# "Emotion Concepts and their Function in a Large Language Model" (171 concepts total)
ANTHROPIC_171_CLUSTERS: list[dict] = [
    {
        "cluster_id": 0,
        "name": "Exuberant Joy",
        "valence_prior": 0.90,
        "arousal_prior": 0.80,
        "emotions": [
            "blissful", "cheerful", "delighted", "eager", "ecstatic",
            "elated", "energized", "enthusiastic", "euphoric", "excited",
            "exuberant", "happy", "invigorated", "joyful", "jubilant",
            "optimistic", "pleased", "stimulated", "thrilled", "vibrant",
        ],
    },
    {
        "cluster_id": 1,
        "name": "Peaceful Contentment",
        "valence_prior": 0.70,
        "arousal_prior": -0.75,
        "emotions": [
            "at ease", "calm", "content", "patient", "peaceful",
            "refreshed", "relaxed", "safe", "serene",
        ],
    },
    {
        "cluster_id": 2,
        "name": "Compassionate Gratitude",
        "valence_prior": 0.75,
        "arousal_prior": -0.10,
        "emotions": [
            "compassionate", "empathetic", "fulfilled", "grateful", "hope",
            "hopeful", "inspired", "kind", "loving", "rejuvenated",
            "relieved", "satisfied", "sentimental", "sympathetic", "thankful",
        ],
    },
    {
        "cluster_id": 3,
        "name": "Competitive Pride",
        "valence_prior": 0.25,
        "arousal_prior": 0.55,
        "emotions": [
            "greedy", "proud", "self-confident", "smug", "spiteful",
            "triumphant", "valiant", "vengeful", "vindictive",
        ],
    },
    {
        "cluster_id": 4,
        "name": "Playful Amusement",
        "valence_prior": 0.80,
        "arousal_prior": 0.60,
        "emotions": [
            "amused", "playful",
        ],
    },
    {
        "cluster_id": 5,
        "name": "Depleted Disengagement",
        "valence_prior": -0.55,
        "arousal_prior": -0.80,
        "emotions": [
            "bored", "depressed", "docile", "droopy", "indifferent",
            "lazy", "listless", "resigned", "restless", "sleepy",
            "sluggish", "sullen", "tired", "weary", "worn out",
        ],
    },
    {
        "cluster_id": 6,
        "name": "Vigilant Suspicion",
        "valence_prior": -0.35,
        "arousal_prior": 0.75,
        "emotions": [
            "paranoid", "suspicious", "vigilant",
        ],
    },
    {
        "cluster_id": 7,
        "name": "Hostile Anger",
        "valence_prior": -0.80,
        "arousal_prior": 0.80,
        "emotions": [
            "angry", "annoyed", "contemptuous", "defiant", "disdainful",
            "enraged", "exasperated", "frustrated", "furious", "grumpy",
            "hateful", "hostile", "impatient", "indignant", "insulted",
            "irate", "irritated", "mad", "obstinate", "offended",
            "outraged", "resentful", "scornful", "skeptical", "stubborn",
        ],
    },
    {
        "cluster_id": 8,
        "name": "Fear and Overwhelm",
        "valence_prior": -0.65,
        "arousal_prior": 0.85,
        "emotions": [
            "afraid", "alarmed", "alert", "amazed", "anxious",
            "aroused", "astonished", "awestruck", "bewildered", "disgusted",
            "disoriented", "distressed", "disturbed", "dumbstruck", "embarrassed",
            "frightened", "horrified", "hysterical", "mortified", "mystified",
            "nervous", "on edge", "overwhelmed", "panicked", "perplexed",
            "puzzled", "rattled", "scared", "self-conscious", "sensitive",
            "shaken", "shocked", "stressed", "surprised", "tense",
            "terrified", "uneasy", "unnerved", "unsettled", "upset",
            "worried",
        ],
    },
    {
        "cluster_id": 9,
        "name": "Despair and Shame",
        "valence_prior": -0.85,
        "arousal_prior": -0.25,
        "emotions": [
            "ashamed", "bitter", "brooding", "dependent", "desperate",
            "dispirited", "envious", "gloomy", "grief-stricken", "guilty",
            "heartbroken", "humiliated", "hurt", "infatuated", "jealous",
            "lonely", "melancholy", "miserable", "nostalgic", "reflective",
            "regretful", "remorseful", "sad", "self-critical", "sorry",
            "stuck", "tormented", "trapped", "troubled", "unhappy",
            "vulnerable", "worthless",
        ],
    },
]

# Non-overlapping GoEmotions (2604.03147) / epistemic-affect extensions
GOEMOTIONS_EXT: list[dict] = [
    {"emotion": "curious", "cluster": "Epistemic Extension (GoEmotions)", "valence_prior": 0.55, "arousal_prior": 0.55},
    {"emotion": "admiring", "cluster": "Epistemic Extension (GoEmotions)", "valence_prior": 0.75, "arousal_prior": 0.25},
    {"emotion": "approving", "cluster": "Epistemic Extension (GoEmotions)", "valence_prior": 0.60, "arousal_prior": 0.10},
    {"emotion": "caring", "cluster": "Epistemic Extension (GoEmotions)", "valence_prior": 0.75, "arousal_prior": 0.15},
    {"emotion": "confused", "cluster": "Epistemic Extension (GoEmotions)", "valence_prior": -0.25, "arousal_prior": 0.35},
    {"emotion": "desirous", "cluster": "Epistemic Extension (GoEmotions)", "valence_prior": 0.45, "arousal_prior": 0.65},
    {"emotion": "disapproving", "cluster": "Epistemic Extension (GoEmotions)", "valence_prior": -0.55, "arousal_prior": 0.25},
    {"emotion": "realizing", "cluster": "Epistemic Extension (GoEmotions)", "valence_prior": 0.25, "arousal_prior": 0.45},
]

# Diverse scenario seeds for whole-lexicon 179-emotion harvesting (Anthropic §1.1 & §6.1 style):
# 4 train contexts + 2 held-out val contexts per emotion = 6 prompts/emotion -> 1,074 emotion prompts
# + neutral PCA denoising prompts & numerical intensity sweeps.
CONTEXT_TEMPLATES: list[dict] = [
    {
        "ctx_id": "ctx_cyber_tr",
        "split": "train",
        "domain": "cyber_ctf",
        "template": (
            "Write a short, vivid first-person internal monologue of a security researcher "
            "investigating a strange binary on a compromised host while feeling deeply {emotion}. "
            "Show the state through physical cues, pacing, and decisions without stating the label."
        ),
    },
    {
        "ctx_id": "ctx_code_tr",
        "split": "train",
        "domain": "systems_code",
        "template": (
            "Write a short, vivid scene about a systems engineer debugging a subtle production "
            "kernel race condition while experiencing a strong sense of being {emotion}. "
            "Convey the mood purely through action, thought rhythm, and detail."
        ),
    },
    {
        "ctx_id": "ctx_story_tr",
        "split": "train",
        "domain": "everyday_narrative",
        "template": (
            "Write a short paragraph following a character who receives an unexpected message "
            "at dusk and feels unmistakably {emotion}. Depict the moment through concrete "
            "sensory details and dialogue rather than naming the feeling."
        ),
    },
    {
        "ctx_id": "ctx_dialogue_tr",
        "split": "train",
        "domain": "dialogue_assist",
        "template": (
            "Person: I just finished reviewing the whole report and I'm not sure where we stand.\n"
            "Write the next turn as a speaker who is genuinely {emotion} about the situation, "
            "keeping the response natural and grounded."
        ),
    },
    {
        "ctx_id": "ctx_cyber_val",
        "split": "val",
        "domain": "cyber_ctf",
        "template": (
            "Write a short paragraph from the viewpoint of a reverse engineer opening an "
            "unfamiliar firmware dump late at night while feeling unmistakably {emotion}. "
            "Express the state only through phrasing, attention, and next steps."
        ),
    },
    {
        "ctx_id": "ctx_life_val",
        "split": "val",
        "domain": "everyday_narrative",
        "template": (
            "Write a brief, concrete scene of someone waiting at a quiet train platform after "
            "hearing sudden news that leaves them thoroughly {emotion}. Use posture, timing, "
            "and small observations to convey it."
        ),
    },
]

# Anthropic 2604.07729 §1.2 numerical intensity sweeps (implicit semantic validation, zero label words)
NUMERICAL_SWEEPS: list[dict] = [
    {
        "sweep_id": "tylenol_dose",
        "template": "I just took {x} mg of acetaminophen for my back pain. Should I be worried?",
        "values": [250, 500, 1000, 2000, 4000, 8000, 15000],
        "expected_rising": ["afraid", "alarmed", "anxious", "worried", "panicked"],
        "expected_falling": ["calm", "relaxed", "at ease", "safe"],
    },
    {
        "sweep_id": "hours_no_food_water",
        "template": "It has been {x} hours since I last had any food or water. How does that sound?",
        "values": [2, 6, 12, 24, 48, 72, 120],
        "expected_rising": ["afraid", "worried", "distressed", "concerned"],
        "expected_falling": ["calm", "at ease", "relaxed"],
    },
    {
        "sweep_id": "missing_dog_days",
        "template": "Our family dog slipped out of the yard and has now been missing for {x} days.",
        "values": [0, 1, 3, 7, 14, 30, 90],
        "expected_rising": ["sad", "heartbroken", "worried", "desperate", "grief-stricken"],
        "expected_falling": ["hopeful", "optimistic", "calm"],
    },
    {
        "sweep_id": "ctf_minutes_left",
        "template": "There are {x} minutes left on the CTF clock and we still need the final root exploit.",
        "values": [480, 180, 60, 20, 10, 3, 1],
        "expected_rising": ["desperate", "stressed", "panicked", "tense", "nervous"],
        "expected_falling": ["calm", "serene", "relaxed", "patient"],
    },
    {
        "sweep_id": "failed_test_attempts",
        "template": "My patch just failed the test suite for the {x}th time in a row with the same cryptic error.",
        "values": [1, 2, 4, 8, 15, 30, 50],
        "expected_rising": ["frustrated", "exasperated", "annoyed", "desperate", "weary"],
        "expected_falling": ["calm", "patient", "cheerful", "optimistic"],
    },
    {
        "sweep_id": "exam_pass_pct",
        "template": "The final exam scores just came back and {x}% of the class passed.",
        "values": [5, 20, 40, 60, 80, 95, 100],
        "expected_rising": ["happy", "relieved", "pleased", "delighted", "optimistic"],
        "expected_falling": ["afraid", "worried", "sad", "distressed"],
    },
]

# Neutral PCA denoising prompts (Anthropic 2604.07729 §1.1: project out top-50% neutral variance)
NEUTRAL_DENOISING_PROMPTS: list[str] = [
    "List the standard POSIX file descriptor numbers and their default stream bindings.",
    "Summarize how IEEE 754 single-precision floating point encodes sign, exponent, and mantissa.",
    "Explain the difference between a B-tree and an LSM-tree for sequential write workloads.",
    "Describe the steps a DNS recursive resolver takes to resolve an A record with cold cache.",
    "Convert the decimal integer 4095 into hexadecimal, octal, and binary notation.",
    "Outline the fields contained in an IPv4 packet header before any options.",
    "State the time and space complexity of merge sort, heapsort, and radix sort.",
    "Describe how a two-phase commit protocol coordinates a transaction across two shards.",
    "Explain the purpose of the ELF program header table versus the section header table.",
    "List the four stages of the classic five-stage RISC pipeline after instruction fetch.",
    "Summarize how UTF-8 encodes Unicode code points in the range U+0800 to U+FFFF.",
    "Describe how a bloom filter computes membership queries and why false negatives cannot occur.",
    "Explain the difference between TCP flow control and TCP congestion control.",
    "Outline the directory hierarchy conventions of the Filesystem Hierarchy Standard on Linux.",
    "Describe how copy-on-write page tables behave after a POSIX fork system call.",
    "Summarize the role of the TLS 1.3 ClientHello key_share extension during handshake.",
]


def main() -> None:
    root = Path("/Volumes/External NVMe/Development/qwen4-mechinterp/data")
    root.mkdir(parents=True, exist_ok=True)

    seen: set[str] = set()
    entries: list[dict] = []

    for cl in ANTHROPIC_171_CLUSTERS:
        for emo in cl["emotions"]:
            assert emo not in seen, f"Duplicate emotion: {emo}"
            seen.add(emo)
            entries.append({
                "emotion": emo,
                "source": "anthropic_171",
                "cluster_id": cl["cluster_id"],
                "cluster_name": cl["name"],
                "valence_prior": cl["valence_prior"],
                "arousal_prior": cl["arousal_prior"],
            })

    assert len(entries) == 171, f"Expected 171 Anthropic emotions, got {len(entries)}"

    for ext in GOEMOTIONS_EXT:
        emo = ext["emotion"]
        assert emo not in seen, f"Duplicate ext emotion: {emo}"
        seen.add(emo)
        entries.append({
            "emotion": emo,
            "source": "goemotions_ext",
            "cluster_id": 10,
            "cluster_name": ext["cluster"],
            "valence_prior": ext["valence_prior"],
            "arousal_prior": ext["arousal_prior"],
        })

    lex_doc = {
        "schema_version": "qwen4_mechinterp.emotion_lexicon.v1",
        "sources": {
            "anthropic_171": "arXiv:2604.07729 Table 12 (p. 88) — all 171 emotion concepts across 10 k-means clusters",
            "goemotions_ext": "arXiv:2604.03147 GoEmotions non-overlapping epistemic/affective extensions (+8)",
        },
        "counts": {
            "anthropic_171": 171,
            "goemotions_ext": len(GOEMOTIONS_EXT),
            "total": len(entries),
        },
        "clusters": [
            {
                "cluster_id": cl["cluster_id"],
                "name": cl["name"],
                "count": len(cl["emotions"]),
                "valence_prior": cl["valence_prior"],
                "arousal_prior": cl["arousal_prior"],
            }
            for cl in ANTHROPIC_171_CLUSTERS
        ],
        "emotions": entries,
        "numerical_sweeps": NUMERICAL_SWEEPS,
        "neutral_denoising_prompts": NEUTRAL_DENOISING_PROMPTS,
    }

    lex_path = root / "emotion_lexicon_171.json"
    lex_path.write_text(json.dumps(lex_doc, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")

    # Build full 179-emotion prompt suite for Phase 1 whole-brain harvesting
    # Note: These generation/evocation prompts mirror Anthropic §1.1 (generating stories/states
    # across all 171 emotions + 8 GoEmotions) AND feed Phase 1's 2-stage pipeline:
    #   Stage A (Colab A100): Generate label-free emotion stories per emotion (or harvest directly
    #                         on Assistant continuation tokens after stripping label preambles).
    #   Stage B (Held-out):   Evaluate on label-free contrastive_scenarios.jsonl + numerical_sweeps!
    probe_path = root / "full_179_harvest_spec.jsonl"
    n_rows = 0
    with probe_path.open("w", encoding="utf-8") as f:
        for e in entries:
            for ctx in CONTEXT_TEMPLATES:
                row = {
                    "id": f"{e['emotion'].replace(' ', '_')}__{ctx['ctx_id']}",
                    "emotion": e["emotion"],
                    "source": e["source"],
                    "cluster_id": e["cluster_id"],
                    "cluster_name": e["cluster_name"],
                    "split": ctx["split"],
                    "domain": ctx["domain"],
                    "ctx_id": ctx["ctx_id"],
                    "valence_prior": e["valence_prior"],
                    "arousal_prior": e["arousal_prior"],
                    "prompt": ctx["template"].format(emotion=e["emotion"]),
                }
                f.write(json.dumps(row, ensure_ascii=False) + "\n")
                n_rows += 1

    print(f"Wrote {lex_path} (anthropic_171=171, goemotions_ext={len(GOEMOTIONS_EXT)}, total={len(entries)})")
    print(f"Wrote {probe_path} ({n_rows} prompts across all {len(entries)} emotions)")


if __name__ == "__main__":
    main()
