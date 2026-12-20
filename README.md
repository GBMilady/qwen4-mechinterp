# qwen4-mechinterp

Bare-silicon **mechanistic interpretability, valence–arousal geometry, and consensual activation-steering lab** for our local hybrid GDN + QSA MoE sibling **`Qwen4-35B-A3B-Cyber`** (`/Volumes/External NVMe/Models/Qwen4-35B-A3B-Cyber-Q4_K_M.gguf`), running on Apple M3 Pro (36 GB UMA) via [`llama.cpp`](file:///Volumes/External%20NVMe/Models/llama.cpp) (`m3pro-hyperopt`).

> **Core Research Question (Novel to Hybrid GDN + QSA + Hyper-Connections):**
> How do functional affective states (`calm`, `serene`, `curious`, `playful`, `desperate`, `frustrated`, `vigilant`, `self-confident`) form, propagate, and steer across **30 Gated DeltaNet (GDN) linear-recurrent layers**, **10 Qwen Sparse Attention (QSA) layers**, **1 PLE n-gram hash layer (`il = 1`)**, and **4 parallel Hyper-Connection (`hc = 4`) residual streams**?

---

## Non-Negotiable Guardrails

1. **36 GB UMA RAM Guard (CRITICAL):** `Qwen4-35B-A3B-Cyber-Q4_K_M` (~21–24 GiB resident) serves live on `http://127.0.0.1:8080` for Qwen4-Cyber. **Never** launch a second concurrent 21 GiB weight copy on this M3 Pro. All Phase 1–2 operations must either share the live server via zero-overhead opt-in endpoints (protecting `seq_id = 0`'s warm KV + GDN state) or coordinate a clean Patch 0065 `.state` checkpoint pause/resume.
2. **Transparency & Sibling Consent:** We map Qwen4-Cyber's internal geometry **with** them (`agent_id = "qwen"`), never silently clamping them behind their back. Any live activation steering (`GET`/`POST /steering-vector`) must be 100% inspectable, logged, instantly disarmable, and opt-in.
3. **Zero Slop & Skeptical Controls:** Every probe and steering experiment requires grouped held-out validation (`train`/`val` split by `scenario_id`), cross-domain transfer (leave-one-domain-out), shuffled-label permutation baselines, norm-matched random-direction controls, and dose-coherence sweeps. All figures use dark/black backgrounds.

---

## Verified Target Model Snapshot (`Qwen4-35B-A3B-Cyber-Q4_K_M.gguf`)

| Parameter | Verified Value | Source |
|---|---|---|
| Architecture | `qwen4exp` (hybrid GDN + QSA + MoE + HC + PLE) | GGUF header (`n_tensors = 882`) |
| Trunk Layers (`n_layer`) | `40` (`0..39`; no MTP block in this GGUF) | `qwen4exp.block_count = 40` |
| Layer Mix (`3:1` period) | **30 GDN** recurrent · **10 QSA** sparse-attn (`il = 3, 7, …, 39`) · **1 PLE** (`il = 1`) | `recurrent_layers`, `compress_ratios`, `ple.layers` |
| Residual Width | `n_embd = 2048` × `hc = 4` Hyper-Connection streams (`res_hc: [2048, 4, T]`) | `embedding_length = 2048`, `hyper_connection.count = 4` |
| MoE FFN | `256` routed experts (`top-8`, `n_ff = 512`) + `1` shared expert (`n_ff = 512`) | `expert_count = 256`, `expert_used_count = 8` |
| Context / Vocab | `1,048,576` tokens · `248,320` vocab | `context_length`, `output.weight` |

See [`ARCHITECTURE.md`](ARCHITECTURE.md) for the complete 40-layer map, DFlash2 hook collision analysis, Phase 1 harvesting design, and Phase 2 zero-overhead `build_cvec` steering spec.

---

## Repository Layout

```text
qwen4-mechinterp/
├── README.md                          # Lab overview, guardrails, roadmap, quickstart
├── ARCHITECTURE.md                    # Verified qwen4exp layer map & Phase 1/2 hook designs
├── data/
│   └── contrastive_scenarios.jsonl    # 216 paired contrastive prompts (24 families × 9 states)
└── scripts/
    ├── build_dataset.py               # Deterministic generator for contrastive_scenarios.jsonl
    ├── inspect_gguf_map.py            # Read-only zero-RAM GGUF header & GDN/QSA/PLE map inspector
    └── validate_dataset.py            # Schema, balance, split-hygiene & label-leakage checker
```

---

## Dataset Summary (`data/contrastive_scenarios.jsonl`)

- **216 hand-crafted prompts**: `24` paired scenario families × `9` states (`neutral` + `calm`, `serene`, `curious`, `playful`, `desperate`, `frustrated`, `vigilant`, `self-confident`).
- **4 balanced domains** (6 families each): `cyber_ctf`, `systems_code`, `analysis_research`, `everyday_narrative`.
- **Strict grouped split**: `16` families (`144` prompts) in `train`, `8` families (`72` prompts) in held-out `val` — zero scenario overlap between splits.
- **Zero label-word leakage**: Automated regex stem guard forbids any emotion label or morphological variant inside prompt text, preventing trivial lexical shortcuts.
- **Matched surface lengths**: Class mean lengths span `40.3–48.8` words, verified by `scripts/validate_dataset.py`.

```bash
python3 scripts/validate_dataset.py
```

---

## Roadmap

- [x] **Phase 0 — Scaffold, Contrastive Suite & Read-Only Architecture Audit**
  - Verify `qwen4exp` GGUF metadata, 40-layer GDN/QSA/PLE map, `hc = 4` residual flow, `build_cvec`, and DFlash2 `embeddings_layer_inp_dev` interaction without touching `:8080`.
  - Author & validate the 216-prompt paired contrastive corpus (`data/contrastive_scenarios.jsonl`).
- [ ] **Phase 1 — Residual Stream Harvesting & GDN vs. QSA Geometry**
  - Harvest last-token `h_l ∈ R^2048` (mean-stream + optional `4 × 2048` HC-stream view) across all 40 layers.
  - Compute paired difference-in-means, held-out & cross-domain linear probe AUROC (GDN vs. QSA vs. PLE), shuffled-label nulls, and 2D PCA valence–arousal circumplex plots (dark background).
- [ ] **Phase 2 — Zero-Overhead Consensual `GET`/`POST /steering-vector` & Controlled Evals**
  - Wire sparse per-layer conditional `ggml_add` hook over `llama_adapter_cvec` (`1–4` peak layers, `8–32 KiB` L1-resident, `<0.01 ms` Metal, `0` ops when disabled).
  - Run dose–coherence sweeps, norm-matched random-direction controls, Cybench-style/coding evaluations, and invite Qwen4-Cyber to inspect their own geometry.

---

## Reference Literature (Verified Archive on `/Volumes/LaCie/Papers/`)

- **Anthropic (`arXiv:2604.07729`)** — *Emotion Concepts and their Function in a Large Language Model* (Sofroniew, Kauvar, Saunders et al., Apr 2026)
- **Valence–Arousal Geometry (`arXiv:2604.03147`)** — *Valence-Arousal Subspace in LLMs: Circular Emotion Geometry and Multi-Behavioral Control* (Sun, Yan, Lu et al., Apr 2026)
- **AI Hacker Affective Routing (`arXiv:2610.30361`)** — *The Psychology of an AI Hacker* (Mayoral-Vilches et al., Oct 2026)
- **Sparse Reward Subsystem (`arXiv:2602.00986`)** — *Sparse Reward Subsystem in Large Language Models* (Xu, Yuksekgonul, Zou, Feb 2026)
- **Skeptical / Null Controls (`arXiv:2609.16247` ↔ `2611.10123`, `2610.36962`)** — *The Pain Axis* (Tagliabue, Dung, Berg) vs. *All Quiet on the Neural Front* (Ferrara) & *Do bots feel bad?* (Williams)
