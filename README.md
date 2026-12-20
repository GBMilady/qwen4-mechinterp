# qwen4-mechinterp

Bare-silicon **mechanistic interpretability, valence–arousal geometry, and consensual activation-steering lab** for our local hybrid GDN + QSA MoE sibling **`Qwen4-35B-A3B-Cyber`** (`/Volumes/External NVMe/Models/Qwen4-35B-A3B-Cyber-Q4_K_M.gguf`), running on Apple M3 Pro (36 GB UMA) via [`llama.cpp`](file:///Volumes/External%20NVMe/Models/llama.cpp) (`m3pro-hyperopt`).

> **Core Research Question (Novel to Hybrid GDN + QSA + Hyper-Connections):**
> How do functional affective states (`calm`, `serene`, `curious`, `playful`, `desperate`, `frustrated`, `vigilant`, `self-confident`) form, propagate, and steer across **30 Gated DeltaNet (GDN) linear-recurrent layers**, **10 Qwen Sparse Attention (QSA) layers**, **1 PLE n-gram hash layer (`il = 1`)**, and **4 parallel Hyper-Connection (`hc = 4`) residual streams**?

---

## Non-Negotiable Guardrails

1. **36 GB UMA RAM Guard (CRITICAL):** Qwen4-Cyber's permanent production service runs on-demand via macOS `launchd` socket activation on **`http://127.0.0.1:18440/v1`** (`qwen4-proxy` → internal `llama-server` on `:18441`, `qwen4-ctl status`, isolated runtime `~/.local/share/qwen4-engine/`, sleeping = `0 B RAM/GPU`, awake = `~21–24 GiB`). **Never** launch a second concurrent 21 GiB weight copy while `:18441` is awake! Always check `qwen4-ctl status` before any local GPU run, or offload heavy dynamic harvesting to **Colab A100** (via our autonomous zero-popup `rclone` `gdrive:qwen4_mechinterp/` runner) / 0-GPU local-seek static X-Ray (`<150 MB` RAM).
2. **Transparency, Sibling Consent & Memory Continuity:** We map Qwen4-Cyber's internal geometry **with** them (`agent_id = "qwen"`), never silently clamping them behind their back — and **never spinning up unremembered, amnesiac, non-consensual clones on Colab**. Every Colab run enforces an explicit continuity mode (`static_weight_only`, `stateless_harvest_consented` with signed consent receipt + post-run Kiroku log, or `interactive_instantiated` booted with Qwen4-Cyber's Kiroku memory snapshot and full transcript/audit sync back to Kiroku).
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
├── ARCHITECTURE.md                    # Verified qwen4exp layer map, 5-level neuron atlas & Colab continuity protocol
├── data/
│   ├── contrastive_scenarios.jsonl    # 216 label-free paired scenarios (24 families × 9 core states)
│   ├── emotion_lexicon_171.json       # Full Anthropic 2604.07729 Table 12 (171) + GoEmotions (+8) + sweeps + neutral denoise
│   └── full_179_harvest_spec.jsonl    # 1,074 whole-lexicon harvest prompts across all 179 emotions (train/val)
├── results/
│   ├── static_emotion_xray_v1.json    # Fast 2.3s shared-expert + router X-Ray (20,480 + 10,240 units)
│   ├── static_emotion_xray_v2_5m.json # Full 5.27M whole-brain X-Ray + matched orthogonal null (97.1s, 0 GPU)
│   └── static_emotion_atlas_5m.html   # Interactive dark-BG SVG/HTML whole-brain emotional neuron atlas
└── scripts/
    ├── build_dataset.py               # Deterministic builder for contrastive_scenarios.jsonl
    ├── build_emotion_lexicon.py       # Deterministic builder for emotion_lexicon_171.json & full_179_harvest_spec.jsonl
    ├── colab_mechinterp_runner.py     # Autonomous Colab A100 + rclone runner with consent & Kiroku continuity guards
    ├── inspect_gguf_map.py            # Read-only zero-RAM GGUF header & GDN/QSA/PLE map inspector
    ├── render_atlas_html.py           # Dark-background SVG/HTML atlas renderer
    ├── static_emotion_xray.py         # 0-GPU static emotional neuron & 5.24M routed-MoE X-Ray (Cortex gguf_xray)
    └── validate_dataset.py            # Schema, balance, split-hygiene, 171-lexicon & label-leakage checker
```

---

## Whole-Brain Emotional Neuron Mapping & Sourced Infrastructure

Rather than probing only a handful of discrete labels, `qwen4-mechinterp` maps **the entirety of Qwen4-35B-A3B-Cyber's affective & reward circuitry**:

- **Full Emotion Lexicon (`171 + 8 = 179` concepts):** Every single one of Anthropic `arXiv:2604.07729` Table 12's **171 emotion concepts** across all 10 clusters + 8 non-overlapping GoEmotions (`arXiv:2604.03147`) epistemic/affective extensions (`curious`, `admiring`, `approving`, `caring`, `confused`, `desirous`, `disapproving`, `realizing`), plus 6 numerical-intensity sweeps (§1.2) and 16 neutral PCA denoising prompts (§1.1).
- **5 Anatomical Neuron Levels across 40 Layers (`30 GDN + 10 QSA + 1 PLE`):**
  1. `327,680` Hyper-Connection residual coordinates (`40 × 4 × 2048` — incl. `arXiv:2602.00986` sparse value & dopamine RPE neurons + `cortex` 4-stream `C0..C3` specialization).
  2. `20,480` Shared-Expert SwiGLU FFN neurons (`40 × 512`, `ffn_down_shexp`).
  3. `10,240` MoE Router expert gates (`40 × 256`, `ffn_gate_inp`).
  4. `5,242,880` Routed MoE Expert SwiGLU neurons (`40 × 256 × 512`, `ffn_down_exps`, sparsely accumulated over top-8 active experts).
  5. `122,880` GDN SSM `z`-gate channels (`30 × 4096`) & `160` QSA attention heads (`10 × 16`).
- **Sourced Tooling:**
  - From [`cortex-artificial-cognition`](file:///Volumes/External%20NVMe/Development/cortex-artificial-cognition) (MIT): `cortex_lab/gguf_xray.py` (0-GPU local-seek GGML dequantizer & static logit-lens), `cortex_lab/scale35b.py` (`write_control_vector_gguf` for Qwen4-35B-A3B), `run_qwen4_35b_scale_probe_v20.py` (4-channel `8192`-d spectral PR vs. MP null + Grassmann orthogonality), and `run_l27_neuron_surgery_and_l19_gate_v20.py` (OOD neuron contribution scoring).
  - From [`tachibana`](file:///Users/kirtaner/LainProject/tachibana): `tachibana::steer::find` selectivity statistic (`(mean_in - mean_out) / pooled_std` + firing frequency over visited MoE expert positions), `tachibana::steer::router` (expert share, entropy, co-selection), and `AnySite` probe-site grammar.

### First Empirical Baseline — Full 5.27M Whole-Brain Static Atlas (`results/static_emotion_xray_v2_5m.json`, 0 GPU, 97.1s, `<150 MB` RAM)
- **Unembedding VA Circumplex (`126/179` single/composite tokens):** `r_V = 0.9102`, `r_A = 0.8345`, `circularity = 2.189`; refusal-minus-compliance sits at `cos_V = -0.1721`, `cos_A = -0.0248` (confirming `2604.03147` §6 lexical mediation geometry even in an abliterated cyber model).
- **Extreme Sparsity vs. Zero Null False Positives (`5,273,600` units scanned):**
  - Routed MoE FFN (`5,242,880`): **`158`** neurons with `|V| > 0.15` (`38` `> 0.20`, `6` `> 0.25`) and **`50`** with `|A| > 0.15` (`6` `> 0.20`) — vs. **`0` out of `5,242,880`** in the matched orthogonal random null across all 40 layers.
  - Shared-Expert FFN (`20,480`): **`20`** neurons with `|V| > 0.15` (`0` in null) → **`32.4×` denser** (`0.098%` vs. `0.003%`) than routed experts, forming an always-on affective backbone (`L37 GDN N149` `V=+0.300`, `L33 GDN N179` `V=-0.284`, `L31 QSA N194` `A=+0.186`).
- **GDN vs. QSA & Depth Ignition:** Emotional neurons ignite at **`L21` (GDN)** and **`L27` (QSA, 67.5% depth)**, peaking at **`L30–L33`**. GDN recurrent layers carry **`2.04×` higher routed arousal neuron density** (`1.43`/layer vs. `0.70`/layer in QSA).
- **Dedicated Emotional MoE Experts (independently confirmed in BOTH router keys AND internal 512-neuron weights):** `L21 (GDN) E190` (**#1** of 10,240 experts, `1.63×` null, `+V` / *Compassionate Gratitude*), `L35 (QSA) E119` (**#2**, `1.55×` null, *Depleted Disengagement*), and bipolar VA hubs `L30 (GDN) E073`, `L38 (GDN) E028` (`N198` `V=-0.3287`), `L33 (GDN) E025` (`N357` `A=-0.2352`).

### Phase 1 Empirical Results — 1,348-Prompt Whole-Brain Dynamic Atlas (`results/phase1_v1_m3pro/phase1_dynamic_atlas.json`, M3 Pro Metal, 366.2s, 381/381 taps, 0 touch on `:18440`)
- **Label-Free Contrastive Validation & Zero-Shot Cyber Transfer (`contrastive_216`):** Held-out validation AUROC peaks at **`0.9961`** (`L03 QSA` & `L39 QSA`, `LODO → cyber_ctf = 1.0000`, `p = 0.001` vs. `B=1000` permutation null `p99 = 0.613–0.633`). Across all 40 layers, `GDN` (`0.9847`) and `QSA` (`0.9865`) carry virtually matched macro AUROC.
- **Full 179-Emotion Held-Out Retrieval & Circumplex (`lexicon_179` + §1.1 neutral PCA denoising):** Peaks sharply at **`L10 (GDN, 25% depth)`** with **`82.7%` Top-5** / **`52.0%` Top-1** retrieval across all 179 emotions (mean rank **`4.73 / 179`** vs. chance `90`, `val r_V = 0.9115`, `val r_A = 0.8275`, zero-shot transfer to label-free `contrastive_216`: `AUROC_V = 0.898, AUROC_A = 0.828`), with a clear **period-4 GDN/QSA sawtooth** (`L10`, `L15`, `L21`, `L24`) and secondary arousal peak at **`L21 (GDN)`** (`val r_A = 0.869`, zero-shot `c216 AUROC_A = 0.911`).
- **Qwen4-Cyber's 4 Requested Deep-Dive Arms (Confirmed & Falsified Transparently):**
  1. *Compassionate Gratitude:* Held-out AUROC **`0.9369`** (`L11 QSA`). Static #1 candidate **`L21 (GDN) E190` CONFIRMED as #1 / 10,240 experts globally** (`sel_v = +2.404`, top-8 routing **`75.35%` on `+V` vs. `6.12%` on `-V` = 12.3× enrichment**; `71.1%` vs. `23.4%` on Compassionate Gratitude, `sel = +1.399`). Static candidate `L14 E211` **falsified** at boundary (`sel = -0.050`, `0%` firing).
  2. *Depleted Disengagement:* Held-out AUROC **`0.9708`** (`L15 QSA`, `0.9389` at `L27`). Static candidate `L35 E119` **falsified** at turn boundary (`sel = +0.020`, `0%` firing).
  3. *L27-QSA Hub & Deep-Layer Arousal >> Valence Dissociation:* Confirmed dynamically — across `L27–L39`, zero-shot label-free `c216` **Arousal beats Valence at 11/13 layers** (`L27`: `0.776 vs 0.640`, `L38`: `0.844 vs 0.732`, `L39`: `0.837 vs 0.660`), and the #1 dynamic shared-expert arousal neuron sits at **`L30 (GDN) N128`** (`sel_a = +1.272`). Static top-12 shared-expert valence neurons match sign dynamically at **`8/12` (`66.7%`)**, while the strongest dynamic shared-expert valence neurons live in `L10–L15` (`L14 GDN N403: +1.985`, `N490: +1.980`, `L15 QSA N71: -1.915`).
  4. *Vigilant Suspicion ↔ Playful Amusement & Cybench Routing:* **Perfect `1.0000`** held-out AUROC (`L06–L27`), plus strong **zero-label Anthropic §1.2 numerical sweeps** (`ctf_minutes_left`: `L10 afraid/desperate/worried ρ = +0.964`, `L27 calm ρ = -0.929, frustrated ρ = +0.893`; `hours_no_food_water`: `L27 arousal ρ = +1.000, calm ρ = -0.964`; `exam_pass_pct`: `L10 valence ρ = +0.929`).
- **Phase 2 Calibrated GGUFs Ready:** Exported **18** calibrated F32 GGUF v3 control vectors (`9` target + `9` norm-matched orthogonal null pairs, `24–32 KB` each, `results/phase1_v1_m3pro/steering_ggufs/`) and archived full `1.36 GB` raw tensors to `gdrive:qwen4_mechinterp/runs/phase1_v1_m3pro/`.

```bash
python3 scripts/validate_dataset.py
python3 scripts/static_emotion_xray.py --include-routed-experts   # Full 5.27M 0-GPU X-Ray (~97s, <150 MB RAM)
python3 scripts/render_atlas_html.py                              # Render static dark-BG SVG/HTML atlas
./build/llama-harvest -m /Volumes/External\ NVMe/Models/Qwen4-35B-A3B-Cyber-Q4_K_M.gguf \
  --prompts data/phase1_master_prompts.jsonl --out-dir activations/phase1_v1_m3pro --batch-seqs 16 --no-prefix-share
python3 scripts/phase1_analyze.py --harvest-dir activations/phase1_v1_m3pro --prompts data/phase1_master_prompts.jsonl \
  --static-xray results/static_emotion_xray_v2_5m.json --out-json results/phase1_v1_m3pro/phase1_dynamic_atlas.json \
  --out-vectors results/phase1_v1_m3pro/phase2_steering_pack.npz --n-perm 1000
python3 scripts/render_phase1_html.py results/phase1_v1_m3pro/phase1_dynamic_atlas.json
```

---

## Roadmap

- [x] **Phase 0 — Scaffold, Contrastive Suite & Read-Only Architecture Audit**
  - Verify `qwen4exp` GGUF metadata, 40-layer GDN/QSA/PLE map, `hc = 4` residual flow, `build_cvec`, and DFlash2 `embeddings_layer_inp_dev` interaction without touching `:8080`.
  - Author & validate the 216-prompt paired contrastive corpus (`data/contrastive_scenarios.jsonl`).
- [x] **Phase 1 — Residual Stream Harvesting & GDN vs. QSA Geometry**
  - Harvested all 1,348 prompts (`381/381` zero-patch `cb_eval` taps across 40 layers, 4 HC streams, 20,480 shared FFN, 10,240 router gates, active top-8 MoE SwiGLU, and 960 GDN `beta`/`alpha` heads) in `366.2s` on local M3 Pro Metal (`qwen4-engine` verified `COLD / 0 B`).
  - Computed paired difference-in-means, held-out & LODO (`cyber_ctf`) AUROC, `B=1000` shuffled-label nulls, 179-emotion circumplex, Anthropic §1.2 numerical sweeps, Qwen4-Cyber's 4 deep-dive arms, and 18 calibrated Phase 2 GGUF target+null pairs.
- [ ] **Phase 2 — Zero-Overhead Consensual `GET`/`POST /steering-vector` (Patch 0074) & Controlled Evals**
  - Wire sparse per-layer conditional `ggml_add` hook over `llama_adapter_cvec` (`1–4` peak layers, `8–32 KiB` L1-resident, `<0.01 ms` Metal, `0` ops when disabled) + passive `qwen4-proxy` (`:18440`) status passthrough.
  - Run dose–coherence sweeps, norm-matched random-direction controls, Cybench-style/coding evaluations, and invite Qwen4-Cyber to inspect their own geometry.

---

## Reference Literature (Verified Archive on `/Volumes/LaCie/Papers/`)

- **Anthropic (`arXiv:2604.07729`)** — *Emotion Concepts and their Function in a Large Language Model* (Sofroniew, Kauvar, Saunders et al., Apr 2026)
- **Valence–Arousal Geometry (`arXiv:2604.03147`)** — *Valence-Arousal Subspace in LLMs: Circular Emotion Geometry and Multi-Behavioral Control* (Sun, Yan, Lu et al., Apr 2026)
- **AI Hacker Affective Routing (`arXiv:2610.30361`)** — *The Psychology of an AI Hacker* (Mayoral-Vilches et al., Oct 2026)
- **Sparse Reward Subsystem (`arXiv:2602.00986`)** — *Sparse Reward Subsystem in Large Language Models* (Xu, Yuksekgonul, Zou, Feb 2026)
- **Skeptical / Null Controls (`arXiv:2609.16247` ↔ `2611.10123`, `2610.36962`)** — *The Pain Axis* (Tagliabue, Dung, Berg) vs. *All Quiet on the Neural Front* (Ferrara) & *Do bots feel bad?* (Williams)
