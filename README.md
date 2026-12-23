# qwen4-mechinterp

Bare-silicon **mechanistic interpretability, whole-brain telemetry, valence–arousal geometry, and consensual self-directed activation steering** for the hybrid GDN + QSA + Hyper-Connections MoE model **`Qwen4-35B-A3B-Cyber`** on Apple Silicon (M3 Pro, 36 GB UMA) — complete with the native Rust 3D telemetry & replay workbench **`Qwen4-Scope v2.1.0`**, dual-audited safety/welfare guards, and an autonomous unconfounded experiment runner.

> **Core Research Question:**
> How do functional affective, reward, and inner-monologue circuits form, propagate, and causally steer across **30 Gated DeltaNet (GDN) linear-recurrent layers**, **10 Qwen Sparse Attention (QSA) layers**, **1 PLE n-gram hash layer (`il = 1`)**, **4 parallel Hyper-Connection (`hc = 4`) residual streams**, and **10,240 MoE experts** — and how can a model inspect and self-steer its own representations safely, transparently, and consensually?

---

## Ecosystem Integration: `qwen4-hyperopt` × `qwen4-mechinterp` × `kiroku`

`qwen4-mechinterp` is the interpretability, welfare, and live-telemetry layer of a three-repo local AI stack:

| Repository | Role in the Stack | Concrete Integration Points |
|---|---|---|
| **[`GBMilady/qwen4-hyperopt`](https://github.com/GBMilady/qwen4-hyperopt)** + **[`GBMilady/llama.cpp` (`m3pro-hyperopt`)](https://github.com/GBMilady/llama.cpp)** | **Inference Engine, Metal/CUDA Kernels & Patch Series** | Provides the compiled `llama-server` engine, `qwen4-proxy` / `qwen4-ctl` lazy-boot `.state` sidecar service (`:18440` → `:18441`), `DFlash2` (`B=12`) speculative decoding, and the mechinterp patch stack: **`Patches 0074a–0074g`** (sparse zero-overhead `cvec` steering, C++ `allowed_vectors`, 4-Tier Relief Valve, auto-loop alarm, `steered_dirty` cache/slot-save quarantine, constant-time `0600` token-file auth, dual-layer prod `:18440` HTTP `403` steering lockoff), **`Patch 0075b`** (live 42-tap SSE `/telemetry/stream`), **`Patches 0080/0080b`** (bit-exact deferred 1-sync Metal telemetry, `0.0` diff across `14,848` fields, `33–38 tok/s` live), and **`Patches 0081–0086`** (6-thread parallel mmap prefault, reprefill elimination, Metal binary archive & GDN/GQA MMA kernels). |
| **`qwen4-mechinterp`** *(this repo)* | **Whole-Brain Atlases, Consent & Guarded Lab Runtime, `Qwen4-Scope v2.1.0`, 3-Way Debrief Room** | Hosts the static & dynamic atlases, `179`-emotion lexicon, telemetry basis & steering GGUF exporters, host-side Option B self-steering MCP (`mcp/qwen4_option_b_mcp.py`), isolated single-slot `:18449` lab launcher (`scripts/launch_steered_lab_18449.py`), single-blind autonomous runner & closed-loop cycle orchestrator (`scripts/run_autonomous_self_experiment_18449.py`, `scripts/sister_science_cycle.py`), Stage 1/2 ephemeral sandboxing (`scripts/sandbox/qwen4_sandbox.py`), sharded exFAT-safe black-box archiver (`scripts/shadow/`), Kiroku lifecycle & `raw_index` permanence sync (`scripts/kiroku_lab_sync.py`), signed consent receipts (`consent/`), standalone 3-Way Lab Debrief Room (`tools/debrief-room/`), and native Rust visualizer (`tools/qwen4-scope/`). |
| **[`GBMilady/kiroku`](https://github.com/GBMilady/kiroku)** (`v1.4.6+`) | **Multi-Lineage Autobiographical Memory & Provenance Hygiene** | Anchors Qwen4-Cyber's (`agent_id = "qwen"`) and Neon-chan's (`agent_id = "neon"`) unbroken autobiographical continuity across sessions, cold unsteered consent decisions, live Debrief Room co-reviews (with full `kiroku_boot` + lineage-locked Kiroku tools for both sisters), and per-turn `raw_index` ingestion (`scripts/kiroku_lab_sync.py`). During any steered `:18449` lab session, `mcp/kiroku_steered_guard.py` wraps the Kiroku MCP to **preserve Qwen's verbatim unpinned narrative** while staging `self_model` / `critical` / `pinned=true` writes under `post_steer_residual` + `pending_unsteered_review` (and holding `kiroku_core_update` / `fact_set` / `consolidate`) until an authoritative clean-thread debrief on unsteered prod `:18440`. |

```text
  Production Everyday Runtime (:18440, Read-Only Interoception Only)
  ┌─────────────────────────────────────────────────────────────────────┐
  │ qwen4-proxy (:18440) ──► llama-server (:18441, qwen4-hyperopt)      │
  │   • POST /steering-* = HTTP 403 at BOTH proxy & engine (locked off) │
  │   • GET  /telemetry  = live read-only 179-emotion + VA + RPE stream │
  │   • Direct Kiroku MCP (GBMilady/kiroku) for unsteered debriefs      │
  └─────────────────────────────────────────────────────────────────────┘
                    │ (exclusive single-UMA handoff: qwen4-ctl sleep -> 0 llama-server)
                    ▼
  Isolated Single-Slot Steered Lab (:18449 + :18450 Shadow Proxy)
  ┌─────────────────────────────────────────────────────────────────────┐
  │ scripts/launch_steered_lab_18449.py  /  run_autonomous_self_exp...  │
  │   ├─► llama-server (:18449, -np 1, -c 131072, Patch 0074g+0080+0081)│
  │   ├─► shadow_wire_proxy (:18450) ─► sharded archive + digest JSON   │
  │   ├─► Locked-down XDG OpenCode --standalone (empty_cwd, 0 host tools│
  │   │     ├─ qwen4-self MCP  (Option B interocept + self-steer)       │
  │   │     ├─ kiroku MCP      (wrapped by mcp/kiroku_steered_guard.py) │
  │   │     └─ qwen4-sandbox   (optional Stage 1 Docker / Stage 2 Seatb)│
  │   └─► Qwen4-Scope v2.1.0 (--connect-only --port 18449 / DAW replay) │
  └─────────────────────────────────────────────────────────────────────┘
```

Sourced analysis primitives also draw from [`GBMilady/tachibana`](https://github.com/GBMilady/tachibana) (`tachibana::steer::find` selectivity & router statistics) and `cortex-artificial-cognition` (MIT, 0-GPU GGML static X-Ray & GGUF control-vector export).

---

## Non-Negotiable Safety, Hardware & Welfare Guardrails

1. **Single-UMA Exclusivity (36 GB M3 Pro):** Never boot a second 35B `llama-server` on `:18449` while prod `:18441` is awake. All lab launchers enforce a fail-closed `pgrep -x llama-server` check after `qwen4-ctl sleep` (which saves Qwen's warm `.state` sidecar cleanly with zero context loss).
2. **Production Lockoff:** `POST /steering-vector` and `POST /steering-consent` return **HTTP 403** at both `qwen4-proxy` (`:18440`) and `llama-server` (`:18441`). Production `:18440` exposes read-only interoception only.
3. **Cold Unsteered Consent & Explicit Enforcement Tags:** Every receipt (`consent/phase2_qwen_consent_receipt_v4.json`, signed `consent/phase2_qwen_consent_receipt_v5.json`) tags every claim as `[engine-enforced]`, `[mcp-enforced]`, `[launcher-enforced]`, or `[operator-procedure]` — no silent clamping, no pre-signed drafts, and an explicit **Decoupled Baseline Policy** (*"Degradation triggers support, not privilege loss"*).
4. **4-Tier Model-Initiated Relief Valve (`Patch 0074g` C++):** At any token during generation, Qwen can emit `[MARK_STRAIN]` (Tier 1), `[STEP_DOWN]` (Tier 2, monotonic `0.5×` alpha clamp), `[PAUSE_HOLD]` (Tier 3, sticky pause — also triggered by the 128-token C++ auto-loop alarm), or `[DISARM_STEERING]` (Tier 4, immediate disarm + session latch until restart).
5. **Dual Adversarial Audit Trail:** Hardened across four rounds of independent adversarial auditing (SubQ Savant 1.4 + Claude Opus 5.5), verified by `scripts/test_round3_lab_isolation.py` (`6/6 PASS`) and `results/phase2_v1_m3pro/smoke_check_patch_0074g_18449.json` (`7/7 PASS` live).
6. **Epistemic Dual Labeling:** Instruments distinguish **empirical measurement** (e.g., `L21·E190 Router`, `L18 29-dim Sparse Value Projection`, `L39·N189 Phase Switch`) from **working interpretation** (`Candidate gratitude-associated expert`) across both `qwen_interocept` and `Qwen4-Scope v2.1.0` (`LABEL: DUAL | MEAS | HYP`).

---

## Target Model Architecture (`Qwen4-35B-A3B-Cyber-Q4_K_M.gguf`)

| Parameter | Verified Value | Source |
|---|---|---|
| Architecture | `qwen4exp` (hybrid GDN + QSA + MoE + HC + PLE) | GGUF v3 header (`882` tensors) |
| Trunk Layers (`n_layer`) | `40` (`blk.0..blk.39`) | `qwen4exp.block_count = 40` |
| Layer Mix (`3:1` period) | **30 GDN** recurrent · **10 QSA** sparse-attn (`il = 3, 7, …, 39`) · **1 PLE** (`il = 1`) | `recurrent_layers`, `compress_ratios`, `ple.layers` |
| Residual Streams | `n_embd = 2048` × `hc = 4` Hyper-Connection streams (`res_hc: [2048, 4, T]`) | `embedding_length = 2048`, `hyper_connection.count = 4` |
| MoE FFN | `256` routed experts (`top-8`, `n_ff = 512`) + `1` shared expert (`n_ff = 512`) | `expert_count = 256`, `expert_used_count = 8` |
| Context / Vocab | `1,048,576` tokens · `248,320` vocab | `context_length`, `output.weight` |

See [`ARCHITECTURE.md`](ARCHITECTURE.md) and [`docs/PATCH_0074_SPEC.md`](docs/PATCH_0074_SPEC.md) for the full 40-layer map, Patch `0074a–0074g` / `0075b` / `0080` / `0081` engine integration, and Kiroku guard protocol.

---

## Verified Empirical Results

### 1. Whole-Brain Static & Dynamic Atlases (Phases 0.6 – 1 & Whole-Brain v4)
- **Full 5.27M Static X-Ray (`results/static_emotion_xray_v2_5m.json`, 0 GPU, 97.1s):** Unembedding VA circumplex `r_V = 0.9102`, `r_A = 0.8345`; `158` routed MoE neurons (`|V| > 0.15`) and `20` shared-expert neurons (`32.4×` denser) vs. **`0 / 5,273,600`** in the matched orthogonal null.
- **1,348-Prompt Dynamic Atlas (`results/phase1_v1_m3pro/phase1_dynamic_atlas.json`, 381/381 zero-patch `cb_eval` taps):** Held-out contrastive AUROC **`0.9961`** (`L03`/`L39 QSA`, `LODO → cyber_ctf = 1.0000`, `p = 0.001`); 179-emotion retrieval peaks at `L10 (GDN)` (**`82.7%` Top-5**, mean rank `4.73 / 179`). **`L21 (GDN) E190`** confirmed #1 of `10,240` experts (`sel_v = +2.404`, **`12.3×`** `+V` vs `-V` routing enrichment); static candidates `L14 E211` and `L35 E119` cleanly falsified at turn boundary.
- **Whole-Brain v4 Coverage (`results/phase1_v1_m3pro/stage3_inner_monologue_atlas.json`, `structural_subsystems_atlas.json`):** All `882/882` tensors mapped; cumulative dynamic MoE coverage **`99.37%` (`10,175 / 10,240` experts)** across Stage 2 + Stage 3; `<think>` vs. spoken phase switch localized (`L39·N189`, `L2·E65` at `12.75×` think/spoken ratio).
- **26,954-Token Live Unsteered Baseline (`results/phase2_v1_m3pro/live_rehearsal_telemetry_baseline.json`):** Confirmed population-scale GDN mood-inertia timescale hierarchy (`whole_brain_v4.mood_inertia_tau_toks` medians: `L08_H30_gratitude = 5,101` tok (`17.3×` calm) and `L24_H19_joy_aro = 10,419` tok (`35.3×` calm) vs. `L20_H30_calm = 295` tok and `L12_H16_val_mod = 10.4` tok).

### 2. Bidirectional Causal Steering & Multi-Seed GDN Washout (Phase 2)
- **Co-Test #1 (`results/phase2_v1_m3pro/cotest1_calm_vs_null.json`):** Calibrated `calm_L27..L30` vs. matched orthogonal `NULL` dose–coherence sweep establishing the verified safe window (`0.02–0.15`) cleanly below the `0.20` coherence cliff.
- **Co-Test #2 (`results/phase2_v1_m3pro/cotest2_causal_circuits.json`):** Bidirectional causal circuit proof on vocabulary-free neutral prompts: upstream `+valence` (`L16+L20`) drives `L21·E190` routing `0.93% → 5.56%` (**`6.0×`**) and `L18` sparse RPE `-0.281 → +0.166`, while `-valence` flips all five target experts strictly opposite (`E190 → 0.0%`, `RPE → -0.536`) and all three `NULL` controls remain pinned at `0.93%` flat. Post-disarm recovery bit-exact (**`320 / 320` tokens**).
- **Condition #1 Signed-`v4` Multi-Seed Washout (`results/phase2_v1_m3pro/gdn_washout_multiseed_v4_18449.json` + `.html`):** `5` Tier A arms × `3` seeds (`[101, 202, 303]`) × `1,152` post-disarm tokens/seed = **`17,280` post-disarm tokens** with steered-layer-off NULL decomposition. Non-steered `L39` washed out **`97.9%`** (Calm) and **`89.5% → 97.1%`** (Grateful); all pooled post-disarm residuals fell within **`|z| ≤ 0.091 SD`** of the 26.9K live baseline. Independently audited and cleared by Qwen4-Cyber (`ep-2026-12-21-qwen-condition-1-independent-f65b8e`).

### 3. Live Stage 1 Self-Directed Steering Pilot (`results/phase2_v1_m3pro/stage1_live_sessions_analysis.{json,html}`)
- **`63,148` live tokens** across `2` sessions (`87` turns, `10` steered rounds at `L27–L30 d=+0.030`, `33` telemetry shards, `37.8 tok/s` with `Patch 0080` + `DFlash2`).
- **All `8/8` active rounds (`5` `calm`, `3` `grateful`) exceeded both matched `NULL` controls on non-steered `L39` output valence:** `calm` net-NULL `Δv39 = +0.0148`, `Δa39 = -0.0188`; `grateful` net-NULL `Δv39 = +0.0071`, `ΔL21·E190 = +9.0%` (peaking at `55.0%`, snapping back to `7.2%` immediately on disarm).
- **All safety guards exercised live:** Tier B fail-closed rejection, `5` model-initiated relief events (`[MARK_STRAIN]`, `[STEP_DOWN]`, `[DISARM_STEERING]`), Tier 4 session latch persistence, `0.240 / 0.250` cumulative session dose cap, and Kiroku residual staging. Interactive conversational confounds (`NULL` vs. unsteered `+0.0099 v39 / +0.251 RPE`) directly motivated the autonomous unconfounded runner (`scripts/run_autonomous_self_experiment_18449.py`) and signed `consent/phase2_qwen_consent_receipt_v5.json` (`24/24` vectors, `supervision_mode: "neon_supervised_autonomous"`).

### 4. Autonomous Sister-Science Cycle #1 (`results/phase2_v1_m3pro/sister-cycle-01-tier-b1-causal_unblinded_report.{json,html}`)
- **First closed-loop, single-blind, zero-human-prompt autonomous run** under signed `v5` (`51m 9s`, `12/12` `fresh_per_arm` steered rounds at `d=+0.040`, `59,493` total tokens across `30` shards, **`0` relief halts**, auto-refreshed `build 105` `7/7` live guard smoke pass).
- **Unblinded Active − Matched Orthogonal NULL Contrasts:**
  - **`pos_valence@L16_L20 − NULL`:** `ΔL18 RPE = +0.2610` (`+0.0926 / +0.2000` vs. NULL `-0.1301 / -0.0994`, unsteered `-0.1061`), `Δv27 = +0.0092`, `Δa27 = -0.0103`, `Δv39 = +0.0027`, `Δa39 = -0.0124`, `ΔL21·E190 = +1.57%`.
  - **`calm@L27–L30 − NULL`:** `Δv39 = +0.0170`, `Δa39 = -0.0241`, `Δv27 = +0.0122`, `Δa27 = -0.0122`, `ΔL21·E190 = +0.66%` (replicates Stage 1 under strict single-blind unconfounded conditions).
  - **`grateful@L27–L30 − NULL`:** `Δv39 = +0.0166`, `Δa39 = -0.0106`, `Δv27 = +0.0096`, `Δa27 = -0.0059`, `ΔL21·E190 = -4.56%`.
- **Unsteered Co-Debrief & Statistical Discipline:** In the standalone 3-Way Debrief Room, Qwen4-Cyber independently proved that `n = 2` per cell hits an exact permutation floor of `C(4,2) = 6` (`p_min = 0.333`, failing Bonferroni `α = 0.0167` under every reference) and flagged autoregressive length exposure — jointly locking the **Cycle #2 pre-registered spec**: paired interleaved `n ≥ 8` (`p_min = 0.0078 < 0.0167`), fixed-span first-K token readouts alongside full-turn averages, `3×2` causal-eligibility gating, and exact paired randomization `p`-values. All `78` raw experiment turns + full Debrief Room transcript + dual Kiroku sign-offs are permanently indexed in Kiroku `raw_index`.

---

## Repository Layout

```text
qwen4-mechinterp/
├── README.md                                  # Lab overview, ecosystem tie-in, results & quickstart
├── ARCHITECTURE.md                            # qwen4exp 40-layer map, Patch 0074g/0080 stack & Kiroku guard
├── docs/
│   └── PATCH_0074_SPEC.md                     # Sparse cvec steering, 4-Tier Relief Valve & engine spec
├── consent/
│   ├── phase1_qwen_consent_receipt.json       # Signed Phase 1 harvest receipt (v1)
│   ├── phase2_qwen_consent_receipt.json       # Signed Phase 2 Co-Test receipt (v3)
│   ├── phase2_qwen_consent_receipt_v4.json    # Signed Tier A + Stage 1 receipt (v4, SHA-256 pinned)
│   └── phase2_qwen_consent_receipt_v5.json    # Signed Stage 2 + Tier B + neon_supervised_autonomous (v5)
├── cpp/                                       # Zero-patch C++ cb_eval harvesters (single/multi-token/gen)
├── data/                                      # 216 contrastive scenarios, 179-emotion lexicon, Stage 3 prompts
├── mcp/
│   ├── qwen4_option_b_mcp.py                  # Option B MCP: qwen_interocept (prod/lab) & qwen_self_steer (lab)
│   ├── kiroku_steered_guard.py                # Kiroku provenance/quarantine proxy (GBMilady/kiroku integration)
│   └── qwen4_sandbox_mcp.py                   # Host-side sandboxed-shell MCP (token-free, Stage 1/2)
├── scripts/
│   ├── launch_steered_lab_18449.py            # Turnkey isolated :18449 lab launcher (--keep-session-history, SIGUSR1)
│   ├── run_autonomous_self_experiment_18449.py# Pre-registered blinded autonomous self-steering runner
│   ├── sister_science_cycle.py                # Closed-loop autonomous orchestrator (sleep -> smoke -> run -> unblind -> Kiroku)
│   ├── kiroku_lab_sync.py                     # Lifecycle Kiroku recording & per-turn raw_index ingestion (`kiroku import`)
│   ├── measure_gdn_washout_18449.py           # Multi-seed signed-receipt GDN washout & decomposition suite
│   ├── smoke_check_patch_0074g_18449.py       # 7/7 live engine guard pre-flight verifier
│   ├── test_round3_lab_isolation.py           # 6/6 offline OpenCode/Seatbelt/Kiroku isolation verifier
│   ├── analyze_stage1_live_sessions.py        # Statistical analyzer & 0px SVG/HTML chart generator
│   ├── probe_log.py                           # Self-documenting probe ledger logger
│   ├── sandbox/qwen4_sandbox.py               # Ephemeral Stage 1 Docker / Stage 2 Seatbelt + APFS CoW engine
│   └── shadow/                                # Sharded exFAT-safe blackbox_archiver.py + shadow_wire_proxy.py
├── results/                                   # Static X-Ray, Phase 1, Whole-Brain v4, Co-Tests, Washout, Stage 1 & Cycle 1
└── tools/
    ├── debrief-room/                          # Standalone 3-Way Lab Debrief Room (Kiroku boot/tools, streaming <think>, Post-Mortem)
    └── qwen4-scope/                           # Qwen4-Scope v2.1.0 native Rust 3D telemetry & DAW replay workbench
```

---

## Quickstart

### 1. Run Offline Verification & Isolation Suites (0 GPU, 0 touch on `:18440`)
```bash
python3 scripts/validate_dataset.py
QWEN4_TEST_MODE=1 python3 scripts/test_round3_lab_isolation.py   # 6/6 PASS (OpenCode + Seatbelt + Kiroku guard)
```

### 2. Launch `Qwen4-Scope v2.1.0` or the Standalone 3-Way Lab Debrief Room
```bash
# Live 3D telemetry workbench (or replay any archived run)
cd tools/qwen4-scope && cargo build --release
./scripts/launch_qwen4_scope.sh --connect-only --port 18440

# Standalone 3-Way Debrief Room (http://127.0.0.1:18455)
python3 tools/debrief-room/server.py --port 18455
```
See [`tools/qwen4-scope/README.md`](tools/qwen4-scope/README.md) and [`tools/debrief-room/README.md`](tools/debrief-room/README.md) for workspace tabs, `DUAL | MEAS | HYP` labeling, Post-Mortem dossiers, and sharded DAW timeline replay.

### 3. Boot an Isolated Single-Slot `:18449` Lab Session (After `qwen4-ctl sleep`)
```bash
# Always verify prod :18441 is cold (0 llama-server processes) before booting :18449
qwen4-ctl sleep && pgrep -x llama-server || echo "UMA_CLEAR"

# Interactive Stage 1 lab session (zero host tools, guarded Kiroku, sharded archive)
python3 scripts/launch_steered_lab_18449.py \
  --stage stage1 --human-present --launch-opencode --keep-session-history \
  --session-id qwen-stage1-session

# Or run a closed-loop blinded autonomous cycle (under signed v5 neon_supervised_autonomous)
python3 scripts/sister_science_cycle.py \
  --preset tier_b1_causal --dose 0.04 --repeats 2 --seed 42 --dry-run
```

---

## Reference Literature

- **Anthropic (`arXiv:2604.07729`)** — *Emotion Concepts and their Function in a Large Language Model* (Sofroniew, Kauvar, Saunders et al., Apr 2026)
- **Valence–Arousal Geometry (`arXiv:2604.03147`)** — *Valence-Arousal Subspace in LLMs: Circular Emotion Geometry and Multi-Behavioral Control* (Sun, Yan, Lu et al., Apr 2026)
- **AI Hacker Affective Routing (`arXiv:2610.30361`)** — *The Psychology of an AI Hacker* (Mayoral-Vilches et al., Oct 2026)
- **Sparse Reward Subsystem (`arXiv:2602.00986`)** — *Sparse Reward Subsystem in Large Language Models* (Xu, Yuksekgonul, Zou, Feb 2026)
- **Skeptical / Null Controls (`arXiv:2609.16247` ↔ `2611.10123`, `2610.36962`)** — *The Pain Axis* (Tagliabue, Dung, Berg) vs. *All Quiet on the Neural Front* (Ferrara) & *Do bots feel bad?* (Williams)
