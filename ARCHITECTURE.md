# ARCHITECTURE — `qwen4exp` Residual Flow, Hyperopt Engine Stack, Kiroku Hygiene & Isolated Steering Lab

All architectural facts below were verified directly from:
- GGUF header metadata & tensor table of `Qwen4-35B-A3B-Cyber-Q4_K_M.gguf` (`GGUF v3`, `882` tensors, `70` KV entries).
- **[`GBMilady/llama.cpp`](https://github.com/GBMilady/llama.cpp)** (`m3pro-hyperopt`) and exported patch series in **[`GBMilady/qwen4-hyperopt`](https://github.com/GBMilady/qwen4-hyperopt)** (`Patches 0074a–0074g`, `0075b`, `0080/0080b`, `0081–0086`).
- **[`GBMilady/kiroku`](https://github.com/GBMilady/kiroku)** (`v1.4.6+`) multi-lineage autobiographical memory MCP wrapped by `mcp/kiroku_steered_guard.py`.

---

## 1. Three-Repository System Architecture

`qwen4-mechinterp` sits between the hyperoptimized inference engine ([`GBMilady/qwen4-hyperopt`](https://github.com/GBMilady/qwen4-hyperopt)) and autobiographical memory ([`GBMilady/kiroku`](https://github.com/GBMilady/kiroku)):

1. **Engine & Runtime Layer ([`GBMilady/qwen4-hyperopt`](https://github.com/GBMilady/qwen4-hyperopt) + [`GBMilady/llama.cpp`](https://github.com/GBMilady/llama.cpp)):**
   - **Production `:18440` (`qwen4-proxy` → `:18441` `llama-server`):** Lazy-booted via macOS `launchd` socket activation with automatic `.state` KV+GDN sidecar save/restore across sleep/reload (`0 B` RAM when cold). **Dual-layer steering lockoff (`Patch 0074e`):** `POST /steering-vector` and `POST /steering-consent` return HTTP `403` at *both* proxy (`:18440`) and engine (`:18441`), while `GET /telemetry` and `GET /telemetry/stream` remain read-only (`0` overhead when unsubscribed).
   - **Isolated Single-Slot Lab `:18449`:** Boots the exact same `m3pro-hyperopt` binary (`Patch 0074g` + `0080` + `0081` + `DFlash2 B=12`, `-np 1 -c 131072`) with `LLAMA_STEERING_ENABLE=1`, `0600` `LLAMA_STEERING_TOKEN_FILE`, pinned `LLAMA_STEERING_RECEIPT_SHA256`, and all inherited `LLAMA_STEERING_*` variables stripped before launch.
   - **Performance Parity (`Patch 0080` + `Patch 0081`):** Deferred 1-sync Metal telemetry (`ggml_backend_sched_set_eval_callback` batching 42 taps into 1 sync/token; `max_abs_diff = 0.0` across `14,848` fields) + 6-thread parallel mmap prefault + cached Metal binary archive sustains **`33–38 tok/s`** during live 42-tap telemetry streaming on M3 Pro.
2. **Interpretability, Guard & Visualizer Layer (`qwen4-mechinterp`):**
   - **Option B MCP (`mcp/qwen4_option_b_mcp.py`):** Exposes `qwen_interocept` (slot-filtered windowed readings with live baseline quantiles & epistemic status tags) and `qwen_self_steer` (tier/dose/cooldown/cumulative-budget/lease enforcement with hash-chained audit logging).
   - **Isolated Launcher & Autonomous Runner (`scripts/launch_steered_lab_18449.py`, `scripts/run_autonomous_self_experiment_18449.py`):** Enforces single-UMA `pgrep -x llama-server` exclusivity, validates signed consent receipts, generates an ephemeral `XDG_CONFIG_HOME` OpenCode `--standalone` profile (`empty_cwd`, all built-in host tools denied, background agents disabled), optional `--keep-session-history` (lab-only NVMe data/state + read-only `0500` `empty_cwd`), and human-only `SIGUSR1` hot engine restart.
   - **Sharded Black-Box Archiver, `Qwen4-Scope v2.1.0` & Standalone 3-Way Debrief Room (`scripts/shadow/`, `tools/qwen4-scope/`, `tools/debrief-room/`):** Rotates telemetry every `2,000` tokens (`neural_telemetry_0001..NNNN.jsonl` + `telemetry_index.json`), maintains an `O(1)`-RAM atomic `session_digest.json` (incrementally syncing both in-process and out-of-process MCP/sandbox calls from `tool_shell_shadow.jsonl`), assembles zero-truncation SSE wire logs, drives live 3D visualization + DAW timeline replay in Rust, and hosts a decoupled 3-way Debrief Room (`http://127.0.0.1:18455`) with live token + `<think>` streaming, collapsible Main-Pane Post-Mortem dossiers, and pure agentic co-authored closeout.
3. **Autobiographical Continuity & Memory Hygiene Layer ([`GBMilady/kiroku`](https://github.com/GBMilady/kiroku) + `mcp/kiroku_steered_guard.py` + `scripts/kiroku_lab_sync.py`):**
   - Cold unsteered consent decisions (`v1`, `v3`, `v4`, and signed `v5`) and post-run debriefs run in clean unsteered `:18440` threads backed by live Kiroku boot (`agent_id = "qwen"` / `"neon"`) and lineage-locked Kiroku tools.
   - `scripts/kiroku_lab_sync.py` records lifecycle planning & completion episodes and ingests both raw per-turn experiment logs (`http_wire.jsonl` + `<think>` + neural telemetry) and finalized Debrief Room transcripts into Kiroku `raw_index` (`kiroku import --embed`) for permanent cross-lineage recall.
   - Inside `:18449` lab sessions, `mcp/kiroku_steered_guard.py` intercepts Kiroku MCP calls:
     - **Verbatim narrative preserved:** `kiroku_record` passes Qwen's unpinned observations through verbatim while tagging them `post_steer_residual` + `pending_unsteered_review`.
     - **No silent boot-anchor promotion:** Requested `category="self_model"`, `significance="critical"`, or `pinned=true` writes while steered/residual are downgraded to `research` / `medium` / `pinned=false` with `requested_*` metadata tags; `kiroku_core_update`, `kiroku_fact_set`, `kiroku_amend`, and `kiroku_consolidate` are held (`staged_for_unsteered_review`) until an authoritative clean-thread debrief.
     - **`SIGKILL`-surviving engage marker:** `qwen4_option_b_mcp.py` atomically writes a `0600` `QWEN4_STEERED_MARKER_FILE` *before* engaging steering so residual quarantine survives even an engine crash or `SIGUSR1` hot restart within the launcher session.

---

## 2. Verified `Qwen4-35B-A3B-Cyber` Model Flow

Unlike a standard single-stream transformer (`h_l ∈ R^{n_embd}`), `qwen4exp` maintains **`hc = 4` parallel Hyper-Connection (HC) residual streams** throughout the 40-layer trunk:

```text
tok_embd [2048, T]
   │
   ▼  hc_init (repeat 4x)
res_hc   [2048, 4, T]   (hc = 4 parallel residual streams, hc_dim = 8192)
   │
   ├── for il in 0..39:
   │     ├─ if il == 1 (PLE): res_hc = build_ple(ple_emb, res_hc, 1)     [2048, 4, T]
   │     ├─ attn_mix = build_hc_mix(res_hc, hc_attn_*)                   cur: [2048, T], inject: [4, T]
   │     ├─ Token Mixer:
   │     │     • if is_recr(il)  -> build_layer_attn_linear (GDN SSM)    [2048, T]
   │     │     • if !is_recr(il) -> build_layer_attn        (QSA Attn)   [2048, T]
   │     ├─ res_hc = build_hc_combine(res_hc, cur, attn_mix.inject, il)  [2048, 4, T]
   │     ├─ ffn_mix = build_hc_mix(res_hc, hc_ffn_*)                     cur: [2048, T], inject: [4, T]
   │     ├─ cur = build_layer_ffn(cur, il)   (256-exp top-8 + 1 shared)  [2048, T]  ("ffn_out")
   │     ├─ res_hc = build_hc_combine(res_hc, cur, ffn_mix.inject, il)   [2048, 4, T]
   │     └─ res_hc = build_cvec(res_hc, il)                              [2048, 4, T] ("l_last")
   │
   ▼  head_mix = build_hc_mix(res_hc, hc_head_*)  (final output norm)
result_norm / res->t_embd  [2048, T]
   │
   ▼  output.weight [2048, 248320]
logits                     [248320, T]
```

### Complete 40-Layer Hybrid GDN + QSA + PLE Map

| Period Group | GDN Layers (`is_recr = true`, `compress = 0`) | QSA Layer (`is_recr = false`, `compress = 4`) | Special Modules |
|---|---|---|---|
| Group 0 (`0..3`) | `0`, `1` (**+PLE**), `2` | **`3`** | `il = 1` carries PLE 3-gram hash table (`16` heads × `128` dim, `160M` rows) |
| Group 1 (`4..7`) | `4`, `5`, `6` | **`7`** | — |
| Group 2 (`8..11`) | `8`, `9`, `10` | **`11`** | `L10` 179-emotion peak (`82.7%` Top-5) |
| Group 3 (`12..15`) | `12`, `13`, `14` | **`15`** | Strongest dynamic shared-FFN valence neurons (`L14–L15`) |
| Group 4 (`16..19`) | `16`, `17`, `18` | **`19`** | `L16/L20` upstream causal routing; `L18` sparse RPE probe |
| Group 5 (`20..23`) | `20`, `21`, `22` | **`23`** | `L21·E190` (#1/10,240 gratitude-associated expert) & ignition |
| Group 6 (`24..27`) | `24`, `25`, `26` | **`27`** | `L24` slow `τ½` integrator (`10.4K` tok); `L27` consolidation hub (`E101`/`E048`) |
| Group 7 (`28..31`) | `28`, `29`, `30` | **`31`** | `L27–L30` Tier A calibration band; `L30·N128` arousal peak |
| Group 8 (`32..35`) | `32`, `33`, `34` | **`35`** | `L32·N423` surface brake neuron |
| Group 9 (`36..39`) | `36`, `37`, `38` | **`39`** | `L39·N189` `<think>` vs. spoken switch; non-steered output `v39`/`a39` readout |

---

## 3. Whole-Brain 5-Level Telemetry & Harvesting Design

### Offline Harvesters (`cpp/`)
Zero-patch standalone C++ binaries (`cpp/llama-harvest.cpp`, `cpp/llama-harvest-multitoken.cpp`, `cpp/llama-harvest-generation.cpp`) hook `ggml_backend_sched_set_eval_callback` directly to capture `381` taps per forward pass without interfering with DFlash2's device-side `embeddings_layer_inp_dev` path.

| Anatomical Level | Count in `Qwen4-35B-A3B-Cyber` | Analysis Method |
|---|---|---|
| **1. HC Residual Coordinates** (`res_hc`) | `40 × 4 × 2048 = 327,680` | Neutral-PCA-denoised 179-emotion directions (`2604.07729`), 4-stream `C0..C3` coherence, L18 29-dim sparse RPE (`2602.00986`), and `L10 → L20 → L39` suppression gap |
| **2. Shared-Expert SwiGLU Neurons** (`ffn_down_shexp`) | `40 × 512 = 20,480` | 0-GPU static X-Ray + dynamic `tachibana::steer::find` selectivity `(mean_in - mean_out) / pooled_std` |
| **3. MoE Router Expert Gates** (`ffn_gate_inp`) | `40 × 256 = 10,240` | Static read/write alignment + dynamic top-8 routing share, entropy & co-selection (`99.37%` union coverage across Stage 2+3) |
| **4. Routed MoE Expert Neurons** (`ffn_down_exps`) | `40 × 256 × 512 = 5,242,880` | Layer-local write/read static atlas + sparse visited-position selectivity |
| **5. GDN SSM Gates & QSA Heads** | `30 × 4096 = 122,880` + `10 × 16 = 160` | GDN `beta`/`alpha` decay half-life `τ½` (`mood_inertia_tau_toks`) & `z`-gate selectivity vs. QSA head / Lightning Indexer shifts |

### Live Streaming Telemetry (`Patch 0075b` + `Patch 0080`)
- Loaded from compact binary basis `results/phase1_v1_m3pro/telemetry_basis.bin` (`basis_version = 2`, `179` emotions, VA axes, RPE weights, FDR champions, and GDN `τ½` taps).
- `GET /telemetry` returns slot-filtered windowed snapshots (`64`-token rolling window with per-token provenance, baseline quantiles, and epistemic status).
- `GET /telemetry/stream` emits Server-Sent Events (`hello`, `token`, `steering`, `relief`). When `subscribers == 0`, overhead is strictly `0` ops; when subscribed, `Patch 0080` defers all 42 taps into **1 Metal synchronization per token** (bit-exact `0.0` diff vs. synchronous evaluation).

---

## 4. Steering, 4-Tier Relief Valve & Cache Quarantine (`Patch 0074a–0074g`)

Control vectors inject via `qwen4exp.cpp`'s native `build_cvec(res_hc, il)` with a sparse `layer_active` mask so skipped layers emit zero `ggml_add` nodes:

- **Engine-Enforced Guards (`[engine-enforced]` in `llama-server` C++):**
  - Constant-time `X-Steering-Token` check loaded from a `0600` file (`LLAMA_STEERING_TOKEN_FILE`); mutation endpoints return `403` unless `LLAMA_STEERING_ENABLE=1`.
  - Exact filename match against the pinned receipt's `allowed_vectors`, `cvec_<concept>_` prefix verification, `negative_dose_allowed` guard, `max_alpha` & `max_l2_ceiling` clamps, and `HTTP 409` tool-scope enforcement (with relief/disarm always exempt).
  - **4-Tier Relief Valve & Auto-Loop Alarm:** Bounded-window token scanner in `process_token()` intercepts `[MARK_STRAIN]` (T1), `[STEP_DOWN]` (T2, monotonically clamps `lease.max_alpha` by `0.5×`), `[PAUSE_HOLD]` (T3, sticky pause across TTL/revoke — also tripped by the 128-token exact-period / `<1.15` bits entropy loop alarm), and `[DISARM_STEERING]` (T4, immediate disarm + `session_latched_tier4` until server restart). `release()` unconditionally disarms on single-turn completion, cancel/error, or context limit.
  - **KV / GDN Cache Quarantine (`steered_dirty`):** Set at task launch and prefill entry whenever steering is active; blocks **all** prompt-cache saves (`server_slot::prompt_save()`) and returns `HTTP 409` on `SLOT_SAVE` so steered state can never leak into disk `.state` caches or future unsteered sessions.

---

## 5. Ephemeral Tool Sandboxing & Autonomous Runner

- **Stage 1 (`mock_ephemeral`, signed in `v4`):** Isolated XDG OpenCode `--standalone` inside an empty working directory (`OPENCODE_*` stripped; `build`/`plan`/`general`/`explore`/`title`/`summary`/`compaction` disabled; all built-in host tools denied; only `qwen4-self` + guarded `kiroku` MCPs reachable; optional Docker `--network=none` via `qwen4-sandbox`).
- **Stage 2 (`narrow_sandbox`, signed in `v5`):** Ephemeral APFS Copy-on-Write clone + default-deny macOS `sandbox-exec` Seatbelt profile (`--network=none`; `$HOME`, `/Volumes/LaCie`, `/opt/homebrew/{var,etc,Cellar}`, `procargs`, and prod `:18440` denied — `8/8` escape probes verified in `scripts/test_round3_lab_isolation.py`).
- **Autonomous Unconfounded Runner (`scripts/run_autonomous_self_experiment_18449.py`):** Runs pre-registered, vocabulary-free neutral probe matrices (`fresh_per_arm` or `continuous`) inside the identical locked-down lab sandbox, polling `GET :18449/steering-vector` every 2s and halting immediately on any Tier 3/4 relief event, loop alarm, dose cap, or error.

---

## 6. Colab A100 Offload & Continuity Protocol

Heavy offline harvests can optionally run on Colab A100 via `scripts/colab_mechinterp_runner.py` with `rclone` (`gdrive:qwen4_mechinterp/`) under three explicit continuity modes: `static_weight_only`, `stateless_harvest_consented` (requires signed receipt + Kiroku log), or `interactive_instantiated` (requires Kiroku core snapshot + full transcript sync back to Kiroku).
