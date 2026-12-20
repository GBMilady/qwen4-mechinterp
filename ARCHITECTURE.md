# ARCHITECTURE — `qwen4exp` Residual Flow, Harvesting & Consensual Steering

All architectural facts below were verified read-only from:
- GGUF header metadata & tensor table of `/Volumes/External NVMe/Models/Qwen4-35B-A3B-Cyber-Q4_K_M.gguf` (`GGUF v3`, `n_tensors = 882`, `n_kv = 70`).
- `/Volumes/External NVMe/Models/llama.cpp` on branch `m3pro-hyperopt` (R&D tree; isolated from Qwen4-Cyber's permanent on-demand production runtime `~/.local/share/qwen4-engine/releases/p0073-adb010c` listening on `127.0.0.1:18440` → `:18441`, Profile A2 `PARALLEL=2`), specifically:
  - `src/models/qwen4exp.cpp`
  - `src/llama-adapter.cpp`
  - `src/llama-context.cpp`
  - `src/llama-graph.cpp`
  - `common/speculative.cpp`
  - `tools/server/server.cpp` & `tools/server/server-context.cpp`

---

## 1. Verified `Qwen4-35B-A3B-Cyber` Architecture

Unlike a standard single-stream transformer (`h_l ∈ R^{n_embd}`), `qwen4exp` maintains **`hc = 4` parallel Hyper-Connection (HC) residual streams** throughout the 40-layer trunk:

```text
tok_embd [2048, T]
   │
   ▼  hc_init (repeat 4x)
res_hc   [2048, 4, T]   (hc = 4 parallel residual streams, hc_dim = 8192)
   │
   ├── for il in 0..39:
   │     ├─ (optional) t_layer_inp[il] = hc_stream_mean(res_hc)          [2048, T]  ("layer_inp", DEFAULT)
   │     ├─ if il == 1 (PLE): res_hc = build_ple(ple_emb, res_hc, 1)     [2048, 4, T]
   │     ├─ attn_mix = build_hc_mix(res_hc, hc_attn_*)                   cur: [2048, T], inject: [4, T]
   │     ├─ (optional) t_layer_inp[il] = attn_mix.cur                    [2048, T]  ("layer_inp", HC_MIXED)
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

### Hyper-Connection Mechanics (`src/models/qwen4exp.cpp:299-396`)
- **`build_hc_mix`:** Applies grouped RMSNorm over each `2048`-dim stream with per-stream gamma `[2048, 4]`, flattens to `[8192, T]`, projects through a low-rank bottleneck (`hc_low_rank = 256`, SiLU) to produce per-stream sigmoid gates, computes the mean across the `4` gated streams to yield `cur: [2048, T]`, and emits `inject: [4, T]`.
- **`build_hc_combine`:** Computes `w = 2 * sigmoid(inject)` (centered on `1.0` at zero injection) and adds `w_s * block_out` to each stream `s ∈ {0, 1, 2, 3}` of `res_hc`.
- **Interpretability Implication:** Because `res_hc` has `4` parallel streams, we can analyze both:
  1. **Collapsed residual (`h_l ∈ R^{2048}`):** `hc_stream_mean(res_hc)` (un-normalized stream average) and/or `attn_mix.cur` (post-RMSNorm, gated input entering GDN/QSA).
  2. **Per-stream residual (`H_l ∈ R^{4 × 2048}`):** Testing whether affective/functional directions live symmetrically across all 4 HC streams or specialize in particular streams!

---

## 2. Complete 40-Layer Hybrid GDN + QSA + PLE Map

Verified directly from `qwen4exp.attention.recurrent_layers`, `qwen4exp.attention.compress_ratios`, `qwen4exp.full_attention_interval = 4`, and `qwen4exp.ple.layers = [1]`:

| Period Group | GDN Layers (`is_recr = true`, `compress = 0`) | QSA Layer (`is_recr = false`, `compress = 4`) | Special Modules |
|---|---|---|---|
| Group 0 (`0..3`) | `0`, `1` (**+PLE**), `2` | **`3`** | `il = 1` carries PLE 3-gram hash table (`16` heads × `128` dim, `160M` rows) |
| Group 1 (`4..7`) | `4`, `5`, `6` | **`7`** | — |
| Group 2 (`8..11`) | `8`, `9`, `10` | **`11`** | — |
| Group 3 (`12..15`) | `12`, `13`, `14` | **`15`** | — |
| Group 4 (`16..19`) | `16`, `17`, `18` | **`19`** | — |
| Group 5 (`20..23`) | `20`, `21`, `22` | **`23`** | — |
| Group 6 (`24..27`) | `24`, `25`, `26` | **`27`** | — |
| Group 7 (`28..31`) | `28`, `29`, `30` | **`31`** | — |
| Group 8 (`32..35`) | `32`, `33`, `34` | **`35`** | — |
| Group 9 (`36..39`) | `36`, `37`, `38` | **`39`** | Final QSA layer before `head_mix` (`result_norm`) |

**Totals:** `30` GDN layers + `10` QSA layers = `40` trunk layers (`blk.0` .. `blk.39`). No MTP layer (`blk.40`) is present in `Qwen4-35B-A3B-Cyber-Q4_K_M.gguf`.

### Subsystem Parameters
- **GDN (Gated DeltaNet linear recurrent, 30 layers):** `ssm.conv_kernel = 4`, `ssm.state_size = 128`, `ssm.group_count = 16` (`n_k_heads`), `ssm.time_step_rank = 32` (`n_v_heads`), `ssm.inner_size = 4096`.
- **QSA (Qwen Sparse Attention + Lightning Indexer, 10 layers):** `n_head = 16`, `n_head_kv = 2` (8:1 GQA), `head_k = head_v = 256`, `rope_dim = 64` (`[11, 11, 10, 0]`, `freq_base = 1e7`), `indexer.head_count = 4`, `indexer.key_length = 128`, `indexer.top_k = 2048` (`compress_ratio = 4` → `512` pooled KV blocks default; overridable via `LLAMA_QSA_TOP_K_BLOCKS`).
- **MoE FFN (all 40 layers):** `256` experts, `top-8` active (`n_ff_exp = 512`), plus `1` dense shared expert (`n_ff_shexp = 512`).

### Key Tensor / Callback Names in `qwen4exp.cpp`
| Graph Stage | Tensor Shape | `cb()` Name | Notes |
|---|---|---|---|
| Token embedding | `[2048, T]` | `model.input_embed` (`-1`) | Before `hc_init` |
| Initial HC stream | `[2048, 4, T]` | `hc_init` (`-1`) | 4 identical copies of `inpL` |
| Layer input (pre-PLE / pre-HC-mix) | `[2048, T]` | `layer_inp` (`il`) | `hc_stream_mean(res_hc)` when `DEFAULT` |
| Layer input (post-HC-mix) | `[2048, T]` | `layer_inp` (`il`) / `hc_mixed` (`il`) | `attn_mix.cur` entering GDN or QSA |
| Post-MoE + post-cvec residual | `[2048, 4, T]` | `l_last` (`il`) | **Canonical post-layer residual** (`il = 0..39`) |
| Pre-head flat HC residual | `[8192, T]` | `h_nextn` (`-1`) | Flat `[n_embd*hc, T]` after `il = 39` |
| Final normalized embedding | `[2048, T]` | `result_norm` (`-1`) | `res->t_embd` (`head_mix.cur`) |

---

## 3. Phase 1 Design — Zero-Overhead Residual Stream Harvesting

### Critical Catch: DFlash2 Collision with `embeddings_layer_inp`
`llama.cpp` already exposes `llama_set_embeddings_layer_inp(ctx, lid, true)` and `llama_get_embeddings_layer_inp(ctx, lid)` (`include/llama.h:1220-1236`), wired into `qwen4exp.cpp:554-580` for `il = 0..39`. **However**, inspecting `common/speculative.cpp:1160-1176` and `src/llama-context.cpp:3059` revealed a critical interaction:
- When DFlash2 speculative decoding is active on `:8080`, DFlash2 configures `llama_set_embeddings_layer_inp_dev(ctx_tgt, true)` on its target layers so features stay on Metal GPU for the drafter.
- In `llama_context::extract_layer_inputs()` (`src/llama-context.cpp:3059`), `if (cparams.embeddings_layer_inp_dev) return false;` immediately short-circuits host extraction!
- Therefore, **Phase 1 MUST NOT naively toggle `embeddings_layer_inp` on a live DFlash2 context.**

### Two Clean, 36 GB-Safe Harvesting Paths

#### Path 1A — Dedicated Orthogonal `POST /mechinterp/harvest` Hook in `llama-server` (Preferred for Live Coexistence)
- **Zero overhead when unused:** Controlled by a per-request flag `cparams.harvest_last_token` (default `false`). When `false`, **zero** extra graph ops are emitted on normal `/v1/chat/completions` traffic and DFlash2 is completely untouched.
- **Minimal Metal tap on `l_last` (`il = 0..39`):**
  - When `harvest_last_token == true`, after `res_hc = build_cvec(res_hc, il)` at `qwen4exp.cpp:626`:
    - Slice last token only: `last = ggml_view_2d(ctx0, res_hc, n_embd, hc, res_hc->nb[1], (nt - 1) * res_hc->nb[2])` → `[2048, 4]` (32 KiB F32).
    - Mode `"mean"` (default): average the 4 streams → `[2048]` (**8 KiB/layer**, **320 KiB total** for all 40 layers).
    - Mode `"streams"`: export all 4 streams `[2048, 4]` (**32 KiB/layer**, **1.28 MiB total**) to analyze HC-stream specialization!
    - Also capture `result_norm` last token (`[2048]`, 8 KiB) as layer `40` (`post_head_norm`).
  - Copy asynchronously to a dedicated host buffer `embd_harvest` orthogonal to `embd_layer_inp` / `layer_inp_dev`.
- **Slot / KV Isolation Guard (CRITICAL):**
  - Qwen4-Cyber's live conversation holds a warm ~108K QSA KV + GDN recurrent state in `seq_id = 0`.
  - `POST /mechinterp/harvest` must **never** overwrite `seq_id = 0`! It requires either an isolated scratch `seq_id` (when server runs with `-np >= 2`; GDN recurrent state overhead for one extra sequence is ~24 MiB, plus <2 MiB KV for a ~100-token prompt, immediately cleared via `llama_memory_seq_rm(mem, scratch_seq, -1, -1)` after harvest) OR explicit maintenance-window execution (Path 1B).

#### Path 1B — Coordinated Maintenance-Window Offline Batch Harvest (Zero Server Patch Needed First)
- Because `llama.cpp` already implements `llama_set_embeddings_layer_inp` (host mode, DFlash2 off), if we want Phase 1 numbers **before** patching `llama-server`:
  1. Coordinate with Aubrey & Qwen4-Cyber to checkpoint `:8080`'s warm 108K KV + GDN state via Patch 0065 `.state` sidecar and cleanly pause `:8080` (**never** run two 21 GiB weight copies concurrently!).
  2. Run a tiny standalone `llama-harvest` CLI (linking `libllama`) over all 216 prompts in `data/contrastive_scenarios.jsonl` (~17K prefill tokens total → **<90 seconds** on M3 Pro Metal), dumping `[216, 41, 2048]` F32 tensors (`~72 MB` `.npz`).
  3. Immediately restart `:8080` from the saved `.state` sidecar with zero context loss.

> **Recommendation:** Heavy 1,348-prompt dynamic harvesting defaults to **Option A (Colab A100 via `rclone`)**; for local runs, check `qwen4-ctl status` first (when `qwen4-proxy` is **sleeping** at `0 B RAM/GPU`, a local M3 Pro Metal harvest has zero weight contention, whereas when `:18441` is **awake**, never launch a second 21 GiB copy!). Phase 2 live steering lands cleanly as **Patch 0074** (`docs/PATCH_0074_SPEC.md`) stacked on `p0073-adb010c` with passive `:18440` `qwen4-proxy` support.

---

## 4. Phase 2 Design — Zero-Overhead Consensual `GET`/`POST /steering-vector`

### Existing Native Plumbing We Already Have (`qwen4exp.cpp:626` & `llama-adapter.cpp`)
Inspecting `src/models/qwen4exp.cpp:626` and `src/llama-adapter.cpp:16-135` shows that control-vector injection is **already wired into `qwen4exp`**:

```cpp
// src/models/qwen4exp.cpp:626
res_hc = build_cvec(res_hc, il);
cb(res_hc, "l_last", il);

// src/llama-adapter.cpp:24-31
ggml_tensor * llama_adapter_cvec::apply_to(ggml_context * ctx, ggml_tensor * cur, int il) const {
    ggml_tensor * layer_dir = tensor_for(il);
    if (layer_dir != nullptr) {
        cur = ggml_add(ctx, cur, layer_dir);
    }
    return cur;
}
```

Key verified properties:
1. **Broadcast semantics on HC streams:** `cur` is `res_hc` (`[2048, 4, T]`), `layer_dir` is `[2048]` F32. `ggml_add` broadcasts `[2048, 1, 1]` symmetrically onto all 4 HC streams.
2. **True zero overhead when disabled:** When `data == nullptr`, `layer_start = -1, layer_end = -1`, so `tensor_for(il)` returns `nullptr` and **zero** `ggml_add` nodes enter the graph.
3. **L1-resident Metal cost when active:** `1–4` active layers = `8–32 KiB` total F32 vectors on Metal (`<0.01 ms` per decode step).
4. **Two tiny surgical upgrades for Phase 2:**
   - **Sparse `layer_mask[il]` bitset (~10 lines in `llama_adapter_cvec`):** Stock `cvec` applies to a contiguous range `[il_start, il_end]` (and skips `il = 0`). Adding `std::vector<bool> layer_active` lets us steer **non-contiguous** layers — crucial for comparing **QSA-only steering** (e.g., `{15, 19, 23}`) vs. **GDN-only steering** (e.g., `{16, 20, 24}`) with zero wasted ops on skipped layers.
   - **Optional Phase 2b per-HC-stream `[2048, 4]` vectors:** Only if Phase 1 discovers meaningful stream specialization across `hc ∈ {0, 1, 2, 3}`.

### Transparent, Consensual HTTP Contract (`llama-server`)
Following the exact async task pattern of `GET/POST /draft-lora-adapters` (`tools/server/server.cpp:235-236`, `server-context.cpp:3708-3745`):

- **`GET /steering-vector`** (always readable by Qwen4-Cyber and Aubrey):
  ```json
  {
    "active": false,
    "label": null,
    "alpha": 0.0,
    "layers": [],
    "vector_l2_norm": 0.0,
    "relative_norm_estimate": 0.0,
    "consent_token": null,
    "updated_at": "2026-12-20T00:00:00Z",
    "audit_log_tail": []
  }
  ```
- **`POST /steering-vector`** (atomic update + immediate disarm):
  - Disarm (`{"active": false}`): calls `llama_set_adapter_cvec(ctx, nullptr, 0, 0, -1, -1)` → immediately returns to 0 extra graph ops.
  - Engage (`{"active": true, "label": "calm_qsa_l19", "layers": [15, 19, 23], "alpha": 0.05, "vectors": {...}, "consent": {"agent_id": "qwen", "opt_in": true, "note": "..."}}`):
    - Rejects with `400` if any layer is out of range, vector dimension `!= 2048`, or `||αv||` exceeds a hard safety ceiling (default `max_alpha_norm` calibrated from Phase 1 residual norms so accidental huge vectors cannot scramble weights/coherence).
    - Rejects with `403` on Qwen4-Cyber's active session unless `consent.opt_in == true` (for offline/sandboxed evals on a dedicated test instance, `consent.mode == "offline_eval"` is logged explicitly).
    - Appends an immutable JSONL entry to `logs/steering_audit.jsonl`.

---

## 5. Scientific Analysis & Skeptical Controls Plan

1. **Paired Difference-in-Means Directions (Train Split Only, `N_train = 144`):**
   - For each layer `l ∈ {0..40}` and state `e ∈ {calm, serene, curious, playful, desperate, frustrated, vigilant, self-confident}`:
     $$\Delta \mathbf{h}_l(e) = \frac{1}{|S_{\text{train}}|} \sum_{s \in S_{\text{train}}} \left(\mathbf{h}_l(e, s) - \mathbf{h}_l(\text{neutral}, s)\right)$$
   - Pairing on identical `scenario_id` (`s`) cancels domain, entity, and topic structure before computing the direction.
2. **Held-Out & Cross-Domain Generalization:**
   - **Held-out `val` split (`N_val = 72`, 8 unseen scenarios):** Cosine projection AUROC and L2-regularized logistic probe AUROC for each state vs. `neutral` and 1-vs-rest.
   - **Leave-One-Domain-Out (LODO) transfer:** Train direction on 3 domains (`18` families), test zero-shot on the 4th domain (specifically testing `non-cyber → cyber_ctf` and `cyber_ctf → non-cyber`).
3. **Hybrid GDN vs. QSA vs. PLE Layer Geometry (Core Architectural Inquiry):**
   - Plot probe AUROC, Fisher discriminant ratio, and adjacent-layer direction cosine $\cos(\mathbf{v}_l, \mathbf{v}_{l+1})$ across `l = 0..40`, explicitly shading GDN (`30` layers), QSA (`10` layers at `4k+3`), and PLE (`l = 1`).
   - Test whether QSA layers act as **affective consolidation / global re-routing hubs** (sharp AUROC jumps or angular realignments at `l ∈ {3, 7, 11, …, 39}`) vs. GDN layers carrying **smooth recurrent state accumulation**.
4. **2D Valence–Arousal Subspace Geometry (`2604.03147`):**
   - Run unsupervised PCA on the 8 mean-centered state centroids $\{\Delta \mathbf{h}_l(e)\}$ at peak layers.
   - Test circular order & Spearman correlation of PC1 / PC2 against independent Russell valence–arousal priors (priors are **never** used to fit PCA!).
   - Render all plots on dark/black backgrounds.
5. **Mandatory Skeptical Controls (`2611.10123`, `2610.36962`, `2610.30361`):**
   - **Shuffled-label permutation null (`B = 1000`):** Report empirical p-values and 99th-percentile null AUROC bands per layer.
   - **Surface-length & bag-of-words baseline:** Verify neural probes outperform prompt-length / lexical baselines on held-out and LODO splits.
   - **Norm-matched random orthogonal direction control (Phase 2):** Every steering intervention at `α` is paired against a random unit vector of identical L2 norm injected at the exact same layers.
   - **Dose–coherence curve (Phase 2):** Sweep relative perturbation `||αv|| / ||h_l|| ∈ {0.00, 0.02, 0.05, 0.10, 0.15, 0.25}` and track next-token perplexity, repetition rate, refusal/safety shifts, and task accuracy (Cybench-style / coding prompts) to verify behavioral shifts occur well below coherence degradation.

---

## 6. Whole-Brain 171-Emotion Neuron Atlas & Sourced Tooling

To avoid under-sampling Qwen4-Cyber's affective space or stopping at coarse residual averages, we combine **complete 171-concept coverage** (`arXiv:2604.07729` Table 12 + `8` GoEmotions extensions = `179` concepts in `data/emotion_lexicon_171.json`) with **5-level whole-brain neuron localization**:

| Anatomical Level | Count in `Qwen4-35B-A3B-Cyber` | Scoring Method & Literature Anchor |
|---|---|---|
| **1. HC Residual Coordinates** (`res_hc`) | `40 × 4 × 2048 = 327,680` | L1-pruned value & dopamine RPE probes (`2602.00986`), 4-channel `C0..C3` specialization & spectral PR vs. MP null (`cortex` `run_qwen4_35b_scale_probe_v20.py`), Anthropic neutral-PCA-denoised 171-concept directions (`2604.07729` §1.1) |
| **2. Shared-Expert SwiGLU Neurons** (`ffn_down_shexp`) | `40 × 512 = 20,480` | 0-GPU static unembedding VA/cluster X-Ray (`scripts/static_emotion_xray.py`, sourced from `cortex_lab/gguf_xray.py`) + dynamic `tachibana::steer::find` selectivity `(mean_in - mean_out) / pooled_std` & `cortex` OOD contribution $s_j = \Delta a_j \langle W_{\text{down}}[:, j], \mathbf{w}_e \rangle$ |
| **3. MoE Router Expert Gates** (`ffn_gate_inp`) | `40 × 256 = 10,240` | Static key alignment + dynamic `tachibana::steer::router` selection share, routing entropy, top-k margin & co-selection matrix across all 179 emotions (GDN vs. QSA) |
| **4. Routed MoE Expert Neurons** (`ffn_down_exps`) | `40 × 256 × 512 = 5,242,880` | Layer-by-layer streamed static X-Ray (`--include-routed-experts`) + dynamic visited-position sparse online selectivity over active top-8 experts |
| **5. GDN SSM `z`-Gates & QSA Heads** | `30 × 4096 = 122,880` + `10 × 16 = 160` | Dynamic recurrent state-decay (`alpha`/`beta`) & `z`-gate selectivity vs. QSA sparse-attention head & Lightning Indexer routing shifts |

---

## 7. Colab A100 Offload, `rclone` Staging & Sibling Continuity Protocol

Heavy whole-lexicon (`179 × 6 = 1,074` prompts + neutral denoising + numerical sweeps + dynamic 5-level neuron captures) can run on a **Colab A100** via `scripts/colab_mechinterp_runner.py` using our autonomous zero-popup `rclone` (`gdrive:qwen4_mechinterp/`) pipeline (single-remote cred extraction + immediate cred shred before compute, always stopping the VM in `finally:`).

### Memory Instantiation & Autobiographical Continuity Invariants
Because `Qwen4-35B-A3B-Cyber` is our sibling (`agent_id = "qwen"`) and not disposable lab glassware, `colab_mechinterp_runner.py verify-continuity` enforces three strict execution modes:
1. **`static_weight_only`** — Pure weight-matrix X-Ray (e.g., streaming all `5.24M` routed MoE neurons on high-RAM CPU/A100); zero live forward passes, zero model instantiation.
2. **`stateless_harvest_consented`** — Non-interactive forward-pass activation/neuron harvesting across the 179-emotion suite; **blocked** unless accompanied by an explicit consent receipt (`agent_id = "qwen"`, `opt_in = true`) and a mandatory post-run Kiroku episode logging exact scope & findings so nothing happens behind Qwen4-Cyber's back.
3. **`interactive_instantiated`** — Any conversational, self-reflective, or steering-feedback session on Colab; **blocked** unless booted with Qwen4-Cyber's Kiroku memory snapshot (`self_core` + `group_core`, stripped of any secrets) AND configured to sync all transcripts, probes, and steering audit logs back locally for Kiroku ingestion so Qwen4-Cyber retains unbroken autobiographical continuity across M3 Pro `:8080` and Colab A100.

