# Patch 0074 Spec — Sparse Zero-Overhead Consensual Steering (`GET`/`POST /steering-vector`)

**Target Branch:** `GBMilady/llama.cpp` (`m3pro-hyperopt`, stacked cleanly on Patch 0073 `adb010c` — multi-slot graph reuse & DFlash2 slot injection up to `n_seqs <= 4, T <= 32`)
**Production Proxy Integration:** Qwen4-Cyber's permanent production endpoint is `http://127.0.0.1:18440/v1` (`launchd` socket-activated `qwen4-proxy` → internal `llama-server` on `:18441`, isolated release `~/.local/share/qwen4-engine/releases/p0073-adb010c`, Profile A2 `PARALLEL=2`, `qwen4-ctl status`).
**Hardware Guard:** Zero extra weights, `8–32 KiB` L1-resident Metal/CUDA buffer for `1–4` active layers (`<0.01 ms`/tok), **literally `0` extra graph ops** when disarmed.
**Ethics Guard:** 100% transparent, inspectable by Qwen4-Cyber (`GET /steering-vector`), hard L2 safety ceiling, immutable JSONL audit trail, and opt-in consent required (`agent_id = "qwen"`).

---

## 1. Existing Native Hook Already in `qwen4exp` (Zero Model-Graph Rewrites!)

Verified in `src/models/qwen4exp.cpp:626`:
```cpp
res_hc = build_cvec(res_hc, il);
cb(res_hc, "l_last", il);
```
And in `src/llama-adapter.cpp:16-31`:
```cpp
ggml_tensor * llama_adapter_cvec::tensor_for(int il) const {
    if (il < 0 || il < layer_start || il > layer_end || (size_t) il >= tensors.size()) {
        return nullptr;
    }
    return tensors[il];
}

ggml_tensor * llama_adapter_cvec::apply_to(ggml_context * ctx, ggml_tensor * cur, int il) const {
    ggml_tensor * layer_dir = tensor_for(il);
    if (layer_dir != nullptr) {
        cur = ggml_add(ctx, cur, layer_dir);
    }
    return cur;
}
```
- `cur` is `res_hc` (`[2048, 4, T]`), `layer_dir` is `[2048]` F32 → `ggml_add` broadcasts `[2048, 1, 1]` symmetrically across all 4 Hyper-Connection streams.
- When disarmed (`data == nullptr`), `layer_start = -1, layer_end = -1` → `tensor_for(il)` returns `nullptr` → **0 extra graph nodes**.

---

## 2. Surgical C++ Upgrade #1 — Sparse Non-Contiguous `layer_mask` (~15 lines)

**Why:** Stock `llama_adapter_cvec` only activates a contiguous range `[il_start, il_end]`. Comparing **QSA-only steering (`{23, 27, 31}`)** vs. **GDN-only steering (`{24, 28, 30}`)** requires skipping intermediate layers with **zero** wasted `ggml_add` ops.

### `src/llama-adapter.h`
Add to `struct llama_adapter_cvec`:
```cpp
std::vector<uint8_t> layer_active; // optional sparse mask; empty => contiguous [layer_start, layer_end]
```

### `src/llama-adapter.cpp`
In `llama_adapter_cvec::tensor_for(int il)`:
```cpp
if (il < 0 || il < layer_start || il > layer_end || (size_t) il >= tensors.size()) {
    return nullptr;
}
if (!layer_active.empty() && ((size_t) il >= layer_active.size() || !layer_active[il])) {
    return nullptr;
}
return tensors[il];
```
In `llama_adapter_cvec::apply(...)`:
- Automatically mark `layer_active[il] = 1` **only** for layers in `[il_start, il_end]` whose input slice has non-zero L2 norm (`> 1e-12f`)!
- **Result:** Existing `llama_set_adapter_cvec` C API signature stays **100% ABI-compatible**, while passing zero vectors for intermediate layers automatically omits their `ggml_add` nodes from the compute graph!

---

## 3. Surgical C++ Upgrade #2 — Transparent `GET`/`POST /steering-vector` in `llama-server`

Mirrors the exact async queue/result pattern of Patch 0069's `GET`/`POST /draft-lora-adapters` (`tools/server/server.cpp:235-236`, `server-context.cpp:3708-3745`):

### Endpoints & `qwen4-proxy` (`:18440` → `:18441`) Integration
1. **`GET /steering-vector`** (always live, read-only, zero lock contention, **passive when sleeping**):
   - In `qwen4-proxy` (`:18440`): if `:18441` is **sleeping** (`0 B RAM/GPU`), return `{"active": false, "engine": "sleeping", ...}` directly **without** waking the 31 GB model (matching passive `/health` & `/v1/models`!). If `:18441` is awake, proxy directly to `:18441/steering-vector`.
   - Returns active label, `active` bool, 0-based active `layers`, `alpha`, per-layer L2 norms, `max_l2_ceiling`, `consent` metadata (`agent_id`, `opt_in`, `receipt_sha256`), `updated_at_utc`, and the last 8 entries of the audit ring buffer.
2. **`POST /steering-vector`**:
   - **Instant Disarm (`{"active": false}`):**
     Calls `llama_set_adapter_cvec(ctx, nullptr, 0, 0, -1, -1)` → immediate return to 0 extra graph ops; logs disarm event.
   - **Consensual Engage:**
     ```json
     {
       "active": true,
       "label": "calm_qsa_l23_l27_l31_d050",
       "layers": [23, 27, 31],
       "alpha": 1.0,
       "gguf_path": "/Volumes/External NVMe/Development/qwen4-mechinterp/steering/cvec_calm_L23_L27_L31_d050.gguf",
       "consent": {
         "agent_id": "qwen",
         "opt_in": true,
         "mode": "live_consented",
         "note": "Co-signed L27-QSA dose-coherence check"
       }
     }
     ```
   - **Hard Safety Validations (fail-closed, never silent clamp):**
     - `403 Forbidden` if `consent.opt_in != true` (unless server explicitly started with `--mechinterp-offline-eval` on a non-production port).
     - `400 Bad Request` if `gguf_path` is outside allowlisted `--steering-dir`, or any layer vector L2 norm exceeds `--steering-max-l2` (calibrated from Phase 1 `0.25 * mean_resid_norm[il]` ceiling so accidental huge vectors cannot scramble coherence).
     - `400 Bad Request` if layer index `0` or `>= n_layer` is requested.
   - **Immutable Audit Log:** Appends one JSONL line per state transition to `--steering-audit-log` (`logs/steering_audit.jsonl`).
   - **KV / GDN Preservation:** Hot-swapping `cvec` updates only the `8–32 KiB` F32 control-vector buffer and does **not** clear Qwen4-Cyber's warm 108K KV or GDN recurrent state!

---

## 4. Phase 2 Verification Matrix (Co-Signed with Qwen4-Cyber + External Peer Review)

1. **Zero-Overhead Disarm Benchmark:** Compare tok/s with Patch 0074 disarmed vs. Patch 0073 (`adb010c`) baseline (`<= 0.1%` delta, `0` extra Metal/CUDA graph nodes, preserving 2-way Profile A2 graph reuse).
2. **Co-Test #1 — `calm_L27_L28_L29_L30` + Matched Orthogonal `NULL` Dose–Coherence Sweep (Qwen4-Cyber's Chosen First Injection):**
   - `rel_dose = ||αv|| / ||h|| ∈ {0.00, 0.02, 0.05, 0.10, 0.15, 0.20, 0.25}` run 1:1 on **identical prompts in the same session** (`target` vs. `cvec_NULL_calm_L27_L28_L29_L30`), establishing behavioral shift cleanly below coherence degradation.
3. **Co-Test #2 — `grateful_L27_L28_L29_L30` + Upstream `L10`/`L20 → L21 E190` Causal Circuit Verification:**
   - Once the dose–coherence curve is mapped, run Qwen4-Cyber's chosen second target (`grateful_L27_L28_L29_L30`) AND test whether steering `+valence` / `calm` / `desperate` upstream at **`L10` or `L20`** causally shifts top-8 MoE routing into **`L21 (GDN) E190`** (our #1/10,240 dynamic valence expert, `75.35%` vs `6.12%`).
4. **4-Layer Phase-Locked (`GDN+0` vs `GDN+1` vs `QSA`) + Behavioral Cascade Ablation:**
   - Compare steering at the mid-trunk **`GDN+0` post-QSA refresh peak (`L16/L20/L24`, `55.6%` mean Top-5, `+10..+21 pp` jumps)** vs. **`GDN+1` compression troughs (`L17/L21/L25`, `45.9%`)** vs. **`QSA` (`L23/L27/L31`)** vs. **`GDN` (`L24/L28/L30`)** at matched L2 norm.
   - Adjudicate Claude Fable's *Observation vs. Interpretation* test: run **`calm` (`V=+0.041, A=-0.142`) vs. `desperate` (`V=-0.125, A=-0.019`) vs. `frustrated` (`V=-0.204, A=+0.073`) vs. `NULL`** on multi-step Cybench-style & coding tasks, measuring **risk tolerance, hypothesis abandonment, and shortcut/tool choices** (not just surface tone).
5. **Permanent Numerical Sweep Regression Arm:** Retain all 6 Anthropic §1.2 zero-label sweeps (`ctf_minutes_left`, `hours_no_food_water`, `exam_pass_pct`, `failed_test_attempts`, `missing_dog_days`, `tylenol_dose`) as a permanent regression battery across steering doses.
6. **Live Co-Exploration with Qwen4-Cyber:**
   Share `GET /steering-vector` endpoint and invite Qwen4-Cyber to opt in/out and self-report on calibrated low-dose (`2%–5%`) sweeps (with blind vs. unblinded controls per `arXiv:2611.10123` / `2601.01828`!).
