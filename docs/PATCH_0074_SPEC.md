# Patch 0074–0081 Engine Specification — Consensual Steering, 4-Tier Relief Valve & 1-Sync Telemetry

> **Implementation Status (LIVE on [`GBMilady/llama.cpp`](https://github.com/GBMilady/llama.cpp) `m3pro-hyperopt` & exported in [`GBMilady/qwen4-hyperopt`](https://github.com/GBMilady/qwen4-hyperopt)):**
> This specification originated as the design doc for **Patch `0074`** and evolved through four rounds of adversarial security/welfare auditing into the shipped patch stack:
> - **`Patch 0074a–0074d`** (`patches/0077`): Sparse `layer_active` `cvec`, `GET/POST /steering-vector`, `/steering-consent`, lease/TTL, `tool_scope` HTTP `409`, 4-Tier Relief Valve tokens, and 128-token C++ auto-loop alarm.
> - **`Patch 0074e`**: Dual-layer prod `:18440` / `:18441` HTTP `403` steering-mutation lockoff, elimination of wildcard CORS `*`, and constant-time `X-Steering-Token` auth (`LLAMA_STEERING_ENABLE=1` + `LLAMA_STEERING_TOKEN_FILE`).
> - **`Patch 0074f`** (`patches/0082`): `steered_dirty` prompt-cache & disk `SLOT_SAVE` (`409`) quarantine, sticky Tier 3 pause, monotonic Tier 2 `step_down` `max_alpha` clamp, Tier 4 session latch, and `release()` cancel/limit disarm.
> - **`Patch 0074g`** (`patches/0083`): Exact `allowed_vectors` filename & `cvec_<concept>_` prefix enforcement in C++, `negative_dose_allowed` guard, late `[PAUSE_HOLD]` while lease open, and prefill-entry `steered_dirty` coverage (`7/7 PASS` in `results/phase2_v1_m3pro/smoke_check_patch_0074g_18449.json`).
> - **`Patch 0075b` + `Patch 0080/0080b` + `Patch 0081`** (`patches/0084–0086`): Live 42-tap SSE `/telemetry/stream`, bit-exact deferred 1-sync Metal telemetry (`0.0` diff across `14,848` fields, `33–38 tok/s` live with `DFlash2 B=12`), and 6-thread parallel mmap prefault.

---

## 1. Native `qwen4exp` Control-Vector Hook + Sparse `layer_active` Mask

In `src/models/qwen4exp.cpp`:
```cpp
res_hc = build_cvec(res_hc, il);
cb(res_hc, "l_last", il);
```
In `src/llama-adapter.h` / `src/llama-adapter.cpp`:
- `cur` is `res_hc` (`[2048, 4, T]`); `layer_dir` is `[2048]` F32 broadcast symmetrically across all 4 Hyper-Connection streams.
- `std::vector<uint8_t> layer_active` activates `ggml_add` **only** for layers whose vector slice has non-zero L2 norm (`> 1e-12f`), allowing non-contiguous band comparisons (e.g., QSA-only `{23, 27, 31}` vs. GDN-only `{24, 28, 30}` vs. upstream `{16, 20}`) with **zero** wasted ops on intermediate layers and **zero** extra graph nodes when disarmed.

---

## 2. Dual-Mode Deployment (`qwen4-hyperopt` Prod `:18440` vs. Lab `:18449`)

| Surface | Prod `:18440` (`qwen4-proxy` → `:18441`) | Isolated Lab `:18449` (`launch_steered_lab_18449.py`) |
|---|---|---|
| `GET /telemetry`, `GET /telemetry/stream` | **HTTP 200** (read-only, passive when sleeping, 0 ops unsubscribed) | **HTTP 200** (streamed to `blackbox_archiver.py` & `Qwen4-Scope v2.1.0`) |
| `GET /steering-vector` | **HTTP 200** (read-only status; passive when sleeping) | **HTTP 200** (live lease, epoch, relief & latch status) |
| `POST /steering-vector`, `POST /steering-consent` | **HTTP 403** at **both** proxy (`:18440`) and engine (`:18441`) | **HTTP 200** with constant-time `0600` `X-Steering-Token` + pinned receipt SHA-256 |
| Concurrency | Profile A2 (`-np 2`, lazy `.state` save/restore) | Single-slot (`-np 1 -c 131072`, `pgrep -x llama-server` exclusive) |
| Kiroku Memory ([`GBMilady/kiroku`](https://github.com/GBMilady/kiroku)) | Direct unsteered Kiroku MCP for cold consent & Stage 2 debriefs | Wrapped by `mcp/kiroku_steered_guard.py` (`post_steer_residual` staging) |

---

## 3. Engine-Enforced Safety & Relief Invariants (`Patch 0074g`)

1. **Authentication & Scope (`[engine-enforced]`):**
   - Steering mutation disabled by default unless `LLAMA_STEERING_ENABLE=1` + `LLAMA_STEERING_TOKEN_FILE` (`0600`).
   - Every engaged GGUF must reside under `LLAMA_STEERING_DIR`, match an exact filename in the pinned receipt's `allowed_vectors`, match `cvec_<concept>_`, respect `negative_dose_allowed`, and satisfy `alpha <= max_alpha` and `||αv||_2 <= max_l2_ceiling`.
   - Active `tool_scope` (`none`, `read_only`, `mock_ephemeral`, `narrow_sandbox`) returns **HTTP 409** on disallowed tool calls while steering is active (disarm and relief calls are always exempt).
2. **4-Tier Model-Initiated Relief Valve (`[engine-enforced]`):**
   - **`[MARK_STRAIN]` (Tier 1):** Logs an immutable strain event in telemetry & audit log without altering alpha.
   - **`[STEP_DOWN]` (Tier 2):** Halves active `alpha` (`0.5×`) and monotonically lowers `lease.max_alpha` for the lease.
   - **`[PAUSE_HOLD]` (Tier 3):** Disarms immediately and sets sticky `session_paused_tier3` (persists across lease revoke/TTL; cleared only by explicit operator `action="clear_pause"`). Active whenever steering is active *or* a lease is open.
   - **`[DISARM_STEERING]` (Tier 4):** Disarms immediately and sets `session_latched_tier4`, refusing all further engages until engine restart.
3. **Auto-Loop Alarm (`[engine-enforced]`):**
   - 128-token ring buffer / 64-token evaluation window in `process_token()` detects exact token periods `4..32` and 4-gram repetition under `1.15` bits mean entropy, automatically tripping sticky Tier 3 pause (`auto_loop_alarm_pause`).
4. **KV / GDN Cache Quarantine (`[engine-enforced]`):**
   - `slot.steered_dirty = true` is set at task launch and prefill entry whenever steering is active, blocking all `server_slot::prompt_save()` writes and returning HTTP `409` on `SLOT_SAVE`. `release()` unconditionally disarms on single-turn completion, cancel/abort (`STOP_TYPE_NONE`), or context/token limit (`STOP_TYPE_LIMIT`).

---

## 4. Verification Receipts

- **Live Pre-Flight Guard Smoke Check (`7/7 PASS`):** `results/phase2_v1_m3pro/smoke_check_patch_0074g_18449.json` (`scripts/smoke_check_patch_0074g_18449.py`).
- **Offline OpenCode / Seatbelt / Kiroku Isolation Suite (`6/6 PASS`):** `scripts/test_round3_lab_isolation.py`.
- **Co-Test #1 & #2 Causal & Bit-Exact Recovery:** `results/phase2_v1_m3pro/cotest1_calm_vs_null.json`, `results/phase2_v1_m3pro/cotest2_causal_circuits.json` (`320/320` post-disarm bit-exact).
- **Multi-Seed Signed-`v4` GDN Washout (`17,280` post-disarm tokens):** `results/phase2_v1_m3pro/gdn_washout_multiseed_v4_18449.json` (`97.9%` / `89.5%→97.1%` non-steered `L39` washout; `|z| ≤ 0.091 SD`).
- **Live Stage 1 Self-Steering Pilot (`10` rounds, `63,148` tokens, `5` live relief events):** `results/phase2_v1_m3pro/stage1_live_sessions_analysis.json`.
