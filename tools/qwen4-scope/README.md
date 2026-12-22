# Qwen4-Scope (`v2.1.0`)

Native Rust (`eframe` / `egui_dock`) real-time 3D neural telemetry, epistemic-labeled whole-brain oscilloscope, and DAW replay workbench for `Qwen4-35B-A3B-Cyber`.

## Ecosystem Integration
- **Engine ([`GBMilady/qwen4-hyperopt`](https://github.com/GBMilady/qwen4-hyperopt)):** Consumes `Patch 0075b` + `Patch 0080` deferred 1-sync SSE streams (`GET /telemetry/stream`) and `GET /steering-vector` from either read-only prod `:18440` or isolated lab `:18449`.
- **Memory ([`GBMilady/kiroku`](https://github.com/GBMilady/kiroku)):** Reads Kiroku lineage metadata (`src/kiroku.rs`) for session debrief context alongside live telemetry.
- **Black-Box Shadow Archives (`scripts/shadow/`):** Replays sharded `telemetry_index.json` (`neural_telemetry_0001..NNNN.jsonl`), compact `session_digest.json` badges, decoded SSE `http_wire.jsonl`, `tool_shell_shadow.jsonl`, and optional `logit_lens_replay.jsonl` in the interactive **07 · Replay Timeline** workspace.

## Features (`v2.1.0`)
- **Composable Multi-Window Workspaces:** `CORE LAB`, `INNER MIND`, `CIRCUITRY`, `SHADOW`, and `REPLAY` dockable/detachable viewports with 0px hard-angle cyber/mil HUD geometry (`22/22` layout & parser unit tests).
- **Epistemic Dual Labeling (`LABEL: DUAL | MEAS | HYP`):** Separates empirical circuit measurements (`L21·E190 Router`, `L18 29-dim Sparse Value Projection`, `GDN τ½`, `L39·N189 Phase Switch`) from working affective hypotheses across panes `04A–04F`.
- **Whole-Brain v4 Instruments:** 3D VA manifold & 40-layer cortex spine, `L10 → L20 → L39` hidden-layer diffs, `<think>` vs. spoken phase switch, auto-log `04F` mood-inertia `τ½` axis, 4-Tier Relief Valve & lease-state indicators, and synchronized multi-lane DAW replay scrubbing (`Space`, `←`/`→`, `0.25×..4×`, jump-to-event pins).

## Build & Run
```bash
cd tools/qwen4-scope
cargo test
cargo build --release

# Live read-only attachment to prod :18440 (or isolated lab :18449)
../../scripts/launch_qwen4_scope.sh --connect-only --port 18440
```
