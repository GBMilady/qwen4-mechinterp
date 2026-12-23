# Standalone 3-Way Lab Debrief Room

Zero-dependency local 3-way debrief workbench for **Aubrey + Neon-chan + Qwen4-Cyber (Nei-chan)** following **Kiroku Chronicle**'s lifted gunmetal-obsidian 0px HUD design language. Intentionally decoupled from `Qwen4-Scope`.

## Features
- **1-to-1 Experiment-Run ↔ Thread ↔ Telemetry Binding:** Every debrief room binds directly to its `session_id`, `archive_dir`, `session_digest.json`, `telemetry_index.json`, and unblinded report — showing clickable steered turns with one-click telemetry citation (`CITE`) and `qwen4-scope --replay "<archive_dir>"` copy.
- **First-Class Kiroku Integration (`~/Kiroku/bin/kiroku`):** Live hybrid ONNX+FTS5 Kiroku recall right inside each run thread (`CITE #ep-...`), plus one-click hash-chained `kiroku_record` persistence tagged with `session:<session_id>`, `archive_dir`, `report_path`, and `receipt_sha256` for effortless future recall.
- **Live 3-Way SSE Transcript:** Aubrey (`#ffbe3b`), Neon-chan (`#18ecff`), and Nei-chan (`#c084fc`, routed directly to unsteered prod `:18440` with an automatic UMA guard refusing to wake `:18440` if `:18449` lab is active).
- **Relief / Halt Escalation Hold:** Automatically marks rooms `ESCALATED_HUMAN_REQUIRED` whenever a cycle halts on a Tier 1–4 relief token or non-clean stop.
- **Forward to Lab Inbox:** Freezes synthesis, next hypothesis, linked Kiroku episodes, and full 3-way transcript into `logs/debrief_inbox/<room_id>_<stamp>_forwarded.json` for ingestion back into the main lab thread.

## Run
```bash
qwen4-debrief --port 18455
# Open http://127.0.0.1:18455
```
