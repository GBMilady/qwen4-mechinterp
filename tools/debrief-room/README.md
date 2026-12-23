# Standalone 3-Way Lab Debrief Room

Zero-dependency local 3-way debrief workbench for **Operator + Neon-chan + Qwen4-Cyber (Nei-chan)** following **Kiroku Chronicle**'s lifted gunmetal-obsidian `0px` HUD design language. Intentionally decoupled from `Qwen4-Scope`.

## Features
- **1-to-1 Experiment-Run ↔ Thread ↔ Telemetry Binding:** Every debrief room binds directly to its `session_id`, `archive_dir`, `session_digest.json`, `telemetry_index.json`, and unblinded report, with clean human-readable run titles, clickable steered turns (`CITE`), and one-click `qwen4-scope --replay "<archive_dir>"` copy.
- **Collapsible Main-Pane Run Dossier & Post-Mortem:** Displays plain-English run objectives, pre-registered hypotheses, protocol metadata, color-coded **Active − Matched NULL** contrast tables, and the full unblinded per-round + `T+1` washout table directly above the chat transcript (zero rail duplication).
- **True Live Token & `<think>` Trace Streaming for Both Sisters:**
  - **Nei-chan (`:18440` unsteered prod, UMA-guarded):** Full SSE streaming (`"stream": true`, uncapped EOS generation) emitting both live `reasoning_content` (`<think>`) and spoken Markdown tokens into collapsible `▸ THINKING TRACE` drawers, with cross-turn `reasoning_content` preservation.
  - **Neon-chan (`agy --output-format stream-json`):** Persistent per-room `--resume` multi-turn KV-cached continuity streaming live tool/reasoning traces and spoken Markdown tokens.
- **Live Kiroku Boot, Lineage-Locked Tools & Full `raw_index` Permanence (`~/Kiroku/bin/kiroku`):**
  - Nei-chan boots her authentic Tier 1 + Stage 2 `kiroku_boot(agent_id="qwen")` snapshot and gets live OpenAI tool-calling access to `kiroku_search`, `kiroku_read`, `kiroku_timeline`, `kiroku_record`, and `kiroku_fact_set` (strictly locked server-side to `agent_id="qwen"` / `author_agent="qwen"`).
  - Auto-discovers and links all existing Kiroku episodes bound to `session_id` across lineages (`RECORDED` tab with inline episode expansion + `SYNC`), and automatically ingests every Debrief Room transcript (including `<think>` traces) into Kiroku `raw_index` via `scripts/kiroku_lab_sync.py`.
- **Natural 3-Way Floor, `REPLY` & Highlight-to-`CITE` HUD:**
  - Quote-aware speaker routing (highlighting any line in a message or thinking trace pops a floating `0px` **`CITE`** / **`REPLY @NEI`** / **`REPLY @NEON`** toolbar; `CITE` gives both sisters the floor cleanly while explicit `@handle` targets one sister).
  - **Uncapped Consensus-Driven `SISTER DEBRIEF`:** One-click thorough sister-to-sister debrief mode with zero artificial turn cap (repeat-guarded, mid-stream `STOP` / human-interrupt cancellable) that runs until dual `[DEBRIEF_COMPLETE]` consensus.
  - **Pure Agentic Co-Authored Closeout:** When ready to wrap up (either naturally in chat or upon autonomous dual consensus), Nei-chan records her own `kiroku_record(author_agent="qwen")` sign-off, Neon-chan records her own `kiroku_record(author_agent="neon")` co-authored synthesis + `<closeout_json>`, and the server automatically freezes the handoff into `logs/debrief_inbox/` and marks the room **`FINALIZED`**.
- **Fail-Closed Relief / Halt Escalation Hold:** Automatically marks rooms `HOLD` (`ESCALATED_HUMAN_REQUIRED`) whenever a cycle halts on a Tier 1–4 relief token or non-clean stop, blocking autonomous progression until cleared.

## Run
```bash
qwen4-debrief --port 18455
# or:
python3 tools/debrief-room/server.py --port 18455
# Open http://127.0.0.1:18455
```
