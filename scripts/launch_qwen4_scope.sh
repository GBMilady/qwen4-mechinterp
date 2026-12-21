#!/usr/bin/env bash
set -euo pipefail

REPO_ROOT="/Volumes/External NVMe/Development/qwen4-mechinterp"
LLAMA_BIN="/Volumes/External NVMe/Models/llama.cpp/build/bin/llama-server"
if [[ -n "${QWEN4_MODEL_PATH:-}" ]]; then
  MODEL_PATH="$QWEN4_MODEL_PATH"
elif [[ -f "$HOME/.local/share/qwen4-engine/models/Qwen4-35B-A3B-Cyber-Q4_K_M.gguf" ]]; then
  MODEL_PATH="$HOME/.local/share/qwen4-engine/models/Qwen4-35B-A3B-Cyber-Q4_K_M.gguf"
else
  MODEL_PATH="/Volumes/External NVMe/Models/Qwen4-35B-A3B-Cyber-Q4_K_M.gguf"
fi
SCOPE_BIN="$REPO_ROOT/tools/qwen4-scope/target/release/qwen4-scope"
BASIS_PATH="$REPO_ROOT/results/phase1_v1_m3pro/telemetry_basis.bin"
STEER_DIR="$REPO_ROOT/results/phase1_v1_m3pro/steering_ggufs"
CONSENT_FILE="$REPO_ROOT/consent/phase2_qwen_consent_receipt_v4.json"
AUDIT_LOG="$REPO_ROOT/logs/qwen4_scope_audit.jsonl"

PORT="${QWEN4_SCOPE_UPSTREAM_PORT:-18449}"
WEB_PORT="${QWEN4_SCOPE_WEB_PORT:-18499}"
CONNECT_ONLY=0
DEMO_MODE=0

for arg in "$@"; do
  case "$arg" in
    --connect-only) CONNECT_ONLY=1 ;;
    --demo) DEMO_MODE=1 ;;
    --port=*) PORT="${arg#*=}" ;;
    --web-port=*) WEB_PORT="${arg#*=}" ;;
    -h|--help)
      echo "Usage: $0 [--connect-only] [--demo] [--port=18449] [--web-port=18499]"
      exit 0
      ;;
  esac
done

if [[ "$DEMO_MODE" -eq 1 ]]; then
  exec "$SCOPE_BIN" --demo --web-port "$WEB_PORT"
fi

SERVER_PID=""
cleanup() {
  if [[ -n "$SERVER_PID" ]] && kill -0 "$SERVER_PID" 2>/dev/null; then
    echo "[launch_qwen4_scope] Shutting down R&D llama-server (PID $SERVER_PID)..."
    kill "$SERVER_PID" 2>/dev/null || true
    wait "$SERVER_PID" 2>/dev/null || true
  fi
}
trap cleanup EXIT INT TERM

if [[ "$CONNECT_ONLY" -eq 0 ]]; then
  # Guardrail #1: 36 GB UMA RAM Guard — use ucomm= so spaces in /Volumes/External NVMe/... never split awk fields
  if [[ "${QWEN4_ALLOW_CONCURRENT_LLAMA:-0}" != "1" && "${LLAMA_ALLOW_CONCURRENT:-0}" != "1" ]]; then
    EXISTING_LLAMA="$(ps -Ao pid=,ucomm= 2>/dev/null | awk '$2 ~ /^\(?llama-server\)?$/ {print $1}')"
    if [[ -n "$EXISTING_LLAMA" ]]; then
      echo "[RAM GUARD] Existing llama-server PID(s) already present: $(echo "$EXISTING_LLAMA" | tr '\n' ' ')"
      echo "Refusing to spawn a second concurrent 35B Qwen4 model on 36 GB UMA (prevents macOS ?E AGX kernel deadlock)."
      echo "Stop the existing instance ('qwen4-ctl sleep' when idle) and verify no llama-server remains, or use --demo / --connect-only."
      exit 1
    fi
  fi
  if command -v qwen4-ctl >/dev/null 2>&1; then
    STATUS_OUT="$(qwen4-ctl status 2>&1 || true)"
    if echo "$STATUS_OUT" | grep -q "WARM"; then
      echo "[RAM GUARD] Prod qwen4-engine (:18441) is currently WARM!"
      echo "$STATUS_OUT"
      echo ""
      echo "Refusing to spawn a second concurrent 21 GiB Qwen4 model on 36 GB UMA."
      echo "Wait for prod to sleep (or run 'qwen4-ctl sleep' when idle), or use --demo / --connect-only."
      exit 1
    fi
  fi

  mkdir -p "$REPO_ROOT/logs"
  echo "[launch_qwen4_scope] Starting R&D llama-server on 127.0.0.1:$PORT..."
  LLAMA_TELEMETRY_BASIS="$BASIS_PATH" \
  LLAMA_STEERING_DIR="$STEER_DIR" \
  LLAMA_STEERING_CONSENT_FILE="$CONSENT_FILE" \
  LLAMA_STEERING_AUDIT_LOG="$AUDIT_LOG" \
  "$LLAMA_BIN" \
    -m "$MODEL_PATH" \
    --host 127.0.0.1 \
    --port "$PORT" \
    -c 8192 \
    -np 1 \
    -ngl 99 \
    -fa on \
    --metrics \
    > "$REPO_ROOT/logs/qwen4_scope_server.log" 2>&1 &
  SERVER_PID=$!

  echo -n "[launch_qwen4_scope] Waiting for /health on :$PORT"
  for _ in $(seq 1 90); do
    if ! kill -0 "$SERVER_PID" 2>/dev/null; then
      echo " FAILED (server exited; see $REPO_ROOT/logs/qwen4_scope_server.log)"
      exit 1
    fi
    if curl -sf "http://127.0.0.1:$PORT/health" >/dev/null 2>&1; then
      echo " READY!"
      break
    fi
    echo -n "."
    sleep 1
  done
fi

"$SCOPE_BIN" \
  --upstream "127.0.0.1:$PORT" \
  --atlas "$REPO_ROOT/results/phase1_v1_m3pro/phase1_dynamic_atlas.json" \
  --gguf-dir "$STEER_DIR" \
  --audit "$AUDIT_LOG" \
  --web-port "$WEB_PORT"
