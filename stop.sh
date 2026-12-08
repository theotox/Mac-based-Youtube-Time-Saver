#!/usr/bin/env bash
# ============================================================================
# stop.sh — cleanly stop the YouTube Evaluator & Summarizer app
#
# Gracefully stops (SIGTERM, escalating to SIGKILL after a timeout):
#   - the Flask app            (.pids/flask.pid)
#   - any managed LLM server   (.pids/llm.pid or a llama-server for our model)
#   - any managed whisper      (.pids/whisper.pid or whisper-server for our model)
# ...then removes the PID files and reports the result.
#
# ENV_FILE=/path/to/.env can point at a non-default configuration, matching
# start.sh's override for automation/tests.
# ============================================================================
set -u

BASE_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
cd "$BASE_DIR"

ENV_FILE="${ENV_FILE:-$BASE_DIR/.env}"
PID_DIR="$BASE_DIR/.pids"

# Load .env if present so PID_DIR / model paths match the app's settings.
if [ -f "$ENV_FILE" ]; then
  set -a
  # shellcheck disable=SC1090  # intentional sourcing of a config file
  . "$ENV_FILE" 2>/dev/null || true
  set +a
  ENV_PATH="$ENV_FILE"
  export ENV_PATH
fi

expand_path() {
  case "$1" in
    "~") echo "$HOME" ;;
    "~/"*) echo "$HOME/${1#\~/}" ;;
    /*) echo "$1" ;;
    ./*) echo "$BASE_DIR/${1#./}" ;;
    *) echo "$BASE_DIR/$1" ;;
  esac
}

PID_DIR="$(expand_path "${PID_DIR:-$BASE_DIR/.pids}")"
WHISPER_MODEL_ABS="$(expand_path "${WHISPER_MODEL_PATH:-./models/ggml-small.bin}")"
LLM_MODEL_ABS="$(expand_path "${LLM_MODEL_PATH:-./models/gemma-4-E4B-it-Q4_K_M.gguf}")"

log() { echo "[stop] $*" >&2; }

stop_pid() {
  local name="$1" pid="$2"
  case "$pid" in
    ''|*[!0-9]*) return 0 ;;
  esac
  if ! kill -0 "$pid" 2>/dev/null; then
    return 0   # already gone
  fi
  log "Stopping $name (PID $pid) with SIGTERM"
  kill -TERM "$pid" 2>/dev/null || true
  # Wait up to 10s for a graceful exit.
  for _ in $(seq 1 10); do
    if ! kill -0 "$pid" 2>/dev/null; then
      log "$name stopped cleanly"
      return 0
    fi
    sleep 1
  done
  log "$name did not exit; sending SIGKILL"
  kill -KILL "$pid" 2>/dev/null || true
  for _ in $(seq 1 5); do
    kill -0 "$pid" 2>/dev/null || { log "$name killed"; return 0; }
    sleep 1
  done
  log "WARNING: could not stop $name (PID $pid)"
  return 1
}

stop_pid_file() {
  local name="$1"
  local pidfile="$PID_DIR/$name.pid"
  [ -f "$pidfile" ] || return 0
  local pid
  pid="$(cat "$pidfile" 2>/dev/null || echo)"
  stop_pid "$name" "$pid"
  rm -f "$pidfile"
}

stopped=0

# Stop Flask first; its shutdown handler stops any managed LLM/whisper child.
if [ -f "$PID_DIR/flask.pid" ]; then
  stop_pid_file flask && stopped=$((stopped + 1))
fi
# Then stop managed model servers / watchdogs explicitly.
for name in llm whisper; do
  if [ -f "$PID_DIR/$name.pid" ]; then
    stop_pid_file "$name" && stopped=$((stopped + 1))
  fi
done
# Any other PID files created by this project.
for pidfile in "$PID_DIR"/*.pid; do
  [ -e "$pidfile" ] || continue
  name="$(basename "$pidfile" .pid)"
  stop_pid_file "$name" && stopped=$((stopped + 1))
done

# Belt-and-suspenders: if a PID file was lost, clean up project-owned processes
# by matching their command line, never touching unrelated services.
cleanup_matching() {
  local label="$1" pattern="$2" required="${3:-}"
  local pids
  pids="$(pgrep -f "$pattern" 2>/dev/null || true)"
  [ -n "$pids" ] || return 0
  for pid in $pids; do
    [ "$pid" = "$$" ] && continue
    local cmd
    cmd="$(ps -p "$pid" -o command= 2>/dev/null || true)"
    [ -n "$cmd" ] || continue
    if [ -n "$required" ]; then
      case "$cmd" in
        *"$required"*) : ;;
        *) continue ;;
      esac
    else
      case "$cmd" in
        *"$BASE_DIR/app.py"*) : ;;
        *) continue ;;
      esac
    fi
    stop_pid "$label(leftover)" "$pid" && stopped=$((stopped + 1))
  done
}

cleanup_matching "flask" "$BASE_DIR/app.py"
cleanup_matching "llm" "llama-server" "$LLM_MODEL_ABS"
cleanup_matching "whisper" "whisper-server" "$WHISPER_MODEL_ABS"
cleanup_matching "whisper-cli" "whisper-cli" "$WHISPER_MODEL_ABS"

# If ollama is the configured backend, ask it to unload the chat model from RAM
# (the ollama daemon itself is intentionally left running).
if [ "${LLM_BACKEND:-llama.cpp}" = "ollama" ] && command -v ollama >/dev/null 2>&1; then
  if [ -n "${LLM_MODEL:-}" ]; then
    ollama stop "$LLM_MODEL" >/dev/null 2>&1 || true
  fi
fi

# Remove any PID files left after the sweeps.
rm -f "$PID_DIR"/*.pid 2>/dev/null || true

if [ "$stopped" -gt 0 ]; then
  log "All managed processes stopped."
else
  log "No running processes found."
fi
exit 0
