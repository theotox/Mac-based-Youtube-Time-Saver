#!/usr/bin/env bash
# ============================================================================
# start.sh — launch the YouTube Evaluator & Summarizer on macOS (Apple Silicon)
#
#   1. Loads .env (creates it from .env.example if missing).
#   2. Verifies required system binaries; prints Homebrew hints if missing.
#   3. Ensures Whisper + Gemma models are on disk (safe .part download).
#   4. Creates/activates .venv and installs Python dependencies if needed.
#   5. Refuses to start a duplicate instance (PID files in .pids/).
#   6. Launches Flask in the background (or foreground with --fg), writes the
#      PID, logs to logs/app.log, and waits until the app is reachable.
#
# NOTE: start.sh does NOT preload Whisper and the LLM into RAM. It only makes
# sure the model files exist; the app loads/unloads the model processes on
# demand so they never share the 16 GB budget at once.
#
# Environment overrides useful for automation/tests:
#   ENV_FILE=/path/to/.env   use a non-default env file (also exported as ENV_PATH)
#   SKIP_PIP_INSTALL=1       do not run pip if the venv already imports deps
# ============================================================================
set -u

BASE_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
cd "$BASE_DIR"

PID_DIR="$BASE_DIR/.pids"
LOG_DIR="$BASE_DIR/logs"
LOG_FILE="$LOG_DIR/app.log"
VENV="$BASE_DIR/.venv"
PY="$VENV/bin/python"
ENV_FILE="${ENV_FILE:-$BASE_DIR/.env}"

FG=0
for arg in "$@"; do
  case "$arg" in
    --fg|--foreground) FG=1 ;;
    -h|--help)
      echo "usage: start.sh [--fg]"
      echo "  --fg  run Flask in the foreground (logs to the terminal)"
      echo "  ENV_FILE=/path/to/.env ./start.sh   use a custom configuration file"
      exit 0 ;;
    *) echo "[start] WARNING: ignoring unknown argument: $arg" >&2 ;;
  esac
done

log()   { echo "[start] $*" >&2; }
die()   { echo "[start] ERROR: $*" >&2; exit 1; }

is_true() {
  case "$(printf '%s' "${1:-}" | tr '[:upper:]' '[:lower:]')" in
    true|1|yes|on) return 0 ;;
    *) return 1 ;;
  esac
}

expand_path() {
  case "$1" in
    "~") echo "$HOME" ;;
    "~/"*) echo "$HOME/${1#\~/}" ;;
    /*) echo "$1" ;;
    ./*) echo "$BASE_DIR/${1#./}" ;;
    *) echo "$BASE_DIR/$1" ;;
  esac
}

# --- 1. .env ----------------------------------------------------------------
if [ ! -f "$ENV_FILE" ]; then
  if [ -f "$BASE_DIR/.env.example" ]; then
    cp "$BASE_DIR/.env.example" "$ENV_FILE"
    log "Created $ENV_FILE from .env.example (edit it to change settings)"
  else
    die "configuration file not found: $ENV_FILE (and no .env.example to copy from)"
  fi
fi

# Source .env into the current shell. Values are plain KEY=VALUE settings.
set -a
# shellcheck disable=SC1090  # intentional sourcing of a config file
. "$ENV_FILE"
set +a

# The Python app (model_manager) reads ENV_PATH, so both start.sh and Flask see
# exactly the same configuration file.
ENV_PATH="$ENV_FILE"
export ENV_PATH

# Defaults in case .env omitted a key.
: "${AUTO_DOWNLOAD_MODELS:=true}"
: "${WHISPER_BIN:=whisper-cli}"
: "${LLM_BACKEND:=llama.cpp}"
: "${LLM_BIN:=llama-server}"
: "${LLM_MODEL:=gemma-4-E4B}"
: "${WHISPER_MODEL_PATH:=./models/ggml-small.bin}"
: "${WHISPER_MODEL_URL:=https://huggingface.co/ggerganov/whisper.cpp/resolve/main/ggml-small.bin}"
: "${LLM_MODEL_PATH:=./models/gemma-4-E4B-it-Q4_K_M.gguf}"
: "${LLM_MODEL_URL:=https://huggingface.co/unsloth/gemma-4-E4B-it-GGUF/resolve/main/gemma-4-E4B-it-Q4_K_M.gguf}"
: "${LOCAL_WHISPER:=true}"
: "${REMOTE_WHISPER_IP:=127.0.0.1}"
: "${REMOTE_WHISPER_PORT:=8090}"
: "${LOCAL_LLM:=true}"
: "${REMOTE_LLM_IP:=127.0.0.1}"
: "${REMOTE_LLM_PORT:=8080}"
: "${FLASK_HOST:=127.0.0.1}"
: "${FLASK_PORT:=8444}"
: "${PID_DIR:=$BASE_DIR/.pids}"
: "${SKIP_PIP_INSTALL:=0}"
: "${PART_CLEANUP_HOURS:=1}"

PID_DIR="$(expand_path "$PID_DIR")"
WHISPER_MODEL_ABS="$(expand_path "$WHISPER_MODEL_PATH")"
LLM_MODEL_ABS="$(expand_path "$LLM_MODEL_PATH")"
mkdir -p "$PID_DIR" "$LOG_DIR"

# Remove stale .part fragments left by an interrupted download. This mirrors
# the app's periodic cleanup and keeps the models directory tidy.
cleanup_stale_parts() {
  local hours minutes dir
  hours="$PART_CLEANUP_HOURS"
  minutes="$(awk -v h="$hours" 'BEGIN { m = int(h * 60); if (m < 1) m = 1; print m }' 2>/dev/null || echo 60)"
  for dir in "$(dirname "$WHISPER_MODEL_ABS")" "$(dirname "$LLM_MODEL_ABS")"; do
    [ -d "$dir" ] || continue
    find "$dir" -maxdepth 1 -type f -name '*.part' -mmin +"$minutes" -delete 2>/dev/null || true
  done
}
cleanup_stale_parts

# --- 2. Required system binaries -------------------------------------------
brew_hint() {
  case "$1" in
    python3|python)   echo "brew install python@3.12" ;;
    ffmpeg)           echo "brew install ffmpeg" ;;
    yt-dlp)           echo "brew install yt-dlp" ;;
    curl)             echo "curl ships with macOS (or: brew install curl)" ;;
    whisper-cli|whisper-server|whisper-cpp|whisper.cpp)
                      echo "brew install whisper.cpp" ;;
    llama-server|llama.cpp|llama-cpp)
                      echo "brew install llama.cpp" ;;
    ollama)           echo "brew install ollama && ollama serve" ;;
    *)                echo "brew install $1" ;;
  esac
}

find_bin() {
  case "$1" in
    /*) [ -x "$1" ] ;;
    *)  command -v "$1" >/dev/null 2>&1 ;;
  esac
}

missing=""
for bin in python3 ffmpeg yt-dlp curl; do
  find_bin "$bin" || missing="$missing $bin"
done
# A remote Whisper/LLM runs on another machine, so its binary is not needed here.
if is_true "$LOCAL_WHISPER"; then
  find_bin "$WHISPER_BIN" || missing="$missing $WHISPER_BIN"
fi
if is_true "$LOCAL_LLM"; then
  if [ "$LLM_BACKEND" = "ollama" ]; then
    find_bin ollama || missing="$missing ollama"
  else
    find_bin "$LLM_BIN" || missing="$missing $LLM_BIN"
  fi
fi

if [ -n "$missing" ]; then
  log "Missing required binaries:"
  for b in $missing; do
    log "  - $b   (try: $(brew_hint "$b"))"
  done
  die "install the missing binaries above and re-run ./start.sh"
fi

# --- 3. Ensure model files exist (safe download via .part) -----------------
is_valid_file() { [ -f "$1" ] && [ -s "$1" ]; }

download_model() {
  local url="$1" dest="$2"
  local part="${dest}.part"
  mkdir -p "$(dirname "$dest")"
  # A fresh .part guarantees we never append a partial response from a
  # different server/redirect to the final model.
  rm -f "$part"
  log "Downloading model -> $(basename "$dest")"
  # -f fails on HTTP errors, -L follows redirects, progress bar stays enabled.
  if ! curl -fL --retry 3 --retry-delay 2 --retry-max-time 1800 --progress-bar \
       -o "$part" "$url"; then
    rm -f "$part"
    die "model download failed: $url"
  fi
  if [ ! -s "$part" ]; then
    rm -f "$part"
    die "downloaded empty file: $url"
  fi
  mv -f "$part" "$dest" || { rm -f "$part"; die "could not move download into place: $dest"; }
  log "Model ready: $dest"
}

ensure_whisper_model() {
  if is_valid_file "$WHISPER_MODEL_ABS"; then
    log "Whisper model present: $WHISPER_MODEL_ABS"
    return
  fi
  if is_true "$AUTO_DOWNLOAD_MODELS"; then
    download_model "$WHISPER_MODEL_URL" "$WHISPER_MODEL_ABS"
  else
    die "Whisper model missing at $WHISPER_MODEL_ABS (set AUTO_DOWNLOAD_MODELS=true or place it manually)"
  fi
}

ensure_llm_model() {
  if [ "$LLM_BACKEND" = "ollama" ]; then
    if ollama list 2>/dev/null | grep -q "$LLM_MODEL"; then
      log "Ollama model '$LLM_MODEL' present"
      return
    fi
    if is_true "$AUTO_DOWNLOAD_MODELS"; then
      log "Pulling ollama model '$LLM_MODEL'"
      ollama pull "$LLM_MODEL" || die "ollama pull failed"
    else
      die "Ollama model '$LLM_MODEL' missing (set AUTO_DOWNLOAD_MODELS=true or run: ollama pull $LLM_MODEL)"
    fi
    return
  fi
  if is_valid_file "$LLM_MODEL_ABS"; then
    log "LLM model present: $LLM_MODEL_ABS"
    return
  fi
  if is_true "$AUTO_DOWNLOAD_MODELS"; then
    download_model "$LLM_MODEL_URL" "$LLM_MODEL_ABS"
  else
    die "LLM model missing at $LLM_MODEL_ABS (set AUTO_DOWNLOAD_MODELS=true or place it manually)"
  fi
}

if is_true "$LOCAL_WHISPER"; then
  ensure_whisper_model
else
  log "Whisper runs remotely at $REMOTE_WHISPER_IP:$REMOTE_WHISPER_PORT (no local model)"
fi
if is_true "$LOCAL_LLM"; then
  ensure_llm_model
else
  log "LLM runs remotely at $REMOTE_LLM_IP:$REMOTE_LLM_PORT (no local model)"
fi

# --- 4. Python virtual environment ------------------------------------------
if [ ! -x "$PY" ]; then
  log "Creating virtual environment in .venv"
  python3 -m venv "$VENV" || die "could not create venv"
fi

needs_deps=0
if ! "$PY" -c "import flask, requests, yt_dlp, ddgs, dotenv, reportlab" >/dev/null 2>&1; then
  needs_deps=1
fi

if [ "$needs_deps" = "1" ]; then
  if is_true "$SKIP_PIP_INSTALL"; then
    die "Python dependencies are missing and SKIP_PIP_INSTALL is set"
  fi
  log "Installing Python dependencies"
  "$PY" -m pip install --upgrade pip >/dev/null 2>&1 || true
  if ! "$PY" -m pip install -r "$BASE_DIR/requirements.txt"; then
    die "pip install failed (check your network / requirements.txt)"
  fi
else
  log "Python dependencies already installed"
fi

# --- 5. No duplicate instance -----------------------------------------------
FLASK_PID_FILE="$PID_DIR/flask.pid"
if [ -f "$FLASK_PID_FILE" ]; then
  old_pid="$(cat "$FLASK_PID_FILE" 2>/dev/null || echo)"
  if [ -n "$old_pid" ] && kill -0 "$old_pid" 2>/dev/null; then
    die "app already running (PID $old_pid). Run ./stop.sh first."
  fi
  rm -f "$FLASK_PID_FILE"
fi

# Clean up stale managed-child PID files. If the recorded process is still
# alive it belongs to a previously crashed/abandoned Flask instance; stop it so
# it cannot collide with (or share RAM with) the new instance.
for child in llm whisper; do
  child_pid_file="$PID_DIR/$child.pid"
  [ -f "$child_pid_file" ] || continue
  child_pid="$(cat "$child_pid_file" 2>/dev/null || echo)"
  if [ -z "$child_pid" ] || ! kill -0 "$child_pid" 2>/dev/null; then
    rm -f "$child_pid_file"
    continue
  fi
  child_cmd="$(ps -p "$child_pid" -o command= 2>/dev/null || true)"
  case "$child_cmd" in
    *llama-server*|*whisper*)
      log "Stopping stale $child process (PID $child_pid) from a previous run"
      kill -TERM "$child_pid" 2>/dev/null || true
      for _ in 1 2 3 4 5; do
        kill -0 "$child_pid" 2>/dev/null || break
        sleep 1
      done
      kill -KILL "$child_pid" 2>/dev/null || true
      ;;
    *)
      log "Ignoring stale $child PID file (PID $child_pid is no longer ours)"
      ;;
  esac
  rm -f "$child_pid_file"
done

# --- 6. Launch Flask --------------------------------------------------------
export PYTHONUNBUFFERED=1
if [ "$FG" = "1" ]; then
  log "Starting Flask in the foreground (Ctrl+C to stop)"
  exec "$PY" "$BASE_DIR/app.py"
fi

log "Starting Flask in the background"
nohup "$PY" "$BASE_DIR/app.py" >> "$LOG_FILE" 2>&1 &
FLASK_PID=$!
echo "$FLASK_PID" > "$FLASK_PID_FILE"

# Wait for the app to respond on the configured host/port.
APPROOT="http://${FLASK_HOST}:${FLASK_PORT}/"
log "Waiting for the app at $APPROOT"
ready=0
for _ in $(seq 1 90); do
  if curl -fs -o /dev/null --max-time 2 "$APPROOT" 2>/dev/null; then
    ready=1
    break
  fi
  if ! kill -0 "$FLASK_PID" 2>/dev/null; then
    log "Flask process exited early; recent log output:"
    tail -n 40 "$LOG_FILE" >&2
    rm -f "$FLASK_PID_FILE"
    die "Flask failed to start"
  fi
  sleep 1
done

if [ "$ready" = "1" ]; then
  log "App is running (PID $FLASK_PID)"
  echo ""
  echo "  YouTube Evaluator & Summarizer is up:  $APPROOT"
  echo "  Stop it with:                          ./stop.sh"
  echo "  Logs:                                  $LOG_FILE"
  echo ""
else
  log "App did not respond within 90s; recent log output:"
  tail -n 40 "$LOG_FILE" >&2
  kill -TERM "$FLASK_PID" 2>/dev/null || true
  rm -f "$FLASK_PID_FILE"
  die "Flask did not become ready (check $LOG_FILE)"
fi
