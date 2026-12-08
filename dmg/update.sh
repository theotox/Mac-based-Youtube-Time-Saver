#!/usr/bin/env bash
# ============================================================================
# update.sh — refresh ALL components of the app and rebuild a new YTS.dmg
#
# This is the "ship a fix / refresh yt-dlp when YouTube changes" script. Run it
# on this Mac whenever:
#   * YouTube changed and you need a newer yt-dlp (the most common case), or
#   * you edited app.py / templates / model_manager.py and want a new build.
#
# What it does (in order):
#   1. upgrade the Python deps in .venv (requirements.txt — incl. yt-dlp)
#   2. (optional) brew-upgrade whisper-cpp / ffmpeg            (--system)
#   3. ensure the STATIC llama.cpp build exists (build once, then cached)
#   4. run the test suite as a safety gate                     (--no-test to skip)
#   5. re-freeze the Flask server into yts-server (via yts-server.spec)
#   6. assemble + sign the bundle and build YTS.dmg (build_dmg.sh)
#
# Usage:
#   ./dmg/update.sh                     deps + freeze + tests + dmg (llama cached)
#   ./dmg/update.sh --version 1.0.19    bump VERSION before building
#   ./dmg/update.sh --system            also brew-upgrade whisper-cpp + ffmpeg
#   ./dmg/update.sh --llama             force-rebuild llama.cpp at the pinned tag
#   ./dmg/update.sh --llama=v1.2.0      rebuild llama.cpp at a specific tag (see note!)
#   ./dmg/update.sh --no-deps           skip the pip upgrade step
#   ./dmg/update.sh --no-test           skip the test gate
#
# NOTE on --llama=<tag>: the bundled whisper-cli (copied from Homebrew) links the
# SAME ggml commit as the static llama build we ship (currently v1.1.1 = ggml 1.2.0,
# commit 1579b02). Moving the llama tag to a newer commit can break that shared-ggml
# assumption; if you bump it, keep Homebrew's whisper-cpp/ggml on a matching commit too.
# The default (no --llama) keeps the matched pair and only rebuilds llama if missing.
# ============================================================================
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"   # repo root (this script is in dmg/)
cd "$ROOT"

# Persistent build dir so the cached llama build survives across sessions.
export BUILD="${BUILD:-$ROOT/.dmg-build}"
export OUT="${OUT:-$BUILD/out}"            # bundle staging (persistent, not the ephemeral temp)
export DMG_OUT="${DMG_OUT:-$ROOT/YTS.dmg}"
# build_dmg.sh derives its llama path from BUILD; pin it explicitly for clarity.
export LLAMA_BIN="${LLAMA_BIN:-$BUILD/llama-build/bin}"
VENV="$ROOT/.venv/bin/python"

# Pinned llama.cpp tag — matches the bundled ggml commit (see note above).
LLAMA_TAG_PIN="v1.1.1"

say()   { echo "[update] $*" >&2; }
warn()  { echo "[update] WARN: $*" >&2; }
die()   { echo "[update] ERROR: $*" >&2; exit 1; }

# --- parse flags -----------------------------------------------------------
DO_DEPS=1 DO_TEST=1 DO_SYSTEM=0 FORCE_LLAMA=0 LLAMA_TAG="" NEW_VERSION=""
while [ $# -gt 0 ]; do
  case "$1" in
    --help|-h)   sed -n '2,40p' "$0" >&2; exit 0 ;;
    --no-deps)   DO_DEPS=0 ;;
    --no-test)   DO_TEST=0 ;;
    --system)    DO_SYSTEM=1 ;;
    --llama)     FORCE_LLAMA=1 ;;
    --llama=*)   FORCE_LLAMA=1; LLAMA_TAG="${1#--llama=}" ;;
    --version)   [ $# -ge 2 ] || die "--version needs a value"; NEW_VERSION="$2"; shift 2 ;;
    *)           die "unknown flag: $1 (see --help)" ;;
  esac
  shift
done
LLAMA_TAG="${LLAMA_TAG:-$LLAMA_TAG_PIN}"

# --- preconditions ---------------------------------------------------------
[ -x "$VENV" ] || die ".venv not found at $VENV (create it: python3 -m venv .venv && .venv/bin/pip install -r requirements.txt)"
command -v brew >/dev/null 2>&1 || die "Homebrew not found on PATH (needed to bundle whisper-cli/ffmpeg)"
command -v swiftc >/dev/null 2>&1 || die "swiftc not found (install Xcode CLI tools)"
command -v hdiutil >/dev/null 2>&1 || die "hdiutil not found"

# --- 0. optional version bump ----------------------------------------------
if [ -n "$NEW_VERSION" ]; then
  printf '%s' "$NEW_VERSION" > "$ROOT/VERSION"
  say "VERSION -> $NEW_VERSION"
fi

# --- 1. refresh Python deps (incl. yt-dlp) ---------------------------------
if [ "$DO_DEPS" = 1 ]; then
  say "Upgrading Python dependencies (requirements.txt)..."
  "$VENV" -m pip install -r requirements.txt --upgrade >/dev/null
  say "  yt-dlp -> $("$VENV" -m pip show yt-dlp 2>/dev/null | awk '/^Version:/ {print $2}')"
else
  say "Skipping pip upgrade (--no-deps)"
fi

# --- 2. optional Homebrew tool refresh -------------------------------------
if [ "$DO_SYSTEM" = 1 ]; then
  say "brew upgrade whisper-cpp ffmpeg..."
  brew upgrade whisper-cpp ffmpeg 2>&1 | tail -n 3 >&2 || true
else
  say "Skipping brew tool upgrade (use --system to refresh whisper-cpp/ffmpeg)"
fi

# --- 3. ensure the STATIC llama.cpp build ----------------------------------
NEED_LLAMA=0
if [ "$FORCE_LLAMA" = 1 ]; then NEED_LLAMA=1
elif [ ! -f "$LLAMA_BIN/llama-server" ]; then NEED_LLAMA=1   # first run / cache lost
fi

if [ "$NEED_LLAMA" = 1 ]; then
  command -v cmake >/dev/null 2>&1 || { say "Installing cmake (build-time only)..."; brew install cmake >/dev/null 2>&1 || brew install cmake; }
  say "Building llama.cpp (static backends, tag=$LLAMA_TAG)..."
  rm -rf "$BUILD/llama.cpp-src" "$BUILD/llama-build"
  mkdir -p "$BUILD"
  git clone --depth 1 --branch "$LLAMA_TAG" https://github.com/ggml-org/llama.cpp "$BUILD/llama.cpp-src"
  cmake -S "$BUILD/llama.cpp-src" -B "$BUILD/llama-build" \
    -DCMAKE_BUILD_TYPE=Release -DBUILD_SHARED_LIBS=ON \
    -DLLAMA_BUILD_SERVER=ON -DLLAMA_BUILD_EXAMPLES=OFF -DLLAMA_BUILD_TESTS=OFF \
    -DGGML_BACKEND_DL=OFF -DGGML_METAL=ON >/dev/null
  cmake --build "$BUILD/llama-build" --config Release --target llama-server -j8 >/dev/null
  [ -f "$LLAMA_BIN/llama-server" ] || die "llama-server build failed"
  say "  llama-server built at $LLAMA_BIN"
else
  say "Using cached llama.cpp build at $LLAMA_BIN"
fi

# --- 4. test gate ----------------------------------------------------------
if [ "$DO_TEST" = 1 ]; then
  say "Running test suite..."
  "$VENV" -m pytest -q 2>&1 | tail -n 5 >&2 || die "Tests failed — fix before shipping a new DMG"
else
  say "Skipping tests (--no-test)"
fi

# --- 5. re-freeze the Flask server -----------------------------------------
say "Freezing Flask server (yts-server.spec)..."
mkdir -p "$BUILD/dist" "$BUILD/work"
"$VENV" -m PyInstaller --noconfirm --distpath "$BUILD/dist" --workpath "$BUILD/work" yts-server.spec >/dev/null
[ -f "$BUILD/dist/yts-server" ] || die "PyInstaller did not produce $BUILD/dist/yts-server"
say "  yts-server frozen ($(du -h "$BUILD/dist/yts-server" | cut -f1))"

# --- 6. assemble bundle + build DMG ----------------------------------------
say "Building the app bundle and DMG..."
"$ROOT/dmg/build_dmg.sh" 2>&1 | tail -n 20 >&2
[ -f "$DMG_OUT" ] || die "build_dmg.sh did not produce $DMG_OUT"

# --- summary ---------------------------------------------------------------
SIZE="$(du -h "$DMG_OUT" | cut -f1)"
SHA="$(shasum -a 256 "$DMG_OUT" | awk '{print $1}')"
say "Done."
say "  DMG     : $DMG_OUT ($SIZE)"
say "  SHA256  : $SHA"
say "  Version : $(cat "$ROOT/VERSION" 2>/dev/null || echo unknown)"
say "Send the new DMG; recipients just copy it onto their Apple-Silicon Mac and"
say "open it once past Gatekeeper. Models download on first use (needs internet)."
