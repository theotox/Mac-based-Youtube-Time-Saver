#!/bin/bash
# Build a self-contained YTS.app and YTS.dmg.
#
#   - Contents/bin/yts-server  : PyInstaller-frozen Flask app (built separately)
#   - Contents/bin/{llama-server,whisper-cli,ffmpeg, yt-dlp}  : bundled native tools
#   - Contents/Frameworks/*    : their non-system dylibs, rewritten to @rpath
#   - Contents/MacOS/Yts       : AppKit launcher (owns server lifecycle)
#   - Contents/Resources/AppIcon.icns, Info.plist
#
# Everything is ad-hoc signed (no Apple account). On another Mac the first launch
# shows the standard "downloaded from internet" prompt; right-click -> Open once.
set -euo pipefail

SRC="${SRC:-/Users/theotox/yts}"
BUILD="${BUILD:-$SRC/.dmg-build}"
OUT="${OUT:-$BUILD/out}"
DMG_OUT="${DMG_OUT:-$SRC/YTS.dmg}"
BREW_PREFIX="$(brew --prefix)"
VERSION="$(cat "$SRC/VERSION" 2>/dev/null || echo 1.0.18)"

APP="$OUT/Yts.app"
MACOS="$APP/Contents/MacOS"
RES="$APP/Contents/Resources"
FW="$APP/Contents/Frameworks"
BIN="$APP/Contents/bin"

rm -rf "$OUT"; mkdir -p "$MACOS" "$RES" "$FW" "$BIN"

echo "== 1. frozen server =="
[ -f "$BUILD/dist/yts-server" ] || { echo "MISSING $BUILD/dist/yts-server (run the PyInstaller freeze first)"; exit 1; }
cp "$BUILD/dist/yts-server" "$BIN/yts-server"; chmod +x "$BIN/yts-server"

echo "== 2. native binaries =="
# llama-server comes from the LOCAL static-backend build (GGML_BACKEND_DL=OFF): its
# Metal/CPU/BLAS backends are linked as plain dylibs and there is no libomp at all.
# This is what makes the bundle self-contained: Homebrew's llama.cpp instead loads
# backends as .so plugins pinned to /opt/homebrew/.../libexec, and those pull a
# second libomp -> two OpenMP runtimes -> SIGSEGV on the first generated token.
LLAMA_BIN="${LLAMA_BIN:-$BUILD/llama-build/bin}"
[ -f "$LLAMA_BIN/llama-server" ] || {
  echo "MISSING static llama build at $LLAMA_BIN/llama-server";
  echo "  rebuild it first (see dmg/README.md): cmake --target llama-server -DGGML_BACKEND_DL=OFF";
  exit 1;
}
cp "$LLAMA_BIN/llama-server" "$BIN/llama-server"; chmod +x "$BIN/llama-server"
# whisper-cli + ffmpeg come from brew (their shared ggml deps are overridden below by
# the static-build copies, which expose the identical symbols -- same commit 1579b02).
for b in whisper-cli ffmpeg; do
  src="$BREW_PREFIX/bin/$b"
  [ -f "$src" ] || { echo "MISSING brew binary $src"; exit 1; }
  cp "$src" "$BIN/$b"; chmod +x "$BIN/$b"
done
# yt-dlp CLI shim: the app uses the bundled yt_dlp python module; verify_services
# only needs the name to exist on PATH.
printf '#!/bin/sh\n# shim: app uses the bundled yt_dlp python module, not the CLI.\nexit 0\n' > "$BIN/yt-dlp"
chmod +x "$BIN/yt-dlp"

echo "== 3. bundle + rewrite dylibs to @rpath =="
# Map every brew dylib basename -> a path (symlinks INCLUDED: the referenced
# versioned names like libllama.1.dylib are often symlinks to the real file).
find "$BREW_PREFIX" -name '*.dylib' > "$BUILD/dylibs.txt" 2>/dev/null || true
seen="$BUILD/seen.txt"; : > "$seen"

deps() { otool -L "$1" 2>/dev/null | sed -n '2,$p' | awk '{print $1}'; }
is_system() {
  case "$1" in
    /System/*|/usr/lib/*|/usr/libexec/*|@executable_path/*|@loader_path/*) return 0;;
    *) return 1;;
  esac
}
resolve_lib() { grep -m1 "/$1$" "$BUILD/dylibs.txt" || true; }

set_install() {
  local f="$1" base="$2"
  install_name_tool -id "@rpath/$base" "$f" 2>/dev/null || true
  for d in $(deps "$f"); do
    is_system "$d" && continue
    install_name_tool -change "$d" "@rpath/$(basename "$d")" "$f" 2>/dev/null || true
  done
}
copy_one() {
  local base="$1"
  grep -q "^$base$" "$seen" && return 0
  local src; src="$(resolve_lib "$base")"
  [ -z "$src" ] && { echo "WARN unresolved dep: $base" >&2; return 0; }
  local dest="$FW/$base"
  cp -f "$src" "$dest"                 # dereference symlink -> real file
  echo "$base" >> "$seen"
  for d in $(deps "$dest"); do
    is_system "$d" && continue
    copy_one "$(basename "$d")"        # ensure sibling is present
  done
  set_install "$dest" "$base"
}
process_exe() {
  local exe="$1"
  for d in $(deps "$exe"); do
    is_system "$d" && continue
    copy_one "$(basename "$d")"
  done
  for d in $(deps "$exe"); do
    is_system "$d" && continue
    install_name_tool -change "$d" "@rpath/$(basename "$d")" "$exe" 2>/dev/null || true
  done
  install_name_tool -add_rpath "@executable_path/../Frameworks" "$exe" 2>/dev/null || true
}
# Pre-seed the static llama/ggml stack BEFORE the generic copy_one() pass. copy_one()
# resolves deps via Homebrew's dylib list, which would pull Homebrew's plugin-based
# libggml-base.1.dylib (the one that links libomp + expects dlopen plugins) and re-create
# the double-OpenMP crash. Marking these names as already present forces whisper-cli's
# libggml/libggml-base deps to resolve to our static copies (same symbols, no libomp).
echo "   pre-seeding static llama/ggml stack from $LLAMA_BIN"
for s in "$LLAMA_BIN"/lib*.1.dylib "$LLAMA_BIN"/libllama-server-impl.dylib; do
  [ -f "$s" ] || continue
  base="$(basename "$s")"
  cp -L "$s" "$FW/$base"            # dereference symlink -> real Mach-O, keep soname name
  set_install "$FW/$base" "$base"   # install id + deps -> @rpath/...
  echo "$base" >> "$seen"
done
# Drop the baked absolute build-dir rpath so no build path leaks into the bundle.
for s in "$FW"/lib*.1.dylib "$FW"/libllama-server-impl.dylib "$BIN/llama-server"; do
  [ -f "$s" ] && install_name_tool -delete_rpath "$LLAMA_BIN" "$s" 2>/dev/null || true
done
install_name_tool -add_rpath "@executable_path/../Frameworks" "$BIN/llama-server" 2>/dev/null || true

for b in llama-server whisper-cli ffmpeg; do process_exe "$BIN/$b"; done
echo "   bundled $(wc -l < "$seen") dylibs into Frameworks/"

echo "== 4. compile launcher =="
swiftc -parse-as-library -o "$MACOS/Yts" "$SRC/dmg/launcher.swift" -framework AppKit

echo "== 5. icon =="
# sips/iconutil can't write .icns into the DMG staging temp dir; build in the repo
# (a normal writable dir) and copy the result into the bundle.
ICONDIR="$SRC/dmg/_iconwork"; mkdir -p "$ICONDIR"; rm -f "$ICONDIR"/*.png "$ICONDIR"/*.icns
"$SRC/.venv/bin/python" - "$ICONDIR" <<'PYEOF'
import sys, os
from PIL import Image, ImageDraw
out = sys.argv[1]
def make(size):
    img = Image.new("RGBA", (size, size), (0,0,0,0))
    d = ImageDraw.Draw(img); pad = size//10
    d.ellipse([pad,pad,size-pad,size-pad], fill=(46,157,90,255))
    w = max(2, size//12); cx, cy = size//2, size//2
    top, mid, bot = int(size*0.30), int(size*0.50), int(size*0.72)
    left, right = int(size*0.34), int(size*0.66); col = (255,255,255,255)
    d.line([left,top,(cx),mid], fill=col, width=w)
    d.line([right,top,(cx),mid], fill=col, width=w)
    d.line([(cx),mid,(cx),bot], fill=col, width=w)
    return img
make(512).save(os.path.join(out, "icon512.png"))
print("icon512.png written")
PYEOF
if [ -f "$ICONDIR/icon512.png" ]; then
  sips -s format icns "$ICONDIR/icon512.png" --out "$ICONDIR/AppIcon.icns" >/dev/null 2>&1 || true
  if [ -f "$ICONDIR/AppIcon.icns" ]; then
    cp "$ICONDIR/AppIcon.icns" "$RES/AppIcon.icns"
    echo "   AppIcon.icns bundled ($(file -b "$RES/AppIcon.icns"))"
  else
    echo "   WARN: could not build .icns; app will use default icon"
  fi
fi
rm -rf "$ICONDIR"

echo "== 6. Info.plist =="
cat > "$APP/Contents/Info.plist" <<PLIST
<?xml version="1.0" encoding="UTF-8"?>
<!DOCTYPE plist PUBLIC "-//Apple//Apple//DTD PLIST 1.0//EN" "http://www.apple.com/DTDs/PropertyList-1.0.dtd">
<plist version="1.0">
<dict>
  <key>CFBundleName</key><string>YTS</string>
  <key>CFBundleDisplayName</key><string>YTS</string>
  <key>CFBundleIdentifier</key><string>com.theotox.yts</string>
  <key>CFBundleExecutable</key><string>Yts</string>
  <key>CFBundleVersion</key><string>${VERSION}</string>
  <key>CFBundleShortVersionString</key><string>${VERSION}</string>
  <key>CFBundlePackageType</key><string>APPL</string>
  <key>CFBundleIconFile</key><string>AppIcon</string>
  <key>LSMinimumSystemVersion</key><string>11.0</string>
  <key>LSUIApplicationElement</key><false/>
  <key>NSAppTransportSecurity</key>
  <dict>
    <key>NSAllowsLocalNetworking</key><true/>
  </dict>
</dict>
</plist>
PLIST

echo "== 7. ad-hoc sign every Mach-O (and the bundle) =="
# install_name_tool invalidates the original signatures; --deep alone does NOT
# re-sign plain Mach-O files in Contents/bin, so sign each one explicitly first.
for f in "$BIN"/* "$MACOS"/*; do
  file "$f" 2>/dev/null | grep -q Mach-O && codesign --force --sign - "$f" 2>/dev/null || true
done
for f in "$FW"/*.dylib; do
  codesign --force --sign - "$f" 2>/dev/null || true
done
codesign --force --deep --sign - "$APP" 2>&1 | tail -2
codesign --verify --deep --strict "$APP" 2>&1 | tail -3 || echo "(verify warnings ok)"

echo "== 8. DMG =="
cd "$OUT"
rm -f "$DMG_OUT"
hdiutil create -volname "YTS" -srcfolder "Yts.app" -format UDZO "$DMG_OUT" 2>&1 | tail -3
ls -la "$DMG_OUT"
echo "DONE. DMG at: $DMG_OUT"
