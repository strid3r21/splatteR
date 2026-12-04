#!/usr/bin/env bash
# Build + run the desktop renderer check with Mesa's software GLES (see main.cpp).
set -euo pipefail
HERE="$(cd "$(dirname "$0")" && pwd)"
OUT="${OUT_DIR:-$HERE/out}"
mkdir -p "$OUT"
g++ -std=c++17 -O2 -include array -o "$OUT/splat-test" "$HERE/main.cpp" "$HERE/../app/src/main/cpp/splat_renderer.cpp" -lEGL -lGLESv2
cd "$OUT"
MESA_JSON=$(ls /usr/share/glvnd/egl_vendor.d/*mesa*.json 2>/dev/null | head -1 || true)
__EGL_VENDOR_LIBRARY_FILENAMES="$MESA_JSON" LIBGL_ALWAYS_SOFTWARE=1 ./splat-test "$@"
