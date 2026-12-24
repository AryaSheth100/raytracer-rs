#!/usr/bin/env bash
# Browser tests for the web demo, in headless Chrome with a real GPU (Linux + Vulkan).
#
#   web/tests/run.sh                  all tests
#   web/tests/run.sh share props      only share_test.mjs and props_test.mjs
#
# Needs web/dist (scripts/build_web.sh), Node, Google Chrome, and Python with numpy and Pillow.
# Override with CHROME=/path and PYTHON=/path. Screenshots go to /tmp/rt-browser-tests.
set -euo pipefail
cd "$(dirname "$0")"
DIST=../dist
OUT=/tmp/rt-browser-tests
MODELS="${OUT}/models"
SAMPLES=https://raw.githubusercontent.com/KhronosGroup/glTF-Sample-Assets/main/Models

[ -f "${DIST}/index.html" ] || { echo "web/dist is missing: run scripts/build_web.sh first"; exit 1; }
[ -d node_modules ] || npm install --silent --no-audit --no-fund

mkdir -p "${MODELS}/BoxTexturedSep"
fetch() { [ -s "$2" ] || curl -fsSL "${SAMPLES}/$1" -o "$2"; }
for m in ABeautifulGame Avocado BoomBox BoxTextured DamagedHelmet Duck Fox WaterBottle; do
  fetch "$m/glTF-Binary/$m.glb" "${MODELS}/$m.glb"
done
for f in BoxTextured.gltf BoxTextured0.bin CesiumLogoFlat.png; do
  fetch "BoxTextured/glTF/$f" "${MODELS}/BoxTexturedSep/$f"
done
mkdir -p "${DIST}/_test" && cp "${MODELS}/BoxTextured.glb" "${DIST}/_test/"

if ! curl -fsS -o /dev/null http://localhost:8765/ 2>/dev/null; then
  python3 -m http.server 8765 --directory "${DIST}" >/dev/null 2>&1 &
  trap 'kill %1' EXIT
  sleep 1
fi

if [ $# -gt 0 ]; then tests=("${@/%/_test.mjs}"); else tests=(*_test.mjs); fi
failed=0
for t in "${tests[@]}"; do
  if output=$(timeout 900 node "$t" 2>&1); then
    printf 'ok      %-20s %s checks\n' "${t%_test.mjs}" "$(grep -c '^PASS' <<<"$output" || true)"
  else
    failed=$((failed + 1))
    printf 'FAILED  %s\n' "${t%_test.mjs}"
    grep -E '^FAIL|Error' <<<"$output" | head -5 || tail -5 <<<"$output"
  fi
done
[ $failed -eq 0 ]
