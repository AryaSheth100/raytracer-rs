#!/usr/bin/env bash
set -euo pipefail

ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
DIST_DIR="${ROOT_DIR}/web/dist"
PKG_DIR="${DIST_DIR}/pkg"
ASSETS_OUT="${DIST_DIR}/assets"
PROFILE="${WASM_PROFILE:-wasm-release}"

export PATH="${HOME}/.cargo/bin:${PATH}"

if ! rustup target list --installed | grep -q '^wasm32-unknown-unknown$'; then
  echo "[setup] installing wasm32-unknown-unknown target"
  rustup target add wasm32-unknown-unknown
fi

LOCK_WBG_VER="$(python3 -c '
import re
text = open("'"${ROOT_DIR}/Cargo.lock"'").read()
m = re.search(r"name = \"wasm-bindgen\"\nversion = \"([^\"]+)\"", text)
print(m.group(1) if m else "")
')"

if ! command -v wasm-bindgen >/dev/null 2>&1; then
  echo "[setup] installing wasm-bindgen-cli ${LOCK_WBG_VER}"
  cargo install --locked wasm-bindgen-cli --version "${LOCK_WBG_VER}"
else
  CUR_WBG_VER="$(wasm-bindgen --version | awk "{print \$2}")"
  if [ -n "${LOCK_WBG_VER}" ] && [ "${CUR_WBG_VER}" != "${LOCK_WBG_VER}" ]; then
    echo "[error] wasm-bindgen-cli ${CUR_WBG_VER} != Cargo.lock wasm-bindgen ${LOCK_WBG_VER}"
    echo "Run: cargo install --locked wasm-bindgen-cli --version ${LOCK_WBG_VER}"
    exit 1
  fi
fi

echo "[build] compiling raytracer-web (${PROFILE}, wasm32-unknown-unknown)"
cargo build -p raytracer-web --manifest-path "${ROOT_DIR}/Cargo.toml" \
  --target wasm32-unknown-unknown --profile "${PROFILE}"

WASM_IN="${ROOT_DIR}/target/wasm32-unknown-unknown/${PROFILE}/raytracer_web.wasm"

rm -rf "${DIST_DIR}"
mkdir -p "${PKG_DIR}" "${ASSETS_OUT}"

echo "[bindgen] generating ES module bindings -> ${PKG_DIR}"
wasm-bindgen --target web --no-typescript \
  --out-dir "${PKG_DIR}" \
  --out-name raytracer_web \
  "${WASM_IN}"

WASM_OUT="${PKG_DIR}/raytracer_web_bg.wasm"
if command -v wasm-opt >/dev/null 2>&1; then
  echo "[opt] running wasm-opt -Oz"
  wasm-opt -Oz -o "${WASM_OUT}.opt" "${WASM_OUT}"
  mv "${WASM_OUT}.opt" "${WASM_OUT}"
fi

cp "${ROOT_DIR}/web/www/index.html" "${DIST_DIR}/"
cp "${ROOT_DIR}/web/www/style.css" "${DIST_DIR}/"
cp "${ROOT_DIR}/web/www/app.js" "${DIST_DIR}/"
cp "${ROOT_DIR}/web/www/ui.js" "${ROOT_DIR}/web/www/play.js" "${ROOT_DIR}/web/www/explain.js" "${ROOT_DIR}/web/www/tour.js" \
  "${ROOT_DIR}/web/www/assets.js" "${ROOT_DIR}/web/www/autoscale.js" "${DIST_DIR}/"
cp "${ROOT_DIR}/web/www/worker.js" "${DIST_DIR}/"
cp "${ROOT_DIR}/web/www/diag.html" "${DIST_DIR}/"
cp "${ROOT_DIR}/web/www/diag.js" "${DIST_DIR}/"
mkdir -p "${DIST_DIR}/repro"
cp "${ROOT_DIR}/web/www/repro/index.html" "${DIST_DIR}/repro/"

BUNNY_OBJ="${ROOT_DIR}/assets/bunny/bunny.obj"
if [ ! -f "${BUNNY_OBJ}" ]; then
  echo "[fetch] downloading Stanford Bunny for web bundle"
  mkdir -p "${ROOT_DIR}/assets/bunny"
  TMP_ZIP="${ROOT_DIR}/assets/bunny.zip"
  curl -fSL "https://casual-effects.com/g3d/data10/research/model/bunny/bunny.zip" -o "${TMP_ZIP}"
  unzip -oq "${TMP_ZIP}" -d "${ROOT_DIR}/assets/bunny"
  rm -f "${TMP_ZIP}"
fi

echo "[assets] converting bunny.obj -> bunny.rtmesh"
python3 "${ROOT_DIR}/scripts/obj_to_rtmesh.py" "${BUNNY_OBJ}" "${ASSETS_OUT}/bunny.rtmesh"
cp "${ROOT_DIR}/assets/venice_sunset_1k.hdr" "${ASSETS_OUT}/venice_sunset_1k.hdr"

echo "[scenes] building .rtscene web bundles"
python3 "${ROOT_DIR}/scripts/build_web_scenes.py" \
  --out-dir "${DIST_DIR}/scenes" \
  --assets-out "${ASSETS_OUT}"

echo "[version] stamping files so browsers never mix old and new ones"
python3 - "${DIST_DIR}" <<'PY'
import glob, hashlib, json, os, re, sys

# Pages lets browsers cache every file for 10 minutes. Without versions, a returning visitor
# could get a new index.html with an old stylesheet or script.
dist = sys.argv[1]
digest = lambda data: hashlib.sha256(data).hexdigest()[:10]
read = lambda p: open(p, "rb").read()

files = []
for pattern in ("scenes/*.rtscene", "assets/*"):
    for path in sorted(glob.glob(os.path.join(dist, pattern))):
        data = read(path)
        files.append({"url": "./" + os.path.relpath(path, dist), "hash": digest(data), "bytes": len(data)})
with open(os.path.join(dist, "precache.json"), "w", encoding="utf-8") as f:
    json.dump(files, f)

code = sorted(glob.glob(os.path.join(dist, "*.js")) + glob.glob(os.path.join(dist, "*.css"))
              + glob.glob(os.path.join(dist, "*.html")) + glob.glob(os.path.join(dist, "pkg", "*")))
version = digest(b"".join(read(p) for p in code) + json.dumps(files).encode())
for path in code:
    if not path.endswith((".js", ".html")) or os.sep + "pkg" + os.sep in path:
        continue
    text = open(path, encoding="utf-8").read().replace("__BUILD__", version)
    # import ... from "./x.js" and src/href="./x.js|css"
    text = re.sub(r'(from "|import\("|src="|href=")(\./[\w./-]+\.(?:js|css))"', rf'\1\2?v={version}"', text)
    open(path, "w", encoding="utf-8").write(text)
print(f"  build {version}, {len(files)} files to download ahead ({sum(f['bytes'] for f in files) / 1e6:.1f} MB)")
PY

echo ""
echo "=== Web build size report (web/dist/) ==="
python3 - "${DIST_DIR}" <<'PY'
import gzip, os, sys

dist = sys.argv[1]
total_raw = 0
total_gz = 0
rows = []
for root, _, files in os.walk(dist):
    for name in sorted(files):
        p = os.path.join(root, name)
        rel = os.path.relpath(p, dist)
        data = open(p, "rb").read()
        gz = len(gzip.compress(data, compresslevel=9))
        total_raw += len(data)
        total_gz += gz
        rows.append((rel, len(data), gz))

for rel, raw, gz in sorted(rows):
    print(f"  {rel:34s}  raw: {raw / 1024:8.1f} KiB   gzip: {gz / 1024:8.1f} KiB")
print(f"  {'TOTAL':34s}  raw: {total_raw / (1024*1024):7.2f} MiB   gzip: {total_gz / (1024*1024):7.2f} MiB")
PY
