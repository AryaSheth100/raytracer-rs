#!/usr/bin/env bash
set -euo pipefail

ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
ASSETS_DIR="${ROOT_DIR}/assets"
mkdir -p "${ASSETS_DIR}"

fetch_zip() {
  local name="$1"
  local url="$2"
  local dest="${ASSETS_DIR}/${name}"
  if [ -d "${dest}" ] && [ -n "$(ls -A "${dest}" 2>/dev/null)" ]; then
    echo "[skip] ${name} already present in ${dest}"
    return 0
  fi
  mkdir -p "${dest}"
  local tmp_zip="${ASSETS_DIR}/${name}.zip"
  echo "[download] ${name} from ${url}"
  curl -fSL "${url}" -o "${tmp_zip}"
  echo "[extract] ${name} -> ${dest}"
  unzip -oq "${tmp_zip}" -d "${dest}"
  rm -f "${tmp_zip}"
}

fetch_zip "bunny" "https://casual-effects.com/g3d/data10/research/model/bunny/bunny.zip"
fetch_zip "dragon" "https://casual-effects.com/g3d/data10/research/model/dragon/dragon.zip"
fetch_zip "sponza" "https://casual-effects.com/g3d/data10/common/model/crytek_sponza/sponza.zip"

echo "Done. Assets available in ${ASSETS_DIR}/{bunny,dragon,sponza}."
