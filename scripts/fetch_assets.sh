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
  curl -fSL --retry 5 --retry-delay 3 -A "curl/8.5.0" "${url}" -o "${tmp_zip}"
  echo "[extract] ${name} -> ${dest}"
  unzip -oq "${tmp_zip}" -d "${dest}"
  rm -f "${tmp_zip}"
}

fetch_hdr() {
  local name="$1"
  local url="$2"
  local dest="${ASSETS_DIR}/${name}"
  if [ -f "${dest}" ] && [ -s "${dest}" ]; then
    echo "[skip] ${name} already present"
    return 0
  fi
  echo "[download] ${name} from ${url}"
  curl -fSL --retry 5 --retry-delay 3 -A "curl/8.5.0" "${url}" -o "${dest}.part"
  mv "${dest}.part" "${dest}"
}

fetch_zip "bunny" "https://casual-effects.com/g3d/data10/research/model/bunny/bunny.zip"
fetch_zip "dragon" "https://casual-effects.com/g3d/data10/research/model/dragon/dragon.zip"
fetch_zip "sponza" "https://casual-effects.com/g3d/data10/common/model/crytek_sponza/sponza.zip"
fetch_zip "breakfast_room" "https://casual-effects.com/g3d/data10/research/model/breakfast_room/breakfast_room.zip"
fetch_zip "fireplace_room" "https://casual-effects.com/g3d/data10/research/model/fireplace_room/fireplace_room.zip"
fetch_zip "living_room" "https://casual-effects.com/g3d/data10/research/model/living_room/living_room.zip"
fetch_zip "lost_empire" "https://casual-effects.com/g3d/data10/research/model/lost_empire/lost-empire.zip"
fetch_zip "sportsCar" "https://casual-effects.com/g3d/data10/research/model/sportsCar/sportsCar.zip"
fetch_zip "mori_knob" "https://casual-effects.com/g3d/data10/common/model/mori_knob/mori_knob.zip"

fetch_hdr "studio_small_09_1k.hdr" "https://dl.polyhaven.org/file/ph-assets/HDRIs/hdr/1k/studio_small_09_1k.hdr"
fetch_hdr "autumn_forest_04_1k.hdr" "https://dl.polyhaven.org/file/ph-assets/HDRIs/hdr/1k/autumn_forest_04_1k.hdr"
fetch_hdr "kloofendal_48d_partly_cloudy_puresky_1k.hdr" "https://dl.polyhaven.org/file/ph-assets/HDRIs/hdr/1k/kloofendal_48d_partly_cloudy_puresky_1k.hdr"

# Native zero-dependency loader reads PNG/PPM/TGA (not JPEG). Convert any .jpg textures
# in downloaded scenes to .png and point their .mtl references at .png.
python3 - "${ASSETS_DIR}" <<'PY'
import os, re, sys
from PIL import Image

assets = sys.argv[1]
for name in ["breakfast_room", "living_room"]:
    d = os.path.join(assets, name)
    if not os.path.isdir(d):
        continue
    for root, _, files in os.walk(d):
        for f in files:
            if f.lower().endswith((".jpg", ".jpeg")):
                jp = os.path.join(root, f)
                pp = os.path.splitext(jp)[0] + ".png"
                if not os.path.isfile(pp):
                    Image.open(jp).convert("RGB").save(pp)
            elif f.endswith(".mtl"):
                mp = os.path.join(root, f)
                txt = open(mp, "r", encoding="utf-8", errors="replace").read()
                new_txt = re.sub(r"\.(jpg|jpeg)\b", ".png", txt, flags=re.IGNORECASE)
                if new_txt != txt:
                    open(mp, "w", encoding="utf-8").write(new_txt)
PY

echo "Done. Assets available in ${ASSETS_DIR}/."
