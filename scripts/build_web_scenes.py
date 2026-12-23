#!/usr/bin/env python3
"""Download real-world assets (if missing) and build compact .rtscene (RTS1) web bundles."""

from __future__ import annotations

import argparse
import io
import json
import math
import os
import struct
import subprocess
import sys
import time
import zipfile
from typing import Any
import zlib

from PIL import Image

ROOT_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
ASSETS_DIR = os.path.join(ROOT_DIR, "assets")
SCENES_DIR = os.path.join(ROOT_DIR, "scenes")
DEFAULT_OUT_DIR = os.path.join(ROOT_DIR, "web", "dist", "scenes")
DEFAULT_ASSETS_OUT = os.path.join(ROOT_DIR, "web", "dist", "assets")

BAKE = ["cargo", "run", "--release", "--quiet", "--example", "bake_rtscene", "--"]

# Exact URLs verified from casual-effects.com/g3d/data10/<path>/info.js
MODEL_ZIPS: dict[str, str] = {
    "bunny": "https://casual-effects.com/g3d/data10/research/model/bunny/bunny.zip",
    "dragon": "https://casual-effects.com/g3d/data10/research/model/dragon/dragon.zip",
    "breakfast_room": "https://casual-effects.com/g3d/data10/research/model/breakfast_room/breakfast_room.zip",
    "fireplace_room": "https://casual-effects.com/g3d/data10/research/model/fireplace_room/fireplace_room.zip",
    "living_room": "https://casual-effects.com/g3d/data10/research/model/living_room/living_room.zip",
    "lost_empire": "https://casual-effects.com/g3d/data10/research/model/lost_empire/lost-empire.zip",
    "sportsCar": "https://casual-effects.com/g3d/data10/research/model/sportsCar/sportsCar.zip",
    "mori_knob": "https://casual-effects.com/g3d/data10/common/model/mori_knob/mori_knob.zip",
}

POLYHAVEN_HDRIS: dict[str, str] = {
    "studio_small_09_1k.hdr": "https://dl.polyhaven.org/file/ph-assets/HDRIs/hdr/1k/studio_small_09_1k.hdr",
    "autumn_forest_04_1k.hdr": "https://dl.polyhaven.org/file/ph-assets/HDRIs/hdr/1k/autumn_forest_04_1k.hdr",
    "kloofendal_48d_partly_cloudy_puresky_1k.hdr": "https://dl.polyhaven.org/file/ph-assets/HDRIs/hdr/1k/kloofendal_48d_partly_cloudy_puresky_1k.hdr",
}

# Scenes compiled into .rtscene bundles for web lazy-loading.
WEB_SCENES: list[dict[str, Any]] = [
    {
        "id": "bunny",
        "title": "Stanford Bunny",
        "subtitle": "Frosted Glass + HDRI",
        "scene_json": "bunny.json",
        "max_tex_dim": 1024,
        "nearest_tex": False,
        "decimate_grid": None,
        "author": "Stanford University Computer Graphics Laboratory",
        "license": "Stanford Scan (non-commercial research / educational)",
        "source": "https://casual-effects.com/data/",
    },
    {
        "id": "breakfast_room",
        "title": "Breakfast Room",
        "subtitle": "Sunlit Interior",
        "scene_json": "breakfast_room.json",
        "max_tex_dim": 1024,
        "nearest_tex": False,
        "decimate_grid": None,
        "author": "Wig42 (Blender), Morgan McGuire & Benedikt Bitterli",
        "license": "CC BY 3.0",
        "source": "https://casual-effects.com/data/",
    },
    {
        "id": "fireplace_room",
        "title": "Fireplace Room",
        "subtitle": "Interior + Glass + Mirror",
        "scene_json": "fireplace_room.json",
        "max_tex_dim": 1024,
        "nearest_tex": False,
        "decimate_grid": None,
        "author": "Wig42, Benedikt Bitterli, Nicholas Hull & Morgan McGuire",
        "license": "CC BY 3.0",
        "source": "https://casual-effects.com/data/",
    },
    {
        "id": "living_room",
        "title": "Living Room",
        "subtitle": "Textured Interior",
        "scene_json": "living_room.json",
        "max_tex_dim": 768,
        "nearest_tex": False,
        "decimate_grid": None,
        "author": "Jay-Artist, Benedikt Bitterli, Nicholas Hull & Morgan McGuire",
        "license": "CC BY 3.0",
        "source": "https://casual-effects.com/data/",
    },
    {
        "id": "lost_empire",
        "title": "Lost Empire",
        "subtitle": "Minecraft City + Sun & Sky",
        "scene_json": "lost_empire.json",
        "max_tex_dim": 1024,
        "nearest_tex": True,
        "decimate_grid": None,
        "author": "Morgan McGuire (Mineways)",
        "license": "CC BY 3.0",
        "source": "https://casual-effects.com/data/",
    },
    {
        "id": "sportsCar",
        "title": "Sports Car",
        "subtitle": "Glossy Paint + Glass + HDRI",
        "scene_json": "sportsCar.json",
        "max_tex_dim": 1024,
        "nearest_tex": False,
        "decimate_grid": None,
        "author": "Yasutoshi Mori & Jamie Lesser",
        "license": "CC BY 4.0",
        "source": "https://casual-effects.com/data/",
    },
    {
        "id": "mori_knob",
        "title": "Mori Knob Trio",
        "subtitle": "Metal / Glass / Diffuse + HDRI",
        "scene_json": "mori_knob.json",
        "max_tex_dim": 1024,
        "nearest_tex": False,
        "decimate_grid": None,
        "author": "Yasutoshi Mori, Kenny Jones & Morgan McGuire",
        "license": "CC BY 3.0",
        "source": "https://casual-effects.com/data/",
    },
    {
        "id": "dragon",
        "title": "Stanford Dragon",
        "subtitle": "Gold Metal + HDRI",
        "scene_json": "dragon.json",
        "max_tex_dim": 1024,
        "nearest_tex": False,
        "decimate_grid": 260,
        "author": "Stanford University Computer Graphics Laboratory",
        "license": "Stanford Scan (non-commercial research / educational)",
        "source": "https://casual-effects.com/data/",
    },
]


def download_with_retries(url: str, dest: str, attempts: int = 5) -> None:
    os.makedirs(os.path.dirname(os.path.abspath(dest)), exist_ok=True)
    tmp = dest + ".part"
    last_err = ""
    for attempt in range(1, attempts + 1):
        try:
            cmd = [
                "curl",
                "-fSL",
                "--connect-timeout",
                "20",
                "--max-time",
                "300",
                "-A",
                "curl/8.5.0",
                url,
                "-o",
                tmp,
            ]
            subprocess.run(cmd, check=True)
            if os.path.getsize(tmp) == 0:
                raise RuntimeError("downloaded empty file")
            os.replace(tmp, dest)
            return
        except Exception as exc:
            last_err = str(exc)
            if os.path.exists(tmp):
                os.remove(tmp)
            if attempt < attempts:
                wait = min(20, 2 * attempt)
                print(
                    f"[retry {attempt}/{attempts}] download failed for {url}: {exc}; waiting {wait}s",
                    flush=True,
                )
                time.sleep(wait)
    raise RuntimeError(f"Failed to download {url} after {attempts} attempts: {last_err}")


def ensure_assets() -> None:
    os.makedirs(ASSETS_DIR, exist_ok=True)
    for name, url in MODEL_ZIPS.items():
        dest_dir = os.path.join(ASSETS_DIR, name)
        if os.path.isdir(dest_dir) and any(os.scandir(dest_dir)):
            continue
        zip_path = os.path.join(ASSETS_DIR, f"{name}.zip")
        if not os.path.isfile(zip_path):
            print(f"[fetch] {name} <- {url}", flush=True)
            download_with_retries(url, zip_path)
        print(f"[extract] {zip_path} -> {dest_dir}", flush=True)
        os.makedirs(dest_dir, exist_ok=True)
        with zipfile.ZipFile(zip_path) as zf:
            zf.extractall(dest_dir)
        os.remove(zip_path)

    for fname, url in POLYHAVEN_HDRIS.items():
        dest_hdr = os.path.join(ASSETS_DIR, fname)
        if os.path.isfile(dest_hdr) and os.path.getsize(dest_hdr) > 0:
            continue
        print(f"[fetch] {fname} <- {url}", flush=True)
        download_with_retries(url, dest_hdr)


def luma(c: tuple[float, float, float]) -> float:
    return 0.2126 * c[0] + 0.7152 * c[1] + 0.0722 * c[2]


def ns_to_roughness(ns: float) -> float:
    alpha = math.sqrt(2.0 / (max(0.0, ns) + 2.0))
    return min(1.0, max(0.0, math.sqrt(alpha)))


def parse_map_filename(rest: str) -> str | None:
    tokens = rest.split()
    i = 0
    while i < len(tokens):
        t = tokens[i]
        if t.startswith("-"):
            if t in ("-o", "-s", "-t"):
                i += 4
            elif t == "-mm":
                i += 3
            elif t in ("-bm", "-boost", "-clamp", "-blendu", "-blendv", "-imfchan", "-texres"):
                i += 2
            else:
                i += 1
            continue
        return " ".join(tokens[i:]).replace("\\", "/")
    return None


def parse_rgb_tokens(tokens: list[str]) -> tuple[float, float, float]:
    r = float(tokens[0])
    g = float(tokens[1]) if len(tokens) > 1 else r
    b = float(tokens[2]) if len(tokens) > 2 else g
    return (r, g, b)


def mtl_to_material(entry: dict[str, Any]) -> tuple[dict[str, Any], str | None, str | None]:
    ke = entry["ke"]
    if ke[0] > 0.0 or ke[1] > 0.0 or ke[2] > 0.0:
        return ({"type": "emissive", "color": list(ke)}, None, None)
    tf = entry["tf"]
    kd = entry["kd"]
    ks = entry["ks"]
    ni = entry["ni"]
    d = entry["d"]
    illum = entry["illum"]
    map_kd = entry["map_kd"]
    map_d = entry["map_d"]

    tf_transmissive = (tf[0] < 0.99 or tf[1] < 0.99 or tf[2] < 0.99) and luma(kd) < 0.05 and map_kd is None
    is_dielectric = d < 0.99 or (illum in (4, 6, 7, 9) and (ni > 1.001 or tf_transmissive))
    if is_dielectric:
        if ni > 1.001:
            ior = ni
        elif ni > 0.0 and not tf_transmissive:
            ior = ni
        else:
            ior = 1.5
        roughness = 0.0 if illum in (4, 6) else ns_to_roughness(entry["ns"])
        return ({"type": "dielectric", "ior": ior, "roughness": roughness}, None, None)

    ks_max = max(ks)
    if map_kd is None and (illum in (3, 5) or (ks_max >= 0.4 and luma(kd) < 0.25 and ks_max > luma(kd) * 2.0)):
        albedo = ks if luma(ks) > 0.0 else kd
        return (
            {"type": "metal", "albedo": list(albedo), "roughness": ns_to_roughness(entry["ns"])},
            map_kd,
            map_d,
        )

    eff_kd = (1.0, 1.0, 1.0) if (map_kd is not None and kd == (0.0, 0.0, 0.0)) else kd
    return ({"type": "lambertian", "albedo": list(eff_kd)}, map_kd, map_d)


def parse_mtl_file(mtl_path: str) -> dict[str, dict[str, Any]]:
    mtl_dir = os.path.dirname(mtl_path)
    out: dict[str, dict[str, Any]] = {}
    cur_name: str | None = None
    cur: dict[str, Any] = {}

    def new_entry() -> dict[str, Any]:
        return {
            "kd": (0.7, 0.7, 0.7),
            "ks": (0.0, 0.0, 0.0),
            "ke": (0.0, 0.0, 0.0),
            "tf": (1.0, 1.0, 1.0),
            "ns": 10.0,
            "ni": 1.5,
            "d": 1.0,
            "illum": 2,
            "map_kd": None,
            "map_d": None,
        }

    def flush() -> None:
        if cur_name is None:
            return
        mat, kd_rel, d_rel = mtl_to_material(cur)
        out[cur_name] = {
            "material": mat,
            "map_kd": os.path.normpath(os.path.join(mtl_dir, kd_rel)) if kd_rel else None,
            "map_d": os.path.normpath(os.path.join(mtl_dir, d_rel)) if d_rel else None,
        }

    cur = new_entry()
    with open(mtl_path, "r", encoding="utf-8", errors="replace") as f:
        for raw in f:
            line = raw.split("#", 1)[0].strip()
            if not line:
                continue
            parts = line.split()
            cmd = parts[0]
            if cmd == "newmtl":
                flush()
                cur_name = parts[1] if len(parts) > 1 else ""
                cur = new_entry()
            elif cmd == "Kd" and len(parts) >= 2:
                cur["kd"] = parse_rgb_tokens(parts[1:])
            elif cmd == "Ks" and len(parts) >= 2:
                cur["ks"] = parse_rgb_tokens(parts[1:])
            elif cmd == "Ke" and len(parts) >= 2:
                cur["ke"] = parse_rgb_tokens(parts[1:])
            elif cmd == "Tf" and len(parts) >= 2:
                cur["tf"] = parse_rgb_tokens(parts[1:])
            elif cmd == "Ns" and len(parts) >= 2:
                cur["ns"] = float(parts[1])
            elif cmd == "Ni" and len(parts) >= 2:
                cur["ni"] = float(parts[1])
            elif cmd == "d" and len(parts) >= 2:
                cur["d"] = float(parts[1])
            elif cmd == "Tr" and len(parts) >= 2:
                cur["d"] = min(1.0, max(0.0, 1.0 - float(parts[1])))
            elif cmd == "illum" and len(parts) >= 2:
                cur["illum"] = int(parts[1])
            elif cmd == "map_Kd":
                cur["map_kd"] = parse_map_filename(line[len("map_Kd") :].strip())
            elif cmd == "map_d":
                cur["map_d"] = parse_map_filename(line[len("map_d") :].strip())
    flush()
    return out


def resolve_tex_path(path: str | None) -> str | None:
    if path is None:
        return None
    if os.path.isfile(path):
        return path
    # If MTL was patched to .png or still points to .jpg, fall back cleanly
    stem, ext = os.path.splitext(path)
    for alt in (".png", ".jpg", ".jpeg", ".tga", ".ppm"):
        cand = stem + alt
        if os.path.isfile(cand):
            return cand
    return None


def encode_texture_png(
    kd_path: str | None, d_path: str | None, max_dim: int, nearest: bool
) -> tuple[bytes, bool]:
    resample = Image.Resampling.NEAREST if nearest else Image.Resampling.LANCZOS
    kd_real = resolve_tex_path(kd_path)
    d_real = resolve_tex_path(d_path)
    if kd_real is None and d_real is None:
        raise FileNotFoundError(f"Missing texture: kd={kd_path} d={d_path}")

    if kd_real is not None:
        im = Image.open(kd_real).convert("RGBA")
        w, h = im.size
        if max(w, h) > max_dim:
            scale = max_dim / max(w, h)
            nw = max(1, int(round(w * scale)))
            nh = max(1, int(round(h * scale)))
            im = im.resize((nw, nh), resample)
        if d_real is not None:
            mask = Image.open(d_real)
            if mask.mode == "P" and "transparency" in mask.info:
                mask = mask.convert("RGBA").getchannel("A")
            elif mask.mode in ("RGBA", "LA"):
                # Match apply_opacity_mask: RGB luma or alpha if RGB uniform
                rgb = mask.convert("RGB")
                mask = rgb.convert("L")
            else:
                mask = mask.convert("L")
            if mask.size != im.size:
                mask = mask.resize(im.size, resample)
            im.putalpha(mask)
            has_alpha = True
        else:
            extrema = im.getchannel("A").getextrema()
            has_alpha = extrema[0] < 255
            if not has_alpha:
                im = im.convert("RGB")
    else:
        mask = Image.open(d_real).convert("L")
        w, h = mask.size
        if max(w, h) > max_dim:
            scale = max_dim / max(w, h)
            nw = max(1, int(round(w * scale)))
            nh = max(1, int(round(h * scale)))
            mask = mask.resize((nw, nh), resample)
        im = Image.new("RGBA", mask.size, (255, 255, 255, 255))
        im.putalpha(mask)
        has_alpha = True

    buf = io.BytesIO()
    im.save(buf, format="PNG", optimize=True)
    return store_png(buf.getvalue()), has_alpha


def store_png(png: bytes) -> bytes:
    """The same PNG without compression: the bundle around it is compressed as a whole, so the
    browser unpacks everything in one go."""
    out, pos, idat = bytearray(png[:8]), 8, b""

    def chunk(kind: bytes, data: bytes) -> bytes:
        return struct.pack(">I", len(data)) + kind + data + struct.pack(">I", zlib.crc32(kind + data))

    while pos < len(png):
        size = struct.unpack(">I", png[pos : pos + 4])[0]
        kind, data = png[pos + 4 : pos + 8], png[pos + 8 : pos + 8 + size]
        pos += 12 + size
        if kind == b"IDAT":
            idat += data
        elif kind == b"IEND":
            out += chunk(b"IDAT", zlib.compress(zlib.decompress(idat), level=0)) + chunk(kind, data)
        else:
            out += chunk(kind, data)
    return bytes(out)


def transform_mesh_data(
    positions: list[tuple[float, float, float]],
    normals: list[tuple[float, float, float]],
    translate: list[float],
    rotate_deg: list[float],
    scale: list[float],
) -> tuple[list[tuple[float, float, float]], list[tuple[float, float, float]]]:
    rx, ry, rz = (math.radians(a) for a in rotate_deg)
    sx, cx = math.sin(rx), math.cos(rx)
    sy, cy = math.sin(ry), math.cos(ry)
    sz, cz = math.sin(rz), math.cos(rz)
    tx, ty, tz = translate
    scx, scy, scz = scale

    def rot(v: tuple[float, float, float]) -> tuple[float, float, float]:
        x, y, z = v
        y1, z1 = y * cx - z * sx, y * sx + z * cx
        x2, z2 = x * cy + z1 * sy, -x * sy + z1 * cy
        x3, y3 = x2 * cz - y1 * sz, x2 * sz + y1 * cz
        return (x3, y3, z2)

    out_p = []
    for px, py, pz in positions:
        rxp, ryp, rzp = rot((px * scx, py * scy, pz * scz))
        out_p.append((rxp + tx, ryp + ty, rzp + tz))

    inv_x = 1.0 / scx if abs(scx) > 1e-12 else 1.0
    inv_y = 1.0 / scy if abs(scy) > 1e-12 else 1.0
    inv_z = 1.0 / scz if abs(scz) > 1e-12 else 1.0
    out_n = []
    for nx, ny, nz in normals:
        if nx * nx + ny * ny + nz * nz < 1e-24:
            out_n.append((0.0, 0.0, 0.0))
            continue
        rnx, rny, rnz = rot((nx * inv_x, ny * inv_y, nz * inv_z))
        l2 = rnx * rnx + rny * rny + rnz * rnz
        if l2 > 1e-24:
            inv_l = 1.0 / math.sqrt(l2)
            out_n.append((rnx * inv_l, rny * inv_l, rnz * inv_l))
        else:
            out_n.append((0.0, 0.0, 0.0))
    return out_p, out_n


def decimate_vertex_clustering(
    verts: list[tuple[float, float, float, float, float, float, float, float]],
    tris: list[tuple[int, int, int, int]],
    grid_res: int,
) -> tuple[list[tuple[float, float, float, float, float, float, float, float]], list[tuple[int, int, int, int]]]:
    """Grid-based vertex clustering preserving per-material boundaries and smooth normals."""
    if not verts or not tris:
        return verts, tris

    bmin = [min(v[i] for v in verts) for i in range(3)]
    bmax = [max(v[i] for v in verts) for i in range(3)]
    extent = max(bmax[i] - bmin[i] for i in range(3))
    cell_size = max(1e-9, extent / grid_res)

    cell_map: dict[tuple[int, int, int], int] = {}
    accum: list[list[float]] = []  # [px, py, pz, u, v, count]
    v_remap: list[int] = [0] * len(verts)

    for idx, v in enumerate(verts):
        gx = int((v[0] - bmin[0]) / cell_size)
        gy = int((v[1] - bmin[1]) / cell_size)
        gz = int((v[2] - bmin[2]) / cell_size)
        key = (gx, gy, gz)
        cid = cell_map.get(key)
        if cid is None:
            cid = len(accum)
            cell_map[key] = cid
            accum.append([v[0], v[1], v[2], v[6], v[7], 1.0])
        else:
            a = accum[cid]
            a[0] += v[0]
            a[1] += v[1]
            a[2] += v[2]
            a[3] += v[6]
            a[4] += v[7]
            a[5] += 1.0
        v_remap[idx] = cid

    new_pos = [(a[0] / a[5], a[1] / a[5], a[2] / a[5], a[3] / a[5], a[4] / a[5]) for a in accum]
    n_accum = [[0.0, 0.0, 0.0] for _ in range(len(new_pos))]
    new_tris: list[tuple[int, int, int, int]] = []

    for i0, i1, i2, mid in tris:
        ni0 = v_remap[i0]
        ni1 = v_remap[i1]
        ni2 = v_remap[i2]
        if ni0 == ni1 or ni1 == ni2 or ni2 == ni0:
            continue
        p0 = new_pos[ni0]
        p1 = new_pos[ni1]
        p2 = new_pos[ni2]
        ex, ey, ez = p1[0] - p0[0], p1[1] - p0[1], p1[2] - p0[2]
        fx, fy, fz = p2[0] - p0[0], p2[1] - p0[1], p2[2] - p0[2]
        cx = ey * fz - ez * fy
        cy = ez * fx - ex * fz
        cz = ex * fy - ey * fx
        if cx * cx + cy * cy + cz * cz <= 1e-24:
            continue
        for k in (ni0, ni1, ni2):
            n_accum[k][0] += cx
            n_accum[k][1] += cy
            n_accum[k][2] += cz
        new_tris.append((ni0, ni1, ni2, mid))

    new_verts: list[tuple[float, float, float, float, float, float, float, float]] = []
    for k, (px, py, pz, u, v) in enumerate(new_pos):
        nx, ny, nz = n_accum[k]
        l2 = nx * nx + ny * ny + nz * nz
        if l2 > 1e-24:
            inv = 1.0 / math.sqrt(l2)
            nx, ny, nz = nx * inv, ny * inv, nz * inv
        else:
            nx, ny, nz = 0.0, 1.0, 0.0
        new_verts.append((px, py, pz, nx, ny, nz, u, v))

    return new_verts, new_tris


def material_key(mat: dict[str, Any], tex_id: int | None, has_alpha: bool) -> tuple[Any, ...]:
    t = mat["type"]
    if t == "lambertian":
        a = tuple(round(float(x), 6) for x in mat["albedo"])
        return (t, a, tex_id, has_alpha)
    if t == "metal":
        a = tuple(round(float(x), 6) for x in mat["albedo"])
        return (t, a, round(float(mat.get("roughness", 0.0)), 6), tex_id, has_alpha)
    if t == "dielectric":
        return (t, round(float(mat.get("ior", 1.5)), 6), round(float(mat.get("roughness", 0.0)), 6))
    if t == "emissive":
        c = tuple(round(float(x), 6) for x in mat["color"])
        return (t, c)
    raise ValueError(f"unknown material type: {t}")


def build_rtscene(spec: dict[str, Any], out_dir: str) -> dict[str, Any]:
    scene_path = os.path.join(SCENES_DIR, spec["scene_json"])
    base_dir = os.path.dirname(scene_path)
    with open(scene_path, "r", encoding="utf-8") as f:
        sjson = json.load(f)

    max_tex_dim = int(spec.get("max_tex_dim", 1024))
    nearest_tex = bool(spec.get("nearest_tex", False))
    decimate_grid = spec.get("decimate_grid")

    textures_png: list[bytes] = []
    tex_cache: dict[tuple[str | None, str | None], tuple[int, bool]] = {}
    materials_list: list[dict[str, Any]] = []
    mat_cache: dict[tuple[Any, ...], int] = {}

    verts: list[tuple[float, float, float, float, float, float, float, float]] = []
    vert_cache: dict[tuple[float, float, float, float, float, float, float, float], int] = {}
    tris: list[tuple[int, int, int, int]] = []

    def intern_material(mat_dict: dict[str, Any], tex_id: int | None, has_alpha: bool) -> int:
        k = material_key(mat_dict, tex_id, has_alpha)
        mid = mat_cache.get(k)
        if mid is None:
            mid = len(materials_list)
            entry = dict(mat_dict)
            entry["tex_id"] = tex_id
            entry["has_alpha"] = bool(has_alpha and tex_id is not None)
            materials_list.append(entry)
            mat_cache[k] = mid
        return mid

    default_mat = {"type": "lambertian", "albedo": [0.7, 0.7, 0.7]}

    for mesh_item in sjson.get("meshes", []):
        obj_path = os.path.normpath(os.path.join(base_dir, mesh_item["obj"]))
        obj_dir = os.path.dirname(obj_path)
        skip_mats = set(mesh_item.get("skip_materials", []))
        per_mat_overrides = mesh_item.get("material_overrides", {})
        whole_override = mesh_item.get("material")

        raw_pos: list[tuple[float, float, float]] = []
        raw_vt: list[tuple[float, float]] = []
        raw_vn: list[tuple[float, float, float]] = []
        mtl_defs: dict[str, dict[str, Any]] = {}

        # First pass: read positions, texcoords, normals, mtls, and raw face tuples
        raw_faces: list[tuple[tuple[int, int | None, int | None], tuple[int, int | None, int | None], tuple[int, int | None, int | None], str | None]] = []
        active_mtl: str | None = None

        def resolve_idx(raw_i: int, length: int) -> int:
            return raw_i - 1 if raw_i > 0 else length + raw_i

        with open(obj_path, "r", encoding="utf-8", errors="replace") as f:
            for line in f:
                s = line.split("#", 1)[0].strip()
                if not s:
                    continue
                parts = s.split()
                cmd = parts[0]
                if cmd == "v":
                    raw_pos.append((float(parts[1]), float(parts[2]), float(parts[3])))
                elif cmd == "vt":
                    raw_vt.append((float(parts[1]), float(parts[2]) if len(parts) > 2 else 0.0))
                elif cmd == "vn":
                    nx, ny, nz = float(parts[1]), float(parts[2]), float(parts[3])
                    l2 = nx * nx + ny * ny + nz * nz
                    if l2 > 1e-24:
                        inv = 1.0 / math.sqrt(l2)
                        raw_vn.append((nx * inv, ny * inv, nz * inv))
                    else:
                        raw_vn.append((0.0, 0.0, 0.0))
                elif cmd == "mtllib":
                    rel = s[len("mtllib") :].strip().replace("\\", "/")
                    mp = os.path.normpath(os.path.join(obj_dir, rel))
                    if os.path.isfile(mp):
                        mtl_defs.update(parse_mtl_file(mp))
                elif cmd == "usemtl":
                    active_mtl = s[len("usemtl") :].strip()
                elif cmd == "f":
                    fverts: list[tuple[int, int | None, int | None]] = []
                    for tok in parts[1:]:
                        sub = tok.split("/")
                        vi = resolve_idx(int(sub[0]), len(raw_pos))
                        ti = resolve_idx(int(sub[1]), len(raw_vt)) if len(sub) > 1 and sub[1] else None
                        ni = resolve_idx(int(sub[2]), len(raw_vn)) if len(sub) > 2 and sub[2] else None
                        fverts.append((vi, ti, ni))
                    if len(fverts) < 3:
                        continue
                    v0 = fverts[0]
                    for k in range(1, len(fverts) - 1):
                        raw_faces.append((v0, fverts[k], fverts[k + 1], active_mtl))

        translate = mesh_item.get("translate", [0.0, 0.0, 0.0])
        rotate_deg = mesh_item.get("rotate_deg", [0.0, 0.0, 0.0])
        sc_raw = mesh_item.get("scale", 1.0)
        scale = [sc_raw, sc_raw, sc_raw] if isinstance(sc_raw, (int, float)) else list(sc_raw)
        if translate != [0.0, 0.0, 0.0] or rotate_deg != [0.0, 0.0, 0.0] or scale != [1.0, 1.0, 1.0]:
            raw_pos, raw_vn = transform_mesh_data(raw_pos, raw_vn, translate, rotate_deg, scale)

        # Map each used material name to an interned material id
        mesh_mat_ids: dict[str | None, int] = {}
        for _, _, _, mname in raw_faces:
            if mname in skip_mats or mname in mesh_mat_ids:
                continue
            if whole_override is not None:
                mesh_mat_ids[mname] = intern_material(whole_override, None, False)
            elif mname is not None and mname in per_mat_overrides:
                mesh_mat_ids[mname] = intern_material(per_mat_overrides[mname], None, False)
            elif mname is not None and mname in mtl_defs:
                pm = mtl_defs[mname]
                kd_p, d_p = pm["map_kd"], pm["map_d"]
                if kd_p is None and d_p is None:
                    mesh_mat_ids[mname] = intern_material(pm["material"], None, False)
                else:
                    tkey = (kd_p, d_p)
                    if tkey in tex_cache:
                        tid, ha = tex_cache[tkey]
                    else:
                        png_bytes, ha = encode_texture_png(kd_p, d_p, max_tex_dim, nearest_tex)
                        tid = len(textures_png)
                        textures_png.append(png_bytes)
                        tex_cache[tkey] = (tid, ha)
                    mesh_mat_ids[mname] = intern_material(pm["material"], tid, ha)
            else:
                mesh_mat_ids[mname] = intern_material(default_mat, None, False)

        # Emit vertices and triangles for this mesh
        for fv0, fv1, fv2, mname in raw_faces:
            if mname in skip_mats:
                continue
            p0 = raw_pos[fv0[0]]
            p1 = raw_pos[fv1[0]]
            p2 = raw_pos[fv2[0]]
            ex, ey, ez = p1[0] - p0[0], p1[1] - p0[1], p1[2] - p0[2]
            fx, fy, fz = p2[0] - p0[0], p2[1] - p0[1], p2[2] - p0[2]
            cx, cy, cz = ey * fz - ez * fy, ez * fx - ex * fz, ex * fy - ey * fx
            if cx * cx + cy * cy + cz * cz <= 1e-30:
                continue

            tri_indices = []
            for vi, ti, ni in (fv0, fv1, fv2):
                px, py, pz = raw_pos[vi]
                nx, ny, nz = raw_vn[ni] if ni is not None else (0.0, 0.0, 0.0)
                u, v = raw_vt[ti] if ti is not None else (0.0, 0.0)
                # Quantize float key at f32 precision so shared vertices merge cleanly
                key = (
                    struct.unpack("<f", struct.pack("<f", px))[0],
                    struct.unpack("<f", struct.pack("<f", py))[0],
                    struct.unpack("<f", struct.pack("<f", pz))[0],
                    struct.unpack("<f", struct.pack("<f", nx))[0],
                    struct.unpack("<f", struct.pack("<f", ny))[0],
                    struct.unpack("<f", struct.pack("<f", nz))[0],
                    struct.unpack("<f", struct.pack("<f", u))[0],
                    struct.unpack("<f", struct.pack("<f", v))[0],
                )
                vid = vert_cache.get(key)
                if vid is None:
                    vid = len(verts)
                    vert_cache[key] = vid
                    verts.append(key)
                tri_indices.append(vid)
            tris.append((tri_indices[0], tri_indices[1], tri_indices[2], mesh_mat_ids[mname]))

    if decimate_grid is not None:
        verts, tris = decimate_vertex_clustering(verts, tris, int(decimate_grid))

    env_rel = sjson.get("env")
    default_env = os.path.basename(env_rel) if env_rel else None

    bundle_json = {
        "sky": bool(sjson.get("sky", True)),
        "env": default_env,
        "env_intensity": float(sjson.get("env_intensity", 1.0)),
        "exposure_ev": float(sjson.get("exposure_ev", 0.0)),
        "camera": sjson["camera"],
        "sun": sjson.get("sun"),
        "spheres": sjson.get("spheres", []),
        "materials": materials_list,
    }
    json_bytes = json.dumps(bundle_json, separators=(",", ":")).encode("utf-8")

    # Pack SoA payload
    buf = bytearray()
    buf.extend(struct.pack("<I", len(json_bytes)))
    buf.extend(json_bytes)
    buf.extend(struct.pack("<I", len(textures_png)))
    for png in textures_png:
        buf.extend(struct.pack("<I", len(png)))
        buf.extend(png)

    nv = len(verts)
    nt = len(tris)
    buf.extend(struct.pack("<II", nv, nt))
    for col in range(8):
        buf.extend(struct.pack(f"<{nv}f", *(v[col] for v in verts)))
    for col in range(3):
        buf.extend(struct.pack(f"<{nt}I", *(t[col] for t in tris)))
    buf.extend(struct.pack(f"<{nt}H", *(t[3] for t in tris)))

    os.makedirs(out_dir, exist_ok=True)
    out_path = os.path.join(out_dir, f"{spec['id']}.rtscene")
    with open(out_path, "wb") as f:
        f.write(b"RTS1" + struct.pack("<III", 1, len(buf), 0) + buf)
    # Build the BVH here instead of in every visitor's browser, then compress.
    subprocess.run([*BAKE, out_path], check=True, cwd=ROOT_DIR)
    with open(out_path, "rb") as f:
        buf = f.read()[16:]
    with open(out_path, "wb") as f:
        f.write(b"RTS1" + struct.pack("<III", 0, len(buf), 0) + zlib.compress(buf, level=9))

    bundle_size = os.path.getsize(out_path)
    return {
        "id": spec["id"],
        "title": spec["title"],
        "subtitle": spec["subtitle"],
        "tris": nt,
        "verts": nv,
        "materials": len(materials_list),
        "textures": len(textures_png),
        "raw_mb": round(len(buf) / (1024 * 1024), 2),
        "bundle_bytes": bundle_size,
        "bundle_mb": round(bundle_size / (1024 * 1024), 2),
        "default_env": default_env,
        "author": spec["author"],
        "license": spec["license"],
        "source": spec["source"],
    }


def main() -> int:
    parser = argparse.ArgumentParser(description="Build .rtscene web bundles")
    parser.add_argument("--out-dir", default=DEFAULT_OUT_DIR, help="Output directory for *.rtscene")
    parser.add_argument("--assets-out", default=DEFAULT_ASSETS_OUT, help="Output directory for web HDRIs")
    parser.add_argument("--skip-fetch", action="store_true", help="Do not download missing assets")
    args = parser.parse_args()

    if not args.skip_fetch:
        ensure_assets()

    # Copy all HDRIs to web/dist/assets/
    os.makedirs(args.assets_out, exist_ok=True)
    for hdr_name in ["venice_sunset_1k.hdr", *POLYHAVEN_HDRIS.keys()]:
        src = os.path.join(ASSETS_DIR, hdr_name)
        dst = os.path.join(args.assets_out, hdr_name)
        if os.path.isfile(src):
            with open(src, "rb") as fs, open(dst, "wb") as fd:
                fd.write(fs.read())

    manifest = []
    for spec in WEB_SCENES:
        t0 = time.time()
        info = build_rtscene(spec, args.out_dir)
        dt = time.time() - t0
        manifest.append(info)
        print(
            f"[rtscene] {info['id']:16s} {info['tris']:7d} tris, "
            f"{info['textures']:2d} tex, {info['bundle_mb']:5.2f} MiB "
            f"(raw {info['raw_mb']:5.2f} MiB) in {dt:.2f}s"
        )

    manifest_path = os.path.join(args.out_dir, "manifest.json")
    with open(manifest_path, "w", encoding="utf-8") as f:
        json.dump(manifest, f, indent=2)
    print(f"Wrote {manifest_path}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
