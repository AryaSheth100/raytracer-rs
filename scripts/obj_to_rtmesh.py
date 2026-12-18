#!/usr/bin/env python3
"""Convert a Wavefront .obj mesh into the compact binary RTM1 format (.rtmesh)."""

import argparse
import os
import struct
import sys


def convert_obj_to_rtmesh(obj_path: str, out_path: str) -> tuple[int, int, int]:
    positions: list[tuple[float, float, float]] = []
    normals: list[tuple[float, float, float]] = []
    face_corners: list[tuple[int, int | None]] = []
    tri_indices: list[tuple[int, int, int]] = []

    def resolve_idx(raw: int, length: int) -> int:
        return raw - 1 if raw > 0 else length + raw

    with open(obj_path, "r", encoding="utf-8", errors="replace") as f:
        for line in f:
            line = line.split("#", 1)[0].strip()
            if not line:
                continue
            parts = line.split()
            cmd = parts[0]
            if cmd == "v":
                positions.append((float(parts[1]), float(parts[2]), float(parts[3])))
            elif cmd == "vn":
                normals.append((float(parts[1]), float(parts[2]), float(parts[3])))
            elif cmd == "f":
                face_verts = []
                for tok in parts[1:]:
                    sub = tok.split("/")
                    vi = resolve_idx(int(sub[0]), len(positions))
                    ni = resolve_idx(int(sub[2]), len(normals)) if len(sub) > 2 and sub[2] else None
                    face_verts.append((vi, ni))
                for k in range(1, len(face_verts) - 1):
                    face_corners.extend((face_verts[0], face_verts[k], face_verts[k + 1]))

    uniq_map: dict[tuple[int, int | None], int] = {}
    uniq_verts: list[tuple[int, int | None]] = []
    flat_indices: list[int] = []

    for pair in face_corners:
        idx = uniq_map.get(pair)
        if idx is None:
            idx = len(uniq_verts)
            uniq_map[pair] = idx
            uniq_verts.append(pair)
        flat_indices.append(idx)

    for k in range(0, len(flat_indices), 3):
        tri_indices.append((flat_indices[k], flat_indices[k + 1], flat_indices[k + 2]))

    os.makedirs(os.path.dirname(os.path.abspath(out_path)), exist_ok=True)
    with open(out_path, "wb") as out:
        out.write(b"RTM1")
        out.write(struct.pack("<II", len(uniq_verts), len(tri_indices)))
        for vi, ni in uniq_verts:
            px, py, pz = positions[vi]
            nx, ny, nz = normals[ni] if ni is not None else (0.0, 0.0, 0.0)
            out.write(struct.pack("<6f", px, py, pz, nx, ny, nz))
        for i0, i1, i2 in tri_indices:
            out.write(struct.pack("<3I", i0, i1, i2))

    return len(uniq_verts), len(tri_indices), os.path.getsize(out_path)


def main() -> int:
    parser = argparse.ArgumentParser(description="Convert OBJ to compact RTM1 binary mesh")
    parser.add_argument("input_obj", help="Path to input .obj file")
    parser.add_argument("output_rtmesh", help="Path to output .rtmesh file")
    args = parser.parse_args()

    n_verts, n_tris, size_bytes = convert_obj_to_rtmesh(args.input_obj, args.output_rtmesh)
    print(
        f"Wrote {args.output_rtmesh}: {n_verts} vertices, {n_tris} triangles, "
        f"{size_bytes / (1024 * 1024):.2f} MiB ({size_bytes} bytes)"
    )
    return 0


if __name__ == "__main__":
    sys.exit(main())
