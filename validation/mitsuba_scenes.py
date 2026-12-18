#!/usr/bin/env python3
"""Build and render a Mitsuba 3 (scalar_rgb) scene from an exported raytracer-rs JSON."""

import argparse
import json
import os
import tempfile
import time

import numpy as np
import mitsuba as mi

mi.set_variant("scalar_rgb")


def make_sky_exr(path: str, width: int = 128, height: int = 64) -> None:
    """Synthesize an equirectangular EXR matching raytracer-rs's analytic sky gradient."""
    v = (np.arange(height, dtype=np.float32) + 0.5) / height
    theta = v * np.pi
    y = np.cos(theta)
    t = 0.5 * (y + 1.0)
    row_rgb = (1.0 - t)[:, None] * np.array([1.0, 1.0, 1.0], dtype=np.float32) + t[:, None] * np.array(
        [0.5, 0.7, 1.0], dtype=np.float32
    )
    img = np.broadcast_to(row_rgb[:, None, :], (height, width, 3)).copy()
    mi.Bitmap(img).write(path)


def material_to_mitsuba(mat: dict, repo_root: str | None = None) -> tuple[dict | None, dict | None]:
    """Convert a JSON material dict into Mitsuba (bsdf_dict, emitter_dict)."""
    mtype = mat["type"]
    tex_path = mat.get("texture")
    if tex_path and repo_root and not os.path.isabs(tex_path) and not os.path.exists(tex_path):
        tex_path = os.path.join(repo_root, tex_path)
    if mtype == "lambertian":
        refl = (
            {"type": "bitmap", "filename": tex_path}
            if tex_path
            else {"type": "rgb", "value": mat["albedo"]}
        )
        return (
            {
                "type": "diffuse",
                "reflectance": refl,
            },
            None,
        )
    if mtype == "metal":
        r = float(mat["roughness"])
        base = (
            {"type": "bitmap", "filename": tex_path}
            if tex_path
            else {"type": "rgb", "value": mat["albedo"]}
        )
        # Use Mitsuba's principled BSDF (metallic=1.0) so alpha = roughness^2 and
        # Schlick Fresnel F0 = albedo match our Metal BSDF. Note that Mitsuba uses
        # separable Smith G1*G1 whereas our renderer uses height-correlated G2.
        # At roughness < 1e-3, our renderer is an exact Dirac delta mirror with
        # Schlick Fresnel; principled clamps roughness to a small finite floor.
        return (
            {
                "type": "principled",
                "base_color": base,
                "metallic": 1.0,
                "roughness": r,
                "specular": 0.5,
            },
            None,
        )
    if mtype == "dielectric":
        ior = float(mat["ior"])
        r = float(mat["roughness"])
        if r < 1e-3:
            return (
                {
                    "type": "dielectric",
                    "int_ior": ior,
                    "ext_ior": 1.0,
                },
                None,
            )
        return (
            {
                "type": "roughdielectric",
                "distribution": "ggx",
                "alpha": r * r,
                "int_ior": ior,
                "ext_ior": 1.0,
            },
            None,
        )
    if mtype == "emissive":
        # Black diffuse BSDF so the emitter sphere does not reflect incoming light,
        # matching Material::Emissive which terminates paths on hit.
        return (
            {
                "type": "diffuse",
                "reflectance": {"type": "rgb", "value": [0.0, 0.0, 0.0]},
            },
            {
                "type": "area",
                "radiance": {"type": "rgb", "value": mat["color"]},
            },
        )
    raise ValueError(f"Unsupported material type: {mtype}")


def build_mitsuba_scene_dict(
    data: dict,
    samples_override: int | None = None,
    rr_depth: int = 1000,
    sky_exr_path: str | None = None,
    repo_root: str | None = None,
) -> dict:
    cam = data["camera"]
    if cam.get("aperture", 0.0) > 0.0:
        print(
            f"[warn] camera aperture={cam['aperture']} ignored; using pinhole camera for validation"
        )

    samples = samples_override if samples_override is not None else int(data["samples"])
    # Mitsuba path max_depth=1 returns only direct emission on primary hits, and
    # max_depth=2 includes 1 bounce / NEE from primary hit. Our renderer's `depth`
    # runs `bounce in 0..depth` and performs NEE at `bounce == depth - 1`, so
    # Mitsuba max_depth = our_depth + 1 matches segment count.
    max_depth = int(data["depth"]) + 1

    scene_dict: dict = {
        "type": "scene",
        "integrator": {
            "type": "path",
            "max_depth": max_depth,
            "rr_depth": rr_depth,
        },
        "sensor": {
            "type": "perspective",
            "fov": float(cam["vfov_deg"]),
            "fov_axis": "y",
            "near_clip": 1e-4,
            "far_clip": 1e6,
            "to_world": mi.ScalarTransform4f().look_at(
                origin=cam["from"],
                target=cam["at"],
                up=cam.get("up", [0.0, 1.0, 0.0]),
            ),
            "film": {
                "type": "hdrfilm",
                "width": int(data["width"]),
                "height": int(data["height"]),
                "rfilter": {"type": "box"},
                "pixel_format": "rgb",
                "component_format": "float32",
            },
            "sampler": {
                "type": "independent",
                "sample_count": samples,
            },
        },
    }

    for idx, sp in enumerate(data["spheres"]):
        bsdf, emitter = material_to_mitsuba(sp["material"], repo_root)
        obj: dict = {
            "type": "sphere",
            "center": sp["center"],
            "radius": float(sp["radius"]),
            "bsdf": bsdf,
        }
        if emitter is not None:
            obj["emitter"] = emitter
        scene_dict[f"sphere_{idx}"] = obj

    for idx, mesh in enumerate(data.get("meshes", [])):
        bsdf, emitter = material_to_mitsuba(mesh["material"], repo_root)
        obj_path = mesh["obj"]
        if repo_root and not os.path.isabs(obj_path) and not os.path.exists(obj_path):
            obj_path = os.path.join(repo_root, obj_path)
        m_obj: dict = {
            "type": "obj",
            "filename": obj_path,
            "face_normals": bool(mesh.get("face_normals", False)),
            "bsdf": bsdf,
        }
        if emitter is not None:
            m_obj["emitter"] = emitter
        scene_dict[f"mesh_{idx}"] = m_obj

    env_path = data.get("env")
    if env_path:
        if repo_root and not os.path.isabs(env_path):
            env_path = os.path.join(repo_root, env_path)
        # Our EnvMap uses u=0 at +X, u=0.25 at +Z; Mitsuba envmap uses u=0 at -Z,
        # u=0.25 at +X. Rotating local->world by -90 deg around +Y aligns them.
        scene_dict["env"] = {
            "type": "envmap",
            "filename": env_path,
            "scale": float(data.get("env_intensity", 1.0)),
            "to_world": mi.ScalarTransform4f().rotate([0.0, 1.0, 0.0], -90.0),
        }
    elif data.get("sky") and sky_exr_path is not None:
        make_sky_exr(sky_exr_path)
        scene_dict["env"] = {
            "type": "envmap",
            "filename": sky_exr_path,
            "to_world": mi.ScalarTransform4f().rotate([0.0, 1.0, 0.0], -90.0),
        }

    return scene_dict


def render_from_json(
    json_path: str,
    out_path: str,
    samples: int | None = None,
    rr_depth: int = 1000,
    seed: int = 0,
    repo_root: str | None = None,
) -> tuple[np.ndarray, float]:
    with open(json_path, "r") as f:
        data = json.load(f)

    with tempfile.TemporaryDirectory() as tmpdir:
        sky_exr = os.path.join(tmpdir, "sky.exr")
        scene_dict = build_mitsuba_scene_dict(
            data,
            samples_override=samples,
            rr_depth=rr_depth,
            sky_exr_path=sky_exr,
            repo_root=repo_root,
        )
        scene = mi.load_dict(scene_dict)
        t0 = time.perf_counter()
        tensor = mi.render(scene, seed=seed)
        elapsed = time.perf_counter() - t0
        img = np.array(tensor, dtype=np.float32)

    os.makedirs(os.path.dirname(os.path.abspath(out_path)), exist_ok=True)
    mi.Bitmap(img).write(out_path)
    return img, elapsed


def main() -> None:
    parser = argparse.ArgumentParser(description="Render exported raytracer-rs scene with Mitsuba 3")
    parser.add_argument("--scene-json", required=True, help="Path to JSON exported by --export-scene")
    parser.add_argument("--out", required=True, help="Output linear HDR file (.pfm or .exr)")
    parser.add_argument("--samples", type=int, default=None, help="Override spp from JSON")
    parser.add_argument("--rr-depth", type=int, default=1000, help="Russian roulette start depth (default 1000 = off)")
    parser.add_argument("--seed", type=int, default=0, help="Mitsuba sampler seed")
    args = parser.parse_args()

    repo_root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    img, elapsed = render_from_json(
        args.scene_json,
        args.out,
        samples=args.samples,
        rr_depth=args.rr_depth,
        seed=args.seed,
        repo_root=repo_root,
    )
    spp = args.samples if args.samples is not None else "JSON"
    print(
        f"Mitsuba rendered {args.scene_json} ({img.shape[1]}x{img.shape[0]} @ {spp} spp) "
        f"in {elapsed:.2f}s -> {args.out}"
    )


if __name__ == "__main__":
    main()
