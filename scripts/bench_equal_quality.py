#!/usr/bin/env python3
"""Equal-quality GPU benchmark: how long until a render reaches a given error?

    cargo build --release --features gpu
    python3 scripts/bench_equal_quality.py sponza dragon      # needs numpy

Error is measured against a high-spp reference rendered with a DIFFERENT seed (with the same
seed the baseline's samples would be part of the reference). Every configuration, including the
baseline, is timed after a GPU warm-up. Two metrics:
  display  RMSE of the clamped, gamma-encoded image in 0-255 units (bounded per pixel)
  relMSE   relative MSE in linear light; a few fireflies can dominate it, which flatters
           denoised images, so prefer `display` for claims.
"""
import os, re, subprocess, sys, tempfile
import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
BIN = os.path.join(ROOT, "target/release/raytracer-rs")
SCENES = {
    "cornell-mesh": (["--scene", "cornell-mesh"], 32768),
    "materials": (["--scene", "materials", "--env", "assets/venice_sunset_1k.hdr"], 16384),
    "breakfast": (["--scene-file", "scenes/breakfast_room.json"], 32768),
    "sponza": (["--scene-file", "scenes/sponza.json"], 16384),
    "dragon": (["--scene-file", "scenes/dragon.json"], 16384),
    "many-lights": (["--scene", "many-lights"], 32768),
}
CONFIGS = {
    "baseline": ["--gpu-traversal", "flat"],
    "hwrt+denoise": ["--gpu-traversal", "hwrt", "--denoise", "atrous"],
    "hwrt+denoise+sobol": ["--gpu-traversal", "hwrt", "--denoise", "atrous", "--sampler", "sobol",
                           "--firefly-suppress"],
}
UNIT = {"s": 1.0, "ms": 1e-3, "µs": 1e-6}


def render(args, spp, seed, out):
    r = subprocess.run([BIN, "--backend", "gpu", *args, "--width", "1280", "--height", "720", "--samples",
                        str(spp), "--seed", str(seed), "--warmup", "400", "--out", out],
                       cwd=ROOT, capture_output=True, text=True, check=True)
    times = re.findall(r"^(?:rendered|denoised) .*? in ([0-9.]+)(ms|µs|s)\b", r.stdout + r.stderr, re.M)
    with open(out, "rb") as f:
        f.readline()
        w, h = map(int, f.readline().split())
        dtype = "<f4" if float(f.readline()) < 0 else ">f4"
        img = np.frombuffer(f.read(), dtype=dtype).reshape(h, w, 3).astype(np.float64)
    return sum(float(v) * UNIT[u] for v, u in times), img


def display(ref, img):
    g = lambda x: np.clip(x, 0, 1) ** (1 / 2.2)
    return 255 * float(np.sqrt(((g(img) - g(ref)) ** 2).mean()))


def relmse(ref, img):
    lit = ref @ [0.2126, 0.7152, 0.0722] < 1.5  # exclude visible emitters
    return float(((img[lit] - ref[lit]) ** 2 / (ref[lit] ** 2 + 1e-2)).mean())


def time_to(rows, k, target):
    if rows[0][k] <= target:
        return rows[0][0]
    for a, b in zip(rows, rows[1:]):
        if b[k] <= target < a[k]:
            f = np.log(a[k] / target) / np.log(a[k] / b[k])
            return float(np.exp(np.log(a[0]) * (1 - f) + np.log(b[0]) * f))
    return None


def main():
    with tempfile.TemporaryDirectory() as tmp:
        out = os.path.join(tmp, "x.pfm")
        for name in sys.argv[1:] or SCENES:
            args, ref_spp = SCENES[name]
            _, ref = render([*args, "--gpu-traversal", "hwrt"], ref_spp, 777, out)
            res = {}
            for cfg, extra in CONFIGS.items():
                res[cfg] = []
                for spp in (2 ** k for k in range(13)):
                    runs = [render([*args, *extra], spp, s, out) for s in (1, 2, 3)]
                    res[cfg].append((float(np.median([t for t, _ in runs])),
                                     float(np.mean([display(ref, i) for _, i in runs])),
                                     float(np.mean([relmse(ref, i) for _, i in runs]))))
                    if res[cfg][-1][0] > 10:
                        break
            print(f"== {name}")
            for label, k, targets in (("display", 1, (8, 5, 3)), ("relMSE", 2, (0.02, 0.01, 0.005))):
                for target in targets:
                    base = time_to(res["baseline"], k, target)
                    cells = []
                    for cfg in list(CONFIGS)[1:]:
                        t = time_to(res[cfg], k, target)
                        cells.append(f"{cfg} {base * 1e3:.0f} -> {t * 1e3:.1f} ms ({base / t:.1f}x)"
                                     if base and t else f"{cfg} n/a")
                    print(f"  {label} {target}: " + " | ".join(cells), flush=True)


if __name__ == "__main__":
    main()
