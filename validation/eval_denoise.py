#!/usr/bin/env python3
"""Evaluate À-trous denoising across cornell, materials (HDRI), and demo:
- 1, 4, 16, 64 spp noisy vs denoised against a 16,384-spp GPU reference (linear RMSE, relMSE, SSIM)
- Equal-quality speedup (exact noisy spp needed to match 4-spp denoised relMSE)
- Separate CPU (32 threads) and GPU denoiser timings at 1280x720
- Before/after showcase grids + zoomed artifact crops in docs/
"""

import argparse
import os
import re
import subprocess
import sys

import numpy as np
from PIL import Image, ImageDraw, ImageFont

from compare import compute_metrics, load_pfm

RENDER_RE = re.compile(r"rendered \d+x\d+ @ \d+ spp .*? in ([0-9.]+)(ms|µs|us|s)\b")
DENOISE_RE = re.compile(r"denoised .*? in ([0-9.]+)(ms|µs|us|s)\b")


def _parse_time_ms(pattern: re.Pattern, stderr: str) -> float:
    m = pattern.search(stderr)
    if not m:
        raise RuntimeError(f"Could not parse timing from:\n{stderr}")
    val = float(m.group(1))
    unit = m.group(2)
    if unit == "s":
        return val * 1e3
    if unit == "ms":
        return val
    return val * 1e-3


def run_render(
    binary: str,
    scene: str,
    width: int,
    spp: int,
    backend: str,
    denoise: str,
    out_pfm: str,
    env: str | None = None,
) -> tuple[float, float | None]:
    cmd = [
        binary,
        "--scene",
        scene,
        "--width",
        str(width),
        "--samples",
        str(spp),
        "--backend",
        backend,
        "--denoise",
        denoise,
        "--out",
        out_pfm,
    ]
    if env is not None:
        cmd.extend(["--env", env])
    proc = subprocess.run(cmd, capture_output=True, text=True, check=True)
    render_ms = _parse_time_ms(RENDER_RE, proc.stderr)
    denoise_ms = _parse_time_ms(DENOISE_RE, proc.stderr) if denoise != "none" else None
    return render_ms, denoise_ms


def find_equal_quality_spp(
    binary: str,
    scene: str,
    width: int,
    target_rel_mse: float,
    ref: np.ndarray,
    tmp_dir: str,
    env: str | None = None,
) -> tuple[int, float]:
    """Find the minimum noisy spp whose linear relMSE <= target_rel_mse via exponential + binary search."""
    lo = 4
    hi = 8
    cache: dict[int, float] = {}

    def measure(spp: int) -> float:
        if spp in cache:
            return cache[spp]
        path = os.path.join(tmp_dir, f"_eq_{scene}_{spp}.pfm")
        run_render(binary, scene, width, spp, "gpu", "none", path, env=env)
        m = compute_metrics(load_pfm(path), ref)
        cache[spp] = m["rel_mse"]
        return m["rel_mse"]

    while hi <= 8192:
        val = measure(hi)
        if val <= target_rel_mse:
            break
        lo = hi
        hi *= 2

    if hi > 8192 and measure(8192) > target_rel_mse:
        return 8192, cache[8192]

    while lo + 1 < hi:
        mid = (lo + hi) // 2
        if measure(mid) <= target_rel_mse:
            hi = mid
        else:
            lo = mid

    return hi, cache[hi]


def to_u8_gamma2(img: np.ndarray) -> np.ndarray:
    return (np.sqrt(np.clip(img, 0.0, 1.0)) * 255.0 + 0.5).clip(0, 255).astype(np.uint8)


def save_showcase_grid(
    out_jpg: str,
    scenes_data: list[dict],
) -> None:
    """Build a multi-row grid: [Noisy 4 spp | Denoised 4 spp | 16k Reference | Zoomed Crop (Noisy / Denoised / Ref)]."""
    row_imgs = []
    for item in scenes_data:
        noisy = to_u8_gamma2(item["noisy_4"])
        den = to_u8_gamma2(item["den_4"])
        ref = to_u8_gamma2(item["ref"])
        h, w, _ = noisy.shape

        sub_w = w // 3
        rem_w = w - 2 * sub_w
        # Preserve 1:1 aspect ratio with ~2x zoom into the region of interest
        cx, cy = item["crop_center"]
        crop_h = h // 2
        crop_w = max(1, int(round(crop_h * (sub_w / h))))
        x0 = max(0, min(w - crop_w, cx - crop_w // 2))
        y0 = max(0, min(h - crop_h, cy - crop_h // 2))

        c_n = np.array(Image.fromarray(noisy[y0 : y0 + crop_h, x0 : x0 + crop_w]).resize((sub_w, h), Image.Resampling.NEAREST))
        c_d = np.array(Image.fromarray(den[y0 : y0 + crop_h, x0 : x0 + crop_w]).resize((sub_w, h), Image.Resampling.NEAREST))
        c_r = np.array(Image.fromarray(ref[y0 : y0 + crop_h, x0 : x0 + crop_w]).resize((rem_w, h), Image.Resampling.NEAREST))
        crop_panel = np.concatenate([c_n, c_d, c_r], axis=1)

        crop_panel[:, sub_w - 1 : sub_w + 1] = 230
        crop_panel[:, 2 * sub_w - 1 : 2 * sub_w + 1] = 230

        row = np.concatenate([noisy, den, ref, crop_panel], axis=1)
        row_imgs.append(row)

    full = np.concatenate(row_imgs, axis=0)
    pil = Image.fromarray(full)
    target_w = 1920
    target_h = int(round(full.shape[0] * (target_w / full.shape[1])))
    pil = pil.resize((target_w, target_h), Image.Resampling.LANCZOS)

    header_h = 36
    canvas = Image.new("RGB", (target_w, target_h + header_h), (24, 24, 28))
    canvas.paste(pil, (0, header_h))
    draw = ImageDraw.Draw(canvas)
    try:
        font = ImageFont.load_default(size=18)
    except TypeError:
        font = ImageFont.load_default()
    col_w = target_w // 4
    headers = [
        "Noisy (4 spp)",
        "A-trous Denoised (4 spp)",
        "Reference (16,384 spp)",
        "2x Crop (Noisy | Denoised | Ref)",
    ]
    for idx, text in enumerate(headers):
        draw.text((idx * col_w + 12, 8), text, fill=(235, 235, 240), font=font)

    os.makedirs(os.path.dirname(os.path.abspath(out_jpg)), exist_ok=True)
    canvas.save(out_jpg, quality=88)
    print(f"Saved showcase grid -> {out_jpg} ({os.path.getsize(out_jpg) / 1024:.1f} KB)")


def main() -> None:
    parser = argparse.ArgumentParser(description="Evaluate denoising quality & performance")
    parser.add_argument("--binary", default="./target/release/raytracer-rs")
    parser.add_argument("--width", type=int, default=640)
    parser.add_argument("--ref-spp", type=int, default=16384)
    parser.add_argument("--out-dir", default="validation/out/denoise")
    parser.add_argument("--grid-out", default="docs/denoise_comparison.jpg")
    args = parser.parse_args()

    os.makedirs(args.out_dir, exist_ok=True)
    scenes = [
        ("cornell", None, (345, 265)),   # zoom on rough metal + glass + floor caustic
        ("materials", "assets/venice_sunset_1k.hdr", (245, 210)),  # zoom on rough metals + rough glass
        ("demo", None, (335, 210)),      # zoom on mirror + glass + small spheres
    ]
    spps = [1, 4, 16, 64]

    # 1. Measure denoiser runtime at 1280x720 (CPU 32 threads vs GPU), warmup + 3 runs
    print("\n=== Denoiser Runtime at 1280x720 (4 spp render, denoiser time only) ===")
    print(f"{'Scene':<12} {'CPU (32t) ms':>14} {'GPU ms':>10} {'Speedup':>10}")
    print("-" * 50)
    for scene, env, _ in scenes:
        cpu_times = []
        gpu_times = []
        for run_idx in range(3):
            _, c_ms = run_render(
                args.binary, scene, 1280, 4, "cpu", "atrous",
                os.path.join(args.out_dir, f"_bench_cpu_{scene}.pfm"), env=env
            )
            _, g_ms = run_render(
                args.binary, scene, 1280, 4, "gpu", "atrous",
                os.path.join(args.out_dir, f"_bench_gpu_{scene}.pfm"), env=env
            )
            cpu_times.append(c_ms)
            gpu_times.append(g_ms)
        c_med = float(np.median(cpu_times))
        g_med = float(np.median(gpu_times))
        print(f"{scene:<12} {c_med:>14.2f} {g_med:>10.2f} {c_med / g_med:>9.1f}x")

    # 2. Quality evaluation vs 16k spp GPU reference + equal-quality speedup
    grid_rows = []
    for scene, env, crop_center in scenes:
        ref_path = os.path.join(args.out_dir, f"{scene}_ref_{args.ref_spp}.pfm")
        if not os.path.exists(ref_path):
            print(f"\nRendering {scene} {args.ref_spp}-spp GPU reference ({args.width}w)...")
            t_ref, _ = run_render(args.binary, scene, args.width, args.ref_spp, "gpu", "none", ref_path, env=env)
            print(f"  rendered reference in {t_ref / 1000.0:.2f}s")
        ref = load_pfm(ref_path)

        print(f"\n=== Scene: {scene} ({args.width}x{args.width * 9 // 16}, ref={args.ref_spp} spp GPU) ===")
        print(
            f"{'SPP':>4} | {'Noisy RMSE':>10} {'Noisy relMSE':>12} {'Noisy SSIM':>10} | "
            f"{'Den RMSE':>10} {'Den relMSE':>12} {'Den SSIM':>10} | {'relMSE Ratio':>12}"
        )
        print("-" * 98)

        noisy_4 = None
        den_4 = None
        den_4_rel_mse = None

        for spp in spps:
            n_path = os.path.join(args.out_dir, f"{scene}_noisy_{spp}.pfm")
            d_path = os.path.join(args.out_dir, f"{scene}_den_{spp}.pfm")
            run_render(args.binary, scene, args.width, spp, "gpu", "none", n_path, env=env)
            run_render(args.binary, scene, args.width, spp, "gpu", "atrous", d_path, env=env)
            img_n = load_pfm(n_path)
            img_d = load_pfm(d_path)
            mn = compute_metrics(img_n, ref)
            md = compute_metrics(img_d, ref)
            ratio = mn["rel_mse"] / max(md["rel_mse"], 1e-12)
            print(
                f"{spp:>4} | {mn['rmse']:>10.5f} {mn['rel_mse']:>12.5f} {mn['ssim']:>10.5f} | "
                f"{md['rmse']:>10.5f} {md['rel_mse']:>12.5f} {md['ssim']:>10.5f} | {ratio:>11.2f}x"
            )
            if spp == 4:
                noisy_4 = img_n
                den_4 = img_d
                den_4_rel_mse = md["rel_mse"]

        eq_spp, eq_rel_mse = find_equal_quality_spp(
            args.binary, scene, args.width, den_4_rel_mse, ref, args.out_dir, env=env
        )
        print(
            f"Equal-quality speedup (matching 4-spp denoised relMSE={den_4_rel_mse:.5f}): "
            f"noisy needs {eq_spp} spp (relMSE={eq_rel_mse:.5f}) => {eq_spp / 4.0:.1f}x fewer samples"
        )
        grid_rows.append({
            "scene": scene,
            "noisy_4": noisy_4,
            "den_4": den_4,
            "ref": ref,
            "crop_center": crop_center,
        })

    save_showcase_grid(args.grid_out, grid_rows)


if __name__ == "__main__":
    main()
