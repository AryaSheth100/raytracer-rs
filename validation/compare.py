#!/usr/bin/env python3
"""Compare linear HDR (.pfm) renders against a Mitsuba reference and generate error heatmaps."""

import argparse
import os
import struct

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np


def load_pfm(path: str) -> np.ndarray:
    """Load a binary color PFM into a top-to-bottom float32 array of shape (H, W, 3)."""
    with open(path, "rb") as f:
        magic = f.readline().decode("ascii").strip()
        if magic != "PF":
            raise ValueError(f"{path}: expected PF header, got {magic!r}")
        dims = f.readline().decode("ascii").strip().split()
        w, h = int(dims[0]), int(dims[1])
        scale = float(f.readline().decode("ascii").strip())
        if scale == 0.0:
            raise ValueError(f"{path}: invalid PFM scale {scale}")
        endian = "<" if scale < 0 else ">"
        data = f.read(w * h * 3 * 4)
        if len(data) != w * h * 3 * 4:
            raise ValueError(f"{path}: expected {w*h*12} bytes, got {len(data)}")
    arr = np.frombuffer(data, dtype=np.dtype(endian + "f4")).reshape((h, w, 3))
    # PFM stores rows bottom-to-top; flip vertically to top-to-bottom.
    arr = np.flipud(arr).astype(np.float64) * abs(scale)
    return arr


def compute_metrics(test: np.ndarray, ref: np.ndarray, eps: float = 1e-3) -> dict:
    """Compute linear-space error metrics between `test` and `ref` (H, W, 3)."""
    if test.shape != ref.shape:
        raise ValueError(f"Shape mismatch: {test.shape} vs {ref.shape}")
    diff = test - ref
    mse = float(np.mean(diff ** 2))
    rmse = float(np.sqrt(mse))

    # Relative MSE / RMSE (Rousselle et al. convention with small epsilon floor).
    rel_sq = (diff ** 2) / (ref ** 2 + eps)
    rel_mse = float(np.mean(rel_sq))
    rel_rmse = float(np.sqrt(rel_mse))

    ref_mean = np.mean(ref, axis=(0, 1))
    test_mean = np.mean(test, axis=(0, 1))
    bias_rgb = test_mean - ref_mean
    rel_bias_rgb = bias_rgb / np.maximum(ref_mean, 1e-6)

    # Normalized RMSE relative to mean reference luminance/intensity
    nrmse = rmse / max(float(np.mean(ref)), 1e-6)
    mae = float(np.mean(np.abs(diff)))

    return {
        "mse": mse,
        "rmse": rmse,
        "nrmse": nrmse,
        "rel_mse": rel_mse,
        "rel_rmse": rel_rmse,
        "mae": mae,
        "bias_rgb": bias_rgb,
        "rel_bias_rgb": rel_bias_rgb,
        "ref_mean": ref_mean,
        "test_mean": test_mean,
    }


def to_srgb_preview(img: np.ndarray) -> np.ndarray:
    """Simple Reinhard/clip + gamma-2 preview for visualization."""
    return np.sqrt(np.clip(img, 0.0, 1.0))


def save_heatmap(
    test: np.ndarray,
    ref: np.ndarray,
    out_path: str,
    title: str,
    vmax: float | None = None,
) -> None:
    """Save a 3-panel figure: Ours | Mitsuba Ref | False-color per-pixel RMSE heatmap."""
    per_px_rmse = np.sqrt(np.mean((test - ref) ** 2, axis=2))
    if vmax is None:
        p99 = float(np.percentile(per_px_rmse, 99.0))
        vmax = max(p99, 1e-4)

    fig, axes = plt.subplots(1, 3, figsize=(13.5, 4.0), constrained_layout=True)
    axes[0].imshow(to_srgb_preview(test))
    axes[0].set_title("raytracer-rs")
    axes[0].axis("off")

    axes[1].imshow(to_srgb_preview(ref))
    axes[1].set_title("Mitsuba 3 (scalar_rgb)")
    axes[1].axis("off")

    im = axes[2].imshow(per_px_rmse, cmap="inferno", vmin=0.0, vmax=vmax)
    axes[2].set_title(f"Linear RMSE heatmap (vmax={vmax:.3f})")
    axes[2].axis("off")
    fig.colorbar(im, ax=axes[2], fraction=0.046, pad=0.04)

    fig.suptitle(title, fontsize=11)
    os.makedirs(os.path.dirname(os.path.abspath(out_path)), exist_ok=True)
    fig.savefig(out_path, dpi=150)
    plt.close(fig)


def main() -> None:
    parser = argparse.ArgumentParser(description="Compare linear PFM renders against reference PFM")
    parser.add_argument("--ref", required=True, help="Reference PFM path (Mitsuba)")
    parser.add_argument(
        "--test",
        nargs="+",
        required=True,
        help="One or more label=path.pfm (or path.pfm) arguments to compare against --ref",
    )
    parser.add_argument("--heatmap-dir", default=None, help="Directory to write error heatmaps")
    parser.add_argument("--prefix", default="", help="Optional filename prefix for heatmaps")
    parser.add_argument("--vmax", type=float, default=None, help="Fixed heatmap vmax")
    args = parser.parse_args()

    ref = load_pfm(args.ref)
    print(f"\nReference: {args.ref} ({ref.shape[1]}x{ref.shape[0]}), mean_rgb=({ref.mean(axis=(0,1))[0]:.4f}, {ref.mean(axis=(0,1))[1]:.4f}, {ref.mean(axis=(0,1))[2]:.4f})")
    print(
        f"{'Label':<26} {'RMSE':>9} {'NRMSE':>9} {'relMSE':>10} {'relRMSE':>9} "
        f"{'Bias R':>10} {'Bias G':>10} {'Bias B':>10}"
    )
    print("-" * 102)

    for item in args.test:
        if "=" in item:
            label, path = item.split("=", 1)
        else:
            label, path = os.path.basename(item), item
        img = load_pfm(path)
        m = compute_metrics(img, ref)
        b = m["bias_rgb"]
        print(
            f"{label:<26} {m['rmse']:>9.5f} {m['nrmse']:>9.5f} {m['rel_mse']:>10.5f} {m['rel_rmse']:>9.5f} "
            f"{b[0]:>+10.5f} {b[1]:>+10.5f} {b[2]:>+10.5f}"
        )
        if args.heatmap_dir:
            safe = label.replace(" ", "_").replace("/", "_")
            prefix = f"{args.prefix}_" if args.prefix else ""
            hm_path = os.path.join(args.heatmap_dir, f"heatmap_{prefix}{safe}.png")
            save_heatmap(
                img,
                ref,
                hm_path,
                f"{label} vs Mitsuba (RMSE={m['rmse']:.4f}, relMSE={m['rel_mse']:.4f})",
                vmax=args.vmax,
            )


if __name__ == "__main__":
    main()
