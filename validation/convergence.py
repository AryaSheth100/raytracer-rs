#!/usr/bin/env python3
"""Convergence analysis for naive, nee, and mis integrators on the Cornell box."""

import argparse
import os
import re
import subprocess

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from compare import compute_metrics, load_pfm

TIME_RE = re.compile(r"rendered \d+x\d+ @ \d+ spp .*? in ([0-9.]+)(ms|µs|us|s)\b")


def parse_render_time_s(stderr: str) -> float:
    m = TIME_RE.search(stderr)
    if not m:
        raise RuntimeError(f"Could not parse render time from output:\n{stderr}")
    val = float(m.group(1))
    unit = m.group(2)
    if unit == "s":
        return val
    if unit == "ms":
        return val * 1e-3
    return val * 1e-6


def run_render(
    binary: str,
    scene: str,
    integrator: str,
    width: int,
    spp: int,
    backend: str,
    out_pfm: str,
) -> float:
    cmd = [
        binary,
        "--scene",
        scene,
        "--integrator",
        integrator,
        "--width",
        str(width),
        "--samples",
        str(spp),
        "--backend",
        backend,
        "--out",
        out_pfm,
    ]
    proc = subprocess.run(cmd, capture_output=True, text=True, check=True)
    return parse_render_time_s(proc.stderr)


def fit_log_slope(x: np.ndarray, y: np.ndarray) -> tuple[float, float]:
    lx = np.log10(x)
    ly = np.log10(y)
    slope, intercept = np.polyfit(lx, ly, 1)
    return float(slope), float(intercept)


def main() -> None:
    parser = argparse.ArgumentParser(description="Monte Carlo convergence analysis (naive vs nee vs mis)")
    parser.add_argument("--binary", default="./target/release/raytracer-rs")
    parser.add_argument("--scene", default="cornell")
    parser.add_argument("--width", type=int, default=320)
    parser.add_argument("--backend", default="gpu", choices=["cpu", "gpu"])
    parser.add_argument("--ref-spp", type=int, default=32768, help="High-spp self-reference")
    parser.add_argument("--mitsuba-ref", default="validation/out/cornell_mi.pfm")
    parser.add_argument("--out-dir", default="validation/out/convergence")
    parser.add_argument("--plot", default="docs/convergence.png")
    args = parser.parse_args()

    os.makedirs(args.out_dir, exist_ok=True)
    os.makedirs(os.path.dirname(os.path.abspath(args.plot)), exist_ok=True)

    ref_path = os.path.join(args.out_dir, f"{args.scene}_ref_{args.ref_spp}.pfm")
    if not os.path.exists(ref_path):
        print(f"Rendering {args.ref_spp}-spp {args.backend} reference -> {ref_path} ...")
        ref_t = run_render(args.binary, args.scene, "mis", args.width, args.ref_spp, args.backend, ref_path)
        print(f"  done in {ref_t:.2f}s")
    ref_self = load_pfm(ref_path)

    has_mi = os.path.exists(args.mitsuba_ref)
    ref_mi = load_pfm(args.mitsuba_ref) if has_mi else None
    if has_mi and ref_mi.shape != ref_self.shape:
        print(f"[warn] Mitsuba ref shape {ref_mi.shape} != {ref_self.shape}; skipping Mitsuba comparison")
        has_mi = False

    spps = [2 ** k for k in range(0, 11)]  # 1, 2, 4, ..., 1024
    integrators = ["naive", "nee", "mis"]
    results: dict[str, dict] = {}

    for integ in integrators:
        times = []
        rmses_self = []
        rel_mses_self = []
        rmses_mi = []
        print(f"\n=== Integrator: {integ} ===")
        print(
            f"{'SPP':>6} {'Time(s)':>10} {'RMSE(self)':>12} {'relMSE(self)':>14}"
            + (f" {'RMSE(Mitsuba)':>14}" if has_mi else "")
        )
        for spp in spps:
            pfm_path = os.path.join(args.out_dir, f"{args.scene}_{integ}_{spp}.pfm")
            dt = run_render(args.binary, args.scene, integ, args.width, spp, args.backend, pfm_path)
            img = load_pfm(pfm_path)
            m_self = compute_metrics(img, ref_self)
            times.append(dt)
            rmses_self.append(m_self["rmse"])
            rel_mses_self.append(m_self["rel_mse"])
            if has_mi:
                m_mi = compute_metrics(img, ref_mi)
                rmses_mi.append(m_mi["rmse"])
                print(
                    f"{spp:>6} {dt:>10.4f} {m_self['rmse']:>12.5f} {m_self['rel_mse']:>14.5f} {m_mi['rmse']:>14.5f}"
                )
            else:
                print(f"{spp:>6} {dt:>10.4f} {m_self['rmse']:>12.5f} {m_self['rel_mse']:>14.5f}")

        spp_arr = np.array(spps, dtype=np.float64)
        time_arr = np.array(times, dtype=np.float64)
        rmse_arr = np.array(rmses_self, dtype=np.float64)
        slope_spp, _ = fit_log_slope(spp_arr, rmse_arr)
        slope_time, _ = fit_log_slope(time_arr, rmse_arr)
        # Skip the highest spp if Mitsuba reference noise floor (e.g. 2048 spp) flattens the tail
        slope_mi = None
        if has_mi:
            mi_arr = np.array(rmses_mi, dtype=np.float64)
            slope_mi, _ = fit_log_slope(spp_arr[:8], mi_arr[:8])  # 1..128 spp before ref noise floor
        results[integ] = {
            "spp": spp_arr,
            "time": time_arr,
            "rmse_self": rmse_arr,
            "rel_mse_self": np.array(rel_mses_self, dtype=np.float64),
            "rmse_mi": np.array(rmses_mi, dtype=np.float64) if has_mi else None,
            "slope_spp": slope_spp,
            "slope_time": slope_time,
            "slope_mi": slope_mi,
        }

    print("\n=== Fitted Log-Log Slopes (expected ~ -0.50 for Monte Carlo O(1/sqrt(N))) ===")
    for integ in integrators:
        r = results[integ]
        mi_str = f", slope(vs Mitsuba 1..128 spp) = {r['slope_mi']:+.4f}" if r["slope_mi"] is not None else ""
        print(
            f"  {integ:<6}: slope(RMSE vs spp) = {r['slope_spp']:+.4f}, "
            f"slope(RMSE vs time) = {r['slope_time']:+.4f}{mi_str}"
        )
        if not (-0.60 <= r["slope_spp"] <= -0.40):
            raise AssertionError(f"Unexpected convergence slope for {integ}: {r['slope_spp']:.4f}")

    # Plot RMSE vs SPP and RMSE vs Time on log-log axes
    colors = {"naive": "#d62728", "nee": "#1f77b4", "mis": "#2ca02c"}
    markers = {"naive": "o", "nee": "s", "mis": "^"}
    labels = {"naive": "Naive", "nee": "NEE", "mis": "NEE + MIS"}

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11.5, 4.6), constrained_layout=True)

    for integ in integrators:
        r = results[integ]
        ax1.loglog(
            r["spp"],
            r["rmse_self"],
            marker=markers[integ],
            color=colors[integ],
            linewidth=2.0,
            markersize=5.5,
            label=f"{labels[integ]} (slope {r['slope_spp']:.3f})",
        )
        ax2.loglog(
            r["time"],
            r["rmse_self"],
            marker=markers[integ],
            color=colors[integ],
            linewidth=2.0,
            markersize=5.5,
            label=f"{labels[integ]} (slope {r['slope_time']:.3f})",
        )

    # Reference O(N^-0.5) guide line anchored to MIS at spp=4
    spp_ref = results["mis"]["spp"]
    y0_spp = results["mis"]["rmse_self"][2] * (spp_ref[2] ** 0.5)
    ax1.loglog(
        spp_ref,
        y0_spp * (spp_ref ** -0.5),
        "--",
        color="gray",
        linewidth=1.3,
        label=r"$O(N^{-1/2})$ (slope $-0.500$)",
    )

    t_ref = results["mis"]["time"]
    y0_t = results["mis"]["rmse_self"][4] * (t_ref[4] ** 0.5)
    ax2.loglog(
        t_ref,
        y0_t * (t_ref ** -0.5),
        "--",
        color="gray",
        linewidth=1.3,
        label=r"$O(t^{-1/2})$ (slope $-0.500$)",
    )

    ax1.set_title("RMSE vs. Samples per Pixel (Cornell, 320×180)")
    ax1.set_xlabel("Samples per pixel (spp)")
    ax1.set_ylabel("Linear RMSE (vs. 32,768-spp MIS ref)")
    ax1.grid(True, which="both", linestyle=":", alpha=0.5)
    ax1.legend(framealpha=0.92)

    ax2.set_title("RMSE vs. GPU Render Time (RX 9070 XT)")
    ax2.set_xlabel("Render time (s)")
    ax2.set_ylabel("Linear RMSE (vs. 32,768-spp MIS ref)")
    ax2.grid(True, which="both", linestyle=":", alpha=0.5)
    ax2.legend(framealpha=0.92)

    fig.suptitle("Monte Carlo Path Tracing Convergence: Naive vs. NEE vs. NEE+MIS", fontsize=12)
    fig.savefig(args.plot, dpi=150)
    plt.close(fig)
    print(f"\nSaved convergence plot -> {args.plot}")


if __name__ == "__main__":
    main()
