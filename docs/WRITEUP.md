# Building a validated, real-time path tracer in Rust: CPU, GPU, hardware RT and the browser

*raytracer-rs* started as a weekend-style ray tracer: spheres, three materials and a
multithreaded CPU loop. This write-up covers how it grew into a physically based path tracer
that is **checked against Mitsuba 3**, renders **billions of rays per second** on a GPU, uses
**hardware ray tracing** natively, and runs **interactively in a web browser**. It also covers
the stranger problems on the way, including a GPU hang that only happened in one browser on one
operating system.

Live demo: <https://aryasheth100.github.io/raytracer-rs/> · Code: <https://github.com/AryaSheth100/raytracer-rs>

All numbers below were measured on one machine: AMD Ryzen 9 5900XT (16 cores / 32 threads) and
an AMD Radeon RX 9070 XT, Linux, Vulkan (RADV), unless stated otherwise.

---

## 1. Making the CPU fast: SAH BVH → SIMD BVH4

Path tracing is mostly "which triangle or sphere does this ray hit first?". The core uses a
**bounding volume hierarchy** built with the **surface area heuristic** (binned SAH) and has
no dependencies. The binary BVH is then collapsed into a **4-wide BVH** whose child boxes sit in
structure-of-arrays form, so one SSE instruction sequence tests a ray against four boxes at once.

- BVH vs brute force: **178×** faster on a 10,002-sphere scene.
- BVH4 vs BVH2: **1.4–1.7×** faster.
- 1 → 32 threads: **23×** (rows claimed from an atomic counter for dynamic load balancing).

A useful early check: after the BVH4 change the output was **bit-identical** to the original
renderer. A faster image is easy to get; an identical one shows nothing was broken.

## 2. The GPU backend: same renderer, WGSL compute shaders

The GPU path (`wgpu`, behind an optional cargo feature so the default build stays dependency-free)
runs the same algorithms in a WGSL compute shader: flattened BVH, per-pixel PCG random numbers,
progressive accumulation. The hard part was **f32**: the CPU uses f64, and with 10,000 small
spheres the GPU traced 3.5% more rays and the image came out 0.15% darker. The cause was
self-intersections caused by losing precision in the classic sphere test. Switching to the
*Ray Tracing Gems* (ch. 7) formulation and skipping the primitive a ray just left brought the
GPU within **0.03%** of the CPU's ray count.

Result: **3.6 Grays/s** on the demo scene at 1080p, **about 23× the 32-thread CPU**.

## 3. Physically based light transport, and proving it

Uniform hemisphere sampling is unbiased but very noisy. The renderer has a proper BSDF
interface, **next-event estimation** (sampling the lights directly), **multiple importance
sampling** with the power heuristic, **GGX microfacets with visible-normal sampling** (Heitz
2018) for rough metal and glass, and **importance-sampled HDR environment maps**. On a Cornell
box, MIS has **6× lower error** than naive sampling at equal sample count.

"Looks right" is not evidence, so the project checks itself against an independent renderer:
scenes are exported to JSON, rebuilt in **Mitsuba 3**, and compared in linear HDR. This found a
real bug that had been there from the first commit: sub-pixel sample positions were divided by
`width − 1` instead of `width`, stretching the image by up to a pixel. Fixing it cut the error
against Mitsuba by **15×**. After the fix the mean difference from Mitsuba is ≤ 4·10⁻⁴ on every
validation scene, and error falls with the expected slope of −0.5 (Monte Carlo's 1/√N) on a
log-log plot.

## 4. Real scenes: watertight triangles, textures, area lights

Triangles use the **watertight** ray/triangle test of Woop, Benthin and Wald (2013), so rays aimed
exactly at shared edges never slip through (there is a test for that). OBJ/MTL and PNG are parsed
by hand-written, dependency-free code (including a zlib inflater), and emissive triangles become
area lights in NEE + MIS. The mesh Cornell box matches Mitsuba to **RMSE 0.006**.

## 5. Noise: spatial and temporal denoising

A low-sample path traced image is noisy, so there is an **À-trous wavelet denoiser** guided by
albedo, normal and depth buffers with SVGF-style variance weighting, running on CPU and GPU
(3.8 ms at 720p on the GPU). At 4 samples per pixel it matches the quality of 235 (Cornell box)
and 357 (materials) noisy samples; on the depth-of-field demo scene the gain is only 3×, because
out-of-focus edges blur the guide buffers.

For the interactive viewer, a **temporal** stage reprojects the previous frames into the
current view (with disocclusion checks on depth, normal and mesh id), so the picture stays clean
while the camera moves: about **2× lower error** in the Breakfast Room during motion. A still
camera stays **bit-identical** to plain unbiased accumulation, which keeps validation honest.

## 6. In the browser: WebGPU + WebAssembly

The same Rust renderer compiles to WebAssembly. With WebGPU it runs the GPU kernels; without it,
it falls back to the CPU path tracer in one Web Worker per core (no SharedArrayBuffer needed, so
it works on GitHub Pages). The page loads real scenes lazily (compressed bundles of 0.2–13 MB),
supports resolutions up to 4K, depth of field with click-to-focus, shareable links, and
**opening your own glTF models** (decoded locally, never uploaded).

### Not crashing people's computers

A path tracer can easily send the GPU more work than an OS allows. Windows resets the driver if
one GPU job runs longer than ~2 s (TDR), and browsers then block WebGPU for the site. The viewer
now (1) issues **one short dispatch per sample** and splits large frames into **bands** of ~1 M
pixels, (2) only increases work per frame based on **real GPU timings** (zeroed browser
timestamps used to make samples look free), (3) keeps at most **two frames in flight**, (4)
detects **device loss**, explains it and recovers into a safe mode, and (5) never retries the
GPU on its own after a reset. That last one matters: a GPU hang freezes the whole browser, which
then restores the tab, which would otherwise hang it again.

## 7. The bug that only happened in Chrome on Windows

A user reported that the demo hung the GPU (`DXGI_ERROR_DEVICE_HUNG`) on an RX 9070 in Chrome on
Windows. The same build worked in Firefox on the same PC and in Chrome on Linux. A GPU that
fast finishes one sample in milliseconds, so this was a real hang, not a slow frame, and it
couldn't be reproduced locally.

The fix was to build a **diagnostics page** that runs each GPU stage in isolation, saves progress
before every step (so after a crash and browser restart it knows which step hung), and never
runs anything without a click. Over three rounds of remote testing:

| Step | Result |
|---|---|
| Display pass, denoiser, the whole kernel with tracing compiled out | OK |
| Full multi-bounce lighting with **brute-force** intersection (no BVH) | OK |
| Primary rays only, with the **stack-based BVH traversal** | **hang** |
| Same, with a loop watchdog that makes termination provable | **hang** |
| Same, with all workgroup barriers removed | **hang** |
| **Stackless** traversal (no arrays) or a **flat single-loop** traversal | OK |

So the trigger was Chrome's D3D12 shader compilation of one pattern: function-scope arrays used
as a stack, plus a loop nested inside the traversal loop. Firefox compiles the same WGSL with a
different compiler and is fine. Two new traversals fixed it:

- **flat**: same visiting order, one stack array, one loop;
- **threaded**: a stackless skip-pointer BVH where each node stores where to go on a miss; one
  loop over a strictly increasing index, so it terminates by construction.

Both render pixel-identical images to the original, and both are **faster**: 5–20% (flat) and up
to 26% (threaded) on the RX 9070 XT. The web build uses the threaded one. A minimal standalone
repro and a ready-to-file report for the Chromium team are in
[`chromium-bug-report.md`](chromium-bug-report.md).

## 8. Hardware ray tracing vs the software BVH

Natively, a third traversal uses **hardware ray queries** through wgpu's experimental API:
triangles in a bottom-level acceleration structure, spheres as procedural boxes run through the
existing sphere test, shading code unchanged. On the RX 9070 XT:

| Mrays/s | software (flat) | hardware RT |
|---|---:|---:|
| demo (spheres, 1080p) | 3592 | 4642 |
| Stanford Bunny | 557 | 1283 |
| Stanford Dragon (871k tris) | 734 | 1511 |
| Crytek Sponza | 370 | 1095 |

The native renderer uses the ray tracing cores by default when the GPU has them, and keeps the
software BVH for scenes of up to 32 primitives, where it is faster.

Building the acceleration structure is also 15–60× faster than the CPU BVH build. WebGPU has no
ray tracing API yet, so the browser keeps the software traversal.

## 9. Normal maps without stored tangents

glTF normal maps and Sponza's OBJ height maps now perturb the shading normal on both backends.
Tangents are derived per triangle from position and UV differences, so meshes don't need a
tangent attribute. The subtle part was the texture atlas: it is stored as sRGB, which is correct
for colours but wrong for data. Normal and height maps are converted back to their raw values
*before* bilinear filtering, which is the only order in which the CPU and GPU agree. Statistical
CPU/GPU parity tests cover normal and height maps.

## 10. ReSTIR DI, and when it doesn't pay off

Reservoir resampling (Bitterli et al. 2020) reuses good light samples across pixels and frames.
The implementation draws 32 candidates per pixel, reuses the previous frame's reservoir
(found with the temporal denoiser's reprojection), and merges 4 spatial neighbours, with Talbot
and pairwise MIS keeping it unbiased (unit-tested, and checked against MIS at 4096 spp: mean
difference ≤ 1.5·10⁻⁴). On a hall lit by hundreds of small lights:

| samples per pixel | MIS relMSE | ReSTIR relMSE |
|---:|---:|---:|
| 1 | 7.55 | 4.23 |
| 4 | 1.77 | 1.00 |
| 16 | 0.45 | 0.24 |

ReSTIR **halves the error per sample**, but its extra passes make a frame **about 2× as
expensive** (5.4 vs 2.7 ms), so at equal time it only **breaks even** on this GPU, and in the
offline renderer MIS wins (RMSE 0.105 vs 0.148). It ships switched off, with those numbers in
[the details](DETAILS.md). Shaving the fixed passes (fusing them, reusing visibility) is what would make it
pay off.

## 11. Fog, light shafts and tinted glass

![Sun shafts through fog in Sponza](fog_sponza.jpg)

A homogeneous fog box with free-flight distance sampling, a Henyey–Greenstein phase function,
and next-event estimation from points inside the fog (with shadow-ray transmittance) gives
visible light shafts, e.g. sun beams in Sponza. Checks: a "medium white furnace" (non-absorbing
fog under uniform light must stay exactly at 1) and Beer–Lambert attenuation for absorbing fog.

![Stanford dragon in amber glass](glass_dragon.jpg)

Glass can also hold an absorbing medium. The path remembers which glass interior it is in and
attenuates each segment by e^(−σ·d), so thick parts of a model are more saturated than thin
ones; it reads glTF's `KHR_materials_volume` (checked on Khronos' *DragonAttenuation*).

Two performance lessons came from this:

- A disabled fog branch still cost **4–9%** of throughput through register pressure, so fog,
  glass media and spectral rendering are **compile-time specialisations**: a scene without them
  runs a shader that doesn't contain them, and the variant with fog is compiled on first use.
- That wasn't enough for hardware ray tracing: the fog's light-sampling call, never executed
  without fog, still cost the ray-query kernel **16%** on RADV (most likely its two extra
  ray queries are budgeted before the dead code is removed; I measured the effect, not the
  mechanism). Benchmarking every commit since the hardware-RT backend located it; the fog-free
  shader now drops that call from the source text, which removed the 16% loss.

## 12. Spectral rendering: rainbows from glass

![A flint-glass prism and ball splitting white light into spectra](dispersion.jpg)

Glass that bends each wavelength differently (dispersion) can't be rendered in RGB. In spectral
mode each path carries three wavelengths: a **hero** wavelength drawn from a distribution that
follows the eye's sensitivity, and two companions at rotated positions (Wilkie et al. 2014).
They travel in the same three slots RGB uses, so the whole transport code (NEE, MIS, fog) is
shared; only the places where colour enters a path convert RGB to a spectrum (Smits 1999). At a
dispersive surface the companions are dropped and the hero carries the path alone, which keeps
the estimate unbiased. Spectral mode turns on only for scenes with dispersive glass, so all other
scenes keep the RGB shader and lose no speed.

The checks: the analytic CIE colour-matching fit reproduces the standard integrals; a flat
spectrum is exactly RGB white; RGB → spectrum → RGB round-trips within 2% for typical colours
(4% for pure primaries, a known limit of Smits' method); real glass data (Sellmeier coefficients
for N-BK7) gives the right n_d and n_F − n_C; and CPU and GPU agree on a prism scene. One honest
surprise: a spectral render of absorbing glass is *not* supposed to match the RGB render
(averaging e^(−σ(λ)d) over wavelength is not e^(−σ_rgb d)), so its test compares against a
numerically integrated spectral reference instead.

## 13. Things measured carefully, because they were wrong at first

- **Throughput readouts.** The on-screen Mrays/s was once 8× too high: ray counts are read back
  asynchronously, and the code divided several frames of rays by one frame's time. Fixed, and a
  browser test now compares the display with an independent "rays ÷ wall time" measurement.
- **Focus distance.** Click-to-focus first used the distance along the ray; a thin lens focuses
  on a plane, so off-centre clicks focused slightly behind the object.
- **glTF emission.** Models like DamagedHelmet set an emissive colour of 1.0 that is masked by a
  texture. Treating it as an untextured light turned the whole helmet into a white lamp.
- **A 220× speed-up that wasn't.** Measured by relative MSE, hardware RT + denoising + Sobol
  sampling reached equal quality 220× sooner on the dragon. A handful of firefly pixels
  dominated that metric; on the displayed image the gain is 13× at best, and at high quality
  the denoiser loses. [The details](DETAILS.md) report the stricter numbers (13–61× at best per scene).
- **Benchmarks across sessions.** The same commit measured 3–5% apart on different days, so
  every comparison table is re-measured in one session at one commit.

## 14. What I would do next

- **Caustics from small lights.** A unidirectional path tracer finds a tiny light through glass
  almost never; bidirectional path tracing or path guiding would fix the prism's floor caustics.
- **Make ReSTIR win at equal time**, then extend it to indirect light (ReSTIR GI).
- **Scattering inside objects** (subsurface) and heterogeneous volumes.
- **Instancing** with a two-level BVH, which hardware ray tracing already uses internally.
