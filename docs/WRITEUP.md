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

Result: **3.25 Grays/s** on the demo scene at 1080p, **20× the 32-thread CPU**.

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
| demo (spheres, 1080p) | 3186 | 4175 |
| Stanford Bunny | 552 | 1285 |
| Stanford Dragon (871k tris) | 721 | 1478 |
| Crytek Sponza | 379 | 1128 |

Building the acceleration structure is also 15–60× faster than the CPU BVH build. WebGPU has no
ray tracing API yet, so the browser keeps the software traversal.

## 9. Things measured carefully, because they were wrong at first

- **Throughput readouts.** The on-screen Mrays/s was once 8× too high: ray counts are read back
  asynchronously, and the code divided several frames of rays by one frame's time. Fixed, and a
  browser test now compares the display with an independent "rays ÷ wall time" measurement.
- **Focus distance.** Click-to-focus first used the distance along the ray; a thin lens focuses
  on a plane, so off-centre clicks focused slightly behind the object.
- **glTF emission.** Models like DamagedHelmet set an emissive colour of 1.0 that is masked by a
  texture. Treating it as an untextured light turned the whole helmet into a white lamp.

## 10. What I would do next

See the project plan: ReSTIR for many-light scenes, participating media, spectral rendering, and
normal maps are the current batch.
