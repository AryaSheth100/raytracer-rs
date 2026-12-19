# Feature plan

Working plan for the next batch of features. Each item is implemented, verified (Rust tests +
clippy for all feature sets, wasm clippy, headless-Chrome suites, visual checks, benchmarks where
relevant), committed and pushed on its own. This file is deleted when everything is done.

Constraints that apply to every item:
- Default build stays zero-dependency; GPU work stays CPU/GPU-consistent where both exist.
- Web safety machinery stays intact: threaded traversal default on the web, banded short
  dispatches, backpressure, device-loss handling, crash-loop protection, diagnostics page.
- Every rendering feature must work on the web build (WebGPU) unless it is inherently native.

## Phase A: quick wins (Claude)
- [x] A1. **Max Bounces slider** (1–30) next to Rays per Pixel; persisted; reset on change.
- [x] A2. **Shareable links**: scene, environment, camera pose, settings encoded in the URL;
      "Copy Link" button; opening a link restores the view.
- [x] A3. **Render-to-target**: "Stop at N samples" (Off / 64 / 256 / 1024 / 4096); pauses
      tracing when reached and shows a "Done" state; Save PNG remains available.
- [x] A4. **Depth-of-field controls**: aperture slider + focus distance; click-to-focus picks
      the distance under the cursor (GPU depth AOV readback / CPU ray cast).

## Phase B: rendering features (agy agents, verified by Claude)
- [x] B1. **Temporal denoising**: motion vectors from previous camera, reprojection of the
      accumulated history with depth/normal disocclusion tests, temporal variance (SVGF-style),
      feeding the existing À-trous filter; image stays clean while the camera moves. Native +
      web; measured before/after (RMSE vs reference during a scripted camera move).
- [x] B2. **Hardware ray tracing backend (native)**: wgpu `EXPERIMENTAL_RAY_QUERY` with
      BLAS/TLAS on Vulkan; `--gpu-traversal hwrt`; same shading code; image-equivalence test
      vs the software BVH; benchmark table software BVH vs hardware RT on the RX 9070 XT.
- [ ] B3. **glTF 2.0 import + drag-and-drop**: zero-dependency `.glb`/`.gltf` loader (meshes,
      node transforms, PBR metallic-roughness, base colour / metallic-roughness / normal /
      emissive textures, embedded PNG; JPEG decoded via the browser on the web), normal
      mapping in the shader (also used for Sponza `map_bump`), drag a `.glb` onto the web page.
- [x] B4. **ReSTIR DI**: reservoir-based direct lighting (RIS + temporal + spatial reuse) for
      scenes with many emissive triangles; a many-lights showcase scene; equal-time comparison
      vs MIS.
- [ ] B5. **Volumetrics**: homogeneous participating medium (global fog + per-object medium),
      free-flight distance sampling, NEE through media (light shafts); fog density UI.
- [ ] B6. **Spectral rendering + dispersion**: hero-wavelength spectral mode, Cauchy/Sellmeier
      IOR for glass, RGB→spectrum upsampling; prism/caustics showcase scene.

## Phase C: write-up and outreach (Claude)
- [ ] C1. **Technical write-up** (`docs/WRITEUP.md`, blog style) incl. the Chrome D3D12 hang
      investigation, and a **demo video** (`docs/demo.mp4` / animated WebP) for the README.
- [x] C2. **Chromium bug report package**: minimal standalone WebGPU repro page
      (`web/www/repro/`), report text with GPU/driver/OS, expected vs actual, diagnostics
      results; instructions for filing at crbug.com (filing needs the user's account).
