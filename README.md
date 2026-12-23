# raytracer-rs

**[▶ Live Browser Demo](https://aryasheth100.github.io/raytracer-rs/)** *(requires a WebGPU-capable browser such as Chrome/Edge 113+ for GPU path tracing, with an automatic multi-worker CPU WebAssembly fallback on browsers without WebGPU — or force CPU mode with `?backend=cpu`)*

[![Interactive WebGPU browser demo](docs/web_demo.jpg)](https://aryasheth100.github.io/raytracer-rs/)

**[▶ Demo video (54 s)](docs/demo.mp4)**: a real-time screen capture of the browser demo in Chrome (WebGPU, RX 9070 XT): the guided tour, grabbing and throwing a glowing ball, sunset, and the light paths of one pixel. **[Technical write-up](docs/WRITEUP.md)**: how it was built and validated, including the Chrome/D3D12 GPU-hang investigation.

[![Demo video](docs/demo_poster.jpg)](docs/demo.mp4)

A multithreaded **path tracer** in Rust with a **zero-dependency CPU core**, an optional **`wgpu` GPU compute backend** (`--features gpu`), and a **WebGPU + WebAssembly browser demo** (`web/`). It simulates light bouncing around a scene to render photorealistic images with soft shadows, reflections, glass refraction, emissive area lights, HDRI lighting, triangle meshes with alpha cutouts, and edge-avoiding denoising.

**Headline numbers** (32-thread AMD Ryzen 9 5900XT CPU / AMD Radeon RX 9070 XT GPU via Vulkan RADV):
- **3.60 Grays/s** on `demo` (1920×1080 @ 256 spp, **23.3×** over 32-thread CPU), **5.57 Grays/s** on `cornell` (1280×720 @ 2048 spp), **3.19 Grays/s** on `field` (10,002 spheres); **4.65 Grays/s** on `demo` with the GPU's ray tracing cores (used by default where available)
- **Same image quality 13–61× sooner** on 5 of 6 test scenes with hardware RT + denoiser + Sobol sampling, vs. plain GPU path tracing ([equal-quality benchmark](#equal-quality-benchmark-time-to-a-clean-image))
- **684 Mrays/s** on Stanford Dragon (871k triangles, **12.0×** over CPU), **530 Mrays/s** on glass Stanford Bunny (144k triangles, **9.6×** over CPU), **322 Mrays/s** on Crytek Sponza (262k triangles, 24 textures + `map_d` alpha cutouts, **10.2×** over CPU)
- **3.8–4.0 ms** GPU À-trous wavelet denoiser at 1280×720 (**55–59×** faster than 32-thread CPU)
- **Interactive GPU viewer** (`--features viewer`): **386 fps** (`demo`), **297 fps** (`cornell`), **182 fps** (`dragon`), and **41.4 fps** (`sponza`) at 1280×720 @ 1 spp/frame + À-trous denoiser

## Showcase

![Crytek Sponza interactive flythrough and progressive convergence](docs/flythrough.webp)

*Real-time interactive GPU viewer (`view --scene-file scenes/sponza.json`): 80-frame smooth flythrough at **1 spp/frame + À-trous denoiser**, followed by 40 stationary frames progressively accumulating **1 → 41 spp** in place.*

![Crytek Sponza GPU showcase](docs/sponza.jpg)

*`--scene-file scenes/sponza.json` (262,266 triangles, 24 PNG textures + `map_d` alpha cutouts on foliage, thorns, and chains) rendered on GPU at 1280×720 @ 512 spp with `--denoise atrous` (1.98 ms denoiser pass) in **11.21 s** (3.64 billion rays, **325.1 Mrays/s**).*

![Stanford Dragon Gold GPU showcase](docs/dragon.jpg)

*`--scene-file scenes/dragon.json` (871,198 triangles, GGX gold metal `roughness = 0.16` under `venice_sunset_1k.hdr`) rendered on GPU at 1280×720 @ 512 spp (raw unbiased MIS) in **1.99 s** (1.43 billion rays, **716.3 Mrays/s**).*

![GGX Materials HDRI showcase](docs/materials.jpg)

*`--scene materials --env assets/venice_sunset_1k.hdr` rendered on GPU at 1280×720 @ 1024 spp in **0.77 s** (2.96 billion rays, **3.85 Grays/s**). Back row: GGX rough metals (`roughness` 0.0 → 0.90); front row: GGX rough dielectrics (`roughness` 0.0 → 0.75).*

![Denoising before/after comparison and 2x artifact crops](docs/denoise_comparison.jpg)

*4-spp noisy vs. À-trous denoised vs. 16,384-spp reference across `cornell`, `materials` (HDRI), and `demo`, with 2× zoomed crops on the right.*

## Scenes

Real-world scenes from [Morgan McGuire's Computer Graphics Archive](https://casual-effects.com/data/) and [Poly Haven](https://polyhaven.com/hdris) work both **natively** (`./scripts/fetch_assets.sh` + `--scene-file scenes/<name>.json`) and **in the browser** (lazy-loaded `.rtscene` bundles built by [`scripts/build_web_scenes.py`](scripts/build_web_scenes.py), with selectable HDRI environments).

| | | |
|:---:|:---:|:---:|
| ![Breakfast Room](docs/scene_breakfast_room.jpg)<br/>**Breakfast Room** (`scenes/breakfast_room.json`) | ![Fireplace Room](docs/scene_fireplace_room.jpg)<br/>**Fireplace Room** (`scenes/fireplace_room.json`) | ![Living Room](docs/scene_living_room.jpg)<br/>**Living Room** (`scenes/living_room.json`) |
| ![Lost Empire](docs/scene_lost_empire.jpg)<br/>**Lost Empire** (`scenes/lost_empire.json`) | ![Sports Car](docs/scene_sportsCar.jpg)<br/>**Sports Car** (`scenes/sportsCar.json`) | ![Mori Knob Trio](docs/scene_mori_knob.jpg)<br/>**Mori Knob Trio** (`scenes/mori_knob.json`) |

*Each image rendered on GPU (`AMD Radeon RX 9070 XT`, Vulkan RADV) at `1280×720 @ 512 spp` with `--denoise atrous` (`--scene-file scenes/<name>.json`).*

| Scene | Triangles (Web) | `.rtscene` Bundle | Largest GPU Buffer | Web Load / FPS / Mrays/s (`948×533` Chrome WebGPU) | License |
|---|---:|---:|---:|---|---|
| **Breakfast Room** | 269,764 | 5.40 MiB | 19.08 MiB (`bvh_nodes`) | 708 ms / 60.0 fps / **347.04 Mrays/s** | CC BY 3.0 |
| **Fireplace Room** | 142,983 | 5.44 MiB | 11.15 MiB (`bvh_nodes`) | 406 ms / 60.1 fps / **251.99 Mrays/s** | CC BY 3.0 |
| **Living Room** | 580,591 | 13.24 MiB | 38.95 MiB (`bvh_nodes`) | 1522 ms / 60.0 fps / **285.19 Mrays/s** | CC BY 3.0 |
| **Lost Empire** | 242,870 | 1.72 MiB | 14.82 MiB (`tri_attribs`) | 459 ms / 60.0 fps / **136.35 Mrays/s** | CC BY 3.0 |
| **Sports Car** | 300,366 | 2.84 MiB | 21.13 MiB (`bvh_nodes`) | 629 ms / 60.0 fps / **92.33 Mrays/s** | CC BY 4.0 |
| **Mori Knob Trio** | 25,284 | 0.19 MiB | 2.04 MiB (`bvh_nodes`) | 71 ms / 60.1 fps / **304.88 Mrays/s** | CC BY 3.0 |
| **Stanford Dragon** | 251,538 *(871k native)* | 3.71 MiB | 24.28 MiB (`bvh_nodes`) | 599 ms / 60.0 fps / **316.14 Mrays/s** | Stanford Scan |
| **Stanford Bunny** | 144,046 | 3.30 MiB (`RTM1`) | — | 386 ms / 60.0 fps / **174.50 Mrays/s** | Stanford Scan |

All `.rtscene` bundles stay well under WebGPU's default `128 MiB` `maxStorageBufferBindingSize` and `8192×8192` `maxTextureDimension2D` limits (`2048×3751` largest packed atlas on `living_room`).

### Scene & HDRI Credits

- **Breakfast Room**: © Wig42 (Blender), materials/geometry corrected by Morgan McGuire, first used by Benedikt Bitterli — [CC BY 3.0](https://creativecommons.org/licenses/by/3.0/), [McGuire Archive](https://casual-effects.com/data/)
- **Fireplace Room**: © Wig42, converted by Benedikt Bitterli & Nicholas Hull, corrected by Morgan McGuire — [CC BY 3.0](https://creativecommons.org/licenses/by/3.0/), [McGuire Archive](https://casual-effects.com/data/)
- **Living Room**: © 2012 Jay-Artist ("The White Room Cycles"), converted by Benedikt Bitterli & Nicholas Hull, corrected by Morgan McGuire — [CC BY 3.0](https://creativecommons.org/licenses/by/3.0/), [McGuire Archive](https://casual-effects.com/data/)
- **Lost Empire**: © 2011 Morgan McGuire (exported via Mineways) — [CC BY 3.0](https://creativecommons.org/licenses/by/3.0/), [McGuire Archive](https://casual-effects.com/data/)
- **Sports Car**: © 2015 Yasutoshi Mori, converted to OBJ by Jamie Lesser — [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/), [McGuire Archive](https://casual-effects.com/data/)
- **Mori Knob**: © Yasutoshi Mori, converted by Kenny Jones & Morgan McGuire — [CC BY 3.0](https://creativecommons.org/licenses/by/3.0/), [McGuire Archive](https://casual-effects.com/data/)
- **Stanford Bunny & Stanford Dragon**: © 1996 Stanford University Computer Graphics Laboratory — [Stanford 3D Scanning Repository](https://graphics.stanford.edu/data/3Dscanrep/)
- **Crytek Sponza**: Frank Meinl (Crytek), converted by Morgan McGuire — [McGuire Archive](https://casual-effects.com/data/)
- **HDRI Environments** (`venice_sunset_1k.hdr`, `studio_small_09_1k.hdr`, `autumn_forest_04_1k.hdr`, `kloofendal_48d_partly_cloudy_puresky_1k.hdr`): [Poly Haven](https://polyhaven.com/hdris) — [CC0 1.0 Public Domain](https://creativecommons.org/publicdomain/zero/1.0/)

## Features

- Iterative Monte Carlo path tracing with a proper **BSDF interface**, **next-event estimation (NEE)**, **multiple importance sampling (MIS)**, **early-exit any-hit shadow rays**, and **unbiased Russian roulette**
- **Spheres + triangle meshes** in a single unified SAH BVH (BVH2 / 4-wide SIMD BVH4 on CPU with leaf-order triangle reordering; flattened BVH2 with direct contiguous leaf encoding and 36-byte packed triangles on GPU), using **Woop, Benthin & Wald (2013)** watertight ray/triangle intersection, smooth barycentric normals with silhouette-bend and light-leak guards, and **Wächter & Binder (RTG Ch. 6)** self-intersection offsets
- Zero-dependency **Wavefront `.obj` + `.mtl`** parser, **PNG (zlib/DEFLATE) + PPM + TGA** texture decoder with bilinear `REPEAT` sampling and **`map_d` opacity cutouts** (packed into a hardware `Rgba8UnormSrgb` 2D atlas alpha channel on GPU within WebGPU's 8-storage-buffer limit), and JSON `--scene-file` loader
- Materials: **matte** (Lambertian), **GGX rough conductor** (metal with Schlick Fresnel), **GGX rough dielectric** (Walter et al. 2007), and **emissive** sphere & triangle area lights — all using **Heitz (2018) VNDF** sampling and Smith height-correlated $G_2$, degenerating to exact delta mirror/glass at roughness 0
- Zero-dependency **Radiance `.hdr` (RGBE + RLE)** environment map loader with 2D piecewise-constant (marginal + conditional CDF) importance sampling participating in MIS (`assets/venice_sunset_1k.hdr` from Poly Haven, CC0)
- Thin-lens camera with **depth of field** and anti-aliasing via random sub-pixel sampling
- **4-wide SIMD bounding volume hierarchy (BVH4)** collapsed from a parallelized binary SAH tree (`std::thread::scope`), with SoA `f32` child boxes and `x86_64` SSE intrinsics (plus a portable scalar fallback): renders a 10,000-sphere scene **147× faster** than brute force
- **Parallel rendering** across all CPU cores using scoped threads and an atomic work queue, plus an optional **`wgpu` GPU compute backend** (`--features gpu --backend gpu`) reaching **5.57 Grays/s** on an AMD RX 9070 XT
- **Zero-dependency À-trous wavelet denoiser** (`--denoise atrous`) on both CPU (multithreaded) and GPU (`GpuDenoiser` WGSL compute, reusable on `GpuRenderer`'s accumulation buffer), guided by first-hit **AOVs** (`--aov-out prefix`: albedo, world-space normal, linear depth, and Welford per-pixel luminance variance) with albedo demodulation and optional firefly suppression (`--firefly-suppress`)
- **Interactive GPU viewer (`--features viewer`)** (`raytracer-rs view`): real-time progressive path tracing on the GPU with zero-copy ACES/Reinhard tonemapping + sRGB display pass, WASD+QE fly & orbit camera, adaptive ~60 fps frame pacing via GPU timestamp queries, toggleable per-frame À-trous denoising (`F`) with **SVGF-style temporal reprojection & accumulation** (`T`) while the camera moves, and a `--headless` offscreen mode sharing the exact same platform-independent `ViewerApp` core (ready for `wasm32-unknown-unknown` WebGPU)
- Hand-written vector math and PRNG (xorshift64\* on CPU, PCG hash on GPU)
- **118 default unit tests** (**161 with `--features gpu` / `--features viewer`**, plus 5 run on request) covering intersection math, watertightness on shared edges/vertices, OBJ/MTL (`map_Kd` + `map_d`) & PNG/PPM/TGA decoding, bilinear color & alpha sampling, Snell's law, the RNG, GGX VNDF integration & reciprocity, white furnace energy conservation (`naive`/`nee`/`mis`), sphere cone, triangle area light & HDR CDF sampling, BVH2/BVH4/flattened GPU BVH (closest-hit, early-exit `occluded` any-hit, and alpha cutouts) against brute force, SIMD vs scalar box tests, PPM/PFM comparison, `--height`/`--aspect` resolution, scene JSON export, byte-based no-FS scene loading, sub-pixel UV symmetry, À-trous edge preservation/identity/zero-variance tests, AOV sanity + specular chain tests, temporal reprojection math & disocclusion tests, still-camera bit-identical temporal verification, camera controller math, input-to-action mapping, accumulation reset logic, adaptive frame pacing, headless GPU loop verification, and CPU-vs-GPU statistical & denoiser numerical equivalence across `demo`, `field`, `cornell`, `cornell-diffuse`, `cornell-mesh`, `materials`, `diffuse-env`, textured mesh, and alpha-cutout mesh scenes

## Usage

```bash
cargo run --release -- --width 800 --samples 100 --out render.ppm
cargo run --release --features gpu -- --backend gpu --scene cornell-mesh --width 1024 --height 1024 --samples 2048 --out cornell_mesh.ppm
cargo run --release --features gpu -- --backend gpu --scene cornell --width 1280 --samples 2048 --out cornell.ppm
./scripts/fetch_assets.sh   # downloads all showcase scenes + Poly Haven HDRIs into assets/
cargo run --release --features gpu -- --backend gpu --scene-file scenes/bunny.json --width 1280 --samples 1024 --out bunny.ppm
cargo run --release --features gpu -- --backend gpu --scene-file scenes/sponza.json --width 1280 --samples 512 --denoise atrous --out sponza.ppm
cargo run --release --features gpu -- --backend gpu --scene materials --env assets/venice_sunset_1k.hdr --width 1280 --samples 1024 --out materials.ppm
cargo run --release --features gpu -- --backend gpu --scene cornell --width 1280 --samples 4 --denoise atrous --out cornell_denoised.ppm
cargo run --release -- --scene cornell --width 640 --samples 16 --denoise atrous --aov-out out/cornell --out out/cornell.pfm
cargo run --release -- --bench
cargo run --release --features gpu -- --backend gpu --scene-file scenes/sponza.json --width 1280 --samples 512 --denoise atrous --out sponza_hwrt.ppm
cargo run --release --features gpu -- --bench --backend gpu
./scripts/bench_scaling.sh
cargo run --release --features viewer -- view --scene-file scenes/sponza.json
cargo run --release --features viewer -- view --scene-file scenes/sponza.json
cargo run --release --features viewer -- view --headless --scene-file scenes/breakfast_room.json --frames 42 --flythrough --denoise atrous --temporal on --out-dir frames
cargo test --release
cargo test --release --features gpu
cargo test --release --features viewer
```

Flags: `--width` (default height is 16:9), `--height` (explicit pixel height), `--aspect` (aspect ratio as decimal like `1.0` or `W:H` like `4:3`, ignored if `--height` is set), `--samples` per pixel, `--depth` (max bounces), `--out` (`.ppm` for gamma-2 8-bit PPM, or `.pfm` for linear float32 Portable Float Map), `--scene demo|field|cornell|cornell-diffuse|cornell-mesh|materials|diffuse-env`, `--scene-file path.json` (load a JSON scene placing `.obj` meshes with transforms, material overrides, spheres, camera, HDRI, and optional `sun` light), `--spheres N` (size of the `field` scene), `--integrator naive|nee|mis` (default `mis`), `--env path.hdr` (Radiance `.hdr` equirectangular environment map), `--env-intensity F` (default `1.0`), `--no-dof` (force pinhole camera), `--export-scene scene.json` (export scene/camera/materials/OBJ meshes as JSON and exit), `--accel bvh4|bvh2|none` (default `bvh4`), `--no-bvh` (alias for `--accel none`), `--threads N`, `--backend cpu|gpu` (default `cpu`; requires `--features gpu` for `gpu`), `--sampler random|sobol` (GPU, default `random`), `--seed N` (GPU, independent renders), `--warmup MS` (GPU, untimed warm-up before the timed render), `--gpu-traversal auto|stack|flat|threaded|hwrt` (default `auto`: hardware ray tracing cores when the GPU supports ray queries and the scene has more than 32 primitives, otherwise the software `flat` BVH; naming a mode forces it), `--denoise none|atrous` (default `none`), `--aov-out prefix` (write `{prefix}_albedo.pfm`, `{prefix}_normal.pfm`, `{prefix}_depth.pfm`, `{prefix}_variance.pfm` in linear 3-channel PFM), `--firefly-suppress` (enable optional 3×3 neighbor outlier clamp at `mean_8 + 4·std_8 + 0.05` in demodulated space; or `--firefly-threshold K`), `--bench` (or `bench` subcommand — renders a fixed benchmark scene without writing an image and reports total primary + bounce + shadow rays and Mrays/s), `--compare a b` (compares two binary PPMs or two linear PFMs and prints RMSE and per-channel bias/difference). Output defaults to binary PPM (`.ppm`), or linear float32 PFM when `--out` ends with `.pfm`.

## How it works

### Shooting rays
For every pixel, the camera fires a ray from the eye through that point on a virtual screen, then asks: *what light comes back along this ray?*

Each pixel is sampled many times (`--samples`) with a small random offset inside the pixel, and the results are averaged. That smooths jagged edges (anti-aliasing) and averages out the noise from random bounces.

### Hitting spheres
A ray is `P(t) = origin + t × direction`. A sphere is every point at distance `r` from its center. Substituting one into the other gives a quadratic equation in `t`:

```
(d·d) t² + 2 (d·(o−c)) t + ((o−c)·(o−c) − r²) = 0
```

If the discriminant is negative, the ray misses. Otherwise the smallest positive root is the nearest hit. `Scene::hit` checks every sphere and keeps the closest one. Hits closer than `t = 0.001` are ignored so a bounced ray doesn't immediately re-hit the surface it just left due to floating-point error (known as "shadow acne").

### Skipping most spheres: the BVH (`bvh.rs`)
Checking every sphere for every ray costs O(n) per ray, which is fine for 144 spheres and hopeless for 10,000. A **bounding volume hierarchy** wraps groups of nearby spheres in axis-aligned boxes and nests those boxes into a binary tree. A ray that misses a box skips everything inside it, so the typical cost drops to about O(log n).

- **Building the tree.** First, a binary tree (`--accel bvh2`) is built with the **surface area heuristic** (SAH): the probability that a random ray hits a box is proportional to its surface area, so the expected cost of a split is `area(left)·count(left) + area(right)·count(right)`. Spheres are sorted into 12 bins along each axis by their centers, and every bin boundary on all three axes is tried as a split; a node stays a leaf when no split beats testing its spheres directly.
- **Collapsing to 4-wide (`--accel bvh4`, default).** Each binary inner node is collapsed into a 4-child node by repeatedly expanding whichever child inner node has the largest surface area until up to 4 children (leaves or deeper inner nodes) remain. That halves tree depth (`depth 17 → 9` on 10,002 spheres) and cuts stack traffic.
- **SoA layout and SIMD ray-box tests.** Each `Bvh4Node` stores its 4 child AABBs in structure-of-arrays `f32` layout (`min_x: [f32; 4]`, ..., `max_z: [f32; 4]`, 64-byte aligned) so a single ray tests all 4 child boxes at once using SSE intrinsics on `x86_64` (with a clean portable scalar fallback for other targets such as `wasm32`). Bounds are conservatively rounded outward (`f64 → f32`) plus a tiny margin so `f32` slab tests never miss an `f64` sphere hit. NaNs from `0 * inf` when a ray lies on a slab plane are preserved by the SSE `maxps`/`minps` operand order (`_mm_max_ps(t0, tmin)` / `_mm_min_ps(t1, tmax)` keep the second operand on NaN), and `+inf` `t_max` is clamped to `f32::MAX` so axis-parallel rays outside a slab don't pass `+inf <= +inf`.
- **Front-to-back traversal.** Both trees are flat arrays walked with fixed stack arrays (zero heap allocations per ray). `Bvh4` sorts the hit children by entry distance `t` and pushes them far-to-near so the closest child is popped first, pruning farther subtrees as soon as `t_box > closest`.

![Field of 10,000 spheres](docs/field.jpg)

*10,002 spheres, 640×360 at 64 samples per pixel in 0.26 s (133.1 Mrays/s) on 32 threads (AMD Ryzen 9 5900XT).*

![Demo scene](docs/render.jpg)

*`--scene demo` rendered at 640×360 with 200 samples per pixel in 0.85 s (162.1 Mrays/s) on 32 threads.*

Tests fire 20,000 random rays (plus axis-parallel rays) at 3,000 random spheres (and 8,000 rays on mixed spheres+triangles for both closest-hit and `occluded` any-hit) and verify that both BVH2 and BVH4 return the exact same closest hit and occlusion result as brute force for every ray, and compare the `x86_64` SSE 4-box test against the scalar fallback on random, axis-parallel, and NaN inputs.

## Performance

Measured on **AMD Ryzen 9 5900XT (16 cores / 32 threads, Linux)** with `cargo build --release`:

> **Note on ray counts (`Mrays/s`)**: `Mrays/s` counts **every ray traced** — primary camera rays, BSDF bounce rays, and NEE shadow rays (for area lights and HDR environment maps). Enabling NEE + MIS changed the ray mix relative to pre-MIS builds (for example, `field` 640×360 @ 128 spp now traces **68.32M** rays with MIS + Russian roulette vs. 81.91M before NEE/MIS), and shadow rays use early-exit any-hit traversal.

### Acceleration structures (`--accel none | bvh2 | bvh4`, 32 threads)

| Scene | Spheres | `none` | `bvh2` | `bvh4` | `bvh4` vs `none` | `bvh4` vs `bvh2` |
|---|---:|---:|---:|---:|---:|---:|
| `demo` (640×360, 32 spp, 22.07M rays) | 144 | 438.1 ms (50.37 Mrays/s) | 187.6 ms (117.62 Mrays/s) | **141.5 ms (155.91 Mrays/s)** | **3.10×** | **1.33×** |
| `field` (640×360, 16 spp, 8.54M rays) | 10,002 | 10.41 s (0.82 Mrays/s) | 101.1 ms (84.44 Mrays/s) | **70.8 ms (120.58 Mrays/s)** | **147×** | **1.43×** |

### Thread scaling (`./scripts/bench_scaling.sh`)

Fixed benchmark: `field` (10,002 spheres), 640×360 @ 128 spp, `bvh4`, **68,319,267 total rays** (primary + bounce + shadow rays):

| Threads | Time (s) | Mrays/s | Speed-up | Parallel efficiency |
|---:|---:|---:|---:|---:|
| 1 | 11.738 | 5.82 | 1.00× | 100.0% |
| 2 | 5.878 | 11.62 | 2.00× | 99.9% |
| 4 | 2.951 | 23.15 | 3.98× | 99.4% |
| 8 | 1.546 | 44.19 | 7.59× | 94.9% |
| 16 | 0.784 | 87.16 | 14.97× | 93.6% |
| 32 | 0.509 | 134.25 | 23.06× | 72.1% |

Scaling stays above 93.5% efficiency up to 16 physical cores and reaches 134.25 Mrays/s (23.06× speed-up) across all 32 SMT threads.

### CPU (32 threads, `bvh4`) vs GPU (`AMD Radeon RX 9070 XT`, Vulkan RADV, `bvh2`)

One-time GPU setup (Vulkan device initialization, WGSL shader compilation, and BVH/primitive/texture-atlas upload) takes **50–200 ms** depending on scene size and is excluded from the render times below:

| Scene | Resolution & SPP | CPU wall time | CPU Mrays/s | GPU wall time | GPU Mrays/s | Speed-up |
|---|---|---:|---:|---:|---:|---:|
| `demo` (144 spheres) | 640×360 @ 128 spp | 0.5712 s | 154.57 | **0.0403 s** | **2190.67** | **14.17×** |
| `demo` (144 spheres) | 1280×720 @ 128 spp | 2.2830 s | 154.71 | **0.1026 s** | **3442.82** | **22.25×** |
| `demo` (144 spheres) | 1920×1080 @ 256 spp | 10.2896 s | 154.46 | **0.4419 s** | **3596.87** | **23.29×** |
| `field` (10,002 spheres) | 640×360 @ 128 spp | 0.5271 s | 129.62 | **0.0386 s** | **1768.47** | **13.64×** |
| `field` (10,002 spheres) | 1280×720 @ 128 spp | 2.0524 s | 133.15 | **0.0924 s** | **2956.74** | **22.21×** |
| `field` (10,002 spheres) | 1920×1080 @ 256 spp | 9.1306 s | 134.68 | **0.3855 s** | **3189.94** | **23.69×** |

At 1920×1080 @ 256 spp (nearly 1.59 billion rays on `demo` and 1.23 billion rays on `field`), the GPU keeps all shader cores saturated and reaches **3.60 Grays/s** on `demo` (**23.3×** faster than 32 CPU threads) and **3.19 Grays/s** on `field` (**23.7×** faster). Keeping two batches in flight instead of waiting for the GPU after each one gave the sphere scenes about 13% (bit-identical images).

### Physically based light transport (`bsdf.rs`, `hdr.rs`, `scene.rs`, `pathtracer.wgsl`)

The renderer formulates surface shading around a unified BSDF interface (`sample(wo) -> (wi, f, pdf, is_specular)`, `eval(wo, wi) -> f`, `pdf(wo, wi)`) driven by an iterative, clamp-free path tracer on both CPU and GPU:

- **GGX microfacet BSDFs with VNDF sampling.** Conductors (`Material::Metal`) use Schlick Fresnel tinted by `F0 = albedo` and the Cook-Torrance microfacet BRDF with isotropic GGX distribution $D(h)$ ($\alpha = \text{roughness}^2$) and Smith height-correlated masking-shadowing $G_2(w_o, w_i) = (1 + \Lambda(w_o) + \Lambda(w_i))^{-1}$. Dielectrics (`Material::Dielectric`) follow Walter et al. (2007) with exact unpolarized dielectric Fresnel reflectance and $(\eta_o / \eta_i)^2$ radiance scaling on refraction. Both sample microfacet normals using **Heitz (2018) visible-normal sampling (VNDF)**, which keeps `f · |cos θᵢ| / pdf` bounded by $G_2 / G_1 \le 1$ and eliminates grazing-angle variance spikes. When `roughness < 1e-3`, both degenerate cleanly to Dirac delta mirror/glass (`is_specular = true`).
- **Next-event estimation (NEE).** At every non-specular surface hit (`--integrator nee` or `mis`), the tracer directly samples one emissive sphere proportional to power ($\Phi \propto r^2 \cdot \text{luma}(L_e)$) and uniformly samples the subtended cone of directions ($\text{pdf}_{\text{cone}} = 1 / (2\pi(1 - \cos\theta_{\max}))$, using $(1 - \cos\theta_{\max}) = \sin^2\theta_{\max} / (1 + \cos\theta_{\max})$ to avoid floating-point cancellation) before casting a shadow ray. Specular (delta) bounces skip NEE and give direct hits weight `1.0`.
- **Multiple importance sampling (MIS).** `--integrator mis` (the default) combines NEE light/environment samples and BSDF bounce hits with Veach's **power heuristic** ($\beta = 2$):

```
w(p_a, p_b) = p_a² / (p_a² + p_b²)
```

- **HDR environment lighting & importance sampling.** `--env path.hdr` parses Radiance `.hdr` (RGBE, uncompressed and adaptive RLE) with zero external crates, evaluates equirectangular directions with bilinear filtering, and precomputes a 2D piecewise-constant distribution weighted by $\text{luma} \cdot \sin\theta$ (a row **marginal CDF** plus per-row **conditional CDFs**). Both CPU and GPU binary-search these CDFs so environment lighting participates in MIS alongside sphere lights. Without `--env`, the analytic sky gradient is preserved.
- **Unbiased Russian roulette.** After 3 bounces (`bounce >= 3`), paths terminate with probability $1 - p$ where $p = \min(\max(T_r, T_g, T_b), 0.95)$, dividing surviving path throughput by $p$ with no sample clamping.

![Cornell Box: naive vs MIS at 64 spp](docs/cornell_naive_vs_mis.jpg)

*Equal-spp comparison on `cornell` (640×360 @ 64 spp, GPU RX 9070 XT): `--integrator naive` (left, **30.6 ms**, historical **RMSE = 0.40952**) vs `--integrator mis` (right, **42.2 ms**, historical **RMSE = 0.06785** — **6.04× lower RMSE** against a 4096-spp reference).*

![Cornell Box GPU showcase](docs/cornell.jpg)

*`--scene cornell` rendered on GPU (AMD Radeon RX 9070 XT) at 1280×720 @ 2048 spp in **3.22 s** (15.65 billion rays, **4.85 Grays/s**).*

### Triangle meshes (`obj.rs`, `image.rs`, `json.rs`, `bvh.rs`, `scene.rs`)

Both CPU and GPU backends share a single unified acceleration structure over **spheres and triangles** (`PRIM_TRI_BIT` tags triangle references in `Bvh::order`, `Bvh4::order`, and GPU leaves).

- **Watertight ray/triangle test (Woop, Benthin & Wald 2013).** Each ray precomputes its dominant axis `kz`, swaps `kx`/`ky` to preserve sign, and shears `(p0 - o, p1 - o, p2 - o)` into a 2D coordinate frame where shared edge functions `U, V, W` evaluate bit-identical (negated) values on adjacent triangles. A unit test shoots rays from interior origins directly at shared vertices, cube edges, and face diagonals of a closed mesh with ULP-scale perturbations and verifies zero leaks.
- **Cache-friendly split layout, early-exit shadow rays & unified BVH.** Triangle positions (`TriGeom`: 72 B `f64` on CPU; packed 36 B 9×`f32` on GPU) are separated from shading attributes (`TriAttrib`: vertex normals, UVs, and material/texture ID, fetched only once for the winning closest hit). Both CPU (`Scene::with_prims`) and GPU (`flatten_scene_bvh`) reorder triangles into BVH leaf order so leaves access contiguous memory; on GPU, pure opaque leaves of ≤8 primitives are bit-packed directly into the 32-bit child handle (`LEAF_BIT`, saving leaf-table and index-buffer indirection). Both `Bvh4::hit`/`occluded` (via `HAS_TRIS` / `HAS_ALPHA` monomorphization) and `pathtracer.wgsl` (via compile-time `const HAS_TRIS` / `const HAS_ALPHA`) eliminate triangle and alpha-test overhead when unused, and NEE shadow rays use early-exit any-hit traversal (`occluded`) without distance sorting.
- **Alpha cutout masks (`map_d`).** `obj.rs` parses MTL `map_d` opacity masks and merges their scalar opacity into the diffuse texture's alpha channel (stored in the `Rgba8UnormSrgb` atlas alpha channel on GPU, where alpha remains linear). Only leaves containing `map_d` triangles enter the alpha-tested path (`PRIM_ALPHA_BIT`), evaluating bilinear alpha (`>= 0.5`) during both closest-hit and shadow-ray any-hit traversal while opaque geometry pays zero alpha-test cost.
- **Smooth normals & self-intersection avoidance.** Per-vertex normals are barycentrically interpolated, aligned with the ray-facing geometric normal `ng`, bent toward `ng` when `dot(wo, ns) < 1e-4` (preventing dark silhouette faces), and guarded by `(dot(wi, ng) > 0) == (dot(wi, ns) > 0)` (preventing light leaks across the geometric plane). For triangles, bounce and shadow origins use **Wächter & Binder (Ray Tracing Gems Ch. 6)** scale-adaptive integer-ULP offsets along `±ng` plus `ignore_idx` and `t_min = 1e-6`, avoiding both self-intersections on huge scenes (`sponza` at `~2000` world units) and missing sub-millimeter triangles (`dragon` at `~0.5` world units), while spheres retain `t_min = 0.001` and `ignore_idx`.
- **Zero-dependency OBJ/MTL & PNG/PPM/TGA loading.** `obj.rs` parses `v`, `vt`, `vn`, polygon fans, negative relative indices, groups, `mtllib`, and `usemtl`. MTL attributes map to our BSDFs as: `Ke > 0` → `Emissive`; `d < 0.99` or `illum ∈ {4, 6, 7, 9}` → `Dielectric` (`ior = Ni`, roughness from `Ns`); `illum ∈ {3, 5}` (or high `Ks` with dark `Kd` and no `map_Kd`) → `Metal`; otherwise `Lambertian` (`albedo = Kd` multiplied by `map_Kd`, defaulting `Kd` to `(1, 1, 1)` if `Kd = 0` with `map_Kd`), with optional `map_d` opacity cutouts. Phong shininess maps via $\text{roughness} = (2 / (N_s + 2))^{1/4}$.
- **Image decoding & GPU texture atlas.** We chose a hand-written zero-dependency **PNG (RFC 1950 zlib + RFC 1951 DEFLATE stored/fixed/dynamic Huffman + all 5 scanline filters + Adam7), PPM, and TGA** decoder (`src/image.rs`) so real textured assets like Crytek Sponza load out of the box in the zero-dependency default build with no external tools or crates. Textures are bilinearly filtered with `REPEAT` wrapping (using an exact IEC 61966-2-1 sRGB-to-linear LUT on CPU, and a shelf-packed `Rgba8UnormSrgb` `texture_2d<f32>` atlas read via `textureLoad` on GPU). Packing materials, lights, texture rects, and environment CDFs into a single `scene_data` storage buffer alongside sampled `env_tex` and `tex_atlas` textures keeps the GPU pipeline within WebGPU's **8 storage buffers per stage** limit and under **128 MiB** per buffer even for `dragon` (871k triangles).
- **Emissive triangle area lights.** Emissive triangles join emissive spheres in the power-proportional `AreaLight` CDF ($\Phi = \pi A \cdot \text{luma}(L_e)$). NEE samples uniformly over triangle area and converts to solid-angle PDF $p_\omega = d^2 / (A |\cos\theta_{\text{light}}|)$ for MIS with BSDF sampling.
- **Scene files & real-world assets.** `--scene-file path.json` loads meshes with `translate`/`rotate_deg`/`scale`, optional material overrides, spheres, HDRI environments, and optional `sun` directional spheres. Run `./scripts/fetch_assets.sh` to download and extract the Stanford Bunny, Stanford Dragon, and Crytek Sponza into `assets/` (ignored by git).

![Cornell Box Mesh GPU showcase](docs/cornell_mesh.jpg)

*`--scene cornell-mesh --width 1024 --height 1024 --samples 2048` rendered square on GPU (AMD Radeon RX 9070 XT, raw unbiased MIS) in **5.17 s** (11.30 billion rays, **2.18 Grays/s**).*

![Stanford Bunny Glass GPU showcase](docs/bunny.jpg)

*`--scene-file scenes/bunny.json` (144,046 triangles, rough dielectric `ior = 1.5, roughness = 0.02` under `venice_sunset_1k.hdr`) rendered on GPU at 1280×720 @ 1024 spp (raw unbiased MIS) in **5.88 s** (3.23 billion rays, **549.1 Mrays/s**).*

### Triangle mesh benchmarks (`1280×720`)

Measured on **AMD Ryzen 9 5900XT (32 threads, `bvh4`)** and **AMD Radeon RX 9070 XT (Vulkan RADV, `bvh2`)**:

| Scene | Triangles | CPU BVH4 build / mem | GPU BVH2 build / mem | CPU Mrays/s (32T) | GPU Mrays/s | Speed-up |
|---|---:|---:|---:|---:|---:|---:|
| `bunny` (`scenes/bunny.json`) | 144,046 | 68.3 ms / 9.21 MiB | 54.7 ms / 19.92 MiB | 54.98 (32 spp) | **530.20** (128 spp) | **9.64×** |
| `dragon` (`scenes/dragon.json`) | 871,198 | 490.2 ms / 48.49 MiB | 410.0 ms / 108.75 MiB | 57.19 (32 spp) | **684.29** (128 spp) | **11.97×** |
| `sponza` (`scenes/sponza.json`) | 262,266 (24 tex, `map_d`) | 166.4 ms / 12.12 MiB | 150.7 ms / 26.57 MiB | 31.48 (16 spp) | **321.88** (128 spp) | **10.22×** |

### Using every core
Rows of the image are independent, so they can be rendered in parallel. `render_cpu()` spawns one thread per core with `std::thread::scope`. Each thread repeatedly claims the next unrendered row from an `AtomicUsize` counter, so faster threads naturally take more rows (dynamic load balancing). Each row gets its own RNG seeded by row number, so renders are reproducible.

### GPU backend (`src/gpu/`)
Behind the optional `gpu` Cargo feature (`wgpu`, `pollster`, `bytemuck` — keeping the default build zero-dependency), `GpuRenderer` runs the entire path tracer inside a WGSL compute shader (`@workgroup_size(8, 4, 1)`), decoupled from the CLI (`GpuRenderer::new`, `render_samples(n)`, `read_image()`) so a future interactive window or WebGPU (`wasm32`) build can reuse it directly:

- **Flattened binary BVH with direct leaf encoding.** The CPU SAH binary BVH is flattened into 64-byte `GpuBvhNode` structs (storing both children's conservative `f32` AABBs and child handles), with spheres and triangles reordered into BVH leaf order. Pure opaque leaves of ≤8 primitives are packed directly into the 32-bit child handle (`LEAF_BIT`, eliminating leaf-table and index-buffer reads for >97% of leaves), while mixed or alpha-tested leaves (`PRIM_ALPHA_BIT`) fall back to `bvh_indices`. Traversal tests leaf children immediately without pushing leaves onto the stack, using a 32-entry per-thread register stack (`stack_node`/`stack_t` for closest-hit, `stack_node` only for early-exit `occluded` shadow rays).
- **What we tested and kept vs. discarded on GPU (RX 9070 XT / RDNA 4):**
  - `@workgroup_size(8, 4, 1)` (32 threads, 1 hardware wave32 per workgroup) beat `(8, 8, 1)` (64T), `(16, 8, 1)` (128T), and `(16, 16, 1)` (256T) by **17%–33%** because single-wave workgroups retire immediately without waiting on divergent sibling waves.
  - Compacting `GpuTriGeom` from 48 B (`3 × vec4<f32>`) to 36 B (`9 × f32`) improved mesh throughput by **2.7%–4.4%** and cut triangle geometry VRAM by 25%.
  - **4-wide BVH4 on GPU** (112-byte `GpuBvh4Node` collapsed from `Bvh4`, tested via `vec4<f32>`) was **29%–59% slower** than BVH2 on RDNA 4 (`376.9 / 456.2 / 236.3` vs `513.1 / 661.1 / 376.2` Mrays/s at 36-entry stack) because SIMT threads are already SIMD-32 across pixels while BVH4 nearly doubles node bandwidth and adds per-thread 4-way sorting overhead.
  - **Workgroup shared-memory (LDS) stack** (`var<workgroup>`) was **45%–54% slower** than a compact 32-entry private register stack (`194.9 / 238.8 / 130.1` vs `357.7 / 457.2 / 237.5` Mrays/s) because 14.3 KB of LDS per workgroup capped wave occupancy per CU/WGP.
- **Progressive sample batches.** Rather than tracing all samples in one giant dispatch (which can trigger OS/driver GPU TDR timeouts on high-resolution or high-spp renders), `render_samples(n)` splits work into bounded batches (targeting ~4M primary rays per submission, clamped to 1–16 samples) and accumulates linear RGB sums into a persistent `vec4<f32>` storage buffer.
- **Per-pixel/sample PCG RNG.** Each sample initializes a 32-bit PCG hash from `(pixel_index, sample_index)` and uses branchless analytical sampling (`cos`/`sin` on the unit disk and sphere) to avoid warp divergence from rejection loops.
- **`f32` precision notes.** All GPU math runs in `f32`. Two numerical safeguards keep `f32` accurate against the `f64` CPU reference: (1) `hit_sphere` uses the *Ray Tracing Gems* Ch. 7 formulation (`disc = r² − |oc − half_b·dir|²` plus Citardauq's `c / q`, `q` roots) so distant small spheres don't lose mantissa bits to `half_b² − c`; and (2) `hit_scene` tracks `ignore_idx` to skip the sphere just exited on outward bounces (reflection/Lambertian or exiting refraction, while still allowing internal dielectric hits), preventing `dot(oc, oc) − r²` quantization (~`0.0625` ULP around `10⁶` on the `r = 1000` floor) from causing grazing self-intersections. At 640×360 @ 256 spp, GPU and CPU total ray counts match within **0.003%** on `demo` (`176,596,620` vs `176,592,876`) and **0.001%** on `field` (`136,637,916` vs `136,638,640`), with `RMSE = 0.01087` (`demo`) and `0.01299` (`field`).
- **Ray counting.** Threads accumulate their ray count in a register, reduce once per 8×4 workgroup via shared `workgroup` memory, and update a 64-bit emulated (`rays_lo`/`rays_hi`) global atomic counter so multi-billion-ray renders never overflow `u32` or contend on a single global atomic.

### Hardware ray tracing (native default)

**`--gpu-traversal auto` (the default) uses the GPU's ray tracing cores** in the CLI renderer and the native viewer whenever the adapter supports ray queries, and falls back to the software BVH otherwise. Scenes with up to 32 primitives stay on the software BVH, which is faster there (`cornell`, 8 spheres: 5.49 vs 5.10 Grays/s). With it, the RX 9070 XT runs 97–99% busy at 327–328 W of its 330 W limit on `sponza` and `demo`, so the GPU is power-limited rather than waiting for work. The browser demo can't use the ray tracing cores, because WebGPU has no ray tracing API.

On native builds where the GPU adapter exposes `wgpu::Features::EXPERIMENTAL_RAY_QUERY` (Vulkan `VK_KHR_ray_query` + `VK_KHR_acceleration_structure` on RADV), `--gpu-traversal hwrt` replaces software BVH traversal in both the CLI renderer and `raytracer-rs view` with hardware ray queries in a separate WGSL specialization (`enable wgpu_ray_query` + [`src/gpu/traversal_hwrt.wgsl`](src/gpu/traversal_hwrt.wgsl)), leaving the default software shaders completely feature-free:

- **BLAS & TLAS layout.** Triangles go into a triangle BLAS referencing `tri_geoms` directly (stride 12 bytes, `Float32x3` vertices). Opaque non-emissive triangles are flagged `OPAQUE` so hardware intersection commits them without shader intervention; alpha-cutout triangles (`map_d`) and emissive triangles (whose NEE shadow rays pass `ignore2 = light.prim_ref`) are placed in a non-opaque geometry (`NO_DUPLICATE_ANY_HIT_INVOCATION`) so the candidate loop can run `alpha_pass` and `ignore` checks. Spheres go into a procedural AABB BLAS (conservatively rounded `f32` bounds). A single-level TLAS places both BLASes with identity transforms.
- **Ray queries (`hit_scene` / `occluded_scene`).** Closest-hit rays initialize a `ray_query` with flags `0`, loop `while (rayQueryProceed(&rq))` to test candidate sphere AABBs (running the exact existing *Ray Tracing Gems* Ch. 7 `hit_sphere` test and committing via `rayQueryGenerateIntersection`) and candidate non-opaque triangles (`alpha_pass` + `rayQueryConfirmIntersection`), and convert Vulkan's `(1 - b.x - b.y, b.x, b.y)` barycentrics to our `(b0, b1, 1 - b0 - b1)` convention. Shadow rays pass `TERMINATE_ON_FIRST_HIT` (`0x4`) and call `rayQueryTerminate(&rq)` on the first un-ignored hit.
- **Self-intersection behavior.** Procedural spheres and non-opaque triangles honor `ignore_idx` / `(ignore1, ignore2)` identically to software BVH. Opaque triangles skip candidate callbacks in hardware and rely on `offset_ray` (RTG Ch. 6) + `t_min = 1e-6`—which keeps `demo`, `cornell-mesh`, `alpha-cutout`, and `sponza` within `0.00000–0.00015` RMSE and `0.99999–1.00000` ray-count ratio vs. `flat`.
- **Why WebGPU can't use it yet.** WebGPU 1.0 has no standardized acceleration-structure or `ray_query` API; `wgpu::Features::EXPERIMENTAL_RAY_QUERY` is a native-only extension requiring `ExperimentalFeatures::enabled()`, so `TraversalMode::HardwareRt` is gated out on `wasm32-unknown-unknown` at compile time.

#### Software BVH (`flat` / `threaded`) vs. Hardware RT (`hwrt`) on RX 9070 XT

Measured on **AMD Radeon RX 9070 XT (Vulkan RADV)** via `--bench --backend gpu --gpu-traversal <mode>`:

| Scene | Primitives | `flat` Mrays/s | `threaded` Mrays/s | `hwrt` Mrays/s | `hwrt` vs `flat` | Accel build: `flat` / `hwrt` | Accel mem: `flat` / `hwrt` |
|---|---|---:|---:|---:|---:|---:|---:|
| `demo` (1920×1080 @ 256 spp) | 144 spheres | 3592 | 3541 | **4642** | **1.29×** | 0.29 ms / **2.66 ms** | 0.01 MiB / 0.03 MiB |
| `field` (1920×1080 @ 256 spp) | 10,002 spheres | 3186 | 2262 | **3851** | **1.21×** | 8.09 ms / **3.23 ms** | 0.61 MiB / 2.10 MiB |
| `cornell-mesh` (1280×720 @ 256 spp) | 38 tris | 2381 | 2544 | **3934** | **1.65×** | 0.11 ms / **2.98 ms** | 0.00 MiB / 0.01 MiB |
| `bunny` (1280×720 @ 128 spp) | 144,046 tris + 1 sphere | 557 | 594 | **1283** | **2.30×** | 79.3 ms / **5.23 ms** | 7.75 MiB / 21.08 MiB |
| `dragon` (1280×720 @ 128 spp) | 871,198 tris + 1 sphere | 734 | 657 | **1511** | **2.06×** | 535.7 ms / **9.21 ms** | 42.17 MiB / 137.58 MiB |
| `sponza` (1280×720 @ 128 spp) | 262,266 tris (`map_d`) + 1 sphere | 370 | 388 | **1095** | **2.96×** | 194.1 ms / **7.93 ms** | 11.46 MiB / 40.02 MiB |
| `breakfast_room` (1280×720 @ 128 spp) | 269,764 tris + 1 sphere | 258 | 275 | **354** | **1.37×** | 142.9 ms / **7.58 ms** | 9.54 MiB / 41.22 MiB |

Best of 3 runs each, all measured in one session at the current commit. Hardware RT cuts BVH build times on large meshes from **79–536 ms** (CPU SAH + upload) down to **5.2–9.2 ms** on the GPU while using **2.7–4.3×** more BVH memory (uncompacted RADV BVH) and delivering **2.06×–2.96×** higher ray throughput on `bunny`, `dragon`, and `sponza`. Even on `field` (10,002 procedural sphere AABBs), RDNA 4's hardware BVH traversal outweighs candidate callback overhead (**1.21×** over `flat`), though the gain is smaller than on opaque triangle meshes; `breakfast_room` sees a **1.37×** gain because indoor diffuse interreflection spends a larger share of time in shading and MIS sampling rather than traversal. In the interactive viewer (`1280×720`, 1 spp/frame + À-trous denoiser, measured when the backend was added), `--gpu-traversal hwrt` runs `dragon` at **261.8 fps** (`3.82 ms/frame`) and `sponza` at **122.7 fps** (`8.15 ms/frame`).

Shader size matters for ray queries: dead code that contains extra ray-query sites still costs throughput on RADV. The fog NEE call (never executed without fog) cost the `hwrt` kernel 16% until the fog-free variant started dropping it from the source text (`with_fog_const` in `src/gpu/mod.rs`); the likely cause is ray-query state being budgeted before dead code is removed, though only the effect was measured.

### Making it look right
The renderer works in *linear* light, but monitors expect gamma-encoded values. Taking the square root of each channel (gamma 2) before converting to 0–255 is what keeps the image from looking too dark.

## Equal-quality benchmark: time to a clean image

Rays per second says nothing about noise, so [`scripts/bench_equal_quality.py`](scripts/bench_equal_quality.py) measures how long a render takes to reach a given error. Baseline: this GPU path tracer with software traversal, random sampling and no denoiser. Optimised: `--gpu-traversal hwrt --denoise atrous --sampler sobol --firefly-suppress`. RX 9070 XT, 1280×720, warmed-up GPU for both, reference with an independent seed. Error is the RMSE of the displayed (clamped, gamma-encoded) image in 0–255 units:

| Scene | Error target | Baseline | Optimised | Speed-up |
|---|---:|---:|---:|---:|
| `many-lights` | 5 | 4915 ms | 80.5 ms | **61×** |
| `sponza` | 3 | 5047 ms | 97.9 ms | **52×** |
| `cornell-mesh` | 2 | 164 ms | 4.3 ms | **38×** |
| `breakfast_room` | 8 | 10393 ms | 282 ms | **37×** |
| `materials` | 3 | 294 ms | 11.4 ms | **26×** |
| `dragon` | 8 | 74 ms | 5.5 ms | **13×** |
| `dragon` | 5 | 244 ms | 61.3 ms | **4×** |
| `dragon` | 3 | 2125 ms | 2921 ms | **0.7×** (slower) |

- Except for the extra `dragon` rows, each row is the target with the largest speed-up among those tested (8, 5, 4, 3, 2). Looser targets gain less, down to 3–7× on `cornell-mesh` and `materials` at 8.
- **Where it stops helping:** on the glossy `dragon`, the denoiser blurs sharp reflections, so at high quality plain path tracing wins.
- **Why not relMSE:** by linear relative MSE the same renders reach 220× on `dragon` and over 100× on `materials`, but a few firefly pixels dominate that number, so it is not used as a claim.
- **Sobol** (`--sampler sobol`: Owen-scrambled, padded 2D points per bounce) costs up to 17% per sample and cuts equal-quality time by up to about 2× on `sponza` and `many-lights`; it does little on `dragon` and `materials`, so random sampling stays the default.
- **Tried and dropped:** path regeneration (up to 15% slower with hardware RT) and earlier Russian roulette (helped `sponza`, hurt `many-lights` and `cornell-mesh`).

## Denoising

**On by default in the web demo** (GPU), so the first frames already look clean; shared links keep whatever the sender used.

**Detail recovery.** From 8 samples per pixel on, each pixel compares the filtered and unfiltered image over a 7×7 window. A difference larger than the known noise means the filter blurred something real, so the noisy input is mixed back in by bias² / (bias² + variance). Displayed-image RMSE (0–255) before → after: `dragon` 4.25 → 4.05 at 128 spp and 3.21 → 2.88 at 1024 spp, `many-lights` 2.25 → 2.08 at 1024 spp, other scenes within ±0.02 from 32 spp. The gain is small because the luminance weight already limits blur to about the noise level; what remains on the dragon is mostly rare bright paths, not filter blur.

Offline renders default to `--denoise none` so Monte Carlo validation against Mitsuba 3 remains strictly unbiased. Enabling `--denoise atrous` runs a zero-dependency **edge-avoiding À-trous wavelet filter** (Dammertz et al. 2010) with **SVGF-style variance-guided luminance weights** (Schied et al. 2017) on both CPU (`src/denoise.rs`) and GPU (`src/gpu/denoise.rs`, `src/gpu/denoise.wgsl`).

### Feature buffers (AOVs) & variance estimation
Both CPU and GPU record per-sample auxiliary buffers (packed into 3 `vec4<f32>` per pixel on GPU so total storage bindings stay within WebGPU's 8-buffer limit) and write them with `--aov-out prefix`:
- **First-hit albedo & world-space shading normal.** At each primary ray, delta specular bounces (`roughness < 1e-3` mirror/glass) are followed along the specular chain until the first non-delta hit (accumulating mirror Schlick tint and optical path length), matching OIDN's feature-buffer convention. On sky/environment misses, `albedo = env_color`, `normal = (0, 0, 0)`, and `depth = 0`.
- **Linear depth.** Total ray distance `t` up to the first non-delta hit (`0` on sky misses).
- **Per-pixel luminance variance.** Online Welford variance tracks $M_2 = \sum (Y_i - \bar{Y})^2$ over sample luminances $Y_i$ and estimates $\text{Var}(\bar{Y}) = M_2 / (N(N-1))$ for $N \ge 2$ without `f32` cancellation. For 1-spp renders ($N < 2$), a 3×3 bilateral neighborhood (weighted by normal, depth, and albedo) estimates local spatial variance instead.

### Albedo demodulation & À-trous filtering
1. **Demodulate** radiance $C_p$ and variance by first-hit albedo ($C_{\text{demod}} = C_p / A_p$, $\text{Var}_{\text{demod}} = \text{Var} / \text{luma}(A_p)^2$ where $> 10^{-3}$) so high-frequency textures, sphere boundaries, and HDRI sky detail (`C_demod = (1, 1, 1)`) are untouched by spatial filtering.
2. **Prefilter variance** with a 3×3 Gaussian (`[1, 2, 1; 2, 4, 2; 1, 2, 1] / 16`). Optional outlier clamping (`--firefly-suppress` / `--firefly-threshold K`) is **disabled by default** so bright highlights and caustics stay unaltered unless explicitly requested.
3. **5 À-trous wavelet iterations** with 5×5 B3-spline weights (`[1, 4, 6, 4, 1] / 16`) at step sizes `1, 2, 4, 8, 16`, weighted by Euclidean normal distance ($\sigma_n = 0.2$), min-magnitude depth-gradient distance ($\sigma_z = 1.0$), albedo distance ($\sigma_a = 0.2$), and variance-guided luminance distance $w_l = \exp(-|l_p - l_q| / (\sigma_l \sqrt{\text{Var}_p + 10^{-10}}))$ with $\sigma_l = 4.0$, propagating filtered variance as $\text{Var}_{\text{out}} = \sum w^2 \text{Var}_q / (\sum w)^2$.
4. **Remodulate** the filtered irradiance by $A_p$.

On GPU, `GpuDenoiser` operates directly on `GpuRenderer::accum_buffer()` via a dynamic-offset uniform buffer (zero CPU readback between passes), so a live viewer can run it every frame. Unit tests verify identity on constant images, zero edge bleeding across normal/depth/albedo discontinuities, step-edge preservation at zero variance, AOV sanity + specular chains, and CPU-vs-GPU numerical equivalence (`max_diff = 1.5e-5` on `cornell` 8 spp and `3e-7` on synthetic edges).

### Denoiser runtime (1280×720)
Measured on **AMD Ryzen 9 5900XT (32 threads)** and **AMD Radeon RX 9070 XT (Vulkan RADV)** (median of 3 runs, denoiser pass only, excluding 1-time shader setup):

| Scene (1280×720 @ 4 spp) | CPU (32 threads) | GPU (RX 9070 XT) | GPU Speed-up |
|---|---:|---:|---:|
| `cornell` | 217.81 ms | **3.87 ms** | **56.3×** |
| `materials` (HDRI) | 218.87 ms | **3.98 ms** | **55.0×** |
| `demo` | 226.30 ms | **3.81 ms** | **59.4×** |

### Linear-space quality evaluation & equal-quality speedup
[`validation/eval_denoise.py`](validation/eval_denoise.py) compares `1, 4, 16, 64` spp noisy vs À-trous denoised renders (640×360, GPU) against a **16,384-spp GPU reference** in **linear HDR space** (Wang et al. SSIM computed on `[0, 1]`-clamped linear RGB with 11×11 $\sigma=1.5$ Gaussian window). Equal-quality speedup measures how many noisy spp are needed to match the `relMSE` ($\epsilon = 10^{-3}$) of the 4-spp denoised image (quality metrics below are from the denoiser validation suite; the À-trous algorithm and Monte Carlo integrators are unchanged):

| Scene | SPP | Noisy RMSE | Noisy relMSE | Noisy SSIM | Denoised RMSE | Denoised relMSE | Denoised SSIM | relMSE reduction | Equal-quality speedup (4 spp) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `cornell` | 1 | 1.49905 | 9.32614 | 0.18745 | 0.84858 | 0.07531 | 0.81905 | 123.8× | — |
| `cornell` | 4 | 0.68833 | 2.15443 | 0.22240 | 0.39631 | **0.04560** | 0.84653 | **47.2×** | **58.8×** (235 noisy spp) |
| `cornell` | 16 | 0.36551 | 0.64290 | 0.29942 | 0.22153 | 0.01362 | 0.88894 | 47.2× | — |
| `cornell` | 64 | 0.18320 | 0.17167 | 0.40848 | 0.11211 | 0.00418 | 0.91732 | 41.0× | — |
| `materials` (HDRI) | 1 | 0.64575 | 0.67186 | 0.26918 | 0.61822 | 0.02884 | 0.89664 | 23.3× | — |
| `materials` (HDRI) | 4 | 0.27730 | 0.77883 | 0.38130 | 0.22990 | **0.00964** | 0.93811 | **80.8×** | **89.2×** (357 noisy spp) |
| `materials` (HDRI) | 16 | 0.39759 | 0.32490 | 0.57190 | 0.37141 | 0.00312 | 0.96487 | 104.1× | — |
| `materials` (HDRI) | 64 | 0.15827 | 0.12257 | 0.77676 | 0.08906 | 0.00140 | 0.97769 | 87.8× | — |
| `demo` | 1 | 0.16169 | 0.25506 | 0.45706 | 0.11100 | 0.06861 | 0.82736 | 3.72× | — |
| `demo` | 4 | 0.08138 | 0.06370 | 0.60334 | 0.05792 | **0.02000** | 0.90855 | **3.18×** | **3.2×** (13 noisy spp) |
| `demo` | 16 | 0.04051 | 0.01628 | 0.77777 | 0.02917 | 0.00710 | 0.96241 | 2.29× | — |
| `demo` | 64 | 0.02012 | 0.00409 | 0.90905 | 0.01516 | 0.00355 | 0.98542 | 1.15× | — |

*4-spp noisy vs. À-trous denoised vs. 16,384-spp reference across `cornell`, `materials` (HDRI), and `demo`, with 2× zoomed crops on the right (see [top showcase](docs/denoise_comparison.jpg)).*

### Honest limitations & artifacts
- **Rough glass & glossy reflections (`materials`, `cornell`)**: Rough dielectrics share uniform `(1, 1, 1)` albedo and smooth sphere normals while refracting high-variance backgrounds, producing low-frequency blotchiness at 4 spp; glossy highlights on `cornell`'s rough metal sphere are slightly softened.
- **Delta glass specular chains & caustics (`cornell`)**: Inside the clear glass sphere, reflection and refraction samples mix in the averaged AOVs, leaving grain inside the sphere; refractive caustics on the floor are under-sampled at 4 spp and smoothed away rather than resolved. Also, asymmetric variance weights (`Var_p`) introduce a slight negative mean bias (`-0.065` R on `cornell` at 4 spp) because bright outliers average down toward neighbors that reject them.
- **Depth of field & sub-pixel detail (`demo`)**: `demo` uses thin-lens DOF (`aperture = 0.1`), which blurs AOVs across out-of-focus edges and tiny distant spheres, limiting the 4-spp `relMSE` speedup to **3.2×** (versus **58.8×** on `cornell` and **89.2×** on `materials` where pinhole AOVs are crisp).
- **Intel Open Image Denoise (OIDN)**: Not bundled (`libOpenImageDenoise` is not installed system-wide); adding an optional `oidn` Cargo feature behind an external SDK path remains future work.

## Interactive viewer

Behind `--features viewer` (which enables `gpu` + `winit`), `raytracer-rs view` turns the progressive GPU path tracer into an interactive real-time viewport:

```bash
cargo run --release --features viewer -- view --scene-file scenes/sponza.json
```

![Interactive viewer Crytek Sponza 1280x720 ACES + A-trous](docs/viewer_still.jpg)

*Crytek Sponza (`1280×720`, 16 spp accumulated @ 1 spp/frame + À-trous denoiser + ACES tonemap) rendered through the interactive viewer's `DisplayPipeline`.*

### Architecture (`src/viewer/`)

The viewer splits cleanly into a **platform-independent core** (reusable by a future WebGPU/`wasm32` build with zero blocking `pollster` calls, zero `std::thread`, and zero filesystem I/O) and thin native hosts:

- **`ViewerApp` (`src/viewer/app.rs`)**: owns `GpuRenderer`, `GpuTemporal`, `GpuDenoiser`, `DenoiseTarget`, `DisplayPipeline`, `CameraController`, and `FramePacer`. Every frame encodes non-blocking GPU work (`encode_samples` → optional `GpuTemporal` → optional `GpuDenoiser::encode_with_timestamps` → `DisplayPipeline::encode`) into one `CommandEncoder` and double-buffers GPU timestamp queries and 64-bit ray-counter readbacks via non-blocking `map_async`.
- **Progressive accumulation & reset (`src/viewer/pacer.rs`)**: while the camera and integrator stay still, `GpuRenderer` keeps accumulating samples into its persistent `vec4<f32>` buffer. Moving (`WASD`/`QE`), looking (mouse drag), switching integrators (`1`/`2`/`3`), changing aperture (`[`/`]`), or pressing `R` sets `needs_reset` and clears accumulation on the GPU (`encode_reset`); toggling the denoiser (`F`), toggling orbit mode (`O`), or adjusting exposure (`+`/`-`) preserves all accumulated samples.
- **Zero-readback tonemapping & display pass (`src/viewer/display.rs`, `display.wgsl`)**: a fullscreen-triangle render pass reads directly from `GpuRenderer::accum_buffer()` (dividing by `sample_count`) or `GpuDenoiser::output_buffer()` via read-only storage buffers, applies `exp2(exposure_ev)`, **ACES filmic** (Narkowicz fit; optional `--tonemap reinhard|none`), and exact IEC 61966-2-1 sRGB encoding (automatically bypassed when presenting to a `*Srgb` swapchain format) straight to the swapchain or offscreen target.
- **Adaptive frame pacing (`FramePacer`)**: measures GPU trace and denoiser pass duration with `wgpu::Features::TIMESTAMP_QUERY` (falling back to frame wall time when unavailable) and adapts `spp_per_frame` in `1..=16` toward a `~60 fps` (`16.67 ms`) budget—ramping up to `8–16 spp/frame` on lightweight scenes (`demo`, `cornell`) and dropping smoothly to `1 spp/frame` on heavy scenes (`sponza`). First frames after a camera reset always trace `1 spp` for minimal input latency.
- **Native window & headless mode (`native.rs`, `headless.rs`)**: `native.rs` wraps `winit` (`ApplicationHandler`) and updates the window title with live FPS, ms/frame, accumulated spp, Mrays/s, denoiser state, integrator, and fly/orbit mode. `headless.rs` runs the **exact same `ViewerApp` frame loop** against an offscreen `Rgba8Unorm` texture (`--headless --frames N [--script path.json | --flythrough]`), dumping frames as PPMs and printing timing summaries. *(Note: windowed presentation via `winit` could not be opened on this headless tty machine, so the `winit` event loop was verified at compile/clippy time while the entire shared `ViewerApp` / `GpuRenderer` / `GpuDenoiser` / `DisplayPipeline` render loop was verified end-to-end in `--headless` mode.)*

### Controls

| Input | Action | Resets accumulation? |
|---|---|---|
| `W` / `S` / `A` / `D` / `Q` / `E` | Fly forward/back/left/right/down/up (zoom & pan in orbit mode) | Yes |
| Mouse drag (left/right button) | Look around (or orbit around target in orbit mode) | Yes |
| Scroll wheel | Adjust camera move speed | No |
| `O` | Toggle fly / orbit camera mode (preserves current pose) | No |
| `F` | Toggle `GpuDenoiser` (À-trous) on current accumulation | No |
| `T` | Toggle SVGF-style temporal reprojection (`--temporal on\|off`, on by default when denoising) | No |
| `1` / `2` / `3` | Switch integrator: `naive` / `nee` / `mis` | Yes |
| `+` (`=`) / `-` | Increase / decrease exposure (`±0.25 EV`) | No |
| `]` / `[` | Increase / decrease lens aperture (depth of field) | Yes |
| `P` | Save screenshot (`screenshot_NNNN.pfm` linear HDR + `.ppm` ACES sRGB) | No |
| `R` | Reset camera, aperture, exposure, and integrator | Yes |
| `Esc` | Quit viewer | — |

### Temporal denoising (`src/gpu/temporal.rs`, `src/gpu/temporal.wgsl`)

When the denoiser is enabled (`F` or `--denoise atrous`) and temporal accumulation is active (`T` or `--temporal on`, on by default), `ViewerApp` runs a WGSL **SVGF-style temporal reprojection & accumulation** pass while the camera moves and during the first frames after stopping, while preserving **bit-identical** unbiased progressive accumulation whenever the camera stays still from startup or converges past the transition window:

![Spatial-only vs Temporal + Spatial SVGF comparison during camera motion](docs/temporal_compare.webp)

*Breakfast Room (`1280×720`, `1 spp/frame`) during a 30-frame smooth camera move followed by 12 stationary frames: **Spatial-only À-trous** (left) vs. **Temporal + Spatial SVGF** (right), transitioning seamlessly into progressive accumulation once the camera stops.*

![Spatial-only vs Temporal + Spatial SVGF still comparison on Breakfast Room](docs/temporal_compare.jpg)

*Frame 15 from the moving camera sequence on Breakfast Room (`1280×720 @ 1 spp/frame`): temporal accumulation removes the low-frequency blotching on walls, floor tiles, and chairs without blurring edges.*

#### How it works
1. **First-hit ID packing without extra bindings.** `pathtracer.wgsl` already uses WebGPU's 8-storage-buffer-per-stage limit, so `aov_mesh_id` is stored in the previously unused `.w` lane of `accum[2]` (positive integers for spheres, negative integers for triangle `mat_id`, `0.0` for sky, and fractional `0.5` for delta mirror/glass chains).
2. **World-space reprojection & sky fallback.** For geometry (`depth > 0`), `reproject_temporal` reconstructs the world hit point from the current pixel's ray direction and first-hit depth, then projects it onto the previous frame's camera (`prev_origin`, `prev_lower_left`, `prev_horizontal`, `prev_vertical`). Sky pixels (`depth == 0`) reproject by direction (infinite depth). Points behind the previous camera (`k <= 1e-6`) are rejected.
3. **2×2 disocclusion rejection & delta specular guard.** Each bilinear tap in the previous 48 B/pixel ping-pong history buffer (`color + hist_len`, `normal + depth`, `m1 + m2 + mesh_id`) is rejected if it is out of bounds, empty, mismatches sky vs. geometry, differs in `mesh_id`, fails normal consistency (`dot(n_curr, n_prev) < 0.8`), or fails expected-previous-depth consistency (`|dist(world_pos, prev_origin) - prev_depth| > depth_tol`). Delta mirror/glass primary hits (`0.5` tag) bypass surface reprojection to avoid curved-reflection ghosting.
4. **EMA accumulation & variance guidance.** Valid history blends with current-frame samples using `alpha = max(1 / len, alpha_min)` (`alpha_min = 0.12`, `max_history_len = 32`), tracking temporal luminance moments `(m1, m2)`. Disoccluded pixels (`len == 1`) fall back to the 3×3 bilateral spatial variance; short histories (`len < 4`) blend spatial and temporal variance; longer histories pass `temp_var / min(eff_n, 4.0)` into `GpuDenoiser` (`variance_is_ready = true`). An optional 3×3 bilateral neighborhood color clamp (`clamp_sigma` in `TemporalConfig`, `0.0` by default) is also available: clamping reduces ghosting on moving specular/shadow boundaries at the trade-off of reintroducing higher 1-spp spatial variance into diffuse/indirect illumination.
5. **Seamless stop transition.** Before the first camera move after stationary frames, `seed_history` snapshots the accumulated `accum_buf` into `history_prev`. When the camera stops moving, `accum_buf` accumulates unbiased samples in place (`1, 2, ... spp`) while `transition_still` smoothly cross-fades from the end-of-motion history into `accum_buf` over `1..15` spp, handing off completely to direct unbiased `GpuDenoiser(accum_buf)` at `16 spp`. Both `GpuTemporal` passes support horizontal banded dispatch (`row_offset`) for large frames (up to 4K) within WebGPU limits.

6. **Reflections slide.** A glossy reflection is not painted on: as the view turns by an angle θ, it moves over the surface. History on glossy metal and glass is therefore limited to as many frames as keep the reflected direction within half the reflection lobe (`slide` in `temporal.wgsl`; the first hit's roughness travels in the fraction of its mesh id).
7. **Temporal anti-aliasing.** A pixel on an outline hits another surface every frame, so per-surface history never builds up there. A last pass (`resolve_taa`) averages the finished image instead: Catmull-Rom history lookup along the motion of the frontmost surface nearby, clamped to nearby colours.

Steps 6 and 7 together, as RMSE of the displayed image against 2048-spp frames of the same camera path (874×492, 1 spp/frame, fast orbit of about 2° per frame):

| Scene | Before | After | On edges, before | after |
|---|---:|---:|---:|---:|
| Sports Car | 0.121 | **0.046** | 0.200 | **0.139** |
| Dragon | 0.043 | **0.032** | 0.086 | **0.067** |
| Playground | 0.040 | **0.031** | 0.121 | **0.097** |
| Breakfast Room | 0.059 | **0.051** | 0.109 | **0.087** |
| Lost Empire | 0.073 | **0.064** | 0.100 | **0.087** |
| Materials | 0.034 | **0.030** | 0.106 | **0.073** |

Reference frames come from `view --headless --flythrough --reference-spp N`.

#### Measured motion RMSE & pass cost (`1280×720`, `1 spp/frame`)

Measured via `view --headless --width 1280 --height 720 --denoise atrous --fixed-spp 1` on **AMD Radeon RX 9070 XT (Vulkan RADV)** across a 30-frame scripted camera move, comparing every moving frame (`frames 1..29` on `cornell`/`cornell-mesh`/`demo` vs. 1024-spp unbiased references; 15 evenly spaced moving frames on `breakfast_room` vs. 512-spp unbiased references) in linear HDR space:

| Scene | Temporal pass cost (`gpu_temporal_ms`) | Spatial-only mean RMSE | Temporal+Spatial mean RMSE | Spatial-only mean relRMSE / relMSE | Temporal+Spatial mean relRMSE / relMSE | Improvement |
|---|---:|---:|---:|---:|---:|---|
| `breakfast_room` (`scenes/breakfast_room.json`) | **3.15 ms** | 0.11831 | **0.06118** | relRMSE `0.50656` | relRMSE **`0.26668`** | **1.93× lower RMSE** (48.3% reduction) |
| `cornell-mesh` | **0.26 ms** | 0.09125 | **0.09106** | relMSE `0.00622` | relMSE **`0.00350`** | **1.78× lower relMSE** (43.7% reduction) |
| `cornell` | **0.25 ms** | 0.60214 *(0.11313 on `<=2.0`)* | 0.60698 *(**0.08888** on `<=2.0`)* | relRMSE `0.29948` | relRMSE **`0.24969`** | **16.6% lower relRMSE** (21.4% lower RMSE on non-emitter pixels) |
| `demo` (`--no-dof`) | **0.25 ms** | 0.07842 | **0.07720** | relRMSE `0.24681` | relRMSE **`0.24306`** | 1.6% lower RMSE (glass/mirror delta chains bypass reprojection) |

*(Note: on `cornell` and `cornell-mesh`, raw linear RMSE is dominated by the high-intensity emissive ceiling light edge (`~15–105` linear radiance), so `relMSE`/`relRMSE` better reflects image-wide noise reduction. On `breakfast_room`, where illumination enters through windows and bounces indirectly, temporal accumulation cuts both raw RMSE and `relRMSE` nearly in half.)*

### Real-time viewer performance (`1280×720`, headless mode)

Measured on **AMD Radeon RX 9070 XT (Vulkan RADV)** via `raytracer-rs view --headless --width 1280 --height 720 --denoise atrous --fixed-spp 1 --frames 60 --out-dir none` (steady-state average over frames 1–59, including `1 spp` path tracing + `GpuDenoiser` + `DisplayPipeline` tonemap pass):

| Scene | Triangles / Spheres | Avg ms/frame | FPS | GPU trace (ms) | GPU denoise (ms) | Mrays/s | Adaptive `spp/frame` (`--denoise atrous`) |
|---|---|---:|---:|---:|---:|---:|---|
| `demo` | 144 spheres | **2.59 ms** | **386.1** | 0.85 | 1.46 | 1034.0 | 1–16 spp (`12.61 ms` / `79.3 fps`, 2933 Mrays/s) |
| `cornell` | 8 spheres | **3.37 ms** | **296.9** | 1.65 | 1.44 | 2197.9 | 1–8 spp (`13.37 ms` / `74.8 fps`, 4069 Mrays/s) |
| `materials` (HDRI) | 13 spheres | **2.56 ms** | **390.1** | 0.87 | 1.47 | 1091.7 | — |
| `bunny` (`scenes/bunny.json`) | 144,046 tris | **6.90 ms** | **145.0** | 5.17 | 1.46 | 442.9 | — |
| `dragon` (`scenes/dragon.json`) | 871,198 tris | **5.51 ms** | **181.5** | 3.79 | 1.46 | 488.0 | 1–3 spp (`12.04 ms` / `83.0 fps`, 627 Mrays/s) |
| `sponza` (`scenes/sponza.json`) | 262,266 tris (24 tex, `map_d`) | **24.17 ms** | **41.4** | 22.13 | 1.66 | 298.9 | 1 spp (`24.03 ms` / `41.6 fps`, 300 Mrays/s) |

## Web build (WebGPU + WebAssembly)

The [`web/`](web/) workspace crate compiles the exact same `ViewerApp`, `GpuRenderer`, `GpuDenoiser`, `DisplayPipeline`, and CPU `Scene` tracer to `wasm32-unknown-unknown` via `wasm-bindgen`, `web-sys`, and `wgpu` (`webgpu` backend) with zero forked rendering code:

- **WebGPU path (`WebGpuViewer`)**: renders directly onto an HTML `<canvas>` using `wgpu`'s `BROWSER_WEBGPU` backend, sharing `ViewerApp`'s progressive accumulation, `GpuTemporal` (toggled via the **Temporal** switch in the Rendering group or `T`, on by default when the denoiser is enabled), `GpuDenoiser` (`F`), `DisplayPipeline`, `CameraController`, and `FramePacer` (with touch drag-look added alongside mouse drag, `WASD`/`QE`, scroll speed, `O`, `F`, `T`, `1`/`2`/`3`, `+`/`-`, `[`/`]`, `P` PNG export, and `R` reset).
- **Automatic multi-worker CPU fallback (`CpuCoordinator` + `CpuWorker`)**: when `navigator.gpu` / a WebGPU adapter is unavailable (e.g. Firefox stable, older Safari, or forced via `?backend=cpu`), the page automatically spawns `N = navigator.hardwareConcurrency` Web Workers, each instantiating the cached `.wasm` module and tracing interleaved rows (`j = id, id + N, ...`) with `ViewerLogic` and `denoise_cpu` on the coordinator. Results transfer back via zero-copy `ArrayBuffer` transfers—requiring **no `SharedArrayBuffer`** and no `COOP`/`COEP` headers, so it works out of the box on GitHub Pages. A top banner clearly displays which backend is active.
- **Lazy-loaded `.rtscene` (`RTS1`) bundles & HDRI switching**: the initial `demo` load fetches zero extra assets (`776.4 KiB` raw / `249.1 KiB` gzipped `raytracer_web_bg.wasm`). Picking any real-world scene streams its compact `.rtscene` bundle (`src/rtscene.rs`, built by `scripts/build_web_scenes.py`) with a live download progress bar: a 16-byte `RTS1` header + zlib-compressed payload (decoded via `src/image.rs::inflate_zlib` with zero new crates) containing scene JSON (camera, sun, spheres, MTL-derived materials), ≤1024 px PNG textures (with `map_d` opacity masks and `NEAREST` downscaling for `lost_empire`), and SoA `f32` vertex/triangle buffers (`dragon` decimated from 871k to 252k triangles via grid clustering). An **Environment** dropdown switches between 4 lazy-fetched Poly Haven CC0 1k HDRIs (`venice_sunset_1k.hdr`, `studio_small_09_1k.hdr`, `autumn_forest_04_1k.hdr`, `kloofendal_48d_partly_cloudy_puresky_1k.hdr`) and analytic sky, and a collapsible **Scene Credits & Licenses** section lists attributions.
- **Measured `web/dist/` sizes** (`./scripts/build_web.sh` with `[profile.wasm-release]`):
  - `pkg/raytracer_web_bg.wasm`: **776.4 KiB** raw (**249.1 KiB** gzipped)
  - `scenes/*.rtscene` (7 bundles): **0.19 MiB** (`mori_knob`) to **13.24 MiB** (`living_room`)
  - `scenes/bunny.rtscene` (144,046 triangles, BVH included): **2.15 MiB**
  - 4× 1k Poly Haven `.hdr` maps: **1.37–1.87 MiB** raw each
  - Total static bundle (`web/dist/`): **42.90 MiB** raw (**37.81 MiB** gzipped; lazy-loaded on demand)
- **Normal and bump mapping**: glTF `normalTexture` (tangent-space, OpenGL convention, `scale`) and OBJ `map_bump`/`bump` height maps (`-bm` strength) or `norm` normal maps, on CPU and GPU. Tangents come from each triangle's position and UV derivatives (no stored tangents). The bump is attached to the material's base texture and packed into a spare word of the GPU material record. Data textures are re-encoded from the sRGB atlas *before* bilinear blending, so CPU and GPU agree (statistical parity tests for normal and height maps, plus a test that the bump visibly changes the GPU image). Sponza now uses its 10 height maps, and dropped glTF models their normal maps.
- **Open or drop your own glTF 2.0 model** (`.glb`, or `.gltf` with its `.bin` and textures). A zero-dependency loader (`src/gltf.rs`) handles GLB/JSON containers, base64 and external buffers, all accessor types, the node hierarchy, PBR metallic-roughness (mapped to GGX metal / glass / Lambertian), emission, transmission + IOR and alpha cutouts. The browser decodes the textures (so JPEG and WebP work too), and the page packs model + pixels into one container that also feeds the CPU workers. The model is auto-framed on a ground plane under the studio HDRI and is never uploaded. Natively: `--scene-file model.glb`, or a `.glb` in a scene file's mesh list.
- **Rays per Pixel slider**: *Auto* (adaptive pacing) or a fixed 1, 2, 4, 8, 16 or 32 samples per pixel per frame, i.e. how many light paths each pixel traces every frame. More rays converge faster at a lower frame rate. Every sample is still its own short dispatch, so high settings can't create one long GPU job. Capped at 1 in safe mode and at 8 on the CPU fallback; remembered across scene switches and reloads.
- **Max Bounces slider** (1–30): limits path length. Fewer bounces is faster but loses indirect light (a 1-bounce Cornell box is ~40% darker).
- **Depth of field**: aperture (a fraction of the focus distance, so it means the same in every scene) and a logarithmic focus slider. **Click the image to focus**: the GPU reads back that pixel's accumulated primary-hit distance through a 16-byte readback, converts it from ray distance to axial depth (the thin lens focuses on a plane), and an iOS-Camera-style focus square confirms the pick.
- **Stop At** (render-to-target): accumulate exactly N samples per pixel (64 to 4096), then stop tracing; the HUD turns green with a ✓.
- **Shareable links**: *Copy Link* encodes scene, environment, resolution, sampling settings and the exact camera pose in the URL; opening it restores the view.
- **Automatic resolution** (`autoscale.js`, the default): while something moves, the view renders as many pixels as the GPU manages at 60 fps, from measured GPU time; about a second after everything stops it sharpens again. In a 2560×1440 window on an RX 9070 XT (headless Chrome, 60 Hz), motion went from 6 → 55 fps in the Breakfast Room, 12 → 60 in the Living Room, 16 → 60 in the Fireplace Room and 26–52 → 60 in the other scenes that were below 60. *Full Window* in the Render tab turns it off.
- **Direction-ordered BVH**: the threaded BVH is stored six times, once per main ray direction, nearer child first; each ray only picks where to start, so the traversal loop is unchanged. Time per sample (native, threaded, 1280×720) fell 42% in Lost Empire, 35% in Sports Car, 21% in the Breakfast Room and 10–16% in the others, together with loading only the half of a node that is needed. The denoised view also ends very long paths sooner (still unbiased), which saves another 16% in the Breakfast Room.
- **Everything is downloaded ahead**: all scenes and environments (44 MB) are fetched in the background, the tour's first, and kept in the browser's cache, so switching needs no network and a second visit downloads nothing. Skipped when the browser asks to save data. Scenes share one compiled shader, which makes opening one for the first time 2–3× faster.
- **Trees built ahead of time** (`bake_bvh` in `src/rtscene.rs`): the site build computes each scene's BVH and ships its shape, one byte per node, with the triangles in leaf order. The browser only fills in the boxes. With unpacking by the browser's own zlib and fewer copies on the way to the GPU, opening a scene went from 637 → 116 ms (Dragon), 652 → 138 ms (Breakfast Room) and 1472 → 306 ms (Living Room); changing the HDR lighting swaps only the environment, 645 → 12 ms.
- **Parallel loading (native)**: OBJ parsing, texture decoding and scene assembly use all cores, and the BVH builder keeps primitives contiguous (same tree, 2–3× sooner). Load plus BVH, Ryzen 9 5900XT: Lost Empire 2.84 → 0.55 s, Sponza 1.42 → 0.28 s, 871k-triangle Dragon 1.09 → 0.43 s, with bit-identical images.
- **Versioned files**: scripts, styles and data carry a content hash in their URL, so a browser can't combine a new page with an old cached stylesheet.
- **Resolution up to 4K**: a *Resolution* picker also offers *Full Window*, which renders at the viewport size in device pixels (sharp on HiDPI, with a 25–200% render-scale slider, capped at 3840 wide), or fixed presets from 640×360 to 3840×2160, plus a *Fullscreen* button. Presets are checked against the device's real limits: the accumulation buffer needs 48 bytes per pixel, so `maxStorageBufferBindingSize / 48` pixels. Presets that don't fit are greyed out, and the CPU fallback is capped at 1080p. The choice is remembered (`?res=1920x1080` also works). In headless Chrome on the RX 9070 XT, the glass bunny accumulates at 60 fps up to 4K.
- **GPU watchdog safety (Windows TDR)**: Windows resets the GPU driver if one piece of GPU work runs for more than ~2 s, and browsers then block WebGPU for the site until restarted. The viewer avoids this and recovers if it happens anyway:
  - Every sample is its **own short dispatch** (per-dispatch `sample_offset` is copied into the uniform buffer between passes), so no single dispatch grows with samples-per-frame.
  - Frames above ~1M pixels are split into **horizontal bands** (a `row_offset` uniform copied per dispatch), so even a 4K sample is a series of short dispatches. Per-pixel RNG depends only on (pixel, sample), so banded renders are bit-identical to unbanded ones (tested).
  - The `FramePacer` only raises samples-per-frame on **real GPU timings**. Zeroed timestamps and browser frame intervals (which don't wait for the GPU) keep it at 1 spp. The web build caps it at 4.
  - **Backpressure**: at most 2 frames in flight (tracked with `Queue::on_submitted_work_done`); slower GPUs skip frames instead of queueing work.
  - The traversal stack is sized from the BVH's actual depth, and every push is bounds-checked.
  - **Chrome + D3D12 + AMD RDNA4 hang, root-caused with the diagnostics page**: on an RX 9070 (driver 26.1.1), every step that traversed the BVH hung (`DXGI_ERROR_DEVICE_HUNG`). That included primary rays alone at 320×180. Full multi-bounce MIS path tracing with brute-force intersection ran fine. The same shader ran fine in Firefox (also D3D12, different shader compiler) and in Chrome on Vulkan. So the problem is in Chrome's D3D12 compilation of the stack traversal (per-thread arrays and a nested pop loop), not in the renderer logic. The fix is two alternative traversals selected when the shader is built (`--gpu-traversal`, `?traversal=` on the web):
    - **flat**: same near-child-first order, one `u32` stack and a single loop. **Native default.**
    - **threaded**: a stackless skip-pointer BVH. Each depth-first entry stores its box, a leaf reference and a "miss" index, so traversal is one loop over a strictly increasing index with no arrays and guaranteed termination. **Web default.**

    Both render pixel-identical images to the original (tested on GPU, plus a CPU test that the skip-pointer list reaches exactly the leaves a recursive descent reaches). On RX 9070 XT/Vulkan both are also faster:

    | Mrays/s | stack (original) | flat | threaded |
    |---|---:|---:|---:|
    | demo 1080p | 3112 | 3408 | **3458** |
    | cornell-mesh | 2265 | 2368 | **2471** |
    | bunny (144k tris) | 507 | 538 | **568** |
    | dragon (871k tris) | 662 | **699** | 606 |
    | Sponza (262k tris) | 304 | 362 | **384** |

    Threaded doubles BVH memory and loses near-child-first ordering on huge meshes, so native builds use flat. Real-time viewer at 720p, 1 spp + denoiser: Sponza 41 → 49 fps, dragon 178 → 190 fps. Other performance tables in this README were measured with the original stack traversal.
  - **Barrier-free kernel**: ray counting (for Mrays/s) used to reduce per workgroup with two `workgroupBarrier()`s placed after the long, divergent traversal loops. On an AMD RX 9070 under Chrome's D3D12 backend this hung the GPU (`DXGI_ERROR_DEVICE_HUNG`) even at 1 spp with 1 bounce, while display and denoiser passes ran fine. The kernel now uses one global atomic per invocation and has no barriers or workgroup memory, with the same measured throughput. A unit test keeps it that way, and the old variant stays available to the diagnostics page to confirm the cause.
  - **Loop watchdog**: a correct traversal visits each BVH node at most once, so every traversal loop is capped at `NODE_COUNT` iterations (compiled into the shader). Corrupt data or a backend miscompile can no longer spin until the driver resets. Cost: ~0.6% throughput.
  - **GPU diagnostics page** ([`diag.html`](https://aryasheth100.github.io/raytracer-rs/diag.html)): runs each GPU stage in isolation (display, denoiser, path tracer with spheres/area lights/HDRI/triangles/big mesh, full size). It saves progress before each step, so after a driver reset and a browser restart it records the step that hung and continues. It ends with a copyable report.
  - **Device loss** is detected (`set_device_lost_callback`), and readbacks fail gracefully instead of panicking.
  - **No crash loops**: a GPU hang can freeze the whole browser, which may then restore or reload the tab. After a device loss the page therefore starts on the **CPU** (a flag in `localStorage` survives browser restarts) and only retries WebGPU in **safe mode** (half resolution, 1 spp/frame) after a click on *Try WebGPU*. That permission is single-use and is cleared before any GPU work. The diagnostics page likewise never runs a step without a click.

### Headless Chrome WebGPU vs. Native (`1280×720`, RX 9070 XT)

Measured on **AMD Radeon RX 9070 XT (Vulkan RADV)** at `1280×720` with adaptive `spp/frame` (`FramePacer` targeting 60 fps):

| Scene | Native headless (`view --headless`) | Headless Chrome WebGPU | Native vs. Chrome |
|---|---:|---:|---:|
| `demo` (144 spheres) | **3189.3 Mrays/s** (86.4 fps) | **1822.9 Mrays/s** (60.0 fps) | 1.75× |
| `cornell` (8 spheres) | **4408.9 Mrays/s** (74.1 fps) | **2294.5 Mrays/s** (60.0 fps) | 1.92× |
| `cornell-mesh` (32 tris) | **2228.7 Mrays/s** (73.1 fps) | **1315.1 Mrays/s** (60.1 fps) | 1.69× |
| `materials` (HDRI) | **3657.5 Mrays/s** (95.0 fps) | **2885.3 Mrays/s** (60.0 fps) | 1.27× |
| `bunny` (144k tris, glass + HDRI) | **369.6 Mrays/s** (120.3 fps) | **189.2 Mrays/s** (59.9 fps) | 1.95× |

In `--disable-features=WebGPU` fallback mode on the 32-core Ryzen 9 5900XT (`948×533`, 32 WASM Web Workers), the CPU path tracer reaches **49.2 Mrays/s** (`32.5 fps`) on `demo` and **62.5 Mrays/s** (`14.9 fps`) on `cornell`.

### Building & serving locally

```bash
# Prerequisites: wasm32 target + wasm-bindgen-cli matching Cargo.lock
rustup target add wasm32-unknown-unknown
cargo install --locked wasm-bindgen-cli --version 0.2.130

# Build web/dist/ (also fetches bunny.zip if assets/bunny/bunny.obj is absent)
./scripts/build_web.sh

# Serve locally and open http://127.0.0.1:8080/ (add ?backend=cpu to test workers)
python3 -m http.server 8080 --directory web/dist
```

### GitHub Pages deployment

[`.github/workflows/pages.yml`](.github/workflows/pages.yml) runs `./scripts/build_web.sh` on every push to `main` and deploys `web/dist/` using `actions/deploy-pages`. A separate workflow [`.github/workflows/ci.yml`](.github/workflows/ci.yml) runs `cargo test --release`, `cargo test --release --features gpu` (GPU tests skip cleanly without an adapter), and `cargo clippy` across default, `gpu`, and `wasm32` targets.

> **Repository setup note**: GitHub Pages must be enabled once by the repository admin under **Settings → Pages → Source: GitHub Actions** for `https://aryasheth100.github.io/raytracer-rs/` to go live. Until then, `pages.yml` still builds the site on every push (so the web build stays tested) but skips the deploy job with a notice instead of failing.

## The interactive demo (`web/www`, `physics.rs`, `sky.rs`, `paths.rs`, `viewer/interact.rs`)

Opening the [live demo](https://aryasheth100.github.io/raytracer-rs/) starts a guided tour; any input takes over. These need WebGPU (the CPU fallback shows still scenes):

- **Grab and throw.** Every ball can be dragged and thrown, and <kbd>B</kbd> throws a new one into any scene, including the 270k-triangle Breakfast Room, where it bounces off the actual furniture. Spheres live in a small second BVH appended to the depth-first list of the static threaded BVH and rebuilt every frame, so the cost of moving things does not depend on the mesh and the traversal shader is unchanged. Images are identical to one BVH over everything (RMSE 0 on five scenes), at 95–97% of its throughput. The physics (sequential impulses, collision against the path tracer's own triangle BVH, sleeping) is about 300 lines without dependencies.
- **Movable meshes** (`props.rs`, `rigid.rs`, `shapes.rs`). The cubes, the ring and the knot in the playground are triangle meshes with real rigid-body physics: mass, inertia tensor, friction, stacking and sleeping. A mesh collides as a cluster of spheres, so it uses the same contact tests as the balls. For rendering, each keeps its BVH in its own coordinates; when it moves, only its triangles and boxes are uploaded into a reserved part of the GPU's tree, so the traversal shader is the same as for static scenes. The denoiser follows the full motion, rotation included. A moved prop renders exactly like a scene built with it in that place (`moved_props_match_a_fresh_scene`).
- **Clean while moving.** The temporal denoiser gets per-sphere motion vectors, and moving scenes draw a new random sequence every frame. (Restarting the same sequence left the same noise in place however many frames were averaged.) While the denoiser is on, rare bright bounces are capped; with it off the image is unbiased.
- **Edit anything.** Click an object to make it matte, metal, glass or a lamp, with live colour, roughness and brightness. Mesh surfaces can't become lamps.
- **Time of day.** A sky computed from Rayleigh, Mie and ozone scattering (`sky.rs`) with an importance-sampled sun; the slider goes from sunrise to dusk. Multiple scattering is approximated and brightness is partly adapted, as a camera would.
- **How it works.** *Show Light Paths* draws the paths of a clicked pixel in 3D, with the shadow rays that reached a light, recorded with the renderer's own sampling code. *Compare* puts raw samples next to the denoised image, or direct light next to many bounces.

## Volumetrics: fog, light shafts and tinted glass (`scene.rs` `Fog`, `pathtracer.wgsl`)

![Sun shafts through fog in Crytek Sponza](docs/fog_sponza.jpg)

*`--scene-file scenes/sponza.json --fog 2.5 --fog-g 0.45` on the GPU (1280×720, 1024 spp, denoised).*

A homogeneous **participating medium** confined to a box (by default the bounds of the scene's triangles and of spheres under 100 units, so giant ground/wall spheres and the distant sun don't inflate it; infinite fog would also block all sky light). Same algorithm on CPU and GPU:

- **Free-flight sampling.** Along each ray segment inside the box a scattering distance is drawn from σt·e^(−σt·t). With this analog sampling, passing through unscattered has weight 1 and a scattering event has weight σs/σt (the fog albedo).
- **Henyey–Greenstein phase function** with exact inverse-CDF sampling (`g` controls forward scattering).
- **Next-event estimation from inside the medium**: one light sample and one environment sample, weighted by the phase function and the shadow ray's **transmittance**, combined with phase sampling by MIS. Surface NEE shadow rays are attenuated by transmittance too. This is what makes visible **light shafts**.
- **Controls:** `--fog τ` (optical depth across the fog box, so it means the same at any scene scale), `--fog-g g`, `--fog-albedo a`; in the web demo an *Atmosphere* group with Fog and Anisotropy sliders (also in share links). ReSTIR is bypassed while fog is on (its reservoirs don't model transmittance). The fog code is a compile-time specialisation (`HAS_FOG`): with fog off the shader contains no medium code (a runtime-disabled branch alone cost 4–9% throughput from register pressure), and the fog variant is compiled on first use.
- **Tests:** box overlap and Beer–Lambert transmittance; HG normalisation, sampled pdf = phase value and mean cosine = g; a **medium white furnace** (albedo-1 fog under uniform light stays at 1 for every integrator, CPU and GPU); absorbing fog in front of an emitter matches Le·e^(−σt·d); CPU/GPU statistical parity on a foggy Cornell box (mean difference ≤ 3·10⁻⁴, ray counts within 0.01%).

### Per-object media: tinted glass

![Stanford dragon in amber glass: thin parts pale, thick parts deep red](docs/glass_dragon.jpg)

*`--scene-file scenes/glass_dragon.json` on the GPU (1600×900, 8192 spp, 63 s): one material, `"absorption": [1.5, 7.0, 16.0]`.*

Glass can contain an **absorbing medium**: `Dielectric { absorption: σa }` (RGB, per unit length; JSON `"absorption": [r, g, b]`; glTF `KHR_materials_volume` attenuation colour/distance, checked on Khronos' *DragonAttenuation* sample). The path tracks which glass interior it is in: refraction through a front face enters the medium and through a back face leaves it, and every segment inside is attenuated by exp(−σa·d) (Beer–Lambert). Colour therefore depends on **thickness**, unlike a surface tint: the dragon's thin claws and horns are pale amber and its thick body is deep red. This works for spheres and triangle meshes, smooth and rough glass, CPU and GPU, RGB and spectral mode (σa is upsampled to a spectrum like other colours). `Material` stays 40 bytes (dispersion and σa are stored as f32). Tests: index-matched glass (ior 1, so no refraction) gives exactly Le·e^(−σa·2r) in RGB, and in spectral mode matches the integral of e^(−σa(λ)·2r) over wavelength within 2%; thick glass is more saturated than thin glass; CPU/GPU parity on spheres and a triangle box, smooth and rough, in RGB and spectral mode (mean differences ≤ 4·10⁻⁴). Scattering inside objects (subsurface) is not implemented; scattering media are the fog box above.

## Spectral rendering and dispersion (`spectral.rs`, `pathtracer.wgsl`)

![SF11 flint-glass prism and ball splitting white light strips into spectra](docs/dispersion.jpg)

*`--scene prism` on the GPU (1600×900, 16384 spp, no denoiser, 40 s). Through the prism each white strip spreads into a full spectrum; the ball shows coloured fringes.*

Glass can be **dispersive**: `Dielectric { ior, roughness, dispersion }` uses Cauchy's law n(λ) = ior + B·(1/λ² − 1/λ_d²), with `ior` at the sodium d-line. The showcase uses SF11 flint (n_d = 1.785, B = 0.016 µm², giving n_F − n_C ≈ 0.0305 like the real glass). In JSON scenes it's `"dispersion": 0.016`, or real catalogue data as `"sellmeier": {"b": [B1, B2, B3], "c": [C1, C2, C3]}`, which is least-squares fitted to the two-term Cauchy form (N-BK7: fit error < 3·10⁻⁴ over 400–700 nm). glTF's `KHR_materials_dispersion` (Abbe number) is converted the same way. Light of different wavelengths then takes different paths, which an RGB renderer can't represent, so these scenes render **spectrally**:

- **Hero-wavelength sampling** (Wilkie et al. 2014) with 3 wavelengths per path: a hero λ₀ from pbrt-v4's visible-light distribution and two companions at rotated positions. The three spectral values travel in the same slots as RGB, so NEE, MIS, fog and Russian roulette are shared unchanged. At a dispersive surface the companions are dropped and the hero continues with weight 3, which keeps the estimate unbiased.
- **RGB → spectrum**: Smits' (1999) seven-basis upsampling for albedos, emission (scaled), environment and fog. **Spectrum → RGB**: CIE 1931 matching functions (Wyman et al. 2013 analytic fit) and the sRGB matrix, white-balanced so a flat spectrum is exactly RGB white (white lights stay white).
- **Automatic**: on only when the scene contains dispersive glass. Override with `--spectral on|off|auto`; `off` renders the same glass without colour. All other scenes keep the RGB path, which compiles the spectral code out (CPU const generic, GPU `const SPECTRAL`), so measured throughput is unchanged. The web demo has the scene as *Prism — spectral dispersion*.
- **Tests:** the CIE fit (∫ȳ within 1% of 106.86 nm, equal-energy white), the wavelength pdf (normalised, matches its inverse CDF), RGB → spectrum → RGB round trip (greys < 0.1%, typical colours < 2%, pure primaries < 4%), unbiasedness of the hero estimator, Cauchy ordering and BK7's n_F − n_C, a spectral white furnace, spectral vs RGB on the Cornell box (no dispersion: means within 4%), dispersion creates colour while the same glass without it stays grey, and CPU/GPU parity on the prism and on a spectral Cornell box (mean differences ≤ 3.5·10⁻⁴).
- **Limits:** caustics from small lights through glass converge slowly in a unidirectional path tracer, so the showcase lights the glass with large emissive strips. Smits' basis can't reproduce the most saturated colours exactly (the up-to-4% primary error above).

## ReSTIR DI (`src/gpu/restir.rs`, `src/restir.rs`)

Spatiotemporal reservoir resampling (Bitterli et al. 2020) for **direct lighting at the primary hit** (`--restir on`, the `L` key in the viewer, and the *ReSTIR* switch in the web demo; **off by default**). Indirect bounces and the environment map keep the existing NEE + MIS.

- **Initial candidates:** streaming RIS over 32 light samples drawn from the power-proportional light distribution; target function = unshadowed contribution (BSDF × Le × G).
- **Temporal reuse:** the previous frame's reservoir, found with the temporal-denoising reprojection (depth / normal / mesh-id disocclusion tests), with M capped; combined with Talbot MIS.
- **Spatial reuse:** k = 4 neighbours with normal/depth similarity, combined with pairwise MIS. One shadow ray for the final sample.
- **Correctness:** CPU and GPU implementations; unit tests show the streaming-RIS selection probabilities and the Talbot / pairwise / 1/Z combinations are unbiased (Monte Carlo), and ReSTIR converges to the MIS result on `cornell-mesh` and the new `many-lights` scene. Verified independently at 4096 spp on `many-lights`: per-channel mean difference ≤ 1.5·10⁻⁴ (no bias), with the remaining difference shrinking like 1/√N.
- **New scene:** `--scene many-lights` (also in the web picker): a pillared hall lit by hundreds of small coloured spheres and quads.

![MIS vs ReSTIR vs reference](docs/restir_compare.jpg)

*Left to right: MIS, ReSTIR, high-spp reference on `many-lights`.*

**Measured honestly** (RX 9070 XT, `many-lights`, 640×360, interactive viewer at 1 spp/frame with a still camera, error on lit surfaces only, i.e. excluding visible emitters, vs an 8192-spp reference):

| Samples per pixel | MIS relMSE | ReSTIR relMSE |
|---:|---:|---:|
| 1 | 7.55 | **4.23** |
| 4 | 1.77 | **1.00** |
| 16 | 0.45 | **0.24** |

ReSTIR **roughly halves the error per sample**, but its extra passes (G-buffer, temporal and spatial reuse, an extra shadow ray) make a frame about **2× more expensive** (5.4 vs 2.7 ms at 4 spp). Reducing the candidate count from 32 to 8 barely changes the cost, so the overhead is in the fixed passes. **At equal time it currently breaks even with MIS on this GPU** (e.g. ReSTIR 16 spp relMSE 0.24 vs MIS 32 spp 0.23), and in the offline accumulator, where correlated reused samples matter more, MIS wins (equal-time RMSE 0.105 MIS vs 0.148 ReSTIR on `many-lights`). That is why it is off by default. Fusing the ReSTIR passes and reusing visibility are the next steps to make it pay off.

## Validation

Both CPU and GPU backends are validated in **linear HDR space** (`.pfm`, 32-bit float per channel) against **Mitsuba 3** (`3.9.1`, `scalar_rgb` variant).

### Methodology

- **Single source of truth (`--export-scene`)**: Scenes are exported directly from `raytracer-rs` to JSON (`--export-scene scene.json`) and loaded by [`validation/mitsuba_scenes.py`](validation/mitsuba_scenes.py), ensuring identical camera parameters (pinhole, vertical FOV), sphere geometry, materials, and environment paths.
- **Exact BSDF & integrator mapping**:
  - `Lambertian` → Mitsuba `diffuse`, `Emissive` → `area` emitter on a black `diffuse` sphere (so the light does not reflect bounce rays), `Dielectric` → `dielectric` (`roughness < 1e-3`) or GGX `roughdielectric` ($\alpha = \text{roughness}^2$).
  - `Metal` → Mitsuba `principled` (`metallic = 1.0`, `specular = 0.5`, `base_color = albedo`, `roughness = r`), which uses $\alpha = r^2$ and Schlick Fresnel ($F_0 = \text{albedo}$) matching our `Material::Metal`. (Unlike Mitsuba's `roughconductor`, `principled` matches our Schlick Fresnel.)
  - Environment map → Mitsuba `envmap` with `to_world` rotated $-90^\circ$ around $+Y$ (our `EnvMap` places $u = 0$ at $+X$ via $\text{atan2}(z, x)$, whereas Mitsuba places $u = 0$ at $-Z$).
  - Path depth & RR → Mitsuba `path` integrator with `max_depth = depth + 1` (Mitsuba `max_depth = 1` evaluates only direct emission on primary hits, whereas our `depth = 1` includes primary misses and NEE) and `rr_depth = 1000` (Russian roulette disabled in the reference; our RR is unbiased).
- **Bug found & fixed during validation**: `render_cpu` and `pathtracer.wgsl` originally divided jittered sub-pixel coordinates `(i + rand)` and `(h - 1 - j + rand)` by `(w - 1, h - 1)` instead of `(w, h)`. That shifted and stretched pixel centers by ~0.5–1 px relative to standard `[0, 1)` box-filter sampling, causing high-contrast edge rings (RMSE `1.66` on `cornell-diffuse` at 512 spp). Fixing the divisor to `(w, h)` on both CPU and GPU (with a symmetry regression test) reduced `cornell-diffuse` RMSE by **15×** (`1.66 → 0.11` at 512 spp) and `diffuse-env` RMSE by **3.6×** (`0.032 → 0.009`).
- **Remaining convention difference**: Mitsuba uses separable Smith masking-shadowing $G_1(w_o)G_1(w_i)$ in `principled` and `roughdielectric`, whereas our BSDF uses height-correlated Smith $G_2(w_o, w_i) = (1 + \Lambda(w_o) + \Lambda(w_i))^{-1}$. At grazing angles on high-roughness spheres (`materials`), $G_2$ predicts slightly higher reflectance than $G_1 G_1$, visible as a faint rim in the `materials` error heatmap.

### Mitsuba 3 comparison (320×180, linear PFM)

Measured on **AMD Ryzen 9 5900XT (32 threads)** and **AMD Radeon RX 9070 XT (Vulkan RADV)**:

| Scene | SPP | Backend | Linear RMSE | NRMSE | relMSE ($\epsilon = 10^{-3}$) | Mean bias (R, G, B) |
|---|---:|---|---:|---:|---:|---:|
| `diffuse-env` (HDRI) | 4096 | CPU | 0.00319 | 0.52% | 0.00013 | (-0.00021, +0.00006, +0.00031) |
| `diffuse-env` (HDRI) | 4096 | GPU | 0.00353 | 0.58% | 0.00017 | (-0.00026, +0.00009, +0.00040) |
| `cornell-diffuse` | 2048 | CPU | 0.04061 | 5.23% | 0.00420 | (-0.00038, -0.00022, -0.00018) |
| `cornell-diffuse` | 2048 | GPU | 0.04319 | 5.56% | 0.00414 | (-0.00026, -0.00022, -0.00016) |
| `cornell-mesh` | 2048 | CPU | 0.00614 | 9.09% | 0.00027 | (+0.00006, +0.00005, +0.00002) |
| `cornell-mesh` | 2048 | GPU | 0.00710 | 10.50% | 0.00027 | (+0.00000, -0.00000, +0.00000) |
| `cornell` (metal + glass) | 2048 | CPU | 0.05504 | 6.98% | 0.00824 | (-0.00033, -0.00029, -0.00027) |
| `cornell` (metal + glass) | 2048 | GPU | 0.05063 | 6.42% | 0.00829 | (-0.00001, -0.00015, -0.00011) |
| `materials` (HDRI) | 4096 | CPU | 0.03469 | 11.45% | 0.00261 | (-0.00015, +0.00014, +0.00027) |
| `materials` (HDRI) | 4096 | GPU | 0.02570 | 8.48% | 0.00308 | (+0.00015, +0.00019, +0.00030) |

Per-channel mean bias is within **0.08%** across all four scenes on both CPU and GPU.

![Diffuse sphere HDRI validation heatmap](docs/heatmap_diffuse_env.jpg)
![Cornell diffuse validation heatmap](docs/heatmap_cornell_diffuse.jpg)
![Cornell full validation heatmap](docs/heatmap_cornell.jpg)
![Materials HDRI validation heatmap](docs/heatmap_materials.jpg)

### Monte Carlo convergence analysis

[`validation/convergence.py`](validation/convergence.py) renders `cornell` (320×180, GPU RX 9070 XT) with `naive`, `nee`, and `mis` from `1` to `1024` spp and measures linear RMSE against both a `32,768`-spp `mis` self-reference and the `2,048`-spp Mitsuba reference:

![Monte Carlo convergence plot](docs/convergence.png)

| Integrator | Slope (RMSE vs spp, self ref) | Slope (RMSE vs spp, Mitsuba 1–128 spp) | Slope (RMSE vs GPU time) | RMSE @ 1024 spp |
|---|---:|---:|---:|---:|
| `naive` | **-0.4952** | -0.4914 | -0.6709 | 0.15608 |
| `nee` | **-0.5049** | -0.5036 | -0.6560 | 0.05465 |
| `mis` | **-0.5058** | -0.5051 | -0.6539 | **0.05459** |

All three integrators closely follow the theoretical Monte Carlo $O(N^{-1/2})$ slope (`-0.50`), with `mis` achieving **2.86× lower RMSE** than `naive` at equal spp (and ~2.15× lower RMSE at ~0.15–0.16 s equal GPU time in that pre-optimization sweep: `0.0726` at 512 spp in `0.152 s` vs `0.1561` at 1024 spp in `0.161 s`). The GPU time slope is slightly steeper than `-0.50` because low-spp dispatches (`1–4` spp) include ~0.8 ms of fixed command-submission latency and boost clocks ramp up on longer runs.

### Reproducing validation & convergence

```bash
# 1. Create Python venv outside the repo and install Mitsuba 3 + plotting deps
python3 -m venv /tmp/rt-mitsuba-venv
/tmp/rt-mitsuba-venv/bin/pip install mitsuba numpy matplotlib pillow

# 2. Build with GPU support
cargo build --release --features gpu
mkdir -p validation/out

# 3. Export scene JSON, render CPU + GPU + Mitsuba PFMs, and compare (example: cornell)
./target/release/raytracer-rs --scene cornell --width 320 --samples 2048 --export-scene validation/out/cornell.json
./target/release/raytracer-rs --scene cornell --width 320 --samples 2048 --backend cpu --out validation/out/cornell_cpu.pfm
./target/release/raytracer-rs --scene cornell --width 320 --samples 2048 --backend gpu --out validation/out/cornell_gpu.pfm
/tmp/rt-mitsuba-venv/bin/python validation/mitsuba_scenes.py --scene-json validation/out/cornell.json --samples 2048 --out validation/out/cornell_mi.pfm
/tmp/rt-mitsuba-venv/bin/python validation/compare.py --ref validation/out/cornell_mi.pfm --test cpu=validation/out/cornell_cpu.pfm gpu=validation/out/cornell_gpu.pfm --heatmap-dir validation/out --prefix cornell

# For HDRI scenes (diffuse-env, materials), pass --env assets/venice_sunset_1k.hdr (4096 spp)
# 4. Run convergence sweep and regenerate docs/convergence.png
/tmp/rt-mitsuba-venv/bin/python validation/convergence.py
```

## Project layout

```
src/lib.rs              # Library root exposing CPU core, GPU backend, and viewer core for CLI & wasm32
src/main.rs             # CLI (render, `view` subcommand, --width/--height/--aspect, --bench, --compare), backend dispatch
src/scene.rs            # camera, built-in scenes, byte-based & file JSON scene loaders, OBJ export, NEE/MIS + AOVs
src/rtscene.rs          # zero-dependency compact binary .rtscene (RTS1) bundle loader (zlib payload + PNGs + SoA meshes)
src/obj.rs              # zero-dependency Wavefront .obj + .mtl parser (incl. map_d opacity masks) & RTM1 binary mesh loader
src/image.rs            # zero-dependency PNG/PPM/TGA decoders, PPM/PFM writers/parsers, ACES+sRGB tonemapper, bilinear sampling
src/json.rs             # zero-dependency JSON parser for --scene-file and viewer camera scripts
src/denoise.rs          # zero-dependency multithreaded CPU À-trous wavelet denoiser & AOV buffers
src/bsdf.rs             # BSDF interface, GGX microfacet (Heitz VNDF, Smith G2, Walter 2007)
src/hdr.rs              # zero-dependency Radiance .hdr loader & 2D CDF env-map importance sampling
src/bvh.rs              # AABB, parallel binned SAH BVH2 over spheres+triangles, collapsed SoA BVH4 + SSE/scalar 4-box test
src/vec3.rs             # vector math, reflect/refract
src/rng.rs              # xorshift64* PRNG + sampling helpers
src/gpu/mod.rs          # wgpu GpuRenderer (from_device, non-blocking encode_samples/encode_reset/resize, BVH2/BLAS+TLAS/texture-atlas/env-CDF)
src/gpu/pathtracer.wgsl # WGSL compute path tracer (8x4 wave32, Woop triangles, alpha cutouts, GGX VNDF, NEE+MIS, AOVs)
src/gpu/traversal_sw.wgsl # WGSL software BVH2 traversal specializations (stack, flat, threaded)
src/gpu/traversal_hwrt.wgsl # WGSL experimental ray-query traversal specialization (native hardware RT)
src/gpu/denoise.rs      # reusable wgpu GpuDenoiser callable directly on GpuRenderer's accumulation buffer
src/gpu/denoise.wgsl    # WGSL compute À-trous denoiser (demodulate, 3x3 variance prefilter, 5-pass À-trous, remodulate)
src/gpu/temporal.rs     # reusable wgpu GpuTemporal SVGF-style reprojection + EMA accumulation + reprojection unit tests
src/gpu/temporal.wgsl   # WGSL compute temporal passes (seed_history, reproject_temporal, transition_still)
src/viewer/             # interactive viewer: camera controller, frame pacer, display.rs/wgsl tonemap pass, ViewerApp, headless & winit hosts
web/                    # wasm-bindgen + WebGPU browser demo (WebGpuViewer + multi-worker CPU fallback + HTML/CSS/JS UI)
scenes/                 # JSON scene files (breakfast_room, fireplace_room, living_room, lost_empire, sportsCar, mori_knob, bunny, dragon, sponza)
validation/mitsuba_scenes.py # Mitsuba 3 (scalar_rgb) scene builder from --export-scene JSON (spheres + OBJ meshes)
validation/compare.py   # linear PFM RMSE / NRMSE / relMSE / SSIM / bias & false-color error heatmaps
validation/convergence.py # naive/nee/mis log-log convergence sweep & docs/convergence.png
validation/eval_denoise.py # 1/4/16/64 spp denoising eval, equal-quality speedup, 1280x720 timings & docs/denoise_comparison.jpg
assets/                 # CC0 Poly Haven 1k HDRI (venice_sunset_1k.hdr); downloaded OBJ/PNG/HDR assets ignored by git
scripts/fetch_assets.sh # downloads all showcase scenes + Poly Haven HDRIs into assets/ and converts JPG textures for native loading
scripts/obj_to_rtmesh.py # converts Wavefront .obj to compact binary RTM1 mesh (loads faster than OBJ)
scripts/build_web_scenes.py # downloads missing assets with retries and packs compact .rtscene (RTS1) web bundles + manifest.json
scripts/build_web.sh    # builds raytracer-web wasm + bindings + .rtscene bundles into web/dist/ and reports sizes
scripts/bench_scaling.sh # thread-scaling benchmark (1..32 threads, markdown table)
```

## Ideas for next steps

- Instancing / two-level BVH (BLAS/TLAS) for instanced meshes and fast dynamic transforms
- Optional `oidn` feature flag integrating Intel Open Image Denoise alongside the built-in À-trous denoiser
- Make ReSTIR DI pay off at equal time (fuse its passes, reuse visibility) and extend it to ReSTIR GI
- Caustics through glass from small lights: bidirectional path tracing or path guiding
- Scattering inside objects (subsurface) and nested media; heterogeneous (grid) volumes
- BLAS compaction (`Blas::prepare_compaction_async` / `Queue::compact_blas`) and dynamic TLAS instance transforms alongside `ray_query` / Vulkan RT pipelines
