# raytracer-rs

A multithreaded **path tracer** in Rust with **zero dependencies**. It simulates light bouncing around a scene to render photorealistic images, with soft shadows, reflections, glass refraction, emissive lights and depth of field.

![Render](docs/render.jpg)

*Rendered at 640×360 with 200 samples per pixel in 0.44 s on 32 threads (AMD Ryzen 9 5900XT, 16 cores / 32 threads).*

## Features

- Iterative Monte Carlo path tracing with a proper **BSDF interface**, **next-event estimation (NEE)**, **multiple importance sampling (MIS)**, and **unbiased Russian roulette**
- **Spheres + triangle meshes** in a single unified SAH BVH (BVH2 / 4-wide SIMD BVH4 on CPU, flattened BVH2 on GPU), using **Woop, Benthin & Wald (2013)** watertight ray/triangle intersection, smooth barycentric normals with silhouette-bend and light-leak guards, and **Wächter & Binder (RTG Ch. 6)** self-intersection offsets
- Zero-dependency **Wavefront `.obj` + `.mtl`** parser, **PNG (zlib/DEFLATE) + PPM + TGA** texture decoder with bilinear `REPEAT` sampling (packed into a hardware `Rgba8UnormSrgb` 2D atlas on GPU within WebGPU's 8-storage-buffer limit), and JSON `--scene-file` loader
- Materials: **matte** (Lambertian), **GGX rough conductor** (metal with Schlick Fresnel), **GGX rough dielectric** (Walter et al. 2007), and **emissive** sphere & triangle area lights — all using **Heitz (2018) VNDF** sampling and Smith height-correlated $G_2$, degenerating to exact delta mirror/glass at roughness 0
- Zero-dependency **Radiance `.hdr` (RGBE + RLE)** environment map loader with 2D piecewise-constant (marginal + conditional CDF) importance sampling participating in MIS (`assets/venice_sunset_1k.hdr` from Poly Haven, CC0)
- Thin-lens camera with **depth of field** and anti-aliasing via random sub-pixel sampling
- **4-wide SIMD bounding volume hierarchy (BVH4)** collapsed from a parallelized binary SAH tree (`std::thread::scope`), with SoA `f32` child boxes and `x86_64` SSE intrinsics (plus a portable scalar fallback): renders a 10,000-sphere scene **178× faster** than brute force
- **Parallel rendering** across all CPU cores using scoped threads and an atomic work queue, plus an optional **`wgpu` GPU compute backend** (`--features gpu --backend gpu`) reaching **2.76 Grays/s** on an AMD RX 9070 XT
- **Zero-dependency À-trous wavelet denoiser** (`--denoise atrous`) on both CPU (multithreaded) and GPU (`GpuDenoiser` WGSL compute, reusable on `GpuRenderer`'s accumulation buffer), guided by first-hit **AOVs** (`--aov-out prefix`: albedo, world-space normal, linear depth, and Welford per-pixel luminance variance) with albedo demodulation and optional firefly suppression (`--firefly-suppress`)
- Hand-written vector math and PRNG (xorshift64\* on CPU, PCG hash on GPU)
- 54 default unit tests (66 with `--features gpu`) covering intersection math, watertightness on shared edges/vertices, OBJ/MTL & PNG/PPM/TGA decoding, bilinear texture sampling, Snell's law, the RNG, GGX VNDF integration & reciprocity, white furnace energy conservation (`naive`/`nee`/`mis`), sphere cone, triangle area light & HDR CDF sampling, BVH2/BVH4/flattened GPU BVH (spheres + triangles) against brute force, SIMD vs scalar box tests, PPM/PFM comparison, scene JSON export, sub-pixel UV symmetry, À-trous edge preservation/identity/zero-variance tests, AOV sanity + specular chain tests, and CPU-vs-GPU statistical & denoiser numerical equivalence across `demo`, `field`, `cornell`, `cornell-diffuse`, `cornell-mesh`, `materials`, `diffuse-env`, and a textured mesh scene

## Usage

```bash
cargo run --release -- --width 800 --samples 100 --out render.ppm
cargo run --release -- --scene cornell-mesh --width 800 --samples 128 --out cornell_mesh.ppm
cargo run --release --features gpu -- --backend gpu --scene cornell --width 1280 --samples 2048 --out cornell.ppm
./scripts/fetch_assets.sh   # downloads Stanford Bunny, Stanford Dragon, and Crytek Sponza into assets/
cargo run --release --features gpu -- --backend gpu --scene-file scenes/bunny.json --width 1280 --samples 1024 --out bunny.ppm
cargo run --release --features gpu -- --backend gpu --scene-file scenes/sponza.json --width 1280 --samples 512 --denoise atrous --out sponza.ppm
cargo run --release --features gpu -- --backend gpu --scene materials --env assets/venice_sunset_1k.hdr --width 1280 --samples 1024 --out materials.ppm
cargo run --release --features gpu -- --backend gpu --scene cornell --width 1280 --samples 4 --denoise atrous --out cornell_denoised.ppm
cargo run --release -- --scene cornell --width 640 --samples 16 --denoise atrous --aov-out out/cornell --out out/cornell.pfm
cargo run --release -- --bench
cargo run --release --features gpu -- --bench --backend gpu
./scripts/bench_scaling.sh
cargo test --release
cargo test --release --features gpu
```

Flags: `--width` (height is 16:9), `--samples` per pixel, `--depth` (max bounces), `--out` (`.ppm` for gamma-2 8-bit PPM, or `.pfm` for linear float32 Portable Float Map), `--scene demo|field|cornell|cornell-diffuse|cornell-mesh|materials|diffuse-env`, `--scene-file path.json` (load a JSON scene placing `.obj` meshes with transforms, material overrides, spheres, camera, HDRI, and optional `sun` light), `--spheres N` (size of the `field` scene), `--integrator naive|nee|mis` (default `mis`), `--env path.hdr` (Radiance `.hdr` equirectangular environment map), `--env-intensity F` (default `1.0`), `--no-dof` (force pinhole camera), `--export-scene scene.json` (export scene/camera/materials/OBJ meshes as JSON and exit), `--accel bvh4|bvh2|none` (default `bvh4`), `--no-bvh` (alias for `--accel none`), `--threads N`, `--backend cpu|gpu` (default `cpu`; requires `--features gpu` for `gpu`), `--denoise none|atrous` (default `none`), `--aov-out prefix` (write `{prefix}_albedo.pfm`, `{prefix}_normal.pfm`, `{prefix}_depth.pfm`, `{prefix}_variance.pfm` in linear 3-channel PFM), `--firefly-suppress` (enable optional 3×3 neighbor outlier clamp at `mean_8 + 4·std_8 + 0.05` in demodulated space; or `--firefly-threshold K`), `--bench` (or `bench` subcommand — renders a fixed benchmark scene without writing an image and reports total primary + bounce rays and Mrays/s), `--compare a b` (compares two binary PPMs or two linear PFMs and prints RMSE and per-channel bias/difference). Output defaults to binary PPM (`.ppm`), or linear float32 PFM when `--out` ends with `.pfm`.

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

*10,002 spheres, 640×360 at 64 samples per pixel in 0.23 s on 32 threads (AMD Ryzen 9 5900XT).*

Tests fire 20,000 random rays (plus axis-parallel rays) at 3,000 random spheres and verify that both BVH2 and BVH4 return the exact same closest hit as brute force for every ray, and compare the `x86_64` SSE 4-box test against the scalar fallback on random, axis-parallel, and NaN inputs.

## Performance

Measured on **AMD Ryzen 9 5900XT (16 cores / 32 threads, Linux)** with `cargo build --release`:

### Acceleration structures (`--accel none | bvh2 | bvh4`, 32 threads)

| Scene | Spheres | `none` | `bvh2` | `bvh4` | `bvh4` vs `none` | `bvh4` vs `bvh2` |
|---|---:|---:|---:|---:|---:|---:|
| `demo` (640×360, 32 spp, 18.15M rays) | 144 | 303.0 ms (59.89 Mrays/s) | 106.0 ms (171.29 Mrays/s) | **74.5 ms (243.77 Mrays/s)** | **4.07×** | **1.42×** |
| `field` (640×360, 16 spp, 10.24M rays) | 10,002 | 11.02 s (0.93 Mrays/s) | 103.7 ms (98.80 Mrays/s) | **61.8 ms (165.84 Mrays/s)** | **178×** | **1.68×** |

### Thread scaling (`./scripts/bench_scaling.sh`)

Fixed benchmark: `field` (10,002 spheres), 640×360 @ 128 spp, `bvh4`, **81,909,825 total rays** (primary + bounce rays):

| Threads | Time (s) | Mrays/s | Speed-up | Parallel efficiency |
|---:|---:|---:|---:|---:|
| 1 | 10.484 | 7.81 | 1.00× | 100.0% |
| 2 | 5.267 | 15.55 | 1.99× | 99.5% |
| 4 | 2.640 | 31.03 | 3.97× | 99.3% |
| 8 | 1.385 | 59.15 | 7.57× | 94.6% |
| 16 | 0.704 | 116.29 | 14.89× | 93.0% |
| 32 | 0.455 | 180.02 | 23.04× | 72.0% |

Scaling stays above 93% efficiency up to 16 physical cores and reaches 180.02 Mrays/s (23.04× speed-up) across all 32 SMT threads.

### CPU (32 threads, `bvh4`) vs GPU (`AMD Radeon RX 9070 XT`, Vulkan RADV, `bvh2`)

One-time GPU setup (Vulkan device initialization, WGSL shader compilation, and BVH/sphere buffer upload) takes **45–48 ms** and is excluded from the render times below:

| Scene | Resolution & SPP | CPU wall time | CPU Mrays/s | GPU wall time | GPU Mrays/s | Speed-up |
|---|---|---:|---:|---:|---:|---:|
| `demo` (144 spheres) | 640×360 @ 128 spp | 0.2855 s | 254.30 | **0.0463 s** | **1567.22** | **6.17×** |
| `demo` (144 spheres) | 1280×720 @ 128 spp | 1.1254 s | 258.31 | **0.1113 s** | **2610.65** | **10.11×** |
| `demo` (144 spheres) | 1920×1080 @ 256 spp | 5.0587 s | 258.68 | **0.4746 s** | **2756.80** | **10.66×** |
| `field` (10,002 spheres) | 640×360 @ 128 spp | 0.4535 s | 180.63 | **0.0969 s** | **845.67** | **4.68×** |
| `field` (10,002 spheres) | 1280×720 @ 128 spp | 1.7762 s | 184.61 | **0.2892 s** | **1133.77** | **6.14×** |
| `field` (10,002 spheres) | 1920×1080 @ 256 spp | 7.9023 s | 186.79 | **1.2018 s** | **1228.10** | **6.58×** |

At 1920×1080 @ 256 spp (over 1.3 billion rays on `demo` and 1.47 billion rays on `field`), the GPU keeps all shader cores saturated and reaches **2.76 Grays/s** on `demo` (**10.7×** faster than 32 CPU threads) and **1.23 Grays/s** on `field` (**6.6×** faster).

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

*Equal-spp comparison on `cornell` (640×360 @ 64 spp, GPU RX 9070 XT): `--integrator naive` (left, 41.5 ms, **RMSE = 0.40952**) vs `--integrator mis` (right, 67.0 ms, **RMSE = 0.06785** — **6.04× lower RMSE** against a 4096-spp reference).*

![Cornell Box GPU showcase](docs/cornell.jpg)

*`--scene cornell` rendered on GPU (AMD Radeon RX 9070 XT) at 1280×720 @ 2048 spp in **6.38 s** (15.65 billion rays, **2.45 Grays/s**).*

![GGX Materials HDRI showcase](docs/materials.jpg)

*`--scene materials --env assets/venice_sunset_1k.hdr` rendered on GPU (AMD Radeon RX 9070 XT) at 1280×720 @ 1024 spp in **1.32 s** (2.96 billion rays, **2.24 Grays/s**). Back row: GGX rough metals (`roughness` 0.0 → 0.90); front row: GGX rough dielectrics (`roughness` 0.0 → 0.75).*

### Triangle meshes (`obj.rs`, `image.rs`, `json.rs`, `bvh.rs`, `scene.rs`)

Both CPU and GPU backends share a single unified acceleration structure over **spheres and triangles** (`PRIM_TRI_BIT` tags triangle references in `Bvh::order`, `Bvh4::order`, and `FlattenedBvh`).

- **Watertight ray/triangle test (Woop, Benthin & Wald 2013).** Each ray precomputes its dominant axis `kz`, swaps `kx`/`ky` to preserve sign, and shears `(p0 - o, p1 - o, p2 - o)` into a 2D coordinate frame where shared edge functions `U, V, W` evaluate bit-identical (negated) values on adjacent triangles. A unit test shoots rays from interior origins directly at shared vertices, cube edges, and face diagonals of a closed mesh with ULP-scale perturbations and verifies zero leaks.
- **Cache-friendly split layout & unified BVH.** Triangle positions (`TriGeom`: 72 B on CPU, `3 × vec4<f32>` = 48 B on GPU) are separated from shading attributes (`TriAttrib`: vertex normals, UVs, and material/texture ID, fetched only once for the winning closest hit). For large meshes (`>= 16,384` primitives), `Bvh::build` parallelizes top-level 12-bin SAH scanning and subtree construction via `std::thread::scope`. Both `Bvh4::hit` (via `HAS_TRIS` monomorphization) and `pathtracer.wgsl` (via compile-time `const HAS_TRIS`) keep sphere-only throughput within **2.4%–3.6%** of the sphere-only baseline (`640×360 @ 128 spp`: CPU `demo` `160.21 → 155.09` Mrays/s, `field` `141.41 → 137.99` Mrays/s; GPU `demo` `1186.56 → 1143.63` Mrays/s, `field` `1041.10 → 1013.10` Mrays/s).
- **Smooth normals & self-intersection avoidance.** Per-vertex normals are barycentrically interpolated, aligned with the ray-facing geometric normal `ng`, bent toward `ng` when `dot(wo, ns) < 1e-4` (preventing dark silhouette faces), and guarded by `(dot(wi, ng) > 0) == (dot(wi, ns) > 0)` (preventing light leaks across the geometric plane). For triangles, bounce and shadow origins use **Wächter & Binder (Ray Tracing Gems Ch. 6)** scale-adaptive integer-ULP offsets along `±ng` plus `ignore_idx` and `t_min = 1e-6`, avoiding both self-intersections on huge scenes (`sponza` at `~2000` world units) and missing sub-millimeter triangles (`dragon` at `~0.5` world units), while spheres retain `t_min = 0.001` and `ignore_idx`.
- **Zero-dependency OBJ/MTL & PNG/PPM/TGA loading.** `obj.rs` parses `v`, `vt`, `vn`, polygon fans, negative relative indices, groups, `mtllib`, and `usemtl`. MTL attributes map to our BSDFs as: `Ke > 0` → `Emissive`; `d < 0.99` or `illum ∈ {4, 6, 7, 9}` → `Dielectric` (`ior = Ni`, roughness from `Ns`); `illum ∈ {3, 5}` (or high `Ks` with dark `Kd` and no `map_Kd`) → `Metal`; otherwise `Lambertian` (`albedo = Kd` multiplied by `map_Kd`, defaulting `Kd` to `(1, 1, 1)` if `Kd = 0` with `map_Kd`). Phong shininess maps via $\text{roughness} = (2 / (N_s + 2))^{1/4}$.
- **Image decoding & GPU texture atlas.** We chose **option (a)** — a hand-written zero-dependency **PNG (RFC 1950 zlib + RFC 1951 DEFLATE stored/fixed/dynamic Huffman + all 5 scanline filters + Adam7), PPM, and TGA** decoder (`src/image.rs`) — so real textured assets like Crytek Sponza load out of the box in the zero-dependency default build with no external tools or crates. Textures are bilinearly filtered with `REPEAT` wrapping (using an exact IEC 61966-2-1 sRGB-to-linear LUT on CPU, and a shelf-packed `Rgba8UnormSrgb` `texture_2d<f32>` atlas read via `textureLoad` on GPU). Packing materials, lights, texture rects, and environment CDFs into a single `scene_data` storage buffer alongside sampled `env_tex` and `tex_atlas` textures keeps the GPU pipeline within WebGPU's **8 storage buffers per stage** limit and under **128 MiB** per buffer even for `dragon` (871k triangles).
- **Emissive triangle area lights.** Emissive triangles join emissive spheres in the power-proportional `AreaLight` CDF ($\Phi = \pi A \cdot \text{luma}(L_e)$). NEE samples uniformly over triangle area and converts to solid-angle PDF $p_\omega = d^2 / (A |\cos\theta_{\text{light}}|)$ for MIS with BSDF sampling.
- **Scene files & real-world assets.** `--scene-file path.json` loads meshes with `translate`/`rotate_deg`/`scale`, optional material overrides, spheres, HDRI environments, and optional `sun` directional spheres. Run `./scripts/fetch_assets.sh` to download and extract the Stanford Bunny, Stanford Dragon, and Crytek Sponza into `assets/` (ignored by git).

![Cornell Box Mesh GPU showcase](docs/cornell_mesh.jpg)

*`--scene cornell-mesh` rendered on GPU (AMD Radeon RX 9070 XT) at 1280×720 @ 2048 spp (raw unbiased MIS, no denoiser) in **7.52 s** (6.41 billion rays, **852.1 Mrays/s**).*

![Stanford Bunny Glass GPU showcase](docs/bunny.jpg)

*`--scene-file scenes/bunny.json` (144,046 triangles, rough dielectric `ior = 1.5, roughness = 0.02` under `venice_sunset_1k.hdr`) rendered on GPU at 1280×720 @ 1024 spp (raw unbiased MIS) in **18.94 s** (3.23 billion rays, **170.4 Mrays/s**).*

![Stanford Dragon Gold GPU showcase](docs/dragon.jpg)

*`--scene-file scenes/dragon.json` (871,198 triangles, GGX gold metal `roughness = 0.16` under `venice_sunset_1k.hdr`) rendered on GPU at 1280×720 @ 512 spp (raw unbiased MIS) in **6.96 s** (1.43 billion rays, **204.9 Mrays/s**).*

![Crytek Sponza GPU showcase](docs/sponza.jpg)

*`--scene-file scenes/sponza.json` (262,266 triangles, 24 bilinearly filtered PNG textures, sunlit atrium + HDRI sky fill) rendered on GPU at 1280×720 @ 512 spp with `--denoise atrous` (5.47 ms denoiser pass) in **40.93 s** (3.65 billion rays, **89.1 Mrays/s**).*

### Triangle mesh benchmarks (`1280×720`)

Measured on **AMD Ryzen 9 5900XT (32 threads, `bvh4`)** and **AMD Radeon RX 9070 XT (Vulkan RADV, `bvh2`)**:

| Scene | Triangles | CPU BVH4 build / mem | GPU BVH2 build / mem | CPU Mrays/s (32T) | GPU Mrays/s | Speed-up |
|---|---:|---:|---:|---:|---:|---:|
| `bunny` (`scenes/bunny.json`) | 144,046 | 72.9 ms / 10.37 MiB | 59.3 ms / 22.27 MiB | 50.42 (32 spp) | **165.28** (128 spp) | **3.28×** |
| `dragon` (`scenes/dragon.json`) | 871,198 | 531.7 ms / 57.72 MiB | 447.2 ms / 130.70 MiB | 54.12 (32 spp) | **202.94** (128 spp) | **3.75×** |
| `sponza` (`scenes/sponza.json`) | 262,266 (24 tex) | 204.2 ms / 15.42 MiB | 186.2 ms / 34.03 MiB | 23.43 (16 spp) | **88.87** (128 spp) | **3.79×** |

### Using every core
Rows of the image are independent, so they can be rendered in parallel. `render_cpu()` spawns one thread per core with `std::thread::scope`. Each thread repeatedly claims the next unrendered row from an `AtomicUsize` counter, so faster threads naturally take more rows (dynamic load balancing). Each row gets its own RNG seeded by row number, so renders are reproducible.

### GPU backend (`src/gpu/`)
Behind the optional `gpu` Cargo feature (`wgpu`, `pollster`, `bytemuck` — keeping the default build zero-dependency), `GpuRenderer` runs the entire path tracer inside a WGSL compute shader (`@workgroup_size(8, 8, 1)`), decoupled from the CLI (`GpuRenderer::new`, `render_samples(n)`, `read_image()`) so a future interactive window or WebGPU (`wasm32`) build can reuse it directly:

- **Flattened binary BVH.** The CPU SAH binary BVH is flattened into two contiguous `16`-byte-aligned storage arrays: `GpuBvhNode` (64 bytes per inner node storing both children's conservative `f32` AABBs and child indices) and `GpuBvhLeaf`, with spheres reordered in leaf order so no index indirection buffer is needed. Traversal uses a fixed 64-entry stack in thread-private registers, testing both child AABBs up front, intersecting leaves immediately, and visiting the nearer inner child first while pruning stacked entries whose entry `t` exceeds the updated `closest`.
- **Progressive sample batches.** Rather than tracing all samples in one giant dispatch (which can trigger OS/driver GPU TDR timeouts on high-resolution or high-spp renders), `render_samples(n)` splits work into bounded batches (targeting ~4M primary rays per submission, clamped to 1–16 samples) and accumulates linear RGB sums into a persistent `vec4<f32>` storage buffer.
- **Per-pixel/sample PCG RNG.** Each sample initializes a 32-bit PCG hash from `(pixel_index, sample_index)` and uses branchless analytical sampling (`cos`/`sin` on the unit disk and sphere) to avoid warp divergence from rejection loops.
- **`f32` precision notes.** All GPU math runs in `f32`. Two numerical safeguards keep `f32` accurate against the `f64` CPU reference: (1) `hit_sphere` uses the *Ray Tracing Gems* Ch. 7 formulation (`disc = r² − |oc − half_b·dir|²` plus Citardauq's `c / q`, `q` roots) so distant small spheres don't lose mantissa bits to `half_b² − c`; and (2) `hit_scene` tracks `ignore_idx` to skip the sphere just exited on outward bounces (reflection/Lambertian or exiting refraction, while still allowing internal dielectric hits), preventing `dot(oc, oc) − r²` quantization (~`0.0625` ULP around `10⁶` on the `r = 1000` floor) from causing grazing self-intersections. At 640×360 @ 256 spp, GPU and CPU total ray counts match within **0.007%** on `demo` and **0.032%** on `field`, with `RMSE = 0.0103` (`demo`) and `0.0120` (`field`) and per-channel mean differences `< 0.013 / 255`.
- **Ray counting.** Threads accumulate their ray count in a register, reduce once per 8×8 workgroup via shared `workgroup` memory, and update a 64-bit emulated (`rays_lo`/`rays_hi`) global atomic counter so multi-billion-ray renders never overflow `u32` or contend on a single global atomic.

### Making it look right
The renderer works in *linear* light, but monitors expect gamma-encoded values. Taking the square root of each channel (gamma 2) before converting to 0–255 is what keeps the image from looking too dark.

## Denoising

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
| `cornell` | 219.89 ms | **5.56 ms** | **39.5×** |
| `materials` (HDRI) | 223.64 ms | **4.14 ms** | **54.0×** |
| `demo` | 245.55 ms | **3.74 ms** | **65.7×** |

### Linear-space quality evaluation & equal-quality speedup
[`validation/eval_denoise.py`](validation/eval_denoise.py) compares `1, 4, 16, 64` spp noisy vs À-trous denoised renders (640×360, GPU) against a **16,384-spp GPU reference** in **linear HDR space** (Wang et al. SSIM computed on `[0, 1]`-clamped linear RGB with 11×11 $\sigma=1.5$ Gaussian window). Equal-quality speedup measures how many noisy spp are needed to match the `relMSE` ($\epsilon = 10^{-3}$) of the 4-spp denoised image:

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

![Denoising before/after comparison and 2x artifact crops](docs/denoise_comparison.jpg)

*4-spp noisy vs. À-trous denoised vs. 16,384-spp reference across `cornell`, `materials` (HDRI), and `demo`, with 2× zoomed crops on the right.*

### Honest limitations & artifacts
- **Rough glass & glossy reflections (`materials`, `cornell`)**: Rough dielectrics share uniform `(1, 1, 1)` albedo and smooth sphere normals while refracting high-variance backgrounds, producing low-frequency blotchiness at 4 spp; glossy highlights on `cornell`'s rough metal sphere are slightly softened.
- **Delta glass specular chains & caustics (`cornell`)**: Inside the clear glass sphere, reflection and refraction samples mix in the averaged AOVs, leaving grain inside the sphere; refractive caustics on the floor are under-sampled at 4 spp and smoothed away rather than resolved. Also, asymmetric variance weights (`Var_p`) introduce a slight negative mean bias (`-0.065` R on `cornell` at 4 spp) because bright outliers average down toward neighbors that reject them.
- **Depth of field & sub-pixel detail (`demo`)**: `demo` uses thin-lens DOF (`aperture = 0.1`), which blurs AOVs across out-of-focus edges and tiny distant spheres, limiting the 4-spp `relMSE` speedup to **3.2×** (versus **58.8×** on `cornell` and **89.2×** on `materials` where pinhole AOVs are crisp).
- **Intel Open Image Denoise (OIDN)**: Not bundled (`libOpenImageDenoise` is not installed system-wide); adding an optional `oidn` Cargo feature behind an external SDK path remains future work.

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

All three integrators closely follow the theoretical Monte Carlo $O(N^{-1/2})$ slope (`-0.50`), with `mis` achieving **2.86× lower RMSE** than `naive` at equal spp (and ~2.15× lower RMSE at ~0.15–0.16 s equal GPU time: `0.0726` at 512 spp in `0.152 s` vs `0.1561` at 1024 spp in `0.161 s`). The GPU time slope is slightly steeper than `-0.50` because low-spp dispatches (`1–4` spp) include ~0.8 ms of fixed command-submission latency and boost clocks ramp up on longer runs.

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
src/main.rs             # CLI, backend dispatch, PPM/PFM writers & --compare tool
src/scene.rs            # camera, built-in scenes (incl. cornell-mesh), --scene-file loader, OBJ export, NEE/MIS path tracer + AOVs
src/obj.rs              # zero-dependency Wavefront .obj + .mtl parser & mesh transform helpers
src/image.rs            # zero-dependency PNG (zlib/DEFLATE), PPM, and TGA decoder + bilinear texture sampling
src/json.rs             # zero-dependency JSON parser for --scene-file
src/denoise.rs          # zero-dependency multithreaded CPU À-trous wavelet denoiser & AOV buffers
src/bsdf.rs             # BSDF interface, GGX microfacet (Heitz VNDF, Smith G2, Walter 2007)
src/hdr.rs              # zero-dependency Radiance .hdr loader & 2D CDF env-map importance sampling
src/bvh.rs              # AABB, parallel binned SAH BVH2 over spheres+triangles, collapsed SoA BVH4 + SSE/scalar 4-box test
src/vec3.rs             # vector math, reflect/refract
src/rng.rs              # xorshift64* PRNG + sampling helpers
src/gpu/mod.rs          # wgpu GpuRenderer, BVH/mesh/texture-atlas/light/env-CDF upload, progressive dispatch & AOV readback
src/gpu/pathtracer.wgsl # WGSL compute path tracer (unified BVH, Woop triangles, RTG Ch.6 offset, GGX VNDF, NEE+MIS, atlas, AOVs)
src/gpu/denoise.rs      # reusable wgpu GpuDenoiser callable directly on GpuRenderer's accumulation buffer
src/gpu/denoise.wgsl    # WGSL compute À-trous denoiser (demodulate, 3x3 variance prefilter, 5-pass À-trous, remodulate)
scenes/                 # JSON scene files (bunny.json, dragon.json, sponza.json)
validation/mitsuba_scenes.py # Mitsuba 3 (scalar_rgb) scene builder from --export-scene JSON (spheres + OBJ meshes)
validation/compare.py   # linear PFM RMSE / NRMSE / relMSE / SSIM / bias & false-color error heatmaps
validation/convergence.py # naive/nee/mis log-log convergence sweep & docs/convergence.png
validation/eval_denoise.py # 1/4/16/64 spp denoising eval, equal-quality speedup, 1280x720 timings & docs/denoise_comparison.jpg
assets/                 # CC0 Poly Haven 1k HDRI (venice_sunset_1k.hdr); downloaded OBJ/PNG assets ignored by git
scripts/fetch_assets.sh # downloads Stanford Bunny, Stanford Dragon, and Crytek Sponza into assets/
scripts/bench_scaling.sh # thread-scaling benchmark (1..32 threads, markdown table)
```

## Ideas for next steps

- Instancing / two-level BVH (BLAS/TLAS) for instanced meshes and fast dynamic transforms
- Normal maps (`map_bump`) and alpha cutout masks (`map_d`) for foliage and chains in Sponza
- Optional `oidn` feature flag integrating Intel Open Image Denoise alongside the built-in À-trous denoiser
- ReSTIR DI / spatial-temporal reservoir resampling for many-light scenes
- Interactive live viewer (`winit` + `GpuRenderer` progressive accumulation + `GpuDenoiser`) and WebGPU/WebAssembly (`wasm32`) build
- 4-wide (`bvh4`) traversal on GPU to compare against binary BVH traversal
