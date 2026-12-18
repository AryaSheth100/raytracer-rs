# raytracer-rs

A multithreaded **path tracer** in Rust with **zero dependencies**. It simulates light bouncing around a scene to render photorealistic images, with soft shadows, reflections, glass refraction, emissive lights and depth of field.

![Render](docs/render.jpg)

*Rendered at 640×360 with 200 samples per pixel in 0.44 s on 32 threads (AMD Ryzen 9 5900XT, 16 cores / 32 threads).*

## Features

- Iterative Monte Carlo path tracing with a proper **BSDF interface**, **next-event estimation (NEE)**, **multiple importance sampling (MIS)**, and **unbiased Russian roulette**
- Materials: **matte** (Lambertian), **GGX rough conductor** (metal with Schlick Fresnel), **GGX rough dielectric** (Walter et al. 2007), and **emissive** sphere lights — all using **Heitz (2018) VNDF** sampling and Smith height-correlated $G_2$, degenerating to exact delta mirror/glass at roughness 0
- Zero-dependency **Radiance `.hdr` (RGBE + RLE)** environment map loader with 2D piecewise-constant (marginal + conditional CDF) importance sampling participating in MIS (`assets/venice_sunset_1k.hdr` from Poly Haven, CC0)
- Thin-lens camera with **depth of field** and anti-aliasing via random sub-pixel sampling
- **4-wide SIMD bounding volume hierarchy (BVH4)** collapsed from a binary SAH tree, with SoA `f32` child boxes and `x86_64` SSE intrinsics (plus a portable scalar fallback): renders a 10,000-sphere scene **178× faster** than brute force
- **Parallel rendering** across all CPU cores using scoped threads and an atomic work queue, plus an optional **`wgpu` GPU compute backend** (`--features gpu --backend gpu`) reaching **2.76 Grays/s** on an AMD RX 9070 XT
- Hand-written vector math and PRNG (xorshift64\* on CPU, PCG hash on GPU)
- 34 default unit tests (40 with `--features gpu`) covering intersection math, Snell's law, the RNG, GGX VNDF integration & reciprocity, white furnace energy conservation (`naive`/`nee`/`mis`), sphere cone & HDR CDF sampling, BVH2/BVH4/flattened GPU BVH against brute force, SIMD vs scalar box tests, PPM comparison, and CPU-vs-GPU statistical equivalence across `demo`, `field`, `cornell`, and `materials`

## Usage

```bash
cargo run --release -- --width 800 --samples 100 --out render.ppm
cargo run --release -- --scene cornell --width 800 --samples 128 --out cornell.ppm
cargo run --release --features gpu -- --backend gpu --scene cornell --width 1280 --samples 2048 --out cornell.ppm
cargo run --release --features gpu -- --backend gpu --scene materials --env assets/venice_sunset_1k.hdr --width 1280 --samples 1024 --out materials.ppm
cargo run --release -- --bench
cargo run --release --features gpu -- --bench --backend gpu
./scripts/bench_scaling.sh
cargo test --release
cargo test --release --features gpu
```

Flags: `--width` (height is 16:9), `--samples` per pixel, `--depth` (max bounces), `--out`, `--scene demo|field|cornell|materials`, `--spheres N` (size of the `field` scene), `--integrator naive|nee|mis` (default `mis`), `--env path.hdr` (Radiance `.hdr` equirectangular environment map), `--env-intensity F` (default `1.0`), `--accel bvh4|bvh2|none` (default `bvh4`), `--no-bvh` (alias for `--accel none`), `--threads N`, `--backend cpu|gpu` (default `cpu`; requires `--features gpu` for `gpu`), `--bench` (or `bench` subcommand — renders a fixed benchmark scene without writing a PPM and reports total primary + bounce rays and Mrays/s), `--compare a.ppm b.ppm` (computes RMSE and per-channel mean absolute difference between two binary PPMs). Output is a binary PPM, which most image viewers open; convert with Python PIL if needed.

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

## Project layout

```
src/main.rs             # CLI, backend dispatch, PPM writer & --compare tool
src/scene.rs            # camera, scenes (demo/field/cornell/materials), NEE/MIS path tracer
src/bsdf.rs             # BSDF interface, GGX microfacet (Heitz VNDF, Smith G2, Walter 2007)
src/hdr.rs              # zero-dependency Radiance .hdr loader & 2D CDF env-map importance sampling
src/bvh.rs              # AABB, SAH binary BVH2, collapsed SoA BVH4 + SSE/scalar 4-box test
src/vec3.rs             # vector math, reflect/refract
src/rng.rs              # xorshift64* PRNG + sampling helpers
src/gpu/mod.rs          # wgpu GpuRenderer, BVH/light/env-CDF upload, progressive dispatch & readback
src/gpu/pathtracer.wgsl # WGSL compute path tracer (BVH, GGX VNDF, NEE+MIS, env CDFs, PCG, ray counter)
assets/                 # CC0 Poly Haven 1k HDRI (venice_sunset_1k.hdr)
scripts/bench_scaling.sh # thread-scaling benchmark (1..32 threads, markdown table)
```

## Ideas for next steps

- Triangle meshes and loading `.obj` models
- ReSTIR DI / spatial-temporal reservoir resampling for many-light scenes
- Interactive live viewer (`winit` + `GpuRenderer` progressive accumulation) and WebGPU/WebAssembly (`wasm32`) build
- 4-wide (`bvh4`) traversal on GPU to compare against binary BVH traversal
