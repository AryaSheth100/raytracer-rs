# raytracer-rs

A multithreaded **path tracer** in Rust with **zero dependencies**. It simulates light bouncing around a scene to render photorealistic images, with soft shadows, reflections, glass refraction, emissive lights and depth of field.

![Render](docs/render.jpg)

*Rendered at 640×360 with 200 samples per pixel in 0.44 s on 32 threads (AMD Ryzen 9 5900XT, 16 cores / 32 threads).*

## Features

- Monte Carlo path tracing with recursive bounces
- Materials: **matte** (Lambertian), **metal** with adjustable roughness, **glass** (refraction + Fresnel reflection), and **emissive** light sources
- Thin-lens camera with **depth of field**
- Anti-aliasing via random sub-pixel sampling
- **4-wide SIMD bounding volume hierarchy (BVH4)** collapsed from a binary SAH tree, with SoA `f32` child boxes and `x86_64` SSE intrinsics (plus a portable scalar fallback): renders a 10,000-sphere scene **178× faster** than brute force
- **Parallel rendering** across all CPU cores using scoped threads and an atomic work queue
- Hand-written vector math and PRNG (xorshift64\*)
- 21 unit tests covering intersection math, Snell's law, the RNG, BVH2/BVH4 against brute force, and SIMD vs scalar box tests

## Usage

```bash
cargo run --release -- --width 800 --samples 100 --out render.ppm
cargo run --release -- --bench
./scripts/bench_scaling.sh
cargo test --release
```

Flags: `--width` (height is 16:9), `--samples` per pixel, `--depth` (max bounces), `--out`, `--scene demo|field`, `--spheres N` (size of the field scene), `--accel bvh4|bvh2|none` (default `bvh4`), `--no-bvh` (alias for `--accel none`), `--threads N`, `--bench` (or `bench` subcommand — renders a fixed benchmark scene without writing a PPM and reports total primary + bounce rays and Mrays/s). Output is a binary PPM, which most image viewers open; convert with `magick render.ppm render.png` if needed.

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

### Bouncing light (`scene.rs`)
When a ray hits something, the material decides what happens next:

- **Matte:** the ray bounces in a random direction around the surface normal (normal + random unit vector). This produces a *cosine-weighted* distribution, which is how real matte surfaces scatter light. Soft shadows appear automatically: points under a ball can "see" less sky, so fewer of their random bounces escape.
- **Metal:** the ray reflects like a mirror (`v − 2(v·n)n`). A `fuzz` value adds a random nudge to make brushed metal.
- **Glass:** the ray bends using **Snell's law** (`n₁ sin θ₁ = n₂ sin θ₂`). Two real-world effects are modelled:
  - *Total internal reflection:* inside glass at steep angles, refraction is impossible, so the ray must reflect.
  - *Fresnel effect:* glass reflects more at grazing angles (think of a window at night). **Schlick's approximation** gives that probability, and the ray randomly reflects or refracts accordingly.
- **Emissive:** the surface gives off light, and the path ends there.

The color returned is the surface color multiplied by whatever light the bounced ray brings back, computed recursively up to `--depth` bounces. Rays that escape the scene pick up the sky gradient.

### Using every core
Rows of the image are independent, so they can be rendered in parallel. `render()` spawns one thread per core with `std::thread::scope`. Each thread repeatedly claims the next unrendered row from an `AtomicUsize` counter, so faster threads naturally take more rows (dynamic load balancing). Each row gets its own RNG seeded by row number, so renders are reproducible.

### Making it look right
The renderer works in *linear* light, but monitors expect gamma-encoded values. Taking the square root of each channel (gamma 2) before converting to 0–255 is what keeps the image from looking too dark.

## Project layout

```
src/main.rs             # camera, scenes, parallel renderer, CLI, bench mode, PPM output
src/scene.rs            # rays, spheres, materials, iterative ray trace + ray counting
src/bvh.rs              # AABB, SAH binary BVH2, collapsed SoA BVH4 + SSE/scalar 4-box test
src/vec3.rs             # vector math, reflect/refract
src/rng.rs              # xorshift64* PRNG + sampling helpers
scripts/bench_scaling.sh # thread-scaling benchmark (1..32 threads, markdown table)
```

## Ideas for next steps

- Triangle meshes and loading `.obj` models
- Importance sampling toward lights to cut noise
- GPU compute path tracer (`wgpu`) and WebAssembly build (`wasm32` using the scalar BVH4 path)
