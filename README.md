# raytracer-rs

A multithreaded **path tracer** in Rust with **zero dependencies**. It simulates light bouncing around a scene to render photorealistic images, with soft shadows, reflections, glass refraction, emissive lights and depth of field.

![Render](docs/render.jpg)

*Rendered at 640×360 with 200 samples per pixel in about 20 seconds on 2 cores.*

## Features

- Monte Carlo path tracing with recursive bounces
- Materials: **matte** (Lambertian), **metal** with adjustable roughness, **glass** (refraction + Fresnel reflection), and **emissive** light sources
- Thin-lens camera with **depth of field**
- Anti-aliasing via random sub-pixel sampling
- **Bounding volume hierarchy** built with the surface area heuristic: renders a 10,000-sphere scene **79× faster** than brute force
- **Parallel rendering** across all CPU cores using scoped threads and an atomic work queue
- Hand-written vector math and PRNG (xorshift64\*)
- 15 unit tests covering intersection math, Snell's law, the RNG, and the BVH against brute force

## Usage

```bash
cargo run --release -- --width 800 --samples 100 --out render.ppm
cargo test
```

Flags: `--width` (height is 16:9), `--samples` per pixel, `--depth` (max bounces), `--out`, `--scene demo|field`, `--spheres N` (size of the field scene), `--no-bvh` (brute-force intersection, for benchmarking). Output is a binary PPM, which most image viewers open; convert with `magick render.ppm render.png` if needed.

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

- **Building the tree.** Each node is split where the **surface area heuristic** (SAH) says splitting is cheapest. The probability that a random ray hits a box is proportional to its surface area, so the expected cost of a split is `area(left)·count(left) + area(right)·count(right)`. Spheres are sorted into 12 bins along each axis by their centers, and every bin boundary on all three axes is tried as a split; a node stays a leaf when no split beats testing its spheres directly.
- **Ray-box tests.** The slab test intersects the ray's `t` interval with the pair of planes on each axis, using a precomputed `1/direction`. Infinite components (axis-parallel rays) work naturally, and NaNs from a ray lying exactly on a box face are handled so they don't cause misses.
- **Traversal.** The tree is a flat array of nodes walked with an explicit stack. At each inner node the child on the near side of the split is visited first, so the closest hit found so far shrinks `t_max` and lets the far child be skipped.

![Field of 10,000 spheres](docs/field.jpg)

*10,002 spheres, 640×360 at 64 samples per pixel in 5.7 s on 2 cores.*

| Scene | Spheres | Brute force | BVH | Speed-up |
|---|---:|---:|---:|---:|
| `demo` (320×180, 8 spp) | 144 | 221 ms | 104 ms | 2.1× |
| `field` (320×180, 4 spp) | 10,002 | 8.29 s | 105 ms | **79×** |

A test fires 20,000 random rays at 3,000 random spheres and checks that the BVH returns exactly the same closest hit as brute force for every one.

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
src/main.rs    # camera, scenes, parallel renderer, CLI, PPM output
src/scene.rs   # rays, spheres, materials, recursive trace
src/bvh.rs     # axis-aligned boxes, SAH-built BVH, stack-based traversal
src/vec3.rs    # vector math, reflect/refract
src/rng.rs     # xorshift64* PRNG + sampling helpers
```

## Ideas for next steps

- Triangle meshes and loading `.obj` models
- Importance sampling toward lights to cut noise
