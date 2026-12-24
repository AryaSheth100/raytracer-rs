# raytracer-rs

A physically based path tracer written from scratch in Rust. It runs on the CPU with no dependencies at all, on the GPU through `wgpu`, and live in the browser with WebGPU.

**[▶ Try it in your browser](https://aryasheth100.github.io/raytracer-rs/)** — throw glass and metal around, change the time of day, and click any pixel to see the light paths that made it. (Chrome or Edge; other browsers get a slower CPU version.)

[![The browser demo](docs/web_demo.jpg)](https://aryasheth100.github.io/raytracer-rs/)

[How it works, in five steps](https://aryasheth100.github.io/raytracer-rs/how.html) · [Demo video](docs/demo.mp4) · [How the hard parts were solved](docs/WRITEUP.md) · [Details and measurements](docs/DETAILS.md)

## What it does

- **Real light transport.** Path tracing with multiple importance sampling, GGX metals and rough glass, area lights, HDR environments, fog, tinted glass and spectral dispersion, checked against [Mitsuba 3](docs/DETAILS.md#validation).
- **Real time.** A denoiser that reuses earlier frames and a [world-space light cache](docs/DETAILS.md#light-cache-cache_-in-pathtracerwgsl) keep the picture clean while things move, at 60 fps in the browser.
- **Hands on.** Balls and meshes have rigid-body physics: grab, throw and stack them, and edit their materials while the light updates.
- **Any scene.** OBJ and glTF models with textures, normal maps and cutouts; drop a `.glb` onto the web page, then pick it up and throw it.
- **From scratch.** The CPU renderer and its PNG, HDR, OBJ, glTF, JSON and zlib readers use only the standard library.

## Speed

Million rays per second, every ray counted (camera, bounce and shadow):

| Scene | Triangles | CPU, 32 threads | GPU, own BVH | GPU, ray tracing cores |
|---|---:|---:|---:|---:|
| Demo (144 spheres) | – | 150 | 3564 | **4621** |
| Cornell box (8 spheres) | – | 145 | **5533** | 5150 |
| Stanford Dragon | 871,198 | 56 | 749 | **1560** |
| Crytek Sponza | 262,266 | 29 | 372 | **1085** |
| Breakfast Room | 269,764 | 42 | 254 | **358** |

<sub>Ryzen 9 5900XT and Radeon RX 9070 XT (Vulkan, Linux), 1280×720 (demo 1920×1080), reproduce with <code>--bench</code>.</sub>

With the denoiser and better sampling, the GPU reaches the same image quality [13–61× sooner](docs/DETAILS.md#equal-quality-benchmark-time-to-a-clean-image) than plain path tracing in 5 of 6 test scenes. In the browser, scenes open in 0.03–0.3 s because their BVHs are built ahead of time.

## Gallery

| | |
|:---:|:---:|
| ![Crytek Sponza](docs/sponza.jpg) | ![Stanford Dragon](docs/dragon.jpg) |
| ![Fog in Sponza](docs/fog_sponza.jpg) | ![Glass dragon](docs/glass_dragon.jpg) |
| ![Breakfast Room](docs/scene_breakfast_room.jpg) | ![Sports Car](docs/scene_sportsCar.jpg) |
| ![Lost Empire](docs/scene_lost_empire.jpg) | ![Dispersion](docs/dispersion.jpg) |

## Run it

```bash
# CPU, no dependencies
cargo run --release -- --scene demo --width 1280 --samples 64 --out demo.ppm

# GPU
cargo run --release --features gpu -- --backend gpu --scene cornell --width 1280 --samples 1024 --denoise atrous --out cornell.ppm

# Interactive window (WASD + mouse), with a downloaded scene
./scripts/fetch_assets.sh
cargo run --release --features viewer -- view --scene-file scenes/breakfast_room.json

# The web demo, into web/dist/
./scripts/build_web.sh
```

All options are in [the details](docs/DETAILS.md#command-line).

## How it is checked

- Unit tests for the maths, file readers, BVHs, physics and denoiser; the GPU must reproduce the CPU's image.
- The same scenes rendered in Mitsuba 3, compared pixel by pixel in linear light.
- 21 browser test suites drive the real page in Chrome on a GPU: throwing things, sharing links, opening models, recovering from a lost GPU (`web/tests/run.sh`).
- Every push runs the unit tests and lints, for desktop and for WebAssembly.

## Where things are

```
src/bvh.rs              tree building (SAH), 4-wide SIMD traversal
src/bsdf.rs             materials: GGX metal and glass
src/scene/              camera, lights, built-in scenes, JSON scenes, CPU renderer
src/gpu/                WebGPU/Vulkan renderer, denoiser, temporal reuse, ReSTIR (shaders: *.wgsl)
src/physics.rs, rigid.rs, props.rs   balls and movable meshes
src/viewer/             interactive viewer shared by desktop and web
src/obj.rs, gltf.rs, image.rs, hdr.rs, json.rs, rtscene.rs   file formats
web/                    browser demo, and its tests in web/tests/
validation/             comparison with Mitsuba 3, convergence plots
```

## Known limits

- Clear glass still shows a little grain while the camera moves; it clears up within a second of standing still.
- Focused light through glass (caustics) from small lamps takes many samples.
- Browsers can't use the GPU's ray tracing cores yet, so big rooms render at a lower resolution there while moving.

## Credits

- **Breakfast Room**: © Wig42 (Blender), materials/geometry corrected by Morgan McGuire, first used by Benedikt Bitterli — [CC BY 3.0](https://creativecommons.org/licenses/by/3.0/), [McGuire Archive](https://casual-effects.com/data/)
- **Fireplace Room**: © Wig42, converted by Benedikt Bitterli & Nicholas Hull, corrected by Morgan McGuire — [CC BY 3.0](https://creativecommons.org/licenses/by/3.0/), [McGuire Archive](https://casual-effects.com/data/)
- **Living Room**: © 2012 Jay-Artist ("The White Room Cycles"), converted by Benedikt Bitterli & Nicholas Hull, corrected by Morgan McGuire — [CC BY 3.0](https://creativecommons.org/licenses/by/3.0/), [McGuire Archive](https://casual-effects.com/data/)
- **Lost Empire**: © 2011 Morgan McGuire (exported via Mineways) — [CC BY 3.0](https://creativecommons.org/licenses/by/3.0/), [McGuire Archive](https://casual-effects.com/data/)
- **Sports Car**: © 2015 Yasutoshi Mori, converted to OBJ by Jamie Lesser — [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/), [McGuire Archive](https://casual-effects.com/data/)
- **Mori Knob**: © Yasutoshi Mori, converted by Kenny Jones & Morgan McGuire — [CC BY 3.0](https://creativecommons.org/licenses/by/3.0/), [McGuire Archive](https://casual-effects.com/data/)
- **Stanford Bunny & Stanford Dragon**: © 1996 Stanford University Computer Graphics Laboratory — [Stanford 3D Scanning Repository](https://graphics.stanford.edu/data/3Dscanrep/)
- **Crytek Sponza**: Frank Meinl (Crytek), converted by Morgan McGuire — [McGuire Archive](https://casual-effects.com/data/)
- **HDRI Environments** (`venice_sunset_1k.hdr`, `studio_small_09_1k.hdr`, `autumn_forest_04_1k.hdr`, `kloofendal_48d_partly_cloudy_puresky_1k.hdr`): [Poly Haven](https://polyhaven.com/hdris) — [CC0 1.0 Public Domain](https://creativecommons.org/publicdomain/zero/1.0/)

Code: [MIT](LICENSE).
