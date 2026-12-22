# Demo plan: make the web demo impressive in the first 10 seconds

Each item is built, verified (Rust tests, clippy incl. wasm, headless-Chrome suites, looked at),
committed and pushed on its own. This file is deleted when everything is done.

Constraints: threaded traversal stays the web default and its WGSL loops are not changed (Chrome
D3D12 hang); short banded dispatches, backpressure, device-loss handling, no automatic GPU retry.
Element ids stay stable. Numbers are measured, never estimated.

- [x] D1. **Clean image from the start**: denoiser on by default on the web; denoiser estimates its
      own blur per pixel and blends back to the raw image where blur outweighs noise (fixes the
      glossy dragon). CPU + GPU, equal-quality benchmark before/after.
- [ ] D2. **Guided tour** on the plain URL: camera flights with captions through demo spheres,
      foggy room, prism, glass dragon. Any input hands over control; links with parameters,
      reduced-motion users and the CPU fallback don't autoplay. Replay button.
- [x] D3. **Grab and throw**: dynamic sphere BVH appended to the static threaded BVH, rebuilt per
      frame; rigid-sphere physics against the real scene meshes; drag/throw, spawn balls in any
      scene; "Playground" scene. Temporal denoiser follows moving objects.
- [x] D4. **Live editing**: click an object, change it to matte/metal/mirror/glass/lamp, colour,
      roughness; time-of-day sun and sky slider.
- [ ] D5. **How it works**: click a pixel to draw its light paths in 3D over the image; split
      slider raw vs denoised and few vs many bounces.
