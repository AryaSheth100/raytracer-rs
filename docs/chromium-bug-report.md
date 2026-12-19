# Chromium bug report: stack-based BVH traversal hangs the GPU (Dawn D3D12, AMD RDNA4)

Ready-to-file report for <https://crbug.com/new> (component **Blink>WebGPU**). Filing needs a Google
account, so it has to be submitted by the reporter. **Before filing, confirm on the affected machine
that the minimal repro below hangs with the "stack" variant and not with the "flat" one.** If it does
not reproduce, link the full app plus the diagnostics page instead, and say so in the report.

---

**Title:** WebGPU compute shader with function-scope stack arrays + nested pop loop hangs the GPU
(DXGI_ERROR_DEVICE_HUNG) on D3D12 / AMD RDNA4; same WGSL works on Vulkan and in Firefox

**Chrome version:** 159.0.x (stable), Windows 11 x64
**GPU / driver:** AMD Radeon RX 9070 (RDNA4), AMD Software: Adrenalin Edition 26.1.1
**Backend:** Dawn D3D12 (default on Windows)

### Minimal repro
<https://aryasheth100.github.io/raytracer-rs/repro/> (single self-contained HTML file, source:
[`web/www/repro/index.html`](../web/www/repro/index.html)).

One compute dispatch (1280×720, `@workgroup_size(8, 4, 1)`) traces one primary ray per pixel through
a binary BVH over 10,000 spheres. The total work is about 3 ms on an RX 9070 XT.

1. Open the page in Chrome on the machine above.
2. Click **Run "stack" variant**.

**Expected:** the dispatch completes in a few milliseconds (it does on Linux/Vulkan and in Firefox).
**Actual:** the screen freezes and the device is lost:

```
WebGPU device lost: Unknown: ID3D12Device::GetDeviceRemovedReason failed with DXGI_ERROR_DEVICE_HUNG (0x887A0006)
 - While handling unexpected error type Internal when allowed errors are Validation.
    at CheckHRESULTImpl (..\..\third_party\dawn\src\dawn\native\d3d\D3DError.cpp:121)
Backend messages:
 * Device removed reason: DXGI_ERROR_DEVICE_HUNG (0x887A0006)
```

Afterwards Chrome blocks WebGPU for the origin until the browser is restarted.

### The shader pattern
The hanging variant (`TRAVERSE_STACK` in the repro) is a standard near-child-first BVH traversal:
- two function-scope arrays used as a stack: `var stack_node: array<u32, 32>` and
  `var stack_t: array<f32, 32>`, indexed by a variable `sp`;
- an outer `loop { ... }` that descends into children;
- when no child is hit, a **nested** `while (sp > 0u) { sp = sp - 1u; if (stack_t[sp] <= closest) { cur = stack_node[sp]; found = true; break; } }`
  followed by `if (!found) { break; }`.

The control (`TRAVERSE_FLAT`) keeps the same traversal order and the same `array<u32, 32>` stack,
but pops one entry per outer iteration (no nested loop, no `stack_t` array). It works on the same machine.
Both variants produce identical results (same checksum) where they run.

### What was ruled out (from the full app's diagnostics page)
| Experiment | Result on RX 9070 / Chrome / D3D12 |
|---|---|
| Display pass, denoiser, full path-tracing kernel with `trace_path` compiled out | OK |
| Path tracing with **brute-force** intersection (no BVH, no stack arrays), all bounces | OK |
| Primary rays only, **stack BVH traversal** | **DEVICE_HUNG** |
| Same, plus a loop watchdog (`visits > NODE_COUNT → break`; bounded by construction) | **DEVICE_HUNG** |
| Same, with all `workgroupBarrier()` / workgroup memory removed | **DEVICE_HUNG** |
| Stackless "threaded" traversal (no arrays, monotonic index) | OK |
| Flat single-loop stack traversal | OK |
| Same WGSL in Firefox (wgpu/naga, D3D12) | OK |
| Same WGSL in Chrome on Linux (Dawn Vulkan), RX 9070 XT | OK |

The loop watchdog makes the traversal provably terminate, and each dispatch is ~1 ms of work, so this
is not a long-running or infinitely looping shader. The hang seems tied to how the nested loop with
`break` over function-scope arrays is lowered to HLSL/DXIL (DXC) or compiled by the AMD driver.

### Workaround in the app
Use the flat single-loop traversal or a stackless skip-pointer traversal (the web build now defaults
to the stackless one). See the write-up: [`docs/WRITEUP.md`](WRITEUP.md).

### Attachments to add when filing
- `chrome://gpu` page saved as text (shows the Dawn adapter, driver and toggles).
- Screenshot or console log of the device-lost message.
- Optionally the result of running with `--disable-dawn-features=use_dxc` (tells whether DXC is involved).
