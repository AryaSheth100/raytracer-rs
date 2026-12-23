// GPU diagnostics: run each GPU stage in isolation to find which one hangs on a given
// GPU/driver/browser. Progress is saved to localStorage *before* each step, so if a step
// hangs the GPU (OS driver reset) the next page load records that step as the culprit.
//
// Nothing runs on page load. A GPU hang can freeze the whole browser, which may then
// restore or reload this tab; auto-running the next step would hang it again in a loop.
// Every step therefore needs an explicit click.
import init, { WebGpuViewer, init_panic_hook, set_gpu_kernel_variant, set_gpu_traversal } from "./pkg/raytracer_web.js";

const KEY = "raytracer-rs:diag:v4";
const FRAMES = 90;
const SETTLE_TIMEOUT_MS = 15000;

// Ordered from "almost nothing" to "the full demo configuration".
// traversal: "threaded" (web default), "flat" or "stack" (original; hung Chrome/D3D12 on
// AMD RDNA4 in the v3 diagnostics).
const STEPS = [
  { id: "display", label: "Display pass only (no path tracing)", scene: "demo", w: 320, h: 180, trace: false, denoise: false },
  { id: "denoise", label: "Denoiser only (no path tracing)", scene: "demo", w: 320, h: 180, trace: false, denoise: true },
  { id: "stage-brute-mis", label: "Full MIS path tracing, brute-force hit (no BVH)", scene: "demo", w: 320, h: 180, debugStage: 4 },
  // Threaded (stackless) traversal: expected to work.
  { id: "thr-bvh-hit", label: "THREADED BVH: primary hit only", scene: "demo", w: 320, h: 180, depth: 1, integrator: "naive", debugStage: 3, traversal: "threaded" },
  { id: "thr-demo", label: "THREADED BVH: demo, full MIS", scene: "demo", w: 320, h: 180, traversal: "threaded" },
  { id: "thr-cornell", label: "THREADED BVH: cornell (sphere light, shadow rays)", scene: "cornell", w: 320, h: 180, traversal: "threaded" },
  { id: "thr-materials", label: "THREADED BVH: HDRI + GGX materials", scene: "materials", w: 320, h: 180, traversal: "threaded" },
  { id: "thr-cornell-mesh", label: "THREADED BVH: triangles + area light", scene: "cornell-mesh", w: 320, h: 180, traversal: "threaded" },
  { id: "thr-bunny", label: "THREADED BVH: 144k-triangle glass bunny", scene: "bunny", w: 320, h: 180, traversal: "threaded" },
  { id: "thr-full-bunny", label: "THREADED BVH: full size bunny + denoiser", scene: "bunny", w: 948, h: 533, denoise: true, traversal: "threaded" },
  // Flat single-loop stack traversal (native default, faster on huge meshes).
  { id: "flat-bvh-hit", label: "FLAT stack BVH: primary hit only", scene: "demo", w: 320, h: 180, depth: 1, integrator: "naive", debugStage: 3, traversal: "flat" },
  { id: "flat-demo", label: "FLAT stack BVH: demo, full MIS", scene: "demo", w: 320, h: 180, traversal: "flat" },
  { id: "flat-bunny", label: "FLAT stack BVH: bunny", scene: "bunny", w: 320, h: 180, traversal: "flat" },
];

const els = {
  status: document.getElementById("status"),
  rows: document.getElementById("rows"),
  report: document.getElementById("report"),
  canvas: document.getElementById("diag-canvas"),
};

function load() {
  try {
    return JSON.parse(localStorage.getItem(KEY)) || { results: {}, running: null, env: {} };
  } catch (_) {
    return { results: {}, running: null, env: {} };
  }
}
function save(state) {
  localStorage.setItem(KEY, JSON.stringify(state));
}

function render(state) {
  els.rows.innerHTML = "";
  STEPS.forEach((s, i) => {
    const r = state.results[s.id];
    const tr = document.createElement("tr");
    const cls = !r ? "" : r.ok ? "ok" : "bad";
    const text = !r ? (state.running === s.id ? "running…" : "pending") : r.text;
    tr.innerHTML = `<td>${i + 1}</td><td>${s.label}</td><td class="${cls}"></td><td></td>`;
    tr.children[2].textContent = text;
    const btn = document.createElement("button");
    btn.className = "btn";
    btn.textContent = r ? "Re-run" : "Run";
    btn.disabled = busy;
    btn.addEventListener("click", () => runOne(s));
    tr.children[3].appendChild(btn);
    els.rows.appendChild(tr);
  });
  const lines = [
    `raytracer-rs GPU diagnostics`,
    `user agent: ${navigator.userAgent}`,
    ...Object.entries(state.env).map(([k, v]) => `${k}: ${v}`),
    ...STEPS.map((s, i) => {
      const r = state.results[s.id];
      return `${i + 1}. ${s.id}: ${r ? r.text : "pending"}`;
    }),
  ];
  els.report.value = lines.join("\n");
}

const nextFrame = () => new Promise((r) => requestAnimationFrame(r));

async function fetchBytes(url) {
  const resp = await fetch(url);
  if (!resp.ok) throw new Error(`HTTP ${resp.status} for ${url}`);
  return new Uint8Array(await resp.arrayBuffer());
}

async function assetsFor(scene) {
  const needHdr = scene === "materials" || scene === "bunny";
  return {
    hdr: needHdr ? await fetchBytes("./assets/venice_sunset_1k.hdr") : undefined,
    bundle: scene === "bunny" ? await fetchBytes("./scenes/bunny.rtscene") : undefined,
  };
}

async function runStep(step) {
  // Fresh canvas per step: a canvas can only ever be bound to one WebGPU device.
  const canvas = els.canvas.cloneNode(false);
  canvas.width = step.w;
  canvas.height = step.h;
  els.canvas.replaceWith(canvas);
  els.canvas = canvas;

  const { hdr, bundle } = await assetsFor(step.scene);
  // Kernel variant is baked in when the viewer compiles its shader.
  set_gpu_kernel_variant(step.rayCount ?? 1, step.traceInKernel ?? true, step.debugStage ?? 0);
  set_gpu_traversal({ stack: 0, flat: 1, threaded: 2 }[step.traversal ?? "threaded"]);
  const viewer = await WebGpuViewer.create(canvas, step.scene, step.w, step.h, hdr, bundle);
  try {
    viewer.set_max_spp_per_frame(1);
    viewer.set_trace_enabled(step.trace !== false);
    viewer.set_denoiser(!!step.denoise);
    if (step.depth) viewer.set_max_depth(step.depth);
    if (step.integrator) viewer.set_integrator(step.integrator);

    const t0 = performance.now();
    let frames = 0;
    let last = t0;
    while (frames < FRAMES) {
      const now = await nextFrame();
      if (viewer.is_device_lost()) {
        return { ok: false, text: `DEVICE LOST after ${frames} frames: ${viewer.device_lost_message()}` };
      }
      const stats = viewer.render_frame(Math.max(0.1, now - last));
      last = now;
      if (stats) {
        frames++;
        stats.free();
      }
      if (now - t0 > 60000) {
        return { ok: false, text: `TIMEOUT: only ${frames} frames in 60 s` };
      }
    }
    // Wait for the GPU to finish everything we submitted.
    const t1 = performance.now();
    while (viewer.gpu_frames_in_flight() > 0) {
      await nextFrame();
      if (viewer.is_device_lost()) {
        return { ok: false, text: `DEVICE LOST while finishing: ${viewer.device_lost_message()}` };
      }
      if (performance.now() - t1 > SETTLE_TIMEOUT_MS) {
        return { ok: false, text: `GPU did not finish within ${SETTLE_TIMEOUT_MS / 1000} s` };
      }
    }
    const ms = (performance.now() - t0) / frames;
    return { ok: true, text: `OK (${frames} frames, ${ms.toFixed(1)} ms/frame)` };
  } finally {
    viewer.free();
    set_gpu_kernel_variant(1, true, 0);
    set_gpu_traversal(2);
  }
}

let busy = false;
let state = null;

function setStatus(text, cls) {
  els.status.textContent = text;
  els.status.className = cls;
}

async function runOne(step) {
  if (busy) return;
  busy = true;
  setStatus(`Running: ${step.label}…`, "run");
  state.running = step.id;
  save(state); // persisted BEFORE touching the GPU
  render(state);
  let result;
  try {
    result = await runStep(step);
  } catch (err) {
    result = { ok: false, text: `ERROR: ${err && err.message ? err.message : err}` };
  }
  state.results[step.id] = result;
  state.running = null;
  save(state);
  busy = false;
  render(state);
  if (!result.ok && /DEVICE LOST|HUNG/.test(result.text)) {
    setStatus(
      "That step lost the GPU device. Fully close and reopen the browser before running another step.",
      "bad"
    );
  } else {
    const next = STEPS.find((s) => !state.results[s.id]);
    setStatus(next ? `Done. Next pending step: ${next.label}` : "All steps done. Copy the report below.", "ok");
  }
}

async function main() {
  await init({ module_or_path: "./pkg/raytracer_web_bg.wasm" });
  init_panic_hook();

  state = load();
  if (state.running) {
    state.results[state.running] = {
      ok: false,
      text: "HUNG: GPU reset / page died while this step was running",
    };
    state.running = null;
    save(state);
  }
  render(state);

  if (!navigator.gpu) {
    els.status.textContent = "navigator.gpu is missing: this browser has no WebGPU.";
    els.status.className = "bad";
    return;
  }
  const adapter = await navigator.gpu.requestAdapter({ powerPreference: "high-performance" });
  if (!adapter) {
    els.status.textContent =
      "WebGPU adapter unavailable. If the GPU just reset, the browser has blocked WebGPU for this site: " +
      "fully close and reopen the browser, then reload this page to continue.";
    els.status.className = "bad";
    return;
  }
  const info = adapter.info || {};
  state.env.adapter = [info.vendor, info.architecture, info.device, info.description].filter(Boolean).join(" | ");
  state.env.features = [...adapter.features].sort().join(", ");
  save(state);
  render(state);

  const next = STEPS.find((s) => !state.results[s.id]);
  setStatus(
    next
      ? `Ready. Click "Run" on a step (next pending: ${next.label}). Nothing runs automatically.`
      : "All steps done. Copy the report below.",
    "ok"
  );
}

document.getElementById("copy-btn").addEventListener("click", async () => {
  els.report.select();
  try {
    await navigator.clipboard.writeText(els.report.value);
  } catch (_) {
    document.execCommand("copy");
  }
});
document.getElementById("all-btn").addEventListener("click", async () => {
  // Explicit click only. Stops at the first failure. Nothing resumes on reload.
  for (const s of STEPS) {
    if (state.results[s.id]) continue;
    await runOne(s);
    if (!state.results[s.id].ok) break;
  }
});
document.getElementById("next-btn").addEventListener("click", () => {
  const next = STEPS.find((s) => !state.results[s.id]);
  if (next) runOne(next);
});
document.getElementById("reset-btn").addEventListener("click", () => {
  localStorage.removeItem(KEY);
  window.location.reload();
});

main().catch((err) => {
  els.status.textContent = `Diagnostics failed: ${err && err.message ? err.message : err}`;
  els.status.className = "bad";
  console.error(err);
});
