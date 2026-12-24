import init, {
  CpuCoordinator,
  WebGpuViewer,
  init_panic_hook,
  set_gpu_traversal,
} from "./pkg/raytracer_web.js";
import { downloadAll, getAsset, loadFileList, unpackScene } from "./assets.js";
import { createAutoScale } from "./autoscale.js";
import { setupExplain } from "./explain.js";
import { setupPlay } from "./play.js";
import { setupTour } from "./tour.js";

// GPU BVH traversal: threaded (stackless) by default on the web. The stack traversal hung
// AMD RDNA4 GPUs under Chrome's D3D12 backend; threaded has no arrays and a loop that
// terminates by construction, and is also the fastest on the web scenes.
// Override with ?traversal=flat|stack|threaded.
const TRAVERSAL_MODES = { stack: 0, flat: 1, threaded: 2 };

const WASM_URL = "./pkg/raytracer_web_bg.wasm?v=__BUILD__";

const els = {
  canvas: document.getElementById("rt-canvas"),
  viewportWrap: document.getElementById("viewport-wrap"),
  backendBanner: document.getElementById("backend-banner"),
  adapterInfo: document.getElementById("adapter-info"),
  loadingOverlay: document.getElementById("loading-overlay"),
  loadingText: document.getElementById("loading-text"),
  progressWrap: document.getElementById("progress-wrap"),
  progressBar: document.getElementById("progress-bar"),
  sceneSelect: document.getElementById("scene-select"),
  envSelect: document.getElementById("env-select"),
  integratorSelect: document.getElementById("integrator-select"),
  denoiseToggle: document.getElementById("denoise-toggle"),
  temporalToggle: document.getElementById("temporal-toggle"),
  temporalRow: document.getElementById("temporal-row"),
  restirToggle: document.getElementById("restir-toggle"),
  exposureSlider: document.getElementById("exposure-slider"),
  exposureValue: document.getElementById("exposure-value"),
  scaleSlider: document.getElementById("scale-slider"),
  raysSlider: document.getElementById("rays-slider"),
  bouncesSlider: document.getElementById("bounces-slider"),
  bouncesValue: document.getElementById("bounces-value"),
  dofToggle: document.getElementById("dof-toggle"),
  apertureSlider: document.getElementById("aperture-slider"),
  apertureValue: document.getElementById("aperture-value"),
  apertureGroup: document.getElementById("aperture-group"),
  focusSlider: document.getElementById("focus-slider"),
  focusValue: document.getElementById("focus-value"),
  focusGroup: document.getElementById("focus-group"),
  targetSelect: document.getElementById("target-select"),
  fogSlider: document.getElementById("fog-slider"),
  fogValue: document.getElementById("fog-value"),
  fogGSlider: document.getElementById("fog-g-slider"),
  fogGValue: document.getElementById("fog-g-value"),
  fogGGroup: document.getElementById("fog-g-group"),
  copyLinkBtn: document.getElementById("copy-link-btn"),
  focusReticle: document.getElementById("focus-reticle"),
  toast: document.getElementById("toast"),
  hud: document.querySelector(".hud-stats"),
  raysValue: document.getElementById("rays-value"),
  resSelect: document.getElementById("res-select"),
  scaleGroup: document.getElementById("scale-group"),
  fullscreenBtn: document.getElementById("fullscreen-btn"),
  scaleValue: document.getElementById("scale-value"),
  savePngBtn: document.getElementById("save-png-btn"),
  resetBtn: document.getElementById("reset-btn"),
  statSpp: document.getElementById("stat-spp"),
  statFps: document.getElementById("stat-fps"),
  statMrays: document.getElementById("stat-mrays"),
  statRes: document.getElementById("stat-res"),
  statMode: document.getElementById("stat-mode"),
};

// Set when the WebGPU device is lost (e.g. the Windows GPU watchdog / TDR reset the
// driver). Survives a reload of the same tab so the next load can explain what
// happened and start in a lighter "safe mode".
//
// Crash-loop safety: when the GPU hangs, the whole browser can freeze (it composites its
// own UI on the GPU) and may then restore or reload this tab. If the page auto-started
// WebGPU again, it would hang again in a loop. So after a GPU reset the flag below lives
// in localStorage (survives browser restarts) and the page starts on the CPU; WebGPU is
// only retried after an explicit click. The click's permission is single-use and is
// consumed *before* touching the GPU, so a restored/reloaded tab can never retry by itself.
const GPU_LOST_KEY = "raytracer-rs:gpu-lost";
const TRY_GPU_KEY = "raytracer-rs:try-gpu-once";
const SAFE_MODE_SCALE = 0.5;
const SAFE_MODE_CLEAR_MS = 30000;

function gpuLostBefore() {
  try {
    return localStorage.getItem(GPU_LOST_KEY) !== null;
  } catch (_) {
    return false;
  }
}

function setGpuLostFlag(on) {
  try {
    if (on) localStorage.setItem(GPU_LOST_KEY, String(Date.now()));
    else localStorage.removeItem(GPU_LOST_KEY);
    sessionStorage.removeItem(GPU_LOST_KEY); // legacy location
  } catch (_) {
    /* storage unavailable (private mode): ignore */
  }
}

/// Read and immediately clear the one-shot "user clicked Try WebGPU" permission.
function consumeTryGpuOnce() {
  try {
    const v = sessionStorage.getItem(TRY_GPU_KEY) !== null;
    sessionStorage.removeItem(TRY_GPU_KEY);
    return v;
  } catch (_) {
    return false;
  }
}

function requestGpuRetry() {
  try {
    sessionStorage.setItem(TRY_GPU_KEY, "1");
  } catch (_) {
    /* ignore */
  }
  window.location.reload();
}

function showGpuLostOverlay(message) {
  els.loadingOverlay.classList.remove("hidden");
  els.loadingOverlay.querySelector(".spinner")?.remove();
  els.loadingText.textContent = "";
  const box = document.createElement("div");
  box.className = "gpu-lost";
  const title = document.createElement("strong");
  title.textContent = "The GPU driver was reset (WebGPU device lost).";
  const detail = document.createElement("p");
  detail.textContent =
    "This usually means the GPU took too long on a frame and the OS reset the driver " +
    "(Windows TDR). Reloading switches to the CPU renderer; you can then retry WebGPU in safe mode " +
    "(lower resolution, 1 sample per frame) with a button. " +
    "If WebGPU stays unavailable after reloading, the browser has blocked it for this site " +
    "after the crash: fully close and reopen the browser to re-enable it.";
  const reason = document.createElement("p");
  reason.className = "gpu-lost-reason";
  reason.textContent = message ? `Details: ${message}` : "";
  const btn = document.createElement("button");
  btn.className = "btn btn-primary";
  btn.textContent = "Reload (CPU mode)";
  btn.addEventListener("click", () => window.location.reload());
  const diag = document.createElement("a");
  diag.className = "btn";
  diag.href = "./diag.html";
  diag.textContent = "Run GPU diagnostics";
  diag.style.marginLeft = "0.5rem";
  box.append(title, detail, reason, btn, diag);
  els.loadingText.replaceWith(box);
}

const BUILTIN_NO_BUNDLE = new Set(["playground", "demo", "cornell", "cornell-mesh", "many-lights", "prism", "materials"]);
// A glTF model the user opened or dropped: { name, rtgl } (see packGltfFiles).
let customModel = null;

const FALLBACK_DEFAULT_ENV = {
  custom: "studio_small_09_1k.hdr",
  materials: "venice_sunset_1k.hdr",
  breakfast_room: "kloofendal_48d_partly_cloudy_puresky_1k.hdr",
  fireplace_room: "venice_sunset_1k.hdr",
  living_room: "kloofendal_48d_partly_cloudy_puresky_1k.hdr",
  lost_empire: "kloofendal_48d_partly_cloudy_puresky_1k.hdr",
  sportsCar: "studio_small_09_1k.hdr",
  mori_knob: "studio_small_09_1k.hdr",
  dragon: "venice_sunset_1k.hdr",
};
const manifestMap = new Map();

function formatTris(tris) {
  if (tris >= 1_000_000) return `${(tris / 1_000_000).toFixed(2)}M tris`;
  if (tris >= 1000) return `${Math.round(tris / 1000)}k tris`;
  return `${tris} tris`;
}

function formatBytesMb(bytes) {
  return `${(bytes / (1024 * 1024)).toFixed(1)} MB`;
}

async function loadManifest() {
  try {
    const resp = await fetch("./scenes/manifest.json?v=__BUILD__");
    if (!resp.ok) return;
    const list = await resp.json();
    for (const item of list) {
      manifestMap.set(item.id, item);
      const opt = els.sceneSelect.querySelector(`option[value="${item.id}"]`);
      if (opt) {
        opt.textContent = `${item.title} — ${formatTris(item.tris)}, ${formatBytesMb(item.bundle_bytes)}`;
      }
    }
  } catch (err) {
    console.warn("Could not load scene manifest:", err);
  }
}

/// A file's bytes, with the loading sheet if it has to be downloaded first.
function fetchAssetBytes(url, label = "Downloading") {
  return getAsset(url, (received, total) => {
    const pct = total > 0 ? Math.min(100, Math.round((received / total) * 100)) : null;
    const size = total > 0 ? `${formatBytesMb(received)} / ${formatBytesMb(total)}` : formatBytesMb(received);
    setLoading(true, `${label}… ${size}`, pct);
  });
}
/// Fetch every scene and environment ahead of time, showing progress in the Scene tab.
async function downloadEverything() {
  if (navigator.connection?.saveData) return; // the user asked for less traffic
  const box = document.getElementById("preload");
  const text = document.getElementById("preload-text");
  const bar = document.getElementById("preload-bar");
  const first = ["breakfast_room", "dragon"].flatMap((s) => {
    const env = manifestMap.get(s)?.default_env ?? FALLBACK_DEFAULT_ENV[s];
    return [`./scenes/${s}.rtscene`, `./assets/${env}`];
  });
  const ok = await downloadAll(first, ({ done, count, bytes, total }) => {
    if (done < count) box.classList.remove("hidden");
    text.textContent = `Downloading all scenes… ${formatBytesMb(bytes)} of ${formatBytesMb(total)}`;
    bar.style.width = `${(100 * bytes) / total}%`;
    box.dataset.done = String(done);
  });
  box.dataset.state = ok ? "ready" : "incomplete";
  text.textContent = ok ? "All scenes and environments are ready" : "Some scenes will load when you open them";
  setTimeout(() => box.classList.add("hidden"), 4000);
}

async function loadSceneAssets(sceneId, envChoice = "default") {
  let hdrBytes = undefined;
  let rtsceneBytes = undefined;
  let envOverride = "default";

  if (sceneId === "custom") {
    if (!customModel) throw new Error("No model opened");
    rtsceneBytes = customModel.rtgl;
  } else if (!BUILTIN_NO_BUNDLE.has(sceneId)) {
    const meta = manifestMap.get(sceneId);
    const label = meta ? `Downloading ${meta.title}` : `Downloading ${sceneId}`;
    rtsceneBytes = await fetchAssetBytes(`./scenes/${sceneId}.rtscene`, label);
  }

  if (envChoice === "sky") {
    envOverride = "sky";
  } else if (envChoice && envChoice !== "default") {
    envOverride = "hdr";
    hdrBytes = await fetchAssetBytes(`./assets/${envChoice}`, "Downloading environment");
  } else {
    const defaultHdr = manifestMap.get(sceneId)?.default_env ?? FALLBACK_DEFAULT_ENV[sceneId] ?? null;
    if (defaultHdr) {
      hdrBytes = await fetchAssetBytes(`./assets/${defaultHdr}`, "Downloading environment");
    }
  }
  return { hdrBytes, rtsceneBytes, envOverride };
}

// --- glTF import -------------------------------------------------------------------------
// The page decodes every image with the browser (PNG, JPEG, WebP...), downsizes large ones so
// all textures fit the GPU texture atlas, inlines external .bin buffers as data URIs, and
// packs everything into an "RTGL" container the Rust loader understands
// (see src/gltf.rs: unpack_rtgl). Nothing leaves the user's machine.
const GLB_MAGIC = 0x46546c67;

function dataUrlOf(bytes) {
  return new Promise((resolve, reject) => {
    const r = new FileReader();
    r.onload = () => resolve(String(r.result).replace(/^data:[^;]*;/, "data:application/octet-stream;"));
    r.onerror = () => reject(r.error);
    r.readAsDataURL(new Blob([bytes]));
  });
}

async function bytesOfDataUri(uri) {
  return new Uint8Array(await (await fetch(uri)).arrayBuffer());
}

async function packGltfFiles(fileList) {
  const files = [...fileList];
  const byName = new Map(files.map((f) => [f.name.toLowerCase(), f]));
  const lookup = (uri) => byName.get(decodeURIComponent(uri).split(/[\\/]/).pop().toLowerCase());
  const main = files.find((f) => /\.(glb|gltf)$/i.test(f.name));
  if (!main) throw new Error("Choose a .glb or .gltf file");
  let gltfBytes = new Uint8Array(await main.arrayBuffer());
  let json = null;
  let bin = null;
  if (/\.glb$/i.test(main.name)) {
    const dv = new DataView(gltfBytes.buffer, gltfBytes.byteOffset, gltfBytes.byteLength);
    if (gltfBytes.byteLength < 20 || dv.getUint32(0, true) !== GLB_MAGIC) throw new Error("Not a valid .glb file");
    let off = 12;
    while (off + 8 <= gltfBytes.byteLength) {
      const len = dv.getUint32(off, true);
      const type = dv.getUint32(off + 4, true);
      const data = gltfBytes.subarray(off + 8, off + 8 + len);
      if (type === 0x4e4f534a) json = JSON.parse(new TextDecoder().decode(data));
      else if (type === 0x004e4942 && !bin) bin = data;
      off += 8 + len;
    }
    if (!json) throw new Error("GLB has no JSON chunk");
  } else {
    json = JSON.parse(new TextDecoder().decode(gltfBytes));
    for (const b of json.buffers || []) {
      if (b.uri && !b.uri.startsWith("data:")) {
        const f = lookup(b.uri);
        if (!f) throw new Error(`Missing ${b.uri}: open it together with the .gltf`);
        b.uri = await dataUrlOf(new Uint8Array(await f.arrayBuffer()));
      }
    }
    gltfBytes = new TextEncoder().encode(JSON.stringify(json));
  }

  const bufferCache = new Map();
  const bufferBytes = async (i) => {
    if (bufferCache.has(i)) return bufferCache.get(i);
    const b = (json.buffers || [])[i];
    const data = !b?.uri ? bin : await bytesOfDataUri(b.uri);
    bufferCache.set(i, data);
    return data;
  };

  const images = json.images || [];
  const maxDim = images.length > 8 ? 1024 : 2048;
  const decoded = [];
  for (let i = 0; i < images.length; i++) {
    setLoading(true, `Decoding textures… ${i + 1} / ${images.length}`, Math.round(((i + 1) / images.length) * 100));
    const im = images[i];
    let bytes = null;
    let mime = im.mimeType || "";
    try {
      if (im.bufferView !== undefined) {
        const bv = json.bufferViews[im.bufferView];
        const buf = await bufferBytes(bv.buffer);
        const o = bv.byteOffset || 0;
        bytes = buf.subarray(o, o + bv.byteLength);
      } else if (im.uri && im.uri.startsWith("data:")) {
        mime = im.uri.slice(5, im.uri.indexOf(";"));
        bytes = await bytesOfDataUri(im.uri);
      } else if (im.uri) {
        const f = lookup(im.uri);
        if (!f) {
          console.warn(`glTF image ${im.uri} not provided; using the material colour`);
          continue;
        }
        bytes = new Uint8Array(await f.arrayBuffer());
        mime = mime || f.type;
      }
      if (!bytes) continue;
      const bmp = await createImageBitmap(new Blob([bytes], { type: mime }), {
        colorSpaceConversion: "none",
        premultiplyAlpha: "none",
      });
      const scale = Math.min(1, maxDim / Math.max(bmp.width, bmp.height));
      const w = Math.max(1, Math.round(bmp.width * scale));
      const h = Math.max(1, Math.round(bmp.height * scale));
      const canvas = new OffscreenCanvas(w, h);
      const ctx = canvas.getContext("2d", { colorSpace: "srgb" });
      ctx.drawImage(bmp, 0, 0, w, h);
      bmp.close();
      decoded.push({ index: i, w, h, rgba: ctx.getImageData(0, 0, w, h).data });
    } catch (err) {
      console.warn(`glTF image ${i} could not be decoded (${mime}):`, err);
    }
  }

  let total = 16 + gltfBytes.byteLength;
  for (const d of decoded) total += 12 + d.rgba.byteLength;
  const out = new Uint8Array(total);
  const dv = new DataView(out.buffer);
  out.set([0x52, 0x54, 0x47, 0x4c], 0); // "RTGL"
  dv.setUint32(4, 1, true);
  dv.setUint32(8, gltfBytes.byteLength, true);
  out.set(gltfBytes, 12);
  let p = 12 + gltfBytes.byteLength;
  dv.setUint32(p, decoded.length, true);
  p += 4;
  for (const d of decoded) {
    dv.setUint32(p, d.index, true);
    dv.setUint32(p + 4, d.w, true);
    dv.setUint32(p + 8, d.h, true);
    out.set(d.rgba, p + 12);
    p += 12 + d.rgba.byteLength;
  }
  return { name: main.name, rtgl: out };
}

function setLoading(show, text = "Loading…", progressPct = null) {
  els.loadingText.textContent = text;
  els.loadingOverlay.classList.toggle("hidden", !show);
  if (els.progressWrap && els.progressBar) {
    const showBar = show && typeof progressPct === "number" && !Number.isNaN(progressPct);
    els.progressWrap.classList.toggle("hidden", !showBar);
    if (showBar) {
      els.progressBar.style.width = `${Math.max(0, Math.min(100, progressPct))}%`;
    }
  }
}

// --- Resolution ---------------------------------------------------------------------
// "fit" renders at the viewport's size in *device* pixels (sharp on HiDPI screens) times
// the render-scale slider; presets render at a fixed 16:9 size and the canvas is scaled
// to fit on screen. Everything is clamped to what the backend can hold: the GPU's
// per-pixel buffer limits (queried from the device) or 1080p on the CPU fallback.
const RES_KEY = "raytracer-rs:resolution";

// --- Rays per pixel ---------------------------------------------------------------------
// Slider positions map to samples (camera rays / light paths) per pixel per frame;
// 0 = Auto (adaptive pacing). The CPU fallback is capped lower because it is far slower.
const RAYS_KEY = "raytracer-rs:rays-per-pixel";
const RAYS_STEPS = [0, 1, 2, 4, 8, 16, 32];
const CPU_MAX_RAYS = 8;

// --- Max bounces / render target / depth of field / share links -------------------------
const BOUNCES_KEY = "raytracer-rs:max-bounces";
// Aperture slider 1..100 maps to a lens diameter of 0.15% .. 15% of the focus distance, so
// the amount of blur means the same thing in a 0.5-unit dragon scene and in Sponza.
const APERTURE_SCALE = 0.0015;
// Render target ("Stop At"): 0 = never. Module-level so the HUD can show the done state.
let renderTarget = 0;

function formatDistance(d) {
  if (!Number.isFinite(d) || d <= 0) return "—";
  return d < 10 ? d.toFixed(2) : d < 1000 ? d.toFixed(1) : d.toFixed(0);
}

let toastTimer = 0;
function showToast(text, ms = 1600) {
  els.toast.textContent = text;
  els.toast.classList.add("show");
  clearTimeout(toastTimer);
  toastTimer = setTimeout(() => els.toast.classList.remove("show"), ms);
}
const MAX_FIT_WIDTH = 3840;
const CPU_MAX_PIXELS = 1920 * 1080;
const resLimits = { maxPixels: 1280 * 720, maxDim: 8192 }; // conservative until known

function parsePreset(value) {
  const m = /^(\d+)x(\d+)$/.exec(value || "");
  return m ? { w: parseInt(m[1], 10), h: parseInt(m[2], 10) } : null;
}

function clampToLimits(w, h) {
  let f = 1;
  if (w * h > resLimits.maxPixels) f = Math.min(f, Math.sqrt(resLimits.maxPixels / (w * h)));
  if (w > resLimits.maxDim) f = Math.min(f, resLimits.maxDim / w);
  if (h > resLimits.maxDim) f = Math.min(f, resLimits.maxDim / h);
  return { w: Math.max(160, Math.floor(w * f)), h: Math.max(90, Math.floor(h * f)) };
}

// Follows the GPU's speed when the resolution is "auto" (see autoscale.js).
let resizeBeforeDrawing = false; // resizing clears the canvas, so draw right after
const autoScale = createAutoScale(() => {
  resizeBeforeDrawing = true;
});
const fitsWindow = () => els.resSelect.value === "fit" || els.resSelect.value === "auto";

function computeCanvasSize(scale) {
  const preset = parsePreset(els.resSelect.value);
  if (preset) return clampToLimits(preset.w, preset.h);
  const rect = els.viewportWrap.getBoundingClientRect();
  const dpr = Math.max(1, window.devicePixelRatio || 1);
  const cssW = Math.max(320, Math.round(rect.width || 960));
  const auto = els.resSelect.value === "auto" ? autoScale.factor : 1;
  const baseW = Math.min(MAX_FIT_WIDTH, Math.round(cssW * dpr * scale * auto));
  return clampToLimits(Math.max(160, baseW), Math.max(90, Math.round((baseW * 9) / 16)));
}

/// Grey out presets the active backend cannot hold.
function refreshResolutionOptions(backendLabel) {
  for (const opt of els.resSelect.options) {
    const p = parsePreset(opt.value);
    if (!p) continue;
    if (!opt.dataset.label) opt.dataset.label = opt.textContent;
    const tooBig = p.w * p.h > resLimits.maxPixels || p.w > resLimits.maxDim;
    opt.disabled = tooBig;
    opt.textContent = tooBig ? `${opt.dataset.label} (exceeds ${backendLabel} limit)` : opt.dataset.label;
  }
  if (els.resSelect.selectedOptions[0]?.disabled) els.resSelect.value = "fit";
  els.scaleGroup.classList.toggle("disabled", !fitsWindow());
  els.scaleSlider.disabled = !fitsWindow();
}

function saveCanvasPng(canvas, sceneId, spp) {
  canvas.toBlob((blob) => {
    if (!blob) return;
    const url = URL.createObjectURL(blob);
    const a = document.createElement("a");
    a.href = url;
    a.download = `raytracer-${sceneId}-${spp}spp.png`;
    document.body.appendChild(a);
    a.click();
    a.remove();
    setTimeout(() => URL.revokeObjectURL(url), 1000);
  }, "image/png");
}

function updateStatsUi(stats) {
  const done = renderTarget > 0 && stats.spp >= renderTarget;
  els.statSpp.textContent = done ? `${stats.spp} ✓` : String(stats.spp);
  els.hud.classList.toggle("done", done);
  els.statFps.textContent = stats.fps.toFixed(1);
  els.statMrays.textContent = `${stats.mrays_per_sec.toFixed(2)} Mrays/s`;
  els.statMrays.dataset.totalRays = String(stats.total_rays); // exposed for verification
  els.statMode.textContent = stats.orbit_mode ? "orbit" : "fly";
  els.denoiseToggle.checked = stats.denoiser_enabled;
  if (els.temporalToggle && typeof stats.temporal_enabled === "boolean") {
    els.temporalToggle.checked = stats.temporal_enabled;
  }
  els.temporalRow?.classList.toggle("disabled", !stats.denoiser_enabled);
  if (els.restirToggle && typeof stats.restir_enabled === "boolean") {
    els.restirToggle.checked = stats.restir_enabled;
  }
  if (els.integratorSelect.value !== stats.integrator) {
    els.integratorSelect.value = stats.integrator;
  }
  const ev = Number(stats.exposure_ev);
  if (Math.abs(parseFloat(els.exposureSlider.value) - ev) > 0.01) {
    els.exposureSlider.value = ev.toFixed(1);
  }
  els.exposureValue.textContent = `${ev >= 0 ? "+" : ""}${ev.toFixed(2)} EV`;
}

async function main() {
  const params = new URLSearchParams(window.location.search);
  const forceCpu = params.get("backend") === "cpu";
  const initialScene = els.sceneSelect.querySelector(`option[value="${params.get("scene")}"]`)
    ? params.get("scene")
    : forceCpu || !navigator.gpu || gpuLostBefore() ? "demo" : "playground";
  els.sceneSelect.value = initialScene;
  const initialEnv = els.envSelect.querySelector(`option[value="${params.get("env")}"]`)
    ? params.get("env")
    : "default";
  els.envSelect.value = initialEnv;

  await Promise.all([init({ module_or_path: WASM_URL }), loadManifest(), loadFileList()]);
  init_panic_hook();
  const traversalName = params.get("traversal") in TRAVERSAL_MODES ? params.get("traversal") : "threaded";
  set_gpu_traversal(TRAVERSAL_MODES[traversalName]);

  const tryGpuOnce = consumeTryGpuOnce(); // consumed before any GPU work
  const gpuPaused = gpuLostBefore() && !tryGpuOnce && !forceCpu;
  const safeMode = gpuLostBefore() && tryGpuOnce && !forceCpu;

  // Initial resolution: ?res=WxH|fit, else the last choice, else "fit".
  const savedRes = params.get("res") || (() => {
    try { return localStorage.getItem(RES_KEY); } catch (_) { return null; }
  })();
  if (savedRes && [...els.resSelect.options].some((o) => o.value === savedRes)) {
    els.resSelect.value = savedRes;
  }
  if (safeMode) els.resSelect.value = "fit";
  if (safeMode) {
    els.scaleSlider.value = String(Math.min(parseFloat(els.scaleSlider.value), SAFE_MODE_SCALE));
    els.scaleValue.textContent = `${Math.round(parseFloat(els.scaleSlider.value) * 100)}%`;
  }
  let scale = parseFloat(els.scaleSlider.value);
  let { w, h } = computeCanvasSize(scale);
  els.canvas.width = w;
  els.canvas.height = h;
  els.statRes.textContent = `${w}×${h}`;

  let backendMode = "cpu";
  let cpuRaysPerPass = 1;
  let gpuViewer = null;
  let cpuCoord = null;
  let cpuCtx2d = null;
  let workers = [];
  let pendingWorkers = 0;
  let passStartMs = 0;
  let sceneSwitching = false;
  let pendingPngSave = false;
  let activeSceneId = initialScene;
  let activeEnvChoice = initialEnv;
  let fallbackReason = forceCpu
    ? "forced via ?backend=cpu"
    : gpuPaused
      ? "WebGPU paused after a GPU reset on this device"
      : "WebGPU unavailable";

  const initialAssets = await loadSceneAssets(initialScene, initialEnv);

  let gpuAdapterLabel = "";
  if (!forceCpu && !gpuPaused && navigator.gpu) {
    try {
      const probeAdapter = await navigator.gpu.requestAdapter({
        powerPreference: "high-performance",
      });
      if (!probeAdapter) {
        fallbackReason = safeMode
          ? "WebGPU was disabled for this site after a GPU driver reset; fully restart the browser to re-enable it"
          : "no WebGPU adapter";
      } else {
        const info = probeAdapter.info || {};
        gpuAdapterLabel =
          info.description ||
          [info.vendor, info.architecture, info.device].filter(Boolean).join(" ") ||
          "";
        setLoading(true, "Compiling WGSL shaders & building BVH…");
        gpuViewer = await WebGpuViewer.create(
          els.canvas,
          initialScene,
          w,
          h,
          initialAssets.hdrBytes,
          await unpackScene(initialAssets.rtsceneBytes),
          initialAssets.envOverride
        );
        backendMode = "webgpu";
        if (safeMode) gpuViewer.set_max_spp_per_frame(1);
      }
    } catch (err) {
      console.warn("WebGPU init failed, falling back to CPU workers:", err);
      fallbackReason = "WebGPU init failed";
      // Replace canvas so 2d context can be acquired cleanly if webgpu locked it
      const fresh = els.canvas.cloneNode(false);
      els.canvas.replaceWith(fresh);
      els.canvas = fresh;
    }
  }

  if (backendMode === "webgpu") {
    const adapterName = gpuAdapterLabel
      ? `${gpuAdapterLabel} (WebGPU)`
      : gpuViewer.adapter_name();
    els.backendBanner.textContent = safeMode
      ? "Backend: WebGPU (safe mode after GPU reset)"
      : "Backend: WebGPU";
    els.backendBanner.className = "banner banner-webgpu";
    if (safeMode) {
      // Leave safe mode once rendering has been stable for a while.
      setTimeout(() => {
        if (gpuViewer && !gpuViewer.is_device_lost()) setGpuLostFlag(false);
      }, SAFE_MODE_CLEAR_MS);
    }
    els.adapterInfo.textContent = adapterName;
  } else {
    // Default CPU scale slightly lighter on first load if user didn't drag it, or keep current
    const numWorkers = Math.max(1, navigator.hardwareConcurrency || 4);
    els.backendBanner.textContent = `Backend: CPU (${numWorkers} Web Workers — ${fallbackReason})`;
    els.backendBanner.className = "banner banner-cpu";
    els.adapterInfo.textContent = `${numWorkers} WASM Workers`;
    if (gpuPaused) {
      const retry = document.createElement("button");
      retry.className = "btn btn-primary";
      retry.textContent = "Try WebGPU (safe mode)";
      retry.style.marginLeft = "0.75rem";
      retry.title = "Retry GPU rendering at half resolution, 1 sample per frame";
      retry.addEventListener("click", requestGpuRetry);
      els.backendBanner.after(retry);
    }

    setLoading(true, `Starting ${numWorkers} CPU Web Workers…`);
    cpuCtx2d = els.canvas.getContext("2d");
    cpuCoord = new CpuCoordinator(
      initialScene,
      w,
      h,
      initialAssets.hdrBytes,
      initialAssets.rtsceneBytes,
      initialAssets.envOverride
    );

    workers = await Promise.all(
      Array.from({ length: numWorkers }, (_, idx) => {
        return new Promise((resolve, reject) => {
          const worker = new Worker("./worker.js?v=__BUILD__", { type: "module" });
          const onMsg = (ev) => {
            if (ev.data.type === "ready") {
              worker.removeEventListener("message", onMsg);
              resolve(worker);
            } else if (ev.data.type === "error") {
              reject(new Error(ev.data.error));
            }
          };
          worker.addEventListener("message", onMsg);
          worker.onerror = (err) => reject(err);
          worker.postMessage({ type: "init", workerId: idx, wasmUrl: WASM_URL });
        });
      })
    );

    let sceneReqId = 1;
    async function broadcastSceneToWorkers(sceneId, assets) {
      const reqId = ++sceneReqId;
      const aspect = els.canvas.width / els.canvas.height;
      await Promise.all(
        workers.map((worker) => {
          return new Promise((resolve, reject) => {
            const onMsg = (ev) => {
              if (ev.data.type === "scene_ready" && ev.data.requestId === reqId) {
                worker.removeEventListener("message", onMsg);
                resolve();
              } else if (ev.data.type === "error" && ev.data.requestId === reqId) {
                worker.removeEventListener("message", onMsg);
                reject(new Error(ev.data.error));
              }
            };
            worker.addEventListener("message", onMsg);
            const hdrCopy = assets.hdrBytes ? assets.hdrBytes.slice().buffer : null;
            const rtsceneCopy = assets.rtsceneBytes ? assets.rtsceneBytes.slice().buffer : null;
            const transfers = [];
            if (hdrCopy) transfers.push(hdrCopy);
            if (rtsceneCopy) transfers.push(rtsceneCopy);
            worker.postMessage(
              {
                type: "set_scene",
                requestId: reqId,
                sceneId,
                aspect,
                hdrBytes: hdrCopy,
                rtsceneBytes: rtsceneCopy,
                envOverride: assets.envOverride,
              },
              transfers
            );
          });
        })
      );
    }

    function paintCpuCanvas() {
      const cw = els.canvas.width;
      const ch = els.canvas.height;
      const rgba = cpuCoord.tonemap_rgba();
      const imgData = new ImageData(new Uint8ClampedArray(rgba.buffer), cw, ch);
      cpuCtx2d.putImageData(imgData, 0, 0);
    }

    function dispatchCpuPass() {
      if (sceneSwitching || pendingWorkers > 0) return;
      if (renderTarget > 0) {
        const st = cpuCoord.stats();
        const reached = st.spp >= renderTarget;
        st.free();
        if (reached) return; // render target reached: stay idle until reset / target change
      }
      const generation = cpuCoord.generation();
      const passIdx = cpuCoord.pass_idx();
      const integratorId = cpuCoord.integrator_id();
      const camParams = cpuCoord.camera_params();
      const cw = els.canvas.width;
      const ch = els.canvas.height;
      passStartMs = performance.now();
      pendingWorkers = workers.length;

      for (let id = 0; id < workers.length; id++) {
        workers[id].postMessage({
          type: "render",
          workerId: id,
          numWorkers: workers.length,
          width: cw,
          height: ch,
          generation,
          passIdx,
          spp: cpuRaysPerPass,
          integratorId,
          camParams,
        });
      }
    }

    for (const worker of workers) {
      worker.addEventListener("message", (ev) => {
        const msg = ev.data;
        if (msg.type !== "rows_done") return;
        if (msg.generation !== cpuCoord.generation()) {
          // Stale pass from before reset/movement
          if (pendingWorkers > 0) pendingWorkers--;
          if (pendingWorkers === 0 && !sceneSwitching) {
            dispatchCpuPass();
          }
          return;
        }
        cpuCoord.ingest_worker_rows(
          msg.generation,
          msg.workerId,
          workers.length,
          msg.spp,
          new Float32Array(msg.rgbBuffer),
          new Float32Array(msg.aovBuffer),
          msg.rays
        );
        pendingWorkers--;
        if (pendingWorkers === 0) {
          cpuCoord.finish_pass(performance.now() - passStartMs);
          paintCpuCanvas();
          const stats = cpuCoord.stats();
          updateStatsUi(stats);
          if (pendingPngSave || stats.screenshot_requested) {
            pendingPngSave = false;
            saveCanvasPng(els.canvas, activeSceneId, stats.spp);
          }
          if (!sceneSwitching) {
            setTimeout(dispatchCpuPass, 0);
          }
        }
      });
    }

    // Store helper on window-local closure for scene switching / resize
    main._cpuHooks = { broadcastSceneToWorkers, dispatchCpuPass, paintCpuCanvas };
    setLoading(true, "Building BVH in CPU workers…");
    await broadcastSceneToWorkers(initialScene, initialAssets);
    dispatchCpuPass();
  }

  setLoading(false);

  const activeController = () => (backendMode === "webgpu" ? gpuViewer : cpuCoord);

  function bindInputListeners(canvas) {
    canvas.addEventListener("contextmenu", (e) => e.preventDefault());

    canvas.addEventListener("mousedown", (e) => {
      canvas.focus();
      if (play.pointerDown(e.clientX, e.clientY, e.button)) return;
      activeController().on_mouse_button(e.button, true);
    });

    window.addEventListener("mouseup", (e) => {
      play.pointerUp(e.clientX, e.clientY, e.button);
      activeController().on_mouse_button(e.button, false);
    });

    window.addEventListener("mousemove", (e) => {
      if (play.pointerMove(e.clientX, e.clientY)) return;
      const rect = els.canvas.getBoundingClientRect();
      activeController().on_pointer_move(e.clientX - rect.left, e.clientY - rect.top);
    });

    canvas.addEventListener(
      "wheel",
      (e) => {
        e.preventDefault();
        const deltaLines = e.deltaMode === 1 ? -e.deltaY : -e.deltaY / 40.0;
        if (play.wheel(deltaLines)) return;
        activeController().on_wheel(deltaLines);
      },
      { passive: false }
    );

    let lastTouch = null;
    canvas.addEventListener(
      "touchstart",
      (e) => {
        if (e.touches.length === 1) {
          lastTouch = { x: e.touches[0].clientX, y: e.touches[0].clientY };
          play.pointerDown(lastTouch.x, lastTouch.y, 0);
        }
      },
      { passive: true }
    );

    canvas.addEventListener(
      "touchmove",
      (e) => {
        if (e.touches.length === 1 && lastTouch) {
          e.preventDefault();
          const t = e.touches[0];
          const dx = t.clientX - lastTouch.x;
          const dy = t.clientY - lastTouch.y;
          lastTouch = { x: t.clientX, y: t.clientY };
          if (!play.pointerMove(t.clientX, t.clientY)) activeController().on_touch_drag(dx, dy);
        }
      },
      { passive: false }
    );

    canvas.addEventListener("touchend", () => {
      if (lastTouch) play.pointerUp(lastTouch.x, lastTouch.y, 0);
      lastTouch = null;
    });
    canvas.addEventListener("touchcancel", () => {
      play.cancel();
      lastTouch = null;
    });
  }

  // Grab and throw, object editor, time of day (play.js). GPU only: the CPU fallback's
  // workers each hold their own copy of the scene.
  const play = setupPlay({
    viewer: () => (backendMode === "webgpu" && !sceneSwitching ? gpuViewer : null),
    canvas: () => els.canvas,
    clickSelects: () => !els.dofToggle.checked, // with depth of field on, a click focuses
    // Without the physical sky, the playground falls back to the plain analytic one.
    reloadScene: () => switchSceneOrEnv(activeSceneId, activeSceneId === "playground" ? "sky" : els.envSelect.value, true),
    sceneSky: () => (activeEnvChoice === "default" ? activeSceneId : ""),
    showToast,
    onClick: (p) => explain.click(p),
  });
  const explain = setupExplain({
    viewer: () => (backendMode === "webgpu" && !sceneSwitching ? gpuViewer : null),
    canvas: () => els.canvas,
    bounces: () => els.bouncesSlider.value,
    ensureDenoiser: () => {
      if (els.denoiseToggle.checked) return;
      els.denoiseToggle.checked = true;
      els.denoiseToggle.dispatchEvent(new Event("change"));
    },
    showToast,
  });
  bindInputListeners(els.canvas);
  // For the browser tests and curious visitors with the console open.
  window.raytracer = { get viewer() { return activeController(); } };

  window.addEventListener("keydown", (e) => {
    const tag = e.target?.tagName;
    if (tag === "SELECT" || tag === "INPUT") {
      return;
    }
    if (play.key(e.code)) return;
    if (activeController().on_key(e.code, true)) {
      if (["Equal", "Minus", "BracketLeft", "BracketRight"].includes(e.code)) {
        e.preventDefault();
      }
      if (backendMode === "cpu" && (e.code === "KeyF" || e.code === "Equal" || e.code === "Minus")) {
        main._cpuHooks.paintCpuCanvas();
        const st = cpuCoord.stats();
        updateStatsUi(st);
      }
      if (backendMode === "cpu" && e.code === "KeyL") {
        if (cpuCoord.consume_reset() && pendingWorkers === 0) main._cpuHooks.dispatchCpuPass();
      }
    }
  });

  window.addEventListener("keyup", (e) => {
    activeController().on_key(e.code, false);
  });

  // Now that the backend is known, apply its real limits and the chosen resolution.
  if (backendMode === "webgpu") {
    resLimits.maxPixels = gpuViewer.max_render_pixels();
    resLimits.maxDim = gpuViewer.max_texture_dimension();
    refreshResolutionOptions("GPU");
  } else {
    resLimits.maxPixels = CPU_MAX_PIXELS;
    refreshResolutionOptions("CPU");
  }

  function applyResize() {
    const sz = computeCanvasSize(scale);
    if (sz.w === els.canvas.width && sz.h === els.canvas.height) return;
    els.canvas.width = sz.w;
    els.canvas.height = sz.h;
    els.statRes.textContent = `${sz.w}×${sz.h}`;
    activeController().resize(sz.w, sz.h);
    if (backendMode === "cpu") {
      cpuCoord.consume_reset();
      if (pendingWorkers === 0) main._cpuHooks.dispatchCpuPass();
    }
  }

  main._applyResize = applyResize;
  function syncAutoScale() {
    autoScale.setEnabled(backendMode === "webgpu" && els.resSelect.value === "auto");
  }
  autoScale.setScene(activeSceneId, !manifestMap.has(activeSceneId));
  syncAutoScale();
  window.addEventListener("resize", applyResize);
  applyResize();
  for (const type of ["pointermove", "keydown"]) {
    window.addEventListener(type, (e) => {
      if (type === "keydown" ? !/^Key[WASDQEB]$/.test(e.code) : e.target !== els.canvas || e.buttons === 0) return;
      autoScale.wake(performance.now());
    }, { passive: true });
  }

  // Rays per pixel: restore the saved choice, apply to the active backend.
  function applyRays(fromUser) {
    const requested = RAYS_STEPS[parseInt(els.raysSlider.value, 10)] ?? 0;
    let applied;
    if (backendMode === "webgpu") {
      applied = gpuViewer.set_rays_per_pixel(requested);
    } else {
      applied = requested === 0 ? 0 : Math.min(requested, CPU_MAX_RAYS);
      cpuRaysPerPass = applied || 1;
    }
    const label = applied === 0 ? "Auto" : `${applied} / frame`;
    els.raysValue.textContent = label;
    els.raysSlider.setAttribute("aria-valuetext", label);
    if (fromUser && !safeMode) {
      try { localStorage.setItem(RAYS_KEY, String(requested)); } catch (_) { /* ignore */ }
    }
  }
  {
    let saved = null;
    try { saved = localStorage.getItem(RAYS_KEY); } catch (_) { /* ignore */ }
    const idx = RAYS_STEPS.indexOf(parseInt(saved ?? "0", 10));
    els.raysSlider.value = String(Math.max(0, idx));
  }
  applyRays(false);
  els.raysSlider.addEventListener("input", () => applyRays(true));

  const params0 = new URLSearchParams(window.location.search);
  const kickCpu = () => {
    if (backendMode === "cpu" && pendingWorkers === 0) main._cpuHooks.dispatchCpuPass();
  };

  // Max bounces (1..30): restarts accumulation; remembered.
  function applyBounces(fromUser) {
    const n = Math.min(30, Math.max(1, parseInt(els.bouncesSlider.value, 10) || 30));
    els.bouncesValue.textContent = String(n);
    activeController().set_max_depth(n);
    if (fromUser && !safeMode) {
      try { localStorage.setItem(BOUNCES_KEY, String(n)); } catch (_) { /* ignore */ }
    }
  }
  {
    let saved = params0.get("bounces");
    if (saved === null) {
      try { saved = localStorage.getItem(BOUNCES_KEY); } catch (_) { /* ignore */ }
    }
    const n = parseInt(saved ?? "30", 10);
    els.bouncesSlider.value = String(Number.isFinite(n) ? Math.min(30, Math.max(1, n)) : 30);
  }
  applyBounces(false);
  els.bouncesSlider.addEventListener("input", () => applyBounces(true));

  // Fog (participating medium): optical depth across the scene box + HG anisotropy.
  function applyFog() {
    const tau = parseFloat(els.fogSlider.value) || 0;
    const g = parseFloat(els.fogGSlider.value) || 0;
    els.fogValue.textContent = tau > 0 ? `τ ${tau.toFixed(1)}` : "Off";
    els.fogGValue.textContent = g.toFixed(2);
    els.fogGGroup.classList.toggle("disabled", tau <= 0);
    activeController().set_fog(tau, g);
  }
  {
    const tau = parseFloat(params0.get("fog"));
    if (Number.isFinite(tau)) els.fogSlider.value = String(Math.min(4, Math.max(0, tau)));
    const g = parseFloat(params0.get("fog_g"));
    if (Number.isFinite(g)) els.fogGSlider.value = String(Math.min(0.9, Math.max(-0.5, g)));
    if (parseFloat(els.fogSlider.value) > 0) applyFog();
    else els.fogGGroup.classList.add("disabled");
  }
  els.fogSlider.addEventListener("input", applyFog);
  els.fogGSlider.addEventListener("input", applyFog);

  // Render target ("Stop At").
  function applyTarget() {
    renderTarget = Math.max(0, parseInt(els.targetSelect.value, 10) || 0);
    if (backendMode === "webgpu") gpuViewer.set_target_spp(renderTarget);
    else kickCpu(); // resume if the new target is higher than what is accumulated
  }
  els.targetSelect.addEventListener("change", applyTarget);

  // Depth of field: aperture is a fraction of the focus distance; focus is a log slider
  // around the scene's default focus distance.
  let sceneFocus0 = 1;
  let focusDragging = false;
  const camState = () => Array.from(activeController().camera_state());
  function apertureFrac() {
    return (parseInt(els.apertureSlider.value, 10) || 1) * APERTURE_SCALE;
  }
  function refreshDofUi() {
    const on = els.dofToggle.checked;
    els.apertureGroup.classList.toggle("disabled", !on);
    els.focusGroup.classList.toggle("disabled", !on);
    els.apertureValue.textContent = `${els.apertureSlider.value}%`;
    const st = camState();
    els.focusValue.textContent = formatDistance(st[5]);
    if (!focusDragging) {
      const v = Math.log2(Math.max(1e-9, st[5]) / sceneFocus0);
      els.focusSlider.value = String(Math.min(4, Math.max(-4, v)));
    }
  }
  function applyDof() {
    const focus = camState()[5];
    activeController().set_aperture(els.dofToggle.checked ? apertureFrac() * focus : 0);
    refreshDofUi();
  }
  // Read the lens state of a freshly loaded scene (its default focus becomes the slider's centre).
  function syncDofFromScene() {
    const st = camState();
    sceneFocus0 = st[5] > 0 ? st[5] : 1;
    els.dofToggle.checked = st[7] > 1e-9;
    if (st[7] > 1e-9) {
      els.apertureSlider.value = String(Math.min(100, Math.max(1, Math.round(st[7] / st[5] / APERTURE_SCALE))));
    }
    refreshDofUi();
  }
  syncDofFromScene();
  els.dofToggle.addEventListener("change", applyDof);
  els.apertureSlider.addEventListener("input", applyDof);
  els.focusSlider.addEventListener("pointerdown", () => { focusDragging = true; });
  window.addEventListener("pointerup", () => { focusDragging = false; });
  els.focusSlider.addEventListener("input", () => {
    const focus = sceneFocus0 * 2 ** parseFloat(els.focusSlider.value);
    activeController().set_focus_distance(focus);
    if (els.dofToggle.checked) activeController().set_aperture(apertureFrac() * focus);
    els.focusValue.textContent = formatDistance(focus);
  });
  // Click-to-focus resolves asynchronously on the GPU; keep the UI and the relative aperture
  // in step with the camera.
  setInterval(() => {
    if (sceneSwitching || !els.dofToggle.checked) return;
    const st = camState();
    const want = apertureFrac() * st[5];
    if (Math.abs(st[7] - want) > 1e-6 * Math.max(1, want)) activeController().set_aperture(want);
    refreshDofUi();
  }, 200);

  // Click (no drag) on the image with depth of field on: focus on that point.
  {
    let down = null;
    const pick = (clientX, clientY) => {
      if (!els.dofToggle.checked) return;
      const rect = els.canvas.getBoundingClientRect();
      const px = Math.floor(((clientX - rect.left) / rect.width) * els.canvas.width);
      const py = Math.floor(((clientY - rect.top) / rect.height) * els.canvas.height);
      if (px < 0 || py < 0 || px >= els.canvas.width || py >= els.canvas.height) return;
      if (backendMode === "webgpu") {
        gpuViewer.request_focus_at(px, py);
      } else if (cpuCoord.focus_at(px, py) > 0) {
        applyDof();
      }
      const wrap = els.viewportWrap.getBoundingClientRect();
      els.focusReticle.style.left = `${clientX - wrap.left}px`;
      els.focusReticle.style.top = `${clientY - wrap.top}px`;
      els.focusReticle.classList.remove("show");
      void els.focusReticle.offsetWidth; // restart the animation
      els.focusReticle.classList.add("show");
    };
    els.viewportWrap.addEventListener("pointerdown", (e) => {
      if (e.button === 0) down = { x: e.clientX, y: e.clientY, t: performance.now() };
    });
    els.viewportWrap.addEventListener("pointerup", (e) => {
      if (!down) return;
      const moved = Math.hypot(e.clientX - down.x, e.clientY - down.y);
      const quick = performance.now() - down.t < 400;
      down = null;
      if (moved < 5 && quick && e.target === els.canvas) pick(e.clientX, e.clientY);
    });
  }

  // Shareable links: scene, environment, resolution, sampling settings and the exact camera.
  function buildShareUrl() {
    const url = new URL(window.location.href);
    url.search = "";
    const q = url.searchParams;
    q.set("scene", activeSceneId);
    if (activeEnvChoice && activeEnvChoice !== "default") q.set("env", activeEnvChoice);
    q.set("res", els.resSelect.value);
    if (fitsWindow()) q.set("scale", els.scaleSlider.value);
    q.set("rays", String(RAYS_STEPS[parseInt(els.raysSlider.value, 10)] ?? 0));
    q.set("bounces", els.bouncesSlider.value);
    q.set("int", els.integratorSelect.value);
    q.set("dn", els.denoiseToggle.checked ? "1" : "0");
    if (els.restirToggle?.checked) q.set("rs", "1");
    q.set("exp", parseFloat(els.exposureSlider.value).toFixed(1));
    if (renderTarget > 0) q.set("stop", String(renderTarget));
    if (parseFloat(els.fogSlider.value) > 0) {
      q.set("fog", els.fogSlider.value);
      q.set("fog_g", els.fogGSlider.value);
    }
    const time = play.timeOfDay();
    if (time !== null) q.set("time", time.toFixed(2));
    q.set("cam", camState().map((v) => Number(v.toPrecision(7))).join(","));
    // What was moved, thrown and edited, packed into the link itself.
    const things = backendMode === "webgpu" ? gpuViewer.arrangement() : [];
    if (things.length) {
      const text = btoa(Array.from(things, (b) => String.fromCharCode(b)).join(""));
      q.set("things", text.replaceAll("+", "-").replaceAll("/", "_").replaceAll("=", ""));
    }
    return url.toString();
  }
  els.copyLinkBtn.addEventListener("click", async () => {
    if (activeSceneId === "custom") {
      showToast("Models you open are local and can't be shared by link");
      return;
    }
    const link = buildShareUrl();
    let ok = false;
    try {
      await navigator.clipboard.writeText(link);
      ok = true;
    } catch (_) {
      const ta = document.createElement("textarea");
      ta.value = link;
      document.body.appendChild(ta);
      ta.select();
      try { ok = document.execCommand("copy"); } catch (_) { ok = false; }
      ta.remove();
    }
    els.copyLinkBtn.dataset.link = link; // exposed for tests / manual copying
    showToast(ok ? "Link Copied" : "Copy failed: link is in the address bar");
    if (!ok) window.history.replaceState(null, "", link);
  });

  els.resSelect.addEventListener("change", () => {
    if (!safeMode) {
      try { localStorage.setItem(RES_KEY, els.resSelect.value); } catch (_) { /* ignore */ }
    }
    els.scaleGroup.classList.toggle("disabled", !fitsWindow());
    els.scaleSlider.disabled = !fitsWindow();
    syncAutoScale();
    applyResize();
  });

  els.fullscreenBtn.addEventListener("click", () => {
    if (document.fullscreenElement) document.exitFullscreen();
    else els.viewportWrap.requestFullscreen?.();
  });
  document.addEventListener("fullscreenchange", () => {
    els.fullscreenBtn.textContent = document.fullscreenElement ? "Exit fullscreen" : "Fullscreen";
    applyResize(); // "fit" follows the new viewport size
  });

  els.scaleSlider.addEventListener("input", () => {
    scale = parseFloat(els.scaleSlider.value);
    els.scaleValue.textContent = `${Math.round(scale * 100)}%`;
    applyResize();
  });

  els.denoiseToggle.addEventListener("change", () => {
    activeController().set_denoiser(els.denoiseToggle.checked);
    els.temporalRow?.classList.toggle("disabled", !els.denoiseToggle.checked);
    if (backendMode === "cpu") {
      main._cpuHooks.paintCpuCanvas();
    }
  });

  els.temporalToggle?.addEventListener("change", () => {
    activeController().set_temporal(els.temporalToggle.checked);
  });

  els.restirToggle?.addEventListener("change", () => {
    activeController().set_restir(els.restirToggle.checked);
    if (backendMode === "cpu") {
      cpuCoord.consume_reset();
      if (pendingWorkers === 0) main._cpuHooks.dispatchCpuPass();
    }
  });

  els.integratorSelect.addEventListener("change", () => {
    activeController().set_integrator(els.integratorSelect.value);
    if (backendMode === "cpu") {
      cpuCoord.consume_reset();
      if (pendingWorkers === 0) main._cpuHooks.dispatchCpuPass();
    }
  });

  els.exposureSlider.addEventListener("input", () => {
    const ev = parseFloat(els.exposureSlider.value);
    els.exposureValue.textContent = `${ev >= 0 ? "+" : ""}${ev.toFixed(2)} EV`;
    activeController().set_exposure_ev(ev);
    if (backendMode === "cpu") {
      main._cpuHooks.paintCpuCanvas();
    }
  });

  els.resetBtn.addEventListener("click", () => {
    activeController().reset();
    if (backendMode === "cpu") {
      cpuCoord.consume_reset();
      if (pendingWorkers === 0) main._cpuHooks.dispatchCpuPass();
    }
  });

  els.savePngBtn.addEventListener("click", () => {
    if (backendMode === "webgpu") {
      pendingPngSave = true;
    } else {
      const st = cpuCoord.stats();
      saveCanvasPng(els.canvas, activeSceneId, st.spp);
    }
  });

  async function switchSceneOrEnv(nextScene, nextEnv, keepExposure) {
    sceneSwitching = true;
    try {
      const assets = await loadSceneAssets(nextScene, nextEnv);
      const onlyEnv = nextScene === activeSceneId && nextEnv !== activeEnvChoice;
      if (onlyEnv && backendMode === "webgpu" && assets.hdrBytes && assets.envOverride !== "sky") {
        if (gpuViewer.switch_env(assets.hdrBytes)) {
          activeEnvChoice = nextEnv;
          sceneSwitching = false;
          setLoading(false);
          return;
        }
      }
      setLoading(true, `Decoding & building ${nextScene} BVH…`, null);
      if (backendMode === "webgpu") {
        gpuViewer.switch_scene(
          nextScene,
          assets.hdrBytes,
          await unpackScene(assets.rtsceneBytes),
          assets.envOverride,
          keepExposure
        );
      } else {
        cpuCoord.switch_scene(
          nextScene,
          assets.hdrBytes,
          assets.rtsceneBytes,
          assets.envOverride,
          keepExposure
        );
        await main._cpuHooks.broadcastSceneToWorkers(nextScene, assets);
      }
      activeSceneId = nextScene;
      activeEnvChoice = nextEnv;
      syncDofFromScene();
    } catch (err) {
      console.error("Failed to switch scene:", err);
      alert(`Failed to load scene ${nextScene}: ${err}`);
      els.sceneSelect.value = activeSceneId;
      els.envSelect.value = activeEnvChoice;
    } finally {
      sceneSwitching = false;
      setLoading(false);
      play.sceneChanged();
      explain.sceneChanged();
      autoScale.setScene(activeSceneId, !manifestMap.has(activeSceneId));
      applyResize();
      if (backendMode === "cpu" && pendingWorkers === 0) {
        main._cpuHooks.dispatchCpuPass();
      }
    }
  }

  // Open / drop a glTF model.
  async function openModel(files) {
    if (sceneSwitching) return;
    try {
      setLoading(true, "Reading model…", null);
      customModel = await packGltfFiles(files);
    } catch (err) {
      setLoading(false);
      console.error("Could not open model:", err);
      showToast(`Could not open model: ${err.message || err}`);
      return;
    }
    let opt = els.sceneSelect.querySelector('option[value="custom"]');
    if (!opt) {
      opt = document.createElement("option");
      opt.value = "custom";
      els.sceneSelect.prepend(opt);
    }
    opt.textContent = `Your Model — ${customModel.name}`;
    els.sceneSelect.value = "custom";
    await switchSceneOrEnv("custom", els.envSelect.value, false);
  }
  const modelInput = document.getElementById("model-input");
  document.getElementById("open-model-btn").addEventListener("click", () => modelInput.click());
  modelInput.addEventListener("change", () => {
    if (modelInput.files.length) openModel(modelInput.files);
    modelInput.value = "";
  });
  {
    const overlay = document.getElementById("drop-overlay");
    let depth = 0;
    const hasFiles = (e) => [...(e.dataTransfer?.types || [])].includes("Files");
    window.addEventListener("dragenter", (e) => {
      if (!hasFiles(e)) return;
      e.preventDefault();
      depth++;
      overlay.classList.remove("hidden");
    });
    window.addEventListener("dragover", (e) => {
      if (hasFiles(e)) e.preventDefault();
    });
    window.addEventListener("dragleave", () => {
      depth = Math.max(0, depth - 1);
      if (depth === 0) overlay.classList.add("hidden");
    });
    window.addEventListener("drop", (e) => {
      if (!hasFiles(e)) return;
      e.preventDefault();
      depth = 0;
      overlay.classList.add("hidden");
      openModel(e.dataTransfer.files);
    });
  }

  els.sceneSelect.addEventListener("change", () => {
    switchSceneOrEnv(els.sceneSelect.value, els.envSelect.value, false);
  });

  els.envSelect.addEventListener("change", () => {
    switchSceneOrEnv(activeSceneId, els.envSelect.value, true);
  });

  // Apply settings from a shared link (URL parameters win over remembered preferences).
  // Must run after every control's listener is attached: it works by firing their events.
  {
    const int = params0.get("int");
    if (int && [...els.integratorSelect.options].some((o) => o.value === int)) {
      els.integratorSelect.value = int;
      els.integratorSelect.dispatchEvent(new Event("change"));
    }
    // Denoiser: on by default on the GPU, so the first frames already look clean. The CPU
    // fallback would run it on the main thread, so there it stays opt-in.
    const dn = params0.get("dn");
    els.denoiseToggle.checked = dn === "1" || (dn !== "0" && backendMode === "webgpu");
    els.denoiseToggle.dispatchEvent(new Event("change"));
    if (params0.get("rs") === "1" || params0.get("rs") === "0") {
      if (els.restirToggle) {
        els.restirToggle.checked = params0.get("rs") === "1";
        els.restirToggle.dispatchEvent(new Event("change"));
      }
    }
    const exp = parseFloat(params0.get("exp"));
    if (Number.isFinite(exp)) {
      els.exposureSlider.value = String(Math.min(4, Math.max(-4, exp)));
      els.exposureSlider.dispatchEvent(new Event("input"));
    }
    const rays = parseInt(params0.get("rays"), 10);
    if (RAYS_STEPS.includes(rays)) {
      els.raysSlider.value = String(RAYS_STEPS.indexOf(rays));
      applyRays(false);
    }
    const stop = params0.get("stop");
    if (stop && [...els.targetSelect.options].some((o) => o.value === stop)) {
      els.targetSelect.value = stop;
    }
    applyTarget();
    const scl = parseFloat(params0.get("scale"));
    if (Number.isFinite(scl) && fitsWindow()) {
      els.scaleSlider.value = String(Math.min(2, Math.max(0.25, scl)));
      els.scaleSlider.dispatchEvent(new Event("input"));
    }
    const time = parseFloat(params0.get("time"));
    if (Number.isFinite(time)) play.setTimeOfDay(time);
    const things = params0.get("things");
    if (things && backendMode === "webgpu") {
      let ok = false;
      try {
        const text = atob(things.replaceAll("-", "+").replaceAll("_", "/"));
        ok = gpuViewer.arrange(Uint8Array.from(text, (c) => c.charCodeAt(0)));
      } catch (_) {
        // not base64: handled like any other damage
      }
      if (!ok) showToast("This link is damaged, so things are where they started");
    }
    const cam = (params0.get("cam") || "").split(",").map(Number);
    if (cam.length === 9 && cam.every(Number.isFinite)) {
      if (activeController().set_camera_state(new Float64Array(cam))) {
        els.dofToggle.checked = cam[7] > 1e-9;
        if (cam[7] > 1e-9) {
          els.apertureSlider.value = String(Math.min(100, Math.max(1, Math.round(cam[7] / cam[5] / APERTURE_SCALE))));
        }
        refreshDofUi();
        kickCpu();
      }
    }
  }

  const tour = setupTour({
    viewer: () => (backendMode === "webgpu" && !sceneSwitching && !gpuViewer.is_device_lost() ? gpuViewer : null),
    fps: () => parseFloat(els.statFps.textContent) || 60,
    // Assets are cached, so fetching a stop's scene early makes its switch quick.
    // The background download fetches the tour's scenes first (see downloadEverything).
    preload: () => {},
    load: async (scene) => {
      if (activeSceneId !== scene || activeEnvChoice !== "default") {
        els.sceneSelect.value = scene;
        els.envSelect.value = "default";
        await switchSceneOrEnv(scene, "default", false);
      }
      return activeSceneId === scene;
    },
    restore: (message) => {
      syncDofFromScene();
      gpuViewer.set_exposure_ev(parseFloat(els.exposureSlider.value));
      if (message) showToast(message, 5000);
    },
  });
  // Autoplay only for someone who just opened the plain page: not from a shared link, not in
  // safe mode, and not against a "reduce motion" preference.
  const plainUrl = window.location.search === "" || window.location.search === "?tour=1";
  const calm = window.matchMedia("(prefers-reduced-motion: reduce)").matches;
  if (backendMode === "webgpu" && plainUrl && !safeMode && !calm) tour.play();
  downloadEverything();

  let lastTs = performance.now();
  let lastDrawn = lastTs;
  let gpuLostHandled = false;
  const intervals = []; // first display intervals, to learn the refresh rate
  function learnRefreshRate(dt) {
    if (intervals.length >= 60) return;
    intervals.push(dt);
    if (intervals.length < 60) return;
    // The quick quarter: slow frames say nothing about the display.
    const ms = [...intervals].sort((a, b) => a - b)[15];
    if (ms > 3 && ms < 15.5) gpuViewer.set_target_frame_ms(Math.max(ms, 1000 / 144));
  }
  function frameLoop(now) {
    explain.draw(now);
    const dtMs = Math.max(0.1, now - lastTs);
    lastTs = now;
    if (backendMode === "webgpu") learnRefreshRate(dtMs);

    if (backendMode === "webgpu" && gpuViewer.is_device_lost()) {
      if (!gpuLostHandled) {
        gpuLostHandled = true;
        setGpuLostFlag(true);
        const msg = gpuViewer.device_lost_message();
        console.error("WebGPU device lost:", msg);
        els.backendBanner.textContent = "Backend: WebGPU (device lost)";
        els.backendBanner.className = "banner banner-cpu";
        showGpuLostOverlay(msg);
      }
      return; // stop the render loop; the user reloads from the overlay
    }

    if (!sceneSwitching) {
      if (backendMode === "webgpu") {
        if (resizeBeforeDrawing) {
          resizeBeforeDrawing = false;
          applyResize();
        }
        const stats = gpuViewer.render_frame(dtMs);
        if (stats) {
          updateStatsUi(stats);
          if (pendingPngSave || stats.screenshot_requested) {
            pendingPngSave = false;
            saveCanvasPng(els.canvas, activeSceneId, stats.spp);
          }
          autoScale.frame(stats, now - lastDrawn, now);
          lastDrawn = now;
          stats.free();
        }
      } else {
        cpuCoord.step_inputs(dtMs);
        if (cpuCoord.consume_reset() && pendingWorkers === 0) {
          main._cpuHooks.dispatchCpuPass();
        }
      }
    }
    requestAnimationFrame(frameLoop);
  }

  requestAnimationFrame(frameLoop);
}

main().catch((err) => {
  console.error("Fatal viewer error:", err);
  setLoading(false);
  els.backendBanner.textContent = `Error: ${err.message || err}`;
  els.backendBanner.className = "banner banner-cpu";
});
