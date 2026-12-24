// Regression test for the Windows TDR report: per-frame GPU workload stays bounded,
// device loss is detected and explained, reload enters safe mode, and a browser that
// blocks WebGPU after the crash gets an explanatory CPU fallback.
import { chromium } from "playwright-core";

const URL_BASE = "http://localhost:8765/";
const sleep = (ms) => new Promise((r) => setTimeout(r, ms));
const results = {};
let failures = 0;
function check(name, cond, info = "") {
  console.log(`${cond ? "PASS" : "FAIL"}  ${name}${info ? "  — " + info : ""}`);
  if (!cond) failures++;
}

const browser = await chromium.launch({
  executablePath: process.env.CHROME ?? "/usr/bin/google-chrome",
  headless: true,
  args: ["--headless=new", "--enable-unsafe-webgpu", "--enable-features=Vulkan,WebGPU",
         "--use-angle=vulkan", "--ignore-gpu-blocklist", "--no-sandbox"],
});
const context = await browser.newContext({ viewport: { width: 1280, height: 800 } });
// Capture the GPUDevice wgpu creates so we can destroy it (simulated driver reset),
// count rAF frames, and optionally simulate "browser blocked WebGPU".
await context.addInitScript(() => {
  const orig = GPUAdapter.prototype.requestDevice;
  GPUAdapter.prototype.requestDevice = async function (...a) {
    const d = await orig.apply(this, a);
    window.__rtDevice = d;
    return d;
  };
  window.__rafCount = 0;
  const raf = window.requestAnimationFrame.bind(window);
  window.requestAnimationFrame = (cb) => raf((t) => { window.__rafCount++; cb(t); });
  if (sessionStorage.getItem("__simulateBlocked")) {
    navigator.gpu.requestAdapter = async () => null;
  }
});
const page = await context.newPage();
const errors = [];
page.on("pageerror", (e) => errors.push("pageerror: " + e.message));
page.on("console", (m) => {
  if (m.type() === "error") errors.push("console: " + m.text());
});

const stat = async () => page.evaluate(() => ({
  spp: parseInt(document.getElementById("stat-spp").textContent || "0", 10),
  raf: window.__rafCount,
  banner: document.getElementById("backend-banner").textContent,
  res: document.getElementById("stat-res").textContent,
  overlayVisible: !document.getElementById("loading-overlay").classList.contains("hidden"),
  overlayText: document.getElementById("loading-overlay").innerText,
  lostFlag: localStorage.getItem("raytracer-rs:gpu-lost"),
}));

// 1) Normal load, heaviest web scene: workload per frame must stay bounded.
await page.goto(URL_BASE + "?scene=bunny");
await page.evaluate(() => { localStorage.clear(); sessionStorage.clear(); });
await page.reload();
await page.waitForFunction(() => /WebGPU/.test(document.getElementById("backend-banner").textContent), null, { timeout: 60000 });
await sleep(3000);
const a = await stat();
await sleep(4000);
const b = await stat();
const sppPerFrame = (b.spp - a.spp) / Math.max(1, b.raf - a.raf);
results.normal = { banner: b.banner, res: b.res, spp: b.spp, sppPerFrame, fps: (b.raf - a.raf) / 4 };
check("normal: WebGPU backend", /Backend: WebGPU$/.test(b.banner), b.banner);
check("normal: accumulating", b.spp > a.spp, `${a.spp} -> ${b.spp}`);
check("normal: <= 4 spp per frame", sppPerFrame <= 4.0 + 1e-9, sppPerFrame.toFixed(2));
check("normal: no console errors", errors.length === 0, errors.join(" | "));

// 2) Simulated driver reset: destroy the device mid-render.
errors.length = 0;
await page.evaluate(() => window.__rtDevice.destroy());
await sleep(1500);
const c = await stat();
results.lost = c;
check("lost: overlay shown", c.overlayVisible && /GPU driver was reset/.test(c.overlayText), c.overlayText.slice(0, 80));
check("lost: banner says device lost", /device lost/.test(c.banner), c.banner);
check("lost: flag stored for reload", c.lostFlag !== null);
const rafBefore = c.raf;
await sleep(1000);
check("lost: render loop stopped", (await stat()).raf === rafBefore);
check("lost: no uncaught page errors", !errors.some((e) => e.startsWith("pageerror")), errors.join(" | "));
await page.screenshot({ path: "/tmp/rt-browser-tests/tdr_lost_overlay.png" });

// 3) Reload (button) -> CPU with "Try WebGPU" (no automatic GPU retry: crash-loop safety).
errors.length = 0;
await page.click("text=Reload (CPU mode)");
await page.waitForFunction(() => /CPU/.test(document.getElementById("backend-banner").textContent), null, { timeout: 60000 });
const p1 = await stat();
check("paused: starts on CPU after a GPU reset", /paused after a GPU reset/.test(p1.banner), p1.banner);
check("paused: offers Try WebGPU button", await page.locator("text=Try WebGPU (safe mode)").count() === 1);
// Simulate the browser restoring/reloading the tab: must stay on CPU.
await page.reload();
await page.waitForFunction(() => /CPU/.test(document.getElementById("backend-banner").textContent), null, { timeout: 60000 });
check("paused: reload/restore does not retry GPU", /paused/.test((await stat()).banner));
// Explicit click -> safe-mode WebGPU.
await page.click("text=Try WebGPU (safe mode)");
await page.waitForFunction(() => /WebGPU/.test(document.getElementById("backend-banner").textContent) && !/CPU/.test(document.getElementById("backend-banner").textContent), null, { timeout: 60000 });
await sleep(2500);
const d = await stat();
await sleep(3000);
const e = await stat();
const safeSppPerFrame = (e.spp - d.spp) / Math.max(1, e.raf - d.raf);
results.safe = { banner: e.banner, res: e.res, sppPerFrame: safeSppPerFrame };
check("safe: banner says safe mode", /safe mode/.test(e.banner), e.banner);
check("safe: reduced resolution", e.res !== b.res, `${b.res} -> ${e.res}`);
check("safe: accumulating", e.spp > d.spp, `${d.spp} -> ${e.spp}`);
check("safe: <= 1 spp per frame", safeSppPerFrame <= 1.0 + 1e-9, safeSppPerFrame.toFixed(2));
check("safe: no console errors", errors.length === 0, errors.join(" | "));
// The one-shot permission was consumed: another reload goes back to CPU.
await page.reload();
await page.waitForFunction(() => /CPU/.test(document.getElementById("backend-banner").textContent), null, { timeout: 60000 });
check("safe: permission is single-use", /paused/.test((await stat()).banner));

// 4) Browser blocked WebGPU after the crash -> CPU fallback with explanation.
await page.evaluate(() => {
  localStorage.setItem("raytracer-rs:gpu-lost", "1");
  sessionStorage.setItem("__simulateBlocked", "1");
});
await page.reload();
await page.waitForFunction(() => /CPU/.test(document.getElementById("backend-banner").textContent), null, { timeout: 60000 });
await page.click("text=Try WebGPU (safe mode)");
await page.waitForFunction(() => /CPU/.test(document.getElementById("backend-banner").textContent), null, { timeout: 60000 });
const f = await stat();
results.blocked = { banner: f.banner };
check("blocked: CPU fallback explains restart", /restart the browser/.test(f.banner), f.banner);

console.log(JSON.stringify(results, null, 2));
await browser.close();
process.exit(failures ? 1 : 0);
