import { chromium } from "playwright-core";
import fs from "node:fs";

const PORT = Number(process.env.WEB_PORT || "8765");
const BASE_URL = `http://127.0.0.1:${PORT}/`;

async function waitForAccum(page, minSpp, timeoutMs = 45000) {
  await page.waitForFunction(
    (target) => {
      const overlay = document.getElementById("loading-overlay");
      const sppEl = document.getElementById("stat-spp");
      if (!overlay || !sppEl) return false;
      return overlay.classList.contains("hidden") && Number(sppEl.textContent) >= target;
    },
    minSpp,
    { timeout: timeoutMs }
  );
}

async function readHud(page) {
  return page.evaluate(() => ({
    banner: document.getElementById("backend-banner")?.textContent?.trim(),
    spp: Number(document.getElementById("stat-spp")?.textContent),
    fps: Number(document.getElementById("stat-fps")?.textContent),
    mrays: document.getElementById("stat-mrays")?.textContent?.trim(),
    res: document.getElementById("stat-res")?.textContent?.trim(),
    exposure: document.getElementById("exposure-value")?.textContent?.trim(),
  }));
}

async function main() {
  const browser = await chromium.launch({
    executablePath: process.env.CHROME ?? "/usr/bin/google-chrome",
    headless: true,
    args: [
      "--headless=new",
      "--enable-unsafe-webgpu",
      "--enable-features=Vulkan,WebGPU",
      "--use-angle=vulkan",
      "--ignore-gpu-blocklist",
      "--no-sandbox",
    ],
  });

  const errors = [];
  const requestedAssets = [];
  const page = await browser.newPage({ viewport: { width: 1280, height: 800 } });
  page.on("console", (msg) => {
    if (msg.type() === "error") errors.push(`console.error: ${msg.text()}`);
  });
  page.on("pageerror", (err) => errors.push(`pageerror: ${err.message}`));
  page.on("request", (req) => {
    const u = req.url();
    if (u.endsWith(".rtscene") || u.endsWith(".hdr") || u.endsWith(".rtmesh")) {
      requestedAssets.push(u.split("/").pop());
    }
  });

  await page.goto(`${BASE_URL}?scene=demo`, { waitUntil: "networkidle" });
  await page.evaluate(() => {
    localStorage.clear();
    sessionStorage.clear();
  });
  requestedAssets.length = 0;
  await page.reload({ waitUntil: "networkidle" });
  await page.waitForFunction(
    () => (document.getElementById("backend-banner")?.textContent || "").includes("WebGPU"),
    null,
    { timeout: 30000 }
  );
  await waitForAccum(page, 16, 30000);

  if (requestedAssets.length !== 0) {
    throw new Error(`Expected lazy loading (0 extra assets on demo), got: ${requestedAssets.join(", ")}`);
  }
  console.log("PASS  lazy loading: 0 scene/HDRI assets fetched on initial demo load");

  // Check option labels include download sizes for .rtscene scenes
  const optionLabels = await page.$$eval("#scene-select option", (opts) =>
    opts.map((o) => ({ value: o.value, label: o.textContent.trim() }))
  );
  for (const o of optionLabels) {
    if (["breakfast_room", "fireplace_room", "living_room", "lost_empire", "sportsCar", "mori_knob", "dragon"].includes(o.value)) {
      if (!/tris/.test(o.label) || !/MB/.test(o.label)) {
        throw new Error(`Scene option ${o.value} missing tris/size in label: ${o.label}`);
      }
    }
  }
  console.log("PASS  scene picker labels include triangle counts and bundle MB sizes");

  const results = [];
  for (const { value: sceneId, label } of optionLabels) {
    const t0 = performance.now();
    await page.selectOption("#scene-select", sceneId);
    await waitForAccum(page, 1, 60000);
    const loadMs = Math.round(performance.now() - t0);
    // Let it accumulate for ~1.5s and reach >= 16 spp so FPS/Mrays EMA settle
    await waitForAccum(page, 16, 45000);
    await page.waitForTimeout(800);
    const hud = await readHud(page);
    await page.locator("#rt-canvas").screenshot({ path: `/tmp/rt-browser-tests/web_scene_${sceneId}.png` });
    const row = {
      id: sceneId,
      label,
      loadMs,
      spp: hud.spp,
      fps: hud.fps,
      mrays: hud.mrays,
      res: hud.res,
      exposure: hud.exposure,
    };
    results.push(row);
    console.log(
      `SCENE ${sceneId.padEnd(16)} load=${String(loadMs).padStart(4)} ms  spp=${String(hud.spp).padStart(3)}  fps=${hud.fps.toFixed(1).padStart(5)}  ${hud.mrays}`
    );
  }

  // Test Environment dropdown switching on mori_knob
  await page.selectOption("#scene-select", "mori_knob");
  await waitForAccum(page, 8, 30000);
  for (const envVal of ["autumn_forest_04_1k.hdr", "kloofendal_48d_partly_cloudy_puresky_1k.hdr", "sky", "default"]) {
    await page.selectOption("#env-select", envVal);
    await waitForAccum(page, 8, 30000);
    await page.waitForTimeout(200);
  }
  console.log("PASS  environment dropdown switching (forest, pure sky, procedural sky, default)");

  // Test Credits collapsible section
  await page.click("#tab-help"); await page.click("#credits-details summary");
  const creditsOpen = await page.$eval("#credits-details", (d) => d.open);
  const creditsText = await page.$eval("#credits-list", (e) => e.textContent);
  if (!creditsOpen || !creditsText.includes("CC BY 3.0") || !creditsText.includes("Poly Haven")) {
    throw new Error("Credits section did not open or missing attribution text");
  }
  console.log("PASS  credits section opens and contains CC BY / Poly Haven attributions");

  await browser.close();
  if (errors.length > 0) {
    throw new Error(`Console/page errors:\n${errors.join("\n")}`);
  }

  fs.writeFileSync("/tmp/rt-browser-tests/scenes_results.json", JSON.stringify(results, null, 2));
  console.log("ALL SCENES BROWSER TESTS PASSED!");
}

main().catch((err) => {
  console.error(err);
  process.exit(1);
});
