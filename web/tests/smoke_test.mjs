import { chromium } from "playwright-core";
import fs from "node:fs";

const PORT = Number(process.env.WEB_PORT || "8765");
const BASE_URL = `http://127.0.0.1:${PORT}/`;

async function waitForSpp(page, minSpp, timeoutMs = 30000) {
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
    adapter: document.getElementById("adapter-info")?.textContent?.trim(),
    spp: Number(document.getElementById("stat-spp")?.textContent),
    fps: document.getElementById("stat-fps")?.textContent?.trim(),
    mrays: document.getElementById("stat-mrays")?.textContent?.trim(),
    res: document.getElementById("stat-res")?.textContent?.trim(),
    mode: document.getElementById("stat-mode")?.textContent?.trim(),
    denoise: document.getElementById("denoise-toggle")?.checked,
    integrator: document.getElementById("integrator-select")?.value,
  }));
}

async function testWebGpu() {
  console.log("=== Testing WebGPU mode ===");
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
  const page = await browser.newPage({ viewport: { width: 1280, height: 800 } });
  page.on("console", (msg) => {
    if (msg.type() === "error") errors.push(`console.error: ${msg.text()}`);
  });
  page.on("pageerror", (err) => errors.push(`pageerror: ${err.message}`));

  await page.goto(`${BASE_URL}?scene=demo`, { waitUntil: "networkidle" });
  await page.waitForFunction(
    () => {
      const b = document.getElementById("backend-banner")?.textContent || "";
      return b.includes("WebGPU") || b.includes("CPU") || b.includes("Error");
    },
    null,
    { timeout: 30000 }
  );

  const initialHud = await readHud(page);
  console.log("Initial WebGPU HUD:", initialHud);
  if (!initialHud.banner.includes("WebGPU")) {
    throw new Error(`Expected WebGPU backend, got: ${initialHud.banner}`);
  }

  // Wait for demo to accumulate >= 64 spp and settle
  await waitForSpp(page, 64, 30000);
  const demoHud = await readHud(page);
  console.log("Demo settled:", demoHud);
  await page.locator("#rt-canvas").screenshot({ path: "/tmp/rt-browser-tests/webgpu_demo_canvas.png" });
  await page.screenshot({ path: "/tmp/rt-browser-tests/webgpu_demo_page.png" });

  // Test keyboard & mouse controls
  await page.locator("#rt-canvas").click();
  await page.keyboard.press("KeyF");
  await page.waitForTimeout(250);
  const afterF = await readHud(page);
  if (afterF.denoise) throw new Error("Pressing F did not toggle denoiser OFF");

  await page.keyboard.press("Digit2");
  await page.waitForFunction(
    () => document.getElementById("integrator-select")?.value === "nee",
    null,
    { timeout: 10000 }
  );
  await waitForSpp(page, 8, 15000);
  const after2 = await readHud(page);
  if (after2.integrator !== "nee") throw new Error("Pressing 2 did not switch to NEE");

  await page.keyboard.press("Digit3");
  await page.waitForFunction(
    () => document.getElementById("integrator-select")?.value === "mis",
    null,
    { timeout: 10000 }
  );
  await waitForSpp(page, 8, 15000);

  // Mouse drag
  const box = await page.locator("#rt-canvas").boundingBox();
  await page.mouse.move(box.x + box.width * 0.5, box.y + box.height * 0.5);
  await page.mouse.down();
  await page.mouse.move(box.x + box.width * 0.5 + 80, box.y + box.height * 0.5 - 20, { steps: 5 });
  await page.mouse.up();
  await page.waitForTimeout(100);
  await waitForSpp(page, 8, 15000);

  // Key W hold
  await page.keyboard.down("KeyW");
  await page.waitForTimeout(150);
  await page.keyboard.up("KeyW");
  await waitForSpp(page, 8, 15000);

  // Test exposure & resolution scale sliders
  await page.click("#tab-render");
  await page.locator("#exposure-slider").fill("0.5");
  await page.locator("#exposure-slider").dispatchEvent("input");
  await page.locator("#scale-slider").fill("0.75");
  await page.locator("#scale-slider").dispatchEvent("input");
  await page.waitForTimeout(150);
  const scaledHud = await readHud(page);
  if (scaledHud.res === demoHud.res) {
    throw new Error(`Scale slider did not resize canvas: still ${scaledHud.res}`);
  }
  await page.locator("#scale-slider").fill("1.0");
  await page.locator("#scale-slider").dispatchEvent("input");
  await page.locator("#exposure-slider").fill("0");
  await page.locator("#exposure-slider").dispatchEvent("input");

  // Reset
  await page.keyboard.press("KeyR");
  await page.keyboard.press("KeyF"); // turn off denoiser again
  await page.waitForTimeout(150);
  await waitForSpp(page, 16, 15000);

  const results = { demo: demoHud };

  for (const [sceneId, minSpp] of [
    ["cornell", 64],
    ["cornell-mesh", 32],
    ["materials", 32],
    ["bunny", 16],
  ]) {
    await page.click("#tab-scene"); await page.selectOption("#scene-select", sceneId);
    await page.waitForTimeout(150);
    await waitForSpp(page, minSpp, 45000);
    await page.waitForTimeout(300);
    const hud = await readHud(page);
    console.log(`Scene ${sceneId}:`, hud);
    results[sceneId] = hud;
    await page.locator("#rt-canvas").screenshot({ path: `/tmp/rt-browser-tests/webgpu_${sceneId}_canvas.png` });
    if (sceneId === "bunny") {
      await page.screenshot({ path: "/tmp/rt-browser-tests/webgpu_bunny_page.png" });
    }
  }

  // Test Save PNG button click doesn't error
  const downloadPromise = page.waitForEvent("download", { timeout: 10000 });
  await page.click("#save-png-btn");
  const download = await downloadPromise;
  console.log("PNG download suggested filename:", download.suggestedFilename());

  await browser.close();
  if (errors.length > 0) {
    throw new Error(`Console/page errors in WebGPU mode:\n${errors.join("\n")}`);
  }
  return results;
}

async function testCpuFallback() {
  console.log("\n=== Testing CPU-worker fallback (--disable-features=WebGPU) ===");
  const browser = await chromium.launch({
    executablePath: process.env.CHROME ?? "/usr/bin/google-chrome",
    headless: true,
    args: ["--headless=new", "--disable-features=WebGPU", "--no-sandbox"],
  });

  const errors = [];
  const page = await browser.newPage({ viewport: { width: 1280, height: 800 } });
  page.on("console", (msg) => {
    if (msg.type() === "error") errors.push(`console.error: ${msg.text()}`);
  });
  page.on("pageerror", (err) => errors.push(`pageerror: ${err.message}`));

  // Use 50% scale or default to test fast accumulation
  await page.goto(`${BASE_URL}?scene=demo`, { waitUntil: "networkidle" });
  await page.waitForFunction(
    () => {
      const b = document.getElementById("backend-banner")?.textContent || "";
      return b.includes("CPU") || b.includes("WebGPU") || b.includes("Error");
    },
    null,
    { timeout: 30000 }
  );

  const initHud = await readHud(page);
  console.log("Initial CPU HUD:", initHud);
  if (!initHud.banner.includes("CPU")) {
    throw new Error(`Expected CPU fallback banner, got: ${initHud.banner}`);
  }

  await waitForSpp(page, 2, 45000);
  const cpuDemo = await readHud(page);
  console.log("CPU demo settled:", cpuDemo);
  await page.locator("#rt-canvas").screenshot({ path: "/tmp/rt-browser-tests/cpu_demo_canvas.png" });

  // Also test ?backend=cpu&scene=cornell
  await page.goto(`${BASE_URL}?backend=cpu&scene=cornell`, { waitUntil: "networkidle" });
  await waitForSpp(page, 2, 45000);
  const cpuCornell = await readHud(page);
  console.log("CPU cornell (?backend=cpu):", cpuCornell);
  await page.locator("#rt-canvas").screenshot({ path: "/tmp/rt-browser-tests/cpu_cornell_canvas.png" });

  await browser.close();
  if (errors.length > 0) {
    throw new Error(`Console/page errors in CPU fallback mode:\n${errors.join("\n")}`);
  }
  return { cpuDemo, cpuCornell };
}

const gpuResults = await testWebGpu();
const cpuResults = await testCpuFallback();
fs.writeFileSync("/tmp/rt-browser-tests/results.json", JSON.stringify({ gpuResults, cpuResults }, null, 2));
console.log("\nALL BROWSER TESTS PASSED!");
