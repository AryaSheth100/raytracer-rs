import { chromium } from "playwright-core";
const sleep = (ms) => new Promise((r) => setTimeout(r, ms));
let fail = 0;
const check = (n, c, i = "") => { console.log(`${c ? "PASS" : "FAIL"}  ${n} ${i}`); if (!c) fail++; };
const launch = (extra = []) => chromium.launch({ executablePath: process.env.CHROME ?? "/usr/bin/google-chrome", headless: true,
  args: ["--headless=new", "--enable-unsafe-webgpu", "--enable-features=Vulkan,WebGPU", "--use-angle=vulkan",
         "--ignore-gpu-blocklist", "--no-sandbox", ...extra] });

let browser = await launch();
let page = await (await browser.newContext({ viewport: { width: 1400, height: 900 }, deviceScaleFactor: 2 })).newPage();
const errors = [];
page.on("pageerror", (e) => errors.push(e.message));
page.on("console", (m) => { if (m.type() === "error") errors.push(m.text()); });
const spp = () => page.$eval("#stat-spp", (e) => parseInt(e.textContent, 10));
await page.goto("http://localhost:8765/?scene=bunny");
await page.evaluate(() => { localStorage.clear(); sessionStorage.clear(); });
await page.reload();
await page.waitForFunction(() => /Backend: WebGPU$/.test(document.getElementById("backend-banner").textContent), null, { timeout: 60000 });
await sleep(1500);
const fit = await page.evaluate(() => [document.getElementById("rt-canvas").width, document.getElementById("rt-canvas").height]);
check("fit uses device pixels (dpr 2 -> > 1280 wide)", fit[0] > 1280, fit.join("x"));
const disabled = await page.$$eval("#res-select option", (os) => os.filter((o) => o.disabled).map((o) => o.value));
check("GPU: no preset disabled up to 4K", disabled.length === 0, disabled.join(","));
for (const res of ["640x360", "1920x1080", "2560x1440", "3840x2160"]) {
  await page.click("#tab-render"); await page.selectOption("#res-select", res);
  await sleep(800);
  const s0 = await spp();
  await sleep(2500);
  const s1 = await spp();
  const dims = await page.evaluate(() => `${document.getElementById("rt-canvas").width}x${document.getElementById("rt-canvas").height}`);
  const fps = await page.$eval("#stat-fps", (e) => e.textContent);
  check(`${res}: canvas size`, dims === res, dims);
  check(`${res}: accumulating`, s1 > s0, `${s0} -> ${s1}, ${fps} fps`);
  if (res === "3840x2160") await page.screenshot({ path: "/tmp/rt-browser-tests/res_4k.png" });
}
check("scale slider disabled for presets", await page.$eval("#scale-slider", (e) => e.disabled));
await page.reload();
await page.waitForFunction(() => /Backend: WebGPU/.test(document.getElementById("backend-banner").textContent), null, { timeout: 60000 });
await sleep(1000);
check("choice persisted across reload", (await page.$eval("#res-select", (e) => e.value)) === "3840x2160");
await page.selectOption("#res-select", "fit");
await page.$eval("#scale-slider", (e) => { e.value = "2.0"; e.dispatchEvent(new Event("input")); });
await sleep(800);
const fit2 = await page.evaluate(() => document.getElementById("rt-canvas").width);
check("fit x200% clamps at 3840 wide", fit2 === 3840, String(fit2));
check("no console errors (GPU)", errors.length === 0, errors.join(" | "));
await browser.close();

// CPU fallback: presets above 1080p disabled.
browser = await launch(["--disable-features=WebGPU"]);
page = await (await browser.newContext({ viewport: { width: 1400, height: 900 } })).newPage();
await page.goto("http://localhost:8765/?backend=cpu");
await page.waitForFunction(() => /CPU/.test(document.getElementById("backend-banner").textContent), null, { timeout: 60000 });
await sleep(1000);
const dis = await page.$$eval("#res-select option", (os) => os.filter((o) => o.disabled).map((o) => o.value));
check("CPU: 1440p and 4K disabled", dis.join(",") === "2560x1440,3840x2160", dis.join(","));
await browser.close();
process.exit(fail ? 1 : 0);
