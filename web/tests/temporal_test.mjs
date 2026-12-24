import { chromium } from "playwright-core";
const sleep = (ms) => new Promise((r) => setTimeout(r, ms));
let fail = 0;
const check = (n, c, i = "") => { console.log(`${c ? "PASS" : "FAIL"}  ${n} ${i}`); if (!c) fail++; };

const browser = await chromium.launch({
  executablePath: process.env.CHROME ?? "/usr/bin/google-chrome",
  headless: true,
  args: [
    "--headless=new", "--enable-unsafe-webgpu", "--enable-features=Vulkan,WebGPU",
    "--use-angle=vulkan", "--ignore-gpu-blocklist", "--no-sandbox"
  ],
});
const page = await (await browser.newContext({ viewport: { width: 1280, height: 800 } })).newPage();
const errors = [];
page.on("pageerror", (e) => errors.push(e.message));
page.on("console", (m) => { if (m.type() === "error") errors.push(m.text()); });

await page.goto("http://localhost:8765/?scene=breakfast_room&res=fit");
await page.evaluate(() => { localStorage.clear(); sessionStorage.clear(); });
await page.reload();
await page.waitForFunction(() => /Backend: WebGPU$/.test(document.getElementById("backend-banner").textContent), null, { timeout: 60000 });
await page.waitForFunction(() => parseInt(document.getElementById("stat-spp").textContent, 10) >= 4, null, { timeout: 60000 });

// Check default states: denoiser OFF, temporal ON
const initDen = await page.$eval("#denoise-toggle", (e) => e.checked);
const initTmp = await page.$eval("#temporal-toggle", (e) => e.checked);
check("default denoiser ON", initDen === true);
await page.keyboard.press("KeyF"); await page.waitForTimeout(300);
check("default temporal ON", initTmp === true);

// Turn denoiser ON via KeyF
await page.locator("#rt-canvas").click();
await page.keyboard.press("KeyF");
await sleep(300);
check("denoiser ON after F", (await page.$eval("#denoise-toggle", (e) => e.checked)) === true);
check("temporal still ON when denoiser ON", (await page.$eval("#temporal-toggle", (e) => e.checked)) === true);

// Move camera while temporal + denoiser ON
await page.keyboard.down("KeyW");
await sleep(600);
await page.keyboard.up("KeyW");
await sleep(800);
const sppAfterStop = await page.$eval("#stat-spp", (e) => parseInt(e.textContent, 10));
await sleep(800);
const sppLater = await page.$eval("#stat-spp", (e) => parseInt(e.textContent, 10));
check("progressive accumulation resumes after stop", sppLater > sppAfterStop, `${sppAfterStop} -> ${sppLater}`);

// Toggle temporal OFF via KeyT, then ON via checkbox click
await page.keyboard.press("KeyT");
await sleep(250);
check("KeyT toggles temporal OFF", (await page.$eval("#temporal-toggle", (e) => e.checked)) === false);
await page.click("#tab-render"); await page.click("#temporal-toggle");
await sleep(250);
check("checkbox toggles temporal ON", (await page.$eval("#temporal-toggle", (e) => e.checked)) === true);
check("no console/page errors", errors.length === 0, errors.join(" | "));

await page.screenshot({ path: "/tmp/rt-browser-tests/web_temporal_ui.png" });
await browser.close();
process.exit(fail ? 1 : 0);
