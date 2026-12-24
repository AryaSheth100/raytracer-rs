import { chromium } from "playwright-core";
import { execFileSync } from "node:child_process";
const sleep = (ms) => new Promise((r) => setTimeout(r, ms));
let fail = 0;
const check = (n, c, i = "") => { console.log(`${c ? "PASS" : "FAIL"}  ${n} ${i}`); if (!c) fail++; };
let shot = 0;
const luma = async (p) => { const f = `/tmp/rt-browser-tests/_fog_${shot++}.png`; await (await p.$("#rt-canvas")).screenshot({ path: f });
  return parseFloat(execFileSync("python3", ["-c", "import sys;from PIL import Image,ImageStat;print(ImageStat.Stat(Image.open(sys.argv[1]).convert('L')).mean[0])", f]).toString()); };
async function run(label, extra, url) {
  const b = await chromium.launch({ executablePath: process.env.CHROME ?? "/usr/bin/google-chrome", headless: true,
    args: ["--headless=new","--enable-unsafe-webgpu","--enable-features=Vulkan,WebGPU","--use-angle=vulkan","--ignore-gpu-blocklist","--no-sandbox", ...extra] });
  const ctx = await b.newContext({ viewport: { width: 1400, height: 900 } });
  await ctx.grantPermissions(["clipboard-read", "clipboard-write"]);
  const p = await ctx.newPage();
  const errors = [];
  p.on("pageerror", (e) => errors.push(e.message));
  p.on("console", (m) => { if (m.type() === "error") errors.push(m.text()); });
  await p.goto(url);
  await p.evaluate(() => { localStorage.clear(); sessionStorage.clear(); });
  await p.reload();
  await p.waitForFunction(() => parseInt(document.getElementById("stat-spp").textContent, 10) > 8, null, { timeout: 120000 });
  check(`${label} fog off by default`, (await p.$eval("#fog-value", (e) => e.textContent)) === "Off" && await p.$eval("#fog-g-group", (e) => e.classList.contains("disabled")));
  await sleep(2500);
  const l0 = await luma(p);
  await p.$eval("#fog-slider", (e) => { e.value = "3"; e.dispatchEvent(new Event("input")); });
  await p.waitForFunction(() => parseInt(document.getElementById("stat-spp").textContent, 10) > 16, null, { timeout: 120000 });
  await sleep(3500);
  const l1 = await luma(p);
  check(`${label} fog changes the image`, Math.abs(l1 - l0) > 3, `luma ${l0.toFixed(1)} -> ${l1.toFixed(1)}`);
  check(`${label} fog label + anisotropy enabled`, (await p.$eval("#fog-value", (e) => e.textContent)) === "τ 3.0" && !(await p.$eval("#fog-g-group", (e) => e.classList.contains("disabled"))));
  await p.click("#copy-link-btn"); await sleep(300);
  const link = await p.$eval("#copy-link-btn", (e) => e.dataset.link);
  check(`${label} share link carries fog`, new URL(link).searchParams.get("fog") === "3");
  check(`${label} no console errors`, errors.length === 0, errors.join(" | "));
  await b.close();
}
await run("GPU", [], "http://localhost:8765/?scene=cornell-mesh");
await run("CPU", ["--disable-features=WebGPU"], "http://localhost:8765/?scene=cornell-mesh&backend=cpu&res=640x360");
process.exit(fail ? 1 : 0);
