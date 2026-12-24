import { chromium } from "playwright-core";
import { execFileSync } from "node:child_process";
const sleep = (ms) => new Promise((r) => setTimeout(r, ms));
let fail = 0;
const check = (n, c, i = "") => { console.log(`${c ? "PASS" : "FAIL"}  ${n} ${i}`); if (!c) fail++; };
let shot = 0;
// Most saturated 8x8 block (chroma = max - min channel of the block mean, 0..255).
const blockChroma = async (p) => { const f = `/tmp/rt-browser-tests/_spec_${shot++}.png`; await (await p.$("#rt-canvas")).screenshot({ path: f });
  return (execFileSync("python3", ["-c", `
import sys
from PIL import Image
im = Image.open(sys.argv[1]).convert('RGB').resize((64, 36), Image.BOX)
print(max(max(px) - min(px) for px in im.getdata()), sum(sum(px) for px in im.getdata()) / (3 * 64 * 36))`, f]).toString().trim().split(" ").map(Number)); };
async function run(label, extra, url, minSpp) {
  const b = await chromium.launch({ executablePath: process.env.CHROME ?? "/usr/bin/google-chrome", headless: true,
    args: ["--headless=new","--enable-unsafe-webgpu","--enable-features=Vulkan,WebGPU","--use-angle=vulkan","--ignore-gpu-blocklist","--no-sandbox", ...extra] });
  const p = await (await b.newContext({ viewport: { width: 1400, height: 900 } })).newPage();
  const errors = [];
  p.on("pageerror", (e) => errors.push(e.message));
  p.on("console", (m) => { if (m.type() === "error") errors.push(m.text()); });
  await p.goto(url);
  await p.evaluate(() => { localStorage.clear(); sessionStorage.clear(); });
  await p.reload();
  let ok = true;
  try {
    await p.waitForFunction((n) => parseInt(document.getElementById("stat-spp").textContent, 10) >= n, minSpp, { timeout: 180000 });
  } catch { ok = false; }
  check(`${label} prism scene accumulates`, ok, await p.$eval("#stat-spp", (e) => e.textContent));
  check(`${label} scene picker shows prism`, (await p.$eval("#scene-select", (e) => e.value)) === "prism");
  const [c, luma] = await blockChroma(p);
  // At low spp (CPU fallback) per-pixel wavelength noise rivals the rainbow, so the colour
  // check is GPU-only; CPU dispersion is covered by the Rust tests (same code in wasm).
  if (label === "GPU") check(`${label} dispersion produces colour`, c > 30, `max block chroma ${c}`);
  else check(`${label} image is lit`, luma > 8, `mean ${luma.toFixed(1)} (max block chroma ${c})`);
  check(`${label} no console errors`, errors.length === 0, errors.join(" | "));
  await b.close();
}
await run("GPU", [], "http://localhost:8765/?scene=prism", 256);
await run("CPU", ["--disable-features=WebGPU"], "http://localhost:8765/?scene=prism&backend=cpu&res=640x360", 32);
process.exit(fail ? 1 : 0);
