import { chromium } from "playwright-core";
import { execFileSync } from "node:child_process";
const sleep = (ms) => new Promise((r) => setTimeout(r, ms));
let fail = 0;
const check = (n, c, i = "") => { console.log(`${c ? "PASS" : "FAIL"}  ${n} ${i}`); if (!c) fail++; };
const S = "/tmp/rt-browser-tests/models";
const stats = async (p, f) => {
  await (await p.$("#rt-canvas")).screenshot({ path: f });
  return execFileSync("python3", ["-c",
    "import sys;from PIL import Image,ImageStat;im=Image.open(sys.argv[1]).convert('RGB');s=ImageStat.Stat(im);print(' '.join(f'{v:.1f}' for v in s.mean+s.stddev))", f]).toString().trim().split(" ").map(Number);
};
async function run(label, extra, url) {
  const b = await chromium.launch({ executablePath: process.env.CHROME ?? "/usr/bin/google-chrome", headless: true,
    args: ["--headless=new","--enable-unsafe-webgpu","--enable-features=Vulkan,WebGPU","--use-angle=vulkan","--ignore-gpu-blocklist","--no-sandbox", ...extra] });
  const p = await (await b.newContext({ viewport: { width: 1400, height: 900 } })).newPage();
  const errors = [];
  p.on("pageerror", (e) => errors.push(e.message));
  p.on("console", (m) => { if (m.type() === "error") errors.push(m.text()); });
  await p.goto(url);
  await p.evaluate(() => { localStorage.clear(); sessionStorage.clear(); });
  await p.reload();
  await p.waitForFunction(() => parseInt(document.getElementById("stat-spp").textContent, 10) > 2, null, { timeout: 120000 });
  for (const [name, files] of [
    ["Duck (PNG)", [`${S}/Duck.glb`]],
    ["DamagedHelmet (JPEG via browser)", [`${S}/DamagedHelmet.glb`]],
    ["BoomBox (masked emission)", [`${S}/BoomBox.glb`]],
    ["BoxTextured .gltf + .bin + .png", [`${S}/BoxTexturedSep/BoxTextured.gltf`, `${S}/BoxTexturedSep/BoxTextured0.bin`, `${S}/BoxTexturedSep/CesiumLogoFlat.png`]],
  ]) {
    const t0 = Date.now();
    await p.setInputFiles("#model-input", files);
    await p.waitForFunction(() => document.getElementById("scene-select").value === "custom" &&
      document.getElementById("loading-overlay").classList.contains("hidden") &&
      parseInt(document.getElementById("stat-spp").textContent, 10) > 16, null, { timeout: 180000 });
    const dt = Date.now() - t0;
    await sleep(1500);
    const [r, g, bl, sr, sg, sb] = await stats(p, `/tmp/rt-browser-tests/gltf_${label}_${name.split(" ")[0]}.png`);
    const optText = await p.$eval('#scene-select option[value="custom"]', (o) => o.textContent);
    check(`${label} ${name}: loads and renders`, optText.includes(files[0].split("/").pop()) && Math.max(r, g, bl) < 250 && (sr + sg + sb) > 15,
      `${dt} ms, mean ${r}/${g}/${bl}, std ${sr}/${sg}/${sb}`);
  }
  // Drag and drop (synthetic drop of the served sample)
  await p.evaluate(async () => {
    const bytes = await (await fetch("./_test/BoxTextured.glb")).arrayBuffer();
    const dt = new DataTransfer();
    dt.items.add(new File([bytes], "dropped-box.glb"));
    window.dispatchEvent(new DragEvent("dragenter", { dataTransfer: dt, bubbles: true }));
    window.__overlayShown = !document.getElementById("drop-overlay").classList.contains("hidden");
    window.dispatchEvent(new DragEvent("drop", { dataTransfer: dt, bubbles: true }));
  });
  await p.waitForFunction(() => /dropped-box\.glb/.test(document.querySelector('#scene-select option[value="custom"]').textContent) &&
    parseInt(document.getElementById("stat-spp").textContent, 10) > 8, null, { timeout: 120000 });
  check(`${label} drag-and-drop: overlay shown and model loaded`, await p.evaluate(() => window.__overlayShown));
  await p.click("#copy-link-btn");
  await sleep(300);
  check(`${label} share link refused for local model`, /can't be shared/.test(await p.$eval("#toast", (e) => e.textContent)));
  await p.selectOption("#scene-select", "cornell");
  await p.waitForFunction(() => parseInt(document.getElementById("stat-spp").textContent, 10) > 4, null, { timeout: 60000 });
  check(`${label} switching back to a built-in scene works`, true);
  check(`${label} no console errors`, errors.length === 0, errors.join(" | "));
  await b.close();
}
await run("GPU", [], "http://localhost:8765/?scene=cornell");
await run("CPU", ["--disable-features=WebGPU"], "http://localhost:8765/?scene=cornell&backend=cpu&res=640x360");
process.exit(fail ? 1 : 0);
