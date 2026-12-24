import { chromium } from "playwright-core";
import { execFileSync } from "node:child_process";
const sleep = (ms) => new Promise((r) => setTimeout(r, ms));
let fail = 0;
const check = (n, c, i = "") => { console.log(`${c ? "PASS" : "FAIL"}  ${n} ${i}`); if (!c) fail++; };
const launch = (extra = []) => chromium.launch({ executablePath: process.env.CHROME ?? "/usr/bin/google-chrome", headless: true,
  args: ["--headless=new","--enable-unsafe-webgpu","--enable-features=Vulkan,WebGPU","--use-angle=vulkan","--ignore-gpu-blocklist","--no-sandbox", ...extra] });
const setRange = (p, id, v) => p.$eval(id, (e, v) => { e.value = String(v); e.dispatchEvent(new Event("input")); }, v);
const spp = (p) => p.$eval("#stat-spp", (e) => parseInt(e.textContent, 10));
// Mean luma of the canvas from a real screenshot (a WebGPU canvas can't be read back from
// script after it has been presented).
let shotN = 0;
const meanLuma = async (p) => {
  const f = `/tmp/rt-browser-tests/_luma_${shotN++}.png`;
  await (await p.$("#rt-canvas")).screenshot({ path: f });
  return parseFloat(execFileSync("python3", ["-c",
    "import sys;from PIL import Image,ImageStat;print(ImageStat.Stat(Image.open(sys.argv[1]).convert('L')).mean[0])", f]).toString());
};

async function run(label, extraArgs, url) {
  const b = await launch(extraArgs);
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
  await sleep(800);

  // A1 Max bounces: 1 bounce (direct light only) must be darker than 30 in a Cornell box.
  await setRange(p, "#bounces-slider", 30); await sleep(2500);
  const l30 = await meanLuma(p);
  await setRange(p, "#bounces-slider", 1); await sleep(2500);
  const l1 = await meanLuma(p);
  check(`${label} bounces: 1 bounce darker than 30`, l1 < l30 * 0.9, `${l1.toFixed(1)} vs ${l30.toFixed(1)}`);
  check(`${label} bounces label`, (await p.$eval("#bounces-value", (e) => e.textContent)) === "1");
  await setRange(p, "#bounces-slider", 30);

  // A3 Render target: stops at exactly the target and shows the done state.
  await p.click("#tab-camera"); await p.selectOption("#target-select", "64");
  await p.keyboard.press("KeyR");
  // The reset applies asynchronously (CPU workers finish their pass first): wait until the
  // old count is gone before waiting for the new target to be reached.
  await p.waitForFunction(() => parseInt(document.getElementById("stat-spp").textContent, 10) < 64, null, { timeout: 60000 });
  await p.waitForFunction(() => /✓/.test(document.getElementById("stat-spp").textContent), null, { timeout: 120000 });
  const s1 = await spp(p); await sleep(1500); const s2 = await spp(p);
  check(`${label} target: stops at 64`, s1 === 64 && s2 === 64, `${s1} -> ${s2}`);
  check(`${label} target: HUD done state`, await p.$eval(".hud-stats", (e) => e.classList.contains("done")));
  await p.selectOption("#target-select", "256");
  await p.waitForFunction(() => parseInt(document.getElementById("stat-spp").textContent, 10) > 64, null, { timeout: 60000 });
  check(`${label} target: raising it resumes`, true);
  await p.selectOption("#target-select", "0");

  // A4 Depth of field + click-to-focus.
  await p.click("#dof-toggle");
  await sleep(300);
  const before = await p.evaluate(() => document.getElementById("focus-value").textContent);
  const box = await (await p.$("#rt-canvas")).boundingBox();
  // Cornell box: the back wall (far) near the top centre, the floor (near) at the bottom.
  await p.mouse.click(box.x + box.width * 0.5, box.y + box.height * 0.25);
  await sleep(1200);
  const far = parseFloat(await p.$eval("#focus-value", (e) => e.textContent));
  await p.mouse.click(box.x + box.width * 0.5, box.y + box.height * 0.95);
  await sleep(1200);
  const near = parseFloat(await p.$eval("#focus-value", (e) => e.textContent));
  check(`${label} click-to-focus changes focus (far > near)`, far > near * 1.1, `before ${before}, far ${far}, near ${near}`);
  check(`${label} reticle shown`, await p.$eval("#focus-reticle", (e) => e.classList.contains("show")));
  await setRange(p, "#aperture-slider", 80);
  await sleep(300);
  check(`${label} aperture label`, (await p.$eval("#aperture-value", (e) => e.textContent)) === "80%");

  // A2 Share link round trip (incl. camera after an orbit drag).
  await p.mouse.move(box.x + box.width * 0.5, box.y + box.height * 0.5);
  await p.mouse.down(); await p.mouse.move(box.x + box.width * 0.6, box.y + box.height * 0.45, { steps: 5 }); await p.mouse.up();
  await setRange(p, "#bounces-slider", 7);
  await setRange(p, "#rays-slider", 3);
  await p.selectOption("#target-select", "1024");
  await sleep(500);
  await p.click("#copy-link-btn");
  await sleep(300);
  const link = await p.$eval("#copy-link-btn", (e) => e.dataset.link);
  check(`${label} toast shown`, await p.$eval("#toast", (e) => e.classList.contains("show")));
  const camA = await p.evaluate(() => new URL(document.getElementById("copy-link-btn").dataset.link).searchParams.get("cam"));
  const p2 = await ctx.newPage();
  p2.on("pageerror", (e) => errors.push("p2 " + e.message));
  await p2.goto(link);
  await p2.waitForFunction(() => parseInt(document.getElementById("stat-spp").textContent, 10) > 4, null, { timeout: 120000 });
  await sleep(500);
  await p2.click("#copy-link-btn");
  await sleep(300);
  const link2 = await p2.$eval("#copy-link-btn", (e) => e.dataset.link);
  const q1 = new URL(link).searchParams, q2 = new URL(link2).searchParams;
  for (const k of ["scene", "bounces", "rays", "stop", "int", "dn"]) {
    check(`${label} link restores ${k}`, q1.get(k) === q2.get(k), `${q1.get(k)} vs ${q2.get(k)}`);
  }
  const c1 = q1.get("cam").split(",").map(Number), c2 = q2.get("cam").split(",").map(Number);
  check(`${label} link restores camera`, c1.every((v, i) => Math.abs(v - c2[i]) < 1e-4 * Math.max(1, Math.abs(v))), `${q1.get("cam")} vs ${q2.get("cam")}`);
  check(`${label} no console errors`, errors.length === 0, errors.join(" | "));
  await b.close();
}

await run("GPU", [], "http://localhost:8765/?scene=cornell-mesh");
await run("CPU", ["--disable-features=WebGPU"], "http://localhost:8765/?scene=cornell-mesh&backend=cpu&res=640x360");
process.exit(fail ? 1 : 0);
