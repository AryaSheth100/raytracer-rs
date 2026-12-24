import { chromium } from "playwright-core";
const sleep = (ms) => new Promise((r) => setTimeout(r, ms));
let fail = 0;
const check = (n, c, i = "") => { console.log(`${c ? "PASS" : "FAIL"}  ${n} ${i}`); if (!c) fail++; };
const launch = (extra = []) => chromium.launch({ executablePath: process.env.CHROME ?? "/usr/bin/google-chrome", headless: true,
  args: ["--headless=new","--enable-unsafe-webgpu","--enable-features=Vulkan,WebGPU","--use-angle=vulkan","--ignore-gpu-blocklist","--no-sandbox", ...extra] });
const setRays = (p, idx) => p.$eval("#rays-slider", (e, v) => { e.value = String(v); e.dispatchEvent(new Event("input")); }, idx);
const spp = (p) => p.$eval("#stat-spp", (e) => parseInt(e.textContent, 10));
async function rate(p, ms = 3000) { const a = await spp(p); await sleep(ms); return ((await spp(p)) - a) / (ms / 1000); }

let b = await launch();
let ctx = await b.newContext({ viewport: { width: 1400, height: 900 } });
let p = await ctx.newPage();
const errors = [];
p.on("pageerror", (e) => errors.push(e.message));
p.on("console", (m) => { if (m.type() === "error") errors.push(m.text()); });
await p.goto("http://localhost:8765/?scene=cornell");
await p.evaluate(() => { localStorage.clear(); sessionStorage.clear(); });
await p.reload();
await p.waitForFunction(() => /Backend: WebGPU$/.test(document.getElementById("backend-banner").textContent), null, { timeout: 60000 });
await sleep(1500);
check("default label Auto", (await p.$eval("#rays-value", (e) => e.textContent)) === "Auto");
const autoRate = await rate(p);
await setRays(p, 4); // 8 rays
await p.keyboard.press("KeyR"); // reset accumulation so the count restarts on a multiple of 8
await sleep(1200);
const values = [];
for (let i = 0; i < 12; i++) { values.push(await spp(p)); await sleep(97); }
check("8/frame: label", (await p.$eval("#rays-value", (e) => e.textContent)) === "8 / frame");
check("8/frame: samples arrive in multiples of 8", values.every((v) => v % 8 === 0), values.join(","));
const r8 = await rate(p);
check("8/frame converges at least as fast as Auto, ~8 x fps", r8 >= autoRate * 0.95 && r8 > 400, `${autoRate.toFixed(0)} -> ${r8.toFixed(0)} spp/s`);
await setRays(p, 6); // 32
await sleep(1500);
const r32 = await rate(p);
const fps32 = await p.$eval("#stat-fps", (e) => parseFloat(e.textContent));
check("32/frame works", r32 > 0 && (await p.$eval("#rays-value", (e) => e.textContent)) === "32 / frame", `${r32.toFixed(0)} spp/s, ${fps32} fps`);
// Throughput must be measured over real elapsed time: the GPU's ray rate is roughly the
// same whatever the samples-per-frame setting (regression: it was ~8x inflated at 16/frame).
const mrays = () => p.$eval("#stat-mrays", (e) => parseFloat(e.textContent));
await p.selectOption("#scene-select", "breakfast_room");
await p.waitForFunction(() => parseInt(document.getElementById("stat-spp").textContent, 10) > 30, null, { timeout: 120000 });
await setRays(p, 0);
await sleep(4000);
const mAuto = await mrays();
await setRays(p, 5); // 16
await sleep(6000);
const m16 = await mrays();
const fps16 = await p.$eval("#stat-fps", (e) => parseFloat(e.textContent));
check("Mrays/s at 16/frame is in a sane range vs Auto", m16 > 0.5 * mAuto && m16 < 8.0 * mAuto, `auto ${mAuto} vs 16/frame ${m16} Mrays/s (${fps16} fps)`);
// Independent check of the readout: rays counted by the GPU divided by wall-clock time over
// a 6 s window (no camera motion, so no accumulation reset) must match the HUD's Mrays/s.
const rays = () => p.$eval("#stat-mrays", (e) => parseFloat(e.dataset.totalRays || "0"));
const r0 = await rays(), t0 = Date.now();
await sleep(6000);
const r1 = await rays(), t1 = Date.now();
const measured = (r1 - r0) / ((t1 - t0) / 1000) / 1e6;
const shown = await mrays();
check("HUD Mrays/s matches rays / wall time (16/frame)", measured > 0 && Math.abs(shown - measured) / measured < 0.35, `HUD ${shown} vs measured ${measured.toFixed(1)} Mrays/s`);
// Survives a scene switch (new renderer) and a reload (persisted).
await setRays(p, 3); // 4
await p.selectOption("#scene-select", "mori_knob");
await p.waitForFunction(() => parseInt(document.getElementById("stat-spp").textContent, 10) > 40, null, { timeout: 60000 });
await p.keyboard.press("KeyR");
// The new scene's specialised shader compiles on the first frames after a switch; wait until
// accumulation is running again before sampling the per-frame increments.
await p.waitForFunction(() => parseInt(document.getElementById("stat-spp").textContent, 10) < 16, null, { timeout: 60000 });
await p.waitForFunction(() => parseInt(document.getElementById("stat-spp").textContent, 10) >= 16, null, { timeout: 60000 });
const v2 = []; for (let i = 0; i < 8; i++) { v2.push(await spp(p)); await sleep(97); }
check("persists across scene switch (multiples of 4)", v2.every((v) => v % 4 === 0) && v2.at(-1) > v2[0], v2.join(","));
await p.reload();
await p.waitForFunction(() => /WebGPU/.test(document.getElementById("backend-banner").textContent), null, { timeout: 60000 });
await sleep(800);
check("persists across reload", (await p.$eval("#rays-value", (e) => e.textContent)) === "4 / frame");
check("no console errors", errors.length === 0, errors.join(" | "));
// Safe mode: capped at 1.
await p.evaluate(() => { localStorage.setItem("raytracer-rs:gpu-lost", "1"); sessionStorage.setItem("raytracer-rs:try-gpu-once", "1"); });
await p.reload();
await p.waitForFunction(() => /safe mode/.test(document.getElementById("backend-banner").textContent), null, { timeout: 60000 });
await setRays(p, 5);
await sleep(300);
check("safe mode caps at 1", (await p.$eval("#rays-value", (e) => e.textContent)) === "1 / frame");
await b.close();

// CPU fallback: capped at 8 per pass.
b = await launch(["--disable-features=WebGPU"]);
p = await (await b.newContext({ viewport: { width: 1400, height: 900 } })).newPage();
await p.goto("http://localhost:8765/?backend=cpu&scene=cornell");
await p.waitForFunction(() => /CPU/.test(document.getElementById("backend-banner").textContent), null, { timeout: 60000 });
await p.waitForFunction(() => parseInt(document.getElementById("stat-spp").textContent, 10) > 0, null, { timeout: 60000 });
await setRays(p, 6);
await sleep(300);
const cpuLabel = await p.$eval("#rays-value", (e) => e.textContent);
check("CPU caps at 8", cpuLabel === "8 / frame", cpuLabel);
const c0 = await spp(p); await sleep(4000); const c1 = await spp(p);
check("CPU accumulates with 8 per pass", c1 > c0, `${c0} -> ${c1}`);
await b.close();
process.exit(fail ? 1 : 0);
