import { chromium } from "playwright-core";
export const sleep = (ms) => new Promise((r) => setTimeout(r, ms));
let fails = 0;
export const check = (n, c, i = "") => { console.log(`${c ? "PASS" : "FAIL"}  ${n} ${i}`); if (!c) fails++; };
export const done = () => process.exit(fails ? 1 : 0);
export async function open(url, { cpu = false, w = 1400, h = 900, reducedMotion = "no-preference" } = {}) {
  const b = await chromium.launch({ executablePath: process.env.CHROME ?? "/usr/bin/google-chrome", headless: true,
    args: ["--headless=new", "--enable-unsafe-webgpu", cpu ? "--disable-features=WebGPU" : "--enable-features=Vulkan,WebGPU", "--use-angle=vulkan", "--ignore-gpu-blocklist", "--no-sandbox"] });
  const p = await (await b.newContext({ viewport: { width: w, height: h }, reducedMotion })).newPage();
  p.errors = [];
  p.on("pageerror", (e) => p.errors.push(e.message));
  p.on("console", (m) => { if (m.type() === "error") p.errors.push(m.text().slice(0, 300)); });
  await p.goto(`http://localhost:8765/${url}`);
  p.b = b;
  p.spp = () => p.$eval("#stat-spp", (e) => parseInt(e.textContent, 10) || 0);
  p.waitSpp = (n, t = 120000) => p.waitForFunction((n) => parseInt(document.getElementById("stat-spp").textContent, 10) >= n, n, { timeout: t });
  p.set = (id, v, ev = "input") => p.$eval(`#${id}`, (e, [v, ev]) => { if (typeof v === "boolean") e.checked = v; else e.value = v; e.dispatchEvent(new Event(ev)); }, [v, ev]);
  return p;
}
