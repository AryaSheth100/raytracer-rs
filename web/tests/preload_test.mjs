import { chromium } from "playwright-core"; import { check, done, sleep } from "./lib.mjs"; import fs from "node:fs";
const dir = "/tmp/rt-browser-tests/profile"; fs.rmSync(dir, { recursive: true, force: true });
const args = ["--headless=new","--enable-unsafe-webgpu","--enable-features=Vulkan,WebGPU","--use-angle=vulkan","--ignore-gpu-blocklist","--no-sandbox"];
const c = await chromium.launchPersistentContext(dir, { executablePath: process.env.CHROME ?? "/usr/bin/google-chrome", headless: true, args, viewport: { width: 1400, height: 900 } });
const list = await (await fetch("http://localhost:8765/precache.json")).json();
let p = await c.newPage(); const errs = []; p.on("pageerror", (e) => errs.push(e.message)); p.on("console", (m) => { if (m.type() === "error") errs.push(m.text().slice(0, 200)); });
let reqs = []; p.on("request", (r) => { if (/\.(rtscene|hdr|rtmesh)/.test(r.url())) reqs.push(r.url().split("/").pop().split("?")[0]); });
await p.goto("http://localhost:8765/?scene=playground"); await p.waitForFunction(() => document.getElementById("preload").dataset.state, null, { timeout: 60000 });
check("downloads everything in the background", (await p.$eval("#preload", (e) => e.dataset.state)) === "ready" && new Set(reqs).size === list.length, `${new Set(reqs).size}/${list.length}`);
check("each file once", reqs.length === list.length, `${reqs.length}`); check("8 scene files + 4 environments", list.length === 12);
const time = {}; const switchTo = async (sel, v) => { reqs = []; const t = Date.now(); await p.selectOption(sel, v); await p.waitForFunction(() => document.getElementById("loading-overlay").classList.contains("hidden") && parseInt(document.getElementById("stat-spp").textContent, 10) >= 1, null, { timeout: 60000 }); return Date.now() - t; };
let net = 0; for (const s of await p.$$eval("#scene-select option", (o) => o.map((x) => x.value))) { time[s] = await switchTo("#scene-select", s); net += reqs.length; }
for (const e of await p.$$eval("#env-select option", (o) => o.map((x) => x.value))) { time[e.slice(0, 12)] = await switchTo("#env-select", e); net += reqs.length; }
check("switching scenes and environments needs no network", net === 0, `${net} requests`); console.log("switch ms", JSON.stringify(time)); check("no errors", errs.length === 0, errs.join("|"));
await p.close(); p = await c.newPage(); reqs = []; p.on("request", (r) => { if (/\.(rtscene|hdr|rtmesh)/.test(r.url())) reqs.push(r.url()); }); await p.goto("http://localhost:8765/?scene=dragon"); await p.waitForFunction(() => document.getElementById("preload").dataset.state, null, { timeout: 60000 });
check("second visit downloads nothing", reqs.length === 0, `${reqs.length}`); await c.close(); done();
