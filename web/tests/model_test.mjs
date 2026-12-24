import { open, check, done, sleep } from "./lib.mjs"; import { fileURLToPath } from "node:url";
const p = await open("?scene=playground", { w: 1440, h: 900 }); await p.waitSpp(10); const errs = []; p.on("pageerror", (e) => errs.push(e.message)); p.on("console", (m) => { if (m.type() === "error") errs.push(m.text()); });
const b = await (await p.$("#rt-canvas")).boundingBox(); let i = 0;
for (const [name, movable] of [["Duck", true], ["DamagedHelmet", true], ["Fox", true], ["Avocado", true], ["WaterBottle", true], ["BoxTextured", true], ["ABeautifulGame", false]]) {
  await p.setInputFiles("#model-input", `/tmp/rt-browser-tests/models/${name}.glb`); await p.waitForFunction((n) => document.getElementById("loading-overlay").classList.contains("hidden") && document.querySelector('#scene-select option[value="custom"]')?.textContent.includes(n), name, { timeout: 60000 }); await p.waitSpp(20);
  const pick = () => p.evaluate(() => { const v = window.raytracer.viewer, h = []; for (let y = 0.05; y < 0.98; y += 0.03) for (let x = 0.05; x < 0.98; x += 0.02) { const s = v.pick(x, y, false); if (s && JSON.parse(s).movable) h.push([x, y]); } return h.length ? h[h.length >> 1] : null; });
  const at = await pick(); if (!movable) { check(`${name}: too big to move, still shown`, at === null); continue; }
  check(`${name}: can be grabbed`, !!at); if (!at) continue; await p.screenshot({ path: `/tmp/rt-browser-tests/M${i}a.png` });
  const t = await p.evaluate(() => { const v = window.raytracer.viewer; const P = Object.getPrototypeOf(v); if (!P.__w) { P.__w = P.render_frame; } const o = P.__w; window.__t = []; if (o) P.render_frame = function (...a) { const t = performance.now(); const r = o.apply(this, a); window.__t.push(performance.now() - t); return r; }; return !!o; });
  const q = [b.x + at[0] * b.width, b.y + at[1] * b.height]; await p.mouse.move(...q); await p.mouse.down(); for (let k = 0; k < 45; k++) { await p.mouse.move(q[0] + 90 * Math.sin(k / 7), q[1] - Math.min(k, 20) * 7); await sleep(16); } await p.screenshot({ path: `/tmp/rt-browser-tests/M${i}b.png` });
  const fps = parseFloat(await p.$eval("#stat-fps", (e) => e.textContent)); await p.mouse.up(); const cpu = await p.evaluate(() => { const a = window.__t.slice(-30).sort((x, y) => x - y); return a.length ? a[a.length >> 1].toFixed(1) : "?"; });
  let rest = -1; for (let k = 0; k < 24; k++) { await sleep(500); if ((await p.spp()) > 40) { rest = (k + 1) / 2; break; } } check(`${name}: smooth, then comes to rest`, fps > 45 && rest > 0, `${fps} fps, ${cpu} ms/frame CPU, rest after ${rest}s`); await p.screenshot({ path: `/tmp/rt-browser-tests/M${i}c.png` }); i++;
}
check("no errors", errs.length === 0, errs.slice(0, 3).join("|")); await p.b.close(); done();
