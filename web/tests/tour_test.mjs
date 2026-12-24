import { open, check, done, sleep } from "./lib.mjs";
import fs from "node:fs";
const touring = (p) => p.evaluate(() => document.body.classList.contains("touring"));
const scene = (p) => p.$eval("#scene-select", (e) => e.value);
let p = await open(""); await p.waitForFunction(() => document.body.classList.contains("touring"), null, { timeout: 60000 }).catch(() => {});
check("plain URL starts the tour", await touring(p)); const seen = []; const caps = new Set(); let i = 0; const t0 = Date.now(); const fpsBy = {};
while (await touring(p) && Date.now() - t0 < 90000) {
  const s = await scene(p); if (seen.at(-1) !== s) seen.push(s); const c = await p.$eval("#tour-caption", (e) => e.textContent); if (c) caps.add(c);
  (fpsBy[s] ??= []).push(await p.$eval("#stat-fps", (e) => parseFloat(e.textContent)));
  await (await p.$("#viewport-wrap")).screenshot({ path: `/tmp/rt-browser-tests/tour_${String(i++).padStart(2, "0")}.png` }); await sleep(900);
}
if (seen.at(-1) !== await scene(p)) seen.push(await scene(p));
console.log("tour took", ((Date.now() - t0) / 1000).toFixed(1), "s; fps", Object.entries(fpsBy).map(([k, v]) => `${k} ${Math.min(...v)}-${Math.max(...v)}`).join(", "));
check("visits every stop and ends in the playground", seen.join() === "playground,breakfast_room,prism,dragon,playground", seen.join()); check("all captions shown", caps.size === 7, `${caps.size}`);
check("ends by itself", !(await touring(p))); await sleep(1200); check("playground is live after the tour", (await p.spp()) > 10); check("tour: no console errors", p.errors.length === 0, p.errors.join("|"));
await p.click("#tour-btn"); await sleep(1500); check("Tour button replays", await touring(p)); await p.keyboard.press("w"); await sleep(600); check("a key takes over", !(await touring(p)));
await p.click("#tour-btn"); await sleep(1500); await p.mouse.click(400, 400); await sleep(600); check("a click takes over", !(await touring(p))); await sleep(2500); check("still running fine", (await p.spp()) > 5 && p.errors.length === 0, p.errors.join("|")); await p.b.close();
p = await open("?scene=demo"); await p.waitSpp(5); await sleep(800); check("shared link: no autoplay", !(await touring(p))); await p.b.close();
p = await open("", { reducedMotion: "reduce" }); await p.waitSpp(5); await sleep(800); check("reduced motion: no autoplay, playground shown", !(await touring(p)) && (await scene(p)) === "playground"); await p.b.close();
p = await open("?backend=cpu&res=640x360"); await p.waitSpp(1); check("CPU: no autoplay, no tour button", !(await touring(p)) && await p.$eval("#tour-btn", (e) => e.hidden)); await p.b.close(); done();
