import { open, check, done, sleep } from "./lib.mjs";
const p = await open("?scene=playground"); await p.waitSpp(8);
const box = await (await p.$("#rt-canvas")).boundingBox();
const px = (x, y) => [box.x + x * box.width, box.y + y * box.height];
const pick = (x, y) => p.evaluate(([x, y]) => { const s = window.raytracer.viewer.pick(x, y, false); return s ? JSON.parse(s) : null; }, [x, y]);
const moving = () => p.evaluate(() => window.raytracer.viewer.is_moving());
// find a movable ball by scanning
async function find(pred) { for (let y = 0.15; y < 0.9; y += 0.03) for (let x = 0.1; x < 0.9; x += 0.02) { const k = await pick(x, y); if (k && pred(k)) { const n = await pick(x + 0.012, y + 0.02); if (n && n.kind === k.kind && n.color === k.color) return [x + 0.006, y + 0.01, k]; } } return null; }
const shot = async (n) => (await p.$("#rt-canvas")).screenshot({ path: `/tmp/rt-browser-tests/play_${n}.png` });
check("scene is still at first (accumulates)", !(await moving())); await sleep(1500); await shot("0_still");
const ball = await find((k) => k.movable && k.type === "lamp");
check("found the glowing ball", !!ball, JSON.stringify(ball));
let [x, y] = ball;
await p.mouse.move(...px(x, y)); await p.mouse.down(); await sleep(50);
const cam0 = await p.evaluate(() => Array.from(window.raytracer.viewer.camera_state()).join());
for (let i = 1; i <= 20; i++) { await p.mouse.move(...px(x - 0.012 * i, y - 0.006 * i)); await sleep(16); }
check("dragging moves the ball", await moving()); await sleep(300); await shot("1_held");
const under = await pick(x - 0.24, y - 0.12);
check("ball is under the pointer", under?.type === "lamp", JSON.stringify(under));
check("camera did not move", cam0 === await p.evaluate(() => Array.from(window.raytracer.viewer.camera_state()).join()));
for (let i = 1; i <= 8; i++) { await p.mouse.move(...px(x - 0.24 + 0.04 * i, y - 0.12 + 0.02 * i)); await sleep(16); }
await p.mouse.up(); await sleep(350); await shot("2_thrown");
check("keeps moving after release", await moving());
for (let i = 0; i < 6; i++) { await p.keyboard.press("b"); await sleep(180); }
await shot("3_balls");
const fps = await p.$eval("#stat-fps", (e) => parseFloat(e.textContent)); console.log("fps while moving:", fps);
await p.waitForFunction(() => !window.raytracer.viewer.is_moving(), null, { timeout: 40000 }).then(() => check("comes to rest", true), () => check("comes to rest", false));
await sleep(1500); check("accumulates again at rest", (await p.spp()) > 20, `${await p.spp()} spp`); await shot("4_rest");
// drag on empty space still turns the camera
await p.mouse.move(...px(0.05, 0.05)); await p.mouse.down(); await p.mouse.move(...px(0.1, 0.08)); await p.mouse.up();
check("drag on background turns the camera", cam0 !== await p.evaluate(() => Array.from(window.raytracer.viewer.camera_state()).join()));
await p.waitSpp(8);
// editor
const g = await find((k) => k.kind === "ball" && k.type !== "lamp"); await p.mouse.click(...px(g[0], g[1])); await sleep(200);
check("click opens the editor", await p.$eval("#object-editor", (e) => !e.classList.contains("hidden")));
await p.click('#editor-kind button[data-kind="metal"]'); await p.set("editor-color", "#ff8800"); await p.set("editor-rough", "0.2"); await sleep(300);
let k = await pick(g[0], g[1]); check("ball turned to metal", k.type === "metal" && k.color === "#ff8800" && k.roughness === 0.2, JSON.stringify(k));
await p.click('#editor-kind button[data-kind="lamp"]'); await sleep(1200); k = await pick(g[0], g[1]); check("ball turned into a lamp", k.type === "lamp"); await shot("5_lamp");
const f = await (async () => { for (let y = 0.6; y < 0.9; y += 0.02) for (let x = 0.4; x < 0.9; x += 0.02) { const k = await pick(x, y); if (k?.kind === "mesh") return [x, y]; } })(); await p.mouse.click(...px(f[0], f[1])); await sleep(200);
check("mesh can't become a lamp", await p.$eval('#editor-kind button[data-kind="lamp"]', (e) => e.disabled));
await p.click('#editor-kind button[data-kind="metal"]'); await sleep(1000); check("floor/wall turned to metal", (await pick(f[0], f[1])).type === "metal"); await shot("6_mesh");
await p.keyboard.press("Escape"); check("Esc closes the editor", await p.$eval("#object-editor", (e) => e.classList.contains("hidden")));
// time of day
await p.set("sky-toggle", true, "change"); await sleep(2500); await shot("7_day"); await p.set("time-slider", "17.6"); await sleep(1500); await shot("8_dusk");
check("time label", (await p.$eval("#time-value", (e) => e.textContent)) === "17:36");
await p.click("#copy-link-btn"); await sleep(400); check("time in share link", (await p.$eval("#copy-link-btn", (e) => e.dataset.link)).includes("time=17.60"));
check("no console errors", p.errors.length === 0, p.errors.join(" | ")); await p.b.close(); done();
