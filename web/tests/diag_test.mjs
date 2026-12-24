import { chromium } from "playwright-core";
const browser = await chromium.launch({
  executablePath: process.env.CHROME ?? "/usr/bin/google-chrome", headless: true,
  args: ["--headless=new", "--enable-unsafe-webgpu", "--enable-features=Vulkan,WebGPU",
         "--use-angle=vulkan", "--ignore-gpu-blocklist", "--no-sandbox"],
});
const page = await (await browser.newContext()).newPage();
const errors = [];
page.on("pageerror", (e) => errors.push(e.message));
page.on("console", (m) => { if (m.type() === "error") errors.push(m.text()); });
let fail = 0;
const check = (n, c, i = "") => { console.log(`${c ? "PASS" : "FAIL"}  ${n} ${i}`); if (!c) fail++; };

// Full clean run.
await page.goto("http://localhost:8765/diag.html");
await page.evaluate(() => localStorage.clear());
await page.reload();
await page.waitForFunction(() => /Ready/.test(document.getElementById("status").textContent), null, { timeout: 60000 });
check("nothing runs on load", !(await page.$eval("#report", (e) => e.value)).includes(": OK"));
await page.click("#all-btn");
await page.waitForFunction(() => /^(All steps done|That step)/.test(document.getElementById("status").textContent), null, { timeout: 300000 });
const report = await page.$eval("#report", (e) => e.value);
console.log(report);
check("all steps OK", (report.match(/: OK \(/g) || []).length === 13);
check("no console errors", errors.length === 0, errors.join(" | "));

// Simulated hang: step 4 was "running" when the page died -> recorded as culprit, rest continue.
await page.evaluate(() => {
  const ids = ["display","denoise","stage-brute-mis","thr-bvh-hit","thr-demo"]; const s = { results: Object.fromEntries(ids.map((i) => [i, { ok: true, text: "OK" }])), running: "thr-cornell", env: {} };
  localStorage.setItem("raytracer-rs:diag:v4", JSON.stringify(s));
});
await page.reload();
await page.waitForFunction(() => /Ready/.test(document.getElementById("status").textContent), null, { timeout: 60000 });
const r1 = await page.$eval("#report", (e) => e.value);
check("hung step recorded on load", /6\. thr-cornell: HUNG/.test(r1));
check("no step auto-runs after a hang", /7\. thr-materials: pending/.test(r1));
await page.click("#all-btn");
await page.waitForFunction(() => /^(All steps done|That step)/.test(document.getElementById("status").textContent), null, { timeout: 300000 });
const r2 = await page.$eval("#report", (e) => e.value);
check("hung step recorded", /6. thr-cornell: HUNG/.test(r2));
check("later steps continued", /7. thr-materials: OK/.test(r2) && /13. flat-bunny: OK/.test(r2));
await page.screenshot({ path: "/tmp/rt-browser-tests/diag.png", fullPage: true });
await browser.close();
process.exit(fail ? 1 : 0);
