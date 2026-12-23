// Presentation-only helpers for the Apple-style UI. app.js keeps owning all state through
// the original form controls (selects, checkbox, ranges); this file only mirrors them.
//
// - Segmented control <-> hidden #integrator-select: clicking a segment sets the select and
//   fires "change" (which app.js handles); keyboard shortcuts 1/2/3 change the select from
//   app.js, so the segment highlight is re-synced on a short timer.
// - Range sliders: blue fill up to the knob (CSS custom property --pct), also re-synced every
//   tick because app.js sets some values programmatically (e.g. exposure via +/-).
//   CSS positions the fill using --p (the value as a 0..1 fraction).
// - Stepped sliders: highlight the tick label of the selected stop.

const select = document.getElementById("integrator-select");
const segmented = document.getElementById("integrator-segmented");
const segments = segmented ? [...segmented.querySelectorAll("button[data-value]")] : [];
const ranges = [...document.querySelectorAll('input[type="range"]')];
// Tick label rows for stepped sliders: <div class="slider-ticks" data-for="<slider id>">.
const tickRows = [...document.querySelectorAll(".slider-ticks[data-for]")].map((row) => ({
  input: document.getElementById(row.dataset.for),
  ticks: [...row.children],
}));

if (select && segments.length) {
  for (const seg of segments) {
    seg.addEventListener("click", () => {
      if (select.value === seg.dataset.value) return;
      select.value = seg.dataset.value;
      select.dispatchEvent(new Event("change", { bubbles: true }));
      sync();
    });
  }
  // Arrow keys move between segments, like a native segmented control.
  segmented.addEventListener("keydown", (e) => {
    if (e.key !== "ArrowLeft" && e.key !== "ArrowRight") return;
    e.preventDefault();
    e.stopPropagation();
    const i = segments.findIndex((s) => s.dataset.value === select.value);
    const next = segments[(i + (e.key === "ArrowRight" ? 1 : segments.length - 1)) % segments.length];
    next.click();
    next.focus();
  });
}

// Settings tabs (one pane visible at a time); the open tab survives a reload.
const TAB_KEY = "raytracer-rs:tab";
const tabs = [...document.querySelectorAll('.tabs [role="tab"]')];
function openTab(tab, focus) {
  for (const t of tabs) {
    const on = t === tab;
    t.setAttribute("aria-selected", String(on));
    t.tabIndex = on ? 0 : -1;
    document.getElementById(t.getAttribute("aria-controls")).hidden = !on;
  }
  if (focus) tab.focus();
  try { sessionStorage.setItem(TAB_KEY, tab.id); } catch (_) { /* ignore */ }
}
for (const [i, t] of tabs.entries()) {
  t.addEventListener("click", () => openTab(t));
  t.addEventListener("keydown", (e) => {
    const step = { ArrowRight: 1, ArrowLeft: -1 }[e.key];
    if (!step) return;
    e.preventDefault();
    e.stopPropagation();
    openTab(tabs[(i + step + tabs.length) % tabs.length], true);
  });
}
if (tabs.length) {
  let saved = null;
  try { saved = sessionStorage.getItem(TAB_KEY); } catch (_) { /* ignore */ }
  openTab(tabs.find((t) => t.id === saved) ?? tabs[0]);
}

let lastIntegrator = null;
const lastFrac = new Map();

function sync() {
  if (select && select.value !== lastIntegrator) {
    lastIntegrator = select.value;
    for (const seg of segments) {
      const on = seg.dataset.value === select.value;
      seg.setAttribute("aria-checked", on ? "true" : "false");
      seg.tabIndex = on ? 0 : -1;
    }
  }
  for (const r of ranges) {
    const min = parseFloat(r.min || "0");
    const max = parseFloat(r.max || "100");
    const frac = Math.min(1, Math.max(0, (parseFloat(r.value) - min) / (max - min || 1))).toFixed(4);
    if (lastFrac.get(r) !== frac) {
      lastFrac.set(r, frac);
      r.style.setProperty("--p", frac);
    }
  }
  for (const { input, ticks } of tickRows) {
    if (!input) continue;
    const idx = Math.round(parseFloat(input.value) - parseFloat(input.min || "0"));
    ticks.forEach((t, i) => t.classList.toggle("active", i === idx));
  }
}

for (const r of ranges) r.addEventListener("input", sync);

// A light timer (not requestAnimationFrame) so the UI never competes with, or masks the
// state of, the renderer's own frame loop.
sync();
setInterval(sync, 60);
