// Presentation-only helpers for the Apple-style UI. app.js keeps owning all state through
// the original form controls (selects, checkbox, ranges); this file only mirrors them.
//
// - Segmented control <-> hidden #integrator-select: clicking a segment sets the select and
//   fires "change" (which app.js handles); keyboard shortcuts 1/2/3 change the select from
//   app.js, so the segment highlight is re-synced on a short timer.
// - Range sliders: blue fill up to the knob (CSS custom property --pct), also re-synced every
//   tick because app.js sets some values programmatically (e.g. exposure via +/-).

const select = document.getElementById("integrator-select");
const segmented = document.getElementById("integrator-segmented");
const segments = segmented ? [...segmented.querySelectorAll("button[data-value]")] : [];
const ranges = [...document.querySelectorAll('input[type="range"]')];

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

let lastIntegrator = null;
const lastPct = new Map();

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
    const pct = `${(((parseFloat(r.value) - min) / (max - min || 1)) * 100).toFixed(2)}%`;
    if (lastPct.get(r) !== pct) {
      lastPct.set(r, pct);
      r.style.setProperty("--pct", pct);
    }
  }
}

for (const r of ranges) r.addEventListener("input", sync);

// A light timer (not requestAnimationFrame) so the UI never competes with, or masks the
// state of, the renderer's own frame loop.
sync();
setInterval(sync, 60);
