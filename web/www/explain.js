// "How it works": draws the light paths of a clicked pixel over the image, and a divider that
// compares two renderings side by side.

const PATHS = 14;
const GROW_MS = 1600; // time for light to travel the longest path
const STRIDE = 11; // values per segment, see Interaction::project_paths

const $ = (id) => document.getElementById(id);

export function setupExplain({ viewer, canvas, bounces, ensureDenoiser, showToast }) {
  const overlay = $("path-overlay");
  const toggle = $("paths-toggle");
  const compare = $("compare-select");
  const divider = $("split-divider");
  let shown = null; // { start, count }
  let split = 0.5;

  // --- Light paths -------------------------------------------------------------------------------
  function clear() {
    if (!shown) return;
    shown = null;
    viewer()?.clear_paths();
    overlay.classList.add("hidden");
    $("path-info").classList.add("hidden");
  }

  function show(p) {
    const v = viewer();
    if (!v) return;
    const [count, lit, average] = v.show_paths(p.x, p.y, PATHS);
    shown = { start: performance.now() };
    overlay.classList.remove("hidden");
    $("path-info").classList.remove("hidden");
    $("path-info").textContent =
      `${count} light paths for this one pixel · ${lit} found light · ${average.toFixed(1)} bounces on average. ` +
      "Drag to look around.";
  }

  toggle.addEventListener("change", () => {
    if (toggle.checked) showToast("Click anywhere in the image");
    else clear();
  });

  /// Draw the recorded paths from the current viewpoint; called every frame.
  function draw(now) {
    const v = viewer();
    if (!shown || !v) return;
    if (v.is_moving()) return clear(); // the scene no longer matches the paths
    const rect = canvas().getBoundingClientRect();
    const parent = overlay.offsetParent.getBoundingClientRect();
    const scale = Math.min(2, window.devicePixelRatio || 1);
    const [w, h] = [Math.round(rect.width * scale), Math.round(rect.height * scale)];
    if (overlay.width !== w || overlay.height !== h) [overlay.width, overlay.height] = [w, h];
    Object.assign(overlay.style, {
      left: `${rect.left - parent.left}px`,
      top: `${rect.top - parent.top}px`,
      width: `${rect.width}px`,
      height: `${rect.height}px`,
    });
    const reached = Math.min(1.1, ((now - shown.start) / GROW_MS) * 1.1);
    const g = overlay.getContext("2d");
    g.clearRect(0, 0, w, h);
    g.fillStyle = "rgba(0, 0, 0, 0.45)";
    g.fillRect(0, 0, w, h);
    g.globalCompositeOperation = "lighter";
    g.lineCap = "round";
    const s = v.path_segments();
    for (let i = 0; i < s.length; i += STRIDE) {
      const [, start, end, x0, y0, x1, y1, r, gr, b, outcome] = s.subarray(i, i + STRIDE);
      if (reached <= start) continue;
      const t = Math.min(1, (reached - start) / Math.max(1e-6, end - start));
      const [ax, ay] = [x0 * w, y0 * h];
      const [bx, by] = [ax + (x1 * w - ax) * t, ay + (y1 * h - ay) * t];
      const shadowRay = outcome === 3;
      const alpha = shadowRay ? 0.5 : outcome === 0 ? 0.25 : 0.85;
      g.strokeStyle = `rgba(${Math.round(r * 255)}, ${Math.round(gr * 255)}, ${Math.round(b * 255)}, ${alpha})`;
      g.lineWidth = (shadowRay ? 0.9 : 1.8) * scale;
      g.setLineDash(shadowRay ? [4 * scale, 4 * scale] : []);
      g.beginPath();
      g.moveTo(ax, ay);
      g.lineTo(bx, by);
      g.stroke();
      if (t >= 1 && !shadowRay) {
        g.fillStyle = g.strokeStyle;
        g.beginPath();
        g.arc(bx, by, 2.6 * scale, 0, 2 * Math.PI);
        g.fill();
      }
    }
    g.globalCompositeOperation = "source-over";
  }

  // --- Comparison divider ----------------------------------------------------------------------
  function applySplit() {
    const mode = compare.value;
    if (mode === "denoiser") ensureDenoiser();
    viewer()?.set_split(mode, split, 1);
    divider.classList.toggle("hidden", !mode);
    if (!mode) return;
    $("split-left").textContent = mode === "denoiser" ? "Raw samples" : "Direct light only";
    $("split-right").textContent = mode === "denoiser" ? "Denoised" : `Up to ${bounces()} bounces`;
    place();
  }
  function place() {
    if (!compare.value) return;
    const rect = canvas().getBoundingClientRect();
    const parent = divider.offsetParent?.getBoundingClientRect();
    if (!parent) return;
    Object.assign(divider.style, {
      left: `${rect.left - parent.left + split * rect.width}px`,
      top: `${rect.top - parent.top}px`,
      height: `${rect.height}px`,
    });
  }
  compare.addEventListener("change", applySplit);
  window.addEventListener("resize", place);
  divider.addEventListener("pointerdown", (e) => {
    e.preventDefault();
    e.stopPropagation();
    divider.setPointerCapture(e.pointerId);
    const move = (ev) => {
      const rect = canvas().getBoundingClientRect();
      split = Math.min(0.98, Math.max(0.02, (ev.clientX - rect.left) / rect.width));
      viewer()?.set_split(compare.value, split, 1);
      place();
    };
    divider.addEventListener("pointermove", move);
    divider.addEventListener("pointerup", () => divider.removeEventListener("pointermove", move), { once: true });
  });

  function refresh() {
    $("explain-group").classList.toggle("disabled", !viewer());
  }
  refresh();

  return {
    /// Returns true if the click was used to show light paths.
    click(p) {
      if (!toggle.checked) return false;
      show(p);
      return true;
    },
    showPathsAt: show,
    clearPaths: clear,
    draw(now) {
      draw(now);
      place();
    },
    sceneChanged() {
      clear();
      refresh();
      applySplit();
    },
  };
}
