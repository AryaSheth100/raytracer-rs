// Direct manipulation of the scene: grab and throw balls and movable meshes, edit objects, time of day.
// The engine (picking, physics, live scene updates) is in Rust; this maps pointer input to it
// and owns the object editor card.

const DRAG_START_PX = 4;

const $ = (id) => document.getElementById(id);

function hexToLinear(hex) {
  const f = (i) => {
    const v = parseInt(hex.slice(i, i + 2), 16) / 255;
    return v <= 0.04045 ? v / 12.92 : ((v + 0.055) / 1.055) ** 2.4;
  };
  return [f(1), f(3), f(5)];
}

function formatHour(h) {
  const m = Math.round(h * 60);
  return `${Math.floor(m / 60)}:${String(m % 60).padStart(2, "0")}`;
}

// Scenes lit by the physical sky from the start, and their hour (PLAYGROUND_HOUR in scene.rs).
const SCENE_HOUR = { playground: 16.4 };

export function setupPlay({ viewer, canvas, clickSelects, reloadScene, sceneSky, showToast, onClick }) {
  const editor = $("object-editor");
  const kinds = [...$("editor-kind").querySelectorAll("button")];
  const skyToggle = $("sky-toggle");
  const timeSlider = $("time-slider");
  let press = null; // pointer pressed: { x, y, movable, moved, holding }
  let kind = "matte";
  let mouse = { x: 0.5, y: 0.45 };

  const interactive = () => viewer()?.is_interactive() ?? false;
  const at = (clientX, clientY) => {
    const r = canvas().getBoundingClientRect();
    return { x: (clientX - r.left) / r.width, y: (clientY - r.top) / r.height };
  };
  const inside = (p) => p.x >= 0 && p.x <= 1 && p.y >= 0 && p.y <= 1;
  const pick = (p, select) => {
    const s = inside(p) ? viewer()?.pick(p.x, p.y, select) : "";
    return s ? JSON.parse(s) : null;
  };

  // --- Object editor -----------------------------------------------------------------------
  function showKind(k) {
    kind = k;
    for (const b of kinds) b.setAttribute("aria-checked", String(b.dataset.kind === k));
    $("editor-color-row").classList.toggle("hidden", k === "glass");
    $("editor-rough-row").classList.toggle("hidden", k === "matte" || k === "lamp");
    $("editor-power-row").classList.toggle("hidden", k !== "lamp");
  }
  function openEditor(info) {
    $("editor-title").textContent = info.kind === "ball" ? "Ball" : "Surface";
    $("editor-color").value = info.color;
    $("editor-rough").value = String(info.roughness);
    if (info.power > 0) $("editor-power").value = String(Math.min(40, info.power));
    for (const b of kinds) {
      // Mesh surfaces can't become lamps, and existing mesh lamps stay as they are.
      b.disabled = info.kind === "mesh" && (b.dataset.kind === "lamp") !== (info.type === "lamp");
    }
    showKind(info.type);
    editor.classList.remove("hidden");
  }
  function closeEditor() {
    editor.classList.add("hidden");
  }
  function applyEdit() {
    const [r, g, b] = hexToLinear($("editor-color").value);
    const ok = viewer()?.edit_selected(
      kind, r, g, b, parseFloat($("editor-rough").value), parseFloat($("editor-power").value)
    );
    if (ok === false) showToast("This light can't be changed");
  }
  for (const b of kinds) {
    b.addEventListener("click", () => {
      const from = kind;
      showKind(b.dataset.kind);
      // Pure white or black metal/matte is rarely what someone wants after glass or a lamp.
      if (from === "glass" && kind === "metal") $("editor-color").value = "#ffd700";
      applyEdit();
    });
  }
  for (const id of ["editor-color", "editor-rough", "editor-power"]) $(id).addEventListener("input", applyEdit);
  $("editor-close").addEventListener("click", closeEditor);

  // --- Time of day ----------------------------------------------------------------------------
  let skyPending = false;
  function applySky() {
    $("time-value").textContent = formatHour(parseFloat(timeSlider.value));
    $("time-group").classList.toggle("disabled", !skyToggle.checked);
    if (!skyToggle.checked || skyPending) return;
    skyPending = true; // at most one new sky per displayed frame while dragging
    requestAnimationFrame(() => {
      skyPending = false;
      const v = viewer();
      if (v && skyToggle.checked) v.set_time_of_day(parseFloat(timeSlider.value));
    });
  }
  let skyFromScene = false; // on because of the scene, not the user: ends with the scene
  /// A scene that comes with the physical sky shows its hour in the controls.
  function syncSky() {
    const hour = SCENE_HOUR[sceneSky()];
    if (hour === undefined || skyOff) return;
    skyToggle.checked = true;
    skyFromScene = true;
    timeSlider.value = String(hour);
    $("time-value").textContent = formatHour(hour);
    $("time-group").classList.remove("disabled");
  }
  let skyOff = false; // switched off by the user for this scene
  skyToggle.addEventListener("change", () => {
    skyFromScene = false;
    applySky();
    skyOff = !skyToggle.checked;
    if (skyOff) reloadScene();
  });
  syncSky();
  timeSlider.addEventListener("input", applySky);

  // --- Balls ------------------------------------------------------------------------------------
  function throwBall(p) {
    if (!interactive()) return;
    viewer().throw_ball(p.x, p.y);
  }
  $("throw-btn").addEventListener("click", () => throwBall({ x: 0.5, y: 0.45 }));

  function refresh() {
    const on = interactive();
    $("play-group").classList.toggle("disabled", !on);
    $("play-hint").textContent = on
      ? "Drag things that can move to pick them up, let go to throw them. Click an object to change its material."
      : "Grabbing, throwing and editing need WebGPU.";
  }
  refresh();

  let hoverTimer = 0;
  function hover(p) {
    if (hoverTimer) return;
    hoverTimer = setTimeout(() => {
      hoverTimer = 0;
      if (!press && interactive()) canvas().style.cursor = pick(mouse, false)?.movable ? "grab" : "";
    }, 60);
    mouse = p;
  }

  return {
    /// Returns true if the press is on a ball, so the camera must not react to it.
    pointerDown(cx, cy, button) {
      if (button !== 0 || !interactive()) return false;
      const p = at(cx, cy);
      const info = pick(p, false);
      press = { cx, cy, p, movable: !!info?.movable, moved: false, holding: false };
      return press.movable;
    },
    /// Returns true while a ball is being dragged.
    pointerMove(cx, cy) {
      const p = at(cx, cy);
      if (!press) {
        hover(p);
        return false;
      }
      if (!press.moved && Math.hypot(cx - press.cx, cy - press.cy) > DRAG_START_PX) {
        press.moved = true;
        if (press.movable && viewer()?.grab(press.p.x, press.p.y)) {
          press.holding = true;
          canvas().style.cursor = "grabbing";
        }
      }
      if (press.holding) viewer()?.drag(p.x, p.y);
      return press.movable;
    },
    pointerUp(cx, cy, button) {
      if (!press || button !== 0) return;
      const { holding, moved, p } = press;
      press = null;
      canvas().style.cursor = "";
      if (holding) {
        viewer()?.release();
      } else if (!moved && clickSelects() && interactive()) {
        if (onClick(p)) return;
        const info = pick(p, true);
        if (info) openEditor(info);
        else closeEditor();
      }
    },
    cancel() {
      if (press?.holding) viewer()?.release();
      press = null;
    },
    wheel(lines) {
      if (!press?.holding) return false;
      viewer()?.push_pull(lines);
      return true;
    },
    key(code) {
      if (code === "KeyB") {
        throwBall(inside(mouse) ? mouse : { x: 0.5, y: 0.45 });
        return true;
      }
      if (code === "Escape" && !editor.classList.contains("hidden")) {
        closeEditor();
        return true;
      }
      return false;
    },
    sceneChanged() {
      press = null;
      closeEditor();
      refresh();
      if (SCENE_HOUR[sceneSky()] !== undefined && !skyOff) {
        syncSky();
      } else {
        if (skyFromScene) skyToggle.checked = skyFromScene = false;
        applySky();
      }
    },
    timeOfDay: () => (skyToggle.checked ? parseFloat(timeSlider.value) : null),
    setTimeOfDay(h) {
      timeSlider.value = String(h);
      skyToggle.checked = true;
      applySky();
    },
  };
}
