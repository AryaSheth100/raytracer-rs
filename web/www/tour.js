// Guided tour: short camera flights through scenes with one-line captions. Starts by itself on
// the plain URL; any input hands over control.

const $ = (id) => document.getElementById(id);
const sleep = (ms) => new Promise((r) => setTimeout(r, ms));
const ease = (t) => t * t * (3 - 2 * t);
const mix = (a, b, t) => a.map((v, i) => v + (b[i] - v) * t);

/// Camera state (see CameraController::state) looking from `from` to `at`.
function cameraState(from, at, vfov) {
  const d = at.map((v, i) => v - from[i]);
  const len = Math.hypot(...d);
  return new Float64Array([...from, Math.atan2(d[2], d[0]), Math.asin(d[1] / len), len, vfov, 0, 0]);
}

// Each stop: scene, seconds, camera from/at at the start and end, captions as [second, text],
// and optional actions as [second, function(viewer)]. `each` runs every frame. The camera stops
// after `move` seconds (default: all of them): glass only gets clean while it is still.
const STOPS = [
  {
    scene: "playground",
    seconds: 9,
    vfov: 36,
    from: [[6.4, 1.5, 7.6], [1.6, 2.1, 7.4]],
    at: [[0.4, 0.9, 0], [-0.2, 0.95, 0]],
    captions: [
      [0, "Every frame here is path traced live on your GPU"],
      [4.2, "Nothing is baked: move an object and its light moves with it"],
    ],
    actions: [
      [3.8, (v) => v.throw_ball(0.36, 0.47)],
      [4.5, (v) => v.throw_ball(0.6, 0.5)],
      [5.1, (v) => v.throw_ball(0.47, 0.4)],
      [5.8, (v) => v.throw_ball(0.54, 0.47)],
    ],
  },
  {
    scene: "breakfast_room",
    heavy: true,
    seconds: 9,
    vfov: 45,
    from: [[1.9, 2.2, 6.3], [0.9, 2.0, 4.9]],
    at: [[-0.8, 1.1, -1.5], [-0.8, 1.2, -1.5]],
    captions: [
      [0, "One sun and one window light this whole room, bounce by bounce"],
      [4.6, "The morning sun climbs, and every reflection follows"],
    ],
    exposure: 1.7,
    each: (v, t) => v.set_time_of_day(8.05 + 0.95 * t),
  },
  {
    scene: "prism",
    seconds: 7,
    move: 3.5,
    vfov: 32,
    // Ends where the spectrum in the prism faces the camera.
    from: [[1.5, 1.1, 4.4], [0, 1.15, 4.3]],
    at: [[0.2, 0.7, 0], [-0.3, 0.72, 0]],
    captions: [[0, "Glass bends each colour by its own amount, so white light splits"]],
  },
  {
    scene: "dragon",
    seconds: 9.5,
    move: 4,
    vfov: 35,
    from: [[-1.05, 0.3, 0.72], [-0.35, 0.36, 1.12]],
    exposure: -0.4,
    at: [[-0.02, 0.02, 0.02], [0, 0.0, 0.02]],
    captions: [
      [0, "250,000 triangles of gold"],
      [4.4, "…or glass, with one click"],
    ],
    actions: [
      [4.4, (v) => {
        if (v.pick(0.5, 0.5, true)) v.edit_selected("glass", 1, 1, 1, 0, 0);
      }],
    ],
  },
];

export function setupTour({ viewer, load, preload, restore, fps }) {
  const layer = $("tour");
  const caption = $("tour-caption");
  const dots = $("tour-dots");
  let run = 0; // increases when a tour starts or stops; a loop with an old value ends

  function setCaption(text) {
    if (caption.dataset.text === text) return;
    caption.dataset.text = text;
    caption.classList.remove("show");
    setTimeout(() => {
      caption.textContent = text;
      if (text) caption.classList.add("show");
    }, 220);
  }

  async function play() {
    if (!viewer()) return;
    const me = ++run;
    const active = () => run === me;
    document.body.classList.add("touring");
    layer.classList.remove("hidden");
    let stops = STOPS;
    const drawDots = (current) => {
      dots.replaceChildren(...stops.map((_, i) => {
        const d = document.createElement("i");
        d.classList.toggle("on", i === current);
        return d;
      }));
    };
    for (let i = 0; i < stops.length && active(); i++) {
      const stop = stops[i];
      drawDots(i);
      layer.classList.add("dark");
      setCaption("");
      await sleep(i === 0 ? 0 : 380);
      if (!active()) return;
      if (!(await load(stop.scene))) return finish();
      if (!active()) return;
      if (stops[i + 1]) preload(stops[i + 1].scene);
      const camera = (t) =>
        viewer()?.set_camera_state(cameraState(mix(...stop.from, ease(t)), mix(...stop.at, ease(t)), stop.vfov));
      camera(0);
      if (stop.exposure !== undefined) viewer()?.set_exposure_ev(stop.exposure);
      stop.each?.(viewer(), 0);
      await sleep(250);
      layer.classList.remove("dark");
      const start = performance.now();
      const pending = [...(stop.actions ?? [])];
      let arrived = false;
      for (;;) {
        await new Promise(requestAnimationFrame);
        if (!active() || !viewer()) return;
        const secs = (performance.now() - start) / 1000;
        const t = Math.min(1, secs / stop.seconds);
        const travelled = Math.min(1, secs / (stop.move ?? stop.seconds));
        if (!arrived) camera(travelled);
        arrived = travelled >= 1;
        stop.each?.(viewer(), t);
        while (pending.length && secs >= pending[0][0]) pending.shift()[1](viewer());
        setCaption(stop.captions.findLast(([at]) => secs >= at)[1]);
        if (t >= 1) break;
      }
      // Slower GPUs skip the heavy room rather than show a slideshow.
      if (i === 0 && fps() < 35) stops = stops.filter((s) => !s.heavy);
    }
    if (active()) {
      layer.classList.add("dark");
      setCaption("");
      await sleep(380);
      if (active() && (await load("playground"))) finish("Your turn: grab something and throw it");
    }
  }

  function finish(message = "") {
    run++;
    layer.classList.remove("dark");
    document.body.classList.remove("touring");
    restore(message);
    setCaption("");
    setTimeout(() => layer.classList.toggle("hidden", !document.body.classList.contains("touring")), 400);
  }

  const touring = () => document.body.classList.contains("touring");
  function interrupt(e) {
    if (touring() && e.isTrusted) finish();
  }
  for (const type of ["pointerdown", "keydown", "wheel", "touchstart"]) {
    window.addEventListener(type, interrupt, { capture: true, passive: true });
  }
  $("tour-btn").addEventListener("click", () => play());
  $("tour-btn").hidden = !viewer();

  return { play, touring };
}
