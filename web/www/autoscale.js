// Automatic resolution: while something moves, render as many pixels as the GPU manages at a
// smooth frame rate; at rest, trade speed for sharpness.

const MOVING_MS = 14; // GPU time per frame to aim for: 60 fps with some room
const RESTING_MS = 42;
const REST_DELAY = 1200; // still for this long before sharpening
const MIN_FACTOR = 0.4; // of the full width; below this it is too blurry to be useful
const FIRST_GUESS = 0.6; // for a scene never seen before

export function createAutoScale(apply) {
  // Scene -> GPU ms per full-resolution frame at 1 sample. Frames in motion are cheaper (they
  // use the light cache), so the two are kept apart.
  const known = { moving: new Map(), resting: new Map() };
  let scene = "";
  let factor = 1;
  let samples = [];
  let samplesMoving = false;
  let skip = 0; // frames still from before the last change
  let lastMove = 0;
  let lastChange = 0;
  let enabled = false;
  let easy = false; // a scene expected to be fast

  const wanted = (ms) => {
    const moving = ms === MOVING_MS;
    const [own, other] = moving ? [known.moving, known.resting] : [known.resting, known.moving];
    // Until it has been measured, guess from the other one.
    const full = own.get(scene) ?? (other.has(scene) ? other.get(scene) * (moving ? 0.5 : 2) : undefined);
    if (full === undefined) return factor;
    return Math.min(1, Math.max(MIN_FACTOR, Math.sqrt(ms / full)));
  };

  function set(next, now) {
    if (Math.abs(next - factor) < 0.05 * factor && next !== 1) return;
    if (next === factor) return;
    factor = next;
    samples = [];
    skip = 6;
    lastChange = now;
    apply();
  }

  return {
    get factor() {
      return enabled ? factor : 1;
    },
    setEnabled(on) {
      if (on === enabled) return;
      enabled = on;
      samples = [];
      if (on) factor = known.moving.has(scene) || known.resting.has(scene) ? wanted(MOVING_MS) : easy ? 1 : FIRST_GUESS;
    },
    setScene(id, light) {
      scene = id;
      easy = light;
      samples = [];
      skip = 6;
      lastMove = performance.now();
      if (enabled) factor = known.moving.has(id) || known.resting.has(id) ? wanted(MOVING_MS) : light ? 1 : FIRST_GUESS;
    },
    /// The user is about to move something: don't wait for the first slow frame.
    wake(now) {
      lastMove = now;
      if (enabled) set(wanted(MOVING_MS), now);
    },
    /// After every rendered frame. `pixels` is the share of the full resolution's pixels.
    frame(stats, intervalMs, now) {
      if (!enabled) return;
      if (skip > 0) {
        skip--;
        return;
      }
      const moving = stats.spp <= stats.spp_this_frame; // accumulation just restarted
      if (moving) lastMove = now;
      if (moving !== samplesMoving) samples = []; // don't mix the two
      samplesMoving = moving;
      const timed = stats.gpu_sample_ms > 0;
      // Without GPU timings only a missed frame says anything.
      const ms = timed
        ? stats.gpu_sample_ms + stats.gpu_denoise_ms
        : intervalMs;
      samples.push(ms);
      const need = ms > 60 ? 3 : 10;
      if (samples.length < need) return;
      const median = samples.sort((a, b) => a - b)[samples.length >> 1];
      samples = [];
      const share = factor * factor;
      if (timed || median > 19) {
        const full = median / share;
        const costs = moving ? known.moving : known.resting;
        const before = costs.get(scene);
        // Follow changes, but smoothly: timings are noisy.
        costs.set(scene, before === undefined ? full : before * 0.6 + full * 0.4);
      }
      const resting = now - lastMove > REST_DELAY;
      const target = wanted(resting ? RESTING_MS : MOVING_MS);
      // Shrinking is urgent, growing is not, and sharpening once per rest is enough.
      const grows = target > factor;
      if (grows && resting && target < factor * 1.2 && target < 1) return;
      if (grows && !resting && (target < factor * 1.15 || now - lastChange < 900)) return;
      if (!grows && resting && target > factor * 0.7) return;
      set(target, now);
    },
  };
}
