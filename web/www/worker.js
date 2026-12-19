import init, { CpuWorker, init_panic_hook } from "./pkg/raytracer_web.js";

let worker = null;

self.onmessage = async (event) => {
  const msg = event.data;
  try {
    if (msg.type === "init") {
      await init(msg.wasmUrl);
      init_panic_hook();
      worker = new CpuWorker();
      self.postMessage({ type: "ready", workerId: msg.workerId });
      return;
    }

    if (msg.type === "set_scene") {
      worker.set_scene(
        msg.sceneId,
        msg.aspect,
        msg.hdrBytes ? new Uint8Array(msg.hdrBytes) : undefined,
        msg.bunnyBytes ? new Uint8Array(msg.bunnyBytes) : undefined,
        msg.rtsceneBytes ? new Uint8Array(msg.rtsceneBytes) : undefined,
        msg.envOverride ?? undefined
      );
      self.postMessage({ type: "scene_ready", requestId: msg.requestId });
      return;
    }

    if (msg.type === "render") {
      const res = worker.render_rows(
        msg.workerId,
        msg.numWorkers,
        msg.width,
        msg.height,
        msg.passIdx,
        msg.spp,
        msg.integratorId,
        msg.camParams
      );
      const rgb = res.take_rgb();
      const aov = res.take_aov();
      const rays = res.rays();
      res.free();
      self.postMessage(
        {
          type: "rows_done",
          workerId: msg.workerId,
          generation: msg.generation,
          passIdx: msg.passIdx,
          spp: msg.spp,
          rgbBuffer: rgb.buffer,
          aovBuffer: aov.buffer,
          rays,
        },
        [rgb.buffer, aov.buffer]
      );
    }
  } catch (err) {
    self.postMessage({
      type: "error",
      requestId: msg.requestId ?? null,
      error: String(err),
    });
  }
};
