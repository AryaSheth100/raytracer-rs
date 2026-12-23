// Scene and environment files: downloaded once, kept in memory and in the browser's Cache
// Storage, so switching scenes never waits for the network again.

const VERSION = "__BUILD__"; // replaced by scripts/build_web.sh
const CACHE = "raytracer-rs-assets";
const PARALLEL = 3;

const memory = new Map(); // url -> Uint8Array
const running = new Map(); // url -> { promise, listeners }
let files = new Map(); // url -> { hash, bytes }, from precache.json

export async function loadFileList() {
  try {
    const list = await (await fetch(`./precache.json?v=${VERSION}`)).json();
    files = new Map(list.map((f) => [f.url, f]));
  } catch (err) {
    console.warn("No file list; assets are loaded on demand:", err);
  }
}

const versioned = (url) => (files.has(url) ? `${url}?v=${files.get(url).hash}` : url);

async function openCache() {
  try {
    return await caches.open(CACHE); // missing outside secure contexts, may throw when private
  } catch (_) {
    return null;
  }
}

async function read(response, total, report) {
  if (!response.body?.getReader) return new Uint8Array(await response.arrayBuffer());
  const reader = response.body.getReader();
  const chunks = [];
  let received = 0;
  for (;;) {
    const { done, value } = await reader.read();
    if (done) break;
    chunks.push(value);
    received += value.byteLength;
    report(received, total);
  }
  const out = new Uint8Array(received);
  let offset = 0;
  for (const c of chunks) {
    out.set(c, offset);
    offset += c.byteLength;
  }
  return out;
}

/// The file's bytes. `onProgress(received, total)` is only called while it really downloads,
/// also when someone else (the background download) started it.
export function getAsset(url, onProgress) {
  if (memory.has(url)) return Promise.resolve(memory.get(url));
  let job = running.get(url);
  if (!job) {
    job = { listeners: new Set(), promise: null };
    const report = (received, total) => job.listeners.forEach((l) => l(received, total));
    job.promise = (async () => {
      const key = versioned(url);
      const cache = await openCache();
      const hit = await cache?.match(key);
      let bytes;
      if (hit) {
        bytes = new Uint8Array(await hit.arrayBuffer());
      } else {
        const response = await fetch(key);
        if (!response.ok) throw new Error(`Failed to fetch ${url}: HTTP ${response.status}`);
        const total = Number(response.headers.get("content-length")) || files.get(url)?.bytes || 0;
        bytes = await read(response, total, report);
        // Keeping it is a bonus: ignore full or forbidden storage.
        cache?.put(key, new Response(bytes)).catch(() => {});
      }
      memory.set(url, bytes);
      return bytes;
    })().finally(() => running.delete(url));
    running.set(url, job);
  }
  if (onProgress) job.listeners.add(onProgress);
  return job.promise;
}

/// Decompress a scene bundle with the browser's own zlib, off the main thread. The result is
/// the same bundle marked as uncompressed; the WASM side can also read the packed one.
export async function unpackScene(bytes) {
  const header = bytes && new DataView(bytes.buffer, bytes.byteOffset, 16);
  const packed = header?.getUint32(0, false) === 0x52545331 /* RTS1 */ && header.getUint32(4, true) === 0;
  if (!packed || typeof DecompressionStream === "undefined") return bytes;
  const size = header.getUint32(8, true);
  const out = new Uint8Array(16 + size);
  out.set(bytes.subarray(0, 16));
  new DataView(out.buffer).setUint32(4, 1, true);
  const reader = new Blob([bytes.subarray(16)]).stream().pipeThrough(new DecompressionStream("deflate")).getReader();
  let offset = 16;
  for (;;) {
    const { done, value } = await reader.read();
    if (done) break;
    out.set(value, offset);
    offset += value.byteLength;
  }
  if (offset !== out.length) throw new Error("Scene file is incomplete");
  return out;
}

/// Download everything in the background, `first` before the rest. Calls
/// `onChange({ done, count, bytes, total })`.
export async function downloadAll(first, onChange) {
  const queue = [...files.keys()].sort((a, b) => Number(first.includes(b)) - Number(first.includes(a)));
  const count = queue.length;
  const total = [...files.values()].reduce((sum, f) => sum + f.bytes, 0);
  let done = 0;
  let bytes = 0;
  const failed = [];
  const next = async () => {
    for (let url = queue.shift(); url; url = queue.shift()) {
      try {
        await getAsset(url);
        done++;
        bytes += files.get(url).bytes;
        onChange({ done, count, bytes, total });
      } catch (err) {
        failed.push(url);
        console.warn("Background download failed:", err);
      }
    }
  };
  await Promise.all(Array.from({ length: PARALLEL }, next));
  // Drop files of earlier versions.
  const cache = await openCache();
  const wanted = new Set([...files.keys()].map((u) => new URL(versioned(u), document.baseURI).href));
  for (const request of (await cache?.keys()) ?? []) {
    if (!wanted.has(request.url)) await cache.delete(request);
  }
  return failed.length === 0;
}
