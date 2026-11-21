// zipfa WASM memory probe. Loaded by mem.html after the WebAssembly.Memory hook.
// Waits for window.__go (set by tools/run_web_mem.py after it reads the baseline process memory),
// unless ?auto=1. Results go to window.__results; window.__done is set when finished.
"use strict";

const q = new URLSearchParams(location.search);
const MODEL = q.get("model") || "latin";
const PRECISION = q.get("precision") || "int8";
const THREADS = parseInt(q.get("threads") || "1", 10);
const SECONDS = parseFloat(q.get("seconds") || "4.6");
const ARENA = q.get("arena") !== "0";
const RUNS = parseInt(q.get("runs") || "3", 10);
const FPS = 100; // fbank frames per second

const logEl = document.getElementById("log");
const log = (m) => { logEl.textContent += m + "\n"; console.log(m); };
const MB = (b) => b / 1048576;
const wasmBytes = () => window.__wasmMems.reduce((s, m) => s + m.buffer.byteLength, 0);

async function uaMemory() {
  if (!performance.measureUserAgentSpecificMemory) return { error: "measureUserAgentSpecificMemory not available" };
  try {
    const r = await Promise.race([performance.measureUserAgentSpecificMemory(), new Promise((res) => setTimeout(() => res(null), 30000))]);
    return r ? { bytes: r.bytes } : { error: "timed out" };
  } catch (e) { return { error: String(e.message || e) }; }
}

// Hand control to the driver so it can read process memory at this point (no-op with ?auto=1).
async function stage(name) {
  if (q.get("auto") === "1") return;
  window.__stage = name;
  while (window.__ack !== name) await new Promise((r) => setTimeout(r, 20));
}

// Features of the requested length, cut from or tiled out of the 72 s clip (memory doesn't depend on content).
async function features(frames) {
  const src = new Float32Array(await (await fetch("assets/latin_long.feats.f32")).arrayBuffer());
  const srcFrames = src.length / 80, out = new Float32Array(frames * 80);
  for (let t = 0; t < frames; t++) out.set(src.subarray((t % srcFrames) * 80, (t % srcFrames + 1) * 80), t * 80);
  return out;
}

async function main() {
  if (q.get("auto") !== "1") while (!window.__go) await new Promise((r) => setTimeout(r, 50));
  ort.env.wasm.wasmPaths = new URL("assets/ort/", location.href).href;
  ort.env.wasm.numThreads = THREADS;
  const r = { model: MODEL, precision: PRECISION, threads: THREADS, seconds: SECONDS, arena: ARENA,
              cross_origin_isolated: self.crossOriginIsolated };
  const frames = Math.round(SECONDS * FPS);
  const feeds = {
    x: new ort.Tensor("float32", await features(frames), [1, frames, 80]),
    x_lens: new ort.Tensor("int64", BigInt64Array.from([BigInt(frames)]), [1]),
  };
  let bytes = new Uint8Array(await (await fetch(
    `assets/models/${MODEL}/${PRECISION === "int8" ? "model.int8.onnx" : "model.onnx"}`)).arrayBuffer());
  r.model_file_mb = MB(bytes.length);
  await stage("fetched");
  const sess = await ort.InferenceSession.create(bytes,
    { executionProviders: ["wasm"], graphOptimizationLevel: "all", enableCpuMemArena: ARENA });
  bytes = null;
  await stage("loaded");
  r.n_memories = window.__wasmMems.length;
  r.wasm_mb_after_load = MB(wasmBytes());
  let out = await sess.run(feeds);
  r.wasm_mb_after_first_run = MB(wasmBytes());
  const t0 = performance.now();
  for (let k = 0; k < RUNS; k++) out = await sess.run(feeds);
  r.model_ms = (performance.now() - t0) / RUNS;
  r.wasm_mb_peak = MB(wasmBytes());
  r.out_frames = out.log_probs.dims[1];
  out = null;
  await stage("ran");
  const ua = await uaMemory();
  r.page_mb_ua = ua.bytes === undefined ? null : MB(ua.bytes);
  if (ua.error) r.page_ua_error = ua.error;
  window.__results = r;
  window.__done = true;
  log(JSON.stringify(r));
}

main().catch((e) => { log("FATAL " + e); window.__results = { fatal: String(e) }; window.__done = true; });
