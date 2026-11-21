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
const WINDOW = parseFloat(q.get("window") || "0");   // encoder window in seconds; 0 = whole clip at once
const CONTEXT = parseFloat(q.get("context") || "4");
const PHASE = 16;
const toOut = (sec) => Math.max(PHASE, Math.round(sec * 50 / PHASE) * PHASE);

// Port of zipfa.model.window_plan: [featStart, featEnd, keepStart, keepEnd] per window.
function windowPlan(nFeat, windowOut, contextOut) {
  const nOut = (nFeat - 7) >> 1;
  if (!windowOut || nOut <= windowOut) return [[0, nFeat, 0, nOut]];
  const plan = [];
  for (let k0 = 0; k0 < nOut;) {
    const o0 = Math.max(k0 - contextOut, 0);
    let o1, k1;
    if (o0 + windowOut >= nOut) { o1 = k1 = nOut; } else { o1 = o0 + windowOut; k1 = o1 - contextOut; }
    plan.push([2 * o0, o1 === nOut ? nFeat : 2 * o1 + 7, k0, k1]);
    k0 = k1;
  }
  return plan;
}

// Run the encoder window by window and stitch the kept frames, as zipfa.model.ZipfaModel.log_probs does.
async function logProbs(sess, feats, frames) {
  const plan = windowPlan(frames, WINDOW ? toOut(WINDOW) : 0, toOut(CONTEXT));
  const parts = []; let vocab = 0;
  for (const [f0, f1, k0, k1] of plan) {
    const n = f1 - f0;
    const out = await sess.run({
      x: new ort.Tensor("float32", feats.subarray(f0 * 80, f1 * 80), [1, n, 80]),
      x_lens: new ort.Tensor("int64", BigInt64Array.from([BigInt(n)]), [1]),
    });
    vocab = out.log_probs.dims[2];
    parts.push(out.log_probs.data.slice((k0 - f0 / 2) * vocab, (k1 - f0 / 2) * vocab));
  }
  const total = new Float32Array(parts.reduce((a, p) => a + p.length, 0));
  let off = 0; for (const p of parts) { total.set(p, off); off += p.length; }
  return { data: total, frames: total.length / vocab, windows: plan.length };
}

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
  const r = { model: MODEL, precision: PRECISION, threads: THREADS, seconds: SECONDS, arena: ARENA, window: WINDOW, context: CONTEXT,
              cross_origin_isolated: self.crossOriginIsolated };
  const frames = Math.round(SECONDS * FPS);
  const feats = await features(frames);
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
  let out = await logProbs(sess, feats, frames);
  r.wasm_mb_after_first_run = MB(wasmBytes());
  const t0 = performance.now();
  for (let k = 0; k < RUNS; k++) out = await logProbs(sess, feats, frames);
  r.model_ms = (performance.now() - t0) / RUNS;
  r.wasm_mb_peak = MB(wasmBytes());
  r.out_frames = out.frames;
  r.n_windows = out.windows;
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
