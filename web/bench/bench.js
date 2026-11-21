// zipfa browser benchmark: onnxruntime-web WASM vs WebGPU on the packaged models.
// Inputs come from tools/make_web_bench.py (web/bench/assets/). Results go to window.__results;
// window.__done is set when finished (the Playwright driver tools/run_web_bench.py waits on it).
"use strict";

const q = new URLSearchParams(location.search);
const THREADS = parseInt(q.get("threads") || "1", 10);
const EPS = (q.get("eps") || "wasm,webgpu").split(",");
const RUNS = parseInt(q.get("runs") || "20", 10);
const NEG = -1e30;

const logEl = document.getElementById("log");
const log = (msg) => { logEl.textContent += msg + "\n"; console.log(msg); };
const median = (a) => { const s = [...a].sort((x, y) => x - y); const m = s.length >> 1; return s.length % 2 ? s[m] : (s[m - 1] + s[m]) / 2; };

async function f32(url) { return new Float32Array(await (await fetch(url)).arrayBuffer()); }

// Port of zipfa.align.add_star_scores: the star column holds the best non-blank, non-star score.
function addStar(lp, T, C, blank, star) {
  const out = Float64Array.from(lp);
  for (let t = 0; t < T; t++) {
    let m = NEG;
    for (let c = 0; c < C; c++) if (c !== blank && c !== star && lp[t * C + c] > m) m = lp[t * C + c];
    out[t * C + star] = m;
  }
  return out;
}

// Port of zipfa.align.forced_align: best CTC path; returns [start, end) frames per token.
function forcedAlign(scores, T, C, tokens, blank) {
  const L = tokens.length, S = 2 * L + 1;
  const ext = new Int32Array(S).fill(blank);
  for (let i = 0; i < L; i++) ext[2 * i + 1] = tokens[i];
  const canSkip = new Uint8Array(S);
  for (let s = 3; s < S; s += 2) canSkip[s] = ext[s] !== ext[s - 2] ? 1 : 0;
  const back = new Int8Array(T * S);
  let prev = new Float64Array(S).fill(NEG), cur = new Float64Array(S);
  prev[0] = scores[ext[0]]; prev[1] = scores[ext[1]];
  for (let t = 1; t < T; t++) {
    const row = t * C;
    for (let s = 0; s < S; s++) {
      let best = prev[s], b = 0;
      if (s >= 1 && prev[s - 1] > best) { best = prev[s - 1]; b = 1; }
      if (s >= 2 && canSkip[s] && prev[s - 2] > best) { best = prev[s - 2]; b = 2; }
      back[t * S + s] = b;
      cur[s] = best + scores[row + ext[s]];
    }
    [prev, cur] = [cur, prev];
  }
  let s = prev[S - 1] >= prev[S - 2] ? S - 1 : S - 2;
  const path = new Int32Array(T);
  for (let t = T - 1; t >= 0; t--) { path[t] = s; s -= back[t * S + s]; }
  const spans = Array.from({ length: L }, () => [-1, -1]);
  for (let t = 0; t < T; t++) {
    const p = path[t];
    if (p & 1) { const i = (p - 1) >> 1; if (spans[i][0] < 0) spans[i][0] = t; spans[i][1] = t + 1; }
  }
  return spans;
}

async function gpuInfo() {
  if (!navigator.gpu) return "navigator.gpu missing";
  try {
    const a = await navigator.gpu.requestAdapter();
    if (!a) return "no WebGPU adapter";
    const i = a.info || {};
    return [i.vendor, i.architecture, i.device, i.description].filter(Boolean).join(" / ") || "adapter (no info)";
  } catch (e) { return "WebGPU error: " + e.message; }
}

function row(r) {
  const tb = document.querySelector("#out tbody"), tr = document.createElement("tr");
  const cells = r.error
    ? [r.case, r.ep, r.precision, r.audio_seconds, "", "", "", "", `<span class="bad">${r.error}</span>`, "", ""]
    : [r.case, r.ep, r.precision, r.audio_seconds, r.session_ms.toFixed(0), r.model_ms.toFixed(1),
       r.x_realtime.toFixed(0) + "×", r.native_ms, r.max_abs_diff.toExponential(1), r.align_ms.toFixed(1),
       `<span class="${r.spans_equal === r.n_spans ? "ok" : "bad"}">${r.spans_equal}/${r.n_spans}</span>`];
  tr.innerHTML = cells.map((c) => `<td>${c}</td>`).join("");
  tb.appendChild(tr);
}

async function main() {
  ort.env.wasm.wasmPaths = new URL("assets/ort/", location.href).href; // import() needs an absolute URL
  ort.env.wasm.numThreads = THREADS;
  const meta = await (await fetch("assets/cases.json")).json();
  const env = {
    user_agent: navigator.userAgent, threads: THREADS, cross_origin_isolated: self.crossOriginIsolated,
    hardware_concurrency: navigator.hardwareConcurrency, ort_web: meta.ort_web, gpu: await gpuInfo(), runs: RUNS,
  };
  document.getElementById("env").textContent =
    `threads ${THREADS} (isolated: ${env.cross_origin_isolated}) · GPU: ${env.gpu} · onnxruntime-web ${meta.ort_web}`;
  const results = [], sessions = {};

  for (const c of meta.cases) {
    const feats = await f32(`assets/${c.name}.feats.f32`);
    const feeds = {
      x: new ort.Tensor("float32", feats, [1, c.frames, 80]),
      x_lens: new ort.Tensor("int64", BigInt64Array.from([BigInt(c.frames)]), [1]),
    };
    for (const ep of EPS) {
      for (const precision of ["int8", "fp32"]) {
        const r = { case: c.name, ep, precision, threads: THREADS, audio_seconds: c.audio_seconds };
        try {
          const ref = await f32(`assets/${c.name}.${precision}.logprobs.f32`), refSpans = c.ref_spans[precision];
          const key = `${c.model}/${ep}/${precision}`;
          let sessionMs = 0;
          if (!sessions[key]) {
            const t0 = performance.now();
            sessions[key] = await ort.InferenceSession.create(
              `assets/models/${c.model}/${precision === "int8" ? "model.int8.onnx" : "model.onnx"}`,
              { executionProviders: [ep], graphOptimizationLevel: "all" });
            sessionMs = performance.now() - t0;
          }
          const sess = sessions[key];
          let out = await sess.run(feeds); // warm-up, not timed
          const times = [];
          for (let k = 0; k < RUNS; k++) {
            const t0 = performance.now();
            out = await sess.run(feeds);
            times.push(performance.now() - t0);
          }
          const lp = out.log_probs.data, T = out.log_probs.dims[1], C = out.log_probs.dims[2];
          let md = 0;
          if (T === c.out_frames && C === c.vocab) for (let i = 0; i < lp.length; i++) md = Math.max(md, Math.abs(lp[i] - ref[i]));
          else md = Infinity;
          const aTimes = []; let spans;
          for (let k = 0; k < 5; k++) {
            const t0 = performance.now();
            spans = forcedAlign(addStar(lp, T, C, c.blank, c.star), T, C, c.tokens, c.blank);
            aTimes.push(performance.now() - t0);
          }
          const eq = spans.filter((s, i) => s[0] === refSpans[i][0] && s[1] === refSpans[i][1]).length;
          // Boundary shift against the native spans, in frames (start and end of every token).
          const shifts = spans.flatMap((s, i) => [Math.abs(s[0] - refSpans[i][0]), Math.abs(s[1] - refSpans[i][1])]);
          const shiftMean = shifts.reduce((a, b) => a + b, 0) / shifts.length, shiftMax = Math.max(...shifts);
          Object.assign(r, {
            session_ms: sessionMs, model_ms: median(times), model_ms_min: Math.min(...times),
            x_realtime: c.audio_seconds / (median(times) / 1000), native_ms: c.native_ms[`${precision}_${THREADS}t`] ?? null,
            max_abs_diff: md, align_ms: median(aTimes), spans_equal: eq, n_spans: refSpans.length,
            shift_mean_frames: shiftMean, shift_max_frames: shiftMax,
          });
        } catch (e) {
          r.error = String(e.message || e).slice(0, 200);
        }
        results.push(r); row(r);
        log(`${c.name} ${ep} ${precision}: ${r.error ? "ERROR " + r.error : r.model_ms.toFixed(1) + " ms"}`);
      }
    }
  }
  window.__results = { env, results };
  window.__done = true;
  log("done");
}

main().catch((e) => { log("FATAL " + e); window.__results = { fatal: String(e) }; window.__done = true; });
