# zipfa in the browser: WASM memory

onnxruntime-web 1.22.0 WASM backend, headless Chromium 159, 2026-11-21, `models/latin` (the Cyrillic model and `latin_fixed` have the same graph; Cyrillic was checked at 4.6 s and matches within 15 MB).
- **WASM heap:** the size of onnxruntime's WebAssembly memory, captured by wrapping `WebAssembly.Memory` before onnxruntime loads (`web/bench/mem.html`). WASM memory only grows, so its final size is the peak.
- **Tab:** the page's renderer process, resident memory (RSS) from `/proc`, peak over the whole run. An empty tab with onnxruntime's JavaScript loaded is 99–100 MB of that.
- **Native:** Python onnxruntime in a fresh process, peak RSS (`tools/native_mem.py`); a bare Python process with onnxruntime imported is 53–57 MB of that.
- Each configuration runs in a fresh browser or process. Input is real speech features cut or tiled to the length. Chromium's `performance.measureUserAgentSpecificMemory()` is not available in headless mode, so it is not reported.
- Raw numbers: `reports/web_mem.json`, `reports/native_mem.json`. Reproduce: `python tools/run_web_mem.py --out reports/web_mem.json` (playwright) and `python tools/native_mem.py --out reports/native_mem.json`.

## Peak memory by audio length (MB)

| audio | WASM heap, int8 | WASM heap, fp32 | tab, int8, 8 threads | tab, fp32, 8 threads | tab, int8, 1 thread | native int8, default arena | native int8, arena off |
|---|---|---|---|---|---|---|---|
| 4.6 s | 85 | 136 | 535 | 603 | 464 | 164 | 156 |
| 30 s | 274 | 295 | 672 | 727 | 630 | 546 | 419 |
| 72 s | 1,053 | 1,107 | 1,427 | 1,482 | 1,398 | 1,987 | 1,392 |
| 120 s (zipfa's maximum) | **2,926** | **2,863** | **3,208** | **3,241** | 3,178 | **7,969** | 3,651 |

Native fp32 is 30–50 MB above native int8 at every length; the thread count changes native memory by less than 40 MB.

## What uses the memory

**Fixed cost, about 450–600 MB for a short clip** (int8 / fp32, 8 threads, 4.6 s):

| step | tab grows by |
|---|---|
| empty tab with onnxruntime-web's JavaScript | 99 MB (baseline) |
| fetch the model file into JavaScript | +29 / +52 MB |
| create the session: WASM heap with the weights (70 / 136 MB), compiled WASM code, onnxruntime set-up | +195 / +270 MB |
| first runs: 8 worker threads start, activations | +210 / +180 MB to the peak |

With 1 thread the run step adds about 70 MB less, because no worker threads start.

**Per-length cost, growing with the square of the length.** The WASM heap is roughly 70 + 0.2 × seconds² MB (int8): 1.6× the audio from 72 s to 120 s costs 2.8× the memory. Zipformer's self-attention compares every frame with every other frame, so its attention weights grow quadratically, and at 120 s they dominate everything else.

## Findings

1. **Short clips are cheap.** Up to 30 s, the WASM heap stays under 300 MB and the whole tab under about 730 MB, most of it fixed cost. int8 saves about 50 MB of heap on short clips, and nothing on long ones, where activations dominate.
2. **Long clips are expensive.** 72 s needs about 1.1 GB of heap (1.4 GB tab), and 120 s about 2.9 GB (3.2 GB tab). That still fits in WebAssembly's 4 GB address space on this desktop, but phones and low-memory machines typically give a tab much less, so long clips will likely crash there.
3. **The heap never shrinks.** After one 120 s alignment, the tab keeps 2.9 GB until the page reloads. Releasing the session does not return WASM memory to the system.
4. **onnxruntime's memory arena makes no difference in the browser** (`enableCpuMemArena: false` gives the same numbers, within 100 MB), because the WASM heap is grow-only anyway.
5. **Native is the opposite.** With onnxruntime's default arena, which `zipfa/model.py` uses, the Python process peaks at 8.0 GB on 120 s and keeps it. With the arena off, the peak is 3.6 GB, and memory falls back to 180–250 MB after the run.
6. **Threads cost little memory:** 8 threads add about 30–70 MB to the tab against 1 thread.

## Update: windowed encoding (2026-11-21)

`zipfa.model.ZipfaModel` and `web/bench/mem.js` now run the encoder over 30 s windows with 4 s of context. The WASM heap stays at about 275 MB for any length (120 s: 2,926 → 275 MB; tab 3,208 → 675 MB), 120 s runs in 1.15 s instead of 2.1 s, and accuracy is unchanged. See `reports/memory_opt.md`. The recommendations below are for whole-clip encoding.

## Recommendations

- **Browser:** keep each alignment call to about 30 s or less (under 300 MB heap). For longer audio, split it at sentence or silence boundaries and align the pieces; up to 30 s, memory is mostly the fixed cost, so many short calls cost far less than one long one.
- **Free the memory after long files:** run onnxruntime-web inside your own Web Worker and terminate the worker afterwards; that is the only way to give WASM memory back without reloading the page.
- **Native:** for audio over about 30 s, set `SessionOptions.enable_cpu_mem_arena = False`, which more than halves the peak at 120 s. This is not changed in `zipfa/model.py`; its effect on speed has not been measured.
- **Not measured:** WebGPU, whose activations live in GPU memory.
