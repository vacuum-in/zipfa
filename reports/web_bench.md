# zipfa in the browser: WASM vs WebGPU

onnxruntime-web 1.22.0, headless Chromium 159, run on 2026-11-21 on an idle machine: Intel Core Ultra 9 285HX (24 cores) and an NVIDIA RTX 5090 (Blackwell, through Vulkan).
- **Each timing:** one model run on precomputed features, median of 20 after one warm-up run.
- **"Align":** the JavaScript port of zipfa's CTC alignment (`web/bench/bench.js`), run on the browser's own output.
- **"Native":** onnxruntime 1.x for Python on the same CPU, with the same thread count, measured in the same session.
- **Model:** `models/latin` and `models/cyrillic`. `latin_fixed` has the identical graph and runs at the same speed (CPU real-time factor 0.00823 against 0.00826).
- Raw numbers are in `reports/web_bench.json`. The first run (2026-11-20, while the Latin retrain held the GPU) is kept in `reports/web_bench_shared_gpu.json`; its 72 s WebGPU row ran out of GPU memory and is superseded by this one.

Reproduce:
1. `python tools/make_web_bench.py`
2. `python tools/run_web_bench.py --out reports/web_bench.json` (needs playwright)

To view it in your own browser, run `python tools/serve_web.py` and open `http://127.0.0.1:8765/?threads=8`.

## Model time (ms; lower is better)

| clip | native 1 thread | WASM 1 thread | native 8 threads | WASM 8 threads | WebGPU |
|---|---|---|---|---|---|
| English 4.6 s, int8 | 32.6 | 84.0 | 15.0 | 34.3 | 652–691 |
| English 4.6 s, fp32 | 42.1 | 95.7 | 17.6 | **30.9** | 56–59 |
| Ukrainian 3.0 s, int8 | 20.8 | 55.3 | 10.8 | 23.2 | 619–642 |
| Ukrainian 3.0 s, fp32 | 27.3 | 63.8 | 13.0 | **23.0** | 49–53 |
| English 72 s, int8 | 1,505 | 2,699 | 667 | 787 | 1,738–2,169 |
| English 72 s, fp32 | 1,612 | 2,847 | 679 | 804 | **724–755** |

WebGPU doesn't use CPU threads, so its cell gives the range over the 1-thread and 8-thread pages.

| | WASM | WebGPU |
|---|---|---|
| Session creation | 380–420 ms (fp32), 415–770 ms (int8) | 480–760 ms |
| JavaScript alignment | 0.1–0.3 ms for the short clips, 22–23 ms for 72 s | same |

## Correctness

Compared with native onnxruntime at the same precision. Boundary shift is over the start and end of every token span, 1 frame = 20 ms.

| | max log-prob difference | spans equal to native | boundary shift, mean / max |
|---|---|---|---|
| WASM fp32, all clips | 7.6e-6 to 2.7e-5 | 83/83, 21/21, 1054/1054 | 0 / 0 ms |
| WebGPU fp32, short clips | 1.7e-5 to 3.4e-5 | 83/83, 21/21 | 0 / 0 ms |
| WebGPU fp32, 72 s | **1.9** | 1033/1054 | 0.29 / 60 ms |
| WASM int8 | 0.45 to 1.1 | 81/83, 21/21, 1023/1054 | 0.24–0.34 / 20 ms |
| WebGPU int8 | 0.29 to 2.2 | 82/83, 21/21, 1018/1054 | 0.12–0.58 / 40 ms |

- **WASM fp32 reproduces native exactly,** on every clip.
- **WebGPU fp32 is exact on short clips but not on 72 s.** The difference is deterministic between runs and small on average (0.29 ms), but one boundary moved 3 frames. The likely cause is the GPU's different order of floating-point sums in the long attention and convolution reductions; it was not investigated further.
- **int8 jitter is expected.** Native int8 itself differs from native fp32 by a similar amount (maximum 0.50–1.14, 82/83 and 1029/1054 spans equal), because WASM, the GPU and native x86 round integer arithmetic differently.

## Findings

1. **Multithreaded WASM is the best backend.**
   - **Speed:** with 8 threads it aligns a 3–5 s clip in 23–34 ms, 130–150× faster than real time, and 72 s in about 0.8 s (90×). That is 1.8× native on short clips and 1.2× on 72 s.
   - **Exact:** fp32 gives the same boundaries as native Python.
   - **Requirement:** threads need cross-origin isolation, i.e. the COOP/COEP headers that `tools/serve_web.py` sends.
2. **Single-thread WASM still works:** about 2.3× slower than native, 47–55× faster than real time.
3. **int8 doesn't speed up WASM.** It is about as fast as fp32 (slightly faster with 1 thread, slightly slower with 8). Use it for the smaller download: 19.4 MB against 47.0 MB, plus the 21.9 MB onnxruntime WASM file.
4. **WebGPU doesn't pay off for this model.**
   - **Short clips, fp32:** about 2× slower than 8-thread WASM. GPU dispatch overhead on a graph of about 6,000 small operations outweighs the arithmetic.
   - **Long audio, fp32:** WebGPU finally wins on 72 s, but only by about 10% (724–755 ms against 787–804 ms), and its boundaries are no longer bit-exact (see Correctness). It would only be worth it for long files on machines with few CPU cores.
   - **int8:** unusable, at 620–690 ms on short clips and 1.7–2.2 s on 72 s. The integer-quantised matrix multiplies fall back to the CPU, with data copied back and forth.

**Recommended browser setup:** `model.int8.onnx` on the WASM backend, `numThreads = min(8, navigator.hardwareConcurrency)`, served with COOP/COEP, and one session created once and reused.

**Memory:** see `reports/web_mem.md`. A short clip needs about 450–600 MB for the whole tab; memory grows with the square of the length, to about 3.2 GB at 120 s, so keep each call to about 30 s or less.
