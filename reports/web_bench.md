# zipfa in the browser: WASM vs WebGPU

onnxruntime-web 1.22.0, headless Chromium 159, run on 2026-11-20 on the training machine: Intel Core Ultra 9 285HX (24 cores) and an NVIDIA RTX 5090 (Blackwell, through Vulkan).
- **Each timing:** one model run on precomputed features, median of 20 after one warm-up run.
- **"Align":** the JavaScript port of zipfa's CTC alignment (`web/bench/bench.js`), run on the browser's own output.
- **"Native":** onnxruntime 1.x for Python on the same CPU, with the same thread count.
- Raw numbers are in `reports/web_bench.json`.

Reproduce:
1. `python tools/make_web_bench.py`
2. `python tools/run_web_bench.py --out reports/web_bench.json` (needs playwright)

To view it in your own browser, run `python tools/serve_web.py` and open `http://127.0.0.1:8765/?threads=8`.

**Caveat: shared machine.** The Latin retrain was using the GPU (29.6 of 32 GB) and some CPU during this run.
- **WebGPU on the 72 s clip** ran out of GPU memory (`VK_ERROR_OUT_OF_DEVICE_MEMORY`) and returned NaN. That row is **invalid** and must be re-run on an idle GPU.
- **Every other WebGPU number** is probably somewhat pessimistic.

## Model time (ms; lower is better)

| clip | native 1 thread | WASM 1 thread | native 8 threads | WASM 8 threads | WebGPU |
|---|---|---|---|---|---|
| English 4.6 s, int8 | 34.8 | 87.7 | 15.6 | 37.7 | 701.5 |
| English 4.6 s, fp32 | 44.2 | 101.2 | 18.1 | **33.9** | 70.0 |
| Ukrainian 3.0 s, int8 | 22.2 | 57.4 | 11.7 | **25.4** | 668.6 |
| Ukrainian 3.0 s, fp32 | 29.5 | 65.9 | 14.3 | 25.7 | 54.1 |
| English 72 s, int8 | 1,738 | 2,957 | 682 | **861** | 2,018 |
| English 72 s, fp32 | 1,868 | 3,126 | 698 | 883 | invalid (845, NaN output) |

| | WASM | WebGPU |
|---|---|---|
| Session creation | 400–450 ms (fp32), about 800 ms (int8) | 480–830 ms |
| JavaScript alignment | 0.2 ms for the short clips, 23 ms for 72 s | same |

## Correctness

| | max log-prob difference vs native, same precision | word-boundary spans equal to native |
|---|---|---|
| fp32, WASM and WebGPU | 7.6e-6 to 3.4e-5 | 83/83, 21/21, 1054/1054 |
| int8, WASM | 0.45 to 1.1 | 81/83, 21/21, 1023/1054 |

fp32 in the browser reproduces native results exactly.

int8 differs from native int8 by about as much as native int8 differs from fp32.
- **Native int8 against fp32:** a maximum log-prob difference of 0.50–1.14, with 82/83, 21/21 and 1029/1054 spans equal.
- **Average boundary shift:** about 0.4 ms.
- **Cause:** WASM and native x86 round the integer arithmetic differently. It is quantisation jitter, not a browser error.

## Findings

1. **Multithreaded WASM is the best backend.**
   - **Speed:** with 8 threads it aligns a 3–5 s clip in 25–38 ms, 120–136× faster than real time. That is about 2× native on short clips and 1.25× on 72 s.
   - **Requirement:** threads need cross-origin isolation, i.e. the COOP/COEP headers that `tools/serve_web.py` sends.
2. **Single-thread WASM still works:** 2–2.5× slower than native, but 45–53× faster than real time.
3. **int8 doesn't speed up the browser.** WASM int8 and fp32 run at about the same speed. Use int8 for the smaller download: 19.4 MB against 47.0 MB, plus the 21.9 MB onnxruntime WASM file.
4. **WebGPU doesn't pay off for this model.**
   - **fp32 on short clips:** about 2× slower than 8-thread WASM, because GPU dispatch overhead on a graph of about 6,000 small operations outweighs the arithmetic.
   - **int8:** unusable, at 670–740 ms. The integer-quantised matrix multiplies fall back to the CPU, with data copied back and forth.
   - **Long audio:** whether WebGPU wins there is still open, because the 72 s WebGPU result is invalid.
