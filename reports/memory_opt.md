# Lower inference memory: windowed encoding

2026-11-21. `models/latin_fixed`, CPU, 1 thread. Raw numbers: `reports/align_mem.json` (native, end to end), `reports/web_mem_window30.json` (browser), `reports/window_wbe_long.json` (accuracy).

## The change

Zipformer's self-attention compares every frame with every other, so memory grew with the square of the audio length: at 120 s, 4.3 GB natively and 2.9 GB of WASM heap. `ZipfaModel` now runs the encoder over **overlapping windows** and stitches the outputs:
- **Windows:** at most 30 s each, with 4 s of extra audio on each inner side whose output is thrown away (`zipfa.model.window_plan`). Window starts stay in phase with the encoder's internal 8× downsampling.
- **Short audio is untouched:** up to 30 s is one window, bit-identical to before (tested).
- **Options:** `ZipfaModel(..., window_seconds=30.0, context_seconds=4.0, memory_arena=True)`; `window_seconds=None` restores whole-clip encoding. CLI: `--window-seconds` (0 = whole clip) and `--no-memory-arena`.
- **Browser:** the same windowing is ported to `web/bench/mem.js` (`?window=30&context=4`).

Two smaller fixes in the same pass, which together save under 100 MB of transient memory at 120 s and barely move the process peak: `compute_fbank` passes the waveform to the extractor as an array instead of a 60 MB Python list (and is 25% faster), and `forced_align` no longer builds a (frames × tokens) score table.

## Memory (MB, peak resident; process with Python, onnxruntime and the model loaded is 115–160 MB)

| audio | whole clip (before) | **30 s windows (new default)** | 30 s windows, arena off | 20 s windows | 10 s windows |
|---|---|---|---|---|---|
| int8, 4.9 s | 155 | 155 | 149 | 155 | 155 |
| int8, 29 s | 432 | 432 | 364 | 300 | 238 |
| int8, 64 s | 1,378 | **566** | 380 | 380 | 249 |
| int8, 117 s | 4,348 | **588** | 400 | 394 | 273 |
| fp32, 117 s | 4,326 | **650** | 427 | 483 | 335 |

- **At 117 s:** 7.4× less memory with the default, up to 16× less with 10 s windows.
- **Flat with length:** above 30 s, memory stays at about one window's worth, however long the audio.
- **Arena off** (`memory_arena=False`) saves another 30–35% and gives memory back after each call (190 MB afterwards instead of 570 MB), at 25% more time.

**Browser (WASM, 8 threads, int8):**

| audio | WASM heap, whole clip | WASM heap, 30 s windows | tab, whole clip | tab, 30 s windows |
|---|---|---|---|---|
| 4.6 s | 85 | 85 | 535 | 529 |
| 72 s | 1,053 | **277** | 1,427 | **671** |
| 120 s | 2,926 | **275** | 3,208 | **675** |

## Speed

Windowing is also faster on long audio, because attention cost grows with the square of the length:

| audio, int8 | whole clip | 30 s windows | 10 s windows |
|---|---|---|---|
| 64 s | 1,867 ms | 1,295 ms | 1,023 ms |
| 117 s | 5,408 ms | **2,543 ms** | 2,045 ms |
| 120 s in the browser | 2,133 ms | **1,149 ms** | |

## Accuracy

Word boundary error against the MFA reference timings, on 15 items of 106–118 s, each made of consecutive LibriSpeech test_clean utterances joined by 0.3 s of silence (fp32):

| | whole clip | 30 s / 4 s (default) | 30 s / 8 s | 20 s / 4 s | 10 s / 2 s |
|---|---|---|---|---|---|
| word boundary error | 43.66 ms | **43.58 ms** | 43.54 ms | 43.61 ms | 43.56 ms |
| within 50 ms | 70.2% | 70.1% | 70.2% | 70.0% | 69.9% |

- **No loss:** every window size is within 0.1 ms of whole-clip encoding.
- **Standard evaluation unchanged:** test_clean, 1,000 utterances, gives 46.4746 ms with windows against 46.4748 ms before. Only the few utterances over 30 s are windowed at all.
- **Whole-clip vs windowed boundaries differ for 6–15% of words** (by 1 frame or so), in both directions. Neither is closer to the reference: attention over 116 s is outside what the model saw in training (clips up to about 35 s), so whole-clip encoding is not a gold standard.

## Recommendations

- **Default (30 s windows, arena on):** for most uses. Short clips are exactly as before, and long ones need about 600 MB natively and 275 MB of WASM heap.
- **Tight memory:** `window_seconds=10, context_seconds=2` and `memory_arena=False`. That is not measured as a pair, but each roughly halves the default's peak on its own, with no accuracy loss above.
- **The 120 s limit** in `align()` is unchanged. Windowing removes the encoder's reason for it; the aligner's own table (frames × tokens) still grows with length, so lifting the limit needs its own measurement.
