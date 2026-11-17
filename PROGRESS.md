Task 1 | 2026-11-17 | torch 2.15.0+cu132, CUDA 13.2, k2 1.24.4.dev20261112+cuda13.2.torch2.15.0, lhotse 1.33.0; extra lib: urllib3 (undeclared lhotse dep); 25 tests passed
Task 2 | 2026-11-17 | params 9715473; frames [246, 215] acc_frames 461; priors sum 1.0
Task 3 | 2026-11-17 | latin 31 tokens, cyrillic 52 tokens
Task 4 | 2026-11-17 | train kept 281241 dropped 0; dev kept 5567 dropped 0; tiny 3000. Deviations: openslr.elda.org mirror + parallel download; fbank via tools/run_spawn.py (fork workers segfault with torch 2.15)
Task 5 note | 2026-11-17 | first full run (base-lr 0.045) diverged at epoch 1 batch ~6000: grad_scale too small (ctc_loss 0.38 -> 0.59). Moved to zipformer/exp_latin_failed_lr045. Restarted with --base-lr 0.035 (icefall's documented remedy); Task 13 must use the same lr.
Task 5 progress | 2026-11-17 | run 2 (base-lr 0.035): epoch-1 duration 28m17s -> LAST=30 AVG=10; transient loss spike epoch 1 batch ~5500-6000 (valid 0.317 -> 0.845), recovered in epoch 2 (avg ctc ~0.36), 0 nan
