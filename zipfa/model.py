"""ZipfaModel: a packaged model folder -> frame scores and word timings."""
import json
from pathlib import Path
from typing import List, Optional, Tuple

import numpy as np
import onnxruntime as ort
import sentencepiece as spm

from .align import WordTiming
from .aligner import align_text
from .audio import SAMPLE_RATE
from .features import compute_fbank
from .mixed import apply_refined, refine_run, run_window, star_runs

MAX_SECONDS = 120.0
MIN_SAMPLES = 3200  # 0.2 s
OUT_FRAMES_PER_SECOND = 50
WINDOW_SECONDS = 30.0
CONTEXT_SECONDS = 4.0
PHASE = 16  # window starts are multiples of this many output frames (the encoder downsamples up to 8x)


def window_plan(n_feat: int, window_out: int, context_out: int) -> List[Tuple[int, int, int, int]]:
    """Split an encoder input of n_feat fbank frames into overlapping windows of at most
    window_out output frames. Returns (feat_start, feat_end, keep_start, keep_end) per window:
    run the encoder on feats[feat_start:feat_end] and keep global output frames
    [keep_start, keep_end), which have context_out frames of context on each inner side.
    The model gives (n - 7) // 2 output frames for n input frames, output j of a window that
    starts at input frame f0 being global output f0 / 2 + j."""
    n_out = (n_feat - 7) // 2
    if n_out <= window_out:
        return [(0, n_feat, 0, n_out)]
    plan, k0 = [], 0
    while k0 < n_out:
        o0 = max(k0 - context_out, 0)
        if o0 + window_out >= n_out:
            o1 = k1 = n_out
        else:
            o1 = o0 + window_out
            k1 = o1 - context_out
        plan.append((2 * o0, n_feat if o1 == n_out else 2 * o1 + 7, k0, k1))
        k0 = k1
    return plan


def _frames(seconds: float) -> int:
    return max(PHASE, int(round(seconds * OUT_FRAMES_PER_SECOND / PHASE)) * PHASE)


class ZipfaModel:
    def __init__(self, model_dir: str, int8: bool = False, num_threads: int = 1,
                 window_seconds: Optional[float] = WINDOW_SECONDS,
                 context_seconds: float = CONTEXT_SECONDS, memory_arena: bool = True):
        """window_seconds: the encoder runs on windows of at most this length, overlapping by
        context_seconds on each side, so memory stays that of one window however long the audio.
        Audio up to window_seconds is one window, unchanged. None runs the whole audio at once.
        memory_arena=False turns off onnxruntime's memory arena: the peak drops by about a third
        and memory is returned after each call, at some cost in speed."""
        d = Path(model_dir)
        cfg = json.loads((d / "zipfa.json").read_text(encoding="utf8"))
        self.script = cfg["script"]
        self.frame_shift = float(cfg["frame_shift"])
        self.time_offset = float(cfg["time_offset"])
        self.prior_scale = float(cfg["prior_scale"])
        self.log_priors = cfg["log_priors"]
        self.sp = spm.SentencePieceProcessor()
        self.sp.load(str(d / "bpe.model"))
        self.window_out = None if window_seconds is None else _frames(window_seconds)
        self.context_out = _frames(context_seconds)
        if self.window_out is not None and self.window_out <= 2 * self.context_out:
            raise ValueError("window_seconds must be more than twice context_seconds")
        opts = ort.SessionOptions()
        opts.intra_op_num_threads = num_threads
        opts.inter_op_num_threads = 1
        opts.enable_cpu_mem_arena = memory_arena
        self.session = ort.InferenceSession(
            str(d / ("model.int8.onnx" if int8 else "model.onnx")),
            sess_options=opts,
            providers=["CPUExecutionProvider"],
        )

    def _encode(self, feats: np.ndarray) -> np.ndarray:
        lp, lp_len = self.session.run(
            ["log_probs", "log_probs_len"],
            {"x": feats[None], "x_lens": np.array([feats.shape[0]], dtype=np.int64)},
        )
        return lp[0, : int(lp_len[0])]

    def log_probs(self, samples: np.ndarray) -> np.ndarray:
        """(num_samples,) mono 16 kHz float32 -> (T', vocabulary) log-probs."""
        feats = compute_fbank(np.asarray(samples, dtype=np.float32))
        if self.window_out is None:
            return self._encode(feats)
        plan = window_plan(feats.shape[0], self.window_out, self.context_out)
        if len(plan) == 1:
            return self._encode(feats)
        parts = []
        for f0, f1, k0, k1 in plan:
            lp = self._encode(feats[f0:f1])
            parts.append(lp[k0 - f0 // 2 : k1 - f0 // 2])
        return np.concatenate(parts)

    def align(self, samples: np.ndarray, text: str,
              second_pass: Optional["ZipfaModel"] = None) -> List[WordTiming]:
        """Word timings for text. With second_pass (a model for the other script), each
        run of wildcard words is re-aligned word by word with that model."""
        if len(samples) > MAX_SECONDS * SAMPLE_RATE:
            raise ValueError("audio longer than 120 s; split it first")
        if len(samples) < MIN_SAMPLES:
            raise ValueError("audio shorter than 0.2 s")
        timings = align_text(
            self.log_probs(samples), text, self.script, self.sp, self.frame_shift,
            self.time_offset, self.prior_scale, self.log_priors,
        )
        total = len(samples) / SAMPLE_RATE
        if second_pass is not None:
            for run in star_runs(timings):
                a, b = run_window(timings, run, total)
                span = (timings[run[0]].start, timings[run[0]].end)

                def align_fn(run_text: str, a: float = a, b: float = b) -> List[WordTiming]:
                    window = samples[int(a * SAMPLE_RATE):int(b * SAMPLE_RATE)]
                    return align_text(
                        second_pass.log_probs(window), run_text, second_pass.script, second_pass.sp,
                        second_pass.frame_shift, a + second_pass.time_offset,
                        second_pass.prior_scale, second_pass.log_priors,
                    )

                apply_refined(timings, run, refine_run(align_fn, [timings[i].word for i in run], span))
        for w in timings:
            if w.start is not None:
                w.start = min(max(w.start, 0.0), total)
            if w.end is not None:
                w.end = min(max(w.end, 0.0), total)
        return timings
