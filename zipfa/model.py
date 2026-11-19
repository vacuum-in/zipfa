"""ZipfaModel: a packaged model folder -> frame scores and word timings."""
import json
from pathlib import Path
from typing import List, Optional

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


class ZipfaModel:
    def __init__(self, model_dir: str, int8: bool = False, num_threads: int = 1):
        d = Path(model_dir)
        cfg = json.loads((d / "zipfa.json").read_text(encoding="utf8"))
        self.script = cfg["script"]
        self.frame_shift = float(cfg["frame_shift"])
        self.time_offset = float(cfg["time_offset"])
        self.prior_scale = float(cfg["prior_scale"])
        self.log_priors = cfg["log_priors"]
        self.sp = spm.SentencePieceProcessor()
        self.sp.load(str(d / "bpe.model"))
        opts = ort.SessionOptions()
        opts.intra_op_num_threads = num_threads
        opts.inter_op_num_threads = 1
        self.session = ort.InferenceSession(
            str(d / ("model.int8.onnx" if int8 else "model.onnx")),
            sess_options=opts,
            providers=["CPUExecutionProvider"],
        )

    def log_probs(self, samples: np.ndarray) -> np.ndarray:
        """(num_samples,) mono 16 kHz float32 -> (T', vocabulary) log-probs."""
        feats = compute_fbank(np.asarray(samples, dtype=np.float32))
        lp, lp_len = self.session.run(
            ["log_probs", "log_probs_len"],
            {"x": feats[None], "x_lens": np.array([feats.shape[0]], dtype=np.int64)},
        )
        return lp[0, : int(lp_len[0])]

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
