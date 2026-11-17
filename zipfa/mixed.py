"""Second pass for wildcard runs: re-align them with the other script's model.

Usage (in ZipfaModel, Task 12b of the plan):
    first = align_text(...)                         # Cyrillic model
    for run in star_runs(first):
        a, b = run_window(first, run, total_seconds)
        lp = latin_model.log_probs(samples[int(a * 16000):int(b * 16000)])
        refined = refine_run(lp, [first[i].word for i in run], latin_model.sp, ...)
        apply_refined(first, run, refined)
"""
from typing import Callable, List, Optional, Tuple

import numpy as np

from .align import WordTiming

PAD_SECONDS = 0.15     # audio added on each side of a wildcard span before the second pass
MIN_SPAN_SECONDS = 0.2 # shorter spans are split by letter count instead


def star_runs(timings: List[WordTiming]) -> List[List[int]]:
    """Word indices of each wildcard run, in order. Words without a run are skipped."""
    runs = {}
    for i, t in enumerate(timings):
        if t.run is not None:
            runs.setdefault(t.run, []).append(i)
    return [runs[k] for k in sorted(runs)]


def run_window(timings: List[WordTiming], run: List[int], total_seconds: float) -> Tuple[float, float]:
    """Audio window for the second pass: the run's span plus PAD_SECONDS on each
    side, never past the end of the previous aligned word or the start of the next
    one, and never outside the audio."""
    start, end = timings[run[0]].start, timings[run[0]].end
    prev_end = max((t.end for t in timings[: run[0]] if t.end is not None), default=0.0)
    next_start = min((t.start for t in timings[run[-1] + 1 :] if t.start is not None), default=total_seconds)
    return max(0.0, prev_end, start - PAD_SECONDS), min(total_seconds, next_start, end + PAD_SECONDS)


def split_by_letters(words: List[str], start: float, end: float) -> List[Tuple[float, float]]:
    """Fallback: share [start, end] among words in proportion to their length."""
    lens = [max(1, sum(ch.isalnum() for ch in w)) for w in words]
    edges = start + (end - start) * np.concatenate([[0.0], np.cumsum(lens)]) / sum(lens)
    return [(float(edges[i]), float(edges[i + 1])) for i in range(len(words))]


def refine_run(align_fn: Callable[[str], List[WordTiming]], words: List[str],
               span: Tuple[float, float]) -> List[Tuple[float, float]]:
    """align_fn(text) runs the second model on the window audio and returns
    timings in absolute seconds. Returns one (start, end) per word, clamped to
    span. Falls back to split_by_letters when the span is shorter than
    MIN_SPAN_SECONDS, when align_fn raises ValueError, or when any word comes
    back without a time."""
    start, end = span
    if end - start >= MIN_SPAN_SECONDS:
        try:
            out = align_fn(" ".join(words))
        except ValueError:
            out = None
        if out is not None and len(out) == len(words) and all(t.start is not None for t in out):
            return [(min(max(t.start, start), end), min(max(t.end, start), end)) for t in out]
    return split_by_letters(words, start, end)


def apply_refined(timings: List[WordTiming], run: List[int], refined: List[Tuple[float, float]]) -> None:
    """Write refined times into timings in place. Words keep star=True."""
    for i, (a, b) in zip(run, refined):
        timings[i].start, timings[i].end = a, b
