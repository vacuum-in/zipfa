"""Evaluation metrics: word boundary error, character error rate, greedy decoding."""
from typing import List, Sequence, Tuple

import numpy as np

Interval = Tuple[float, float]


def utterance_wbe(ref: Sequence[Interval], hyp: Sequence[Interval]) -> float:
    """Mean over words of (|start error| + |end error|) / 2, in seconds."""
    assert len(ref) == len(hyp) and len(ref) > 0
    return float(np.mean([(abs(h[0] - r[0]) + abs(h[1] - r[1])) / 2 for r, h in zip(ref, hyp)]))


def signed_errors(ref: Sequence[Interval], hyp: Sequence[Interval]) -> List[float]:
    """For each word: hyp_start - ref_start, then hyp_end - ref_end."""
    out: List[float] = []
    for r, h in zip(ref, hyp):
        out.append(h[0] - r[0])
        out.append(h[1] - r[1])
    return out


def edit_distance(ref: str, hyp: str) -> int:
    """Levenshtein distance over characters."""
    prev = list(range(len(hyp) + 1))
    for i, a in enumerate(ref, 1):
        cur = [i] + [0] * len(hyp)
        for j, b in enumerate(hyp, 1):
            cur[j] = min(prev[j] + 1, cur[j - 1] + 1, prev[j - 1] + (a != b))
        prev = cur
    return prev[-1]


def cer(ref: str, hyp: str) -> float:
    return edit_distance(ref, hyp) / len(ref)


def greedy_text(log_probs: np.ndarray, sp) -> str:
    """Best token per frame, merge repeats, drop blank (id 0), decode."""
    best = np.asarray(log_probs).argmax(axis=1)
    ids, last = [], -1
    for t in best:
        t = int(t)
        if t != last and t != 0:
            ids.append(t)
        last = t
    return sp.decode(ids)
